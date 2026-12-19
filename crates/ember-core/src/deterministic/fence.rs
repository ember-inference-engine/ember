//! The D2 collective departure fence (`docs/498-deterministic-kernel-mode.md`
//! §3.2).
//!
//! Every `OneshotLaunch`, `TwoShotBf16Launch`, `AllGatherHeadsLaunch` and
//! `ClusterMhcAllReducePostYNorm` node gets an Ember-owned fence node after it.
//! The fence waits until every rank has passed the barrier, so a rank's push for
//! the next collective cannot overwrite a partial a slow peer has not read yet.
//! The fast logits gather replaces the hot `AllGatherHeadsLaunch`; its record is
//! dropped from the plan (the chain's rendezvous is that record's barrier),
//! while the package's second `AllGatherHeadsLaunch` — the tail sampling
//! broadcast — is fenced in place.
//!
//! The protocol needs no slot, generation or graph ordinal:
//!
//! ```text
//! target = ++counter[rank]
//! while any counter[i] < target: spin (bounded by SPIN_LIMIT_CYCLES)
//! ```
//!
//! The counters are monotonic and are never reset. The target is one larger on
//! every call, so it is a unique barrier identifier; the graph ordinal is not,
//! because it restarts at 0 on every launch of the cached graph.
//!
//! This module is CPU-only: it models the state machine and the graph plan, not
//! the device atomics or the memory ordering. GPU memory order is specified in
//! the doc (`fence.acq_rel.sys` around the atomic, acquire on the last poll).

use crate::graph::Record;
use crate::manifest::CatalogRow;
use crate::Graph;

/// Ranks in the deterministic world. D2 refuses any other world size: a
/// one-rank fallback is not a fence.
pub const WORLD: usize = 4;

/// Bytes reserved for each rank's counter: one 64-bit word inside a 64-byte
/// peer-mapped page.
pub const BUFFER_BYTES: u64 = 64;

/// Spin budget in `clock64` cycles (seconds on the target part). Exceeding it
/// is a desync, not a timeout on normal scheduling.
pub const SPIN_LIMIT_CYCLES: u64 = 5_000_000_000;

/// The signed module name of the fence kernel.
pub const MODULE: &str = "ember-deterministic-fence";

/// The fence kernel's function name.
pub const KERNEL: &str = "ember_deterministic_departure";

/// The function-name markers of the cross-rank collective launches that get a
/// departure fence.
///
/// `AllGatherHeadsLaunch` is the package's gather kernel. The fast logits
/// gather replaces the hot logits node, and the package's tail sampling
/// broadcast keeps the signed node; both are cross-rank, so both need the
/// departure rule in the plan.
///
/// `ClusterMhcAllReducePostYNorm` is flashinfer#148's fused Lamport-sentinel
/// PCIe all-reduce + `ClusterMhcPostYNorm`
/// (`flashinfer/experimental/b12x/norm/mhc/_split_lagged.py:1361` at
/// `ae0d285d`), which hyperflare-recipes#47 (`b852f94a`) puts on every decode,
/// verify and draft sublayer with `M <= 32` in place of the standalone
/// `OneshotLaunch` + `ClusterMhcPostYNorm` pair. It is the oneshot collective's
/// class: it reads its Lamport slots from the same live `PCIeOneshotAllReduce`
/// channel (`oneshot_channel_sentinel_params`, `:1305-1349`), pushes one hop to
/// every peer, clears its consumed slots, and sums the four ranks in canonical
/// rank order `0..W-1` in FP32 (`:1588-1633`); the file carries no atomic. The
/// reduction is therefore order-fixed, and the only cross-rank hazard is the
/// one the departure fence already closes for `OneshotLaunch`: a fast rank's
/// next push into a slot a slow peer has not read.
pub const FENCED: [&str; 4] = [
    "OneshotLaunch",
    "TwoShotBf16Launch",
    "AllGatherHeadsLaunch",
    "ClusterMhcAllReducePostYNorm",
];

/// Whether a catalog function is one of the [`FENCED`] cross-rank collective
/// launches that need a departure fence.
#[must_use]
pub fn is_collective(function: &str) -> bool {
    FENCED.iter().any(|marker| function.contains(marker))
}

/// Whether `function` names a cross-rank collective, including one the fence
/// does not handle.
///
/// This is the fail-closed scan's predicate: every match that is not
/// [`is_collective`] is a collective with no departure rule, and a `full`
/// build refuses it instead of launching a nondeterministic graph.
///
/// The `commpcie` needle is the payload's cross-rank comm namespace. Every
/// collective family the package ships carries it —
/// `b12xcommpcie_dcp_a2a_..AllGatherHeadsLaunch`,
/// `b12xcommpcie_twoshot_bf16_..TwoShotBf16Launch`,
/// `b12xcommpcie_oneshot_..OneshotLaunch` and the
/// `b12xcommpcie_dma_kernels_..FlagLaunch`/`..AddLaunch` PCIe pair (plan
/// catalogs 54/55/56, `docs/receipts/launch-args-2026-11-09/args/`
/// `rank0-plan.tsv.zst`) — and the C32 profile counts exactly those five
/// families as the step's collectives
/// (`docs/receipts/stage1-batched-parity-312/KERNELS.md`). Keying the scan on
/// the namespace rather than on the [`FENCED`] spellings is what makes the
/// refusal reach the DMA pair: no `AllGather`/`AllReduce`/`AllToAll`/
/// `ReduceScatter` substring appears in either of its names.
#[must_use]
pub fn is_cross_rank_collective(function: &str) -> bool {
    [
        "AllGather",
        "AllReduce",
        "AllToAll",
        "ReduceScatter",
        "commpcie",
    ]
    .iter()
    .any(|needle| function.contains(needle))
        || is_collective(function)
}

/// Whether `function` is a cross-rank collective the departure fence does not
/// handle and a `full` boot must refuse.
#[must_use]
pub fn is_unfenced_collective(function: &str) -> bool {
    is_cross_rank_collective(function) && !is_collective(function)
}

/// Whether `function` is fenced at the requested level. `host` mode (`full ==
/// false`) adds no fence nodes.
#[must_use]
pub fn fences(full: bool, function: &str) -> bool {
    full && is_collective(function)
}

/// A refusal or a counter fault in the fence path. Every variant is a
/// `Determinism.` boot refusal rather than a degraded fallback.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FenceError {
    /// A rank index outside the world.
    #[error("rank {rank} is outside the four-rank world")]
    Rank { rank: usize },
    /// A peer's published counter address is zero, so it was never mapped.
    #[error("peer {rank} has no published counter address")]
    Unmapped { rank: usize },
    /// A rank's monotonic counter cannot advance.
    #[error("fence counter for rank {rank} overflowed")]
    Overflow { rank: usize },
    /// A node's catalog index has no row.
    #[error("graph record {record} has no catalog row")]
    UnknownCatalog { record: usize },
    /// A cross-rank collective outside the departure fence's allow-list.
    #[error(
        "graph record {record}: the collective {function} has no departure fence; \
         the fence handles OneshotLaunch, TwoShotBf16Launch, AllGatherHeadsLaunch and \
         ClusterMhcAllReducePostYNorm"
    )]
    UnfencedCollective { record: usize, function: String },
}

/// The fence kernel's argument block: the four counter addresses, this rank,
/// and the spin bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FenceAbi {
    peers: [u64; WORLD],
    rank: u32,
}

impl FenceAbi {
    /// Build the block from the four published counter VAs and this rank.
    ///
    /// A rank outside the world is [`FenceError::Rank`]; a zero VA is
    /// [`FenceError::Unmapped`] naming the peer slot that was not published.
    pub fn new(peers: [u64; WORLD], rank: usize) -> Result<Self, FenceError> {
        if rank >= WORLD {
            return Err(FenceError::Rank { rank });
        }
        if let Some(peer) = peers.iter().position(|&va| va == 0) {
            return Err(FenceError::Unmapped { rank: peer });
        }
        Ok(Self {
            peers,
            #[allow(clippy::cast_possible_truncation)]
            rank: rank as u32,
        })
    }

    /// The four counter VAs in rank order.
    #[must_use]
    pub fn peers(&self) -> [u64; WORLD] {
        self.peers
    }

    /// This rank's index.
    #[must_use]
    pub fn rank(&self) -> u32 {
        self.rank
    }

    /// The kernel arguments in declaration order: four little-endian `u64`
    /// addresses, the little-endian `u32` rank, then the little-endian `u64`
    /// spin bound.
    #[must_use]
    pub fn args(&self) -> Vec<Vec<u8>> {
        let mut args = Vec::with_capacity(WORLD + 2);
        for peer in self.peers {
            args.push(peer.to_le_bytes().to_vec());
        }
        args.push(self.rank.to_le_bytes().to_vec());
        args.push(SPIN_LIMIT_CYCLES.to_le_bytes().to_vec());
        args
    }
}

/// The fence state machine: one monotonic counter per rank, never reset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DepartureFence {
    counters: [u64; WORLD],
}

impl DepartureFence {
    /// A fence whose ranks have never arrived.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            counters: [0; WORLD],
        }
    }

    /// Seed the counters directly. Test-only seeding through the public API;
    /// no validation is performed.
    #[must_use]
    pub const fn with_counters(counters: [u64; WORLD]) -> Self {
        Self { counters }
    }

    /// Every rank's current counter.
    #[must_use]
    pub const fn counters(&self) -> [u64; WORLD] {
        self.counters
    }

    /// One rank's current counter.
    pub fn counter(&self, rank: usize) -> Result<u64, FenceError> {
        self.counters
            .get(rank)
            .copied()
            .ok_or(FenceError::Rank { rank })
    }

    /// `target = ++counter[rank]`. The target is unique to this barrier
    /// instance, which is why the protocol needs no sequence number.
    pub fn arrive(&mut self, rank: usize) -> Result<u64, FenceError> {
        let counter = self
            .counters
            .get_mut(rank)
            .ok_or(FenceError::Rank { rank })?;
        *counter = counter
            .checked_add(1)
            .ok_or(FenceError::Overflow { rank })?;
        Ok(*counter)
    }

    /// A rank may pass once every counter reached its target. Its own counter
    /// is exactly the target, so including it is a no-op.
    #[must_use]
    pub fn reached(&self, target: u64) -> bool {
        self.counters.iter().all(|&counter| counter >= target)
    }
}

/// The fence sites of one graph, in the builder's non-edge record ordinal
/// space. Edges are skipped without consuming an ordinal.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FencePlan {
    sites: Vec<usize>,
}

impl FencePlan {
    /// Name every collective site in `graph`.
    ///
    /// `full == false` returns an empty plan without scanning. With `full ==
    /// true`, every `Record::Node` whose catalog row is missing is
    /// [`FenceError::UnknownCatalog`] naming the node's non-edge ordinal; a
    /// collective's site is that ordinal. A cross-rank collective outside the
    /// allow-list is [`FenceError::UnfencedCollective`]: a `full` build refuses
    /// a graph it cannot prove fenced.
    pub fn build(graph: &Graph, catalog: &[CatalogRow], full: bool) -> Result<Self, FenceError> {
        if !full {
            return Ok(Self::default());
        }
        let mut sites = Vec::new();
        let mut refusal = None;
        visit_nodes(graph, catalog, |ordinal, row| {
            if is_collective(&row.function) {
                sites.push(ordinal);
            } else if refusal.is_none() && is_unfenced_collective(&row.function) {
                refusal = Some(FenceError::UnfencedCollective {
                    record: ordinal,
                    function: row.function.clone(),
                });
            }
        })?;
        match refusal {
            Some(error) => Err(error),
            None => Ok(Self { sites }),
        }
    }

    /// Drop `record` from the plan.
    ///
    /// The graph builder uses this for the hot `AllGatherHeadsLaunch` that the
    /// fast logits gather replaces: the record no longer holds the signed
    /// kernel, and the replacement chain's rendezvous is that record's barrier.
    /// The package's other `AllGatherHeadsLaunch`, the tail sampling broadcast,
    /// stays a site and gets its departure fence.
    #[must_use]
    pub fn without(mut self, record: usize) -> Self {
        self.sites.retain(|site| *site != record);
        self
    }

    /// The collective sites, in record order.
    #[must_use]
    pub fn sites(&self) -> &[usize] {
        &self.sites
    }

    /// How many fence nodes the plan inserts.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sites.len()
    }

    /// Whether the plan inserts no fence nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    /// Whether the non-edge record `record` is a fence site.
    #[must_use]
    pub fn contains(&self, record: usize) -> bool {
        self.sites.binary_search(&record).is_ok()
    }
}

/// Visit every `Record::Node` with the non-edge ordinal the graph builder and
/// the fence plan use. `Record::Edge` is skipped without consuming an ordinal;
/// every other record consumes one.
fn visit_nodes(
    graph: &Graph,
    catalog: &[CatalogRow],
    mut visit: impl FnMut(usize, &CatalogRow),
) -> Result<(), FenceError> {
    let mut ordinal = 0usize;
    for record in &graph.records {
        if matches!(record, Record::Edge(_)) {
            continue;
        }
        if let Record::Node(node) = record {
            let row = catalog
                .get(usize::try_from(node.catalog).unwrap_or(usize::MAX))
                .ok_or(FenceError::UnknownCatalog { record: ordinal })?;
            visit(ordinal, row);
        }
        ordinal += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_are_four_addresses_then_rank_and_spin_limit() {
        let peers = [0x1000, 0x2000, 0x3000, 0x4000];
        let abi = FenceAbi::new(peers, 2).expect("rank 2 of four with mapped peers");
        let args = abi.args();

        assert_eq!(args.len(), 6);
        let widths: Vec<usize> = args.iter().map(Vec::len).collect();
        assert_eq!(widths, vec![8, 8, 8, 8, 4, 8]);
        for (arg, peer) in args.iter().zip(peers) {
            assert_eq!(arg, &peer.to_le_bytes());
        }
        assert_eq!(args[4], 2u32.to_le_bytes());
        assert_eq!(args[5], SPIN_LIMIT_CYCLES.to_le_bytes());
        assert_eq!(abi.peers(), peers);
        assert_eq!(abi.rank(), 2);

        assert_eq!(
            FenceAbi::new(peers, WORLD),
            Err(FenceError::Rank { rank: WORLD })
        );
        assert_eq!(
            FenceAbi::new([0x1000, 0, 0x3000, 0x4000], 0),
            Err(FenceError::Unmapped { rank: 1 })
        );
    }

    #[test]
    fn fence_plan_contains_binary_search_matches_linear_scan() {
        let catalog = vec![
            CatalogRow {
                module: "m0".into(),
                function: "gemm".into(),
                kinds: Vec::new(),
                attrs: Vec::new(),
            },
            CatalogRow {
                module: "m0".into(),
                function: "OneshotLaunch".into(),
                kinds: Vec::new(),
                attrs: Vec::new(),
            },
        ];
        let empty = FencePlan::build(&Graph { records: vec![] }, &catalog, true).unwrap();
        assert!(!empty.contains(0));

        let mut records = Vec::new();
        for i in 0..64usize {
            let cat = u64::from(matches!(i, 0 | 3 | 17 | 31 | 32 | 63));
            records.push(Record::Node(crate::graph::Node {
                catalog: cat,
                grid: [1, 1, 1],
                block: [1, 1, 1],
                shared: 0,
                args: Vec::new(),
                slots: Vec::new(),
            }));
        }
        let plan = FencePlan::build(&Graph { records }, &catalog, true).unwrap();
        let trimmed = plan.clone().without(0).without(31).without(63);
        for candidate in [&plan, &trimmed] {
            for r in 0..70usize {
                assert_eq!(
                    candidate.contains(r),
                    candidate.sites().contains(&r),
                    "contains mismatch at record {r}"
                );
            }
        }
    }
}
