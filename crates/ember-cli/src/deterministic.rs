//!
//!
//! The protocol state machine is [`ember_core::deterministic::fence`], the same
//! type the CPU model check drives. This module only owns the driver-facing
//! half: the peer-mapped page, the PTX image, the six-argument ABI and the
//! graph-site plan. A failure to publish, load or fence is a `Determinism.`
//! boot error; unlike the fast logits gather there is no package fallback,
//! because a three-rank fence is not a fence.

use anyhow::Context;
use ember_core::deterministic::fence::{FenceAbi, FencePlan};
pub(crate) use ember_core::deterministic::fence::{BUFFER_BYTES, KERNEL, MODULE, WORLD};
use ember_core::deterministic::moe::MoePlan;
use ember_core::{CatalogRow, Graph};

const PTX: &str = include_str!("deterministic_fence.ptx");

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Level {
    Host,
    Full,
}

impl Level {
    /// Whether this level adds the kernel rules.
    #[must_use]
    pub(crate) fn is_full(self) -> bool {
        matches!(self, Self::Full)
    }
}

#[must_use]
pub(crate) fn is_full(level: Option<Level>) -> bool {
    level.is_some_and(Level::is_full)
}

/// One rank's departure counter and the four published VAs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FenceBuffer {
    /// This rank's own counter, at its own VA.
    pub(crate) local: u64,
    abi: FenceAbi,
}

impl FenceBuffer {
    /// The fence node's arguments, in the PTX parameter order.
    #[must_use]
    pub(crate) fn args(&self) -> Vec<Vec<u8>> {
        self.abi.args()
    }

    /// This rank's index.
    #[must_use]
    pub(crate) fn rank(&self) -> u32 {
        self.abi.rank()
    }
}

/// Allocate this rank's counter, zero it and publish its VA to the world.
///
/// Every rank maps its own page and grants its peers access, exactly as the
/// logits gather does (`logits_gather::allocate`); the boot rendezvous is a
/// dedicated `RankWorld` table so the gather's publication cannot be
/// overwritten. Any failure is a `Determinism.` boot error: a rank that cannot
/// publish would leave the other three spinning.
pub(crate) fn allocate(
    cuda: &ember_cuda::Cuda,
    world: &crate::rank_group::RankWorld,
    rank: usize,
) -> anyhow::Result<FenceBuffer> {
    if world.degree() != WORLD {
        anyhow::bail!(
            "Determinism. the departure fence needs a {WORLD}-rank world; this world has {} rank(s)",
            world.degree()
        );
    }
    let granularity = cuda
        .granularity()
        .context("Determinism. the departure fence could not read the allocation granularity")?
        as u64;
    let size = BUFFER_BYTES.div_ceil(granularity) * granularity;
    let va = cuda
        .reserve(size, 0)
        .context("Determinism. the departure-fence counter page was not reserved")?;
    cuda.map_at(va, size)
        .context("Determinism. the departure-fence counter page was not mapped")?;
    cuda.memset_d8(va, 0, BUFFER_BYTES as usize)
        .context("Determinism. the departure-fence counter page was not zeroed")?;
    // `cuMemsetD8_v2` is synchronous: the zero is a fact before this returns,
    // so no stream sync is needed and no rank can build a graph on a torn page.
    let table = world
        .publish_fence_buffer(rank, Some((va, size)))
        .context("Determinism. the departure-fence counter page was not published")?
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Determinism. a rank did not publish its departure-fence counter; \
                 full needs all {WORLD} ranks"
            )
        })?;
    if table.len() != WORLD {
        anyhow::bail!(
            "Determinism. the departure fence published {} rank counter(s), not {WORLD}",
            table.len()
        );
    }
    let mut peers = [0u64; WORLD];
    for (slot, (peer_va, peer_size)) in peers.iter_mut().zip(table.iter()) {
        if *peer_size != size {
            anyhow::bail!(
                "Determinism. a departure-fence counter is {peer_size} B, this rank mapped {size} B"
            );
        }
        *slot = *peer_va;
    }
    let abi =
        FenceAbi::new(peers, rank).map_err(|error| anyhow::anyhow!("Determinism. {error}"))?;
    Ok(FenceBuffer { local: va, abi })
}

/// The kernel image with the NUL terminator `cuModuleLoadData` expects.
#[must_use]
pub(crate) fn image() -> Vec<u8> {
    let mut bytes = PTX.as_bytes().to_vec();
    bytes.push(0);
    bytes
}

/// Load the fence module once, at boot, before the rank commit barrier.
///
/// A lazy load in the graph builder could be swallowed by the ladder's
/// rollback path; `full` has no package fallback, so the module must exist
/// before any request can reach a graph.
pub(crate) fn load(cuda: &ember_cuda::Cuda) -> anyhow::Result<ember_cuda::Module> {
    cuda.load_module(&image()).map_err(|error| {
        anyhow::anyhow!("Determinism. the departure-fence module did not load: {error}")
    })
}

/// Resolve the fence entry point from the session's module table.
pub(crate) fn kernel(s: &crate::Session) -> anyhow::Result<ember_cuda::Function> {
    let module = s
        .modules
        .get(MODULE)
        .ok_or_else(|| anyhow::anyhow!("Determinism. the departure-fence module is not loaded"))?;
    s.cuda.function(module, KERNEL).map_err(|error| {
        anyhow::anyhow!("Determinism. the departure-fence entry did not resolve: {error}")
    })
}

/// The fence sites of one graph. `None` and `host` add no node.
///
/// `full` also refuses a cross-rank collective outside the allow-list
/// (`FenceError::UnfencedCollective`); the caller drops the record the fast
/// logits gather replaces with [`FencePlan::without`].
pub(crate) fn plan(
    graph: &Graph,
    catalog: &[CatalogRow],
    level: Option<Level>,
) -> anyhow::Result<FencePlan> {
    FencePlan::build(graph, catalog, is_full(level))
        .map_err(|error| anyhow::anyhow!("Determinism. {error}"))
}

///
/// `full` proves every `W4A8MaterializedPhase2Kernel` node atom-free: the
/// dynamic signature every prefill graph of this package binds accumulates
/// with `REDG.E.ADD.BF16x2`, and the two-pass substitute is not built, so the
/// classification refuses it instead of launching order-dependent arithmetic
/// under the determinism flag.
pub(crate) fn moe(
    graph: &Graph,
    catalog: &[CatalogRow],
    level: Option<Level>,
) -> anyhow::Result<MoePlan> {
    MoePlan::build(graph, catalog, is_full(level))
        .map_err(|error| anyhow::anyhow!("Determinism. {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::deterministic::fence::{
        fences, is_collective, is_cross_rank_collective, is_unfenced_collective, SPIN_LIMIT_CYCLES,
    };
    use ember_core::graph::{Edge, Node, Record};

    const ONESHOT: &str = "kernel_cutlass_kernel_b12xcommpcie_oneshot_cute_OneshotLaunch_\
object_at__ptri64gmem_ptri64gmem_ptri32gmemalign16_ptri32gmemalign16________0";
    const TWOSHOT: &str = "kernel_cutlass_kernel_b12xcommpcie_twoshot_bf16_cute_\
TwoShotBf16Launch_object_at__ptri32gmemalign16_ptri32gmemalign16_ptri32gmemalign16_\
ptri32gmemalign16_ptri32gmemalign16_ptri32gmemalign_0";
    const ALLGATHER: &str = "kernel_cutlass_kernel_b12xcommpcie_dcp_a2a_cute_\
AllGatherHeadsLaunch_object_at__ptri32gmem_ptri32gmem_ptri8gmemalign16_\
ptri8gmemalign16_ptri8gmemalign16_ptri8gmemalign16_ptri8gmemalign16__0";
    const ALLREDUCE: &str =
        "kernel_cutlass_kernel_b12xcommpcie_AllReduceLaunch_object_at__ptri32gmem";
    const DMA_FLAG: &str = "kernel_cutlass_kernel_b12xcommpcie_dma_kernels_FlagLaunch_\
object_at__tensorptri32gmemo10_tensorptri32gmemo10_0";
    const DMA_ADD: &str = "kernel_cutlass_kernel_b12xcommpcie_dma_kernels_AddLaunch_\
object_at__tensorptrbf16gmemalign16o10_tensorptrbf16gmemalign16o10_\
tensorptrbf16gmemalign16o10_cutlasscutecore_Pointerobjectatutla_0";
    const PLAIN: &str = "kernel_helios_gemv_vec_t64_kernel";
    const FUSED_MHC: &str = "kernel_cutlass_kernel_b12xnormmhc_split_laggedClusterMhcAllReduce\
PostYNorm_object_at__ptrui64gmemalign8_ptrui64gmemalign8_ptrbf16gmemalign16_0";
    const MHC_POST: &str = "kernel_cutlass_kernel_b12xnormmhc_split_laggedClusterMhcPostYNorm_\
object_at__ptrbf16gmemalign16_ptrbf16gmemalign16_0";

    fn catalog(function: &str) -> CatalogRow {
        CatalogRow {
            module: "module-153".into(),
            function: function.into(),
            kinds: Vec::new(),
            attrs: Vec::new(),
        }
    }

    fn node(catalog: u64) -> Record {
        Record::Node(Node {
            catalog,
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared: 0,
            args: Vec::new(),
            slots: Vec::new(),
        })
    }

    fn graph() -> Graph {
        Graph {
            records: vec![
                node(0),
                node(1),
                node(2),
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [0; 8],
                }),
                Record::Edge(Edge {
                    from: 1,
                    to: 2,
                    tag: [0; 8],
                }),
            ],
        }
    }

    #[test]
    fn only_full_fences_and_only_after_collectives() {
        assert!(is_collective(ONESHOT));
        assert!(is_collective(TWOSHOT));
        assert!(is_collective(ALLGATHER));
        assert!(!is_collective(ALLREDUCE));
        assert!(!is_collective(DMA_FLAG));
        assert!(!is_collective(DMA_ADD));
        assert!(!is_collective(PLAIN));
        assert!(!is_unfenced_collective(ONESHOT));
        assert!(!is_unfenced_collective(TWOSHOT));
        assert!(!is_unfenced_collective(ALLGATHER));
        assert!(is_cross_rank_collective(ALLREDUCE));
        assert!(is_unfenced_collective(ALLREDUCE));
        assert!(is_unfenced_collective(DMA_FLAG));
        assert!(is_unfenced_collective(DMA_ADD));
        assert!(!fences(false, ONESHOT));
        assert!(fences(true, ONESHOT));
        assert!(fences(true, TWOSHOT));
        assert!(fences(true, ALLGATHER));
        assert!(!fences(true, DMA_FLAG));
        assert!(!fences(true, DMA_ADD));
        assert!(!fences(true, PLAIN));
    }

    #[test]
    fn the_default_and_host_levels_plan_no_site() {
        let rows = [catalog(ONESHOT), catalog(TWOSHOT), catalog(PLAIN)];
        assert!(plan(&graph(), &rows, None).expect("default").is_empty());
        assert!(plan(&graph(), &rows, Some(Level::Host))
            .expect("host")
            .is_empty());
    }

    #[test]
    fn full_marks_the_three_collective_records() {
        let rows = [catalog(ONESHOT), catalog(TWOSHOT), catalog(ALLGATHER)];
        let plan = plan(&graph(), &rows, Some(Level::Full)).expect("full");
        assert_eq!(plan.sites(), &[0, 1, 2]);
        assert_eq!(plan.len(), 3);
    }

    #[test]
    fn full_plans_eighty_six_sites_for_a_decode1_shaped_graph() {
        let mut rows = vec![catalog(ONESHOT); 85];
        rows.push(catalog(ALLGATHER)); // the hot logits gather
        rows.push(catalog(ALLGATHER)); // the tail sampling broadcast
        let graph = Graph {
            records: (0..rows.len() as u64).map(node).collect(),
        };
        let plan = plan(&graph, &rows, Some(Level::Full))
            .expect("85 OneshotLaunch + 2 AllGatherHeadsLaunch are all fenced");
        assert_eq!(plan.len(), 87, "85 Oneshot + both gathers are built sites");
        let plan = plan.without(85);
        assert_eq!(plan.len(), 86, "decode1's post-drop plan");
        assert_eq!(plan.sites().last(), Some(&86));
    }

    #[test]
    fn full_fences_the_sampling_broadcast_and_skips_the_replaced_hot_gather() {
        let rows = [catalog(ALLGATHER)];
        let graph = Graph {
            records: vec![node(0), node(0)],
        };
        let plan = plan(&graph, &rows, Some(Level::Full))
            .expect("both AllGatherHeadsLaunch nodes are fence sites in full");
        assert_eq!(plan.sites(), &[0, 1]);
        let plan = plan.without(0);
        assert_eq!(
            plan.sites(),
            &[1],
            "record 0 is replaced by the fast chain; record 1 is the tail sampling broadcast"
        );
        assert_eq!(plan.len(), 1);
    }

    #[test]
    fn full_refuses_a_collective_outside_the_allow_list() {
        let rows = [catalog(ALLREDUCE)];
        let graph = Graph {
            records: vec![node(0)],
        };
        let error = plan(&graph, &rows, Some(Level::Full))
            .expect_err("a cross-rank collective with no fence must refuse");
        assert!(error.to_string().contains("AllReduceLaunch"), "{error}");
        assert!(error.to_string().contains("record 0"), "{error}");
        assert!(
            is_unfenced_collective(ALLREDUCE),
            "the scan must classify the refusal"
        );
    }

    #[test]
    fn full_refuses_the_payloads_pcie_dma_collectives() {
        let rows = [catalog(DMA_FLAG), catalog(DMA_ADD)];
        let graph = Graph {
            records: vec![node(0), node(1)],
        };
        let error = plan(&graph, &rows, Some(Level::Full))
            .expect_err("the PCIe DMA pair has no departure fence");
        assert!(error.to_string().contains("FlagLaunch"), "{error}");
        assert!(error.to_string().contains("record 0"), "{error}");
        assert!(error.to_string().contains("no departure fence"), "{error}");
        assert!(
            plan(&graph, &rows, None).expect("default").is_empty(),
            "below full the DMA pair is not scanned"
        );
    }

    #[test]
    fn full_fences_the_fused_mhc_allreduce_like_the_oneshot_it_replaces() {
        assert!(is_collective(FUSED_MHC));
        assert!(is_cross_rank_collective(FUSED_MHC));
        assert!(!is_unfenced_collective(FUSED_MHC));
        assert!(fences(true, FUSED_MHC));
        assert!(!fences(false, FUSED_MHC));
        assert!(
            !is_cross_rank_collective(MHC_POST),
            "the unfused norm is rank-local"
        );

        let rows = [catalog(FUSED_MHC), catalog(ONESHOT), catalog(MHC_POST)];
        let fenced = plan(&graph(), &rows, Some(Level::Full))
            .expect("the fused mHC all-reduce has the oneshot's departure fence");
        assert_eq!(fenced.sites(), &[0, 1], "both collectives, not the norm");
        assert!(plan(&graph(), &rows, None).expect("default").is_empty());
    }

    #[test]
    fn an_unknown_catalog_row_refuses() {
        let rows = [catalog(ONESHOT)];
        let error = plan(&graph(), &rows, Some(Level::Full)).expect_err("must refuse");
        assert!(error.to_string().contains("record 1"), "{error}");
    }

    #[test]
    fn the_fence_args_are_four_vas_rank_and_spin_limit() {
        let buffer = FenceBuffer {
            local: 0x4000,
            abi: FenceAbi::new([0x1000, 0x2000, 0x3000, 0x4000], 2).expect("abi"),
        };
        assert_eq!(buffer.local, 0x4000);
        assert_eq!(buffer.rank(), 2);
        let args = buffer.args();
        assert_eq!(args.len(), 6);
        assert_eq!(args[0], 0x1000u64.to_le_bytes());
        assert_eq!(args[3], 0x4000u64.to_le_bytes());
        assert_eq!(args[4], 2u32.to_le_bytes());
        assert_eq!(args[5], SPIN_LIMIT_CYCLES.to_le_bytes());
    }

    #[test]
    fn the_committed_ptx_is_system_scope_and_bounded() {
        let image = String::from_utf8(image()).expect("PTX is text");
        assert!(image.contains(".visible .entry ember_deterministic_departure"));
        assert!(
            image.contains("atom.add.acq_rel.sys.u64"),
            "the arrive is a system-scope release"
        );
        assert!(
            image.contains("ld.acquire.sys.b64"),
            "the poll is a system-scope acquire"
        );
        assert!(image.contains("nanosleep"));
        assert!(image.contains("trap;"));
    }
    #[test]
    fn moe_is_unchecked_below_full_and_proves_clean_variants() {
        const CLEAN: &str = "kernel_cutlass_kernel_b12xmoe_sharedkernelsw4a8_phase2\
W4A8MaterializedPhase2Kernel_object_at__tensorptri32gmemalign16o9901_\
tensorptri32gmemalign16o1415577601_tensorptri32gmemalign16o88473_2";
        const DYNAMIC: &str = "kernel_cutlass_kernel_b12xmoe_sharedkernelsw4a8_phase2\
W4A8MaterializedPhase2Kernel_object_at__tensorptri32gmemalign16o1_\
tensorptri32gmemalign16o1415577601_tensorptri32gmemalign16o88473601_2";

        let rows = [catalog(CLEAN)];
        let graph = Graph {
            records: vec![node(0)],
        };
        assert!(moe(&graph, &rows, None).expect("default").is_empty());
        assert!(moe(&graph, &rows, Some(Level::Host))
            .expect("host")
            .is_empty());
        let plan = moe(&graph, &rows, Some(Level::Full)).expect("decode1 is proven clean");
        assert_eq!(plan.nodes(), 1);
        assert_eq!(plan.summary(), "1 node(s) proven clean (o9901)");

        let rows = [catalog(DYNAMIC)];
        let error = moe(&graph, &rows, Some(Level::Full))
            .expect_err("the dynamic phase-2 signature must refuse under full");
        let text = error.to_string();
        assert!(text.starts_with("Determinism."), "{text}");
        assert!(text.contains("REDG.E.ADD.BF16x2"), "{text}");
        assert!(text.contains("two-pass substitute is not built"), "{text}");
    }
}
