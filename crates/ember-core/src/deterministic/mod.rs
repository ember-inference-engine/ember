//! CPU model of deterministic kernel execution.
//!
//! `--deterministic=full` adds kernel rules to the host half that already pins
//! request order, waves and the boot fence. This module is the half a CPU can
//! own without a CUDA context: the collective departure fence's counter state
//! machine, its argument block, and the graph plan that names every fence site.
//!

pub mod fence;
pub mod moe;

pub use fence::{
    DepartureFence, FenceAbi, FenceError, FencePlan, BUFFER_BYTES, KERNEL, MODULE,
    SPIN_LIMIT_CYCLES, WORLD,
};
pub use moe::{MoeError, MoePlan, Phase2Variant, PHASE2, PROVEN_CLEAN};
