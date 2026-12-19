//! Deterministic kernel mode: the CPU-visible half of D2.
//!
//! `--deterministic=full` adds kernel rules to the host half that already pins
//! request order, waves and the boot fence. This module is the half a CPU can
//! own without a CUDA context: the collective departure fence's counter state
//! machine, its argument block, and the graph plan that names every fence site
//! (`docs/498-deterministic-kernel-mode.md` §3.2).
//!
//! The fence is the amended one: one monotonic counter per rank, never reset.
//! A barrier instance is identified by the counter value a rank bumps to, so
//! the cached graph's ordinal — which restarts at 0 on every launch — is never
//! part of the protocol. The two-slot design in the withdrawn first draft is
//! kept only as the negative control in
//! `tests/deterministic_fence_model.rs`.

pub mod fence;
pub mod moe;

pub use fence::{
    DepartureFence, FenceAbi, FenceError, FencePlan, BUFFER_BYTES, KERNEL, MODULE,
    SPIN_LIMIT_CYCLES, WORLD,
};
pub use moe::{MoeError, MoePlan, Phase2Variant, PHASE2, PROVEN_CLEAN};
