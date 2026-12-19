//! Boot-indexed device/mapped-host buffer layout for Prompt+Self SA tail
//! extension (`sa_extension_drafts`, `sa_extension_lengths`,
//! `speculative_prefix_limits`, and mapped-host `packed_grammar_drafts`).

use ember_core::manifest::SchedulerBuffer;

/// Validated boot-time virtual addresses and extents for two-phase split
/// SA tail extension staging (`PreparedSplitVerifyRound`).
///
/// Populated on [`super::StagingIndex`] only when every required buffer is
/// declared as contiguous `int32` with consistent batch/depth geometry and
/// `packed_grammar_drafts` resides inside a single mapped host allocation.
/// Legacy packages without SA buffers leave this `None` (zero hot-path cost).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SaExtensionBuffers {
    /// Device VA of `sa_extension_drafts: int32[max_batch, ext_depth]`.
    pub(crate) drafts_va: u64,
    /// Device VA of `sa_extension_lengths: int32[max_batch]`.
    pub(crate) lengths_va: u64,
    /// Device VA of `speculative_prefix_limits: int32[>=max_batch]`.
    pub(crate) prefix_limits_va: u64,
    /// Mapped-host VA of `packed_grammar_drafts: int32[max_batch, prop_depth]`.
    pub(crate) packed_drafts_va: u64,
    /// Maximum compact submission rows supported by all four buffers.
    pub(crate) max_batch: usize,
    /// Learned DSpark draft depth published by Phase-1 `packed-proposal`.
    pub(crate) prop_depth: usize,
    /// Host-staged deterministic SA tail depth consumed by Phase-2 `packed-verify`.
    pub(crate) ext_depth: usize,
}

fn is_contiguous_int32(buf: &SchedulerBuffer, expected_shape: &[u64]) -> bool {
    if buf.dtype != "int32"
        || buf.shape != expected_shape
        || buf.layout.len() != expected_shape.len()
    {
        return false;
    }
    let mut stride_acc = 1u64;
    for (&len, &stride) in expected_shape.iter().zip(buf.layout.iter()).rev() {
        if len == 0 || stride != stride_acc {
            return false;
        }
        let Some(next) = stride_acc.checked_mul(len) else {
            return false;
        };
        stride_acc = next;
    }
    stride_acc
        .checked_mul(4)
        .is_some_and(|min_bytes| buf.capacity >= min_bytes)
}

/// Resolve and validate the optional SA extension buffer tuple from the
/// package's scheduler directory and mapped load plan.
pub(crate) fn index_sa_extension_buffers(
    plan: &ember_core::LoadPlan,
    dir: &ember_core::Directory,
    packed_grammar_drafts: Option<&std::ops::Range<u64>>,
    resolve_va: impl Fn(&str) -> Option<u64>,
) -> Option<SaExtensionBuffers> {
    let sched = dir.scheduler.as_ref()?;
    let find_unique = |name: &str| -> Option<&SchedulerBuffer> {
        let mut it = sched.buffers.iter().filter(|b| b.name == name);
        let first = it.next()?;
        if it.next().is_some() {
            return None;
        }
        Some(first)
    };
    let sa_drafts = find_unique("sa_extension_drafts")?;
    let sa_lengths = find_unique("sa_extension_lengths")?;
    let packed_drafts = find_unique("packed_grammar_drafts")?;
    let prefix_limits = find_unique(ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER)?;

    let &[sa_batch, ext_depth_u64] = sa_drafts.shape.as_slice() else {
        return None;
    };
    let &[len_batch] = sa_lengths.shape.as_slice() else {
        return None;
    };
    let &[pd_batch, prop_depth_u64] = packed_drafts.shape.as_slice() else {
        return None;
    };
    let &[pl_slots] = prefix_limits.shape.as_slice() else {
        return None;
    };
    if sa_batch == 0
        || ext_depth_u64 == 0
        || prop_depth_u64 == 0
        || len_batch < sa_batch
        || pd_batch < sa_batch
        || pl_slots < sa_batch
    {
        return None;
    }
    if !is_contiguous_int32(sa_drafts, &[sa_batch, ext_depth_u64])
        || !is_contiguous_int32(sa_lengths, &[len_batch])
        || !is_contiguous_int32(packed_drafts, &[pd_batch, prop_depth_u64])
        || !is_contiguous_int32(prefix_limits, &[pl_slots])
    {
        return None;
    }

    let drafts_va = resolve_va("sa_extension_drafts")?;
    let lengths_va = resolve_va("sa_extension_lengths")?;
    let prefix_limits_va = resolve_va(ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER)?;
    let packed_drafts_va = resolve_va("packed_grammar_drafts")?;

    // Require `packed_grammar_drafts` to sit inside one mapped-host plane and
    // require device-allocated `sa_extension_drafts`, `sa_extension_lengths`,
    // and `speculative_prefix_limits`.
    let pd_bytes = pd_batch.checked_mul(prop_depth_u64)?.checked_mul(4)?;
    let plane = packed_grammar_drafts?;
    if packed_drafts_va < plane.start
        || packed_drafts_va
            .checked_add(pd_bytes)
            .is_none_or(|end| end > plane.end)
    {
        return None;
    }
    let sa_drafts_bytes = sa_batch.checked_mul(ext_depth_u64)?.checked_mul(4)?;
    let sa_lengths_bytes = len_batch.checked_mul(4)?;
    let prefix_limits_bytes = pl_slots.checked_mul(4)?;
    let is_device_range = |va: u64, bytes: u64| -> bool {
        va != 0
            && plan.allocations.iter().any(|a| {
                !a.is_mapped_host()
                    && a.va != 0
                    && va >= a.va
                    && va
                        .checked_add(bytes)
                        .is_some_and(|end| a.va.checked_add(a.size).is_some_and(|hi| end <= hi))
            })
    };
    if !is_device_range(drafts_va, sa_drafts_bytes)
        || !is_device_range(lengths_va, sa_lengths_bytes)
        || !is_device_range(prefix_limits_va, prefix_limits_bytes)
    {
        return None;
    }

    let max_batch = usize::try_from(sa_batch).ok()?;
    let prop_depth = usize::try_from(prop_depth_u64).ok()?;
    let ext_depth = usize::try_from(ext_depth_u64).ok()?;
    Some(SaExtensionBuffers {
        drafts_va,
        lengths_va,
        prefix_limits_va,
        packed_drafts_va,
        max_batch,
        prop_depth,
        ext_depth,
    })
}
