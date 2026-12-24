//! Canonical 6-plane `CsfBlockPayload.storage` layout, validation, and
//! `page_bases` rebasing for online P2P CSF shadow-expert swaps
//! (`david/ember#2641 c146354`, `c146361`).
//!
//! Each CSF-compressed expert blockscale tensor (`nvfp4_csf.{first,second}.scales.storage`)
//! is a single contiguous `uint8` buffer containing a `1024 B` header (`[0..8)` holds
//! little-endian `u64` `values_offset`) followed by 6 16-byte-aligned planar regions
//! indexed by `slot ∈ [0, S)` where `S = (local_experts + K_l) * sections`
//! (`sections = 2` for W13 `first`, `sections = 1` for W2 `second`):
//!
//! 1. `bases`: `u8[S, rows]`
//! 2. `codes`: `u8[S, rows * cols / 8]`
//! 3. `page_bases`: `u32[S, pages]` where `pages = ceil(groups / 32)` and every
//!    `uint32` stores an **absolute** record index `slot * C + local_page_first`
//! 4. `offsets`: `u16[S, groups + pages]`
//! 5. `source_records` (positions): `u16[S, C]` (`2 * S * C` bytes)
//! 6. `record_values`: `u8[S, C]` (`S * C` bytes, beginning at `values_offset`)
//!
//! Swapping logical expert `src_e` into shadow slot `dst_e` therefore requires
//! copying all 6 slices of length `sections * plane_seg_bytes` AND rebasing
//! every `uint32` in the copied `dst_e` `page_bases` slice (`184 B` W13 /
//! `92 B` W2 on DSV4.1) by `delta = (dst_e - src_e) * sections * C`.

use anyhow::{bail, ensure, Result};

/// Fixed binary header size at the front of `CsfBlockPayload.storage`.
pub(crate) const CSF_HEADER_BYTES: usize = 1024;
/// Byte alignment of every planar sub-region and total buffer length.
pub(crate) const CSF_ALIGN: usize = 16;
/// Scale matrix elements per CSF group (`2304 * 160 / 512 = 720`, `5120 * 72 / 512 = 720`).
pub(crate) const CSF_GROUP_ELEMS: usize = 512;
/// Groups per CSF page (`ceil(720 / 32) = 23`).
pub(crate) const CSF_GROUPS_PER_PAGE: usize = 32;
/// Minimum and alignment modulus of per-slot `record_capacity` (`C`).
pub(crate) const CSF_RECORD_CAPACITY_ALIGN: usize = 16;

/// Projection identity of a named CSF scale storage buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum CsfProjection {
    /// FC1 / gate+up (`nvfp4_csf.first.scales.storage`, `sections = 2`).
    W13,
    /// FC2 / down (`nvfp4_csf.second.scales.storage`, `sections = 1`).
    W2,
}

impl CsfProjection {
    #[must_use]
    pub(crate) const fn sections(self) -> usize {
        match self {
            Self::W13 => 2,
            Self::W2 => 1,
        }
    }

    /// Match the canonical named CSF scale storage paths exported in
    /// `RankPlan.tensors` (`nvfp4_csf.{first,second}.scales.storage` or
    /// `mxfp4_csf.{first,second}.scales.storage`). All other `csf` tensors
    /// (including scratch `active` buffers or legacy `*_csf_payload`) return `None`.
    #[must_use]
    pub(crate) fn parse_field(field: &str) -> Option<Self> {
        let lower = field.to_ascii_lowercase();
        let tail = lower
            .strip_suffix(".scales.storage")
            .filter(|prefix| prefix.contains("nvfp4_csf.") || prefix.contains("mxfp4_csf."))?;
        if tail.ends_with(".first") || tail == "first" {
            Some(Self::W13)
        } else if tail.ends_with(".second") || tail == "second" {
            Some(Self::W2)
        } else {
            None
        }
    }
}

#[inline]
fn align_up(value: usize, align: usize) -> Option<usize> {
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}

/// Verified byte offsets and per-logical-expert slice widths for one
/// `CsfBlockPayload.storage` buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CsfStorageLayout {
    pub(crate) logical_experts: usize,
    pub(crate) sections: usize,
    pub(crate) num_slots: usize,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) record_capacity: usize,
    pub(crate) bases_offset: usize,
    pub(crate) codes_offset: usize,
    pub(crate) page_bases_offset: usize,
    pub(crate) offsets_offset: usize,
    pub(crate) positions_offset: usize,
    pub(crate) values_offset: usize,
    pub(crate) total_bytes: usize,
    pub(crate) bases_expert_bytes: usize,
    pub(crate) codes_expert_bytes: usize,
    pub(crate) page_bases_expert_bytes: usize,
    pub(crate) offsets_expert_bytes: usize,
    pub(crate) positions_expert_bytes: usize,
    pub(crate) values_expert_bytes: usize,
}

impl CsfStorageLayout {
    /// Compute the exact 6-plane binary layout matching `BlockStorageLayout`
    /// in `flashinfer-lil` and `hyperflare-recipes` (`c146354`).
    pub(crate) fn compute(
        logical_experts: usize,
        sections: usize,
        rows: usize,
        cols: usize,
        record_capacity: usize,
    ) -> Result<Self> {
        ensure!(logical_experts >= 1, "CSF logical_experts must be >= 1");
        ensure!(
            matches!(sections, 1 | 2),
            "CSF sections must be 1 (W2) or 2 (W13), got {sections}"
        );
        ensure!(
            rows > 0 && cols > 0 && cols.is_multiple_of(8),
            "CSF scale matrix ({rows}x{cols}) must be positive with cols % 8 == 0"
        );
        ensure!(
            record_capacity >= CSF_RECORD_CAPACITY_ALIGN
                && record_capacity.is_multiple_of(CSF_RECORD_CAPACITY_ALIGN),
            "CSF record_capacity ({record_capacity}) must be >= {CSF_RECORD_CAPACITY_ALIGN} \
             and divisible by {CSF_RECORD_CAPACITY_ALIGN}"
        );
        let area = rows
            .checked_mul(cols)
            .ok_or_else(|| anyhow::anyhow!("CSF rows * cols overflow"))?;
        ensure!(
            area.is_multiple_of(CSF_GROUP_ELEMS),
            "CSF scale area ({area}) must be divisible by {CSF_GROUP_ELEMS}"
        );
        let num_slots = logical_experts
            .checked_mul(sections)
            .ok_or_else(|| anyhow::anyhow!("CSF logical_experts * sections overflow"))?;
        let code_bytes = area / 8;
        let groups = area / CSF_GROUP_ELEMS;
        let pages = groups.div_ceil(CSF_GROUPS_PER_PAGE);
        let prefixes = groups
            .checked_add(pages)
            .ok_or_else(|| anyhow::anyhow!("CSF prefixes overflow"))?;

        let bases_offset = CSF_HEADER_BYTES;
        let bases_total = num_slots
            .checked_mul(rows)
            .ok_or_else(|| anyhow::anyhow!("CSF bases size overflow"))?;
        let codes_offset = bases_offset
            .checked_add(bases_total)
            .and_then(|v| align_up(v, CSF_ALIGN))
            .ok_or_else(|| anyhow::anyhow!("CSF codes_offset overflow"))?;
        let codes_total = num_slots
            .checked_mul(code_bytes)
            .ok_or_else(|| anyhow::anyhow!("CSF codes size overflow"))?;
        let page_bases_offset = codes_offset
            .checked_add(codes_total)
            .and_then(|v| align_up(v, CSF_ALIGN))
            .ok_or_else(|| anyhow::anyhow!("CSF page_bases_offset overflow"))?;
        let page_bases_slot_bytes = pages
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("CSF page_bases slot size overflow"))?;
        let page_bases_total = num_slots
            .checked_mul(page_bases_slot_bytes)
            .ok_or_else(|| anyhow::anyhow!("CSF page_bases size overflow"))?;
        let offsets_offset = page_bases_offset
            .checked_add(page_bases_total)
            .and_then(|v| align_up(v, CSF_ALIGN))
            .ok_or_else(|| anyhow::anyhow!("CSF offsets_offset overflow"))?;
        let offsets_slot_bytes = prefixes
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("CSF offsets slot size overflow"))?;
        let offsets_total = num_slots
            .checked_mul(offsets_slot_bytes)
            .ok_or_else(|| anyhow::anyhow!("CSF offsets size overflow"))?;
        let positions_offset = offsets_offset
            .checked_add(offsets_total)
            .and_then(|v| align_up(v, CSF_ALIGN))
            .ok_or_else(|| anyhow::anyhow!("CSF positions_offset overflow"))?;
        let positions_total = num_slots
            .checked_mul(record_capacity)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("CSF positions size overflow"))?;
        let values_offset = positions_offset
            .checked_add(positions_total)
            .ok_or_else(|| anyhow::anyhow!("CSF values_offset overflow"))?;
        let values_total = num_slots
            .checked_mul(record_capacity)
            .ok_or_else(|| anyhow::anyhow!("CSF values size overflow"))?;
        let total_bytes = values_offset
            .checked_add(values_total)
            .and_then(|v| align_up(v, CSF_ALIGN))
            .ok_or_else(|| anyhow::anyhow!("CSF total_bytes overflow"))?;

        let bases_expert_bytes = sections
            .checked_mul(rows)
            .ok_or_else(|| anyhow::anyhow!("CSF bases_expert_bytes overflow"))?;
        let codes_expert_bytes = sections
            .checked_mul(code_bytes)
            .ok_or_else(|| anyhow::anyhow!("CSF codes_expert_bytes overflow"))?;
        let page_bases_expert_bytes = sections
            .checked_mul(page_bases_slot_bytes)
            .ok_or_else(|| anyhow::anyhow!("CSF page_bases_expert_bytes overflow"))?;
        let offsets_expert_bytes = sections
            .checked_mul(offsets_slot_bytes)
            .ok_or_else(|| anyhow::anyhow!("CSF offsets_expert_bytes overflow"))?;
        let positions_expert_bytes = sections
            .checked_mul(record_capacity)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("CSF positions_expert_bytes overflow"))?;
        let values_expert_bytes = sections
            .checked_mul(record_capacity)
            .ok_or_else(|| anyhow::anyhow!("CSF values_expert_bytes overflow"))?;

        Ok(Self {
            logical_experts,
            sections,
            num_slots,
            rows,
            cols,
            record_capacity,
            bases_offset,
            codes_offset,
            page_bases_offset,
            offsets_offset,
            positions_offset,
            values_offset,
            total_bytes,
            bases_expert_bytes,
            codes_expert_bytes,
            page_bases_expert_bytes,
            offsets_expert_bytes,
            positions_expert_bytes,
            values_expert_bytes,
        })
    }

    /// Total payload bytes transferred per logical expert across all 6 planes.
    #[must_use]
    pub(crate) fn bytes_per_logical_expert(&self) -> u64 {
        (self.bases_expert_bytes as u64)
            .saturating_add(self.codes_expert_bytes as u64)
            .saturating_add(self.page_bases_expert_bytes as u64)
            .saturating_add(self.offsets_expert_bytes as u64)
            .saturating_add(self.positions_expert_bytes as u64)
            .saturating_add(self.values_expert_bytes as u64)
    }

    /// Resolve the 6 `(va, bytes)` slices belonging to `expert_slot` inside a
    /// storage buffer mapped at `base_va`.
    pub(crate) fn plane_slices_for_expert(
        &self,
        base_va: u64,
        expert_slot: usize,
    ) -> Result<[(u64, usize); 6]> {
        ensure!(base_va != 0, "CSF storage base_va must be non-zero");
        ensure!(
            expert_slot < self.logical_experts,
            "CSF expert_slot {expert_slot} out of bounds (logical_experts={})",
            self.logical_experts
        );
        let buf_end = base_va
            .checked_add(self.total_bytes as u64)
            .ok_or_else(|| anyhow::anyhow!("CSF storage end VA overflow"))?;
        let slice = |region_off: usize, expert_bytes: usize| -> Result<(u64, usize)> {
            let rel = (expert_slot as u64)
                .checked_mul(expert_bytes as u64)
                .and_then(|o| o.checked_add(region_off as u64))
                .ok_or_else(|| anyhow::anyhow!("CSF slice offset overflow"))?;
            let va = base_va
                .checked_add(rel)
                .ok_or_else(|| anyhow::anyhow!("CSF slice VA overflow"))?;
            let end = va
                .checked_add(expert_bytes as u64)
                .ok_or_else(|| anyhow::anyhow!("CSF slice end VA overflow"))?;
            ensure!(
                end <= buf_end,
                "CSF slice [{va:#x}..{end:#x}) exceeds buffer end {buf_end:#x}"
            );
            Ok((va, expert_bytes))
        };
        Ok([
            slice(self.bases_offset, self.bases_expert_bytes)?,
            slice(self.codes_offset, self.codes_expert_bytes)?,
            slice(self.page_bases_offset, self.page_bases_expert_bytes)?,
            slice(self.offsets_offset, self.offsets_expert_bytes)?,
            slice(self.positions_offset, self.positions_expert_bytes)?,
            slice(self.values_offset, self.values_expert_bytes)?,
        ])
    }

    /// Resolve the destination `page_bases` slice and signed record-index delta
    /// `+(dst_expert - src_expert) * sections * record_capacity` required after
    /// copying `src_expert -> dst_expert`.
    pub(crate) fn page_bases_rebase_for_swap(
        &self,
        dst_base_va: u64,
        src_expert: usize,
        dst_expert: usize,
    ) -> Result<CsfPageBasesRebase> {
        let slices = self.plane_slices_for_expert(dst_base_va, dst_expert)?;
        ensure!(
            src_expert < self.logical_experts,
            "CSF src_expert {src_expert} out of bounds (logical_experts={})",
            self.logical_experts
        );
        let (dst_va, bytes) = slices[2];
        let slot_stride = i64::try_from(
            self.sections
                .checked_mul(self.record_capacity)
                .ok_or_else(|| anyhow::anyhow!("CSF sections * record_capacity overflow"))?,
        )
        .map_err(|_| anyhow::anyhow!("CSF slot_stride exceeds i64::MAX"))?;
        let expert_diff = i64::try_from(dst_expert)
            .map_err(|_| anyhow::anyhow!("dst_expert exceeds i64::MAX"))?
            .checked_sub(
                i64::try_from(src_expert)
                    .map_err(|_| anyhow::anyhow!("src_expert exceeds i64::MAX"))?,
            )
            .ok_or_else(|| anyhow::anyhow!("CSF expert_diff overflow"))?;
        let delta_records = expert_diff
            .checked_mul(slot_stride)
            .ok_or_else(|| anyhow::anyhow!("CSF page_bases delta_records overflow"))?;
        Ok(CsfPageBasesRebase {
            dst_va,
            bytes,
            delta_records,
            src_page_bases: None,
        })
    }
}

/// One validated rank-local CSF scale storage buffer binding (`W13` or `W2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShadowCsfPlaneSpan {
    pub(crate) projection: CsfProjection,
    pub(crate) base_va: u64,
    pub(crate) layout: CsfStorageLayout,
    /// Optional host-cached copy of the immutable native experts' `page_bases`
    /// region (`local_experts * layout.page_bases_expert_bytes` bytes starting
    /// at `base_va + layout.page_bases_offset`), populated once at boot shadow
    /// registration so live Phase 1/2 swaps rebase on CPU + `HtoD` with zero
    /// live serving-time D2H readback (`david/ember#2641 c149574`/`c149585`).
    pub(crate) host_native_page_bases: Option<std::sync::Arc<[u8]>>,
}

/// Post-P2P `page_bases` rebase operation executed on `dst_rank` before
/// Barrier 2 (`184 B` W13 / `92 B` W2 on DSV4.1; zero CUDA kernels required).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CsfPageBasesRebase {
    pub(crate) dst_va: u64,
    pub(crate) bytes: usize,
    pub(crate) delta_records: i64,
    /// Host-cached raw source `page_bases` bytes (`len == bytes`) sliced from
    /// `src_rank`'s immutable native expert table when available, avoiding any
    /// live D2H readback during Phase 1/2 swaps.
    pub(crate) src_page_bases: Option<Vec<u8>>,
}

/// Validate the 8-byte little-endian `values_offset` header read from device
/// `CsfBlockPayload.storage[0..8]` against the solved [`CsfStorageLayout`].
pub(crate) fn validate_csf_storage_header(
    header_bytes: &[u8; 8],
    layout: &CsfStorageLayout,
) -> Result<()> {
    let got = u64::from_le_bytes(*header_bytes);
    let expected = u64::try_from(layout.values_offset)
        .map_err(|_| anyhow::anyhow!("CSF values_offset exceeds u64"))?;
    ensure!(
        got == expected,
        "CSF storage header values_offset ({got}) disagrees with expected layout ({expected})"
    );
    Ok(())
}

/// Derive the exact per-slot exception `record_capacity` (`C`) from a signed
/// on-device `CsfBlockPayload.storage` header `[0..8)` (`values_offset`) and
/// exact allocated storage byte length.
///
/// Because `positions_offset` is 16-byte aligned and `C` is a positive multiple
/// of [`CSF_RECORD_CAPACITY_ALIGN`] (16), `values_total = num_slots * C` has
/// zero tail padding, so `storage_bytes == values_offset + num_slots * C` holds
/// identically. Fails closed on any non-exact division, unaligned offset, or
/// invalid capacity.
pub(crate) fn infer_csf_record_capacity_from_header(
    header_bytes: &[u8; 8],
    logical_experts: usize,
    projection: CsfProjection,
    storage_bytes: usize,
) -> Result<u32> {
    let values_offset_u64 = u64::from_le_bytes(*header_bytes);
    let values_offset = usize::try_from(values_offset_u64).map_err(|_| {
        anyhow::anyhow!("CSF header values_offset ({values_offset_u64}) overflows usize")
    })?;
    ensure!(
        values_offset >= CSF_HEADER_BYTES && values_offset < storage_bytes,
        "CSF header values_offset ({values_offset}) out of bounds for storage ({storage_bytes} B)"
    );
    ensure!(
        values_offset.is_multiple_of(CSF_ALIGN),
        "CSF header values_offset ({values_offset}) is not {CSF_ALIGN}-byte aligned"
    );
    let num_slots = logical_experts
        .checked_mul(projection.sections())
        .filter(|&s| s >= 1)
        .ok_or_else(|| anyhow::anyhow!("CSF num_slots overflow"))?;
    let values_bytes = storage_bytes - values_offset;
    ensure!(
        values_bytes > 0 && values_bytes.is_multiple_of(num_slots),
        "CSF values tail ({values_bytes} B) is not divisible by num_slots ({num_slots})"
    );
    let record_capacity = values_bytes / num_slots;
    ensure!(
        record_capacity >= CSF_RECORD_CAPACITY_ALIGN
            && record_capacity.is_multiple_of(CSF_RECORD_CAPACITY_ALIGN),
        "inferred CSF record_capacity ({record_capacity}) must be >= {CSF_RECORD_CAPACITY_ALIGN} \
         and divisible by {CSF_RECORD_CAPACITY_ALIGN}"
    );
    u32::try_from(record_capacity).map_err(|_| {
        anyhow::anyhow!("inferred CSF record_capacity ({record_capacity}) overflows u32")
    })
}

/// Cross-verify that on-device `page_bases[sub_slot, page=0]` entries use exact
/// fixed-capacity stride `sub_slot * record_capacity` at slots `0`, `1`, and
/// `num_slots - 1`, rejecting any unpadded/variable-stride CSF storage.
pub(crate) fn validate_csf_page_bases_stride(
    first_slot_base: u32,
    second_slot_base: u32,
    last_slot_base: u32,
    layout: &CsfStorageLayout,
) -> Result<()> {
    let cap = u32::try_from(layout.record_capacity)
        .map_err(|_| anyhow::anyhow!("CSF record_capacity overflows u32"))?;
    let last_slot = u32::try_from(layout.num_slots.saturating_sub(1))
        .map_err(|_| anyhow::anyhow!("CSF num_slots overflows u32"))?;
    let expected_last = last_slot
        .checked_mul(cap)
        .ok_or_else(|| anyhow::anyhow!("CSF last slot page_base overflow"))?;
    ensure!(
        first_slot_base == 0,
        "CSF page_bases[slot=0, page=0] ({first_slot_base}) != 0 (variable-stride CSF?)"
    );
    ensure!(
        second_slot_base == cap,
        "CSF page_bases[slot=1, page=0] ({second_slot_base}) != record_capacity ({cap}) \
         (variable-stride CSF?)"
    );
    ensure!(
        last_slot_base == expected_last,
        "CSF page_bases[slot={last_slot}, page=0] ({last_slot_base}) != expected ({expected_last}) \
         (variable-stride CSF?)"
    );
    Ok(())
}

/// Add `delta_records` to every little-endian `uint32` entry in a copied
/// `page_bases` slice in place, failing closed on bad length or integer overflow.
pub(crate) fn rebase_csf_page_bases_bytes(buf: &mut [u8], delta_records: i64) -> Result<()> {
    ensure!(
        !buf.is_empty() && buf.len().is_multiple_of(4),
        "CSF page_bases slice length ({}) must be a positive multiple of 4",
        buf.len()
    );
    for chunk in buf.chunks_exact_mut(4) {
        let cur = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let rebased = i64::from(cur)
            .checked_add(delta_records)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "CSF page_bases rebase overflow: entry {cur} + delta {delta_records}"
                )
            })?;
        chunk.copy_from_slice(&rebased.to_le_bytes());
    }
    Ok(())
}

/// Solve and cross-verify the unique MXFP4 `(W13, W2)` [`CsfStorageLayout`] pair
/// from resident fixed-stride FP4 weight strides (`w1_fp4`, `w2_fp4`), logical
/// expert count (`local_experts + K_l`), signed `(w13, w2)` record capacities,
/// and exact allocated `storage` byte sizes.
///
/// Fails closed if geometry is inconsistent, capacities are invalid, or zero /
/// multiple factorizations satisfy both `storage` sizes.
pub(crate) fn solve_mxfp4_csf_layouts(
    w1_fp4_stride: usize,
    w2_fp4_stride: usize,
    logical_experts: usize,
    w13_record_capacity: u32,
    w2_record_capacity: u32,
    w13_storage_bytes: usize,
    w2_storage_bytes: usize,
) -> Result<(CsfStorageLayout, CsfStorageLayout)> {
    ensure!(
        w2_fp4_stride > 0 && w1_fp4_stride == w2_fp4_stride.saturating_mul(2),
        "MXFP4 CSF expects w1_fp4 stride ({w1_fp4_stride}) == 2 * w2_fp4 stride ({w2_fp4_stride})"
    );
    ensure!(
        w2_fp4_stride.is_multiple_of(16),
        "MXFP4 w2_fp4 stride ({w2_fp4_stride}) must be divisible by 16"
    );
    let area = w2_fp4_stride / 16;
    ensure!(
        area.is_multiple_of(CSF_GROUP_ELEMS),
        "MXFP4 scale area ({area}) must be divisible by {CSF_GROUP_ELEMS}"
    );
    let c_w13 = usize::try_from(w13_record_capacity)
        .map_err(|_| anyhow::anyhow!("w13_record_capacity overflows usize"))?;
    let c_w2 = usize::try_from(w2_record_capacity)
        .map_err(|_| anyhow::anyhow!("w2_record_capacity overflows usize"))?;
    ensure!(
        c_w13 >= CSF_RECORD_CAPACITY_ALIGN && c_w13.is_multiple_of(CSF_RECORD_CAPACITY_ALIGN),
        "w13_record_capacity ({c_w13}) must be >= 16 and divisible by 16"
    );
    ensure!(
        c_w2 >= CSF_RECORD_CAPACITY_ALIGN && c_w2.is_multiple_of(CSF_RECORD_CAPACITY_ALIGN),
        "w2_record_capacity ({c_w2}) must be >= 16 and divisible by 16"
    );
    ensure!(logical_experts >= 1, "logical_experts must be >= 1");

    let s_w13 = logical_experts
        .checked_mul(CsfProjection::W13.sections())
        .ok_or_else(|| anyhow::anyhow!("s_w13 overflow"))?;
    let code_bytes = area / 8;
    let groups = area / CSF_GROUP_ELEMS;
    let pages = groups.div_ceil(CSF_GROUPS_PER_PAGE);
    let prefixes = groups + pages;
    // Fixed non-`bases` bytes in W13 (exact up to <= 4 * 15 B alignment padding).
    let fixed_w13_tail = CSF_HEADER_BYTES
        .checked_add(
            s_w13
                .checked_mul(code_bytes)
                .ok_or_else(|| anyhow::anyhow!("overflow"))?,
        )
        .and_then(|v| v.checked_add(s_w13.checked_mul(pages * 4)?))
        .and_then(|v| v.checked_add(s_w13.checked_mul(prefixes * 2)?))
        .and_then(|v| v.checked_add(s_w13.checked_mul(c_w13)?.checked_mul(3)?))
        .ok_or_else(|| anyhow::anyhow!("CSF W13 fixed tail overflow"))?;
    ensure!(
        w13_storage_bytes > fixed_w13_tail,
        "CSF W13 storage ({w13_storage_bytes} B) is smaller than fixed layout minimum ({fixed_w13_tail} B)"
    );
    let approx_w13_rows = (w13_storage_bytes - fixed_w13_tail) / s_w13;
    let lo = approx_w13_rows.saturating_sub(32).max(32);
    let hi = approx_w13_rows.saturating_add(32);

    let mut matched: Option<(CsfStorageLayout, CsfStorageLayout)> = None;
    for w13_rows in lo..=hi {
        if !w13_rows.is_multiple_of(32) || !w1_fp4_stride.is_multiple_of(w13_rows) {
            continue;
        }
        let w2_rows = w1_fp4_stride / w13_rows;
        if w2_rows == 0 || !w2_rows.is_multiple_of(32) {
            continue;
        }
        let w13_cols = w2_rows / 32;
        let w2_cols = w13_rows / 32;
        if !w13_cols.is_multiple_of(8) || !w2_cols.is_multiple_of(8) {
            continue;
        }
        let Ok(l_w13) = CsfStorageLayout::compute(
            logical_experts,
            CsfProjection::W13.sections(),
            w13_rows,
            w13_cols,
            c_w13,
        ) else {
            continue;
        };
        if l_w13.total_bytes != w13_storage_bytes {
            continue;
        }
        let Ok(l_w2) = CsfStorageLayout::compute(
            logical_experts,
            CsfProjection::W2.sections(),
            w2_rows,
            w2_cols,
            c_w2,
        ) else {
            continue;
        };
        if l_w2.total_bytes != w2_storage_bytes {
            continue;
        }
        if matched.is_some() {
            bail!(
                "ambiguous CSF geometry for w1_fp4={w1_fp4_stride} w2_fp4={w2_fp4_stride} \
                 w13_storage={w13_storage_bytes} w2_storage={w2_storage_bytes}"
            );
        }
        matched = Some((l_w13, l_w2));
    }
    matched.ok_or_else(|| {
        anyhow::anyhow!(
            "no MXFP4 CSF layout matches w1_fp4={w1_fp4_stride}, w2_fp4={w2_fp4_stride}, \
             experts={logical_experts}, C=({c_w13},{c_w2}), storage=({w13_storage_bytes},{w2_storage_bytes})"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsv41_csf_layout_matches_c146354_reference_bytes_exactly() {
        // Exact DSV4.1 reference numbers from david/ember#2641 c146354:
        // hidden=5120, inter=2304, local=96, K_l=8 -> 104 experts, C=256.
        let w13 = CsfStorageLayout::compute(104, 2, 2304, 160, 256).unwrap();
        assert_eq!(w13.num_slots, 208);
        assert_eq!(w13.bases_offset, 1024);
        assert_eq!(w13.codes_offset, 480_256);
        assert_eq!(w13.page_bases_offset, 10_064_896);
        assert_eq!(w13.offsets_offset, 10_084_032);
        assert_eq!(w13.positions_offset, 10_393_120);
        assert_eq!(w13.values_offset, 10_499_616);
        assert_eq!(w13.total_bytes, 10_552_864);
        assert_eq!(
            (
                w13.bases_expert_bytes,
                w13.codes_expert_bytes,
                w13.page_bases_expert_bytes,
                w13.offsets_expert_bytes,
                w13.positions_expert_bytes,
                w13.values_expert_bytes,
            ),
            (4_608, 92_160, 184, 2_972, 1_024, 512)
        );

        let w2 = CsfStorageLayout::compute(104, 1, 5120, 72, 256).unwrap();
        assert_eq!(w2.num_slots, 104);
        assert_eq!(w2.bases_offset, 1024);
        assert_eq!(w2.codes_offset, 533_504);
        assert_eq!(w2.page_bases_offset, 5_325_824);
        assert_eq!(w2.offsets_offset, 5_335_392);
        assert_eq!(w2.positions_offset, 5_489_936);
        assert_eq!(w2.values_offset, 5_543_184);
        assert_eq!(w2.total_bytes, 5_569_808);
        assert_eq!(
            (
                w2.bases_expert_bytes,
                w2.codes_expert_bytes,
                w2.page_bases_expert_bytes,
                w2.offsets_expert_bytes,
                w2.positions_expert_bytes,
                w2.values_expert_bytes,
            ),
            (5_120, 46_080, 92, 1_486, 512, 256)
        );

        // Solve from w1_fp4 / w2_fp4 strides + storage lengths without hardcoded dimensions.
        let (solved_w13, solved_w2) = solve_mxfp4_csf_layouts(
            2304 * 5120,
            5120 * 1152,
            104,
            256,
            256,
            10_552_864,
            5_569_808,
        )
        .unwrap();
        assert_eq!(solved_w13, w13);
        assert_eq!(solved_w2, w2);

        // Rebase deltas match (dst_e - src_e) * sections * C.
        let r_w13 = w13
            .page_bases_rebase_for_swap(0x1_0000_0000, 3, 98)
            .unwrap();
        assert_eq!(r_w13.bytes, 184);
        assert_eq!(r_w13.delta_records, (98 - 3) * 512);
        let r_w2 = w2.page_bases_rebase_for_swap(0x2_0000_0000, 3, 98).unwrap();
        assert_eq!(r_w2.bytes, 92);
        assert_eq!(r_w2.delta_records, (98 - 3) * 256);

        // Device header validation fails closed on any mismatch.
        validate_csf_storage_header(&(10_499_616u64).to_le_bytes(), &w13).unwrap();
        assert!(validate_csf_storage_header(&(10_499_615u64).to_le_bytes(), &w13).is_err());

        // Truncated or swapped storage fails closed.
        assert!(solve_mxfp4_csf_layouts(
            2304 * 5120,
            5120 * 1152,
            104,
            256,
            256,
            10_552_864 - 16,
            5_569_808,
        )
        .is_err());
        assert!(solve_mxfp4_csf_layouts(
            2304 * 5120,
            5120 * 1152,
            104,
            256,
            256,
            5_569_808,
            10_552_864,
        )
        .is_err());
    }

    #[test]
    fn csf_page_bases_rebase_updates_all_entries_and_fails_closed_on_overflow() {
        let orig = [0u32, 17, 512, 1023, 50_000];
        let mut buf: Vec<u8> = orig.iter().flat_map(|v| v.to_le_bytes()).collect();
        rebase_csf_page_bases_bytes(&mut buf, 48_640).unwrap();
        let got: Vec<u32> = buf
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let want: Vec<u32> = orig.iter().map(|v| v + 48_640).collect();
        assert_eq!(got, want);

        // Overflow fails closed.
        let mut max_buf = u32::MAX.to_le_bytes().to_vec();
        assert!(rebase_csf_page_bases_bytes(&mut max_buf, 1).is_err());
        // Underflow fails closed.
        let mut zero_buf = 0u32.to_le_bytes().to_vec();
        assert!(rebase_csf_page_bases_bytes(&mut zero_buf, -1).is_err());
        // Misaligned length fails closed.
        assert!(rebase_csf_page_bases_bytes(&mut [0u8; 6], 16).is_err());
    }

    #[test]
    fn csf_field_classifier_accepts_only_canonical_scale_storage() {
        assert_eq!(
            CsfProjection::parse_field("_impl.nvfp4_csf.first.scales.storage"),
            Some(CsfProjection::W13)
        );
        assert_eq!(
            CsfProjection::parse_field("_impl.nvfp4_csf.second.scales.storage"),
            Some(CsfProjection::W2)
        );
        assert_eq!(
            CsfProjection::parse_field("nvfp4_csf.first.scales.active"),
            None
        );
        assert_eq!(CsfProjection::parse_field("w13_csf_payload"), None);
        assert_eq!(CsfProjection::parse_field("w1_source_records"), None);
    }

    #[test]
    fn infer_csf_record_capacity_and_page_bases_stride_pass_and_fail_closed() {
        // DSV4.1 K=2 (98 logical experts, C=256) and K=8 (104 logical experts, C=256).
        for logical in [98usize, 104usize] {
            let w13 = CsfStorageLayout::compute(logical, 2, 2304, 160, 256).unwrap();
            let w2 = CsfStorageLayout::compute(logical, 1, 5120, 72, 256).unwrap();
            let w13_hdr = (w13.values_offset as u64).to_le_bytes();
            let w2_hdr = (w2.values_offset as u64).to_le_bytes();
            assert_eq!(
                infer_csf_record_capacity_from_header(
                    &w13_hdr,
                    logical,
                    CsfProjection::W13,
                    w13.total_bytes
                )
                .unwrap(),
                256
            );
            assert_eq!(
                infer_csf_record_capacity_from_header(
                    &w2_hdr,
                    logical,
                    CsfProjection::W2,
                    w2.total_bytes
                )
                .unwrap(),
                256
            );
            validate_csf_page_bases_stride(0, 256, ((w13.num_slots - 1) * 256) as u32, &w13)
                .unwrap();
            validate_csf_page_bases_stride(0, 256, ((w2.num_slots - 1) * 256) as u32, &w2).unwrap();
        }

        // Fail closed on misaligned header, non-divisible tail, and variable-stride page_bases.
        let w13 = CsfStorageLayout::compute(98, 2, 2304, 160, 256).unwrap();
        assert!(infer_csf_record_capacity_from_header(
            &((w13.values_offset as u64) + 1).to_le_bytes(),
            98,
            CsfProjection::W13,
            w13.total_bytes
        )
        .is_err());
        assert!(infer_csf_record_capacity_from_header(
            &(w13.values_offset as u64).to_le_bytes(),
            98,
            CsfProjection::W13,
            w13.total_bytes - 16
        )
        .is_err());
        // Variable-stride (unpadded) CSF has page_bases[1, 0] != C -> must fail closed.
        assert!(
            validate_csf_page_bases_stride(0, 173, ((w13.num_slots - 1) * 256) as u32, &w13)
                .is_err()
        );
        assert!(validate_csf_page_bases_stride(0, 256, 12_345, &w13).is_err());
    }
}
