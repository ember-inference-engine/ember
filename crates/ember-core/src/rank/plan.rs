//! Per-rank section table: rank count, tensor ownership and device/VA ranges.
//!
//! Format 6 carries one kind-4 group per rank; format 4 repeats the id-4
//! section record. Each rank bundle carries `BundleIndex.rebuild_weights`
//! (field 12: name, dtype, shape, strides, allocation reference),
//! `BundleIndex.allocations` (field 2: name, extent, VA) and
//! `BundleIndex.reservations` (field 6: VA arenas).
//!
//! [`RankPlan::for_rank`] refuses a rank outside the declared range, a section
//! count/order that disagrees with the package, a tensor owned by more than one
//! rank, and overlapping VA ranges. Metadata only: no device, mapping or payload.

use crate::payload::Package;
use crate::pb::{Field, Msg};
use crate::{Error, Result};
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// Per-table randomly seeded non-cryptographic SplitMix64/Fx-style hasher for
/// internal rank/plan/load validation maps (0 `unsafe`, no fixed-seed HashDoS).
#[derive(Clone, Copy)]
pub(crate) struct FastBuildHasher {
    seed: u64,
}

impl FastBuildHasher {
    #[inline]
    pub(crate) fn new() -> Self {
        static BASE_SEED: OnceLock<u64> = OnceLock::new();
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let base = *BASE_SEED.get_or_init(|| {
            let mut h = RandomState::new().build_hasher();
            h.write_u64(0x9e37_79b9_7f4a_7c15);
            h.finish()
        });
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut z = base.wrapping_add(seq.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        Self {
            seed: z ^ (z >> 31),
        }
    }
}

pub(crate) struct FastHasher(u64);

impl FastHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.mix(u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            self.mix(tail);
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.0;
        z ^= z >> 33;
        z = z.wrapping_mul(0xff51_afd7_ed55_8ccd);
        z ^= z >> 33;
        z
    }
}

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher(self.seed)
    }
}

pub(crate) type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;
pub(crate) type FastSet<K> = HashSet<K, FastBuildHasher>;

#[inline]
pub(crate) fn fast_map_with_capacity<K, V>(cap: usize) -> FastMap<K, V> {
    HashMap::with_capacity_and_hasher(cap, FastBuildHasher::new())
}

#[inline]
pub(crate) fn fast_set_with_capacity<K>(cap: usize) -> FastSet<K> {
    HashSet::with_capacity_and_hasher(cap, FastBuildHasher::new())
}

/// A zero-based rank index inside one package.
pub type RankId = usize;

/// One half-open virtual-address range: `base .. base + bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VaRange {
    pub base: u64,
    pub bytes: u64,
}

impl VaRange {
    pub fn new(base: u64, bytes: u64) -> Self {
        Self { base, bytes }
    }

    /// True when both ranges are non-empty and their halves intersect.
    pub fn overlaps(&self, other: &Self) -> bool {
        self.bytes != 0
            && other.bytes != 0
            && self.base < other.base.saturating_add(other.bytes)
            && other.base < self.base.saturating_add(self.bytes)
    }
}

/// One named allocation with a recorded device address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceRange {
    pub name: String,
    pub va: u64,
    pub bytes: u64,
    /// `BundleIndex.Allocation.memory` (0 = DEVICE, 1 = MAPPED_HOST, 2 = PEER).
    pub memory: u64,
}

/// One prepared weight view owned by a rank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    /// Prepared weight-view name (a recipe object path, not a checkpoint key).
    pub name: String,
    pub dtype: String,
    pub bytes: u64,
    pub allocation: String,
    pub offset: u64,
    /// Absolute VA range when the allocation has a recorded address.
    pub va: Option<VaRange>,
}

/// Where a rank-local tensor view reads its bytes.
///
/// Format-4/6 prepared weights are allocation-backed. ABI5 payload-2 also
/// carries signed payload-backed planes (Engram shards) that have no
/// allocation copy; a scheduler must distinguish them from device views rather
/// than inventing an allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorStorage {
    /// An allocation-relative view; `offset` is inside the named allocation.
    Allocation { allocation: String, offset: u64 },
    /// A signed payload slice, already authenticated into the synthetic image.
    Payload { payload_id: Vec<u8>, offset: u64 },
}

/// One rank-local tensor view, from a prepared-weight catalog or a signed
/// payload plane. This is the typed handoff between the package reader and the
/// per-rank scheduler for ABI5; formats 4/6 keep using [`Tensor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankTensorView {
    pub name: String,
    /// Recipe/prepared group (`engram.layer-1`, `model.layers.0`, ...).
    pub group: String,
    pub dtype: String,
    pub bytes: u64,
    pub storage: TensorStorage,
    /// Absolute VA range when the storage is an addressed allocation.
    pub va: Option<VaRange>,
}

/// One rank's parsed section: the tensors it owns and the address ranges it maps.
#[derive(Debug, Clone)]
pub struct RankSection {
    pub rank: RankId,
    pub tensors: Vec<Tensor>,
    pub devices: Vec<DeviceRange>,
    /// Non-empty reservations; same-process TP keeps these disjoint.
    pub va_ranges: Vec<VaRange>,
}

/// The whole per-rank section table, before selecting one rank.
#[derive(Debug, Clone)]
pub struct RankTable {
    /// `PublisherMetadata.ranks` for format 6; the section count for format 4.
    pub declared_tp: usize,
    pub sections: Vec<RankSection>,
}

/// One rank's plan: rank count, this rank's tensors, and its device/VA ranges.
#[derive(Debug, Clone)]
pub struct RankPlan {
    pub rank: RankId,
    pub declared_tp: usize,
    pub section_count: usize,
    pub tensors: Vec<Tensor>,
    pub devices: Vec<DeviceRange>,
    pub va_ranges: Vec<VaRange>,
}

impl RankPlan {
    /// Read `rank`'s section from a package's signed manifest; a malformed
    /// section is refused (by rank) before the envelope-wide reader sees it.
    pub fn for_rank(pkg: &Package, rank: RankId) -> Result<Self> {
        Self::from_manifest(&pkg.manifest_raw, rank)
    }

    /// Testable form of [`RankPlan::for_rank`] over raw `flare.metadata` bytes.
    pub fn from_manifest(manifest: &[u8], rank: RankId) -> Result<Self> {
        RankTable::parse(manifest)?.plan(rank)
    }
}

impl RankTable {
    /// Parse the per-rank section table; ownership and VA disjointness are
    /// checked by [`Self::plan`]/[`Self::validate`].
    pub fn parse(manifest: &[u8]) -> Result<Self> {
        let top = Msg::new(manifest);
        let version = top.u64_or(1, 0)?;
        match version {
            4 => parse_v4(manifest),
            6 => parse_v6(manifest),
            other => Err(refuse(format!(
                "unsupported package manifest version {other}; the rank plan reads 4 or 6"
            ))),
        }
    }

    /// Select one rank after checking the whole table.
    pub fn plan(&self, rank: RankId) -> Result<RankPlan> {
        if rank >= self.declared_tp || rank >= self.sections.len() {
            return Err(refuse(format!(
                "rank {rank} is outside 0..{} (the package declares {} rank(s) and carries {} rank section(s))",
                self.declared_tp,
                self.declared_tp,
                self.sections.len()
            )));
        }
        self.validate()?;
        let section = &self.sections[rank];
        Ok(RankPlan {
            rank,
            declared_tp: self.declared_tp,
            section_count: self.sections.len(),
            tensors: section.tensors.clone(),
            devices: section.devices.clone(),
            va_ranges: section.va_ranges.clone(),
        })
    }

    /// Refuse duplicated tensor ownership and overlapping VA ranges.
    pub fn validate(&self) -> Result<()> {
        if self.sections.len() > 1 {
            if let Some(section) = self.sections.iter().find(|s| s.tensors.is_empty()) {
                return Err(refuse(format!(
                    "rank {} carries no per-rank tensor section; a TP plan cannot prove tensor ownership",
                    section.rank
                )));
            }
        }
        let total_tensors: usize = self.sections.iter().map(|s| s.tensors.len()).sum();
        let mut owners: FastMap<&str, RankId> = fast_map_with_capacity(total_tensors);
        for section in &self.sections {
            for tensor in &section.tensors {
                if let Some(first) = owners.insert(tensor.name.as_str(), section.rank) {
                    if first == section.rank {
                        return Err(refuse(format!(
                            "rank {} lists tensor {} more than once; every tensor must have exactly one owner",
                            section.rank, tensor.name
                        )));
                    }
                    return Err(refuse(format!(
                        "tensor {} is owned by rank {first} and rank {}; every tensor must have exactly one owner",
                        tensor.name, section.rank
                    )));
                }
            }
        }
        check_disjoint(
            self.sections
                .iter()
                .flat_map(|section| section.va_ranges.iter().map(|r| (section.rank, *r))),
            "reservation",
        )?;
        check_disjoint(
            self.sections.iter().flat_map(|section| {
                // PEER (2) is another rank's allocation mapped here on purpose.
                section
                    .devices
                    .iter()
                    .filter(|device| device.memory != 2 && device.va != 0 && device.bytes != 0)
                    .map(|device| (section.rank, VaRange::new(device.va, device.bytes)))
            }),
            "allocation",
        )?;
        Ok(())
    }
}

/// Find any overlapping pair of half-open intervals `[start, end)` belonging to
/// distinct ranks in O(N log N) time.
///
/// Tracks the two largest-end active intervals from distinct ranks so arbitrary
/// same-rank nesting cannot hide a cross-rank overlap. Returns `((r1, a1), (r2, a2))`
/// normalized with `r1 < r2`.
pub(super) fn find_cross_rank_overlap<T: Copy>(
    items: impl IntoIterator<Item = (u64, u64, RankId, T)>,
) -> Option<((RankId, T), (RankId, T))> {
    let iter = items.into_iter();
    let mut intervals: Vec<(u64, u64, RankId, T)> = Vec::with_capacity(iter.size_hint().0);
    for item in iter {
        if item.0 < item.1 {
            intervals.push(item);
        }
    }
    if !intervals.is_sorted_by_key(|&(start, _, rank, _)| (start, rank)) {
        intervals.sort_unstable_by_key(|&(start, _, rank, _)| (start, rank));
    }
    let mut best1: Option<(u64, RankId, T)> = None;
    let mut best2: Option<(u64, RankId, T)> = None;
    for (start, end, rank, item) in intervals {
        let overlap = match (best1, best2) {
            (Some((b_end, b_rank, b_item)), _) if b_rank != rank && b_end > start => {
                Some((b_rank, b_item))
            }
            (Some((_, b_rank, _)), Some((b2_end, b2_rank, b2_item)))
                if b_rank == rank && b2_end > start =>
            {
                Some((b2_rank, b2_item))
            }
            _ => None,
        };
        if let Some((other_rank, other_item)) = overlap {
            return Some(if other_rank < rank {
                ((other_rank, other_item), (rank, item))
            } else {
                ((rank, item), (other_rank, other_item))
            });
        }
        match best1 {
            None => best1 = Some((end, rank, item)),
            Some((b1_end, b1_rank, b1_item)) if end > b1_end => {
                if b1_rank != rank {
                    best2 = Some((b1_end, b1_rank, b1_item));
                }
                best1 = Some((end, rank, item));
            }
            Some((_, b1_rank, _)) if rank != b1_rank => {
                if best2.is_none_or(|(b2_end, _, _)| end > b2_end) {
                    best2 = Some((end, rank, item));
                }
            }
            _ => {}
        }
    }
    None
}

fn check_disjoint(items: impl IntoIterator<Item = (RankId, VaRange)>, what: &str) -> Result<()> {
    if let Some(((r1, a1), (r2, a2))) =
        find_cross_rank_overlap(items.into_iter().map(|(rank, range)| {
            (
                range.base,
                range.base.saturating_add(range.bytes),
                rank,
                range,
            )
        }))
    {
        return Err(refuse(format!(
            "rank {r1} {what} range {:#x}+{} overlaps rank {r2} {what} range {:#x}+{}; per-rank VA sets must be disjoint",
            a1.base, a1.bytes, a2.base, a2.bytes
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Envelope carriers

fn parse_v6(manifest: &[u8]) -> Result<RankTable> {
    let top = Msg::new(manifest);
    let groups = top.msgs(4)?;
    if groups.len() != 3 {
        return Err(refuse(format!(
            "the envelope holds {} shared group(s); format 6 requires exactly 3",
            groups.len()
        )));
    }
    let mut metadata = None;
    for (index, group) in groups.iter().enumerate() {
        let kind = group.u64_or(1, 0)?;
        if kind == 1 {
            if metadata.is_some() {
                return Err(refuse(format!(
                    "shared group {index} repeats the signed metadata group; the degree is ambiguous"
                )));
            }
            let body = group
                .bytes(2)?
                .ok_or_else(|| refuse(format!("shared group {index} carries no body")))?;
            metadata = Some(Msg::new(body));
        }
    }
    let metadata =
        metadata.ok_or_else(|| refuse("the format-6 envelope carries no signed metadata group"))?;

    let declared_tp = metadata.u64_or(6, 0)? as usize;
    let prepared_tp = prepared_tensor_parallel(metadata)?;
    let groups = top.msgs(5)?;
    if groups.len() != declared_tp {
        let missing = if groups.len() < declared_tp {
            format!("; missing rank {}", groups.len())
        } else {
            format!("; unexpected rank {declared_tp}")
        };
        return Err(refuse(format!(
            "the package declares tp={declared_tp} but carries {} rank section(s){missing}",
            groups.len()
        )));
    }
    if let Some((tp, source)) = prepared_tp {
        if tp != declared_tp {
            return Err(refuse(format!(
                "the {} declares tp={tp}, but the package declares {declared_tp} rank(s)",
                source.manifest()
            )));
        }
    }

    let mut sections = Vec::with_capacity(groups.len());
    for (index, group) in groups.iter().enumerate() {
        let kind = group.u64_or(1, 0)?;
        if kind != 4 {
            return Err(refuse(format!(
                "rank section {index} carries group kind {kind}; rank sections are kind 4"
            )));
        }
        let body = group
            .bytes(2)?
            .ok_or_else(|| refuse(format!("rank section {index} carries no body")))?;
        sections.push(parse_rank_section(body, index)?);
    }
    Ok(RankTable {
        declared_tp,
        sections,
    })
}

fn parse_v4(manifest: &[u8]) -> Result<RankTable> {
    let top = Msg::new(manifest);
    let mut sections = Vec::new();
    for (index, record) in top.msgs(5)?.iter().enumerate() {
        let id = record.u64_or(1, 0)?;
        if id != 4 {
            return Err(refuse(format!(
                "rank section {index} carries section id {id}; rank sections are id 4"
            )));
        }
        let body = record
            .bytes(2)?
            .ok_or_else(|| refuse(format!("rank section {index} carries no payload")))?;
        let section = parse_rank_payload(body)
            .map_err(|error| name_section(error, &format!("rank section {index}")))?;
        sections.push(section);
    }
    // Format 4 selects by the signed rank field, not the record position.
    let declared_tp = sections.len();
    sections.sort_by_key(|section| section.rank);
    for (expected, section) in sections.iter().enumerate() {
        if section.rank >= declared_tp {
            return Err(refuse(format!(
                "rank {} is outside 0..{declared_tp} (the package carries {declared_tp} rank section(s))",
                section.rank
            )));
        }
        if section.rank != expected {
            let duplicate = expected > 0 && sections[expected - 1].rank == section.rank;
            return Err(refuse(if duplicate {
                format!(
                    "rank {} appears in more than one rank section",
                    section.rank
                )
            } else {
                format!("rank {expected} is missing from the rank section table")
            }));
        }
    }
    Ok(RankTable {
        declared_tp,
        sections,
    })
}

/// The width `ModelIndex.rebuild` (field 11) or, when an export no longer
/// writes it, `ModelIndex.preparation` (field 12) declares.
fn prepared_tensor_parallel(
    metadata: Msg<'_>,
) -> Result<Option<(usize, crate::preparation::Source)>> {
    let Some(index) = metadata.bytes(1)? else {
        return Ok(None);
    };
    let index = Msg::new(index);
    crate::preparation::declared_tensor_parallel(index.msg(11)?, index.msg(12)?)
}

/// Parse a format-6 section at `expected`; every failure names its rank.
fn parse_rank_section(body: &[u8], expected: RankId) -> Result<RankSection> {
    let section = parse_rank_payload(body).map_err(|error| {
        name_section(error, &format!("rank section {expected} (rank {expected})"))
    })?;
    if section.rank != expected {
        return Err(refuse(format!(
            "rank section {expected} declares rank {}; rank sections must be signed in rank order",
            section.rank
        )));
    }
    Ok(section)
}

fn name_section(error: Error, label: &str) -> Error {
    match error {
        Error::Manifest(message) if message.starts_with("rank ") => Error::Manifest(message),
        other => refuse(format!("{label}: {other}")),
    }
}

fn parse_rank_payload(body: &[u8]) -> Result<RankSection> {
    let message = Msg::new(body);
    let rank = rank_field(&message)?;
    let bundle = message
        .bytes(2)
        .map_rank(rank)?
        .ok_or_else(|| refuse(format!("rank {rank} section carries no bundle")))?;
    let (tensors, devices, va_ranges) = parse_bundle(bundle, rank)?;
    Ok(RankSection {
        rank,
        tensors,
        devices,
        va_ranges,
    })
}

/// Read the signed rank field exactly as `Manifest::parse` does: absent means
/// rank 0; present it must be one varint. A repeated or non-varint field is
/// refused rather than collapsed to 0 or first-wins.
fn rank_field(message: &Msg<'_>) -> Result<RankId> {
    let mut rank = None;
    for field in message.fields()? {
        if field.num != 1 {
            continue;
        }
        let crate::pb::Val::Varint(value) = field.value else {
            return Err(refuse("rank field is not a varint"));
        };
        if rank.is_some() {
            return Err(refuse(
                "rank field occurs more than once; rank is ambiguous",
            ));
        }
        rank =
            Some(usize::try_from(value).map_err(|_| {
                refuse(format!("rank {value} does not fit in the host rank index"))
            })?);
    }
    Ok(rank.unwrap_or(0))
}

fn parse_bundle(
    bundle: &[u8],
    rank: RankId,
) -> Result<(Vec<Tensor>, Vec<DeviceRange>, Vec<VaRange>)> {
    let message = Msg::new(bundle);

    let mut va_ranges = Vec::new();
    for (index, row) in message.msgs(6).map_rank(rank)?.iter().enumerate() {
        let base = row.u64_or(1, 0).map_rank(rank)?;
        let bytes = row.u64_or(2, 0).map_rank(rank)?;
        if bytes != 0 {
            va_ranges.push(VaRange::new(base, bytes));
        }
        if base.checked_add(bytes).is_none() {
            return Err(refuse(format!(
                "rank {rank} reservation {index} at {base:#x}+{bytes} overflows the address space"
            )));
        }
    }

    let mut devices = Vec::new();
    for (index, row) in message.msgs(2).map_rank(rank)?.iter().enumerate() {
        let name = row.str_or(1, "").map_rank(rank)?;
        if name.is_empty() {
            return Err(refuse(format!(
                "rank {rank} allocation {index} has no name; tensor references cannot resolve"
            )));
        }
        // Many reference rows record only size2, so the extent is max(size, size2).
        let size = row.u64_or(2, 0).map_rank(rank)?;
        let size2 = row.u64_or(3, 0).map_rank(rank)?;
        devices.push(DeviceRange {
            name,
            va: row.u64_or(7, 0).map_rank(rank)?,
            bytes: size.max(size2),
            memory: row.u64_or(8, 0).map_rank(rank)?,
        });
    }

    let mut tensors = Vec::new();
    if let Some(catalog) = message.msg(12).map_rank(rank)? {
        let version = catalog.u64_or(1, 0).map_rank(rank)?;
        if version > 1 {
            return Err(refuse(format!(
                "rank {rank} rebuild_weights version {version} is unsupported (expected 1)"
            )));
        }
        let mut device_map: FastMap<&str, &DeviceRange> = fast_map_with_capacity(devices.len());
        for device in &devices {
            // Preserve first-match parity with `devices.iter().find(...)`.
            device_map.entry(device.name.as_str()).or_insert(device);
        }
        let views = catalog.msgs(2).map_rank(rank)?;
        tensors.reserve(views.len());
        let mut last_device: Option<(&str, &DeviceRange)> = None;
        for (index, view) in views.iter().enumerate() {
            tensors.push(parse_rebuild_tensor(
                *view,
                rank,
                index,
                &device_map,
                &mut last_device,
            )?);
        }
    }

    Ok((tensors, devices, va_ranges))
}

fn parse_rebuild_tensor<'a>(
    view: Msg<'_>,
    rank: RankId,
    index: usize,
    device_map: &FastMap<&'a str, &'a DeviceRange>,
    last_device: &mut Option<(&'a str, &'a DeviceRange)>,
) -> Result<Tensor> {
    let mut f_name: Option<Field<'_>> = None;
    let mut f_dtype: Option<Field<'_>> = None;
    let mut f_elem_bytes: Option<Field<'_>> = None;
    let mut shape: Vec<u64> = Vec::new();
    let mut stride: Vec<u64> = Vec::new();
    let mut f_storage: Option<Field<'_>> = None;
    for field in crate::pb::iter_fields(view.0) {
        let field = field.map_rank(rank)?;
        match field.num {
            1 if f_name.is_none() => f_name = Some(field),
            2 if f_dtype.is_none() => f_dtype = Some(field),
            3 if f_elem_bytes.is_none() => f_elem_bytes = Some(field),
            4 => match field.value {
                crate::pb::Val::Bytes(b) => {
                    let mut pos = 0;
                    while pos < b.len() {
                        shape.push(crate::pb::read_varint(b, &mut pos).map_rank(rank)?);
                    }
                }
                crate::pb::Val::Varint(v) => shape.push(v),
                _ => {}
            },
            5 => match field.value {
                crate::pb::Val::Bytes(b) => {
                    let mut pos = 0;
                    while pos < b.len() {
                        stride.push(crate::pb::read_varint(b, &mut pos).map_rank(rank)?);
                    }
                }
                crate::pb::Val::Varint(v) => stride.push(v),
                _ => {}
            },
            7 if f_storage.is_none() => f_storage = Some(field),
            _ => {}
        }
    }
    let name = f_name
        .and_then(|f| f.as_bytes())
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_default();
    if name.is_empty() {
        return Err(refuse(format!(
            "rank {rank} tensor {index} has no name; ownership is unprovable"
        )));
    }
    let dtype = f_dtype
        .and_then(|f| f.as_bytes())
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_default();
    let element_bytes = f_elem_bytes.and_then(|f| f.as_u64()).unwrap_or(0);
    let storage_raw = f_storage.and_then(|f| f.as_bytes()).ok_or_else(|| {
        refuse(format!(
            "rank {rank} tensor {name} has no storage reference; its VA range is unknown"
        ))
    })?;
    let mut s_alloc: Option<Field<'_>> = None;
    let mut s_offset: Option<Field<'_>> = None;
    for field in crate::pb::iter_fields(storage_raw) {
        let field = field.map_rank(rank)?;
        match field.num {
            1 if s_alloc.is_none() => s_alloc = Some(field),
            2 if s_offset.is_none() => s_offset = Some(field),
            _ => {}
        }
    }
    let allocation = s_alloc
        .and_then(|f| f.as_bytes())
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_default();
    let offset = s_offset.and_then(|f| f.as_u64()).unwrap_or(0);
    let device = if let Some((last_name, last_dev)) = *last_device {
        if last_name == allocation.as_str() {
            last_dev
        } else {
            let found = device_map
                .get(allocation.as_str())
                .copied()
                .ok_or_else(|| {
                    refuse(format!(
                        "rank {rank} tensor {name} names allocation {allocation}, which the bundle does not declare"
                    ))
                })?;
            *last_device = Some((found.name.as_str(), found));
            found
        }
    } else {
        let found = device_map
            .get(allocation.as_str())
            .copied()
            .ok_or_else(|| {
                refuse(format!(
                    "rank {rank} tensor {name} names allocation {allocation}, which the bundle does not declare"
                ))
            })?;
        *last_device = Some((found.name.as_str(), found));
        found
    };
    let bytes = tensor_bytes(rank, &name, &shape, &stride, element_bytes)?;
    check_view(rank, &name, device, offset, bytes)?;
    let va = view_va(rank, &name, device, offset, bytes)?;
    Ok(Tensor {
        name,
        dtype,
        bytes,
        allocation,
        offset,
        va,
    })
}

/// Occupied bytes of a strided view. Empty shape metadata cannot prove an
/// extent, so it reports zero; a shape/stride length mismatch is a refusal.
fn tensor_bytes(
    rank: RankId,
    name: &str,
    shape: &[u64],
    stride: &[u64],
    element_bytes: u64,
) -> Result<u64> {
    if element_bytes == 0 || shape.is_empty() || shape.contains(&0) {
        return Ok(0);
    }
    if !stride.is_empty() && stride.len() != shape.len() {
        return Err(refuse(format!(
            "rank {rank} tensor {name} has {} shape axes but {} strides",
            shape.len(),
            stride.len()
        )));
    }
    let overflow = || refuse(format!("rank {rank} tensor {name} extent overflows u64"));
    let elements = if stride.is_empty() {
        shape
            .iter()
            .try_fold(1u64, |acc, dim| acc.checked_mul(*dim))
            .ok_or_else(&overflow)?
    } else {
        shape
            .iter()
            .zip(stride)
            .try_fold(1u64, |acc, (dim, step)| {
                let span = dim.saturating_sub(1).checked_mul(*step)?;
                acc.checked_add(span)
            })
            .ok_or_else(&overflow)?
    };
    elements.checked_mul(element_bytes).ok_or_else(&overflow)
}

fn check_view(
    rank: RankId,
    name: &str,
    device: &DeviceRange,
    offset: u64,
    bytes: u64,
) -> Result<()> {
    let end = offset.checked_add(bytes).ok_or_else(|| {
        refuse(format!(
            "rank {rank} tensor {name} storage {offset}+{bytes} overflows the address space"
        ))
    })?;
    if device.bytes != 0 && end > device.bytes {
        return Err(refuse(format!(
            "rank {rank} tensor {name} storage {offset}+{bytes} exceeds allocation {} ({} B)",
            device.name, device.bytes
        )));
    }
    Ok(())
}

fn view_va(
    rank: RankId,
    name: &str,
    device: &DeviceRange,
    offset: u64,
    bytes: u64,
) -> Result<Option<VaRange>> {
    if device.va == 0 {
        return Ok(None);
    }
    let overflow = || {
        refuse(format!(
            "rank {rank} tensor {name} VA range overflows the address space"
        ))
    };
    let base = device.va.checked_add(offset).ok_or_else(&overflow)?;
    base.checked_add(bytes).ok_or_else(&overflow)?;
    Ok(Some(VaRange::new(base, bytes)))
}

fn refuse(detail: impl Into<String>) -> Error {
    Error::Manifest(detail.into())
}

/// Attach a rank to protobuf failures inside that rank's bundle. A truncated
/// bundle must not be reported as a nameless envelope error.
trait RankResults<T> {
    fn map_rank(self, rank: RankId) -> Result<T>;
}

impl<T> RankResults<T> for std::result::Result<T, Error> {
    fn map_rank(self, rank: RankId) -> Result<T> {
        self.map_err(|error| refuse(format!("rank {rank} section: {error}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pb::{put_bytes, put_msg, put_str, put_tag, put_u64, put_varint};
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // ----------------------------------------------------------- package files

    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("ember-rank-plan-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }

        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn container(manifest: &[u8]) -> Vec<u8> {
        let header = serde_json::json!({
            "__metadata__": {"format": "flare"},
            "flare.payload": {"dtype": "U8", "shape": [0], "data_offsets": [0, 0]},
            "flare.metadata": {
                "dtype": "U8",
                "shape": [manifest.len()],
                "data_offsets": [0, manifest.len()],
            },
        });
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(manifest);
        bytes
    }

    fn open(manifest: &[u8]) -> (TempDir, Package) {
        let dir = TempDir::new();
        let path = dir.path().join("pkg.safetensors");
        std::fs::write(&path, container(manifest)).unwrap();
        let package = Package::open(&path).unwrap();
        (dir, package)
    }

    // ----------------------------------------------------------- wire fixtures

    #[derive(Clone)]
    struct RankSeed {
        tensors: Vec<String>,
        reservations: Vec<(u64, u64)>,
        allocations: Vec<(&'static str, u64, u64)>,
    }

    fn seed(tensors: &[&str], va: u64) -> RankSeed {
        RankSeed {
            tensors: tensors.iter().map(|name| (*name).to_string()).collect(),
            reservations: vec![(va, 0x1000)],
            allocations: vec![("device-000", 0x1000, va)],
        }
    }

    fn tensor(name: &str, allocation: &str, offset: u64) -> Vec<u8> {
        let mut view = Vec::new();
        put_str(&mut view, 1, name);
        put_str(&mut view, 2, "bf16");
        put_u64(&mut view, 3, 2);
        put_u64(&mut view, 4, 4);
        put_u64(&mut view, 5, 1);
        let mut storage = Vec::new();
        put_str(&mut storage, 1, allocation);
        put_u64(&mut storage, 2, offset);
        put_msg(&mut view, 7, &storage);
        view
    }

    fn bundle(seed: &RankSeed) -> Vec<u8> {
        let mut bundle = Vec::new();
        put_bytes(&mut bundle, 1, b"\x0c\x00");
        for (base, bytes) in &seed.reservations {
            let mut row = Vec::new();
            put_u64(&mut row, 1, *base);
            put_u64(&mut row, 2, *bytes);
            put_msg(&mut bundle, 6, &row);
        }
        for (name, bytes, va) in &seed.allocations {
            let mut row = Vec::new();
            put_str(&mut row, 1, name);
            put_u64(&mut row, 2, *bytes);
            if *va != 0 {
                put_u64(&mut row, 7, *va);
            }
            put_msg(&mut bundle, 2, &row);
        }
        let mut catalog = Vec::new();
        put_u64(&mut catalog, 1, 1);
        for (index, name) in seed.tensors.iter().enumerate() {
            put_msg(
                &mut catalog,
                2,
                &tensor(name, seed.allocations[0].0, index as u64 * 16),
            );
        }
        put_msg(&mut bundle, 12, &catalog);
        bundle
    }

    fn rank_group(rank: usize, seed: &RankSeed) -> Vec<u8> {
        let mut body = Vec::new();
        if rank != 0 {
            put_u64(&mut body, 1, rank as u64);
        }
        put_msg(&mut body, 2, &bundle(seed));
        let mut group = Vec::new();
        put_u64(&mut group, 1, 4);
        put_bytes(&mut group, 2, &body);
        group
    }

    fn v6(declared: u64, rebuild_tp: Option<u64>, ranks: &[RankSeed]) -> Vec<u8> {
        let pairs: Vec<(usize, RankSeed)> = ranks.iter().cloned().enumerate().collect();
        v6_with(declared, rebuild_tp, &pairs)
    }

    /// Build a v6 envelope whose rank sections carry an explicit rank field.
    /// The position and the declared rank are separate so a swapped-section
    /// case can be constructed.
    fn v6_with(declared: u64, rebuild_tp: Option<u64>, ranks: &[(usize, RankSeed)]) -> Vec<u8> {
        let mut index = Vec::new();
        if let Some(tp) = rebuild_tp {
            let mut rebuild = Vec::new();
            put_u64(&mut rebuild, 6, tp);
            put_msg(&mut index, 11, &rebuild);
        }
        v6_indexed(declared, &index, ranks)
    }

    /// A v6 envelope whose signed metadata carries `index` as its
    /// `ModelIndex` (absent when empty).
    fn v6_indexed(declared: u64, index: &[u8], ranks: &[(usize, RankSeed)]) -> Vec<u8> {
        let mut top = Vec::new();
        put_u64(&mut top, 1, 6);
        put_bytes(&mut top, 2, &[0x11; 32]);
        put_bytes(&mut top, 3, &[0x22; 32]);

        let mut metadata = Vec::new();
        if !index.is_empty() {
            put_msg(&mut metadata, 1, index);
        }
        if declared != 0 {
            put_u64(&mut metadata, 6, declared);
        }
        for (kind, body) in [(1u64, metadata.as_slice()), (2, &[][..]), (3, &[][..])] {
            let mut group = Vec::new();
            put_u64(&mut group, 1, kind);
            put_bytes(&mut group, 2, body);
            put_msg(&mut top, 4, &group);
        }
        for (rank, seed) in ranks {
            put_msg(&mut top, 5, &rank_group(*rank, seed));
        }
        top
    }

    fn v4(ranks: &[(usize, RankSeed)]) -> Vec<u8> {
        let mut man = Vec::new();
        put_u64(&mut man, 1, 4);
        put_bytes(&mut man, 2, &[0x11; 32]);
        put_bytes(&mut man, 3, &[0x22; 32]);
        for (rank, seed) in ranks {
            let mut body = Vec::new();
            if *rank != 0 {
                put_u64(&mut body, 1, *rank as u64);
            }
            put_msg(&mut body, 2, &bundle(seed));
            let mut record = Vec::new();
            put_u64(&mut record, 1, 4);
            put_bytes(&mut record, 2, &body);
            put_msg(&mut man, 5, &record);
        }
        man
    }

    // ----------------------------------------------------------- positive cases

    #[test]
    fn a_two_rank_plan_returns_only_the_selected_ranks_tensors_and_ranges() {
        let manifest = v6(
            2,
            None,
            &[
                seed(&["layers.0.attn.q"], 0x1000_0000),
                seed(&["layers.0.attn.k"], 0x2000_0000),
            ],
        );
        let table = RankTable::parse(&manifest).unwrap();
        assert_eq!(table.declared_tp, 2);
        assert_eq!(table.sections.len(), 2);

        let plan = RankPlan::from_manifest(&manifest, 1).unwrap();
        assert_eq!(plan.rank, 1);
        assert_eq!(plan.declared_tp, 2);
        assert_eq!(plan.section_count, 2);
        assert_eq!(plan.tensors.len(), 1);
        assert_eq!(plan.tensors[0].name, "layers.0.attn.k");
        assert_eq!(plan.tensors[0].bytes, 8);
        assert_eq!(plan.tensors[0].allocation, "device-000");
        assert_eq!(plan.devices.len(), 1);
        assert_eq!(plan.devices[0].va, 0x2000_0000);
        assert_eq!(plan.va_ranges, vec![VaRange::new(0x2000_0000, 0x1000)]);
    }

    #[test]
    fn for_rank_reads_a_real_package_container() {
        let manifest = v6(2, None, &[seed(&["w0"], 0x1000), seed(&["w1"], 0x2000)]);
        let (_dir, package) = open(&manifest);
        let plan = RankPlan::for_rank(&package, 0).unwrap();
        assert_eq!(plan.rank, 0);
        assert_eq!(plan.tensors[0].name, "w0");
        assert_eq!(plan.va_ranges[0].base, 0x1000);
    }

    #[test]
    fn a_fixed_wire_fixture_pins_the_rank_catalog_fields() {
        // Hand-encoded from the documented schema, independent of the fixture
        // writers above: two ranks, field-12 RebuildWeights, one tensor each,
        // reservations at 0x1000 and 0x2000.
        let bytes = hex::decode(concat!(
            "080612201111111111111111111111111111111111111111111111111111111111111111",
            "1a2022222222222222222222222222222222222222222222222222222222222222222206",
            "0801120230022204080212002204080312002a4e0804124a12480a020c0012120a0a64",
            "65766963652d30303010802038802032060880201080206226080112220a02773012",
            "046266313618022201042a01013a0e0a0a6465766963652d30303010002a50080412",
            "4c080112480a020c0012120a0a6465766963652d3030301080203880403206088040",
            "1080206226080112220a02773112046266313618022201042a01013a0e0a0a646576",
            "6963652d3030301000"
        ))
        .unwrap();
        let plan = RankPlan::from_manifest(&bytes, 1).unwrap();
        assert_eq!(plan.declared_tp, 2);
        assert_eq!(plan.section_count, 2);
        assert_eq!(plan.tensors.len(), 1);
        assert_eq!(plan.tensors[0].name, "w1");
        assert_eq!(plan.tensors[0].allocation, "device-000");
        assert_eq!(plan.devices[0].va, 0x2000);
        assert_eq!(plan.va_ranges, vec![VaRange::new(0x2000, 0x1000)]);
    }

    #[test]
    fn v4_sections_are_selected_by_signed_rank_not_position() {
        // Format-4 section signatures cover the payload, not the record
        // position; `RankSet` sorts by the signed rank field. The plan reader
        // must do the same.
        let a = seed(&["w0"], 0x1000);
        let b = seed(&["w1"], 0x2000);
        let manifest = v4(&[(1, b), (0, a)]);
        let table = RankTable::parse(&manifest).unwrap();
        assert_eq!(table.declared_tp, 2);
        assert_eq!(table.sections[0].rank, 0);
        let plan = RankPlan::from_manifest(&manifest, 1).unwrap();
        assert_eq!(plan.tensors[0].name, "w1");
        assert_eq!(plan.va_ranges[0].base, 0x2000);
    }

    #[test]
    fn a_v4_duplicate_rank_is_refused_by_name() {
        let manifest = v4(&[(0, seed(&["w0"], 0x1000)), (0, seed(&["w1"], 0x2000))]);
        let error = RankPlan::from_manifest(&manifest, 0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("rank 0"), "{error}");
        assert!(error.contains("more than one rank section"), "{error}");
    }

    // ----------------------------------------------------------- negative cases

    #[test]
    fn rank_outside_range_names_the_rank_and_the_declared_count() {
        let manifest = v6(2, None, &[seed(&["w0"], 0x1000), seed(&["w1"], 0x2000)]);
        let error = RankPlan::from_manifest(&manifest, 2)
            .unwrap_err()
            .to_string();
        assert!(error.contains("rank 2"), "{error}");
        assert!(error.contains("outside 0..2"), "{error}");
        assert!(error.contains("declares 2 rank"), "{error}");
    }

    #[test]
    fn a_truncated_section_names_the_declared_tp_and_the_actual_count() {
        // The metadata still declares two ranks; only one signed section is present.
        let manifest = v6(2, None, &[seed(&["w0"], 0x1000)]);
        let error = RankPlan::from_manifest(&manifest, 0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("declares tp=2"), "{error}");
        assert!(error.contains("carries 1 rank section"), "{error}");
        assert!(error.contains("missing rank 1"), "{error}");
    }

    #[test]
    fn a_swapped_section_names_the_section_and_the_rank_it_declares() {
        // Section 0 is rank 1's body; section 1 is rank 0's. The rank fields move
        // with the bodies, so only order can catch the swap.
        let a = seed(&["w0"], 0x1000);
        let b = seed(&["w1"], 0x2000);
        let manifest = v6_with(2, None, &[(1, b), (0, a)]);
        let error = RankPlan::from_manifest(&manifest, 0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("section 0"), "{error}");
        assert!(error.contains("rank 1"), "{error}");
        assert!(error.contains("rank order"), "{error}");
    }

    #[test]
    fn a_truncated_rank_bundle_names_the_rank() {
        let mut body = Vec::new();
        put_u64(&mut body, 1, 0);
        // Field 2 says 32 bytes; only 3 are present.
        put_tag(&mut body, 2, 2);
        put_varint(&mut body, 32);
        body.extend_from_slice(b"abc");
        let mut group = Vec::new();
        put_u64(&mut group, 1, 4);
        put_bytes(&mut group, 2, &body);
        let mut top = Vec::new();
        put_u64(&mut top, 1, 6);
        let mut metadata = Vec::new();
        put_u64(&mut metadata, 6, 1);
        let mut mg = Vec::new();
        put_u64(&mut mg, 1, 1);
        put_bytes(&mut mg, 2, &metadata);
        put_msg(&mut top, 4, &mg);
        put_msg(&mut top, 4, &[]);
        put_msg(&mut top, 4, &[]);
        put_msg(&mut top, 5, &group);

        let error = RankPlan::from_manifest(&top, 0).unwrap_err().to_string();
        assert!(error.contains("rank 0"), "{error}");
        assert!(error.contains("truncated"), "{error}");
    }

    #[test]
    fn duplicate_tensor_ownership_names_the_tensor_and_both_ranks() {
        let manifest = v6(
            2,
            None,
            &[
                seed(&["layers.0.shared"], 0x1000),
                seed(&["layers.0.shared"], 0x2000),
            ],
        );
        let error = RankPlan::from_manifest(&manifest, 0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("layers.0.shared"), "{error}");
        assert!(error.contains("rank 0"), "{error}");
        assert!(error.contains("rank 1"), "{error}");
        assert!(error.contains("one owner"), "{error}");
    }

    #[test]
    fn duplicate_tensor_ownership_within_one_rank_is_refused() {
        let manifest = v6(1, None, &[seed(&["layers.0.w", "layers.0.w"], 0x1000)]);
        let error = RankPlan::from_manifest(&manifest, 0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("rank 0"), "{error}");
        assert!(error.contains("layers.0.w"), "{error}");
        assert!(error.contains("more than once"), "{error}");
    }

    #[test]
    fn overlapping_va_ranges_name_both_ranks() {
        let mut a = seed(&["w0"], 0x1000);
        a.reservations = vec![(0x1000, 0x1000)];
        // The allocations are disjoint; only the reservations overlap.
        a.allocations = vec![("device-000", 0x1000, 0x4000_0000)];
        let mut b = seed(&["w1"], 0x1800);
        b.reservations = vec![(0x1800, 0x1000)];
        b.allocations = vec![("device-000", 0x1000, 0x5000_0000)];
        let manifest = v6(2, None, &[a, b]);
        let error = RankPlan::from_manifest(&manifest, 0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("rank 0"), "{error}");
        assert!(error.contains("rank 1"), "{error}");
        assert!(error.contains("reservation"), "{error}");
        assert!(error.contains("overlaps"), "{error}");
        assert!(error.contains("0x1000"), "{error}");
        assert!(error.contains("0x1800"), "{error}");
    }

    #[test]
    fn a_tensor_referencing_an_unknown_allocation_is_refused_by_name() {
        // A bundle with one declared allocation and a catalog that names a
        // different one.
        let mut bundle = Vec::new();
        put_bytes(&mut bundle, 1, b"\x0c\x00");
        let mut row = Vec::new();
        put_str(&mut row, 1, "device-000");
        put_u64(&mut row, 2, 0x1000);
        put_u64(&mut row, 7, 0x1000);
        put_msg(&mut bundle, 2, &row);
        let mut catalog = Vec::new();
        put_u64(&mut catalog, 1, 1);
        put_msg(&mut catalog, 2, &tensor("w0", "device-999", 0));
        put_msg(&mut bundle, 12, &catalog);

        let mut body = Vec::new();
        put_msg(&mut body, 2, &bundle);
        let mut group = Vec::new();
        put_u64(&mut group, 1, 4);
        put_bytes(&mut group, 2, &body);
        let mut top = Vec::new();
        put_u64(&mut top, 1, 6);
        let mut metadata = Vec::new();
        put_u64(&mut metadata, 6, 1);
        let mut mg = Vec::new();
        put_u64(&mut mg, 1, 1);
        put_bytes(&mut mg, 2, &metadata);
        put_msg(&mut top, 4, &mg);
        put_msg(&mut top, 4, &[]);
        put_msg(&mut top, 4, &[]);
        put_msg(&mut top, 5, &group);

        let error = RankPlan::from_manifest(&top, 0).unwrap_err().to_string();
        assert!(error.contains("rank 0"), "{error}");
        assert!(error.contains("w0"), "{error}");
        assert!(error.contains("device-999"), "{error}");
        assert!(error.contains("does not declare"), "{error}");
    }

    #[test]
    fn a_rebuild_tp_disagreement_is_refused_by_value() {
        let manifest = v6(2, Some(4), &[seed(&["w0"], 0x1000), seed(&["w1"], 0x2000)]);
        let error = RankPlan::from_manifest(&manifest, 0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("rebuild manifest declares tp=4"), "{error}");
        assert!(error.contains("declares 2 rank"), "{error}");
    }

    /// A new export writes no rebuild record; the width in its preparation
    /// parameters is cross-checked the same way.
    #[test]
    fn a_preparation_tp_disagreement_is_refused_by_value() {
        let index = |tp: u64| {
            let mut oneof = Vec::new();
            put_u64(&mut oneof, 3, tp);
            let mut parameter = Vec::new();
            put_str(&mut parameter, 1, "tensor_parallel");
            put_msg(&mut parameter, 3, &oneof);
            let mut preparation = Vec::new();
            put_msg(&mut preparation, 8, &parameter);
            let mut index = Vec::new();
            put_msg(&mut index, 12, &preparation);
            index
        };
        let ranks = [(0, seed(&["w0"], 0x1000)), (1, seed(&["w1"], 0x2000))];
        let manifest = v6_indexed(2, &index(4), &ranks);
        let error = RankPlan::from_manifest(&manifest, 0)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("preparation manifest declares tp=4"),
            "{error}"
        );
        assert!(error.contains("declares 2 rank"), "{error}");
        let agreeing = v6_indexed(2, &index(2), &ranks);
        RankPlan::from_manifest(&agreeing, 0).expect("an agreeing preparation width loads");
    }

    #[test]
    fn a_rank_without_a_tensor_section_is_refused() {
        let empty = RankSeed {
            tensors: Vec::new(),
            reservations: vec![(0x2000, 0x1000)],
            allocations: vec![("device-000", 0x1000, 0x2000)],
        };
        let manifest = v6(2, None, &[seed(&["w0"], 0x1000), empty]);
        let error = RankPlan::from_manifest(&manifest, 0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("rank 1"), "{error}");
        assert!(error.contains("no per-rank tensor section"), "{error}");
    }

    // ----------------------------------------------------------- property

    /// Property: for every partition of a tensor set across ranks, each tensor
    /// name appears in exactly one rank's section of the parsed table. The
    /// generator covers 1..=4 ranks and 1..=12 tensors and every rotation of the
    /// partition; the duplicate case is pinned separately.
    #[test]
    fn every_tensor_is_owned_by_exactly_one_rank_across_all_ranks() {
        for ranks in 1..=4usize {
            // Keep at least one tensor per rank so the multi-rank non-empty
            // catalog check is exercised.
            for total in ranks..=12usize {
                for rotation in 0..ranks {
                    let names: Vec<String> =
                        (0..total).map(|i| format!("layers.{i}.weight")).collect();
                    let mut seeds: Vec<RankSeed> = (0..ranks)
                        .map(|rank| {
                            let va = 0x1000_0000 + (rank as u64) * 0x1000_0000;
                            RankSeed {
                                tensors: Vec::new(),
                                reservations: vec![(va, 0x1000)],
                                allocations: vec![("device-000", 0x1000, va)],
                            }
                        })
                        .collect();
                    for (i, name) in names.iter().enumerate() {
                        let owner = (i + rotation) % ranks;
                        seeds[owner].tensors.push(name.clone());
                    }
                    let manifest = v6(ranks as u64, None, &seeds);
                    let table = RankTable::parse(&manifest).unwrap();
                    table.plan(0).unwrap();

                    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
                    for section in &table.sections {
                        for tensor in &section.tensors {
                            *counts.entry(&tensor.name).or_default() += 1;
                        }
                    }
                    assert_eq!(counts.len(), total);
                    for (name, count) in counts {
                        assert_eq!(count, 1, "{name} is owned {count} times");
                    }
                }
            }
        }
    }

    #[test]
    fn cross_rank_sweep_catches_overlap_hidden_by_same_rank_nesting() {
        // Rank 0 owns an outer interval [0x1000, 0x9000) and a shorter nested
        // interval [0x2000, 0x3000). Rank 1's [0x5000, 0x6000) does not overlap
        // the nested interval, only the outer one; the sweep-line must catch it
        // and normalize first_rank < second_rank regardless of input order.
        let hit = find_cross_rank_overlap([
            (0x5000, 0x6000, 1, "r1-mid"),
            (0x1000, 0x9000, 0, "r0-outer"),
            (0x2000, 0x3000, 0, "r0-inner"),
        ]);
        assert_eq!(hit, Some(((0, "r0-outer"), (1, "r1-mid"))));

        // Same-rank nesting with a third rank overlapping the second-largest
        // distinct-rank active interval (exercises the `best2` branch).
        let hit_best2 = find_cross_rank_overlap([
            (0x1000, 0x9000, 0, "r0-outer"),
            (0x9000, 0x1_0000, 1, "r1-after"),
            (0x9500, 0x9800, 1, "r1-inner"),
            (0x9600, 0x9700, 2, "r2-hit"),
        ]);
        assert_eq!(hit_best2, Some(((1, "r1-after"), (2, "r2-hit"))));

        // Touching intervals across ranks and same-rank overlaps are disjoint
        // across ranks; empty/degenerate intervals are ignored.
        let clean = find_cross_rank_overlap([
            (0x1000, 0x5000, 0, "r0-a"),
            (0x2000, 0x4000, 0, "r0-b"),
            (0x5000, 0x8000, 1, "r1-touch"),
            (0x6000, 0x6000, 2, "r2-empty"),
            (u64::MAX, u64::MAX, 2, "r2-max"),
        ]);
        assert_eq!(clean, None);
    }

    #[test]
    fn parse_rebuild_tensor_malformed_duplicate_field_preserves_first_wins_parity() {
        // Encode a tensor entry where field 3 (element_bytes) appears TWICE:
        // first with a malformed Length-delimited wire type (tag (3<<3)|2 = 0x1a),
        // then with a valid Varint = 2 (tag (3<<3)|0 = 0x18).
        // `Msg::u64_or(3, 0)` returns the FIRST field (wire mismatch -> None -> default 0),
        // NOT the later valid varint. Single-pass `Option<Field<'_>>` must match identically.
        let mut storage = Vec::new();
        // storage.1 = "dev0"
        storage.extend_from_slice(&[0x0a, 0x04, b'd', b'e', b'v', b'0']);
        // storage.2 (1st occurrence): malformed len-delimited bytes (tag (2<<3)|2 = 0x12)
        storage.extend_from_slice(&[0x12, 0x01, 0x08]);
        // storage.2 (2nd occurrence): valid varint = 64 (tag (2<<3)|0 = 0x10)
        storage.extend_from_slice(&[0x10, 64]);

        let mut raw = Vec::new();
        // field 1: name = "t0"
        raw.extend_from_slice(&[0x0a, 0x02, b't', b'0']);
        // field 2: dtype = "BF16"
        raw.extend_from_slice(&[0x12, 0x04, b'B', b'F', b'1', b'6']);
        // field 3 (1st occurrence): malformed len-delimited bytes
        raw.extend_from_slice(&[0x1a, 0x01, 0x02]);
        // field 3 (2nd occurrence): valid varint = 2
        raw.extend_from_slice(&[0x18, 0x02]);
        // field 4: shape = [4] (varint)
        raw.extend_from_slice(&[0x20, 0x04]);
        // field 7: storage submessage (tag (7<<3)|2 = 0x3a)
        raw.push(0x3a);
        raw.push(storage.len() as u8);
        raw.extend_from_slice(&storage);

        let dev = DeviceRange {
            name: "dev0".into(),
            va: 0x1000,
            bytes: 4096,
            memory: 0,
        };
        let mut device_map = fast_map_with_capacity(1);
        device_map.insert(dev.name.as_str(), &dev);
        let mut last_device = None;
        let tensor =
            parse_rebuild_tensor(Msg::new(&raw), 0, 0, &device_map, &mut last_device).unwrap();
        assert_eq!(
            tensor.bytes, 0,
            "first malformed wire-type occurrence of element_bytes must win and default to 0"
        );
        assert_eq!(
            tensor.offset, 0,
            "first malformed wire-type occurrence of storage.offset must win and default to 0"
        );
    }
}
