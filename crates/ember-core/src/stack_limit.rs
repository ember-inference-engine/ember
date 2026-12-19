//! Automatic static ELF64 cubin stack-limit analysis for CUDA contexts.
//!
//! Packages record the exporting CUDA context's `CU_LIMIT_STACK_SIZE` (commonly
//! the 1,024-byte driver default). Because the CUDA driver allocates per-thread
//! local-memory stack backing across every resident hardware thread on the GPU,
//! a limit far above what any registered kernel requires consumes hundreds of
//! MiB of device VRAM on high-SM-count cards that can otherwise back KV cache
//! pages.
//!
//! This module statically analyzes ELF64 cubin metadata:
//! - `.nv.info` per-symbol `EIATTR_FRAME_SIZE` (`0x11`),
//!   `EIATTR_MIN_STACK_SIZE` (`0x12`), and `EIATTR_MAX_STACK_SIZE` (`0x23`),
//! - per-function `.nv.info.<fn>` `EIATTR_CRS_STACK_SIZE` (`0x1e`) unbounded
//!   sentinels and `EIATTR_EXTERNS` (`0x0f`) unresolved external calls
//!   (permitting only CUDA's fatal non-returning `__assertfail`),
//! - `.nv.local.<sym>` NOBITS section sizes,
//! - `SHT_CUDA_CALLGRAPH` subsections (rejecting misaligned sections,
//!   non-direct subsections, and cycles while bounding direct-call DAG paths),
//! - `SHT_CUDA_PROTOTYPE` sections (failing closed on indirect-call
//!   prototypes).
//!
//! Every analysis failure or unbounded kernel fails closed, leaving the
//! package's recorded `CU_LIMIT_STACK_SIZE` untouched.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use crate::manifest::CudaLimit;

/// `CUlimit` id of `CU_LIMIT_STACK_SIZE`.
pub const STACK_LIMIT_ID: u64 = 0;

/// Minimum non-zero per-thread stack size (in bytes) chosen by automatic ELF64
/// stack sizing, matching the 32-byte CUDA local-memory stride floor.
pub const MIN_AUTO_STACK_LIMIT: u64 = 32;

/// Alignment granularity (in bytes) for automatic per-thread stack sizing.
pub const AUTO_STACK_ALIGNMENT: u64 = 32;

/// Outcome of automatic ELF64 cubin stack-limit sizing when a package's stack
/// limit can be safely lowered below the recorded value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoStackLimit {
    /// New `CU_LIMIT_STACK_SIZE` in bytes per thread (strictly below `recorded`).
    pub target: usize,
    /// Largest statically verified per-thread stack need across all checked
    /// kernels.
    pub max_verified: u64,
    /// Original `CU_LIMIT_STACK_SIZE` recorded in the package's context limits.
    pub recorded: usize,
}

/// Per-thread stack bytes of each kernel in one cubin, keyed by symbol name;
/// `None` marks a symbol whose call-tree stack requirement cannot be bounded
/// statically.
pub type StackNeeds = HashMap<String, Option<u64>>;

const SHT_SYMTAB: u32 = 2;
const SHT_NOBITS: u32 = 8;
const SHF_WRITE: u64 = 0x1;
const SHT_CUDA_INFO: u32 = 0x7000_0000;
const SHT_CUDA_CALLGRAPH: u32 = 0x7000_0001;
const SHT_CUDA_PROTOTYPE: u32 = 0x7000_0002;
const EIFMT_SVAL: u8 = 4;
// CUDA ELF ABI attribute codes:
// 0x0f = EIATTR_EXTERNS, 0x11 = EIATTR_FRAME_SIZE,
// 0x12 = EIATTR_MIN_STACK_SIZE, 0x1e = EIATTR_CRS_STACK_SIZE,
// 0x23 = EIATTR_MAX_STACK_SIZE.
const EIATTR_EXTERNS: u8 = 0x0f;
const EIATTR_FRAME_SIZE: u8 = 0x11;
const EIATTR_MIN_STACK_SIZE: u8 = 0x12;
const EIATTR_CRS_STACK_SIZE: u8 = 0x1e;
const EIATTR_MAX_STACK_SIZE: u8 = 0x23;
const CG_DIRECT_SENTINEL: u32 = 0xffff_ffff;
const CG_SUBSECTION_MIN: u32 = 0xffff_fff0;
const UNBOUNDED_SENTINEL: u32 = 0xffff_ffff;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;
const STT_FUNC: u8 = 2;

/// Return the recorded `CU_LIMIT_STACK_SIZE` from a package's context limits,
/// if present and representable as `usize`.
#[must_use]
pub fn recorded_stack_limit(limits: &[CudaLimit]) -> Option<usize> {
    limits
        .iter()
        .find(|limit| limit.id == STACK_LIMIT_ID)
        .and_then(|limit| usize::try_from(limit.value).ok())
}

/// Align `bytes` up to [`AUTO_STACK_ALIGNMENT`] with a floor of
/// [`MIN_AUTO_STACK_LIMIT`].
#[must_use]
pub fn align_stack_limit(bytes: u64) -> Option<usize> {
    let needed = bytes.max(MIN_AUTO_STACK_LIMIT);
    let aligned = needed.checked_add(AUTO_STACK_ALIGNMENT - 1)? & !(AUTO_STACK_ALIGNMENT - 1);
    usize::try_from(aligned).ok()
}

/// Compute a strictly smaller safe `CU_LIMIT_STACK_SIZE` from `recorded` and
/// `max_verified`. Returns `None` if the aligned requirement is `>= recorded`
/// or overflows `usize`.
#[must_use]
pub fn automatic_stack_limit(recorded: usize, max_verified: u64) -> Option<AutoStackLimit> {
    let aligned = align_stack_limit(max_verified)?;
    let target = recorded.min(aligned);
    if target >= recorded {
        return None;
    }
    Some(AutoStackLimit {
        target,
        max_verified,
        recorded,
    })
}

/// Internal non-cryptographic FxHash-style byte-slice hasher for ELF cubin
/// section/symbol name tables during static stack-limit analysis (never used
/// for untrusted network hash tables).
#[derive(Default)]
struct FastBytesHasher(u64);

impl FastBytesHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FastBytesHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.mix(u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]));
        }
        let rem = chunks.remainder();
        let mut tail = 0u64;
        for (shift, &b) in rem.iter().enumerate() {
            tail |= u64::from(b) << (shift * 8);
        }
        if !rem.is_empty() {
            self.mix(tail);
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
}

/// Internal SplitMix64 hasher for sparse `u32` ELF symbol indices.
#[derive(Default)]
struct FastU32Hasher(u64);

impl Hasher for FastU32Hasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u32(u32::from(b));
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        let mut z = self
            .0
            .wrapping_add(u64::from(i))
            .wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type FastBytesMap<K, V> = HashMap<K, V, BuildHasherDefault<FastBytesHasher>>;
type FastBytesSet<K> = HashSet<K, BuildHasherDefault<FastBytesHasher>>;
type FastU32Map<V> = HashMap<u32, V, BuildHasherDefault<FastU32Hasher>>;

#[inline]
fn fast_hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = FastBytesHasher::default();
    h.write_usize(bytes.len());
    h.write(bytes);
    h.finish()
}

/// Dense symbol-index array limit: cubins up to 65,536 symbols use direct
/// `O(1)` array indexing for stack records, callgraph CSR, and DAG memoization;
/// larger synthetic symbol tables fall back cleanly to compact maps.
const DENSE_SYM_LIMIT: usize = 65_536;

const FLAG_PRESENT: u8 = 1 << 0;
const FLAG_FRAME: u8 = 1 << 1;
const FLAG_MIN: u8 = 1 << 2;
const FLAG_MAX: u8 = 1 << 3;
const FLAG_UNBOUNDED: u8 = 1 << 4;

/// Compact 16-byte per-symbol stack accumulator (matching the exact `u32`
/// range and sentinel rules of `.nv.info` stack records).
#[derive(Default, Clone, Copy)]
struct SymbolStack {
    frame: u32,
    min_stack: u32,
    max_stack: u32,
    flags: u8,
}

impl SymbolStack {
    #[inline]
    fn is_present(&self) -> bool {
        (self.flags & FLAG_PRESENT) != 0
    }

    #[inline]
    fn record_frame(&mut self, value: u32) {
        self.flags |= FLAG_PRESENT;
        if value == UNBOUNDED_SENTINEL {
            self.flags |= FLAG_UNBOUNDED;
        } else if (self.flags & FLAG_FRAME) == 0 || value > self.frame {
            self.frame = value;
            self.flags |= FLAG_FRAME;
        }
    }

    #[inline]
    fn record_min(&mut self, value: u32) {
        self.flags |= FLAG_PRESENT;
        if value == UNBOUNDED_SENTINEL {
            self.flags |= FLAG_UNBOUNDED;
        } else if (self.flags & FLAG_MIN) == 0 || value > self.min_stack {
            self.min_stack = value;
            self.flags |= FLAG_MIN;
        }
    }

    #[inline]
    fn record_max(&mut self, value: u32) {
        self.flags |= FLAG_PRESENT;
        if value == UNBOUNDED_SENTINEL {
            self.flags |= FLAG_UNBOUNDED;
        } else if (self.flags & FLAG_MAX) == 0 || value > self.max_stack {
            self.max_stack = value;
            self.flags |= FLAG_MAX;
        }
    }

    /// Own frame size for callee DAG path accumulation (prefers `frame`,
    /// falling back to `max_stack`/`min_stack` only when `frame` is absent).
    #[inline]
    fn own_frame(&self) -> Option<u64> {
        if (self.flags & FLAG_UNBOUNDED) != 0 {
            return None;
        }
        if (self.flags & FLAG_FRAME) != 0 {
            Some(u64::from(self.frame))
        } else if (self.flags & FLAG_MAX) != 0 {
            Some(u64::from(self.max_stack))
        } else if (self.flags & FLAG_MIN) != 0 {
            Some(u64::from(self.min_stack))
        } else {
            None
        }
    }

    /// Static call-tree bound for an entry symbol. Requires
    /// `EIATTR_MIN_STACK_SIZE` or `EIATTR_MAX_STACK_SIZE` because frame-only
    /// records exclude callees.
    #[inline]
    fn entry_bound(&self) -> Option<u64> {
        if (self.flags & FLAG_UNBOUNDED) != 0 {
            return None;
        }
        let has_min = (self.flags & FLAG_MIN) != 0;
        let has_max = (self.flags & FLAG_MAX) != 0;
        if !has_min && !has_max {
            return None;
        }
        let mut bound = if has_min && has_max {
            self.min_stack.max(self.max_stack)
        } else if has_min {
            self.min_stack
        } else {
            self.max_stack
        };
        if (self.flags & FLAG_FRAME) != 0 {
            bound = bound.max(self.frame);
        }
        Some(u64::from(bound))
    }
}

#[inline]
fn read<const N: usize>(image: &[u8], offset: usize) -> Result<[u8; N], String> {
    offset
        .checked_add(N)
        .and_then(|end| image.get(offset..end))
        .and_then(|bytes| bytes.try_into().ok())
        .ok_or_else(|| "cubin is truncated".to_owned())
}

#[inline]
fn u16_at(image: &[u8], offset: usize) -> Result<u16, String> {
    read::<2>(image, offset).map(u16::from_le_bytes)
}

#[cfg(test)]
#[inline]
fn u32_at(image: &[u8], offset: usize) -> Result<u32, String> {
    read::<4>(image, offset).map(u32::from_le_bytes)
}

#[inline]
fn u64_at(image: &[u8], offset: usize) -> Result<u64, String> {
    read::<8>(image, offset).map(u64::from_le_bytes)
}

#[inline]
fn le_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
fn le_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

/// Pure safe 8-byte SWAR zero-byte search (Mycroft's algorithm) for fast
/// NUL-terminated ELF string-table slicing without `unsafe`.
#[inline]
fn find_zero_byte(bytes: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    let chunks = bytes.chunks_exact(8);
    for chunk in chunks {
        let w = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let has_zero = w.wrapping_sub(0x0101_0101_0101_0101) & !w & 0x8080_8080_8080_8080;
        if has_zero != 0 {
            return Some(i + (has_zero.trailing_zeros() as usize >> 3));
        }
        i += 8;
    }
    for (j, &b) in bytes[i..].iter().enumerate() {
        if b == 0 {
            return Some(i + j);
        }
    }
    None
}

#[inline]
fn c_string(table: &[u8], offset: usize) -> Result<&[u8], String> {
    let tail = table
        .get(offset..)
        .ok_or_else(|| "cubin string offset out of range".to_owned())?;
    let end = find_zero_byte(tail).ok_or_else(|| "cubin string is unterminated".to_owned())?;
    Ok(&tail[..end])
}

/// Validated ELF64 section-header table metadata providing zero-allocation
/// single-pass header access and bounds checking.
struct ElfSectionTable<'a> {
    image: &'a [u8],
    table: usize,
    entry: usize,
    count: usize,
    shstrtab: &'a [u8],
}

#[derive(Clone, Copy)]
struct RawSection<'a> {
    name_off: u32,
    kind: u32,
    flags: u64,
    link: u32,
    data: &'a [u8],
    size: u64,
}

impl<'a> ElfSectionTable<'a> {
    fn parse(image: &'a [u8]) -> Result<Self, String> {
        if !image.starts_with(b"\x7fELF") || image.get(4) != Some(&2) || image.get(5) != Some(&1) {
            return Err("module image is not a little-endian ELF64 cubin".into());
        }
        let table =
            usize::try_from(u64_at(image, 0x28)?).map_err(|_| "cubin section table overflows")?;
        let entry = u16_at(image, 0x3a)? as usize;
        let count = u16_at(image, 0x3c)? as usize;
        let names = u16_at(image, 0x3e)? as usize;
        if entry < 64 || names >= count {
            return Err("cubin section table is malformed".into());
        }
        let table_bytes = count
            .checked_mul(entry)
            .ok_or("cubin section table overflows")?;
        let table_end = table
            .checked_add(table_bytes)
            .ok_or("cubin section table overflows")?;
        if table_end > image.len() {
            return Err("cubin is truncated".into());
        }
        let mut this = Self {
            image,
            table,
            entry,
            count,
            shstrtab: &image[0..0],
        };
        this.shstrtab = this.raw_section(names)?.data;
        Ok(this)
    }

    #[inline]
    fn raw_section(&self, index: usize) -> Result<RawSection<'a>, String> {
        // `table + count * entry <= image.len()` and `entry >= 64` were
        // verified in `parse`.
        let header = self.table + index * self.entry;
        let hdr = &self.image[header..header + 44];
        let name_off = le_u32(hdr, 0);
        let kind = le_u32(hdr, 4);
        let flags = le_u64(hdr, 8);
        let offset = le_u64(hdr, 24);
        let size = le_u64(hdr, 32);
        let link = le_u32(hdr, 40);
        let data = if kind == SHT_NOBITS {
            &self.image[0..0]
        } else {
            let start = usize::try_from(offset).map_err(|_| "cubin section offset overflows")?;
            let end = usize::try_from(offset.checked_add(size).ok_or("cubin section overflows")?)
                .map_err(|_| "cubin section overflows")?;
            self.image
                .get(start..end)
                .ok_or("cubin section lies outside the image")?
        };
        Ok(RawSection {
            name_off,
            kind,
            flags,
            link,
            data,
            size,
        })
    }
}

#[inline]
fn symbol_entry<'a>(
    symtab: &[u8],
    strtab: &'a [u8],
    index: u32,
) -> Result<(&'a [u8], u8, u16), String> {
    let entry = (index as usize)
        .checked_mul(24)
        .ok_or("cubin symbol index overflows")?;
    let end = entry
        .checked_add(24)
        .ok_or("cubin symbol index overflows")?;
    let rec = symtab
        .get(entry..end)
        .ok_or_else(|| "cubin is truncated".to_owned())?;
    let name_off = le_u32(rec, 0) as usize;
    let info = rec[4];
    let shndx = u16::from_le_bytes([rec[6], rec[7]]);
    Ok((c_string(strtab, name_off)?, info, shndx))
}

#[inline]
fn symbol_name<'a>(symtab: &[u8], strtab: &'a [u8], index: u32) -> Result<&'a [u8], String> {
    let entry = (index as usize)
        .checked_mul(24)
        .ok_or("cubin symbol index overflows")?;
    let end = entry.checked_add(8).ok_or("cubin symbol index overflows")?;
    let rec = symtab
        .get(entry..end)
        .ok_or_else(|| "cubin is truncated".to_owned())?;
    let name_off = le_u32(rec, 0) as usize;
    c_string(strtab, name_off)
}

fn symbol_count(symtab: &[u8]) -> Result<usize, String> {
    if !symtab.len().is_multiple_of(24) {
        return Err("cubin symbol table has misaligned length".into());
    }
    Ok(symtab.len() / 24)
}

/// Relevant slices extracted in one zero-`Section`-`Vec` pass over the ELF64
/// section headers.
struct ParsedCubinSections<'a> {
    symtab: &'a [u8],
    strtab: &'a [u8],
    sym_count: usize,
    nv_info: Vec<&'a [u8]>,
    nv_info_fns: Vec<(&'a [u8], &'a [u8])>,
    callgraphs: Vec<&'a [u8]>,
    nv_locals: Vec<(&'a [u8], u64)>,
    has_prototype: bool,
}

impl<'a> ParsedCubinSections<'a> {
    fn parse(image: &'a [u8]) -> Result<Self, String> {
        let table = ElfSectionTable::parse(image)?;
        let mut symtab_raw: Option<(&'a [u8], u32)> = None;
        let mut nv_info = Vec::new();
        let mut nv_info_fns = Vec::new();
        let mut callgraphs = Vec::new();
        let mut nv_locals = Vec::new();
        let mut has_prototype = false;

        // First validate all section data ranges (exact error precedence with
        // the prior `sections(image)` pass), then resolve names; actually we
        // can validate data and locate `symtab` in pass 1 and resolve names
        // right away when `table.shstrtab` was already extracted.
        for index in 0..table.count {
            let raw = table.raw_section(index)?;
            let name = c_string(table.shstrtab, raw.name_off as usize)?;
            match raw.kind {
                SHT_SYMTAB => {
                    if symtab_raw.is_none() {
                        symtab_raw = Some((raw.data, raw.link));
                    }
                }
                SHT_CUDA_INFO => {
                    if name == b".nv.info" {
                        nv_info.push(raw.data);
                    } else if let Some(fn_name) = name.strip_prefix(b".nv.info.") {
                        nv_info_fns.push((fn_name, raw.data));
                    }
                }
                SHT_CUDA_CALLGRAPH => {
                    callgraphs.push(raw.data);
                }
                SHT_CUDA_PROTOTYPE => {
                    has_prototype = true;
                }
                _ => {}
            }
            if let Some(local_name) = name.strip_prefix(b".nv.local.") {
                nv_locals.push((local_name, raw.size));
            }
        }

        let (symtab, strtab_idx) = symtab_raw.ok_or("cubin has no symbol table")?;
        let sym_count = symbol_count(symtab)?;
        let strtab_idx = strtab_idx as usize;
        if strtab_idx >= table.count {
            return Err("cubin symbol table has no string table".into());
        }
        let strtab = table.raw_section(strtab_idx)?.data;

        Ok(Self {
            symtab,
            strtab,
            sym_count,
            nv_info,
            nv_info_fns,
            callgraphs,
            nv_locals,
            has_prototype,
        })
    }
}

/// Adaptive dense-array / fast-sparse storage for `.nv.info` stack records.
enum StackTable {
    Dense {
        entries: Vec<SymbolStack>,
        touched: Vec<u32>,
        overflow: Vec<(u32, SymbolStack)>,
    },
    Sparse(FastU32Map<SymbolStack>),
}

impl StackTable {
    fn new(sym_count: usize, total_nv_info_bytes: usize) -> Self {
        let est_records = total_nv_info_bytes / 12;
        if sym_count <= DENSE_SYM_LIMIT && (sym_count <= 4_096 || total_nv_info_bytes >= sym_count)
        {
            Self::Dense {
                entries: vec![SymbolStack::default(); sym_count],
                touched: Vec::with_capacity(est_records.min(sym_count)),
                overflow: Vec::new(),
            }
        } else {
            Self::Sparse(FastU32Map::with_capacity_and_hasher(
                est_records.min(sym_count.max(16)),
                BuildHasherDefault::default(),
            ))
        }
    }

    #[inline]
    fn get_mut(&mut self, symbol: u32) -> &mut SymbolStack {
        match self {
            Self::Dense {
                entries,
                touched,
                overflow,
            } => {
                let idx = symbol as usize;
                if let Some(slot) = entries.get_mut(idx) {
                    if !slot.is_present() {
                        touched.push(symbol);
                    }
                    slot
                } else {
                    if let Some(pos) = overflow.iter().position(|(s, _)| *s == symbol) {
                        return &mut overflow[pos].1;
                    }
                    overflow.push((symbol, SymbolStack::default()));
                    &mut overflow.last_mut().unwrap().1
                }
            }
            Self::Sparse(map) => map.entry(symbol).or_default(),
        }
    }

    #[inline]
    fn get(&self, symbol: u32) -> Option<&SymbolStack> {
        match self {
            Self::Dense {
                entries, overflow, ..
            } => {
                if let Some(slot) = entries.get(symbol as usize) {
                    slot.is_present().then_some(slot)
                } else {
                    overflow.iter().find(|(s, _)| *s == symbol).map(|(_, v)| v)
                }
            }
            Self::Sparse(map) => map.get(&symbol),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Dense {
                touched, overflow, ..
            } => touched.len() + overflow.len(),
            Self::Sparse(map) => map.len(),
        }
    }

    fn for_each(
        &self,
        mut f: impl FnMut(u32, SymbolStack) -> Result<(), String>,
    ) -> Result<(), String> {
        match self {
            Self::Dense {
                entries,
                touched,
                overflow,
            } => {
                for &sym in touched {
                    f(sym, entries[sym as usize])?;
                }
                for &(sym, rec) in overflow {
                    f(sym, rec)?;
                }
                Ok(())
            }
            Self::Sparse(map) => {
                for (&sym, &rec) in map {
                    f(sym, rec)?;
                }
                Ok(())
            }
        }
    }
}

enum NodeMap {
    Identity(usize),
    Compact {
        sym_to_id: FastU32Map<u32>,
        id_to_sym: Vec<u32>,
    },
}

impl NodeMap {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Identity(n) => *n,
            Self::Compact { id_to_sym, .. } => id_to_sym.len(),
        }
    }

    #[inline]
    fn id_of(&self, sym: u32) -> Option<usize> {
        match self {
            Self::Identity(n) => ((sym as usize) < *n).then_some(sym as usize),
            Self::Compact { sym_to_id, .. } => sym_to_id.get(&sym).map(|&id| id as usize),
        }
    }

    #[inline]
    fn sym_of(&self, id: usize) -> u32 {
        match self {
            Self::Identity(_) => id as u32,
            Self::Compact { id_to_sym, .. } => id_to_sym[id],
        }
    }
}

/// Flat Compressed-Sparse-Row direct callgraph (`1` adjacency buffer instead of
/// `V` per-caller `Vec<u32>` allocations), supporting O(V + E) cycle detection
/// and shared iterative DAG memoization.
struct CallgraphCsr {
    nodes: NodeMap,
    offsets: Vec<u32>,
    adj: Vec<u32>,
    callers: Vec<u32>,
}

impl CallgraphCsr {
    fn from_edges(sym_count: usize, raw_edges: &[(u32, u32)]) -> Self {
        let (nodes, mapped_edges): (NodeMap, Vec<(u32, u32)>) = if sym_count <= DENSE_SYM_LIMIT {
            (NodeMap::Identity(sym_count), Vec::new())
        } else {
            let mut sym_to_id: FastU32Map<u32> = FastU32Map::with_capacity_and_hasher(
                raw_edges.len(),
                BuildHasherDefault::default(),
            );
            let mut id_to_sym: Vec<u32> = Vec::new();
            let mut intern = |sym: u32| -> u32 {
                if let Some(&id) = sym_to_id.get(&sym) {
                    return id;
                }
                let id = id_to_sym.len() as u32;
                sym_to_id.insert(sym, id);
                id_to_sym.push(sym);
                id
            };
            let mut mapped = Vec::with_capacity(raw_edges.len());
            for &(u, v) in raw_edges {
                let uid = intern(u);
                let vid = intern(v);
                mapped.push((uid, vid));
            }
            (
                NodeMap::Compact {
                    sym_to_id,
                    id_to_sym,
                },
                mapped,
            )
        };

        let edge_slice = if mapped_edges.is_empty() {
            raw_edges
        } else {
            mapped_edges.as_slice()
        };
        let n = nodes.len();
        let mut offsets = vec![0u32; n + 1];
        for &(u, _) in edge_slice {
            offsets[u as usize + 1] += 1;
        }
        let mut callers = Vec::new();
        let mut sum = 0u32;
        for u in 0..n {
            let deg = offsets[u + 1];
            offsets[u] = sum;
            if deg > 0 {
                callers.push(u as u32);
                sum += deg;
            }
        }
        offsets[n] = sum;

        let mut adj = vec![0u32; edge_slice.len()];
        let mut cursor = offsets.clone();
        for &(u, v) in edge_slice {
            let pos = cursor[u as usize] as usize;
            adj[pos] = v;
            cursor[u as usize] = (pos + 1) as u32;
        }

        Self {
            nodes,
            offsets,
            adj,
            callers,
        }
    }

    #[inline]
    fn has_outgoing(&self, sym: u32) -> Option<usize> {
        let id = self.nodes.id_of(sym)?;
        (self.offsets[id] < self.offsets[id + 1]).then_some(id)
    }

    fn has_cycle(&self) -> bool {
        let mut color = vec![0u8; self.nodes.len()];
        let mut path: Vec<(u32, u32)> = Vec::new();
        for &start in &self.callers {
            let start_idx = start as usize;
            if color[start_idx] != 0 {
                continue;
            }
            color[start_idx] = 1;
            path.push((start, self.offsets[start_idx]));
            while let Some(&mut (node, ref mut cursor)) = path.last_mut() {
                let end = self.offsets[node as usize + 1];
                if *cursor < end {
                    let callee = self.adj[*cursor as usize];
                    *cursor += 1;
                    match color[callee as usize] {
                        1 => return true,
                        0 => {
                            color[callee as usize] = 1;
                            path.push((callee, self.offsets[callee as usize]));
                        }
                        _ => {}
                    }
                } else {
                    color[node as usize] = 2;
                    path.pop();
                }
            }
        }
        false
    }
}

struct DagFrame {
    id: usize,
    own: u64,
    cursor: u32,
    end: u32,
    max_child: u64,
}

/// Shared O(V + E) iterative DAG stack-bound evaluator: computes each callgraph
/// node's stack requirement at most once across all roots in a cubin, with zero
/// recursion and zero per-root `HashMap` allocations.
struct DagMemo {
    state: Vec<u8>,
    val: Vec<u64>,
    work: Vec<DagFrame>,
}

impl DagMemo {
    fn new(node_count: usize) -> Self {
        Self {
            state: vec![0u8; node_count],
            val: vec![0u64; node_count],
            work: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval(
        &mut self,
        root_id: usize,
        csr: &CallgraphCsr,
        stack: &StackTable,
        local: &FastBytesMap<&[u8], u64>,
        unbounded_fns: &FastBytesSet<&[u8]>,
        symtab: &[u8],
        strtab: &[u8],
    ) -> Result<Option<u64>, String> {
        match self.state[root_id] {
            1 => return Ok(None),
            2 => return Ok(Some(self.val[root_id])),
            _ => {}
        }

        let need_name = !unbounded_fns.is_empty() || !local.is_empty();
        let node_own = |id: usize| -> Result<Option<u64>, String> {
            let sym = csr.nodes.sym_of(id);
            let Some(own_frame) = stack.get(sym).and_then(SymbolStack::own_frame) else {
                return Ok(None);
            };
            if !need_name {
                return Ok(Some(own_frame));
            }
            let name = symbol_name(symtab, strtab, sym)?;
            if !unbounded_fns.is_empty() && unbounded_fns.contains(name) {
                return Ok(None);
            }
            let local_bytes = if local.is_empty() {
                0
            } else {
                local.get(name).copied().unwrap_or(0)
            };
            let own = own_frame
                .checked_add(local_bytes)
                .ok_or("cubin kernel stack requirement overflows")?;
            Ok(Some(own))
        };

        let Some(root_own) = node_own(root_id)? else {
            self.state[root_id] = 1;
            return Ok(None);
        };
        let root_start = csr.offsets[root_id];
        let root_end = csr.offsets[root_id + 1];
        if root_start == root_end {
            self.state[root_id] = 2;
            self.val[root_id] = root_own;
            return Ok(Some(root_own));
        }

        self.work.clear();
        self.work.push(DagFrame {
            id: root_id,
            own: root_own,
            cursor: root_start,
            end: root_end,
            max_child: 0,
        });

        while let Some(top) = self.work.last_mut() {
            if top.cursor < top.end {
                let callee_id = csr.adj[top.cursor as usize] as usize;
                top.cursor += 1;
                match self.state[callee_id] {
                    1 => {
                        while let Some(f) = self.work.pop() {
                            self.state[f.id] = 1;
                        }
                        return Ok(None);
                    }
                    2 => {
                        top.max_child = top.max_child.max(self.val[callee_id]);
                    }
                    _ => match node_own(callee_id)? {
                        None => {
                            self.state[callee_id] = 1;
                            while let Some(f) = self.work.pop() {
                                self.state[f.id] = 1;
                            }
                            return Ok(None);
                        }
                        Some(callee_own) => {
                            let c_start = csr.offsets[callee_id];
                            let c_end = csr.offsets[callee_id + 1];
                            if c_start == c_end {
                                self.state[callee_id] = 2;
                                self.val[callee_id] = callee_own;
                                top.max_child = top.max_child.max(callee_own);
                            } else {
                                self.work.push(DagFrame {
                                    id: callee_id,
                                    own: callee_own,
                                    cursor: c_start,
                                    end: c_end,
                                    max_child: 0,
                                });
                            }
                        }
                    },
                }
            } else {
                let frame = self.work.pop().unwrap();
                let total = frame
                    .own
                    .checked_add(frame.max_child)
                    .ok_or("cubin call-tree stack requirement overflows")?;
                self.state[frame.id] = 2;
                self.val[frame.id] = total;
                if let Some(parent) = self.work.last_mut() {
                    parent.max_child = parent.max_child.max(total);
                } else {
                    return Ok(Some(total));
                }
            }
        }
        unreachable!("DagMemo loop always returns when root frame completes")
    }
}

struct AnalyzedCubin<'a> {
    symtab: &'a [u8],
    strtab: &'a [u8],
    stack: StackTable,
    unbounded_fns: FastBytesSet<&'a [u8]>,
    local: FastBytesMap<&'a [u8], u64>,
    max_local_bytes: u64,
    unbounded_all: bool,
    csr: Option<CallgraphCsr>,
}

impl<'a> AnalyzedCubin<'a> {
    fn from_sections(sec: &ParsedCubinSections<'a>) -> Result<Self, String> {
        let total_nv_info_bytes: usize = sec.nv_info.iter().map(|d| d.len()).sum();
        let mut stack = StackTable::new(sec.sym_count, total_nv_info_bytes);
        for &data in &sec.nv_info {
            let mut at = 0usize;
            while at < data.len() {
                let format = data[at];
                let attribute = *data.get(at + 1).ok_or("cubin .nv.info is truncated")?;
                let value = u16_at(data, at + 2)? as usize;
                at = at.checked_add(4).ok_or("cubin .nv.info offset overflows")?;
                if format == EIFMT_SVAL {
                    let end = at
                        .checked_add(value)
                        .ok_or("cubin .nv.info record overflows")?;
                    let payload = data.get(at..end).ok_or("cubin .nv.info is truncated")?;
                    if matches!(
                        attribute,
                        EIATTR_FRAME_SIZE | EIATTR_MIN_STACK_SIZE | EIATTR_MAX_STACK_SIZE
                    ) {
                        if payload.len() != 8 {
                            return Err("cubin stack record has an unexpected size".into());
                        }
                        let symbol = le_u32(payload, 0);
                        let bytes = le_u32(payload, 4);
                        let entry = stack.get_mut(symbol);
                        match attribute {
                            EIATTR_FRAME_SIZE => entry.record_frame(bytes),
                            EIATTR_MIN_STACK_SIZE => entry.record_min(bytes),
                            EIATTR_MAX_STACK_SIZE => entry.record_max(bytes),
                            _ => unreachable!(),
                        }
                    }
                    at = end;
                } else if !(1..=3).contains(&format) {
                    return Err(format!("cubin .nv.info record format {format} is unknown"));
                }
            }
        }

        let mut unbounded_fns: FastBytesSet<&'a [u8]> = FastBytesSet::default();
        let mut last_assertfail_idx: Option<u32> = None;
        for &(fn_name, data) in &sec.nv_info_fns {
            let mut at = 0usize;
            while at < data.len() {
                let format = data[at];
                let attribute = *data.get(at + 1).ok_or("cubin .nv.info.<fn> is truncated")?;
                let value = u16_at(data, at + 2)? as usize;
                at = at
                    .checked_add(4)
                    .ok_or("cubin .nv.info.<fn> offset overflows")?;
                if format == EIFMT_SVAL {
                    let end = at
                        .checked_add(value)
                        .ok_or("cubin .nv.info.<fn> record overflows")?;
                    let payload = data
                        .get(at..end)
                        .ok_or("cubin .nv.info.<fn> is truncated")?;
                    if attribute == EIATTR_CRS_STACK_SIZE {
                        if payload.len() != 4 {
                            return Err("cubin CRS stack record has an unexpected size".into());
                        }
                        if le_u32(payload, 0) == UNBOUNDED_SENTINEL {
                            unbounded_fns.insert(fn_name);
                        }
                    } else if attribute == EIATTR_EXTERNS {
                        if !payload.len().is_multiple_of(4) {
                            return Err("cubin EIATTR_EXTERNS payload has misaligned length".into());
                        }
                        for chunk in payload.chunks_exact(4) {
                            let ext_idx = le_u32(chunk, 0);
                            if last_assertfail_idx == Some(ext_idx) {
                                continue;
                            }
                            let (ext_name, _, ext_shndx) =
                                symbol_entry(sec.symtab, sec.strtab, ext_idx)?;
                            if ext_name == b"__assertfail" {
                                last_assertfail_idx = Some(ext_idx);
                            } else if ext_shndx == 0 {
                                unbounded_fns.insert(fn_name);
                            }
                        }
                    }
                    at = end;
                } else if !(1..=3).contains(&format) {
                    return Err(format!(
                        "cubin .nv.info.<fn> record format {format} is unknown"
                    ));
                }
            }
        }

        let mut unbounded_calls = sec.has_prototype;
        let total_cg_pairs: usize = sec.callgraphs.iter().map(|d| d.len() / 8).sum();
        let mut raw_edges: Vec<(u32, u32)> = if !unbounded_calls && total_cg_pairs > 0 {
            Vec::with_capacity(total_cg_pairs)
        } else {
            Vec::new()
        };
        // Cache `symbol_name(callee)` validation & `__assertfail` detection across
        // repeated edges targeting the same device helper.
        let mut callee_dense: Vec<u8> =
            if !sec.callgraphs.is_empty() && sec.sym_count <= DENSE_SYM_LIMIT {
                vec![0u8; sec.sym_count]
            } else {
                Vec::new()
            };
        let mut callee_sparse: FastU32Map<bool> = FastU32Map::default();

        for &graph in &sec.callgraphs {
            if !graph.len().is_multiple_of(8) {
                return Err("cubin .nv.callgraph section has misaligned length".into());
            }
            let mut subsection: Option<u32> = None;
            for pair in graph.chunks_exact(8) {
                let caller = le_u32(pair, 0);
                let callee = le_u32(pair, 4);
                if caller == 0 {
                    if callee < CG_SUBSECTION_MIN {
                        return Err("cubin .nv.callgraph has an invalid subsection header".into());
                    }
                    subsection = Some(callee);
                    continue;
                }
                let in_direct = subsection.is_none_or(|sub| sub == CG_DIRECT_SENTINEL);
                if !in_direct || callee >= CG_SUBSECTION_MIN {
                    unbounded_calls = true;
                    continue;
                }
                if (caller as usize) >= sec.sym_count || (callee as usize) >= sec.sym_count {
                    return Err("cubin .nv.callgraph symbol index is out of range".into());
                }
                let is_assertfail = if !callee_dense.is_empty() {
                    let st = &mut callee_dense[callee as usize];
                    if *st == 0 {
                        let name = symbol_name(sec.symtab, sec.strtab, callee)?;
                        *st = if name == b"__assertfail" { 2 } else { 1 };
                    }
                    *st == 2
                } else if let Some(&flag) = callee_sparse.get(&callee) {
                    flag
                } else {
                    let name = symbol_name(sec.symtab, sec.strtab, callee)?;
                    let flag = name == b"__assertfail";
                    callee_sparse.insert(callee, flag);
                    flag
                };
                if is_assertfail {
                    continue;
                }
                if !unbounded_calls {
                    raw_edges.push((caller, callee));
                }
            }
        }

        let (recursive, csr) = if unbounded_calls || raw_edges.is_empty() {
            (false, None)
        } else {
            let csr = CallgraphCsr::from_edges(sec.sym_count, &raw_edges);
            let rec = csr.has_cycle();
            if rec {
                (true, None)
            } else {
                (false, Some(csr))
            }
        };

        let mut local: FastBytesMap<&'a [u8], u64> = if sec.nv_locals.is_empty() {
            FastBytesMap::default()
        } else {
            FastBytesMap::with_capacity_and_hasher(
                sec.nv_locals.len(),
                BuildHasherDefault::default(),
            )
        };
        let mut max_local_bytes = 0u64;
        for &(name, size) in &sec.nv_locals {
            let entry = local.entry(name).or_default();
            *entry = entry
                .checked_add(size)
                .ok_or("cubin local memory size overflows")?;
            if *entry > max_local_bytes {
                max_local_bytes = *entry;
            }
        }

        Ok(Self {
            symtab: sec.symtab,
            strtab: sec.strtab,
            stack,
            unbounded_fns,
            local,
            max_local_bytes,
            unbounded_all: unbounded_calls || recursive,
            csr,
        })
    }

    #[inline]
    fn compute_symbol_need(
        &self,
        symbol: u32,
        rec: SymbolStack,
        name: &[u8],
        memo: &mut Option<DagMemo>,
    ) -> Result<Option<u64>, String> {
        if self.unbounded_all
            || (!self.unbounded_fns.is_empty() && self.unbounded_fns.contains(name))
        {
            return Ok(None);
        }
        let Some(entry_bound) = rec.entry_bound() else {
            return Ok(None);
        };
        let local_bytes = if self.local.is_empty() {
            0
        } else {
            self.local.get(name).copied().unwrap_or(0)
        };
        let direct_bound = entry_bound
            .checked_add(local_bytes)
            .ok_or("cubin kernel stack requirement overflows")?;
        let Some(csr) = self.csr.as_ref() else {
            return Ok(Some(direct_bound));
        };
        let Some(root_id) = csr.has_outgoing(symbol) else {
            return Ok(Some(direct_bound));
        };
        let memo_ref = memo.get_or_insert_with(|| DagMemo::new(csr.nodes.len()));
        let dag_need = memo_ref.eval(
            root_id,
            csr,
            &self.stack,
            &self.local,
            &self.unbounded_fns,
            self.symtab,
            self.strtab,
        )?;
        Ok(dag_need.map(|dag_bytes| direct_bound.max(dag_bytes)))
    }

    fn into_full_needs(self) -> Result<StackNeeds, String> {
        let mut needs = StackNeeds::with_capacity(self.stack.len());
        let mut memo: Option<DagMemo> = None;
        self.stack.for_each(|symbol, rec| {
            let name = symbol_name(self.symtab, self.strtab, symbol)?;
            let need = self.compute_symbol_need(symbol, rec, name, &mut memo)?;
            let key = match std::str::from_utf8(name) {
                Ok(valid) => valid.to_owned(),
                Err(_) => String::from_utf8_lossy(name).into_owned(),
            };
            needs
                .entry(key)
                .and_modify(|existing| {
                    *existing = match (*existing, need) {
                        (Some(a), Some(b)) => Some(a.max(b)),
                        _ => None,
                    };
                })
                .or_insert(need);
            Ok(())
        })?;
        Ok(needs)
    }

    /// Resolve `module_max_stack_need` directly against raw UTF-8 `&[u8]`
    /// requested symbol names with zero `String` allocations and zero
    /// `StackNeeds` `HashMap` construction, while running every validation and
    /// overflow check required for bit-exact parity with `kernel_stack_needs`.
    fn resolve_max_for_utf8_names(&self, requested: &[&str]) -> Result<Option<u64>, String> {
        // Prove in O(1) whether any non-requested symbol's arithmetic could
        // possibly overflow `u64`. On real cubins (`max_local_bytes << u64::MAX`),
        // non-requested symbols cannot overflow so we skip their DAG/local work
        // while still validating every `symbol_name` in `.nv.info`.
        let per_node_cap = u128::from(u32::MAX) + u128::from(self.max_local_bytes);
        let non_requested_cannot_overflow =
            (self.stack.len().max(1) as u128).saturating_mul(per_node_cap) <= u128::from(u64::MAX);

        let mut memo: Option<DagMemo> = None;

        const SMALL_REQ: usize = 8;
        if requested.len() <= SMALL_REQ {
            let mut unique_names: [&[u8]; SMALL_REQ] = [&[]; SMALL_REQ];
            let mut unique_hashes: [u64; SMALL_REQ] = [0; SMALL_REQ];
            let mut states: [Option<Option<u64>>; SMALL_REQ] = [None; SMALL_REQ];
            let mut req_to_slot: [usize; SMALL_REQ] = [0; SMALL_REQ];
            let mut unique_len = 0usize;
            let mut min_len = usize::MAX;
            let mut max_len = 0usize;
            for (req_idx, &sym) in requested.iter().enumerate() {
                let bytes = sym.as_bytes();
                let slot = match unique_names[..unique_len]
                    .iter()
                    .position(|&existing| existing == bytes)
                {
                    Some(existing) => existing,
                    None => {
                        let s = unique_len;
                        unique_names[s] = bytes;
                        unique_hashes[s] = fast_hash_bytes(bytes);
                        unique_len += 1;
                        min_len = min_len.min(bytes.len());
                        max_len = max_len.max(bytes.len());
                        s
                    }
                };
                req_to_slot[req_idx] = slot;
            }

            self.stack.for_each(|symbol, rec| {
                let name = symbol_name(self.symtab, self.strtab, symbol)?;
                let matched_slot = if name.len() >= min_len && name.len() <= max_len {
                    let h = fast_hash_bytes(name);
                    unique_hashes[..unique_len]
                        .iter()
                        .position(|&wh| wh == h)
                        .and_then(|first| {
                            if unique_names[first] == name {
                                Some(first)
                            } else {
                                unique_names[first + 1..unique_len]
                                    .iter()
                                    .position(|&wanted| wanted == name)
                                    .map(|rel| first + 1 + rel)
                            }
                        })
                } else {
                    None
                };
                if let Some(slot) = matched_slot {
                    let need = self.compute_symbol_need(symbol, rec, name, &mut memo)?;
                    states[slot] = Some(match states[slot] {
                        None => need,
                        Some(existing) => match (existing, need) {
                            (Some(a), Some(b)) => Some(a.max(b)),
                            _ => None,
                        },
                    });
                } else if !non_requested_cannot_overflow {
                    let _ = self.compute_symbol_need(symbol, rec, name, &mut memo)?;
                }
                Ok(())
            })?;

            let mut largest: Option<u64> = None;
            for (req_idx, &symbol) in requested.iter().enumerate() {
                match states[req_to_slot[req_idx]] {
                    Some(Some(bytes)) => {
                        largest = Some(largest.map_or(bytes, |prev| prev.max(bytes)));
                    }
                    Some(None) => {
                        return Err(format!(
                            "kernel {symbol} has an unbounded stack requirement"
                        ));
                    }
                    None => {
                        return Err(format!("kernel {symbol} has no stack record in its module"));
                    }
                }
            }
            return Ok(largest);
        }

        let mut wanted: FastBytesMap<&[u8], usize> =
            FastBytesMap::with_capacity_and_hasher(requested.len(), BuildHasherDefault::default());
        let mut req_to_slot: Vec<usize> = Vec::with_capacity(requested.len());
        let mut min_len = usize::MAX;
        let mut max_len = 0usize;
        let mut unique_len = 0usize;
        for &sym in requested {
            let bytes = sym.as_bytes();
            let slot = *wanted.entry(bytes).or_insert_with(|| {
                let s = unique_len;
                unique_len += 1;
                min_len = min_len.min(bytes.len());
                max_len = max_len.max(bytes.len());
                s
            });
            req_to_slot.push(slot);
        }
        let mut states: Vec<Option<Option<u64>>> = vec![None; unique_len];

        self.stack.for_each(|symbol, rec| {
            let name = symbol_name(self.symtab, self.strtab, symbol)?;
            let matched_slot = if name.len() >= min_len && name.len() <= max_len {
                wanted.get(name).copied()
            } else {
                None
            };
            if let Some(slot) = matched_slot {
                let need = self.compute_symbol_need(symbol, rec, name, &mut memo)?;
                states[slot] = Some(match states[slot] {
                    None => need,
                    Some(existing) => match (existing, need) {
                        (Some(a), Some(b)) => Some(a.max(b)),
                        _ => None,
                    },
                });
            } else if !non_requested_cannot_overflow {
                let _ = self.compute_symbol_need(symbol, rec, name, &mut memo)?;
            }
            Ok(())
        })?;

        let mut largest: Option<u64> = None;
        for (&symbol, &slot) in requested.iter().zip(&req_to_slot) {
            match states[slot] {
                Some(Some(bytes)) => {
                    largest = Some(largest.map_or(bytes, |prev| prev.max(bytes)));
                }
                Some(None) => {
                    return Err(format!(
                        "kernel {symbol} has an unbounded stack requirement"
                    ));
                }
                None => {
                    return Err(format!("kernel {symbol} has no stack record in its module"));
                }
            }
        }
        Ok(largest)
    }
}

/// Read the per-thread stack requirement of every function symbol in a cubin.
pub fn kernel_stack_needs(image: &[u8]) -> Result<StackNeeds, String> {
    let sections = ParsedCubinSections::parse(image)?;
    let analyzed = AnalyzedCubin::from_sections(&sections)?;
    analyzed.into_full_needs()
}

/// Return the names of all defined global or weak function symbols
/// (`STB_GLOBAL | STB_WEAK` + `STT_FUNC`, `shndx != 0`) in a cubin.
pub fn global_kernel_symbols(image: &[u8]) -> Result<Vec<String>, String> {
    let table = ElfSectionTable::parse(image)?;
    let mut symtab_raw: Option<(&[u8], u32)> = None;
    for index in 0..table.count {
        let raw = table.raw_section(index)?;
        let _ = c_string(table.shstrtab, raw.name_off as usize)?;
        if raw.kind == SHT_SYMTAB && symtab_raw.is_none() {
            symtab_raw = Some((raw.data, raw.link));
        }
    }
    let (symtab, strtab_idx) = symtab_raw.ok_or("cubin has no symbol table")?;
    let count = symbol_count(symtab)?;
    let strtab_idx = strtab_idx as usize;
    if strtab_idx >= table.count {
        return Err("cubin symbol table has no string table".into());
    }
    let strtab = table.raw_section(strtab_idx)?.data;
    let mut symbols = Vec::new();
    for idx in 1..count {
        let (name, info, shndx) = symbol_entry(symtab, strtab, idx as u32)?;
        let bind = info >> 4;
        let kind = info & 0x0f;
        if matches!(bind, STB_GLOBAL | STB_WEAK)
            && kind == STT_FUNC
            && shndx != 0
            && !name.is_empty()
        {
            let s = match std::str::from_utf8(name) {
                Ok(valid) => valid.to_owned(),
                Err(_) => String::from_utf8_lossy(name).into_owned(),
            };
            symbols.push(s);
        }
    }
    Ok(symbols)
}

/// Analyze one ELF64 cubin image for the specified referenced kernel symbols.
///
/// Returns `Ok(None)` when `symbols` is empty, `Ok(Some(max_bytes))` when every
/// referenced symbol is statically bounded, and `Err(reason)` if the cubin is
/// malformed or any referenced symbol is missing or unbounded.
pub fn module_max_stack_need<'a>(
    image: &[u8],
    symbols: impl IntoIterator<Item = &'a str>,
) -> Result<Option<u64>, String> {
    let mut iter = symbols.into_iter().peekable();
    if iter.peek().is_none() {
        return Ok(None);
    }
    let requested: Vec<&'a str> = iter.collect();
    // If any requested symbol literally contains U+FFFD, fall back to the
    // `from_utf8_lossy` full map so invalid-UTF-8 symbol names match identically.
    if requested.iter().any(|s| s.contains('\u{FFFD}')) {
        let needs = kernel_stack_needs(image)?;
        let mut largest: Option<u64> = None;
        for &symbol in &requested {
            match needs.get(symbol) {
                Some(Some(bytes)) => {
                    largest = Some(largest.map_or(*bytes, |prev| prev.max(*bytes)));
                }
                Some(None) => {
                    return Err(format!(
                        "kernel {symbol} has an unbounded stack requirement"
                    ));
                }
                None => {
                    return Err(format!("kernel {symbol} has no stack record in its module"));
                }
            }
        }
        return Ok(largest);
    }
    let sections = ParsedCubinSections::parse(image)?;
    let analyzed = AnalyzedCubin::from_sections(&sections)?;
    analyzed.resolve_max_for_utf8_names(&requested)
}

/// Analyze all defined global/weak function symbols in an auxiliary ELF64 cubin
/// (such as a signed overlay module whose entry points are loaded dynamically).
pub fn auxiliary_cubin_max_stack_need(image: &[u8]) -> Result<u64, String> {
    let sections = ParsedCubinSections::parse(image)?;
    let mut global_utf8: Vec<&str> = Vec::new();
    let mut has_non_utf8 = false;
    let mut any_global = false;
    for idx in 1..sections.sym_count {
        let (name, info, shndx) = symbol_entry(sections.symtab, sections.strtab, idx as u32)?;
        let bind = info >> 4;
        let kind = info & 0x0f;
        if matches!(bind, STB_GLOBAL | STB_WEAK)
            && kind == STT_FUNC
            && shndx != 0
            && !name.is_empty()
        {
            any_global = true;
            if !has_non_utf8 {
                match std::str::from_utf8(name) {
                    Ok(valid) if !valid.contains('\u{FFFD}') => global_utf8.push(valid),
                    _ => has_non_utf8 = true,
                }
            }
        }
    }
    if !any_global {
        return Err("auxiliary cubin exposes no global/weak function symbols".into());
    }
    if has_non_utf8 {
        let symbols = global_kernel_symbols(image)?;
        let analyzed = AnalyzedCubin::from_sections(&sections)?;
        let needs = analyzed.into_full_needs()?;
        let mut largest: Option<u64> = None;
        for symbol in &symbols {
            match needs.get(symbol.as_str()) {
                Some(Some(bytes)) => {
                    largest = Some(largest.map_or(*bytes, |prev| prev.max(*bytes)));
                }
                Some(None) => {
                    return Err(format!(
                        "kernel {symbol} has an unbounded stack requirement"
                    ));
                }
                None => {
                    return Err(format!("kernel {symbol} has no stack record in its module"));
                }
            }
        }
        return largest.ok_or_else(|| "auxiliary cubin produced no stack bound".into());
    }
    let analyzed = AnalyzedCubin::from_sections(&sections)?;
    analyzed
        .resolve_max_for_utf8_names(&global_utf8)?
        .ok_or_else(|| "auxiliary cubin produced no stack bound".into())
}

/// Return `true` only when `image` is a well-formed little-endian ELF64 cubin
/// with no module-scoped mutable global/texture/surface storage that would
/// alias across two logically distinct modules sharing one `CUmodule` handle.
///
/// Fails closed (`false`) on any malformed header/section table/string table,
/// on any non-empty section named `.nv.global*`, `.nv.merc.nv.global*`,
/// `.data*`, `.bss*`, `.nv.surf*`, or `.nv.tex*`, and on any non-empty
/// `SHF_WRITE` section other than per-CTA/per-thread `SHT_NOBITS` scratch
/// (`.nv.shared.*`, `.nv.local.*`). Callers must additionally confirm that the
/// manifest declares no initialized module globals and that every function
/// attribute signature matches before sharing a loaded `CUmodule`.
#[must_use]
pub fn cubin_is_readonly_dedup_safe(image: &[u8]) -> bool {
    let Ok(table) = ElfSectionTable::parse(image) else {
        return false;
    };
    for index in 0..table.count {
        let Ok(raw) = table.raw_section(index) else {
            return false;
        };
        let Ok(name) = c_string(table.shstrtab, raw.name_off as usize) else {
            return false;
        };
        if raw.size == 0 {
            continue;
        }
        if name.starts_with(b".nv.global")
            || name.starts_with(b".nv.merc.nv.global")
            || name.starts_with(b".data")
            || name.starts_with(b".bss")
            || name.starts_with(b".nv.surf")
            || name.starts_with(b".nv.tex")
        {
            return false;
        }
        if (raw.flags & SHF_WRITE) != 0 {
            let allowed_scratch = raw.kind == SHT_NOBITS
                && (name.starts_with(b".nv.shared.") || name.starts_with(b".nv.local."));
            if !allowed_scratch {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SynthSection {
        name: String,
        kind: u32,
        link: u32,
        data: Vec<u8>,
        nobits_size: Option<u64>,
    }

    struct SynthCubin {
        strtab: Vec<u8>,
        symtab: Vec<u8>,
        extra_sections: Vec<SynthSection>,
    }

    impl SynthCubin {
        fn new() -> Self {
            Self {
                strtab: vec![0],
                symtab: vec![0; 24],
                extra_sections: Vec::new(),
            }
        }

        fn add_symbol(&mut self, name: &str, bind: u8, kind: u8, shndx: u16) -> u32 {
            let idx = (self.symtab.len() / 24) as u32;
            let name_off = self.strtab.len() as u32;
            self.strtab.extend_from_slice(name.as_bytes());
            self.strtab.push(0);
            let mut entry = [0u8; 24];
            entry[0..4].copy_from_slice(&name_off.to_le_bytes());
            entry[4] = (bind << 4) | (kind & 0x0f);
            entry[6..8].copy_from_slice(&shndx.to_le_bytes());
            self.symtab.extend_from_slice(&entry);
            idx
        }

        fn add_section(&mut self, name: &str, kind: u32, data: Vec<u8>) {
            self.extra_sections.push(SynthSection {
                name: name.to_owned(),
                kind,
                link: 0,
                data,
                nobits_size: None,
            });
        }

        fn add_nobits(&mut self, name: &str, size: u64) {
            self.extra_sections.push(SynthSection {
                name: name.to_owned(),
                kind: SHT_NOBITS,
                link: 0,
                data: Vec::new(),
                nobits_size: Some(size),
            });
        }

        fn build(self) -> Vec<u8> {
            // Sections: 0 = null, 1 = .shstrtab, 2 = .strtab, 3 = .symtab, 4.. = extra
            let mut shstrtab = vec![0u8];
            let mut push_shname = |name: &str| -> u32 {
                let off = shstrtab.len() as u32;
                shstrtab.extend_from_slice(name.as_bytes());
                shstrtab.push(0);
                off
            };
            let shstr_name = push_shname(".shstrtab");
            let str_name = push_shname(".strtab");
            let sym_name = push_shname(".symtab");
            let extra_names: Vec<u32> = self
                .extra_sections
                .iter()
                .map(|s| push_shname(&s.name))
                .collect();

            let mut out = vec![0u8; 64];
            out[0..4].copy_from_slice(b"\x7fELF");
            out[4] = 2; // ELF64
            out[5] = 1; // little-endian
            out[6] = 1;

            let mut headers: Vec<(u32, u32, u64, u64, u32)> = Vec::new();
            headers.push((0, 0, 0, 0, 0)); // null section

            let mut push_body =
                |name: u32, kind: u32, link: u32, data: &[u8], nobits: Option<u64>| {
                    if let Some(size) = nobits {
                        headers.push((name, kind, 0, size, link));
                    } else {
                        let off = out.len() as u64;
                        out.extend_from_slice(data);
                        headers.push((name, kind, off, data.len() as u64, link));
                    }
                };
            push_body(shstr_name, 3, 0, &shstrtab, None);
            push_body(str_name, 3, 0, &self.strtab, None);
            push_body(sym_name, SHT_SYMTAB, 2, &self.symtab, None);
            for (sec, name_off) in self.extra_sections.iter().zip(extra_names) {
                push_body(name_off, sec.kind, sec.link, &sec.data, sec.nobits_size);
            }

            let shoff = out.len() as u64;
            for (name, kind, off, size, link) in &headers {
                let mut hdr = [0u8; 64];
                hdr[0..4].copy_from_slice(&name.to_le_bytes());
                hdr[4..8].copy_from_slice(&kind.to_le_bytes());
                hdr[24..32].copy_from_slice(&off.to_le_bytes());
                hdr[32..40].copy_from_slice(&size.to_le_bytes());
                hdr[40..44].copy_from_slice(&link.to_le_bytes());
                out.extend_from_slice(&hdr);
            }
            out[0x28..0x30].copy_from_slice(&shoff.to_le_bytes());
            out[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
            out[0x3c..0x3e].copy_from_slice(&(headers.len() as u16).to_le_bytes());
            out[0x3e..0x40].copy_from_slice(&1u16.to_le_bytes());
            out
        }
    }

    fn sval_u32_pair(attr: u8, sym: u32, val: u32) -> Vec<u8> {
        let mut out = vec![EIFMT_SVAL, attr, 8, 0];
        out.extend_from_slice(&sym.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
        out
    }

    fn sval_u32(attr: u8, val: u32) -> Vec<u8> {
        let mut out = vec![EIFMT_SVAL, attr, 4, 0];
        out.extend_from_slice(&val.to_le_bytes());
        out
    }

    #[test]
    fn leaf_and_local_memory_bounds_and_alignment() {
        let mut c = SynthCubin::new();
        let k0 = c.add_symbol("leaf_zero", STB_GLOBAL, STT_FUNC, 1);
        let k1 = c.add_symbol("leaf_local", STB_WEAK, STT_FUNC, 1);
        let mut info = Vec::new();
        info.extend(sval_u32_pair(EIATTR_MIN_STACK_SIZE, k0, 0));
        info.extend(sval_u32_pair(EIATTR_MIN_STACK_SIZE, k1, 64));
        info.extend(sval_u32_pair(EIATTR_MAX_STACK_SIZE, k1, 120));
        c.add_section(".nv.info", SHT_CUDA_INFO, info);
        c.add_nobits(".nv.local.leaf_local", 64);
        let img = c.build();

        let needs = kernel_stack_needs(&img).unwrap();
        assert_eq!(needs["leaf_zero"], Some(0));
        assert_eq!(needs["leaf_local"], Some(184));
        assert_eq!(
            global_kernel_symbols(&img).unwrap(),
            vec!["leaf_zero".to_owned(), "leaf_local".to_owned()]
        );

        let auto = automatic_stack_limit(1024, 184).unwrap();
        assert_eq!(auto.target, 192);
        assert_eq!(auto.max_verified, 184);
        assert_eq!(auto.recorded, 1024);

        let zero_auto = automatic_stack_limit(1024, 0).unwrap();
        assert_eq!(zero_auto.target, 32);
        assert_eq!(automatic_stack_limit(192, 184), None);
        assert_eq!(automatic_stack_limit(128, 184), None);
    }

    #[test]
    fn frame_only_entry_and_unbounded_sentinels_fail_closed() {
        let mut c = SynthCubin::new();
        let frame_only = c.add_symbol("frame_only", STB_GLOBAL, STT_FUNC, 1);
        let sentinel = c.add_symbol("sentinel", STB_GLOBAL, STT_FUNC, 1);
        let crs = c.add_symbol("crs_unbounded", STB_GLOBAL, STT_FUNC, 1);
        let mut info = Vec::new();
        info.extend(sval_u32_pair(EIATTR_FRAME_SIZE, frame_only, 48));
        info.extend(sval_u32_pair(
            EIATTR_MAX_STACK_SIZE,
            sentinel,
            UNBOUNDED_SENTINEL,
        ));
        info.extend(sval_u32_pair(EIATTR_MAX_STACK_SIZE, crs, 32));
        c.add_section(".nv.info", SHT_CUDA_INFO, info);
        c.add_section(
            ".nv.info.crs_unbounded",
            SHT_CUDA_INFO,
            sval_u32(EIATTR_CRS_STACK_SIZE, UNBOUNDED_SENTINEL),
        );
        let img = c.build();

        let needs = kernel_stack_needs(&img).unwrap();
        assert_eq!(needs["frame_only"], None);
        assert_eq!(needs["sentinel"], None);
        assert_eq!(needs["crs_unbounded"], None);
        assert!(module_max_stack_need(&img, ["frame_only"]).is_err());
    }

    #[test]
    fn direct_dag_accumulates_callees_and_propagates_unbounded_callee() {
        let mut c = SynthCubin::new();
        let entry = c.add_symbol("entry", STB_GLOBAL, STT_FUNC, 1);
        let callee = c.add_symbol("helper", STB_GLOBAL, STT_FUNC, 1);
        let ext_ok = c.add_symbol("__assertfail", STB_GLOBAL, STT_FUNC, 0);
        let mut info = Vec::new();
        info.extend(sval_u32_pair(EIATTR_FRAME_SIZE, entry, 32));
        info.extend(sval_u32_pair(EIATTR_MAX_STACK_SIZE, entry, 40));
        info.extend(sval_u32_pair(EIATTR_FRAME_SIZE, callee, 96));
        c.add_section(".nv.info", SHT_CUDA_INFO, info);
        c.add_section(
            ".nv.info.helper",
            SHT_CUDA_INFO,
            sval_u32(EIATTR_EXTERNS, ext_ok),
        );
        let mut cg = Vec::new();
        cg.extend_from_slice(&0u32.to_le_bytes());
        cg.extend_from_slice(&CG_DIRECT_SENTINEL.to_le_bytes());
        cg.extend_from_slice(&entry.to_le_bytes());
        cg.extend_from_slice(&callee.to_le_bytes());
        cg.extend_from_slice(&callee.to_le_bytes());
        cg.extend_from_slice(&ext_ok.to_le_bytes());
        c.add_section(".nv.callgraph", SHT_CUDA_CALLGRAPH, cg);
        let img = c.build();

        let needs = kernel_stack_needs(&img).unwrap();
        assert_eq!(needs["entry"], Some(128));

        // Now add an unresolved non-__assertfail extern on the callee: entry must fail closed.
        let mut c2 = SynthCubin::new();
        let entry = c2.add_symbol("entry", STB_GLOBAL, STT_FUNC, 1);
        let callee = c2.add_symbol("helper", STB_GLOBAL, STT_FUNC, 1);
        let ext_bad = c2.add_symbol("unknown_device_ext", STB_GLOBAL, STT_FUNC, 0);
        let mut info = Vec::new();
        info.extend(sval_u32_pair(EIATTR_FRAME_SIZE, entry, 32));
        info.extend(sval_u32_pair(EIATTR_MAX_STACK_SIZE, entry, 128));
        info.extend(sval_u32_pair(EIATTR_FRAME_SIZE, callee, 96));
        c2.add_section(".nv.info", SHT_CUDA_INFO, info);
        c2.add_section(
            ".nv.info.helper",
            SHT_CUDA_INFO,
            sval_u32(EIATTR_EXTERNS, ext_bad),
        );
        let mut cg = Vec::new();
        cg.extend_from_slice(&entry.to_le_bytes());
        cg.extend_from_slice(&callee.to_le_bytes());
        c2.add_section(".nv.callgraph", SHT_CUDA_CALLGRAPH, cg);
        let img2 = c2.build();
        assert_eq!(kernel_stack_needs(&img2).unwrap()["entry"], None);
    }

    #[test]
    fn indirect_call_prototype_and_recursion_fail_closed() {
        // SHT_CUDA_PROTOTYPE
        let mut c = SynthCubin::new();
        let k = c.add_symbol("k", STB_GLOBAL, STT_FUNC, 1);
        c.add_section(
            ".nv.info",
            SHT_CUDA_INFO,
            sval_u32_pair(EIATTR_MAX_STACK_SIZE, k, 32),
        );
        c.add_section(".nv.prototype", SHT_CUDA_PROTOTYPE, vec![0; 8]);
        assert_eq!(kernel_stack_needs(&c.build()).unwrap()["k"], None);

        // Non-direct callgraph subsection (CG_ICALL = 0xffff_fffd)
        let mut c2 = SynthCubin::new();
        let k = c2.add_symbol("k", STB_GLOBAL, STT_FUNC, 1);
        c2.add_section(
            ".nv.info",
            SHT_CUDA_INFO,
            sval_u32_pair(EIATTR_MAX_STACK_SIZE, k, 32),
        );
        let mut cg = Vec::new();
        cg.extend_from_slice(&0u32.to_le_bytes());
        cg.extend_from_slice(&0xffff_fffdu32.to_le_bytes());
        cg.extend_from_slice(&k.to_le_bytes());
        cg.extend_from_slice(&k.to_le_bytes());
        c2.add_section(".nv.callgraph", SHT_CUDA_CALLGRAPH, cg);
        assert_eq!(kernel_stack_needs(&c2.build()).unwrap()["k"], None);

        // Direct cycle
        let mut c3 = SynthCubin::new();
        let a = c3.add_symbol("a", STB_GLOBAL, STT_FUNC, 1);
        let b = c3.add_symbol("b", STB_GLOBAL, STT_FUNC, 1);
        let mut info = Vec::new();
        info.extend(sval_u32_pair(EIATTR_MAX_STACK_SIZE, a, 32));
        info.extend(sval_u32_pair(EIATTR_FRAME_SIZE, a, 32));
        info.extend(sval_u32_pair(EIATTR_FRAME_SIZE, b, 32));
        c3.add_section(".nv.info", SHT_CUDA_INFO, info);
        let mut cg = Vec::new();
        cg.extend_from_slice(&a.to_le_bytes());
        cg.extend_from_slice(&b.to_le_bytes());
        cg.extend_from_slice(&b.to_le_bytes());
        cg.extend_from_slice(&a.to_le_bytes());
        c3.add_section(".nv.callgraph", SHT_CUDA_CALLGRAPH, cg);
        assert_eq!(kernel_stack_needs(&c3.build()).unwrap()["a"], None);
    }

    #[test]
    fn real_nvcc_and_nvlink_cubins_when_toolchain_present() {
        use std::process::Command;

        if Command::new("nvcc").arg("--version").output().is_err()
            || Command::new("nvlink").arg("--version").output().is_err()
        {
            return;
        }
        struct TempDir(std::path::PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = TempDir(
            std::env::temp_dir().join(format!("ember-stack-limit-test-{}", std::process::id())),
        );
        let _ = std::fs::remove_dir_all(&dir.0);
        std::fs::create_dir_all(&dir.0).unwrap();
        let cu = dir.0.join("stack_probe.cu");
        let whole_cubin = dir.0.join("whole.cubin");
        let rdc_obj = dir.0.join("rdc.o");
        let rdc_cubin = dir.0.join("rdc.cubin");
        std::fs::write(
            &cu,
            r#"
__device__ __noinline__ int helper(int x) {
    volatile int buf[16];
    buf[x & 15] = x;
    return buf[(x + 1) & 15] + 1;
}
__device__ __noinline__ int rec(int n, int *sink) {
    volatile int buf[8];
    buf[n & 7] = n;
    if (n <= 0) return buf[0];
    int a = rec(n - 1, sink);
    int b = rec(n - 2, sink);
    *sink = a + b;
    return a + b + buf[(n + 1) & 7];
}
extern "C" __global__ void leaf_zero(int *out) { *out = 1; }
extern "C" __global__ void leaf_local(int *out, int i) {
    volatile int arr[32];
    arr[i & 31] = i;
    *out = arr[(i + 1) & 31];
}
extern "C" __global__ void calls_helper(int *out, int x) {
    volatile int a[4];
    a[x & 3] = x;
    *out = helper(x) + a[(x + 1) & 3];
}
extern "C" __global__ void calls_rec(int *out, int n) { *out = rec(n, out); }
"#,
        )
        .unwrap();

        let status = Command::new("nvcc")
            .args([
                "-cubin",
                "-O3",
                "-arch=sm_120",
                cu.to_str().unwrap(),
                "-o",
                whole_cubin.to_str().unwrap(),
            ])
            .status()
            .expect("nvcc invocation failed");
        assert!(status.success(), "nvcc -cubin failed");

        let whole_needs = kernel_stack_needs(&std::fs::read(&whole_cubin).unwrap()).unwrap();
        assert_eq!(whole_needs["leaf_zero"], Some(0));
        assert!(
            whole_needs["leaf_local"].unwrap() >= 128,
            "leaf_local stack should cover its 128 B array: {whole_needs:?}"
        );
        assert!(
            whole_needs["calls_helper"].unwrap() >= 64,
            "calls_helper stack should cover callee frame: {whole_needs:?}"
        );

        let status = Command::new("nvcc")
            .args([
                "-rdc=true",
                "-dc",
                "-O3",
                "-arch=sm_120",
                cu.to_str().unwrap(),
                "-o",
                rdc_obj.to_str().unwrap(),
            ])
            .status()
            .expect("nvcc -rdc failed");
        assert!(status.success(), "nvcc -rdc -dc failed");
        let status = Command::new("nvlink")
            .args([
                "-arch=sm_120",
                rdc_obj.to_str().unwrap(),
                "-o",
                rdc_cubin.to_str().unwrap(),
            ])
            .status()
            .expect("nvlink failed");
        assert!(status.success(), "nvlink failed");

        let rdc_needs = kernel_stack_needs(&std::fs::read(&rdc_cubin).unwrap()).unwrap();
        assert_eq!(rdc_needs["calls_rec"], None);
    }

    fn synth_cubin_with_flags(extra: &[(&str, u32, u64, u64)]) -> Vec<u8> {
        let mut shstrtab = vec![0u8];
        let mut push_name = |name: &str| -> u32 {
            let off = shstrtab.len() as u32;
            shstrtab.extend_from_slice(name.as_bytes());
            shstrtab.push(0);
            off
        };
        let shstr_off = push_name(".shstrtab");
        let extra_offs: Vec<u32> = extra.iter().map(|(n, _, _, _)| push_name(n)).collect();
        let mut out = vec![0u8; 64];
        out[0..4].copy_from_slice(b"\x7fELF");
        out[4] = 2;
        out[5] = 1;
        out[6] = 1;

        let mut hdrs: Vec<(u32, u32, u64, u64, u64)> = vec![(0, 0, 0, 0, 0)];
        let str_file_off = out.len() as u64;
        out.extend_from_slice(&shstrtab);
        hdrs.push((shstr_off, 3, 0, str_file_off, shstrtab.len() as u64));
        for (&(_, kind, flags, size), name_off) in extra.iter().zip(extra_offs) {
            if kind == SHT_NOBITS {
                hdrs.push((name_off, kind, flags, 0, size));
            } else {
                let off = out.len() as u64;
                out.resize(out.len() + size as usize, 0);
                hdrs.push((name_off, kind, flags, off, size));
            }
        }
        let shoff = out.len() as u64;
        for (name, kind, flags, off, size) in &hdrs {
            let mut h = [0u8; 64];
            h[0..4].copy_from_slice(&name.to_le_bytes());
            h[4..8].copy_from_slice(&kind.to_le_bytes());
            h[8..16].copy_from_slice(&flags.to_le_bytes());
            h[24..32].copy_from_slice(&off.to_le_bytes());
            h[32..40].copy_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&h);
        }
        out[0x28..0x30].copy_from_slice(&shoff.to_le_bytes());
        out[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        out[0x3c..0x3e].copy_from_slice(&(hdrs.len() as u16).to_le_bytes());
        out[0x3e..0x40].copy_from_slice(&1u16.to_le_bytes());
        out
    }

    #[test]
    fn cubin_readonly_dedup_allows_readonly_and_nobits_scratch_only() {
        const SHT_PROGBITS: u32 = 1;
        const SHT_LOPROC_MERC: u32 = 0x7000_0015;
        const SHF_ALLOC: u64 = 0x2;
        const SHF_EXECINSTR: u64 = 0x4;

        assert!(!cubin_is_readonly_dedup_safe(b""));
        assert!(!cubin_is_readonly_dedup_safe(b"not-an-elf"));

        let ro = synth_cubin_with_flags(&[
            (".text.k", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 64),
            (".nv.constant0.k", SHT_PROGBITS, SHF_ALLOC, 32),
            (".nv.shared.k", SHT_NOBITS, SHF_WRITE | SHF_ALLOC, 4096),
            (
                ".nv.shared.reserved.0",
                SHT_NOBITS,
                SHF_WRITE | SHF_ALLOC,
                16,
            ),
            (".nv.local.k", SHT_NOBITS, SHF_WRITE | SHF_ALLOC, 128),
            // Zero-byte Mercury shared reservation emitted by nvcc on SM120.
            (
                ".nv.merc.nv.shared.reserved.0",
                SHT_LOPROC_MERC,
                SHF_WRITE | SHF_ALLOC,
                0,
            ),
        ]);
        assert!(cubin_is_readonly_dedup_safe(&ro));
        assert!(!cubin_is_readonly_dedup_safe(&ro[..ro.len() - 1]));

        for bad in [
            (".nv.global", SHT_NOBITS, SHF_WRITE | SHF_ALLOC, 4),
            (".nv.global.init", SHT_PROGBITS, SHF_WRITE | SHF_ALLOC, 8),
            (
                ".nv.merc.nv.global.init",
                0x7000_0008,
                SHF_WRITE | SHF_ALLOC,
                8,
            ),
            (".nv.global.ro_flag", SHT_PROGBITS, SHF_ALLOC, 8),
            (".data", SHT_PROGBITS, SHF_WRITE | SHF_ALLOC, 4),
            (".bss", SHT_NOBITS, SHF_WRITE | SHF_ALLOC, 4),
            (".nv.surf", SHT_PROGBITS, SHF_ALLOC, 8),
            (".nv.tex", SHT_PROGBITS, SHF_ALLOC, 8),
            (
                ".nv.shared.progbits",
                SHT_PROGBITS,
                SHF_WRITE | SHF_ALLOC,
                8,
            ),
            (".custom.rw", SHT_PROGBITS, SHF_WRITE | SHF_ALLOC, 8),
        ] {
            let img = synth_cubin_with_flags(&[bad]);
            assert!(
                !cubin_is_readonly_dedup_safe(&img),
                "expected section {} to fail closed",
                bad.0
            );
        }
    }

    #[test]
    fn cubin_readonly_dedup_matches_real_nvcc_sm120_cubins() {
        use std::process::Command;
        let has_nvcc = Command::new("nvcc")
            .arg("--version")
            .output()
            .is_ok_and(|out| out.status.success());
        if !has_nvcc {
            return;
        }
        let dir = std::env::temp_dir().join(format!("ember-dedup-nvcc-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let ro_cu = dir.join("ro.cu");
        let ro_cubin = dir.join("ro.cubin");
        let rw_cu = dir.join("rw.cu");
        let rw_cubin = dir.join("rw.cubin");
        std::fs::write(
            &ro_cu,
            r#"
__constant__ float c_scale = 2.0f;
extern "C" __global__ void ro_kern(float* out, const float* in) {
    __shared__ float tile[64];
    int i = threadIdx.x;
    tile[i] = in[i] * c_scale;
    __syncthreads();
    out[i] = tile[i];
}
"#,
        )
        .unwrap();
        std::fs::write(
            &rw_cu,
            r#"
__device__ int g_counter = 1;
extern "C" __global__ void rw_kern(int* out) {
    *out = atomicAdd(&g_counter, 1);
}
"#,
        )
        .unwrap();
        let compile = |src: &std::path::Path, dst: &std::path::Path| {
            let status = Command::new("nvcc")
                .args([
                    "-cubin",
                    "-O3",
                    "-arch=sm_120",
                    src.to_str().unwrap(),
                    "-o",
                    dst.to_str().unwrap(),
                ])
                .status()
                .expect("nvcc invocation failed");
            assert!(status.success(), "nvcc -cubin failed for {}", src.display());
        };
        compile(&ro_cu, &ro_cubin);
        compile(&rw_cu, &rw_cubin);
        let ro_ok = cubin_is_readonly_dedup_safe(&std::fs::read(&ro_cubin).unwrap());
        let rw_ok = cubin_is_readonly_dedup_safe(&std::fs::read(&rw_cubin).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            ro_ok,
            "read-only SM120 cubin with __constant__/__shared__ should be safe"
        );
        assert!(
            !rw_ok,
            "SM120 cubin with __device__ global must fail closed"
        );
    }

    #[test]
    fn find_zero_byte_swar_exhaustive() {
        assert_eq!(find_zero_byte(b""), None);
        for len in 1..=40 {
            let base: Vec<u8> = (0..len)
                .map(|i| match i % 5 {
                    0 => 0x01,
                    1 => 0x7f,
                    2 => 0x80,
                    3 => 0xff,
                    _ => b'a' + (i as u8 % 26),
                })
                .collect();
            assert_eq!(find_zero_byte(&base), None, "len={len} has no NUL");
            for zpos in 0..len {
                let mut buf = base.clone();
                buf[zpos] = 0;
                assert_eq!(find_zero_byte(&buf), Some(zpos), "len={len} zpos={zpos}");
                if zpos + 1 < len {
                    buf[zpos + 1] = 0;
                    assert_eq!(
                        find_zero_byte(&buf),
                        Some(zpos),
                        "len={len} first zpos={zpos}"
                    );
                }
            }
        }
    }

    /// Independent textbook reference solver mirroring the pre-optimization
    /// `HashMap`/`HashSet`/recursive-DFS algorithm for differential testing.
    fn reference_kernel_stack_needs(image: &[u8]) -> Result<StackNeeds, String> {
        if !image.starts_with(b"\x7fELF") || image.get(4) != Some(&2) || image.get(5) != Some(&1) {
            return Err("module image is not a little-endian ELF64 cubin".into());
        }
        let table =
            usize::try_from(u64_at(image, 0x28)?).map_err(|_| "cubin section table overflows")?;
        let entry = u16_at(image, 0x3a)? as usize;
        let count = u16_at(image, 0x3c)? as usize;
        let names = u16_at(image, 0x3e)? as usize;
        if entry < 64 || names >= count {
            return Err("cubin section table is malformed".into());
        }
        let mut raw = Vec::with_capacity(count);
        for index in 0..count {
            let hdr = table + index * entry;
            if hdr + entry > image.len() {
                return Err("cubin is truncated".into());
            }
            let name = u32_at(image, hdr)?;
            let kind = u32_at(image, hdr + 4)?;
            let offset = u64_at(image, hdr + 24)?;
            let size = u64_at(image, hdr + 32)?;
            let link = u32_at(image, hdr + 40)?;
            let data = if kind == SHT_NOBITS {
                &image[0..0]
            } else {
                let s = usize::try_from(offset).map_err(|_| "cubin section offset overflows")?;
                let e = usize::try_from(offset.checked_add(size).ok_or("cubin section overflows")?)
                    .map_err(|_| "cubin section overflows")?;
                image
                    .get(s..e)
                    .ok_or("cubin section lies outside the image")?
            };
            raw.push((name, kind, link, data, size));
        }
        let shstr = raw[names].3;
        fn ref_cstr(tbl: &[u8], off: usize) -> Result<&[u8], String> {
            let tail = tbl.get(off..).ok_or("cubin string offset out of range")?;
            let end = tail
                .iter()
                .position(|&b| b == 0)
                .ok_or("cubin string is unterminated")?;
            Ok(&tail[..end])
        }
        let mut secs = Vec::with_capacity(count);
        for (name, kind, link, data, size) in raw {
            secs.push((ref_cstr(shstr, name as usize)?, kind, link, data, size));
        }
        let symtab = secs
            .iter()
            .find(|s| s.1 == SHT_SYMTAB)
            .ok_or("cubin has no symbol table")?;
        let sym_count = symbol_count(symtab.3)?;
        let strtab = secs
            .get(symtab.2 as usize)
            .ok_or("cubin symbol table has no string table")?
            .3;
        let ref_sym = |idx: u32| -> Result<(&[u8], u8, u16), String> {
            let e = (idx as usize) * 24;
            let noff = u32_at(symtab.3, e)? as usize;
            let info = *symtab.3.get(e + 4).ok_or("cubin is truncated")?;
            let shndx = u16_at(symtab.3, e + 6)?;
            Ok((ref_cstr(strtab, noff)?, info, shndx))
        };

        type RefStack = (Option<u64>, Option<u64>, Option<u64>, bool);
        let mut stack: HashMap<u32, RefStack> = HashMap::new();
        for s in secs
            .iter()
            .filter(|s| s.1 == SHT_CUDA_INFO && s.0 == b".nv.info")
        {
            let mut at = 0;
            while at < s.3.len() {
                let fmt = s.3[at];
                let attr = *s.3.get(at + 1).ok_or("cubin .nv.info is truncated")?;
                let val = u16_at(s.3, at + 2)? as usize;
                at += 4;
                if fmt == EIFMT_SVAL {
                    let payload = s.3.get(at..at + val).ok_or("cubin .nv.info is truncated")?;
                    if matches!(
                        attr,
                        EIATTR_FRAME_SIZE | EIATTR_MIN_STACK_SIZE | EIATTR_MAX_STACK_SIZE
                    ) {
                        let sym = u32_at(payload, 0)?;
                        let b = u32_at(payload, 4)?;
                        let rec = stack.entry(sym).or_insert((None, None, None, false));
                        if b == UNBOUNDED_SENTINEL {
                            rec.3 = true;
                        } else {
                            let v = u64::from(b);
                            let slot = match attr {
                                EIATTR_FRAME_SIZE => &mut rec.0,
                                EIATTR_MIN_STACK_SIZE => &mut rec.1,
                                EIATTR_MAX_STACK_SIZE => &mut rec.2,
                                _ => unreachable!(),
                            };
                            *slot = Some(slot.map_or(v, |p| p.max(v)));
                        }
                    }
                    at += val;
                }
            }
        }
        let mut unbounded_fns: HashSet<&[u8]> = HashSet::new();
        for s in secs
            .iter()
            .filter(|s| s.1 == SHT_CUDA_INFO && s.0.starts_with(b".nv.info."))
        {
            let fn_name = &s.0[b".nv.info.".len()..];
            let mut at = 0;
            while at < s.3.len() {
                let fmt = s.3[at];
                let attr = s.3[at + 1];
                let val = u16_at(s.3, at + 2)? as usize;
                at += 4;
                if fmt == EIFMT_SVAL {
                    let payload = &s.3[at..at + val];
                    if attr == EIATTR_CRS_STACK_SIZE && u32_at(payload, 0)? == UNBOUNDED_SENTINEL {
                        unbounded_fns.insert(fn_name);
                    } else if attr == EIATTR_EXTERNS {
                        for c in payload.chunks_exact(4) {
                            let (en, _, sh) = ref_sym(u32_at(c, 0)?)?;
                            if en != b"__assertfail" && sh == 0 {
                                unbounded_fns.insert(fn_name);
                            }
                        }
                    }
                    at += val;
                }
            }
        }
        let mut unbounded_calls = secs.iter().any(|s| s.1 == SHT_CUDA_PROTOTYPE);
        let mut edges: HashMap<u32, Vec<u32>> = HashMap::new();
        for g in secs.iter().filter(|s| s.1 == SHT_CUDA_CALLGRAPH) {
            let mut sub: Option<u32> = None;
            for p in g.3.chunks_exact(8) {
                let (u, v) = (u32_at(p, 0)?, u32_at(p, 4)?);
                if u == 0 {
                    sub = Some(v);
                    continue;
                }
                if sub.is_some_and(|s| s != CG_DIRECT_SENTINEL) || v >= CG_SUBSECTION_MIN {
                    unbounded_calls = true;
                    continue;
                }
                if (u as usize) >= sym_count || (v as usize) >= sym_count {
                    return Err("cubin .nv.callgraph symbol index is out of range".into());
                }
                if ref_sym(v)?.0 == b"__assertfail" {
                    continue;
                }
                edges.entry(u).or_default().push(v);
            }
        }
        let recursive = {
            let (mut done, mut open) = (HashSet::new(), HashSet::new());
            let mut cyc = false;
            'outer: for &start in edges.keys() {
                if done.contains(&start) {
                    continue;
                }
                let mut path = vec![(start, 0usize)];
                open.insert(start);
                while let Some((n, next)) = path.last_mut() {
                    let n = *n;
                    if let Some(&c) = edges.get(&n).and_then(|v| v.get(*next)) {
                        *next += 1;
                        if open.contains(&c) {
                            cyc = true;
                            break 'outer;
                        }
                        if !done.contains(&c) {
                            open.insert(c);
                            path.push((c, 0));
                        }
                    } else {
                        open.remove(&n);
                        done.insert(n);
                        path.pop();
                    }
                }
            }
            cyc
        };
        let mut local: HashMap<&[u8], u64> = HashMap::new();
        for s in &secs {
            if let Some(n) = s.0.strip_prefix(b".nv.local.") {
                let e = local.entry(n).or_default();
                *e = e
                    .checked_add(s.4)
                    .ok_or("cubin local memory size overflows")?;
            }
        }
        #[allow(clippy::type_complexity, clippy::too_many_arguments)]
        fn ref_visit<'a>(
            node: u32,
            edges: &HashMap<u32, Vec<u32>>,
            stack: &HashMap<u32, (Option<u64>, Option<u64>, Option<u64>, bool)>,
            local: &HashMap<&'a [u8], u64>,
            unbounded_fns: &HashSet<&'a [u8]>,
            ref_sym: &dyn Fn(u32) -> Result<(&'a [u8], u8, u16), String>,
            memo: &mut HashMap<u32, Option<u64>>,
        ) -> Result<Option<u64>, String> {
            if let Some(&c) = memo.get(&node) {
                return Ok(c);
            }
            let own_frame = match stack.get(&node) {
                Some(&(f, mn, mx, false)) => f.or(mx).or(mn),
                _ => None,
            };
            let Some(own_frame) = own_frame else {
                memo.insert(node, None);
                return Ok(None);
            };
            let name = ref_sym(node)?.0;
            if unbounded_fns.contains(name) {
                memo.insert(node, None);
                return Ok(None);
            }
            let own = own_frame
                .checked_add(local.get(name).copied().unwrap_or(0))
                .ok_or("cubin kernel stack requirement overflows")?;
            let mut max_child = 0u64;
            if let Some(cs) = edges.get(&node) {
                for &c in cs {
                    let Some(v) = ref_visit(c, edges, stack, local, unbounded_fns, ref_sym, memo)?
                    else {
                        memo.insert(node, None);
                        return Ok(None);
                    };
                    max_child = max_child.max(v);
                }
            }
            let tot = own
                .checked_add(max_child)
                .ok_or("cubin call-tree stack requirement overflows")?;
            memo.insert(node, Some(tot));
            Ok(Some(tot))
        }

        let mut needs = StackNeeds::new();
        for (&sym, &(f, mn, mx, unb)) in &stack {
            let name = ref_sym(sym)?.0;
            let entry_bound = if unb {
                None
            } else {
                match (mn, mx) {
                    (Some(a), Some(b)) => Some(a.max(b).max(f.unwrap_or(0))),
                    (Some(a), None) | (None, Some(a)) => Some(a.max(f.unwrap_or(0))),
                    (None, None) => None,
                }
            };
            let need = if unbounded_calls || recursive || unbounded_fns.contains(name) {
                None
            } else if let Some(eb) = entry_bound {
                let direct = eb
                    .checked_add(local.get(name).copied().unwrap_or(0))
                    .ok_or("cubin kernel stack requirement overflows")?;
                if edges.get(&sym).is_none_or(Vec::is_empty) {
                    Some(direct)
                } else {
                    let mut memo = HashMap::new();
                    ref_visit(
                        sym,
                        &edges,
                        &stack,
                        &local,
                        &unbounded_fns,
                        &ref_sym,
                        &mut memo,
                    )?
                    .map(|d| direct.max(d))
                }
            } else {
                None
            };
            let key = String::from_utf8_lossy(name).into_owned();
            needs
                .entry(key)
                .and_modify(|e| {
                    *e = match (*e, need) {
                        (Some(a), Some(b)) => Some(a.max(b)),
                        _ => None,
                    };
                })
                .or_insert(need);
        }
        Ok(needs)
    }

    #[test]
    fn differential_oracle_matches_reference_across_topologies() {
        // 1. Multi-kernel DAG with helpers, local memory, and __assertfail.
        let (dag_img, dag_names) = build_bench_dag_cubin(48, 24, 3, 16);
        let got = kernel_stack_needs(&dag_img).unwrap();
        let expected = reference_kernel_stack_needs(&dag_img).unwrap();
        assert_eq!(got, expected);

        // Verify `module_max_stack_need` for K=0, 1, 4, 8 (small path), 16 (hash path), and duplicates.
        assert_eq!(
            module_max_stack_need(&dag_img, std::iter::empty()).unwrap(),
            None
        );
        for k in [1usize, 4, 8, 16, 48] {
            let subset: Vec<&str> = dag_names.iter().take(k).map(String::as_str).collect();
            let ref_max = subset.iter().map(|s| expected[*s].unwrap()).max();
            assert_eq!(
                module_max_stack_need(&dag_img, subset.iter().copied()).unwrap(),
                ref_max
            );
        }
        let with_dups = [
            dag_names[0].as_str(),
            dag_names[3].as_str(),
            dag_names[0].as_str(),
        ];
        let dup_ref = expected[dag_names[0].as_str()]
            .unwrap()
            .max(expected[dag_names[3].as_str()].unwrap());
        assert_eq!(
            module_max_stack_need(&dag_img, with_dups).unwrap(),
            Some(dup_ref)
        );
        let all_global_max = dag_names
            .iter()
            .map(|s| expected[s].unwrap())
            .max()
            .unwrap();
        assert_eq!(
            auxiliary_cubin_max_stack_need(&dag_img).unwrap(),
            all_global_max
        );

        // 2. Deep 300-node chain with skip edges (tests iterative non-recursive DAG memo).
        let chain_img = build_bench_chain_cubin(300);
        assert_eq!(
            kernel_stack_needs(&chain_img).unwrap(),
            reference_kernel_stack_needs(&chain_img).unwrap()
        );

        // 3. Duplicate symbol names, defined vs undefined externs, multi-.nv.local sums,
        //    and mixed bounded/unbounded callees sharing a common bounded subgraph.
        let mut c = SynthCubin::new();
        let dup_a = c.add_symbol("dup_ok", STB_GLOBAL, STT_FUNC, 1);
        let dup_b = c.add_symbol("dup_ok", STB_WEAK, STT_FUNC, 1);
        let dup_unb_a = c.add_symbol("dup_unb", STB_GLOBAL, STT_FUNC, 1);
        let dup_unb_b = c.add_symbol("dup_unb", STB_WEAK, STT_FUNC, 1);
        let good_caller = c.add_symbol("good_caller", STB_GLOBAL, STT_FUNC, 1);
        let bad_caller = c.add_symbol("bad_caller", STB_GLOBAL, STT_FUNC, 1);
        let shared_leaf = c.add_symbol("shared_leaf", 0, STT_FUNC, 1);
        let bad_leaf = c.add_symbol("bad_leaf", 0, STT_FUNC, 1);
        let defined_ext = c.add_symbol("defined_helper", STB_GLOBAL, STT_FUNC, 1);
        let mut info = Vec::new();
        info.extend(sval_u32_pair(EIATTR_MAX_STACK_SIZE, dup_a, 64));
        info.extend(sval_u32_pair(EIATTR_MAX_STACK_SIZE, dup_b, 128));
        info.extend(sval_u32_pair(EIATTR_MAX_STACK_SIZE, dup_unb_a, 64));
        info.extend(sval_u32_pair(EIATTR_FRAME_SIZE, dup_unb_b, 32)); // frame-only -> None
        info.extend(sval_u32_pair(EIATTR_FRAME_SIZE, good_caller, 32));
        info.extend(sval_u32_pair(EIATTR_MAX_STACK_SIZE, good_caller, 40));
        info.extend(sval_u32_pair(EIATTR_FRAME_SIZE, bad_caller, 32));
        info.extend(sval_u32_pair(EIATTR_MAX_STACK_SIZE, bad_caller, 40));
        info.extend(sval_u32_pair(EIATTR_FRAME_SIZE, shared_leaf, 80));
        info.extend(sval_u32_pair(EIATTR_FRAME_SIZE, bad_leaf, 16));
        c.add_section(".nv.info", SHT_CUDA_INFO, info);
        // Defined extern (`shndx != 0`) must NOT mark `shared_leaf` unbounded.
        c.add_section(
            ".nv.info.shared_leaf",
            SHT_CUDA_INFO,
            sval_u32(EIATTR_EXTERNS, defined_ext),
        );
        c.add_section(
            ".nv.info.bad_leaf",
            SHT_CUDA_INFO,
            sval_u32(EIATTR_CRS_STACK_SIZE, UNBOUNDED_SENTINEL),
        );
        // Two `.nv.local.shared_leaf` sections must sum (`24 + 40 = 64`).
        c.add_nobits(".nv.local.shared_leaf", 24);
        c.add_nobits(".nv.local.shared_leaf", 40);
        let mut cg = Vec::new();
        for (u, v) in [
            (good_caller, shared_leaf),
            (bad_caller, shared_leaf),
            (bad_caller, bad_leaf),
        ] {
            cg.extend_from_slice(&u.to_le_bytes());
            cg.extend_from_slice(&v.to_le_bytes());
        }
        c.add_section(".nv.callgraph", SHT_CUDA_CALLGRAPH, cg);
        let mixed_img = c.build();
        let got_mixed = kernel_stack_needs(&mixed_img).unwrap();
        let ref_mixed = reference_kernel_stack_needs(&mixed_img).unwrap();
        assert_eq!(got_mixed, ref_mixed);
        assert_eq!(got_mixed["dup_ok"], Some(128));
        assert_eq!(got_mixed["dup_unb"], None);
        assert_eq!(got_mixed["good_caller"], Some(32 + 80 + 64));
        assert_eq!(got_mixed["bad_caller"], None);
        assert_eq!(
            module_max_stack_need(&mixed_img, ["dup_ok", "good_caller"]).unwrap(),
            Some(176)
        );
        assert_eq!(
            module_max_stack_need(&mixed_img, ["good_caller", "dup_unb", "missing_sym"])
                .unwrap_err(),
            "kernel dup_unb has an unbounded stack requirement"
        );
        assert_eq!(
            module_max_stack_need(&mixed_img, ["good_caller", "missing_sym", "dup_unb"])
                .unwrap_err(),
            "kernel missing_sym has no stack record in its module"
        );
    }

    #[test]
    fn sparse_symtab_above_dense_limit_parity() {
        let mut c = SynthCubin::new();
        // Push symbol count past `DENSE_SYM_LIMIT` (65,536) to exercise `StackTable::Sparse`,
        // `NodeMap::Compact`, and `callee_sparse`.
        let filler_count = DENSE_SYM_LIMIT + 64;
        let filler_name_off = c.strtab.len() as u32;
        c.strtab.extend_from_slice(b"f\0");
        let mut filler_rec = [0u8; 24];
        filler_rec[0..4].copy_from_slice(&filler_name_off.to_le_bytes());
        for _ in 0..filler_count {
            c.symtab.extend_from_slice(&filler_rec);
        }
        let k0 = c.add_symbol("sparse_k0", STB_GLOBAL, STT_FUNC, 1);
        let h0 = c.add_symbol("sparse_h0", 0, STT_FUNC, 1);
        let assertfail = c.add_symbol("__assertfail", STB_GLOBAL, STT_FUNC, 0);
        let mut info = Vec::new();
        info.extend(sval_u32_pair(EIATTR_FRAME_SIZE, k0, 48));
        info.extend(sval_u32_pair(EIATTR_MAX_STACK_SIZE, k0, 64));
        info.extend(sval_u32_pair(EIATTR_FRAME_SIZE, h0, 112));
        c.add_section(".nv.info", SHT_CUDA_INFO, info);
        let mut cg = Vec::new();
        for (u, v) in [(k0, h0), (h0, assertfail)] {
            cg.extend_from_slice(&u.to_le_bytes());
            cg.extend_from_slice(&v.to_le_bytes());
        }
        c.add_section(".nv.callgraph", SHT_CUDA_CALLGRAPH, cg);
        let img = c.build();

        assert_eq!(
            kernel_stack_needs(&img).unwrap(),
            reference_kernel_stack_needs(&img).unwrap()
        );
        assert_eq!(
            module_max_stack_need(&img, ["sparse_k0"]).unwrap(),
            Some(160)
        );
        assert_eq!(auxiliary_cubin_max_stack_need(&img).unwrap(), 160);
    }

    #[test]
    fn non_requested_overflow_and_invalid_utf8_fallback_parity() {
        // Overflow in a non-requested symbol must still error in `module_max_stack_need`.
        let mut c = SynthCubin::new();
        let req = c.add_symbol("requested_k", STB_GLOBAL, STT_FUNC, 1);
        let other = c.add_symbol("overflow_k", STB_GLOBAL, STT_FUNC, 1);
        let mut info = Vec::new();
        info.extend(sval_u32_pair(EIATTR_MAX_STACK_SIZE, req, 32));
        info.extend(sval_u32_pair(EIATTR_MAX_STACK_SIZE, other, 64));
        c.add_section(".nv.info", SHT_CUDA_INFO, info);
        c.add_nobits(".nv.local.overflow_k", u64::MAX - 16);
        let img = c.build();
        assert!(kernel_stack_needs(&img).is_err());
        assert_eq!(
            module_max_stack_need(&img, ["requested_k"]).unwrap_err(),
            "cubin kernel stack requirement overflows"
        );

        // Invalid UTF-8 symbol name matches `String::from_utf8_lossy` fallback identically.
        let mut c2 = SynthCubin::new();
        let bad_off = c2.strtab.len() as u32;
        c2.strtab.extend_from_slice(b"bad\xffsym\0");
        let idx = (c2.symtab.len() / 24) as u32;
        let mut rec = [0u8; 24];
        rec[0..4].copy_from_slice(&bad_off.to_le_bytes());
        rec[4] = (STB_GLOBAL << 4) | STT_FUNC;
        rec[6..8].copy_from_slice(&1u16.to_le_bytes());
        c2.symtab.extend_from_slice(&rec);
        c2.add_section(
            ".nv.info",
            SHT_CUDA_INFO,
            sval_u32_pair(EIATTR_MAX_STACK_SIZE, idx, 96),
        );
        let img2 = c2.build();
        assert_eq!(
            module_max_stack_need(&img2, ["bad\u{FFFD}sym"]).unwrap(),
            Some(96)
        );
        assert_eq!(auxiliary_cubin_max_stack_need(&img2).unwrap(), 96);

        // Zero-size section with out-of-range section name fails closed in dedup check.
        let mut ro =
            synth_cubin_with_flags(&[(".nv.merc.nv.shared.reserved.0", 0x7000_0015, 0, 0)]);
        assert!(cubin_is_readonly_dedup_safe(&ro));
        let shoff = u64_at(&ro, 0x28).unwrap() as usize;
        // Corrupt section 2's `sh_name` offset past the end of `.shstrtab`.
        ro[shoff + 2 * 64..shoff + 2 * 64 + 4].copy_from_slice(&999_999u32.to_le_bytes());
        assert!(!cubin_is_readonly_dedup_safe(&ro));
    }

    fn build_bench_dag_cubin(
        num_kernels: usize,
        num_helpers: usize,
        fanout: usize,
        extra_ro_sections: usize,
    ) -> (Vec<u8>, Vec<String>) {
        let mut c = SynthCubin::new();
        let assertfail = c.add_symbol("__assertfail", STB_GLOBAL, STT_FUNC, 0);
        let mut helpers = Vec::with_capacity(num_helpers);
        let mut helper_names = Vec::with_capacity(num_helpers);
        for h in 0..num_helpers {
            let name = format!(
                "_ZN8cutlass4gemm6device14helper_stage_{h:04}_128x256x64_sm120a_fp4_accum_v2EiPKvPv"
            );
            let sym = c.add_symbol(&name, 0, STT_FUNC, 1);
            helpers.push(sym);
            helper_names.push(name);
        }
        let mut kernels = Vec::with_capacity(num_kernels);
        let mut kernel_names = Vec::with_capacity(num_kernels);
        for k in 0..num_kernels {
            let name = format!(
                "_ZN8flashinfer7kernels18fused_moe_gemm_k_{k:04}_m128_n256_k64_cta2_sm120a_mxfp4EPvPKvS3_ii"
            );
            let sym = c.add_symbol(&name, STB_GLOBAL, STT_FUNC, 1);
            kernels.push(sym);
            kernel_names.push(name);
        }

        let mut info = Vec::new();
        for (idx, &sym) in helpers.iter().enumerate() {
            let frame = 16 + ((idx as u32 * 13) & 127);
            info.extend(sval_u32_pair(EIATTR_FRAME_SIZE, sym, frame));
            info.extend(sval_u32_pair(EIATTR_MIN_STACK_SIZE, sym, frame));
            info.extend(sval_u32_pair(EIATTR_MAX_STACK_SIZE, sym, frame + 16));
            if idx % 8 == 0 {
                c.add_nobits(
                    &format!(".nv.local.{}", helper_names[idx]),
                    32 + (idx as u64 % 4) * 16,
                );
            }
            if idx % 16 == 0 {
                c.add_section(
                    &format!(".nv.info.{}", helper_names[idx]),
                    SHT_CUDA_INFO,
                    sval_u32(EIATTR_EXTERNS, assertfail),
                );
            }
        }
        for (idx, &sym) in kernels.iter().enumerate() {
            let frame = 32 + ((idx as u32 * 17) & 95);
            info.extend(sval_u32_pair(EIATTR_FRAME_SIZE, sym, frame));
            info.extend(sval_u32_pair(EIATTR_MIN_STACK_SIZE, sym, frame));
            info.extend(sval_u32_pair(EIATTR_MAX_STACK_SIZE, sym, frame + 32));
            if idx % 4 == 0 {
                c.add_nobits(
                    &format!(".nv.local.{}", kernel_names[idx]),
                    64 + (idx as u64 % 8) * 16,
                );
            }
            if idx % 8 == 0 {
                c.add_section(
                    &format!(".nv.info.{}", kernel_names[idx]),
                    SHT_CUDA_INFO,
                    sval_u32(EIATTR_EXTERNS, assertfail),
                );
            }
        }
        c.add_section(".nv.info", SHT_CUDA_INFO, info);

        if num_helpers > 0 && fanout > 0 {
            let mut cg = Vec::new();
            cg.extend_from_slice(&0u32.to_le_bytes());
            cg.extend_from_slice(&CG_DIRECT_SENTINEL.to_le_bytes());
            // Layered DAG over helpers: helper i -> helpers (i+1)..(i+1+fanout)
            for i in 0..num_helpers {
                for step in 1..=fanout {
                    let j = i + step * 3;
                    if j < num_helpers {
                        cg.extend_from_slice(&helpers[i].to_le_bytes());
                        cg.extend_from_slice(&helpers[j].to_le_bytes());
                    }
                }
                if i % 4 == 0 {
                    cg.extend_from_slice(&helpers[i].to_le_bytes());
                    cg.extend_from_slice(&assertfail.to_le_bytes());
                }
            }
            // Each kernel calls `fanout` entry helpers spread across the upper DAG layers.
            let entry_band = (num_helpers / 4).max(1);
            for (k_idx, &k_sym) in kernels.iter().enumerate() {
                for f in 0..fanout {
                    let h_idx = (k_idx + f * 7) % entry_band;
                    cg.extend_from_slice(&k_sym.to_le_bytes());
                    cg.extend_from_slice(&helpers[h_idx].to_le_bytes());
                }
            }
            c.add_section(".nv.callgraph", SHT_CUDA_CALLGRAPH, cg);
        }

        for s in 0..extra_ro_sections {
            c.add_section(&format!(".text.k_{s:04}"), 1, vec![0u8; 32]);
            c.add_section(&format!(".nv.constant0.k_{s:04}"), 1, vec![0u8; 16]);
        }

        (c.build(), kernel_names)
    }

    fn build_bench_chain_cubin(nodes: usize) -> Vec<u8> {
        let mut c = SynthCubin::new();
        let mut syms = Vec::with_capacity(nodes);
        for i in 0..nodes {
            let name = format!("_ZN5chain4node_{i:04}_sm120aEv");
            syms.push(c.add_symbol(&name, STB_GLOBAL, STT_FUNC, 1));
        }
        let mut info = Vec::new();
        for (i, &s) in syms.iter().enumerate() {
            let frame = 16 + ((i as u32 * 7) & 63);
            info.extend(sval_u32_pair(EIATTR_FRAME_SIZE, s, frame));
            info.extend(sval_u32_pair(EIATTR_MAX_STACK_SIZE, s, frame));
        }
        c.add_section(".nv.info", SHT_CUDA_INFO, info);
        let mut cg = Vec::new();
        cg.extend_from_slice(&0u32.to_le_bytes());
        cg.extend_from_slice(&CG_DIRECT_SENTINEL.to_le_bytes());
        for i in 0..nodes.saturating_sub(1) {
            cg.extend_from_slice(&syms[i].to_le_bytes());
            cg.extend_from_slice(&syms[i + 1].to_le_bytes());
            if i + 2 < nodes {
                cg.extend_from_slice(&syms[i].to_le_bytes());
                cg.extend_from_slice(&syms[i + 2].to_le_bytes());
            }
            if i + 5 < nodes {
                cg.extend_from_slice(&syms[i].to_le_bytes());
                cg.extend_from_slice(&syms[i + 5].to_le_bytes());
            }
        }
        c.add_section(".nv.callgraph", SHT_CUDA_CALLGRAPH, cg);
        c.build()
    }

    #[test]
    #[ignore]
    fn bench_stack_limit_cold_boot_suites() {
        use std::hint::black_box;
        use std::time::Instant;

        let (dag_img, dag_names) = build_bench_dag_cubin(512, 256, 3, 256);
        let dag_req16: Vec<&str> = dag_names
            .iter()
            .step_by(32)
            .take(16)
            .map(String::as_str)
            .collect();

        let (leaf_img, leaf_names) = build_bench_dag_cubin(1024, 0, 0, 512);
        let leaf_req8: Vec<&str> = leaf_names
            .iter()
            .step_by(128)
            .take(8)
            .map(String::as_str)
            .collect();

        let (aux_img, _) = build_bench_dag_cubin(256, 128, 3, 128);
        let chain_img = build_bench_chain_cubin(256);

        let dedup_specs: Vec<(String, u32, u64, u64)> = (0..512)
            .flat_map(|i| {
                [
                    (format!(".text.k_{i:04}"), 1u32, 0x6u64, 32u64),
                    (format!(".nv.constant0.k_{i:04}"), 1u32, 0x2u64, 16u64),
                    (
                        format!(".nv.shared.k_{i:04}"),
                        SHT_NOBITS,
                        SHF_WRITE | 0x2,
                        4096u64,
                    ),
                    (
                        format!(".nv.local.k_{i:04}"),
                        SHT_NOBITS,
                        SHF_WRITE | 0x2,
                        128u64,
                    ),
                ]
            })
            .collect();
        let dedup_refs: Vec<(&str, u32, u64, u64)> = dedup_specs
            .iter()
            .map(|(n, k, f, s)| (n.as_str(), *k, *f, *s))
            .collect();
        let dedup_img = synth_cubin_with_flags(&dedup_refs);

        fn hash_needs(needs: &StackNeeds) -> u64 {
            let mut pairs: Vec<(&str, Option<u64>)> =
                needs.iter().map(|(k, &v)| (k.as_str(), v)).collect();
            pairs.sort_unstable_by(|a, b| a.0.cmp(b.0));
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for (k, v) in pairs {
                for &b in k.as_bytes() {
                    h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
                }
                let tag = match v {
                    None => u64::MAX,
                    Some(x) => x ^ 0x55aa_55aa_55aa_55aa,
                };
                h = (h ^ tag).wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        }

        let run = |label: &str, iters: usize, f: &mut dyn FnMut() -> u64| {
            // Warmup
            let mut chk = 0u64;
            for _ in 0..3 {
                chk = black_box(f());
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                chk = black_box(f());
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("BENCH {label} {us:.3} us checksum={chk:#018x}");
        };

        run("module_max_need_dag_512k_256h_16req", 30, &mut || {
            module_max_stack_need(black_box(&dag_img), black_box(dag_req16.iter().copied()))
                .unwrap()
                .unwrap()
        });
        run("kernel_stack_needs_dag_512k_256h", 20, &mut || {
            let m = kernel_stack_needs(black_box(&dag_img)).unwrap();
            hash_needs(&m)
        });
        run("module_max_need_leaf_1024k_8req", 80, &mut || {
            module_max_stack_need(black_box(&leaf_img), black_box(leaf_req8.iter().copied()))
                .unwrap()
                .unwrap()
        });
        run("auxiliary_cubin_max_need_256k_128h", 40, &mut || {
            auxiliary_cubin_max_stack_need(black_box(&aux_img)).unwrap()
        });
        run("cubin_readonly_dedup_safe_2048sec", 200, &mut || {
            u64::from(cubin_is_readonly_dedup_safe(black_box(&dedup_img)))
        });
        run("kernel_stack_needs_deep_chain_256", 20, &mut || {
            let m = kernel_stack_needs(black_box(&chain_img)).unwrap();
            hash_needs(&m)
        });
    }
}
