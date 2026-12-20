//! Parse the payload-2 protobuf bodies.
//!
//! Each body is decoded once against the tables in [`super::schema`] and then
//! read through typed accessors. The tables carry the format's field numbers
//! and wire shapes (the format facts, with their source above them); the rules
//! below — what a location path may contain, which Engram plane a rank stages,
//! how a prepared view binds to its allocation — are Ember's own.

use super::schema::*;
use super::*;
use crate::wire::{push_packed_varints, visit_packed_varints, Message};
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};

/// Narrow one unsigned wire integer to `u32`, naming the declaring field when
/// the value cannot fit instead of silently aliasing its low bits.
pub(super) fn checked_u32(value: u64, what: &str) -> Result<u32> {
    u32::try_from(value)
        .map_err(|_| Error::Manifest(format!("{what} {value} is wider than u32")))
}

// ------------------------------------------------------------ fast cold-boot maps & formatters

/// Per-instance randomly seeded 64-bit word-wide hasher for internal
/// cold-boot validation/planning tables. Every `FastBuildHasher::default()`
/// derives an independent non-guessable seed from `RandomState`, keeping
/// pre-signature manifest tables resistant to collision DoS while hashing
/// 8 bytes per step instead of SipHash-1-3.
#[derive(Clone, Copy)]
pub(super) struct FastBuildHasher(u64);

impl Default for FastBuildHasher {
    #[inline]
    fn default() -> Self {
        static BASE: OnceLock<u64> = OnceLock::new();
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let base = *BASE.get_or_init(|| {
            let mut h = RandomState::new().build_hasher();
            h.write_u64(0x9e37_79b9_7f4a_7c15);
            h.finish()
        });
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut x = base.wrapping_add(seq.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        Self(x ^ (x >> 31))
    }
}

pub(super) struct FastHasher(u64);

const FAST_HASH_K: u64 = 0x517c_c1b7_2722_0a95;

impl FastHasher {
    #[inline]
    fn mix_word(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(FAST_HASH_K);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        self.mix_word(bytes.len() as u64);
        while bytes.len() >= 8 {
            let word = u64::from_ne_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            self.mix_word(word);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let word = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            self.mix_word(u64::from(word));
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let word = u16::from_ne_bytes([bytes[0], bytes[1]]);
            self.mix_word(u64::from(word));
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.mix_word(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix_word(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix_word(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix_word(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix_word(i as u64);
    }
}

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher(self.0)
    }
}

pub(super) type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;
pub(super) type FastSet<K> = HashSet<K, FastBuildHasher>;

#[inline]
pub(super) fn fast_map_with_capacity<K, V>(cap: usize) -> FastMap<K, V> {
    HashMap::with_capacity_and_hasher(cap, FastBuildHasher::default())
}

#[inline]
pub(super) fn fast_set_with_capacity<K>(cap: usize) -> FastSet<K> {
    HashSet::with_capacity_and_hasher(cap, FastBuildHasher::default())
}

/// 1-entry inline + `FastMap` memo over one signed descriptor `BTreeMap`.
/// Real packages pack thousands of resources, initializers, and globals into
/// a handful of signed payload blobs; caching validated lengths eliminates
/// tens of thousands of repeated `BTreeMap<Vec<u8>, u64>` walks while
/// delegating every refusal directly to `check_slice_in` / `check_use_in`
/// for identical error wording and precedence.
pub(super) struct DescriptorLookupCache<'a> {
    descriptors: &'a BTreeMap<Vec<u8>, u64>,
    last_id: [u8; 32],
    last_len: u64,
    has_last: bool,
    seen: FastMap<[u8; 32], u64>,
}

impl<'a> DescriptorLookupCache<'a> {
    #[inline]
    pub(super) fn new(descriptors: &'a BTreeMap<Vec<u8>, u64>) -> Self {
        Self {
            descriptors,
            last_id: [0u8; 32],
            last_len: 0,
            has_last: false,
            seen: FastMap::with_hasher(FastBuildHasher::default()),
        }
    }

    #[inline]
    fn lookup_nonzero(&mut self, id: &[u8]) -> Option<u64> {
        let key: &[u8; 32] = id.try_into().ok()?;
        if self.has_last && self.last_id == *key {
            return Some(self.last_len);
        }
        if let Some(&len) = self.seen.get(key) {
            self.last_id = *key;
            self.last_len = len;
            self.has_last = true;
            return Some(len);
        }
        let &len = self.descriptors.get(id)?;
        if len == 0 {
            return None;
        }
        self.seen.insert(*key, len);
        self.last_id = *key;
        self.last_len = len;
        self.has_last = true;
        Some(len)
    }

    #[inline]
    pub(super) fn check_slice(&mut self, payload: &Payload2, slice: &PayloadSlice) -> Result<u64> {
        if let Some(length) = self.lookup_nonzero(&slice.payload_id) {
            if slice.nbytes != 0
                && slice
                    .offset
                    .checked_add(slice.nbytes)
                    .is_some_and(|end| end <= length)
            {
                return Ok(length);
            }
        }
        payload.check_slice_in(slice, self.descriptors)
    }

    #[inline]
    pub(super) fn check_use(
        &mut self,
        payload: &Payload2,
        value: &PayloadUse,
        permitted: &[u64],
    ) -> Result<u64> {
        if matches!(value.role, 1..=6) && (permitted.is_empty() || permitted.contains(&value.role))
        {
            return self.check_slice(payload, &value.slice);
        }
        payload.check_use_in(value, permitted, self.descriptors)
    }
}

#[inline]
pub(super) fn push_u64_decimal(out: &mut String, mut value: u64) {
    let mut buf = [0u8; 20];
    let mut idx = buf.len();
    loop {
        idx -= 1;
        buf[idx] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    let digits = std::str::from_utf8(&buf[idx..]).expect("ASCII decimal digits");
    out.push_str(digits);
}

#[inline]
fn push_rank_prefix(out: &mut String, world: usize, rank_id: u32) {
    if world > 1 {
        out.push_str("rank-");
        push_u64_decimal(out, u64::from(rank_id));
        out.push('-');
    }
}

#[inline]
pub(super) fn fmt_rank_alloc_file(
    world: usize,
    rank_id: u32,
    index: usize,
    alloc_name: &str,
) -> String {
    let mut out = String::with_capacity(24 + alloc_name.len());
    push_rank_prefix(&mut out, world, rank_id);
    out.push_str("alloc-");
    push_u64_decimal(&mut out, index as u64);
    out.push('-');
    out.push_str(alloc_name);
    out
}

#[inline]
pub(super) fn fmt_rank_alloc_extent(
    world: usize,
    rank_id: u32,
    index: usize,
    alloc_name: &str,
    offset: u64,
) -> String {
    let mut out = String::with_capacity(44 + alloc_name.len());
    push_rank_prefix(&mut out, world, rank_id);
    out.push_str("alloc-");
    push_u64_decimal(&mut out, index as u64);
    out.push('-');
    out.push_str(alloc_name);
    out.push('@');
    push_u64_decimal(&mut out, offset);
    out
}

#[inline]
pub(super) fn fmt_rank_resource_file(
    world: usize,
    rank_id: u32,
    index: usize,
    resource_id: u64,
) -> String {
    let mut out = String::with_capacity(48);
    push_rank_prefix(&mut out, world, rank_id);
    out.push_str("resource-");
    push_u64_decimal(&mut out, index as u64);
    out.push('-');
    push_u64_decimal(&mut out, resource_id);
    out
}

#[inline]
pub(super) fn fmt_rank_global_file(
    world: usize,
    rank_id: u32,
    module_index: usize,
    global_index: usize,
    symbol: &str,
) -> String {
    let mut out = String::with_capacity(40 + symbol.len());
    push_rank_prefix(&mut out, world, rank_id);
    out.push_str("global-");
    push_u64_decimal(&mut out, module_index as u64);
    out.push('-');
    push_u64_decimal(&mut out, global_index as u64);
    out.push('-');
    out.push_str(symbol);
    out
}

#[inline]
pub(super) fn fmt_prefixed_u64(prefix: &str, value: u64) -> String {
    let mut out = String::with_capacity(prefix.len() + 20);
    out.push_str(prefix);
    push_u64_decimal(&mut out, value);
    out
}

#[inline]
pub(super) fn fmt_prefixed_str(prefix: &str, tail: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + tail.len());
    out.push_str(prefix);
    out.push_str(tail);
    out
}

#[inline]
pub(super) fn fmt_global_source(module_name: &str, symbol: &str) -> String {
    let mut out = String::with_capacity(8 + module_name.len() + symbol.len());
    out.push_str("global:");
    out.push_str(module_name);
    out.push('.');
    out.push_str(symbol);
    out
}

#[inline]
pub(super) fn fmt_init_tensor_name(index: usize, alloc_name: &str, offset: u64) -> String {
    let mut out = String::with_capacity(36 + alloc_name.len());
    out.push_str("initializer:");
    push_u64_decimal(&mut out, index as u64);
    out.push(':');
    out.push_str(alloc_name);
    out.push('@');
    push_u64_decimal(&mut out, offset);
    out
}

#[inline]
fn set_first<T>(slot: &mut Option<T>, value: T) {
    if slot.is_none() {
        *slot = Some(value);
    }
}

#[inline]
fn lossy_string(bytes: Option<&[u8]>) -> String {
    bytes
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_default()
}

// ------------------------------------------------------------------- parsing

pub(super) fn fixed_digest(bytes: &[u8], what: &str) -> Result<[u8; 32]> {
    if bytes.len() != 32 {
        return Err(Error::Manifest(format!(
            "{what} must be 32 bytes, found {}",
            bytes.len()
        )));
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(bytes);
    Ok(out)
}

fn tensor_extent(layout: &Layout, file_len: u64, name: &str) -> Result<Option<(u64, usize)>> {
    let Some((offset, len)) = layout.tensor_abs(name) else {
        return Ok(None);
    };
    if len > container::MAX_METADATA {
        return Err(Error::Container(format!(
            "{name} declares {len} B; this reader accepts at most {} B",
            container::MAX_METADATA
        )));
    }
    let end = offset.checked_add(len).ok_or_else(|| {
        Error::Container(format!("{name} extent overflows the file address space"))
    })?;
    if end > file_len {
        return Err(Error::Container(format!(
            "{name} needs {len} B at offset {offset} but the file holds {file_len} B"
        )));
    }
    let len = usize::try_from(len)
        .map_err(|_| Error::Container(format!("{name} is wider than the host address space")))?;
    Ok(Some((offset, len)))
}

pub(super) fn read_tensor(layout: &Layout, file: &mut File, name: &str) -> Result<Option<Vec<u8>>> {
    if layout.tensor_abs(name).is_none() {
        return Ok(None);
    }
    let file_len = file.metadata()?.len();
    let Some((offset, len)) = tensor_extent(layout, file_len, name)? else {
        return Ok(None);
    };
    file.seek(SeekFrom::Start(offset))?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|e| Error::Container(format!("cannot allocate {len} B for {name}: {e}")))?;
    out.resize(len, 0);
    file.read_exact(&mut out)?;
    Ok(Some(out))
}

#[cfg(unix)]
pub(super) fn read_tensor_at(
    layout: &Layout,
    file: &File,
    file_len: u64,
    name: &str,
) -> Result<Option<Vec<u8>>> {
    use std::os::unix::fs::FileExt;
    let Some((offset, len)) = tensor_extent(layout, file_len, name)? else {
        return Ok(None);
    };
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|e| Error::Container(format!("cannot allocate {len} B for {name}: {e}")))?;
    out.resize(len, 0);
    file.read_exact_at(&mut out, offset)?;
    Ok(Some(out))
}

pub(super) fn parse_descriptor_raw(raw: &[u8]) -> Result<([u8; 32], u64)> {
    let mut id_bytes: Option<&[u8]> = None;
    let mut nbytes: Option<u64> = None;
    Message::visit(raw, &S_PAYLOAD_DESCRIPTOR, |field| {
        match field.num {
            1 => {
                if id_bytes.is_none() {
                    id_bytes = field.as_bytes();
                }
            }
            2 => {
                if nbytes.is_none() {
                    nbytes = field.as_u64();
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let id_slice = id_bytes.unwrap_or(&[]);
    if id_slice.len() != 32 {
        return Err(Error::Manifest(format!(
            "payload descriptor id must be 32 bytes, found {}",
            id_slice.len()
        )));
    }
    let nbytes = nbytes.unwrap_or(0);
    if nbytes == 0 {
        return Err(Error::Manifest(format!(
            "payload descriptor {} has zero length",
            hex::encode(id_slice)
        )));
    }
    let mut id = [0u8; 32];
    id.copy_from_slice(id_slice);
    Ok((id, nbytes))
}

pub(super) fn add_parsed_descriptor(
    map: &mut BTreeMap<Vec<u8>, u64>,
    id: &[u8; 32],
    nbytes: u64,
) -> Result<()> {
    match map.get(id.as_slice()) {
        Some(previous) if *previous != nbytes => Err(Error::Manifest(format!(
            "payload {} is described with both {previous} B and {nbytes} B",
            hex::encode(id)
        ))),
        Some(_) => Ok(()),
        None => {
            map.insert(id.to_vec(), nbytes);
            Ok(())
        }
    }
}

pub(super) fn add_descriptor(map: &mut BTreeMap<Vec<u8>, u64>, raw: &[u8]) -> Result<()> {
    let (id, nbytes) = parse_descriptor_raw(raw)?;
    add_parsed_descriptor(map, &id, nbytes)
}

pub(super) fn strict_string(bytes: Option<&[u8]>, what: &str) -> Result<String> {
    let Some(bytes) = bytes else {
        return Ok(String::new());
    };
    std::str::from_utf8(bytes)
        .map(str::to_owned)
        .map_err(|e| Error::Manifest(format!("{what} is not UTF-8: {e}")))
}

/// A payload location is a package-relative path with plain components.
///
/// The empty path names the primary. A component is at most 128 bytes of
/// `[A-Za-z0-9._-]` and is neither `.` nor `..`; a path has at most 16
/// components, at most 512 bytes, and no backslash or NUL anywhere. Anything
/// else could address a file outside the package root or a non-portable name.
pub(super) fn validate_location_file(file: &str) -> Result<()> {
    const MAX_PATH_BYTES: usize = 512;
    const MAX_COMPONENTS: usize = 16;
    const MAX_COMPONENT_BYTES: usize = 128;
    fn plain(component: &str) -> bool {
        !component.is_empty()
            && component.len() <= MAX_COMPONENT_BYTES
            && component != "."
            && component != ".."
            && component
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    }
    if file.is_empty() {
        return Ok(());
    }
    if file.len() > MAX_PATH_BYTES || file.bytes().any(|b| b == b'\\' || b == 0) {
        return Err(Error::Manifest(format!(
            "payload location path {file:?} is invalid"
        )));
    }
    let mut components = 0usize;
    for component in file.split('/') {
        components += 1;
        if components > MAX_COMPONENTS || !plain(component) {
            return Err(Error::Manifest(format!(
                "payload location path {file:?} has an invalid component"
            )));
        }
    }
    Ok(())
}

pub(super) fn parse_locations(buf: &[u8]) -> Result<Vec<Location>> {
    let mut version: Option<u64> = None;
    let mut loc_raws: Vec<&[u8]> = Vec::new();
    let mut hints: Vec<&[u8]> = Vec::new();
    Message::visit(buf, &S_LOCATION_SET, |field| {
        match field.num {
            1 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut version, v);
                }
            }
            2 => {
                if let Some(b) = field.as_bytes() {
                    loc_raws.push(b);
                }
            }
            3 => {
                if let Some(b) = field.as_bytes() {
                    hints.push(b);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let version = version.unwrap_or(0);
    if version != u64::from(FORMAT_VERSION) {
        return Err(Error::Unsupported {
            feature: "locations-format",
            detail: format!(
                "unsupported location set version {version}; this runtime requires {FORMAT_VERSION}"
            ),
        });
    }
    for bytes in hints {
        let hint = std::str::from_utf8(bytes).map_err(|e| {
            Error::Manifest(format!("location set deployment hint is not UTF-8: {e}"))
        })?;
        if hint.is_empty() || hint.len() > 128 || hint.chars().any(char::is_control) {
            return Err(Error::Manifest(format!(
                "location set deployment hint {hint:?} is invalid"
            )));
        }
    }
    let mut out = Vec::with_capacity(loc_raws.len());
    let mut seen: FastSet<[u8; 32]> = fast_set_with_capacity(loc_raws.len());
    for raw in loc_raws {
        let mut id_bytes: Option<&[u8]> = None;
        let mut file_bytes: Option<&[u8]> = None;
        let mut tensor_bytes: Option<&[u8]> = None;
        Message::visit(raw, &S_LOCATION, |field| {
            match field.num {
                1 => {
                    if let Some(b) = field.as_bytes() {
                        set_first(&mut id_bytes, b);
                    }
                }
                2 => {
                    if let Some(b) = field.as_bytes() {
                        set_first(&mut file_bytes, b);
                    }
                }
                3 => {
                    if let Some(b) = field.as_bytes() {
                        set_first(&mut tensor_bytes, b);
                    }
                }
                _ => {}
            }
            Ok(())
        })?;
        let id_slice = id_bytes.unwrap_or(&[]);
        if id_slice.len() != 32 {
            return Err(Error::Manifest(format!(
                "payload location id must be 32 bytes, found {}",
                id_slice.len()
            )));
        }
        let mut key = [0u8; 32];
        key.copy_from_slice(id_slice);
        if !seen.insert(key) {
            return Err(Error::Manifest(format!(
                "payload {} resolves to more than one location",
                hex::encode(id_slice)
            )));
        }
        let file = strict_string(file_bytes, "payload location file")?;
        validate_location_file(&file)?;
        let tensor = strict_string(tensor_bytes, "payload location tensor")?;
        if tensor.is_empty() || tensor.len() > 512 || tensor.chars().any(char::is_control) {
            return Err(Error::Manifest(format!(
                "payload {} names an invalid tensor {:?}",
                hex::encode(id_slice),
                tensor
            )));
        }
        out.push(Location {
            id: id_slice.to_vec(),
            file,
            tensor,
        });
    }
    Ok(out)
}

fn parse_slice_raw(raw: &[u8]) -> Result<PayloadSlice> {
    let mut id_bytes: Option<&[u8]> = None;
    let mut offset: Option<u64> = None;
    let mut nbytes: Option<u64> = None;
    Message::visit(raw, &S_PAYLOAD_SLICE, |field| {
        match field.num {
            1 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut id_bytes, b);
                }
            }
            2 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut offset, v);
                }
            }
            3 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut nbytes, v);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let id_slice = id_bytes.unwrap_or(&[]);
    if id_slice.len() != 32 {
        return Err(Error::Manifest(format!(
            "payload slice id must be 32 bytes, found {}",
            id_slice.len()
        )));
    }
    let nbytes = nbytes.unwrap_or(0);
    if nbytes == 0 {
        return Err(Error::Manifest(format!(
            "payload slice {} has zero length",
            hex::encode(id_slice)
        )));
    }
    Ok(PayloadSlice {
        payload_id: id_slice.to_vec(),
        offset: offset.unwrap_or(0),
        nbytes,
    })
}

fn parse_use_raw(raw: &[u8]) -> Result<PayloadUse> {
    let mut slice_raw: Option<&[u8]> = None;
    let mut role: Option<u64> = None;
    Message::visit(raw, &S_PAYLOAD_USE, |field| {
        match field.num {
            1 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut slice_raw, b);
                }
            }
            2 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut role, v);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let slice_raw = slice_raw.ok_or_else(|| Error::Manifest("payload use has no slice".into()))?;
    Ok(PayloadUse {
        slice: parse_slice_raw(slice_raw)?,
        role: role.unwrap_or(0),
    })
}

pub(super) fn parse_use(msg: Message<'_>) -> Result<PayloadUse> {
    parse_use_raw(msg.raw())
}

/// One Engram input buffer must have the exact dtype, contiguous shape and
/// byte length the row reader and hash consumer use. A shape that is merely
/// "wide enough" would stage rows at the wrong stride, so it is refused.
pub(super) fn validate_engram_buffer(
    buffer: &Buffer,
    dtype: &str,
    shape: &[u64],
    element_size: u64,
    layer: u32,
    label: &str,
) -> Result<()> {
    let expected: u64 = shape
        .iter()
        .try_fold(1u64, |total, value| total.checked_mul(*value))
        .and_then(|count| count.checked_mul(element_size))
        .ok_or_else(|| {
            Error::Manifest(format!(
                "Engram table {layer} {label} buffer shape {shape:?} overflows u64"
            ))
        })?;
    let mut strides: Vec<u64> = Vec::with_capacity(shape.len());
    let mut stride = 1;
    for value in shape.iter().rev() {
        strides.push(stride);
        stride = stride.saturating_mul(*value);
    }
    strides.reverse();
    if buffer.dtype != dtype
        || buffer.shape != shape
        || buffer.strides != strides
        || buffer.nbytes != expected
    {
        return Err(Error::Manifest(format!(
            "Engram table {layer} {label} buffer {} is {} {:?} strides {:?} ({} B); \
             expected {dtype} {shape:?} strides {strides:?} ({expected} B)",
            buffer.name, buffer.dtype, buffer.shape, buffer.strides, buffer.nbytes
        )));
    }
    Ok(())
}

/// Indexed per-payload set of disjoint byte ranges owned by Engram planes.
/// Checks each new span in O(log S) against its immediate predecessor and
/// successor instead of scanning every previously inserted span.
#[derive(Default)]
pub(super) struct EngramSpanSet {
    by_payload: FastMap<Vec<u8>, std::collections::BTreeMap<u64, (u64, String)>>,
    count: usize,
}

impl EngramSpanSet {
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.count
    }
}

/// Record one staged plane and refuse a byte range another table already owns.
/// Shared planes are legal for one deployment; two tables silently reading the
/// same bytes as different geometry are not.
pub(super) fn push_engram_span(
    spans: &mut EngramSpanSet,
    plane: &PayloadUse,
    label: String,
) -> Result<()> {
    let start = plane.slice.offset;
    let end = start
        .checked_add(plane.slice.nbytes)
        .ok_or_else(|| Error::Manifest(format!("{label} span overflows u64")))?;
    let tree = if let Some(tree) = spans.by_payload.get_mut(plane.slice.payload_id.as_slice()) {
        tree
    } else {
        spans
            .by_payload
            .entry(plane.slice.payload_id.clone())
            .or_default()
    };
    if let Some((&old_start, (old_end, previous))) = tree.range(..=start).next_back() {
        if start < *old_end && old_start < end {
            return Err(Error::Manifest(format!(
                "{label} overlaps {previous} inside one payload"
            )));
        }
    }
    if let Some((&old_start, (old_end, previous))) = tree.range(start..).next() {
        if start < *old_end && old_start < end {
            return Err(Error::Manifest(format!(
                "{label} overlaps {previous} inside one payload"
            )));
        }
    }
    if start < end {
        tree.insert(start, (end, label));
    }
    spans.count += 1;
    Ok(())
}

/// The rank-local hash-column staging one Engram table declares.
#[derive(Debug, Clone)]
pub(super) struct EngramStaging {
    /// Columns this rank's hash buffer carries: canonical for the full
    /// layout, `canonical / world` for compact.
    pub heads: usize,
}

/// Decide full versus compact staging for one table and one rank.
///
/// The selected rank's graph buffer width (`engram_<l>_hashes.shape[1]`) is
/// the declaration. A width equal to the table's canonical head count stages
/// every head. Any other width is accepted only as the compact head partition:
/// the table must be head-partitioned, the deployment must have more than one
/// rank, the canonical heads must divide the world, and the selected shard
/// span must own exactly the declared columns. Ownership is read from the
/// signed shard spans and hash offsets, not an index table (the package
/// carries none).
///
/// Fail closed: a width that is neither canonical nor a valid compact width is
/// a named manifest error, never a guess. A buffer whose shape is not
/// `[tokens, heads]` has no declared width; the canonical layout is planned
/// and the exact-shape check names the malformed buffer.
pub(super) fn engram_staging(
    table: &EngramTableWire,
    selected_rank: u32,
    selected_first_row: u64,
    selected_rows: u64,
    world: usize,
    declared: Option<u64>,
) -> Result<EngramStaging> {
    let canonical = table.primes.len();
    let Some(declared) = declared else {
        return Ok(EngramStaging { heads: canonical });
    };
    let declared = usize::try_from(declared).map_err(|_| {
        Error::Manifest(format!(
            "Engram table {} rank {selected_rank} declares a hash width wider than usize",
            table.layer
        ))
    })?;
    let heads = if declared == canonical {
        canonical
    } else {
        compact_staging(
            table,
            selected_rank,
            selected_first_row,
            selected_rows,
            world,
            declared,
            canonical,
        )?
    };
    Ok(EngramStaging { heads })
}

/// The structural proof behind one compact width. Each refusal names the rule
/// that failed and the signed numbers it compared.
#[allow(clippy::too_many_arguments)]
fn compact_staging(
    table: &EngramTableWire,
    selected_rank: u32,
    selected_first_row: u64,
    selected_rows: u64,
    world: usize,
    declared: usize,
    canonical: usize,
) -> Result<usize> {
    let of_canonical = |suffix: &str| {
        Error::Manifest(format!(
            "Engram table {} rank {selected_rank} declares {declared} of {canonical} hash \
             column(s), {suffix}",
            table.layer
        ))
    };
    if table.shards.is_empty() {
        return Err(of_canonical(
            "but a compact width needs a head-partitioned table and this table carries no shards",
        ));
    }
    let layout = EngramRowLayout::classify(
        table.shards.iter().map(|shard| shard.rows),
        &table.primes,
        &table.offsets,
    );
    if layout != EngramRowLayout::HeadPartitioned {
        return Err(of_canonical(
            "but the selected span holds every head; only a head-partitioned table stages a \
             compact width",
        ));
    }
    if world <= 1 {
        return Err(of_canonical(
            "but the deployment stages one rank; a compact width needs a multi-rank head \
             partition",
        ));
    }
    if !canonical.is_multiple_of(world) {
        return Err(Error::Manifest(format!(
            "Engram table {} rank {selected_rank} declares {declared} of {canonical} hash \
             column(s), but {canonical} canonical heads do not divide {world} ranks",
            table.layer
        )));
    }
    let compact = canonical / world;
    if declared != compact {
        return Err(Error::Manifest(format!(
            "Engram table {} rank {selected_rank} declares {declared} hash column(s); a \
             {world}-rank head partition of {canonical} canonical heads stages exactly \
             {compact}, and the full layout stages {canonical}",
            table.layer
        )));
    }
    if table.request_buffer.is_empty() {
        return Err(Error::Manifest(format!(
            "Engram table {} rank {selected_rank} declares {declared} compact hash column(s) \
             but no request mailbox; the device hash source needs its mapped-host ring",
            table.layer
        )));
    }
    let owned = engram_owned_columns(
        &table.primes,
        &table.offsets,
        selected_first_row,
        selected_rows,
    );
    if owned.len() != declared {
        return Err(Error::Manifest(format!(
            "Engram table {} rank {selected_rank} declares {declared} compact hash column(s) \
             but its shard span [{selected_first_row}, {}) owns {} canonical column(s)",
            table.layer,
            selected_first_row.saturating_add(selected_rows),
            owned.len()
        )));
    }
    Ok(declared)
}

/// Plan the selected rank's Engram planes into the synthetic image.
///
/// The selected planes are the whole table for a shared catalog and the
/// rank-local shard for a partitioned one. Every plane is a `MaterializeStep`
/// so [`Payload2::verify_stored_payloads`] re-hashes its signed payload before
/// the image is published; a missing or zero-length plane is refused here
/// rather than replaced by zeros.
///
/// The rank's own `Execution` names the hash-buffer width, so a compact
/// package plans `staged_heads: Some(canonical / world)` while a full package
/// keeps `None` and stages all canonical columns.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_engram(
    engram: &EngramWire,
    selected_rank: u32,
    world: usize,
    execution: Option<&Execution>,
    files: &mut Vec<FileRow>,
    steps: &mut Vec<MaterializeStep>,
    offset: &mut u64,
) -> Result<Payload2Engram> {
    let mut tables = Vec::with_capacity(engram.tables.len());
    let buffer_width_by_name: Option<FastMap<&str, Option<u64>>> = execution.and_then(|exec| {
        if engram.tables.len() > 1 && exec.buffers.len() > 16 {
            let mut map = fast_map_with_capacity(exec.buffers.len());
            for buffer in &exec.buffers {
                map.entry(buffer.name.as_str())
                    .or_insert_with(|| buffer.shape.get(1).copied());
            }
            Some(map)
        } else {
            None
        }
    });
    for (index, table) in engram.tables.iter().enumerate() {
        let (weights, scales, selected_first_row, selected_rows) = if table.shards.is_empty() {
            (table.weights.clone(), table.scales.clone(), 0, table.rows)
        } else {
            let shard = table.shards.iter().find(|s| s.rank == selected_rank);
            match shard {
                Some(shard) => (
                    shard.weights.clone(),
                    shard.scales.clone(),
                    shard.first_row,
                    shard.rows,
                ),
                None => {
                    return Err(Error::Manifest(format!(
                        "Engram table {} names no partition for selected rank {selected_rank}",
                        table.layer
                    )))
                }
            }
        };
        let row_layout = EngramRowLayout::classify(
            table.shards.iter().map(|shard| shard.rows),
            &table.primes,
            &table.offsets,
        );
        // The rank's graph buffer declares the staging width. A missing
        // execution or an unshaped buffer plans the canonical layout; the
        // validation pass names the malformed buffer instead of this plan.
        let declared = if let Some(ref map) = buffer_width_by_name {
            map.get(table.hash_buffer.as_str()).copied().flatten()
        } else {
            execution
                .and_then(|execution| {
                    execution
                        .buffers
                        .iter()
                        .find(|buffer| buffer.name == table.hash_buffer)
                })
                .and_then(|buffer| buffer.shape.get(1).copied())
        };
        let staging = engram_staging(
            table,
            selected_rank,
            selected_first_row,
            selected_rows,
            world,
            declared,
        )?;
        let staged_heads = (staging.heads != table.primes.len()).then_some(staging.heads);
        let mut plane = |label: &str, use_: Option<&PayloadUse>| -> Result<(u64, u64)> {
            let use_ = use_.ok_or_else(|| {
                Error::Manifest(format!(
                    "Engram table {} has no {label} plane for selected rank {selected_rank}",
                    table.layer
                ))
            })?;
            let start = *offset;
            *offset = offset.checked_add(use_.slice.nbytes).ok_or_else(|| {
                Error::Manifest(format!(
                    "Engram table {} {label} plane overflows the payload image",
                    table.layer
                ))
            })?;
            let file = if world > 1 {
                format!("rank-{selected_rank}-engram-{index}-{label}")
            } else {
                format!("engram-{index}-{label}")
            };
            files.push(FileRow {
                name: file.clone(),
                offset: start,
                size: use_.slice.nbytes,
            });
            steps.push(MaterializeStep {
                file,
                offset: start,
                size: use_.slice.nbytes,
                op: MaterializeOp::Slice(use_.clone()),
                scope: StepScope::Rank(selected_rank),
            });
            Ok((start, use_.slice.nbytes))
        };
        let (weights_offset, weights_bytes) = plane("weights", weights.as_ref())?;
        let (scales_offset, scales_bytes) = plane("scales", scales.as_ref())?;
        tables.push(Payload2EngramTable {
            layer: table.layer,
            rows: table.rows,
            embedding_width: table.embedding_width,
            scale_block: table.scale_block,
            encoding: table.encoding,
            weight_buffer: table.weight_buffer.clone(),
            scale_buffer: table.scale_buffer.clone(),
            hash_buffer: table.hash_buffer.clone(),
            ready_event: table.ready_event.clone(),
            request_buffer: table.request_buffer.clone(),
            global_scale: table.global_scale,
            method: table.method,
            orders: table.orders.clone(),
            multipliers: table.multipliers.clone(),
            primes: table.primes.clone(),
            offsets: table.offsets.clone(),
            selected_rank,
            selected_first_row,
            selected_rows,
            weights_offset,
            scales_offset,
            weights_bytes,
            scales_bytes,
            row_layout,
            staged_heads,
        });
    }
    Ok(Payload2Engram {
        token_map: engram.token_map.clone(),
        pad_token_id: engram.pad_token_id,
        compressed_vocabulary: engram.compressed_vocabulary,
        tables,
    })
}

/// `package.Engram`: token map 1, pad token 2, compressed vocabulary 3,
/// tables 4.
pub(crate) fn parse_engram(raw: &[u8]) -> Result<EngramWire> {
    let mut token_map = Vec::new();
    let mut pad_token_id: Option<u64> = None;
    let mut compressed_vocabulary: Option<u64> = None;
    let mut table_raws: Vec<&[u8]> = Vec::new();
    Message::visit(raw, &S_ENGRAM, |field| {
        match field.num {
            1 => {
                if let crate::pb::Val::Bytes(bytes) = field.value {
                    if bytes.len() >= 16 {
                        token_map.reserve(bytes.len() / 3);
                    }
                }
                visit_packed_varints(field, |token| {
                    token_map.push(u32::try_from(token).map_err(|_| {
                        Error::Manifest(format!(
                            "Engram token map entry {token} is wider than a token id"
                        ))
                    })?);
                    Ok(())
                })?;
            }
            2 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut pad_token_id, v);
                }
            }
            3 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut compressed_vocabulary, v);
                }
            }
            4 => {
                if let Some(b) = field.as_bytes() {
                    table_raws.push(b);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let mut tables = Vec::with_capacity(table_raws.len());
    for raw_table in table_raws {
        tables.push(parse_engram_table_raw(raw_table)?);
    }
    Ok(EngramWire {
        token_map,
        pad_token_id: checked_u32(pad_token_id.unwrap_or(0), "Engram pad token id")?,
        compressed_vocabulary: checked_u32(
            compressed_vocabulary.unwrap_or(0),
            "Engram compressed vocabulary",
        )?,
        tables,
    })
}

fn parse_engram_shard_raw(raw: &[u8]) -> Result<EngramShardWire> {
    let mut rank: Option<u64> = None;
    let mut first_row: Option<u64> = None;
    let mut rows: Option<u64> = None;
    let mut weights_raw: Option<&[u8]> = None;
    let mut scales_raw: Option<&[u8]> = None;
    Message::visit(raw, &S_ENGRAM_SHARD, |field| {
        match field.num {
            1 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut rank, v);
                }
            }
            2 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut first_row, v);
                }
            }
            3 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut rows, v);
                }
            }
            4 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut weights_raw, b);
                }
            }
            5 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut scales_raw, b);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok(EngramShardWire {
        rank: checked_u32(rank.unwrap_or(0), "Engram shard rank")?,
        first_row: first_row.unwrap_or(0),
        rows: rows.unwrap_or(0),
        weights: weights_raw.map(parse_use_raw).transpose()?,
        scales: scales_raw.map(parse_use_raw).transpose()?,
    })
}

fn parse_engram_table_raw(raw: &[u8]) -> Result<EngramTableWire> {
    let mut layer: Option<u64> = None;
    let mut rows: Option<u64> = None;
    let mut embedding_width: Option<u64> = None;
    let mut scale_block: Option<u64> = None;
    let mut weights_raw: Option<&[u8]> = None;
    let mut scales_raw: Option<&[u8]> = None;
    let mut hash_raw: Option<&[u8]> = None;
    let mut weight_buffer: Option<&[u8]> = None;
    let mut scale_buffer: Option<&[u8]> = None;
    let mut hash_buffer: Option<&[u8]> = None;
    let mut ready_event: Option<&[u8]> = None;
    let mut encoding: Option<u64> = None;
    let mut request_buffer: Option<&[u8]> = None;
    let mut global_scale: Option<f32> = None;
    let mut shard_raws: Vec<&[u8]> = Vec::new();
    let mut prefetch_buffer: Option<&[u8]> = None;
    Message::visit(raw, &S_ENGRAM_TABLE, |field| {
        match field.num {
            1 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut layer, v);
                }
            }
            2 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut rows, v);
                }
            }
            3 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut embedding_width, v);
                }
            }
            4 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut scale_block, v);
                }
            }
            5 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut weights_raw, b);
                }
            }
            6 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut scales_raw, b);
                }
            }
            7 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut hash_raw, b);
                }
            }
            8 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut weight_buffer, b);
                }
            }
            9 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut scale_buffer, b);
                }
            }
            10 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut hash_buffer, b);
                }
            }
            11 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut ready_event, b);
                }
            }
            12 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut encoding, v);
                }
            }
            13 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut request_buffer, b);
                }
            }
            14 => {
                if let Some(v) = field.as_f32() {
                    set_first(&mut global_scale, v);
                }
            }
            15 => {
                if let Some(b) = field.as_bytes() {
                    shard_raws.push(b);
                }
            }
            16 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut prefetch_buffer, b);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let hash_raw =
        hash_raw.ok_or_else(|| Error::Manifest("Engram table has no hash geometry".into()))?;
    let mut method: Option<u64> = None;
    let mut orders = Vec::new();
    let mut multipliers = Vec::new();
    let mut primes = Vec::new();
    let mut offsets = Vec::new();
    Message::visit(hash_raw, &S_ENGRAM_HASH, |field| {
        match field.num {
            1 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut method, v);
                }
            }
            2 => visit_packed_varints(field, |order| {
                orders.push(u32::try_from(order).map_err(|_| {
                    Error::Manifest(format!("Engram hash order {order} is wider than u32"))
                })?);
                Ok(())
            })?,
            3 => push_packed_varints(field, &mut multipliers)?,
            4 => push_packed_varints(field, &mut primes)?,
            5 => push_packed_varints(field, &mut offsets)?,
            _ => {}
        }
        Ok(())
    })?;
    let mut shards = Vec::with_capacity(shard_raws.len());
    for raw_shard in shard_raws {
        shards.push(parse_engram_shard_raw(raw_shard)?);
    }
    Ok(EngramTableWire {
        layer: checked_u32(layer.unwrap_or(0), "Engram table layer")?,
        rows: rows.unwrap_or(0),
        embedding_width: checked_u32(
            embedding_width.unwrap_or(0),
            "Engram table embedding_width",
        )?,
        scale_block: checked_u32(scale_block.unwrap_or(0), "Engram table scale_block")?,
        weights: weights_raw.map(parse_use_raw).transpose()?,
        scales: scales_raw.map(parse_use_raw).transpose()?,
        method: method.unwrap_or(0),
        orders,
        multipliers,
        primes,
        offsets,
        weight_buffer: lossy_string(weight_buffer),
        scale_buffer: lossy_string(scale_buffer),
        hash_buffer: lossy_string(hash_buffer),
        ready_event: lossy_string(ready_event),
        encoding: encoding.unwrap_or(0),
        request_buffer: lossy_string(request_buffer),
        global_scale: global_scale.unwrap_or(0.0),
        shards,
        prefetch_buffer: lossy_string(prefetch_buffer),
    })
}

/// `runtime.Relocation`: offset 1, target `Reference` 2, kind 3.
fn parse_relocation_raw(raw: &[u8]) -> Result<Relocation> {
    let mut offset: Option<u64> = None;
    let mut target_raw: Option<&[u8]> = None;
    let mut kind: Option<u64> = None;
    Message::visit(raw, &S_RELOCATION, |field| {
        match field.num {
            1 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut offset, v);
                }
            }
            2 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut target_raw, b);
                }
            }
            3 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut kind, v);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let target = match target_raw {
        Some(raw) => {
            let mut name: Option<&[u8]> = None;
            let mut ref_offset: Option<u64> = None;
            Message::visit(raw, &S_REFERENCE, |field| {
                match field.num {
                    1 => {
                        if let Some(b) = field.as_bytes() {
                            set_first(&mut name, b);
                        }
                    }
                    2 => {
                        if let Some(v) = field.as_u64() {
                            set_first(&mut ref_offset, v);
                        }
                    }
                    _ => {}
                }
                Ok(())
            })?;
            Some((lossy_string(name), ref_offset.unwrap_or(0)))
        }
        None => None,
    };
    Ok(Relocation {
        offset: offset.unwrap_or(0),
        kind: kind.unwrap_or(0),
        target,
    })
}

/// `DerivationSet` (field 1 version, field 2 entries).
pub(super) fn parse_derivations(raw: &[u8]) -> Result<DerivationSet> {
    let mut version: Option<u64> = None;
    let mut entry_raws: Vec<&[u8]> = Vec::new();
    Message::visit(raw, &S_DERIVATION_SET, |field| {
        match field.num {
            1 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut version, v);
                }
            }
            2 => {
                if let Some(b) = field.as_bytes() {
                    entry_raws.push(b);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let mut derivations = Vec::with_capacity(entry_raws.len());
    for entry_raw in entry_raws {
        let mut target: Option<&[u8]> = None;
        let mut op_raws: Vec<&[u8]> = Vec::new();
        Message::visit(entry_raw, &S_DERIVATION, |field| {
            match field.num {
                1 => {
                    if let Some(b) = field.as_bytes() {
                        set_first(&mut target, b);
                    }
                }
                2 => {
                    if let Some(b) = field.as_bytes() {
                        op_raws.push(b);
                    }
                }
                _ => {}
            }
            Ok(())
        })?;
        let mut operations = Vec::with_capacity(op_raws.len());
        for op_raw in op_raws {
            let mut copy_raw: Option<&[u8]> = None;
            let mut fill_raw: Option<&[u8]> = None;
            Message::visit(op_raw, &S_DERIVATION_OP, |field| {
                match field.num {
                    1 => {
                        if let Some(b) = field.as_bytes() {
                            set_first(&mut copy_raw, b);
                        }
                    }
                    2 => {
                        if let Some(b) = field.as_bytes() {
                            set_first(&mut fill_raw, b);
                        }
                    }
                    _ => {}
                }
                Ok(())
            })?;
            if let Some(raw) = copy_raw {
                let mut source: Option<&[u8]> = None;
                let mut source_offset: Option<u64> = None;
                let mut destination_offset: Option<u64> = None;
                let mut contiguous: Option<u64> = None;
                let mut extents = Vec::new();
                let mut source_strides = Vec::new();
                let mut destination_strides = Vec::new();
                Message::visit(raw, &S_DERIVATION_COPY, |field| {
                    match field.num {
                        1 => {
                            if let Some(b) = field.as_bytes() {
                                set_first(&mut source, b);
                            }
                        }
                        2 => {
                            if let Some(v) = field.as_u64() {
                                set_first(&mut source_offset, v);
                            }
                        }
                        3 => {
                            if let Some(v) = field.as_u64() {
                                set_first(&mut destination_offset, v);
                            }
                        }
                        4 => {
                            if let Some(v) = field.as_u64() {
                                set_first(&mut contiguous, v);
                            }
                        }
                        5 => push_packed_varints(field, &mut extents)?,
                        6 => push_packed_varints(field, &mut source_strides)?,
                        7 => push_packed_varints(field, &mut destination_strides)?,
                        _ => {}
                    }
                    Ok(())
                })?;
                operations.push(DerivationOp::Copy {
                    source: source.unwrap_or(&[]).to_vec(),
                    source_offset: source_offset.unwrap_or(0),
                    destination_offset: destination_offset.unwrap_or(0),
                    contiguous: contiguous.unwrap_or(0),
                    extents,
                    source_strides,
                    destination_strides,
                });
            } else if let Some(raw) = fill_raw {
                let mut destination_offset: Option<u64> = None;
                let mut length: Option<u64> = None;
                let mut pattern: Option<&[u8]> = None;
                Message::visit(raw, &S_DERIVATION_FILL, |field| {
                    match field.num {
                        1 => {
                            if let Some(v) = field.as_u64() {
                                set_first(&mut destination_offset, v);
                            }
                        }
                        2 => {
                            if let Some(v) = field.as_u64() {
                                set_first(&mut length, v);
                            }
                        }
                        3 => {
                            if let Some(b) = field.as_bytes() {
                                set_first(&mut pattern, b);
                            }
                        }
                        _ => {}
                    }
                    Ok(())
                })?;
                operations.push(DerivationOp::Fill {
                    destination_offset: destination_offset.unwrap_or(0),
                    length: length.unwrap_or(0),
                    pattern: pattern.unwrap_or(&[]).to_vec(),
                });
            } else {
                return Err(Error::Manifest(
                    "flare.derivations entry has an operation without a copy or fill body".into(),
                ));
            }
        }
        derivations.push(Derivation {
            target: target.unwrap_or(&[]).to_vec(),
            operations,
        });
    }
    Ok(DerivationSet {
        version: checked_u32(version.unwrap_or(0), "derivation set version")?,
        derivations,
    })
}

/// Parse `RankBody.prepared_weights` (field 16).
///
/// The catalog is the ABI5 carrier for prepared weight provenance. This reader
/// binds every view to one allocation and validates its extent; the packing and
/// source records remain signed provenance and are checked for internal
/// consistency, not re-derived.
fn parse_prepared_weights_raw(raw: &[u8]) -> Result<PreparedWeightCatalog> {
    let (mut view_cap, mut unavail_cap) = (0usize, 0usize);
    if raw.len() >= 1024 {
        for field in crate::pb::iter_fields(raw) {
            let Ok(field) = field else {
                break;
            };
            match field.num {
                2 => view_cap += 1,
                3 => unavail_cap += 1,
                _ => {}
            }
        }
    }
    let mut version: Option<u64> = None;
    let mut views = Vec::with_capacity(view_cap);
    let mut unavailable = Vec::with_capacity(unavail_cap);
    Message::visit(raw, &S_PREPARED_WEIGHT_CATALOG, |field| {
        match field.num {
            1 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut version, v);
                }
            }
            2 => {
                if let Some(b) = field.as_bytes() {
                    views.push(parse_prepared_weight_view_raw(b)?);
                }
            }
            3 => {
                if let Some(b) = field.as_bytes() {
                    unavailable.push(String::from_utf8_lossy(b).into_owned());
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok(PreparedWeightCatalog {
        version: checked_u32(version.unwrap_or(0), "prepared weight catalog version")?,
        views,
        unavailable,
    })
}

/// Maximum size of a reconstructed `RankBody` or compressed prepared-weight
/// catalog, matching `helios::core::schema::MAX_BODY` (128 MiB).
const MAX_COMPRESSED_PREPARED_WEIGHT_BODY: usize = 128 << 20;
const COMPRESSED_PREPARED_WEIGHT_WINDOW_LOG: u32 = 23;

/// Parse and zstd-decompress `RankBody.compressed_prepared_weights` (field 17),
/// enforcing the same single-frame, 8 MiB window, exact decoded length, and no
/// trailing-bytes checks as upstream `helios::core::prepared_weights`.
fn parse_compressed_prepared_weights_raw(raw: &[u8]) -> Result<PreparedWeightCatalog> {
    let mut zstd_bytes: Option<&[u8]> = None;
    let mut decoded_nbytes: Option<u64> = None;
    Message::visit(raw, &S_COMPRESSED_PREPARED_WEIGHT_CATALOG, |field| {
        match field.num {
            1 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut zstd_bytes, b);
                }
            }
            2 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut decoded_nbytes, v);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let frame = zstd_bytes.unwrap_or(&[]);
    let declared = decoded_nbytes.unwrap_or(0);
    if frame.is_empty()
        || frame.len() > MAX_COMPRESSED_PREPARED_WEIGHT_BODY
        || declared == 0
        || declared > MAX_COMPRESSED_PREPARED_WEIGHT_BODY as u64
    {
        return Err(Error::Manifest(
            "invalid compressed prepared weight catalog length".into(),
        ));
    }
    let decode_error = |e: std::io::Error| {
        Error::Manifest(format!("decode compressed prepared weight catalog: {e}"))
    };
    let mut decoder = zstd::stream::read::Decoder::with_buffer(frame)
        .map_err(decode_error)?
        .single_frame();
    decoder
        .window_log_max(COMPRESSED_PREPARED_WEIGHT_WINDOW_LOG)
        .map_err(decode_error)?;
    let mut decoded = Vec::new();
    decoded.try_reserve_exact(declared as usize).map_err(|e| {
        Error::Manifest(format!(
            "cannot reserve {declared} B for compressed prepared weight catalog: {e}"
        ))
    })?;
    (&mut decoder)
        .take(declared)
        .read_to_end(&mut decoded)
        .map_err(decode_error)?;
    if decoded.len() as u64 != declared || decoder.read(&mut [0]).map_err(decode_error)? != 0 {
        return Err(Error::Manifest(
            "prepared weight catalog decoded length differs from its declaration".into(),
        ));
    }
    if !decoder.finish().is_empty() {
        return Err(Error::Manifest(
            "compressed prepared weight catalog has trailing bytes".into(),
        ));
    }
    parse_prepared_weights_raw(&decoded)
}

fn parse_prepared_weight_view_raw(raw: &[u8]) -> Result<PreparedWeightView> {
    let mut name_bytes: Option<&[u8]> = None;
    let mut group_bytes: Option<&[u8]> = None;
    let mut dtype_bytes: Option<&[u8]> = None;
    let mut element_bytes: Option<u64> = None;
    let mut shape = Vec::new();
    let mut stride = Vec::new();
    let mut layout_type_bytes: Option<&[u8]> = None;
    let mut allocation: Option<u64> = None;
    let mut offset: Option<u64> = None;
    let mut nbytes: Option<u64> = None;
    let mut first_source: Option<&[u8]> = None;
    let mut extra_sources: Vec<&[u8]> = Vec::new();
    Message::visit(raw, &S_PREPARED_WEIGHT_VIEW, |field| {
        match field.num {
            1 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut name_bytes, b);
                }
            }
            2 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut group_bytes, b);
                }
            }
            3 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut dtype_bytes, b);
                }
            }
            4 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut element_bytes, v);
                }
            }
            5 => push_packed_varints(field, &mut shape)?,
            6 => push_packed_varints(field, &mut stride)?,
            7 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut layout_type_bytes, b);
                }
            }
            8 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut allocation, v);
                }
            }
            9 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut offset, v);
                }
            }
            10 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut nbytes, v);
                }
            }
            12 => {
                if let Some(b) = field.as_bytes() {
                    if first_source.is_none() {
                        first_source = Some(b);
                    } else {
                        extra_sources.push(b);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let name = lossy_string(name_bytes);
    let source_count = usize::from(first_source.is_some()) + extra_sources.len();
    let mut sources = Vec::with_capacity(source_count);
    for src_raw in first_source.into_iter().chain(extra_sources) {
        let mut tensor_bytes: Option<&[u8]> = None;
        let mut ranges = Vec::new();
        let mut concatenation_axis: Option<u64> = None;
        let mut pieces = Vec::new();
        Message::visit(src_raw, &S_PREPARED_WEIGHT_SOURCE, |field| {
            match field.num {
                1 => {
                    if let Some(b) = field.as_bytes() {
                        set_first(&mut tensor_bytes, b);
                    }
                }
                2 => {
                    if let Some(rb) = field.as_bytes() {
                        let mut begin: Option<u64> = None;
                        let mut end: Option<u64> = None;
                        Message::visit(rb, &S_PREPARED_WEIGHT_RANGE, |rf| {
                            match rf.num {
                                1 => {
                                    if let Some(v) = rf.as_u64() {
                                        set_first(&mut begin, v);
                                    }
                                }
                                2 => {
                                    if let Some(v) = rf.as_u64() {
                                        set_first(&mut end, v);
                                    }
                                }
                                _ => {}
                            }
                            Ok(())
                        })?;
                        if ranges.is_empty() {
                            ranges.reserve_exact(1);
                        }
                        ranges.push((begin.unwrap_or(0), end.unwrap_or(0)));
                    }
                }
                3 => {
                    if let Some(v) = field.as_u64() {
                        set_first(&mut concatenation_axis, v);
                    }
                }
                4 => {
                    if let Some(pb) = field.as_bytes() {
                        let mut source_offset: Option<u64> = None;
                        let mut destination_offset: Option<u64> = None;
                        let mut contiguous_bytes: Option<u64> = None;
                        let mut extents = Vec::new();
                        let mut source_strides = Vec::new();
                        let mut destination_strides = Vec::new();
                        Message::visit(pb, &S_PREPARED_WEIGHT_PIECE, |pf| {
                            match pf.num {
                                1 => {
                                    if let Some(v) = pf.as_u64() {
                                        set_first(&mut source_offset, v);
                                    }
                                }
                                2 => {
                                    if let Some(v) = pf.as_u64() {
                                        set_first(&mut destination_offset, v);
                                    }
                                }
                                3 => {
                                    if let Some(v) = pf.as_u64() {
                                        set_first(&mut contiguous_bytes, v);
                                    }
                                }
                                4 => push_packed_varints(pf, &mut extents)?,
                                5 => push_packed_varints(pf, &mut source_strides)?,
                                6 => push_packed_varints(pf, &mut destination_strides)?,
                                _ => {}
                            }
                            Ok(())
                        })?;
                        pieces.push(PreparedWeightPiece {
                            source_offset: source_offset.unwrap_or(0),
                            destination_offset: destination_offset.unwrap_or(0),
                            contiguous_bytes: contiguous_bytes.unwrap_or(0),
                            extents,
                            source_strides,
                            destination_strides,
                        });
                    }
                }
                _ => {}
            }
            Ok(())
        })?;
        let tensor = lossy_string(tensor_bytes);
        for &(begin, end) in &ranges {
            if end < begin {
                return Err(Error::Manifest(format!(
                    "prepared weight {name:?} source {tensor:?} has range {begin}..{end}"
                )));
            }
        }
        sources.push(PreparedWeightSource {
            tensor,
            ranges,
            concatenation_axis: concatenation_axis.unwrap_or(0),
            pieces,
        });
    }
    Ok(PreparedWeightView {
        name,
        group: lossy_string(group_bytes),
        dtype: lossy_string(dtype_bytes),
        element_bytes: checked_u32(element_bytes.unwrap_or(0), "prepared weight element_bytes")?,
        shape,
        stride,
        layout_type: lossy_string(layout_type_bytes),
        allocation: allocation.unwrap_or(0) as usize,
        offset: offset.unwrap_or(0),
        nbytes: nbytes.unwrap_or(0),
        sources,
    })
}

fn parse_reservation_raw(raw: &[u8]) -> Result<Reservation> {
    let mut base: Option<u64> = None;
    let mut size: Option<u64> = None;
    Message::visit(raw, &S_RESERVATION, |field| {
        match field.num {
            1 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut base, v);
                }
            }
            2 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut size, v);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok(Reservation {
        base: base.unwrap_or(0),
        size: size.unwrap_or(0),
    })
}

fn parse_allocation_raw(raw: &[u8]) -> Result<Allocation> {
    let mut name_bytes: Option<&[u8]> = None;
    let mut nbytes: Option<u64> = None;
    let mut alignment: Option<u64> = None;
    let mut address: Option<u64> = None;
    let mut memory_val: Option<u64> = None;
    let mut sizing_raw: Option<&[u8]> = None;
    let mut relocations = Vec::new();
    Message::visit(raw, &S_ALLOCATION, |field| {
        match field.num {
            1 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut name_bytes, b);
                }
            }
            2 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut nbytes, v);
                }
            }
            3 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut alignment, v);
                }
            }
            4 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut address, v);
                }
            }
            5 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut memory_val, v);
                }
            }
            6 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut sizing_raw, b);
                }
            }
            7 => {
                if let Some(b) = field.as_bytes() {
                    relocations.push(parse_relocation_raw(b)?);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let name = lossy_string(name_bytes);
    let memory = match memory_val.unwrap_or(0) {
        0 => Memory::Device,
        1 => Memory::MappedHost,
        2 => Memory::Peer,
        other => {
            return Err(Error::Manifest(format!(
                "allocation {name} declares unknown memory kind {other}"
            )))
        }
    };
    let sizing = match sizing_raw {
        Some(raw) => {
            let mut capacity: Option<u64> = None;
            let mut unit_bytes: Option<u64> = None;
            let mut maximum: Option<u64> = None;
            Message::visit(raw, &S_SIZING, |field| {
                match field.num {
                    1 => {
                        if let Some(v) = field.as_u64() {
                            set_first(&mut capacity, v);
                        }
                    }
                    2 => {
                        if let Some(v) = field.as_u64() {
                            set_first(&mut unit_bytes, v);
                        }
                    }
                    3 => {
                        if let Some(v) = field.as_u64() {
                            set_first(&mut maximum, v);
                        }
                    }
                    _ => {}
                }
                Ok(())
            })?;
            Some(Sizing {
                capacity: capacity.unwrap_or(0),
                unit_bytes: unit_bytes.unwrap_or(0),
                maximum: maximum.unwrap_or(0),
            })
        }
        None => None,
    };
    Ok(Allocation {
        name,
        nbytes: nbytes.unwrap_or(0),
        alignment: alignment.unwrap_or(0),
        address,
        memory,
        sizing,
        relocations,
    })
}

fn parse_initializer_raw(raw: &[u8]) -> Result<Initializer> {
    let mut allocation: Option<&[u8]> = None;
    let mut destination_offset: Option<u64> = None;
    let mut source_raw: Option<&[u8]> = None;
    Message::visit(raw, &S_INITIALIZER, |field| {
        match field.num {
            1 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut allocation, b);
                }
            }
            2 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut destination_offset, v);
                }
            }
            3 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut source_raw, b);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let source_raw =
        source_raw.ok_or_else(|| Error::Manifest("initializer has no payload use".into()))?;
    Ok(Initializer {
        allocation: lossy_string(allocation),
        destination_offset: destination_offset.unwrap_or(0),
        source: parse_use_raw(source_raw)?,
    })
}

fn parse_resource_raw(raw: &[u8]) -> Result<Resource> {
    let mut resource_id: Option<u64> = None;
    let mut kind: Option<u64> = None;
    let mut stored_raw: Option<&[u8]> = None;
    let mut decoded_nbytes: Option<u64> = None;
    let mut chunk_nbytes: Option<u64> = None;
    let mut chunk_sha256 = Vec::new();
    Message::visit(raw, &S_EXECUTABLE_RESOURCE, |field| {
        match field.num {
            1 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut resource_id, v);
                }
            }
            2 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut kind, v);
                }
            }
            3 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut stored_raw, b);
                }
            }
            4 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut decoded_nbytes, v);
                }
            }
            5 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut chunk_nbytes, v);
                }
            }
            6 => {
                if let Some(b) = field.as_bytes() {
                    let digest = fixed_digest(b, "executable chunk digest")?;
                    if chunk_sha256.is_empty() {
                        chunk_sha256.reserve_exact(1);
                    }
                    chunk_sha256.push(digest);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let stored_raw = stored_raw
        .ok_or_else(|| Error::Manifest("executable resource has no stored slice".into()))?;
    let resource_id = resource_id.unwrap_or(0);
    let kind = kind.unwrap_or(0);
    let stored = parse_slice_raw(stored_raw)?;
    if !matches!(kind, 1 | 2) {
        return Err(Error::Manifest(format!(
            "executable resource {resource_id} declares unknown kind {kind}"
        )));
    }
    Ok(Resource {
        resource_id,
        kind,
        stored,
        decoded_nbytes: decoded_nbytes.unwrap_or(0),
        chunk_nbytes: checked_u32(chunk_nbytes.unwrap_or(0), "resource chunk_nbytes")?,
        chunk_sha256,
    })
}

fn parse_module_raw(raw: &[u8]) -> Result<Module> {
    let mut name_bytes: Option<&[u8]> = None;
    let mut cubin: Option<u64> = None;
    let mut first_global: Option<&[u8]> = None;
    let mut extra_globals: Vec<&[u8]> = Vec::new();
    Message::visit(raw, &S_MODULE, |field| {
        match field.num {
            1 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut name_bytes, b);
                }
            }
            2 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut cubin, v);
                }
            }
            3 => {
                if let Some(b) = field.as_bytes() {
                    if first_global.is_none() {
                        first_global = Some(b);
                    } else {
                        extra_globals.push(b);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let name = lossy_string(name_bytes);
    let global_count = usize::from(first_global.is_some()) + extra_globals.len();
    let mut globals = Vec::with_capacity(global_count);
    for g_raw in first_global.into_iter().chain(extra_globals) {
        let mut symbol_bytes: Option<&[u8]> = None;
        let mut nbytes: Option<u64> = None;
        let mut contents_raw: Option<&[u8]> = None;
        let mut relocations = Vec::new();
        Message::visit(g_raw, &S_MODULE_GLOBAL, |field| {
            match field.num {
                1 => {
                    if let Some(b) = field.as_bytes() {
                        set_first(&mut symbol_bytes, b);
                    }
                }
                2 => {
                    if let Some(v) = field.as_u64() {
                        set_first(&mut nbytes, v);
                    }
                }
                3 => {
                    if let Some(b) = field.as_bytes() {
                        set_first(&mut contents_raw, b);
                    }
                }
                4 => {
                    if let Some(b) = field.as_bytes() {
                        relocations.push(parse_relocation_raw(b)?);
                    }
                }
                _ => {}
            }
            Ok(())
        })?;
        let symbol = lossy_string(symbol_bytes);
        let contents_raw = contents_raw.ok_or_else(|| {
            Error::Manifest(format!(
                "module {name} global {symbol:?} has no contents payload"
            ))
        })?;
        globals.push(ModuleGlobal {
            symbol,
            nbytes: nbytes.unwrap_or(0),
            contents: parse_use_raw(contents_raw)?,
            relocations,
        });
    }
    Ok(Module {
        name,
        cubin: cubin.unwrap_or(0),
        globals,
    })
}

fn parse_function_raw(raw: &[u8]) -> Result<Function> {
    let mut module_bytes: Option<&[u8]> = None;
    let mut symbol_bytes: Option<&[u8]> = None;
    let mut parameter_sizes = Vec::new();
    let mut attributes = Vec::new();
    Message::visit(raw, &S_FUNCTION, |field| {
        match field.num {
            1 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut module_bytes, b);
                }
            }
            2 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut symbol_bytes, b);
                }
            }
            3 => push_packed_varints(field, &mut parameter_sizes)?,
            4 => {
                if let Some(b) = field.as_bytes() {
                    let mut id: Option<u64> = None;
                    let mut val: Option<u64> = None;
                    Message::visit(b, &S_FUNCTION_ATTRIBUTE, |af| {
                        match af.num {
                            1 => {
                                if let Some(v) = af.as_u64() {
                                    set_first(&mut id, v);
                                }
                            }
                            2 => {
                                if let Some(v) = af.as_u64() {
                                    set_first(&mut val, v);
                                }
                            }
                            _ => {}
                        }
                        Ok(())
                    })?;
                    // `FunctionAttribute.value` is `int32`: a sign-extended varint.
                    attributes.push((
                        checked_u32(id.unwrap_or(0), "function attribute id")?,
                        val.unwrap_or(0) as i32,
                    ));
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok(Function {
        module: lossy_string(module_bytes),
        symbol: lossy_string(symbol_bytes),
        parameter_sizes,
        attributes,
    })
}

fn parse_graph_raw(raw: &[u8]) -> Result<Graph> {
    let mut name_bytes: Option<&[u8]> = None;
    let mut flags: Option<u64> = None;
    let mut resource: Option<u64> = None;
    let mut node_count: Option<u64> = None;
    let mut edge_count: Option<u64> = None;
    Message::visit(raw, &S_GRAPH, |field| {
        match field.num {
            1 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut name_bytes, b);
                }
            }
            2 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut flags, v);
                }
            }
            3 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut resource, v);
                }
            }
            4 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut node_count, v);
                }
            }
            5 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut edge_count, v);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let name = lossy_string(name_bytes);
    let flags = flags.unwrap_or(0);
    validate_graph_flags(&name, flags)?;
    Ok(Graph {
        name,
        // `Graph.flags` (field 2) is the per-graph instantiate flag word,
        // not a graph kind; validated above.
        flags,
        resource: resource.unwrap_or(0),
        node_count: node_count.unwrap_or(0),
        edge_count: edge_count.unwrap_or(0),
    })
}

pub(super) struct ParsedRank {
    pub(super) rank: Rank,
    pub(super) descriptors: Vec<([u8; 32], u64)>,
    pub(super) descriptor_error: Option<Error>,
}

#[cfg(test)]
pub(super) fn parse_rank(raw: &[u8]) -> Result<Rank> {
    Ok(parse_rank_with_descriptors(raw)?.rank)
}

fn parse_cuda_limit_raw(raw: &[u8]) -> Result<crate::manifest::CudaLimit> {
    let mut id: Option<u64> = None;
    let mut value: Option<u64> = None;
    Message::visit(raw, &S_CUDA_LIMIT, |field| {
        match field.num {
            1 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut id, v);
                }
            }
            2 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut value, v);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok(crate::manifest::CudaLimit {
        id: id.unwrap_or(0),
        value: value.unwrap_or(0),
    })
}

fn parse_cuda_context_raw(raw: &[u8]) -> Result<crate::manifest::CudaContext> {
    let mut flags: Option<u64> = None;
    let mut cache: Option<u64> = None;
    let mut limits = Vec::new();
    Message::visit(raw, &S_CUDA_CONTEXT, |field| {
        match field.num {
            1 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut flags, v);
                }
            }
            2 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut cache, v);
                }
            }
            3 => {
                if let Some(b) = field.as_bytes() {
                    limits.push(parse_cuda_limit_raw(b)?);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let flags = u32::try_from(flags.unwrap_or(0))
        .map_err(|_| Error::Manifest("CUDA context flags exceed u32".into()))?;
    let cache = u32::try_from(cache.unwrap_or(0))
        .map_err(|_| Error::Manifest("CUDA cache config exceeds u32".into()))?;
    let context = crate::manifest::CudaContext {
        flags,
        cache,
        limits,
    };
    context.validate()?;
    Ok(context)
}

pub(super) fn parse_rank_with_descriptors(raw: &[u8]) -> Result<ParsedRank> {
    let mut cap_resv = 0usize;
    let mut cap_alloc = 0usize;
    let mut cap_init = 0usize;
    let mut cap_desc = 0usize;
    let mut cap_res = 0usize;
    let mut cap_mod = 0usize;
    let mut cap_fn = 0usize;
    let mut cap_graph = 0usize;
    let mut cap_event = 0usize;
    if raw.len() >= 1024 {
        // Exact top-level field pre-count: stops cleanly on any framing error
        // so the real `Message::visit` pass encounters every nested or wire
        // error in exact declaration order while eliminating all Vec growth
        // reallocations across tens of thousands of records.
        for field in crate::pb::iter_fields(raw) {
            let Ok(field) = field else {
                break;
            };
            match field.num {
                4 => cap_resv += 1,
                5 => cap_alloc += 1,
                6 => cap_init += 1,
                7 => cap_desc += 1,
                8 => cap_res += 1,
                9 => cap_mod += 1,
                10 => cap_fn += 1,
                11 => cap_graph += 1,
                12 => cap_event += 1,
                _ => {}
            }
        }
    }
    let mut rank_num: Option<u64> = None;
    let mut deployment_id: Option<&[u8]> = None;
    let mut context_raw: Option<&[u8]> = None;
    let mut reservations = Vec::with_capacity(cap_resv);
    let mut allocations = Vec::with_capacity(cap_alloc);
    let mut initializers = Vec::with_capacity(cap_init);
    let mut descriptors = Vec::with_capacity(cap_desc);
    let mut descriptor_error: Option<Error> = None;
    let mut resources = Vec::with_capacity(cap_res);
    let mut modules = Vec::with_capacity(cap_mod);
    let mut functions = Vec::with_capacity(cap_fn);
    let mut graphs = Vec::with_capacity(cap_graph);
    let mut events = Vec::with_capacity(cap_event);
    let mut execution_raw: Option<&[u8]> = None;
    let mut prepared_weights_raw: Option<&[u8]> = None;
    let mut compressed_prepared_weights_raw: Option<&[u8]> = None;
    Message::visit(raw, &S_RANK_BODY, |field| {
        match field.num {
            1 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut rank_num, v);
                }
            }
            2 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut deployment_id, b);
                }
            }
            3 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut context_raw, b);
                }
            }
            4 => {
                if let Some(b) = field.as_bytes() {
                    reservations.push(parse_reservation_raw(b)?);
                }
            }
            5 => {
                if let Some(b) = field.as_bytes() {
                    allocations.push(parse_allocation_raw(b)?);
                }
            }
            6 => {
                if let Some(b) = field.as_bytes() {
                    initializers.push(parse_initializer_raw(b)?);
                }
            }
            7 => {
                if let Some(b) = field.as_bytes() {
                    if descriptor_error.is_none() {
                        match parse_descriptor_raw(b) {
                            Ok(desc) => descriptors.push(desc),
                            Err(err) => descriptor_error = Some(err),
                        }
                    }
                }
            }
            8 => {
                if let Some(b) = field.as_bytes() {
                    resources.push(parse_resource_raw(b)?);
                }
            }
            9 => {
                if let Some(b) = field.as_bytes() {
                    modules.push(parse_module_raw(b)?);
                }
            }
            10 => {
                if let Some(b) = field.as_bytes() {
                    functions.push(parse_function_raw(b)?);
                }
            }
            11 => {
                if let Some(b) = field.as_bytes() {
                    graphs.push(parse_graph_raw(b)?);
                }
            }
            12 => {
                if let Some(b) = field.as_bytes() {
                    events.push(String::from_utf8_lossy(b).into_owned());
                }
            }
            14 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut execution_raw, b);
                }
            }
            16 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut prepared_weights_raw, b);
                }
            }
            17 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut compressed_prepared_weights_raw, b);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let context = match context_raw {
        Some(raw_ctx) => parse_cuda_context_raw(raw_ctx)?,
        None => CudaContext::default(),
    };
    let execution = match execution_raw {
        Some(e) => Some(parse_execution_raw(e)?),
        None => None,
    };
    let prepared_weights = match (prepared_weights_raw, compressed_prepared_weights_raw) {
        (Some(_), Some(_)) => {
            return Err(Error::Manifest(
                "rank has both inline and compressed prepared weight catalogs".into(),
            ));
        }
        (Some(catalog), None) => Some(parse_prepared_weights_raw(catalog)?),
        (None, Some(compressed)) => Some(parse_compressed_prepared_weights_raw(compressed)?),
        (None, None) => None,
    };
    let rank = Rank {
        rank: checked_u32(rank_num.unwrap_or(0), "rank body rank")?,
        deployment_id: lossy_string(deployment_id),
        context,
        reservations,
        allocations,
        initializers,
        resources,
        modules,
        functions,
        graphs,
        events,
        prepared_weights,
        execution,
        body_sha256: sha256(raw),
    };
    super::validation::validate_rank(&rank)?;
    Ok(ParsedRank {
        rank,
        descriptors,
        descriptor_error,
    })
}

fn parse_execution_raw(raw: &[u8]) -> Result<Execution> {
    let (mut cap_buf, mut cap_graph, mut cap_tune) = (0usize, 0usize, 0usize);
    if raw.len() >= 1024 {
        for field in crate::pb::iter_fields(raw) {
            let Ok(field) = field else {
                break;
            };
            match field.num {
                4 => cap_buf += 1,
                5 => cap_graph += 1,
                6 => cap_tune += 1,
                _ => {}
            }
        }
    }
    let mut abi_version: Option<u64> = None;
    let mut max_active: Option<u64> = None;
    let mut input_frame_bytes: Option<u64> = None;
    let mut buffers = Vec::with_capacity(cap_buf);
    let mut graphs = Vec::with_capacity(cap_graph);
    let mut tuning_graphs = Vec::with_capacity(cap_tune);
    let mut completion_token_capacity: Option<u64> = None;
    Message::visit(raw, &S_EXECUTION, |field| {
        match field.num {
            1 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut abi_version, v);
                }
            }
            2 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut max_active, v);
                }
            }
            3 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut input_frame_bytes, v);
                }
            }
            4 => {
                if let Some(b) = field.as_bytes() {
                    buffers.push(parse_buffer_raw(b)?);
                }
            }
            5 => {
                if let Some(b) = field.as_bytes() {
                    graphs.push(parse_graph_execution_raw(b)?);
                }
            }
            6 => {
                if let Some(b) = field.as_bytes() {
                    let mut name: Option<&[u8]> = None;
                    let mut outputs = Vec::new();
                    let mut status_buffer: Option<&[u8]> = None;
                    Message::visit(b, &S_TUNING_GRAPH, |tf| {
                        match tf.num {
                            1 => {
                                if let Some(v) = tf.as_bytes() {
                                    set_first(&mut name, v);
                                }
                            }
                            2 => {
                                if let Some(v) = tf.as_bytes() {
                                    outputs.push(String::from_utf8_lossy(v).into_owned());
                                }
                            }
                            3 => {
                                if let Some(v) = tf.as_bytes() {
                                    set_first(&mut status_buffer, v);
                                }
                            }
                            _ => {}
                        }
                        Ok(())
                    })?;
                    tuning_graphs.push(TuningGraph {
                        name: lossy_string(name),
                        outputs,
                        status_buffer: lossy_string(status_buffer),
                    });
                }
            }
            7 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut completion_token_capacity, v);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let completion_token_capacity = match completion_token_capacity {
        // ABI 5 has no field 7; an explicit zero is its implicit default.
        None | Some(0) => 8,
        Some(v) => v,
    };
    Ok(Execution {
        abi_version: checked_u32(abi_version.unwrap_or(0), "execution abi_version")?,
        max_active: max_active.unwrap_or(0),
        input_frame_bytes: input_frame_bytes.unwrap_or(0),
        buffers,
        graphs,
        tuning_graphs,
        completion_token_capacity,
    })
}

fn parse_buffer_raw(raw: &[u8]) -> Result<Buffer> {
    let mut name: Option<&[u8]> = None;
    let mut nbytes: Option<u64> = None;
    let mut dtype: Option<&[u8]> = None;
    let mut shape = Vec::new();
    let mut strides = Vec::new();
    let mut ref_raw: Option<&[u8]> = None;
    Message::visit(raw, &S_BUFFER, |field| {
        match field.num {
            1 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut name, b);
                }
            }
            2 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut nbytes, v);
                }
            }
            3 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut dtype, b);
                }
            }
            4 => push_packed_varints(field, &mut shape)?,
            5 => push_packed_varints(field, &mut strides)?,
            6 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut ref_raw, b);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let reference = match ref_raw {
        Some(rb) => {
            let mut allocation: Option<&[u8]> = None;
            let mut offset: Option<u64> = None;
            Message::visit(rb, &S_BUFFER_REFERENCE, |rf| {
                match rf.num {
                    1 => {
                        if let Some(b) = rf.as_bytes() {
                            set_first(&mut allocation, b);
                        }
                    }
                    2 => {
                        if let Some(v) = rf.as_u64() {
                            set_first(&mut offset, v);
                        }
                    }
                    _ => {}
                }
                Ok(())
            })?;
            Some(BufferReference {
                allocation: lossy_string(allocation),
                offset,
            })
        }
        None => None,
    };
    Ok(Buffer {
        name: lossy_string(name),
        nbytes: nbytes.unwrap_or(0),
        dtype: lossy_string(dtype),
        shape,
        strides,
        reference,
    })
}

fn parse_tuned_binding_raw(raw: &[u8]) -> Result<TunedBinding> {
    let mut buffer: Option<&[u8]> = None;
    let mut tuning_graph: Option<&[u8]> = None;
    Message::visit(raw, &S_TUNED_BINDING, |field| {
        match field.num {
            1 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut buffer, b);
                }
            }
            2 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut tuning_graph, b);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok(TunedBinding {
        buffer: lossy_string(buffer),
        tuning_graph: lossy_string(tuning_graph),
    })
}

fn parse_graph_execution_raw(raw: &[u8]) -> Result<GraphExecution> {
    let mut name: Option<&[u8]> = None;
    let mut kind: Option<&[u8]> = None;
    let mut sampling_mode: Option<&[u8]> = None;
    let mut batch_capacity: Option<u64> = None;
    let mut token_capacity: Option<u64> = None;
    let mut input_bindings = Vec::new();
    let mut draft_tokens: Option<u64> = None;
    let mut verify_tokens: Option<u64> = None;
    let mut draft_source: Option<u64> = None;
    let mut speculation_enabled: Option<u64> = None;
    let mut estimated_duration_ns: Option<u64> = None;
    let mut prefill_capacity: Option<u64> = None;
    let mut packed_token_capacity: Option<u64> = None;
    let mut confidence_width: Option<u64> = None;
    let mut tuned_bindings = Vec::new();
    Message::visit(raw, &S_GRAPH_EXECUTION, |field| {
        match field.num {
            1 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut name, b);
                }
            }
            2 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut kind, b);
                }
            }
            3 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut sampling_mode, b);
                }
            }
            4 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut batch_capacity, v);
                }
            }
            5 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut token_capacity, v);
                }
            }
            6 => {
                if let Some(b) = field.as_bytes() {
                    let mut buffer: Option<&[u8]> = None;
                    let mut host_offset: Option<u64> = None;
                    let mut nbytes: Option<u64> = None;
                    Message::visit(b, &S_INPUT_BINDING, |ib| {
                        match ib.num {
                            1 => {
                                if let Some(v) = ib.as_bytes() {
                                    set_first(&mut buffer, v);
                                }
                            }
                            2 => {
                                if let Some(v) = ib.as_u64() {
                                    set_first(&mut host_offset, v);
                                }
                            }
                            3 => {
                                if let Some(v) = ib.as_u64() {
                                    set_first(&mut nbytes, v);
                                }
                            }
                            _ => {}
                        }
                        Ok(())
                    })?;
                    input_bindings.push(InputBindingRow {
                        buffer: lossy_string(buffer),
                        host_offset: host_offset.unwrap_or(0),
                        nbytes: nbytes.unwrap_or(0),
                    });
                }
            }
            7 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut draft_tokens, v);
                }
            }
            8 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut verify_tokens, v);
                }
            }
            9 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut draft_source, v);
                }
            }
            10 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut speculation_enabled, v);
                }
            }
            11 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut estimated_duration_ns, v);
                }
            }
            12 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut prefill_capacity, v);
                }
            }
            13 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut packed_token_capacity, v);
                }
            }
            14 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut confidence_width, v);
                }
            }
            15 => {
                if let Some(b) = field.as_bytes() {
                    tuned_bindings.push(parse_tuned_binding_raw(b)?);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok(GraphExecution {
        name: lossy_string(name),
        kind: lossy_string(kind),
        sampling_mode: lossy_string(sampling_mode),
        batch_capacity: batch_capacity.unwrap_or(0),
        token_capacity: token_capacity.unwrap_or(0),
        draft_tokens,
        verify_tokens,
        speculation_enabled: speculation_enabled.map(|value| value != 0),
        draft_source: draft_source.unwrap_or(0),
        estimated_duration_ns: estimated_duration_ns.unwrap_or(0),
        prefill_capacity: prefill_capacity.unwrap_or(0),
        packed_token_capacity: packed_token_capacity.unwrap_or(0),
        confidence_width: confidence_width.unwrap_or(0),
        input_bindings,
        tuned_bindings,
    })
}

pub(super) struct ServingInfo {
    pub(super) model_id: String,
    pub(super) identity: String,
    pub(super) model_contract: Vec<u8>,
    pub(super) max_sequence_tokens: u64,
    pub(super) prefill_chunk_size: u64,
    pub(super) pages: u64,
    pub(super) state_rows: u64,
    pub(super) snapshots: u64,
    pub(super) page_tokens: u64,
    pub(super) served_names: Vec<String>,
    pub(super) max_active: Option<u64>,
    pub(super) speculative_widths: Vec<u64>,
    pub(super) speculative_fixed_width: Option<u64>,
    pub(super) history_drafts: bool,
    pub(super) speculative_proposal_source: String,
    pub(super) speculative_token_capacity: u64,
}

pub(super) fn parse_serving(raw: &[u8]) -> Result<ServingInfo> {
    let mut model_id: Option<&[u8]> = None;
    let mut identity: Option<&[u8]> = None;
    let mut model_contract: Option<&[u8]> = None;
    let mut max_sequence_tokens: Option<u64> = None;
    let mut prefill_chunk_size: Option<u64> = None;
    let mut pages: Option<u64> = None;
    let mut state_rows: Option<u64> = None;
    let mut snapshots: Option<u64> = None;
    let mut page_tokens: Option<u64> = None;
    let mut speculative_widths = Vec::new();
    let mut speculative_fixed_width: Option<u64> = None;
    let mut history_drafts: Option<u64> = None;
    let mut speculative_proposal_source: Option<&[u8]> = None;
    let mut max_active: Option<u64> = None;
    let mut served_names = Vec::new();
    let mut speculative_token_capacity: Option<u64> = None;
    Message::visit(raw, &S_SERVING_CONTRACT, |field| {
        match field.num {
            1 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut model_id, b);
                }
            }
            2 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut identity, b);
                }
            }
            3 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut model_contract, b);
                }
            }
            4 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut max_sequence_tokens, v);
                }
            }
            5 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut prefill_chunk_size, v);
                }
            }
            6 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut pages, v);
                }
            }
            7 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut state_rows, v);
                }
            }
            8 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut snapshots, v);
                }
            }
            9 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut page_tokens, v);
                }
            }
            11 => push_packed_varints(field, &mut speculative_widths)?,
            12 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut speculative_fixed_width, v);
                }
            }
            13 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut history_drafts, v);
                }
            }
            14 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut speculative_proposal_source, b);
                }
            }
            16 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut max_active, v);
                }
            }
            17 => {
                if let Some(b) = field.as_bytes() {
                    served_names.push(String::from_utf8_lossy(b).into_owned());
                }
            }
            24 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut speculative_token_capacity, v);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let model_contract = model_contract
        .ok_or_else(|| Error::Manifest("serving contract has no model contract".into()))?
        .to_vec();
    Ok(ServingInfo {
        model_id: lossy_string(model_id),
        identity: lossy_string(identity),
        model_contract,
        max_sequence_tokens: max_sequence_tokens.unwrap_or(0),
        prefill_chunk_size: prefill_chunk_size.unwrap_or(0),
        // `pages` (6) and `state_rows` (7) size the runtime's KV and
        // continuation allocations; `Sizing.maximum` only bounds them.
        pages: pages.unwrap_or(0),
        state_rows: state_rows.unwrap_or(0),
        snapshots: snapshots.unwrap_or(0),
        page_tokens: page_tokens.unwrap_or(0),
        served_names,
        max_active,
        speculative_widths,
        speculative_fixed_width,
        history_drafts: history_drafts.unwrap_or(0) != 0,
        speculative_proposal_source: lossy_string(speculative_proposal_source),
        speculative_token_capacity: speculative_token_capacity.unwrap_or(0),
    })
}

fn parse_named_field1(raw: &[u8], schema: &'static crate::wire::Schema) -> Result<String> {
    let mut name: Option<&[u8]> = None;
    Message::visit(raw, schema, |field| {
        if field.num == 1 {
            if let Some(b) = field.as_bytes() {
                set_first(&mut name, b);
            }
        }
        Ok(())
    })?;
    Ok(lossy_string(name))
}

fn parse_nested_view_name(
    raw: &[u8],
    schema: &'static crate::wire::Schema,
    view_field: u32,
) -> Result<Option<String>> {
    let mut view_raw: Option<&[u8]> = None;
    Message::visit(raw, schema, |field| {
        if field.num == view_field {
            if let Some(b) = field.as_bytes() {
                set_first(&mut view_raw, b);
            }
        }
        Ok(())
    })?;
    view_raw
        .map(|b| parse_named_field1(b, &S_SEMANTIC_VIEW))
        .transpose()
}

pub(super) fn parse_semantic_contract(raw: &[u8]) -> Result<SemanticContract> {
    let mut version: Option<u64> = None;
    let mut vocab: Option<u64> = None;
    let mut cache_raw: Option<&[u8]> = None;
    let mut graph_raws: Vec<&[u8]> = Vec::new();
    Message::visit(raw, &S_MODEL_CONTRACT, |field| {
        match field.num {
            1 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut version, v);
                }
            }
            2 => {
                if let Some(v) = field.as_u64() {
                    set_first(&mut vocab, v);
                }
            }
            5 => {
                if let Some(b) = field.as_bytes() {
                    set_first(&mut cache_raw, b);
                }
            }
            6 => {
                if let Some(b) = field.as_bytes() {
                    graph_raws.push(b);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let mut contract = SemanticContract {
        version: checked_u32(version.unwrap_or(0), "model contract version")?,
        vocab: vocab.unwrap_or(0),
        ..Default::default()
    };
    if let Some(raw) = cache_raw {
        let mut page_tokens: Option<u64> = None;
        Message::visit(raw, &S_MODEL_CACHE, |field| {
            match field.num {
                1 => {
                    if let Some(v) = field.as_u64() {
                        set_first(&mut page_tokens, v);
                    }
                }
                2 => {
                    if let Some(b) = field.as_bytes() {
                        if let Some(name) = parse_nested_view_name(b, &S_CACHE_REGION, 2)? {
                            contract.cache_regions.push(name);
                        }
                    }
                }
                3 => {
                    if let Some(b) = field.as_bytes() {
                        contract
                            .page_tables
                            .push(parse_named_field1(b, &S_CACHE_TABLE)?);
                    }
                }
                _ => {}
            }
            Ok(())
        })?;
        contract.page_tokens = page_tokens.unwrap_or(0);
    }
    contract.graphs.reserve(graph_raws.len());
    for g_raw in graph_raws {
        let mut name_bytes: Option<&[u8]> = None;
        let mut inputs = Vec::new();
        let mut state = Vec::new();
        let mut draft_cursor_raw: Option<&[u8]> = None;
        let mut raw_embedding_tables = Vec::new();
        let mut pending_token_raw: Option<&[u8]> = None;
        let mut kind: Option<u64> = None;
        let mut tuned_bindings = Vec::new();
        let mut terminal_prefill_min_tokens: Option<u64> = None;
        Message::visit(g_raw, &S_GRAPH_CONTRACT, |field| {
            match field.num {
                1 => {
                    if let Some(b) = field.as_bytes() {
                        set_first(&mut name_bytes, b);
                    }
                }
                2 => {
                    if let Some(b) = field.as_bytes() {
                        inputs.push(parse_named_field1(b, &S_SEMANTIC_VIEW)?);
                    }
                }
                3 => {
                    if let Some(b) = field.as_bytes() {
                        if let Some(name) = parse_nested_view_name(b, &S_STATE_ACCESS, 1)? {
                            state.push(name);
                        }
                    }
                }
                5 => {
                    if let Some(b) = field.as_bytes() {
                        set_first(&mut draft_cursor_raw, b);
                    }
                }
                6 => push_packed_varints(field, &mut raw_embedding_tables)?,
                7 => {
                    if let Some(b) = field.as_bytes() {
                        set_first(&mut pending_token_raw, b);
                    }
                }
                8 => {
                    if let Some(v) = field.as_u64() {
                        set_first(&mut kind, v);
                    }
                }
                9 => {
                    if let Some(b) = field.as_bytes() {
                        tuned_bindings.push(parse_tuned_binding_raw(b)?);
                    }
                }
                10 => {
                    if let Some(v) = field.as_u64() {
                        set_first(&mut terminal_prefill_min_tokens, v);
                    }
                }
                _ => {}
            }
            Ok(())
        })?;
        let name = lossy_string(name_bytes);
        let pending_token = pending_token_raw
            .map(|b| parse_named_field1(b, &S_SEMANTIC_VIEW))
            .transpose()?;
        let draft_cursor = match draft_cursor_raw {
            Some(b) => parse_nested_view_name(b, &S_DRAFT_CURSOR, 1)?,
            None => None,
        };
        let mut embedding_tables = Vec::with_capacity(raw_embedding_tables.len());
        for v in raw_embedding_tables {
            embedding_tables.push(u32::try_from(v).map_err(|_| {
                Error::Manifest(format!(
                    "graph {name} names embedding table {v}, wider than a u32 index"
                ))
            })?);
        }
        contract.graphs.push(SemanticGraph {
            name,
            kind: kind.unwrap_or(0),
            inputs,
            state,
            pending_token,
            draft_cursor,
            embedding_tables,
            tuned_bindings,
            terminal_prefill_min_tokens: terminal_prefill_min_tokens.unwrap_or(0),
        });
    }
    Ok(contract)
}

#[cfg(test)]
mod engram_span_tests {
    use super::*;

    fn plane(pid: u8, offset: u64, nbytes: u64) -> PayloadUse {
        PayloadUse {
            role: 1,
            slice: PayloadSlice {
                payload_id: vec![pid; 32],
                offset,
                nbytes,
            },
        }
    }

    #[test]
    fn engram_span_set_detects_predecessor_successor_and_multi_payload_bounds() {
        let mut spans = EngramSpanSet::default();
        push_engram_span(&mut spans, &plane(1, 100, 50), "a".into()).unwrap();
        // Touching spans on the same payload and identical spans on another payload are legal.
        push_engram_span(&mut spans, &plane(1, 150, 50), "b".into()).unwrap();
        push_engram_span(&mut spans, &plane(1, 50, 50), "c".into()).unwrap();
        push_engram_span(&mut spans, &plane(2, 100, 50), "d".into()).unwrap();
        assert_eq!(spans.len(), 4);

        // Predecessor overlap: starts inside "a" [100, 150).
        let err = push_engram_span(&mut spans, &plane(1, 140, 10), "prev".into())
            .unwrap_err()
            .to_string();
        assert!(err.contains("prev overlaps a inside one payload"), "{err}");

        // Successor overlap: starts before "c" [50, 100) and reaches into it.
        let err = push_engram_span(&mut spans, &plane(1, 40, 20), "succ".into())
            .unwrap_err()
            .to_string();
        assert!(err.contains("succ overlaps c inside one payload"), "{err}");

        // Overflow is rejected before modifying the set.
        let err = push_engram_span(&mut spans, &plane(1, u64::MAX - 4, 16), "ovf".into())
            .unwrap_err()
            .to_string();
        assert!(err.contains("overflows u64"), "{err}");
    }

    fn pb_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn pb_bytes(out: &mut Vec<u8>, field_num: u32, bytes: &[u8]) {
        pb_varint(out, u64::from((field_num << 3) | 2));
        pb_varint(out, bytes.len() as u64);
        out.extend_from_slice(bytes);
    }

    fn pb_u64(out: &mut Vec<u8>, field_num: u32, v: u64) {
        pb_varint(out, u64::from(field_num << 3));
        pb_varint(out, v);
    }

    #[test]
    fn package_fields_wider_than_u32_are_refused_not_truncated() {
        let wide = (1u64 << 32) + 1;

        let mut rank = Vec::new();
        pb_u64(&mut rank, 1, wide);
        pb_bytes(&mut rank, 2, b"dep-0");
        let err = parse_rank_with_descriptors(&rank)
            .err()
            .expect("rank 2^32+1 must not alias rank 1")
            .to_string();
        assert!(
            err.contains("rank body rank") && err.contains("wider than u32"),
            "{err}"
        );

        let mut locations = Vec::new();
        pb_u64(
            &mut locations,
            1,
            (1u64 << 32) + u64::from(crate::payload2::FORMAT_VERSION),
        );
        let err = parse_locations(&locations)
            .expect_err("location version 2^32+2 must not alias format version 2")
            .to_string();
        assert!(err.contains("unsupported location set version"), "{err}");

        let mut engram = Vec::new();
        pb_u64(&mut engram, 2, wide);
        let err = parse_engram(&engram)
            .expect_err("Engram pad token 2^32+1 must not alias token 1")
            .to_string();
        assert!(
            err.contains("Engram pad token id") && err.contains("wider than u32"),
            "{err}"
        );

        let mut vocabulary = Vec::new();
        pb_u64(&mut vocabulary, 3, wide);
        let err = parse_engram(&vocabulary)
            .expect_err("Engram vocabulary 2^32+1 must not alias token 1")
            .to_string();
        assert!(
            err.contains("Engram compressed vocabulary") && err.contains("wider than u32"),
            "{err}"
        );

        let mut view = Vec::new();
        pb_u64(&mut view, 4, (1u64 << 32) + 4);
        let err = parse_prepared_weight_view_raw(&view)
            .expect_err("element_bytes 2^32+4 must not alias width 4")
            .to_string();
        assert!(
            err.contains("prepared weight element_bytes") && err.contains("wider than u32"),
            "{err}"
        );
    }

    #[test]
    fn compressed_prepared_weights_roundtrip_and_guards() {
        let mut view = Vec::new();
        pb_bytes(&mut view, 1, b"weights.layers[0].experts.shadow_local_expert_id");
        pb_bytes(&mut view, 2, b"layers.0");
        pb_bytes(&mut view, 3, b"int32");
        pb_u64(&mut view, 4, 4);
        pb_u64(&mut view, 8, 0);
        pb_u64(&mut view, 9, 64);
        pb_u64(&mut view, 10, 1536);

        let mut catalog = Vec::new();
        pb_u64(&mut catalog, 1, 1);
        pb_bytes(&mut catalog, 2, &view);

        let zstd_frame = zstd::bulk::compress(&catalog, 3).expect("compress catalog");
        let mut wrapper = Vec::new();
        pb_bytes(&mut wrapper, 1, &zstd_frame);
        pb_u64(&mut wrapper, 2, catalog.len() as u64);

        let decoded = parse_compressed_prepared_weights_raw(&wrapper).expect("decode compressed");
        assert_eq!(decoded.version, 1);
        assert_eq!(decoded.views.len(), 1);
        assert_eq!(
            decoded.views[0].name,
            "weights.layers[0].experts.shadow_local_expert_id"
        );
        assert_eq!(decoded.views[0].offset, 64);
        assert_eq!(decoded.views[0].nbytes, 1536);

        // Wrong declared length must fail closed.
        let mut bad_len = Vec::new();
        pb_bytes(&mut bad_len, 1, &zstd_frame);
        pb_u64(&mut bad_len, 2, catalog.len() as u64 + 1);
        assert!(parse_compressed_prepared_weights_raw(&bad_len).is_err());

        // Trailing bytes after zstd frame must fail closed.
        let mut trailing_frame = zstd_frame.clone();
        trailing_frame.push(0xAA);
        let mut bad_trailing = Vec::new();
        pb_bytes(&mut bad_trailing, 1, &trailing_frame);
        pb_u64(&mut bad_trailing, 2, catalog.len() as u64);
        assert!(parse_compressed_prepared_weights_raw(&bad_trailing).is_err());

        // Dual inline + compressed in the same RankBody must fail closed.
        let mut rank_body = Vec::new();
        pb_bytes(&mut rank_body, 16, &catalog);
        pb_bytes(&mut rank_body, 17, &wrapper);
        let err = parse_rank_with_descriptors(&rank_body)
            .err()
            .expect("both inline and compressed must fail")
            .to_string();
        assert!(
            err.contains("both inline and compressed prepared weight catalogs"),
            "{err}"
        );
    }
}
