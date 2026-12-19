//! Zero-copy chunked prompt text, control-token range tables, and cached
//! message lists for multi-turn DSML continuations.
//!
//! Continuing a 250 KiB–2.1 MiB rendered DSV41 prompt appends only the newly
//! rendered ~1–17 KiB suffix chunk onto immutable `Arc`-shared prefix chunks
//! (capped at [`MAX_CHUNKS`] before flattening once), eliminating per-turn
//! multi-megabyte `String`/`Vec` copies and OS `mmap` minor page faults.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use super::{bytes_eq_rev, common_prefix_len, hash_tail64, CachedMessage};

/// Maximum chunks chained before flattening once into a single contiguous
/// backing buffer (mirrors `raw_body_cache::MAX_PREFIX_CHUNKS`).
const MAX_CHUNKS: usize = 32;

#[derive(Debug, Clone)]
pub(crate) struct TextPiece {
    base: usize,
    data: Arc<String>,
    len: usize,
}

impl TextPiece {
    #[inline]
    fn as_str(&self) -> &str {
        &self.data[..self.len]
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        self.as_str().as_bytes()
    }

    #[inline]
    fn end(&self) -> usize {
        self.base + self.len
    }
}

/// Immutable chunked UTF-8 prompt buffer shared zero-copy across continuing
/// DSML turns in the render and token caches.
#[derive(Debug, Clone)]
pub(crate) enum ChunkedText {
    Single {
        data: Arc<String>,
        len: usize,
    },
    Multi {
        pieces: Arc<[TextPiece]>,
        len: usize,
    },
}

impl ChunkedText {
    #[inline]
    pub(crate) fn from_string(text: String) -> Self {
        let len = text.len();
        Self::Single {
            data: Arc::new(text),
            len,
        }
    }

    #[inline]
    pub(crate) fn from_arc_string(data: Arc<String>) -> Self {
        let len = data.len();
        Self::Single { data, len }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Single { len, .. } | Self::Multi { len, .. } => *len,
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the full single `Arc<String>` when this buffer is backed by one
    /// un-truncated allocation (always true for `plain_added` entries).
    #[inline]
    pub(crate) fn as_single_arc(&self) -> Option<&Arc<String>> {
        match self {
            Self::Single { data, len } if *len == data.len() => Some(data),
            _ => None,
        }
    }

    /// Borrow the active `&str` directly when backed by a single chunk.
    #[inline]
    pub(crate) fn as_single_str(&self) -> Option<&str> {
        match self {
            Self::Single { data, len } => Some(&data[..*len]),
            Self::Multi { .. } => None,
        }
    }

    /// Whether `self` and `other` share their leading backing `Arc<String>`.
    #[cfg(test)]
    pub(crate) fn shares_backing(&self, other: &Self) -> bool {
        let a = match self {
            Self::Single { data, .. } => data,
            Self::Multi { pieces, .. } => match pieces.first() {
                Some(p) => &p.data,
                None => return false,
            },
        };
        let b = match other {
            Self::Single { data, .. } => data,
            Self::Multi { pieces, .. } => match pieces.first() {
                Some(p) => &p.data,
                None => return false,
            },
        };
        Arc::ptr_eq(a, b)
    }

    /// Zero-copy prefix view over `0..prefix_len` (`prefix_len` must be a valid
    /// UTF-8 char boundary `<= self.len()`).
    pub(crate) fn prefix_slice(&self, prefix_len: usize) -> Self {
        debug_assert!(prefix_len <= self.len());
        match self {
            Self::Single { data, .. } => Self::Single {
                data: Arc::clone(data),
                len: prefix_len,
            },
            Self::Multi { pieces, .. } => {
                if prefix_len == 0 {
                    return Self::Single {
                        data: Arc::clone(&pieces[0].data),
                        len: 0,
                    };
                }
                let mut kept = Vec::with_capacity(pieces.len());
                for p in pieces.iter() {
                    if p.base >= prefix_len {
                        break;
                    }
                    let take = (prefix_len - p.base).min(p.len);
                    if take > 0 {
                        kept.push(TextPiece {
                            base: p.base,
                            data: Arc::clone(&p.data),
                            len: take,
                        });
                    }
                }
                if kept.len() == 1 {
                    let only = kept.pop().expect("len == 1");
                    Self::Single {
                        data: only.data,
                        len: only.len,
                    }
                } else {
                    Self::Multi {
                        pieces: Arc::from(kept),
                        len: prefix_len,
                    }
                }
            }
        }
    }

    /// Append `suffix` without copying existing prefix bytes unless the chunk
    /// chain has reached [`MAX_CHUNKS`].
    pub(crate) fn extended(&self, suffix: String) -> Self {
        if suffix.is_empty() {
            return self.clone();
        }
        let base_len = self.len();
        if base_len == 0 {
            return Self::from_string(suffix);
        }
        let new_len = base_len.saturating_add(suffix.len());
        match self {
            Self::Single { data, len } => Self::Multi {
                pieces: Arc::from([
                    TextPiece {
                        base: 0,
                        data: Arc::clone(data),
                        len: *len,
                    },
                    TextPiece {
                        base: *len,
                        len: suffix.len(),
                        data: Arc::new(suffix),
                    },
                ]),
                len: new_len,
            },
            Self::Multi { pieces, len } => {
                if pieces.len() >= MAX_CHUNKS {
                    let mut flat = String::with_capacity(new_len);
                    for p in pieces.iter() {
                        flat.push_str(p.as_str());
                    }
                    flat.push_str(&suffix);
                    return Self::from_string(flat);
                }
                let mut next = Vec::with_capacity(pieces.len() + 1);
                next.extend(pieces.iter().cloned());
                next.push(TextPiece {
                    base: *len,
                    len: suffix.len(),
                    data: Arc::new(suffix),
                });
                Self::Multi {
                    pieces: Arc::from(next),
                    len: new_len,
                }
            }
        }
    }

    /// Locate the piece containing byte offset `at` (`at < self.len()`).
    #[inline]
    fn piece_index_for(pieces: &[TextPiece], at: usize) -> usize {
        if let Some(last) = pieces.last() {
            if at >= last.base {
                return pieces.len() - 1;
            }
        }
        let pos = pieces.partition_point(|p| p.end() <= at);
        pos.min(pieces.len() - 1)
    }

    #[inline]
    pub(crate) fn is_char_boundary(&self, at: usize) -> bool {
        let len = self.len();
        if at > len {
            return false;
        }
        if at == 0 || at == len {
            return true;
        }
        match self {
            Self::Single { data, .. } => data.is_char_boundary(at),
            Self::Multi { pieces, .. } => {
                let idx = Self::piece_index_for(pieces, at);
                let p = &pieces[idx];
                p.as_str().is_char_boundary(at - p.base)
            }
        }
    }

    #[inline]
    pub(crate) fn byte_at(&self, at: usize) -> Option<u8> {
        if at >= self.len() {
            return None;
        }
        match self {
            Self::Single { data, .. } => Some(data.as_bytes()[at]),
            Self::Multi { pieces, .. } => {
                let idx = Self::piece_index_for(pieces, at);
                let p = &pieces[idx];
                Some(p.as_bytes()[at - p.base])
            }
        }
    }

    #[inline]
    pub(crate) fn slice_eq(&self, range: Range<usize>, needle: &str) -> bool {
        let n = needle.len();
        if range.end > self.len() || range.end < range.start || range.end - range.start != n {
            return false;
        }
        if n == 0 {
            return true;
        }
        match self {
            Self::Single { data, .. } => data.as_bytes()[range] == *needle.as_bytes(),
            Self::Multi { pieces, .. } => {
                let mut idx = Self::piece_index_for(pieces, range.start);
                let mut pos = range.start;
                let mut rem = needle.as_bytes();
                while !rem.is_empty() {
                    let p = &pieces[idx];
                    let off = pos - p.base;
                    let avail = (p.len - off).min(rem.len());
                    if p.as_bytes()[off..off + avail] != rem[..avail] {
                        return false;
                    }
                    pos += avail;
                    rem = &rem[avail..];
                    idx += 1;
                }
                true
            }
        }
    }

    #[inline]
    pub(crate) fn ends_with_at(&self, end: usize, needle: &str) -> bool {
        let Some(start) = end.checked_sub(needle.len()) else {
            return false;
        };
        self.slice_eq(start..end, needle)
    }

    /// 64-byte tail fingerprint ending at byte offset `end`, matching
    /// `hash_tail64(&flat[..end])` bit-for-bit without heap allocation.
    #[inline]
    pub(crate) fn tail_hash64(&self, end: usize) -> u64 {
        let end = end.min(self.len());
        match self {
            Self::Single { data, .. } => hash_tail64(&data.as_bytes()[..end]),
            Self::Multi { pieces, .. } => {
                if end == 0 {
                    return hash_tail64(&[]);
                }
                let start = end.saturating_sub(64);
                let last_idx = Self::piece_index_for(pieces, end - 1);
                let last = &pieces[last_idx];
                if start >= last.base {
                    return hash_tail64(&last.as_bytes()[start - last.base..end - last.base]);
                }
                let mut buf = [0u8; 64];
                let total = end - start;
                let mut written = 0usize;
                let mut idx = Self::piece_index_for(pieces, start);
                let mut pos = start;
                while written < total {
                    let p = &pieces[idx];
                    let off = pos - p.base;
                    let take = (p.len - off).min(total - written);
                    buf[written..written + take].copy_from_slice(&p.as_bytes()[off..off + take]);
                    written += take;
                    pos += take;
                    idx += 1;
                }
                xxhash_rust::xxh3::xxh3_64(&buf[..total])
            }
        }
    }

    /// Locate `(arc_ptr, piece_base, slice)` starting at byte `pos` (`pos < self.len()`).
    #[inline]
    fn span_at(&self, pos: usize) -> (*const String, usize, &[u8]) {
        match self {
            Self::Single { data, len } => (Arc::as_ptr(data), 0, &data.as_bytes()[pos..*len]),
            Self::Multi { pieces, .. } => {
                let idx = Self::piece_index_for(pieces, pos);
                let p = &pieces[idx];
                (Arc::as_ptr(&p.data), p.base, &p.as_bytes()[pos - p.base..])
            }
        }
    }

    /// Longest common byte prefix starting at `start` (returns the number of
    /// matching bytes after `start`). Skips identical `Arc`-shared chunks in O(1).
    pub(crate) fn common_prefix_len_from(&self, start: usize, other: &Self) -> usize {
        let limit = self.len().min(other.len());
        if start >= limit {
            return 0;
        }
        if let (Some(a), Some(b)) = (self.as_single_str(), other.as_single_str()) {
            return common_prefix_len(&a.as_bytes()[start..], &b.as_bytes()[start..]);
        }
        let mut pos = start;
        while pos < limit {
            let (pa, ba, sa) = self.span_at(pos);
            let (pb, bb, sb) = other.span_at(pos);
            let step = sa.len().min(sb.len()).min(limit - pos);
            if pa == pb && ba == bb {
                pos += step;
                continue;
            }
            let matched = common_prefix_len(&sa[..step], &sb[..step]);
            pos += matched;
            if matched < step {
                break;
            }
        }
        pos - start
    }

    /// Compare `self[start..end]` against `other[start..end]` backwards so
    /// diverging sessions reject immediately on their tail, while skipping
    /// `Arc`-identical prefix chunks in O(1).
    pub(crate) fn bytes_eq_rev_range(&self, other: &Self, start: usize, end: usize) -> bool {
        if end > self.len() || end > other.len() || start > end {
            return false;
        }
        if start == end {
            return true;
        }
        if let (Some(a), Some(b)) = (self.as_single_str(), other.as_single_str()) {
            return bytes_eq_rev(&a.as_bytes()[start..end], &b.as_bytes()[start..end]);
        }
        let mut cursor = end;
        while cursor > start {
            let (pa, ba, sa) = self.span_ending_at(cursor);
            let (pb, bb, sb) = other.span_ending_at(cursor);
            let step = sa.len().min(sb.len()).min(cursor - start);
            if (pa != pb || ba != bb)
                && !bytes_eq_rev(&sa[sa.len() - step..], &sb[sb.len() - step..])
            {
                return false;
            }
            cursor -= step;
        }
        true
    }

    #[inline]
    fn span_ending_at(&self, end: usize) -> (*const String, usize, &[u8]) {
        match self {
            Self::Single { data, .. } => (Arc::as_ptr(data), 0, &data.as_bytes()[..end]),
            Self::Multi { pieces, .. } => {
                let idx = Self::piece_index_for(pieces, end - 1);
                let p = &pieces[idx];
                (Arc::as_ptr(&p.data), p.base, &p.as_bytes()[..end - p.base])
            }
        }
    }

    /// Borrow `range` directly when contained inside one piece; otherwise copy
    /// only `range.len()` bytes.
    pub(crate) fn slice_to_cow(&self, range: Range<usize>) -> Cow<'_, str> {
        debug_assert!(range.start <= range.end && range.end <= self.len());
        if range.start == range.end {
            return Cow::Borrowed("");
        }
        match self {
            Self::Single { data, .. } => Cow::Borrowed(&data[range]),
            Self::Multi { pieces, .. } => {
                let start_idx = Self::piece_index_for(pieces, range.start);
                let first = &pieces[start_idx];
                if range.end <= first.end() {
                    return Cow::Borrowed(
                        &first.as_str()[range.start - first.base..range.end - first.base],
                    );
                }
                let mut out = String::with_capacity(range.end - range.start);
                let mut idx = start_idx;
                let mut pos = range.start;
                while pos < range.end {
                    let p = &pieces[idx];
                    let off = pos - p.base;
                    let take = (p.len - off).min(range.end - pos);
                    out.push_str(&p.as_str()[off..off + take]);
                    pos += take;
                    idx += 1;
                }
                Cow::Owned(out)
            }
        }
    }

    /// Borrow the suffix `start..self.len()` zero-copy whenever `start` lies
    /// inside the final chunk; otherwise materialize only `start..self.len()`.
    #[inline]
    pub(crate) fn tail_contiguous_from(&self, start: usize) -> Cow<'_, str> {
        self.slice_to_cow(start..self.len())
    }

    pub(crate) fn to_cow_flat(&self) -> Cow<'_, str> {
        self.slice_to_cow(0..self.len())
    }

    pub(crate) fn to_string_flat(&self) -> String {
        match self {
            Self::Single { data, len } => data[..*len].to_owned(),
            Self::Multi { pieces, len } => {
                let mut out = String::with_capacity(*len);
                for p in pieces.iter() {
                    out.push_str(p.as_str());
                }
                out
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn eq_str(&self, other: &str) -> bool {
        if self.len() != other.len() {
            return false;
        }
        match self {
            Self::Single { data, len } => &data[..*len] == other,
            Self::Multi { pieces, .. } => {
                let mut off = 0usize;
                for p in pieces.iter() {
                    let s = p.as_str();
                    if &other[off..off + s.len()] != s {
                        return false;
                    }
                    off += s.len();
                }
                true
            }
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RangePiece {
    start_idx: usize,
    data: Arc<Vec<Range<usize>>>,
    len: usize,
}

impl RangePiece {
    #[inline]
    fn as_slice(&self) -> &[Range<usize>] {
        &self.data[..self.len]
    }

    #[inline]
    fn end_idx(&self) -> usize {
        self.start_idx + self.len
    }
}

/// Immutable chunked control-token range table shared zero-copy across
/// continuing DSML turns.
#[derive(Debug, Clone)]
pub(crate) enum ChunkedRanges {
    Single {
        data: Arc<Vec<Range<usize>>>,
        len: usize,
    },
    Multi {
        pieces: Arc<[RangePiece]>,
        len: usize,
    },
}

impl ChunkedRanges {
    #[inline]
    pub(crate) fn from_vec(ranges: Vec<Range<usize>>) -> Self {
        let len = ranges.len();
        Self::Single {
            data: Arc::new(ranges),
            len,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Single { len, .. } | Self::Multi { len, .. } => *len,
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub(crate) fn as_single_slice(&self) -> Option<&[Range<usize>]> {
        match self {
            Self::Single { data, len } => Some(&data[..*len]),
            Self::Multi { .. } => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn shares_backing(&self, other: &Self) -> bool {
        let a = match self {
            Self::Single { data, .. } => data,
            Self::Multi { pieces, .. } => match pieces.first() {
                Some(p) => &p.data,
                None => return false,
            },
        };
        let b = match other {
            Self::Single { data, .. } => data,
            Self::Multi { pieces, .. } => match pieces.first() {
                Some(p) => &p.data,
                None => return false,
            },
        };
        Arc::ptr_eq(a, b)
    }

    pub(crate) fn prefix_slice(&self, ranges_len: usize) -> Self {
        debug_assert!(ranges_len <= self.len());
        match self {
            Self::Single { data, .. } => Self::Single {
                data: Arc::clone(data),
                len: ranges_len,
            },
            Self::Multi { pieces, .. } => {
                if ranges_len == 0 {
                    return Self::Single {
                        data: Arc::clone(&pieces[0].data),
                        len: 0,
                    };
                }
                let mut kept = Vec::with_capacity(pieces.len());
                for p in pieces.iter() {
                    if p.start_idx >= ranges_len {
                        break;
                    }
                    let take = (ranges_len - p.start_idx).min(p.len);
                    if take > 0 {
                        kept.push(RangePiece {
                            start_idx: p.start_idx,
                            data: Arc::clone(&p.data),
                            len: take,
                        });
                    }
                }
                if kept.len() == 1 {
                    let only = kept.pop().expect("len == 1");
                    Self::Single {
                        data: only.data,
                        len: only.len,
                    }
                } else {
                    Self::Multi {
                        pieces: Arc::from(kept),
                        len: ranges_len,
                    }
                }
            }
        }
    }

    pub(crate) fn extended(&self, suffix: Vec<Range<usize>>) -> Self {
        if suffix.is_empty() {
            return self.clone();
        }
        let base_len = self.len();
        if base_len == 0 {
            return Self::from_vec(suffix);
        }
        let new_len = base_len.saturating_add(suffix.len());
        match self {
            Self::Single { data, len } => Self::Multi {
                pieces: Arc::from([
                    RangePiece {
                        start_idx: 0,
                        data: Arc::clone(data),
                        len: *len,
                    },
                    RangePiece {
                        start_idx: *len,
                        len: suffix.len(),
                        data: Arc::new(suffix),
                    },
                ]),
                len: new_len,
            },
            Self::Multi { pieces, len } => {
                if pieces.len() >= MAX_CHUNKS {
                    let mut flat = Vec::with_capacity(new_len);
                    for p in pieces.iter() {
                        flat.extend_from_slice(p.as_slice());
                    }
                    flat.extend(suffix);
                    return Self::from_vec(flat);
                }
                let mut next = Vec::with_capacity(pieces.len() + 1);
                next.extend(pieces.iter().cloned());
                next.push(RangePiece {
                    start_idx: *len,
                    len: suffix.len(),
                    data: Arc::new(suffix),
                });
                Self::Multi {
                    pieces: Arc::from(next),
                    len: new_len,
                }
            }
        }
    }

    #[inline]
    fn piece_index_for(pieces: &[RangePiece], idx: usize) -> usize {
        if let Some(last) = pieces.last() {
            if idx >= last.start_idx {
                return pieces.len() - 1;
            }
        }
        let pos = pieces.partition_point(|p| p.end_idx() <= idx);
        pos.min(pieces.len() - 1)
    }

    #[inline]
    pub(crate) fn get(&self, idx: usize) -> Option<&Range<usize>> {
        if idx >= self.len() {
            return None;
        }
        match self {
            Self::Single { data, .. } => data.get(idx),
            Self::Multi { pieces, .. } => {
                let pi = Self::piece_index_for(pieces, idx);
                let p = &pieces[pi];
                p.as_slice().get(idx - p.start_idx)
            }
        }
    }

    #[inline]
    pub(crate) fn partition_point_end_le(&self, byte: usize) -> usize {
        match self {
            Self::Single { data, len } => data[..*len].partition_point(|r| r.end <= byte),
            Self::Multi { pieces, .. } => {
                let pi =
                    pieces.partition_point(|p| p.as_slice().last().is_some_and(|r| r.end <= byte));
                match pieces.get(pi) {
                    Some(p) => p.start_idx + p.as_slice().partition_point(|r| r.end <= byte),
                    None => self.len(),
                }
            }
        }
    }

    #[inline]
    pub(crate) fn rfind_end_le(&self, byte: usize) -> Option<&Range<usize>> {
        match self {
            Self::Single { data, len } => data[..*len].iter().rev().find(|r| r.end <= byte),
            Self::Multi { pieces, .. } => {
                for p in pieces.iter().rev() {
                    if let Some(found) = p.as_slice().iter().rev().find(|r| r.end <= byte) {
                        return Some(found);
                    }
                }
                None
            }
        }
    }

    /// Visit ranges from `start_idx` onward until `f` returns `false`.
    #[inline]
    pub(crate) fn for_each_from(&self, start_idx: usize, mut f: impl FnMut(&Range<usize>) -> bool) {
        if start_idx >= self.len() {
            return;
        }
        match self {
            Self::Single { data, len } => {
                for r in &data[start_idx..*len] {
                    if !f(r) {
                        return;
                    }
                }
            }
            Self::Multi { pieces, .. } => {
                let first = Self::piece_index_for(pieces, start_idx);
                for (offset, p) in pieces[first..].iter().enumerate() {
                    let s = if offset == 0 {
                        &p.as_slice()[start_idx - p.start_idx..]
                    } else {
                        p.as_slice()
                    };
                    for r in s {
                        if !f(r) {
                            return;
                        }
                    }
                }
            }
        }
    }

    /// Visit ranges in reverse order until `f` returns `false`.
    #[inline]
    pub(crate) fn for_each_rev(&self, mut f: impl FnMut(&Range<usize>) -> bool) {
        match self {
            Self::Single { data, len } => {
                for r in data[..*len].iter().rev() {
                    if !f(r) {
                        return;
                    }
                }
            }
            Self::Multi { pieces, .. } => {
                for p in pieces.iter().rev() {
                    for r in p.as_slice().iter().rev() {
                        if !f(r) {
                            return;
                        }
                    }
                }
            }
        }
    }

    /// Borrow `start_idx..self.len()` zero-copy whenever `start_idx` lies in
    /// the final chunk; otherwise copy only the tail slice.
    pub(crate) fn suffix_contiguous_from(&self, start_idx: usize) -> Cow<'_, [Range<usize>]> {
        let total = self.len();
        if start_idx >= total {
            return Cow::Borrowed(&[]);
        }
        match self {
            Self::Single { data, len } => Cow::Borrowed(&data[start_idx..*len]),
            Self::Multi { pieces, .. } => {
                let last = pieces.last().expect("non-empty Multi");
                if start_idx >= last.start_idx {
                    return Cow::Borrowed(&last.as_slice()[start_idx - last.start_idx..]);
                }
                let mut out = Vec::with_capacity(total - start_idx);
                let first = Self::piece_index_for(pieces, start_idx);
                for (offset, p) in pieces[first..].iter().enumerate() {
                    let s = if offset == 0 {
                        &p.as_slice()[start_idx - p.start_idx..]
                    } else {
                        p.as_slice()
                    };
                    out.extend_from_slice(s);
                }
                Cow::Owned(out)
            }
        }
    }

    pub(crate) fn to_cow_flat(&self) -> Cow<'_, [Range<usize>]> {
        self.suffix_contiguous_from(0)
    }

    #[cfg(test)]
    pub(crate) fn prefix_to_cow(&self, prefix_len: usize) -> Cow<'_, [Range<usize>]> {
        let len = prefix_len.min(self.len());
        match self {
            Self::Single { data, .. } => Cow::Borrowed(&data[..len]),
            Self::Multi { pieces, .. } => {
                if len == 0 {
                    return Cow::Borrowed(&[]);
                }
                if len <= pieces[0].len {
                    return Cow::Borrowed(&pieces[0].as_slice()[..len]);
                }
                let mut out = Vec::with_capacity(len);
                let mut rem = len;
                for p in pieces.iter() {
                    let take = p.len.min(rem);
                    out.extend_from_slice(&p.as_slice()[..take]);
                    rem -= take;
                    if rem == 0 {
                        break;
                    }
                }
                Cow::Owned(out)
            }
        }
    }

    #[inline]
    fn span_at(&self, idx: usize) -> (*const Vec<Range<usize>>, usize, &[Range<usize>]) {
        match self {
            Self::Single { data, len } => (Arc::as_ptr(data), 0, &data[idx..*len]),
            Self::Multi { pieces, .. } => {
                let pi = Self::piece_index_for(pieces, idx);
                let p = &pieces[pi];
                (
                    Arc::as_ptr(&p.data),
                    p.start_idx,
                    &p.as_slice()[idx - p.start_idx..],
                )
            }
        }
    }

    /// Equivalent to `ranges_agree_limit(&self[start_idx..], &other[start_idx..])`,
    /// skipping identical `Arc`-shared prefix chunks in O(1).
    pub(crate) fn agree_limit_from(&self, start_idx: usize, other: &Self) -> Option<usize> {
        let len_a = self.len();
        let len_b = other.len();
        let mut i = start_idx;
        let common = len_a.min(len_b);
        while i < common {
            let (pa, ba, sa) = self.span_at(i);
            let (pb, bb, sb) = other.span_at(i);
            let step = sa.len().min(sb.len());
            if pa == pb && ba == bb {
                i += step;
                continue;
            }
            let mut k = 0;
            while k < step && sa[k] == sb[k] {
                k += 1;
            }
            i += k;
            if k < step {
                break;
            }
        }
        match (self.get(i), other.get(i)) {
            (None, None) => None,
            (Some(o), None) => Some(o.end),
            (None, Some(n)) => Some(n.end),
            (Some(o), Some(n)) => Some(o.end.min(n.end)),
        }
    }

    /// Equivalent to `ranges_well_formed(text, ranges)` over chunked buffers.
    pub(crate) fn well_formed(&self, text: &ChunkedText) -> bool {
        let mut start = 0usize;
        let mut ok = true;
        let text_len = text.len();
        self.for_each_from(0, |range| {
            if range.start < start
                || range.end < range.start
                || range.end > text_len
                || !text.is_char_boundary(range.start)
                || !text.is_char_boundary(range.end)
            {
                ok = false;
                return false;
            }
            start = range.end;
            true
        });
        ok
    }

    #[cfg(test)]
    pub(crate) fn eq_slice(&self, other: &[Range<usize>]) -> bool {
        if self.len() != other.len() {
            return false;
        }
        match self {
            Self::Single { data, len } => &data[..*len] == other,
            Self::Multi { pieces, .. } => {
                let mut off = 0usize;
                for p in pieces.iter() {
                    let s = p.as_slice();
                    if &other[off..off + s.len()] != s {
                        return false;
                    }
                    off += s.len();
                }
                true
            }
        }
    }
}

/// Chunked `CachedMessage` list shared across continuing DSML render-ring
/// turns so appending 1–3 suffix messages never clones 50–1,100 `Arc`s.
#[derive(Clone)]
pub(crate) enum ChunkedMessages {
    Single(Arc<[Arc<CachedMessage>]>),
    Multi {
        pieces: Arc<[Arc<[Arc<CachedMessage>]>]>,
        len: usize,
    },
}

impl ChunkedMessages {
    pub(crate) fn from_vec(messages: Vec<Arc<CachedMessage>>) -> Self {
        Self::Single(Arc::from(messages))
    }

    pub(crate) fn extended(&self, suffix: Vec<Arc<CachedMessage>>) -> Self {
        if suffix.is_empty() {
            return self.clone();
        }
        let base_len = self.len();
        if base_len == 0 {
            return Self::from_vec(suffix);
        }
        let new_len = base_len.saturating_add(suffix.len());
        match self {
            Self::Single(only) => Self::Multi {
                pieces: Arc::from([Arc::clone(only), Arc::from(suffix)]),
                len: new_len,
            },
            Self::Multi { pieces, .. } => {
                if pieces.len() >= MAX_CHUNKS {
                    let mut flat = Vec::with_capacity(new_len);
                    for p in pieces.iter() {
                        flat.extend(p.iter().cloned());
                    }
                    flat.extend(suffix);
                    return Self::from_vec(flat);
                }
                let mut next = Vec::with_capacity(pieces.len() + 1);
                next.extend(pieces.iter().cloned());
                next.push(Arc::from(suffix));
                Self::Multi {
                    pieces: Arc::from(next),
                    len: new_len,
                }
            }
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Single(s) => s.len(),
            Self::Multi { len, .. } => *len,
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub(crate) fn first(&self) -> Option<&Arc<CachedMessage>> {
        match self {
            Self::Single(s) => s.first(),
            Self::Multi { pieces, .. } => pieces.first().and_then(|p| p.first()),
        }
    }

    #[inline]
    pub(crate) fn last(&self) -> Option<&Arc<CachedMessage>> {
        match self {
            Self::Single(s) => s.last(),
            Self::Multi { pieces, .. } => pieces.last().and_then(|p| p.last()),
        }
    }

    /// Return a new [`ChunkedMessages`] covering the first `count` messages,
    /// cloning only the leading `Arc<CachedMessage>` handles (zero string copies).
    pub(crate) fn prefix_slice(&self, count: usize) -> Self {
        let take = count.min(self.len());
        if take == self.len() {
            return self.clone();
        }
        let mut out = Vec::with_capacity(take);
        match self {
            Self::Single(s) => {
                out.extend(s[..take].iter().cloned());
            }
            Self::Multi { pieces, .. } => {
                let mut rem = take;
                for p in pieces.iter() {
                    let n = p.len().min(rem);
                    out.extend(p[..n].iter().cloned());
                    rem -= n;
                    if rem == 0 {
                        break;
                    }
                }
            }
        }
        Self::from_vec(out)
    }

    /// Visit every message in forward order.
    #[inline]
    pub(crate) fn for_each(&self, mut f: impl FnMut(&Arc<CachedMessage>)) {
        match self {
            Self::Single(s) => {
                for m in s.iter() {
                    f(m);
                }
            }
            Self::Multi { pieces, .. } => {
                for p in pieces.iter() {
                    for m in p.iter() {
                        f(m);
                    }
                }
            }
        }
    }

    /// Check `pred(&self[i], &other[i])` for all `i` in `(0..limit).rev()`.
    /// Caller guarantees `limit <= self.len()` and `limit == other.len()`.
    pub(crate) fn all_prefix_match_rev<T>(
        &self,
        other: &[T],
        mut pred: impl FnMut(&CachedMessage, &T) -> bool,
    ) -> bool {
        let mut rem = other.len();
        debug_assert!(rem <= self.len());
        match self {
            Self::Single(s) => s[..rem].iter().zip(other).rev().all(|(c, o)| pred(c, o)),
            Self::Multi { pieces, len } => {
                let mut skip_tail = len - rem;
                for p in pieces.iter().rev() {
                    if rem == 0 {
                        break;
                    }
                    if skip_tail >= p.len() {
                        skip_tail -= p.len();
                        continue;
                    }
                    let slice = &p[..p.len() - skip_tail];
                    skip_tail = 0;
                    let take = slice.len().min(rem);
                    let other_start = rem - take;
                    if !slice[slice.len() - take..]
                        .iter()
                        .zip(&other[other_start..rem])
                        .rev()
                        .all(|(c, o)| pred(c, o))
                    {
                        return false;
                    }
                    rem = other_start;
                }
                true
            }
        }
    }

    /// Compare two equal-length `ChunkedMessages` in reverse order, skipping
    /// identical `Arc<[Arc<CachedMessage>]>` chunks in O(1).
    pub(crate) fn eq_rev(
        &self,
        other: &Self,
        mut same: impl FnMut(&CachedMessage, &CachedMessage) -> bool,
    ) -> bool {
        if self.len() != other.len() {
            return false;
        }
        let mut cursor = self.len();
        while cursor > 0 {
            let (pa, sa) = self.chunk_ending_at(cursor);
            let (pb, sb) = other.chunk_ending_at(cursor);
            let step = sa.len().min(sb.len());
            if !std::ptr::eq(pa, pb) {
                let a = &sa[sa.len() - step..];
                let b = &sb[sb.len() - step..];
                if !a
                    .iter()
                    .zip(b)
                    .rev()
                    .all(|(x, y)| Arc::ptr_eq(x, y) || same(x, y))
                {
                    return false;
                }
            }
            cursor -= step;
        }
        true
    }

    #[inline]
    fn chunk_ending_at(&self, end: usize) -> (*const [Arc<CachedMessage>], &[Arc<CachedMessage>]) {
        match self {
            Self::Single(s) => (Arc::as_ptr(s), &s[..end]),
            Self::Multi { pieces, .. } => {
                let mut base = 0usize;
                for p in pieces.iter() {
                    let next = base + p.len();
                    if end <= next {
                        return (Arc::as_ptr(p), &p[..end - base]);
                    }
                    base = next;
                }
                unreachable!("end within ChunkedMessages len")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::Message;

    #[test]
    fn chunked_text_ranges_messages_match_flat_across_max_chunks_flatten() {
        let mut flat_text = String::from("sys—prefix");
        let mut chunk_text = ChunkedText::from_string(flat_text.clone());
        let mut flat_ranges: Vec<Range<usize>> = std::iter::once(0..3).collect();
        let mut chunk_ranges = ChunkedRanges::from_vec(flat_ranges.clone());
        let mut flat_msgs = vec![Arc::new(CachedMessage::from_message(Message::system(
            "sys",
        )))];
        let mut chunk_msgs = ChunkedMessages::from_vec(flat_msgs.clone());

        // Append 40 turns to exercise Multi growth, MAX_CHUNKS=32 flatten, and
        // subsequent Multi growth again, including multibyte UTF-8 seams.
        for turn in 0..40usize {
            let piece = format!("<｜T{turn}｜>café_{turn}—body");
            let base = flat_text.len();
            let marker_end = base + format!("<｜T{turn}｜>").len();
            flat_text.push_str(&piece);
            chunk_text = chunk_text.extended(piece);

            let r = base..marker_end;
            flat_ranges.push(r.clone());
            chunk_ranges = chunk_ranges.extended(vec![r]);

            let msg = Arc::new(CachedMessage::from_message(Message::user(format!(
                "msg-{turn}"
            ))));
            flat_msgs.push(Arc::clone(&msg));
            chunk_msgs = chunk_msgs.extended(vec![msg]);

            assert_eq!(chunk_text.len(), flat_text.len());
            assert!(chunk_text.eq_str(&flat_text));
            assert_eq!(chunk_text.to_string_flat(), flat_text);
            assert_eq!(chunk_text.to_cow_flat().as_ref(), flat_text.as_str());
            assert_eq!(chunk_ranges.len(), flat_ranges.len());
            assert!(chunk_ranges.eq_slice(&flat_ranges));
            assert!(chunk_ranges.well_formed(&chunk_text));
            assert_eq!(chunk_msgs.len(), flat_msgs.len());
            assert_eq!(
                chunk_msgs.last().unwrap().message.content,
                flat_msgs.last().unwrap().message.content
            );
        }

        // Verify byte/boundary/hash/slice queries across chunk seams and UTF-8.
        for pos in 0..=flat_text.len() {
            assert_eq!(
                chunk_text.is_char_boundary(pos),
                flat_text.is_char_boundary(pos)
            );
            assert_eq!(
                chunk_text.byte_at(pos),
                flat_text.as_bytes().get(pos).copied()
            );
            if pos % 17 == 0 || pos == flat_text.len() {
                assert_eq!(
                    chunk_text.tail_hash64(pos),
                    hash_tail64(&flat_text.as_bytes()[..pos])
                );
            }
            if flat_text.is_char_boundary(pos) && pos % 29 == 0 {
                assert_eq!(
                    chunk_text.tail_contiguous_from(pos).as_ref(),
                    &flat_text[pos..]
                );
                let pfx = chunk_text.prefix_slice(pos);
                assert!(pfx.eq_str(&flat_text[..pos]));
            }
        }

        // Diverging sibling shares leading Arcs and skips identical chunks in O(1).
        let cut = flat_ranges[20].start;
        let sibling_text = chunk_text.prefix_slice(cut).extended("DIVERGED".into());
        assert_eq!(chunk_text.common_prefix_len_from(0, &sibling_text), cut);
        assert!(chunk_text.bytes_eq_rev_range(&sibling_text, 0, cut));
        assert!(!chunk_text.bytes_eq_rev_range(&sibling_text, 0, cut + 1));

        let sibling_ranges = chunk_ranges
            .prefix_slice(20)
            .extended(std::iter::once(cut..(cut + 4)).collect());
        assert_eq!(
            chunk_ranges.agree_limit_from(0, &sibling_ranges),
            Some((cut + 4).min(flat_ranges[20].end))
        );

        // Message reverse prefix matching and chunked equality across all splits.
        let plain_msgs: Vec<Message> = flat_msgs.iter().map(|m| m.message.clone()).collect();
        for keep in [1, 2, 15, 31, 32, 33, plain_msgs.len()] {
            assert!(
                chunk_msgs.all_prefix_match_rev(&plain_msgs[..keep], |c, m| {
                    c.message.content == m.content
                })
            );
        }
        assert!(chunk_msgs.eq_rev(&chunk_msgs, |a, b| a.message.content == b.message.content));
        let mut altered = plain_msgs.clone();
        altered[10].content.push('!');
        assert!(!chunk_msgs.all_prefix_match_rev(&altered, |c, m| c.message.content == m.content));
    }
}
