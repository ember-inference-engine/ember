//! Fast parallel RFC 8259 scanner for HuggingFace `tokenizer.json` files.
//!
//! Large tokenizers store 99%+ of their bytes inside two flat containers under
//! `"model"`: `"vocab": { "token": id, ... }` and `"merges": [ "a b", ... ]`
//! (or `["a", "b"]`). Splitting those two containers at exact entry-level commas
//! lets worker threads UTF-8-validate, unescape, hash, and parse both tables in
//! parallel while `serde_json` parses the tiny remaining shell (`added_tokens`,
//! `normalizer`, `pre_tokenizer`, `model.byte_fallback`).
//!
//! Any syntax anomaly, non-standard layout, or validation error returns `None`
//! so `Tokenizer::from_json` falls back to `serde_json::from_slice` on the
//! untouched input bytes, preserving exact `serde_json` diagnostics.

use super::simd;
use super::worker_pool::{run_parallel, SyncMutPtr};
use super::{avalanche_hash, extract_split_sources, AddedJson, ArenaStrMap, Split, SUPERSEDED_LEN};
use crate::{Error, Result};
use serde::Deserialize;
use std::ops::Range;
use std::ptr;

/// Minimum input size to run the parallel fast scanner; smaller files parse in
/// microseconds via `serde_json` directly (tests still exercise the fast path
/// explicitly via [`try_parse_fast_json`]).
pub(super) const FAST_JSON_MIN_BYTES: usize = 16 * 1024;

/// Deserialized `tokenizer.json` shell with empty placeholders for `model.vocab`
/// and `model.merges`.
#[derive(Deserialize)]
pub(super) struct JsonShell {
    #[serde(default)]
    pub(super) added_tokens: Vec<AddedJson>,
    pub(super) model: ModelShell,
    #[serde(default)]
    pub(super) pre_tokenizer: Option<serde_json::Value>,
    #[serde(default)]
    pub(super) normalizer: Option<serde_json::Value>,
}

#[derive(Deserialize)]
pub(super) struct ModelShell {
    #[serde(default)]
    pub(super) byte_fallback: bool,
}

/// High-bit tag in `left_off_tagged` / vocab `local_off_tagged` indicating that
/// the byte offset addresses `escaped_arena` rather than the raw input slice.
const ENTRY_ESCAPED_BIT: u32 = 1u32 << 31;

/// High-bit tag in `right_off_tagged` indicating an invalid merge entry whose
/// raw text lives at `MergeChunk::invalids[left_off_tagged as usize]`.
const ENTRY_INVALID_BIT: u32 = 1u32 << 31;

/// Compact 16-byte `Copy` merge rule parsed from a chunk of `model.merges`
/// (zero per-entry `Drop` glue; rare invalid strings live out-of-line in
/// [`MergeChunk::invalids`]).
#[derive(Clone, Copy)]
pub(super) struct FastMergeEntry {
    left_off_tagged: u32,
    left_len: u32,
    right_off_tagged: u32,
    right_len: u32,
}

const _: () = assert!(std::mem::size_of::<FastMergeEntry>() == 16);

impl FastMergeEntry {
    #[inline(always)]
    const fn raw_pair(left_off: u32, left_len: u32, right_off: u32, right_len: u32) -> Self {
        Self {
            left_off_tagged: left_off,
            left_len,
            right_off_tagged: right_off,
            right_len,
        }
    }

    #[inline(always)]
    const fn escaped_pair(left_off: u32, left_len: u32, right_off: u32, right_len: u32) -> Self {
        Self {
            left_off_tagged: left_off | ENTRY_ESCAPED_BIT,
            left_len,
            right_off_tagged: right_off,
            right_len,
        }
    }

    #[inline(always)]
    const fn invalid(invalid_idx: u32) -> Self {
        Self {
            left_off_tagged: invalid_idx,
            left_len: 0,
            right_off_tagged: ENTRY_INVALID_BIT,
            right_len: 0,
        }
    }
}

pub(super) struct MergeChunk<'a> {
    pub(super) raw_src: &'a str,
    pub(super) escaped_arena: String,
    pub(super) invalids: Vec<String>,
    pub(super) entries: Vec<FastMergeEntry>,
}

impl<'a> MergeChunk<'a> {
    #[inline]
    pub(super) fn pair_strs<'b>(
        &'b self,
        entry: &'b FastMergeEntry,
    ) -> std::result::Result<(&'b str, &'b str), &'b str>
    where
        'a: 'b,
    {
        if (entry.right_off_tagged & ENTRY_INVALID_BIT) != 0 {
            return Err(self.invalids[entry.left_off_tagged as usize].as_str());
        }
        let lo = (entry.left_off_tagged & !ENTRY_ESCAPED_BIT) as usize;
        let ll = entry.left_len as usize;
        let ro = entry.right_off_tagged as usize;
        let rl = entry.right_len as usize;
        if (entry.left_off_tagged & ENTRY_ESCAPED_BIT) == 0 {
            Ok((&self.raw_src[lo..lo + ll], &self.raw_src[ro..ro + rl]))
        } else {
            Ok((
                &self.escaped_arena[lo..lo + ll],
                &self.escaped_arena[ro..ro + rl],
            ))
        }
    }
}

pub(super) struct VocabChunk<'a> {
    pub(super) raw_src: &'a str,
    pub(super) escaped_arena: String,
    pub(super) total_key_bytes: usize,
    /// `(local_off_tagged, len, vocab_id, hash)` in file order. Bit 31 of
    /// `local_off_tagged` selects `escaped_arena` (`1`) vs `raw_src` (`0`).
    pub(super) entries: Vec<(u32, u32, u32, u64)>,
}

pub(super) struct FastJsonParsed<'a> {
    pub(super) shell: JsonShell,
    pub(super) vocab: ArenaStrMap,
    pub(super) merge_chunks: Vec<MergeChunk<'a>>,
    pub(super) splits: Option<Result<Vec<Split>>>,
}

struct ExtractedLayout {
    shell_bytes: Vec<u8>,
    vocab_range: Range<usize>,
    vocab_cuts: Vec<usize>,
    merges_range: Option<Range<usize>>,
    merges_cuts: Vec<usize>,
}

#[inline(always)]
fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

#[inline(always)]
fn skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && is_json_ws(bytes[*pos]) {
        *pos += 1;
    }
}

/// Advance `pos` to the next occurrence of `needle`, dispatching to 4x32-byte
/// AVX2 for spans `>= 64` bytes and falling back to 8-byte SWAR for short spans.
#[inline(always)]
fn find_byte(bytes: &[u8], mut pos: usize, needle: u8) -> usize {
    if bytes.len().saturating_sub(pos) >= 64 {
        if let Some(found) = simd::try_find_byte_avx2(&bytes[pos..], needle) {
            return match found {
                Some(rel) => pos + rel,
                None => bytes.len(),
            };
        }
    }
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    let mask = u64::from_ne_bytes([needle; 8]);
    while pos + 8 <= bytes.len() {
        let word = u64::from_ne_bytes(bytes[pos..pos + 8].try_into().expect("8 bytes"));
        let x = word ^ mask;
        let hits = x.wrapping_sub(LO) & !x & HI;
        if hits != 0 {
            #[cfg(target_endian = "little")]
            {
                return pos + ((hits.trailing_zeros() as usize) >> 3);
            }
            #[cfg(not(target_endian = "little"))]
            {
                break;
            }
        }
        pos += 8;
    }
    while pos < bytes.len() {
        if bytes[pos] == needle {
            return pos;
        }
        pos += 1;
    }
    pos
}

/// Advance `pos` to the next `"` or `\` byte: probes the first 8 bytes inline
/// via SWAR (covering short JSON keys with zero call overhead) and upgrades to
/// 4x32-byte AVX2 for long strings.
#[inline(always)]
fn find_quote_or_backslash(bytes: &[u8], mut pos: usize) -> usize {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const QUOTES: u64 = u64::from_ne_bytes([b'"'; 8]);
    const SLASHES: u64 = u64::from_ne_bytes([b'\\'; 8]);
    #[cfg(target_endian = "little")]
    if pos + 8 <= bytes.len() {
        let word = u64::from_ne_bytes(bytes[pos..pos + 8].try_into().expect("8 bytes"));
        let q = word ^ QUOTES;
        let s = word ^ SLASHES;
        let hits = (q.wrapping_sub(LO) & !q & HI) | (s.wrapping_sub(LO) & !s & HI);
        if hits != 0 {
            return pos + ((hits.trailing_zeros() as usize) >> 3);
        }
        pos += 8;
        if bytes.len().saturating_sub(pos) >= 64 {
            if let Some(found) = simd::try_find_byte2_avx2(&bytes[pos..], b'"', b'\\') {
                return match found {
                    Some(rel) => pos + rel,
                    None => bytes.len(),
                };
            }
        }
    }
    while pos + 8 <= bytes.len() {
        let word = u64::from_ne_bytes(bytes[pos..pos + 8].try_into().expect("8 bytes"));
        let q = word ^ QUOTES;
        let s = word ^ SLASHES;
        let hits = (q.wrapping_sub(LO) & !q & HI) | (s.wrapping_sub(LO) & !s & HI);
        if hits != 0 {
            #[cfg(target_endian = "little")]
            {
                return pos + ((hits.trailing_zeros() as usize) >> 3);
            }
            #[cfg(not(target_endian = "little"))]
            {
                break;
            }
        }
        pos += 8;
    }
    while pos < bytes.len() {
        let b = bytes[pos];
        if b == b'"' || b == b'\\' {
            return pos;
        }
        pos += 1;
    }
    pos
}

/// Advance `pos` to the next `"`, `\`, or control byte `< 0x20`. Probes the
/// first 16 bytes inline via SWAR (covering ~99% of vocab/merge strings with
/// zero call overhead) and upgrades to 32-byte AVX2 for long strings.
///
/// The `< 0x20` SWAR probe has zero false negatives: for the lowest byte `< 0x20`
/// in `word`, no earlier byte borrows into it, so `b.wrapping_sub(0x20) & !b & 0x80`
/// is always non-zero.
#[inline(always)]
fn find_string_special(bytes: &[u8], mut pos: usize) -> usize {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const CTRL: u64 = u64::from_ne_bytes([0x20; 8]);
    const QUOTES: u64 = u64::from_ne_bytes([b'"'; 8]);
    const SLASHES: u64 = u64::from_ne_bytes([b'\\'; 8]);
    #[cfg(target_endian = "little")]
    {
        for _ in 0..2 {
            if pos + 8 > bytes.len() {
                break;
            }
            let word = u64::from_ne_bytes(bytes[pos..pos + 8].try_into().expect("8 bytes"));
            let q = word ^ QUOTES;
            let s = word ^ SLASHES;
            let hits = (q.wrapping_sub(LO) & !q & HI)
                | (s.wrapping_sub(LO) & !s & HI)
                | (word.wrapping_sub(CTRL) & !word & HI);
            if hits != 0 {
                return pos + ((hits.trailing_zeros() as usize) >> 3);
            }
            pos += 8;
        }
        if bytes.len().saturating_sub(pos) >= 64 {
            if let Some(found) = simd::try_find_json_string_special_avx2(&bytes[pos..]) {
                return match found {
                    Some(rel) => pos + rel,
                    None => bytes.len(),
                };
            }
        }
    }
    while pos + 8 <= bytes.len() {
        let word = u64::from_ne_bytes(bytes[pos..pos + 8].try_into().expect("8 bytes"));
        let q = word ^ QUOTES;
        let s = word ^ SLASHES;
        let has_q = q.wrapping_sub(LO) & !q & HI;
        let has_s = s.wrapping_sub(LO) & !s & HI;
        let has_ctrl = word.wrapping_sub(CTRL) & !word & HI;
        let hits = has_q | has_s | has_ctrl;
        if hits != 0 {
            #[cfg(target_endian = "little")]
            {
                return pos + ((hits.trailing_zeros() as usize) >> 3);
            }
            #[cfg(not(target_endian = "little"))]
            {
                break;
            }
        }
        pos += 8;
    }
    while pos < bytes.len() {
        let b = bytes[pos];
        if b == b'"' || b == b'\\' || b < 0x20 {
            return pos;
        }
        pos += 1;
    }
    pos
}

/// Skip a JSON string starting at `bytes[*pos] == b'"'`, returning the raw
/// inner content range and whether any backslash escape occurred.
fn skip_json_string(bytes: &[u8], pos: &mut usize) -> Option<(Range<usize>, bool)> {
    if bytes.get(*pos) != Some(&b'"') {
        return None;
    }
    *pos += 1;
    let start = *pos;
    let mut escaped = false;
    loop {
        let hit = find_quote_or_backslash(bytes, *pos);
        if hit >= bytes.len() {
            return None;
        }
        if bytes[hit] == b'"' {
            *pos = hit + 1;
            return Some((start..hit, escaped));
        }
        escaped = true;
        if hit + 1 >= bytes.len() {
            return None;
        }
        *pos = hit + 2;
    }
}

/// Skip one arbitrary JSON value (used only for the tiny non-vocab/non-merges
/// metadata fields, which `serde_json` validates in `shell_bytes`).
fn skip_json_value(bytes: &[u8], pos: &mut usize) -> Option<()> {
    const MAX_DEPTH: usize = 256;
    skip_ws(bytes, pos);
    let b = *bytes.get(*pos)?;
    match b {
        b'"' => {
            skip_json_string(bytes, pos)?;
            Some(())
        }
        b'{' | b'[' => {
            let mut depth = 1usize;
            *pos += 1;
            while *pos < bytes.len() {
                match bytes[*pos] {
                    b'"' => {
                        skip_json_string(bytes, pos)?;
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        if depth > MAX_DEPTH {
                            return None;
                        }
                        *pos += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        *pos += 1;
                        if depth == 0 {
                            return Some(());
                        }
                    }
                    _ => *pos += 1,
                }
            }
            None
        }
        _ => {
            while *pos < bytes.len() {
                let c = bytes[*pos];
                if is_json_ws(c) || matches!(c, b',' | b'}' | b']') {
                    return Some(());
                }
                *pos += 1;
            }
            Some(())
        }
    }
}

/// Scan from `open` (`{` or `[`) to its matching `close` (`}` or `]`), sampling
/// depth-0 entry-separating commas so the interior can be split evenly across
/// `threads` workers in a single pass.
fn scan_container_with_cuts(
    bytes: &[u8],
    pos: &mut usize,
    open: u8,
    close: u8,
    threads: usize,
) -> Option<(Range<usize>, Vec<usize>)> {
    if bytes.get(*pos) != Some(&open) {
        return None;
    }
    *pos += 1;
    let inner_start = *pos;
    let mut depth = 0usize;
    let mut sampled_commas = Vec::new();
    let sample_stride = if threads > 1 { 16 * 1024 } else { usize::MAX };
    let mut next_sample = inner_start.saturating_add(sample_stride);

    while *pos < bytes.len() {
        match bytes[*pos] {
            b'"' => {
                skip_json_string(bytes, pos)?;
            }
            b'{' | b'[' => {
                depth += 1;
                *pos += 1;
            }
            b'}' | b']' => {
                if depth == 0 {
                    if bytes[*pos] != close {
                        return None;
                    }
                    let inner_end = *pos;
                    *pos += 1;
                    let cuts = select_even_cuts(&sampled_commas, inner_start, inner_end, threads);
                    return Some((inner_start..inner_end, cuts));
                }
                depth -= 1;
                *pos += 1;
            }
            b',' => {
                if depth == 0 && *pos >= next_sample {
                    sampled_commas.push(*pos);
                    next_sample = (*pos).saturating_add(sample_stride);
                }
                *pos += 1;
            }
            _ => *pos += 1,
        }
    }
    None
}

fn select_even_cuts(sampled: &[usize], start: usize, end: usize, threads: usize) -> Vec<usize> {
    if threads <= 1 || sampled.is_empty() || end <= start {
        return Vec::new();
    }
    let len = end - start;
    let mut cuts = Vec::with_capacity(threads - 1);
    for k in 1..threads {
        let target = start + (len * k) / threads;
        let idx = sampled.partition_point(|&c| c < target);
        let pick = if idx < sampled.len() {
            sampled[idx]
        } else {
            continue;
        };
        if cuts.last().is_none_or(|&prev| pick > prev) {
            cuts.push(pick);
        }
    }
    cuts
}

/// Locate `model.vocab` and optional `model.merges` in a single structural scan
/// and build a tiny `shell_bytes` copy with `{}` / `[]` placeholders.
fn extract_layout(bytes: &[u8], threads: usize) -> Option<ExtractedLayout> {
    // Keep offsets inside 31 bits so raw/escaped spans fit cleanly in `u32`.
    if bytes.len() >= (1usize << 31) {
        return None;
    }
    let mut pos = 0usize;
    skip_ws(bytes, &mut pos);
    if bytes.get(pos) != Some(&b'{') {
        return None;
    }
    pos += 1;

    let mut shell = Vec::with_capacity(4096);
    let mut copied = 0usize;
    let mut seen_model = false;
    let mut vocab_range: Option<Range<usize>> = None;
    let mut vocab_cuts = Vec::new();
    let mut merges_range: Option<Range<usize>> = None;
    let mut merges_cuts = Vec::new();

    loop {
        skip_ws(bytes, &mut pos);
        match *bytes.get(pos)? {
            b'}' => break,
            b'"' => {}
            _ => return None,
        }
        let (key_range, key_escaped) = skip_json_string(bytes, &mut pos)?;
        skip_ws(bytes, &mut pos);
        if bytes.get(pos) != Some(&b':') {
            return None;
        }
        pos += 1;
        skip_ws(bytes, &mut pos);

        let is_model = !key_escaped && &bytes[key_range] == b"model";
        if is_model {
            if seen_model || bytes.get(pos) != Some(&b'{') {
                return None;
            }
            seen_model = true;
            pos += 1;
            loop {
                skip_ws(bytes, &mut pos);
                match *bytes.get(pos)? {
                    b'}' => {
                        pos += 1;
                        break;
                    }
                    b'"' => {}
                    _ => return None,
                }
                let (mkey_range, mkey_escaped) = skip_json_string(bytes, &mut pos)?;
                skip_ws(bytes, &mut pos);
                if bytes.get(pos) != Some(&b':') {
                    return None;
                }
                pos += 1;
                skip_ws(bytes, &mut pos);

                let mkey = &bytes[mkey_range];
                if !mkey_escaped && mkey == b"vocab" {
                    if vocab_range.is_some() {
                        return None;
                    }
                    let open_pos = pos;
                    let (range, cuts) =
                        scan_container_with_cuts(bytes, &mut pos, b'{', b'}', threads)?;
                    shell.extend_from_slice(&bytes[copied..open_pos]);
                    shell.extend_from_slice(b"{}");
                    copied = pos;
                    vocab_range = Some(range);
                    vocab_cuts = cuts;
                } else if !mkey_escaped && mkey == b"merges" {
                    if merges_range.is_some() {
                        return None;
                    }
                    let open_pos = pos;
                    let (range, cuts) =
                        scan_container_with_cuts(bytes, &mut pos, b'[', b']', threads)?;
                    shell.extend_from_slice(&bytes[copied..open_pos]);
                    shell.extend_from_slice(b"[]");
                    copied = pos;
                    merges_range = Some(range);
                    merges_cuts = cuts;
                } else {
                    skip_json_value(bytes, &mut pos)?;
                }

                skip_ws(bytes, &mut pos);
                match *bytes.get(pos)? {
                    b',' => pos += 1,
                    b'}' => {
                        pos += 1;
                        break;
                    }
                    _ => return None,
                }
            }
        } else {
            skip_json_value(bytes, &mut pos)?;
        }

        skip_ws(bytes, &mut pos);
        match *bytes.get(pos)? {
            b',' => pos += 1,
            b'}' => break,
            _ => return None,
        }
    }

    let vocab_range = vocab_range?;
    // Copy everything from `copied` to EOF so `serde_json` catches trailing junk.
    shell.extend_from_slice(&bytes[copied..]);
    Some(ExtractedLayout {
        shell_bytes: shell,
        vocab_range,
        vocab_cuts,
        merges_range,
        merges_cuts,
    })
}

/// Walk backwards skipping JSON whitespace and return the index of the
/// preceding non-whitespace byte inside `start..pos`.
#[inline]
fn prev_non_ws(bytes: &[u8], start: usize, mut pos: usize) -> Option<usize> {
    while pos > start {
        pos -= 1;
        if !is_json_ws(bytes[pos]) {
            return Some(pos);
        }
    }
    None
}

/// Speculatively locate `threads - 1` entry-separating commas inside a
/// `"key": u32` vocab body in O(threads) time without scanning the entire body.
///
/// Soundness is guaranteed downstream: every chunk must pass full RFC 8259
/// validation in [`parse_vocab_chunk`], which rejects any cut that landed
/// inside a string or broke an entry.
fn find_speculative_vocab_cuts(bytes: &[u8], span: Range<usize>, threads: usize) -> Vec<usize> {
    let len = span.end.saturating_sub(span.start);
    if threads <= 1 || len < 16 * 1024 {
        return Vec::new();
    }
    let mut cuts = Vec::with_capacity(threads - 1);
    for k in 1..threads {
        let target = span.start + (len * k) / threads;
        let limit = (target + 4096).min(span.end);
        let mut p = target;
        while p < limit {
            p = find_byte(&bytes[..limit], p, b',');
            if p >= limit {
                break;
            }
            let prev_ok =
                prev_non_ws(bytes, span.start, p).is_some_and(|i| bytes[i].is_ascii_digit());
            if prev_ok {
                let mut q = p + 1;
                skip_ws(bytes, &mut q);
                if q < span.end && bytes[q] == b'"' {
                    let mut probe = q;
                    if skip_json_string(bytes, &mut probe).is_some() && probe < span.end {
                        skip_ws(bytes, &mut probe);
                        if probe < span.end && bytes[probe] == b':' {
                            probe += 1;
                            skip_ws(bytes, &mut probe);
                            if probe < span.end && bytes[probe].is_ascii_digit() {
                                if cuts.last().is_none_or(|&prev| p > prev) {
                                    cuts.push(p);
                                }
                                break;
                            }
                        }
                    }
                }
            }
            p += 1;
        }
    }
    cuts
}

/// True if `quote_pos` (`bytes[quote_pos] == b'"'`) is preceded by an even
/// number of backslashes inside `start..quote_pos`.
#[inline]
fn is_unescaped_quote(bytes: &[u8], start: usize, quote_pos: usize) -> bool {
    let mut slashes = 0usize;
    let mut p = quote_pos;
    while p > start && bytes[p - 1] == b'\\' {
        slashes += 1;
        p -= 1;
    }
    (slashes & 1) == 0
}

/// Speculatively locate `threads - 1` entry-separating commas inside a flat
/// `model.merges` array (`"a b",...` or `["a","b"],...`) in O(threads) time.
fn find_speculative_merges_cuts(bytes: &[u8], span: Range<usize>, threads: usize) -> Vec<usize> {
    let len = span.end.saturating_sub(span.start);
    if threads <= 1 || len < 16 * 1024 {
        return Vec::new();
    }
    let mut first = span.start;
    skip_ws(bytes, &mut first);
    let Some(&elem_kind) = bytes.get(first) else {
        return Vec::new();
    };
    if elem_kind != b'"' && elem_kind != b'[' {
        return Vec::new();
    }
    let mut cuts = Vec::with_capacity(threads - 1);
    for k in 1..threads {
        let target = span.start + (len * k) / threads;
        let limit = (target + 4096).min(span.end);
        let mut p = target;
        while p < limit {
            p = find_byte(&bytes[..limit], p, b',');
            if p >= limit {
                break;
            }
            let boundary_ok = if elem_kind == b'"' {
                prev_non_ws(bytes, span.start, p)
                    .is_some_and(|i| bytes[i] == b'"' && is_unescaped_quote(bytes, span.start, i))
                    && {
                        let mut q = p + 1;
                        skip_ws(bytes, &mut q);
                        q < span.end && bytes[q] == b'"' && {
                            let mut probe = q;
                            skip_json_string(bytes, &mut probe).is_some() && probe <= span.end && {
                                skip_ws(bytes, &mut probe);
                                probe == span.end || bytes.get(probe) == Some(&b',')
                            }
                        }
                    }
            } else {
                prev_non_ws(bytes, span.start, p).is_some_and(|i| bytes[i] == b']') && {
                    let mut q = p + 1;
                    skip_ws(bytes, &mut q);
                    q < span.end && bytes[q] == b'[' && {
                        q += 1;
                        skip_ws(bytes, &mut q);
                        q < span.end && bytes[q] == b'"'
                    }
                }
            };
            if boundary_ok {
                if cuts.last().is_none_or(|&prev| p > prev) {
                    cuts.push(p);
                }
                break;
            }
            p += 1;
        }
    }
    cuts
}

/// Speculatively locate `vocab` closing `}` using SWAR `find_byte(b'}')`
/// (~20 candidate hits in 2.4 MiB instead of scanning 128k strings).
fn find_speculative_vocab_close(bytes: &[u8], vocab_inner_start: usize) -> Option<usize> {
    let mut p = vocab_inner_start;
    while p < bytes.len() {
        p = find_byte(bytes, p, b'}');
        if p >= bytes.len() {
            return None;
        }
        let prev_ok = match prev_non_ws(bytes, vocab_inner_start, p) {
            None => true, // empty `{}`
            Some(i) => bytes[i].is_ascii_digit(),
        };
        if prev_ok {
            let mut q = p + 1;
            skip_ws(bytes, &mut q);
            if matches!(bytes.get(q), Some(b',' | b'}')) {
                return Some(p);
            }
        }
        p += 1;
    }
    None
}

/// Speculatively locate `merges` closing `]` in O(1) when `merges` is the last
/// field of `model` at EOF, or via SWAR scan for string-merge arrays.
fn find_speculative_merges_close(bytes: &[u8], merges_inner_start: usize) -> Option<usize> {
    // Fast path: standard HF `tokenizer.json` ends `... ] } }`.
    if let Some(root_close) = prev_non_ws(bytes, merges_inner_start, bytes.len()) {
        if bytes[root_close] == b'}' {
            if let Some(model_close) = prev_non_ws(bytes, merges_inner_start, root_close) {
                if bytes[model_close] == b'}' {
                    if let Some(arr_close) = prev_non_ws(bytes, merges_inner_start, model_close) {
                        if bytes[arr_close] == b']' {
                            return Some(arr_close);
                        }
                    }
                }
            }
        }
    }
    // Secondary fast path for string-merge arrays not at EOF: SWAR scan for `]`.
    let mut first = merges_inner_start;
    skip_ws(bytes, &mut first);
    if bytes.get(first) == Some(&b'"') {
        let mut p = merges_inner_start;
        while p < bytes.len() {
            p = find_byte(bytes, p, b']');
            if p >= bytes.len() {
                return None;
            }
            if prev_non_ws(bytes, merges_inner_start, p).is_some_and(|i| {
                bytes[i] == b'"' && is_unescaped_quote(bytes, merges_inner_start, i)
            }) {
                let mut q = p + 1;
                skip_ws(bytes, &mut q);
                if matches!(bytes.get(q), Some(b',' | b'}')) {
                    return Some(p);
                }
            }
            p += 1;
        }
    }
    None
}

/// Fast speculative layout extraction avoiding the 4 MiB serial string scan.
///
/// Any candidate `vocab_close`, `merges_close`, or chunk cut is validated with
/// 100% RFC 8259 exactness by the parallel chunk parsers; if any speculative
/// guess fails, [`try_parse_fast_json`] falls back to exact [`extract_layout`].
fn extract_layout_speculative(bytes: &[u8], threads: usize) -> Option<ExtractedLayout> {
    if bytes.len() >= (1usize << 31) {
        return None;
    }
    let mut pos = 0usize;
    skip_ws(bytes, &mut pos);
    if bytes.get(pos) != Some(&b'{') {
        return None;
    }
    pos += 1;

    let mut shell = Vec::with_capacity(4096);
    let mut copied = 0usize;
    let mut seen_model = false;
    let mut vocab_range: Option<Range<usize>> = None;
    let mut vocab_cuts = Vec::new();
    let mut merges_range: Option<Range<usize>> = None;
    let mut merges_cuts = Vec::new();

    loop {
        skip_ws(bytes, &mut pos);
        match *bytes.get(pos)? {
            b'}' => break,
            b'"' => {}
            _ => return None,
        }
        let (key_range, key_escaped) = skip_json_string(bytes, &mut pos)?;
        skip_ws(bytes, &mut pos);
        if bytes.get(pos) != Some(&b':') {
            return None;
        }
        pos += 1;
        skip_ws(bytes, &mut pos);

        let is_model = !key_escaped && &bytes[key_range] == b"model";
        if is_model {
            if seen_model || bytes.get(pos) != Some(&b'{') {
                return None;
            }
            seen_model = true;
            pos += 1;
            loop {
                skip_ws(bytes, &mut pos);
                match *bytes.get(pos)? {
                    b'}' => {
                        pos += 1;
                        break;
                    }
                    b'"' => {}
                    _ => return None,
                }
                let (mkey_range, mkey_escaped) = skip_json_string(bytes, &mut pos)?;
                skip_ws(bytes, &mut pos);
                if bytes.get(pos) != Some(&b':') {
                    return None;
                }
                pos += 1;
                skip_ws(bytes, &mut pos);

                let mkey = &bytes[mkey_range];
                if !mkey_escaped && mkey == b"vocab" {
                    if vocab_range.is_some() || bytes.get(pos) != Some(&b'{') {
                        return None;
                    }
                    let open_pos = pos;
                    let inner_start = pos + 1;
                    let close_pos = find_speculative_vocab_close(bytes, inner_start)?;
                    pos = close_pos + 1;
                    shell.extend_from_slice(&bytes[copied..open_pos]);
                    shell.extend_from_slice(b"{}");
                    copied = pos;
                    let range = inner_start..close_pos;
                    vocab_cuts = find_speculative_vocab_cuts(bytes, range.clone(), threads);
                    vocab_range = Some(range);
                } else if !mkey_escaped && mkey == b"merges" {
                    if merges_range.is_some() || bytes.get(pos) != Some(&b'[') {
                        return None;
                    }
                    let open_pos = pos;
                    let inner_start = pos + 1;
                    let close_pos = find_speculative_merges_close(bytes, inner_start)?;
                    pos = close_pos + 1;
                    shell.extend_from_slice(&bytes[copied..open_pos]);
                    shell.extend_from_slice(b"[]");
                    copied = pos;
                    let range = inner_start..close_pos;
                    merges_cuts = find_speculative_merges_cuts(bytes, range.clone(), threads);
                    merges_range = Some(range);
                } else {
                    skip_json_value(bytes, &mut pos)?;
                }

                skip_ws(bytes, &mut pos);
                match *bytes.get(pos)? {
                    b',' => pos += 1,
                    b'}' => {
                        pos += 1;
                        break;
                    }
                    _ => return None,
                }
            }
        } else {
            skip_json_value(bytes, &mut pos)?;
        }

        skip_ws(bytes, &mut pos);
        match *bytes.get(pos)? {
            b',' => pos += 1,
            b'}' => break,
            _ => return None,
        }
    }

    let vocab_range = vocab_range?;
    shell.extend_from_slice(&bytes[copied..]);
    Some(ExtractedLayout {
        shell_bytes: shell,
        vocab_range,
        vocab_cuts,
        merges_range,
        merges_cuts,
    })
}

#[inline(always)]
fn hex_nibble(b: u8) -> std::result::Result<u16, ()> {
    match b {
        b'0'..=b'9' => Ok(u16::from(b - b'0')),
        b'a'..=b'f' => Ok(u16::from(b - b'a' + 10)),
        b'A'..=b'F' => Ok(u16::from(b - b'A' + 10)),
        _ => Err(()),
    }
}

#[inline]
fn parse_hex4(bytes: &[u8], pos: usize) -> std::result::Result<u16, ()> {
    if pos + 4 > bytes.len() {
        return Err(());
    }
    let a = hex_nibble(bytes[pos])?;
    let b = hex_nibble(bytes[pos + 1])?;
    let c = hex_nibble(bytes[pos + 2])?;
    let d = hex_nibble(bytes[pos + 3])?;
    Ok((a << 12) | (b << 8) | (c << 4) | d)
}

/// Parse one RFC 8259 JSON string starting at `bytes[*pos] == b'"'` inside a
/// UTF-8-validated slice `src`.
///
/// Returns `Ok(None)` if the string had no escapes (and wrote nothing to `out`,
/// returning its raw slice `raw_start..raw_end`), or `Ok(Some(()))` after
/// appending the unescaped text into `out`.
enum ParsedStr {
    /// Raw byte range inside `src` (relative to `src.as_ptr()`).
    Raw(usize, usize),
    /// Unescaped string was appended to `out` at `start..end`.
    Unescaped(usize, usize),
}

fn parse_json_str(
    src: &str,
    pos: &mut usize,
    out: &mut String,
) -> std::result::Result<ParsedStr, ()> {
    let bytes = src.as_bytes();
    if bytes.get(*pos) != Some(&b'"') {
        return Err(());
    }
    *pos += 1;
    let start = *pos;
    let hit = find_string_special(bytes, *pos);
    if hit >= bytes.len() {
        return Err(());
    }
    let first_special = bytes[hit];
    if first_special == b'"' {
        *pos = hit + 1;
        return Ok(ParsedStr::Raw(start, hit));
    }
    if first_special < 0x20 {
        return Err(());
    }

    // Slow path: string contains at least one backslash escape.
    let out_start = out.len();
    out.push_str(&src[start..hit]);
    let mut cur = hit;
    loop {
        if cur >= bytes.len() {
            return Err(());
        }
        match bytes[cur] {
            b'"' => {
                *pos = cur + 1;
                return Ok(ParsedStr::Unescaped(out_start, out.len()));
            }
            b'\\' => {
                cur += 1;
                let esc = *bytes.get(cur).ok_or(())?;
                cur += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = parse_hex4(bytes, cur)?;
                        cur += 4;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if bytes.get(cur) != Some(&b'\\') || bytes.get(cur + 1) != Some(&b'u') {
                                return Err(());
                            }
                            cur += 2;
                            let low = parse_hex4(bytes, cur)?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(());
                            }
                            cur += 4;
                            let cp = 0x10000
                                + ((u32::from(code) - 0xD800) << 10)
                                + (u32::from(low) - 0xDC00);
                            out.push(char::from_u32(cp).ok_or(())?);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(());
                        } else {
                            out.push(char::from_u32(u32::from(code)).ok_or(())?);
                        }
                    }
                    _ => return Err(()),
                }
                let next = find_string_special(bytes, cur);
                if next >= bytes.len() {
                    return Err(());
                }
                if next > cur {
                    out.push_str(&src[cur..next]);
                }
                cur = next;
            }
            _ => return Err(()),
        }
    }
}

#[inline]
fn parse_json_u32(bytes: &[u8], pos: &mut usize) -> std::result::Result<u32, ()> {
    let first = *bytes.get(*pos).ok_or(())?;
    if !first.is_ascii_digit() {
        return Err(());
    }
    *pos += 1;
    let mut val = u32::from(first - b'0');
    if first == b'0' {
        // RFC 8259 forbids leading zeros (`01`), floats (`0.5`), exponents (`0e1`).
        if let Some(&next) = bytes.get(*pos) {
            if next.is_ascii_digit() || matches!(next, b'.' | b'e' | b'E') {
                return Err(());
            }
        }
        return Ok(0);
    }
    // Up to 9 digits (`<= 999_999_999`) cannot overflow `u32`, avoiding per-digit
    // checked arithmetic on the 99.999% vocab-ID fast path.
    let mut digits = 1usize;
    while let Some(&b) = bytes.get(*pos) {
        let d = b.wrapping_sub(b'0');
        if d <= 9 {
            if digits < 9 {
                val = val * 10 + u32::from(d);
            } else {
                val = val
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(u32::from(d)))
                    .ok_or(())?;
            }
            digits += 1;
            *pos += 1;
        } else if matches!(b, b'.' | b'e' | b'E') {
            return Err(());
        } else {
            break;
        }
    }
    Ok(val)
}

fn chunk_ranges(span: Range<usize>, cuts: &[usize]) -> Vec<Range<usize>> {
    let mut ranges = Vec::with_capacity(cuts.len() + 1);
    let mut start = span.start;
    for &comma in cuts {
        ranges.push(start..comma);
        start = comma + 1;
    }
    ranges.push(start..span.end);
    ranges
}

fn parse_vocab_chunk<'a>(
    bytes: &'a [u8],
    range: Range<usize>,
    allow_empty: bool,
) -> std::result::Result<VocabChunk<'a>, ()> {
    let src = std::str::from_utf8(&bytes[range]).map_err(|_| ())?;
    let sb = src.as_bytes();
    let mut pos = 0usize;
    skip_ws(sb, &mut pos);
    if pos == sb.len() {
        return if allow_empty {
            Ok(VocabChunk {
                raw_src: src,
                escaped_arena: String::new(),
                total_key_bytes: 0,
                entries: Vec::new(),
            })
        } else {
            Err(())
        };
    }

    let est = (sb.len() / 16).max(16);
    let mut escaped_arena = String::new();
    let mut total_key_bytes = 0usize;
    let mut entries = Vec::with_capacity(est);

    loop {
        let (off_tagged, key_len, h) = match parse_json_str(src, &mut pos, &mut escaped_arena)? {
            ParsedStr::Raw(s, e) => {
                let len = e - s;
                let off_u32 = u32::try_from(s).map_err(|_| ())?;
                if (off_u32 & ENTRY_ESCAPED_BIT) != 0 {
                    return Err(());
                }
                let h = avalanche_hash(&sb[s..e]);
                (off_u32, len, h)
            }
            ParsedStr::Unescaped(s, e) => {
                let len = e - s;
                let off_u32 = u32::try_from(s).map_err(|_| ())?;
                if (off_u32 & ENTRY_ESCAPED_BIT) != 0 {
                    return Err(());
                }
                let h = avalanche_hash(&escaped_arena.as_bytes()[s..e]);
                (off_u32 | ENTRY_ESCAPED_BIT, len, h)
            }
        };
        skip_ws(sb, &mut pos);
        if sb.get(pos) != Some(&b':') {
            return Err(());
        }
        pos += 1;
        skip_ws(sb, &mut pos);
        let id = parse_json_u32(sb, &mut pos)?;
        let len_u32 = u32::try_from(key_len).map_err(|_| ())?;
        if len_u32 == SUPERSEDED_LEN {
            return Err(());
        }
        total_key_bytes = total_key_bytes.checked_add(key_len).ok_or(())?;
        entries.push((off_tagged, len_u32, id, h));

        skip_ws(sb, &mut pos);
        if pos == sb.len() {
            break;
        }
        if sb[pos] != b',' {
            return Err(());
        }
        pos += 1;
        skip_ws(sb, &mut pos);
        if pos == sb.len() {
            // Trailing comma: reject so serde_json reports the syntax error.
            return Err(());
        }
    }

    Ok(VocabChunk {
        raw_src: src,
        escaped_arena,
        total_key_bytes,
        entries,
    })
}

#[inline(always)]
fn push_invalid_merge(
    entries: &mut Vec<FastMergeEntry>,
    invalids: &mut Vec<String>,
    bad: String,
) -> std::result::Result<(), ()> {
    let idx = u32::try_from(invalids.len()).map_err(|_| ())?;
    invalids.push(bad);
    entries.push(FastMergeEntry::invalid(idx));
    Ok(())
}

fn push_string_merge(
    entries: &mut Vec<FastMergeEntry>,
    escaped_arena: &mut String,
    invalids: &mut Vec<String>,
    text: &str,
    raw_base: Option<usize>,
) -> std::result::Result<(), ()> {
    if let Some(base) = raw_base {
        // Raw JSON string has no escapes and no control bytes (< 0x20), so it
        // contains no NUL bytes either. Single pass locates the unique space.
        let bytes = text.as_bytes();
        let mut space_idx = usize::MAX;
        let mut valid_unique = false;
        for (i, &b) in bytes.iter().enumerate() {
            if b == b' ' {
                if space_idx == usize::MAX {
                    space_idx = i;
                    valid_unique = true;
                } else {
                    valid_unique = false;
                    break;
                }
            }
        }
        if valid_unique {
            let left_off = u32::try_from(base).map_err(|_| ())?;
            let right_off = u32::try_from(base + space_idx + 1).map_err(|_| ())?;
            if (left_off & ENTRY_ESCAPED_BIT) != 0 || (right_off & ENTRY_INVALID_BIT) != 0 {
                return Err(());
            }
            let left_len = u32::try_from(space_idx).map_err(|_| ())?;
            let right_len = u32::try_from(bytes.len() - space_idx - 1).map_err(|_| ())?;
            entries.push(FastMergeEntry::raw_pair(
                left_off, left_len, right_off, right_len,
            ));
            return Ok(());
        }
        return push_invalid_merge(entries, invalids, text.to_owned());
    }

    let owned;
    let norm = if text.as_bytes().contains(&0) {
        owned = text.replace('\u{0000}', " ");
        owned.as_str()
    } else {
        text
    };
    let mut parts = norm.split(' ');
    let (Some(a), Some(b), None) = (parts.next(), parts.next(), parts.next()) else {
        return push_invalid_merge(entries, invalids, norm.to_owned());
    };
    let left_off = u32::try_from(escaped_arena.len()).map_err(|_| ())?;
    let left_len = u32::try_from(a.len()).map_err(|_| ())?;
    escaped_arena.push_str(a);
    let right_off = u32::try_from(escaped_arena.len()).map_err(|_| ())?;
    let right_len = u32::try_from(b.len()).map_err(|_| ())?;
    escaped_arena.push_str(b);
    if (left_off & ENTRY_ESCAPED_BIT) != 0 || (right_off & ENTRY_INVALID_BIT) != 0 {
        return Err(());
    }
    entries.push(FastMergeEntry::escaped_pair(
        left_off, left_len, right_off, right_len,
    ));
    Ok(())
}

fn parse_merges_chunk<'a>(
    bytes: &'a [u8],
    range: Range<usize>,
    allow_empty: bool,
) -> std::result::Result<MergeChunk<'a>, ()> {
    let src = std::str::from_utf8(&bytes[range]).map_err(|_| ())?;
    let sb = src.as_bytes();
    let mut pos = 0usize;
    skip_ws(sb, &mut pos);
    if pos == sb.len() {
        return if allow_empty {
            Ok(MergeChunk {
                raw_src: src,
                escaped_arena: String::new(),
                invalids: Vec::new(),
                entries: Vec::new(),
            })
        } else {
            Err(())
        };
    }

    let est = (sb.len() / 12).max(16);
    let mut escaped_arena = String::new();
    let mut invalids = Vec::new();
    let mut scratch = String::new();
    let mut entries = Vec::with_capacity(est);

    loop {
        match *sb.get(pos).ok_or(())? {
            b'"' => {
                scratch.clear();
                match parse_json_str(src, &mut pos, &mut scratch)? {
                    ParsedStr::Raw(s, e) => {
                        push_string_merge(
                            &mut entries,
                            &mut escaped_arena,
                            &mut invalids,
                            &src[s..e],
                            Some(s),
                        )?;
                    }
                    ParsedStr::Unescaped(s, e) => {
                        push_string_merge(
                            &mut entries,
                            &mut escaped_arena,
                            &mut invalids,
                            &scratch[s..e],
                            None,
                        )?;
                    }
                }
            }
            b'[' => {
                pos += 1;
                skip_ws(sb, &mut pos);
                scratch.clear();
                let left = parse_json_str(src, &mut pos, &mut scratch)?;
                skip_ws(sb, &mut pos);
                if sb.get(pos) != Some(&b',') {
                    return Err(());
                }
                pos += 1;
                skip_ws(sb, &mut pos);
                let right = parse_json_str(src, &mut pos, &mut scratch)?;
                skip_ws(sb, &mut pos);
                if sb.get(pos) != Some(&b']') {
                    return Err(());
                }
                pos += 1;

                let (a_str, a_raw) = match left {
                    ParsedStr::Raw(s, e) => (&src[s..e], Some((s, e - s))),
                    ParsedStr::Unescaped(s, e) => (&scratch[s..e], None),
                };
                let (b_str, b_raw) = match right {
                    ParsedStr::Raw(s, e) => (&src[s..e], Some((s, e - s))),
                    ParsedStr::Unescaped(s, e) => (&scratch[s..e], None),
                };
                if a_str.contains(' ') || b_str.contains(' ') {
                    push_invalid_merge(&mut entries, &mut invalids, format!("{a_str} {b_str}"))?;
                } else if let (Some((lo, ll)), Some((ro, rl))) = (a_raw, b_raw) {
                    let left_off = u32::try_from(lo).map_err(|_| ())?;
                    let right_off = u32::try_from(ro).map_err(|_| ())?;
                    if (left_off & ENTRY_ESCAPED_BIT) != 0 || (right_off & ENTRY_INVALID_BIT) != 0 {
                        return Err(());
                    }
                    entries.push(FastMergeEntry::raw_pair(
                        left_off,
                        u32::try_from(ll).map_err(|_| ())?,
                        right_off,
                        u32::try_from(rl).map_err(|_| ())?,
                    ));
                } else {
                    let left_off = u32::try_from(escaped_arena.len()).map_err(|_| ())?;
                    let left_len = u32::try_from(a_str.len()).map_err(|_| ())?;
                    escaped_arena.push_str(a_str);
                    let right_off = u32::try_from(escaped_arena.len()).map_err(|_| ())?;
                    let right_len = u32::try_from(b_str.len()).map_err(|_| ())?;
                    escaped_arena.push_str(b_str);
                    if (left_off & ENTRY_ESCAPED_BIT) != 0 || (right_off & ENTRY_INVALID_BIT) != 0 {
                        return Err(());
                    }
                    entries.push(FastMergeEntry::escaped_pair(
                        left_off, left_len, right_off, right_len,
                    ));
                }
            }
            _ => return Err(()),
        }

        skip_ws(sb, &mut pos);
        if pos == sb.len() {
            break;
        }
        if sb[pos] != b',' {
            return Err(());
        }
        pos += 1;
        skip_ws(sb, &mut pos);
        if pos == sb.len() {
            return Err(());
        }
    }

    Ok(MergeChunk {
        raw_src: src,
        escaped_arena,
        invalids,
        entries,
    })
}

/// Choose a power-of-two partition count that yields L2-resident bucket slices
/// and balanced work-stealing on non-power-of-two CPU quotas (e.g., 16
/// partitions on 6-core cgroups -> 128 KiB per slice, max 3 slices/thread).
#[inline]
fn hash_partition_count(threads: usize, cap: usize) -> usize {
    threads
        .next_power_of_two()
        .saturating_mul(2)
        .min(cap / 64)
        .clamp(1, 32)
}

/// Parallel Step 2 of [`ArenaStrMap`] construction: allocate `buckets`
/// uninitialized, zero each L2-resident partition slice in parallel inside the
/// worker right before scattering `worker_buckets`, then resolve rare cross-
/// partition overflows and mark superseded duplicates.
fn scatter_arena_buckets(
    arena_bytes: &[u8],
    entries: &mut [(u32, u32, u32)],
    worker_buckets: &[Vec<Vec<(u32, u64)>>],
    cap: usize,
    partitions: usize,
    threads: usize,
) -> (Vec<u64>, usize) {
    let mask = cap - 1;
    let part_len = cap / partitions;
    let mut buckets: Vec<u64> = Vec::with_capacity(cap);
    let buckets_ptr = SyncMutPtr::new(buckets.as_mut_ptr());

    type PartitionFill = (Vec<usize>, Vec<(u32, u64)>);
    let entry_ref: &[(u32, u32, u32)] = entries;
    let results: Vec<PartitionFill> = run_parallel(partitions, threads, |p| {
        let base = p * part_len;
        // SAFETY: Partitions `0..partitions` cover strictly disjoint ranges
        // `[p * part_len .. (p + 1) * part_len]` inside `buckets`'s `cap` allocation.
        // We zero the slice before reading or exposing it as `&mut [u64]`.
        let part: &mut [u64] = unsafe {
            let dst = buckets_ptr.as_ptr().add(base);
            ptr::write_bytes(dst, 0, part_len);
            std::slice::from_raw_parts_mut(dst, part_len)
        };
        let mut dup = Vec::new();
        let mut overflow = Vec::new();
        for wb in worker_buckets {
            for &(idx_u32, h) in &wb[p] {
                let tag = h & 0xffff_ffff_0000_0000;
                let mut rel = ((h as usize) & mask) - base;
                let mut placed = false;
                while rel < part_len {
                    let bucket = part[rel];
                    if bucket == 0 {
                        part[rel] = tag | u64::from(idx_u32 + 1);
                        placed = true;
                        break;
                    }
                    if (bucket & 0xffff_ffff_0000_0000) == tag {
                        let i = idx_u32 as usize;
                        let (off, len, _) = entry_ref[i];
                        let old_slot = ((bucket & 0xffff_ffff) as usize) - 1;
                        let (eoff, elen, _) = entry_ref[old_slot];
                        if elen == len
                            && arena_bytes[eoff as usize..eoff as usize + elen as usize]
                                == arena_bytes[off as usize..off as usize + len as usize]
                        {
                            part[rel] = tag | u64::from(idx_u32 + 1);
                            dup.push(old_slot);
                            placed = true;
                            break;
                        }
                    }
                    rel += 1;
                }
                if !placed {
                    overflow.push((idx_u32, h));
                }
            }
        }
        (dup, overflow)
    });
    // SAFETY: Every partition `0..partitions` completed without panic and
    // initialized its disjoint `part_len` slice, covering `0..cap`.
    unsafe {
        buckets.set_len(cap);
    }

    let mut superseded: Vec<usize> = Vec::new();
    let mut all_overflow: Vec<(u32, u64)> = Vec::new();
    for (mut dup, mut ov) in results {
        superseded.append(&mut dup);
        all_overflow.append(&mut ov);
    }
    if all_overflow.len() > 1 {
        all_overflow.sort_unstable_by_key(|&(idx, _)| idx);
    }
    for (idx_u32, h) in all_overflow {
        let i = idx_u32 as usize;
        let (off, len, _) = entries[i];
        let key_bytes = &arena_bytes[off as usize..off as usize + len as usize];
        let tag = h & 0xffff_ffff_0000_0000;
        let mut bidx = (h as usize) & mask;
        loop {
            let bucket = buckets[bidx];
            if bucket == 0 {
                buckets[bidx] = tag | u64::from(idx_u32 + 1);
                break;
            }
            if (bucket & 0xffff_ffff_0000_0000) == tag {
                let old_slot = ((bucket & 0xffff_ffff) as usize) - 1;
                let (eoff, elen, _) = entries[old_slot];
                if elen == len
                    && &arena_bytes[eoff as usize..eoff as usize + elen as usize] == key_bytes
                {
                    buckets[bidx] = tag | u64::from(idx_u32 + 1);
                    superseded.push(old_slot);
                    break;
                }
            }
            bidx = (bidx + 1) & mask;
        }
    }

    let distinct_len = entries.len() - superseded.len();
    for old_slot in superseded {
        entries[old_slot].1 = SUPERSEDED_LEN;
    }
    (buckets, distinct_len)
}

/// Build an [`ArenaStrMap`] from pre-hashed zero-copy [`VocabChunk`]s in two
/// fused parallel passes over the persistent worker pool:
/// 1. Each chunk worker copies its keys into its disjoint final arena slice,
///    writes its disjoint `entries` slice, and partitions `(entry_idx, hash)`
///    with zero intermediate `hashes` allocation.
/// 2. Each partition worker zeroes its L2-resident bucket slice in place and
///    scatters its entries with exact last-wins duplicate-key semantics.
pub(super) fn build_vocab_map_from_chunks(
    chunks: Vec<VocabChunk<'_>>,
    threads: usize,
) -> Result<ArenaStrMap> {
    let mut arena_bases = Vec::with_capacity(chunks.len());
    let mut entry_bases = Vec::with_capacity(chunks.len());
    let mut total_arena = 0usize;
    let mut total_entries = 0usize;
    for chunk in &chunks {
        arena_bases.push(total_arena);
        entry_bases.push(total_entries);
        total_arena = total_arena
            .checked_add(chunk.total_key_bytes)
            .ok_or_else(|| Error::Container("tokenizer vocab arena exceeds u32".into()))?;
        total_entries = total_entries
            .checked_add(chunk.entries.len())
            .ok_or_else(|| Error::Container("tokenizer symbol map exceeds u32".into()))?;
    }
    u32::try_from(total_arena)
        .map_err(|_| Error::Container("tokenizer vocab arena exceeds u32".into()))?;
    u32::try_from(total_entries.saturating_add(1))
        .map_err(|_| Error::Container("tokenizer symbol map exceeds u32".into()))?;

    let cap = total_entries.saturating_mul(2).next_power_of_two().max(64);
    let mask = cap - 1;

    if threads > 1 && total_entries >= 4096 {
        let partitions = hash_partition_count(threads, cap);
        let part_len = cap / partitions;
        let shift = part_len.trailing_zeros();

        let mut arena_bytes: Vec<u8> = Vec::with_capacity(total_arena);
        let mut entries: Vec<(u32, u32, u32)> = Vec::with_capacity(total_entries);
        let arena_ptr = SyncMutPtr::new(arena_bytes.as_mut_ptr());
        let entries_ptr = SyncMutPtr::new(entries.as_mut_ptr());
        let chunks_ref = chunks.as_slice();
        let a_bases = arena_bases.as_slice();
        let e_bases = entry_bases.as_slice();

        let worker_buckets: Vec<Vec<Vec<(u32, u64)>>> =
            run_parallel(chunks_ref.len(), threads, |c| {
                let chunk = &chunks_ref[c];
                let raw_b = chunk.raw_src.as_bytes();
                let esc_b = chunk.escaped_arena.as_bytes();
                let a_base = a_bases[c];
                let e_base = e_bases[c];
                let mut local: Vec<Vec<(u32, u64)>> = (0..partitions)
                    .map(|_| Vec::with_capacity(chunk.entries.len() / partitions + 16))
                    .collect();
                let mut cursor = 0usize;
                for (j, &(off_tagged, len, vid, h)) in chunk.entries.iter().enumerate() {
                    let len_usize = len as usize;
                    let src_off = (off_tagged & !ENTRY_ESCAPED_BIT) as usize;
                    let src_slice = if (off_tagged & ENTRY_ESCAPED_BIT) == 0 {
                        &raw_b[src_off..src_off + len_usize]
                    } else {
                        &esc_b[src_off..src_off + len_usize]
                    };
                    let global_off = a_base + cursor;
                    if len_usize > 0 {
                        // SAFETY: Chunk `c` owns `[a_base..a_base + chunk.total_key_bytes]`
                        // exclusively inside `arena_bytes`'s `total_arena` capacity, and
                        // `cursor + len_usize <= chunk.total_key_bytes`.
                        unsafe {
                            ptr::copy_nonoverlapping(
                                src_slice.as_ptr(),
                                arena_ptr.as_ptr().add(global_off),
                                len_usize,
                            );
                        }
                    }
                    cursor += len_usize;
                    let global_idx = e_base + j;
                    // SAFETY: Chunk `c` owns `[e_base..e_base + chunk.entries.len()]`
                    // exclusively inside `entries`'s `total_entries` capacity.
                    unsafe {
                        entries_ptr
                            .as_ptr()
                            .add(global_idx)
                            .write((global_off as u32, len, vid));
                    }
                    let p = ((h as usize) & mask) >> shift;
                    local[p].push((global_idx as u32, h));
                }
                debug_assert_eq!(cursor, chunk.total_key_bytes);
                local
            });

        // SAFETY: Every chunk worker wrote its exact disjoint slice of
        // `arena_bytes` (validated UTF-8 copied from `raw_src`/`escaped_arena`)
        // and `entries`, covering `0..total_arena` and `0..total_entries`.
        let arena = unsafe {
            arena_bytes.set_len(total_arena);
            entries.set_len(total_entries);
            String::from_utf8_unchecked(arena_bytes)
        };
        drop(chunks);

        let (buckets, distinct_len) = scatter_arena_buckets(
            arena.as_bytes(),
            &mut entries,
            &worker_buckets,
            cap,
            partitions,
            threads,
        );
        return Ok(ArenaStrMap {
            arena,
            entries,
            distinct_len,
            buckets,
            mask,
        });
    }

    let mut arena = String::with_capacity(total_arena);
    let mut entries: Vec<(u32, u32, u32)> = Vec::with_capacity(total_entries);
    let mut buckets = vec![0u64; cap];
    let mut superseded: Vec<usize> = Vec::new();

    for chunk in &chunks {
        for &(off_tagged, len, vid, _) in &chunk.entries {
            let src_off = (off_tagged & !ENTRY_ESCAPED_BIT) as usize;
            let len_usize = len as usize;
            let key_str = if (off_tagged & ENTRY_ESCAPED_BIT) == 0 {
                &chunk.raw_src[src_off..src_off + len_usize]
            } else {
                &chunk.escaped_arena[src_off..src_off + len_usize]
            };
            let off = arena.len() as u32;
            arena.push_str(key_str);
            entries.push((off, len, vid));
        }
    }
    let arena_bytes = arena.as_bytes();
    let mut i = 0usize;
    for chunk in chunks {
        for (_, _, _, h) in chunk.entries {
            let tag = h & 0xffff_ffff_0000_0000;
            let mut bidx = (h as usize) & mask;
            loop {
                let bucket = buckets[bidx];
                if bucket == 0 {
                    buckets[bidx] = tag | ((i + 1) as u64);
                    break;
                }
                if (bucket & 0xffff_ffff_0000_0000) == tag {
                    let (off, len, _) = entries[i];
                    let old_slot = ((bucket & 0xffff_ffff) as usize) - 1;
                    let (eoff, elen, _) = entries[old_slot];
                    if elen == len
                        && arena_bytes[eoff as usize..eoff as usize + elen as usize]
                            == arena_bytes[off as usize..off as usize + len as usize]
                    {
                        buckets[bidx] = tag | ((i + 1) as u64);
                        superseded.push(old_slot);
                        break;
                    }
                }
                bidx = (bidx + 1) & mask;
            }
            i += 1;
        }
    }

    let distinct_len = entries.len() - superseded.len();
    for old_slot in superseded {
        entries[old_slot].1 = SUPERSEDED_LEN;
    }

    Ok(ArenaStrMap {
        arena,
        entries,
        distinct_len,
        buckets,
        mask,
    })
}

/// Build an [`ArenaStrMap`] from raw `(off, len, val)` entries in one exact-
/// capacity pass (parallelized on the persistent worker pool when `threads > 1`
/// and `entries.len() >= 4096`). Duplicate keys keep the later value and mark
/// the superseded entry's length as [`SUPERSEDED_LEN`].
pub(super) fn build_arena_str_map_indexed(
    arena: String,
    mut entries: Vec<(u32, u32, u32)>,
    precomputed_hashes: Option<&[u64]>,
    threads: usize,
) -> Result<ArenaStrMap> {
    let n = entries.len();
    u32::try_from(n.saturating_add(1))
        .map_err(|_| Error::Container("tokenizer symbol map exceeds u32".into()))?;
    let cap = n.saturating_mul(2).next_power_of_two().max(64);
    let mask = cap - 1;
    let arena_bytes = arena.as_bytes();

    if threads > 1 && n >= 4096 {
        let partitions = hash_partition_count(threads, cap);
        let part_len = cap / partitions;
        let shift = part_len.trailing_zeros();

        // Step 1: partition `(entry_idx, hash)` across workers in file order.
        let chunk_size = n.div_ceil(threads);
        let chunk_count = n.div_ceil(chunk_size);
        let entry_ref = entries.as_slice();
        let worker_buckets: Vec<Vec<Vec<(u32, u64)>>> = run_parallel(chunk_count, threads, |c| {
            let lo = c * chunk_size;
            let hi = (lo + chunk_size).min(n);
            let mut local: Vec<Vec<(u32, u64)>> = (0..partitions)
                .map(|_| Vec::with_capacity((hi - lo) / partitions + 16))
                .collect();
            for i in lo..hi {
                let h = match precomputed_hashes {
                    Some(hs) => hs[i],
                    None => {
                        let (off, len, _) = entry_ref[i];
                        avalanche_hash(&arena_bytes[off as usize..off as usize + len as usize])
                    }
                };
                let p = ((h as usize) & mask) >> shift;
                local[p].push((i as u32, h));
            }
            local
        });

        // Step 2: zero and scatter disjoint bucket slices in parallel.
        let (buckets, distinct_len) = scatter_arena_buckets(
            arena_bytes,
            &mut entries,
            &worker_buckets,
            cap,
            partitions,
            threads,
        );
        return Ok(ArenaStrMap {
            arena,
            entries,
            distinct_len,
            buckets,
            mask,
        });
    }

    let mut buckets = vec![0u64; cap];
    let mut superseded: Vec<usize> = Vec::new();
    for i in 0..n {
        let h = match precomputed_hashes {
            Some(hs) => hs[i],
            None => {
                let (off, len, _) = entries[i];
                avalanche_hash(&arena_bytes[off as usize..off as usize + len as usize])
            }
        };
        let tag = h & 0xffff_ffff_0000_0000;
        let mut bidx = (h as usize) & mask;
        loop {
            let bucket = buckets[bidx];
            if bucket == 0 {
                buckets[bidx] = tag | ((i + 1) as u64);
                break;
            }
            if (bucket & 0xffff_ffff_0000_0000) == tag {
                let (off, len, _) = entries[i];
                let old_slot = ((bucket & 0xffff_ffff) as usize) - 1;
                let (eoff, elen, _) = entries[old_slot];
                if elen == len
                    && arena_bytes[eoff as usize..eoff as usize + elen as usize]
                        == arena_bytes[off as usize..off as usize + len as usize]
                {
                    buckets[bidx] = tag | ((i + 1) as u64);
                    superseded.push(old_slot);
                    break;
                }
            }
            bidx = (bidx + 1) & mask;
        }
    }

    let distinct_len = n - superseded.len();
    for old_slot in superseded {
        entries[old_slot].1 = SUPERSEDED_LEN;
    }

    Ok(ArenaStrMap {
        arena,
        entries,
        distinct_len,
        buckets,
        mask,
    })
}

/// Parse `vocab`, `merges`, and optional pre-tokenizer regexes from an extracted
/// layout. Returns `Ok(None)` if any chunk fails strict RFC 8259 validation.
fn parse_from_layout<'a>(
    bytes: &'a [u8],
    layout: ExtractedLayout,
    threads: usize,
) -> Result<Option<FastJsonParsed<'a>>> {
    let Ok(shell) = serde_json::from_slice::<JsonShell>(&layout.shell_bytes) else {
        return Ok(None);
    };

    let vocab_ranges = chunk_ranges(layout.vocab_range, &layout.vocab_cuts);
    let merges_ranges = layout
        .merges_range
        .map(|r| chunk_ranges(r, &layout.merges_cuts))
        .unwrap_or_default();

    let vocab_allow_empty = vocab_ranges.len() == 1;
    let merges_allow_empty = merges_ranges.len() == 1;
    let v_count = vocab_ranges.len();
    let m_count = merges_ranges.len();
    let total_tasks = v_count + m_count + usize::from(threads > 1);

    let (vocab_res, merges_res, splits_res) = if threads > 1 && total_tasks > 1 {
        let split_sources = extract_split_sources(shell.pre_tokenizer.as_ref());
        let v_ranges_ref = vocab_ranges.as_slice();
        let m_ranges_ref = merges_ranges.as_slice();
        let sources_ref = split_sources.as_slice();

        enum TaskOutput<'b> {
            Vocab(std::result::Result<VocabChunk<'b>, ()>),
            Merges(std::result::Result<MergeChunk<'b>, ()>),
            Splits(Result<Vec<Split>>),
        }

        let outputs = run_parallel(total_tasks, threads, |id| {
            if id == 0 {
                let compiled = sources_ref
                    .iter()
                    .copied()
                    .map(Split::new)
                    .collect::<Result<Vec<_>>>();
                TaskOutput::Splits(compiled)
            } else if id <= v_count {
                let idx = id - 1;
                TaskOutput::Vocab(parse_vocab_chunk(
                    bytes,
                    v_ranges_ref[idx].clone(),
                    vocab_allow_empty,
                ))
            } else {
                let idx = id - 1 - v_count;
                TaskOutput::Merges(parse_merges_chunk(
                    bytes,
                    m_ranges_ref[idx].clone(),
                    merges_allow_empty,
                ))
            }
        });

        let mut v_chunks = Vec::with_capacity(v_count);
        let mut m_chunks = Vec::with_capacity(m_count);
        let mut splits_out: Option<Result<Vec<Split>>> = None;
        let mut parse_failed = false;

        for item in outputs {
            match item {
                TaskOutput::Splits(r) => splits_out = Some(r),
                TaskOutput::Vocab(Ok(vc)) => v_chunks.push(vc),
                TaskOutput::Merges(Ok(mc)) => m_chunks.push(mc),
                TaskOutput::Vocab(Err(())) | TaskOutput::Merges(Err(())) => {
                    parse_failed = true;
                }
            }
        }
        if parse_failed {
            (Err(()), Err(()), splits_out)
        } else {
            (Ok(v_chunks), Ok(m_chunks), splits_out)
        }
    } else {
        let v = vocab_ranges
            .into_iter()
            .map(|r| parse_vocab_chunk(bytes, r, vocab_allow_empty))
            .collect::<std::result::Result<Vec<_>, ()>>();
        let m = merges_ranges
            .into_iter()
            .map(|r| parse_merges_chunk(bytes, r, merges_allow_empty))
            .collect::<std::result::Result<Vec<_>, ()>>();
        (v, m, None)
    };

    let (Ok(vocab_chunks), Ok(merge_chunks)) = (vocab_res, merges_res) else {
        return Ok(None);
    };

    let vocab = build_vocab_map_from_chunks(vocab_chunks, threads)?;
    Ok(Some(FastJsonParsed {
        shell,
        vocab,
        merge_chunks,
        splits: splits_res,
    }))
}

/// Attempt the fast parallel parse of `bytes`.
///
/// Tries the O(1)/SWAR speculative layout first (validated with 100% RFC 8259
/// exactness by the parallel chunk parsers), falling back to the exact linear
/// structural scanner and then `serde_json::from_slice` on any anomaly.
pub(super) fn try_parse_fast_json<'a>(
    bytes: &'a [u8],
    threads: usize,
) -> Result<Option<FastJsonParsed<'a>>> {
    if let Some(layout) = extract_layout_speculative(bytes, threads) {
        if let Some(parsed) = parse_from_layout(bytes, layout, threads)? {
            return Ok(Some(parsed));
        }
    }
    let Some(layout) = extract_layout(bytes, threads) else {
        return Ok(None);
    };
    parse_from_layout(bytes, layout, threads)
}
