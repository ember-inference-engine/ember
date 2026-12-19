//! Compact 8-byte-per-token decoded byte table and flags for O(1) decode.
//!
//! Over 90% of emitted tokens in coding and natural-language prompts decode to
//! `<= 7` UTF-8 bytes. Storing those bytes inline alongside the per-token flags
//! in one 8-byte [`DecodedEntry`] eliminates both the separate `token_flags`
//! lookup and the `decoded_arena` indirection for the vast majority of tokens,
//! while keeping the exact same 8-byte-per-id footprint as `(u32, u32)` spans.

use crate::{Error, Result};
use std::ptr;

use super::worker_pool::{run_parallel_unit, try_run_parallel, SyncMutPtr};
use super::{NO_BYTE_DEC, NO_DECODED_SPAN};

/// Fast byte-level GPT-2 byte-encoder inverse decoder (`tok_str` -> raw bytes).
///
/// Exact inverse of `byte_tables()`: printable ASCII `0x21..=0x7E` maps to
/// itself, and all remaining mapped characters (`0xA1..=0xAC`, `0xAE..=0xFF`,
/// `U+0100..=U+0143`) are 2-byte UTF-8 sequences with lead byte `0xC2..=0xC5`.
/// Returns `false` if `tok` contains any character outside the 256-entry GPT-2
/// byte alphabet.
#[inline]
pub(super) fn decode_gpt2_token_bytes(
    tok: &str,
    byte_dec_fast: &[u16; 324],
    out: &mut Vec<u8>,
) -> bool {
    let bytes = tok.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        let b = bytes[i];
        if (b'!'..=b'~').contains(&b) {
            out.push(b);
            i += 1;
        } else if (0xC2..=0xC5).contains(&b) && i + 1 < n {
            let code = (((b & 0x1F) as usize) << 6) | ((bytes[i + 1] & 0x3F) as usize);
            if code < byte_dec_fast.len() {
                let dec = byte_dec_fast[code];
                if dec != NO_BYTE_DEC {
                    out.push(dec as u8);
                    i += 2;
                    continue;
                }
            }
            return false;
        } else {
            return false;
        }
    }
    true
}

pub(super) const FLAG_SPECIAL: u8 = 0x80;
pub(super) const FLAG_ADDED: u8 = 0x40;
pub(super) const FLAG_CLOSE_MARKER: u8 = 0x20;
pub(super) const FLAG_PLAIN_UTF8: u8 = 0x10;

const KIND_MASK: u8 = 0x0F;
const KIND_NON_INLINE_BIT: u8 = 0x08;
const KIND_MAX_INLINE: u8 = 7;
const KIND_ARENA: u8 = 8;
const KIND_OVERFLOW: u8 = 9;
const KIND_MISSING: u8 = 15;
const MAX_INLINE_ARENA_LEN: usize = (1 << 24) - 1;

#[cold]
#[inline(never)]
fn missing_token_error(id: u32) -> Error {
    Error::Container(format!("no token for id {id}"))
}

#[cold]
#[inline(never)]
fn grow_decode_buf(out: &mut Vec<u8>, need: usize) {
    let next_len = out.len().saturating_mul(2).max(need);
    out.resize(next_len, 0);
}

/// One 8-byte decoded token descriptor.
///
/// Byte 7 carries the four flag bits (`SPECIAL | ADDED | CLOSE_MARKER |
/// PLAIN_UTF8`) in its high nibble and the storage kind in its low nibble:
/// - `0..=7`: inline token bytes stored in `0..kind`;
/// - `8`: arena slice with `u32` LE start in `0..4` and 24-bit LE length in `4..7`;
/// - `9`: overflow index (`u32` LE in `0..4`) into [`DecodedTable::overflow`];
/// - `15`: absent token id.
#[derive(Clone, Copy)]
struct DecodedEntry([u8; 8]);

impl DecodedEntry {
    #[inline(always)]
    const fn missing() -> Self {
        Self([0, 0, 0, 0, 0, 0, 0, KIND_MISSING])
    }

    #[inline(always)]
    fn tag(self) -> u8 {
        self.0[7]
    }

    #[inline(always)]
    fn kind(self) -> u8 {
        self.0[7] & KIND_MASK
    }

    #[inline(always)]
    fn flags(self) -> u8 {
        self.0[7] & !KIND_MASK
    }

    #[inline(always)]
    fn set_flag(&mut self, bit: u8) {
        self.0[7] |= bit;
    }

    #[inline(always)]
    fn set_inline(&mut self, bytes: &[u8], flags: u8) {
        let len = bytes.len();
        debug_assert!(len <= usize::from(KIND_MAX_INLINE));
        let mut buf = [0u8; 8];
        buf[..len].copy_from_slice(bytes);
        buf[7] = (flags & !KIND_MASK) | (len as u8);
        self.0 = buf;
    }

    #[inline(always)]
    fn set_arena(&mut self, start: u32, len: usize, flags: u8) {
        debug_assert!(len <= MAX_INLINE_ARENA_LEN);
        let s = start.to_le_bytes();
        self.0 = [
            s[0],
            s[1],
            s[2],
            s[3],
            len as u8,
            (len >> 8) as u8,
            (len >> 16) as u8,
            (flags & !KIND_MASK) | KIND_ARENA,
        ];
    }

    #[inline(always)]
    fn set_overflow(&mut self, idx: u32, flags: u8) {
        let s = idx.to_le_bytes();
        self.0 = [
            s[0],
            s[1],
            s[2],
            s[3],
            0,
            0,
            0,
            (flags & !KIND_MASK) | KIND_OVERFLOW,
        ];
    }

    #[inline(always)]
    fn arena_start(self) -> usize {
        u32::from_le_bytes([self.0[0], self.0[1], self.0[2], self.0[3]]) as usize
    }

    #[inline(always)]
    fn arena_len(self) -> usize {
        (self.0[4] as usize) | ((self.0[5] as usize) << 8) | ((self.0[6] as usize) << 16)
    }

    #[inline(always)]
    fn rebase_arena(&mut self, delta: u32) {
        if self.kind() == KIND_ARENA {
            let start = u32::from_le_bytes([self.0[0], self.0[1], self.0[2], self.0[3]])
                .wrapping_add(delta);
            self.0[0..4].copy_from_slice(&start.to_le_bytes());
        }
    }

    #[inline(always)]
    fn rebase_overflow(&mut self, delta: u32) {
        if self.kind() == KIND_OVERFLOW {
            let idx = u32::from_le_bytes([self.0[0], self.0[1], self.0[2], self.0[3]])
                .wrapping_add(delta);
            self.0[0..4].copy_from_slice(&idx.to_le_bytes());
        }
    }
}

/// Precomputed per-id decoded bytes and flags.
pub(super) struct DecodedTable {
    entries: Vec<DecodedEntry>,
    arena: Vec<u8>,
    overflow: Vec<(u32, u32)>,
}

struct ChunkDecoded {
    arena: Vec<u8>,
    overflow: Vec<(u32, u32)>,
}

fn decode_entry_chunk(
    token_arena: &str,
    spans: &[(u32, u32)],
    entries: &mut [DecodedEntry],
    sentencepiece: bool,
    byte_fallback: bool,
    byte_dec_fast: &[u16; 324],
) -> Result<ChunkDecoded> {
    let mut arena = Vec::with_capacity(spans.len().saturating_mul(2));
    let mut overflow = Vec::new();
    let mut scratch = Vec::with_capacity(64);
    let mut stack_buf = [0u8; 64];
    for (i, &(tok_off, tok_len)) in spans.iter().enumerate() {
        if tok_off == NO_DECODED_SPAN {
            continue;
        }
        let tok = &token_arena[tok_off as usize..tok_off as usize + tok_len as usize];
        let mut flags = entries[i].flags();
        if (flags & FLAG_ADDED) != 0
            && (flags & FLAG_SPECIAL) == 0
            && crate::reasoning::is_close_marker(tok)
        {
            flags |= FLAG_CLOSE_MARKER;
        }
        let mut all_ascii = true;
        let decoded_slice: &[u8] =
            if !sentencepiece && (flags & FLAG_SPECIAL) == 0 && tok.len() <= 64 {
                // Fast stack-buffered byte-level UTF-8 decode covering ~99.99% of
                // tokens (decoded length <= UTF-8 input length <= 64) with zero
                // `Vec::push` capacity checks and `all_ascii` tracking.
                let tb = tok.as_bytes();
                let tn = tb.len();
                let mut p = 0usize;
                let mut out_len = 0usize;
                while p < tn {
                    let b = tb[p];
                    if (b'!'..=b'~').contains(&b) {
                        stack_buf[out_len] = b;
                        out_len += 1;
                        p += 1;
                    } else if (0xC2..=0xC5).contains(&b) && p + 1 < tn {
                        let code = (((b & 0x1F) as usize) << 6) | ((tb[p + 1] & 0x3F) as usize);
                        if code < byte_dec_fast.len() && byte_dec_fast[code] != NO_BYTE_DEC {
                            let dec = byte_dec_fast[code] as u8;
                            stack_buf[out_len] = dec;
                            out_len += 1;
                            all_ascii &= dec < 0x80;
                        } else {
                            stack_buf[out_len] = b;
                            stack_buf[out_len + 1] = tb[p + 1];
                            out_len += 2;
                            all_ascii = false;
                        }
                        p += 2;
                    } else if b < 0x80 {
                        stack_buf[out_len] = b;
                        out_len += 1;
                        p += 1;
                    } else {
                        let clen = if (b & 0xE0) == 0xC0 {
                            2
                        } else if (b & 0xF0) == 0xE0 {
                            3
                        } else {
                            4
                        };
                        let end = (p + clen).min(tn);
                        let cnt = end - p;
                        stack_buf[out_len..out_len + cnt].copy_from_slice(&tb[p..end]);
                        out_len += cnt;
                        all_ascii = false;
                        p = end;
                    }
                }
                &stack_buf[..out_len]
            } else {
                scratch.clear();
                if (flags & FLAG_SPECIAL) != 0 {
                    scratch.extend_from_slice(tok.as_bytes());
                    all_ascii = false;
                } else if sentencepiece
                    && byte_fallback
                    && tok
                        .strip_prefix("<0x")
                        .and_then(|t| t.strip_suffix('>'))
                        .and_then(|hex| u8::from_str_radix(hex, 16).ok())
                        .is_some()
                {
                    let hex = &tok[3..tok.len() - 1];
                    let b = u8::from_str_radix(hex, 16).expect("validated above");
                    scratch.push(b);
                    all_ascii = b < 0x80;
                } else if !sentencepiece {
                    let tb = tok.as_bytes();
                    let tn = tb.len();
                    let mut p = 0usize;
                    while p < tn {
                        let b = tb[p];
                        if (b'!'..=b'~').contains(&b) {
                            scratch.push(b);
                            p += 1;
                        } else if (0xC2..=0xC5).contains(&b) && p + 1 < tn {
                            let code = (((b & 0x1F) as usize) << 6) | ((tb[p + 1] & 0x3F) as usize);
                            if code < byte_dec_fast.len() && byte_dec_fast[code] != NO_BYTE_DEC {
                                let dec = byte_dec_fast[code] as u8;
                                scratch.push(dec);
                                all_ascii &= dec < 0x80;
                            } else {
                                scratch.push(b);
                                scratch.push(tb[p + 1]);
                                all_ascii = false;
                            }
                            p += 2;
                        } else if b < 0x80 {
                            scratch.push(b);
                            p += 1;
                        } else {
                            let clen = if (b & 0xE0) == 0xC0 {
                                2
                            } else if (b & 0xF0) == 0xE0 {
                                3
                            } else {
                                4
                            };
                            let end = (p + clen).min(tn);
                            scratch.extend_from_slice(&tb[p..end]);
                            all_ascii = false;
                            p = end;
                        }
                    }
                } else {
                    for c in tok.chars() {
                        if c == '\u{2581}' {
                            scratch.push(b' ');
                        } else {
                            let code = c as usize;
                            if code < byte_dec_fast.len() && byte_dec_fast[code] != NO_BYTE_DEC {
                                let dec = byte_dec_fast[code] as u8;
                                scratch.push(dec);
                                all_ascii &= dec < 0x80;
                            } else {
                                let mut utf8 = [0u8; 4];
                                let enc = c.encode_utf8(&mut utf8).as_bytes();
                                scratch.extend_from_slice(enc);
                                all_ascii &= enc.len() == 1;
                            }
                        }
                    }
                }
                &scratch
            };
        let len = decoded_slice.len();
        if (flags & FLAG_SPECIAL) == 0
            && len > 0
            && (all_ascii
                || std::str::from_utf8(decoded_slice).is_ok_and(|s| !s.ends_with('\u{FFFD}')))
        {
            flags |= FLAG_PLAIN_UTF8;
        }
        if len <= usize::from(KIND_MAX_INLINE) {
            entries[i].set_inline(decoded_slice, flags);
        } else {
            let start = u32::try_from(arena.len())
                .map_err(|_| Error::Container("tokenizer decoded byte arena exceeds u32".into()))?;
            let len_u32 = u32::try_from(len)
                .map_err(|_| Error::Container("decoded token length exceeds u32".into()))?;
            arena.extend_from_slice(decoded_slice);
            if len <= MAX_INLINE_ARENA_LEN {
                entries[i].set_arena(start, len, flags);
            } else {
                let ov_idx = u32::try_from(overflow.len()).map_err(|_| {
                    Error::Container("tokenizer decoded overflow table exceeds u32".into())
                })?;
                overflow.push((start, len_u32));
                entries[i].set_overflow(ov_idx, flags);
            }
        }
    }
    Ok(ChunkDecoded { arena, overflow })
}

impl DecodedTable {
    /// Build the compact decoded table for all token ids in `0..token_spans.len()`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        token_arena: &str,
        token_spans: &[(u32, u32)],
        added: &[super::AddedToken],
        sentencepiece: bool,
        byte_fallback: bool,
        byte_dec_fast: &[u16; 324],
        threads: usize,
    ) -> Result<Self> {
        if threads > 1 && token_spans.len() >= 4096 {
            let total_entries = token_spans.len();
            let mut added_flags: Vec<(usize, u8)> = added
                .iter()
                .filter_map(|a| {
                    let id = a.id as usize;
                    (id < total_entries)
                        .then_some((id, FLAG_ADDED | if a.special { FLAG_SPECIAL } else { 0 }))
                })
                .collect();
            added_flags.sort_unstable_by_key(|&(id, _)| id);

            let mut entries: Vec<DecodedEntry> = Vec::with_capacity(total_entries);
            let entries_ptr = SyncMutPtr::new(entries.as_mut_ptr());
            let chunk_size = total_entries.div_ceil(threads);
            let chunk_count = total_entries.div_ceil(chunk_size);
            let af_ref = added_flags.as_slice();
            let chunks: Vec<ChunkDecoded> = try_run_parallel(chunk_count, threads, |c| {
                let lo = c * chunk_size;
                let hi = (lo + chunk_size).min(total_entries);
                let sc = &token_spans[lo..hi];
                // SAFETY: Ranges `[lo..hi]` are strictly disjoint across
                // `c in 0..chunk_count` inside `entries`'s `total_entries`
                // capacity; we initialize every slot to `DecodedEntry::missing()`
                // right here in L2-hot memory before creating `&mut [DecodedEntry]`.
                let ec: &mut [DecodedEntry] = unsafe {
                    let dst = entries_ptr.as_ptr().add(lo);
                    for i in 0..(hi - lo) {
                        dst.add(i).write(DecodedEntry::missing());
                    }
                    std::slice::from_raw_parts_mut(dst, hi - lo)
                };
                let af_lo = af_ref.partition_point(|&(id, _)| id < lo);
                let af_hi = af_ref.partition_point(|&(id, _)| id < hi);
                for &(id, bit) in &af_ref[af_lo..af_hi] {
                    ec[id - lo].set_flag(bit);
                }
                decode_entry_chunk(
                    token_arena,
                    sc,
                    ec,
                    sentencepiece,
                    byte_fallback,
                    byte_dec_fast,
                )
            })?;
            // SAFETY: Every chunk `0..chunk_count` succeeded and initialized its
            // disjoint slice covering `0..total_entries`.
            unsafe {
                entries.set_len(total_entries);
            }
            let mut arena_bases = Vec::with_capacity(chunks.len());
            let mut ov_bases = Vec::with_capacity(chunks.len());
            let mut total_bytes = 0usize;
            let mut total_overflow = 0usize;
            for chunk in &chunks {
                arena_bases.push(total_bytes);
                ov_bases.push(total_overflow);
                total_bytes = total_bytes.checked_add(chunk.arena.len()).ok_or_else(|| {
                    Error::Container("tokenizer decoded byte arena exceeds u32".into())
                })?;
                total_overflow = total_overflow.saturating_add(chunk.overflow.len());
            }
            u32::try_from(total_bytes)
                .map_err(|_| Error::Container("tokenizer decoded byte arena exceeds u32".into()))?;

            let mut arena: Vec<u8> = Vec::with_capacity(total_bytes);
            let arena_ptr = SyncMutPtr::new(arena.as_mut_ptr());
            let chunks_ref = chunks.as_slice();
            let a_bases_ref = arena_bases.as_slice();
            let ov_bases_ref = ov_bases.as_slice();
            run_parallel_unit(chunks_ref.len(), threads, |c| {
                let chunk = &chunks_ref[c];
                let a_base = a_bases_ref[c];
                let ov_base = ov_bases_ref[c] as u32;
                if !chunk.arena.is_empty() {
                    // SAFETY: Chunk `c` owns `[a_base..a_base + chunk.arena.len()]`
                    // exclusively inside `arena`'s `total_bytes` capacity.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            chunk.arena.as_ptr(),
                            arena_ptr.as_ptr().add(a_base),
                            chunk.arena.len(),
                        );
                    }
                }
                if a_base != 0 || ov_base != 0 {
                    let lo = c * chunk_size;
                    let hi = (lo + chunk_size).min(total_entries);
                    let a_base_u32 = a_base as u32;
                    // SAFETY: Ranges `[lo..hi]` are strictly disjoint across `c`.
                    let ec = unsafe {
                        std::slice::from_raw_parts_mut(entries_ptr.as_ptr().add(lo), hi - lo)
                    };
                    for entry in ec {
                        if a_base_u32 != 0 {
                            entry.rebase_arena(a_base_u32);
                        }
                        if ov_base != 0 {
                            entry.rebase_overflow(ov_base);
                        }
                    }
                }
            });
            // SAFETY: Every chunk worker copied its disjoint slice covering `0..total_bytes`.
            unsafe {
                arena.set_len(total_bytes);
            }
            let mut overflow = Vec::with_capacity(total_overflow);
            if total_overflow > 0 {
                for (c, chunk) in chunks.into_iter().enumerate() {
                    let arena_base = arena_bases[c] as u32;
                    for (s, l) in chunk.overflow {
                        overflow.push((s + arena_base, l));
                    }
                }
            }
            Ok(Self {
                entries,
                arena,
                overflow,
            })
        } else {
            let mut entries = vec![DecodedEntry::missing(); token_spans.len()];
            for a in added {
                if let Some(entry) = entries.get_mut(a.id as usize) {
                    entry.set_flag(FLAG_ADDED);
                    if a.special {
                        entry.set_flag(FLAG_SPECIAL);
                    }
                }
            }
            let chunk = decode_entry_chunk(
                token_arena,
                token_spans,
                &mut entries,
                sentencepiece,
                byte_fallback,
                byte_dec_fast,
            )?;
            Ok(Self {
                entries,
                arena: chunk.arena,
                overflow: chunk.overflow,
            })
        }
    }

    #[inline(always)]
    pub(super) fn bytes_slice(&self, id: u32) -> Option<&[u8]> {
        let entry = self.entries.get(id as usize)?;
        let kind = entry.kind();
        if kind <= KIND_MAX_INLINE {
            Some(&entry.0[..usize::from(kind)])
        } else if kind == KIND_ARENA {
            let start = entry.arena_start();
            let len = entry.arena_len();
            Some(&self.arena[start..start + len])
        } else if kind == KIND_OVERFLOW {
            let (start, len) = self.overflow[entry.arena_start()];
            let start = start as usize;
            Some(&self.arena[start..start + len as usize])
        } else {
            None
        }
    }

    /// Borrow the verified UTF-8 bytes of a plain visible token (`FLAG_PLAIN_UTF8`
    /// set in [`Self::build`] after `std::str::from_utf8` succeeded without a
    /// trailing U+FFFD).
    #[inline(always)]
    pub(super) fn plain_utf8_bytes(&self, id: u32) -> Option<&[u8]> {
        let entry = self.entries.get(id as usize)?;
        if (entry.tag() & FLAG_PLAIN_UTF8) == 0 {
            return None;
        }
        let kind = entry.kind();
        if kind <= KIND_MAX_INLINE {
            Some(&entry.0[..usize::from(kind)])
        } else if kind == KIND_ARENA {
            let start = entry.arena_start();
            let len = entry.arena_len();
            Some(&self.arena[start..start + len])
        } else {
            let (start, len) = self.overflow[entry.arena_start()];
            let start = start as usize;
            Some(&self.arena[start..start + len as usize])
        }
    }

    #[inline(always)]
    pub(super) fn is_special(&self, id: u32) -> bool {
        self.entries
            .get(id as usize)
            .is_some_and(|e| (e.tag() & FLAG_SPECIAL) != 0)
    }

    #[inline(always)]
    pub(super) fn is_added(&self, id: u32) -> bool {
        self.entries
            .get(id as usize)
            .is_some_and(|e| (e.tag() & FLAG_ADDED) != 0)
    }

    #[inline(always)]
    pub(super) fn is_visible_added(&self, id: u32) -> bool {
        self.entries
            .get(id as usize)
            .is_some_and(|e| (e.tag() & (FLAG_ADDED | FLAG_SPECIAL)) == FLAG_ADDED)
    }

    #[inline(always)]
    pub(super) fn is_close_marker(&self, id: u32) -> bool {
        self.entries
            .get(id as usize)
            .is_some_and(|e| (e.tag() & FLAG_CLOSE_MARKER) != 0)
    }

    /// Decode a token sequence to UTF-8, optionally dropping `FLAG_SPECIAL`
    /// tokens. Small sequences avoid upfront buffer zeroing; large sequences
    /// write inline `<= 7`-byte tokens via single fixed 8-byte stores guarded
    /// by one bitmask test on byte 7 (`FLAG_SPECIAL | KIND_NON_INLINE_BIT`).
    pub(super) fn decode_ids(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        if skip_special {
            self.decode_ids_impl::<true>(ids)
        } else {
            self.decode_ids_impl::<false>(ids)
        }
    }

    fn decode_ids_impl<const SKIP_SPECIAL: bool>(&self, ids: &[u32]) -> Result<String> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        let entries = self.entries.as_slice();
        let arena = self.arena.as_slice();
        let fast_mask = if SKIP_SPECIAL {
            FLAG_SPECIAL | KIND_NON_INLINE_BIT
        } else {
            KIND_NON_INLINE_BIT
        };

        if ids.len() < 2048 {
            let mut out = Vec::with_capacity(ids.len().saturating_mul(4));
            for &id in ids {
                let Some(entry) = entries.get(id as usize) else {
                    return Err(missing_token_error(id));
                };
                let tag = entry.0[7];
                if (tag & fast_mask) == 0 {
                    out.extend_from_slice(&entry.0[..usize::from(tag & 7)]);
                } else if SKIP_SPECIAL && (tag & FLAG_SPECIAL) != 0 {
                    continue;
                } else {
                    let kind = tag & KIND_MASK;
                    if kind == KIND_ARENA {
                        let start = entry.arena_start();
                        let len = entry.arena_len();
                        out.extend_from_slice(&arena[start..start + len]);
                    } else if kind == KIND_OVERFLOW {
                        let (start, len) = self.overflow[entry.arena_start()];
                        let start = start as usize;
                        let len = len as usize;
                        out.extend_from_slice(&arena[start..start + len]);
                    } else {
                        return Err(missing_token_error(id));
                    }
                }
            }
            return Ok(match String::from_utf8(out) {
                Ok(text) => text,
                Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
            });
        }

        let mut out = vec![0u8; ids.len().saturating_mul(4).saturating_add(8)];
        let mut pos = 0usize;
        for &id in ids {
            let Some(&entry) = entries.get(id as usize) else {
                return Err(missing_token_error(id));
            };
            let tag = entry.0[7];
            if (tag & fast_mask) == 0 {
                if pos + 8 > out.len() {
                    grow_decode_buf(&mut out, pos + 8);
                }
                out[pos..pos + 8].copy_from_slice(&entry.0);
                pos += usize::from(tag & 7);
            } else if SKIP_SPECIAL && (tag & FLAG_SPECIAL) != 0 {
                continue;
            } else {
                let kind = tag & KIND_MASK;
                if kind == KIND_ARENA {
                    let start = entry.arena_start();
                    let len = entry.arena_len();
                    if pos + len + 8 > out.len() {
                        grow_decode_buf(&mut out, pos + len + 8);
                    }
                    out[pos..pos + len].copy_from_slice(&arena[start..start + len]);
                    pos += len;
                } else if kind == KIND_OVERFLOW {
                    let (start, len) = self.overflow[entry.arena_start()];
                    let start = start as usize;
                    let len = len as usize;
                    if pos + len + 8 > out.len() {
                        grow_decode_buf(&mut out, pos + len + 8);
                    }
                    out[pos..pos + len].copy_from_slice(&arena[start..start + len]);
                    pos += len;
                } else {
                    return Err(missing_token_error(id));
                }
            }
        }
        out.truncate(pos);
        Ok(match String::from_utf8(out) {
            Ok(text) => text,
            Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_gpt2_token_bytes_matches_chars_oracle_across_all_bytes_and_unicode() {
        let (byte_enc, byte_dec) = super::super::byte_tables();
        let chars_oracle = |tok: &str| -> Option<Vec<u8>> {
            let mut out = Vec::new();
            for ch in tok.chars() {
                let code = ch as usize;
                if code < byte_dec.len() && byte_dec[code] != NO_BYTE_DEC {
                    out.push(byte_dec[code] as u8);
                } else {
                    return None;
                }
            }
            Some(out)
        };

        // Every single byte 0..=255 round-trips identically.
        for b in 0..=255u8 {
            let s = byte_enc[b as usize].to_string();
            let mut got = Vec::new();
            assert!(decode_gpt2_token_bytes(&s, &byte_dec, &mut got));
            assert_eq!(got, vec![b]);
            assert_eq!(chars_oracle(&s), Some(vec![b]));
        }

        // Mixed multi-byte GPT-2 strings and rejected non-GPT-2 inputs.
        let all_256: String = (0..=255usize).map(|b| byte_enc[b]).collect();
        let mut got = Vec::new();
        assert!(decode_gpt2_token_bytes(&all_256, &byte_dec, &mut got));
        assert_eq!(got, (0..=255u8).collect::<Vec<_>>());

        for bad in [
            " ",
            "\x7f",
            "\u{00a0}",
            "\u{00ad}",
            "\u{0144}",
            "\u{2581}hi",
            "hello world",
            "abc中文",
            "ok🦀",
        ] {
            let mut out = Vec::new();
            assert_eq!(
                decode_gpt2_token_bytes(bad, &byte_dec, &mut out),
                chars_oracle(bad).is_some(),
                "mismatch on {bad:?}"
            );
        }
    }

    #[test]
    fn decoded_table_parallel_matches_sequential_across_flags_utf8_and_holes() {
        let (byte_enc, byte_dec) = super::super::byte_tables();
        let mut arena = String::new();
        let n = 5000usize;
        let mut spans = vec![(NO_DECODED_SPAN, 0u32); n];
        for (id, slot) in spans.iter_mut().enumerate() {
            if id % 13 == 0 {
                continue;
            }
            let start = arena.len() as u32;
            match id % 6 {
                0 => {
                    // Pure printable ASCII + GPT-2 space (`Ġ`) -> `all_ascii == true`
                    arena.push(byte_enc[b' ' as usize]);
                    arena.push_str(&format!("t{id}"));
                }
                1 => {
                    // Long >7B ASCII token -> arena path
                    arena.push_str(&format!("long_token_value_{id:05}"));
                }
                2 => {
                    // Invalid UTF-8 raw byte (0xFF) -> `FLAG_PLAIN_UTF8` must stay clear
                    arena.push(byte_enc[0xFF]);
                    arena.push('x');
                }
                3 => {
                    // Valid UTF-8 ending in U+FFFD -> `FLAG_PLAIN_UTF8` must stay clear
                    for &b in "ab\u{FFFD}".as_bytes() {
                        arena.push(byte_enc[b as usize]);
                    }
                }
                4 => {
                    // Valid multi-byte UTF-8 (CJK) -> `FLAG_PLAIN_UTF8` must be set
                    for &b in "中文".as_bytes() {
                        arena.push(byte_enc[b as usize]);
                    }
                }
                _ => {
                    // Non-GPT-2 literal character
                    arena.push_str("§tok");
                }
            }
            let len = arena.len() as u32 - start;
            *slot = (start, len);
        }
        let added = vec![
            super::super::AddedToken {
                content: "<|end|>".into(),
                id: 1,
                special: true,
            },
            super::super::AddedToken {
                content: "</think>".into(),
                id: 4097,
                special: false,
            },
        ];
        // Put `</think>` at id 4097 so `FLAG_CLOSE_MARKER` is exercised in chunk > 0.
        let s_close = arena.len() as u32;
        arena.push_str("</think>");
        spans[4097] = (s_close, 8);

        let seq = DecodedTable::build(&arena, &spans, &added, false, false, &byte_dec, 1).unwrap();
        let par = DecodedTable::build(&arena, &spans, &added, false, false, &byte_dec, 6).unwrap();

        for id in 0..n as u32 {
            assert_eq!(par.bytes_slice(id), seq.bytes_slice(id), "bytes id={id}");
            assert_eq!(
                par.plain_utf8_bytes(id),
                seq.plain_utf8_bytes(id),
                "plain_utf8 id={id}"
            );
            assert_eq!(par.is_special(id), seq.is_special(id), "special id={id}");
            assert_eq!(par.is_added(id), seq.is_added(id), "added id={id}");
            assert_eq!(
                par.is_close_marker(id),
                seq.is_close_marker(id),
                "close id={id}"
            );
        }
        assert!(par.is_close_marker(4097));
        assert!(par.plain_utf8_bytes(2).is_none());
        assert!(par.plain_utf8_bytes(3).is_none());
        assert!(par.plain_utf8_bytes(4).is_some());
    }
}
