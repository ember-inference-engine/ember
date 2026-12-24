//! Between real DSML tags the parser accepts only whitespace or the next
//! structural marker. Compile those short prefixes once per tokenizer; a
//! sampled position intersects words, not the whole vocabulary's strings.

use super::simd::{self, fast_map_new, FastMap};
use super::*;
use crate::Tokenizer;

// All proper UTF-8 prefixes of non-ASCII Unicode White_Space characters.
const SPACE_TAILS: &[&[u8]] = &[
    &[0xc2],
    &[0xe1],
    &[0xe1, 0x9a],
    &[0xe2],
    &[0xe2, 0x80],
    &[0xe2, 0x81],
    &[0xe3],
    &[0xe3, 0x80],
];

/// A visible piece, starting between tags. A single piece cannot contain a
/// whole tag: '<' and '/' are plain, the next fullwidth bar must be added.
pub(super) fn at_gap(bytes: &[u8], added: bool) -> bool {
    match std::str::from_utf8(bytes) {
        Ok(s) => match s.trim_start() {
            "" => true,
            "<" | "</" => !added,
            _ => false,
        },
        Err(e) => {
            e.error_len().is_none()
                && !added
                && SPACE_TAILS.contains(&&bytes[e.valid_up_to()..])
                && std::str::from_utf8(&bytes[..e.valid_up_to()])
                    .unwrap()
                    .trim_start()
                    .is_empty()
        }
    }
}

// Sparse rows read the base only at nonzero words and clear the intervening
// spans. Keep a contiguous bitmap for scattered, higher-density rows: short
// clears and indexed loads per word cost more than one vectorizable AND.
pub(super) enum GapRow {
    Sparse(Box<[(u32, u32)]>),
    /// Mostly-all-ones veto row (e.g. `invoke_tails`): stores only the
    /// `(word_idx, keep_mask)` entries where `keep_mask != u32::MAX`, plus
    /// `word_len` so any trailing padding words beyond `word_len` are zeroed.
    VetoSparse {
        word_len: usize,
        entries: Box<[(u32, u32)]>,
    },
    Dense(Box<[u32]>),
}

#[inline(never)]
fn intersect_sparse_stack<const N: usize>(words: &[(u32, u32)], row: &mut [u32]) {
    let mut saved = [(0u32, 0u32); N];
    for (slot, &(i, keep)) in saved.iter_mut().zip(words.iter()) {
        *slot = (i, row[i as usize] & keep);
    }
    row.fill(0);
    for &(i, val) in &saved[..words.len()] {
        row[i as usize] = val;
    }
}

impl GapRow {
    fn compile(words: &[u32]) -> Self {
        let limit = words.len() / 32;
        let count = simd::bitmask_count_ne(words, 0);
        if count > limit {
            return Self::Dense(words.into());
        }
        // Token IDs are u32, so their word offsets fit in u32 as well.
        let mut entries = Vec::with_capacity(count);
        entries.extend(
            words
                .iter()
                .enumerate()
                .filter_map(|(i, &w)| (w != 0).then_some((i as u32, w))),
        );
        Self::Sparse(entries.into_boxed_slice())
    }

    fn compile_veto(words: &[u32]) -> Self {
        let limit = words.len() / 8;
        let count = simd::bitmask_count_ne(words, u32::MAX);
        if count > limit {
            return Self::Dense(words.into());
        }
        let mut entries = Vec::with_capacity(count);
        entries.extend(
            words
                .iter()
                .enumerate()
                .filter_map(|(i, &w)| (w != u32::MAX).then_some((i as u32, w))),
        );
        Self::VetoSparse {
            word_len: words.len(),
            entries: entries.into_boxed_slice(),
        }
    }

    #[inline]
    pub(super) fn is_veto_sparse(&self) -> bool {
        matches!(self, Self::VetoSparse { .. })
    }

    pub(super) fn intersect(&self, row: &mut [u32]) {
        match self {
            Self::Dense(words) => {
                simd::bitmask_and_in_place(row, words);
                row[words.len()..].fill(0);
            }
            Self::VetoSparse { word_len, entries } => {
                for &(i, keep) in entries.iter() {
                    row[i as usize] &= keep;
                }
                row[*word_len..].fill(0);
            }
            Self::Sparse(words) => {
                // Save masked nonzero words onto the stack in a right-sized
                // frame (<= 32/128/256) so tiny gap rows avoid zeroing 2 KiB
                // while the clear still compiles to one contiguous memset.
                if words.len() <= 32 {
                    intersect_sparse_stack::<32>(words, row);
                } else if words.len() <= 128 {
                    intersect_sparse_stack::<128>(words, row);
                } else if words.len() <= 256 {
                    intersect_sparse_stack::<256>(words, row);
                } else {
                    let mut end = 0;
                    for &(i, keep) in words.iter() {
                        let i = i as usize;
                        if end != i {
                            row[end..i].fill(0);
                        }
                        row[i] &= keep;
                        end = i + 1;
                    }
                    row[end..].fill(0);
                }
            }
        }
    }

    /// Initialize a logically all-ones `row` directly from this gap bitmap in a
    /// single pass, avoiding a redundant prior `row.fill(u32::MAX)`.
    pub(super) fn write_fresh(&self, row: &mut [u32]) {
        match self {
            Self::Dense(words) => {
                let n = words.len();
                row[..n].copy_from_slice(words);
                row[n..].fill(0);
            }
            Self::VetoSparse { word_len, entries } => {
                row[..*word_len].fill(u32::MAX);
                for &(i, keep) in entries.iter() {
                    row[i as usize] = keep;
                }
                row[*word_len..].fill(0);
            }
            Self::Sparse(words) => {
                row.fill(0);
                for &(i, keep) in words.iter() {
                    row[i as usize] = keep;
                }
            }
        }
    }
}

// Most pending UTF-8 tails have no completion ending in `</`. Keep a
// separate first-invoke row only when the two sets actually differ.
struct GapStart<R> {
    any_tag: R,
    invoke_only: Option<R>,
}

impl GapStart<Vec<u32>> {
    fn new(invisible: &[u32]) -> Self {
        Self {
            any_tag: invisible.to_vec(),
            invoke_only: None,
        }
    }

    fn allow(&mut self, id: u32, bytes: &[u8]) {
        // at_gap() has already checked these bytes: a trimmed "</" is the
        // only legal start between tags which cannot begin the first invoke.
        if bytes.ends_with(b"</") {
            self.invoke_only.get_or_insert_with(|| self.any_tag.clone());
        } else if let Some(row) = &mut self.invoke_only {
            allow(row, id);
        }
        allow(&mut self.any_tag, id);
    }

    fn compile(self) -> GapStart<GapRow> {
        GapStart {
            any_tag: GapRow::compile(&self.any_tag),
            invoke_only: self.invoke_only.as_deref().map(GapRow::compile),
        }
    }
}

impl GapStart<GapRow> {
    fn row(&self, first_invoke: bool) -> &GapRow {
        if first_invoke {
            self.invoke_only.as_ref().unwrap_or(&self.any_tag)
        } else {
            &self.any_tag
        }
    }
}

pub(super) struct GapIndex {
    empty: GapStart<GapRow>,
    pending: Vec<GapStart<GapRow>>,
    first_invoke_lt: GapRow,
    final_invoke_lt: Option<GapRow>,
    // After a mandatory invoke header closes, the rest of the same piece
    // is already between tags. Index by quote state on entry to the piece.
    invoke_tails: [GapRow; 3],
    // Ordinary pieces that close the invoke header and already commit to
    // closing its empty body. Offset excludes the unquoted header `>`.
    empty_call_ends: [Vec<(u32, usize)>; 3],
    forced_fragments: FastMap<&'static str, GapRow>,
    // Framed invoke, bare invoke, then the outer frame. Only a
    // bare invoke may have arbitrary prose in the token closing its tag.
    partial: [FastMap<&'static str, GapRow>; 3],
    /// Maximum byte length of any key in `partial` so complete opener/attribute
    /// buffers reject in one integer compare without hashing `parser.buf`.
    max_partial_len: usize,
}

fn allow(row: &mut [u32], id: u32) {
    row[id as usize / 32] |= 1 << (id % 32);
}

pub(super) struct GapTagMask {
    pub(super) needed_first: [bool; 256],
    pub(super) needed_space_second: [bool; 256],
    pub(super) space_at_tag_end: bool,
}

impl GapTagMask {
    pub(super) fn compute() -> Self {
        let mut needed_first = [false; 256];
        let mut needed_space_second = [false; 256];
        let mut space_at_tag_end = false;
        needed_first[usize::from(b'/')] = true;
        for &tag in DSML_INVOKE_OPEN
            .iter()
            .chain(DSML_OUTER_CLOSE)
            .chain(DSML_PARAMETER_OPEN)
            .chain(DSML_INVOKE_CLOSE)
        {
            let tb = tag.as_bytes();
            for (at, _) in tag.char_indices().skip(1) {
                let rest = &tb[at..];
                if let Some(&b0) = rest.first() {
                    if b0 == b' ' {
                        if let Some(&b1) = rest.get(1) {
                            needed_space_second[usize::from(b1)] = true;
                        } else {
                            space_at_tag_end = true;
                            needed_first[usize::from(b' ')] = true;
                        }
                    } else {
                        needed_first[usize::from(b0)] = true;
                    }
                }
            }
        }
        Self {
            needed_first,
            needed_space_second,
            space_at_tag_end,
        }
    }
}

pub(super) struct GapScanData<'a> {
    pub(super) invisible: &'a [u32],
    pub(super) empty_any: Vec<u32>,
    pub(super) empty_slash_ids: Vec<u32>,
    pub(super) invoke_tails: [Vec<u32>; 3],
    pub(super) empty_call_ends: [Vec<(u32, usize)>; 3],
    pub(super) by_first: [Vec<(&'a [u8], u32, bool)>; 256],
    pub(super) space_len1: Vec<(&'a [u8], u32, bool)>,
    pub(super) space_by_second: [Vec<(&'a [u8], u32, bool)>; 256],
    pub(super) cont_plain: Vec<(&'a [u8], u32)>,
    pub(super) mask: GapTagMask,
}

impl GapIndex {
    pub(super) fn from_scan(scan: GapScanData<'_>) -> Self {
        let GapScanData {
            invisible,
            empty_any,
            empty_slash_ids,
            invoke_tails,
            empty_call_ends,
            by_first,
            space_len1,
            space_by_second,
            cont_plain,
            mask,
        } = scan;
        let space_at_tag_end = mask.space_at_tag_end;
        let empty = {
            let invoke_only = if empty_slash_ids.is_empty() {
                None
            } else {
                let mut inv = empty_any.clone();
                for &id in &empty_slash_ids {
                    inv[id as usize / 32] &= !(1 << (id % 32));
                }
                Some(inv)
            };
            GapStart {
                any_tag: empty_any,
                invoke_only,
            }
        };
        let mut joined = Vec::new();
        let pending = SPACE_TAILS
            .iter()
            .map(|tail| {
                let mut bits = GapStart::new(invisible);
                for &(bytes, id) in &cont_plain {
                    joined.clear();
                    joined.extend_from_slice(tail);
                    joined.extend_from_slice(bytes);
                    if at_gap(&joined, false) {
                        bits.allow(id, &joined);
                    }
                }
                bits.compile()
            })
            .collect();
        // One reusable union bitmap, even when multiple tag spellings or
        // both an opener and a closer can continue the same prefix. Track only
        // words modified from `invisible` so ~90 partial prefixes compile in
        // O(touched) instead of copying and scanning the full 16 KiB bitmap.
        let sparse_limit = invisible.len() / 32;
        let invisible_sparse: Vec<u32> = invisible
            .iter()
            .enumerate()
            .filter_map(|(i, &w)| (w != 0).then_some(i as u32))
            .collect();
        let mut bits = invisible.to_vec();
        let mut touched: Vec<u32> = Vec::new();
        let mut forced_fragments = fast_map_new();
        let mut compile_partial = |kind, prefix: &'static str, opens: &[&str], closes: &[&str]| {
            let at = prefix.len();
            for (&tag, close) in opens
                .iter()
                .map(|t| (t, false))
                .chain(closes.iter().map(|t| (t, true)))
            {
                if let Some(rest) = tag.strip_prefix(prefix).filter(|s| !s.is_empty()) {
                    let rest = rest.as_bytes();
                    let (a, b) = marker_special_span(tag).unwrap();
                    let mut visit = |candidates: &[(&[u8], u32, bool)]| {
                        for &(bytes, id, added) in candidates {
                            let n = bytes.len().min(rest.len());
                            if bytes[..n] != rest[..n] {
                                continue;
                            }
                            let fits = if added {
                                a <= at && at + n <= b
                            } else {
                                at + n <= a || b <= at
                            };
                            // An opener and its attributes can end in the same
                            // piece. Do not admit `invoke>` simply because its
                            // first six bytes match the structural marker.
                            if !close
                                && kind == 2
                                && bytes.len() > n
                                && !dsml_candidates::invoke_header_allows("", &bytes[n..])
                            {
                                continue;
                            }
                            if fits
                                && (!close
                                    || kind != 0
                                    || bytes.len() <= n
                                    || at_gap(&bytes[n..], added))
                            {
                                let w = (id / 32) as usize;
                                let bit = 1u32 << (id % 32);
                                if bits[w] & bit == 0 {
                                    if bits[w] == invisible[w] {
                                        touched.push(w as u32);
                                    }
                                    bits[w] |= bit;
                                }
                            }
                        }
                    };
                    if rest[0] == b' ' && !space_at_tag_end {
                        visit(&space_len1);
                        if let Some(&b1) = rest.get(1) {
                            visit(&space_by_second[usize::from(b1)]);
                        }
                    } else {
                        visit(&by_first[usize::from(rest[0])]);
                    }
                }
            }
            let check_forced =
                kind == 2 && !closes.is_empty() && opens.iter().any(|tag| tag.starts_with(prefix));
            let row = if invisible_sparse.len() + touched.len() <= sparse_limit {
                touched.sort_unstable();
                let mut entries: Vec<(u32, u32)> =
                    Vec::with_capacity(invisible_sparse.len() + touched.len());
                let (mut ii, mut ti) = (0usize, 0usize);
                while ii < invisible_sparse.len() || ti < touched.len() {
                    let w = match (invisible_sparse.get(ii), touched.get(ti)) {
                        (Some(&a), Some(&b)) if a < b => {
                            ii += 1;
                            a
                        }
                        (Some(&a), Some(&b)) if b < a => {
                            ti += 1;
                            b
                        }
                        (Some(&a), Some(_)) => {
                            ii += 1;
                            ti += 1;
                            a
                        }
                        (Some(&a), None) => {
                            ii += 1;
                            a
                        }
                        (None, Some(&b)) => {
                            ti += 1;
                            b
                        }
                        (None, None) => break,
                    };
                    let val = bits[w as usize];
                    if val != 0 {
                        entries.push((w, val));
                    }
                }
                if check_forced
                    && entries
                        .iter()
                        .any(|&(w, val)| val & !invoke_tails[0][w as usize] != 0)
                {
                    let forced: Box<[(u32, u32)]> = entries
                        .iter()
                        .filter_map(|&(w, val)| {
                            let masked = val & invoke_tails[0][w as usize];
                            (masked != 0).then_some((w, masked))
                        })
                        .collect();
                    forced_fragments.insert(prefix, GapRow::Sparse(forced));
                }
                GapRow::Sparse(entries.into_boxed_slice())
            } else {
                let row = GapRow::compile(&bits);
                // A single piece can finish the keyword, attributes and header.
                // Compile the forced override before reusing the scratch bitmap.
                if check_forced && bits.iter().zip(&invoke_tails[0]).any(|(r, t)| r & !t != 0) {
                    let mut forced_bits = bits.clone();
                    simd::bitmask_and_in_place(&mut forced_bits, &invoke_tails[0]);
                    forced_fragments.insert(prefix, GapRow::compile(&forced_bits));
                }
                row
            };
            for &w in &touched {
                bits[w as usize] = invisible[w as usize];
            }
            touched.clear();
            row
        };
        // After `<` the first invoke needs an opener, never a closing slash.
        let first_invoke_lt = compile_partial(2, "<", DSML_INVOKE_OPEN, &[]);
        let partial = std::array::from_fn(|kind| {
            let mut rows = fast_map_new();
            let (opens, closes) = if kind == 2 {
                (DSML_INVOKE_OPEN, DSML_OUTER_CLOSE)
            } else {
                (DSML_PARAMETER_OPEN, DSML_INVOKE_CLOSE)
            };
            for &tag in opens.iter().chain(closes) {
                for (at, _) in tag.char_indices().skip(1) {
                    let prefix = &tag[..at];
                    rows.entry(prefix)
                        .or_insert_with(|| compile_partial(kind, prefix, opens, closes));
                }
            }
            rows
        });
        // After the last allowed invoke, the slash following `<` is plain;
        // the next byte starts the added DSML marker. A tokenizer with only
        // a combined `</` has no such continuation: keep recovery available.
        bits.copy_from_slice(invisible);
        let mut can_close = false;
        for &(bytes, id, added) in &by_first[usize::from(b'/')] {
            if !added && bytes == b"/" {
                allow(&mut bits, id);
                can_close = true;
            }
        }
        let max_partial_len = partial
            .iter()
            .flat_map(|m| m.keys().map(|k| k.len()))
            .max()
            .unwrap_or(0);
        Self {
            empty: empty.compile(),
            pending,
            first_invoke_lt,
            final_invoke_lt: can_close.then(|| GapRow::compile(&bits)),
            invoke_tails: invoke_tails.map(|bits| GapRow::compile_veto(&bits)),
            empty_call_ends,
            forced_fragments,
            partial,
            max_partial_len,
        }
    }

    pub(super) fn veto_empty_calls(
        &self,
        parser: &NativeParser,
        tok: &Tokenizer,
        tail: &[u8],
        row: &mut [u32],
    ) {
        if parser.mode != Mode::DsmlOuter
            || parser.config.schemas.is_none()
            || (!parser.config.allow_parallel && !parser.calls.is_empty())
            || !parser.buf.starts_with("<｜DSML｜")
        {
            return;
        }
        let mut joined = Vec::new();
        for &tag in DSML_INVOKE_OPEN {
            let (attrs, keyword) = if let Some(attrs) = parser.buf.strip_prefix(tag) {
                if !marker_matches(&parser.kinds, 0, tag) {
                    continue;
                }
                (attrs, "")
            } else if partial_marker_fits(&parser.kinds, &parser.buf, 0, tag) {
                ("", &tag[parser.buf.len()..])
            } else {
                continue;
            };
            let mut quote = 0;
            for b in attrs.bytes() {
                tag_byte_closes(&mut quote, b);
            }
            let index = match quote {
                b'\'' => 1,
                b'"' => 2,
                _ => 0,
            };
            for &(id, end) in &self.empty_call_ends[index] {
                let word = &mut row[id as usize / 32];
                let bit = 1 << (id % 32);
                if *word & bit == 0 {
                    continue;
                }
                let prefix = &tok.token_bytes_slice(id).unwrap()[..end];
                let bytes = sampling_mask::header_bytes(prefix, false, tail, &mut joined);
                if let Some(right) = bytes.strip_prefix(keyword.as_bytes()) {
                    if dsml_candidates::invoke_needs_argument(attrs, right, &parser.config) {
                        *word &= !bit;
                    }
                }
            }
        }
    }

    pub(super) fn row(&self, parser: &NativeParser, tail: &[u8]) -> Option<&GapRow> {
        let kind = match parser.mode {
            Mode::DsmlInvoke => usize::from(parser.dsml_bare_invoke),
            Mode::DsmlOuter if parser.dsml_frame_open() => 2,
            _ => return None,
        };
        let first_invoke = kind == 2 && parser.dsml_invokes == 0;
        // A missing parameter and a forced first invoke share the same gap
        // until `<` is followed by its added marker rather than a slash.
        let open_only = first_invoke
            || (kind != 2
                && (parser.buf.is_empty() || (&*parser.buf == "<" && tail.is_empty()))
                && missing_required_key(parser, None));
        if parser.buf.is_empty() {
            return if tail.is_empty() {
                Some(self.empty.row(open_only))
            } else {
                SPACE_TAILS
                    .iter()
                    .position(|&t| t == tail)
                    .map(|i| self.pending[i].row(open_only))
            };
        }
        // Only a forced first call is unambiguously structural before the
        // tool name is known. An undeclared auto invoke may become verbatim
        // text; a parameter-header tail is a value, not an inter-tag gap.
        if first_invoke
            && (parser.config.require_call
                || parser.config.selected_tool.is_some()
                || parser.config.enforce_declared_tools)
        {
            if let Some(attrs) = DSML_INVOKE_OPEN
                .iter()
                .find_map(|p| parser.buf.strip_prefix(*p))
            {
                let mut quote = 0;
                for b in attrs.bytes() {
                    tag_byte_closes(&mut quote, b);
                }
                let index = match quote {
                    b'\'' => 1,
                    b'"' => 2,
                    _ => 0,
                };
                return Some(&self.invoke_tails[index]);
            }
            if let Some(row) = self.forced_fragments.get(&*parser.buf) {
                return Some(row);
            }
        }
        if kind == 2
            && !first_invoke
            && !parser.config.allow_parallel
            && (parser.config.require_call
                || parser.config.selected_tool.is_some()
                || parser.config.enforce_declared_tools)
            && &*parser.buf == "<"
            && tail.is_empty()
        {
            if let Some(row) = &self.final_invoke_lt {
                return Some(row);
            }
        }
        if parser.buf.len() > self.max_partial_len {
            return None;
        }
        let fragment = self.partial[kind].get(&*parser.buf)?;
        if open_only {
            if !tail.is_empty() || parser.buf.starts_with("</") {
                // A prefix supplied outside masked sampling is already
                // impossible. Preserve parser recovery rather than issue an
                // empty distribution on tokenizers with no invisible IDs.
                return None;
            }
            if &*parser.buf == "<" {
                return Some(&self.first_invoke_lt);
            }
        }
        Some(fragment)
    }
}

/// Direct requirements of the active object schema, not nested or alternative
/// schemas. During value lookahead the parser has not inserted `pending` yet.
pub(super) fn missing_required_key(parser: &NativeParser, pending: Option<&str>) -> bool {
    let Some(call) = parser.calls.last() else {
        return false;
    };
    let Some(schema) = parser
        .config
        .schemas
        .as_ref()
        .and_then(|s| s.get(&call.name))
    else {
        return false;
    };
    missing_object_key(schema, Some(&call.args), pending)
}

pub(super) fn missing_object_key(
    schema: &Value,
    args: Option<&Map<String, Value>>,
    pending: Option<&str>,
) -> bool {
    if schema.get("$ref").is_some() || schema.get("type").and_then(Value::as_str) != Some("object")
    {
        return false;
    }
    if let Some(minimum) = schema.get("minProperties").and_then(Value::as_u64) {
        let committed = args.map_or(0, Map::len) as u64;
        if minimum > committed {
            // The held parameter close can contribute at most one new key.
            let enough = minimum - committed == 1
                && pending.is_some_and(|key| args.is_none_or(|a| !a.contains_key(key)));
            if !enough {
                return true;
            }
        }
    }
    schema
        .get("required")
        .and_then(Value::as_array)
        .is_some_and(|keys| {
            keys.iter().filter_map(Value::as_str).any(|key| {
                !key.is_empty() && pending != Some(key) && args.is_none_or(|a| !a.contains_key(key))
            })
        })
}
