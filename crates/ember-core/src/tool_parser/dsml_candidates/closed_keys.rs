//! Constrain forced invoke names and closed-schema parameter names (quoted
//! or bare) while a legal suffix is still reachable.

use super::simd;
use super::*;
use crate::Tokenizer;
use std::cell::RefCell;

pub(in crate::tool_parser) struct ClosedKeys<'a> {
    names: Names<'a>,
    header: Header<'a>,
}

#[derive(Clone, Copy)]
enum Names<'a> {
    Tools(&'a [String]),
    Parameters {
        properties: &'a Map<String, Value>,
        previous: &'a Map<String, Value>,
        pending: Option<&'a str>,
    },
}

#[derive(Clone, Copy)]
pub(super) enum Header<'a> {
    Opener(&'a [u8], &'static [&'static str]),
    Attributes { tail: &'a str, quote: u8 },
    BeforeValue,
    Name { typed: &'a str, quote: Option<u8> },
}

impl<'a> ClosedKeys<'a> {
    #[inline]
    pub(super) fn for_parameter(
        properties: &'a Map<String, Value>,
        previous: &'a Map<String, Value>,
        pending: Option<&'a str>,
        header: Header<'a>,
    ) -> Self {
        Self {
            names: Names::Parameters {
                properties,
                previous,
                pending,
            },
            header,
        }
    }

    #[inline]
    pub(super) fn for_parameter_opener(
        properties: &'a Map<String, Value>,
        previous: &'a Map<String, Value>,
        pending: Option<&'a str>,
        held: &'a [u8],
    ) -> Self {
        Self::for_parameter(
            properties,
            previous,
            pending,
            Header::Opener(held, DSML_PARAMETER_OPEN),
        )
    }

    pub(in crate::tool_parser) fn new(parser: &'a NativeParser) -> Option<Self> {
        let (names, offset, openers) = if parser.mode == Mode::DsmlOuter {
            // Plain auto can publish an undeclared invoke as text unless
            // `enforce_declared_tools` (`allowed_tools`) narrows the callable
            // set without rewriting the prompt. After a first nonparallel call
            // the parser can discard the next one.
            if (parser.config.selected_tool.is_none()
                && !parser.config.require_call
                && !parser.config.enforce_declared_tools)
                || !parser.dsml_frame_open()
                || (!parser.config.allow_parallel && !parser.calls.is_empty())
                || !parser.buf.starts_with("<｜DSML｜")
            {
                return None;
            }
            let tools = if let Some(selected) = &parser.config.selected_tool {
                std::slice::from_ref(selected)
            } else {
                parser.config.declared_tools.as_deref()?
            };
            (Names::Tools(tools), 0, DSML_INVOKE_OPEN)
        } else {
            let schemas = parser.config.schemas.as_ref()?;
            let offset = parser.sibling_header()?;
            let call = parser.calls.last()?;
            let schema = schemas.get(&call.name)?;
            if schema.get("additionalProperties") != Some(&Value::Bool(false))
                || schema.get("patternProperties").is_some()
                || schema.get("$ref").is_some()
            {
                return None;
            }
            let names = Names::Parameters {
                properties: schema.get("properties")?.as_object()?,
                previous: &call.args,
                pending: (parser.mode == Mode::DsmlValue).then_some(parser.key.as_str()),
            };
            (names, offset, DSML_PARAMETER_OPEN)
        };
        let held = &parser.buf[offset..];
        let kinds = &parser.kinds[offset..];
        let mut header = None;
        for &opener in openers {
            if let Some(raw_attrs) = held.strip_prefix(opener) {
                if !marker_matches(kinds, 0, opener) {
                    continue;
                }
                let mut attrs = raw_attrs;
                while let Some(attr) = AttrText(attrs, "").attribute(false) {
                    if attr.key.equals("name") {
                        if attr.complete {
                            return None;
                        }
                        if attr.quote.is_some() || !attr.value.is_empty() {
                            // A '<' already in an unquoted name may belong to
                            // the recovered parameter close, not to the key.
                            if matches!(names, Names::Parameters { .. })
                                && attr.quote.is_none()
                                && attr.value.0.contains('<')
                            {
                                return None;
                            }
                            header = Some(Header::Name {
                                typed: attr.value.0,
                                quote: attr.quote,
                            });
                        } else {
                            header = Some(Header::BeforeValue);
                        }
                        break;
                    }
                    if !attr.complete {
                        break;
                    }
                    attrs = attr.rest.0;
                }
                header.get_or_insert_with(|| {
                    // Attribute parsing splits bare values at whitespace. The
                    // tag-end scanner also sees quotes inside those values.
                    // Carry that scanner state across the skipped prefix.
                    let mut quote = 0;
                    for b in raw_attrs[..raw_attrs.len() - attrs.len()].bytes() {
                        tag_byte_closes(&mut quote, b);
                    }
                    Header::Attributes { tail: attrs, quote }
                });
                break;
            } else if partial_marker_fits(kinds, held, 0, opener) {
                // Both keyword spellings may still fit just after the added
                // marker. Keep the held bytes so the candidate selects one.
                header = Some(Header::Opener(held.as_bytes(), openers));
            }
        }
        Some(Self {
            names,
            header: header?,
        })
    }

    fn raw_keys(&self) -> impl Iterator<Item = &str> {
        let (tools, params) = match self.names {
            Names::Tools(tools) => (tools, None),
            Names::Parameters {
                properties,
                previous,
                pending,
            } => (&[][..], Some((properties, previous, pending))),
        };
        tools
            .iter()
            .chain(
                params
                    .into_iter()
                    .flat_map(|(properties, previous, pending)| {
                        let has_prev = !previous.is_empty();
                        properties.keys().filter(move |k| {
                            pending != Some(k.as_str()) && (!has_prev || !previous.contains_key(*k))
                        })
                    }),
            )
            .map(String::as_str)
            .filter(|key| !key.is_empty())
    }

    fn keys(&self, quote: Option<u8>) -> impl Iterator<Item = &str> {
        self.raw_keys().filter(move |key| match quote {
            Some(q) => !key.as_bytes().contains(&q),
            // Embedded quotes, '<', '=' and even '>' can be
            // data. Only the first quote selects quoted parsing.
            None => {
                let bytes = key.as_bytes();
                !matches!(bytes[0], b'\'' | b'"')
                    && if key.is_ascii() {
                        !bytes
                            .iter()
                            .any(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c))
                    } else {
                        !key.contains(char::is_whitespace)
                    }
            }
        })
    }

    fn recovers_parameter_close(&self) -> bool {
        matches!(self.names, Names::Parameters { .. })
    }

    fn key_continues(
        &self,
        typed: &str,
        quote: Option<u8>,
        // First scalar of the candidate, if split across decoder pieces.
        head: &[u8],
        piece: &[u8],
        added: bool,
    ) -> bool {
        let mut reachable = false;
        for rest in self.keys(quote).filter_map(|k| k.strip_prefix(typed)) {
            reachable = true;
            if rest.contains('\u{fffd}') {
                return true;
            }
            let Some(rest) = rest.as_bytes().strip_prefix(head) else {
                continue;
            };
            if rest.starts_with(piece)
                || piece
                    .strip_prefix(rest)
                    .is_some_and(|s| name_end(s, quote, !added && self.recovers_parameter_close()))
            {
                return true;
            }
        }
        !reachable
    }

    pub(in crate::tool_parser) fn allows(&self, piece: &[u8], added: bool) -> bool {
        let (left, right, mut quote) = match self.header {
            Header::Name { typed, quote } => {
                return self.key_continues(typed, quote, &[], piece, added);
            }
            Header::BeforeValue => {
                return match value_start(piece) {
                    Some((quote, rest)) => self.key_continues("", quote, &[], rest, added),
                    None => true,
                };
            }
            Header::Attributes { tail, quote } => (tail, piece, quote),
            Header::Opener(held, openers) => {
                let Some(attrs) = openers
                    .iter()
                    .find_map(|tag| piece.strip_prefix(tag.as_bytes().strip_prefix(held)?))
                else {
                    return true;
                };
                if added {
                    return true;
                }
                ("", attrs, 0)
            }
        };
        // Before the name assignment, its '=' must be in this piece.
        if !right.contains(&b'=') {
            return true;
        }
        let (text, tail) = match std::str::from_utf8(right) {
            Ok(s) => (s, &[][..]),
            Err(e) if e.error_len().is_none() => (
                std::str::from_utf8(&right[..e.valid_up_to()]).unwrap(),
                &right[e.valid_up_to()..],
            ),
            Err(_) => return true,
        };
        let source = AttrText(left, text);
        let end = left
            .bytes()
            .chain(text.bytes())
            .position(|b| tag_byte_closes(&mut quote, b));
        let mut attrs = end.map_or(source, |i| source.split_at(i).0);
        while let Some(attr) = attrs.attribute(end.is_some()) {
            if attr.key.equals("name") {
                if attr.quote.is_none() && attr.value.is_empty() && !tail.is_empty() {
                    // The byte after `=` might start Unicode whitespace.
                    return true;
                }
                let mut reachable = false;
                for key in self.keys(attr.quote) {
                    reachable = true;
                    if key.contains('\u{fffd}') {
                        return true;
                    }
                    if self.recovers_parameter_close()
                        && attr.quote.is_none()
                        && !attr.complete
                        && !added
                        && tail.is_empty()
                    {
                        // A missing '>' may be recovered by a plain '<' or
                        // '</' followed by an authentic added DSML marker.
                        if let Some(suffix) = attr.value.1.strip_prefix(key) {
                            if matches!(suffix, "<" | "</") {
                                return true;
                            }
                        }
                    }
                    if let Some(rest) = key
                        .strip_prefix(attr.value.0)
                        .and_then(|s| s.strip_prefix(attr.value.1))
                    {
                        if if attr.complete {
                            rest.is_empty()
                        } else {
                            rest.as_bytes().starts_with(tail)
                                || (attr.quote.is_none() && rest.is_empty() && !tail.is_empty())
                        } {
                            return true;
                        }
                    }
                }
                return !reachable;
            }
            if !attr.complete {
                break;
            }
            attrs = attr.rest;
        }
        true
    }
}

fn name_end(suffix: &[u8], quote: Option<u8>, recover_close: bool) -> bool {
    if let Some(q) = quote {
        return suffix.first() == Some(&q);
    }
    let Some(&first) = suffix.first() else {
        return false;
    };
    if first.is_ascii() {
        first == b'>'
            || char::from(first).is_whitespace()
            || (recover_close && matches!(suffix, b"<" | b"</"))
    } else {
        // The first scalar alone decides whitespace. A partial scalar might
        // yet be whitespace, regardless of where the byte tokenizer cut it.
        let width = first.leading_ones() as usize;
        (2..=4).contains(&width)
            && (suffix.len() < width
                || std::str::from_utf8(&suffix[..width])
                    .is_ok_and(|s| s.starts_with(char::is_whitespace)))
    }
}

// Publication trims Unicode whitespace after `=` before deciding whether
// the value is quoted. Only classify a bare start once its first scalar is
// decoded; keep subsequent bytes (including partial UTF-8) for prefix matching.
fn value_start(piece: &[u8]) -> Option<(Option<u8>, &[u8])> {
    let &b0 = piece.first()?;
    if b0 < 0x80 && !matches!(b0, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
        return if matches!(b0, b'\'' | b'"') {
            Some((Some(b0), &piece[1..]))
        } else {
            Some((None, piece))
        };
    }
    let text = match std::str::from_utf8(piece) {
        Ok(s) => s,
        Err(e) => std::str::from_utf8(&piece[..e.valid_up_to()]).ok()?,
    };
    let trimmed = text.trim_start();
    let &first = trimmed.as_bytes().first()?;
    let offset = text.len() - trimmed.len();
    if matches!(first, b'\'' | b'"') {
        Some((Some(first), &piece[offset + 1..]))
    } else {
        Some((None, &piece[offset..]))
    }
}

pub(in crate::tool_parser) const FLAG_ADDED: u16 = 1 << 0;
pub(in crate::tool_parser) const FLAG_HAS_GT: u16 = 1 << 1;
pub(in crate::tool_parser) const FLAG_HAS_EQ: u16 = 1 << 2;
pub(in crate::tool_parser) const FLAG_TERMINATOR: u16 = 1 << 3;

/// Compact sorted vocabulary entry storing bytes `1..=8` big-endian inline
/// (byte `0` is implied by `KeyIndex::first_byte`), eliminating indirect
/// `Tokenizer::token_bytes_slice` pointer chases during key prefix search.
#[derive(Clone, Copy)]
pub(in crate::tool_parser) struct SortedKey {
    tail8: u64,
    pub(in crate::tool_parser) id: u32,
    len: u16,
    pub(in crate::tool_parser) flags: u16,
}

#[inline]
pub(in crate::tool_parser) fn make_sorted_key(bytes: &[u8], id: u32, flags: u16) -> SortedKey {
    SortedKey {
        tail8: pack_tail8(bytes),
        id,
        len: bytes.len().min(u16::MAX as usize) as u16,
        flags,
    }
}

pub(in crate::tool_parser) type ValueStart<'a> = Option<(Option<u8>, &'a [u8])>;

/// Classify a non-empty token for `KeyIndex`: returns `(value_start(bytes), name_end(bytes, None, false))`.
#[inline]
pub(in crate::tool_parser) fn classify_key_token(bytes: &[u8]) -> (ValueStart<'_>, bool) {
    let b0 = bytes[0];
    if b0 < 0x80
        && !matches!(
            b0,
            b'\'' | b'"' | b'>' | b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c
        )
    {
        return (Some((None, bytes)), false);
    }
    (value_start(bytes), name_end(bytes, None, false))
}

#[inline]
fn pack_tail8(bytes: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    let tail = &bytes[1..bytes.len().min(9)];
    buf[..tail.len()].copy_from_slice(tail);
    u64::from_be_bytes(buf)
}

#[inline]
fn pack_head8(bytes: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    let head = &bytes[..bytes.len().min(8)];
    buf[..head.len()].copy_from_slice(head);
    u64::from_be_bytes(buf)
}

#[inline]
fn key_len_eq(entry: SortedKey, len: usize, tok: &Tokenizer) -> bool {
    if entry.len == u16::MAX {
        tok.token_bytes_slice(entry.id).unwrap().len() == len
    } else {
        usize::from(entry.len) == len
    }
}

/// Compact sorted suffix entry (used for whitespace-prefixed bare starts
/// `spaced_bare` and quote-prefixed starts `opening`) storing suffix bytes
/// `1..=8` big-endian inline (byte `0` is implied by the first-byte table).
#[derive(Clone, Copy)]
pub(in crate::tool_parser) struct SortedSuffix {
    tail8: u64,
    id: u32,
    offset: u16,
    rest_len: u16,
}

#[inline]
fn suffix_bytes(tok: &Tokenizer, entry: SortedSuffix) -> &[u8] {
    &tok.token_bytes_slice(entry.id).unwrap()[usize::from(entry.offset)..]
}

#[inline]
fn suffix_len_eq(entry: SortedSuffix, len: usize, tok: &Tokenizer) -> bool {
    if entry.rest_len == u16::MAX {
        suffix_bytes(tok, entry).len() == len
    } else {
        usize::from(entry.rest_len) == len
    }
}

/// Pre-parsed `name=` assignment token starting with optional whitespace and
/// `'='`, sorted by its attribute value bytes inside each quote bucket.
#[derive(Clone, Copy)]
struct SortedAssign {
    val_head8: u64,
    id: u32,
    val_start: u16,
    val_len: u16,
    complete: bool,
    added: bool,
}

#[inline]
fn assign_val(tok: &Tokenizer, entry: SortedAssign) -> &[u8] {
    let bytes = tok.token_bytes_slice(entry.id).unwrap();
    let start = usize::from(entry.val_start);
    &bytes[start..start + usize::from(entry.val_len)]
}

/// Result of [`KeyIndex::intersect`] / [`KeyIndex::intersect_fresh`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::tool_parser) enum KeyIntersect {
    /// Standard dense or non-narrowing intersection; run normal downstream vetoes.
    Normal,
    /// `row` was narrowed to `invisible` plus the deduplicated non-invisible
    /// `(id, flags)` entries written to `surviving`.
    Sparse {
        /// True when `ClosedKeys` excluded empty/repeated/pending parameter keys.
        excludes_repeats: bool,
    },
    /// Exact quoted parameter-name match (`rest == ""`, `quote == Some(q)`):
    /// `row` has already been intersected with `closing_quote_allowed[q_idx]`
    /// (which pre-applies `HeaderProbe::invoke(" name='_")` / `" name=\"_"`).
    /// Caller only needs to clear `stop_ids` and, for non-string schemas,
    /// check `closing_quote_literal_vetoes[q_idx]`.
    ExactQuotedClose { quote_idx: usize },
}

pub(in crate::tool_parser) struct KeyIndex {
    sorted: Vec<SortedKey>,
    // Offsets into `sorted` by first rendered byte, with an end sentinel.
    first_byte: [usize; 257],
    // Subsequence of `sorted` containing '=' (in the same byte order).
    assignments: Vec<u32>,
    assignments_first_byte: [usize; 257],
    // Before `=` only: bare, single-quoted, double-quoted candidate starts,
    // sorted by their parsed attribute value bytes.
    assignment_prefixes: [Vec<SortedAssign>; 3],
    // First-byte slice offsets into `assignment_prefixes[b]` (`u16` suffices
    // because DSV41 has <= 250 `=` tokens; falls back cleanly if > u16::MAX).
    assign_first_byte: [Option<[u16; 257]>; 3],
    // Sparse masks clearing every token in `assignment_prefixes[b]` plus
    // complete empty `=` assignments (`=>`, `=""`, `=''`) in bucket `b`.
    deny_assignment_prefixes: [Box<[(u32, u32)]>; 3],
    // True when `deny_assignment_prefixes[b]` has any tokens to clear.
    has_assign_denies: [bool; 3],
    other_assignments: Vec<u32>,
    // Precomputed sparse masks of `invisible` union all tokens starting with
    // `'` (0) or `"` (1) allowed by `HeaderProbe::invoke(" name='_")` / `_`.
    closing_quote_allowed: [Box<[(u32, u32)]>; 2],
    // Tokens in `closing_quote_allowed[q]` that also contain `string` + `true`
    // + `>` and therefore need a schema check on non-string properties.
    closing_quote_literal_vetoes: [Box<[u32]>; 2],
    // Opening-quote tokens (`'` = 0, `"` = 1) with non-empty suffix after the
    // quote, sorted by suffix bytes with inline `tail8` and first-byte offsets.
    opening_sorted: [Vec<SortedSuffix>; 2],
    opening_first_byte: [[usize; 257]; 2],
    opening_overflow: [Vec<(u32, usize)>; 2],
    // Sparse `(word, mask)` covering all tokens in `opening[q_idx]` for
    // unrestricted (empty or U+FFFD) quote key sets.
    opening_all_sparse: [Box<[(u32, u32)]>; 2],
    // Whitespace-prefixed bare starts, sorted by suffix bytes after whitespace
    // with inline `tail8` and first-byte offsets.
    spaced_bare: Vec<SortedSuffix>,
    spaced_first_byte: [usize; 257],
    spaced_overflow: Vec<(u32, usize)>,
    invisible: Vec<u32>,
    invisible_sparse: Box<[(u32, u32)]>,
    // `invisible` union whitespace-only / incomplete-UTF-8 / standalone-quote
    // tokens (excludes non-empty `opening[0/1]`, which are added selectively).
    before_value_base: Vec<u32>,
    bare_ends: Vec<u32>,
    // Precomputed `invisible | bare_ends` for single-pass bare-exact-name rows.
    invisible_or_bare_ends: Vec<u32>,
    // Plain `<` and `</` may introduce a recovered parameter close, never an invoke close.
    recovery_ends: Vec<u32>,
}

struct NameScratch {
    /// Always all-zero outside an active sparse `intersect_name` call.
    bits: Vec<u32>,
    touched: Vec<u32>,
    saved: Vec<(u32, u32)>,
}

impl NameScratch {
    const fn new() -> Self {
        Self {
            bits: Vec::new(),
            touched: Vec::new(),
            saved: Vec::new(),
        }
    }

    #[inline]
    fn ensure_words(&mut self, words: usize) {
        if self.bits.len() < words {
            self.bits.resize(words, 0);
        }
    }
}

// Each worker intersects a row before returning it. Reuse this scratch across
// requests; the shared vocabulary index contains no request-specific state.
thread_local! {
    static ALLOWED: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    static NAME_SCRATCH: RefCell<NameScratch> = const { RefCell::new(NameScratch::new()) };
}

pub(in crate::tool_parser) type SpacedEntry<'a> = (&'a [u8], (u32, usize));
pub(in crate::tool_parser) type SpacedBucketDone = (Vec<SortedSuffix>, Vec<(u32, usize)>);

/// Intermediate first-byte-bucketed scan produced by [`KeyIndex::scan`], so
/// `DsmlMaskVocabulary::new` can sort `KeyIndex` buckets and `terminators`
/// buckets concurrently in one LPT work-stealing `std::thread::scope`.
pub(in crate::tool_parser) struct ScannedKeyIndex<'a> {
    pub(in crate::tool_parser) sorted_buckets: [Vec<(SortedKey, &'a [u8])>; 256],
    pub(in crate::tool_parser) spaced_buckets: [Vec<SpacedEntry<'a>>; 256],
    pub(in crate::tool_parser) first_byte: [usize; 257],
    pub(in crate::tool_parser) opening: [Vec<(u32, usize)>; 2],
    pub(in crate::tool_parser) invisible: Vec<u32>,
    pub(in crate::tool_parser) before_value_base: Vec<u32>,
    pub(in crate::tool_parser) bare_ends: Vec<u32>,
    pub(in crate::tool_parser) recovery_ends: Vec<u32>,
}

/// Per-bucket assignment metadata extracted in parallel immediately after each
/// first-byte bucket of `sorted_buckets` is sorted.
pub(in crate::tool_parser) struct BucketAssignments {
    sorted_keys: Vec<SortedKey>,
    pub(in crate::tool_parser) terminators: Vec<u32>,
    assignments: Vec<u32>,
    assignment_prefixes: [Vec<SortedAssign>; 3],
    empty_assignments: [Vec<u32>; 3],
    other_assignments: Vec<u32>,
}

pub(in crate::tool_parser) fn merge_bucket_assignments(
    parts: Vec<BucketAssignments>,
) -> BucketAssignments {
    let total_keys: usize = parts.iter().map(|p| p.sorted_keys.len()).sum();
    let total_terms: usize = parts.iter().map(|p| p.terminators.len()).sum();
    let total_assigns: usize = parts.iter().map(|p| p.assignments.len()).sum();
    let mut sorted_keys = Vec::with_capacity(total_keys);
    let mut terminators = Vec::with_capacity(total_terms);
    let mut assignments = Vec::with_capacity(total_assigns);
    let mut assignment_prefixes: [Vec<SortedAssign>; 3] = Default::default();
    let mut empty_assignments: [Vec<u32>; 3] = Default::default();
    let mut other_assignments = Vec::new();
    for p in parts {
        sorted_keys.extend_from_slice(&p.sorted_keys);
        terminators.extend_from_slice(&p.terminators);
        assignments.extend_from_slice(&p.assignments);
        for (dst, src) in assignment_prefixes.iter_mut().zip(p.assignment_prefixes) {
            dst.extend(src);
        }
        for (dst, src) in empty_assignments.iter_mut().zip(p.empty_assignments) {
            dst.extend(src);
        }
        other_assignments.extend_from_slice(&p.other_assignments);
    }
    BucketAssignments {
        sorted_keys,
        terminators,
        assignments,
        assignment_prefixes,
        empty_assignments,
        other_assignments,
    }
}

pub(in crate::tool_parser) fn sort_key_bucket(
    mut keyed: Vec<(SortedKey, &[u8])>,
) -> BucketAssignments {
    keyed.sort_unstable_by(|a, b| {
        a.0.tail8
            .cmp(&b.0.tail8)
            .then_with(|| a.1.cmp(b.1))
            .then_with(|| a.0.id.cmp(&b.0.id))
    });
    let mut sorted_keys = Vec::with_capacity(keyed.len());
    let mut terminators = Vec::new();
    let mut assignments = Vec::new();
    let mut assignment_prefixes: [Vec<SortedAssign>; 3] = Default::default();
    let mut empty_assignments: [Vec<u32>; 3] = Default::default();
    let mut other_assignments = Vec::new();
    for (entry, bytes) in keyed {
        let id = entry.id;
        sorted_keys.push(entry);
        if (entry.flags & FLAG_TERMINATOR) != 0 {
            terminators.push(id);
        }
        if (entry.flags & FLAG_HAS_EQ) == 0 {
            continue;
        }
        assignments.push(id);
        let Ok(text) = std::str::from_utf8(bytes) else {
            other_assignments.push(id);
            continue;
        };
        if !text.trim_start().starts_with('=') {
            // The first assignment extends `name` to a different key;
            // any later `name` key must be entirely in this piece.
            if text.contains("name") {
                other_assignments.push(id);
            }
            continue;
        }
        let mut q = 0u8;
        let end = text.bytes().position(|b| tag_byte_closes(&mut q, b));
        let slice = &text[..end.unwrap_or(text.len())];
        if let Some(attr) = AttrText(" name", slice).attribute(end.is_some()) {
            if attr.key.equals("name") && attr.value.0.is_empty() {
                let bucket_idx = match attr.quote {
                    None => 0,
                    Some(b'\'') => 1,
                    Some(b'"') => 2,
                    _ => {
                        other_assignments.push(id);
                        continue;
                    }
                };
                if attr.value.1.is_empty() {
                    // An incomplete empty value (`=`, `="`, `='`, `= `) is a
                    // prefix of every non-empty key and therefore always
                    // allowed; a complete empty value (`=>`, `=""`, `=''`)
                    // never matches any non-empty key and is vetoed whenever
                    // the bucket has a reachable replacement-free key.
                    if attr.complete {
                        empty_assignments[bucket_idx].push(id);
                    }
                    continue;
                }
                let val_str = attr.value.1;
                let offset = val_str.as_ptr() as usize - text.as_ptr() as usize;
                if let (Ok(val_start), Ok(val_len)) =
                    (u16::try_from(offset), u16::try_from(val_str.len()))
                {
                    assignment_prefixes[bucket_idx].push(SortedAssign {
                        val_head8: pack_head8(val_str.as_bytes()),
                        id,
                        val_start,
                        val_len,
                        complete: attr.complete,
                        added: (entry.flags & FLAG_ADDED) != 0,
                    });
                    continue;
                }
            }
        }
        other_assignments.push(id);
    }
    BucketAssignments {
        sorted_keys,
        terminators,
        assignments,
        assignment_prefixes,
        empty_assignments,
        other_assignments,
    }
}

pub(in crate::tool_parser) fn sort_spaced_bucket(bucket: Vec<SpacedEntry<'_>>) -> SpacedBucketDone {
    let mut keyed: Vec<(SortedSuffix, &[u8])> = Vec::with_capacity(bucket.len());
    let mut overflow = Vec::new();
    for (rest, (id, offset)) in bucket {
        if let Ok(off) = u16::try_from(offset) {
            keyed.push((
                SortedSuffix {
                    tail8: pack_tail8(rest),
                    id,
                    offset: off,
                    rest_len: rest.len().min(u16::MAX as usize) as u16,
                },
                rest,
            ));
        } else {
            overflow.push((id, offset));
        }
    }
    keyed.sort_unstable_by(|a, b| {
        a.0.tail8
            .cmp(&b.0.tail8)
            .then_with(|| a.1.cmp(b.1))
            .then_with(|| a.0.id.cmp(&b.0.id))
            .then_with(|| a.0.offset.cmp(&b.0.offset))
    });
    (keyed.into_iter().map(|(e, _)| e).collect(), overflow)
}

#[inline(never)]
fn intersect_sparse_stack<const N: usize>(precomputed: &[(u32, u32)], row: &mut [u32]) {
    let mut saved = [(0u32, 0u32); N];
    for (slot, &(w, mask)) in saved.iter_mut().zip(precomputed.iter()) {
        *slot = (w, row[w as usize] & mask);
    }
    row.fill(0);
    for &(w, val) in &saved[..precomputed.len()] {
        row[w as usize] = val;
    }
}

impl KeyIndex {
    #[cfg(test)]
    pub(in crate::tool_parser) fn scan(tok: &Tokenizer) -> ScannedKeyIndex<'_> {
        let mut sorted_buckets: [Vec<(SortedKey, &[u8])>; 256] =
            std::array::from_fn(|_| Vec::new());
        let mut spaced_buckets: [Vec<SpacedEntry<'_>>; 256] = std::array::from_fn(|_| Vec::new());
        let mut opening: [Vec<_>; 2] = Default::default();
        let mut invisible = vec![0; tok.id_bound().div_ceil(32)];
        let mut before_value_base = vec![0; invisible.len()];
        let mut bare_ends = vec![0; invisible.len()];
        let mut recovery_ends = Vec::new();
        let mut first_byte = [0; 257];
        for id in 0..tok.id_space() {
            let Some(bytes) = tok.token_bytes_slice(id) else {
                continue;
            };
            if tok.is_special(id) || bytes.is_empty() {
                invisible[id as usize / 32] |= 1 << (id % 32);
                before_value_base[id as usize / 32] |= 1 << (id % 32);
            } else {
                let added = tok.is_added(id);
                let mut flags = u16::from(added) * FLAG_ADDED;
                for &b in bytes {
                    if b == b'>' {
                        flags |= FLAG_HAS_GT;
                    } else if b == b'=' {
                        flags |= FLAG_HAS_EQ;
                    }
                }
                let b0 = usize::from(bytes[0]);
                sorted_buckets[b0].push((make_sorted_key(bytes, id, flags), bytes));
                first_byte[1 + b0] += 1;
                let (start, is_bare_end) = classify_key_token(bytes);
                match start {
                    None | Some((Some(_), b"")) => {
                        before_value_base[id as usize / 32] |= 1 << (id % 32);
                    }
                    Some((None, rest)) if rest.len() < bytes.len() => {
                        spaced_buckets[usize::from(rest[0])]
                            .push((rest, (id, bytes.len() - rest.len())));
                    }
                    Some((Some(quote), rest)) => {
                        opening[usize::from(quote == b'"')].push((id, bytes.len() - rest.len()));
                    }
                    Some((None, _)) => {}
                }
                if is_bare_end {
                    bare_ends[id as usize / 32] |= 1 << (id % 32);
                } else if !added && matches!(bytes, b"<" | b"</") {
                    recovery_ends.push(id);
                }
            }
        }
        for i in 1..first_byte.len() {
            first_byte[i] += first_byte[i - 1];
        }
        ScannedKeyIndex {
            sorted_buckets,
            spaced_buckets,
            first_byte,
            opening,
            invisible,
            before_value_base,
            bare_ends,
            recovery_ends,
        }
    }

    pub(in crate::tool_parser) fn assemble(
        tok: &Tokenizer,
        scanned: ScannedKeyIndex<'_>,
        key_buckets: [Option<BucketAssignments>; 256],
        spaced_buckets: [Option<SpacedBucketDone>; 256],
    ) -> Self {
        let total_sorted = scanned.first_byte[256];
        let mut sorted = Vec::with_capacity(total_sorted);
        let total_assignments: usize = key_buckets
            .iter()
            .flatten()
            .map(|b| b.assignments.len())
            .sum();
        let mut assignments = Vec::with_capacity(total_assignments);
        let mut assignments_first_byte = [0usize; 257];
        let mut assignment_prefixes: [Vec<SortedAssign>; 3] = Default::default();
        let mut empty_assignments: [Vec<u32>; 3] = Default::default();
        let mut other_assignments = Vec::new();
        for (b, bucket) in key_buckets.into_iter().enumerate() {
            assignments_first_byte[b] = assignments.len();
            if let Some(bucket) = bucket {
                sorted.extend_from_slice(&bucket.sorted_keys);
                assignments.extend_from_slice(&bucket.assignments);
                for (dst, src) in assignment_prefixes
                    .iter_mut()
                    .zip(bucket.assignment_prefixes)
                {
                    dst.extend(src);
                }
                for (dst, src) in empty_assignments.iter_mut().zip(bucket.empty_assignments) {
                    dst.extend(src);
                }
                other_assignments.extend_from_slice(&bucket.other_assignments);
            }
        }
        assignments_first_byte[256] = assignments.len();
        let words = scanned.invisible.len();
        let mut assign_first_byte: [Option<[u16; 257]>; 3] = [None, None, None];
        let mut has_assign_denies = [false; 3];
        let deny_assignment_prefixes = std::array::from_fn(|b| {
            let bucket = &mut assignment_prefixes[b];
            bucket.sort_unstable_by(|a, b| {
                a.val_head8
                    .cmp(&b.val_head8)
                    .then_with(|| assign_val(tok, *a).cmp(assign_val(tok, *b)))
                    .then_with(|| a.complete.cmp(&b.complete))
                    .then_with(|| a.id.cmp(&b.id))
            });
            if bucket.len() <= usize::from(u16::MAX) {
                let mut offsets = [0u16; 257];
                for entry in bucket.iter() {
                    let b0 = ((entry.val_head8 >> 56) & 0xFF) as usize;
                    offsets[1 + b0] += 1;
                }
                for i in 1..offsets.len() {
                    offsets[i] += offsets[i - 1];
                }
                assign_first_byte[b] = Some(offsets);
            }
            let mut keep = vec![u32::MAX; words];
            for entry in bucket.iter() {
                keep[entry.id as usize / 32] &= !(1u32 << (entry.id % 32));
            }
            for &id in &empty_assignments[b] {
                keep[id as usize / 32] &= !(1u32 << (id % 32));
            }
            let sparse: Box<[(u32, u32)]> = keep
                .into_iter()
                .enumerate()
                .filter_map(|(i, w)| (w != u32::MAX).then_some((i as u32, w)))
                .collect();
            has_assign_denies[b] = !sparse.is_empty();
            sparse
        });
        let invisible_sparse: Box<[(u32, u32)]> = scanned
            .invisible
            .iter()
            .enumerate()
            .filter_map(|(i, &w)| (w != 0).then_some((i as u32, w)))
            .collect();
        let mut closing_quote_literal_vetoes: [Box<[u32]>; 2] = [Box::new([]), Box::new([])];
        let closing_quote_allowed = std::array::from_fn(|q_idx| {
            let (q, attrs) = if q_idx == 0 {
                (b'\'', " name='_")
            } else {
                (b'"', " name=\"_")
            };
            let probe = HeaderProbe::invoke(attrs).unwrap();
            let mut allowed = scanned.invisible.clone();
            let mut lit = Vec::new();
            let range = scanned.first_byte[usize::from(q)]..scanned.first_byte[usize::from(q) + 1];
            for &entry in &sorted[range] {
                let bytes = tok.token_bytes_slice(entry.id).unwrap();
                if probe.allows(bytes) {
                    allowed[entry.id as usize / 32] |= 1u32 << (entry.id % 32);
                    if (entry.flags & FLAG_HAS_GT) != 0
                        && bytes.windows(6).any(|w| w == b"string")
                        && bytes.windows(4).any(|w| w == b"true")
                    {
                        lit.push(entry.id);
                    }
                }
            }
            closing_quote_literal_vetoes[q_idx] = lit.into_boxed_slice();
            allowed
                .into_iter()
                .enumerate()
                .filter_map(|(i, w)| (w != 0).then_some((i as u32, w)))
                .collect::<Vec<_>>()
                .into_boxed_slice()
        });
        let total_spaced: usize = spaced_buckets.iter().flatten().map(|(v, _)| v.len()).sum();
        let mut spaced_bare = Vec::with_capacity(total_spaced);
        let mut spaced_first_byte = [0usize; 257];
        let mut spaced_overflow = Vec::new();
        for (b, bucket) in spaced_buckets.into_iter().enumerate() {
            spaced_first_byte[b] = spaced_bare.len();
            if let Some((sorted_part, overflow_part)) = bucket {
                spaced_bare.extend_from_slice(&sorted_part);
                spaced_overflow.extend_from_slice(&overflow_part);
            }
        }
        spaced_first_byte[256] = spaced_bare.len();

        let mut opening_sorted: [Vec<SortedSuffix>; 2] = Default::default();
        let mut opening_first_byte = [[0usize; 257]; 2];
        let mut opening_overflow: [Vec<(u32, usize)>; 2] = Default::default();
        let mut opening_all_sparse: [Box<[(u32, u32)]>; 2] = [Box::new([]), Box::new([])];
        for (q_idx, entries) in scanned.opening.into_iter().enumerate() {
            let mut all_bits = vec![0u32; words];
            let mut keyed: Vec<(u8, SortedSuffix, &[u8])> = Vec::with_capacity(entries.len());
            for (id, offset) in entries {
                all_bits[id as usize / 32] |= 1u32 << (id % 32);
                let rest = &tok.token_bytes_slice(id).unwrap()[offset..];
                if let Ok(off) = u16::try_from(offset) {
                    keyed.push((
                        rest[0],
                        SortedSuffix {
                            tail8: pack_tail8(rest),
                            id,
                            offset: off,
                            rest_len: rest.len().min(u16::MAX as usize) as u16,
                        },
                        rest,
                    ));
                } else {
                    opening_overflow[q_idx].push((id, offset));
                }
            }
            keyed.sort_unstable_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| a.1.tail8.cmp(&b.1.tail8))
                    .then_with(|| a.2.cmp(b.2))
                    .then_with(|| a.1.id.cmp(&b.1.id))
                    .then_with(|| a.1.offset.cmp(&b.1.offset))
            });
            let mut offsets = [0usize; 257];
            let mut sorted_q = Vec::with_capacity(keyed.len());
            for (b0, entry, _) in keyed {
                offsets[1 + usize::from(b0)] += 1;
                sorted_q.push(entry);
            }
            for i in 1..offsets.len() {
                offsets[i] += offsets[i - 1];
            }
            opening_sorted[q_idx] = sorted_q;
            opening_first_byte[q_idx] = offsets;
            opening_all_sparse[q_idx] = all_bits
                .into_iter()
                .enumerate()
                .filter_map(|(i, w)| (w != 0).then_some((i as u32, w)))
                .collect::<Vec<_>>()
                .into_boxed_slice();
        }

        let mut invisible_or_bare_ends = scanned.invisible.clone();
        simd::bitmask_or_in_place(&mut invisible_or_bare_ends, &scanned.bare_ends);

        Self {
            sorted,
            first_byte: scanned.first_byte,
            opening_sorted,
            opening_first_byte,
            opening_overflow,
            opening_all_sparse,
            assignments,
            assignments_first_byte,
            assignment_prefixes,
            assign_first_byte,
            deny_assignment_prefixes,
            has_assign_denies,
            other_assignments,
            closing_quote_allowed,
            closing_quote_literal_vetoes,
            spaced_bare,
            spaced_first_byte,
            spaced_overflow,
            invisible: scanned.invisible,
            invisible_sparse,
            before_value_base: scanned.before_value_base,
            bare_ends: scanned.bare_ends,
            invisible_or_bare_ends,
            recovery_ends: scanned.recovery_ends,
        }
    }

    #[inline]
    pub(in crate::tool_parser) fn closing_quote_literal_vetoes(&self, q_idx: usize) -> &[u32] {
        &self.closing_quote_literal_vetoes[q_idx]
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(in crate::tool_parser) fn new(tok: &Tokenizer) -> Self {
        let mut scanned = Self::scan(tok);
        let key_buckets = std::array::from_fn(|b| {
            let bucket = std::mem::take(&mut scanned.sorted_buckets[b]);
            (!bucket.is_empty()).then(|| sort_key_bucket(bucket))
        });
        let spaced_buckets = std::array::from_fn(|b| {
            let bucket = std::mem::take(&mut scanned.spaced_buckets[b]);
            (!bucket.is_empty()).then(|| sort_spaced_bucket(bucket))
        });
        Self::assemble(tok, scanned, key_buckets, spaced_buckets)
    }

    /// Initialize a logically all-ones `row` directly for a narrowing
    /// `Header::Name` or `Header::BeforeValue` constraint without a prior
    /// `row.fill(u32::MAX)` or dense 16 KiB `ALLOWED` copy. Returns `None`
    /// when the row must be initialized normally (e.g. non-narrowing header,
    /// pending UTF-8 tail, or unreachable/U+FFFD key set).
    pub(in crate::tool_parser) fn intersect_fresh(
        &self,
        keys: &ClosedKeys<'_>,
        tok: &Tokenizer,
        tail: &[u8],
        allow_exact_quote_shortcut: bool,
        row: &mut [u32],
        surviving: &mut Vec<(u32, u16)>,
    ) -> Option<KeyIntersect> {
        match keys.header {
            Header::Name { typed, quote } => self.intersect_name_sparse(
                keys,
                tok,
                typed,
                quote,
                tail,
                true,
                allow_exact_quote_shortcut,
                row,
                surviving,
            ),
            Header::BeforeValue if tail.is_empty() => {
                self.intersect_before_value(keys, tok, true, row)
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::tool_parser) fn intersect(
        &self,
        keys: &ClosedKeys<'_>,
        name_equals: &[Vec<u32>; 5],
        tok: &Tokenizer,
        tail: &[u8],
        allow_exact_quote_shortcut: bool,
        row: &mut [u32],
        surviving: &mut Vec<(u32, u16)>,
    ) -> KeyIntersect {
        let Header::Name { typed, quote } = keys.header else {
            if !tail.is_empty() {
                if matches!(keys.header, Header::BeforeValue) {
                    self.intersect_bare_tail(keys, tok, tail, row, None);
                }
                return KeyIntersect::Normal;
            }
            if matches!(keys.header, Header::BeforeValue) {
                self.intersect_before_value(keys, tok, false, row);
                return KeyIntersect::Normal;
            }
            // The indexed candidates assume the tag scanner starts outside
            // quotes. A quote in an earlier bare value can outlive that value.
            if matches!(keys.header, Header::Attributes { tail, quote: 0 } if tail.trim() == "name")
            {
                let recover_close = keys.recovers_parameter_close();
                NAME_SCRATCH.with_borrow_mut(|scratch| {
                    'buckets: for (b, (quote, candidates)) in [None, Some(b'\''), Some(b'"')]
                        .into_iter()
                        .zip(&self.assignment_prefixes)
                        .enumerate()
                    {
                        if !self.has_assign_denies[b] {
                            continue;
                        }
                        scratch.saved.clear();
                        let mut reachable = false;
                        let offsets = self.assign_first_byte[b].as_ref();
                        for key in keys.keys(quote) {
                            if !key.is_ascii() && key.contains('\u{fffd}') {
                                continue 'buckets;
                            }
                            reachable = true;
                            let kbytes = key.as_bytes();
                            let slice = if let Some(off) = offsets {
                                let b0 = usize::from(kbytes[0]);
                                let lo = usize::from(off[b0]);
                                let hi = usize::from(off[b0 + 1]);
                                if lo == hi {
                                    continue;
                                }
                                &candidates[lo..hi]
                            } else {
                                candidates.as_slice()
                            };
                            match_sorted_assigns(
                                slice,
                                kbytes,
                                b == 0 && recover_close,
                                tok,
                                &mut |id| {
                                    let bit = row[id as usize / 32] & (1u32 << (id % 32));
                                    if bit != 0 {
                                        scratch.saved.push((id, bit));
                                    }
                                },
                            );
                        }
                        if !reachable {
                            continue;
                        }
                        for &(w, keep) in self.deny_assignment_prefixes[b].iter() {
                            row[w as usize] &= keep;
                        }
                        for &(id, bit) in &scratch.saved {
                            row[id as usize / 32] |= bit;
                        }
                    }
                });
                for &id in &self.other_assignments {
                    let word = &mut row[id as usize / 32];
                    let bit = 1u32 << (id % 32);
                    if (*word & bit) != 0
                        && !keys.allows(tok.token_bytes_slice(id).unwrap(), tok.is_added(id))
                    {
                        *word &= !bit;
                    }
                }
                return KeyIntersect::Normal;
            }
            let mut check = |id: u32| {
                let word = &mut row[id as usize / 32];
                let bit = 1u32 << (id % 32);
                if (*word & bit) != 0
                    && !keys.allows(tok.token_bytes_slice(id).unwrap(), tok.is_added(id))
                {
                    *word &= !bit;
                }
            };
            if let Header::Opener(held, openers) = keys.header {
                // Only a piece completing the opener can reach an assignment.
                // Include merged pieces: the name may follow other attributes.
                for rest in openers
                    .iter()
                    .filter_map(|tag| tag.as_bytes().strip_prefix(held))
                {
                    let Some(&first) = rest.first() else {
                        continue;
                    };
                    let bucket = &self.assignments[self.assignments_first_byte[usize::from(first)]
                        ..self.assignments_first_byte[usize::from(first) + 1]];
                    let start =
                        bucket.partition_point(|&id| tok.token_bytes_slice(id).unwrap() < rest);
                    for &id in &bucket[start..] {
                        if !tok.token_bytes_slice(id).unwrap().starts_with(rest) {
                            break;
                        }
                        check(id);
                    }
                }
            } else if let Header::Attributes {
                tail: attr_tail, ..
            } = keys.header
            {
                // Any attribute whose key equals `"name"` either carries the
                // complete `name=` in `piece` (`name_equals[0]`) or completes a
                // trailing `"n"`/`"na"`/`"nam"`/`"name"` prefix in `attr_tail`.
                let trimmed = attr_tail.trim_end();
                let split = (1..=4).rev().find(|&n| trimmed.ends_with(&"name"[..n]));
                for &id in name_equals[0]
                    .iter()
                    .chain(split.into_iter().flat_map(|n| &name_equals[n]))
                {
                    check(id);
                }
            } else {
                self.assignments.iter().copied().for_each(check);
            }
            return KeyIntersect::Normal;
        };
        if let Some(outcome) = self.intersect_name_sparse(
            keys,
            tok,
            typed,
            quote,
            tail,
            false,
            allow_exact_quote_shortcut,
            row,
            surviving,
        ) {
            return outcome;
        }
        self.intersect_name_dense(keys, tok, typed, quote, tail, row);
        KeyIntersect::Normal
    }

    /// Intersect (or directly write when `fresh`) a `Header::BeforeValue` row
    /// using pre-split `before_value_base` + indexed `opening_sorted[0/1]` +
    /// indexed `spaced_bare`, avoiding the 16 KiB TLS `ALLOWED` clone, the
    /// linear scan over all opening-quote tokens, and redundant key map walks.
    fn intersect_before_value(
        &self,
        keys: &ClosedKeys<'_>,
        tok: &Tokenizer,
        fresh: bool,
        row: &mut [u32],
    ) -> Option<KeyIntersect> {
        const KEY_BARE: u8 = 1 << 0;
        const KEY_SQ: u8 = 1 << 1;
        const KEY_DQ: u8 = 1 << 2;

        // Classify all reachable keys in a single pass over `tools` / `properties`
        // (stack-allocated for <= 16 keys, zero heap allocation in the common case).
        let mut stack_buf: [(&str, u8); 16] = [("", 0); 16];
        let mut stack_len = 0usize;
        let mut overflow_buf: Vec<(&str, u8)> = Vec::new();
        let mut reachable = [false; 3]; // [bare, sq, dq]
        let mut has_fffd = [false; 3];
        for key in keys.raw_keys() {
            let bytes = key.as_bytes();
            let fffd = !key.is_ascii() && key.contains('\u{fffd}');
            let mut mask = 0u8;
            let bare_ok = !matches!(bytes[0], b'\'' | b'"')
                && if key.is_ascii() {
                    !bytes
                        .iter()
                        .any(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c))
                } else {
                    !key.contains(char::is_whitespace)
                };
            if bare_ok {
                mask |= KEY_BARE;
                reachable[0] = true;
                has_fffd[0] |= fffd;
            }
            if !bytes.contains(&b'\'') {
                mask |= KEY_SQ;
                reachable[1] = true;
                has_fffd[1] |= fffd;
            }
            if !bytes.contains(&b'"') {
                mask |= KEY_DQ;
                reachable[2] = true;
                has_fffd[2] |= fffd;
            }
            if mask != 0 {
                if overflow_buf.is_empty() && stack_len < stack_buf.len() {
                    stack_buf[stack_len] = (key, mask);
                    stack_len += 1;
                } else {
                    if overflow_buf.is_empty() {
                        overflow_buf.reserve(stack_len + 8);
                        overflow_buf.extend_from_slice(&stack_buf[..stack_len]);
                    }
                    overflow_buf.push((key, mask));
                }
            }
        }
        let classified: &[(&str, u8)] = if overflow_buf.is_empty() {
            &stack_buf[..stack_len]
        } else {
            &overflow_buf
        };

        if !reachable[0] || has_fffd[0] {
            if fresh {
                return None;
            }
            for (q_idx, quote) in [b'\'', b'"'].into_iter().enumerate() {
                if !reachable[q_idx + 1] || has_fffd[q_idx + 1] {
                    continue;
                }
                let q_bit = if q_idx == 0 { KEY_SQ } else { KEY_DQ };
                NAME_SCRATCH.with_borrow_mut(|scratch| {
                    scratch.saved.clear();
                    for &(key, mask) in classified {
                        if (mask & q_bit) == 0 {
                            continue;
                        }
                        let kbytes = key.as_bytes();
                        let first = usize::from(kbytes[0]);
                        let slice = &self.opening_sorted[q_idx][self.opening_first_byte[q_idx]
                            [first]
                            ..self.opening_first_byte[q_idx][first + 1]];
                        allow_sorted_suffix_pieces(
                            slice,
                            kbytes,
                            Some(quote),
                            false,
                            tok,
                            &mut |id| {
                                let w = id / 32;
                                let bit = row[w as usize] & (1u32 << (id % 32));
                                if bit != 0 {
                                    scratch.saved.push((w, bit));
                                }
                            },
                        );
                    }
                    for &(id, offset) in &self.opening_overflow[q_idx] {
                        let bytes = tok.token_bytes_slice(id).unwrap();
                        if keys.key_continues(
                            "",
                            Some(quote),
                            &[],
                            &bytes[offset..],
                            tok.is_added(id),
                        ) {
                            let w = id / 32;
                            let bit = row[w as usize] & (1u32 << (id % 32));
                            if bit != 0 {
                                scratch.saved.push((w, bit));
                            }
                        }
                    }
                    for &(w, mask) in self.opening_all_sparse[q_idx].iter() {
                        row[w as usize] &= !mask;
                    }
                    for &(w, bit) in &scratch.saved {
                        row[w as usize] |= bit;
                    }
                });
            }
            return Some(KeyIntersect::Normal);
        }

        let words = self.before_value_base.len();
        let recover_close = keys.recovers_parameter_close();
        if fresh {
            row[..words].copy_from_slice(&self.before_value_base);
            row[words..].fill(0);
            for &(key, mask) in classified {
                if (mask & KEY_BARE) == 0 {
                    continue;
                }
                let kbytes = key.as_bytes();
                let first = usize::from(kbytes[0]);
                allow_sorted_key_pieces(
                    &self.sorted[self.first_byte[first]..self.first_byte[first + 1]],
                    kbytes,
                    None,
                    recover_close,
                    tok,
                    &mut |id, _flags| {
                        row[id as usize / 32] |= 1u32 << (id % 32);
                    },
                );
                allow_sorted_suffix_pieces(
                    &self.spaced_bare
                        [self.spaced_first_byte[first]..self.spaced_first_byte[first + 1]],
                    kbytes,
                    None,
                    recover_close,
                    tok,
                    &mut |id| {
                        row[id as usize / 32] |= 1u32 << (id % 32);
                    },
                );
            }
            for &(id, offset) in &self.spaced_overflow {
                let bytes = tok.token_bytes_slice(id).unwrap();
                if keys.key_continues("", None, &[], &bytes[offset..], tok.is_added(id)) {
                    row[id as usize / 32] |= 1u32 << (id % 32);
                }
            }
            for (q_idx, quote) in [b'\'', b'"'].into_iter().enumerate() {
                if !reachable[q_idx + 1] || has_fffd[q_idx + 1] {
                    for &(w, mask) in self.opening_all_sparse[q_idx].iter() {
                        row[w as usize] |= mask;
                    }
                    continue;
                }
                let q_bit = if q_idx == 0 { KEY_SQ } else { KEY_DQ };
                for &(key, mask) in classified {
                    if (mask & q_bit) == 0 {
                        continue;
                    }
                    let kbytes = key.as_bytes();
                    let first = usize::from(kbytes[0]);
                    allow_sorted_suffix_pieces(
                        &self.opening_sorted[q_idx][self.opening_first_byte[q_idx][first]
                            ..self.opening_first_byte[q_idx][first + 1]],
                        kbytes,
                        Some(quote),
                        false,
                        tok,
                        &mut |id| {
                            row[id as usize / 32] |= 1u32 << (id % 32);
                        },
                    );
                }
                for &(id, offset) in &self.opening_overflow[q_idx] {
                    let bytes = tok.token_bytes_slice(id).unwrap();
                    if keys.key_continues("", Some(quote), &[], &bytes[offset..], tok.is_added(id))
                    {
                        row[id as usize / 32] |= 1u32 << (id % 32);
                    }
                }
            }
            return Some(KeyIntersect::Normal);
        }

        NAME_SCRATCH.with_borrow_mut(|scratch| {
            scratch.saved.clear();
            for &(key, mask) in classified {
                if (mask & KEY_BARE) == 0 {
                    continue;
                }
                let kbytes = key.as_bytes();
                let first = usize::from(kbytes[0]);
                allow_sorted_key_pieces(
                    &self.sorted[self.first_byte[first]..self.first_byte[first + 1]],
                    kbytes,
                    None,
                    recover_close,
                    tok,
                    &mut |id, _flags| {
                        let w = id / 32;
                        let bit = row[w as usize] & (1u32 << (id % 32));
                        if bit != 0 {
                            scratch.saved.push((w, bit));
                        }
                    },
                );
                allow_sorted_suffix_pieces(
                    &self.spaced_bare
                        [self.spaced_first_byte[first]..self.spaced_first_byte[first + 1]],
                    kbytes,
                    None,
                    recover_close,
                    tok,
                    &mut |id| {
                        let w = id / 32;
                        let bit = row[w as usize] & (1u32 << (id % 32));
                        if bit != 0 {
                            scratch.saved.push((w, bit));
                        }
                    },
                );
            }
            for &(id, offset) in &self.spaced_overflow {
                let bytes = tok.token_bytes_slice(id).unwrap();
                if keys.key_continues("", None, &[], &bytes[offset..], tok.is_added(id)) {
                    let w = id / 32;
                    let bit = row[w as usize] & (1u32 << (id % 32));
                    if bit != 0 {
                        scratch.saved.push((w, bit));
                    }
                }
            }
            for (q_idx, quote) in [b'\'', b'"'].into_iter().enumerate() {
                if !reachable[q_idx + 1] || has_fffd[q_idx + 1] {
                    for &(w, mask) in self.opening_all_sparse[q_idx].iter() {
                        let val = row[w as usize] & mask;
                        if val != 0 {
                            scratch.saved.push((w, val));
                        }
                    }
                    continue;
                }
                let q_bit = if q_idx == 0 { KEY_SQ } else { KEY_DQ };
                for &(key, mask) in classified {
                    if (mask & q_bit) == 0 {
                        continue;
                    }
                    let kbytes = key.as_bytes();
                    let first = usize::from(kbytes[0]);
                    allow_sorted_suffix_pieces(
                        &self.opening_sorted[q_idx][self.opening_first_byte[q_idx][first]
                            ..self.opening_first_byte[q_idx][first + 1]],
                        kbytes,
                        Some(quote),
                        false,
                        tok,
                        &mut |id| {
                            let w = id / 32;
                            let bit = row[w as usize] & (1u32 << (id % 32));
                            if bit != 0 {
                                scratch.saved.push((w, bit));
                            }
                        },
                    );
                }
                for &(id, offset) in &self.opening_overflow[q_idx] {
                    let bytes = tok.token_bytes_slice(id).unwrap();
                    if keys.key_continues("", Some(quote), &[], &bytes[offset..], tok.is_added(id))
                    {
                        let w = id / 32;
                        let bit = row[w as usize] & (1u32 << (id % 32));
                        if bit != 0 {
                            scratch.saved.push((w, bit));
                        }
                    }
                }
            }
            simd::bitmask_and_in_place(row, &self.before_value_base);
            row[words..].fill(0);
            for &(w, val) in &scratch.saved {
                row[w as usize] |= val;
            }
        });
        Some(KeyIntersect::Normal)
    }

    // None: whitespace precedes the value. Some: it ends an exact bare
    // name, but a non-whitespace scalar could still extend a longer name.
    fn intersect_bare_tail(
        &self,
        keys: &ClosedKeys<'_>,
        tok: &Tokenizer,
        tail: &[u8],
        row: &mut [u32],
        exact: Option<&str>,
    ) {
        let width = tail[0].leading_ones() as usize;
        if !(2..=4).contains(&width) || tail.len() >= width {
            return;
        }
        let mut scalar = [0; 4];
        scalar[..tail.len()].copy_from_slice(tail);
        let missing = width - tail.len();
        // Only an ordinary continuation can finish the decoder's scalar.
        // Added pieces flush the tail separately; specials aren't in sorted.
        for &entry in &self.sorted[self.first_byte[0x80]..self.first_byte[0xc0]] {
            let id = entry.id;
            let word = &mut row[id as usize / 32];
            let bit = 1 << (id % 32);
            if *word & bit == 0 || (entry.flags & FLAG_ADDED) != 0 {
                continue;
            }
            let bytes = tok.token_bytes_slice(id).unwrap();
            let Some((completion, rest)) = bytes.split_at_checked(missing) else {
                continue;
            };
            scalar[tail.len()..width].copy_from_slice(completion);
            let Ok(first) = std::str::from_utf8(&scalar[..width]) else {
                continue;
            };
            let allowed = if first.starts_with(char::is_whitespace) {
                exact.is_some() || keys.allows(rest, false)
            } else {
                keys.key_continues(exact.unwrap_or(""), None, first.as_bytes(), rest, false)
            };
            if !allowed {
                *word &= !bit;
            }
        }
    }

    /// Fast sparse `Header::Name` intersection that avoids copying the 16 KiB
    /// `self.invisible` bitmap and reading/writing all 4,040 words of `row`.
    /// Returns `None` if a dense fallback (`bare_ends`, `U+FFFD`, bare tail, or
    /// unreachable key set) is required; in that case `row` is left untouched.
    #[allow(clippy::too_many_arguments)]
    fn intersect_name_sparse(
        &self,
        keys: &ClosedKeys<'_>,
        tok: &Tokenizer,
        typed: &str,
        quote: Option<u8>,
        tail: &[u8],
        fresh: bool,
        allow_exact_quote_shortcut: bool,
        row: &mut [u32],
        surviving: &mut Vec<(u32, u16)>,
    ) -> Option<KeyIntersect> {
        let words = self.invisible.len();
        surviving.clear();

        // Quick pre-scan over the 2-8 candidate keys to detect dense fallbacks
        // and the exact quoted-close / bare-exact fast paths.
        let mut reachable = false;
        let mut has_bare_exact = false;
        let mut has_longer_key = false;
        let mut exact_quote_only =
            allow_exact_quote_shortcut && quote.is_some() && tail.is_empty() && !typed.is_empty();
        for rest in keys.keys(quote).filter_map(|k| k.strip_prefix(typed)) {
            if (!rest.is_ascii() && rest.contains('\u{fffd}'))
                || (quote.is_none() && rest.is_empty() && name_end(tail, None, false))
            {
                return None;
            }
            let Some(rest_bytes) = rest.as_bytes().strip_prefix(tail) else {
                continue;
            };
            reachable = true;
            if rest_bytes.is_empty() {
                if quote.is_none() {
                    has_bare_exact = true;
                }
            } else {
                exact_quote_only = false;
                has_longer_key = true;
            }
        }
        if !reachable {
            return None;
        }
        if has_bare_exact {
            let recover_close = keys.recovers_parameter_close();
            let no_tail = tail.is_empty();
            if fresh {
                row[..words].copy_from_slice(&self.invisible_or_bare_ends);
                row[words..].fill(0);
                if recover_close {
                    for &id in &self.recovery_ends {
                        row[id as usize / 32] |= 1u32 << (id % 32);
                    }
                }
                if has_longer_key {
                    for rest in keys.keys(None).filter_map(|k| k.strip_prefix(typed)) {
                        let Some(rest_bytes) = rest.as_bytes().strip_prefix(tail) else {
                            continue;
                        };
                        if rest_bytes.is_empty() {
                            continue;
                        }
                        let first = usize::from(rest_bytes[0]);
                        allow_sorted_key_pieces(
                            &self.sorted[self.first_byte[first]..self.first_byte[first + 1]],
                            rest_bytes,
                            None,
                            recover_close,
                            tok,
                            &mut |id, flags| {
                                if no_tail || (flags & FLAG_ADDED) == 0 {
                                    row[id as usize / 32] |= 1u32 << (id % 32);
                                }
                            },
                        );
                    }
                }
                return Some(KeyIntersect::Normal);
            }
            if !recover_close && !has_longer_key {
                simd::bitmask_and_in_place(row, &self.invisible_or_bare_ends);
                row[words..].fill(0);
                return Some(KeyIntersect::Normal);
            }
            NAME_SCRATCH.with_borrow_mut(|scratch| {
                scratch.saved.clear();
                if recover_close {
                    for &id in &self.recovery_ends {
                        let w = id / 32;
                        let bit = row[w as usize] & (1u32 << (id % 32));
                        if bit != 0 {
                            scratch.saved.push((w, bit));
                        }
                    }
                }
                if has_longer_key {
                    for rest in keys.keys(None).filter_map(|k| k.strip_prefix(typed)) {
                        let Some(rest_bytes) = rest.as_bytes().strip_prefix(tail) else {
                            continue;
                        };
                        if rest_bytes.is_empty() {
                            continue;
                        }
                        let first = usize::from(rest_bytes[0]);
                        allow_sorted_key_pieces(
                            &self.sorted[self.first_byte[first]..self.first_byte[first + 1]],
                            rest_bytes,
                            None,
                            recover_close,
                            tok,
                            &mut |id, flags| {
                                if no_tail || (flags & FLAG_ADDED) == 0 {
                                    let w = id / 32;
                                    let bit = row[w as usize] & (1u32 << (id % 32));
                                    if bit != 0 {
                                        scratch.saved.push((w, bit));
                                    }
                                }
                            },
                        );
                    }
                }
                simd::bitmask_and_in_place(row, &self.invisible_or_bare_ends);
                row[words..].fill(0);
                for &(w, bit) in &scratch.saved {
                    row[w as usize] |= bit;
                }
            });
            return Some(KeyIntersect::Normal);
        }
        if exact_quote_only {
            let quote_idx = usize::from(quote == Some(b'"'));
            let precomputed = &self.closing_quote_allowed[quote_idx];
            if fresh {
                row.fill(0);
                for &(w, mask) in precomputed.iter() {
                    row[w as usize] = mask;
                }
            } else if precomputed.len() <= 32 {
                intersect_sparse_stack::<32>(precomputed, row);
            } else if precomputed.len() <= 128 {
                intersect_sparse_stack::<128>(precomputed, row);
            } else if precomputed.len() <= 256 {
                intersect_sparse_stack::<256>(precomputed, row);
            } else {
                NAME_SCRATCH.with_borrow_mut(|scratch| {
                    scratch.saved.clear();
                    for &(w, mask) in precomputed.iter() {
                        let val = row[w as usize] & mask;
                        if val != 0 {
                            scratch.saved.push((w, val));
                        }
                    }
                    row.fill(0);
                    for &(w, val) in &scratch.saved {
                        row[w as usize] = val;
                    }
                });
            }
            return Some(KeyIntersect::ExactQuotedClose { quote_idx });
        }

        let no_tail = tail.is_empty();
        let recover_close = keys.recovers_parameter_close();
        if fresh {
            // Direct-to-`row` sparse write: zero `scratch.bits`, zero `touched`,
            // zero reset pass. Pre-scan above already ruled out every fallback.
            row.fill(0);
            for rest in keys.keys(quote).filter_map(|k| k.strip_prefix(typed)) {
                let Some(rest) = rest.as_bytes().strip_prefix(tail) else {
                    continue;
                };
                let first = usize::from(rest.first().copied().or(quote).unwrap());
                let mut allow = |id: u32, flags: u16| {
                    if no_tail || (flags & FLAG_ADDED) == 0 {
                        let w = (id / 32) as usize;
                        let bit = 1u32 << (id % 32);
                        let slot = &mut row[w];
                        if (*slot & bit) == 0 {
                            *slot |= bit;
                            surviving.push((id, flags));
                        }
                    }
                };
                allow_sorted_key_pieces(
                    &self.sorted[self.first_byte[first]..self.first_byte[first + 1]],
                    rest,
                    quote,
                    recover_close,
                    tok,
                    &mut allow,
                );
            }
            for &(w, mask) in self.invisible_sparse.iter() {
                row[w as usize] |= mask;
            }
            return Some(KeyIntersect::Sparse {
                excludes_repeats: recover_close,
            });
        }

        NAME_SCRATCH.with_borrow_mut(|scratch| {
            scratch.ensure_words(words);
            for rest in keys.keys(quote).filter_map(|k| k.strip_prefix(typed)) {
                let Some(rest) = rest.as_bytes().strip_prefix(tail) else {
                    continue;
                };
                let first = usize::from(rest.first().copied().or(quote).unwrap());
                let mut allow = |id: u32, flags: u16| {
                    if no_tail || (flags & FLAG_ADDED) == 0 {
                        let w = (id / 32) as usize;
                        let bit = 1u32 << (id % 32);
                        let slot = &mut scratch.bits[w];
                        if (*slot & bit) == 0 {
                            if *slot == 0 {
                                scratch.touched.push(w as u32);
                            }
                            *slot |= bit;
                            surviving.push((id, flags));
                        }
                    }
                };
                allow_sorted_key_pieces(
                    &self.sorted[self.first_byte[first]..self.first_byte[first + 1]],
                    rest,
                    quote,
                    recover_close,
                    tok,
                    &mut allow,
                );
            }
            for &(w, mask) in self.invisible_sparse.iter() {
                let slot = &mut scratch.bits[w as usize];
                if *slot == 0 {
                    scratch.touched.push(w);
                }
                *slot |= mask;
            }
            for &w in &scratch.touched {
                let idx = w as usize;
                scratch.bits[idx] &= row[idx];
            }
            row.fill(0);
            for &w in &scratch.touched {
                let idx = w as usize;
                row[idx] = scratch.bits[idx];
                scratch.bits[idx] = 0;
            }
            scratch.touched.clear();
            Some(KeyIntersect::Sparse {
                excludes_repeats: recover_close,
            })
        })
    }

    fn intersect_name_dense(
        &self,
        keys: &ClosedKeys<'_>,
        tok: &Tokenizer,
        typed: &str,
        quote: Option<u8>,
        tail: &[u8],
        row: &mut [u32],
    ) {
        ALLOWED.with_borrow_mut(|bits| {
            bits.clone_from(&self.invisible);
            let mut reachable = false;
            for rest in keys.keys(quote).filter_map(|k| k.strip_prefix(typed)) {
                if rest.contains('\u{fffd}') {
                    return;
                }
                if quote.is_none() && rest.is_empty() && name_end(tail, None, false) {
                    self.intersect_bare_tail(keys, tok, tail, row, Some(typed));
                    return;
                }
                let Some(rest) = rest.as_bytes().strip_prefix(tail) else {
                    continue;
                };
                reachable = true;
                if rest.is_empty() && quote.is_none() {
                    simd::bitmask_or_in_place(bits, &self.bare_ends);
                    if keys.recovers_parameter_close() {
                        for &id in &self.recovery_ends {
                            bits[id as usize / 32] |= 1 << (id % 32);
                        }
                    }
                    continue;
                }
                let no_tail = tail.is_empty();
                let mut allow = |id: u32, flags: u16| {
                    if no_tail || (flags & FLAG_ADDED) == 0 {
                        bits[id as usize / 32] |= 1 << (id % 32);
                    }
                };
                let first = usize::from(rest.first().copied().or(quote).unwrap());
                allow_sorted_key_pieces(
                    &self.sorted[self.first_byte[first]..self.first_byte[first + 1]],
                    rest,
                    quote,
                    keys.recovers_parameter_close(),
                    tok,
                    &mut allow,
                );
            }
            if reachable {
                simd::bitmask_and_in_place(row, bits);
                row[bits.len()..].fill(0);
            }
        });
    }
}

fn narrow_assign_byte<'a>(
    slice: &'a [SortedAssign],
    idx: usize,
    target: u8,
    tok: &Tokenizer,
) -> &'a [SortedAssign] {
    if idx < 8 {
        let shift = 56 - 8 * idx;
        let t = u64::from(target);
        let lo = slice.partition_point(|e| ((e.val_head8 >> shift) & 0xFF) < t);
        let rest = &slice[lo..];
        let hi = rest.partition_point(|e| ((e.val_head8 >> shift) & 0xFF) == t);
        &rest[..hi]
    } else {
        let lo = slice.partition_point(|e| assign_val(tok, *e)[idx] < target);
        let rest = &slice[lo..];
        let hi = rest.partition_point(|e| assign_val(tok, *e)[idx] == target);
        &rest[..hi]
    }
}

// Match every token in `candidates` (sorted by attribute value bytes) whose
// value is either a strict incomplete prefix of `key`, an exact match of `key`
// (complete or incomplete), or (when `allow_recover`) an incomplete plain
// `key + "<"` / `key + "</"` recovery prefix.
fn match_sorted_assigns(
    mut sub: &[SortedAssign],
    key: &[u8],
    allow_recover: bool,
    tok: &Tokenizer,
    keep: &mut impl FnMut(u32),
) {
    for prefix_len in 1..=key.len() {
        sub = narrow_assign_byte(sub, prefix_len - 1, key[prefix_len - 1], tok);
        if sub.is_empty() {
            return;
        }
        let exact = prefix_len == key.len();
        while let Some((&entry, rest)) = sub.split_first() {
            if usize::from(entry.val_len) != prefix_len {
                break;
            }
            if exact || !entry.complete {
                keep(entry.id);
            }
            sub = rest;
        }
    }
    if allow_recover && !sub.is_empty() {
        let mut lt = narrow_assign_byte(sub, key.len(), b'<', tok);
        let lt_len = key.len() + 1;
        while let Some((&entry, rest)) = lt.split_first() {
            if usize::from(entry.val_len) != lt_len {
                break;
            }
            if !entry.complete && !entry.added {
                keep(entry.id);
            }
            lt = rest;
        }
        if !lt.is_empty() {
            let mut lts = narrow_assign_byte(lt, lt_len, b'/', tok);
            let lts_len = lt_len + 1;
            while let Some((&entry, rest)) = lts.split_first() {
                if usize::from(entry.val_len) != lts_len {
                    break;
                }
                if !entry.complete && !entry.added {
                    keep(entry.id);
                }
                lts = rest;
            }
        }
    }
}

/// Monotone `partition_point` biased toward small indices via exponential
/// galloping (`1, 2, 4, 8, ...`) for cache-local prefix advances inside sorted
/// `tail8` buckets.
#[inline]
fn gallop_partition_point<T>(slice: &[T], mut pred: impl FnMut(&T) -> bool) -> usize {
    let n = slice.len();
    if n == 0 || !pred(&slice[0]) {
        return 0;
    }
    let mut lo = 0usize;
    let mut step = 1usize;
    while lo + step < n && pred(&slice[lo + step]) {
        lo += step;
        step <<= 1;
    }
    let hi = (lo + step).min(n);
    lo + 1 + slice[lo + 1..hi].partition_point(pred)
}

// Follow one key through a byte-sorted `SortedKey` first-byte bucket using
// monotonic `tail8` prefix jumps (zero intermediate `hi` binary searches) and
// sorted 3-range `name_end` filtering (zero tokenizer chases on ASCII-letter
// continuations for `rest.len() <= 8`).
fn allow_sorted_key_pieces(
    mut candidates: &[SortedKey],
    rest: &[u8],
    quote: Option<u8>,
    recover_close: bool,
    tok: &Tokenizer,
    allow: &mut impl FnMut(u32, u16),
) {
    if candidates.is_empty() {
        return;
    }
    if rest.is_empty() {
        if quote.is_some() {
            for &entry in candidates {
                allow(entry.id, entry.flags);
            }
        }
        return;
    }
    while let Some((&entry, longer)) = candidates.split_first() {
        if !key_len_eq(entry, 1, tok) {
            break;
        }
        allow(entry.id, entry.flags);
        candidates = longer;
    }
    let mut prefix_tail8 = 0u64;
    let mut prefix_mask = 0u64;
    let inline_end = rest.len().min(9);
    for (idx, &b) in rest.iter().enumerate().take(inline_end).skip(1) {
        if candidates.is_empty() {
            return;
        }
        let len = idx + 1;
        let shift = 64 - 8 * idx;
        prefix_tail8 |= u64::from(b) << shift;
        prefix_mask |= 0xFFu64 << shift;
        let lo = if idx == 1 {
            candidates.partition_point(|e| e.tail8 < prefix_tail8)
        } else {
            gallop_partition_point(candidates, |e| e.tail8 < prefix_tail8)
        };
        candidates = &candidates[lo..];
        let Some(&first) = candidates.first() else {
            return;
        };
        if (first.tail8 & prefix_mask) != prefix_tail8 {
            return;
        }
        while let Some((&entry, longer)) = candidates.split_first() {
            if entry.tail8 != prefix_tail8 || !key_len_eq(entry, len, tok) {
                break;
            }
            allow(entry.id, entry.flags);
            candidates = longer;
        }
    }
    if rest.len() > 9 {
        if candidates.is_empty() {
            return;
        }
        let hi = gallop_partition_point(candidates, |e| e.tail8 == prefix_tail8);
        candidates = &candidates[..hi];
        for (idx, &b) in rest.iter().enumerate().skip(9) {
            if candidates.is_empty() {
                return;
            }
            let lo = gallop_partition_point(candidates, |e| {
                tok.token_bytes_slice(e.id).unwrap()[idx] < b
            });
            candidates = &candidates[lo..];
            let hi = gallop_partition_point(candidates, |e| {
                tok.token_bytes_slice(e.id).unwrap()[idx] == b
            });
            candidates = &candidates[..hi];
            let len = idx + 1;
            while let Some((&entry, longer)) = candidates.split_first() {
                if !key_len_eq(entry, len, tok) {
                    break;
                }
                allow(entry.id, entry.flags);
                candidates = longer;
            }
        }
    }
    if candidates.is_empty() {
        return;
    }
    if let Some(q) = quote {
        if rest.len() <= 8 {
            let shift = 64 - 8 * rest.len();
            let q_tail8 = prefix_tail8 | (u64::from(q) << shift);
            let q_mask = prefix_mask | (0xFFu64 << shift);
            let lo = if rest.len() == 1 {
                candidates.partition_point(|e| e.tail8 < q_tail8)
            } else {
                gallop_partition_point(candidates, |e| e.tail8 < q_tail8)
            };
            for &entry in &candidates[lo..] {
                if (entry.tail8 & q_mask) != q_tail8 {
                    break;
                }
                allow(entry.id, entry.flags);
            }
        } else {
            if rest.len() == 9 {
                let hi = gallop_partition_point(candidates, |e| e.tail8 == prefix_tail8);
                candidates = &candidates[..hi];
            }
            let pos = rest.len();
            let lo = gallop_partition_point(candidates, |e| {
                tok.token_bytes_slice(e.id).unwrap()[pos] < q
            });
            for &entry in &candidates[lo..] {
                if tok.token_bytes_slice(entry.id).unwrap()[pos] != q {
                    break;
                }
                allow(entry.id, entry.flags);
            }
        }
    } else if rest.len() <= 8 {
        let hi = gallop_partition_point(candidates, |e| (e.tail8 & prefix_mask) == prefix_tail8);
        let tail = &candidates[..hi];
        if tail.is_empty() {
            return;
        }
        let shift = 64 - 8 * rest.len();
        let next_b = |e: SortedKey| ((e.tail8 >> shift) & 0xFF) as u8;
        let first_b = next_b(tail[0]);
        let last_b = next_b(tail[tail.len() - 1]);
        // Range 1: ASCII whitespace (<= 0x20).
        if first_b <= 0x20 {
            for &entry in tail {
                let b = next_b(entry);
                if b > 0x20 {
                    break;
                }
                if b == b' ' || matches!(b, b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
                    allow(entry.id, entry.flags);
                }
            }
        }
        // Range 2: '>' (and '<' when parameter-close recovery is active).
        let min_angle = if recover_close { b'<' } else { b'>' };
        if first_b <= b'>' && last_b >= min_angle {
            let lo = tail.partition_point(|&e| next_b(e) < min_angle);
            for &entry in &tail[lo..] {
                let b = next_b(entry);
                if b > b'>' {
                    break;
                }
                if b == b'>'
                    || (recover_close
                        && b == b'<'
                        && (entry.flags & FLAG_ADDED) == 0
                        && matches!(
                            &tok.token_bytes_slice(entry.id).unwrap()[rest.len()..],
                            b"<" | b"</"
                        ))
                {
                    allow(entry.id, entry.flags);
                }
            }
        }
        // Range 3: Non-ASCII lead bytes (>= 0xc0; `leading_ones()` in 2..=4).
        if last_b >= 0xc0 {
            let lo = tail.partition_point(|&e| next_b(e) < 0xc0);
            for &entry in &tail[lo..] {
                if name_end(
                    &tok.token_bytes_slice(entry.id).unwrap()[rest.len()..],
                    None,
                    false,
                ) {
                    allow(entry.id, entry.flags);
                }
            }
        }
    } else {
        if rest.len() == 9 {
            let hi = gallop_partition_point(candidates, |e| e.tail8 == prefix_tail8);
            candidates = &candidates[..hi];
        }
        for &entry in candidates {
            if name_end(
                &tok.token_bytes_slice(entry.id).unwrap()[rest.len()..],
                None,
                recover_close && (entry.flags & FLAG_ADDED) == 0,
            ) {
                allow(entry.id, entry.flags);
            }
        }
    }
}

// Follow one key through a byte-sorted `SortedSuffix` first-byte bucket
// (`spaced_bare` or `opening`) using monotonic `tail8` jumps and 3-range
// `name_end` filtering.
fn allow_sorted_suffix_pieces(
    mut candidates: &[SortedSuffix],
    rest: &[u8],
    quote: Option<u8>,
    recover_close: bool,
    tok: &Tokenizer,
    allow: &mut impl FnMut(u32),
) {
    if candidates.is_empty() || rest.is_empty() {
        return;
    }
    while let Some((&entry, longer)) = candidates.split_first() {
        if !suffix_len_eq(entry, 1, tok) {
            break;
        }
        allow(entry.id);
        candidates = longer;
    }
    let mut prefix_tail8 = 0u64;
    let mut prefix_mask = 0u64;
    let inline_end = rest.len().min(9);
    for (idx, &b) in rest.iter().enumerate().take(inline_end).skip(1) {
        if candidates.is_empty() {
            return;
        }
        let len = idx + 1;
        let shift = 64 - 8 * idx;
        prefix_tail8 |= u64::from(b) << shift;
        prefix_mask |= 0xFFu64 << shift;
        let lo = if idx == 1 {
            candidates.partition_point(|e| e.tail8 < prefix_tail8)
        } else {
            gallop_partition_point(candidates, |e| e.tail8 < prefix_tail8)
        };
        candidates = &candidates[lo..];
        let Some(&first) = candidates.first() else {
            return;
        };
        if (first.tail8 & prefix_mask) != prefix_tail8 {
            return;
        }
        while let Some((&entry, longer)) = candidates.split_first() {
            if entry.tail8 != prefix_tail8 || !suffix_len_eq(entry, len, tok) {
                break;
            }
            allow(entry.id);
            candidates = longer;
        }
    }
    if rest.len() > 9 {
        if candidates.is_empty() {
            return;
        }
        let hi = gallop_partition_point(candidates, |e| e.tail8 == prefix_tail8);
        candidates = &candidates[..hi];
        for (idx, &b) in rest.iter().enumerate().skip(9) {
            if candidates.is_empty() {
                return;
            }
            let lo = gallop_partition_point(candidates, |&e| suffix_bytes(tok, e)[idx] < b);
            candidates = &candidates[lo..];
            let hi = gallop_partition_point(candidates, |&e| suffix_bytes(tok, e)[idx] == b);
            candidates = &candidates[..hi];
            let len = idx + 1;
            while let Some((&entry, longer)) = candidates.split_first() {
                if !suffix_len_eq(entry, len, tok) {
                    break;
                }
                allow(entry.id);
                candidates = longer;
            }
        }
    }
    if candidates.is_empty() {
        return;
    }
    if let Some(q) = quote {
        if rest.len() <= 8 {
            let shift = 64 - 8 * rest.len();
            let q_tail8 = prefix_tail8 | (u64::from(q) << shift);
            let q_mask = prefix_mask | (0xFFu64 << shift);
            let lo = if rest.len() == 1 {
                candidates.partition_point(|e| e.tail8 < q_tail8)
            } else {
                gallop_partition_point(candidates, |e| e.tail8 < q_tail8)
            };
            for &entry in &candidates[lo..] {
                if (entry.tail8 & q_mask) != q_tail8 {
                    break;
                }
                allow(entry.id);
            }
        } else {
            if rest.len() == 9 {
                let hi = gallop_partition_point(candidates, |e| e.tail8 == prefix_tail8);
                candidates = &candidates[..hi];
            }
            let pos = rest.len();
            let lo = gallop_partition_point(candidates, |&e| suffix_bytes(tok, e)[pos] < q);
            for &entry in &candidates[lo..] {
                if suffix_bytes(tok, entry)[pos] != q {
                    break;
                }
                allow(entry.id);
            }
        }
    } else if rest.len() <= 8 {
        let hi = gallop_partition_point(candidates, |e| (e.tail8 & prefix_mask) == prefix_tail8);
        let tail = &candidates[..hi];
        if tail.is_empty() {
            return;
        }
        let shift = 64 - 8 * rest.len();
        let next_b = |e: SortedSuffix| ((e.tail8 >> shift) & 0xFF) as u8;
        let first_b = next_b(tail[0]);
        let last_b = next_b(tail[tail.len() - 1]);
        if first_b <= 0x20 {
            for &entry in tail {
                let b = next_b(entry);
                if b > 0x20 {
                    break;
                }
                if b == b' ' || matches!(b, b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
                    allow(entry.id);
                }
            }
        }
        let min_angle = if recover_close { b'<' } else { b'>' };
        if first_b <= b'>' && last_b >= min_angle {
            let lo = tail.partition_point(|&e| next_b(e) < min_angle);
            for &entry in &tail[lo..] {
                let b = next_b(entry);
                if b > b'>' {
                    break;
                }
                if b == b'>'
                    || (recover_close
                        && b == b'<'
                        && !tok.is_added(entry.id)
                        && matches!(&suffix_bytes(tok, entry)[rest.len()..], b"<" | b"</"))
                {
                    allow(entry.id);
                }
            }
        }
        if last_b >= 0xc0 {
            let lo = tail.partition_point(|&e| next_b(e) < 0xc0);
            for &entry in &tail[lo..] {
                if name_end(&suffix_bytes(tok, entry)[rest.len()..], None, false) {
                    allow(entry.id);
                }
            }
        }
    } else {
        if rest.len() == 9 {
            let hi = gallop_partition_point(candidates, |e| e.tail8 == prefix_tail8);
            candidates = &candidates[..hi];
        }
        for &entry in candidates {
            if name_end(
                &suffix_bytes(tok, entry)[rest.len()..],
                None,
                recover_close && !tok.is_added(entry.id),
            ) {
                allow(entry.id);
            }
        }
    }
}

/// DSML arguments are an object. Once every direct property has been used,
/// another sibling must be either undeclared or a duplicate. Keep the
/// opener available if a required key or minimum count still needs one.
fn exhausted(parser: &NativeParser, pending: Option<&str>) -> bool {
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
    if schema.get("type").and_then(Value::as_str) != Some("object")
        || schema.get("additionalProperties") != Some(&Value::Bool(false))
        || schema.get("patternProperties").is_some()
        || schema.get("$ref").is_some()
    {
        return false;
    }
    let present = |key: &str| pending == Some(key) || call.args.contains_key(key);
    let count = call.args.len() + usize::from(pending.is_some_and(|k| !call.args.contains_key(k)));
    if let Some(properties) = schema.get("properties") {
        let Some(properties) = properties.as_object() else {
            return false;
        };
        if !properties.is_empty() && !parser.config.reject_duplicate_parameters {
            return false; // The non-serving parser permits last-value-wins.
        }
        if properties.len() > count || !properties.keys().all(|key| present(key)) {
            return false;
        }
    }
    schema.get("required").is_none_or(|r| {
        r.as_array()
            .is_some_and(|keys| keys.iter().all(|k| k.as_str().is_some_and(present)))
    }) && schema
        .get("minProperties")
        .is_none_or(|n| n.as_u64().is_some_and(|n| n <= count as u64))
}

impl KeyIndex {
    pub(in crate::tool_parser) fn veto_exhausted_opener(
        &self,
        parser: &NativeParser,
        tok: &Tokenizer,
        row: &mut [u32],
    ) {
        let follower = match parser.mode {
            Mode::DsmlInvoke if &*parser.buf == "<" => None,
            Mode::DsmlValue => {
                let Some(at) = parser.sibling_header() else {
                    return;
                };
                let held = &parser.buf[at..];
                if !DSML_PARAMETER_OPEN.iter().any(|tag| {
                    held.len() < tag.len()
                        && partial_marker_fits(&parser.kinds, &parser.buf, at, tag)
                }) {
                    return;
                }
                Some(held)
            }
            _ => return,
        };
        if !exhausted(parser, follower.map(|_| parser.key.as_str())) {
            return;
        }
        // A plain slash allows the invoke to close after `<`; after a held
        // value close it allows the tentative follower to remain literal.
        // Don't issue an empty mask on an atypical vocabulary/upstream row.
        let slash = usize::from(b'/');
        if !self.sorted[self.first_byte[slash]..self.first_byte[slash + 1]]
            .iter()
            .take_while(|e| e.len == 1)
            .any(|e| {
                (e.flags & FLAG_ADDED) == 0 && row[e.id as usize / 32] & (1 << (e.id % 32)) != 0
            })
        {
            return;
        }
        if let Some(held) = follower {
            // Only a *complete* authentic sibling opener settles the held
            // parameter close. Its partial spellings may still be value text.
            for rest in DSML_PARAMETER_OPEN
                .iter()
                .filter_map(|tag| tag.strip_prefix(held))
            {
                let bytes = rest.as_bytes();
                let Some(&first) = bytes.first() else {
                    continue;
                };
                let i = usize::from(first);
                let ids = &self.sorted[self.first_byte[i]..self.first_byte[i + 1]];
                let target_tail8 = pack_tail8(bytes);
                let start = ids.partition_point(|e| {
                    e.tail8 < target_tail8
                        || (e.tail8 == target_tail8 && tok.token_bytes_slice(e.id).unwrap() < bytes)
                });
                for &entry in &ids[start..] {
                    if !tok.token_bytes_slice(entry.id).unwrap().starts_with(bytes) {
                        break;
                    }
                    if (entry.flags & FLAG_ADDED) == 0 {
                        row[entry.id as usize / 32] &= !(1 << (entry.id % 32));
                    }
                }
            }
        } else {
            // At an invoke-body gap an added DSML marker commits to a
            // parameter. The gap row already excludes unrelated added tokens.
            for entry in tok.added_tokens() {
                if !entry.special
                    && !entry.content.is_empty()
                    && DSML_TOKEN.starts_with(entry.content.as_str())
                {
                    row[entry.id as usize / 32] &= !(1 << (entry.id % 32));
                }
            }
        }
    }
}
