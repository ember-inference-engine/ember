//! The package's tokenizer: byte-level BPE with a GPT-4 style pre-tokenizer.
//!
//! The package ships two blobs in `Info` (payload-relative, like every other
//! offset in the manifest):
//!
//! | blob | size | contents |
//! |---|---|---|
//! | `chat_template` | 8,952 B | the raw Jinja template |
//! | `tokenizer` | 12,809,320 B | a complete HuggingFace `tokenizer.json` |
//!
//! The tokenizer blob is **valid JSON as stored** — `{"version": "1.0",...}`,
//! no chat-template key — and its `offset + size` lands exactly on the end of
//! `flare.payload`, which is a useful check that the blob is not truncated.
//! It carries 248,044 vocabulary entries, 247,587 merges and 33 added tokens.
//!
//! Encoding is the standard pipeline: split on added tokens (they are matched
//! in the raw text), pre-tokenize the remainder with the file's own regex,
//! byte-level encode each piece, then merge by rank. The regex is used with
//! one substitution: the published pattern ends
//! `...|\\s+(?!\\S)|\\s+`, and the lookahead alternative is redundant because
//! `\\s+` matches exactly the same span, so the pattern is drop-in compatible
//! with the `regex` crate.

use crate::{Error, Result};
use regex::Regex;
use serde::Deserialize;
use std::collections::HashMap;

const BYTE_LEVEL_PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+"
);

#[derive(Deserialize)]
struct Json {
    #[serde(default)]
    added_tokens: Vec<AddedJson>,
    model: Model,
    #[serde(default)]
    pre_tokenizer: Option<serde_json::Value>,
    #[serde(default)]
    normalizer: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct AddedJson {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

/// One merge rule. The older files write them space-joined (`"a b"`), the newer
/// ones as a two-element array (`["a", "b"]`) - Gemma 3's tokenizer is the latter,
/// and typing the field as `Vec<String>` rejected the whole file.
#[derive(Deserialize)]
#[serde(untagged)]
enum Merge {
    Pair([String; 2]),
    Line(String),
}

#[derive(Deserialize)]
struct Model {
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<Merge>,
    /// SentencePiece-style files carry `true` and spell unmerged bytes `<0xNN>`.
    #[serde(default)]
    byte_fallback: bool,
}

/// An added token: matched in raw text before pre-tokenization.
#[derive(Debug, Clone)]
pub struct AddedToken {
    pub content: String,
    pub id: u32,
    pub special: bool,
}

/// One decoded output piece and the vocabulary it came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedSegment {
    pub text: String,
    /// The piece is one added-vocabulary token, not plain BPE output.
    pub added: bool,
}

/// A whole rendered prompt and the token index at every cut.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptEncoding {
    /// The ids of the whole rendered prompt.
    pub ids: Vec<u32>,
    /// `(byte offset, token index)` at `0`, at each special-token range start
    /// and end, at each pre-tokenizer piece start and end, and at `text.len()`,
    /// ascending and duplicate-free.
    pub edges: Vec<(usize, usize)>,
}

/// One control-token byte range whose id the package's signed contract names.
///
/// The renderer marks the range; the contract supplies the id. For a
/// row-major image this is `FrontendSettings.image_placeholder_token`: the
/// live checkpoint spells id 129264 `<｜deepseek_image｜>` while the pinned
/// recipe spells the same id `<｜image｜>`, and both are valid packages. The
/// declared id is therefore authoritative, and the tokenizer's spelling is
/// only a cross-check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclaredControl {
    pub range: std::ops::Range<usize>,
    pub id: u32,
}

/// The part of a rendered prompt at or after a prompt cut.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptSuffix {
    /// Ids for the pieces at or after the cut.
    pub ids: Vec<u32>,
    /// Absolute byte offsets with token indices that count only [`Self::ids`].
    pub edges: Vec<(usize, usize)>,
}

/// Record `(byte, tokens)`, keeping one entry per byte offset. Adjacent special
/// tokens share a byte offset, and so do an empty prompt's start and end; the
/// vector is a lookup table and must have one value per byte. When two edges
/// share a byte (an empty range that still emitted an added id), the later
/// token index wins, matching the encoder's old in-order recording.
fn push_edge(edges: &mut Vec<(usize, usize)>, byte: usize, tokens: usize) {
    if let Some(last) = edges.last_mut() {
        if last.0 == byte {
            last.1 = tokens;
            return;
        }
    }
    edges.push((byte, tokens));
}

/// Record `byte` in an ascending offset list, keeping one entry per offset.
fn push_offset(offsets: &mut Vec<usize>, byte: usize) {
    if offsets.last() != Some(&byte) {
        offsets.push(byte);
    }
}

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    /// id → token string, for decoding (covers added tokens too).
    tokens: Vec<Option<String>>,
    /// `"left right"` → merge rank.
    merges: HashMap<String, u32>,
    added: Vec<AddedToken>,
    pattern: Regex,
    byte_encoder: Vec<char>,
    byte_decoder: HashMap<char, u8>,
    /// SentencePiece style: a space is written `\u{2581}` and an unmerged byte is
    /// spelled `<0xNN>`, with no GPT-2 byte table in between. Decided by the
    /// file's own normalizer, not by the model's name.
    sentencepiece: bool,
    byte_fallback: bool,
}

impl Tokenizer {
    /// Parse a `tokenizer.json`. The package's blob is valid JSON as stored.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let json: Json = serde_json::from_slice(bytes)
            .map_err(|e| Error::Container(format!("tokenizer.json does not parse: {e}")))?;

        // Added tokens first: longest content wins at a given position, and
        // the publisher's list is small enough for a linear scan.
        let mut added: Vec<AddedToken> = json
            .added_tokens
            .into_iter()
            .map(|a| AddedToken {
                content: a.content,
                id: a.id,
                special: a.special,
            })
            .collect();
        added.sort_by_key(|a| std::cmp::Reverse(a.content.len()));

        let mut merges = HashMap::with_capacity(json.model.merges.len());
        for (rank, m) in json.model.merges.iter().enumerate() {
            // Space-separated pairs and `[left, right]` arrays both occur; a
            // NUL separator inside a space-joined line becomes a space.
            let key = match m {
                Merge::Pair([a, b]) => format!("{a} {b}"),
                Merge::Line(line) => line.replace('\u{0000}', " "),
            };
            if key.split(' ').count() != 2 {
                return Err(Error::Container(format!(
                    "merge {rank} is not a pair: {key:?}"
                )));
            }
            merges.insert(key, rank as u32);
        }

        let max_id = json
            .model
            .vocab
            .values()
            .copied()
            .chain(added.iter().map(|a| a.id))
            .max()
            .unwrap_or(0) as usize;
        let mut tokens = vec![None; max_id + 1];
        for (tok, id) in &json.model.vocab {
            if let Some(slot) = tokens.get_mut(*id as usize) {
                *slot = Some(tok.clone());
            }
        }
        for a in &added {
            if let Some(slot) = tokens.get_mut(a.id as usize) {
                *slot = Some(a.content.clone());
            }
        }

        // A DeepSeek-style tokenizer declares a `Sequence` of isolated splits
        // (digits, CJK, then the word/punctuation pattern). Reading only
        // `pretokenizers/0` tokenized every non-digit character away and
        // refused a plain text prompt as empty. The union of the declared
        // patterns is the same partition for non-overlapping splits and keeps
        // the single-Split layout byte-identical.
        let declared = json.pre_tokenizer.as_ref().and_then(|p| {
            if let Some(splits) = p.pointer("/pretokenizers").and_then(|v| v.as_array()) {
                let parts: Vec<&str> = splits
                    .iter()
                    .filter_map(|s| s.pointer("/pattern/Regex").and_then(|v| v.as_str()))
                    .collect();
                (!parts.is_empty()).then(|| {
                    parts
                        .iter()
                        .map(|s| format!("(?:{s})"))
                        .collect::<Vec<_>>()
                        .join("|")
                })
            } else {
                p.pointer("/pattern/Regex")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
            }
        });
        let pattern_src = declared.unwrap_or_else(|| BYTE_LEVEL_PATTERN.to_string());
        // Drop the redundant lookahead alternative (see the module docs).
        let pattern_src = pattern_src.replace(r"\s+(?!\S)", r"\s+");
        let pattern = Regex::new(&pattern_src)
            .map_err(|e| Error::Container(format!("pre-tokenizer regex does not compile: {e}")))?;

        let (byte_encoder, byte_decoder) = byte_tables();
        // A normalizer that rewrites `" "` to U+2581 is the SentencePiece spelling
        // (Gemma 3). Files without one are byte-level BPE (Qwen), where the space
        // becomes GPT-2's `\u{0120}` through the byte table.
        let sentencepiece = json
            .normalizer
            .as_ref()
            .and_then(|n| {
                let pattern = n.pointer("/pattern/String")?.as_str()?;
                let content = n.pointer("/content")?.as_str()?;
                Some(pattern == " " && content == "\u{2581}")
            })
            .unwrap_or(false);

        Ok(Tokenizer {
            vocab: json.model.vocab,
            tokens,
            merges,
            added,
            pattern,
            byte_encoder,
            byte_decoder,
            sentencepiece,
            byte_fallback: json.model.byte_fallback,
        })
    }

    pub fn added_tokens(&self) -> &[AddedToken] {
        &self.added
    }

    /// Token string for an id (added tokens included).
    pub fn token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).and_then(|t| t.as_deref())
    }

    /// The bytes one token renders to — the same rules [`Self::decode`] applies,
    /// for a single id. A logprob entry's `bytes` field is the authoritative
    /// form of a token because a byte-fallback piece can be invalid UTF-8
    /// `token` on the wire is the lossy rendering of this.
    pub fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        let tok = self.token(id)?;
        if self.added.iter().any(|a| a.id == id && a.special) {
            return Some(tok.as_bytes().to_vec());
        }
        let mut bytes = Vec::new();
        if self.sentencepiece && self.byte_fallback {
            if let Some(hex) = tok.strip_prefix("<0x").and_then(|t| t.strip_suffix('>')) {
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    return Some(vec![b]);
                }
            }
        }
        for c in tok.chars() {
            if self.sentencepiece && c == '\u{2581}' {
                bytes.push(b' ');
            } else {
                match self.byte_decoder.get(&c) {
                    Some(&b) => bytes.push(b),
                    None => bytes.extend_from_slice(c.to_string().as_bytes()),
                }
            }
        }
        Some(bytes)
    }

    /// Whether an id is an added special/control token. Logprob projection uses
    /// the same predicate as `decode_visible`, so an invisible marker can never
    /// acquire a content entry merely because `token_bytes` can render it.
    pub fn is_special(&self, id: u32) -> bool {
        self.added.iter().any(|a| a.id == id && a.special)
    }

    /// Whether an id belongs to the added vocabulary. Unlike [`Self::is_special`]
    /// this includes the non-special control tokens (`<think>`, `</think>`,
    /// `｜DSML｜`, the role markers). Output parsing uses the added-vocabulary
    /// boundary as its provenance: a marker spelled by ordinary tokens is text,
    /// even when it decodes to the same characters.
    pub fn is_added(&self, id: u32) -> bool {
        self.added.iter().any(|a| a.id == id)
    }

    /// Decode output into pieces that remember whether each piece came from
    /// one added token.
    ///
    /// Every added token, including an invisible `special = true` control
    /// token, is decoded as its own piece with `added = true`; plain tokens
    /// between them are decoded together with `added = false`. This is the
    /// stream-decoder contract: the output parser decides which added tokens
    /// are markup. [`Self::decode_visible`] remains the client-facing filter.
    pub fn decode_segments(&self, ids: &[u32]) -> Result<Vec<DecodedSegment>> {
        let mut out = Vec::new();
        let mut plain = Vec::new();
        for &id in ids {
            if self.is_added(id) {
                if !plain.is_empty() {
                    out.push(DecodedSegment {
                        text: self.decode(&plain)?,
                        added: false,
                    });
                    plain.clear();
                }
                out.push(DecodedSegment {
                    text: self.decode(&[id])?,
                    added: true,
                });
            } else {
                plain.push(id);
            }
        }
        if !plain.is_empty() {
            out.push(DecodedSegment {
                text: self.decode(&plain)?,
                added: false,
            });
        }
        Ok(out)
    }

    /// The id of a special token, by its text. Output handling needs this: a
    /// format's markers are special tokens, so they are gone from the decoded
    /// text and only the ids can say where a channel opened or closed.
    pub fn special_id(&self, content: &str) -> Option<u32> {
        self.added
            .iter()
            .find(|a| a.special && a.content == content)
            .map(|a| a.id)
    }

    pub fn vocab_len(&self) -> usize {
        self.vocab.len()
    }

    /// One past the highest token id this tokenizer can emit, added tokens
    /// included. `vocab_len` counts entries in the base vocabulary and is
    /// smaller when the id space has holes; a sampler bound must use this.
    #[must_use]
    pub fn id_space(&self) -> u32 {
        u32::try_from(self.tokens.len()).unwrap_or(u32::MAX)
    }

    /// One past the largest id this tokenizer can name, including added
    /// special/control tokens. `vocab_len` is only the base BPE map; a package
    /// whose added tokens sit above it would otherwise treat their ids as
    /// out of vocabulary.
    pub fn id_bound(&self) -> usize {
        self.tokens.len().max(self.vocab.len())
    }

    pub fn merges_len(&self) -> usize {
        self.merges.len()
    }

    /// Raw text → token ids.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // An added token wins at this position (raw match).
            if let Some(a) = self.added.iter().find(|a| rest.starts_with(&a.content)) {
                out.push(a.id);
                rest = &rest[a.content.len()..];
                continue;
            }
            // Otherwise consume up to the next added token.
            let next = self
                .added
                .iter()
                .filter_map(|a| rest.find(&a.content))
                .min()
                .unwrap_or(rest.len());
            let (segment, tail) = rest.split_at(next.max(1));
            self.encode_segment(segment, &mut out)?;
            rest = tail;
        }
        Ok(out)
    }

    fn encode_segment(&self, segment: &str, out: &mut Vec<u32>) -> Result<()> {
        // The pretokenizer is a sequence of isolated splits. A match is its own
        // piece, and the bytes between matches are a piece too: the reference
        // pre-tokenizer leaves text its patterns do not cover (a ZWJ between two
        // emoji, for example) as an unmatched span, and dropping that span
        // silently changed the prompt's token ids. `find_iter` alone skipped it.
        let mut last = 0;
        for m in self.pattern.find_iter(segment) {
            if m.start() > last {
                self.encode_piece(&segment[last..m.start()], out)?;
            }
            self.encode_piece(m.as_str(), out)?;
            last = m.end();
        }
        if last < segment.len() {
            self.encode_piece(&segment[last..], out)?;
        }
        Ok(())
    }

    /// [`Self::encode_segment`], recording the token index at every piece
    /// boundary.
    ///
    /// Each pre-tokenizer piece is encoded on its own, so the ids before a
    /// piece boundary followed by the ids after it are the segment's ids. A
    /// caller can therefore cut a plain segment at any piece boundary, not
    /// only where a special token separates segments (`prompt_token_cache`).
    /// Edges are absolute (`base + offset`), ascending and duplicate-free.
    fn encode_segment_edges(
        &self,
        segment: &str,
        base: usize,
        out: &mut Vec<u32>,
        edges: &mut Vec<(usize, usize)>,
    ) -> Result<()> {
        push_edge(edges, base, out.len());
        let mut last = 0;
        for m in self.pattern.find_iter(segment) {
            if m.start() > last {
                push_edge(edges, base + last, out.len());
                self.encode_piece(&segment[last..m.start()], out)?;
                push_edge(edges, base + m.start(), out.len());
            }
            push_edge(edges, base + m.start(), out.len());
            self.encode_piece(m.as_str(), out)?;
            push_edge(edges, base + m.end(), out.len());
            last = m.end();
        }
        if last < segment.len() {
            push_edge(edges, base + last, out.len());
            self.encode_piece(&segment[last..], out)?;
        }
        push_edge(edges, base + segment.len(), out.len());
        Ok(())
    }

    /// Whether `offset` is a pre-tokenizer piece boundary of `segment`.
    fn piece_boundary(&self, segment: &str, offset: usize) -> bool {
        offset == 0
            || offset == segment.len()
            || self
                .pattern
                .find_iter(segment)
                .any(|m| m.start() == offset || m.end() == offset)
    }

    /// Whether `at` is a prompt cut: a special-token boundary, `0`,
    /// `text.len()`, or a piece boundary inside a plain segment.
    fn is_prompt_cut(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        at: usize,
    ) -> bool {
        if at == 0 || at == text.len() {
            return true;
        }
        let mut segment_start = 0;
        for range in special_ranges {
            if at < range.start {
                return self.piece_boundary(&text[segment_start..range.start], at - segment_start);
            }
            if at == range.start || at == range.end {
                return true;
            }
            if at < range.end {
                return false;
            }
            segment_start = range.end;
        }
        self.piece_boundary(&text[segment_start..], at - segment_start)
    }

    /// Encode one pre-tokenizer piece through the byte-level (or SentencePiece)
    /// map and BPE merges.
    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut word = String::new();
        if self.sentencepiece {
            // The normalizer's job: a space is the SentencePiece marker.
            for c in piece.chars() {
                word.push(if c == ' ' { '\u{2581}' } else { c });
            }
        } else {
            // Byte-level encode: each UTF-8 byte becomes one vocab character.
            for b in piece.as_bytes() {
                word.push(self.byte_encoder[*b as usize]);
            }
        }
        let mut syms: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        if syms.is_empty() {
            return Ok(());
        }
        while syms.len() > 1 {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..syms.len() - 1 {
                let key = format!("{} {}", syms[i], syms[i + 1]);
                if let Some(&rank) = self.merges.get(&key) {
                    if best.is_none_or(|(_, r)| rank < r) {
                        best = Some((i, rank));
                    }
                }
            }
            let Some((i, _)) = best else { break };
            let merged = format!("{}{}", syms[i], syms[i + 1]);
            syms.splice(i..i + 2, [merged]);
        }
        for s in syms {
            match self.vocab.get(&s) {
                Some(&id) => out.push(id),
                None if self.byte_fallback => {
                    // SentencePiece's `byte_fallback`: an unmerged byte is a
                    // `<0xNN>` token rather than a printable stand-in.
                    for b in s.as_bytes() {
                        let tag = format!("<0x{b:02X}>");
                        let id = self.vocab.get(&tag).copied().ok_or_else(|| {
                            Error::Container(format!("tokenizer has no byte token {tag}"))
                        })?;
                        out.push(id);
                    }
                }
                None => {
                    // Fall back to single characters; a symbol missing from
                    // the vocabulary means the file and the merges disagree.
                    for c in s.chars() {
                        let one = c.to_string();
                        let id = self.vocab.get(&one).copied().ok_or_else(|| {
                            Error::Container(format!("tokenizer has no id for symbol {one:?}"))
                        })?;
                        out.push(id);
                    }
                }
            }
        }
        Ok(())
    }

    /// Encode a rendered prompt with explicit special-token byte ranges.
    ///
    /// Each range must hold the exact spelling of an added token; the text
    /// between ranges is plain text and is tokenized without the added
    /// vocabulary, so a special-token spelling inside a user message, tool
    /// result or tool argument stays ordinary text. This is the reference
    /// contract: rendering shares the buffer with ordinary content, so only
    /// ranges the renderer marked are control tokens.
    ///
    /// A package whose signed contract names a control token's id may spell
    /// that id differently from the renderer. Use
    /// [`Self::encode_prompt_with_declared`] there; the spelling lookup in
    /// this function would refuse a valid package.
    pub fn encode_prompt(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
    ) -> Result<Vec<u32>> {
        Ok(self.encode_prompt_with_edges(text, special_ranges)?.ids)
    }

    /// [`Self::encode_prompt`] and the token index at every cut.
    ///
    /// The edges are `(byte offset, token index)` at `0`, at each range start
    /// and end, at each pre-tokenizer piece start and end, and at
    /// `text.len()`, ascending. Every segment between special tokens is
    /// encoded on its own and every piece of a plain segment is encoded on its
    /// own, so an edge is exactly where a caller may cut the prompt: ids for
    /// `text[..edge]` followed by ids for `text[edge..]` are the whole
    /// prompt's ids. Session reuse uses this to tokenize only the bytes a turn
    /// appended (`encode_prompt_from`).
    pub fn encode_prompt_with_edges(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
    ) -> Result<PromptEncoding> {
        self.encode_prompt_with_edges_declared(text, special_ranges, &[])
    }

    /// [`Self::encode_prompt`] with ids the package declares for named
    /// control-token ranges.
    ///
    /// A range in `declared` emits its declared id instead of looking the
    /// range's spelling up in the added vocabulary. The contract's id is
    /// authoritative because a package may spell a token differently from the
    /// encoder that rendered it: the live DSV41 checkpoint spells the declared
    /// image-placeholder id 129264 `<｜deepseek_image｜>`, while the pinned
    /// recipe spells the same id `<｜image｜>`. A spelling lookup is only a
    /// cross-check here; it may not refuse a package whose id is present.
    ///
    /// The id must name a token this tokenizer can decode. A declared id this
    /// tokenizer does not carry is refused, because the prompt could not be
    /// staged or decoded; every declared range must also be one of
    /// `special_ranges`.
    pub fn encode_prompt_with_declared(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        declared: &[DeclaredControl],
    ) -> Result<Vec<u32>> {
        Ok(self
            .encode_prompt_with_edges_declared(text, special_ranges, declared)?
            .ids)
    }

    fn encode_prompt_with_edges_declared(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        declared: &[DeclaredControl],
    ) -> Result<PromptEncoding> {
        self.check_special_ranges(text, special_ranges)?;
        self.check_declared_controls(special_ranges, declared)?;
        let mut out = Vec::new();
        let mut edges = Vec::with_capacity(special_ranges.len().saturating_mul(2) + 2);
        edges.push((0, 0));
        let mut start = 0;
        for range in special_ranges {
            self.encode_segment_edges(&text[start..range.start], start, &mut out, &mut edges)?;
            push_edge(&mut edges, range.start, out.len());
            out.push(self.control_id(&text[range.clone()], range, declared)?);
            start = range.end;
            push_edge(&mut edges, start, out.len());
        }
        self.encode_segment_edges(&text[start..], start, &mut out, &mut edges)?;
        push_edge(&mut edges, text.len(), out.len());
        Ok(PromptEncoding { ids: out, edges })
    }

    /// Every declared range must be a control range the renderer marked;
    /// otherwise the declaration is a caller bug and would be silently
    /// ignored.
    fn check_declared_controls(
        &self,
        special_ranges: &[std::ops::Range<usize>],
        declared: &[DeclaredControl],
    ) -> Result<()> {
        for control in declared {
            if !special_ranges.contains(&control.range) {
                return Err(Error::Container(format!(
                    "declared control-token id {} names byte range {:?}, which is not a \
                     control-token range",
                    control.id, control.range
                )));
            }
        }
        Ok(())
    }

    /// The id one control range emits: the declared id when the package names
    /// one, otherwise the spelling's added-vocabulary id.
    fn control_id(
        &self,
        spelling: &str,
        range: &std::ops::Range<usize>,
        declared: &[DeclaredControl],
    ) -> Result<u32> {
        let Some(control) = declared.iter().find(|control| control.range == *range) else {
            return self.added_id(spelling);
        };
        // The declared id is authoritative. The tokenizer's spelling for it is
        // only a cross-check: the live checkpoint and the pinned recipe spell
        // the same image-placeholder id differently, and neither is invalid.
        if self.token(control.id).is_none() {
            return Err(Error::Container(format!(
                "the package declares control-token id {} for {spelling:?}, but its tokenizer \
                 has no such token",
                control.id
            )));
        }
        Ok(control.id)
    }

    /// Every byte offset at which `text` may be cut without re-tokenizing the
    /// bytes before it, up to `limit`.
    ///
    /// The set is `0`, every special-token range start and end, and every
    /// pre-tokenizer piece boundary at or below `limit` plus `text.len()`
    /// when `limit` reaches it). It is computed without encoding any piece, so
    /// an admission cache can resolve a candidate cut before deciding to
    /// encode a suffix. Offsets are ascending and duplicate-free.
    pub fn prompt_cut_offsets(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        limit: usize,
    ) -> Result<Vec<usize>> {
        self.prompt_cut_offsets_from(text, special_ranges, 0, limit)
    }

    /// [`Self::prompt_cut_offsets`] for the region at or after `from`.
    ///
    /// `from` must itself be a cut `0`, `text.len()`, a special-range
    /// start/end, or a piece boundary). Every returned offset is still a cut
    /// of the whole text; offsets before `from` are omitted. A caller that has
    /// already proved a structural prefix uses this to scan only the bytes
    /// after it, instead of re-running the pre-tokenizer over the entire
    /// prompt just to find a boundary near the appended turn.
    pub fn prompt_cut_offsets_from(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        from: usize,
        limit: usize,
    ) -> Result<Vec<usize>> {
        self.check_special_ranges(text, special_ranges)?;
        if from > text.len() || !text.is_char_boundary(from) {
            return Err(Error::Container(
                "the prompt cut start must lie on a character boundary".into(),
            ));
        }
        if !self.is_prompt_cut(text, special_ranges, from) {
            return Err(Error::Container(format!(
                "the prompt cut start byte {from} is not an edge of the rendered structure"
            )));
        }
        let limit = limit.clamp(from, text.len());
        let mut out = Vec::new();
        push_offset(&mut out, from);
        let mut start = from;
        for range in special_ranges {
            if range.end <= from {
                continue;
            }
            if range.start >= limit {
                break;
            }
            // `from` is a cut, so it lies at or before this range's start.
            self.segment_cut_offsets(&text[start..range.start], start, limit, &mut out);
            push_offset(&mut out, range.start);
            if range.end > limit {
                break;
            }
            push_offset(&mut out, range.end);
            start = range.end;
        }
        if start < limit {
            self.segment_cut_offsets(&text[start..], start, limit, &mut out);
        }
        if limit == text.len() {
            push_offset(&mut out, text.len());
        }
        Ok(out)
    }

    /// The piece boundaries of one plain segment at or below `limit`.
    ///
    /// A match that runs past `limit` contributes its start only: the
    /// truncated end is not a piece boundary, so it is not reported.
    fn segment_cut_offsets(&self, segment: &str, base: usize, limit: usize, out: &mut Vec<usize>) {
        let end = segment.len().min(limit.saturating_sub(base));
        if end == 0 {
            return;
        }
        let mut last = 0;
        for m in self.pattern.find_iter(segment) {
            if m.start() >= end {
                break;
            }
            if m.start() > last {
                push_offset(out, base + last);
            }
            push_offset(out, base + m.start());
            last = m.end();
            if m.end() > end {
                break;
            }
            push_offset(out, base + m.end());
        }
        if last < end {
            push_offset(out, base + last);
        }
        if end == segment.len() {
            push_offset(out, base + segment.len());
        }
    }

    /// [`Self::encode_prompt`], also reporting the token index at `boundary`.
    ///
    /// `boundary` is a byte offset that must be a segment edge: `0`, the start
    /// or end of one of `special_ranges`, or `text.len()`. The reported index
    /// is the number of tokens the text before `boundary` encodes to, which is
    /// exactly the prefix a client that re-renders the same bytes reproduces.
    /// Asking for it here costs nothing: the segments are already encoded in
    /// this order, and a boundary inside a special token (which no renderer's
    /// structure edge can be) is an error rather than a silently split token.
    pub fn encode_prompt_split(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        boundary: usize,
    ) -> Result<(Vec<u32>, usize)> {
        let encoding = self.encode_prompt_with_edges(text, special_ranges)?;
        match encoding
            .edges
            .binary_search_by_key(&boundary, |(byte, _)| *byte)
        {
            Ok(index) => Ok((encoding.ids, encoding.edges[index].1)),
            Err(_) => Err(Error::Container(format!(
                "the replay boundary byte {boundary} is not an edge of the rendered structure"
            ))),
        }
    }

    /// [`Self::encode_prompt`] for the pieces at or after `start`.
    ///
    /// `start` must be a prompt cut: `0`, `text.len()`, a start or end of one
    /// of `special_ranges`, or a pre-tokenizer piece boundary inside a plain
    /// segment ([`Self::prompt_cut_offsets`]). Every segment between special
    /// tokens is encoded on its own and every piece of a plain segment is
    /// encoded on its own, so the ids of the pieces before `start` followed by
    /// these ids are exactly [`Self::encode_prompt`]'s output for the same
    /// text. A byte inside a piece is still refused, because the merge table
    /// can look across it. The returned edges are absolute byte offsets with
    /// token indices that count only the returned ids, so a caller that
    /// already encoded the prefix can rebase them by its prefix length.
    pub fn encode_prompt_from(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
        start: usize,
    ) -> Result<PromptSuffix> {
        self.check_special_ranges(text, special_ranges)?;
        if !text.is_char_boundary(start) {
            return Err(Error::Container(
                "the prompt start must lie on a character boundary".into(),
            ));
        }
        if !self.is_prompt_cut(text, special_ranges, start) {
            return Err(Error::Container(format!(
                "the prompt start byte {start} is not an edge of the rendered structure"
            )));
        }
        let mut out = Vec::new();
        let mut edges = vec![(start, 0)];
        let mut cursor = start;
        for range in special_ranges {
            if range.end <= start {
                continue;
            }
            self.encode_segment_edges(&text[cursor..range.start], cursor, &mut out, &mut edges)?;
            push_edge(&mut edges, range.start, out.len());
            out.push(self.added_id(&text[range.clone()])?);
            cursor = range.end;
            push_edge(&mut edges, cursor, out.len());
        }
        self.encode_segment_edges(&text[cursor..], cursor, &mut out, &mut edges)?;
        push_edge(&mut edges, text.len(), out.len());
        Ok(PromptSuffix { ids: out, edges })
    }

    /// The range rules shared by every prompt encoder: ascending, disjoint,
    /// inside the text, and on character boundaries. A malformed range table is
    /// refused before any segment is encoded, so a suffix encode reports the
    /// same refusal a full encode would.
    fn check_special_ranges(
        &self,
        text: &str,
        special_ranges: &[std::ops::Range<usize>],
    ) -> Result<()> {
        let mut start = 0;
        for range in special_ranges {
            if range.start < start || range.end < range.start || range.end > text.len() {
                return Err(Error::Container(
                    "special-token ranges must be ascending, disjoint and inside the prompt".into(),
                ));
            }
            if !text.is_char_boundary(range.start) || !text.is_char_boundary(range.end) {
                return Err(Error::Container(
                    "special-token range boundaries must lie on character boundaries".into(),
                ));
            }
            start = range.end;
        }
        Ok(())
    }

    /// The added-vocabulary id whose spelling is exactly `spelling`. The
    /// renderer's range table, not the text alone, is the provenance of a
    /// control token.
    fn added_id(&self, spelling: &str) -> Result<u32> {
        self.added
            .iter()
            .find(|added| added.content == spelling)
            .map(|added| added.id)
            .ok_or_else(|| {
                Error::Container(format!(
                    "special-token spelling {spelling:?} is not in the added vocabulary"
                ))
            })
    }

    /// Token ids → text. Added (special) tokens are emitted verbatim.
    /// Token ids → the text a client should see: the same as [`Self::decode`] with the
    /// added *special* tokens dropped.
    ///
    /// `decode` prints them on purpose - a prompt is built out of them, and a
    /// diagnostic that hides `<|im_start|>` cannot show what was staged. Model output is
    /// the other case: a package's end-of-turn id (`<|im_end|>`, `<end_of_turn>`) is a
    /// control token, and rendering it puts it in the answer.
    pub fn decode_visible(&self, ids: &[u32]) -> Result<String> {
        let visible: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|id| !self.is_special(*id))
            .collect();
        self.decode(&visible)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            let tok = self
                .token(id)
                .ok_or_else(|| Error::Container(format!("no token for id {id}")))?;
            if self.added.iter().any(|a| a.id == id && a.special) {
                bytes.extend_from_slice(tok.as_bytes());
                continue;
            }
            if self.sentencepiece && self.byte_fallback {
                if let Some(hex) = tok.strip_prefix("<0x").and_then(|t| t.strip_suffix('>')) {
                    if let Ok(b) = u8::from_str_radix(hex, 16) {
                        bytes.push(b);
                        continue;
                    }
                }
            }
            for c in tok.chars() {
                if self.sentencepiece && c == '\u{2581}' {
                    bytes.push(b' ');
                    continue;
                }
                match self.byte_decoder.get(&c) {
                    Some(&b) => bytes.push(b),
                    None => bytes.extend_from_slice(c.to_string().as_bytes()),
                }
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// GPT-2's byte ↔ printable-character map (the same table every byte-level BPE
/// uses: 0..=255 minus the printable ranges get shifted above U+0100).
fn byte_tables() -> (Vec<char>, HashMap<char, u8>) {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0u32;
    for b in 0..=255u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = vec!['\0'; 256];
    let mut dec = HashMap::new();
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap_or('\u{fffd}');
        enc[b as usize] = ch;
        dec.insert(ch, b as u8);
    }
    (enc, dec)
}

#[cfg(test)]
mod tests {
    /// Model output must not carry control tokens. `decode` prints them on purpose
    /// (a prompt is built from them); `decode_visible` is what a client sees.
    #[test]
    fn visible_output_drops_special_tokens() {
        let json = r#"{
            "model": {"vocab": {"<|im_end|>": 5, "hi": 7}, "type": "BPE"},
            "added_tokens": [
                {"id": 5, "content": "<|im_end|>", "special": true},
                {"id": 7, "content": "hi", "special": false}
            ],
            "pre_tokenizer": null, "decoder": null
        }"#;
        let tok = Tokenizer::from_json(json.as_bytes()).expect("tokenizer");
        assert_eq!(tok.decode(&[7, 5]).unwrap(), "hi<|im_end|>");
        assert_eq!(tok.decode_visible(&[7, 5]).unwrap(), "hi");
    }

    /// Added tokens above the base BPE map must count toward the id bound; a
    /// raw-id request for such a token is inside the package vocabulary.
    #[test]
    fn id_bound_includes_added_tokens_above_the_base_map() {
        let json = r#"{
            "model": {"vocab": {"a": 0, "b": 1}, "type": "BPE"},
            "added_tokens": [
                {"id": 90, "content": "<special>", "special": true}
            ],
            "pre_tokenizer": null, "decoder": null
        }"#;
        let tok = Tokenizer::from_json(json.as_bytes()).expect("tokenizer");
        assert_eq!(tok.vocab_len(), 2);
        assert_eq!(tok.id_bound(), 91);
    }

    use super::*;

    /// A tiny hand-built tokenizer: enough to exercise the pipeline.
    fn tiny() -> Tokenizer {
        let json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 5, "content": "<|im_start|>", "special": true}
            ],
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": BYTE_LEVEL_PATTERN}}
            ]},
            "model": {
                "type": "BPE",
                "vocab": {
                    "a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4,
                    "\u{0120}": 6, "\u{0120}h": 7, "h": 8, "i": 9,
                    "\u{0120}hi": 10
                },
                "merges": ["a b", "ab c", "\u{0120} h", "\u{0120}h i"]
            }
        });
        Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).unwrap()
    }

    /// A caller that already proved a prefix starts the piece scan at that
    /// cut; every later cut is still the full table's suffix.
    #[test]
    fn cut_offsets_from_a_known_cut_are_the_full_table_suffix() {
        let tok = tiny();
        let text = "abc<|im_start|>abc hi abc";
        let ranges = std::iter::once(3..15).collect::<Vec<_>>();
        let full = tok
            .prompt_cut_offsets(text, &ranges, text.len())
            .expect("full cut table");
        assert_eq!(
            tok.prompt_cut_offsets_from(text, &ranges, 0, text.len())
                .expect("from the start"),
            full
        );
        for (index, from) in full.iter().copied().enumerate() {
            assert_eq!(
                tok.prompt_cut_offsets_from(text, &ranges, from, text.len())
                    .expect("from a cut"),
                full[index..],
                "from byte {from}"
            );
        }
        assert_eq!(
            tok.prompt_cut_offsets_from(text, &ranges, text.len(), text.len())
                .expect("from the end"),
            vec![text.len()]
        );
        assert!(
            tok.prompt_cut_offsets_from(text, &ranges, 1, text.len())
                .is_err(),
            "a byte inside a piece is not a cut"
        );
    }

    #[test]
    fn id_space_covers_holes_and_added_tokens() {
        let tok = tiny();
        // Base ids 0..=10 with id 5 added; no holes below 10 here.
        assert_eq!(tok.id_space(), 11);
        let holed = Tokenizer::from_json(
            br#"{"model":{"vocab":{"a":0,"z":9},"type":"BPE"},
                 "added_tokens":[{"id":12,"content":"<eos>","special":true}],
                 "pre_tokenizer":null,"decoder":null}"#,
        )
        .expect("tokenizer");
        assert_eq!(holed.vocab_len(), 2);
        assert_eq!(holed.id_space(), 13);
        assert_eq!(holed.token(9), Some("z"));
        assert_eq!(holed.token(12), Some("<eos>"));
    }

    #[test]
    fn byte_tables_round_trip() {
        let (enc, dec) = byte_tables();
        for b in 0..=255u8 {
            assert_eq!(dec[&enc[b as usize]], b);
        }
    }

    #[test]
    fn bpe_merges_by_rank() {
        let t = tiny();
        assert_eq!(t.encode("abc").unwrap(), vec![4]);
    }

    /// The replay boundary is reported on the same pass as the ids, at a
    /// control-token edge, and an offset that would split a token is an error:
    /// a caller advertising a prompt prefix must never key a partial token.
    #[test]
    fn encode_prompt_split_reports_the_token_index_at_a_control_edge() {
        let t = tiny();
        let text = "abc<|im_start|>hi";
        let control = 3..15;
        let ranges = [control];
        let (ids, at) = t
            .encode_prompt_split(text, &ranges, 3)
            .expect("the control edge reports");
        assert_eq!(at, 1, "\"abc\" is one token");
        assert_eq!(ids, t.encode_prompt(text, &ranges).unwrap());
        let (ids, past) = t
            .encode_prompt_split(text, &ranges, text.len())
            .expect("the prompt end reports");
        assert_eq!(past, ids.len());
        assert!(
            t.encode_prompt_split(text, &ranges, 4).is_err(),
            "a boundary inside the control token is not a structure edge"
        );
    }

    /// A package's signed control-token id is authoritative: the range may
    /// spell a string this tokenizer carries at another id (the live
    /// checkpoint's image marker), and the declared id still encodes. A
    /// declaration for an id the tokenizer cannot name, or for a range the
    /// renderer did not mark, is refused.
    #[test]
    fn a_declared_control_id_wins_over_the_range_spelling() {
        let t = tiny();
        let text = "abc<|image|>hi";
        let control = 3..12;
        let ranges = [control.clone()];
        let error = t
            .encode_prompt(text, &ranges)
            .expect_err("the spelling is not in the added vocabulary")
            .to_string();
        assert!(error.contains("<|image|>"), "{error}");
        let declared = [DeclaredControl {
            range: control.clone(),
            id: 5,
        }];
        let ids = t
            .encode_prompt_with_declared(text, &ranges, &declared)
            .expect("the declared id resolves");
        assert_eq!(ids[1], 5);
        let tokenizer_spelling = 3..15;
        assert_eq!(
            ids,
            t.encode_prompt("abc<|im_start|>hi", &[tokenizer_spelling])
                .expect("the tokenizer's own spelling"),
            "the declared prompt is token-for-token the tokenizer's spelling"
        );

        let missing = [DeclaredControl {
            range: control,
            id: 99,
        }];
        let error = t
            .encode_prompt_with_declared(text, &ranges, &missing)
            .expect_err("an id the tokenizer cannot name is refused")
            .to_string();
        assert!(error.contains("has no such token"), "{error}");

        let stray = [DeclaredControl { range: 0..3, id: 5 }];
        let error = t
            .encode_prompt_with_declared(text, &ranges, &stray)
            .expect_err("a declaration outside the marked ranges is refused")
            .to_string();
        assert!(error.contains("not a control-token range"), "{error}");
    }

    #[test]
    fn added_tokens_match_before_pretokenization() {
        let t = tiny();
        assert_eq!(t.encode("<|im_start|>abc").unwrap(), vec![5, 4]);
    }

    #[test]
    fn space_becomes_the_byte_level_marker() {
        let t = tiny();
        assert_eq!(t.encode(" hi").unwrap(), vec![10]);
    }

    #[test]
    fn decode_reverses_the_byte_level_map() {
        let t = tiny();
        let ids = t.encode(" hi").unwrap();
        assert_eq!(t.decode(&ids).unwrap(), " hi");
        assert_eq!(t.decode(&[5]).unwrap(), "<|im_start|>");
    }

    #[test]
    fn token_bytes_matches_decode_per_token() {
        let t = tiny();
        // GPT-2 byte-level: the space marker maps back to a space byte.
        assert_eq!(t.token_bytes(7).unwrap(), b" h".to_vec());
        // Special tokens are verbatim.
        assert_eq!(t.token_bytes(5).unwrap(), b"<|im_start|>".to_vec());
        // An id past the vocab has no bytes; a logprob entry must fail on it.
        assert_eq!(t.token_bytes(999), None);
    }

    /// A DeepSeek-style `Sequence` split: reading only the first regex dropped
    /// every non-digit character, so this encoded as `[12]` (digits alone)
    /// instead of `[ab, 12]`.
    #[test]
    fn a_sequence_pre_tokenizer_keeps_every_declared_split() {
        let json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {"a": 0, "b": 1, "ab": 2, "1": 3, "2": 4, "12": 5},
                "merges": ["a b", "1 2"]
            },
            "added_tokens": [],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": "[0-9]+"}, "behavior": "Isolated"},
                    {"type": "Split", "pattern": {"Regex": "[a-z]+"}, "behavior": "Isolated"}
                ]
            },
            "normalizer": null, "decoder": null
        }"#;
        let tok = Tokenizer::from_json(json.as_bytes()).expect("tokenizer");
        assert_eq!(tok.encode("ab12").unwrap(), vec![2, 5]);
    }

    /// The pretokenizer leaves bytes between its matches alone. A ZWJ between
    /// two emoji is such a span; dropping it changed every emoji prompt's ids.
    #[test]
    fn pretokenizer_gaps_stay_in_the_stream() {
        let json = r#"{
            "model": {"type": "BPE", "vocab": {
                "G": 0, "\u0120": 1, "G\u0120": 2
            }, "merges": ["G \u0120"]},
            "added_tokens": [],
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "[A-Z]+"}, "behavior": "Isolated"}
            ]},
            "normalizer": null, "decoder": null
        }"#;
        let tok = Tokenizer::from_json(json.as_bytes()).expect("tokenizer");
        // `G G` matches only the two G runs; the space between them is a gap
        // and must still be encoded.
        assert_eq!(tok.encode("G G").unwrap(), vec![0, 1, 0]);
    }

    #[test]
    fn sentencepiece_byte_fallback_tokens_are_single_bytes() {
        let json = r#"{
            "model": {
                "vocab": {"<0x9B>": 1, "▁red": 2},
                "byte_fallback": true
            },
            "normalizer": {"type": "Replace", "pattern": {"String": " "},
                           "content": "\u2581"},
            "added_tokens": [], "pre_tokenizer": null, "decoder": null
        }"#;
        let tok = Tokenizer::from_json(json.as_bytes()).expect("tokenizer");
        assert_eq!(tok.token_bytes(1).unwrap(), vec![0x9B]);
        assert_eq!(tok.token_bytes(2).unwrap(), b" red".to_vec());
    }
}
