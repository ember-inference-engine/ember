//! The grammar engine bridge: the package's own `tokenizer.json` in, packed
//! per-request vocabulary masks out.
//!
//! Design:, implementation record
//! . Every store package declares a
//! `sampling_grammar_mask` int32 row of `vocab/32` words per request slot that
//! its device sampler applies; what was missing is the compiler from a schema to
//! those bits. `llguidance` is that compiler: it builds its token trie from a HF
//! `tokenizer.json` — the exact bytes the package carries — so engine token ids
//! are the package's ids by construction. This module owns the bridge; the
//! per-request state, admission enable and per-lane staging arms are the
//! following slices.

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use anyhow::{bail, Context, Result};
use llguidance::api::{StopReason, TopLevelGrammar};
use llguidance::{token_bytes_from_tokenizer_json, ParserFactory, TokenParser};
use serde::de::{self, Deserialize, Deserializer, MapAccess, Visitor};
use sha2::{Digest, Sha256};
use toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie, INVALID_TOKEN};

/// What one step of a constrained request allows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrammarStep {
    /// At least one token is allowed: the sampler must choose from this packed
    /// row. At an accepting state the row is never empty, because the package's
    /// stop ids are force-allowed there.
    Tokens(Vec<u32>),
    /// The grammar admits no further token. This is **normal completion**, the
    /// same end a sampled stop id produces — not an error, and never a 500. The
    /// serve loop ends the lane with `finish_reason: "stop"`.
    Complete,
}

const MAX_CACHED_SCHEMAS: usize = 64;

#[derive(Clone)]
enum CachedInitialStep {
    Tokens(Arc<[u32]>),
    Complete,
}

struct CachedSchemaEntry {
    /// FNV-1a 64-bit pre-filter over `key_bytes`.
    key_hash: u64,
    /// Exact compact JSON serialization of the schema, preserving `preserve_order`
    /// object key sequence and numeric spelling so distinct grammars never alias.
    key_bytes: Box<[u8]>,
    /// Compiled and started `TokenParser` ready to `deep_clone()` per request.
    /// When `initial_step` is `Tokens`, this parser has already run the initial
    /// `compute_mask()` (still at 0 consumed tokens, unstopped) so cloned
    /// requests inherit its warmed lexer DFA states.
    template: TokenParser,
    /// Precomputed result of the very first `step()`, when it succeeded without
    /// a non-exhaustion error.
    initial_step: Option<CachedInitialStep>,
}

#[derive(Default)]
struct SchemaParserCache {
    /// Entries ordered least-recently-used at index 0, most-recently-used at the back.
    entries: Vec<Arc<CachedSchemaEntry>>,
}

impl SchemaParserCache {
    fn get(&mut self, key_hash: u64, key_bytes: &[u8]) -> Option<Arc<CachedSchemaEntry>> {
        let pos = self
            .entries
            .iter()
            .rposition(|e| e.key_hash == key_hash && e.key_bytes.as_ref() == key_bytes)?;
        let last = self.entries.len() - 1;
        let entry = Arc::clone(&self.entries[pos]);
        if pos != last {
            let moved = self.entries.remove(pos);
            self.entries.push(moved);
        }
        Some(entry)
    }

    fn insert(&mut self, entry: Arc<CachedSchemaEntry>) {
        if let Some(pos) = self
            .entries
            .iter()
            .rposition(|e| e.key_hash == entry.key_hash && e.key_bytes == entry.key_bytes)
        {
            self.entries.remove(pos);
        } else if self.entries.len() >= MAX_CACHED_SCHEMAS {
            self.entries.remove(0);
        }
        self.entries.push(entry);
    }
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

/// Shared immutable state for one package's grammar environment.
struct GrammarEngineInner {
    factory: ParserFactory,
    vocab_size: usize,
    /// Words in the packed int32 mask row the package's graphs read
    /// (`[slots, ceil(vocab/32)]`, one bit per token id, 32 tokens per word).
    mask_words: usize,
    /// The package's declared stop ids that exist in the engine's vocabulary,
    /// in declaration order. llguidance force-allows all of them at accepting
    /// states and gives them end-of-generation semantics in `consume_token`.
    eos_ids: Vec<u32>,
    /// Declared stop ids the tokenizer vocabulary does not contain (the
    /// tokenizer gap between the tokenizer file and the model's declared
    /// vocabulary). They are never truncated into range; a request that needs
    /// them would end by grammar completion instead.
    skipped_stop_ids: Vec<u32>,
    /// Bounded LRU cache of compiled JSON Schema parser templates and their
    /// initial mask rows, keyed by exact `preserve_order` serialized schema bytes.
    schema_cache: Mutex<SchemaParserCache>,
}

/// One package's grammar environment: its tokenizer turned into a mask factory.
#[derive(Clone)]
pub struct GrammarEngine(Arc<GrammarEngineInner>);

const MAX_CACHED_ENGINES: usize = 8;

#[derive(Clone, PartialEq, Eq, Hash)]
enum EngineCacheKey {
    Single {
        tokenizer_sha256: [u8; 32],
        eos: u32,
        declared_words: usize,
    },
    Package {
        tokenizer_sha256: [u8; 32],
        stop_ids: Vec<u32>,
        declared_words: usize,
    },
}

type BuildWaiter = Arc<(Mutex<Option<Option<Arc<GrammarEngineInner>>>>, Condvar)>;

enum CacheSlot {
    Building(BuildWaiter),
    Ready(Arc<GrammarEngineInner>),
}

#[derive(Default)]
struct EngineCache {
    entries: HashMap<EngineCacheKey, CacheSlot>,
    order: VecDeque<EngineCacheKey>,
}

fn engine_cache() -> &'static Mutex<EngineCache> {
    static CACHE: OnceLock<Mutex<EngineCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(EngineCache::default()))
}

struct InFlightGuard {
    key: EngineCacheKey,
    waiter: BuildWaiter,
    completed: bool,
}

impl InFlightGuard {
    fn finish_ok(mut self, inner: Arc<GrammarEngineInner>) {
        self.completed = true;
        {
            let mut cache = engine_cache()
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            cache
                .entries
                .insert(self.key.clone(), CacheSlot::Ready(Arc::clone(&inner)));
            cache.order.push_back(self.key.clone());
            while cache.order.len() > MAX_CACHED_ENGINES {
                if let Some(evict) = cache.order.pop_front() {
                    if matches!(cache.entries.get(&evict), Some(CacheSlot::Ready(_))) {
                        cache.entries.remove(&evict);
                    }
                }
            }
        }
        let (lock, cvar) = &*self.waiter;
        let mut done = lock.lock().unwrap_or_else(|poison| poison.into_inner());
        *done = Some(Some(inner));
        cvar.notify_all();
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        {
            let mut cache = engine_cache()
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if matches!(cache.entries.get(&self.key), Some(CacheSlot::Building(_))) {
                cache.entries.remove(&self.key);
            }
        }
        let (lock, cvar) = &*self.waiter;
        let mut done = lock.lock().unwrap_or_else(|poison| poison.into_inner());
        *done = Some(None);
        cvar.notify_all();
    }
}

fn get_or_build_engine(
    key: EngineCacheKey,
    build: impl FnOnce() -> Result<GrammarEngineInner>,
) -> Result<GrammarEngine> {
    let waiter = {
        let mut cache = engine_cache()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        match cache.entries.get(&key) {
            Some(CacheSlot::Ready(inner)) => return Ok(GrammarEngine(Arc::clone(inner))),
            Some(CacheSlot::Building(waiter)) => Some(Arc::clone(waiter)),
            None => {
                let waiter: BuildWaiter = Arc::new((Mutex::new(None), Condvar::new()));
                cache
                    .entries
                    .insert(key.clone(), CacheSlot::Building(Arc::clone(&waiter)));
                drop(cache);
                let guard = InFlightGuard {
                    key,
                    waiter,
                    completed: false,
                };
                let inner = Arc::new(build()?);
                guard.finish_ok(Arc::clone(&inner));
                return Ok(GrammarEngine(inner));
            }
        }
    };
    if let Some(waiter) = waiter {
        let (lock, cvar) = &*waiter;
        let mut done = lock.lock().unwrap_or_else(|poison| poison.into_inner());
        while done.is_none() {
            done = cvar.wait(done).unwrap_or_else(|poison| poison.into_inner());
        }
        if let Some(Some(inner)) = done.as_ref() {
            return Ok(GrammarEngine(Arc::clone(inner)));
        }
    }
    Ok(GrammarEngine(Arc::new(build()?)))
}

impl GrammarEngine {
    /// Build the engine from the package's stored `tokenizer.json` bytes and one
    /// stop id. The token ids llguidance computes masks over are the package's
    /// own: both read the same file.
    ///
    /// `eos` is passed to llguidance unchanged and must exist in the tokenizer
    /// vocabulary: the native API has no range guard, and an out-of-range id
    /// either panics inside the dependency at the first mask or force-allows a
    /// bit no sampler can emit (the upstream C API refuses it: `ffi.rs`
    /// `ensure!(id < vocab_size, "EOS token ID {id} is out of range")`). Prefer
    /// [`GrammarEngine::from_package`] when the stop ids come from a package.
    pub fn from_tokenizer_json(bytes: &[u8], eos: u32, declared_words: usize) -> Result<Self> {
        let key = EngineCacheKey::Single {
            tokenizer_sha256: Sha256::digest(bytes).into(),
            eos,
            declared_words,
        };
        get_or_build_engine(key, || {
            let token_bytes = token_bytes(bytes)?;
            Self::build_inner(token_bytes, &[eos], Vec::new(), declared_words)
        })
    }

    /// Build the engine from a package's own `tokenizer.json` bytes and its
    /// declared stop set (`FrontendSettings::eos_token_ids`).
    ///
    /// Every declared stop id inside the tokenizer vocabulary becomes an eos for
    /// llguidance, so the sampler may end a completed grammar through any of them;
    /// they stay masked mid-grammar (a stop token is not part of a JSON schema).
    /// Declared ids in the tokenizer gap are reported in
    /// [`GrammarEngine::skipped_stop_ids`] rather than truncated; a stop set with
    /// no representable id is refused, because a grammar request on that package
    /// could not terminate through the sampler's stop path.
    pub fn from_package(bytes: &[u8], stop_ids: &[u32], declared_words: usize) -> Result<Self> {
        let key = EngineCacheKey::Package {
            tokenizer_sha256: Sha256::digest(bytes).into(),
            stop_ids: stop_ids.to_vec(),
            declared_words,
        };
        get_or_build_engine(key, || {
            let token_bytes = token_bytes(bytes)?;
            let vocab = token_bytes.len();
            let mut eos_ids = Vec::new();
            let mut skipped = Vec::new();
            for &id in stop_ids {
                if (id as usize) < vocab {
                    eos_ids.push(id);
                } else {
                    skipped.push(id);
                }
            }
            if eos_ids.is_empty() {
                bail!(
                    "the package declares stop ids {stop_ids:?}, but none of them is inside \
                     the grammar engine's tokenizer vocabulary of {vocab} ids: a grammar \
                     request cannot be terminated through a stop token this tokenizer does \
                     not contain"
                );
            }
            Self::build_inner(token_bytes, &eos_ids, skipped, declared_words)
        })
    }

    #[cfg(test)]
    fn from_token_bytes(
        token_bytes: Vec<Vec<u8>>,
        eos_ids: &[u32],
        skipped_stop_ids: Vec<u32>,
        declared_words: usize,
    ) -> Result<Self> {
        Ok(Self(Arc::new(Self::build_inner(
            token_bytes,
            eos_ids,
            skipped_stop_ids,
            declared_words,
        )?)))
    }

    fn build_inner(
        token_bytes: Vec<Vec<u8>>,
        eos_ids: &[u32],
        skipped_stop_ids: Vec<u32>,
        declared_words: usize,
    ) -> Result<GrammarEngineInner> {
        let vocab_size = token_bytes.len();
        for &eos in eos_ids {
            if eos as usize >= vocab_size {
                bail!(
                    "eos id {eos} is outside the tokenizer vocabulary of {vocab_size} ids: \
                     llguidance would force-allow a bit the sampler cannot emit"
                );
            }
        }
        // A test-only no-eos engine (empty set) uses llguidance's explicit
        // INVALID_TOKEN sentinel so the exhaustion path stays reachable; every
        // production constructor above supplies at least one checked id.
        let info = TokRxInfo::new(
            vocab_size as u32,
            eos_ids.first().copied().unwrap_or(INVALID_TOKEN),
        );
        let mut trie = TokTrie::from(&info, &token_bytes);
        if !eos_ids.is_empty() {
            // `with_eos_tokens` asserts in-range ids; the loop above already
            // refused every id that would trip it.
            trie = trie.with_eos_tokens(eos_ids);
        }
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let factory =
            ParserFactory::new_simple(&env).context("building the grammar parser factory")?;
        // The package's declared row is the authority, not the tokenizer file:
        // the model can carry ids the tokenizer.json does not list (a 248,320-bit
        // declared row against a 248,070-id tokenizer vocabulary on the store
        // qwen package). Those ids are unreachable for the grammar and are
        // masked off (zero words) when the row is padded; an engine vocabulary
        // WIDER than the declared row is refused, because a token outside the
        // row cannot be constrained and the runtime's shape check would reject
        // the frame anyway.
        let engine_words = vocab_size.div_ceil(32);
        if engine_words > declared_words {
            bail!(
                "the grammar engine covers {} tokens ({} words), wider than the \
                 package's declared sampling_grammar_mask row of {} words",
                vocab_size,
                engine_words,
                declared_words
            );
        }
        Ok(GrammarEngineInner {
            factory,
            vocab_size,
            mask_words: declared_words,
            eos_ids: eos_ids.to_vec(),
            skipped_stop_ids,
            schema_cache: Mutex::new(SchemaParserCache::default()),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.0.vocab_size
    }

    /// The int32 width of one mask row: exactly what the package's
    /// `sampling_grammar_mask` plan row declares, so a mismatch is caught here
    /// rather than by the runtime's "invalid shape or dtype" refusal.
    pub fn mask_words(&self) -> usize {
        self.0.mask_words
    }

    /// The declared stop ids handed to llguidance as eos, in declaration order.
    pub fn eos_ids(&self) -> &[u32] {
        &self.0.eos_ids
    }

    /// Declared stop ids the tokenizer vocabulary cannot represent. Empty on all
    /// ten latest store packages.
    pub fn skipped_stop_ids(&self) -> &[u32] {
        &self.0.skipped_stop_ids
    }

    /// Start a constrained request from a JSON Schema. The first mask's packed
    /// row follows; advance with [`GrammarRequest::consume`].
    pub fn request(&self, schema: serde_json::Value) -> Result<GrammarRequest> {
        let cache_key = serde_json::to_vec(&schema)
            .ok()
            .filter(|bytes| bytes.len() <= crate::grammar_schema::MAX_SCHEMA_BYTES);
        if let Some(key_bytes) = cache_key {
            let key_hash = fnv1a_64(&key_bytes);
            let cached = {
                let mut cache = self
                    .0
                    .schema_cache
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner());
                cache.get(key_hash, &key_bytes)
            };
            if let Some(entry) = cached {
                return Ok(GrammarRequest {
                    parser: entry.template.deep_clone(),
                    pad_words: self.0.mask_words,
                    complete: false,
                    cached_initial_step: entry.initial_step.clone(),
                });
            }

            let mut parser = self
                .0
                .factory
                .create_parser(TopLevelGrammar::from_json_schema(schema))?;
            parser.start_without_prompt();
            let fresh = parser.deep_clone();
            let (template, initial_step) = match parser.check_stop() {
                Ok(true) => (fresh, Some(CachedInitialStep::Complete)),
                Ok(false) => match parser.compute_mask() {
                    Ok(vob) => {
                        let row = Arc::<[u32]>::from(pack_vob(vob, self.0.mask_words));
                        (parser, Some(CachedInitialStep::Tokens(row)))
                    }
                    Err(_) if parser.stop_reason() == StopReason::NoExtensionBias => {
                        (fresh, Some(CachedInitialStep::Complete))
                    }
                    Err(_) => (fresh, None),
                },
                Err(_) => (fresh, None),
            };
            let req_parser = template.deep_clone();
            let req_initial = initial_step.clone();
            let entry = Arc::new(CachedSchemaEntry {
                key_hash,
                key_bytes: key_bytes.into_boxed_slice(),
                template,
                initial_step,
            });
            {
                let mut cache = self
                    .0
                    .schema_cache
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner());
                cache.insert(entry);
            }
            return Ok(GrammarRequest {
                parser: req_parser,
                pad_words: self.0.mask_words,
                complete: false,
                cached_initial_step: req_initial,
            });
        }

        let mut parser = self
            .0
            .factory
            .create_parser(TopLevelGrammar::from_json_schema(schema))?;
        parser.start_without_prompt();
        Ok(GrammarRequest {
            parser,
            pad_words: self.0.mask_words,
            complete: false,
            cached_initial_step: None,
        })
    }
}

/// One live constrained request. Masks are the packed rows the graphs read.
pub struct GrammarRequest {
    parser: TokenParser,
    /// The declared row width this request's masks pad out to.
    pad_words: usize,
    /// The grammar already ended (a sampled stop id, or no extension left).
    complete: bool,
    /// Precomputed initial [`GrammarRequest::step`] result from the engine's
    /// compiled schema cache. Valid only before any token is consumed or the
    /// parser enters a stopped state.
    cached_initial_step: Option<CachedInitialStep>,
}

impl GrammarRequest {
    /// The next step's packed int32 row, or [`GrammarStep::Complete`] when the
    /// grammar can no longer extend.
    ///
    /// llguidance reports "nothing can extend this state" as an `Err` with
    /// `StopReason::NoExtensionBias` (`tokenparser.rs:545-548`); that is how a
    /// grammar whose last output token is already consumed ends. Treating it as
    /// an error is the A10 defect — the serve loop must finish the lane normally.
    pub fn step(&mut self) -> Result<GrammarStep> {
        if self.complete {
            return Ok(GrammarStep::Complete);
        }
        if let Some(initial) = self.cached_initial_step.take() {
            if self.parser.num_tokens() == 0 && !self.parser.stopped() {
                return match initial {
                    CachedInitialStep::Tokens(row) => Ok(GrammarStep::Tokens(row.to_vec())),
                    CachedInitialStep::Complete => {
                        self.complete = true;
                        Ok(GrammarStep::Complete)
                    }
                };
            }
        }
        // The parser only enters its stopped state here: consuming a stop id
        // marks it pending, and `check_stop` turns "accepting and cannot
        // advance" into `NoExtension`/`EndOfSentence`. Both are completion.
        if self.parser.check_stop()? {
            self.complete = true;
            return Ok(GrammarStep::Complete);
        }
        match self.parser.compute_mask() {
            Ok(vob) => Ok(GrammarStep::Tokens(pack_vob(vob, self.pad_words))),
            Err(_) if self.parser.stop_reason() == StopReason::NoExtensionBias => {
                self.complete = true;
                Ok(GrammarStep::Complete)
            }
            Err(e) => Err(e),
        }
    }

    /// Whether the grammar accepts the text produced so far. An accepting state
    /// may still allow extensions (optional properties, further array items);
    /// [`GrammarRequest::step`] decides whether any remain.
    pub fn is_accepting(&mut self) -> bool {
        self.parser.is_accepting()
    }

    /// Whether the grammar has ended: a sampled stop id or no extension left.
    pub fn is_complete(&self) -> bool {
        self.complete
    }

    /// Advance the grammar with the token the sampler chose. Consuming one of
    /// the engine's eos ids ends the request ([`GrammarRequest::step`] then
    /// reports `Complete`).
    pub fn consume(&mut self, token: u32) -> Result<()> {
        if self.complete {
            bail!("the grammar is complete: no token may be consumed");
        }
        self.cached_initial_step = None;
        self.parser.consume_token(token)?;
        if self.parser.check_stop()? {
            self.complete = true;
        }
        Ok(())
    }
}

/// Pack llguidance's bit-per-token mask into the int32 row shape the package
/// reads: word `w`, bit `b` = token `32*w + b`; any bits beyond `vob.len()`
/// and any words up to `pad_words` (ids outside the tokenizer vocabulary) stay
/// zero. `toktrie::SimpleVob` already stores this exact `Vec<u32>` bitset, so
/// moving its backing vector avoids scanning up to 248k bits per step.
fn pack_vob(vob: toktrie::SimpleVob, pad_words: usize) -> Vec<u32> {
    let len = vob.len();
    let words = len.div_ceil(32);
    let mut row: Vec<u32> = vob.into();
    row.truncate(words);
    if row.len() < words {
        row.resize(words, 0);
    }
    let rem = len % 32;
    if rem != 0 && words > 0 {
        row[words - 1] &= (1u32 << rem) - 1;
    }
    if row.len() < pad_words {
        row.resize(pad_words, 0);
    }
    row
}

const fn build_byte_level_lut() -> [u16; 512] {
    let mut lut = [u16::MAX; 512];
    let mut k = 0x100usize;
    let mut b = 0usize;
    while b <= 255 {
        let self_mapped = (b >= b'!' as usize && b <= b'~' as usize)
            || (b >= 0xA1 && b <= 0xAC)
            || (b >= 0xAE && b <= 0xFF);
        let idx = if self_mapped {
            b
        } else {
            let out = k;
            k += 1;
            out
        };
        lut[idx] = b as u16;
        b += 1;
    }
    lut
}

const BYTE_LEVEL_LUT: [u16; 512] = build_byte_level_lut();

struct BorrowedStr<'a>(Cow<'a, str>);

impl<'de: 'a, 'a> Deserialize<'de> for BorrowedStr<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct BorrowedStrVisitor;
        impl<'de> Visitor<'de> for BorrowedStrVisitor {
            type Value = BorrowedStr<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a string")
            }
            fn visit_borrowed_str<E: de::Error>(
                self,
                v: &'de str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Borrowed(v)))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Owned(v.to_owned())))
            }
            fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Owned(v)))
            }
        }
        let s = deserializer.deserialize_str(BorrowedStrVisitor)?;
        Ok(BorrowedStr(match s.0 {
            Cow::Borrowed(b) => Cow::Borrowed(b),
            Cow::Owned(o) => Cow::Owned(o),
        }))
    }
}

struct VocabList<'a>(Vec<(Cow<'a, str>, usize)>);

impl<'de: 'a, 'a> Deserialize<'de> for VocabList<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct VocabVisitor<'a>(std::marker::PhantomData<&'a ()>);
        impl<'de: 'a, 'a> Visitor<'de> for VocabVisitor<'a> {
            type Value = VocabList<'a>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a vocab object mapping token strings to ids")
            }
            fn visit_map<M: MapAccess<'de>>(
                self,
                mut map: M,
            ) -> std::result::Result<Self::Value, M::Error> {
                let mut out = Vec::with_capacity(map.size_hint().unwrap_or(0));
                while let Some((k, v)) = map.next_entry::<BorrowedStr<'a>, usize>()? {
                    out.push((k.0, v));
                }
                Ok(VocabList(out))
            }
        }
        deserializer.deserialize_map(VocabVisitor(std::marker::PhantomData))
    }
}

#[derive(serde::Deserialize)]
struct MinimalAddedToken<'a> {
    id: usize,
    #[serde(borrow)]
    content: BorrowedStr<'a>,
    special: bool,
}

#[derive(serde::Deserialize)]
struct MinimalModel<'a> {
    #[serde(borrow)]
    vocab: VocabList<'a>,
}

#[derive(serde::Deserialize)]
struct MinimalTokenizerJson<'a> {
    decoder: serde_json::Value,
    #[serde(borrow)]
    added_tokens: Vec<MinimalAddedToken<'a>>,
    #[serde(borrow)]
    model: MinimalModel<'a>,
}

/// Fast zero-DOM streaming extraction of token bytes from a HuggingFace
/// `tokenizer.json`, skipping `model.merges` (hundreds of thousands of BPE
/// merge strings unused by `llguidance`) and borrowing unescaped vocab keys
/// directly from `bytes`. Returns `None` on any unusual or malformed input so
/// `token_bytes` falls back to `llguidance::token_bytes_from_tokenizer_json`
/// with identical error reporting.
fn token_bytes_fast(bytes: &[u8]) -> Option<Vec<Vec<u8>>> {
    let parsed: MinimalTokenizerJson<'_> = serde_json::from_slice(bytes).ok()?;
    let mut is_byte_level = false;
    let mut is_byte_fallback = false;
    let mut space_ch = ' ';

    let decoder = &parsed.decoder;
    if decoder["type"].as_str() == Some("ByteLevel") {
        is_byte_level = true;
    } else if decoder["type"].as_str() == Some("Sequence") {
        if let Some(decoders) = decoder["decoders"].as_array() {
            for item in decoders {
                if item["type"].as_str() == Some("ByteFallback") {
                    is_byte_fallback = true;
                } else if item["type"].as_str() == Some("Replace")
                    && item["content"].as_str() == Some(" ")
                {
                    if let Some(s) = item["pattern"]["String"].as_str() {
                        let mut chars = s.chars();
                        if let (Some(ch), None) = (chars.next(), chars.next()) {
                            space_ch = ch;
                        }
                    }
                }
            }
        }
    }
    if !is_byte_fallback && !is_byte_level {
        return None;
    }

    let mut max_id: Option<usize> = None;
    for info in &parsed.added_tokens {
        max_id = Some(max_id.map_or(info.id, |m| m.max(info.id)));
    }
    for &(_, tok_id) in &parsed.model.vocab.0 {
        max_id = Some(max_id.map_or(tok_id, |m| m.max(tok_id)));
    }
    let len = match max_id {
        None => return Some(Vec::new()),
        Some(m) if m < 16_777_216 => m + 1,
        Some(_) => return None,
    };

    let mut token_bytes = vec![Vec::new(); len];
    for info in &parsed.added_tokens {
        let src = info.content.0.as_bytes();
        let mut out = Vec::with_capacity(src.len() + usize::from(info.special));
        if info.special {
            out.push(TokTrie::SPECIAL_TOKEN_MARKER);
        }
        out.extend_from_slice(src);
        token_bytes[info.id] = out;
    }

    for (tok_name, tok_id) in parsed.model.vocab.0 {
        if !token_bytes[tok_id].is_empty() {
            continue;
        }
        let decoded = if is_byte_fallback {
            if tok_name.len() == 6 && tok_name.starts_with("<0x") && tok_name.ends_with('>') {
                let byte = u8::from_str_radix(&tok_name[3..5], 16).ok()?;
                vec![byte]
            } else if tok_name.starts_with("<0x") {
                return None;
            } else if space_ch == ' ' || !tok_name.contains(space_ch) {
                tok_name.as_bytes().to_vec()
            } else {
                tok_name.replace(space_ch, " ").into_bytes()
            }
        } else {
            let mut out = Vec::with_capacity(tok_name.len());
            for c in tok_name.chars() {
                let code = c as usize;
                if code >= BYTE_LEVEL_LUT.len() {
                    return None;
                }
                let b = BYTE_LEVEL_LUT[code];
                if b > 0xFF {
                    return None;
                }
                out.push(b as u8);
            }
            out
        };
        token_bytes[tok_id] = decoded;
    }

    Some(token_bytes)
}

fn token_bytes(bytes: &[u8]) -> Result<Vec<Vec<u8>>> {
    if let Some(tokens) = token_bytes_fast(bytes) {
        return Ok(tokens);
    }
    let json: serde_json::Value =
        serde_json::from_slice(bytes).context("tokenizer.json does not parse")?;
    token_bytes_from_tokenizer_json(&json).context("llguidance cannot read this tokenizer.json")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal ByteLevel tokenizer.json — the shape llguidance reads and the
    /// shape Qwen packages carry — small enough to reason about bit-for-bit.
    /// Vocab: ids 0..8 are the pieces `a`,`b`,`c`,`ab`,`ba`,`{"`,`"`,`:``,`}` and
    /// id 9 is the special end token.
    const TOKENIZER: &str = r#"{
        "decoder": {"type": "ByteLevel"},
        "model": {"vocab": {
            "a": 0, "b": 1, "c": 2, "ab": 3, "ba": 4,
            "{": 5, "\"": 6, ":": 7, "}": 8
        }},
        "added_tokens": [{"id": 9, "content": "<|end|>", "special": true}]
    }"#;

    fn engine() -> GrammarEngine {
        GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 9, 1).expect("fixture engine")
    }

    /// The one row a request must be offered; `Complete` here is a test failure,
    /// not a value.
    fn row(req: &mut GrammarRequest) -> Vec<u32> {
        match req.step().expect("a mask step") {
            GrammarStep::Tokens(row) => row,
            GrammarStep::Complete => panic!("the grammar completed where a row was expected"),
        }
    }

    #[test]
    fn pack_vob_matches_iter_set_entries_across_widths_and_padding() {
        fn ref_pack(vob: &toktrie::SimpleVob, pad_words: usize) -> Vec<u32> {
            let words = vob.len().div_ceil(32);
            let mut row = vec![0u32; words];
            vob.iter_set_entries(|t| {
                if let Some(word) = row.get_mut(t / 32) {
                    *word |= 1u32 << (t % 32);
                }
            });
            row.resize(pad_words, 0);
            row
        }

        for len in [0usize, 1, 7, 31, 32, 33, 63, 64, 65, 255, 1025] {
            for all_ones in [false, true] {
                let mut vob = if all_ones {
                    toktrie::SimpleVob::alloc_ones(len)
                } else {
                    toktrie::SimpleVob::alloc(len)
                };
                if !all_ones {
                    for idx in (0..len).step_by(3) {
                        vob.set(idx, true);
                    }
                    if len > 0 {
                        vob.set(len - 1, true);
                    }
                }
                let min_words = len.div_ceil(32);
                for pad in [min_words, min_words + 3] {
                    let expected = ref_pack(&vob, pad);
                    let got = pack_vob(vob.clone(), pad);
                    assert_eq!(got, expected, "len={len} all_ones={all_ones} pad={pad}");
                }
            }
        }
    }

    #[test]
    fn the_mask_row_width_is_the_declared_one_not_the_tokenizer_s() {
        // The declared row is the authority (R1): the model can carry ids the
        // tokenizer.json does not list, so the engine takes the package's
        // declared word count and pads, never derives and claim self-consistency.
        let e = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 9, 2)
            .expect("a wider declared row is legal");
        assert_eq!(e.vocab_size(), 10);
        assert_eq!(
            e.mask_words(),
            2,
            "the declared width wins over ceil(10/32)=1"
        );
        // A declared row narrower than the tokenizer vocabulary is refused: a
        // token outside the row could not be constrained.
        assert!(
            GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 9, 0).is_err(),
            "engine vocab (1 word) wider than the declared row (0 words) is refused"
        );
    }

    #[test]
    fn rows_pad_to_the_declared_width_with_unknown_ids_masked_off() {
        let e = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 9, 2)
            .expect("engine with a two-word declared row");
        let mut req = e
            .request(serde_json::json!({"enum": ["c"]}))
            .expect("schema compiles");
        assert_eq!(
            row(&mut req),
            vec![1 << 6, 0],
            "engine word 0 carries the mask; the padded second word is zero - ids the engine does not know stay forbidden"
        );
    }

    /// An object schema whose only key is "a" makes the first allowed token `{`
    /// and nothing else: the mask row is exactly bit 5.
    #[test]
    fn a_json_object_schema_masks_to_its_opening_brace() {
        let e = engine();
        let mut req = e
            .request(serde_json::json!({
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "required": ["a"],
                "additionalProperties": false
            }))
            .expect("schema compiles");
        assert_eq!(row(&mut req), vec![1 << 5], "only `{{` may open the object");
    }

    /// Advancing with the chosen token narrows the grammar: after `{`, only a
    /// property name may follow, so the free-text letters are masked off.
    #[test]
    fn consuming_the_opening_brace_narrows_to_property_names() {
        let e = engine();
        let mut req = e
            .request(serde_json::json!({
                "type": "object",
                "properties": {"ab": {"type": "number"}},
                "required": ["ab"],
                "additionalProperties": false
            }))
            .expect("schema compiles");
        req.consume(5).expect("`{` consumed");
        // Only `"` (6) can start the property name; ids 0-5 and 7-9 masked off.
        assert_eq!(
            row(&mut req),
            vec![1 << 6],
            "property names are quoted: only `\"` follows"
        );
        req.consume(6).expect("`\"` consumed");
        // The property is `ab`: `a` (0) or the piece `ab` (3) may be written.
        assert_eq!(
            row(&mut req),
            vec![(1 << 0) | (1 << 3)],
            "only `a` or the piece `ab`"
        );
    }

    /// A schema narrower than a full word still packs one row. An enum's value
    /// is a JSON string, so the mask opens with the quote token, then the
    /// spelling, then the closing quote - the engine quoting is part of what
    /// makes the mask correct, not a wrapper added outside it.
    #[test]
    fn packing_matches_the_packed_word_layout() {
        let e = engine();
        let mut req = e
            .request(serde_json::json!({"enum": ["c"]}))
            .expect("enum schema");
        assert_eq!(row(&mut req), vec![1 << 6], "the string opens with `\"`");
        req.consume(6).expect("quote consumed");
        assert_eq!(row(&mut req), vec![1 << 2], "then the spelling `c`");
        req.consume(2).expect("`c` consumed");
        assert_eq!(row(&mut req), vec![1 << 6], "then the closing `\"`");
        req.consume(6).expect("closing quote consumed");
        assert!(req.is_accepting(), "the grammar is complete");
        // The enum has no extension after the closing quote, so completion is
        // reported directly - there is no further row to sample from.
        assert_eq!(req.step().unwrap(), GrammarStep::Complete);
    }

    /// A completed grammar reports completion, not an error: the serve loop must
    /// end the lane with `stop`, never a 500 (matrix A10).
    ///
    /// The reachable path is `check_stop` (called by `consume` and `step`), which
    /// turns "accepting and cannot advance" into a stop. `step`'s
    /// `Err(NoExtensionBias)` arm is defence in depth for a parser state
    /// `check_stop` did not classify; the next test reaches the dependency's
    /// error directly and documents that condition. Built with llguidance's
    /// no-eos sentinel, which no production constructor can produce.
    #[test]
    fn a_completed_grammar_reports_completion_not_an_error() {
        let e = GrammarEngine::from_token_bytes(
            token_bytes(TOKENIZER.as_bytes()).expect("fixture tokenizer"),
            &[],
            Vec::new(),
            1,
        )
        .expect("an engine with no eos");
        let mut req = e
            .request(serde_json::json!({"enum": ["c"]}))
            .expect("enum schema");
        req.consume(6).unwrap();
        req.consume(2).unwrap();
        req.consume(6).unwrap();
        assert!(
            req.is_accepting(),
            "the enum is complete after the closing quote"
        );
        assert_eq!(
            req.step().unwrap(),
            GrammarStep::Complete,
            "a completed grammar is completion, not a 500"
        );
        assert!(req.is_complete());
        assert_eq!(
            req.step().unwrap(),
            GrammarStep::Complete,
            "completion is idempotent: a serve loop may ask again"
        );
        assert!(
            req.consume(2).is_err(),
            "a complete grammar accepts no token"
        );
    }

    /// The dependency's exhaustion signal, reached without `check_stop`: with no
    /// eos to force, computing a mask at a grammar's end returns `Err` with
    /// `StopReason::NoExtensionBias`. This is what `step`'s error arm guards; it
    /// is a backstop because the public `consume` path runs `check_stop` first
    /// and completes before a mask is computed.
    #[test]
    fn the_parser_reports_exhaustion_as_no_extension_bias() {
        let e = GrammarEngine::from_token_bytes(
            token_bytes(TOKENIZER.as_bytes()).expect("fixture tokenizer"),
            &[],
            Vec::new(),
            1,
        )
        .expect("an engine with no eos");
        let mut req = e
            .request(serde_json::json!({"enum": ["c"]}))
            .expect("enum schema");
        // Advance the raw parser: `consume` would run `check_stop` and stop first.
        for token in [6u32, 2, 6] {
            req.parser.consume_token(token).expect("a grammar byte");
        }
        assert!(req.parser.is_accepting(), "the enum is complete");
        req.parser
            .compute_mask()
            .expect_err("nothing can extend the grammar");
        assert_eq!(
            req.parser.stop_reason(),
            StopReason::NoExtensionBias,
            "the dependency's exhaustion signal is NoExtensionBias"
        );
        assert_eq!(
            req.step().unwrap(),
            GrammarStep::Complete,
            "step classifies that state as completion"
        );
    }

    /// The native API has no eos range guard, so an out-of-range id is refused
    /// here instead of panicking inside llguidance or force-allowing a bit the
    /// sampler cannot emit (earlier finding on EOS bounds; upstream C API does
    /// the same).
    #[test]
    fn an_out_of_range_eos_is_refused_before_it_reaches_the_engine() {
        for eos in [10u32, u32::MAX] {
            let err = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), eos, 1)
                .err()
                .expect("an eos outside the vocabulary is refused");
            assert!(
                format!("{err:#}").contains("outside the tokenizer vocabulary"),
                "the refusal names the bounds: {err:#}"
            );
        }
    }

    /// A package's stop set becomes the engine's eos set: every declared id
    /// inside the tokenizer vocabulary is force-allowed at accepting states that
    /// can still advance, and an id in the tokenizer gap is reported, never
    /// truncated into range.
    #[test]
    fn a_package_stop_set_wires_in_range_ids_and_names_the_gap_ids() {
        // 10 is outside this fixture's 10-id vocabulary; 9 and 8 are inside.
        let e = GrammarEngine::from_package(TOKENIZER.as_bytes(), &[10, 9, 8], 1)
            .expect("the in-range stop ids are enough to build the engine");
        assert_eq!(e.vocab_size(), 10);
        assert_eq!(e.eos_ids(), &[9, 8], "declaration order, gap id dropped");
        assert_eq!(
            e.skipped_stop_ids(),
            &[10],
            "the gap id is named, not hidden"
        );
        // A number is accepting after `1` and can still advance, so this is the
        // state where the sampler chooses between continuing and a stop id.
        let e = GrammarEngine::from_package(NUMBER.as_bytes(), &[9, 8], 1)
            .expect("number tokenizer engine");
        let mut req = e
            .request(serde_json::json!({"type": "number"}))
            .expect("number schema");
        req.consume(0).expect("`1` consumed");
        assert!(req.is_accepting(), "`1` is a complete number");
        let mask = row(&mut req);
        assert_eq!(
            mask[0] & ((1 << 9) | (1 << 8)),
            (1 << 9) | (1 << 8),
            "every wired stop id may end an accepting grammar: {mask:?}"
        );
        req.consume(9)
            .expect("the first wired stop id ends the request");
        assert!(req.is_complete());
        assert_eq!(req.step().unwrap(), GrammarStep::Complete);
        // A package whose whole stop set lies in the gap cannot terminate a
        // grammar through the sampler: refused, not silently unconstrained.
        let err = GrammarEngine::from_package(TOKENIZER.as_bytes(), &[10, 11], 1)
            .err()
            .expect("no representable stop id");
        assert!(
            format!("{err:#}").contains("none of them is inside"),
            "the refusal explains the gap: {err:#}"
        );
    }

    /// A number tokenizer with the pieces `1`,`2`,`3`,`.`,`e`,`+`,`-`,`}` and id
    /// 8 filler, plus the special stop at 9: a number is accepting after `1` and
    /// can still advance, which is the state where an eos is offered.
    const NUMBER: &str = r#"{
        "decoder": {"type": "ByteLevel"},
        "model": {"vocab": {
            "1": 0, "2": 1, "3": 2, ".": 3, "e": 4, "+": 5, "-": 6, "}": 7, "a": 8
        }},
        "added_tokens": [{"id": 9, "content": "<|end|>", "special": true}]
    }"#;

    #[test]
    fn fast_token_bytes_matches_llguidance_and_shares_tp4_engine() {
        // 1. ByteLevel with large merges array + escaped tokens matches llguidance byte-for-byte.
        let byte_level = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "vocab": {"a": 0, "b": 1, "ab": 2, "\"": 3, "Ġhello": 4},
                "merges": ["a b", "Ġ h", "e l", "l o"]
            },
            "added_tokens": [{"id": 5, "content": "<|end|>", "special": true}]
        }"#;
        let bl_val: serde_json::Value = serde_json::from_str(byte_level).unwrap();
        assert_eq!(
            token_bytes_fast(byte_level.as_bytes()).unwrap(),
            token_bytes_from_tokenizer_json(&bl_val).unwrap()
        );

        // 2. ByteFallback Sequence decoder with Replace + hex byte tokens matches llguidance.
        let byte_fallback = r#"{
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                    {"type": "ByteFallback"}
                ]
            },
            "model": {
                "vocab": {"<0x0A>": 0, "▁hi": 1, "world": 2},
                "merges": []
            },
            "added_tokens": [{"id": 3, "content": "</s>", "special": true}]
        }"#;
        let bf_val: serde_json::Value = serde_json::from_str(byte_fallback).unwrap();
        assert_eq!(
            token_bytes_fast(byte_fallback.as_bytes()).unwrap(),
            token_bytes_from_tokenizer_json(&bf_val).unwrap()
        );

        // 3. Unsupported decoder falls back cleanly with llguidance's error.
        let bad = r#"{"decoder":{"type":"Unknown"},"model":{"vocab":{}},"added_tokens":[]}"#;
        assert!(token_bytes_fast(bad.as_bytes()).is_none());
        assert!(token_bytes(bad.as_bytes()).is_err());

        // 4. Concurrent TP4 rank loads share one Arc<GrammarEngineInner> via single-flight cache.
        let bytes = Arc::new(byte_level.as_bytes().to_vec());
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let b = Arc::clone(&bytes);
                std::thread::spawn(move || GrammarEngine::from_package(&b, &[5], 1).unwrap())
            })
            .collect();
        let engines: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for other in &engines[1..] {
            assert!(
                Arc::ptr_eq(&engines[0].0, &other.0),
                "concurrent ranks must share one GrammarEngineInner"
            );
        }
        // Failed builds are never cached or poisoned.
        assert!(GrammarEngine::from_package(bad.as_bytes(), &[0], 1).is_err());
        assert!(GrammarEngine::from_package(bad.as_bytes(), &[0], 1).is_err());
    }

    #[test]
    fn sliced_bias_matches_unsliced_and_schema_cache_preserves_order_and_isolation() {
        // Multi-token JSON vocabulary covering strings, whitespace, punctuation,
        // numbers and multi-char tokens so `SlicedBiasComputer::general_slices()`
        // exercises both slice hits and complementary trie walks.
        const RICH_TOK: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {
                "{": 0, "}": 1, "\"": 2, ":": 3, ",": 4, "Ġ": 5, "Ċ": 6,
                "a": 7, "b": 8, "c": 9, "1": 10, "2": 11,
                "hello": 12, "world": 13, "Ġhello": 14, "a\"b": 15,
                "\"a\"": 16, "\"b\"": 17, "ĠĠ": 18
            }},
            "added_tokens": [{"id": 19, "content": "<|end|>", "special": true}]
        }"#;
        let tbytes = token_bytes(RICH_TOK.as_bytes()).expect("rich tokenizer bytes");
        let engine =
            GrammarEngine::from_tokenizer_json(RICH_TOK.as_bytes(), 19, 1).expect("sliced engine");

        // Build an unsliced reference factory over the exact same TokEnv.
        let info = TokRxInfo::new(tbytes.len() as u32, 19);
        let trie = TokTrie::from(&info, &tbytes).with_eos_tokens(&[19]);
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let unsliced_factory =
            ParserFactory::new(&env, toktrie::InferenceCapabilities::default(), &[])
                .expect("unsliced factory");

        let schema_ab = serde_json::json!({
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                "b": {"type": "integer"}
            },
            "required": ["a", "b"],
            "additionalProperties": false
        });
        // Trajectory: `{"a":"hello world","b":12}`
        let trajectory = [0u32, 16, 3, 2, 12, 5, 13, 2, 4, 17, 3, 10, 11, 1];
        let mut sliced_req = engine.request(schema_ab.clone()).expect("sliced req");
        let mut unsliced_parser = unsliced_factory
            .create_parser(TopLevelGrammar::from_json_schema(schema_ab.clone()))
            .expect("unsliced parser");
        unsliced_parser.start_without_prompt();

        for &tok in &trajectory {
            let got = row(&mut sliced_req);
            assert!(!unsliced_parser.check_stop().unwrap());
            let expected = pack_vob(unsliced_parser.compute_mask().unwrap(), 1);
            assert_eq!(got, expected, "sliced mask diverged before token {tok}");
            sliced_req.consume(tok).unwrap();
            unsliced_parser.consume_token(tok).unwrap();
        }
        let got_final = sliced_req.step().unwrap();
        let expected_final = if unsliced_parser.check_stop().unwrap() {
            GrammarStep::Complete
        } else {
            GrammarStep::Tokens(pack_vob(unsliced_parser.compute_mask().unwrap(), 1))
        };
        assert_eq!(got_final, expected_final);

        // Cache hit: calling `step()` twice returns the exact same initial row,
        // and two interleaved requests diverge completely independently.
        let mut req1 = engine.request(schema_ab.clone()).unwrap();
        let mut req2 = engine.request(schema_ab.clone()).unwrap();
        let init_a = row(&mut req1);
        let init_b = row(&mut req1);
        assert_eq!(init_a, init_b, "cached and live initial step must match");
        assert_eq!(row(&mut req2), init_a);
        req1.consume(0).unwrap(); // `{`
        req1.consume(16).unwrap(); // `"a"`
        req2.consume(0).unwrap(); // `{` only
        let req1_mask = row(&mut req1);
        let req2_mask = row(&mut req2);
        assert_ne!(
            req1_mask[0] & (1 << 3),
            0,
            "req1 expects `:` (or optional whitespace) after `\"a\"`"
        );
        assert_eq!(
            req2_mask[0] & (1 << 3),
            0,
            "req2 is still after `{{` and must not allow `:` or share req1's state"
        );

        // Calling `consume()` before `step()` on a cache hit invalidates cached_initial_step.
        let mut req_consume_first = engine.request(schema_ab.clone()).unwrap();
        req_consume_first.consume(0).unwrap();
        assert_eq!(row(&mut req_consume_first), req2_mask);

        // `preserve_order` key-order sensitivity: `{"a", "b"}` and `{"b", "a"}`
        // must NOT alias in the schema cache.
        let schema_ba: serde_json::Value = serde_json::from_str(
            r#"{"type":"object","properties":{"b":{"type":"integer"},"a":{"type":"string"}},"required":["a","b"],"additionalProperties":false}"#,
        )
        .unwrap();
        let mut req_ab = engine.request(schema_ab).unwrap();
        let mut req_ba = engine.request(schema_ba).unwrap();
        req_ab.consume(0).unwrap();
        req_ba.consume(0).unwrap();
        let after_brace_ab = row(&mut req_ab);
        let after_brace_ba = row(&mut req_ba);
        assert_ne!(
            after_brace_ab, after_brace_ba,
            "preserve_order property order changes the grammar and must not alias in cache"
        );
        assert_ne!(after_brace_ab[0] & (1 << 16), 0, "`\"a\"` allowed first");
        assert_eq!(after_brace_ab[0] & (1 << 17), 0, "`\"b\"` forbidden first");
        assert_ne!(after_brace_ba[0] & (1 << 17), 0, "`\"b\"` allowed first");
        assert_eq!(after_brace_ba[0] & (1 << 16), 0, "`\"a\"` forbidden first");

        // Empty-language schemas (`{"$ref": "#"}`) stay `!is_complete()` until `step()`
        // on both miss and hit, while compile-time failures (`false`) are never cached.
        for _ in 0..2 {
            let mut r = engine.request(serde_json::json!({"$ref": "#"})).unwrap();
            assert!(!r.is_complete());
            assert_eq!(r.step().unwrap(), GrammarStep::Complete);
            assert!(r.is_complete());
            assert!(engine.request(serde_json::json!(false)).is_err());
        }

        // Bounded LRU eviction: inserting > MAX_CACHED_SCHEMAS distinct schemas
        // keeps cache size capped and preserves exact masks.
        for i in 0..(MAX_CACHED_SCHEMAS + 8) {
            let s = serde_json::json!({"const": format!("a{i}")});
            let mut r = engine.request(s).unwrap();
            let _ = r.step().unwrap();
        }
        let cache_len = engine.0.schema_cache.lock().unwrap().entries.len();
        assert_eq!(cache_len, MAX_CACHED_SCHEMAS);

        // Multi-threaded concurrent admission sharing cached schemas.
        let shared_schema = serde_json::json!({"enum": ["hello", "world"]});
        let expected_row = row(&mut engine.request(shared_schema.clone()).unwrap());
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let eng = engine.clone();
                let sch = shared_schema.clone();
                let exp = expected_row.clone();
                std::thread::spawn(move || {
                    for _ in 0..8 {
                        let mut r = eng.request(sch.clone()).unwrap();
                        assert_eq!(row(&mut r), exp);
                        r.consume(2).unwrap();
                        let _ = row(&mut r);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }
}
