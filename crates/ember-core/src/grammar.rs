//! The grammar engine bridge: the package's own `tokenizer.json` in, packed
//! per-request vocabulary masks out.
//!
//! Design: `docs/50-grammar-tools-design.md`, implementation record
//! `docs/59-structured-output-slices.md`. Every store package declares a
//! `sampling_grammar_mask` int32 row of `vocab/32` words per request slot that
//! its device sampler applies; what was missing is the compiler from a schema to
//! those bits. `llguidance` is that compiler: it builds its token trie from a HF
//! `tokenizer.json` — the exact bytes the package carries — so engine token ids
//! are the package's ids by construction. This module owns the bridge; the
//! per-request state, admission enable and per-lane staging arms are the
//! following slices.

use std::borrow::{Borrow, Cow};
use std::cell::RefCell;
use std::collections::hash_map::RandomState;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, Hash, Hasher};
use std::io;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use anyhow::{bail, Context, Result};
use llguidance::api::{StopReason, TopLevelGrammar};
use llguidance::{token_bytes_from_tokenizer_json, ParserFactory, TokenParser};
use serde::de::{self, Deserialize, Deserializer, Visitor};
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
    /// serve loop ends the lane with `finish_reason: "stop"` (docs/50 slice 5).
    Complete,
}

/// Result of writing the current grammar step's bitmask directly into a
/// caller-owned packed `u32` buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrammarMaskWrite {
    /// Active bitmask written into `out[..pad_words]`; at least one token is
    /// allowed.
    Tokens,
    /// Grammar has completed (no further non-EOS extensions remain). The caller
    /// may emit [`GrammarRequest::write_eos_only_mask`] so a speculative GPU
    /// sampler terminates cleanly via EOS without emitting extra bytes.
    Complete,
}

/// Maximum distinct compiled JSON Schemas kept resident per [`GrammarEngine`].
/// Sized to cover C256–C512+ concurrent structured-output / tool-call sessions
/// without cache thrashing while keeping template memory bounded (~34 KiB per
/// additional template on a 128,001-token vocabulary: ~4.3 MiB at 64 vs
/// ~19.8 MiB at 512 per engine, ≈ +15.5 MiB/engine or ≈ +124 MiB across
/// `MAX_CACHED_ENGINES = 8`).
const MAX_CACHED_SCHEMAS: usize = 512;

/// Maximum retained capacity of the thread-local schema key serialization scratch
/// buffer, aligned with [`crate::grammar_schema::MAX_SCHEMA_BYTES`] (`256 KiB`)
/// so every cacheable schema up to the full admission cap gets zero-allocation
/// warm key serialization while keeping per-thread scratch bounded.
const TLS_KEY_BUF_CAP_LIMIT: usize = crate::grammar_schema::MAX_SCHEMA_BYTES;

const SCHEMA_NONE_SLOT: u32 = u32::MAX;

/// Per-process randomly seeded SplitMix64 hasher for schema cache keys.
///
/// Uses safe 8-byte word mixing (`chunks_exact(8)`) with zero `unsafe`,
/// resisting HashDoS via a process-wide random seed while staying much faster
/// than SipHash-1-3 on kilobyte-sized compact JSON schemas.
#[derive(Clone, Copy)]
struct SchemaKeyBuildHasher(u64);

impl Default for SchemaKeyBuildHasher {
    fn default() -> Self {
        static SEED: OnceLock<u64> = OnceLock::new();
        let seed = *SEED.get_or_init(|| RandomState::new().hash_one(0x9E37_79B9_7F4A_7C15u64));
        Self(seed)
    }
}

struct SchemaKeyHasher(u64);

#[inline]
const fn splitmix64_mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

impl Hasher for SchemaKeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        splitmix64_mix(self.0)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            h = h.rotate_left(27) ^ word;
            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            h = h.rotate_left(27) ^ u64::from_le_bytes(tail);
            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        self.0 = h;
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0 ^ (i as u64)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

impl BuildHasher for SchemaKeyBuildHasher {
    type Hasher = SchemaKeyHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        SchemaKeyHasher(self.0)
    }
}

/// Shared exact compact JSON serialization of a schema, implementing
/// `Borrow<[u8]>` with identical `Hash`/`Eq` to `[u8]` for zero-allocation
/// borrowed cache lookups.
#[derive(Clone, Eq)]
struct SchemaKey(Arc<[u8]>);

impl PartialEq for SchemaKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.as_ref() == other.0.as_ref()
    }
}

impl Hash for SchemaKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.as_ref().hash(state);
    }
}

impl Borrow<[u8]> for SchemaKey {
    #[inline]
    fn borrow(&self) -> &[u8] {
        self.0.as_ref()
    }
}

/// Fail-fast `io::Write` adapter into a reusable `Vec<u8>` that aborts
/// serialization immediately once `limit` bytes would be exceeded.
struct BoundedKeyWriter<'a> {
    out: &'a mut Vec<u8>,
    limit: usize,
}

impl io::Write for BoundedKeyWriter<'_> {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() > self.limit.saturating_sub(self.out.len()) {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "schema serialization exceeds cache limit",
            ));
        }
        self.out.extend_from_slice(buf);
        Ok(buf.len())
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

thread_local! {
    static TLS_SCHEMA_KEY_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn with_serialized_schema_key<R>(
    schema: &serde_json::Value,
    limit: usize,
    f: impl FnOnce(Option<&[u8]>) -> R,
) -> R {
    TLS_SCHEMA_KEY_BUF.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            buf.clear();
            let ok = serde_json::to_writer(
                &mut BoundedKeyWriter {
                    out: &mut buf,
                    limit,
                },
                schema,
            )
            .is_ok();
            let result = f(ok.then_some(buf.as_slice()));
            if buf.capacity() > TLS_KEY_BUF_CAP_LIMIT {
                buf.clear();
                buf.shrink_to(TLS_KEY_BUF_CAP_LIMIT);
            }
            result
        } else {
            let mut local = Vec::new();
            let ok = serde_json::to_writer(
                &mut BoundedKeyWriter {
                    out: &mut local,
                    limit,
                },
                schema,
            )
            .is_ok();
            f(ok.then_some(local.as_slice()))
        }
    })
}

#[derive(Clone)]
enum CachedInitialStep {
    Tokens(Arc<[u32]>),
    Complete,
}

struct CachedSchemaEntry {
    /// Exact compact JSON serialization of the schema, preserving `preserve_order`
    /// object key sequence and numeric spelling so distinct grammars never alias.
    key: SchemaKey,
    /// Compiled and started `TokenParser` ready to `deep_clone()` per request.
    /// When `initial_step` is `Tokens`, this parser has already run the initial
    /// `compute_mask()` (still at 0 consumed tokens, unstopped) so cloned
    /// requests inherit its warmed lexer DFA states.
    template: TokenParser,
    /// Precomputed result of the very first `step()`, when it succeeded without
    /// a non-exhaustion error.
    initial_step: Option<CachedInitialStep>,
}

type SchemaBuildWaiter = Arc<(Mutex<Option<Option<Arc<CachedSchemaEntry>>>>, Condvar)>;

struct SchemaSlot {
    entry: Arc<CachedSchemaEntry>,
    prev: u32,
    next: u32,
}

/// Compact `u32` slot-arena + O(1) intrusive doubly-linked MRU/LRU cache of
/// compiled JSON Schema templates, with per-key single-flight `in_flight`
/// coalescing so concurrent cold arrivals compile an uncached schema once.
struct SchemaParserCache {
    slots: Vec<Option<SchemaSlot>>,
    free_slots: Vec<u32>,
    /// Most-recently-used head (`SCHEMA_NONE_SLOT` when empty).
    head: u32,
    /// Least-recently-used tail (`SCHEMA_NONE_SLOT` when empty).
    tail: u32,
    live_count: usize,
    capacity: usize,
    index: HashMap<SchemaKey, u32, SchemaKeyBuildHasher>,
    in_flight: HashMap<SchemaKey, SchemaBuildWaiter, SchemaKeyBuildHasher>,
}

impl Default for SchemaParserCache {
    fn default() -> Self {
        Self::with_capacity(MAX_CACHED_SCHEMAS)
    }
}

impl SchemaParserCache {
    fn with_capacity(capacity: usize) -> Self {
        assert!(capacity > 0, "SchemaParserCache capacity must be non-zero");
        Self {
            slots: Vec::new(),
            free_slots: Vec::new(),
            head: SCHEMA_NONE_SLOT,
            tail: SCHEMA_NONE_SLOT,
            live_count: 0,
            capacity,
            index: HashMap::with_hasher(SchemaKeyBuildHasher::default()),
            in_flight: HashMap::with_hasher(SchemaKeyBuildHasher::default()),
        }
    }

    #[cfg(test)]
    #[inline]
    fn len(&self) -> usize {
        self.live_count
    }

    #[inline]
    fn unlink(&mut self, slot: u32) {
        let (prev, next) = {
            let s = self.slots[slot as usize]
                .as_mut()
                .expect("SchemaParserCache unlink live slot");
            let links = (s.prev, s.next);
            s.prev = SCHEMA_NONE_SLOT;
            s.next = SCHEMA_NONE_SLOT;
            links
        };
        if prev != SCHEMA_NONE_SLOT {
            self.slots[prev as usize]
                .as_mut()
                .expect("SchemaParserCache prev live")
                .next = next;
        } else {
            self.head = next;
        }
        if next != SCHEMA_NONE_SLOT {
            self.slots[next as usize]
                .as_mut()
                .expect("SchemaParserCache next live")
                .prev = prev;
        } else {
            self.tail = prev;
        }
    }

    #[inline]
    fn push_front(&mut self, slot: u32) {
        let old_head = self.head;
        {
            let s = self.slots[slot as usize]
                .as_mut()
                .expect("SchemaParserCache push_front live slot");
            s.prev = SCHEMA_NONE_SLOT;
            s.next = old_head;
        }
        if old_head != SCHEMA_NONE_SLOT {
            self.slots[old_head as usize]
                .as_mut()
                .expect("SchemaParserCache old_head live")
                .prev = slot;
        } else {
            self.tail = slot;
        }
        self.head = slot;
    }

    #[inline]
    fn get_borrowed(&mut self, key_bytes: &[u8]) -> Option<Arc<CachedSchemaEntry>> {
        let slot = *self.index.get(key_bytes)?;
        if self.head != slot {
            self.unlink(slot);
            self.push_front(slot);
        }
        Some(Arc::clone(
            &self.slots[slot as usize]
                .as_ref()
                .expect("SchemaParserCache live hit")
                .entry,
        ))
    }

    /// Inserts `entry` at MRU head, returning any replaced or LRU-evicted entry
    /// so the caller can drop `TokenParser` outside the mutex.
    fn insert(&mut self, entry: Arc<CachedSchemaEntry>) -> Option<Arc<CachedSchemaEntry>> {
        if let Some(&slot) = self.index.get(entry.key.0.as_ref()) {
            let old = {
                let s = self.slots[slot as usize]
                    .as_mut()
                    .expect("SchemaParserCache live overwrite");
                std::mem::replace(&mut s.entry, entry)
            };
            if self.head != slot {
                self.unlink(slot);
                self.push_front(slot);
            }
            return Some(old);
        }

        let mut evicted = None;
        if self.live_count >= self.capacity {
            let victim = self.tail;
            debug_assert_ne!(victim, SCHEMA_NONE_SLOT);
            self.unlink(victim);
            let removed = self.slots[victim as usize]
                .take()
                .expect("SchemaParserCache live victim");
            let idx_removed = self.index.remove(removed.entry.key.0.as_ref());
            debug_assert_eq!(idx_removed, Some(victim));
            self.live_count -= 1;
            self.free_slots.push(victim);
            evicted = Some(removed.entry);
        }

        let slot = if let Some(free) = self.free_slots.pop() {
            free
        } else {
            let next = self.slots.len() as u32;
            self.slots.push(None);
            next
        };
        let key = entry.key.clone();
        self.slots[slot as usize] = Some(SchemaSlot {
            entry,
            prev: SCHEMA_NONE_SLOT,
            next: SCHEMA_NONE_SLOT,
        });
        self.push_front(slot);
        let prev_idx = self.index.insert(key, slot);
        debug_assert!(prev_idx.is_none());
        self.live_count += 1;
        evicted
    }

    #[cfg(test)]
    fn assert_invariants(&self) {
        assert_eq!(self.index.len(), self.live_count);
        assert!(self.live_count <= self.capacity);
        let mut cur = self.head;
        let mut prev = SCHEMA_NONE_SLOT;
        let mut count = 0usize;
        while cur != SCHEMA_NONE_SLOT {
            let s = self.slots[cur as usize]
                .as_ref()
                .expect("SchemaParserCache list live slot");
            assert_eq!(s.prev, prev);
            assert_eq!(self.index.get(s.entry.key.0.as_ref()), Some(&cur));
            prev = cur;
            cur = s.next;
            count += 1;
        }
        assert_eq!(prev, self.tail);
        assert_eq!(count, self.live_count);
    }
}

enum SchemaLookup {
    Hit(Arc<CachedSchemaEntry>),
    Wait(SchemaBuildWaiter),
    Build(SchemaKey, SchemaBuildWaiter),
}

struct SchemaInFlightGuard<'a> {
    cache: &'a Mutex<SchemaParserCache>,
    key: SchemaKey,
    waiter: SchemaBuildWaiter,
    completed: bool,
}

impl SchemaInFlightGuard<'_> {
    fn finish_ok(mut self, entry: Arc<CachedSchemaEntry>) {
        self.completed = true;
        let evicted = {
            let mut cache = self
                .cache
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if cache
                .in_flight
                .get(self.key.0.as_ref())
                .is_some_and(|w| Arc::ptr_eq(w, &self.waiter))
            {
                cache.in_flight.remove(self.key.0.as_ref());
            }
            let ev = cache.insert(Arc::clone(&entry));
            #[cfg(test)]
            cache.assert_invariants();
            ev
        };
        // Notify waiters before dropping any evicted template outside the mutex.
        let (lock, cvar) = &*self.waiter;
        {
            let mut done = lock.lock().unwrap_or_else(|poison| poison.into_inner());
            *done = Some(Some(entry));
        }
        cvar.notify_all();
        drop(evicted);
    }
}

impl Drop for SchemaInFlightGuard<'_> {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        {
            let mut cache = self
                .cache
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if cache
                .in_flight
                .get(self.key.0.as_ref())
                .is_some_and(|w| Arc::ptr_eq(w, &self.waiter))
            {
                cache.in_flight.remove(self.key.0.as_ref());
            }
        }
        let (lock, cvar) = &*self.waiter;
        {
            let mut done = lock.lock().unwrap_or_else(|poison| poison.into_inner());
            *done = Some(None);
        }
        cvar.notify_all();
    }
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
    eos_ids: Arc<[u32]>,
    /// Declared stop ids the tokenizer vocabulary does not contain (the
    /// tokenizer gap between the tokenizer file and the model's declared
    /// vocabulary). They are never truncated into range; a request that needs
    /// them would end by grammar completion instead.
    skipped_stop_ids: Vec<u32>,
    /// Bounded LRU cache of compiled JSON Schema parser templates and their
    /// initial mask rows, keyed by exact `preserve_order` serialized schema bytes.
    schema_cache: Mutex<SchemaParserCache>,
    /// Test-only counter of actual `factory.create_parser(...)` compilations so
    /// single-flight coalescing and LRU eviction boundaries stay directly testable.
    #[cfg(test)]
    compile_count: std::sync::atomic::AtomicUsize,
}

/// One package's grammar environment: its tokenizer turned into a mask factory.
#[derive(Clone)]
pub struct GrammarEngine(Arc<GrammarEngineInner>);

const MAX_CACHED_ENGINES: usize = 8;

#[derive(Clone, PartialEq, Eq, Hash)]
enum EngineCacheKey {
    Single {
        tokenizer_sha256: [u8; 32],
        bytes_len: usize,
        sample_fp: u64,
        eos: u32,
        declared_words: usize,
    },
    Package {
        tokenizer_sha256: [u8; 32],
        bytes_len: usize,
        sample_fp: u64,
        stop_ids: Vec<u32>,
        declared_words: usize,
    },
    Tokenizer {
        uid: u64,
        stop_ids: Vec<u32>,
        declared_words: usize,
    },
}

/// Fast O(1) content fingerprint over length + head/mid/tail 64-byte slices
/// paired with `tokenizer_sha256` inside [`EngineCacheKey`] so an external
/// caller passing an unverified digest cannot accidentally alias unrelated
/// tokenizer payloads of differing length or boundary content.
#[inline]
fn tokenizer_sample_fingerprint(bytes: &[u8]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut h = FNV_OFFSET ^ (bytes.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mix = |acc: &mut u64, slice: &[u8]| {
        for &b in slice {
            *acc ^= u64::from(b);
            *acc = acc.wrapping_mul(FNV_PRIME);
        }
    };
    let head = bytes.len().min(64);
    mix(&mut h, &bytes[..head]);
    if bytes.len() > 64 {
        let mid_start = (bytes.len() / 2).saturating_sub(32);
        let mid_end = (mid_start + 64).min(bytes.len());
        mix(&mut h, &bytes[mid_start..mid_end]);
        let tail_start = bytes.len().saturating_sub(64);
        mix(&mut h, &bytes[tail_start..]);
    }
    h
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
        Self::from_tokenizer_json_with_digest(
            bytes,
            Sha256::digest(bytes).into(),
            eos,
            declared_words,
        )
    }

    /// Like [`GrammarEngine::from_tokenizer_json`], reusing a caller-verified
    /// SHA-256 digest of `bytes` so multi-consumer boot paths never hash the
    /// multi-megabyte tokenizer JSON more than once.
    ///
    /// # Preconditions
    /// `tokenizer_sha256` must equal `SHA-256(bytes)` (verified in debug builds
    /// via `debug_assert_eq!`; [`EngineCacheKey`] also mixes `bytes.len()` and
    /// a head/mid/tail content fingerprint as defense-in-depth).
    pub fn from_tokenizer_json_with_digest(
        bytes: &[u8],
        tokenizer_sha256: [u8; 32],
        eos: u32,
        declared_words: usize,
    ) -> Result<Self> {
        debug_assert_eq!(
            Sha256::digest(bytes).as_slice(),
            tokenizer_sha256.as_slice(),
            "caller-supplied tokenizer_sha256 must match SHA-256(bytes)"
        );
        let key = EngineCacheKey::Single {
            tokenizer_sha256,
            bytes_len: bytes.len(),
            sample_fp: tokenizer_sample_fingerprint(bytes),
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
        Self::from_package_with_digest(
            bytes,
            Sha256::digest(bytes).into(),
            stop_ids,
            declared_words,
        )
    }

    /// Like [`GrammarEngine::from_package`], reusing an already-verified SHA-256
    /// digest of `bytes` (e.g. from Payload-2 asset verification or a single
    /// shared boot hash) to avoid redundant multi-megabyte SHA-256 passes.
    ///
    /// # Preconditions
    /// `tokenizer_sha256` must equal `SHA-256(bytes)` (verified in debug builds
    /// via `debug_assert_eq!`; [`EngineCacheKey`] also mixes `bytes.len()` and
    /// a head/mid/tail content fingerprint as defense-in-depth).
    pub fn from_package_with_digest(
        bytes: &[u8],
        tokenizer_sha256: [u8; 32],
        stop_ids: &[u32],
        declared_words: usize,
    ) -> Result<Self> {
        debug_assert_eq!(
            Sha256::digest(bytes).as_slice(),
            tokenizer_sha256.as_slice(),
            "caller-supplied tokenizer_sha256 must match SHA-256(bytes)"
        );
        let key = EngineCacheKey::Package {
            tokenizer_sha256,
            bytes_len: bytes.len(),
            sample_fp: tokenizer_sample_fingerprint(bytes),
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

    /// Build the engine directly from an already-loaded [`crate::Tokenizer`]
    /// without re-parsing `tokenizer.json`.
    ///
    /// Handles vocabularies that contain non-ByteLevel pad/control entries in
    /// `model.vocab` (such as DeepSeek V4.1's `<｜▁pad▁｜>` at id 2) and marks
    /// special/framing control tokens as `TokTrie::SPECIAL_TOKEN_MARKER` so
    /// structured JSON masks never emit chat/reasoning/DSML control tokens
    /// while plain BPE tokens can still spell any UTF-8 string.
    pub fn from_tokenizer(
        tokenizer: &crate::Tokenizer,
        stop_ids: &[u32],
        declared_words: usize,
    ) -> Result<Self> {
        let key = EngineCacheKey::Tokenizer {
            uid: tokenizer.uid(),
            stop_ids: stop_ids.to_vec(),
            declared_words,
        };
        get_or_build_engine(key, || {
            let token_bytes = token_bytes_from_loaded_tokenizer(tokenizer);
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
            eos_ids: Arc::<[u32]>::from(eos_ids),
            skipped_stop_ids,
            schema_cache: Mutex::new(SchemaParserCache::default()),
            #[cfg(test)]
            compile_count: std::sync::atomic::AtomicUsize::new(0),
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
    /// ten flarepack-latest store packages (docs/59 measurement).
    pub fn skipped_stop_ids(&self) -> &[u32] {
        &self.0.skipped_stop_ids
    }

    /// Start a constrained request from a JSON Schema. The first mask's packed
    /// row follows; advance with [`GrammarRequest::consume`].
    pub fn request(&self, schema: serde_json::Value) -> Result<GrammarRequest> {
        let lookup = with_serialized_schema_key(
            &schema,
            crate::grammar_schema::MAX_SCHEMA_BYTES,
            |key_opt| {
                let key_bytes = key_opt?;
                let mut cache = self
                    .0
                    .schema_cache
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner());
                if let Some(entry) = cache.get_borrowed(key_bytes) {
                    return Some(SchemaLookup::Hit(entry));
                }
                if let Some(waiter) = cache.in_flight.get(key_bytes) {
                    return Some(SchemaLookup::Wait(Arc::clone(waiter)));
                }
                let key = SchemaKey(Arc::<[u8]>::from(key_bytes));
                let waiter: SchemaBuildWaiter = Arc::new((Mutex::new(None), Condvar::new()));
                cache.in_flight.insert(key.clone(), Arc::clone(&waiter));
                Some(SchemaLookup::Build(key, waiter))
            },
        );

        match lookup {
            Some(SchemaLookup::Hit(entry)) => Ok(GrammarRequest {
                parser: entry.template.deep_clone(),
                pad_words: self.0.mask_words,
                eos_ids: Arc::clone(&self.0.eos_ids),
                complete: false,
                cached_initial_step: entry.initial_step.clone(),
            }),
            Some(SchemaLookup::Wait(waiter)) => {
                let (lock, cvar) = &*waiter;
                let mut done = lock.lock().unwrap_or_else(|poison| poison.into_inner());
                while done.is_none() {
                    done = cvar.wait(done).unwrap_or_else(|poison| poison.into_inner());
                }
                if let Some(Some(entry)) = done.as_ref() {
                    return Ok(GrammarRequest {
                        parser: entry.template.deep_clone(),
                        pad_words: self.0.mask_words,
                        eos_ids: Arc::clone(&self.0.eos_ids),
                        complete: false,
                        cached_initial_step: entry.initial_step.clone(),
                    });
                }
                drop(done);
                self.compile_uncached(schema)
            }
            Some(SchemaLookup::Build(key, waiter)) => {
                let guard = SchemaInFlightGuard {
                    cache: &self.0.schema_cache,
                    key: key.clone(),
                    waiter,
                    completed: false,
                };
                #[cfg(test)]
                self.0
                    .compile_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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
                    key,
                    template,
                    initial_step,
                });
                guard.finish_ok(entry);
                Ok(GrammarRequest {
                    parser: req_parser,
                    pad_words: self.0.mask_words,
                    eos_ids: Arc::clone(&self.0.eos_ids),
                    complete: false,
                    cached_initial_step: req_initial,
                })
            }
            None => self.compile_uncached(schema),
        }
    }

    fn compile_uncached(&self, schema: serde_json::Value) -> Result<GrammarRequest> {
        #[cfg(test)]
        self.0
            .compile_count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut parser = self
            .0
            .factory
            .create_parser(TopLevelGrammar::from_json_schema(schema))?;
        parser.start_without_prompt();
        Ok(GrammarRequest {
            parser,
            pad_words: self.0.mask_words,
            eos_ids: Arc::clone(&self.0.eos_ids),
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
    /// Engine EOS stop ids allowed to terminate a completed grammar.
    eos_ids: Arc<[u32]>,
    /// The grammar already ended (a sampled stop id, or no extension left).
    complete: bool,
    /// Precomputed initial [`GrammarRequest::step`] result from the engine's
    /// compiled schema cache. Valid only before any token is consumed or the
    /// parser enters a stopped state.
    cached_initial_step: Option<CachedInitialStep>,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<GrammarEngine>();
    assert_send_sync::<GrammarRequest>();
};

impl GrammarRequest {
    /// Deep-clone this request's parser state so another TP rank can advance
    /// independently from the exact same grammar position without recompiling
    /// the schema or sharing mutable parser state.
    pub fn deep_clone(&self) -> Self {
        Self {
            parser: self.parser.deep_clone(),
            pad_words: self.pad_words,
            eos_ids: Arc::clone(&self.eos_ids),
            complete: self.complete,
            cached_initial_step: self.cached_initial_step.clone(),
        }
    }

    /// Declared packed mask width in `u32` words.
    #[inline]
    pub fn pad_words(&self) -> usize {
        self.pad_words
    }

    /// Engine EOS token ids that cleanly terminate a completed grammar.
    #[inline]
    pub fn eos_ids(&self) -> &[u32] {
        &self.eos_ids
    }

    /// Write an EOS-only bitmask (`eos_ids` set to 1, every other bit 0) into
    /// `out[..pad_words]`. Used when a speculative verifier reaches a completed
    /// grammar position before the GPU has sampled EOS.
    pub fn write_eos_only_mask(&self, out: &mut [u32]) {
        let len = self.pad_words.min(out.len());
        out[..len].fill(0);
        for &id in self.eos_ids.iter() {
            let word = (id as usize) / 32;
            if word < len {
                out[word] |= 1u32 << (id % 32);
            }
        }
    }

    /// Write the current step's packed bitmask directly into `out[..pad_words]`
    /// without allocating an intermediate `Vec<u32>`.
    pub fn write_mask_into(&mut self, out: &mut [u32]) -> Result<GrammarMaskWrite> {
        anyhow::ensure!(
            out.len() >= self.pad_words,
            "grammar mask target buffer ({} words) is narrower than pad_words ({})",
            out.len(),
            self.pad_words
        );
        if self.complete {
            return Ok(GrammarMaskWrite::Complete);
        }
        if let Some(initial) = &self.cached_initial_step {
            if self.parser.num_tokens() == 0 && !self.parser.stopped() {
                return match initial {
                    CachedInitialStep::Tokens(row) => {
                        out[..self.pad_words].copy_from_slice(&row[..self.pad_words]);
                        Ok(GrammarMaskWrite::Tokens)
                    }
                    CachedInitialStep::Complete => {
                        self.complete = true;
                        Ok(GrammarMaskWrite::Complete)
                    }
                };
            }
        }
        if self.parser.check_stop()? {
            self.complete = true;
            return Ok(GrammarMaskWrite::Complete);
        }
        match self.parser.compute_mask() {
            Ok(vob) => {
                copy_vob_into(&vob, &mut out[..self.pad_words]);
                Ok(GrammarMaskWrite::Tokens)
            }
            Err(_) if self.parser.stop_reason() == StopReason::NoExtensionBias => {
                self.complete = true;
                Ok(GrammarMaskWrite::Complete)
            }
            Err(e) => Err(e),
        }
    }

    /// Roll back the last `n_tokens` consumed tokens (used by speculative
    /// verification to rewind rejected draft tails in place without cloning the
    /// parser).
    pub fn rollback(&mut self, n_tokens: usize) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        self.parser.rollback(n_tokens)?;
        self.complete = false;
        self.cached_initial_step = None;
        Ok(())
    }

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

fn copy_vob_into(vob: &toktrie::SimpleVob, out: &mut [u32]) {
    let len = vob.len();
    let words = len.div_ceil(32).min(out.len());
    let src = vob.as_slice();
    let copy_n = src.len().min(words);
    out[..copy_n].copy_from_slice(&src[..copy_n]);
    if copy_n < out.len() {
        out[copy_n..].fill(0);
    }
    let rem = len % 32;
    if rem != 0 && words > 0 && words == len.div_ceil(32) {
        out[words - 1] &= (1u32 << rem) - 1;
    }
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

#[derive(serde::Deserialize)]
struct MinimalAddedToken<'a> {
    id: usize,
    #[serde(borrow)]
    content: BorrowedStr<'a>,
    special: bool,
}

#[inline(always)]
fn json_is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

#[inline(always)]
fn json_skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && json_is_ws(bytes[*pos]) {
        *pos += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn grammar_has_avx2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let yes = std::arch::is_x86_feature_detected!("avx2");
            STATE.store(if yes { 1 } else { 2 }, Ordering::Relaxed);
            yes
        }
    }
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn grammar_ascii_prefix_avx2(bytes: &[u8]) -> usize {
    use std::arch::x86_64::*;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;
    while i + 64 <= len {
        // SAFETY: `i + 64 <= len` guarantees 64 readable bytes at `ptr.add(i)`.
        let v0 = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        // SAFETY: `i + 64 <= len` guarantees 32 readable bytes at `ptr.add(i + 32)`.
        let v1 = unsafe { _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>()) };
        if _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) != 0 {
            break;
        }
        i += 64;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len` guarantees 32 readable bytes at `ptr.add(i)`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        if _mm256_movemask_epi8(v) != 0 {
            break;
        }
        i += 32;
    }
    i
}

#[inline]
fn grammar_is_valid_utf8_fast(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if bytes.len() >= 32 && grammar_has_avx2() {
        let mut pos = 0usize;
        while pos < bytes.len() {
            // SAFETY: `grammar_has_avx2()` confirmed AVX2 support.
            pos += unsafe { grammar_ascii_prefix_avx2(&bytes[pos..]) };
            while pos < bytes.len() && bytes[pos] < 0x80 {
                pos += 1;
            }
            if pos == bytes.len() {
                return true;
            }
            let start = pos;
            while pos < bytes.len() && bytes[pos] >= 0x80 {
                pos += 1;
            }
            if std::str::from_utf8(&bytes[start..pos]).is_err() {
                return false;
            }
        }
        return true;
    }
    std::str::from_utf8(bytes).is_ok()
}

#[inline(always)]
fn json_find_string_special_swar(bytes: &[u8], mut pos: usize) -> (usize, bool) {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const CTRL: u64 = u64::from_ne_bytes([0x20; 8]);
    const QUOTES: u64 = u64::from_ne_bytes([b'"'; 8]);
    const SLASHES: u64 = u64::from_ne_bytes([b'\\'; 8]);
    let mut hi_or = 0u64;
    while pos + 8 <= bytes.len() {
        let word = u64::from_ne_bytes(bytes[pos..pos + 8].try_into().expect("8 bytes"));
        let q = word ^ QUOTES;
        let s = word ^ SLASHES;
        let hits = (q.wrapping_sub(LO) & !q & HI)
            | (s.wrapping_sub(LO) & !s & HI)
            | (word.wrapping_sub(CTRL) & !word & HI);
        if hits != 0 {
            #[cfg(target_endian = "little")]
            {
                let lane = (hits.trailing_zeros() as usize) >> 3;
                let prefix_mask = if lane == 0 {
                    0
                } else {
                    u64::MAX >> (64 - lane * 8)
                };
                hi_or |= (word & prefix_mask) & HI;
                return (pos + lane, hi_or != 0);
            }
            #[cfg(not(target_endian = "little"))]
            {
                break;
            }
        }
        hi_or |= word & HI;
        pos += 8;
    }
    let mut non_ascii = hi_or != 0;
    while pos < bytes.len() {
        let b = bytes[pos];
        if b == b'"' || b == b'\\' || b < 0x20 {
            return (pos, non_ascii);
        }
        if b >= 0x80 {
            non_ascii = true;
        }
        pos += 1;
    }
    (pos, non_ascii)
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn json_find_string_special_avx2(bytes: &[u8], mut pos: usize) -> (usize, bool) {
    use std::arch::x86_64::*;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let v_ctrl_hi = _mm256_set1_epi8(0x1f);
    let v_quot = _mm256_set1_epi8(b'"' as i8);
    let v_bslash = _mm256_set1_epi8(b'\\' as i8);
    let mut hi_or = _mm256_setzero_si256();
    while pos + 32 <= len {
        // SAFETY: `pos + 32 <= len` guarantees 32 readable bytes at `ptr.add(pos)`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(pos).cast::<__m256i>()) };
        let is_ctrl = _mm256_cmpeq_epi8(_mm256_max_epu8(v, v_ctrl_hi), v_ctrl_hi);
        let is_quot = _mm256_cmpeq_epi8(v, v_quot);
        let is_bslash = _mm256_cmpeq_epi8(v, v_bslash);
        let any = _mm256_or_si256(is_ctrl, _mm256_or_si256(is_quot, is_bslash));
        let mask = _mm256_movemask_epi8(any) as u32;
        if mask != 0 {
            let lane = mask.trailing_zeros();
            let prefix_hi = if lane == 0 {
                0
            } else {
                (_mm256_movemask_epi8(v) as u32) & ((1u32 << lane) - 1)
            };
            let non_ascii = _mm256_movemask_epi8(hi_or) != 0 || prefix_hi != 0;
            return (pos + lane as usize, non_ascii);
        }
        hi_or = _mm256_or_si256(hi_or, v);
        pos += 32;
    }
    let prev_na = _mm256_movemask_epi8(hi_or) != 0;
    let (hit, tail_na) = json_find_string_special_swar(bytes, pos);
    (hit, prev_na || tail_na)
}

#[inline(always)]
fn json_find_string_special_tracked(bytes: &[u8], pos: usize) -> (usize, bool) {
    #[cfg(target_arch = "x86_64")]
    if bytes.len().saturating_sub(pos) >= 32 && grammar_has_avx2() {
        // SAFETY: `grammar_has_avx2()` confirmed AVX2 support.
        return unsafe { json_find_string_special_avx2(bytes, pos) };
    }
    json_find_string_special_swar(bytes, pos)
}

#[inline(always)]
fn json_find_string_special(bytes: &[u8], pos: usize) -> usize {
    json_find_string_special_tracked(bytes, pos).0
}

/// Strictly validate and skip one RFC 8259 JSON string (control bytes, escape
/// sequences, UTF-16 surrogate pairs, and UTF-8 validity).
fn json_skip_string(bytes: &[u8], pos: &mut usize) -> Option<(std::ops::Range<usize>, bool)> {
    if bytes.get(*pos) != Some(&b'"') {
        return None;
    }
    *pos += 1;
    let start = *pos;
    let mut escaped = false;
    let mut saw_non_ascii = false;
    loop {
        let (hit, non_ascii) = json_find_string_special_tracked(bytes, *pos);
        saw_non_ascii |= non_ascii;
        if hit >= bytes.len() {
            return None;
        }
        match bytes[hit] {
            b'"' => {
                if saw_non_ascii && !grammar_is_valid_utf8_fast(&bytes[start..hit]) {
                    return None;
                }
                *pos = hit + 1;
                return Some((start..hit, escaped));
            }
            b'\\' => {
                escaped = true;
                let esc = *bytes.get(hit + 1)?;
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                        *pos = hit + 2;
                    }
                    b'u' => {
                        let code = parse_hex4(bytes, hit + 2)?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if bytes.get(hit + 6) != Some(&b'\\')
                                || bytes.get(hit + 7) != Some(&b'u')
                            {
                                return None;
                            }
                            let low = parse_hex4(bytes, hit + 8)?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return None;
                            }
                            *pos = hit + 12;
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return None;
                        } else {
                            *pos = hit + 6;
                        }
                    }
                    _ => return None,
                }
            }
            _ => return None,
        }
    }
}

/// Strictly validate and skip one RFC 8259 JSON number.
fn json_skip_number(bytes: &[u8], pos: &mut usize) -> Option<()> {
    let start = *pos;
    if bytes.get(*pos) == Some(&b'-') {
        *pos += 1;
    }
    let int_start = *pos;
    match *bytes.get(*pos)? {
        b'0' => *pos += 1,
        b'1'..=b'9' => {
            *pos += 1;
            while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
                *pos += 1;
            }
        }
        _ => return None,
    }
    let int_digits = *pos - int_start;
    let mut is_float = false;
    if bytes.get(*pos) == Some(&b'.') {
        is_float = true;
        *pos += 1;
        let frac_start = *pos;
        while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
            *pos += 1;
        }
        if *pos == frac_start {
            return None;
        }
    }
    let has_exp = matches!(bytes.get(*pos), Some(b'e' | b'E'));
    if has_exp {
        is_float = true;
        *pos += 1;
        if matches!(bytes.get(*pos), Some(b'+' | b'-')) {
            *pos += 1;
        }
        let exp_start = *pos;
        while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
            *pos += 1;
        }
        if *pos == exp_start {
            return None;
        }
    }
    if *pos - start > 64 {
        return None;
    }
    if has_exp {
        serde_json::from_slice::<serde_json::Number>(&bytes[start..*pos]).ok()?;
    } else if !is_float && int_digits > 18 {
        return None;
    }
    Some(())
}

/// Strictly validate and skip any RFC 8259 JSON value (including UTF-8 validity
/// on every string and recursion depth strictly below `serde_json`'s 128 limit).
fn json_skip_value(bytes: &[u8], pos: &mut usize) -> Option<()> {
    json_skip_value_depth(bytes, pos, 0)
}

fn json_skip_value_depth(bytes: &[u8], pos: &mut usize, depth: usize) -> Option<()> {
    const MAX_DEPTH: usize = 64;
    if depth >= MAX_DEPTH {
        return None;
    }
    json_skip_ws(bytes, pos);
    match *bytes.get(*pos)? {
        b'"' => {
            json_skip_string(bytes, pos)?;
            Some(())
        }
        b'-' | b'0'..=b'9' => json_skip_number(bytes, pos),
        b't' => {
            if bytes.get(*pos..*pos + 4) == Some(b"true") {
                *pos += 4;
                Some(())
            } else {
                None
            }
        }
        b'f' => {
            if bytes.get(*pos..*pos + 5) == Some(b"false") {
                *pos += 5;
                Some(())
            } else {
                None
            }
        }
        b'n' => {
            if bytes.get(*pos..*pos + 4) == Some(b"null") {
                *pos += 4;
                Some(())
            } else {
                None
            }
        }
        b'{' => {
            *pos += 1;
            json_skip_ws(bytes, pos);
            if bytes.get(*pos) == Some(&b'}') {
                *pos += 1;
                return Some(());
            }
            loop {
                json_skip_string(bytes, pos)?;
                json_skip_ws(bytes, pos);
                if bytes.get(*pos) != Some(&b':') {
                    return None;
                }
                *pos += 1;
                json_skip_value_depth(bytes, pos, depth + 1)?;
                json_skip_ws(bytes, pos);
                match *bytes.get(*pos)? {
                    b',' => {
                        *pos += 1;
                        json_skip_ws(bytes, pos);
                    }
                    b'}' => {
                        *pos += 1;
                        return Some(());
                    }
                    _ => return None,
                }
            }
        }
        b'[' => {
            *pos += 1;
            json_skip_ws(bytes, pos);
            if bytes.get(*pos) == Some(&b']') {
                *pos += 1;
                return Some(());
            }
            loop {
                json_skip_value_depth(bytes, pos, depth + 1)?;
                json_skip_ws(bytes, pos);
                match *bytes.get(*pos)? {
                    b',' => {
                        *pos += 1;
                        json_skip_ws(bytes, pos);
                    }
                    b']' => {
                        *pos += 1;
                        return Some(());
                    }
                    _ => return None,
                }
            }
        }
        _ => None,
    }
}

/// Strictly validate and skip `model.merges` (`["a b", ...]` or
/// `[["a","b"], ...]`) with full RFC 8259 and UTF-8 checks on every entry.
fn json_skip_merges_array(bytes: &[u8], pos: &mut usize) -> Option<()> {
    if bytes.get(*pos) != Some(&b'[') {
        return json_skip_value(bytes, pos);
    }
    let arr_start = *pos;
    *pos += 1;
    json_skip_ws(bytes, pos);
    match *bytes.get(*pos)? {
        b']' => {
            *pos += 1;
            Some(())
        }
        b'"' => loop {
            json_skip_string(bytes, pos)?;
            json_skip_ws(bytes, pos);
            match *bytes.get(*pos)? {
                b',' => {
                    *pos += 1;
                    json_skip_ws(bytes, pos);
                    if bytes.get(*pos) != Some(&b'"') {
                        return None;
                    }
                }
                b']' => {
                    *pos += 1;
                    return Some(());
                }
                _ => return None,
            }
        },
        b'[' => loop {
            if bytes.get(*pos) != Some(&b'[') {
                return None;
            }
            *pos += 1;
            json_skip_ws(bytes, pos);
            json_skip_string(bytes, pos)?;
            json_skip_ws(bytes, pos);
            if bytes.get(*pos) != Some(&b',') {
                return None;
            }
            *pos += 1;
            json_skip_ws(bytes, pos);
            json_skip_string(bytes, pos)?;
            json_skip_ws(bytes, pos);
            if bytes.get(*pos) != Some(&b']') {
                return None;
            }
            *pos += 1;
            json_skip_ws(bytes, pos);
            match *bytes.get(*pos)? {
                b',' => {
                    *pos += 1;
                    json_skip_ws(bytes, pos);
                }
                b']' => {
                    *pos += 1;
                    return Some(());
                }
                _ => return None,
            }
        },
        _ => {
            *pos = arr_start;
            json_skip_value(bytes, pos)
        }
    }
}

#[inline(always)]
fn hex_nibble(b: u8) -> Option<u16> {
    match b {
        b'0'..=b'9' => Some(u16::from(b - b'0')),
        b'a'..=b'f' => Some(u16::from(b - b'a' + 10)),
        b'A'..=b'F' => Some(u16::from(b - b'A' + 10)),
        _ => None,
    }
}

#[inline]
fn parse_hex4(bytes: &[u8], pos: usize) -> Option<u16> {
    if pos + 4 > bytes.len() {
        return None;
    }
    Some(
        (hex_nibble(bytes[pos])? << 12)
            | (hex_nibble(bytes[pos + 1])? << 8)
            | (hex_nibble(bytes[pos + 2])? << 4)
            | hex_nibble(bytes[pos + 3])?,
    )
}

fn parse_vocab_str_bytes<'a>(
    bytes: &'a [u8],
    pos: &mut usize,
    scratch: &'a mut String,
) -> Option<&'a [u8]> {
    if bytes.get(*pos) != Some(&b'"') {
        return None;
    }
    *pos += 1;
    let start = *pos;
    let hit = json_find_string_special(bytes, *pos);
    if hit >= bytes.len() {
        return None;
    }
    let first = bytes[hit];
    if first == b'"' {
        *pos = hit + 1;
        return Some(&bytes[start..hit]);
    }
    if first < 0x20 {
        return None;
    }

    scratch.clear();
    scratch.push_str(std::str::from_utf8(&bytes[start..hit]).ok()?);
    let mut cur = hit;
    loop {
        if cur >= bytes.len() {
            return None;
        }
        match bytes[cur] {
            b'"' => {
                *pos = cur + 1;
                return Some(scratch.as_bytes());
            }
            b'\\' => {
                cur += 1;
                let esc = *bytes.get(cur)?;
                cur += 1;
                match esc {
                    b'"' => scratch.push('"'),
                    b'\\' => scratch.push('\\'),
                    b'/' => scratch.push('/'),
                    b'b' => scratch.push('\u{0008}'),
                    b'f' => scratch.push('\u{000C}'),
                    b'n' => scratch.push('\n'),
                    b'r' => scratch.push('\r'),
                    b't' => scratch.push('\t'),
                    b'u' => {
                        let code = parse_hex4(bytes, cur)?;
                        cur += 4;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if bytes.get(cur) != Some(&b'\\') || bytes.get(cur + 1) != Some(&b'u') {
                                return None;
                            }
                            cur += 2;
                            let low = parse_hex4(bytes, cur)?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return None;
                            }
                            cur += 4;
                            let cp = 0x10000
                                + ((u32::from(code) - 0xD800) << 10)
                                + (u32::from(low) - 0xDC00);
                            scratch.push(char::from_u32(cp)?);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return None;
                        } else {
                            scratch.push(char::from_u32(u32::from(code))?);
                        }
                    }
                    _ => return None,
                }
                let next = json_find_string_special(bytes, cur);
                if next >= bytes.len() {
                    return None;
                }
                if next > cur {
                    scratch.push_str(std::str::from_utf8(&bytes[cur..next]).ok()?);
                }
                cur = next;
            }
            _ => return None,
        }
    }
}

#[inline]
fn parse_json_usize(bytes: &[u8], pos: &mut usize) -> Option<usize> {
    let first = *bytes.get(*pos)?;
    let d0 = first.wrapping_sub(b'0');
    if d0 > 9 {
        return None;
    }
    *pos += 1;
    let mut val = usize::from(d0);
    if first == b'0' {
        if let Some(&next) = bytes.get(*pos) {
            if next.is_ascii_digit() || matches!(next, b'.' | b'e' | b'E') {
                return None;
            }
        }
        return Some(0);
    }
    let mut digits = 1usize;
    while let Some(&b) = bytes.get(*pos) {
        let d = b.wrapping_sub(b'0');
        if d <= 9 {
            if digits < 9 {
                val = val * 10 + usize::from(d);
            } else {
                val = val.checked_mul(10)?.checked_add(usize::from(d))?;
            }
            digits += 1;
            *pos += 1;
        } else if matches!(b, b'.' | b'e' | b'E') {
            return None;
        } else {
            break;
        }
    }
    Some(val)
}

/// Fast byte-level GPT-2 ByteLevel inverse decode into a stack buffer (no
/// `str::chars()` decoding, exact-sized `Vec<u8>` output). Also validates UTF-8
/// continuation bits (`(b1 & 0xC0) == 0x80`) on every 2-byte sequence so any
/// invalid UTF-8 returns `None`.
#[inline]
fn decode_byte_level_token(bytes: &[u8], stack: &mut [u8; 64]) -> Option<Vec<u8>> {
    let n = bytes.len();
    if n <= stack.len() {
        let mut out_len = 0usize;
        let mut i = 0usize;
        while i < n {
            let b = bytes[i];
            if (b'!'..=b'~').contains(&b) {
                stack[out_len] = b;
                out_len += 1;
                i += 1;
            } else if (0xC2..=0xC5).contains(&b) && i + 1 < n {
                let b1 = bytes[i + 1];
                if (b1 & 0xC0) != 0x80 {
                    return None;
                }
                let code = (((b & 0x1F) as usize) << 6) | ((b1 & 0x3F) as usize);
                let dec = BYTE_LEVEL_LUT[code];
                if dec > 0xFF {
                    return None;
                }
                stack[out_len] = dec as u8;
                out_len += 1;
                i += 2;
            } else {
                return None;
            }
        }
        return Some(stack[..out_len].to_vec());
    }
    let mut out = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        let b = bytes[i];
        if (b'!'..=b'~').contains(&b) {
            out.push(b);
            i += 1;
        } else if (0xC2..=0xC5).contains(&b) && i + 1 < n {
            let b1 = bytes[i + 1];
            if (b1 & 0xC0) != 0x80 {
                return None;
            }
            let code = (((b & 0x1F) as usize) << 6) | ((b1 & 0x3F) as usize);
            let dec = BYTE_LEVEL_LUT[code];
            if dec > 0xFF {
                return None;
            }
            out.push(dec as u8);
            i += 2;
        } else {
            return None;
        }
    }
    Some(out)
}

#[derive(Clone, Copy)]
struct FastDecoderSpec {
    is_byte_fallback: bool,
    space_ch: char,
}

fn parse_fast_decoder_spec(slice: &[u8]) -> Option<FastDecoderSpec> {
    let decoder: serde_json::Value = serde_json::from_slice(slice).ok()?;
    let mut is_byte_level = false;
    let mut is_byte_fallback = false;
    let mut space_ch = ' ';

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
    Some(FastDecoderSpec {
        is_byte_fallback,
        space_ch,
    })
}

struct PreparedAddedTokens {
    token_bytes: Vec<Vec<u8>>,
    added_ids: Vec<usize>,
    max_id: Option<usize>,
}

fn parse_prepared_added_tokens(
    slice: &[u8],
    remaining_bytes: usize,
) -> Option<PreparedAddedTokens> {
    let added_tokens: Vec<MinimalAddedToken<'_>> = serde_json::from_slice(slice).ok()?;
    let mut max_id: Option<usize> = None;
    let mut added_ids = Vec::with_capacity(added_tokens.len());
    for info in &added_tokens {
        if info.id >= 16_777_216 {
            return None;
        }
        max_id = Some(max_id.map_or(info.id, |m| m.max(info.id)));
        added_ids.push(info.id);
    }
    added_ids.sort_unstable();
    added_ids.dedup();

    // Estimate vocab count from remaining JSON bytes (~32 B/entry including merges)
    // to avoid reallocating the outer `Vec<Vec<u8>>` during streaming decode.
    let est_vocab = (remaining_bytes / 32).min(16_777_216);
    let initial_len = max_id.map_or(0, |m| m + 1).max(est_vocab);
    let mut token_bytes = vec![Vec::new(); initial_len];
    for info in &added_tokens {
        let src = info.content.0.as_bytes();
        let mut out = Vec::with_capacity(src.len() + usize::from(info.special));
        if info.special {
            out.push(TokTrie::SPECIAL_TOKEN_MARKER);
        }
        out.extend_from_slice(src);
        token_bytes[info.id] = out;
    }
    Some(PreparedAddedTokens {
        token_bytes,
        added_ids,
        max_id,
    })
}

/// Stream-decode a JSON `"vocab": { ... }` object directly into `prepared`,
/// advancing `pos` past the closing `}` in one single pass (no pre-scan).
fn parse_vocab_object_direct(
    bytes: &[u8],
    pos: &mut usize,
    spec: FastDecoderSpec,
    prepared: &mut PreparedAddedTokens,
) -> Option<()> {
    if bytes.get(*pos) != Some(&b'{') {
        return None;
    }
    *pos += 1;
    let vocab_start = *pos;
    json_skip_ws(bytes, pos);
    if bytes.get(*pos) == Some(&b'}') {
        *pos += 1;
        return Some(());
    }

    let mut scratch = String::new();
    let mut stack = [0u8; 64];
    loop {
        let tok_raw = parse_vocab_str_bytes(bytes, pos, &mut scratch)?;
        json_skip_ws(bytes, pos);
        if bytes.get(*pos) != Some(&b':') {
            return None;
        }
        *pos += 1;
        json_skip_ws(bytes, pos);
        let tok_id = parse_json_usize(bytes, pos)?;
        if tok_id >= 16_777_216 {
            return None;
        }
        prepared.max_id = Some(prepared.max_id.map_or(tok_id, |m| m.max(tok_id)));
        if tok_id >= prepared.token_bytes.len() {
            prepared.token_bytes.resize_with(tok_id + 1, Vec::new);
        }
        if !prepared.token_bytes[tok_id].is_empty() {
            if prepared.added_ids.binary_search(&tok_id).is_err() {
                // Duplicate vocab ID not already pinned by `added_tokens`: fall
                // back to `llguidance` so BTreeMap key-order precedence matches.
                return None;
            }
            if std::str::from_utf8(tok_raw).is_err() {
                return None;
            }
        } else if spec.is_byte_fallback {
            let tok_name = std::str::from_utf8(tok_raw).ok()?;
            let decoded =
                if tok_name.len() == 6 && tok_name.starts_with("<0x") && tok_name.ends_with('>') {
                    let byte = u8::from_str_radix(&tok_name[3..5], 16).ok()?;
                    vec![byte]
                } else if tok_name.starts_with("<0x") {
                    return None;
                } else if spec.space_ch == ' ' || !tok_name.contains(spec.space_ch) {
                    tok_name.as_bytes().to_vec()
                } else {
                    tok_name.replace(spec.space_ch, " ").into_bytes()
                };
            prepared.token_bytes[tok_id] = decoded;
        } else {
            prepared.token_bytes[tok_id] = decode_byte_level_token(tok_raw, &mut stack)?;
        }

        json_skip_ws(bytes, pos);
        match *bytes.get(*pos)? {
            b',' => {
                *pos += 1;
                json_skip_ws(bytes, pos);
                if bytes.get(*pos) == Some(&b'}') {
                    // Trailing comma: fall back so serde_json reports the exact error.
                    return None;
                }
            }
            b'}' => {
                if spec.is_byte_fallback {
                    std::str::from_utf8(&bytes[vocab_start..*pos]).ok()?;
                }
                *pos += 1;
                return Some(());
            }
            _ => return None,
        }
    }
}

/// Fast zero-DOM single-pass extraction of token bytes from a HuggingFace
/// `tokenizer.json`: streams `model.vocab` in one pass directly into exact-sized
/// `Vec<u8>` slots via stack-buffered `BYTE_LEVEL_LUT` decoding (no intermediate
/// `Vec<(Cow<str>, usize)>`, no `str::chars()`, no double-scan), and strictly
/// validates all skipped sections and `model.merges` (full RFC 8259 syntax and
/// UTF-8 checks accelerated with AVX2 / SWAR string scanning). Returns `None` on
/// any unusual or malformed input so `token_bytes` falls back cleanly to
/// `llguidance::token_bytes_from_tokenizer_json`.
fn token_bytes_fast(bytes: &[u8]) -> Option<Vec<Vec<u8>>> {
    let mut pos = 0usize;
    json_skip_ws(bytes, &mut pos);
    if bytes.get(pos) != Some(&b'{') {
        return None;
    }
    pos += 1;

    let mut decoder_spec: Option<FastDecoderSpec> = None;
    let mut prepared: Option<PreparedAddedTokens> = None;
    let mut deferred_vocab: Option<usize> = None;
    let mut seen_model = false;
    let mut seen_vocab = false;

    loop {
        json_skip_ws(bytes, &mut pos);
        match *bytes.get(pos)? {
            b'}' => {
                pos += 1;
                break;
            }
            b'"' => {}
            _ => return None,
        }
        let (key_range, key_esc) = json_skip_string(bytes, &mut pos)?;
        json_skip_ws(bytes, &mut pos);
        if bytes.get(pos) != Some(&b':') {
            return None;
        }
        pos += 1;
        json_skip_ws(bytes, &mut pos);

        let key = &bytes[key_range];
        if !key_esc && key == b"decoder" {
            if decoder_spec.is_some() {
                return None;
            }
            let start = pos;
            json_skip_value(bytes, &mut pos)?;
            decoder_spec = Some(parse_fast_decoder_spec(&bytes[start..pos])?);
        } else if !key_esc && key == b"added_tokens" {
            if prepared.is_some() {
                return None;
            }
            let start = pos;
            json_skip_value(bytes, &mut pos)?;
            prepared = Some(parse_prepared_added_tokens(
                &bytes[start..pos],
                bytes.len().saturating_sub(pos),
            )?);
        } else if !key_esc && key == b"model" {
            if seen_model || bytes.get(pos) != Some(&b'{') {
                return None;
            }
            seen_model = true;
            pos += 1;
            loop {
                json_skip_ws(bytes, &mut pos);
                match *bytes.get(pos)? {
                    b'}' => {
                        pos += 1;
                        break;
                    }
                    b'"' => {}
                    _ => return None,
                }
                let (mkey_range, mkey_esc) = json_skip_string(bytes, &mut pos)?;
                json_skip_ws(bytes, &mut pos);
                if bytes.get(pos) != Some(&b':') {
                    return None;
                }
                pos += 1;
                json_skip_ws(bytes, &mut pos);
                let mkey = &bytes[mkey_range];
                if !mkey_esc && mkey == b"vocab" {
                    if seen_vocab || bytes.get(pos) != Some(&b'{') {
                        return None;
                    }
                    seen_vocab = true;
                    if let (Some(spec), Some(prep)) = (decoder_spec, prepared.as_mut()) {
                        parse_vocab_object_direct(bytes, &mut pos, spec, prep)?;
                    } else {
                        deferred_vocab = Some(pos);
                        json_skip_value(bytes, &mut pos)?;
                    }
                } else if !mkey_esc && mkey == b"merges" {
                    json_skip_merges_array(bytes, &mut pos)?;
                } else {
                    json_skip_value(bytes, &mut pos)?;
                }
                json_skip_ws(bytes, &mut pos);
                match *bytes.get(pos)? {
                    b',' => {
                        pos += 1;
                        json_skip_ws(bytes, &mut pos);
                        if bytes.get(pos) == Some(&b'}') {
                            return None;
                        }
                    }
                    b'}' => {
                        pos += 1;
                        break;
                    }
                    _ => return None,
                }
            }
        } else {
            json_skip_value(bytes, &mut pos)?;
        }

        json_skip_ws(bytes, &mut pos);
        match *bytes.get(pos)? {
            b',' => {
                pos += 1;
                json_skip_ws(bytes, &mut pos);
                if bytes.get(pos) == Some(&b'}') {
                    return None;
                }
            }
            b'}' => {
                pos += 1;
                break;
            }
            _ => return None,
        }
    }

    json_skip_ws(bytes, &mut pos);
    if pos != bytes.len() || !seen_vocab {
        return None;
    }

    let spec = decoder_spec?;
    let mut prep = prepared?;
    if let Some(mut vpos) = deferred_vocab {
        parse_vocab_object_direct(bytes, &mut vpos, spec, &mut prep)?;
    }

    match prep.max_id {
        None => {
            prep.token_bytes.clear();
            Some(prep.token_bytes)
        }
        Some(m) => {
            prep.token_bytes.truncate(m + 1);
            Some(prep.token_bytes)
        }
    }
}

fn is_control_framing_token(tokenizer: &crate::Tokenizer, id: u32) -> bool {
    const DSV41_PAD: &[u8] = "<｜▁pad▁｜>".as_bytes();
    let Some(bytes) = tokenizer.token_bytes_slice(id) else {
        return false;
    };
    if bytes == DSV41_PAD {
        return true;
    }
    if !tokenizer.is_visible_added(id) {
        return false;
    }
    tokenizer.is_close_marker_token(id)
        || bytes == b"<think>"
        || bytes == "｜DSML｜".as_bytes()
        || (bytes.starts_with("<｜".as_bytes()) && bytes.ends_with("｜>".as_bytes()))
        || (bytes.starts_with(b"<|") && bytes.ends_with(b"|>"))
}

fn token_bytes_from_loaded_tokenizer(tokenizer: &crate::Tokenizer) -> Vec<Vec<u8>> {
    let bound = tokenizer.id_bound();
    let mut out = vec![Vec::new(); bound];
    for (idx, slot) in out.iter_mut().enumerate() {
        let id = idx as u32;
        if tokenizer.is_special(id) || is_control_framing_token(tokenizer, id) {
            let src = tokenizer.token_bytes_slice(id).unwrap_or(&[]);
            let mut v = Vec::with_capacity(src.len() + 1);
            v.push(TokTrie::SPECIAL_TOKEN_MARKER);
            v.extend_from_slice(src);
            *slot = v;
        } else if let Some(src) = tokenizer.token_bytes_slice(id) {
            *slot = src.to_vec();
        }
    }
    out
}

fn json_declares_byte_level_decoder(json: &serde_json::Value) -> bool {
    let Some(decoder) = json.get("decoder") else {
        return false;
    };
    if decoder.get("type").and_then(serde_json::Value::as_str) == Some("ByteLevel") {
        return true;
    }
    decoder
        .get("type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|t| t == "Sequence")
        && decoder
            .get("decoders")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|ds| {
                ds.iter()
                    .any(|d| d.get("type").and_then(serde_json::Value::as_str) == Some("ByteLevel"))
            })
}

fn token_bytes(bytes: &[u8]) -> Result<Vec<Vec<u8>>> {
    if let Some(tokens) = token_bytes_fast(bytes) {
        return Ok(tokens);
    }
    let json: serde_json::Value =
        serde_json::from_slice(bytes).context("tokenizer.json does not parse")?;
    match token_bytes_from_tokenizer_json(&json) {
        Ok(tokens) => Ok(tokens),
        Err(err) => {
            // Some ByteLevel tokenizers (notably DeepSeek V4.1) carry a
            // literal non-ByteLevel sentinel entry (`<｜▁pad▁｜>`) in
            // `model.vocab` rather than `added_tokens`. Fall back to Ember's
            // own decoded tokenizer table only when the file declares a
            // ByteLevel decoder and non-empty vocab, preserving llguidance's
            // refusal for unknown/unsupported decoders.
            let non_empty_vocab = json
                .pointer("/model/vocab")
                .and_then(serde_json::Value::as_object)
                .is_some_and(|v| !v.is_empty());
            if json_declares_byte_level_decoder(&json) && non_empty_vocab {
                if let Ok(tok) = crate::Tokenizer::from_json(bytes) {
                    return Ok(token_bytes_from_loaded_tokenizer(&tok));
                }
            }
            Err(err).context("llguidance cannot read this tokenizer.json")
        }
    }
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
    /// sampler cannot emit (review finding on EOS bounds; upstream C API does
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

    /// What one mask step costs on the package tokenizer, using the nearest
    /// grammar the engine can build today: the tool schema as JSON Schema.
    ///
    /// This is the stand-in for the DSML frame grammar, not that grammar. The
    /// frame has no runtime grammar; the JSON tool path does, and both spend
    /// the per-step budget in llguidance's vocabulary mask. The measurement is
    /// printed for `docs/tool-frame-constraint.md`; it asserts only that the
    /// path runs and offers a token.
    #[test]
    fn a_tool_schema_mask_step_costs_what_the_note_reports() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/deepseek-recipe/tokenizer.json.zst");
        let Ok(compressed) = std::fs::read(&path) else {
            eprintln!("skipping mask cost: {} is absent", path.display());
            return;
        };
        let json = zstd::decode_all(std::io::Cursor::new(compressed)).expect("zstd");
        // The recipe export declares added control tokens whose text is not
        // ByteLevel; llguidance's token-bytes reader is the vocabulary reader,
        // so drop the added block for this CPU timing. Ids 0..127999 and the
        // merge table are unchanged, which is the part a mask traverses.
        let mut value: serde_json::Value = serde_json::from_slice(&json).expect("tokenizer json");
        value
            .as_object_mut()
            .expect("object")
            .insert("added_tokens".into(), serde_json::json!([]));
        let model = value.get_mut("model").expect("model");
        let vocab = model
            .get_mut("vocab")
            .expect("vocab")
            .as_object_mut()
            .expect("map");
        let old = std::mem::take(vocab);
        for (token, id) in old {
            if token.contains('\u{ff5c}') {
                vocab.insert(format!("z{id}"), id);
            } else {
                vocab.insert(token, id);
            }
        }
        let json = serde_json::to_vec(&value).expect("serialize");
        let engine = GrammarEngine::from_tokenizer_json(&json, 1, 8192).expect("engine");
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "stage": {"type": "string", "enum": ["current"]},
                "headline": {
                    "type": "object",
                    "properties": {
                        "field": {"enum": ["passed", "failed"]},
                        "agg": {"enum": ["last"]}
                    },
                    "required": ["field"]
                },
                "summary": {"type": "string"}
            },
            "required": ["stage"]
        });
        let mut samples = Vec::new();
        for _ in 0..16 {
            let mut request = engine.request(schema.clone()).expect("request");
            for _ in 0..64 {
                let started = std::time::Instant::now();
                let step = request.step().expect("mask");
                samples.push(started.elapsed().as_nanos());
                let GrammarStep::Tokens(row) = step else {
                    break;
                };
                let Some((word, value)) = row.iter().enumerate().find(|(_, word)| **word != 0)
                else {
                    panic!("the mask offered no token");
                };
                let token = word as u32 * 32 + value.trailing_zeros();
                if request.consume(token).is_err() {
                    break;
                }
                if request.is_complete() {
                    break;
                }
            }
        }
        assert!(!samples.is_empty(), "the mask path ran at least once");
        samples.sort_unstable();
        let mean = samples.iter().sum::<u128>() / samples.len() as u128;
        let p50 = samples[samples.len() / 2];
        let p95 = samples[samples.len() * 95 / 100];
        eprintln!(
            "mask step over {} tokens: mean {} ns, p50 {} ns, p95 {} ns",
            engine.vocab_size(),
            mean,
            p50,
            p95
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
        let cache_len = engine.0.schema_cache.lock().unwrap().len();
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

    #[test]
    fn deep_clone_produces_independent_identical_masks_across_divergent_steps() {
        const TOK: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {
                "{": 0, "}": 1, "\"": 2, ":": 3, ",": 4, "hello": 5, "world": 6, "\"a\"": 7
            }},
            "added_tokens": [{"id": 8, "content": "<|end|>", "special": true}]
        }"#;
        let engine = GrammarEngine::from_tokenizer_json(TOK.as_bytes(), 8, 1).expect("engine");
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "a": {"enum": ["hello", "world"]}
            },
            "required": ["a"],
            "additionalProperties": false
        });
        let mut base = engine.request(schema.clone()).unwrap();
        let initial = row(&mut base);
        let mut clone_a = base.deep_clone();
        let mut clone_b = base.deep_clone();

        // Advance `base`, `clone_a`, and `clone_b` along `"{\"a\":\""`.
        for &tok in &[0u32, 7, 3, 2] {
            base.consume(tok).unwrap();
            clone_a.consume(tok).unwrap();
            clone_b.consume(tok).unwrap();
            let m_base = row(&mut base);
            assert_eq!(row(&mut clone_a), m_base);
            assert_eq!(row(&mut clone_b), m_base);
        }
        // Diverge `clone_b` onto `world` (6) while `base` & `clone_a` take `hello` (5).
        base.consume(5).unwrap();
        clone_a.consume(5).unwrap();
        clone_b.consume(6).unwrap();
        assert_eq!(row(&mut clone_a), row(&mut base));
        assert_eq!(row(&mut clone_b), row(&mut base));

        // Complete `clone_a` through closing quote & brace; `clone_b` stays uncompleted.
        clone_a.consume(2).unwrap();
        clone_a.consume(1).unwrap();
        assert!(clone_a.is_complete());
        assert!(!clone_b.is_complete());

        // Fresh unstepped clone preserves `cached_initial_step` independently.
        let unstepped = engine.request(schema).unwrap();
        let mut fresh_a = unstepped.deep_clone();
        let mut fresh_b = unstepped.deep_clone();
        assert_eq!(row(&mut fresh_a), initial);
        assert_eq!(row(&mut fresh_b), initial);
    }

    #[test]
    fn schema_parser_cache_o1_lru_matches_legacy_vec_oracle_across_2000_ops() {
        struct LegacyVecSchemaCache {
            capacity: usize,
            entries: Vec<Arc<CachedSchemaEntry>>,
        }
        impl LegacyVecSchemaCache {
            fn new(capacity: usize) -> Self {
                Self {
                    capacity,
                    entries: Vec::new(),
                }
            }
            fn get(&mut self, key_bytes: &[u8]) -> Option<Arc<CachedSchemaEntry>> {
                let pos = self
                    .entries
                    .iter()
                    .rposition(|e| e.key.0.as_ref() == key_bytes)?;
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
                    .rposition(|e| e.key.0.as_ref() == entry.key.0.as_ref())
                {
                    self.entries.remove(pos);
                } else if self.entries.len() >= self.capacity {
                    self.entries.remove(0);
                }
                self.entries.push(entry);
            }
            fn order_mru_to_lru(&self) -> Vec<Vec<u8>> {
                self.entries
                    .iter()
                    .rev()
                    .map(|e| e.key.0.to_vec())
                    .collect()
            }
        }

        const TOK: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {"{": 0, "}": 1, "\"": 2, ":": 3, "a": 4}},
            "added_tokens": [{"id": 5, "content": "<|end|>", "special": true}]
        }"#;
        let engine = GrammarEngine::from_tokenizer_json(TOK.as_bytes(), 5, 1).expect("engine");
        let base_parser = engine
            .0
            .factory
            .create_parser(TopLevelGrammar::from_json_schema(
                serde_json::json!({"const": "a"}),
            ))
            .unwrap();

        let make_entry = |id: usize, rev: usize| -> Arc<CachedSchemaEntry> {
            let key_bytes = format!(r#"{{"const":"k{id}"}}"#).into_bytes();
            Arc::new(CachedSchemaEntry {
                key: SchemaKey(Arc::<[u8]>::from(key_bytes.as_slice())),
                template: base_parser.deep_clone(),
                initial_step: Some(CachedInitialStep::Tokens(Arc::from([rev as u32]))),
            })
        };

        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        for &cap in &[1usize, 8, 32, 64] {
            let mut opt = SchemaParserCache::with_capacity(cap);
            let mut leg = LegacyVecSchemaCache::new(cap);
            let key_space = cap * 2 + 4;
            for step in 0..500usize {
                let id = (next_u64() as usize) % key_space;
                let key_bytes = format!(r#"{{"const":"k{id}"}}"#).into_bytes();
                if (next_u64() % 3) != 0 {
                    let a = opt.get_borrowed(&key_bytes);
                    let b = leg.get(&key_bytes);
                    assert_eq!(
                        a.is_some(),
                        b.is_some(),
                        "hit mismatch cap={cap} step={step}"
                    );
                    if let (Some(ea), Some(eb)) = (a, b) {
                        assert_eq!(ea.key.0.as_ref(), eb.key.0.as_ref());
                        let tag_a = match &ea.initial_step {
                            Some(CachedInitialStep::Tokens(r)) => r[0],
                            _ => u32::MAX,
                        };
                        let tag_b = match &eb.initial_step {
                            Some(CachedInitialStep::Tokens(r)) => r[0],
                            _ => u32::MAX,
                        };
                        assert_eq!(tag_a, tag_b, "overwrite tag mismatch cap={cap} step={step}");
                    }
                } else {
                    let e = make_entry(id, step);
                    let _ = opt.insert(Arc::clone(&e));
                    leg.insert(e);
                }
                opt.assert_invariants();
                assert_eq!(opt.len(), leg.entries.len());
                // Verify exact MRU-to-LRU order matches legacy Vec.
                let mut opt_order = Vec::with_capacity(opt.len());
                let mut cur = opt.head;
                while cur != SCHEMA_NONE_SLOT {
                    let s = opt.slots[cur as usize].as_ref().unwrap();
                    opt_order.push(s.entry.key.0.to_vec());
                    cur = s.next;
                }
                assert_eq!(
                    opt_order,
                    leg.order_mru_to_lru(),
                    "LRU order diverged cap={cap} step={step}"
                );
            }
        }
    }

    #[test]
    fn bounded_key_writer_and_tls_lookup_match_serde_and_reject_oversize() {
        let small = serde_json::json!({
            "type": "object",
            "properties": {"b": {"type": "integer"}, "a": {"type": "string"}},
            "required": ["b", "a"]
        });
        let expected = serde_json::to_vec(&small).unwrap();
        let got = with_serialized_schema_key(&small, expected.len(), |b| b.map(|s| s.to_vec()));
        assert_eq!(got.as_deref(), Some(expected.as_slice()));

        // Limit strictly below serialized size must fail fast with `None`.
        let over =
            with_serialized_schema_key(&small, expected.len() - 1, |b| b.map(|s| s.to_vec()));
        assert!(over.is_none());

        // Re-entrant nested call falls back to a local Vec without panicking.
        let nested = with_serialized_schema_key(&small, 1024, |outer| {
            let inner = with_serialized_schema_key(&small, 1024, |b| b.map(|s| s.to_vec()));
            (outer.map(|s| s.to_vec()), inner)
        });
        assert_eq!(nested.0.as_deref(), Some(expected.as_slice()));
        assert_eq!(nested.1.as_deref(), Some(expected.as_slice()));

        // Oversize-capacity TLS shrink bound check (> TLS_KEY_BUF_CAP_LIMIT).
        let big = serde_json::json!({"const": "x".repeat(TLS_KEY_BUF_CAP_LIMIT + 1024)});
        let big_len =
            with_serialized_schema_key(&big, TLS_KEY_BUF_CAP_LIMIT + 4096, |b| b.map(|s| s.len()));
        assert!(big_len.unwrap() > TLS_KEY_BUF_CAP_LIMIT);
        TLS_SCHEMA_KEY_BUF.with(|cell| {
            assert!(cell.borrow().capacity() <= TLS_KEY_BUF_CAP_LIMIT);
        });
    }

    #[test]
    fn concurrent_cold_storm_coalesces_single_flight_and_never_caches_errors() {
        use std::sync::Barrier;
        const TOK: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {
                "{": 0, "}": 1, "\"": 2, ":": 3, ",": 4, "hello": 5, "world": 6, "\"a\"": 7
            }},
            "added_tokens": [{"id": 8, "content": "<|end|>", "special": true}]
        }"#;
        // Build an isolated engine (bypassing global EngineCache) so cache state is clean.
        let token_bytes = token_bytes(TOK.as_bytes()).unwrap();
        let engine = GrammarEngine::from_token_bytes(token_bytes, &[8], Vec::new(), 1).unwrap();

        let schema = serde_json::json!({
            "type": "object",
            "properties": {"a": {"enum": ["hello", "world"]}},
            "required": ["a"],
            "additionalProperties": false
        });
        let n_threads = 16usize;
        let barrier = Arc::new(Barrier::new(n_threads));
        let handles: Vec<_> = (0..n_threads)
            .map(|_| {
                let eng = engine.clone();
                let sch = schema.clone();
                let bar = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    bar.wait();
                    let mut req = eng.request(sch).expect("request");
                    row(&mut req)
                })
            })
            .collect();
        let rows: Vec<Vec<u32>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for r in &rows[1..] {
            assert_eq!(r, &rows[0]);
        }
        assert_eq!(
            engine
                .0
                .compile_count
                .load(std::sync::atomic::Ordering::Relaxed),
            1,
            "16-thread concurrent cold storm must coalesce into exactly 1 parser compile"
        );
        // Subsequent warm request must perform 0 additional compiles.
        let mut warm = engine.request(schema).expect("warm request");
        assert_eq!(row(&mut warm), rows[0]);
        assert_eq!(
            engine
                .0
                .compile_count
                .load(std::sync::atomic::Ordering::Relaxed),
            1,
            "warm hit must not recompile"
        );
        {
            let guard = engine.0.schema_cache.lock().unwrap();
            assert_eq!(guard.len(), 1);
            assert!(guard.in_flight.is_empty());
            guard.assert_invariants();
        }

        // Concurrent cold storm on an invalid schema: all threads return Err, zero hung
        // waiters, and nothing left in `in_flight` or cached.
        let bad_barrier = Arc::new(Barrier::new(8));
        let bad_handles: Vec<_> = (0..8)
            .map(|_| {
                let eng = engine.clone();
                let bar = Arc::clone(&bad_barrier);
                std::thread::spawn(move || {
                    bar.wait();
                    eng.request(serde_json::json!(false)).is_err()
                })
            })
            .collect();
        for h in bad_handles {
            assert!(h.join().unwrap());
        }
        assert_eq!(
            engine
                .0
                .compile_count
                .load(std::sync::atomic::Ordering::Relaxed),
            1 + 8,
            "invalid schema must never be cached; each waiter retries uncached on build failure"
        );
        {
            let guard = engine.0.schema_cache.lock().unwrap();
            assert_eq!(guard.len(), 1);
            assert!(guard.in_flight.is_empty());
            guard.assert_invariants();
        }
    }

    #[test]
    fn c256_unique_schemas_stay_resident_without_thrashing() {
        const TOK: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {
                "{": 0, "}": 1, "\"": 2, ":": 3, "0": 4, "1": 5, "2": 6, "3": 7, "a": 8
            }},
            "added_tokens": [{"id": 9, "content": "<|end|>", "special": true}]
        }"#;
        let token_bytes = token_bytes(TOK.as_bytes()).unwrap();
        let engine = GrammarEngine::from_token_bytes(token_bytes, &[9], Vec::new(), 1).unwrap();
        for i in 0..256usize {
            let s = serde_json::json!({"const": format!("a{i}")});
            let mut r = engine.request(s).unwrap();
            let _ = r.step().unwrap();
        }
        assert_eq!(
            engine
                .0
                .compile_count
                .load(std::sync::atomic::Ordering::Relaxed),
            256
        );
        // Second pass across all 256 schemas must be 100% cache hits (0 recompiles).
        for i in 0..256usize {
            let s = serde_json::json!({"const": format!("a{i}")});
            let mut r = engine.request(s).unwrap();
            let _ = r.step().unwrap();
        }
        assert_eq!(
            engine
                .0
                .compile_count
                .load(std::sync::atomic::Ordering::Relaxed),
            256
        );
        let guard = engine.0.schema_cache.lock().unwrap();
        assert_eq!(guard.len(), 256);
        guard.assert_invariants();
    }

    #[test]
    fn schema_cache_eviction_boundary_above_512_preserves_hot_entries_and_evicts_lru() {
        const TOK: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {
                "{": 0, "}": 1, "\"": 2, ":": 3, "0": 4, "1": 5, "2": 6, "3": 7, "a": 8
            }},
            "added_tokens": [{"id": 9, "content": "<|end|>", "special": true}]
        }"#;
        let token_bytes = token_bytes(TOK.as_bytes()).unwrap();
        let engine = GrammarEngine::from_token_bytes(token_bytes, &[9], Vec::new(), 1).unwrap();
        let mk = |i: usize| serde_json::json!({"const": format!("a{i}")});

        // Fill cache to exact ceiling (512 entries).
        for i in 0..MAX_CACHED_SCHEMAS {
            let _ = engine.request(mk(i)).unwrap();
        }
        assert_eq!(
            engine
                .0
                .compile_count
                .load(std::sync::atomic::Ordering::Relaxed),
            MAX_CACHED_SCHEMAS
        );
        // Touch schema 0 (oldest entry) to promote it to MRU head -> schema 1 becomes LRU tail.
        let _ = engine.request(mk(0)).unwrap();
        assert_eq!(
            engine
                .0
                .compile_count
                .load(std::sync::atomic::Ordering::Relaxed),
            MAX_CACHED_SCHEMAS
        );

        // Insert 88 more schemas (512..600): must evict 1..=88 while keeping 0 and 89..600 resident.
        let total = MAX_CACHED_SCHEMAS + 88;
        for i in MAX_CACHED_SCHEMAS..total {
            let _ = engine.request(mk(i)).unwrap();
        }
        assert_eq!(
            engine
                .0
                .compile_count
                .load(std::sync::atomic::Ordering::Relaxed),
            total
        );
        {
            let guard = engine.0.schema_cache.lock().unwrap();
            assert_eq!(guard.len(), MAX_CACHED_SCHEMAS);
            guard.assert_invariants();
        }

        // Promoted schema 0 and newest schema 599 stay resident (0 recompiles).
        let _ = engine.request(mk(0)).unwrap();
        let _ = engine.request(mk(total - 1)).unwrap();
        assert_eq!(
            engine
                .0
                .compile_count
                .load(std::sync::atomic::Ordering::Relaxed),
            total,
            "hot schema 0 and newest schema must stay resident across >512 eviction"
        );

        // Evicted LRU schema 1 must recompile (+1).
        let _ = engine.request(mk(1)).unwrap();
        assert_eq!(
            engine
                .0
                .compile_count
                .load(std::sync::atomic::Ordering::Relaxed),
            total + 1,
            "evicted LRU schema 1 must recompile on re-request"
        );
    }

    #[test]
    fn tls_schema_key_scratch_retains_capacity_up_to_max_schema_bytes() {
        // Construct a valid ~120 KiB schema (> previous 64 KiB cap, <= 256 KiB MAX_SCHEMA_BYTES).
        let pad = "a".repeat(120 * 1024);
        let big_schema = serde_json::json!({
            "type": "object",
            "description": pad,
            "properties": {"x": {"type": "string"}},
            "required": ["x"],
            "additionalProperties": false
        });
        let first_ptr = with_serialized_schema_key(
            &big_schema,
            crate::grammar_schema::MAX_SCHEMA_BYTES,
            |opt| {
                let bytes = opt.expect("120 KiB schema fits within MAX_SCHEMA_BYTES");
                assert!(bytes.len() > 64 * 1024);
                assert!(bytes.len() <= crate::grammar_schema::MAX_SCHEMA_BYTES);
                bytes.as_ptr() as usize
            },
        );
        // Second call on the same thread must reuse the exact retained TLS buffer (0 reallocs).
        let second_ptr = with_serialized_schema_key(
            &big_schema,
            crate::grammar_schema::MAX_SCHEMA_BYTES,
            |opt| opt.expect("second call fits").as_ptr() as usize,
        );
        assert_eq!(
            first_ptr, second_ptr,
            "schemas in (64 KiB, 256 KiB] must reuse TLS key scratch without reallocating"
        );
        TLS_SCHEMA_KEY_BUF.with(|cell| {
            let cap = cell.borrow().capacity();
            assert!((120 * 1024..=TLS_KEY_BUF_CAP_LIMIT).contains(&cap));
        });
    }

    #[test]
    #[ignore = "manual release A/B benchmark (--release -- --ignored --nocapture --test-threads=1)"]
    fn bench_grammar_schema_cache_c64_c256_and_cold_storm() {
        use std::hint::black_box;
        use std::sync::Barrier;
        use std::time::Instant;

        const TOK: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {
                "{": 0, "}": 1, "\"": 2, ":": 3, ",": 4, "[": 5, "]": 6,
                "true": 7, "false": 8, "null": 9, "0": 10, "1": 11, "2": 12,
                "a": 13, "b": 14, "c": 15, "name": 16, "path": 17, "value": 18
            }},
            "added_tokens": [{"id": 19, "content": "<|end|>", "special": true}]
        }"#;
        let tok_bytes = token_bytes(TOK.as_bytes()).unwrap();
        let make_schema = |id: usize| {
            let mut props = serde_json::Map::new();
            for f in 0..16usize {
                props.insert(
                    format!("field_{id}_{f}"),
                    serde_json::json!({
                        "type": if f % 2 == 0 { "string" } else { "integer" },
                        "description": format!("parameter {f} for structured tool schema {id}")
                    }),
                );
            }
            serde_json::json!({
                "type": "object",
                "properties": props,
                "required": [format!("field_{id}_0"), format!("field_{id}_1")],
                "additionalProperties": false
            })
        };

        // 1. C64 warm hit throughput (fits in both old cap=64 and new cap=512).
        let eng64 =
            GrammarEngine::from_token_bytes(tok_bytes.clone(), &[19], Vec::new(), 1).unwrap();
        let schemas64: Vec<serde_json::Value> = (0..64).map(make_schema).collect();
        for s in &schemas64 {
            let _ = eng64.request(s.clone()).unwrap();
        }
        let iters64 = 10_000usize;
        let mut checksum = 0u64;
        let t0 = Instant::now();
        for i in 0..iters64 {
            let mut req = eng64.request(schemas64[i & 63].clone()).unwrap();
            if let GrammarStep::Tokens(r) = req.step().unwrap() {
                checksum = checksum.wrapping_add(u64::from(r[0]));
            }
        }
        let c64_ns = t0.elapsed().as_nanos() as f64 / iters64 as f64;

        // 2. C256 working set (thrashes old cap=64, 100% resident in cap=512).
        let eng256 =
            GrammarEngine::from_token_bytes(tok_bytes.clone(), &[19], Vec::new(), 1).unwrap();
        let schemas256: Vec<serde_json::Value> = (0..256).map(make_schema).collect();
        for s in &schemas256 {
            let _ = eng256.request(s.clone()).unwrap();
        }
        let iters256 = 512usize;
        let t1 = Instant::now();
        for i in 0..iters256 {
            let mut req = eng256.request(schemas256[i & 255].clone()).unwrap();
            if let GrammarStep::Tokens(r) = req.step().unwrap() {
                checksum = checksum.wrapping_add(u64::from(r[0]));
            }
        }
        let c256_ns = t1.elapsed().as_nanos() as f64 / iters256 as f64;

        // 3. 16-thread cold-arrival storm on 16 uncached schemas (single-flight vs 16x stampede).
        let eng_storm = GrammarEngine::from_token_bytes(tok_bytes, &[19], Vec::new(), 1).unwrap();
        let storm_schemas: Vec<serde_json::Value> = (1000..1016).map(make_schema).collect();
        let t2 = Instant::now();
        for s in &storm_schemas {
            let bar = Arc::new(Barrier::new(16));
            let hs: Vec<_> = (0..16)
                .map(|_| {
                    let e = eng_storm.clone();
                    let sch = s.clone();
                    let b = Arc::clone(&bar);
                    std::thread::spawn(move || {
                        b.wait();
                        let mut r = e.request(sch).unwrap();
                        match r.step().unwrap() {
                            GrammarStep::Tokens(v) => u64::from(v[0]),
                            GrammarStep::Complete => 0,
                        }
                    })
                })
                .collect();
            for h in hs {
                checksum = checksum.wrapping_add(h.join().unwrap());
            }
        }
        let storm_us = t2.elapsed().as_micros() as f64 / storm_schemas.len() as f64;
        black_box(checksum);

        eprintln!(
            "BENCH grammar_cache: c64_warm_hit={c64_ns:.1} ns/req | c256_working_set={c256_ns:.1} ns/req | storm_16t={storm_us:.1} us/storm | checksum={checksum}"
        );
    }

    #[test]
    #[ignore = "CPU release A/B benchmark for grammar token_bytes extraction on 128k DSV41 & 248k synthetic"]
    fn bench_grammar_token_bytes_cold_boot() {
        use std::hint::black_box;
        use std::time::Instant;

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let zst = std::fs::read(root.join("fixtures/deepseek-recipe/tokenizer.json.zst"))
            .expect("dsv41 fixture");
        let raw = zstd::stream::decode_all(zst.as_slice()).expect("zstd");
        // Adapt fullwidth sentinel pieces identically to boot_overlap tests so
        // `token_bytes_fast` succeeds on the full 128k ByteLevel vocabulary.
        let mut value: serde_json::Value = serde_json::from_slice(&raw).expect("json");
        let vocab = value
            .get_mut("model")
            .unwrap()
            .get_mut("vocab")
            .unwrap()
            .as_object_mut()
            .unwrap();
        let old = std::mem::take(vocab);
        for (token, id) in old {
            if token.contains('\u{ff5c}') {
                vocab.insert(format!("z{id}"), id);
            } else {
                vocab.insert(token, id);
            }
        }
        let dsv128 = serde_json::to_vec(&value).unwrap();

        // Build a 248k-vocab / 248k-merges ByteLevel tokenizer matching Qwen-248k scale.
        let mut synth248 = Vec::with_capacity(9 * 1024 * 1024);
        synth248.extend_from_slice(
            br#"{"version":"1.0","added_tokens":[{"id":248068,"content":"<|im_start|>","special":true},{"id":248069,"content":"<|im_end|>","special":true}],"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"model":{"type":"BPE","vocab":{"#,
        );
        for id in 0..248_068u32 {
            if id > 0 {
                synth248.push(b',');
            }
            if id % 100 == 0 {
                synth248.extend_from_slice(format!("\"\\u0120t{id}\":{id}").as_bytes());
            } else {
                synth248.extend_from_slice(format!("\"\u{0120}tok{id}\":{id}").as_bytes());
            }
        }
        synth248.extend_from_slice(br#"},"merges":["#);
        for r in 0..248_000u32 {
            if r > 0 {
                synth248.push(b',');
            }
            synth248
                .extend_from_slice(format!("\"\u{0120}a{} b{}\"", r & 1023, r >> 10).as_bytes());
        }
        synth248.extend_from_slice(br#"]}}"#);

        let hash_tb = |tb: &[Vec<u8>]| -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            h ^= tb.len() as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            for (i, w) in tb.iter().enumerate() {
                h ^= (i as u64).wrapping_mul(31) ^ (w.len() as u64);
                for &b in w {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            h
        };

        for (label, bytes) in [
            ("dsv128k", dsv128.as_slice()),
            ("synth248k", synth248.as_slice()),
        ] {
            let warm = token_bytes_fast(black_box(bytes)).expect("fast path");
            let chk = hash_tb(&warm);
            drop(warm);
            let iters = 11usize;
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                let tb = token_bytes_fast(black_box(bytes)).expect("fast path");
                times.push(t0.elapsed().as_secs_f64() * 1e3);
                black_box(tb);
            }
            times.sort_by(f64::total_cmp);
            eprintln!(
                "GRAMMAR_TB_BENCH {label} ({} B): median={:.2} ms | min={:.2} ms | chk={chk:016x}",
                bytes.len(),
                times[iters / 2],
                times[0],
            );
        }
    }

    #[test]
    fn token_bytes_fast_matches_llguidance_oracle_across_decoders_escapes_and_anomalies() {
        let cases: &[&[u8]] = &[
            // ByteLevel with escapes, unicode, brace-containing tokens ("0},", "1}}"),
            // added_tokens override, and merges at EOF.
            br#"{"version":"1.0","added_tokens":[{"id":0,"content":"<|bos|>","special":true},{"id":4,"content":"<think>","special":false}],"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"model":{"type":"BPE","vocab":{"a":0,"\u0120hi":1,"\"q\"":2,"\\s":3,"ignored":4,"\u0120\u010a":5,"0},":6,"1}}":7},"merges":["a b","\u0120 hi"]}}"#,
            // ByteFallback + SentencePiece Replace with merges BEFORE vocab and extra fields after.
            br#"{"model":{"merges":["\u2581 a"],"vocab":{"<0x00>":0,"<0xFF>":1,"\u2581hello":2,"world":3},"type":"BPE"},"added_tokens":[{"id":4,"content":"</s>","special":true}],"decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"\u2581"},"content":" "},{"type":"ByteFallback"}]}}"#,
            // Empty vocab + added_tokens only.
            br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[{"id":2,"content":"<eos>","special":true}],"model":{"vocab":{},"merges":[]}}"#,
        ];
        for (idx, raw) in cases.iter().enumerate() {
            let fast =
                token_bytes_fast(raw).unwrap_or_else(|| panic!("case {idx} must hit fast path"));
            let json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            let oracle = token_bytes_from_tokenizer_json(&json).unwrap();
            assert_eq!(fast, oracle, "token_bytes_fast mismatch on case {idx}");
        }

        // Duplicate vocab ID not pinned by added_tokens: fast path declines and
        // delegates to `llguidance::token_bytes_from_tokenizer_json` (which uses
        // a randomized HashMap internally on duplicate IDs).
        let dup_raw = br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"\u0120\u010a":0,"plain":0},"merges":[]}}"#;
        assert!(token_bytes_fast(dup_raw).is_none());
        let dup_out = token_bytes(dup_raw).unwrap();
        assert_eq!(dup_out.len(), 1);
        assert!(
            matches!(dup_out[0].as_slice(), b" \n" | b"plain"),
            "unexpected duplicate-id decode: {:?}",
            dup_out[0]
        );

        // Malformed inputs (trailing comma, control byte, leading zero, trailing junk,
        // malformed skipped fields, malformed model.merges, invalid UTF-8 inside skipped
        // fields/merges, and large >4 KiB malformed merges ending with `] } }`) must all
        // return None so `token_bytes` falls back cleanly to `serde_json`.
        let mut big_bad_merges = br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":["a b","#.to_vec();
        for _ in 0..600 {
            big_bad_merges.extend_from_slice(br#""c d","#);
        }
        big_bad_merges.extend_from_slice(br#"truX,"e f"]}}"#);
        let mut big_bad_utf8_merges = br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":["a b","#.to_vec();
        for _ in 0..600 {
            big_bad_utf8_merges.extend_from_slice(br#""c d","#);
        }
        big_bad_utf8_merges.push(b'"');
        big_bad_utf8_merges.push(0xFF);
        big_bad_utf8_merges.extend_from_slice(br#""]}}"#);
        let mut big_trailing_nested_arr = br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":["a b"],"extra":[["#.to_vec();
        for _ in 0..600 {
            big_trailing_nested_arr.extend_from_slice(br#""x","#);
        }
        big_trailing_nested_arr.extend_from_slice(br#"bad_tok"]]}}"#);

        for bad in [
            br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0,},"merges":[]}}"#.as_slice(),
            br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":[],}}"#.as_slice(),
            br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":[]},}"#.as_slice(),
            br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":01},"merges":[]}}"#.as_slice(),
            br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":[]}} junk"#.as_slice(),
            b"{\"decoder\":{\"type\":\"ByteLevel\"},\"added_tokens\":[],\"model\":{\"vocab\":{\"a\x01\":0},\"merges\":[]}}",
            br#"{"pre_tokenizer":{],"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":[]}}"#.as_slice(),
            br#"{"normalizer":{"bad":truX},"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":[]}}"#.as_slice(),
            b"{\"extra\":\"bad\xFFutf8\",\"decoder\":{\"type\":\"ByteLevel\"},\"added_tokens\":[],\"model\":{\"vocab\":{\"a\":0},\"merges\":[]}}",
            br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":["a",]}}"#.as_slice(),
            br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":["\q"]}}"#.as_slice(),
            big_bad_merges.as_slice(),
            big_bad_utf8_merges.as_slice(),
            big_trailing_nested_arr.as_slice(),
        ] {
            assert!(token_bytes_fast(bad).is_none(), "malformed input must fall back");
            assert!(token_bytes(bad).is_err(), "malformed input must error via oracle");
        }
    }

    #[test]
    fn with_digest_constructors_share_engine_cache_with_standard_constructors() {
        let raw = br#"{"version":"1.0","added_tokens":[{"id":2,"content":"<eos>","special":true}],"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":0,"b":1,"<eos>":2},"merges":[]}}"#;
        let digest: [u8; 32] = Sha256::digest(raw).into();
        let e1 = GrammarEngine::from_package_with_digest(raw, digest, &[2], 4).unwrap();
        let e2 = GrammarEngine::from_package(raw, &[2], 4).unwrap();
        assert!(Arc::ptr_eq(&e1.0, &e2.0));

        let s1 = GrammarEngine::from_tokenizer_json_with_digest(raw, digest, 2, 4).unwrap();
        let s2 = GrammarEngine::from_tokenizer_json(raw, 2, 4).unwrap();
        assert!(Arc::ptr_eq(&s1.0, &s2.0));

        // Sample fingerprint distinguishes distinct payloads of identical or different length.
        let mut altered = raw.to_vec();
        altered[2] = b'V';
        assert_ne!(
            tokenizer_sample_fingerprint(raw),
            tokenizer_sample_fingerprint(&altered)
        );
    }

    #[test]
    fn deepseek_v41_unmodified_tokenizer_builds_via_from_tokenizer_and_from_package() {
        let zst_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/deepseek-recipe/tokenizer.json.zst");
        let zst = std::fs::read(&zst_path).expect("read frozen DeepSeek V4.1 tokenizer fixture");
        let raw = zstd::stream::decode_all(zst.as_slice()).expect("decompress tokenizer");
        let tok = crate::Tokenizer::from_json(&raw).expect("load DeepSeek V4.1 Tokenizer");
        let words = tok.id_bound().div_ceil(32);

        let e_tok = GrammarEngine::from_tokenizer(&tok, &[1], words)
            .expect("from_tokenizer handles DeepSeek V4.1");
        let e_tok_cached = GrammarEngine::from_tokenizer(&tok, &[1], words).unwrap();
        assert!(Arc::ptr_eq(&e_tok.0, &e_tok_cached.0));
        let e_pkg = GrammarEngine::from_package(&raw, &[1], words)
            .expect("from_package handles unmodified DeepSeek V4.1 tokenizer");
        assert_eq!(e_tok.vocab_size(), e_pkg.vocab_size());
        assert_eq!(e_tok.mask_words(), words);

        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "city": { "type": "string" },
                "count": { "type": "integer" }
            },
            "required": ["city", "count"],
            "additionalProperties": false
        });
        let mut req = e_tok.request(schema).unwrap();
        let sample_json = r#"{"city":"Zurich","count":42}"#;
        let ids = tok.encode(sample_json).unwrap();
        let mut mask = vec![0u32; words];
        let bit_set = |m: &[u32], id: u32| (m[id as usize / 32] >> (id % 32)) & 1 != 0;

        // Every token in the encoded JSON must be permitted, while pad/control
        // framing tokens (`<｜▁pad▁｜>` = 2, `<think>` = 128821, `</think>` = 128822,
        // `｜DSML｜` = 128825) stay masked off even inside string values.
        for &id in &ids {
            assert_eq!(
                req.write_mask_into(&mut mask).unwrap(),
                GrammarMaskWrite::Tokens
            );
            assert!(bit_set(&mask, id), "token {id} must be allowed");
            for forbidden in [0u32, 2, 128821, 128822, 128825] {
                assert!(
                    !bit_set(&mask, forbidden),
                    "control/pad token {forbidden} must remain masked off"
                );
            }
            req.consume(id).unwrap();
        }
        // After the closing `}`, either EOS is permitted or the grammar reports
        // Complete and write_eos_only_mask permits exactly EOS (id 1).
        match req.write_mask_into(&mut mask).unwrap() {
            GrammarMaskWrite::Tokens => assert!(bit_set(&mask, 1)),
            GrammarMaskWrite::Complete => {
                req.write_eos_only_mask(&mut mask);
                assert!(bit_set(&mask, 1));
                assert_eq!(mask.iter().map(|w| w.count_ones()).sum::<u32>(), 1);
            }
        }
    }

    #[test]
    fn speculative_consume_and_rollback_rewinds_across_completion_cleanly() {
        let raw = br#"{"version":"1.0","added_tokens":[{"id":4,"content":"<eos>","special":true}],"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"{":0,"\"a\":1":1,"\"a\":2":2,"}":3,"<eos>":4},"merges":[]}}"#;
        let engine = GrammarEngine::from_package(raw, &[4], 1).unwrap();
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "a": { "type": "integer", "enum": [1, 2] } },
            "required": ["a"],
            "additionalProperties": false
        });
        let mut req = engine.request(schema).unwrap();
        let mut mask = [0u32; 1];

        // Commit `{`.
        assert_eq!(
            req.write_mask_into(&mut mask).unwrap(),
            GrammarMaskWrite::Tokens
        );
        assert_ne!(mask[0] & (1 << 0), 0);
        req.consume(0).unwrap();

        // Speculatively consume `"a":1` and `}`, reaching completion.
        let mut before = [0u32; 1];
        assert_eq!(
            req.write_mask_into(&mut before).unwrap(),
            GrammarMaskWrite::Tokens
        );
        req.consume(1).unwrap();
        assert_eq!(
            req.write_mask_into(&mut mask).unwrap(),
            GrammarMaskWrite::Tokens
        );
        assert_ne!(mask[0] & (1 << 3), 0);
        req.consume(3).unwrap();
        let end_res = req.write_mask_into(&mut mask).unwrap();
        assert!(
            end_res == GrammarMaskWrite::Complete || (mask[0] & (1 << 4)) != 0,
            "closing brace must permit EOS or complete"
        );

        // Roll back both speculative tokens (even past Complete) and take the
        // alternate branch `"a":2` + `}`.
        req.rollback(2).unwrap();
        assert!(!req.is_complete());
        let mut after_rb = [0u32; 1];
        assert_eq!(
            req.write_mask_into(&mut after_rb).unwrap(),
            GrammarMaskWrite::Tokens
        );
        assert_eq!(after_rb, before);
        req.consume(2).unwrap();
        req.consume(3).unwrap();
        req.write_eos_only_mask(&mut mask);
        assert_eq!(mask[0], 1 << 4);
    }
}
