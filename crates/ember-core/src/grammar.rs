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
        // Populate Earley forced-byte lookahead so `compute_mask()` traverses
        // only the forced trie branch instead of the full 129k+ vocabulary
        // while preserving the exact same allowed token bitmask.
        let _ = self.parser.force_bytes();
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

    /// Deterministic byte sequence mathematically forced by the grammar from
    /// the current parser position (empty when complete, accepting, or when
    /// multiple next bytes are permitted — including optional JSON whitespace).
    ///
    /// Populates `llguidance`'s forced-byte lookahead without mutating
    /// committed tokens, so subsequent `write_mask_into()`, `consume()`, and
    /// `rollback()` remain bit-identical.
    pub fn forced_bytes(&mut self) -> Result<Vec<u8>> {
        if self.complete {
            return Ok(Vec::new());
        }
        if self.parser.check_stop()? {
            self.complete = true;
            return Ok(Vec::new());
        }
        Ok(self.parser.force_bytes())
    }

    /// Deterministic structural byte sequence forced by the grammar across
    /// optional RFC 8259 JSON whitespace (`[ \t\n\r]*`) up to `max_bytes`.
    pub fn forced_structural_bytes(
        &mut self,
        tokenizer: &crate::Tokenizer,
        max_bytes: usize,
    ) -> Result<Vec<u8>> {
        self.forced_structural_bytes_with_mask(tokenizer, max_bytes, None)
    }

    /// Same as [`Self::forced_structural_bytes`], optionally reusing the caller's
    /// already-computed packed token bitmask (`initial_mask`) on iteration 0 so
    /// unforced rounds pay a ~50 ns 256-bit scan instead of a duplicate
    /// `llguidance::compute_mask()` call.
    ///
    /// Soundness invariant: inspects all 256 single-byte tokens (`0x00..=0xFF`,
    /// including space, control bytes, and UTF-8 byte-fallback tokens) and only
    /// bridges JSON whitespace when **all four** raw RFC 8259 whitespace bytes
    /// (`' '`, `'\t'`, `'\n'`, `'\r'`) are simultaneously allowed (impossible
    /// inside any JSON string by RFC 8259 §7, so regexes like `"^[ ]*$"` or
    /// non-ASCII UTF-8 strings never trigger false forced drafts).
    pub fn forced_structural_bytes_with_mask(
        &mut self,
        tokenizer: &crate::Tokenizer,
        max_bytes: usize,
        initial_mask: Option<&[u32]>,
    ) -> Result<Vec<u8>> {
        self.forced_structural_bytes_buf(tokenizer, max_bytes, initial_mask)
            .map(ForcedBytesBuf::into_vec)
    }

    fn forced_structural_bytes_buf(
        &mut self,
        tokenizer: &crate::Tokenizer,
        max_bytes: usize,
        initial_mask: Option<&[u32]>,
    ) -> Result<ForcedBytesBuf> {
        if max_bytes == 0 || self.complete {
            return Ok(ForcedBytesBuf::new());
        }
        if self.parser.check_stop()? {
            self.complete = true;
            return Ok(ForcedBytesBuf::new());
        }
        let byte_lut_ref = cached_single_byte_tokens(tokenizer);
        let byte_lut = &byte_lut_ref.lut;
        let full_byte_lut = byte_lut_ref.full;

        let mut out = ForcedBytesBuf::new();
        let mut probed_tokens = 0usize;
        let probe_res: Result<()> = (|| {
            while out.len() < max_bytes {
                if self.parser.check_stop()? {
                    break;
                }
                let ff = self.parser.force_bytes();
                if !ff.is_empty() {
                    let plain_end = ff
                        .iter()
                        .position(|&b| b == TokTrie::SPECIAL_TOKEN_MARKER)
                        .unwrap_or(ff.len());
                    let rem = max_bytes - out.len();
                    let take_len = plain_end.min(rem);
                    if take_len == 0 {
                        break;
                    }
                    let slice = &ff[..take_len];
                    out.extend_from_slice(slice);
                    if !full_byte_lut || take_len < plain_end || out.len() >= max_bytes {
                        break;
                    }
                    let Ok(text) = std::str::from_utf8(slice) else {
                        break;
                    };
                    let Ok(enc) = tokenizer.encode(text) else {
                        break;
                    };
                    let mut covered = 0usize;
                    let mut all_pushed = !enc.is_empty();
                    for id in enc {
                        if tokenizer.is_special(id) || self.eos_ids.contains(&id) {
                            all_pushed = false;
                            break;
                        }
                        let Some(tb) = tokenizer.token_bytes_slice(id) else {
                            all_pushed = false;
                            break;
                        };
                        if tb.is_empty() || !slice[covered..].starts_with(tb) {
                            all_pushed = false;
                            break;
                        }
                        if self.parser.consume_token(id).is_err() {
                            all_pushed = false;
                            break;
                        }
                        probed_tokens += 1;
                        covered += tb.len();
                    }
                    if !all_pushed || covered != slice.len() {
                        break;
                    }
                    continue;
                }

                if !full_byte_lut || self.parser.is_accepting() {
                    break;
                }
                // Reuse caller's already-computed row-D bitmask on iteration 0
                // so unforced rounds never call `compute_mask()` twice.
                let owned_vob;
                let words: &[u32] = if probed_tokens == 0 {
                    if let Some(mask) = initial_mask {
                        mask
                    } else {
                        let Ok(vob) = self.parser.compute_mask() else {
                            break;
                        };
                        owned_vob = vob;
                        owned_vob.as_slice()
                    }
                } else {
                    let Ok(vob) = self.parser.compute_mask() else {
                        break;
                    };
                    owned_vob = vob;
                    owned_vob.as_slice()
                };

                let mut unique: Option<(u8, u32)> = None;
                let mut multiple = false;
                let mut ws_allowed_count = 0u8;
                for (byte_idx, &tok_id) in byte_lut.iter().enumerate() {
                    let w = (tok_id as usize) / 32;
                    let allowed = words
                        .get(w)
                        .is_some_and(|&word| ((word >> (tok_id % 32)) & 1) != 0);
                    if !allowed {
                        continue;
                    }
                    let byte = byte_idx as u8;
                    if matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
                        ws_allowed_count += 1;
                        continue;
                    }
                    if unique.is_some() {
                        multiple = true;
                        break;
                    }
                    unique = Some((byte, tok_id));
                }
                // If any whitespace byte is allowed, require ALL FOUR RFC 8259
                // raw whitespace bytes (` `, `\t`, `\n`, `\r`) so string-content
                // spaces (e.g. `"pattern": "^[ ]*$"`) are never mistaken for
                // optional inter-token JSON whitespace.
                if multiple || (ws_allowed_count > 0 && ws_allowed_count != 4) {
                    break;
                }
                let Some((byte, tok_id)) = unique else {
                    break;
                };
                if !matches!(byte, b'"' | b'{' | b'}' | b'[' | b']' | b':' | b',')
                    || self.eos_ids.contains(&tok_id)
                {
                    break;
                }
                if self.parser.consume_token(tok_id).is_err() {
                    break;
                }
                probed_tokens += 1;
                out.push(byte);
            }
            Ok(())
        })();
        if probed_tokens > 0 {
            if let Err(err) = self.parser.rollback(probed_tokens) {
                // Fail-closed: poison this request so no caller can continue
                // generating with a shifted speculative parser cursor.
                self.complete = true;
                return Err(err);
            }
            self.complete = false;
        }
        probe_res?;
        Ok(out)
    }

    /// Canonical BPE draft tokens spelling the grammar's deterministic
    /// [`Self::forced_structural_bytes`] prefix, capped at `max_tokens` and
    /// verified grammar-legal via read-only speculative validation
    /// (`validate_tokens_raw`).
    pub fn forced_draft_tokens(
        &mut self,
        tokenizer: &crate::Tokenizer,
        max_tokens: usize,
        stop_ids: &[u32],
    ) -> Result<(Vec<u32>, usize)> {
        self.forced_draft_tokens_with_mask(tokenizer, max_tokens, stop_ids, None)
    }

    /// Same as [`Self::forced_draft_tokens`], passing an optional already-computed
    /// `initial_mask` row to avoid a redundant `compute_mask()` on unforced steps.
    pub fn forced_draft_tokens_with_mask(
        &mut self,
        tokenizer: &crate::Tokenizer,
        max_tokens: usize,
        stop_ids: &[u32],
        initial_mask: Option<&[u32]>,
    ) -> Result<(Vec<u32>, usize)> {
        if max_tokens == 0 || self.complete {
            return Ok((Vec::new(), 0));
        }
        let max_bytes = max_tokens.saturating_mul(16).max(64);
        let forced = self.forced_structural_bytes_buf(tokenizer, max_bytes, initial_mask)?;
        if forced.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let forced_slice = forced.as_slice();
        let plain_end = forced_slice
            .iter()
            .position(|&b| b == TokTrie::SPECIAL_TOKEN_MARKER)
            .unwrap_or(forced_slice.len());
        let plain = &forced_slice[..plain_end];
        let text = match std::str::from_utf8(plain) {
            Ok(s) => s,
            Err(err) => {
                let valid_utf8_len = err.valid_up_to();
                if valid_utf8_len == 0 {
                    return Ok((Vec::new(), 0));
                }
                std::str::from_utf8(&plain[..valid_utf8_len])
                    .expect("valid_up_to guarantees UTF-8 prefix")
            }
        };
        let mut encoded = tokenizer.encode(text)?;
        let vocab_bound = tokenizer.id_bound();
        let mut keep = 0usize;
        let mut covered = 0usize;
        for &id in encoded.iter().take(max_tokens) {
            if (id as usize) >= vocab_bound
                || tokenizer.is_special(id)
                || stop_ids.contains(&id)
                || self.eos_ids.contains(&id)
            {
                break;
            }
            let Some(tok_bytes) = tokenizer.token_bytes_slice(id) else {
                break;
            };
            if tok_bytes.is_empty() || !plain[covered..].starts_with(tok_bytes) {
                break;
            }
            covered += tok_bytes.len();
            keep += 1;
        }
        if keep == 0 {
            return Ok((Vec::new(), 0));
        }
        encoded.truncate(keep);
        let n_valid = self.parser.validate_tokens_raw(&encoded)?;
        encoded.truncate(n_valid);
        Ok((encoded, forced_slice.len()))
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
        let _ = self.parser.force_bytes();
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

/// Inline capacity for [`ForcedBytesBuf`]: covers 100% of speculative forced
/// extensions up to `max_tokens = 16` (`max_bytes = 256`) on the stack with
/// zero heap allocation, spilling to a `Vec<u8>` only for larger caps.
const INLINE_FORCED_BYTES: usize = 256;

/// Short-lived stack-first buffer (`<= 256` B inline, never stored in
/// collections; `Heap` only triggers for `max_tokens > 16`).
#[allow(clippy::large_enum_variant)]
enum ForcedBytesBuf {
    Inline {
        buf: [u8; INLINE_FORCED_BYTES],
        len: usize,
    },
    Heap(Vec<u8>),
}

impl ForcedBytesBuf {
    #[inline]
    fn new() -> Self {
        Self::Inline {
            buf: [0u8; INLINE_FORCED_BYTES],
            len: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Heap(v) => v.len(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn push(&mut self, byte: u8) {
        match self {
            Self::Inline { buf, len } => {
                if *len < INLINE_FORCED_BYTES {
                    buf[*len] = byte;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(INLINE_FORCED_BYTES * 2);
                    v.extend_from_slice(&buf[..*len]);
                    v.push(byte);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(byte),
        }
    }

    #[inline]
    fn extend_from_slice(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        match self {
            Self::Inline { buf, len } => {
                let new_len = len.saturating_add(bytes.len());
                if new_len <= INLINE_FORCED_BYTES {
                    buf[*len..new_len].copy_from_slice(bytes);
                    *len = new_len;
                } else {
                    let mut v = Vec::with_capacity(new_len);
                    v.extend_from_slice(&buf[..*len]);
                    v.extend_from_slice(bytes);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.extend_from_slice(bytes),
        }
    }

    #[inline]
    fn into_vec(self) -> Vec<u8> {
        match self {
            Self::Inline { buf, len } => {
                if len == 0 {
                    Vec::new()
                } else {
                    buf[..len].to_vec()
                }
            }
            Self::Heap(v) => v,
        }
    }
}

/// Cached per-tokenizer lookup table mapping every byte (`0x00..=0xFF`,
/// including ASCII, RFC 8259 whitespace, control bytes, and UTF-8 byte-fallback
/// tokens) to its single-byte non-special token ID (`u32::MAX` if absent),
/// alongside the precomputed `full` invariant so hot speculative loops never
/// rescan all 256 slots.
struct SingleByteTokenLut {
    lut: [u32; 256],
    full: bool,
}

enum SingleByteLutRef {
    Static(&'static SingleByteTokenLut),
    Shared(Arc<SingleByteTokenLut>),
}

impl std::ops::Deref for SingleByteLutRef {
    type Target = SingleByteTokenLut;

    #[inline]
    fn deref(&self) -> &SingleByteTokenLut {
        match self {
            Self::Static(r) => r,
            Self::Shared(arc) => arc,
        }
    }
}

fn build_single_byte_tokens(tokenizer: &crate::Tokenizer) -> SingleByteTokenLut {
    let mut lut = [u32::MAX; 256];
    for id in 0..tokenizer.id_bound() {
        let tid = id as u32;
        if tokenizer.is_special(tid) || tokenizer.is_added(tid) {
            continue;
        }
        if let Some(&[b]) = tokenizer.token_bytes_slice(tid) {
            let slot = b as usize;
            if lut[slot] == u32::MAX {
                lut[slot] = tid;
            }
        }
    }
    let full = lut.iter().all(|&id| id != u32::MAX);
    SingleByteTokenLut { lut, full }
}

/// Lock-free primary lookup for the active serving tokenizer (zero mutex
/// acquisition, zero atomic RMW, zero 1 KiB copy across Rayon workers), backed
/// by a bounded secondary cache for multi-tokenizer test processes.
fn cached_single_byte_tokens(tokenizer: &crate::Tokenizer) -> SingleByteLutRef {
    static PRIMARY: OnceLock<(u64, SingleByteTokenLut)> = OnceLock::new();
    let uid = tokenizer.uid();
    let primary = PRIMARY.get_or_init(|| (uid, build_single_byte_tokens(tokenizer)));
    if primary.0 == uid {
        return SingleByteLutRef::Static(&primary.1);
    }
    static FALLBACK: OnceLock<Mutex<HashMap<u64, Arc<SingleByteTokenLut>>>> = OnceLock::new();
    let map = FALLBACK.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(existing) = map.lock().unwrap_or_else(|e| e.into_inner()).get(&uid) {
        return SingleByteLutRef::Shared(Arc::clone(existing));
    }
    let built = Arc::new(build_single_byte_tokens(tokenizer));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    if guard.len() >= 16 {
        guard.clear();
    }
    let entry = Arc::clone(guard.entry(uid).or_insert(built));
    SingleByteLutRef::Shared(entry)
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
mod tests;
