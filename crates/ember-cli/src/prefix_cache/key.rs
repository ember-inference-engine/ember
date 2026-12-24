//! The prefix-cache key: token/render/image identity, the package identity
//! above it, and the comparison that turns them into a hit or a typed miss.
use super::*;
use sha2::{Digest, Sha256};
use std::borrow::Borrow;
use std::fmt;
use std::ops::{Deref, Index, IndexMut};
use std::sync::{Arc, OnceLock};

fn empty_prefix_tokens_arc() -> Arc<Vec<u32>> {
    static EMPTY: OnceLock<Arc<Vec<u32>>> = OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| Arc::new(Vec::new())))
}

/// Immutable, `Arc`-backed token prefix slice (`&buf[..len]`).
///
/// Enforces `buf.capacity() <= len * 2` for every non-empty prefix so:
/// - `Clone` is O(1) (`Arc::clone`, zero heap allocation) across `HostTier`
///   metadata copies, shadow pre-parks, `SharedHostTier`, and restores.
/// - [`PrefixTokens::from_arc_prefix`] shares `PromptTokenCache` / `Live::ids`
///   backing `Arc<Vec<u32>>` directly with zero allocation and zero memcpy.
/// - [`PrefixTokens::share_backing_from_verified_prefix`] lets parent
///   checkpoints and their extending children / reply leaves share one
///   contiguous `Arc<Vec<u32>>` without letting a short shared head pin a
///   much larger buffer after its descendants evict.
/// - `Deref<Target = [u32]>` exposes a single contiguous `&[u32]` slice with
///   zero pointer chasing.
#[derive(Clone)]
pub struct PrefixTokens {
    buf: Arc<Vec<u32>>,
    len: usize,
}

impl Default for PrefixTokens {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl PrefixTokens {
    /// Empty prefix backed by a process-wide static `Arc<Vec<u32>>` (zero
    /// heap allocation).
    #[inline]
    #[must_use]
    pub fn empty() -> Self {
        Self {
            buf: empty_prefix_tokens_arc(),
            len: 0,
        }
    }

    /// Wrap an owned `Vec<u32>` without copying its buffer (shrinking only
    /// when unused capacity exceeds `2 * len`).
    #[inline]
    #[must_use]
    pub fn from_vec(mut tokens: Vec<u32>) -> Self {
        let len = tokens.len();
        if len == 0 {
            return Self::empty();
        }
        if tokens.capacity() > len.saturating_mul(2) {
            tokens.shrink_to_fit();
        }
        Self {
            buf: Arc::new(tokens),
            len,
        }
    }

    /// Construct a prefix over `&buf[..len]`, sharing `buf` with zero copy
    /// whenever `buf.capacity() <= len * 2` and compacting otherwise so a
    /// short prefix (e.g. a 5,760-token shared head split from a 200k prompt)
    /// never pins the larger backing buffer.
    #[inline]
    #[must_use]
    pub fn from_arc_prefix(buf: Arc<Vec<u32>>, len: usize) -> Self {
        assert!(
            len <= buf.len(),
            "PrefixTokens::from_arc_prefix len {len} exceeds backing len {}",
            buf.len()
        );
        if len == 0 {
            return Self::empty();
        }
        if buf.capacity() <= len.saturating_mul(2) {
            Self { buf, len }
        } else {
            Self::from_vec(buf[..len].to_vec())
        }
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        &self.buf[..self.len]
    }

    /// Backing allocation capacity in tokens (for tests and 2× bound checks).
    #[inline]
    #[must_use]
    pub fn backing_capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// True when `self` and `other` share the exact same underlying `Arc`.
    #[inline]
    #[must_use]
    pub fn shares_backing_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.buf, &other.buf)
    }

    /// True when `self` shares its underlying `Arc` with `buf`.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub fn shares_arc(&self, buf: &Arc<Vec<u32>>) -> bool {
        Arc::ptr_eq(&self.buf, buf)
    }

    /// Truncate this prefix to at most `len` tokens, compacting if the backing
    /// allocation would exceed `2 * len`.
    pub fn truncate(&mut self, len: usize) {
        if len >= self.len {
            return;
        }
        if len == 0 {
            *self = Self::empty();
            return;
        }
        if self.buf.capacity() > len.saturating_mul(2) {
            *self = Self::from_vec(self.buf[..len].to_vec());
        } else {
            self.len = len;
        }
    }

    /// Re-point this prefix to share `longer`'s backing `Arc<Vec<u32>>` after
    /// the caller has already verified `longer[..self.len] == self[..]`.
    /// Returns `true` when `self` switched onto `longer`'s backing buffer.
    #[inline]
    pub fn share_backing_from_verified_prefix(&mut self, longer: &Self) -> bool {
        if self.len == 0
            || self.len > longer.len
            || Arc::ptr_eq(&self.buf, &longer.buf)
            || longer.buf.capacity() > self.len.saturating_mul(2)
        {
            return false;
        }
        debug_assert_eq!(&longer.as_slice()[..self.len], self.as_slice());
        self.buf = Arc::clone(&longer.buf);
        true
    }
}

impl fmt::Debug for PrefixTokens {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_slice(), f)
    }
}

impl Deref for PrefixTokens {
    type Target = [u32];

    #[inline]
    fn deref(&self) -> &[u32] {
        self.as_slice()
    }
}

impl AsRef<[u32]> for PrefixTokens {
    #[inline]
    fn as_ref(&self) -> &[u32] {
        self.as_slice()
    }
}

impl Borrow<[u32]> for PrefixTokens {
    #[inline]
    fn borrow(&self) -> &[u32] {
        self.as_slice()
    }
}

impl<I: std::slice::SliceIndex<[u32]>> Index<I> for PrefixTokens {
    type Output = I::Output;

    #[inline]
    fn index(&self, index: I) -> &Self::Output {
        Index::index(self.as_slice(), index)
    }
}

impl IndexMut<usize> for PrefixTokens {
    fn index_mut(&mut self, index: usize) -> &mut u32 {
        assert!(
            index < self.len,
            "index out of bounds: the len is {} but the index is {index}",
            self.len
        );
        let vec = Arc::make_mut(&mut self.buf);
        vec.truncate(self.len);
        &mut vec[index]
    }
}

impl PartialEq for PrefixTokens {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len
            && (Arc::ptr_eq(&self.buf, &other.buf) || self.as_slice() == other.as_slice())
    }
}

impl Eq for PrefixTokens {}

impl PartialEq<[u32]> for PrefixTokens {
    #[inline]
    fn eq(&self, other: &[u32]) -> bool {
        self.as_slice() == other
    }
}

impl PartialEq<&[u32]> for PrefixTokens {
    #[inline]
    fn eq(&self, other: &&[u32]) -> bool {
        self.as_slice() == *other
    }
}

impl PartialEq<Vec<u32>> for PrefixTokens {
    #[inline]
    fn eq(&self, other: &Vec<u32>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<PrefixTokens> for Vec<u32> {
    #[inline]
    fn eq(&self, other: &PrefixTokens) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<const N: usize> PartialEq<[u32; N]> for PrefixTokens {
    #[inline]
    fn eq(&self, other: &[u32; N]) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl From<Vec<u32>> for PrefixTokens {
    #[inline]
    fn from(tokens: Vec<u32>) -> Self {
        Self::from_vec(tokens)
    }
}

impl From<&[u32]> for PrefixTokens {
    #[inline]
    fn from(tokens: &[u32]) -> Self {
        if tokens.is_empty() {
            Self::empty()
        } else {
            Self::from_vec(tokens.to_vec())
        }
    }
}

impl From<Arc<Vec<u32>>> for PrefixTokens {
    #[inline]
    fn from(buf: Arc<Vec<u32>>) -> Self {
        let len = buf.len();
        Self::from_arc_prefix(buf, len)
    }
}

impl FromIterator<u32> for PrefixTokens {
    #[inline]
    fn from_iter<T: IntoIterator<Item = u32>>(iter: T) -> Self {
        Self::from_vec(iter.into_iter().collect())
    }
}

/// The render settings a prompt was rendered under (`Serving::render`,
/// `RenderOptions`, `Serving::render`).
///
/// The style is fixed per server (read from the package's chat template at
/// boot), but thinking is *not*: a request may set `"thinking": false` and
/// `request_input` overrides the server's option for that request alone
/// (the `thinking` override in `request_input`). That override changes the rendered text on a template
/// that honours it, so the ids already differ; the field is carried anyway so
/// an identity built from a future per-request renderer (or a template that
/// ignores the flag while the model's graph does not) cannot match across
/// renders on the token bytes alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderIdentity {
    /// The package's template style (Qwen markers, Gemma fold, capture).
    pub style: u32,
    /// Whether thinking markers were rendered into the prompt.
    pub thinking: bool,
}

/// One image as cache identity sees it. The placeholder token ids a prompt
/// carries say *how many* positions the image occupies, not *which* image
/// filled them: `chat::insert_image` writes a block built from
/// `image_tokens` alone (ember-core/src/chat.rs:476-497), inserted at
/// the `chat::insert_image` call, and its position depends on the rendered text. Two pictures
/// with the same patch count therefore produce byte-identical ids. The digest
/// is what the KV actually depends on — the pixels the vision tower consumed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageIdentity {
    /// Patches the processor produced (fixes the token run's length).
    pub patches: u32,
    /// Content digest of the pixel input (sha256 in production; truncated here).
    pub digest: [u8; 16],
}

/// Where an image's token run sits inside the prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSpan {
    /// Index of the first image token in the prompt ids.
    pub start: usize,
    /// Length of the image token run.
    pub len: usize,
    pub image: ImageIdentity,
}

impl ImageSpan {
    /// Whether the run reaches into `0..span_len`. A cached prefix that
    /// stops inside an image holds KV for those positions computed from
    /// *that* image's features, so a request reusing it must carry the same
    /// image.
    fn overlaps_prefix(&self, span_len: usize) -> bool {
        self.start < span_len
    }
}

/// Everything a cached span's identity must cover. Two requests may share a
/// restore only when this is equal over the cached span — token bytes alone
/// (today's key, `cache_hit`) prove the tokenizer agreed, not that
/// the model input did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixIdentity {
    /// Exact token ids of the cached span, page-rounded by the store rule.
    pub tokens: PrefixTokens,
    pub render: RenderIdentity,
    /// Images in prompt order; identity is compared over the cached span.
    pub images: Vec<ImageSpan>,
    /// Tokens one KV page holds: decides whether an endpoint is restorable.
    pub page_tokens: u32,
}

impl PrefixIdentity {
    /// Whether `prompt` continues this identity over `self.tokens.len()`
    /// tokens: same render, byte-equal token prefix, and equal image
    /// identity for every image the cached span touches.
    ///
    /// Leaving a suffix (stage::hit_is_whole) is the table's rule, not the
    /// identity's: identity says *what* may be reused, wholeness says how
    /// much.
    pub fn continues(&self, prompt: &Prompt) -> bool {
        self.continues_span(&prompt.tokens, prompt.render, &prompt.images)
    }

    /// Token, render and image continuation over an explicit span.
    fn continues_span(&self, tokens: &[u32], render: RenderIdentity, images: &[ImageSpan]) -> bool {
        self.continues_span_filtered(tokens, render, images, || false)
    }

    fn continues_span_filtered(
        &self,
        tokens: &[u32],
        render: RenderIdentity,
        images: &[ImageSpan],
        diverges: impl FnOnce() -> bool,
    ) -> bool {
        let len = self.tokens.len();
        if tokens.len() <= len
            || render != self.render
            || !fast_slice_eq_u32_filtered(&tokens[..len], &self.tokens, diverges)
        {
            return false;
        }
        self.images
            .iter()
            .filter(|i| i.overlaps_prefix(len))
            .all(|cached| {
                images
                    .iter()
                    .any(|live| live.start == cached.start && live.image == cached.image)
            })
    }
}

/// Two-stage exact `u32` slice equality: probes the tail and midpoint first
/// (one cache line, zero secondary pointer chases), then invokes the lazy O(1)
/// `diverges` predicate (e.g. a cumulative `BlockChain` digest check) before
/// falling back to a full `left == right` scan when both tail and midpoint
/// match (such as prompts sharing >50% system/tool context and a common
/// closing chat-template suffix).
#[inline]
pub(crate) fn fast_slice_eq_u32_filtered(
    left: &[u32],
    right: &[u32],
    diverges: impl FnOnce() -> bool,
) -> bool {
    let len = left.len();
    if len != right.len() {
        return false;
    }
    if len == 0 || std::ptr::eq(left.as_ptr(), right.as_ptr()) {
        return true;
    }
    if left[len - 1] != right[len - 1] || left[len >> 1] != right[len >> 1] {
        return false;
    }
    if diverges() {
        return false;
    }
    left == right
}

/// Two-stage exact `u32` prefix check with a lazy O(1) `diverges` predicate
/// evaluated only when both tail and midpoint probes match.
#[inline]
pub(crate) fn fast_starts_with_u32_filtered(
    tokens: &[u32],
    prefix: &[u32],
    diverges: impl FnOnce() -> bool,
) -> bool {
    let len = prefix.len();
    tokens.len() >= len && fast_slice_eq_u32_filtered(&tokens[..len], prefix, diverges)
}

// ---------------------------------------------------------------------------
// PX1: the package/namespace layer above [`PrefixIdentity`].
//
// `PrefixIdentity` answers "same token/render/image span". It cannot answer
// "same model": two packages, two weight revisions, two tokenizers, two
// serving namespaces, two context geometries or two adapters can produce the
// same ids while requiring different KV. [`PackageIdentity`] is the additive
// key the serving integration calls before it reuses a span. Existing tables
// and [`PrefixHook`](crate::prefix_hook::PrefixHook) keep keying on
// `PrefixIdentity`; nothing in this section changes their API.
// ---------------------------------------------------------------------------

/// A 32-byte content digest exactly as the package/model layer computed it
/// (`sha256` for the package content id and tokenizer assets, the model
/// layer's digest for weights). The cache compares bytes; it never hashes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContentDigest([u8; 32]);

impl ContentDigest {
    /// Wrap a digest the caller already computed.
    pub const fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// The bytes, for a caller that must fold this fact into another digest.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// What a [`PackageIdentity::content_id`] digest is: a signed declaration or
/// the opt-in digest-of-signed-metadata derivation (`derived-v2`).
///
/// The two are different digests by construction (distinct domain
/// separators), but the kind is still part of the key: a cache entry must
/// never be restored under a digest from a different identity scheme, and a
/// reader of the key can name which kind it holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContentIdentityKind {
    /// The signed `content_id` declaration in the package.
    Declared,
    /// The boot's `derived-v2` identity, computed from signed metadata
    /// digests. Never a signature or a verification verdict.
    DerivedV2,
}

impl ContentIdentityKind {
    /// Stable low-cardinality label for logs and metrics.
    pub fn code(self) -> &'static str {
        match self {
            Self::Declared => "declared",
            Self::DerivedV2 => "derived-v2",
        }
    }

    /// One-byte discriminator folded into the key domain.
    fn tag(self) -> u8 {
        match self {
            Self::Declared => 1,
            Self::DerivedV2 => 2,
        }
    }
}

/// Domain separator appended to a boot's serving namespace when a request
/// supplies a non-empty `cache_salt` (JSON `"cache_salt"` and/or
/// `X-Ember-Cache-Salt` header).
///
/// The suffix is always followed by exactly 64 lowercase hexadecimal digits
/// from [`CacheSalt::to_hex`], so it can never collide with
/// `CONTINUATION_NAMESPACE_SUFFIX` (`#continuation`) or an arbitrary operator
/// `--namespace`.
pub(crate) const CACHE_SALT_NAMESPACE_PREFIX: &str = "#salt:";

/// Domain-separated SHA-256 digest of a request-level `cache_salt`.
///
/// An absent or empty salt is represented as `None` so the default unsalted
/// path hashes and compares byte-identically to a boot without `cache_salt`.
/// Keeping the fixed-size digest as a `Copy` value avoids heap allocations on
/// the serving hot path while isolating resident prefix cache, host tier,
/// shared host tier, reply continuation, cold-pioneer coalescing, dual-mode
/// cross-rank hydration, and DP-EP content-prefix routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheSalt([u8; 32]);

impl CacheSalt {
    /// Hash a non-empty raw `cache_salt` string into a domain-separated
    /// digest. Returns `None` for `""` so an empty salt matches omitted.
    #[must_use]
    pub fn from_raw(raw: &str) -> Option<Self> {
        if raw.is_empty() {
            return None;
        }
        let mut hasher = Sha256::new();
        hasher.update(b"ember-cache-salt-v1");
        hasher.update((raw.len() as u64).to_le_bytes());
        hasher.update(raw.as_bytes());
        Some(Self(hasher.finalize().into()))
    }

    /// Combine an outer transport/proxy salt (`X-Ember-Cache-Salt`) with an
    /// optional inner request-body salt (`"cache_salt"`).
    ///
    /// When only one side is present, returns that side unchanged so single-
    /// source callers keep exact parity (`X-Ember-Cache-Salt: a` equals JSON
    /// `"cache_salt": "a"`). When both are present, hashes both in order so a
    /// client body can sub-partition within a proxy-injected tenant salt but
    /// can never escape it.
    #[must_use]
    pub fn combine(outer: Option<Self>, inner: Option<Self>) -> Option<Self> {
        match (outer, inner) {
            (None, None) => None,
            (Some(s), None) | (None, Some(s)) => Some(s),
            (Some(outer), Some(inner)) => {
                let mut hasher = Sha256::new();
                hasher.update(b"ember-cache-salt-combine-v1");
                hasher.update(outer.0);
                hasher.update(inner.0);
                Some(Self(hasher.finalize().into()))
            }
        }
    }

    /// Raw 32-byte digest.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Format as 64 lowercase hex digits.
    #[must_use]
    pub fn to_hex(self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for b in self.0 {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }

    /// Parse exact 64 lowercase hex digits produced by [`Self::to_hex`].
    #[must_use]
    pub fn from_hex(hex: &str) -> Option<Self> {
        let bytes = hex.as_bytes();
        if bytes.len() != 64 {
            return None;
        }
        fn nibble(b: u8) -> Option<u8> {
            match b {
                b'0'..=b'9' => Some(b - b'0'),
                b'a'..=b'f' => Some(b - b'a' + 10),
                _ => None,
            }
        }
        let mut out = [0u8; 32];
        for (i, chunk) in bytes.chunks_exact(2).enumerate() {
            let hi = nibble(chunk[0])?;
            let lo = nibble(chunk[1])?;
            out[i] = (hi << 4) | lo;
        }
        Some(Self(out))
    }

    /// Dual-mode whole-block digest domain for this optional salt: `[0u8; 32]`
    /// when unsalted (byte-identical to `DUAL_MODE_DIGEST_DOMAIN`), or a
    /// domain-separated digest when salted so same-salt peers keep cross-rank
    /// P2P hydration while distinct/unsalted peers never collide.
    #[must_use]
    pub fn dual_mode_domain(salt: Option<Self>) -> [u8; 32] {
        match salt {
            None => [0u8; 32],
            Some(s) => {
                let mut hasher = Sha256::new();
                hasher.update(b"ember-dual-mode-salt-v1");
                hasher.update(s.0);
                hasher.finalize().into()
            }
        }
    }
}

/// The serving namespace a package was opened under (the publisher namespace
/// or the boot's `--namespace` override). The namespace derives package
/// resource keys and isolates serving state, so equal token bytes under two
/// namespaces must not share KV.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CacheNamespace(String);

impl CacheNamespace {
    pub fn new(namespace: impl Into<String>) -> Self {
        Self(namespace.into())
    }

    /// Derive the effective namespace string for a boot's base namespace and
    /// optional request `cache_salt`. Unsalted requests keep `base` verbatim.
    #[must_use]
    pub fn with_cache_salt(base: &str, salt: Option<CacheSalt>) -> String {
        match salt {
            None => base.to_string(),
            Some(salt) => format!("{base}{CACHE_SALT_NAMESPACE_PREFIX}{}", salt.to_hex()),
        }
    }

    /// Extract the request `cache_salt` encoded at the tail of this namespace,
    /// or `None` for an unsalted namespace.
    #[must_use]
    pub fn cache_salt(&self) -> Option<CacheSalt> {
        // A valid encoding is exactly the constant prefix followed by the
        // 64-lowercase-hex-digit salt at the very end of the namespace. Check
        // that fixed offset directly instead of scanning the whole base
        // namespace with `rsplit_once`: `CachedEntrySig::of` calls this for
        // every resident entry on the digest-cache refresh hot path.
        let bytes = self.0.as_bytes();
        let prefix = CACHE_SALT_NAMESPACE_PREFIX.as_bytes();
        let hex_len = 64;
        let min_len = prefix.len() + hex_len;
        if bytes.len() < min_len {
            return None;
        }
        let prefix_start = bytes.len() - min_len;
        if &bytes[prefix_start..prefix_start + prefix.len()] != prefix {
            return None;
        }
        CacheSalt::from_hex(&self.0[prefix_start + prefix.len()..])
    }

    /// Whether this namespace equals `base` or is a valid `#salt:<64hex>` child
    /// derived directly from `base`.
    #[must_use]
    pub fn belongs_to_base(&self, base: &str) -> bool {
        self.0 == base
            || self
                .0
                .strip_prefix(base)
                .and_then(|rest| rest.strip_prefix(CACHE_SALT_NAMESPACE_PREFIX))
                .and_then(CacheSalt::from_hex)
                .is_some()
    }

    /// The namespace string, for a caller that must fold it into a digest.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The KV geometry a package's cache was built at.
///
/// `context_tokens` is the model's maximum served window; `page_tokens` is
/// the page width the cache's page tables were built for. A span stored under
/// one geometry cannot be addressed under another even when the ids are
/// identical, so both participate in the key. (`PrefixIdentity::page_tokens`
/// carries the span's own width; a disagreement is a miss through the prefix
/// field.)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextGeometry {
    pub context_tokens: u32,
    pub page_tokens: u32,
}

/// The adapter (LoRA or equivalent delta) applied on top of a package's base
/// weights.
///
/// A key that cannot name its adapter is [`Unsupported`](Self::Unsupported),
/// not "base": the comparison turns it into a refusal. Adapter order is part
/// of the identity because stacked deltas need not commute.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub enum AdapterIdentity {
    /// Base weights only: the caller proved no adapter was active.
    Base,
    /// One or more adapters, in application order, each identified by the
    /// digest of its delta.
    Adapters(Vec<ContentDigest>),
    /// The caller cannot prove which adapter (if any) was active. Never a
    /// match, including against another `Unsupported`.
    Unsupported,
}

impl AdapterIdentity {
    /// A single LoRA/adapter delta.
    #[allow(dead_code)]
    pub fn lora(digest: ContentDigest) -> Self {
        Self::Adapters(vec![digest])
    }
}

/// The Engram arm that produced a KV prefix.
///
/// An Engram residual is baked into the layer outputs a prefill writes, so a
/// prefix stored by the no-Engram image is not the prefix the with-Engram
/// model would have produced. The domain therefore names the arm; a `full`
/// entry can never be restored by `legacy`/`off` and vice versa.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EngramIdentity {
    /// Entries written before #434's host-staging retirement. Kept as a
    /// distinct tag so an old entry can never match a `full`/`skip` boot.
    #[default]
    Legacy,
    /// `--engram full`: the captured mailbox handshake on every launch.
    Full,
    /// `--engram skip`: no Engram row delivery, compact planes zeroed.
    Off,
}

impl EngramIdentity {
    fn tag(self) -> u8 {
        match self {
            Self::Legacy => 0,
            Self::Full => 1,
            Self::Off => 2,
        }
    }
}

/// Which KV-changing field a [`PackageIdentity`] comparison disagreed on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyField {
    PackageContentId,
    Weights,
    Tokenizer,
    Namespace,
    Context,
    Adapter,
    Engram,
    Prefix,
}

impl KeyField {
    /// Stable low-cardinality label for `prefix_misses{reason}`-style
    /// reporting.
    pub fn code(self) -> &'static str {
        match self {
            KeyField::PackageContentId => "package_content_id",
            KeyField::Weights => "weights",
            KeyField::Tokenizer => "tokenizer",
            KeyField::Namespace => "namespace",
            KeyField::Context => "context",
            KeyField::Adapter => "adapter",
            KeyField::Engram => "engram",
            KeyField::Prefix => "prefix",
        }
    }
}

/// The answer to comparing a cached [`PackageIdentity`] with a live one.
///
/// Only [`Match`](Self::Match) may restore a span. `Miss` names the first
/// field whose facts differ. `Unknown` names the first field either side
/// could not prove — a refusal, never a wildcard: two unknown keys do not
/// match each other, and an unknown key does not match a known one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyCheck {
    Match,
    Miss(KeyField),
    Unknown(KeyField),
}

/// The complete cache key for a package-backed model: every input that can
/// change the KV bytes behind the same token ids.
///
/// Additive to [`PrefixIdentity`]: existing tables and the prefix hook keep
/// keying on `PrefixIdentity`. A serving integration that has the model-layer
/// facts builds this wrapper and calls [`PackageIdentity::compare`] (exact
/// key equality) or [`PackageIdentity::continues`] (cached span inside a
/// longer live prompt) before it reuses an entry.
///
/// Every optional field models *unknown*, not permissive matching.
/// [`PackageIdentity::new`] starts with every fact unknown,
/// [`AdapterIdentity::Unsupported`] and unidentified images; the caller opts
/// in each fact it can prove with the `with_*` methods. A key built without
/// those proofs can never be a hit.
///
/// Deliberately not `PartialEq`: structural equality would make two keys that
/// are missing the same fact compare equal. Use [`PackageIdentity::compare`]
/// or [`PackageIdentity::continues`], which turn that case into `Unknown`.
#[derive(Debug, Clone)]
pub struct PackageIdentity {
    /// The package content identity: a signed declaration or the opt-in
    /// `derived-v2` digest.
    pub content_id: Option<ContentDigest>,
    /// Which kind [`PackageIdentity::content_id`] is. Unknown (`None`) never
    /// matches a known kind.
    pub content_kind: Option<ContentIdentityKind>,
    /// Digest of the model weights actually mapped.
    pub weights: Option<ContentDigest>,
    /// Digest of the tokenizer/vocabulary that produced the token ids.
    pub tokenizer: Option<ContentDigest>,
    /// Serving namespace the package was opened under.
    pub namespace: Option<CacheNamespace>,
    /// Context window and page geometry the KV was built for.
    pub context: Option<ContextGeometry>,
    /// Adapter/LoRA stack; `Unsupported` when the caller cannot prove it.
    pub adapter: AdapterIdentity,
    /// The Engram arm that baked its residual into the stored KV.
    pub engram: EngramIdentity,
    /// The live request carried images the caller could not identify
    /// (`Prompt::images_unknown`). A stored key must never set this; a live
    /// key that does is a refusal, not a wildcard.
    pub images_unknown: bool,
    /// The existing token/render/image span identity.
    pub prefix: PrefixIdentity,
}

impl PackageIdentity {
    /// A fail-closed key: every model-layer fact unknown, adapter
    /// unsupported, images unproven. Opt in with the builders.
    pub fn new(prefix: PrefixIdentity) -> Self {
        Self {
            content_id: None,
            content_kind: None,
            weights: None,
            tokenizer: None,
            namespace: None,
            context: None,
            adapter: AdapterIdentity::Unsupported,
            engram: EngramIdentity::Legacy,
            images_unknown: true,
            prefix,
        }
    }

    pub fn with_content_id(mut self, content_id: ContentDigest) -> Self {
        self.content_id = Some(content_id);
        self.content_kind = Some(ContentIdentityKind::Declared);
        self
    }

    /// Install an opt-in `derived-v2` identity. It is never `verified`, so the
    /// key names its kind and a declared entry can never match it.
    pub fn with_derived_content_id(mut self, content_id: ContentDigest) -> Self {
        self.content_id = Some(content_id);
        self.content_kind = Some(ContentIdentityKind::DerivedV2);
        self
    }

    pub fn with_weights(mut self, weights: ContentDigest) -> Self {
        self.weights = Some(weights);
        self
    }

    pub fn with_tokenizer(mut self, tokenizer: ContentDigest) -> Self {
        self.tokenizer = Some(tokenizer);
        self
    }

    pub fn with_namespace(mut self, namespace: impl Into<String>) -> Self {
        self.namespace = Some(CacheNamespace::new(namespace));
        self
    }

    pub fn with_context(mut self, context: ContextGeometry) -> Self {
        self.context = Some(context);
        self
    }

    pub fn with_adapter(mut self, adapter: AdapterIdentity) -> Self {
        self.adapter = adapter;
        self
    }

    pub fn with_engram(mut self, engram: EngramIdentity) -> Self {
        self.engram = engram;
        self
    }

    /// Mark a live key as having image identity proven: every image in the
    /// span was identified. Required for a key that may match.
    pub fn with_known_images(mut self) -> Self {
        self.images_unknown = false;
        self
    }

    /// Mark a live key as carrying images whose spans/digests are unknown.
    /// Its comparison is [`KeyCheck::Unknown`] at [`KeyField::Prefix`].
    #[allow(dead_code)]
    pub fn with_unknown_images(mut self) -> Self {
        self.images_unknown = true;
        self
    }

    /// The cached span's token count. The serving store needs the length to
    /// size the entry and to shape `cached_tokens`; the key itself stays opaque
    /// so a caller cannot compare it structurally (`PackageIdentity` is
    /// deliberately not `PartialEq`).
    pub fn span(&self) -> usize {
        self.prefix.tokens.len()
    }

    /// The request-level [`CacheSalt`] encoded in this key's serving namespace,
    /// or `None` when unsalted.
    #[must_use]
    pub fn cache_salt(&self) -> Option<CacheSalt> {
        self.namespace.as_ref().and_then(CacheNamespace::cache_salt)
    }

    /// A stable digest of every KV-changing field except the token ids.
    ///
    /// The block-chain index is keyed on this domain: two chains may be
    /// compared only when the package, weights, tokenizer, namespace, context
    /// geometry, adapter, render identity and image identity all agree. Token
    /// ids are excluded because the chain hashes them block by block; including
    /// them here would duplicate that work and hide a block mismatch behind a
    /// whole-span mismatch.
    #[must_use]
    pub fn domain_digest(&self) -> [u8; 32] {
        fn optional(hasher: &mut Sha256, value: Option<&ContentDigest>) {
            match value {
                Some(value) => {
                    hasher.update([1]);
                    hasher.update(value.as_bytes());
                }
                None => hasher.update([0]),
            }
        }
        let mut hasher = Sha256::new();
        hasher.update(b"ember-session-domain-v2");
        match (self.content_id.as_ref(), self.content_kind) {
            (Some(content), Some(kind)) => {
                hasher.update([1]);
                hasher.update([kind.tag()]);
                hasher.update(content.as_bytes());
            }
            _ => hasher.update([0]),
        }
        optional(&mut hasher, self.weights.as_ref());
        optional(&mut hasher, self.tokenizer.as_ref());
        match self.namespace.as_ref() {
            Some(namespace) => {
                hasher.update([1]);
                hasher.update((namespace.as_str().len() as u64).to_le_bytes());
                hasher.update(namespace.as_str().as_bytes());
            }
            None => hasher.update([0]),
        }
        match self.context {
            Some(context) => {
                hasher.update([1]);
                hasher.update(context.context_tokens.to_le_bytes());
                hasher.update(context.page_tokens.to_le_bytes());
            }
            None => hasher.update([0]),
        }
        match &self.adapter {
            AdapterIdentity::Base => hasher.update([1]),
            AdapterIdentity::Unsupported => hasher.update([2]),
            AdapterIdentity::Adapters(adapters) => {
                hasher.update([3]);
                hasher.update((adapters.len() as u64).to_le_bytes());
                for adapter in adapters {
                    hasher.update(adapter.as_bytes());
                }
            }
        }
        // Unset must keep the pre-change domain digest byte for byte: the
        // legacy arm mixes no arm byte. `full`/`off` add their tag so their
        // entries can never match or continue a legacy one.
        if self.engram != EngramIdentity::Legacy {
            hasher.update([self.engram.tag()]);
        }
        hasher.update([u8::from(self.images_unknown)]);
        hasher.update(self.prefix.render.style.to_le_bytes());
        hasher.update([u8::from(self.prefix.render.thinking)]);
        hasher.update(self.prefix.page_tokens.to_le_bytes());
        hasher.update((self.prefix.images.len() as u64).to_le_bytes());
        for image in &self.prefix.images {
            hasher.update((image.start as u64).to_le_bytes());
            hasher.update((image.len as u64).to_le_bytes());
            hasher.update(image.image.patches.to_le_bytes());
            hasher.update(image.image.digest);
        }
        hasher.finalize().into()
    }

    /// Whether two keys share every KV-changing domain field hashed by
    /// [`Self::domain_digest`], without computing SHA-256.
    #[must_use]
    pub fn same_domain(&self, other: &Self) -> bool {
        self.content_id.zip(self.content_kind) == other.content_id.zip(other.content_kind)
            && self.weights == other.weights
            && self.tokenizer == other.tokenizer
            && self.namespace == other.namespace
            && self.context == other.context
            && self.adapter == other.adapter
            && self.engram == other.engram
            && self.images_unknown == other.images_unknown
            && self.prefix.render == other.prefix.render
            && self.prefix.page_tokens == other.prefix.page_tokens
            && self.prefix.images == other.prefix.images
    }

    /// Exact key equality: `Match` only when every field is known on both
    /// sides and equal, including the full [`PrefixIdentity`].
    #[cfg(test)]
    pub fn compare(&self, live: &Self) -> KeyCheck {
        self.compare_with_tokens(live, live.prefix.tokens.as_slice())
    }

    /// Exact key equality against a borrowed live token slice, avoiding a
    /// per-admission `Vec<u32>` copy of the live prompt.
    #[cfg(test)]
    pub fn compare_with_tokens(&self, live_meta: &Self, live_tokens: &[u32]) -> KeyCheck {
        self.compare_with_tokens_filtered(live_meta, live_tokens, || false)
    }

    /// Exact key equality against a borrowed live token slice with a lazy O(1)
    /// whole-block divergence check (`diverges`).
    ///
    /// Model-layer identity checks still run first so every non-prefix refusal
    /// code is preserved verbatim; `diverges` is evaluated only after the fast
    /// tail/midpoint token probes pass, avoiding both unnecessary `BlockChain`
    /// pointer chases on distinct tails and O(L) token scans when >50% prefix
    /// and closing chat-template suffix match.
    pub(crate) fn compare_with_tokens_filtered(
        &self,
        live_meta: &Self,
        live_tokens: &[u32],
        diverges: impl FnOnce() -> bool,
    ) -> KeyCheck {
        if let Some(check) = self.model_mismatch(live_meta) {
            return check;
        }
        if self.prefix.render != live_meta.prefix.render
            || self.prefix.page_tokens != live_meta.prefix.page_tokens
            || self.prefix.images != live_meta.prefix.images
            || !fast_slice_eq_u32_filtered(&self.prefix.tokens, live_tokens, diverges)
        {
            return KeyCheck::Miss(KeyField::Prefix);
        }
        KeyCheck::Match
    }

    /// Span-aware comparison: the model-layer fields must match and this
    /// cached prefix must continue into the live one (same page width,
    /// render, token head and in-span images). `Match` does not itself grant
    /// a hit — the table's wholeness/row/page audits still apply — it only
    /// clears the package layer.
    #[cfg(test)]
    pub fn continues(&self, live: &Self) -> KeyCheck {
        self.continues_with_tokens(live, live.prefix.tokens.as_slice())
    }

    /// Span-aware comparison against a borrowed live token slice, avoiding a
    /// per-admission `Vec<u32>` copy of the live prompt.
    #[cfg(test)]
    pub fn continues_with_tokens(&self, live_meta: &Self, live_tokens: &[u32]) -> KeyCheck {
        self.continues_with_tokens_filtered(live_meta, live_tokens, || false)
    }

    /// Span-aware comparison against a borrowed live token slice with a lazy
    /// O(1) whole-block divergence check (`diverges`).
    pub(crate) fn continues_with_tokens_filtered(
        &self,
        live_meta: &Self,
        live_tokens: &[u32],
        diverges: impl FnOnce() -> bool,
    ) -> KeyCheck {
        if let Some(check) = self.model_mismatch(live_meta) {
            return check;
        }
        // `continues_prefix` compares the token/render/image span; the page
        // width is geometry, not span, and a live request at another width
        // cannot address this cached span even with identical ids.
        if self.prefix.page_tokens != live_meta.prefix.page_tokens {
            return KeyCheck::Miss(KeyField::Prefix);
        }
        if self.prefix.continues_span_filtered(
            live_tokens,
            live_meta.prefix.render,
            &live_meta.prefix.images,
            diverges,
        ) {
            KeyCheck::Match
        } else {
            KeyCheck::Miss(KeyField::Prefix)
        }
    }

    /// Whether every model-layer identity field agrees between `self` and
    /// `live` (`model_mismatch(live).is_none()`).
    #[inline]
    pub(crate) fn model_matches(&self, live: &Self) -> bool {
        self.model_mismatch(live).is_none()
    }

    /// The model-layer gate shared by [`compare`](Self::compare) and
    /// [`continues`](Self::continues). Returns the first unknown or
    /// mismatched field in a fixed order, so callers get a deterministic
    /// reason.
    fn model_mismatch(&self, live: &Self) -> Option<KeyCheck> {
        [
            compare_content(self, live),
            compare_optional(
                self.weights.as_ref(),
                live.weights.as_ref(),
                KeyField::Weights,
            ),
            compare_optional(
                self.tokenizer.as_ref(),
                live.tokenizer.as_ref(),
                KeyField::Tokenizer,
            ),
            compare_optional(
                self.namespace.as_ref(),
                live.namespace.as_ref(),
                KeyField::Namespace,
            ),
            compare_optional(
                self.context.as_ref(),
                live.context.as_ref(),
                KeyField::Context,
            ),
        ]
        .into_iter()
        .flatten()
        .next()
        .or_else(|| compare_adapter(&self.adapter, &live.adapter))
        .or_else(|| (self.engram != live.engram).then_some(KeyCheck::Miss(KeyField::Engram)))
        .or_else(|| {
            (self.images_unknown || live.images_unknown)
                .then_some(KeyCheck::Unknown(KeyField::Prefix))
        })
    }
}

/// Compare the package content identity: digest **and** kind. A digest with
/// an unknown kind is unprovable; equal digests under different kinds are a
/// miss, never a match.
fn compare_content(cached: &PackageIdentity, live: &PackageIdentity) -> Option<KeyCheck> {
    match (
        cached.content_id.as_ref(),
        cached.content_kind,
        live.content_id.as_ref(),
        live.content_kind,
    ) {
        (Some(cached), Some(cached_kind), Some(live), Some(live_kind))
            if cached == live && cached_kind == live_kind =>
        {
            None
        }
        (Some(_), Some(_), Some(_), Some(_)) => Some(KeyCheck::Miss(KeyField::PackageContentId)),
        _ => Some(KeyCheck::Unknown(KeyField::PackageContentId)),
    }
}

/// Compare one optional field. Missing on either side is `Unknown` even when
/// both sides are missing: an unprovable fact is not a shared fact.
fn compare_optional<T: PartialEq>(
    cached: Option<&T>,
    live: Option<&T>,
    field: KeyField,
) -> Option<KeyCheck> {
    match (cached, live) {
        (Some(cached), Some(live)) if cached != live => Some(KeyCheck::Miss(field)),
        (Some(_), Some(_)) => None,
        _ => Some(KeyCheck::Unknown(field)),
    }
}

/// `Unsupported` on either side refuses; otherwise a differing adapter stack
/// is a miss.
fn compare_adapter(cached: &AdapterIdentity, live: &AdapterIdentity) -> Option<KeyCheck> {
    match (cached, live) {
        (AdapterIdentity::Unsupported, _) | (_, AdapterIdentity::Unsupported) => {
            Some(KeyCheck::Unknown(KeyField::Adapter))
        }
        (cached, live) if cached != live => Some(KeyCheck::Miss(KeyField::Adapter)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_salt_extracts_only_the_encoded_tail_suffix() {
        let salt = CacheSalt::from_raw("tenant-a").expect("non-empty salt");
        let hex = salt.to_hex();

        let encoded = CacheNamespace::new(CacheNamespace::with_cache_salt("base", Some(salt)));
        assert_eq!(encoded.cache_salt(), Some(salt));

        // An earlier literal prefix in the base namespace is not the encoding;
        // only the fixed-width tail suffix counts.
        let embedded = CacheNamespace::new(format!("base#salt:{hex}tail"));
        assert_eq!(embedded.cache_salt(), None);
        let embedded_and_tail = CacheNamespace::new(CacheNamespace::with_cache_salt(
            &format!("base#salt:{hex}"),
            Some(salt),
        ));
        assert_eq!(embedded_and_tail.cache_salt(), Some(salt));

        // A prefix without exactly 64 valid lowercase hex digits is unsalted.
        assert_eq!(CacheNamespace::new("base").cache_salt(), None);
        assert_eq!(
            CacheNamespace::new(format!("base{CACHE_SALT_NAMESPACE_PREFIX}{hex}x")).cache_salt(),
            None
        );
        assert_eq!(
            CacheNamespace::new(format!("base{CACHE_SALT_NAMESPACE_PREFIX}{}", &hex[..63]))
                .cache_salt(),
            None
        );
        assert_eq!(
            CacheNamespace::new(format!(
                "base{CACHE_SALT_NAMESPACE_PREFIX}{}",
                hex.to_uppercase()
            ))
            .cache_salt(),
            None
        );

        // Non-ASCII bases keep the same suffix-only behavior.
        let unicode = CacheNamespace::new(format!("模型{CACHE_SALT_NAMESPACE_PREFIX}{hex}"));
        assert_eq!(unicode.cache_salt(), Some(salt));
        let unicode_short = CacheNamespace::new("模型");
        assert_eq!(unicode_short.cache_salt(), None);
    }
}
