//! The prefix-cache key: token/render/image identity, the package identity
//! above it, and the comparison that turns them into a hit or a typed miss.
use super::*;
use sha2::{Digest, Sha256};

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
    pub tokens: Vec<u32>,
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
        let len = self.tokens.len();
        if tokens.len() <= len
            || render != self.render
            || !fast_slice_eq_u32(&tokens[..len], &self.tokens)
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

/// Exact `u32` slice equality that rejects shared-system-prefix mismatches in
/// O(1) by probing the tail and midpoint before scanning from index 0.
#[inline]
pub(crate) fn fast_slice_eq_u32(left: &[u32], right: &[u32]) -> bool {
    let len = left.len();
    if len != right.len() {
        return false;
    }
    if len == 0 {
        return true;
    }
    if left[len - 1] != right[len - 1] || left[len >> 1] != right[len >> 1] {
        return false;
    }
    left == right
}

/// Exact `u32` prefix check with O(1) tail/midpoint rejection before scanning
/// shared system+tool prefixes.
#[inline]
pub(crate) fn fast_starts_with_u32(tokens: &[u32], prefix: &[u32]) -> bool {
    let len = prefix.len();
    tokens.len() >= len && fast_slice_eq_u32(&tokens[..len], prefix)
}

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
    pub fn compare_with_tokens(&self, live_meta: &Self, live_tokens: &[u32]) -> KeyCheck {
        if let Some(check) = self.model_mismatch(live_meta) {
            return check;
        }
        if self.prefix.render != live_meta.prefix.render
            || self.prefix.page_tokens != live_meta.prefix.page_tokens
            || self.prefix.images != live_meta.prefix.images
            || !fast_slice_eq_u32(&self.prefix.tokens, live_tokens)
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
    pub fn continues_with_tokens(&self, live_meta: &Self, live_tokens: &[u32]) -> KeyCheck {
        if let Some(check) = self.model_mismatch(live_meta) {
            return check;
        }
        // `continues_prefix` compares the token/render/image span; the page
        // width is geometry, not span, and a live request at another width
        // cannot address this cached span even with identical ids.
        if self.prefix.page_tokens != live_meta.prefix.page_tokens {
            return KeyCheck::Miss(KeyField::Prefix);
        }
        if self.prefix.continues_span(
            live_tokens,
            live_meta.prefix.render,
            &live_meta.prefix.images,
        ) {
            KeyCheck::Match
        } else {
            KeyCheck::Miss(KeyField::Prefix)
        }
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
