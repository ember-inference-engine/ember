//! The prefix-cache correctness model — in executable form.
//!
//! Pure std-only: no CUDA, no `Session`, no package. Everything here models a
//! decision the server makes in `serve.rs` and cites the line it mirrors, so
//! the model cannot drift silently from the code it constrains. The two
//! policies are:
//!
//! * [`SoundTable`] — the contract proposes: identity covers tokens,
//!   render and images; an entry is stored only when the snapshot row really
//!   captured the advertised endpoint; row and page ownership are audited
//!   before every restore.
//! * [`LegacyTable`] — today's `serve.rs` behaviour, reproduced exactly
//!   (byte-token identity, store-after-any-request, clear-on-store, batch
//!   hits admitted, batch writes never invalidate), so every recorded
//!   wrong-resume class stays reproducible as a failing soundness audit.
//!
//! [`Sim`] is the ground truth both are judged against: it tracks which
//! request last wrote each KV page and what each snapshot row really holds,
//! and audits every admission. A policy is sound in a scenario exactly when
//! `Sim` accepts every admission it made; a stale or aliased resume is an
//! admission the audit rejects.

use std::collections::BTreeMap;
use std::collections::VecDeque;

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

    /// The same token/render/image continuation rule as
    /// [`continues`](Self::continues), for a caller that already holds the
    /// live [`PrefixIdentity`] (the package key below) instead of a
    /// [`Prompt`]. Both entry points share one implementation, so the model
    /// layer cannot drift from admission. The page width is geometry, not
    /// part of the span; [`PackageIdentity::continues`] checks it.
    pub fn continues_prefix(&self, live: &PrefixIdentity) -> bool {
        self.continues_span(&live.tokens, live.render, &live.images)
    }

    /// Token, render and image continuation over an explicit span.
    fn continues_span(&self, tokens: &[u32], render: RenderIdentity, images: &[ImageSpan]) -> bool {
        let len = self.tokens.len();
        if tokens.len() <= len || tokens[..len] != self.tokens[..] {
            return false;
        }
        if render != self.render {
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
    /// Entries written before the host-staging retirement. Kept as a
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

    /// Exact key equality: `Match` only when every field is known on both
    /// sides and equal, including the full [`PrefixIdentity`].
    #[allow(dead_code)]
    pub fn compare(&self, live: &Self) -> KeyCheck {
        if let Some(check) = self.model_mismatch(live) {
            return check;
        }
        if self.prefix != live.prefix {
            return KeyCheck::Miss(KeyField::Prefix);
        }
        KeyCheck::Match
    }

    /// Span-aware comparison: the model-layer fields must match and this
    /// cached prefix must continue into the live one (same page width,
    /// render, token head and in-span images). `Match` does not itself grant
    /// a hit — the table's wholeness/row/page audits still apply — it only
    /// clears the package layer.
    pub fn continues(&self, live: &Self) -> KeyCheck {
        if let Some(check) = self.model_mismatch(live) {
            return check;
        }
        // `continues_prefix` compares the token/render/image span; the page
        // width is geometry, not span, and a live request at another width
        // cannot address this cached span even with identical ids.
        if self.prefix.page_tokens != live.prefix.page_tokens {
            return KeyCheck::Miss(KeyField::Prefix);
        }
        if self.prefix.continues_prefix(&live.prefix) {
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

/// A prompt as the cache sees it: tokens, render, images, page geometry.
#[derive(Debug, Clone)]
pub struct Prompt {
    pub tokens: Vec<u32>,
    pub render: RenderIdentity,
    /// Identified images, in prompt order. Empty when the request has none.
    pub images: Vec<ImageSpan>,
    /// The request carried images the caller could not identify (no span, no
    /// pixel digest). The ids cannot tell two pictures apart, so admission
    /// refuses with [`Refusal::ImageIdentity`] rather than risking a restore of
    /// another picture's KV (D1/D8). H1 makes this a boot-side
    /// capability: once the processor hands over spans and digests, the caller
    /// sets this to `false` and fills `images`.
    pub images_unknown: bool,
    /// The package's declared page size (`contract_stage::page_tokens`,
    /// `contracts.page_tokens()` at boot.
    pub page_tokens: u32,
}

/// What a request's ladder actually left in a snapshot row.
///
/// The distinction matters because every snapshot of one request writes the
/// *same* row (`snapshot_slot`, `StageCtx::snapshot_slot`): the last snapshot to
/// execute is the row's state, and `remember_prefix` cannot see which one ran.
/// The split ladder (`default_ladder_split`) writes a snapshot at the
/// page-aligned split and no trailing close, so its planned endpoint is the one
/// a store may advertise. The dense ladder writes a closing snapshot at the
/// prompt's end (and another after the decodes). If a closing snapshot ever
/// executes after a split — an old plan, a regression, or a caller that builds
/// its own ladder — it writes the prompt's end, not prompt + decoded tokens:
/// `staged` advances only in the prefill arm and a snapshot stages
/// `staged.max(0)`. The endpoint is therefore a property of the *execution*,
/// which is why `Endpoint` records what ran instead of what was planned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum Endpoint {
    /// A snapshot at a page-aligned split: the only endpoint a cache entry may
    /// advertise. `consumed` is the token count it captured
    /// (`snapshot_consumed`, the `SNAPSHOT` arm, 389).
    Split { consumed: usize },
    /// A snapshot at the prompt's end (`ConsumedTokens` = the last prefill's
    /// end, the prefill and snapshot arms) — sound for the request that wrote it,
    /// unsound to advertise at any other length. This is what an image
    /// request and the dense ladder leave.
    Closing { consumed: usize },
    /// The request never snapshotted (broke before the snapshot launch, or a
    /// ladder with none). The row still holds whatever wrote it last.
    Unwritten,
}

/// What the runtime can prove about snapshot-row storage. The measured
/// behaviour: a row written by one request answered another's
/// continuation; the packager's `dst=18` finding) is [`NewestSnapshotOnly`]:
/// a later snapshot can occupy the rows an earlier slot still names, so any
/// write invalidates every entry. [`PerSlot`] is what Phase 2 needs
/// proven before the cache may hold more than the newest entry — today
/// `remember_prefix` implements it by clearing on every request
/// (`remember_prefix`'s clear).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum RowAliasing {
    /// Writing row R invalidates only entries naming R.
    PerSlot,
    /// Any snapshot write invalidates every entry (measured today).
    NewestSnapshotOnly,
}

/// Capabilities the runtime has actually demonstrated. Defaults are all
/// false: the sound table refuses what has not been measured, which is the
/// whole difference between this model and optimism.
#[derive(Debug, Clone, Copy, Default)]
pub struct Capabilities {
    /// A batched restore adopts the cached entry's actual page chain while every
    /// live lane holds a non-overlapping lease. This is opt-in and must be backed
    /// by a measurement of the serving integration. The
    /// default remains false: without that evidence **no** batch lane may restore,
    /// lane 0 included (I7).
    pub batch_restore_rebinds_pages: bool,
    /// The package carries a partial tail page (`partial_prefix_state`, b12x
    /// upstream candidate 0004), so a checkpoint may end inside a page
    /// (`hit_is_whole(.., partial = true)`, ember-core/src/stage.rs:559-562).
    /// With it the store advertises the endpoint the split snapshot captured
    /// instead of the page-rounded span, and admission accepts it.
    pub partial_pages: bool,
}

/// Which serving path admitted the request.
///
/// The path decides the **live state row** — `1` on the single path
/// (`Placement::default`'s `state_slot`), `1 + lane` in a batch
/// (`Live::state_slot = 1 + i`) — and where the batch capability is checked (I7).
/// A lane index alone cannot stand in for it: batch lane 0 is not the single path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum Path {
    Single,
    Batch { lane: usize },
}

impl Path {
    /// The live state row this path's request owns.
    pub fn state_slot(self) -> i64 {
        match self {
            Path::Single => 1,
            Path::Batch { lane } => 1 + lane as i64,
        }
    }
}

/// Which continuation mode produced an entry's state row.
///
/// The KV bytes are the same in both modes; the *checkpoint* is not. An `--mtp`
/// prefill is the publisher's absorbing operation, so its snapshot row carries
/// the recipe's complete continuation state (state + saved hidden vector),
/// while ordinary execution omits those draft-state updates. A row written by
/// one mode is therefore not a checkpoint the other can restore, and entries
/// are separated by mode exactly as serving separates them in the cache
/// namespace. Draft width,
/// concurrency and the verification policy are policy inside one mode and do
/// not change it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ContinuationMode {
    /// Ordinary execution: the dense ladder wrote the row.
    #[default]
    Ordinary,
    /// Learned speculation: the publisher's absorbing prefill wrote the row.
    Mtp,
}

impl ContinuationMode {
    /// The stable label for the entry's namespace and the metrics.
    pub fn code(self) -> &'static str {
        match self {
            ContinuationMode::Ordinary => "ordinary",
            ContinuationMode::Mtp => "continuation",
        }
    }
}

/// The execution arm whose prefill staged a checkpoint's state row.
///
/// The mode is a boot fact; the arm is a per-request policy inside one boot
/// (`serve::mtp_speculation_arm`) and it changes what the row holds. A
/// speculative lane's prefill is the publisher's absorbing operation: its
/// launches stage the catalogue's execution block and its state transfer copies
/// the recipe's draft-state regions. The dense arm stages one row and omits
/// those draft-state updates. The transfer moves the row as the *writer* staged
/// it, so a checkpoint is not portable across the arms: a speculative restore of
/// a dense-staged row would read a block the dense arm never wrote
/// .
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateArm {
    /// The dense ladder wrote the row (ordinary execution).
    Dense,
    /// The speculative publisher ladder wrote the row (catalog block + draft
    /// state).
    Speculative,
}

impl StateArm {
    /// The arm a lane's prefill staged, from its `SpecArm` choice.
    pub fn staged(speculative: bool) -> Self {
        if speculative {
            Self::Speculative
        } else {
            Self::Dense
        }
    }
}

/// Request facts that decide whether its snapshot may become an entry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Request {
    /// The request itself restored a cached prefix.
    pub resumed: bool,
    /// The continuation mode this request ran and may read. An entry of the
    /// other mode is not a candidate: its checkpoint holds a different state.
    pub mode: ContinuationMode,
}

/// The two row roles a boot assigns, in the one index space they share.
///
/// * **live** state rows — one per concurrent path: `1` single, `1 + lane`
///   batch (`Live::state_slot = 1 + i`, `Placement::default`'s `state_slot`);
/// * the **snapshot** ring — `2..=slot_hi` as `serve` builds it today
///   (the `EMBER_CACHE_SLOTS` ring, `slot_lo = 2` at 1779).
///
/// They are the same pool, so they must be **disjoint**, and today they are
/// not (D11): with `--max-batch 2`, lane 1's live row is 2 — the very row lane
/// 0's snapshot just wrote. Lane 1's state write destroys lane 0's snapshot,
/// and a later restore of it reads another request's state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rows {
    /// Live state rows, `[lo, hi]` inclusive.
    pub live: (i64, i64),
    /// Snapshot rows, `[lo, hi]` inclusive.
    pub snapshot: (i64, i64),
}

#[allow(dead_code)]
impl Rows {
    /// The numbering `serve.rs` assigns today: live `1..=max_batch`, ring
    /// `2..=snapshots`. Overlaps for every `max_batch >= 2` (D11).
    pub fn serve_today(max_batch: usize, snapshots: i64) -> Self {
        Self {
            live: (1, max_batch.max(1) as i64),
            snapshot: (2, snapshots.max(2)),
        }
    }

    /// The numbering the contract requires: the ring starts **above** the live
    /// rows, so no row carries two roles. `max_batch = 1` reproduces today's
    /// `2..=snapshots`; every larger batch trades that many snapshot rows for
    /// live ones.
    ///
    /// Fallible, and it never widens the declared end (D12): a package that
    /// declares fewer than `max_batch + 2` snapshot rows cannot host the ring
    /// above the live rows. Clamping the end up to the start fabricated a row
    /// the pool does not back, and the disjointness check then accepted it.
    pub fn reserved(max_batch: usize, snapshots: i64) -> Result<Self, RowRoleError> {
        let live_hi = max_batch.max(1) as i64;
        let rows = Self {
            live: (1, live_hi),
            snapshot: (live_hi + 1, snapshots),
        };
        // `snapshots` is the *declared* ring end, so a value at or below the
        // ring start is an inverted range — illegal, not "empty" — and `check`
        // names it rather than pretending no ring was requested.
        rows.check()?;
        // Two ring rows, or I8 has nothing to prefer and `alloc_slot_avoiding`
        // cannot keep its promise. Inversion was refused above, so `<=` here is
        // exactly "one row".
        if rows.snapshot.1 <= rows.snapshot.0 {
            return Err(RowRoleError::NoRoom {
                live_hi,
                snapshot_hi: rows.snapshot.1,
            });
        }
        Ok(rows)
    }

    /// Whether no row carries both roles.
    pub fn is_disjoint(&self) -> bool {
        self.live.1 < self.snapshot.0 || self.snapshot.1 < self.live.0
    }

    /// Fail closed on a boot whose row roles overlap: nothing downstream can
    /// tell a live write from a snapshot write, so the pool would lose state
    /// the cache still names.
    ///
    /// An inverted range is checked first. In an inclusive row index space
    /// `lo > hi` names no rows, so it cannot be read as "no ring"; treating it
    /// as disjoint let a boot reserve rows it could never address.
    pub fn check(&self) -> Result<(), RowRoleError> {
        if self.live.0 > self.live.1 || self.snapshot.0 > self.snapshot.1 {
            return Err(RowRoleError::Inverted { rows: *self });
        }
        if self.is_disjoint() {
            Ok(())
        } else {
            Err(RowRoleError::Overlap { rows: *self })
        }
    }
}

/// A boot whose row roles cannot be served: a row range is inverted (D12), the
/// two roles overlap (D11), or the pool cannot reserve the ring above the live
/// rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowRoleError {
    /// `lo > hi` in one of the ranges. An inclusive row range has no "empty"
    /// spelling, so this is an illegal boot, not a ring of zero rows.
    Inverted { rows: Rows },
    /// A row carries both roles (D11).
    Overlap { rows: Rows },
    /// The package does not declare two snapshot rows above the live rows:
    /// `1 + max_batch` must leave at least two ring rows (I8 needs two).
    NoRoom { live_hi: i64, snapshot_hi: i64 },
}

impl std::fmt::Display for RowRoleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RowRoleError::Inverted { rows } => write!(
                f,
                "row range is inverted: live state rows {:?}, snapshot ring {:?}; an inclusive \
                 range with start > end names no rows, so the boot cannot reserve row roles",
                rows.live, rows.snapshot
            ),
            RowRoleError::Overlap { rows } => write!(
                f,
                "live state rows {:?} overlap the snapshot ring {:?}: a lane's state write would \
                 destroy a cached snapshot in the same pool",
                rows.live, rows.snapshot
            ),
            RowRoleError::NoRoom {
                live_hi,
                snapshot_hi,
            } => write!(
                f,
                "live state rows 1..={live_hi} leave no two-row snapshot ring below {snapshot_hi}: \
                 lower --max-batch or declare more snapshot rows"
            ),
        }
    }
}

impl std::error::Error for RowRoleError {}

/// Everything a boot fixes before the first request: the page geometry, the two
/// row ranges, how many lanes may run, and the page window.
///
/// Built from what `serve`/`session` already know at boot — no new parser:
///
/// | field | boot source |
/// |---|---|
/// | `page_tokens` | `contract_stage::page_tokens(package)` = `ModelContract.cache.page_tokens` (`contracts.page_tokens()` at boot) |
/// | `snapshot_rows` | `serving_identity(package)`'s snapshot count, `EMBER_CACHE_SLOTS` override (the `EMBER_CACHE_SLOTS` ring) |
/// | `max_batch` | `--max-batch` clamped to the plan's `concurrency` (the `--max-batch` clamp) |
/// | `pages_per_request` | `backed / plan.concurrency`, else `page_tables` shape[1] / `plan.concurrency` (`Serving::pages_per_request`) |
/// | `backed_pages` | `session::Declared::backed().pages` — the pages this boot mapped |
///
/// Two rules make it a valid geometry, and both are checked here rather than
/// discovered per request: the live rows and the snapshot ring must be disjoint
/// (I9), and the ring must keep at least two rows above the live rows (I8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub page_tokens: u32,
    /// Where the snapshot ring starts and ends; `live` is `1..=max_batch`.
    pub rows: Rows,
    pub max_batch: usize,
    /// The default page slice one request owns (`Serving::pages_per_request`).
    /// Admission may place a larger demand-based window in the whole backing;
    /// this value is the static hint, not a per-request ceiling.
    pub pages_per_request: i64,
    /// Pages this boot mapped, `None` when it mapped no plane of its own.
    pub backed_pages: Option<u64>,
}

/// Why a boot cannot form a [`Geometry`]: it has no room for the row roles, or
/// the two page-size declarations disagree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum GeometryFault {
    Rows(RowRoleError),
    /// `ModelContract.cache.page_tokens` and `ServingContract.page_tokens`
    /// disagree. Page ids are physical, so the boot must not pick one silently
    /// the cache contract's value is the one `serve` stages
    /// today (`contract_stage::page_tokens`), and a mismatch is a package defect
    /// to raise with the packager.
    PageTokens {
        cache: u32,
        serving: u32,
    },
}

impl std::fmt::Display for GeometryFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GeometryFault::Rows(e) => write!(f, "{e}"),
            GeometryFault::PageTokens { cache, serving } => write!(
                f,
                "page size disagrees: cache contract says {cache} tokens/page, serving contract \
                 says {serving}; page ids are physical, so the boot cannot pick one silently"
            ),
        }
    }
}

impl std::error::Error for GeometryFault {}

#[allow(dead_code)]
impl Geometry {
    /// Derive the geometry from a boot's declared pool.
    ///
    /// Both page-size declarations are inputs because a boot has both
    /// (`ModelContract.cache.page_tokens` and `ServingContract.page_tokens`),
    /// and they must agree — see [`GeometryFault::PageTokens`].
    ///
    /// `snapshot_rows` is the package's declared ring end (`slot_hi`), not its
    /// start: the contract reserves `1..=max_batch` for live state rows and
    /// starts the ring at `max_batch + 1` (D11/I9).
    pub fn build(
        cache_page_tokens: u32,
        serving_page_tokens: u32,
        snapshot_rows: i64,
        max_batch: usize,
        pages_per_request: i64,
        backed_pages: Option<u64>,
    ) -> Result<Self, GeometryFault> {
        if cache_page_tokens != serving_page_tokens {
            return Err(GeometryFault::PageTokens {
                cache: cache_page_tokens,
                serving: serving_page_tokens,
            });
        }
        Self::new(
            cache_page_tokens,
            snapshot_rows,
            max_batch,
            pages_per_request,
            backed_pages,
        )
        .map_err(GeometryFault::Rows)
    }

    /// Derive the geometry when the page size is already decided (one source,
    /// or the sources agree).
    pub fn new(
        page_tokens: u32,
        snapshot_rows: i64,
        max_batch: usize,
        pages_per_request: i64,
        backed_pages: Option<u64>,
    ) -> Result<Self, RowRoleError> {
        let max_batch = max_batch.max(1);
        // `Rows::reserved` is fallible for the same reasons the boot is (D12):
        // an inverted ring, an overlap, or one ring row.
        let rows = Rows::reserved(max_batch, snapshot_rows)?;
        Ok(Self {
            page_tokens: page_tokens.max(1),
            rows,
            max_batch,
            pages_per_request: pages_per_request.max(1),
            backed_pages,
        })
    }

    /// The page-rounded prefix a cache-able request splits at and advertises:
    /// `(len - 1) / page * page`. It leaves at least one token to prefill (a hit
    /// that consumes the whole prompt has no suffix to sample from), and it is
    /// the number `remember_prefix` computes and `plan_ladder` splits at, which
    /// is why one function owns it now.
    pub fn span(&self, prompt_len: usize) -> usize {
        prompt_len.saturating_sub(1) / self.page_tokens.max(1) as usize
            * self.page_tokens.max(1) as usize
    }

    /// Pages a request's whole window covers — prompt **and** answer, which is
    /// what `check_page_window` bounds.
    pub fn window_pages(&self, prompt_len: usize, budget: u32) -> u64 {
        (prompt_len as u64)
            .saturating_add(budget as u64)
            .div_ceil(self.page_tokens.max(1) as u64)
    }
}

/// Why a request was not resumed. Every refusal is a full prefill that still
/// advances the generation and the snapshot ring (the single-request admission site); a
/// refusal is therefore never a correctness problem, only a lost hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// Identity mismatch over the cached span: tokens, render, or an image
    /// the span touches. Also the cold-cache answer.
    Identity,
    /// The prompt continues an entry written by the other continuation mode;
    /// that checkpoint's draft state is not this request's, so it is not a
    /// candidate.
    Mode,
    /// The prompt continues an entry the *dense* arm staged, and this request
    /// may run the speculative arm: the checkpoint holds ordinary-execution
    /// bytes, not the execution block a speculative restore reads
    /// .
    Arm,
    /// The boot's clamped cache cannot back the request's whole window
    ///  — a hit is
    /// not exempt.
    ContextLimit,
    /// The entry names a row that no longer holds the advertised endpoint —
    /// the slot-5 shape
    StaleRow { slot: i64 },
    /// The KV pages under the prefix were rewritten after the snapshot (a
    /// batch lane, or a later request at page base 0).
    AliasedPages,
    /// A batch lane may not restore unless the caller explicitly enables a
    /// measured page-rebinding capability — lane 0 included (I7).
    BatchRestoreUnsupported,
    /// The lane is outside the live-row range this boot reserved.
    NoSuchLane { lane: usize, max_batch: usize },
    /// The request carries images whose spans/digests the caller could not
    /// supply (`Prompt::images_unknown`): the token ids alone cannot tell two
    /// pictures apart (`ember-core::chat::insert_image`), so no hit is safe.
    ImageIdentity,
}

impl Refusal {
    /// A stable, low-cardinality label for `prefix_misses{reason}` (S6).
    pub fn code(self) -> &'static str {
        match self {
            Refusal::Identity => "identity",
            Refusal::Mode => "mode",
            Refusal::Arm => "arm",
            Refusal::ContextLimit => "context_limit",
            Refusal::StaleRow { .. } => "stale_row",
            Refusal::AliasedPages => "aliased_pages",
            Refusal::BatchRestoreUnsupported => "batch_restore",
            Refusal::NoSuchLane { .. } => "no_such_lane",
            Refusal::ImageIdentity => "image_identity",
        }
    }
}

/// A granted resume (`contract_stage::Resume`, `Resume`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hit {
    /// Tokens the cached state holds; the prefill starts after them.
    pub prefix_len: usize,
    /// The snapshot row the restore reads.
    pub prefix_slot: i64,
    /// Insertion sequence of the source entry. `restore` requires it, so a row
    /// reused by a different prefix of the same length cannot masquerade as
    /// this hit.
    pub prefix_seq: u64,
    /// The snapshot row this request's own snapshots write — the split one the
    /// cache keeps, not the closing one a dense ladder appends.
    pub snapshot_slot: i64,
    /// The live state row this request owns (`Resume`'s `LiveStateRow`): the
    /// restore's destination and every snapshot's source (the three state-row atoms).
    pub state_slot: i64,
    /// The request-row generation this request claims.
    pub generation: i64,
    pub page_tokens: u32,
}

/// Pages a span of `consumed` tokens covers at `page_tokens` per page.
fn prefix_pages(consumed: usize, page_tokens: u32) -> u64 {
    (consumed as u64).div_ceil(page_tokens.max(1) as u64)
}

/// One cached prefix: its identity, the row its snapshot lives in, the
/// generation that request ran at, and the sim time the snapshot was taken
/// (the page audit's reference point).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub identity: PrefixIdentity,
    /// The continuation mode that wrote this checkpoint (`ContinuationMode`).
    pub mode: ContinuationMode,
    /// The arm whose prefill staged the row (`StateArm`): a continuation-mode
    /// request restores only a row the speculative arm wrote.
    pub arm: StateArm,
    /// The snapshot row (`Resume.snapshot_slot`).
    pub slot: i64,
    /// The request-row generation the snapshot was written under.
    pub generation: i64,
    /// What the last snapshot into `slot` captured.
    pub endpoint: Endpoint,
    /// Sim tick of the snapshot: any page write after this tick aliases.
    pub tick: u64,
    /// Last admission hit (0 = never); victim order is `(last_used, seq)`.
    pub last_used: u64,
    /// Monotonic insertion sequence: the deterministic tie-break.
    pub seq: u64,
}

impl Entry {
    /// Whole KV pages this checkpoint occupies: the page count of the span it
    /// advertises at its own boot's page width. This is the capacity unit.
    pub fn pages(&self) -> u64 {
        prefix_pages(self.identity.tokens.len(), self.identity.page_tokens)
    }
}

/// Why the store did or did not take the snapshot. The hook
/// exposes this as its `miss` outcome, and a runtime can label
/// `prefix_store_suppressed{reason}` from it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreOutcome {
    /// The row audited true and the entry is in the table.
    Stored,
    /// The request itself restored: a post-restore snapshot is one restore
    /// removed from a prefill.
    Resumed,
    /// The ladder's last executed snapshot was not a split: a closing or
    /// unwritten row is not a checkpoint (I2/D2).
    NotSplit,
    /// The split's consumption is not the page-rounded span this package can
    /// restore (and it carries no partial tail page) (I2).
    NotAWholeSpan,
    /// The span is zero: a hit that consumes the whole prompt has no suffix.
    EmptySpan,
    /// The row does not hold the advertised span at the generation (I3).
    RowMismatch,
    /// The prompt carried images the caller could not identify, so no entry it
    /// leaves is safe to restore (D1/D8): the ids cannot tell two pictures
    /// apart, and a span stored from them would advertise a prefix nothing can
    /// prove.
    UnidentifiedImage,
    /// Capacity admission refused the store: one entry alone is larger than the
    /// cache (`EntryTooLarge`), or pinned entries left no victim to make room
    /// (`PinDuringEviction`). The snapshot itself executed; only the entry is
    /// absent.
    Rejected(CacheError),
}

impl StoreOutcome {
    /// Stable low-cardinality label for
    /// `ember_session_store_suppressed_total{reason=...}`. `Stored` is not a
    /// suppression and the caller must not emit it; every other outcome names
    /// why the store was suppressed.
    pub fn code(self) -> &'static str {
        match self {
            StoreOutcome::Stored => "stored",
            StoreOutcome::Resumed => "resumed",
            StoreOutcome::NotSplit => "not_split",
            StoreOutcome::NotAWholeSpan => "not_whole_span",
            StoreOutcome::EmptySpan => "empty_span",
            StoreOutcome::RowMismatch => "row_mismatch",
            StoreOutcome::UnidentifiedImage => "unidentified_image",
            StoreOutcome::Rejected(error) => error.code(),
        }
    }
}

/// Capacity in the pool's own units: **whole KV pages** across resident entries.
/// An entry costs the whole pages of the span it advertises ([`Entry::pages`]);
/// there is no separate entry cap because an entry always costs at least one
/// page. `page_bytes` is the boot's page width, for byte reporting only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capacity {
    pub pages: u64,
    pub page_bytes: u64,
}

#[allow(dead_code)]
impl Capacity {
    pub const fn new(pages: u64, page_bytes: u64) -> Self {
        Self { pages, page_bytes }
    }

    pub const fn bytes(self) -> u64 {
        self.pages.saturating_mul(self.page_bytes)
    }
}

/// Why an entry left by policy. Invalidation (snapshot write, reused snapshot
/// row, `forget`) is an ownership rule, not an eviction, and is not counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvictionReason {
    Capacity,
    Explicit,
}

#[allow(dead_code)]
impl EvictionReason {
    pub fn code(self) -> &'static str {
        match self {
            EvictionReason::Capacity => "capacity",
            EvictionReason::Explicit => "explicit",
        }
    }
}

/// One entry removed by policy, with the facts needed to account for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Eviction {
    pub slot: i64,
    pub reason: EvictionReason,
    pub pages: u64,
    pub bytes: u64,
}

/// The typed cache refusals; a refusal means the caller runs a fresh prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheError {
    /// The named prefix is no longer resident (explicit or capacity eviction).
    EvictedPrefix { slot: i64 },
    /// An eviction needed this row but a pin held it. Release the pin and retry.
    PinDuringEviction { slot: i64 },
    /// One entry alone costs more than the whole capacity; no victim can fit it.
    EntryTooLarge { pages: u64, capacity_pages: u64 },
    /// The request's page lease is shorter than the stored prefix it would hand
    /// to the cache. A pooled store moves ids, never copies bytes, so a short
    /// lease cannot be made whole and the store is refused.
    LeaseTooShort { wanted: usize, got: usize },
    /// The page ids are not the lease's leading ids: the entry would name pages
    /// it does not own, so a later restore or eviction cannot preserve them.
    LeaseMismatch { pages: usize },
    /// A chain parent cannot carry this store: missing, poisoned, not a prefix, or unaddressable.
    ChainLink,
}

#[allow(dead_code)]
impl CacheError {
    /// Stable label for `prefix_store_suppressed{reason}` / restore refusals.
    pub fn code(self) -> &'static str {
        match self {
            CacheError::EvictedPrefix { .. } => "evicted_prefix",
            CacheError::PinDuringEviction { .. } => "pin_during_eviction",
            CacheError::EntryTooLarge { .. } => "entry_too_large",
            CacheError::LeaseTooShort { .. } => "lease_too_short",
            CacheError::LeaseMismatch { .. } => "lease_mismatch",
            CacheError::ChainLink => "chain_link",
        }
    }
}

/// The cache's counters. `pages`/`bytes` are re-derived from the resident
/// entries, so the accounting identity is a measurement, not a second gauge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheMetrics {
    pub entries: u64,
    pub pages: u64,
    pub bytes: u64,
    /// `None` when the table is unbounded (the snapshot ring is its only bound).
    pub capacity_pages: Option<u64>,
    pub capacity_bytes: Option<u64>,
    pub hits: u64,
    pub misses: u64,
    pub evictions_capacity: u64,
    pub evictions_explicit: u64,
    /// Times victim selection passed over a pinned entry.
    pub pinned_avoided: u64,
}

#[allow(dead_code)]
impl CacheMetrics {
    pub fn evictions(self) -> u64 {
        self.evictions_capacity + self.evictions_explicit
    }
}

/// The proposed cache: identity-keyed, endpoint-verified, ownership-audited.
///
/// Invariants:
///
/// * **I1 identity** — a hit requires token, render and image equality over
///   the cached span.
/// * **I2 wholeness** — a hit's endpoint is page-aligned and leaves a suffix
///   (`stage::hit_is_whole`), unless the package carries a partial tail page.
/// * **I3 verified endpoint** — an entry is stored only when the row's last
///   *executed* snapshot captured exactly the advertised consumption at the
///   recorded generation (checked at store time *and* at every restore).
/// * **I4 no restore-after-restore** — a request that itself restored never
///   stores.
/// * **I5 invalidation** — a snapshot write invalidates per the pool's
///   aliasing; `Unwritten` is not a write and invalidates nothing.
/// * **I6 budget** — a hit still passes `check_page_window` for the whole
///   request against the pages this boot backs.
/// * **I7 measured batch rebind** — a batch lane restores only when the caller
///   opts into a measured page-rebind implementation; the default refuses, and
///   lane 0 is still a batch lane, not the single path.
/// * **I8 row preference** — a hit prefers a snapshot row other than the one it
///   restores (hit rate, not correctness).
/// * **I9 row-role disjointness** — a boot's live state rows and its snapshot
///   ring do not overlap, and a hit names both without mixing them (D11).
///
/// **Eviction policy**. Capacity is counted in whole KV pages; an
/// entry costs the pages of the span it advertises. When admission of a new
/// entry needs room, the victim is the **least-recently-used unpinned entry**
/// (`Entry::last_used`, ties by insertion `Entry::seq`), so the order is
/// deterministic for a given operation sequence. Capacity selection and
/// explicit `evict` never remove a pinned entry: they skip it
/// (`pinned_avoided`) or refuse (`PinDuringEviction`). A pinned entry can still
/// be *invalidated* — a snapshot write into its row, a ring row reused by
/// `alloc_slot`, or `forget` — because those are ownership facts about the
/// pool, not policy choices; invalidation drops the pins with the entry and is
/// not counted as an eviction.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SoundTable {
    entries: VecDeque<Entry>,
    /// Ring of snapshot rows the package declares: `[lo, hi]` inclusive
    /// (the `EMBER_CACHE_SLOTS` ring, `slot_lo = 2` at 1779).
    slot_lo: i64,
    slot_hi: i64,
    /// Highest live state row (1 single path, `max_batch` when batching).
    live_hi: i64,
    max_batch: usize,
    next_slot: i64,
    generation: i64,
    row_aliasing: RowAliasing,
    /// Page capacity; `None` = unbounded (the ring remains the only limit).
    capacity: Option<Capacity>,
    /// Restore pins by snapshot row. Never a capacity victim; explicit evict
    /// refuses.
    pinned: BTreeMap<i64, u32>,
    /// Victim selected by [`SoundTable::select_victim`] and not yet committed.
    /// Pinning it is the `PinDuringEviction` refusal.
    pending_victim: Option<i64>,
    /// Monotonic use clock, bumped on insert and on every admission hit.
    usage: u64,
    /// Monotonic insertion sequence, the deterministic tie-break.
    next_seq: u64,
    /// Resident pages maintained incrementally; `metrics` re-derives it and
    /// debug-asserts the two agree.
    pages_used: u64,
    hits: u64,
    misses: u64,
    evictions_capacity: u64,
    evictions_explicit: u64,
    pinned_avoided: u64,
}

impl Hit {
    /// The exact staging struct `serve` passes into `contract_stage::ladder`
    /// (`Resume`, `Resume`). The live state row is not part of
    /// `Resume`: it is the lane's placement (`Placement::state_slot`), which
    /// must be `state_slot` here.
    pub fn resume(self) -> crate::contract_stage::Resume {
        crate::contract_stage::Resume {
            prefix_len: self.prefix_len,
            prefix_slot: self.prefix_slot,
            snapshot_slot: self.snapshot_slot,
            generation: self.generation,
            // The pure cache model tracks rows, not physical KV pages; the serving
            // integration adds its page lease before calling the ladder.
            page_base: 0,
        }
    }
}

#[allow(dead_code)]
impl SoundTable {
    /// A single-path table over a package's snapshot rows `[lo, hi]`, as
    /// `serve` builds it (the `EMBER_CACHE_SLOTS` ring).
    pub fn new(slot_lo: i64, slot_hi: i64, row_aliasing: RowAliasing) -> Self {
        debug_assert!(slot_lo > 1, "live row 1 must sit below the ring");
        debug_assert!(slot_hi - slot_lo >= 1, "the ring needs two rows (I8)");
        Self {
            entries: VecDeque::new(),
            slot_lo,
            slot_hi,
            live_hi: 1,
            max_batch: 1,
            next_slot: slot_lo,
            generation: 0,
            row_aliasing,
            capacity: None,
            pinned: BTreeMap::new(),
            pending_victim: None,
            usage: 0,
            next_seq: 0,
            pages_used: 0,
            hits: 0,
            misses: 0,
            evictions_capacity: 0,
            evictions_explicit: 0,
            pinned_avoided: 0,
        }
    }

    /// Bound the table by [`Capacity`]; without this the snapshot ring is its
    /// only bound.
    pub fn with_capacity(mut self, capacity: Capacity) -> Self {
        self.capacity = Some(capacity);
        self
    }

    /// Counters; `pages`/`bytes` are re-derived and debug-asserted against the
    /// incremental gauge, so a missed charge is a test failure.
    pub fn metrics(&self) -> CacheMetrics {
        let pages: u64 = self.entries.iter().map(Entry::pages).sum();
        debug_assert_eq!(pages, self.pages_used, "capacity accounting drifted");
        let page_bytes = self.capacity.map_or(0, |c| c.page_bytes);
        CacheMetrics {
            entries: self.entries.len() as u64,
            pages,
            bytes: pages.saturating_mul(page_bytes),
            capacity_pages: self.capacity.map(|c| c.pages),
            capacity_bytes: self.capacity.map(Capacity::bytes),
            hits: self.hits,
            misses: self.misses,
            evictions_capacity: self.evictions_capacity,
            evictions_explicit: self.evictions_explicit,
            pinned_avoided: self.pinned_avoided,
        }
    }

    /// Pin a resident entry for its restore. Pinning the row already selected
    /// as victim is refused: pin before eviction starts, not during it.
    pub fn pin(&mut self, slot: i64) -> Result<(), CacheError> {
        if self.pending_victim == Some(slot) {
            return Err(CacheError::PinDuringEviction { slot });
        }
        if !self.entries.iter().any(|e| e.slot == slot) {
            return Err(CacheError::EvictedPrefix { slot });
        }
        *self.pinned.entry(slot).or_insert(0) += 1;
        Ok(())
    }

    /// Release one pin, idempotently: the release path must not fail after an
    /// error.
    pub fn unpin(&mut self, slot: i64) {
        if let Some(count) = self.pinned.get_mut(&slot) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.pinned.remove(&slot);
            }
        }
    }

    /// Verify a granted hit's source is still resident. An evicted prefix is
    /// refused explicitly, never served or rebuilt (a resumed request stores
    /// nothing, I4); the pin taken before the restore closes the window.
    pub fn restore(&self, hit: &Hit) -> Result<(), CacheError> {
        let resident = self.entries.iter().any(|e| {
            e.slot == hit.prefix_slot
                && e.seq == hit.prefix_seq
                && e.identity.tokens.len() == hit.prefix_len
        });
        if resident {
            Ok(())
        } else {
            Err(CacheError::EvictedPrefix {
                slot: hit.prefix_slot,
            })
        }
    }

    /// Phase one: select and mark the victim without removing it. The marked
    /// row cannot be pinned. Deterministic order: smallest `(last_used, seq)`
    /// among unpinned entries; skipped pins count in `pinned_avoided`.
    pub fn select_victim(&mut self) -> Option<i64> {
        if let Some(pending) = self.pending_victim {
            return Some(pending);
        }
        let mut best: Option<(u64, u64, i64)> = None;
        let mut pinned = 0u64;
        for entry in &self.entries {
            if self.pinned.get(&entry.slot).is_some_and(|n| *n > 0) {
                pinned += 1;
                continue;
            }
            let key = (entry.last_used, entry.seq, entry.slot);
            if best.is_none_or(|b| key < b) {
                best = Some(key);
            }
        }
        self.pinned_avoided += pinned;
        self.pending_victim = best.map(|(_, _, slot)| slot);
        self.pending_victim
    }

    /// Phase two: remove the selected victim and count it under `reason`.
    pub fn commit_eviction(&mut self, reason: EvictionReason) -> Option<Eviction> {
        let slot = self.pending_victim.take()?;
        let entry = self.take_entry(slot)?;
        match reason {
            EvictionReason::Capacity => self.evictions_capacity += 1,
            EvictionReason::Explicit => self.evictions_explicit += 1,
        }
        Some(Eviction {
            slot,
            reason,
            pages: entry.pages(),
            bytes: entry
                .pages()
                .saturating_mul(self.capacity.map_or(0, |c| c.page_bytes)),
        })
    }

    /// Evict one resident, unpinned entry. A pinned entry or an unknown slot is
    /// refused.
    pub fn evict(&mut self, slot: i64) -> Result<Eviction, CacheError> {
        if !self.entries.iter().any(|e| e.slot == slot) {
            return Err(CacheError::EvictedPrefix { slot });
        }
        if self.pinned.contains_key(&slot) {
            return Err(CacheError::PinDuringEviction { slot });
        }
        let entry = self.take_entry(slot).expect("resident");
        self.evictions_explicit += 1;
        Ok(Eviction {
            slot,
            reason: EvictionReason::Explicit,
            pages: entry.pages(),
            bytes: entry
                .pages()
                .saturating_mul(self.capacity.map_or(0, |c| c.page_bytes)),
        })
    }

    /// Remove one entry and its accounting; every removal path goes through
    /// here so the page gauge cannot disagree with the entries.
    fn take_entry(&mut self, slot: i64) -> Option<Entry> {
        let pos = self.entries.iter().position(|e| e.slot == slot)?;
        let entry = self.entries.remove(pos)?;
        self.pages_used -= entry.pages();
        self.pinned.remove(&slot);
        if self.pending_victim == Some(slot) {
            self.pending_victim = None;
        }
        debug_assert_eq!(
            self.pages_used,
            self.entries.iter().map(Entry::pages).sum::<u64>(),
            "capacity accounting drifted"
        );
        Some(entry)
    }

    /// Evict unpinned LRU entries until `pages` more fit. An oversized single
    /// entry is `EntryTooLarge`; only-pinned candidates are `PinDuringEviction`.
    fn reserve(&mut self, pages: u64) -> Result<(), CacheError> {
        let Some(capacity) = self.capacity else {
            return Ok(());
        };
        if pages > capacity.pages {
            return Err(CacheError::EntryTooLarge {
                pages,
                capacity_pages: capacity.pages,
            });
        }
        // Refuse before evicting: if even every unpinned page removed leaves no
        // room, removing them first would thrash the cache for a store that must
        // fail anyway.
        let pinned_pages: u64 = self
            .entries
            .iter()
            .filter(|e| self.pinned.contains_key(&e.slot))
            .map(Entry::pages)
            .sum();
        if pinned_pages.saturating_add(pages) > capacity.pages {
            let slot = self.pinned.keys().next().copied().unwrap_or(-1);
            return Err(CacheError::PinDuringEviction { slot });
        }
        while self.pages_used.saturating_add(pages) > capacity.pages {
            if self.select_victim().is_none() {
                let slot = self.pinned.keys().next().copied().unwrap_or(-1);
                return Err(CacheError::PinDuringEviction { slot });
            }
            self.commit_eviction(EvictionReason::Capacity);
        }
        Ok(())
    }

    fn touch(&mut self, slot: i64) {
        self.usage += 1;
        if let Some(entry) = self.entries.iter_mut().find(|e| e.slot == slot) {
            entry.last_used = self.usage;
        }
    }

    /// A table for `max_batch` concurrent paths whose row roles must not
    /// overlap (I9). Returns [`RowRoleError`] for the numbering `serve` uses
    /// today as soon as `max_batch >= 2`, for an inverted ring, and for a ring
    /// with fewer than two rows; `Rows::reserved` is the fixed numbering and is
    /// fallible for the same reasons.
    pub fn with_batch(
        max_batch: usize,
        slot_lo: i64,
        slot_hi: i64,
        row_aliasing: RowAliasing,
    ) -> Result<Self, RowRoleError> {
        let rows = Rows {
            live: (1, max_batch.max(1) as i64),
            snapshot: (slot_lo, slot_hi),
        };
        rows.check()?;
        // The ring-size floor is part of the boot: `SoundTable::new` only has a
        // debug assertion, so a release build would otherwise accept a one-row
        // (or empty) ring and break I8's promise. Inversion was refused by
        // `check`, so `<=` is exactly "one row".
        if slot_hi <= slot_lo {
            return Err(RowRoleError::NoRoom {
                live_hi: rows.live.1,
                snapshot_hi: slot_hi,
            });
        }
        let mut table = Self::new(slot_lo, slot_hi, row_aliasing);
        table.max_batch = max_batch.max(1);
        table.live_hi = max_batch.max(1) as i64;
        Ok(table)
    }

    /// A table for a validated boot geometry. The only
    /// constructor production should use: it cannot be built with overlapping
    /// row roles or a ring too small for I8.
    pub fn from_geometry(
        geometry: &Geometry,
        row_aliasing: RowAliasing,
    ) -> Result<Self, RowRoleError> {
        // `Geometry`'s fields are public, so validate the roles the geometry
        // actually declares instead of trusting a rebuilt `(1, max_batch)` pair.
        // A hand-built live range overlapping the ring must not become a table:
        // `with_batch` would only see the derived live rows and accept it.
        geometry.rows.check()?;
        Self::with_batch(
            geometry.max_batch,
            geometry.rows.snapshot.0,
            geometry.rows.snapshot.1,
            row_aliasing,
        )
    }

    /// The row roles this table assumes.
    pub fn rows(&self) -> Rows {
        Rows {
            live: (1, self.live_hi),
            snapshot: (self.slot_lo, self.slot_hi),
        }
    }

    /// The generation the next request claims (`Serving::next_generation`):
    /// monotonic from 1, because the maintenance kernel publishes a
    /// completion record only when the command's epoch matches the row's.
    pub fn next_generation(&mut self) -> i64 {
        self.generation += 1;
        self.generation
    }

    /// The row the next closing snapshot writes. Reuse eagerly evicts the
    /// entry that owns the row (`Serving::alloc_slot`): that row is about to be
    /// overwritten by this request's own snapshot.
    pub fn alloc_slot(&mut self) -> i64 {
        let slot = self.next_slot;
        // Ring ownership, not a policy eviction: the row is about to be
        // overwritten, so even a pinned entry cannot survive it and the
        // removal is not counted in the eviction metrics.
        self.take_entry(slot);
        self.advance();
        slot
    }

    fn advance(&mut self) {
        self.next_slot = if self.next_slot >= self.slot_hi {
            self.slot_lo
        } else {
            self.next_slot + 1
        };
    }

    fn ring_len(&self) -> i64 {
        self.slot_hi - self.slot_lo + 1
    }

    /// I8: the row for a request's own closing snapshot, preferring a row other
    /// than the one its restore read.
    ///
    /// Not a correctness rule — the restore's destination is the live state row
    /// (`LiveStateRow`, `LiveStateRow`) and its source is `prefix_slot`
    /// (660), so a snapshot into `prefix_slot` writes a *destination* that no
    /// command read, and the restore has already run by then. It is worth doing
    /// because `alloc_slot` evicts the entry that owns the row it returns
    /// (`take_entry`): spending the restored row drops the entry the hit
    /// just used, so a two-row ring thrills on every other request instead of
    /// every request. See `a_two_row_ring_keeps_the_entry_it_restored`.
    fn alloc_slot_avoiding(&mut self, avoid: i64) -> i64 {
        debug_assert!(
            self.ring_len() > 1,
            "the serve ring is 2..=slot_hi, at least two rows"
        );
        if self.next_slot == avoid {
            self.advance();
        }
        self.alloc_slot()
    }

    /// Admit one request of the given path: the longest cached identity this
    /// prompt continues, verified against the pool's ground truth, or a
    /// refusal. `sim` carries the pages this boot mapped and the pool ledger.
    ///
    /// A granted hit pins nothing by itself: the caller pins the source before
    /// the restore ([`SoundTable::pin`]) and verifies it with
    /// [`SoundTable::restore`]. Counting happens here, so every refusal —
    /// including the cold-cache `Identity` — is one miss.
    pub fn admit(
        &mut self,
        prompt: &Prompt,
        budget: u32,
        path: Path,
        req: Request,
        caps: &Capabilities,
        pool: &dyn Pool,
    ) -> Result<Hit, Refusal> {
        let outcome = self.admit_inner(prompt, budget, path, req, caps, pool);
        match outcome {
            Ok(_) => self.hits += 1,
            Err(_) => self.misses += 1,
        }
        outcome
    }

    fn admit_inner(
        &mut self,
        prompt: &Prompt,
        budget: u32,
        path: Path,
        req: Request,
        caps: &Capabilities,
        pool: &dyn Pool,
    ) -> Result<Hit, Refusal> {
        // D1/D8: ids cannot tell two pictures apart, so an unidentifiable
        // image request has no safe hit.
        if prompt.images_unknown {
            return Err(Refusal::ImageIdentity);
        }
        // I7: a batched restore needs the caller's measured page-rebind
        // capability. Without that opt-in every batch lane declines; lane 0 is
        // not mistaken for the single path.
        let state_slot = match path {
            Path::Single => 1,
            Path::Batch { lane } => {
                if lane >= self.max_batch {
                    return Err(Refusal::NoSuchLane {
                        lane,
                        max_batch: self.max_batch,
                    });
                }
                if !caps.batch_restore_rebinds_pages {
                    return Err(Refusal::BatchRestoreUnsupported);
                }
                1 + lane as i64
            }
        };
        // I9: a live row may not be a snapshot row (D11). `with_batch` refuses
        // such a boot outright; this is the seam that would see it first.
        //
        // It cannot fire on a client request: `lane < self.max_batch` was
        // refused just above, so `state_slot = 1 + lane <= self.max_batch`;
        // `max_batch` was stored as `max(self.live_hi, 1)` by `with_batch`, and
        // that constructor's `rows.check()` refuses a snapshot ring whose
        // `slot_lo` is at or below the live rows, i.e. it proves
        // `self.live_hi < self.slot_lo`. Inversion and a one-row ring are
        // refused there too, so both sides of this assertion are boot
        // invariants independent of request data.
        assert!(
            state_slot <= self.live_hi && state_slot < self.slot_lo,
            "live row {state_slot} overlaps the snapshot ring {}..={}",
            self.slot_lo,
            self.slot_hi
        );
        let mut best: Option<(usize, &Entry)> = None;
        let mut other_mode = false;
        let mut other_arm = false;
        for entry in &self.entries {
            let len = entry.identity.tokens.len();
            if len == 0 || prompt.tokens.len() <= len || !entry.identity.continues(prompt) {
                continue;
            }
            // I2: the endpoint must be whole pages (or the package carries a
            // partial tail page) and leave a suffix — the same predicate
            // `cache_hit` uses, not a re-implementation of it.
            let per = entry.identity.page_tokens.max(1);
            if !ember_core::stage::hit_is_whole(
                len as u64,
                prompt.tokens.len(),
                per as u64,
                caps.partial_pages,
            ) {
                continue;
            }
            // The mode is part of the entry's identity: a checkpoint written by
            // the other mode holds a different continuation state, so it is not
            // a candidate at all (not even a shorter one). It is still worth
            // telling apart from a plain miss: the span *is* cached, under the
            // other mode's namespace.
            if entry.mode != req.mode {
                other_mode = true;
                continue;
            }
            // The arm is part of what the row means. A request that may stage
            // the speculative arm reads the row as the continuation prefill
            // wrote it; a checkpoint the dense arm stored holds
            // ordinary-execution bytes (one row, no draft state), so it is not
            // a candidate for that request.
            if req.mode == ContinuationMode::Mtp && entry.arm != StateArm::Speculative {
                other_arm = true;
                continue;
            }
            if best.is_none_or(|(longest, _)| len > longest) {
                best = Some((len, entry));
            }
        }
        let Some((_len, entry)) = best else {
            return Err(if other_mode {
                Refusal::Mode
            } else if other_arm {
                Refusal::Arm
            } else {
                Refusal::Identity
            });
        };
        // Copy the entry's facts out before the ring and generation are
        // advanced (both take &mut self while `entry` borrows the deque).
        let prefix_len = entry.identity.tokens.len();
        let prefix_slot = entry.slot;
        let prefix_seq = entry.seq;
        let page_tokens = entry.identity.page_tokens;
        // I3: the row must still hold exactly the advertised span at the
        // recorded generation.
        audit_row(pool, prefix_slot, prefix_len, entry.generation)?;
        // I5: no page under the prefix may have been rewritten since the
        // entry's snapshot.
        audit_pages(pool, prefix_len, page_tokens, entry.tick)?;
        // I6: a hit is not exempt from the boot's page bound.
        crate::contract_stage::check_page_window(
            page_tokens,
            prompt.tokens.len(),
            budget,
            0,
            pool.backed_pages(),
        )
        .map_err(|_| Refusal::ContextLimit)?;
        self.touch(prefix_slot);
        let snapshot_slot = self.alloc_slot_avoiding(prefix_slot);
        debug_assert!(
            snapshot_slot >= self.slot_lo,
            "the ring must start above the live rows"
        );
        debug_assert_ne!(snapshot_slot, state_slot);
        Ok(Hit {
            prefix_len,
            prefix_slot,
            prefix_seq,
            snapshot_slot,
            state_slot,
            generation: self.next_generation(),
            page_tokens,
        })
    }

    /// Store what a finished request really left behind (I2, I3, I4, I5).
    ///
    /// `endpoint` is what the ladder's last *executed* snapshot captured,
    /// `req` the request facts that decide whether the snapshot is usable and
    /// `caps` the package's capabilities. `arm` is the arm whose prefill staged
    /// the row this snapshot wrote: the entry records it, because a
    /// continuation-mode request may only restore a row the speculative arm
    /// staged. The entry's tick is the sim's current
    /// tick — the caller stores immediately after the snapshot, and deriving it
    /// removes one way to be told a lie. The advertised length is the
    /// page-rounded prefix `remember_prefix`
    /// claims (`remember_prefix`'s page-rounded span) — or, with a partial tail page, exactly the
    /// split's `consumed` — and the row is audited here as well as at the next
    /// admission, so the store cannot be told a lie about what it holds.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        prompt: &Prompt,
        slot: i64,
        generation: i64,
        endpoint: Endpoint,
        req: Request,
        arm: StateArm,
        caps: &Capabilities,
        pool: &dyn Pool,
    ) -> StoreOutcome {
        let tick = pool.clock();
        // Only a speculation-capable boot stages the speculative arm, and its
        // entries are keyed under the continuation namespace: an ordinary-mode
        // entry cannot name a speculative-staged row.
        debug_assert!(
            req.mode == ContinuationMode::Mtp || arm == StateArm::Dense,
            "an ordinary-mode checkpoint was staged by the speculative arm"
        );
        // I5 is about *writes*: a request that executed a snapshot invalidates
        // per the pool rule, and one that never snapshotted invalidates nothing.
        if !matches!(endpoint, Endpoint::Unwritten) {
            self.note_snapshot_write(slot);
        }
        // I4: a snapshot written by a request whose live row came from a
        // restore is one restore removed from a prefill.
        if req.resumed {
            return StoreOutcome::Resumed;
        }
        // D1/D8: an unidentifiable image request stores nothing, because the
        // entry it left could never be proven to match another picture.
        if prompt.images_unknown {
            return StoreOutcome::UnidentifiedImage;
        }
        let per = prompt.page_tokens.max(1) as usize;
        let rounded = prompt.tokens.len().saturating_sub(1) / per * per;
        let Endpoint::Split { consumed } = endpoint else {
            return StoreOutcome::NotSplit;
        };
        // I2: the advertised span. With a partial tail page the split's own
        // endpoint is the span; without it the span must be the page-rounded
        // prefix the runtime can restore.
        let advertised = if caps.partial_pages {
            if consumed == 0 || consumed >= prompt.tokens.len() {
                return StoreOutcome::EmptySpan;
            }
            consumed
        } else if consumed == rounded && rounded > 0 {
            rounded
        } else {
            return StoreOutcome::NotAWholeSpan;
        };
        // I3 at store time: the row must hold exactly this span at this
        // generation. A Closing endpoint, an Unwritten row, or a row another
        // write already moved is not a checkpoint.
        if audit_row(pool, slot, advertised, generation).is_err() {
            return StoreOutcome::RowMismatch;
        }
        // Capacity admission runs only for an entry that would otherwise be
        // stored, after the snapshot's invalidation (the row is already written).
        let pages = prefix_pages(advertised, prompt.page_tokens);
        if let Err(error) = self.reserve(pages) {
            return StoreOutcome::Rejected(error);
        }
        self.usage += 1;
        self.next_seq += 1;
        self.pages_used += pages;
        debug_assert_eq!(
            self.pages_used,
            self.entries.iter().map(Entry::pages).sum::<u64>() + pages,
            "capacity accounting drifted"
        );
        self.entries.push_front(Entry {
            identity: PrefixIdentity {
                tokens: prompt.tokens[..advertised].to_vec(),
                render: prompt.render,
                images: prompt.images.clone(),
                page_tokens: prompt.page_tokens,
            },
            mode: req.mode,
            arm,
            slot,
            generation,
            endpoint,
            tick,
            last_used: self.usage,
            seq: self.next_seq,
        });
        StoreOutcome::Stored
    }

    /// Forget whatever lives in `slot`: the runtime reports the row is no
    /// longer a checkpoint (an explicit cache eviction, or a row handed back to
    /// the pool). Unlike [`SoundTable::note_snapshot_write`] this is targeted, so
    /// it does not depend on the pool's aliasing rule.
    ///
    /// The hook's `evict` is its only caller, and the hook is test-gated until the
    /// runtime wires its events; the allow is about that, not
    /// about an unused method.
    #[allow(dead_code)]
    pub fn forget(&mut self, slot: i64) {
        self.take_entry(slot);
    }

    /// Invalidation on a snapshot write into `slot` (I5). The batch path
    /// must call this for every lane snapshot — the write invalidates
    /// entries even when the writing request stores nothing. This is an
    /// ownership invalidation, not an eviction: it cannot be refused by a pin
    /// (the pool has already overwritten the row) and it is not counted in the
    /// eviction metrics.
    pub fn note_snapshot_write(&mut self, slot: i64) {
        match self.row_aliasing {
            RowAliasing::PerSlot => {
                self.take_entry(slot);
            }
            RowAliasing::NewestSnapshotOnly => {
                self.entries.clear();
                self.pinned.clear();
                self.pending_victim = None;
                self.pages_used = 0;
                debug_assert_eq!(
                    self.pages_used,
                    self.entries.iter().map(Entry::pages).sum::<u64>()
                );
            }
        }
    }

    /// Entries visible, newest first (for tests and the startup line).
    pub fn entries(&self) -> &VecDeque<Entry> {
        &self.entries
    }
}

// ---------------------------------------------------------------------------
// Ground truth: what the pool really holds.
// ---------------------------------------------------------------------------

/// One snapshot row's actual contents, as the runtime wrote them.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RowState {
    consumed: i64,
    generation: i64,
}

/// What the cache asks the pool, and nothing else.
///
/// This is the seam `serve`/`session` implement: the runtime already knows every
/// write it stages — a prefill chunk writes the pages of its window, a snapshot
/// writes its row at its consumption under the request's generation, a live
/// state command writes its lane's row (`LiveStateRow`, `LiveStateRow`) —
/// and the cache must not guess any of it. [`Sim`] is the test implementation;
/// the integration patch's `Ledger` is the serving one.
///
/// The model only ever reads, so a boot can hand it an immutable view of the
/// ledger it maintains. Ticks are the pool's own clock: monotonic, opaque, and
/// the only ordering the page audit needs.
pub trait Pool {
    /// Tokens one KV page holds in this pool. An entry recorded under another
    /// geometry names pages that do not exist.
    fn page_tokens(&self) -> u32;
    /// Pages this boot actually backs, when it mapped KV planes of its own
    /// . `None` = nothing to bound.
    fn backed_pages(&self) -> Option<u64>;
    /// What snapshot `row` holds: `(consumed, generation)`, if anything.
    fn snapshot_row(&self, row: i64) -> Option<(i64, i64)>;
    /// Tick of the last write to `page`, if it was ever written.
    fn page_last_write(&self, page: u64) -> Option<u64>;
    /// The pool's clock, i.e. the tick a snapshot taken now would carry.
    fn clock(&self) -> u64;
}

/// I3 against the pool: `row` holds the advertised span at the recorded
/// generation. A row written at another consumption: slot 5 at 124, a
/// restore declaring 64) or another generation is stale.
pub fn audit_row(
    pool: &dyn Pool,
    slot: i64,
    consumed: usize,
    generation: i64,
) -> Result<(), Refusal> {
    match pool.snapshot_row(slot) {
        Some((at, epoch)) if at == consumed as i64 && epoch == generation => Ok(()),
        _ => Err(Refusal::StaleRow { slot }),
    }
}

/// I5 against the pool: every page under the prefix holds KV no later than the
/// entry's snapshot: "a resume copies the state row and not the KV
/// pages", so page ownership *is* correctness). A page written after `tick` —
/// by a batch lane, or a later request at page base 0 — makes the restore
/// aliased.
///
/// The entry's page geometry is also checked against the pool's: a package
/// whose page size changed (a different pack, or a re-cut) makes every stored
/// page id name a different span, and page ids are physical.
pub fn audit_pages(
    pool: &dyn Pool,
    consumed: usize,
    page_tokens: u32,
    tick: u64,
) -> Result<(), Refusal> {
    if page_tokens != pool.page_tokens() {
        return Err(Refusal::AliasedPages);
    }
    for p in 0..prefix_pages(consumed, page_tokens) {
        match pool.page_last_write(p) {
            Some(at) if at <= tick => {}
            _ => return Err(Refusal::AliasedPages),
        }
    }
    Ok(())
}

/// The pool ledger **production** keeps, beside the pool it describes.
///
/// `serve` stages every write the cache must know about, so it can record it
/// here at staging time: a launch writes the pages its token span
/// covers, a snapshot writes its row at its consumption under the request's
/// generation, and a request boundary bumps the clock. Bounded by the pages the
/// boot backs — one `u64` per page id — plus one entry per snapshot row.
///
/// This is deliberately a *record*, not a source of truth: it cannot tell the
/// cache anything the runtime did not stage, which is why the audit at admission
/// is what makes reuse safe rather than the bookkeeping alone.
///
/// `backed_pages = None` means the boot mapped no plane of its own:
/// there is **no page bound**, so every page a launch stages is recorded. Only
/// pages actually written take space, and a bounded boot drops a write past the
/// pages it backs — `check_page_window` has already refused such a request, and
/// recording it would claim memory nobody mapped.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct Ledger {
    page_tokens: u32,
    backed: Option<u64>,
    /// Last-write tick per page id. Absent = never written.
    pages: BTreeMap<u64, u64>,
    rows: BTreeMap<i64, (i64, i64)>,
    tick: u64,
}

#[allow(dead_code)]
impl Ledger {
    /// A ledger over the pages this boot mapped. `None` = it mapped none, so
    /// there is no page bound to enforce.
    pub fn new(page_tokens: u32, backed_pages: Option<u64>) -> Self {
        Self {
            page_tokens: page_tokens.max(1),
            backed: backed_pages,
            pages: BTreeMap::new(),
            rows: BTreeMap::new(),
            tick: 0,
        }
    }

    /// Start a request: every write from here on carries a fresh tick, so two
    /// requests' writes are ordered (`admit` compares an entry's tick).
    pub fn begin_request(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    /// The pages a token span writes, as page ids: a request or lane whose page
    /// window starts at `page_base` and stages tokens `[start, end` writes pages
    /// `page_base + start / page_tokens..= page_base + (end - 1) / page_tokens`
    ///  H7 — the base is part of the formula because a batch lane owns a
    /// window that does not start at page 0).
    ///
    /// Pages past the backed count are not recorded: `check_page_window` already
    /// refused such a request, and recording them would claim memory nobody mapped.
    /// With no bound (`None`) every staged page is recorded.
    pub fn wrote_pages(&mut self, first_page: u64, last_page: u64) {
        let last_page = match self.backed {
            Some(backed) => last_page.min(backed.saturating_sub(1)),
            None => last_page,
        };
        if first_page > last_page {
            return;
        }
        let tick = self.tick;
        for page in first_page..=last_page {
            self.pages.insert(page, tick);
        }
    }

    /// A snapshot wrote `row` at `consumed` tokens under `generation`, now.
    pub fn snapshot(&mut self, row: i64, consumed: i64, generation: i64) {
        self.rows.insert(row, (consumed, generation));
    }
}

impl Pool for Ledger {
    fn page_tokens(&self) -> u32 {
        self.page_tokens
    }
    fn backed_pages(&self) -> Option<u64> {
        self.backed
    }
    fn snapshot_row(&self, row: i64) -> Option<(i64, i64)> {
        self.rows.get(&row).copied()
    }
    fn page_last_write(&self, page: u64) -> Option<u64> {
        self.pages.get(&page).copied()
    }
    fn clock(&self) -> u64 {
        self.tick
    }
}

/// The pool ledger as a test double: when each KV page was last written, what
/// each snapshot row holds, and who last wrote each live state row. `serve.rs`
/// keeps no such ledger — that is precisely the gap closes; `Sim`
/// exists so both policies can be judged against the same physical truth.
#[cfg(test)]
pub struct Sim {
    page_tokens: u32,
    backed: Option<u64>,
    /// Last write tick per page id.
    pages: BTreeMap<u64, u64>,
    rows: BTreeMap<i64, RowState>,
    /// Live state rows: which lane last wrote them, at what tick. The live rows
    /// and the snapshot ring are one pool (`Live::state_slot = 1 + i` vs 1714-1723), so this
    /// ledger is what makes a role collision visible (D11).
    live: BTreeMap<i64, (usize, u64)>,
    tick: u64,
}

#[cfg(test)]
impl Sim {
    /// A pool with `backed` pages per plane (`None` = no runtime-mapped
    /// planes, so no page bound applies).
    pub fn new(page_tokens: u32, backed: Option<u64>) -> Self {
        Self {
            page_tokens,
            backed,
            pages: BTreeMap::new(),
            rows: BTreeMap::new(),
            live: BTreeMap::new(),
            tick: 0,
        }
    }

    /// A prefill wrote the window `base..base+count` at a new tick.
    pub fn prefill(&mut self, base: i64, count: u64) {
        self.tick += 1;
        let at = self.tick;
        for p in base.max(0) as u64..(base.max(0) as u64 + count) {
            self.pages.insert(p, at);
        }
    }

    /// A snapshot wrote `row` at `consumed` tokens under `generation`, now.
    pub fn snapshot(&mut self, row: i64, consumed: i64, generation: i64) {
        self.tick += 1;
        self.rows.insert(
            row,
            RowState {
                consumed,
                generation,
            },
        );
    }

    /// A request's live state write into `row` (the restore's destination and
    /// every snapshot's source). The live rows and the snapshot ring are the
    /// same pool, so a write into a row that holds a snapshot **destroys** it —
    /// D11, and the reason the two roles must be disjoint.
    pub fn live_state(&mut self, row: i64, lane: usize) {
        self.tick += 1;
        self.rows.remove(&row);
        self.live.insert(row, (lane, self.tick));
    }

    /// Which lane last wrote `row` as live state, if any.
    pub fn live_owner(&self, row: i64) -> Option<usize> {
        self.live.get(&row).map(|(lane, _)| *lane)
    }

    /// The current tick (an entry records the tick of its snapshot).
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// What row `slot` really holds, if anything (tests assert on this).
    pub fn row(&self, slot: i64) -> Option<(i64, i64)> {
        self.rows.get(&slot).map(|r| (r.consumed, r.generation))
    }

    /// I3 against this ledger (see [`audit_row`]).
    fn audit_row(&self, slot: i64, consumed: usize, generation: i64) -> Result<(), Refusal> {
        audit_row(self, slot, consumed, generation)
    }

    /// I5 against this ledger (see [`audit_pages`]).
    fn audit_pages(&self, consumed: usize, page_tokens: u32, tick: u64) -> Result<(), Refusal> {
        audit_pages(self, consumed, page_tokens, tick)
    }
}

#[cfg(test)]
impl Pool for Sim {
    fn page_tokens(&self) -> u32 {
        self.page_tokens
    }
    fn backed_pages(&self) -> Option<u64> {
        self.backed
    }
    fn snapshot_row(&self, row: i64) -> Option<(i64, i64)> {
        self.rows.get(&row).map(|r| (r.consumed, r.generation))
    }
    fn page_last_write(&self, page: u64) -> Option<u64> {
        self.pages.get(&page).copied()
    }
    fn clock(&self) -> u64 {
        self.tick
    }
}

// ---------------------------------------------------------------------------
// Today's behaviour, reproduced so its defects stay executable.
// ---------------------------------------------------------------------------

/// `serve.rs`'s cache as it stands: byte-token identity, stored after every
/// successfully answered request whose `resumed` flag is false, cleared on
/// every request, never invalidated by a batch, and admitting hits in any lane.
///
/// The field is a `VecDeque<CachedPrefix>` with LRU promotion and a per-row
/// `alloc_slot` (`Serving::cached`, 3040-3122) because the code was written to hold
/// several entries; `remember_prefix`'s clear (`remember_prefix`'s clear) means it holds
/// at most the newest one, which is what this model tracks. If Phase 2 lifts
/// the clear, `LegacyTable` is no longer a faithful model and the sound table's
/// ownership audits are the thing to compare against.
///
/// Each method cites its source; the fixtures assert the unsound outcomes,
/// so a change in `serve.rs` that fixes one shows up here as a test to
/// update.
#[derive(Debug, Clone)]
#[cfg(test)]
pub struct LegacyTable {
    /// `Serving.cached` (`Serving::cached`): at most one entry after the clear in
    /// `remember_prefix` (`remember_prefix`'s clear), stamped with the mode
    /// that wrote it.
    pub entry: Option<(Vec<u32>, i64, ContinuationMode)>,
    /// `next_slot` ring (`Serving::next_slot`, 3097-3122).
    next_slot: i64,
    slot_lo: i64,
    slot_hi: i64,
    /// Monotonic generation (`Serving::generation`, 3087-3093).
    generation: i64,
    /// The server's `prefix_cache` flag (`Serving::prefix_cache`).
    pub enabled: bool,
    /// The continuation mode this serving request runs (the boot's state mode,
    /// `serve::cache::cache_namespace`). A stored entry of the other mode is not
    /// a candidate: the checkpoint holds a different state.
    pub mode: ContinuationMode,
    page_tokens: u32,
}

#[cfg(test)]
impl LegacyTable {
    /// `serve()`'s constructor values (the `EMBER_CACHE_SLOTS` ring, 1778-1782).
    pub fn new(
        slot_lo: i64,
        slot_hi: i64,
        enabled: bool,
        mode: ContinuationMode,
        page_tokens: u32,
    ) -> Self {
        Self {
            entry: None,
            next_slot: slot_lo,
            slot_lo,
            slot_hi,
            generation: 0,
            enabled,
            mode,
            page_tokens,
        }
    }

    /// `cache_hit` (`cache_hit`): byte tokens only, `hit_is_whole`
    /// (ember-core/src/stage.rs:559-562), no image or render identity, no row
    /// or page audit, any lane, and only an entry of this request's
    /// continuation mode.
    pub fn admit(&mut self, ids: &[u32]) -> Option<(usize, i64, i64, i64)> {
        if !self.enabled {
            return None;
        }
        let (tokens, slot, mode) = self.entry.as_ref()?;
        if *mode != self.mode {
            return None;
        }
        let len = tokens.len();
        if len == 0
            || ids[..len.min(ids.len())] != tokens[..]
            || !ember_core::stage::hit_is_whole(
                len as u64,
                ids.len(),
                self.page_tokens as u64,
                false,
            )
        {
            return None;
        }
        Some((len, *slot, self.alloc_slot(), self.next_generation()))
    }

    /// `alloc_slot` (`Serving::alloc_slot`): evicts the entry only when the
    /// ring lands exactly on its row.
    pub fn alloc_slot(&mut self) -> i64 {
        let slot = self.next_slot;
        if self.entry.as_ref().is_some_and(|(_, s, _)| *s == slot) {
            self.entry = None;
        }
        self.next_slot = if self.next_slot >= self.slot_hi {
            self.slot_lo
        } else {
            self.next_slot + 1
        };
        slot
    }

    /// `next_generation` (`Serving::next_generation`).
    pub fn next_generation(&mut self) -> i64 {
        self.generation += 1;
        self.generation
    }

    /// `remember_prefix` (`remember_prefix`): clears (3145), then stores
    /// after any request that was not itself resumed — no endpoint check and
    /// no image identity. Batch requests never call it (there is no
    /// `remember_prefix` in `handle_batch`, `handle_batch`); the fixtures
    /// drive that gap explicitly.
    pub fn remember(&mut self, ids: &[u32], snapshot_slot: i64, resumed: bool) {
        let page = self.page_tokens.max(1) as usize;
        let usable = ids.len().saturating_sub(1) / page * page;
        self.entry = None;
        if resumed || usable == 0 {
            return;
        }
        self.entry = Some((ids[..usable].to_vec(), snapshot_slot, self.mode));
    }
}

/// What a split request's last *executed* snapshot captures.
///
/// `usable` is the page-rounded split the ladder is planned at (the split
/// arithmetic in `plan_ladder` computes it the same way `remember_prefix`
/// does). `ran_trailing` models a caller/ladder that reached a closing
/// snapshot after the split — the old planned shape, or a regression. The
/// current `default_ladder_split` no longer plans one, but the model must still
/// refuse a closing endpoint if one is reported, so the helper keeps the
/// unhealthy execution representable and the fixtures cannot quietly assume
/// the good case.
///
/// The trailing snapshot declares the **prompt's end**, not prompt + decoded
/// tokens: `staged` advances only in the prefill arm (the prefill arm's `staged`),
/// and a snapshot stages `staged.max(0)` (247) — the decode arm's own
/// consumption (248-251) is never read back by a snapshot. So the row a
/// full-ladder split request leaves holds `prompt_len`, which is not the split
/// and must not be advertised.
#[cfg(test)]
fn split_ladder_end(usable: usize, prompt_len: usize, ran_trailing: bool) -> Endpoint {
    if ran_trailing {
        Endpoint::Closing {
            consumed: prompt_len,
        }
    } else {
        Endpoint::Split { consumed: usable }
    }
}

#[rustfmt::skip]
#[cfg(test)]
mod tests;

/// the eviction policy, its typed refusals and its accounting.
#[rustfmt::skip]
#[cfg(test)]
mod eviction_tests;
