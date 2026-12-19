//! PX3 — the pure prefix-reuse eligibility and safe-rollout policy.
//!
//! Deterministic, std-only, no I/O: given a generation route and a request's
//! facts, may it reuse or create a prefix-cache entry, and if not, which stable
//! metric reason says so? It owns the route/protocol matrix ([`Route`]), the
//! request-feature matrix ([`RequestFacts`]) and the safe-rollout rule, with
//! stable, low-cardinality metric reason codes.
//!
//! Precedence in [`decide`] is fixed and auditable: unknown route, unsupported
//! route, audio, unknown image identity, no text, page/context geometry,
//! opt-out, MTP, fixed KV pool, batch lane validity, batch restore capability,
//! then [`Decision::Eligible`]. Route and hard facts precede administrative
//! bypasses; [`Stream`] never changes the outcome on a supported route.
//! `Eligible` requires complete identity (text plus every image identified)
//! and valid ownership (single path, or measured batch rebinding in a valid
//! lane).
//!
//! Audio is explicitly unsupported: never cached, never made eligible. The
//! Ollama `/api/chat` and `/api/generate` rows are generation routes served by
//! exactly the same builders as their OpenAI equivalents: `/api/chat` uses the
//! chat template of `/v1/chat/completions`, and `/api/generate` uses the
//! literal prompt path of `/v1/completions`. They therefore pass the same
//! [`RequestFacts`] identity/ownership judgement, with no route-specific
//! bypass, exception or refusal reason (docs/99).
//! Route parsers own protocol validation (for example, `/v1/completions` and
//! `/v1/messages` refuse image input before staging); a request that reaches
//! [`decide`] is assumed to have already passed that validation, so this module
//! judges identity and ownership rather than repeating the HTTP surface.
//!
//! [`RolloutMode::Off`] is the current CLI default (unchanged here;
//! `--prefix-cache` stays off). `Off` turns `Eligible` into `caching_disabled`;
//! [`RolloutMode::DefaultOn`] may only preserve an already-`Eligible` decision
//! and can never turn `Bypass` or `Refused` into `Eligible`. A request-level
//! opt-out is already `Bypass(UserOptOut)` from [`decide`].
//!
//! The module is pure and has no I/O; the serving path calls [`decide`] through
//! [`apply_rollout`] and records the resulting reason code in its metrics.

/// A generation endpoint shape the policy recognises.
///
/// All six named generation routes are cache-supported; the Ollama rows share
/// their OpenAI equivalents' builders, so they take the same identity and
/// ownership rules. Every other path is [`Route::Unknown`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Route {
    /// `POST /v1/chat/completions`.
    ChatCompletions,
    /// `POST /v1/completions`.
    Completions,
    /// `POST /v1/responses`.
    Responses,
    /// `POST /v1/messages`.
    Messages,
    /// `POST /api/chat` (Ollama protocol).
    OllamaChat,
    /// `POST /api/generate` (Ollama protocol).
    OllamaGenerate,
    /// Any path that is not a named generation endpoint.
    Unknown,
}

impl Route {
    /// The six named generation routes, in wire-path order.
    pub const KNOWN: [Route; 6] = [
        Route::ChatCompletions,
        Route::Completions,
        Route::Responses,
        Route::Messages,
        Route::OllamaChat,
        Route::OllamaGenerate,
    ];

    /// The exact wire path this route serves, or `None` for [`Route::Unknown`].
    pub const fn wire(self) -> Option<&'static str> {
        match self {
            Route::ChatCompletions => Some("/v1/chat/completions"),
            Route::Completions => Some("/v1/completions"),
            Route::Responses => Some("/v1/responses"),
            Route::Messages => Some("/v1/messages"),
            Route::OllamaChat => Some("/api/chat"),
            Route::OllamaGenerate => Some("/api/generate"),
            Route::Unknown => None,
        }
    }

    /// Maps an exact wire path; non-generation paths are [`Route::Unknown`].
    ///
    /// `/v1/messages/count_tokens`, `/api/tags`, `/api/show` and `/v1/models`
    /// are not generation endpoints.
    pub fn from_wire(path: &str) -> Self {
        Self::KNOWN
            .into_iter()
            .find(|route| route.wire().is_some_and(|wire| wire == path))
            .unwrap_or(Route::Unknown)
    }

    /// Whether this route may ever own a prefix-cache entry: true for all six
    /// named generation routes, including the Ollama rows, which serve through
    /// the same builders as their OpenAI equivalents. Only [`Route::Unknown`]
    /// is unsupported.
    pub const fn cache_supported(self) -> bool {
        matches!(
            self,
            Route::ChatCompletions
                | Route::Completions
                | Route::Responses
                | Route::Messages
                | Route::OllamaChat
                | Route::OllamaGenerate
        )
    }
}

/// The response shape of a request; it never changes eligibility on a
/// supported route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stream {
    /// The response is materialised before it is sent.
    Buffered,
    /// The response is sent incrementally.
    Streaming,
}

/// Completeness of image identity in the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Images {
    /// The request carries no images.
    None,
    /// Every image in the prompt has a content identity.
    #[allow(dead_code)]
    Identified,
    /// At least one image lacks an identity; its KV cannot be safely reused.
    UnknownIdentity,
}

/// The KV pool allocator the serving path will use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvPool {
    /// Paged KV pool; prefix pages can be rebound.
    Paged,
    /// Fixed KV pool; a prefix entry cannot be safely rebound.
    Fixed,
}

/// Token geometry that must be coherent before any caching decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    /// Page size (tokens) the serving path uses.
    pub serving_page_tokens: u32,
    /// Page size (tokens) the cache entry was built with.
    pub cache_page_tokens: u32,
    /// Total context window of the model.
    pub context_limit: usize,
    /// Prompt tokens the request will prefill.
    pub prompt_tokens: usize,
    /// Tokens the request may generate.
    pub output_tokens: usize,
}

impl Geometry {
    /// Aligned geometry with `page_tokens` pages, no context check
    /// (`usize::MAX`) and zero prompt/output tokens.
    pub const fn aligned(page_tokens: u32) -> Self {
        Geometry {
            serving_page_tokens: page_tokens,
            cache_page_tokens: page_tokens,
            context_limit: usize::MAX,
            prompt_tokens: 0,
            output_tokens: 0,
        }
    }
}

/// Who owns the KV pages the request would restore into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ownership {
    /// The ordinary single-request path.
    Single,
    /// A concurrent batch lane. A lane is a physical lane, not "single", even
    /// at lane 0.
    Batch {
        /// Zero-based physical lane index.
        lane: usize,
        /// Number of lanes the batch was configured with.
        max_batch: usize,
        /// The batch restore page-rebinding capability was measured/declared.
        page_rebinding_measured: bool,
    },
}

/// Everything the policy is allowed to see about one request: plain data, no
/// handles, clocks or session state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestFacts {
    /// Buffered or streaming response.
    pub stream: Stream,
    /// Whether the prompt carries text to anchor the prefix.
    pub text: bool,
    /// Completeness of image identity.
    pub images: Images,
    /// Whether the request contains audio (always unsupported).
    pub audio: bool,
    /// Allocator the serving path will use.
    pub kv_pool: KvPool,
    /// Token geometry for the request.
    pub geometry: Geometry,
    /// An explicit request-level request to skip caching.
    pub opt_out: bool,
    /// Page ownership of the restore target.
    pub ownership: Ownership,
}

impl Default for RequestFacts {
    /// The minimal healthy single request: buffered, text-only, no opt-out,
    /// paged KV, 128-token aligned geometry, single-path ownership.
    fn default() -> Self {
        RequestFacts {
            stream: Stream::Buffered,
            text: true,
            images: Images::None,
            audio: false,
            kv_pool: KvPool::Paged,
            geometry: Geometry::aligned(128),
            opt_out: false,
            ownership: Ownership::Single,
        }
    }
}

/// Why a request is administratively bypassed although caching could otherwise
/// be considered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BypassReason {
    /// Rollout is off, so caching has not been enabled.
    CachingDisabled,
    /// The request explicitly opted out.
    UserOptOut,
    /// MTP serving cannot restore this package: it declares no restore graph.
    NoRestoreGraph,
    /// The allocator is a fixed KV pool.
    FixedKvPool,
    /// A batch lane cannot rebind restored pages (capability unmeasured).
    BatchRestoreUnsupported,
}

impl BypassReason {
    /// Every bypass reason, in precedence order.
    #[allow(dead_code)]
    pub const ALL: [BypassReason; 5] = [
        BypassReason::CachingDisabled,
        BypassReason::UserOptOut,
        BypassReason::NoRestoreGraph,
        BypassReason::FixedKvPool,
        BypassReason::BatchRestoreUnsupported,
    ];

    /// The stable metric label for this reason.
    pub const fn code(self) -> &'static str {
        match self {
            BypassReason::CachingDisabled => "caching_disabled",
            BypassReason::UserOptOut => "user_opt_out",
            BypassReason::NoRestoreGraph => "no_restore_graph",
            BypassReason::FixedKvPool => "fixed_kv_pool",
            BypassReason::BatchRestoreUnsupported => "batch_restore",
        }
    }
}

/// Why the policy refuses caching; no later rule or rollout mode overrides it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefusalReason {
    /// The path is not a named generation endpoint.
    UnknownRoute,
    /// The route is named but not cache-supported. No named generation route
    /// is refused here today; the variant remains for a future route that is
    /// recognised but not cache-supported.
    RouteUnsupported,
    /// Audio input is explicitly unsupported.
    AudioUnsupported,
    /// At least one image lacks a content identity.
    ImageIdentity,
    /// There is no text to anchor a prefix.
    NoText,
    /// Serving and cache page sizes disagree, or the serving page is zero.
    PageGeometryMismatch,
    /// Prompt plus output tokens exceed the model's context window.
    ContextLimit,
    /// The batch lane index is outside the configured batch.
    NoSuchLane,
}

impl RefusalReason {
    /// Every refusal reason, in precedence order.
    #[allow(dead_code)]
    pub const ALL: [RefusalReason; 8] = [
        RefusalReason::UnknownRoute,
        RefusalReason::RouteUnsupported,
        RefusalReason::AudioUnsupported,
        RefusalReason::ImageIdentity,
        RefusalReason::NoText,
        RefusalReason::PageGeometryMismatch,
        RefusalReason::ContextLimit,
        RefusalReason::NoSuchLane,
    ];

    /// The stable metric label for this reason.
    pub const fn code(self) -> &'static str {
        match self {
            RefusalReason::UnknownRoute => "unknown_route",
            RefusalReason::RouteUnsupported => "route_unsupported",
            RefusalReason::AudioUnsupported => "audio_unsupported",
            RefusalReason::ImageIdentity => "image_identity",
            RefusalReason::NoText => "no_text",
            RefusalReason::PageGeometryMismatch => "page_geometry_mismatch",
            RefusalReason::ContextLimit => "context_limit",
            RefusalReason::NoSuchLane => "no_such_lane",
        }
    }
}

/// The policy's verdict for one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// Complete identity and valid ownership: reuse/create is allowed.
    Eligible,
    /// The policy would allow caching, but an administrative rule skips it.
    Bypass(BypassReason),
    /// Caching is unsafe or meaningless; no rollout mode may override this.
    Refused(RefusalReason),
}

impl Decision {
    /// Whether this decision is [`Decision::Eligible`].
    pub const fn is_eligible(self) -> bool {
        matches!(self, Decision::Eligible)
    }

    /// The stable metric label: `eligible` or a reason code.
    pub const fn code(self) -> &'static str {
        match self {
            Decision::Eligible => "eligible",
            Decision::Bypass(reason) => reason.code(),
            Decision::Refused(reason) => reason.code(),
        }
    }
}

/// The auditable eligibility decision for `route` under `facts`.
///
/// Precedence: unknown route, unsupported route, audio, unknown image identity,
/// no text, page/context geometry, opt-out, fixed KV pool, batch lane validity,
/// batch restore capability, then eligibility.
pub fn decide(route: Route, facts: &RequestFacts) -> Decision {
    // 1-2. The route table is checked before any request fact.
    if route == Route::Unknown {
        return Decision::Refused(RefusalReason::UnknownRoute);
    }
    if !route.cache_supported() {
        return Decision::Refused(RefusalReason::RouteUnsupported);
    }
    // 3-5. Hard identity facts: audio, image identity, then text.
    if facts.audio {
        return Decision::Refused(RefusalReason::AudioUnsupported);
    }
    if facts.images == Images::UnknownIdentity {
        return Decision::Refused(RefusalReason::ImageIdentity);
    }
    if !facts.text {
        return Decision::Refused(RefusalReason::NoText);
    }
    // 6. Geometry: page sizes first, then the context window.
    let geometry = facts.geometry;
    if geometry.serving_page_tokens == 0
        || geometry.cache_page_tokens != geometry.serving_page_tokens
    {
        return Decision::Refused(RefusalReason::PageGeometryMismatch);
    }
    if geometry
        .prompt_tokens
        .saturating_add(geometry.output_tokens)
        > geometry.context_limit
    {
        return Decision::Refused(RefusalReason::ContextLimit);
    }
    // 7-9. Administrative bypasses, in fixed order.
    if facts.opt_out {
        return Decision::Bypass(BypassReason::UserOptOut);
    }
    if facts.kv_pool == KvPool::Fixed {
        return Decision::Bypass(BypassReason::FixedKvPool);
    }
    // 10-11. Ownership: lane validity before restore capability.
    if let Ownership::Batch {
        lane,
        max_batch,
        page_rebinding_measured,
    } = facts.ownership
    {
        if lane >= max_batch {
            return Decision::Refused(RefusalReason::NoSuchLane);
        }
        if !page_rebinding_measured {
            return Decision::Bypass(BypassReason::BatchRestoreUnsupported);
        }
    }
    Decision::Eligible
}

/// Whether prefix caching is rolled out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RolloutMode {
    /// Caching is off; eligible requests bypass with `caching_disabled`.
    Off,
    /// Caching is on by default, but only for decisions already eligible.
    DefaultOn,
}

/// Applies `mode` to `decision` without ever widening eligibility.
///
/// `Off` turns [`Decision::Eligible`] into
/// `Decision::Bypass(BypassReason::CachingDisabled)`; everything else is
/// unchanged. `DefaultOn` returns every decision unchanged, so it can never
/// override a refusal or a bypass.
pub fn apply_rollout(mode: RolloutMode, decision: Decision) -> Decision {
    match (mode, decision) {
        (RolloutMode::Off, Decision::Eligible) => Decision::Bypass(BypassReason::CachingDisabled),
        _ => decision,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    use BypassReason::{
        BatchRestoreUnsupported, CachingDisabled, FixedKvPool, NoRestoreGraph, UserOptOut,
    };
    use RefusalReason::{
        AudioUnsupported, ContextLimit, ImageIdentity, NoSuchLane, NoText, PageGeometryMismatch,
        RouteUnsupported, UnknownRoute,
    };

    /// The six cache-supported routes, spelled out.
    const SUPPORTED: [Route; 6] = [
        Route::ChatCompletions,
        Route::Completions,
        Route::Responses,
        Route::Messages,
        Route::OllamaChat,
        Route::OllamaGenerate,
    ];

    /// Both response shapes; eligibility tables are checked against both.
    const STREAMS: [Stream; 2] = [Stream::Buffered, Stream::Streaming];

    /// Default facts with one field changed.
    fn facts_with(change: impl FnOnce(&mut RequestFacts)) -> RequestFacts {
        let mut facts = RequestFacts::default();
        change(&mut facts);
        facts
    }

    /// Default facts with the given batch-lane ownership.
    fn owned(lane: usize, max_batch: usize, measured: bool) -> RequestFacts {
        facts_with(|f| {
            f.ownership = Ownership::Batch {
                lane,
                max_batch,
                page_rebinding_measured: measured,
            };
        })
    }

    /// Aligned geometry with a context window.
    fn window(prompt: usize, output: usize, limit: usize) -> Geometry {
        Geometry {
            context_limit: limit,
            prompt_tokens: prompt,
            output_tokens: output,
            ..Geometry::aligned(128)
        }
    }

    fn eligible() -> Decision {
        Decision::Eligible
    }
    fn bypassed(reason: BypassReason) -> Decision {
        Decision::Bypass(reason)
    }
    fn refused(reason: RefusalReason) -> Decision {
        Decision::Refused(reason)
    }

    /// Asserts the decision and names the whole case on failure.
    fn check(route: Route, facts: &RequestFacts, expected: Decision) {
        assert_eq!(decide(route, facts), expected, "{route:?} {facts:?}");
    }

    /// Runs a facts table over every supported route and both streams.
    fn run(table: &[(&str, RequestFacts, Decision)]) {
        for route in SUPPORTED {
            for (_, facts, expected) in table {
                for stream in STREAMS {
                    check(route, &RequestFacts { stream, ..*facts }, *expected);
                }
            }
        }
    }

    /// Runs one fact shape over both streams.
    fn run_streams(route: Route, facts: RequestFacts, expected: Decision) {
        for stream in STREAMS {
            check(route, &RequestFacts { stream, ..facts }, expected);
        }
    }

    /// Ticket clause 5: the request-feature matrix. Each row pins the named
    /// fact to the named reason.
    fn feature_table() -> [(&'static str, RequestFacts, Decision); 11] {
        let aligned = Geometry::aligned(128);
        [
            // Text anchors a prefix; identified images are reusable.
            ("text only", RequestFacts::default(), eligible()),
            (
                "identified images",
                facts_with(|f| f.images = Images::Identified),
                eligible(),
            ),
            // Incomplete identity refuses; audio is never cached.
            (
                "image identity",
                facts_with(|f| f.images = Images::UnknownIdentity),
                refused(ImageIdentity),
            ),
            (
                "audio",
                facts_with(|f| f.audio = true),
                refused(AudioUnsupported),
            ),
            ("no text", facts_with(|f| f.text = false), refused(NoText)),
            // Administrative bypasses are distinct from hard refusals.
            (
                "fixed kv pool",
                facts_with(|f| f.kv_pool = KvPool::Fixed),
                bypassed(FixedKvPool),
            ),
            // Geometry faults precede opt-out; zero page and the inclusive
            // context boundary are pinned here.
            (
                "cache page mismatch",
                facts_with(|f| {
                    f.geometry = Geometry {
                        cache_page_tokens: 64,
                        ..aligned
                    }
                }),
                refused(PageGeometryMismatch),
            ),
            (
                "zero serving page",
                facts_with(|f| f.geometry = Geometry::aligned(0)),
                refused(PageGeometryMismatch),
            ),
            (
                "context limit",
                facts_with(|f| f.geometry = window(90, 11, 100)),
                refused(ContextLimit),
            ),
            (
                "context exactly at limit",
                facts_with(|f| f.geometry = window(90, 10, 100)),
                eligible(),
            ),
            (
                "user opt out",
                facts_with(|f| f.opt_out = true),
                bypassed(UserOptOut),
            ),
        ]
    }

    /// Ticket clause 6: ownership shapes, including lane-0 physicality and the
    /// lane-check-before-capability order.
    fn batch_table() -> [(&'static str, RequestFacts, Decision); 6] {
        [
            ("single path", RequestFacts::default(), eligible()),
            // Lane 0 is a physical lane, not "single": measured rebinding is
            // still required.
            ("lane 0 measured", owned(0, 4, true), eligible()),
            (
                "lane 0 unmeasured",
                owned(0, 4, false),
                bypassed(BatchRestoreUnsupported),
            ),
            ("lane 3 measured", owned(3, 4, true), eligible()),
            // The first lane outside the batch is a refusal, not a bypass.
            ("lane 4 of 4", owned(4, 4, true), refused(NoSuchLane)),
            // Lane validity is checked before restore capability.
            ("lane 9 unmeasured", owned(9, 4, false), refused(NoSuchLane)),
        ]
    }

    /// Ticket clause 1: six named rows with unique wire paths that round-trip;
    /// `Unknown` has no path and non-generation endpoints stay unknown.
    #[test]
    fn route_matrix_round_trips_and_rejects_non_generation_paths() {
        assert_eq!(Route::KNOWN.len(), 6);
        let mut wires = BTreeSet::new();
        for route in Route::KNOWN {
            let wire = route.wire().expect("named route has a wire path");
            assert_eq!(Route::from_wire(wire), route, "round trip {wire}");
            assert!(wires.insert(wire), "unique wire path {wire}");
        }
        assert_eq!(Route::Unknown.wire(), None);
        for path in [
            "/v1/messages/count_tokens",
            "/api/tags",
            "/api/show",
            "/v1/models",
            "/v1/chat/completions/",
            "/api/chat/",
            "",
        ] {
            assert_eq!(
                Route::from_wire(path),
                Route::Unknown,
                "not a generation endpoint: {path}"
            );
        }
        // `cache_supported` is every named generation row; only `Unknown` is
        // not cache-supported.
        for route in Route::KNOWN {
            assert!(route.cache_supported(), "cache_supported {route:?}");
        }
        assert!(!Route::Unknown.cache_supported());
    }

    /// Ticket clause 2: every supported route is eligible for text-only facts,
    /// on both streams.
    #[test]
    fn supported_routes_are_eligible_on_both_streams() {
        for route in SUPPORTED {
            run_streams(route, RequestFacts::default(), eligible());
        }
    }

    /// Ticket clause 3: each Ollama generation row is served by the same
    /// builder as its OpenAI equivalent, so it makes exactly the same decision
    /// for every feature and ownership fact shape, on both streams.
    #[test]
    fn ollama_rows_mirror_their_openai_equivalents() {
        for (ollama, openai) in [
            (Route::OllamaChat, Route::ChatCompletions),
            (Route::OllamaGenerate, Route::Completions),
        ] {
            for (name, facts, expected) in feature_table().into_iter().chain(batch_table()) {
                for stream in STREAMS {
                    let facts = RequestFacts { stream, ..facts };
                    check(ollama, &facts, expected);
                    check(openai, &facts, expected);
                    assert_eq!(
                        decide(ollama, &facts),
                        decide(openai, &facts),
                        "{name}: {ollama:?} must mirror {openai:?} on {stream:?}"
                    );
                }
            }
        }
    }

    /// Ticket clause 4: an unknown route refuses before any request fact is
    /// examined, even facts that would otherwise help.
    #[test]
    fn unknown_route_always_refuses_even_with_administrative_facts() {
        for facts in [
            RequestFacts::default(),
            facts_with(|f| f.opt_out = true),
            facts_with(|f| f.kv_pool = KvPool::Fixed),
            facts_with(|f| f.audio = true),
            facts_with(|f| f.images = Images::UnknownIdentity),
            owned(0, 4, true),
        ] {
            run_streams(Route::Unknown, facts, refused(UnknownRoute));
        }
    }

    /// Ticket clause 5: the full request-feature matrix over every supported
    /// route and both stream variants.
    #[test]
    fn feature_matrix_pins_each_named_reason() {
        run(&feature_table());
    }

    /// Ticket clause 6: ownership shapes across every supported route and both
    /// stream variants.
    #[test]
    fn batch_shape_matrix_pins_ownership_rules() {
        run(&batch_table());
    }

    /// Ticket clause 7: precedence edge pairs, each asserted directly so a
    /// reordered policy names the broken pair.
    #[test]
    fn precedence_combinations_are_fixed() {
        let chat = Route::ChatCompletions;
        // Route, audio, image identity and geometry all beat opt-out.
        check(
            Route::Unknown,
            &facts_with(|f| f.opt_out = true),
            refused(UnknownRoute),
        );
        check(
            chat,
            &facts_with(|f| {
                f.audio = true;
                f.opt_out = true;
            }),
            refused(AudioUnsupported),
        );
        check(
            chat,
            &facts_with(|f| {
                f.images = Images::UnknownIdentity;
                f.opt_out = true;
            }),
            refused(ImageIdentity),
        );
        check(
            chat,
            &facts_with(|f| {
                f.geometry = Geometry::aligned(0);
                f.opt_out = true;
            }),
            refused(PageGeometryMismatch),
        );
        check(
            chat,
            &facts_with(|f| {
                f.geometry = window(2, 0, 1);
                f.opt_out = true;
            }),
            refused(ContextLimit),
        );
        // Opt-out beats a fixed KV pool.
        check(
            chat,
            &facts_with(|f| {
                f.opt_out = true;
                f.kv_pool = KvPool::Fixed;
            }),
            bypassed(UserOptOut),
        );
        // An invalid lane beats unmeasured restore capability.
        check(chat, &owned(4, 4, false), refused(NoSuchLane));
    }

    /// Ticket clause 8: exact metric labels, their uniqueness, and the
    /// `Decision` wrappers that carry them.
    #[test]
    fn reason_codes_are_stable_metric_labels() {
        for (reason, code) in [
            (CachingDisabled, "caching_disabled"),
            (UserOptOut, "user_opt_out"),
            (NoRestoreGraph, "no_restore_graph"),
            (FixedKvPool, "fixed_kv_pool"),
            (BatchRestoreUnsupported, "batch_restore"),
        ] {
            assert_eq!(reason.code(), code, "bypass code {reason:?}");
            let decision = Decision::Bypass(reason);
            assert_eq!(decision.code(), code, "decision code {reason:?}");
            assert!(!decision.is_eligible());
        }
        for (reason, code) in [
            (UnknownRoute, "unknown_route"),
            (RouteUnsupported, "route_unsupported"),
            (AudioUnsupported, "audio_unsupported"),
            (ImageIdentity, "image_identity"),
            (NoText, "no_text"),
            (PageGeometryMismatch, "page_geometry_mismatch"),
            (ContextLimit, "context_limit"),
            (NoSuchLane, "no_such_lane"),
        ] {
            assert_eq!(reason.code(), code, "refusal code {reason:?}");
            let decision = Decision::Refused(reason);
            assert_eq!(decision.code(), code, "decision code {reason:?}");
            assert!(!decision.is_eligible());
        }
        let bypass_set: BTreeSet<&str> = BypassReason::ALL.iter().map(|r| r.code()).collect();
        assert_eq!(bypass_set.len(), BypassReason::ALL.len());
        assert!(bypass_set.iter().all(|code| !code.is_empty()));
        let refusal_set: BTreeSet<&str> = RefusalReason::ALL.iter().map(|r| r.code()).collect();
        assert_eq!(refusal_set.len(), RefusalReason::ALL.len());
        assert!(refusal_set.iter().all(|code| !code.is_empty()));
        assert_eq!(BypassReason::ALL.len(), 5);
        assert_eq!(RefusalReason::ALL.len(), 8);
        assert!(Decision::Eligible.is_eligible());
        assert_eq!(Decision::Eligible.code(), "eligible");
    }

    /// Ticket clause 9: rollout never promotes a decision. `Off` disables
    /// eligibility; `DefaultOn` preserves every decision, including opt-out.
    #[test]
    fn safe_rollout_never_promotes_to_eligible() {
        let (off, on) = (RolloutMode::Off, RolloutMode::DefaultOn);
        assert_eq!(apply_rollout(off, eligible()), bypassed(CachingDisabled));
        assert_eq!(
            apply_rollout(off, bypassed(CachingDisabled)),
            bypassed(CachingDisabled)
        );
        // Off and DefaultOn preserve every bypass/refusal.
        for decision in BypassReason::ALL
            .map(Decision::Bypass)
            .into_iter()
            .chain(RefusalReason::ALL.map(Decision::Refused))
        {
            assert_eq!(apply_rollout(off, decision), decision);
            assert_eq!(apply_rollout(on, decision), decision);
        }
        assert_eq!(apply_rollout(on, eligible()), eligible());
        // DefaultOn + opt-out keeps the user opt-out.
        let opted_out = decide(Route::ChatCompletions, &facts_with(|f| f.opt_out = true));
        assert_eq!(opted_out, bypassed(UserOptOut));
        assert_eq!(apply_rollout(on, opted_out), bypassed(UserOptOut));
        // DefaultOn + unknown image / audio stays a refusal.
        for (facts, reason) in [
            (
                facts_with(|f| f.images = Images::UnknownIdentity),
                ImageIdentity,
            ),
            (facts_with(|f| f.audio = true), AudioUnsupported),
        ] {
            let decision = decide(Route::ChatCompletions, &facts);
            assert_eq!(decision, refused(reason));
            assert_eq!(apply_rollout(on, decision), refused(reason));
        }
        // DefaultOn + unmeasured batch stays a bypass.
        let unmeasured = decide(Route::ChatCompletions, &owned(0, 4, false));
        assert_eq!(unmeasured, bypassed(BatchRestoreUnsupported));
        assert_eq!(
            apply_rollout(on, unmeasured),
            bypassed(BatchRestoreUnsupported)
        );
    }

    /// Ticket clause 10: the whole feature table yields the same decision for
    /// buffered and streaming requests on every supported route.
    #[test]
    fn streaming_invariance_across_feature_matrix() {
        for route in SUPPORTED {
            for (name, facts, expected) in feature_table() {
                let buffered = RequestFacts {
                    stream: Stream::Buffered,
                    ..facts
                };
                let streaming = RequestFacts {
                    stream: Stream::Streaming,
                    ..facts
                };
                assert_eq!(
                    decide(route, &buffered),
                    expected,
                    "buffered {name} {route:?}"
                );
                assert_eq!(
                    decide(route, &streaming),
                    expected,
                    "streaming {name} {route:?}"
                );
                assert_eq!(decide(route, &buffered), decide(route, &streaming));
            }
        }
    }
}
