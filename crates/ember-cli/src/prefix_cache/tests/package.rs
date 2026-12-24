//! The PX1 package/namespace identity tests over `PrefixIdentity`.
use super::*;
// ---- PX1: package/namespace identity over PrefixIdentity ---------------

/// A fully-known package key whose only variable part is the prompt. Every
/// collision test below clones one of these and changes exactly one field,
/// so the token bytes (the fixture premise) stay identical.
fn package_key(prompt: &Prompt) -> PackageIdentity {
    PackageIdentity::new(PrefixIdentity {
        tokens: prompt.tokens.as_slice().into(),
        render: prompt.render,
        images: prompt.images.clone(),
        page_tokens: prompt.page_tokens,
    })
    .with_content_id(ContentDigest::new([0x11; 32]))
    .with_weights(ContentDigest::new([0x22; 32]))
    .with_tokenizer(ContentDigest::new([0x33; 32]))
    .with_namespace("agent-ember-cache")
    .with_context(ContextGeometry {
        context_tokens: 4096,
        page_tokens: PAGE,
    })
    .with_adapter(AdapterIdentity::Base)
    .with_known_images()
}

/// The fully-known baseline must be able to match; otherwise every
/// collision test below would pass vacuously.
#[test]
fn a_fully_known_package_key_matches_itself() {
    let key = package_key(&text(300, 60));
    assert_eq!(key.compare(&key.clone()), KeyCheck::Match);
    // Exact equality is not a continuation: the live span must be longer.
    assert_eq!(
        key.continues(&key.clone()),
        KeyCheck::Miss(KeyField::Prefix)
    );
}

#[test]
fn the_domain_digest_covers_kv_facts_and_ignores_tokens() {
    let prompt = text(300, 60);
    let base = package_key(&prompt);
    // Token ids are the chain's payload, not its domain: two different
    // prompts under the same package share a domain.
    let mut other_tokens = prompt.clone();
    other_tokens.tokens[0] ^= 0xffff;
    assert_eq!(
        base.domain_digest(),
        package_key(&other_tokens).domain_digest()
    );
    // Render, image identity and every model-layer field are in the domain.
    let mut render = prompt.clone();
    render.render.style ^= 1;
    assert_ne!(base.domain_digest(), package_key(&render).domain_digest());
    let mut namespace = base.clone();
    namespace.namespace = Some(CacheNamespace::new("other"));
    assert_ne!(base.domain_digest(), namespace.domain_digest());
    let mut weights = base.clone();
    weights.weights = Some(ContentDigest::new([0x44; 32]));
    assert_ne!(base.domain_digest(), weights.domain_digest());
    let mut adapter = base.clone();
    adapter.adapter = AdapterIdentity::Adapters(vec![ContentDigest::new([0x44; 32])]);
    assert_ne!(base.domain_digest(), adapter.domain_digest());
}

/// Same tokens, different signed package content id: a miss.
#[test]
fn package_content_id_collision_with_same_tokens_is_a_miss() {
    let base = package_key(&text(300, 61));
    let changed = PackageIdentity {
        content_id: Some(ContentDigest::new([0x41; 32])),
        ..base.clone()
    };
    assert_eq!(base.prefix, changed.prefix, "fixture premise: same span");
    assert_eq!(
        base.compare(&changed),
        KeyCheck::Miss(KeyField::PackageContentId)
    );
    assert_eq!(
        changed.compare(&base),
        KeyCheck::Miss(KeyField::PackageContentId)
    );
}

/// An Engram residual is baked into the stored layer outputs. A prefix
/// stored by one arm must not match another, even with identical tokens.
#[test]
fn the_engram_arm_changes_the_domain_and_refuses_a_cross_arm_hit() {
    let base = package_key(&text(300, 61));
    let full = base.clone().with_engram(EngramIdentity::Full);
    let off = base.clone().with_engram(EngramIdentity::Off);
    assert_eq!(base.engram, EngramIdentity::Legacy);
    assert_ne!(base.domain_digest(), full.domain_digest());
    assert_ne!(base.domain_digest(), off.domain_digest());
    assert_ne!(full.domain_digest(), off.domain_digest());
    assert_eq!(
        base.compare(&full),
        KeyCheck::Miss(KeyField::Engram),
        "a legacy entry cannot continue a full-delivery request"
    );
    assert_eq!(full.compare(&off), KeyCheck::Miss(KeyField::Engram));
    assert_eq!(full.compare(&full.clone()), KeyCheck::Match);
}

/// The same 32 bytes under a different identity kind is a miss: a signed
/// declaration and a `derived-v2` digest are different facts even if a
/// caller constructs them from the same bytes.
#[test]
fn same_content_digest_under_another_kind_is_a_miss() {
    let base = package_key(&text(300, 61));
    let derived = base
        .clone()
        .with_derived_content_id(ContentDigest::new([0x11; 32]));
    assert_eq!(base.content_id, derived.content_id);
    assert_eq!(
        base.compare(&derived),
        KeyCheck::Miss(KeyField::PackageContentId)
    );
    assert_eq!(
        derived.compare(&base),
        KeyCheck::Miss(KeyField::PackageContentId)
    );
    assert_ne!(base.domain_digest(), derived.domain_digest());
}

/// Same tokens, different weight digest: a miss even if the package id
/// was reused.
#[test]
fn weights_digest_collision_with_same_tokens_is_a_miss() {
    let base = package_key(&text(300, 62));
    let changed = PackageIdentity {
        weights: Some(ContentDigest::new([0x42; 32])),
        ..base.clone()
    };
    assert_eq!(base.prefix, changed.prefix, "fixture premise: same span");
    assert_eq!(
        base.compare(&changed),
        KeyCheck::Miss(KeyField::Weights)
    );
    assert_eq!(
        changed.compare(&base),
        KeyCheck::Miss(KeyField::Weights)
    );
}

/// Same tokens, different tokenizer/vocabulary digest: a miss. Token ids
/// agreeing is exactly what this digest stops trusting.
#[test]
fn tokenizer_digest_collision_with_same_tokens_is_a_miss() {
    let base = package_key(&text(300, 63));
    let changed = PackageIdentity {
        tokenizer: Some(ContentDigest::new([0x43; 32])),
        ..base.clone()
    };
    assert_eq!(base.prefix, changed.prefix, "fixture premise: same span");
    assert_eq!(
        base.compare(&changed),
        KeyCheck::Miss(KeyField::Tokenizer)
    );
    assert_eq!(
        changed.compare(&base),
        KeyCheck::Miss(KeyField::Tokenizer)
    );
    assert_eq!(
        base.continues(&changed),
        KeyCheck::Miss(KeyField::Tokenizer)
    );
}

/// Same tokens, different cache namespace: a miss.
#[test]
fn namespace_collision_with_same_tokens_is_a_miss() {
    let base = package_key(&text(300, 64));
    let changed = PackageIdentity {
        namespace: Some(CacheNamespace::new("other-tenant")),
        ..base.clone()
    };
    assert_eq!(base.prefix, changed.prefix, "fixture premise: same span");
    assert_eq!(
        base.compare(&changed),
        KeyCheck::Miss(KeyField::Namespace)
    );
    assert_eq!(
        changed.compare(&base),
        KeyCheck::Miss(KeyField::Namespace)
    );
}

/// Same tokens, different context geometry: both the context window and
/// the page width divide the cache.
#[test]
fn context_geometry_collision_with_same_tokens_is_a_miss() {
    let base = package_key(&text(300, 65));
    let window = PackageIdentity {
        context: Some(ContextGeometry {
            context_tokens: 8192,
            page_tokens: PAGE,
        }),
        ..base.clone()
    };
    assert_eq!(base.prefix, window.prefix, "fixture premise: same span");
    assert_eq!(
        base.compare(&window),
        KeyCheck::Miss(KeyField::Context)
    );
    let pages = PackageIdentity {
        context: Some(ContextGeometry {
            context_tokens: 4096,
            page_tokens: PAGE / 2,
        }),
        ..base.clone()
    };
    assert_eq!(base.compare(&pages), KeyCheck::Miss(KeyField::Context));
    assert_eq!(
        base.continues(&window),
        KeyCheck::Miss(KeyField::Context)
    );
}

/// Same tokens, different adapter stack: a miss. Digests and application
/// order both participate.
#[test]
fn adapter_collision_with_same_tokens_is_a_miss() {
    let base = package_key(&text(300, 66));
    let one = PackageIdentity {
        adapter: AdapterIdentity::lora(ContentDigest::new([0x45; 32])),
        ..base.clone()
    };
    assert_eq!(base.prefix, one.prefix, "fixture premise: same span");
    assert_eq!(base.compare(&one), KeyCheck::Miss(KeyField::Adapter));
    assert_eq!(base.continues(&one), KeyCheck::Miss(KeyField::Adapter));
    let two = PackageIdentity {
        adapter: AdapterIdentity::Adapters(vec![
            ContentDigest::new([0x45; 32]),
            ContentDigest::new([0x46; 32]),
        ]),
        ..base.clone()
    };
    assert_eq!(one.compare(&two), KeyCheck::Miss(KeyField::Adapter));
    let swapped = PackageIdentity {
        adapter: AdapterIdentity::Adapters(vec![
            ContentDigest::new([0x46; 32]),
            ContentDigest::new([0x45; 32]),
        ]),
        ..base.clone()
    };
    assert_eq!(
        two.compare(&swapped),
        KeyCheck::Miss(KeyField::Adapter),
        "stack order is part of adapter identity"
    );
}

/// The wrapper must not lose the existing span identity it contains.
#[test]
fn prefix_collision_under_the_same_package_is_a_miss() {
    let base = package_key(&text(300, 67));
    let mut changed = base.clone();
    changed.prefix.tokens[17] ^= 1;
    assert_eq!(base.compare(&changed), KeyCheck::Miss(KeyField::Prefix));
    assert_eq!(
        base.continues(&changed),
        KeyCheck::Miss(KeyField::Prefix)
    );
}

/// The span's own page width is geometry even when every model field and
/// token id matches: `continues` must not restore across it.
#[test]
fn prefix_page_width_collision_with_same_tokens_is_a_miss() {
    let cached = package_key(&text(300, 73));
    let live = package_key(&text(320, 73));
    let mut changed = live.clone();
    changed.prefix.page_tokens = PAGE / 2;
    assert_eq!(
        &changed.prefix.tokens[..300],
        &cached.prefix.tokens[..],
        "fixture premise: same token head"
    );
    assert_eq!(
        cached.continues(&changed),
        KeyCheck::Miss(KeyField::Prefix)
    );
}

/// A package upgrade is a new cache identity even when every token id is
/// unchanged; the first changed field is reported.
#[test]
fn package_upgrade_with_identical_tokens_is_a_miss() {
    let base = package_key(&text(512, 68));
    let upgraded = PackageIdentity {
        content_id: Some(ContentDigest::new([0x71; 32])),
        weights: Some(ContentDigest::new([0x72; 32])),
        ..base.clone()
    };
    assert_eq!(
        base.prefix, upgraded.prefix,
        "upgrade fixture: identical token span"
    );
    assert_eq!(
        base.compare(&upgraded),
        KeyCheck::Miss(KeyField::PackageContentId)
    );
    // A reissued package that keeps the content id but changes the
    // weights still cannot reuse KV.
    let reweighted = PackageIdentity {
        weights: Some(ContentDigest::new([0x73; 32])),
        ..base.clone()
    };
    assert_eq!(
        base.compare(&reweighted),
        KeyCheck::Miss(KeyField::Weights)
    );
    assert_eq!(
        base.continues(&reweighted),
        KeyCheck::Miss(KeyField::Weights)
    );
}

/// Two namespaces never share a prefix, even when package and tokens are
/// identical.
#[test]
fn cross_namespace_with_identical_tokens_is_a_miss() {
    let base = package_key(&text(512, 69));
    let other = base.clone().with_namespace("another-tenant");
    assert_eq!(base.prefix, other.prefix, "fixture premise: same span");
    assert_eq!(
        base.compare(&other),
        KeyCheck::Miss(KeyField::Namespace)
    );
    assert_eq!(
        base.continues(&other),
        KeyCheck::Miss(KeyField::Namespace)
    );
}

/// Missing identity is a refusal at the field, not a wildcard. This
/// includes two keys that are missing the same fact.
#[test]
fn unknown_identity_is_never_a_wildcard() {
    let known = package_key(&text(300, 70));
    let cases = [
        (
            KeyField::PackageContentId,
            PackageIdentity {
                content_id: None,
                ..known.clone()
            },
        ),
        (
            KeyField::Weights,
            PackageIdentity {
                weights: None,
                ..known.clone()
            },
        ),
        (
            KeyField::Tokenizer,
            PackageIdentity {
                tokenizer: None,
                ..known.clone()
            },
        ),
        (
            KeyField::Namespace,
            PackageIdentity {
                namespace: None,
                ..known.clone()
            },
        ),
        (
            KeyField::Context,
            PackageIdentity {
                context: None,
                ..known.clone()
            },
        ),
        (
            KeyField::Adapter,
            PackageIdentity {
                adapter: AdapterIdentity::Unsupported,
                ..known.clone()
            },
        ),
    ];
    for (field, missing) in cases {
        assert_eq!(
            known.compare(&missing),
            KeyCheck::Unknown(field),
            "{field:?} unknown on the live key"
        );
        assert_eq!(
            missing.compare(&known),
            KeyCheck::Unknown(field),
            "{field:?} unknown on the cached key"
        );
        assert_eq!(
            missing.compare(&missing),
            KeyCheck::Unknown(field),
            "{field:?} unknown on both keys must not match"
        );
        assert_eq!(
            missing.continues(&missing),
            KeyCheck::Unknown(field),
            "{field:?} unknown on both keys through continues"
        );
        assert_eq!(
            known.continues(&missing),
            KeyCheck::Unknown(field),
            "{field:?} unknown through continues"
        );
    }
    // A key with every fact unknown is not a wildcard either: even against
    // itself the first field is a refusal, not a match.
    let empty = PackageIdentity::new(known.prefix.clone());
    assert_eq!(
        empty.compare(&empty),
        KeyCheck::Unknown(KeyField::PackageContentId)
    );
    assert_eq!(
        empty.compare(&known),
        KeyCheck::Unknown(KeyField::PackageContentId)
    );
    assert_eq!(
        known.compare(&empty),
        KeyCheck::Unknown(KeyField::PackageContentId)
    );
    assert_eq!(
        empty.continues(&known),
        KeyCheck::Unknown(KeyField::PackageContentId)
    );
    // Two independently unsupported adapters still do not match.
    let unsupported = PackageIdentity {
        adapter: AdapterIdentity::Unsupported,
        ..known
    };
    assert_eq!(
        unsupported.compare(&unsupported),
        KeyCheck::Unknown(KeyField::Adapter)
    );
}

/// An unidentifiable image is the existing `Prompt::images_unknown`
/// refusal, carried through the package key so a caller cannot turn it
/// into a wildcard by rebuilding the prefix without images.
#[test]
fn unknown_image_identity_is_never_a_wildcard_for_a_package_key() {
    let known = package_key(&text(300, 71));
    let unknown = known.clone().with_unknown_images();
    assert_eq!(
        known.compare(&unknown),
        KeyCheck::Unknown(KeyField::Prefix)
    );
    assert_eq!(
        known.continues(&unknown),
        KeyCheck::Unknown(KeyField::Prefix)
    );
    assert_eq!(
        unknown.compare(&unknown.clone()),
        KeyCheck::Unknown(KeyField::Prefix)
    );
}

/// Span-aware comparison: the cached span must be a strict prefix of the
/// live one under the same model facts; exact equality is `compare`'s
/// answer, not a hit.
#[test]
fn package_key_continues_a_longer_span_only_under_the_same_model() {
    let cached = package_key(&text(300, 72));
    let live = package_key(&text(320, 72));
    assert_eq!(
        &live.prefix.tokens[..300],
        &cached.prefix.tokens[..],
        "fixture premise: shared head"
    );
    assert_eq!(cached.continues(&live), KeyCheck::Match);
    assert_eq!(
        cached.compare(&live),
        KeyCheck::Miss(KeyField::Prefix),
        "exact key equality sees the suffix"
    );
    let equal = package_key(&text(300, 72));
    assert_eq!(
        cached.continues(&equal),
        KeyCheck::Miss(KeyField::Prefix),
        "a span is not its own continuation"
    );
    let reweighted = PackageIdentity {
        weights: Some(ContentDigest::new([0x81; 32])),
        ..live
    };
    assert_eq!(
        cached.continues(&reweighted),
        KeyCheck::Miss(KeyField::Weights)
    );
}

#[test]
fn key_fields_have_stable_codes() {
    let fields = [
        (KeyField::PackageContentId, "package_content_id"),
        (KeyField::Weights, "weights"),
        (KeyField::Tokenizer, "tokenizer"),
        (KeyField::Namespace, "namespace"),
        (KeyField::Context, "context"),
        (KeyField::Adapter, "adapter"),
        (KeyField::Prefix, "prefix"),
    ];
    for (field, code) in fields {
        assert_eq!(field.code(), code);
    }
}

/// The hit path must keep working after a *different* request was
/// refused: a refusal prefills and rewrites pages 0..n, so the entry's
/// pages are gone even though its row is intact.
#[test]
fn a_refused_request_still_invalidates_the_pages_it_rewrites() {
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    let p = text(300, 47);
    assert!(matches!(cycle(&mut table, &mut sim, &p, 16, true), Err(Refusal::Identity)));
    // A different prompt misses (identity), prefills from page 0, stores
    // nothing usable to us; p's row is untouched but its pages are not.
    let other = text(200, 48);
    assert!(matches!(cycle(&mut table, &mut sim, &other, 16, true), Err(Refusal::Identity)));
    let longer = text(320, 47);
    match table.admit(&longer, 16, Path::Single, Request::default(), &Capabilities::default(), &sim) {
        Err(Refusal::AliasedPages) => {}
        other => panic!("the prefix's KV was rewritten; the hit must decline: {other:?}"),
    }
}

/// The row audit is load-bearing: an entry can still be listed while its
/// row holds another span, because `serve` keeps no row ledger — a batch
/// lane's snapshot, or any write into the row the entry names, is
/// invisible to the table. The audit is what turns that into a refusal
/// instead of a restore of somebody else's state (docs/29 §9, slot 5).
#[test]
fn an_aliased_row_is_refused_even_when_the_entry_is_still_listed() {
    let mut table = SoundTable::new(RING.0, 8, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    let p = text(300, 49);
    assert!(matches!(cycle(&mut table, &mut sim, &p, 16, true), Err(Refusal::Identity)));
    assert_eq!(table.entries().len(), 1);
    let slot = table.entries()[0].slot;
    let generation = table.entries()[0].generation;
    // A write the table cannot see: another request snapshotted into the
    // very row the entry names, at a later consumption.
    sim.snapshot(slot, 300, generation);
    let longer = text(320, 49);
    match table.admit(&longer, 16, Path::Single, Request::default(), &Capabilities::default(), &sim) {
        Err(Refusal::StaleRow { slot: s }) => assert_eq!(s, slot),
        other => panic!("a row written at another span must refuse the restore: {other:?}"),
    }
}

/// A request that fails still touched the pool, and today the cache does
/// not notice either way.
///
/// (a) `run_contract` returns `Ok` after its status-3 retries are spent
///     (the status-3 retry, 948), so `remember_prefix` runs (3427) and stores
///     a page-rounded entry off a row no snapshot verified — D2(c) with a
///     store attached.
/// (b) When it returns `Err`, the `?` at 3425 skips `remember_prefix`, so
///     the cache is neither cleared nor invalidated although the request
///     already prefilled its whole window from page 0 (708-715). A
///     surviving entry is then hit, and its restore reads KV the failed
///     request overwrote.
#[test]
fn legacy_keeps_the_cache_across_a_failed_request() {
    let p = text(300, 55);
    // (a) failed but Ok: the store happens anyway.
    let mut legacy = LegacyTable::new(RING.0, RING.1, true, ContinuationMode::Ordinary, PAGE);
    let sim = sim_backed(64);
    let slot = legacy.alloc_slot();
    legacy.remember(&p.tokens, slot, false);
    assert!(legacy.entry.is_some(), "a failed request still stores");
    assert_eq!(sim.row(slot), None, "off a row no snapshot verified");
    // The contract stores nothing for the same execution.
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim_ok = sim_backed(64);
    assert!(matches!(
        cycle_to(&mut table, &mut sim_ok, &p, 16, Endpoint::Unwritten),
        Err(Refusal::Identity)
    ));
    assert!(table.entries().is_empty());

    // (b) failed with Err: the old entry survives a rewritten prefix.
    let q = text(300, 56);
    let mut legacy2 = LegacyTable::new(RING.0, RING.1, true, ContinuationMode::Ordinary, PAGE);
    let mut sim2 = sim_backed(64);
    let entry_slot = legacy2.alloc_slot();
    let entry_gen = legacy2.next_generation();
    sim2.prefill(0, 4);
    sim2.snapshot(entry_slot, 256, entry_gen);
    legacy2.remember(&q.tokens, entry_slot, false);
    let tick = sim2.tick();
    // The failing request prefilled from page 0 and never cached.
    sim2.prefill(0, 4);
    assert!(legacy2.entry.is_some(), "the entry survives the failure");
    let q_long = text(320, 56);
    let (len, hit_slot, _, _) = legacy2.admit(&q_long.tokens).expect("entry survived");
    assert_eq!((len, hit_slot), (256, entry_slot));
    assert!(
        matches!(sim2.audit_pages(len, PAGE, tick), Err(Refusal::AliasedPages)),
        "the restore reads the failed request's KV: the page audit is what catches it"
    );
}

/// I2 as a rule of its own: the store page-rounds, so today every entry is
/// whole by construction and `hit_is_whole` cannot fire. A package that
/// carries a partial tail page (`Capabilities::partial_pages`, the b12x
/// `partial_prefix_state` candidate) can end a checkpoint inside a page,
/// and then the predicate is the only thing standing between the
/// admission and a restore whose chain does not cover its span.
#[test]
fn a_partial_tail_page_is_admitted_only_with_the_capability() {
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    let p = text(300, 50);
    let slot = table.alloc_slot();
    let gen = table.next_generation();
    sim.prefill(0, 3);
    sim.snapshot(slot, 200, gen);
    let caps = Capabilities { partial_pages: true, ..Capabilities::default() };
    // The store itself must produce a partial endpoint when the package
    // carries one: 200 is inside a page, so the page-rounded rule would
    // store nothing here.
    table.record(
        &p,
        slot,
        gen,
        Endpoint::Split { consumed: 200 },
        Request::default(),
        crate::prefix_cache::StateArm::Dense,
        &caps,
        &sim,
    );
    assert_eq!(
        table.entries().len(),
        1,
        "a partial-page store advertises the split's own span"
    );
    assert_eq!(table.entries()[0].identity.tokens.len(), 200);
    // Without the capability the same endpoint is not a checkpoint.
    let mut strict = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim_strict = sim_backed(64);
    sim_strict.prefill(0, 3);
    sim_strict.snapshot(2, 200, 1);
    strict.record(
        &p,
        2,
        1,
        Endpoint::Split { consumed: 200 },
        Request::default(),
        crate::prefix_cache::StateArm::Dense,
        &Capabilities::default(),
        &sim_strict,
    );
    assert!(strict.entries().is_empty(), "a page-aligned store only");
    let longer = text(320, 50);
    match table.admit(&longer, 16, Path::Single, Request::default(), &Capabilities::default(), &sim) {
        Err(Refusal::Identity) => {}
        other => panic!("a 200-token endpoint is not a whole page: {other:?}"),
    }
    match table.admit(&longer, 16, Path::Single, Request::default(), &caps, &sim) {
        Ok(hit) => assert_eq!(hit.prefix_len, 200),
        other => panic!("the capability admits it: {other:?}"),
    }
}

#[test]
fn prefix_tokens_zero_copy_clone_arc_prefix_two_x_bound_and_cow_mutation() {
    use std::sync::Arc;

    // 1. `from_arc_prefix` shares the backing Arc with zero copy when
    //    `cap <= 2 * len`, and compacts when `cap > 2 * len` (so a short
    //    shared head never pins a large prompt buffer).
    let prompt_arc = Arc::new((0..2_048u32).collect::<Vec<_>>());
    let shared_full = PrefixTokens::from_arc_prefix(Arc::clone(&prompt_arc), 2_048);
    assert!(shared_full.shares_arc(&prompt_arc));
    assert_eq!(shared_full.as_slice(), prompt_arc.as_slice());

    let shared_half = PrefixTokens::from_arc_prefix(Arc::clone(&prompt_arc), 1_024);
    assert!(shared_half.shares_arc(&prompt_arc));
    assert_eq!(shared_half.as_slice(), &prompt_arc[..1_024]);

    let compact_head = PrefixTokens::from_arc_prefix(Arc::clone(&prompt_arc), 128);
    assert!(
        !compact_head.shares_arc(&prompt_arc),
        "short head must compact instead of pinning a 16x larger backing buffer"
    );
    assert!(compact_head.backing_capacity() <= 256);
    assert_eq!(compact_head.as_slice(), &prompt_arc[..128]);

    // 2. O(1) Clone shares the exact same Arc; IndexMut copies on write without
    //    disturbing siblings.
    let mut cloned = shared_full.clone();
    assert!(cloned.shares_backing_with(&shared_full));
    assert_eq!(cloned, shared_full);
    cloned[17] ^= 0xFFFF;
    assert!(!cloned.shares_backing_with(&shared_full));
    assert_ne!(cloned, shared_full);
    assert_eq!(shared_full[17], 17);

    // 3. `share_backing_from_verified_prefix` repoints within 2x and refuses >2x.
    let mut own_1200 = PrefixTokens::from_vec((0..1_200u32).collect());
    assert!(!own_1200.shares_backing_with(&shared_full));
    assert!(own_1200.share_backing_from_verified_prefix(&shared_full));
    assert!(own_1200.shares_backing_with(&shared_full));
    assert_eq!(own_1200.as_slice(), &prompt_arc[..1_200]);

    let mut own_128 = PrefixTokens::from_vec((0..128u32).collect());
    assert!(!own_128.share_backing_from_verified_prefix(&shared_full));
    assert!(!own_128.shares_backing_with(&shared_full));

    // 4. `truncate` stays zero-copy within 2x and compacts past 2x.
    let mut trunc = shared_full.clone();
    trunc.truncate(1_200);
    assert!(trunc.shares_backing_with(&shared_full));
    assert_eq!(trunc.len(), 1_200);
    trunc.truncate(64);
    assert!(!trunc.shares_backing_with(&shared_full));
    assert!(trunc.backing_capacity() <= 128);
    assert_eq!(trunc.as_slice(), &prompt_arc[..64]);
    trunc.truncate(0);
    assert!(trunc.is_empty());

    // 5. Same-pointer fast path in `fast_slice_eq_u32_filtered` never invokes
    //    `diverges` when slices point to the same shared backing buffer.
    let mut diverges_called = false;
    assert!(fast_slice_eq_u32_filtered(
        &shared_full[..1_024],
        shared_half.as_slice(),
        || {
            diverges_called = true;
            true
        },
    ));
    assert!(!diverges_called);
}
