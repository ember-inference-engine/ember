//! The prefix-cache model's unit tests. Moved out of `prefix_cache.rs` unchanged.
use super::*;

// The reference geometry throughout: 128-token pages (the store's flares
// and pkg31, docs/37-cache-plane-geometry.md; the 128-token page constant) and a
// 4-row snapshot ring.
const PAGE: u32 = 128;
const RING: (i64, i64) = (2, 5);
const RENDER: RenderIdentity = RenderIdentity { style: 0, thinking: false };

fn img(patches: u32, byte: u8) -> ImageIdentity {
    ImageIdentity { patches, digest: [byte; 16] }
}

/// A text prompt of `n` tokens derived from `seed` (no image run).
fn text(n: usize, seed: u32) -> Prompt {
    Prompt {
        tokens: (0..n).map(|i| seed.wrapping_add((i as u32 * 7) % 977)).collect(),
        render: RENDER,
        images: Vec::new(),
        images_unknown: false,
        page_tokens: PAGE,
    }
}

/// The same text with an image token run spliced in at `at`.
fn with_image(base: &Prompt, at: usize, image: ImageIdentity) -> Prompt {
    let run = image.patches as usize;
    let mut tokens = Vec::with_capacity(base.tokens.len() + run);
    tokens.extend_from_slice(&base.tokens[..at]);
    tokens.extend(std::iter::repeat_n(151_665u32, run));
    tokens.extend_from_slice(&base.tokens[at..]);
    Prompt {
        tokens,
        render: base.render,
        images: vec![ImageSpan { start: at, len: run, image }],
        images_unknown: false,
        page_tokens: base.page_tokens,
    }
}

/// One sound-table request cycle: admit (audited), prefill the window
/// the ladder really writes — the suffix only on a hit (the restored
/// prefix pages are untouched), the whole window on a miss — then the
/// ladder's last snapshot and the store.
///
/// `split` says the ladder offered a page-aligned split snapshot and the
/// replay stopped before its trailing snapshot (the healthy case). It
/// lands at the same page-rounded endpoint `remember_prefix` would
/// advertise (the split arithmetic in `plan_ladder` and 3125-3128 agree by construction). A
/// dense/image ladder (`false`) leaves a closing snapshot after the
/// decodes instead.
fn cycle(
    table: &mut SoundTable,
    sim: &mut Sim,
    prompt: &Prompt,
    budget: u32,
    split: bool,
) -> Result<Hit, Refusal> {
    let per = prompt.page_tokens.max(1) as usize;
    let usable = prompt.tokens.len().saturating_sub(1) / per * per;
    let end = if split {
        split_ladder_end(usable, prompt.tokens.len(), false)
    } else {
        Endpoint::Closing { consumed: prompt.tokens.len() }
    };
    cycle_to(table, sim, prompt, budget, end)
}

/// [`cycle`] with the ladder's last executed snapshot named explicitly.
/// The row is written at that consumption, so the pool ledger holds what
/// the runtime would really leave behind (a snapshot into the request's
/// own `snapshot_slot`, `StageCtx::snapshot_slot`).
fn cycle_to(
    table: &mut SoundTable,
    sim: &mut Sim,
    prompt: &Prompt,
    budget: u32,
    end: Endpoint,
) -> Result<Hit, Refusal> {
    let per = prompt.page_tokens.max(1) as usize;
    let admission = table.admit(
        prompt,
        budget,
        Path::Single,
        Request::default(),
        &Capabilities::default(),
        sim,
    );
    let resumed = admission.is_ok();
    let (from, slot, generation) = match &admission {
        Ok(hit) => (hit.prefix_len, hit.snapshot_slot, hit.generation),
        Err(_) => (0, table.alloc_slot(), table.next_generation()),
    };
    // the `page_window` staging in `run_contract` stages the whole request's window; the *writes*
    // land where the launches write: the suffix on a resume, everything
    // on a miss.
    let need = (prompt.tokens.len() + budget as usize).div_ceil(per) as u64;
    let write_from = (from / per) as i64;
    sim.prefill(write_from, need - write_from as u64);
    match end {
        Endpoint::Split { consumed } | Endpoint::Closing { consumed } => {
            sim.snapshot(slot, consumed as i64, generation);
        }
        Endpoint::Unwritten => {}
    }
    table.record(
        prompt,
        slot,
        generation,
        end,
        Request {
            resumed,
            mode: ContinuationMode::Ordinary,
        },
        crate::prefix_cache::StateArm::Dense,
        &Capabilities::default(),
        sim,
    );
    admission
}

fn sim_backed(pages: u64) -> Sim {
    Sim::new(PAGE, Some(pages))
}

// ---- real-package fixtures: the committed package artifacts ---------

fn fixtures_dir() -> String {
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures").to_string()
}

/// The flarepack `qwen3.5-0.8b` pack's declarations, from the committed
/// copies of its two contract records. Every number here is read from the
/// fixture, not written from the docs.
#[test]
fn real_package_geometry_matches_the_flarepack_qwen35_layout() {
    let base = fixtures_dir();
    let mc = ember_core::parse_model_contract(
        &std::fs::read(format!("{base}/flarepack-qwen35-contract.bin")).unwrap(),
    )
    .expect("the fixture carries a model contract");
    let sv = ember_core::ServingContract::parse(
        &std::fs::read(format!("{base}/flarepack-qwen35-index.bin")).unwrap(),
    )
    .expect("the fixture carries a serving contract");

    // The declarations the boot reads.
    assert_eq!(sv.model_id, "Qwen/Qwen3.5-0.8B");
    assert_eq!(mc.vocabulary, 248_320);
    assert_eq!(sv.pages, 96, "KV pages the pack prepares");
    assert_eq!(sv.state_rows, 134);
    assert_eq!(sv.snapshots, 118, "ring end (slot_hi)");
    assert_eq!(sv.max_sequence_tokens, 4096);

    // The cache path exists: the pack declares the graphs it needs.
    let mut kinds: BTreeMap<u64, usize> = BTreeMap::new();
    for g in &mc.graphs {
        *kinds.entry(g.kind).or_default() += 1;
    }
    for (kind, name) in [(2, "restore"), (3, "snapshot"), (4, "prefill"), (5, "decode")] {
        assert!(
            kinds.get(&kind).copied().unwrap_or(0) > 0,
            "the pack declares no {name} graph: {kinds:?}"
        );
    }
    // The two page tables the contract names, in order.
    assert_eq!(mc.cache.page_tables.len(), 2);
    assert_eq!(mc.cache.page_tables[0].buffer, "page_tables");
    assert_eq!(mc.cache.page_tables[1].buffer, "draft_page_tables");

    // H0: the two page-size declarations disagree on this pack, and the
    // boot must refuse rather than pick one silently.
    assert_eq!(mc.cache.page_tokens, 16, "cache contract");
    assert_eq!(sv.page_tokens, 64, "serving contract");
    assert_eq!(
        Geometry::build(16, 64, sv.snapshots as i64, 1, 256, Some(sv.pages)),
        Err(GeometryFault::PageTokens { cache: 16, serving: 64 })
    );
    // The arithmetic that makes it matter: only the serving size can back
    // the declared context out of 96 pages.
    assert_eq!(sv.pages * mc.cache.page_tokens, 1536);
    assert!(sv.pages * mc.cache.page_tokens < sv.max_sequence_tokens);
    assert!(sv.pages * sv.page_tokens >= sv.max_sequence_tokens);

    // With the cache contract's size (what `serve` stages today) the
    // geometry is drivable, and its numbers are the pack's, not the docs'.
    let g = Geometry::new(16, sv.snapshots as i64, 2, 256, Some(sv.pages)).unwrap();
    assert_eq!(g.rows.live, (1, 2));
    assert_eq!(g.rows.snapshot, (3, 118), "ring above the live rows (I9)");
    assert_eq!(g.span(300), 288, "page-rounded at 16, not at 128");
    assert_eq!(g.span(288), 272);
    assert_eq!(g.span(16), 0, "one whole page leaves no suffix to prefill");
    assert_eq!(g.window_pages(300, 16), 20, "ceil(316/16)");
    assert!(g.window_pages(1500, 16) <= sv.pages);
    assert!(g.window_pages(2000, 16) > sv.pages, "past the backed window");
    // Today's numbering aliases on the real rows as soon as batching does.
    assert!(!Rows::serve_today(16, sv.snapshots as i64).is_disjoint());
    let rows = Rows::reserved(16, sv.snapshots as i64).expect("two ring rows");
    assert!(rows.is_disjoint());
    assert_eq!(rows.snapshot, (17, 118));
}

/// The flarepack pack's *plan* view: the committed staging shapes. This is
/// what the runtime stages, so the hook geometry has to agree with it.
#[test]
fn real_package_staging_agrees_with_the_geometry() {
    let base = fixtures_dir();
    let raw = std::fs::read(format!("{base}/flarepack-qwen35-staging.json")).unwrap();
    let doc: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    let shape = |graph: &str, buffer: &str| -> Vec<u64> {
        doc[graph]
            .as_array()
            .unwrap_or_else(|| panic!("{graph} is not staged"))
            .iter()
            .find(|e| e["buffer"] == buffer)
            .unwrap_or_else(|| panic!("{graph} does not stage {buffer}"))["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect()
    };
    // One lane per admission row; the page table is per lane.
    assert_eq!(shape("prefill128", "query_lengths"), vec![16]);
    assert_eq!(shape("prefill128", "page_tables"), vec![16, 4096]);
    assert_eq!(shape("prefill128", "request_state_rows"), vec![16, 8]);
    // The vocabulary the histogram is sized for is the contract's.
    assert_eq!(shape("init1", "admission_histogram"), vec![16, 248_320]);
    let pages_per_request = 4096 / 16;
    assert_eq!(pages_per_request, 256, "one request's share of the table");

    // The rows a snapshot stages: destination and endpoint on `init1` and
    // `snapshot1` only — the snapshot row role the model audits (I3).
    for graph in ["init1", "snapshot1"] {
        assert_eq!(shape(graph, "state_destination_slots"), vec![16]);
        assert_eq!(shape(graph, "state_expected_consumed"), vec![16]);
        assert_eq!(shape(graph, "state_source_slots"), vec![16]);
    }
    for graph in ["prefill128", "decode1"] {
        assert!(
            doc[graph]
                .as_array()
                .unwrap()
                .iter()
                .all(|e| e["buffer"] != "state_expected_consumed"),
            "{graph} must not stage a snapshot endpoint"
        );
    }

    // Geometry from the pack's own plan numbers.
    let g = Geometry::new(16, 118, 2, pages_per_request, Some(96)).unwrap();
    assert_eq!(g.pages_per_request, 256);
    assert_eq!(g.window_pages(300, 16), 20);
    assert!(g.window_pages(4000, 16) <= 4096);
    let table = SoundTable::from_geometry(&g, RowAliasing::PerSlot).unwrap();
    assert_eq!(table.rows(), g.rows);
}

/// The v4 `gb202` plan, from the committed manifest: the lane count, the
/// page table, and the completion-record table the model reads per slot.
#[test]
fn real_v4_plan_pages_and_records_match_the_hook_contract() {
    let base = fixtures_dir();
    let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
    let dir = ember_core::Manifest::parse(&raw).unwrap().directory().unwrap();
    let plan = ember_core::LoadPlan::build(&dir).unwrap();
    assert_eq!(plan.concurrency, 16);
    assert_eq!(plan.graphs, 88, "the count docs/55's catalog read");

    let buffer = |name: &str| {
        plan.buffers
            .iter()
            .find(|b| b.name == name)
            .unwrap_or_else(|| panic!("the plan declares no {name}"))
    };
    let page_tables = buffer("page_tables");
    assert_eq!(page_tables.shape, vec![16, 4096]);
    let pages_per_request = page_tables.shape[1] / plan.concurrency;
    assert_eq!(pages_per_request, 256, "`Serving::pages_per_request`'s share");

    // The completion table is `[frames, physical slots, words]` and the row
    // is the ABI-4 24 words the speculative model decodes.
    let records = buffer("completion_records");
    assert_eq!(records.shape, vec![2, 16, 24]);
    assert_eq!(records.shape[1], plan.concurrency, "one row per lane");
    assert_eq!(records.shape[2], 24, "ABI-4 row width");
    // A live row per lane must fit the pool the plan charges for.
    assert!(plan.state_pool_bytes > 0);
    // The KV planes are declared, not stored: the manifest names the address
    // and a declared size, and the payload carries no bytes.
    let kv: Vec<_> = plan.allocations.iter().filter(|a| a.name.starts_with("kv-")).collect();
    assert!(!kv.is_empty(), "the plan names KV planes");
    assert!(kv.iter().all(|a| a.size == 0 && a.declared > 0));

    // Geometry from the plan's own numbers, at the page size the store's
    // packs use (docs/37): the window arithmetic and the lane ceiling hold.
    let g = Geometry::new(128, 64, plan.concurrency as usize, pages_per_request as i64, None).unwrap();
    assert_eq!(g.max_batch, 16);
    assert_eq!(g.rows.live, (1, 16));
    assert_eq!(g.rows.snapshot, (17, 64));
    assert_eq!(g.span(300), 256);
    assert_eq!(g.window_pages(300, 16), 3);
    // One request's share is 256 page ids. At 128 tokens a page that is
    // 32,768 tokens of prompt+answer; the page *after* it needs a page the
    // table does not give this lane. (Both sides are pages: 255/256/257, not
    // pages against tokens.)
    assert_eq!(g.window_pages(255 * 128, 0), 255);
    assert_eq!(g.window_pages(256 * 128, 0), 256);
    assert_eq!(g.window_pages(256 * 128 + 1, 0), 257);
    assert!(
        g.window_pages(256 * 128 + 1, 0) > g.pages_per_request as u64,
        "one token past the share needs a page id this lane does not own"
    );
    // The declared context (2,048 pages at 128 tokens) is eight times the
    // lane share, so the *backed* bound refuses a long request, not the share.
    assert_eq!(2048 / pages_per_request, 8);
}

// ---- the hook surface a boot and a request use -----------------------

/// The production ledger records what `serve` stages, and the audits read it
/// exactly as they read the test double (`docs/68` H7).
#[test]
fn the_staging_ledger_drives_the_audits() {
    let mut ledger = Ledger::new(PAGE, Some(8));
    assert_eq!(ledger.backed_pages(), Some(8));
    let t1 = ledger.begin_request();
    assert_eq!(t1, 1);
    // A prefill of 300 tokens writes pages 0..=2 at 128 tokens a page.
    ledger.wrote_pages(0, 2);
    ledger.snapshot(3, 256, 7);
    assert_eq!(ledger.clock(), 1);
    assert!(audit_row(&ledger, 3, 256, 7).is_ok());
    assert!(audit_pages(&ledger, 256, PAGE, t1).is_ok());
    // A row at another span, or another generation, is stale.
    assert!(matches!(audit_row(&ledger, 3, 128, 7), Err(Refusal::StaleRow { .. })));
    assert!(matches!(audit_row(&ledger, 3, 256, 8), Err(Refusal::StaleRow { .. })));
    // A later request that writes page 1 aliases the prefix.
    let t2 = ledger.begin_request();
    ledger.wrote_pages(1, 1);
    assert!(matches!(audit_pages(&ledger, 256, PAGE, t1), Err(Refusal::AliasedPages)));
    // …but not a prefix that ends before it.
    assert!(audit_pages(&ledger, 128, PAGE, t1).is_ok());
    assert!(t2 > t1);
    // A page past the backed count is not recorded and not claimed.
    ledger.wrote_pages(50, 50);
    assert_eq!(ledger.page_last_write(50), None);
    assert_eq!(ledger.page_last_write(1), Some(t2));
    // A page this boot backs but never wrote is not "written at tick 0": the
    // zero sentinel means absent, and a prefix over it holds nothing.
    let fresh = Ledger::new(PAGE, Some(8));
    assert_eq!(fresh.page_last_write(0), None, "never written is not tick 0");
    assert!(
        matches!(audit_pages(&fresh, 128, PAGE, t1), Err(Refusal::AliasedPages)),
        "an unwritten page cannot back a prefix"
    );
    // `None` means the boot mapped no plane of its own: there is no page
    // bound (`docs/43`), so every staged page is recorded, and a page it never
    // wrote still cannot back a prefix.
    let mut unbounded = Ledger::new(PAGE, None);
    let tu = unbounded.begin_request();
    unbounded.wrote_pages(0, 3);
    assert_eq!(unbounded.backed_pages(), None);
    assert_eq!(unbounded.page_last_write(3), Some(tu));
    assert!(audit_pages(&unbounded, 512, PAGE, tu).is_ok(), "four pages, all written");
    assert!(
        matches!(audit_pages(&unbounded, 513, PAGE, tu), Err(Refusal::AliasedPages)),
        "the fifth page was never written"
    );
    // The H7 formula carries a lane's page base: a write at base 256 must not
    // touch lane 0's prefix at pages 0..3.
    let mut lanes = Ledger::new(PAGE, Some(512));
    let t_lane0 = lanes.begin_request();
    lanes.wrote_pages(0, 2);
    let t_lane1 = lanes.begin_request();
    // lane 1 owns pages from 256; its 300-token window covers 256..=258.
    lanes.wrote_pages(256, 258);
    assert_eq!(lanes.page_last_write(0), Some(t_lane0));
    assert_eq!(lanes.page_last_write(256), Some(t_lane1));
    assert!(
        audit_pages(&lanes, 256, PAGE, t_lane0).is_ok(),
        "lane 1's writes are outside lane 0's pages"
    );
    // …and lane 0's later write would not reach lane 1's pages either.
    let t_lane0_again = lanes.begin_request();
    lanes.wrote_pages(0, 2);
    assert_eq!(lanes.page_last_write(256), Some(t_lane1), "lane 1's page is untouched");
    assert!(t_lane0_again > t_lane1);
    // A different page geometry than the ledger's is refused rather than
    // reinterpreted. 256 tokens a page over 128 tokens is one page, and page 0
    // was written at t1, so the *tick* check alone would pass — only the
    // geometry check refuses it.
    assert!(
        matches!(audit_pages(&ledger, 128, 256, t1), Err(Refusal::AliasedPages)),
        "a different page size is a different pool, even when the ticks line up"
    );
}

/// H0–H2: a boot forms one [`Geometry`], and every count is checked once.
#[test]
fn geometry_is_validated_and_owns_the_span() {
    // max_batch 1 reproduces today's ring; batching moves it up.
    let single = Geometry::new(PAGE, RING.1, 1, 64, Some(64)).unwrap();
    assert_eq!(single.rows, Rows { live: (1, 1), snapshot: (2, RING.1) });
    let batched = Geometry::new(PAGE, RING.1, 2, 64, Some(64)).unwrap();
    assert_eq!(batched.rows, Rows { live: (1, 2), snapshot: (3, RING.1) });
    // The span is the ladder's split and the store's advertisement.
    for (len, span) in [(300, 256), (256, 128), (257, 256), (128, 0), (1, 0)] {
        assert_eq!(batched.span(len), span, "len {len}");
        assert_eq!(batched.span(len) % PAGE as usize, 0);
    }
    // A pool with no room for two ring rows above the live rows is refused.
    assert_eq!(
        Geometry::new(PAGE, 3, 2, 64, None),
        Err(RowRoleError::NoRoom { live_hi: 2, snapshot_hi: 3 })
    );
    // A ring with fewer than two rows cannot satisfy I8, so it is refused;
    // an inverted ring is its own refusal (D12), not an empty one.
    assert!(matches!(
        SoundTable::with_batch(1, 5, 2, RowAliasing::PerSlot),
        Err(RowRoleError::Inverted { .. })
    ));
    assert!(matches!(
        SoundTable::with_batch(1, 3, 3, RowAliasing::PerSlot),
        Err(RowRoleError::NoRoom { .. })
    ));
    assert!(SoundTable::with_batch(1, 2, 3, RowAliasing::PerSlot).is_ok());
    // And a table built from a geometry names both roles.
    let table = SoundTable::from_geometry(&batched, RowAliasing::PerSlot).unwrap();
    assert_eq!(table.rows(), batched.rows);
    // `from_geometry` cannot be handed a geometry the boot could not build.
    assert!(Geometry::build(PAGE, PAGE + 1, RING.1, 1, 64, None).is_err());
}

/// D1/D8 at the seam: a caller that saw images but cannot identify them
/// gets no hit, rather than a hit on another picture's KV.
#[test]
fn an_unidentifiable_image_is_never_admitted() {
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    let p = text(300, 60);
    assert!(matches!(cycle(&mut table, &mut sim, &p, 16, true), Err(Refusal::Identity)));
    let mut with_image = text(320, 60);
    with_image.images_unknown = true;
    match table.admit(&with_image, 16, Path::Single, Request::default(), &Capabilities::default(), &sim) {
        Err(Refusal::ImageIdentity) => {}
        other => panic!("an unidentifiable image must refuse: {other:?}"),
    }
    assert_eq!(Refusal::ImageIdentity.code(), "image_identity");
    // The same prompt with identified images restores identically.
    let mut identified = text(320, 60);
    identified.images_unknown = false;
    assert!(table
        .admit(&identified, 16, Path::Single, Request::default(), &Capabilities::default(), &sim)
        .is_ok());
}

/// The granted hit stages exactly the struct `serve` passes into the ladder.
#[test]
fn a_hit_maps_to_the_resume_struct_and_a_metric_code() {
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    let p = text(300, 61);
    assert!(matches!(cycle(&mut table, &mut sim, &p, 16, true), Err(Refusal::Identity)));
    let longer = text(320, 61);
    let hit = table
        .admit(&longer, 16, Path::Single, Request::default(), &Capabilities::default(), &sim)
        .expect("the split entry is admissible");
    let resume = hit.resume();
    assert_eq!(
        (resume.prefix_len, resume.prefix_slot, resume.snapshot_slot, resume.generation),
        (hit.prefix_len, hit.prefix_slot, hit.snapshot_slot, hit.generation)
    );
    assert_eq!(resume.prefix_len, 256);
    // Every refusal has a stable metric label, and no label is "hit".
    let codes = [
        Refusal::Identity.code(),
        Refusal::Mode.code(),
        Refusal::Arm.code(),
        Refusal::ContextLimit.code(),
        Refusal::StaleRow { slot: 2 }.code(),
        Refusal::AliasedPages.code(),
        Refusal::BatchRestoreUnsupported.code(),
        Refusal::NoSuchLane { lane: 9, max_batch: 2 }.code(),
        Refusal::ImageIdentity.code(),
    ];
    let unique: std::collections::BTreeSet<_> = codes.iter().collect();
    assert_eq!(unique.len(), codes.len(), "one label per refusal: {codes:?}");
    assert!(codes.iter().all(|c| *c != "hit"));
}

// ---- ticket fixture 1    // ---- ticket fixture 1: same prefix, different suffix -----------------

/// Two requests sharing a page-aligned prefix but diverging after it:
/// the hit must restore exactly the shared span and prefill each suffix.
///
/// What the *re-ask* may hit depends on what the pool can prove — the
/// point this fixture pins. Under the measured pool (any snapshot write
/// may occupy any entry's rows) the hit's own store empties the cache,
/// so the re-ask honestly declines (docs/33: "a resumed request does
/// not re-cache"). Under per-row proven ownership the entry the hit
/// restored from is still audibly true — its row was untouched, and the
/// suffix prefill wrote only pages past the prefix — so the re-ask hits
/// the same 256 again.
#[test]
fn same_prefix_different_suffix_hits_at_the_shared_span() {
    let a = text(300, 1);
    let b = Prompt {
        tokens: a.tokens[..256].iter().copied().chain(text(44, 9).tokens).collect(),
        ..a.clone()
    };
    // The measured pool: one entry, cleared by the hit's own write.
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::NewestSnapshotOnly);
    let mut sim = sim_backed(64);
    assert!(
        matches!(cycle(&mut table, &mut sim, &a, 16, true), Err(Refusal::Identity)),
        "a cold cache is a miss"
    );
    match cycle(&mut table, &mut sim, &b, 16, true) {
        Ok(hit) => assert_eq!(hit.prefix_len, 256),
        other => panic!("the divergent suffix must still hit: {other:?}"),
    }
    assert!(
        matches!(cycle(&mut table, &mut sim, &a, 16, true), Err(Refusal::Identity)),
        "under unproven row ownership a hit empties the cache: the honest decline"
    );
    // Once an unrelated request has prefilled at page base 0 (its miss
    // writes every page), a surviving entry would be aliased: with the
    // measured pool the entry is already gone, so the refusal reason is
    // identity — the page audit's verdict would be AliasedPages were the
    // entry still listed.
    let other = text(300, 2);
    assert!(matches!(
        cycle(&mut table, &mut sim, &other, 16, true),
        Err(Refusal::Identity)
    ));

    // Proven per-row ownership: the restored-from entry survives the
    // hit (its row was never rewritten), so the re-ask hits again.
    let mut verified = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim2 = sim_backed(64);
    let _ = cycle(&mut verified, &mut sim2, &a, 16, true);
    match cycle(&mut verified, &mut sim2, &b, 16, true) {
        Ok(hit) => assert_eq!(hit.prefix_len, 256),
        other => panic!("the divergent suffix must hit: {other:?}"),
    }
    match cycle(&mut verified, &mut sim2, &a, 16, true) {
        Ok(hit) => assert_eq!(hit.prefix_len, 256),
        other => panic!("the audited entry is still true and must hit: {other:?}"),
    }
    // And a full-prefill rewrites of pages 0..3 kill it for good.
    let _ = cycle(&mut verified, &mut sim2, &other, 16, true);
    let fourth = cycle(&mut verified, &mut sim2, &a, 16, true);
    assert!(
        matches!(fourth, Err(Refusal::Identity) | Err(Refusal::AliasedPages)),
        "a rewritten prefix must never be restored: {fourth:?}"
    );
}

// ---- ticket fixture 2: same text, different image --------------------

/// The headline alias: identical prompt bytes, same patch count, a
/// different picture. Legacy admits (byte identity only) and restores KV
/// computed for the other image; sound refuses on image identity — and
/// refuses to *store* an image request's prompt-end snapshot at all.
#[test]
fn same_text_different_image_is_refused_by_identity() {
    let red = img(256, 0xAA);
    let blue = img(256, 0xBB);
    let base = text(40, 3);
    let p_red = with_image(&base, 20, red);
    let p_blue = with_image(&base, 20, blue);
    assert_eq!(p_red.tokens, p_blue.tokens, "fixture premise: identical ids");

    // Legacy: the ids match byte for byte, so it hits.
    let mut legacy = LegacyTable::new(RING.0, RING.1, true, ContinuationMode::Ordinary, PAGE);
    legacy.remember(&p_red.tokens, 2, false);
    assert!(
        legacy.admit(&p_blue.tokens).is_some(),
        "legacy cannot see the image at all"
    );

    // Sound: no split snapshot under an image request (the `images.is_empty()` split gate
    // routes images away from the split ladder), so nothing is stored;
    // and even a stored entry would refuse on the digest.
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::NewestSnapshotOnly);
    let mut sim = sim_backed(64);
    assert!(matches!(
        cycle(&mut table, &mut sim, &p_red, 16, false),
        Err(Refusal::Identity)
    ));
    assert!(
        table.entries().is_empty(),
        "an image request without a split snapshot must not store an entry"
    );
    // Force the premise the other way: a split *at* the image-bearing
    // span is storable, and a different image still refuses.
    let mut forced = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim2 = sim_backed(64);
    let long_red = with_image(&text(400, 4), 20, red);
    assert!(matches!(
        cycle(&mut forced, &mut sim2, &long_red, 16, true),
        Err(Refusal::Identity)
    ));
    let long_blue = with_image(&text(400, 4), 20, blue);
    match cycle(&mut forced, &mut sim2, &long_blue, 16, true) {
        Err(Refusal::Identity) => {}
        other => panic!("different pixels, same ids: identity must refuse, got {other:?}"),
    }
}

// ---- ticket fixture 3: two conversations sharing a prefix ------------

/// Conversations A and B share a system prompt; A extends, B asks
/// something else. Whatever entry survives, a hit is granted only when
/// the row ledger says the row holds the claimed span.
#[test]
fn two_conversations_never_cross_restore() {
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    let shared = text(256, 5);
    let a_long = Prompt {
        tokens: shared.tokens.iter().copied().chain(text(128, 6).tokens).collect(),
        ..shared.clone()
    };
    let b_other = Prompt {
        tokens: shared.tokens.iter().copied().chain(text(90, 7).tokens).collect(),
        ..shared.clone()
    };
    // The shared prompt establishes the prefix (a split at its first
    // page boundary is what the ladder would snapshot).
    assert!(matches!(
        cycle(&mut table, &mut sim, &shared, 16, true),
        Err(Refusal::Identity)
    ));
    // B continues the shared prefix.
    match cycle(&mut table, &mut sim, &b_other, 16, true) {
        Ok(hit) => assert_eq!(hit.prefix_len, 128),
        other => panic!("B must continue the shared prefix: {other:?}"),
    }
    // A's longer turn may hit only the 128-token span the surviving
    // entry audibly holds: B's turn was itself a resume, so its store
    // was suppressed (I4) and no 256-token entry exists to grant.
    match cycle(&mut table, &mut sim, &a_long, 16, true) {
        Ok(hit) => assert_eq!(hit.prefix_len, 128, "the audited span the row holds"),
        Err(Refusal::StaleRow { .. }) | Err(Refusal::AliasedPages) => {}
        other => panic!("A's long turn must be admitted or honestly refused: {other:?}"),
    }
    // B re-asks: whatever it hits, the row must hold the claimed span.
    if let Ok(hit) = cycle(&mut table, &mut sim, &b_other, 16, true) {
        assert!(
            sim.row(hit.prefix_slot).is_some_and(|(consumed, _)| consumed == hit.prefix_len as i64),
            "a hit must name a row that holds its span"
        );
    }
}

// ---- ticket fixture 4: evict-and-restore -----------------------------

/// The ring wraps onto a live entry's row; a request for the evicted
/// prefix must miss, not restore the new occupant's state — and even a
/// surviving entry must refuse once the intervening request rewrote the
/// prefix's pages.
#[test]
fn evict_and_restore_refuses_the_wrapped_row() {
    let mut table = SoundTable::new(2, 3, RowAliasing::PerSlot); // two rows
    let mut sim = sim_backed(64);
    let p1 = text(300, 11);
    let p2 = text(300, 12); // shares no bytes with p1
    assert!(matches!(
        cycle(&mut table, &mut sim, &p1, 16, true),
        Err(Refusal::Identity)
    ));
    assert!(matches!(
        cycle(&mut table, &mut sim, &p2, 16, true),
        Err(Refusal::Identity)
    ));
    // p1 again. Its entry may survive in the table (PerSlot), but p2's
    // prefill rewrote pages 0..2 at page base 0: the restore reads p2's
    // KV under p1's prompt — the alias the page audit refuses.
    match cycle(&mut table, &mut sim, &p1, 16, true) {
        Err(Refusal::AliasedPages) => {}
        Err(Refusal::Identity) => {} // the ring reuse may also have evicted it
        other => panic!("a rewritten prefix must not be restored: {other:?}"),
    }
}

// ---- ticket fixture 5: out-of-order lanes / generations --------------

/// Two requests claim generations g and g+1; snapshots land in either
/// order. A restore is sound only at the generation and consumption the
/// row actually holds — the epoch gate the maintenance kernel enforces
/// on the device, audited here.
#[test]
fn out_of_order_lanes_cannot_restore_a_stale_generation() {
    let mut table = SoundTable::new(2, 6, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    let _ = text(300, 13);
    let slot1 = table.alloc_slot();
    let g1 = table.next_generation();
    let slot2 = table.alloc_slot();
    let g2 = table.next_generation();
    assert_eq!((g1, g2), (1, 2));
    // Lanes finish out of order: lane 2's snapshot lands first; each row
    // is valid only at its own generation and consumption.
    sim.prefill(0, 3);
    sim.snapshot(slot2, 256, g2);
    sim.prefill(0, 3);
    sim.snapshot(slot1, 256, g1);
    let t1 = sim.tick();
    assert!(sim.audit_row(slot1, 256, g1).is_ok());
    assert!(sim.audit_row(slot2, 256, g2).is_ok());
    // The same row claimed at the other lane's generation is stale.
    assert!(matches!(sim.audit_row(slot1, 256, g2), Err(Refusal::StaleRow { .. })));
    // And the docs/29 shape: the row's consumption advanced past the
    // claim (slot 5 written at 124, restore declaring 64).
    sim.snapshot(slot1, 124, g1);
    assert!(matches!(sim.audit_row(slot1, 64, g1), Err(Refusal::StaleRow { .. })));
    // A page write after the entry's snapshot aliases the prefix.
    sim.prefill(0, 1);
    assert!(
        matches!(sim.audit_pages(256, PAGE, t1), Err(Refusal::AliasedPages)),
        "one page rewritten is enough"
    );

    // Through the admission path: the audit compares the *entry's*
    // generation with the row's, not the table's counter. An entry from a
    // lane that ran at generation 5 is admissible while the table is at 0;
    // the same entry is stale once the row was written at 7.
    let mut table = SoundTable::new(2, 6, RowAliasing::PerSlot);
    let mut sim2 = sim_backed(64);
    let p = text(300, 54);
    sim2.prefill(0, 3);
    sim2.snapshot(2, 256, 5);
    table.record(
        &p,
        2,
        5,
        Endpoint::Split { consumed: 256 },
        Request::default(),
        crate::prefix_cache::StateArm::Dense,
        &Capabilities::default(),
        &sim2,
    );
    let longer = text(320, 54);
    match table.admit(&longer, 16, Path::Single, Request::default(), &Capabilities::default(), &sim2) {
        Ok(hit) => assert_eq!(hit.prefix_len, 256),
        other => panic!("the entry's own generation is what is audited: {other:?}"),
    }
    sim2.snapshot(2, 256, 7);
    match table.admit(&longer, 16, Path::Single, Request::default(), &Capabilities::default(), &sim2) {
        Err(Refusal::StaleRow { slot: 2 }) => {}
        other => panic!("a row at another generation is stale: {other:?}"),
    }
}

// ---- ticket fixture 6: cache-budget clamp ----------------------------

/// A hit is not exempt from the boot's page bound: a clamped cache that
/// cannot back prompt+budget refuses with ContextLimit even when the
/// prefix matches (docs/43's 400, applied to resumes).
#[test]
fn clamped_budget_refuses_a_hit_that_does_not_fit() {
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::NewestSnapshotOnly);
    // 8 pages of 128 tokens = 1024 tokens of window.
    let mut sim = sim_backed(8);
    let long = text(700, 15);
    assert!(matches!(
        cycle(&mut table, &mut sim, &long, 16, true),
        Err(Refusal::Identity)
    ));
    // The stored entry covers 640 tokens (700 page-rounded down, one
    // token kept for the suffix); 700 + 320 budget needs
    // ceil(1020/128) = 8 pages: fits.
    match table.admit(&long, 320, Path::Single, Request::default(), &Capabilities::default(), &sim) {
        Ok(hit) => assert_eq!(hit.prefix_len, 640),
        Err(Refusal::AliasedPages) => {}
        other => panic!("a fitting hit is admissible: {other:?}"),
    }
    // 700 + 512 budget needs 10 pages: the clamp refuses.
    match table.admit(&long, 512, Path::Single, Request::default(), &Capabilities::default(), &sim) {
        Err(Refusal::ContextLimit) => {}
        other => panic!("the boot's page bound must bound resumes too: {other:?}"),
    }
}

// ---- ticket fixture 7: repeated tokens -------------------------------

/// Periodic prompts defeat sloppy identity: the compare is over exact
/// spans, so a shorter repeat is not a continuation, and a longer one
/// restores only what was really cached.
#[test]
fn repeated_tokens_restore_only_the_cached_span() {
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::NewestSnapshotOnly);
    let mut sim = sim_backed(64);
    let period = Prompt {
        tokens: vec![42u32; 600],
        render: RENDER,
        images: Vec::new(),
        images_unknown: false,
        page_tokens: PAGE,
    };
    assert!(matches!(
        cycle(&mut table, &mut sim, &period, 16, true),
        Err(Refusal::Identity)
    ));
    let longer = Prompt { tokens: vec![42u32; 700], ..period.clone() };
    match cycle(&mut table, &mut sim, &longer, 16, true) {
        Ok(hit) => assert_eq!(hit.prefix_len, 512),
        other => panic!("identical bytes are a legitimate continuation: {other:?}"),
    }
    // A prompt *shorter* than the cached span is never a continuation.
    let shorter = Prompt { tokens: vec![42u32; 511], ..period.clone() };
    let mut fresh = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim2 = sim_backed(64);
    let _ = cycle(&mut fresh, &mut sim2, &period, 16, true);
    assert!(
        fresh.entries().front().is_some_and(|e| !e.identity.continues(&shorter)),
        "identity compares exact spans, not a hash of periodic bytes"
    );
    // Spans that differ only in length are different identities.
    let span = |n: usize| PrefixIdentity {
        tokens: vec![42u32; n].into(),
        render: RENDER,
        images: Vec::new(),
        page_tokens: PAGE,
    };
    assert_ne!(span(512), span(513));
    assert!(span(512).continues(&longer));
}

// ---- store-rule guards (mutation detectors) --------------------------

/// The endpoint check is load-bearing: a Closing endpoint — what today's
/// image, mtp and plain-ladder requests leave — must store nothing.
#[test]
fn a_closing_endpoint_stores_nothing() {
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    let p = text(300, 21);
    let slot = table.alloc_slot();
    let gen = table.next_generation();
    sim.prefill(0, 3);
    sim.snapshot(slot, 300, gen); // prompt end, not a split
    table.record(
        &p,
        slot,
        gen,
        Endpoint::Closing { consumed: 300 },
        Request::default(),
        crate::prefix_cache::StateArm::Dense,
        &Capabilities::default(),
        &sim,
    );
    assert!(
        table.entries().is_empty(),
        "a prompt-end row is not a prefix checkpoint"
    );
}

/// A resumed request never stores (docs/29's `'The '`): its snapshot is
/// one restore removed from a prefill.
#[test]
fn a_resumed_request_stores_nothing() {
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    let p = text(300, 22);
    let slot = table.alloc_slot();
    let gen = table.next_generation();
    sim.prefill(0, 3);
    sim.snapshot(slot, 256, gen);
    table.record(
        &p,
        slot,
        gen,
        Endpoint::Split { consumed: 256 },
        Request {
            resumed: true,
            mode: ContinuationMode::Ordinary,
        },
        crate::prefix_cache::StateArm::Dense,
        &Capabilities::default(),
        &sim,
    );
    assert!(table.entries().is_empty());
}

/// A batch lane's snapshot write must invalidate entries even though the
/// batch stores nothing — the gap that lets a stale single entry survive
/// a batch today.
#[test]
fn a_batch_snapshot_write_invalidates_entries() {
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::NewestSnapshotOnly);
    let mut sim = sim_backed(64);
    let p = text(300, 23);
    assert!(matches!(
        cycle(&mut table, &mut sim, &p, 16, true),
        Err(Refusal::Identity)
    ));
    assert_eq!(table.entries().len(), 1);
    // A batch lane snapshots into another row; the pool rule says any
    // write can occupy any entry's rows, so the entry is gone.
    let lane_slot = table.alloc_slot();
    sim.prefill(8, 3); // the lane's own window, elsewhere
    sim.snapshot(lane_slot, 256, table.next_generation());
    table.note_snapshot_write(lane_slot);
    assert!(
        table.entries().is_empty(),
        "a batch write must not leave a stale entry behind"
    );
}

/// Legacy reproduces the docs/29 §9 numbers end to end, pre-guard: P1
/// (81 tokens) stores a 64-token entry; turn 4 (124 tokens) hits at 64
/// and its own snapshot lands at 124; the pre-guard store keeps
/// advertising 64 off that row; the repeat (145 tokens) restores a row
/// the audit rejects. With today's `resumed` guard the same turn 4
/// stores nothing, so the repeat honestly misses.
#[test]
fn legacy_reproduces_the_docs29_wrong_consumed_restore() {
    let p = |n: usize| (0..n).map(|i| 1000 + i as u32).collect::<Vec<u32>>();
    let mut sim = Sim::new(64, Some(64));
    // Turn 1 (P1, 81 tokens): full prefill, split at 64, remembered.
    let mut legacy = LegacyTable::new(2, 5, true, ContinuationMode::Ordinary, 64);
    let s1 = legacy.alloc_slot();
    let g1 = legacy.next_generation();
    sim.prefill(0, 4);
    sim.snapshot(s1, 64, g1);
    legacy.remember(&p(81), s1, false);
    // Turn 4 (124 tokens): hit at 64; its snapshot lands at 124.
    let (len, slot, s4, g4) = legacy.admit(&p(124)).expect("byte prefix hits");
    assert_eq!((len, slot), (64, s1));
    sim.prefill(0, 4);
    sim.snapshot(s4, 124, g4);
    // Pre-guard behaviour (the store that existed when docs/29 measured):
    // the entry now claims 64 off a row written at 124.
    let mut pre_guard = legacy.clone();
    pre_guard.remember(&p(124), s4, false);
    let (len5, slot5) = {
        let (l, s, _, _) = pre_guard.admit(&p(145)).expect("still byte-hits");
        (l, s)
    };
    assert_eq!((len5, slot5), (64, s4), "the docs/29 shape: slot 5 at 124, claiming 64");
    assert_eq!(sim.row(slot5), Some((124, g4)));
    assert!(matches!(
        sim.audit_row(slot5, 64, g4),
        Err(Refusal::StaleRow { .. })
    ));
    // Today's guard: a resumed request stores nothing — and
    // remember_prefix clears the whole cache first (`remember_prefix`'s clear), so
    // the repeat honestly declines to a full prefill (docs/33: "a
    // resumed request does not re-cache").
    legacy.remember(&p(124), s4, true);
    assert!(
        legacy.entry.is_none(),
        "the guard empties the cache instead of storing post-restore state"
    );
    assert!(legacy.admit(&p(145)).is_none(), "the repeat is a miss, not a slot-5 restore");
}

/// Legacy's batch blindness: a single request stores an entry, a batch
/// lane then prefills at page base 0 (overwriting the entry's KV pages)
/// and snapshots into other rows; the entry is never invalidated, so the
/// next byte-matching request restores aliased pages.
#[test]
fn legacy_batch_poisons_the_single_entrys_pages() {
    let mut legacy = LegacyTable::new(2, 5, true, ContinuationMode::Ordinary, PAGE);
    let mut sim = sim_backed(64);
    let p = text(300, 31);
    let s1 = legacy.alloc_slot();
    let g1 = legacy.next_generation();
    sim.prefill(0, 3);
    sim.snapshot(s1, 256, g1);
    legacy.remember(&p.tokens, s1, false);
    let t_entry = sim.tick();
    // A two-lane batch of unrelated prompts. Lane 0's window starts at
    // page 0 (the batch lane page window) and rewrites the entry's pages; the
    // lanes snapshot into their own rows and never call remember_prefix.
    let s2 = legacy.alloc_slot();
    sim.prefill(0, 3);
    sim.snapshot(s2, 256, legacy.next_generation());
    // The byte-matching request hits, and the pages are aliased.
    let (len, slot) = {
        let (l, s, _, _) = legacy.admit(&p.tokens).expect("entry survived the batch");
        (l, s)
    };
    assert_eq!((len, slot), (256, s1));
    assert!(
        matches!(sim.audit_pages(256, PAGE, t_entry), Err(Refusal::AliasedPages)),
        "lane 0 rewrote pages 0..3: the restore reads another request's KV"
    );
}

/// The continuation-mode namespace at the legacy seam: a boot that writes
/// its entries through the absorbing publisher prefill stamps them with the
/// continuation mode, so an ordinary-mode request is never a candidate for
/// them (and vice versa). The entry is stored — it is readable by its own
/// mode — which is the difference from the old "stores entries that can
/// never hit" defect.
#[test]
fn legacy_entries_are_read_only_within_their_continuation_mode() {
    let mut legacy = LegacyTable::new(2, 5, true, ContinuationMode::Mtp, PAGE);
    let mut sim = sim_backed(64);
    let p = text(300, 33);
    let s = legacy.alloc_slot();
    sim.prefill(0, 3);
    sim.snapshot(s, 256, legacy.next_generation());
    legacy.remember(&p.tokens, s, false);
    assert!(
        legacy.entry.is_some(),
        "stored under this request's own mode"
    );
    assert!(
        legacy.admit(&p.tokens).is_some(),
        "the same mode reads it back"
    );
    // A dense boot's entries are ordinary mode: they do not continue an
    // MTP request, even over identical token bytes.
    legacy.mode = ContinuationMode::Ordinary;
    assert!(
        legacy.admit(&p.tokens).is_none(),
        "a continuation entry is not a candidate for an ordinary request"
    );
    assert_eq!(ContinuationMode::Mtp.code(), "continuation");
    assert_eq!(ContinuationMode::Ordinary.code(), "ordinary");
}

/// Sound tables refuse batch restores until the capability is measured.
#[test]
fn sound_refuses_batch_restores_without_rebind() {
    // A two-lane table whose roles are disjoint (the ring starts above the
    // live rows) so the only thing under test is the restore rule.
    let mut table = SoundTable::with_batch(2, 3, 6, RowAliasing::PerSlot).unwrap();
    let mut sim = sim_backed(64);
    let p = text(300, 34);
    assert!(matches!(
        cycle(&mut table, &mut sim, &p, 16, true),
        Err(Refusal::Identity)
    ));
    // I7: lane 0 of a batch is a batch lane, not the single path.
    for lane in [0usize, 1] {
        match table.admit(&p, 16, Path::Batch { lane }, Request::default(), &Capabilities::default(), &sim) {
            Err(Refusal::BatchRestoreUnsupported) => {}
            other => panic!("batch lane {lane} must not restore: {other:?}"),
        }
    }
    // A lane past the boot's live rows is not a lane this table can place.
    match table.admit(&p, 16, Path::Batch { lane: 2 }, Request::default(), &Capabilities::default(), &sim) {
        Err(Refusal::NoSuchLane { lane: 2, max_batch: 2 }) => {}
        other => panic!("lane 2 exceeds --max-batch 2: {other:?}"),
    }
    // With the capability (and the audit still enforced) both lanes may
    // hit, each naming its own live row.
    let caps = Capabilities { batch_restore_rebinds_pages: true, ..Capabilities::default() };
    for lane in [0usize, 1] {
        match table.admit(&p, 16, Path::Batch { lane }, Request::default(), &caps, &sim) {
            Ok(hit) => assert_eq!(hit.state_slot, 1 + lane as i64),
            Err(Refusal::AliasedPages) | Err(Refusal::StaleRow { .. }) => {}
            other => panic!("lane {lane}: {other:?}"),
        }
    }
    // The single path keeps live row 1 and is not a batch lane at all.
    match table.admit(&p, 16, Path::Single, Request::default(), &Capabilities::default(), &sim) {
        Ok(hit) => {
            assert_eq!(hit.state_slot, 1);
            assert_eq!(hit.prefix_len, 256);
        }
        other => panic!("the single path restores without the batch capability: {other:?}"),
    }
}

// ---- row roles: live state rows vs the snapshot ring -----------------

/// D11: `serve` numbers the live state rows `1 + lane` (`Live::state_slot = 1 + i`) and
/// the snapshot ring `2..=slot_hi` (the package's declared ring), so with
/// `--max-batch 2` lane 1's live row **is** the row lane 0's snapshot
/// wrote. One pool, two roles, no separation — the live write destroys the
/// snapshot and a later restore reads the wrong request's state.
///
/// The contract requires disjoint roles, the model refuses a boot that
/// overlaps them, and the pool ledger shows what the overlap would cost.
#[test]
fn live_state_rows_must_not_overlap_the_snapshot_ring() {
    // What serve builds today: live 1..=2, ring 2..=5.
    let today = Rows::serve_today(2, 5);
    assert!(!today.is_disjoint());
    assert!(today.check().is_err(), "the contract must reject this numbering");
    assert!(SoundTable::with_batch(2, 2, 5, RowAliasing::PerSlot).is_err());
    // The ring's own choice of live rows: the single path still fits.
    assert!(SoundTable::with_batch(1, 2, 5, RowAliasing::PerSlot).is_ok());
    let reserved_table = SoundTable::with_batch(2, 3, 6, RowAliasing::PerSlot).unwrap();
    assert_eq!(reserved_table.rows(), Rows::reserved(2, 6).unwrap());
    // What the contract requires: the ring starts above the live rows.
    let fixed = Rows::reserved(2, 6).unwrap();
    assert!(fixed.is_disjoint());
    assert_eq!(fixed.live, (1, 2));
    assert_eq!(fixed.snapshot, (3, 6));
    assert!(fixed.check().is_ok());

    // The cost of the overlap, in the pool ledger: lane 0 snapshots at row
    // 2, lane 1's live state write lands on row 2, and lane 0's snapshot is
    // gone — exactly the shape a restore would read.
    let mut sim = Sim::new(PAGE, Some(64));
    sim.prefill(0, 4);
    sim.snapshot(2, 256, 1);
    assert_eq!(sim.row(2), Some((256, 1)));
    sim.live_state(2, 1);
    assert_eq!(sim.row(2), None, "the live write destroyed the snapshot");
    assert_eq!(sim.live_owner(2), Some(1));
    assert!(matches!(sim.audit_row(2, 256, 1), Err(Refusal::StaleRow { .. })));

    // Under the disjoint numbering the same two lanes never meet.
    let mut ok = Sim::new(PAGE, Some(64));
    ok.prefill(0, 4);
    ok.snapshot(3, 256, 1);
    ok.live_state(2, 1);
    ok.live_state(1, 0);
    assert_eq!(ok.row(3), Some((256, 1)), "lane 1's state write left it alone");
    assert!(ok.audit_row(3, 256, 1).is_ok());
    assert_eq!(ok.live_owner(1), Some(0));
    assert_eq!(ok.live_owner(2), Some(1));
}

/// The I9 boot guard must reject a ring that is not a ring. Two holes were
/// accepted by the pre-fix code: `Rows::reserved` **invented** a snapshot
/// row above the package's declared pool, and `Rows::check` accepted an
/// inverted `[start, end)` as disjoint. The test pinned that behaviour
/// first; these assertions are the flips.
#[test]
fn row_ring_guard_rejects_a_fabricated_or_inverted_ring() {
    // A package that declares 8 snapshot rows cannot host `--max-batch 10`:
    // the ring would have to start at 11, above the declared pool. Refuse
    // the declared range instead of fabricating `11..=11`.
    assert_eq!(
        Rows::reserved(10, 8),
        Err(RowRoleError::Inverted {
            rows: Rows { live: (1, 10), snapshot: (11, 8) }
        })
    );
    // Exactly one declared ring row above the live rows is not enough for
    // I8, and no row is fabricated to make up the second.
    assert_eq!(
        Rows::reserved(10, 11),
        Err(RowRoleError::NoRoom {
            live_hi: 10,
            snapshot_hi: 11
        })
    );
    // Two rows are the floor; the first legal ring is `11..=12`.
    let legal = Rows::reserved(10, 12).unwrap();
    assert_eq!(legal.snapshot, (11, 12));
    assert!(legal.check().is_ok());
    // `[6,3)` names no row. An inclusive row range has no "empty" spelling,
    // so this is illegal, not benign — and `is_disjoint` alone would say it
    // is fine.
    let inverted = Rows { live: (1, 2), snapshot: (6, 3) };
    assert!(inverted.is_disjoint());
    assert_eq!(
        inverted.check(),
        Err(RowRoleError::Inverted { rows: inverted })
    );
    // The boot seam refuses both rings by name, not by a debug assertion.
    assert_eq!(
        SoundTable::with_batch(1, 5, 2, RowAliasing::PerSlot).err(),
        Some(RowRoleError::Inverted {
            rows: Rows { live: (1, 1), snapshot: (5, 2) }
        })
    );
    assert_eq!(
        SoundTable::with_batch(1, 3, 3, RowAliasing::PerSlot).err(),
        Some(RowRoleError::NoRoom {
            live_hi: 1,
            snapshot_hi: 3
        })
    );
    assert!(SoundTable::with_batch(1, 2, 3, RowAliasing::PerSlot).is_ok());
}

/// `Geometry`'s fields are public, so `from_geometry` must validate the
/// declared roles, not reconstruct them from `max_batch` and silently accept
/// a hand-built geometry whose live rows overlap the ring.
#[test]
fn from_geometry_revalidates_the_declared_row_roles() {
    let bad = Geometry {
        page_tokens: PAGE,
        rows: Rows {
            live: (1, 5),
            snapshot: (2, 6),
        },
        max_batch: 1,
        pages_per_request: 64,
        backed_pages: None,
    };
    assert_eq!(
        SoundTable::from_geometry(&bad, RowAliasing::PerSlot).err(),
        Some(RowRoleError::Overlap { rows: bad.rows })
    );
    let good = Geometry {
        rows: Rows {
            live: (1, 1),
            snapshot: (2, 3),
        },
        ..bad
    };
    assert!(SoundTable::from_geometry(&good, RowAliasing::PerSlot).is_ok());
}

/// The two lanes of a batch, end to end: lane 0 stores a checkpoint in the
/// ring, lane 1's live state write lands in its own row, and the entry
/// survives — the flow the disjoint numbering makes possible.
#[test]
fn a_two_lane_batch_keeps_lane_zeros_checkpoint() {
    let mut table = SoundTable::with_batch(2, 3, 6, RowAliasing::PerSlot).unwrap();
    let mut sim = sim_backed(64);
    let p = text(300, 35);
    // Lane 0: prefill, split snapshot into its own ring row, store.
    let slot0 = table.alloc_slot();
    assert_eq!(slot0, 3, "the ring starts above the live rows");
    let gen0 = table.next_generation();
    assert_eq!(Path::Batch { lane: 0 }.state_slot(), 1);
    sim.live_state(1, 0);
    sim.prefill(0, 4);
    sim.snapshot(slot0, 256, gen0);
    table.record(
        &p,
        slot0,
        gen0,
        Endpoint::Split { consumed: 256 },
        Request::default(),
        crate::prefix_cache::StateArm::Dense,
        &Capabilities::default(),
        &sim,
    );
    assert_eq!(table.entries().len(), 1);
    // Lane 1: its live row, its own window, its own snapshot row.
    assert_eq!(Path::Batch { lane: 1 }.state_slot(), 2);
    sim.live_state(2, 1);
    sim.prefill(4, 2);
    let slot1 = table.alloc_slot();
    assert_eq!(slot1, 4);
    // Lane 0's checkpoint still holds its span after lane 1 ran.
    let longer = text(320, 35);
    let caps = Capabilities { batch_restore_rebinds_pages: true, ..Capabilities::default() };
    match table.admit(&longer, 16, Path::Batch { lane: 1 }, Request::default(), &caps, &sim) {
        Ok(hit) => {
            assert_eq!(hit.prefix_len, 256);
            assert_eq!(hit.prefix_slot, 3, "lane 0's checkpoint row");
            assert_eq!(hit.snapshot_slot, 5, "the next free ring row, above both lanes");
            assert_eq!(hit.state_slot, 2, "lane 1's own live row");
        }
        other => panic!("lane 1 continues lane 0's checkpoint: {other:?}"),
    }
}

// ---- Entries are read only within their continuation mode -----------

/// The namespace rule as the table sees it: a checkpoint is readable only
/// by a request of the mode that wrote it, and the other mode's store is
/// still a valid checkpoint for its own readers. That is what lets an
/// `--mtp` server keep a resident prefix without ever restoring a dense
/// row through the speculative ladder (docs/442 §4.3).
#[test]
fn entries_are_read_only_within_their_continuation_mode() {
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    let p = text(300, 36);
    let slot = table.alloc_slot();
    let gen = table.next_generation();
    sim.prefill(0, 3);
    sim.snapshot(slot, 256, gen);
    let continuation = Request {
        resumed: false,
        mode: ContinuationMode::Mtp,
    };
    assert_eq!(
        table.record(
            &p,
            slot,
            gen,
            Endpoint::Split { consumed: 256 },
            continuation,
            StateArm::Speculative,
            &Capabilities::default(),
            &sim
        ),
        StoreOutcome::Stored,
        "a continuation-mode checkpoint is stored"
    );
    assert_eq!(
        table.entries().front().map(|entry| (entry.mode, entry.arm)),
        Some((ContinuationMode::Mtp, StateArm::Speculative))
    );
    let longer = text(320, 36);
    assert!(
        table
            .admit(
                &longer,
                16,
                Path::Single,
                continuation,
                &Capabilities::default(),
                &sim,
            )
            .is_ok(),
        "the speculative lane restores the row its own mode wrote"
    );
    match table.admit(
        &longer,
        16,
        Path::Single,
        Request::default(),
        &Capabilities::default(),
        &sim,
    ) {
        Err(refusal @ Refusal::Mode) => {
            assert_eq!(
                refusal.code(),
                "mode",
                "the cross-mode refusal has its own metric label"
            );
        }
        other => {
            panic!("an ordinary request is not a candidate for a continuation entry: {other:?}")
        }
    }
}

// ---- A checkpoint is readable only by the arm that staged it ---------

/// The arm rule as the table sees it. The mode is a boot fact; the arm is
/// policy inside one boot, and it decides what the row holds. A
/// continuation-mode request restores the row as its own absorbing prefill
/// staged it, so a dense-arm checkpoint (the default path's first turn,
/// before the arm has a measured rate) is a miss — not a hit that reads an
/// execution block the dense arm never wrote. The reverse stays a hit: the
/// dense ladder may read a row the speculative arm staged, and its own
/// store re-stamps the entry with its arm (#567 review round 3).
#[test]
fn a_continuation_request_restores_only_a_row_the_speculative_arm_staged() {
    let continuation = Request {
        resumed: false,
        mode: ContinuationMode::Mtp,
    };
    let longer = text(320, 36);
    // A dense-arm store on the continuation-mode boot: same mode, same
    // namespace, same key — the default path's first turn.
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    let p = text(300, 36);
    let slot = table.alloc_slot();
    let gen = table.next_generation();
    sim.prefill(0, 3);
    sim.snapshot(slot, 256, gen);
    assert_eq!(
        table.record(
            &p,
            slot,
            gen,
            Endpoint::Split { consumed: 256 },
            continuation,
            StateArm::Dense,
            &Capabilities::default(),
            &sim,
        ),
        StoreOutcome::Stored,
        "the dense arm stores its checkpoint on a continuation-mode boot"
    );
    assert_eq!(
        table.entries().front().map(|entry| entry.arm),
        Some(StateArm::Dense)
    );
    match table.admit(
        &longer,
        16,
        Path::Single,
        continuation,
        &Capabilities::default(),
        &sim,
    ) {
        Err(refusal @ Refusal::Arm) => {
            assert_eq!(
                refusal.code(),
                "arm",
                "the cross-arm refusal has its own metric label"
            );
        }
        other => panic!("a dense-arm row is not a speculative checkpoint: {other:?}"),
    }
    // The same span stored by the speculative arm is the hit.
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    let slot = table.alloc_slot();
    let gen = table.next_generation();
    sim.prefill(0, 3);
    sim.snapshot(slot, 256, gen);
    assert_eq!(
        table.record(
            &p,
            slot,
            gen,
            Endpoint::Split { consumed: 256 },
            continuation,
            StateArm::Speculative,
            &Capabilities::default(),
            &sim,
        ),
        StoreOutcome::Stored
    );
    let hit = table
        .admit(
            &longer,
            16,
            Path::Single,
            continuation,
            &Capabilities::default(),
            &sim,
        )
        .expect("the speculative checkpoint is admissible");
    assert_eq!(hit.prefix_len, 256);
}

/// D1/D8 at the store, not just at admission: a prompt whose images the
/// caller could not identify leaves no entry, even with a perfect split row.
#[test]
fn an_unidentified_image_prompt_stores_nothing() {
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    let mut p = text(300, 62);
    p.images_unknown = true;
    sim.prefill(0, 3);
    sim.snapshot(2, 256, 1);
    let outcome = table.record(
        &p,
        2,
        1,
        Endpoint::Split { consumed: 256 },
        Request::default(),
        crate::prefix_cache::StateArm::Dense,
        &Capabilities::default(),
        &sim,
    );
    assert_eq!(outcome, StoreOutcome::UnidentifiedImage);
    assert!(table.entries().is_empty());
    // The identified control does store.
    p.images_unknown = false;
    let outcome = table.record(
        &p,
        2,
        1,
        Endpoint::Split { consumed: 256 },
        Request::default(),
        crate::prefix_cache::StateArm::Dense,
        &Capabilities::default(),
        &sim,
    );
    assert_eq!(outcome, StoreOutcome::Stored);
}

/// I3 at store time, on its own: an endpoint the row does not hold is not a
/// checkpoint, even when the caller offers one (the docs/29 §9 shape one step
/// earlier — the entry would advertise 128 off a row at 256).
#[test]
fn a_store_whose_row_holds_another_span_is_refused() {
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    let p = text(300, 39);
    let slot = table.alloc_slot();
    let gen = table.next_generation();
    sim.prefill(0, 5);
    // The row holds 300; the caller advertises the page-rounded 256, which
    // is a legal span for this prompt but not the one the row captured.
    sim.snapshot(slot, 300, gen);
    table.record(
        &p,
        slot,
        gen,
        Endpoint::Split { consumed: 256 },
        Request::default(),
        crate::prefix_cache::StateArm::Dense,
        &Capabilities::default(),
        &sim,
    );
    assert!(
        table.entries().is_empty(),
        "the store audits the row it is told about"
    );
    // The same call at the span the row really holds is accepted.
    sim.snapshot(slot, 256, gen);
    table.record(
        &p,
        slot,
        gen,
        Endpoint::Split { consumed: 256 },
        Request::default(),
        crate::prefix_cache::StateArm::Dense,
        &Capabilities::default(),
        &sim,
    );
    assert_eq!(table.entries().len(), 1);
}

/// I5 is about writes: a request whose ladder broke before any snapshot
/// touched no row, so it must not invalidate an entry (P3-1).
#[test]
fn an_unwritten_request_does_not_invalidate() {
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::NewestSnapshotOnly);
    let mut sim = sim_backed(64);
    let p = text(300, 37);
    assert!(matches!(cycle(&mut table, &mut sim, &p, 16, true), Err(Refusal::Identity)));
    assert_eq!(table.entries().len(), 1, "under the clearing policy");
    // A later request that fails before its first snapshot.
    let slot = table.alloc_slot();
    let gen = table.next_generation();
    table.record(
        &text(200, 38),
        slot,
        gen,
        Endpoint::Unwritten,
        Request::default(),
        crate::prefix_cache::StateArm::Dense,
        &Capabilities::default(),
        &sim,
    );
    assert_eq!(table.entries().len(), 1, "no write, no invalidation");
    // A closing write into the same row does invalidate.
    sim.snapshot(slot, 200, gen);
    table.record(
        &text(200, 38),
        slot,
        gen,
        Endpoint::Closing { consumed: 200 },
        Request::default(),
        crate::prefix_cache::StateArm::Dense,
        &Capabilities::default(),
        &sim,
    );
    assert!(table.entries().is_empty(), "a snapshot write invalidates");
}

/// End-of-request behaviour: stop/EOS/max_tokens/disconnect all leave
/// the *split* snapshot (taken before any decode) as the row's state, so
/// the store is unaffected by how the answer ended; a request whose
/// ladder failed before any snapshot stores nothing but keeps the ring
/// movement. Disconnect (a `gone` client) is not an error — the request
/// runs to its end offline (the disconnect path, and the batch lane at
/// 2526-2527), so the state is as valid as a completed request's.
#[test]
fn stop_eos_budget_disconnect_do_not_change_what_is_stored() {
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    let p = text(300, 35);
    let slot = table.alloc_slot();
    let gen = table.next_generation();
    sim.prefill(0, 3);
    sim.snapshot(slot, 256, gen);
    table.record(
        &p,
        slot,
        gen,
        Endpoint::Split { consumed: 256 },
        Request::default(),
        crate::prefix_cache::StateArm::Dense,
        &Capabilities::default(),
        &sim,
    );
    assert_eq!(table.entries().len(), 1);
    // A failed request (no snapshot executed) advances the ring only.
    let mut table2 = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let failed_slot = table2.alloc_slot();
    let failed_gen = table2.next_generation();
    table2.record(
        &p,
        failed_slot,
        failed_gen,
        Endpoint::Unwritten,
        Request::default(),
        crate::prefix_cache::StateArm::Dense,
        &Capabilities::default(),
        &sim,
    );
    assert!(table2.entries().is_empty());
}

// ---- ladder fidelity: planned vs executed endpoint -------------------

/// A split request whose replay reached a closing snapshot after the split
/// leaves a row at the prompt's end, not the split, and the entry
/// `remember_prefix` would write advertises a span the row does not hold —
/// the docs/29 shape, on the one path that is supposed to be sound.
///
/// The current `default_ladder_split` no longer plans that trailing close
/// (docs/54 Phase 1), but the model must keep refusing the endpoint when a
/// caller reports one: this fixture pins the store-time audit and the
/// legacy reproduction, so re-adding the trailing snapshot cannot make the
/// entry sound by changing the plan.
#[test]
fn a_trailing_closing_snapshot_makes_the_split_entry_lying() {
    let p = text(300, 41);
    let q = text(320, 41); // the same first 300 tokens
    let usable = 256;
    // Legacy: stores 256 off a row whose last snapshot was at 300.
    let mut legacy = LegacyTable::new(RING.0, RING.1, true, ContinuationMode::Ordinary, PAGE);
    let mut sim = sim_backed(64);
    let slot = legacy.alloc_slot();
    let gen = legacy.next_generation();
    sim.prefill(0, 4);
    sim.snapshot(slot, usable as i64, gen); // the split
    sim.prefill(2, 2); // second chunk + decodes
    // The trailing snapshot declares the last prefill's end
    // (the prefill and snapshot arms), not prompt + decoded.
    sim.snapshot(slot, 300, gen);
    legacy.remember(&p.tokens, slot, false);
    let (len, hit_slot, _, _) = legacy.admit(&q.tokens).expect("byte prefix hits");
    assert_eq!((len, hit_slot), (usable, slot));
    assert_eq!(sim.row(hit_slot), Some((300, gen)), "the row is at the prompt's end");
    assert!(
        matches!(sim.audit_row(hit_slot, len, gen), Err(Refusal::StaleRow { .. })),
        "the restore this entry grants reads a row that holds another span"
    );
    // Sound: the same execution stores nothing.
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim2 = sim_backed(64);
    let end = split_ladder_end(usable, p.tokens.len(), true);
    assert_eq!(end, Endpoint::Closing { consumed: 300 });
    assert!(matches!(
        cycle_to(&mut table, &mut sim2, &p, 16, end),
        Err(Refusal::Identity)
    ));
    assert!(
        table.entries().is_empty(),
        "a closing endpoint is not a prefix checkpoint"
    );
    // And the same request, stopped before the trailing launch, does store.
    let mut ok = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim3 = sim_backed(64);
    let healthy = split_ladder_end(usable, p.tokens.len(), false);
    assert_eq!(healthy, Endpoint::Split { consumed: usable });
    assert!(matches!(
        cycle_to(&mut ok, &mut sim3, &p, 16, healthy),
        Err(Refusal::Identity)
    ));
    assert_eq!(ok.entries().len(), 1, "the healthy execution is storable");
}

// ---- row ownership: a hit does not spend the row it restored ---------

/// I8, exactly what it is worth: on a two-row ring, a hit that let
/// `alloc_slot` hand back the restored row would evict the entry it just
/// used, so the next request misses. Keeping the row disjoint sustains the
/// hit. This is a hit-rate property, not a correctness one — the restore's
/// destination is the live row (the three state-row atoms), so writing the
/// prefix row afterwards aliases nothing a command reads.
#[test]
fn a_two_row_ring_keeps_the_entry_it_restored() {
    let mut table = SoundTable::new(2, 3, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    let p = text(300, 50);
    assert!(matches!(
        cycle(&mut table, &mut sim, &p, 16, true),
        Err(Refusal::Identity)
    ));
    // Three continuations of the same prefix in a row.
    let mut hits = 0;
    for seed in [51u32, 52, 53] {
        let mut next = text(320, seed);
        // All three share p's first 300 tokens; only the suffix differs.
        next.tokens[..300].copy_from_slice(&p.tokens);
        match cycle(&mut table, &mut sim, &next, 16, true) {
            Ok(hit) => {
                hits += 1;
                assert_eq!(hit.prefix_len, 256);
                assert_ne!(hit.prefix_slot, hit.snapshot_slot);
                assert_eq!(hit.prefix_slot, 2, "the entry keeps its row");
            }
            other => panic!("the entry must survive its own hit: {other:?}"),
        }
    }
    assert_eq!(hits, 3, "a 2-row ring sustains hits when the row is not spent");
}

/// The ring wraps onto whichever entry owns the row it returns, and only
/// that entry (docs/54 Phase 2: per-row invalidation is what lets more
/// than the newest prefix survive).
#[test]
fn ring_reuse_evicts_only_the_entry_that_owns_the_row() {
    let mut table = SoundTable::new(2, 3, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    let a = text(300, 43);
    let b = text(300, 44);
    assert!(matches!(cycle(&mut table, &mut sim, &a, 16, true), Err(Refusal::Identity)));
    assert!(matches!(cycle(&mut table, &mut sim, &b, 16, true), Err(Refusal::Identity)));
    assert_eq!(table.entries().len(), 2, "per-row ownership keeps both");
    let slots: Vec<i64> = table.entries().iter().map(|e| e.slot).collect();
    assert_eq!(slots, vec![3, 2], "newest first");
    // The next allocation wraps to row 2 and may only drop that entry.
    assert_eq!(table.alloc_slot(), 2);
    assert_eq!(table.entries().len(), 1);
    assert_eq!(table.entries()[0].slot, 3, "the other row's entry survives");
    assert_eq!(table.entries()[0].identity.tokens, b.tokens[..256]);
}

// ---- identity over the cached span, not over the whole request -------

/// Render identity: identical ids from a different render are a different
/// model input (a request may override `thinking`, the `thinking` override in `request_input`).
#[test]
fn render_identity_divides_identical_bytes() {
    let p = text(300, 45);
    let mut q = text(320, 45);
    q.render = RenderIdentity { style: 0, thinking: true };
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    assert!(matches!(cycle(&mut table, &mut sim, &p, 16, true), Err(Refusal::Identity)));
    assert_eq!(table.entries().len(), 1);
    match table.admit(&q, 16, Path::Single, Request::default(), &Capabilities::default(), &sim) {
        Err(Refusal::Identity) => {}
        other => panic!("a different render must not match on bytes: {other:?}"),
    }
    // The same ids under the same render still hit.
    assert!(table.admit(&text(320, 45), 16, Path::Single, Request::default(), &Capabilities::default(), &sim).is_ok());
}

/// Identity is compared over the cached span. With an image *inside* the
/// span, identical ids and a different digest must refuse (the bytes cannot
/// see the pixels); with a second image *past* the span, the same bytes and
/// the same in-span image must still hit, because the late image cannot
/// change KV that was computed before it.
#[test]
fn an_image_after_the_cached_span_does_not_change_the_identity() {
    let base = text(400, 46);
    let red = img(256, 0x31);
    let cached = with_image(&base, 20, red); // 656 ids, split 640
    let mut table = SoundTable::new(RING.0, RING.1, RowAliasing::PerSlot);
    let mut sim = sim_backed(64);
    assert!(matches!(cycle(&mut table, &mut sim, &cached, 16, true), Err(Refusal::Identity)));
    assert_eq!(table.entries()[0].identity.tokens.len(), 640);
    assert_eq!(table.entries()[0].identity.images.len(), 1);
    // Same ids, same span, different pixels: only the digest can refuse.
    let blue = with_image(&base, 20, img(256, 0x32));
    assert_eq!(blue.tokens, cached.tokens, "fixture premise: the ids are identical");
    match table.admit(&blue, 16, Path::Single, Request::default(), &Capabilities::default(), &sim) {
        Err(Refusal::Identity) => {}
        other => panic!("a different image inside the span must refuse: {other:?}"),
    }
    // The same request plus an image past the span: the cached ids and the
    // cached in-span image are unchanged, so the hit stands.
    let mut late = cached.clone();
    let at = 650;
    let run = 256usize;
    late.tokens.splice(at..at, std::iter::repeat_n(151_665u32, run));
    late.images.push(ImageSpan { start: at, len: run, image: img(256, 0x33) });
    assert_eq!(&late.tokens[..640], &cached.tokens[..640]);
    match table.admit(&late, 16, Path::Single, Request::default(), &Capabilities::default(), &sim) {
        Ok(hit) => assert_eq!(hit.prefix_len, 640),
        other => panic!("an image past the span must not veto the prefix: {other:?}"),
    }
}

#[test]
fn cache_salt_combine_namespace_and_domain_identity() {
    assert_eq!(CacheSalt::from_raw(""), None);
    let a = CacheSalt::from_raw("tenant-a").expect("non-empty salt");
    let a2 = CacheSalt::from_raw("tenant-a").expect("deterministic salt");
    let b = CacheSalt::from_raw("tenant-b").expect("distinct salt");
    assert_eq!(a, a2);
    assert_ne!(a, b);
    assert_eq!(CacheSalt::from_hex(&a.to_hex()), Some(a));
    assert_eq!(CacheSalt::from_hex("short"), None);
    assert_eq!(CacheSalt::from_hex(&"z".repeat(64)), None);

    // Single-source parity: header-only and body-only produce identical salt.
    assert_eq!(CacheSalt::combine(None, None), None);
    assert_eq!(CacheSalt::combine(Some(a), None), Some(a));
    assert_eq!(CacheSalt::combine(None, Some(a)), Some(a));

    // Order-sensitive combination: body salt can sub-partition within header
    // salt but can never escape or collide across outer header salts.
    let ab = CacheSalt::combine(Some(a), Some(b)).expect("combined");
    let ba = CacheSalt::combine(Some(b), Some(a)).expect("combined");
    assert_ne!(ab, a);
    assert_ne!(ab, b);
    assert_ne!(ab, ba);

    // Dual-mode domain is [0; 32] (Class A identity) when unsalted and distinct when salted.
    assert_eq!(CacheSalt::dual_mode_domain(None), [0u8; 32]);
    let dom_a = CacheSalt::dual_mode_domain(Some(a));
    let dom_b = CacheSalt::dual_mode_domain(Some(b));
    assert_ne!(dom_a, [0u8; 32]);
    assert_ne!(dom_b, [0u8; 32]);
    assert_ne!(dom_a, dom_b);

    // Namespace child derivation, parsing, and base membership checks.
    let base_ns = CacheNamespace::new("base-ns");
    let ns_a = CacheNamespace::new(CacheNamespace::with_cache_salt("base-ns", Some(a)));
    let ns_b = CacheNamespace::new(CacheNamespace::with_cache_salt("base-ns", Some(b)));
    assert_eq!(base_ns.cache_salt(), None);
    assert_eq!(ns_a.cache_salt(), Some(a));
    assert_eq!(ns_b.cache_salt(), Some(b));
    assert!(base_ns.belongs_to_base("base-ns"));
    assert!(ns_a.belongs_to_base("base-ns"));
    assert!(!ns_a.belongs_to_base("other-ns"));
    let forged = CacheNamespace::new("base-ns#salt:not-64-hex");
    assert_eq!(forged.cache_salt(), None);
    assert!(!forged.belongs_to_base("base-ns"));

    // PackageIdentity: unsalted digest is unchanged; distinct salts fail on Namespace.
    let prefix = PrefixIdentity {
        tokens: vec![1, 2, 3, 4].into(),
        render: RENDER,
        images: Vec::new(),
        page_tokens: PAGE,
    };
    let make_id = |ns: CacheNamespace| {
        let mut id = PackageIdentity::new(prefix.clone())
            .with_content_id(ContentDigest::new([0x11; 32]));
        id.weights = Some(ContentDigest::new([0x22; 32]));
        id.tokenizer = Some(ContentDigest::new([0x33; 32]));
        id.context = Some(ContextGeometry {
            context_tokens: 4096,
            page_tokens: PAGE,
        });
        id.adapter = AdapterIdentity::Base;
        id.images_unknown = false;
        id.namespace = Some(ns);
        id
    };
    let id_base = make_id(base_ns);
    let id_a = make_id(ns_a);
    let id_b = make_id(ns_b);

    assert_eq!(id_base.cache_salt(), None);
    assert_eq!(id_a.cache_salt(), Some(a));
    assert_ne!(id_base.domain_digest(), id_a.domain_digest());
    assert_ne!(id_a.domain_digest(), id_b.domain_digest());
    assert_eq!(id_a.compare(&id_b), KeyCheck::Miss(KeyField::Namespace));
    assert_eq!(id_a.compare(&id_base), KeyCheck::Miss(KeyField::Namespace));
    assert_eq!(id_a.compare(&id_a), KeyCheck::Match);
}

#[rustfmt::skip]
mod package;
