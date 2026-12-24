//! The `prefix_cache` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::protocol::status_line;
use super::*;
#[test]
fn content_part_images_are_decoded_in_message_order() {
    // A 1x1 RGB PNG; the point is extraction and order, not pixels.
    const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    let url = format!("data:image/png;base64,{PNG}");
    let req = serde_json::json!({
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "image", "image": url}
        ]}]
    });
    assert_eq!(request_image_count(&req), 2);
    let images = request_images(&req, true, 4, false, "/v1/chat/completions")
        .expect("both content-part images decode");
    assert_eq!(images.len(), 2);
    assert!(images
        .iter()
        .all(|(w, h, rgb)| *w == 1 && *h == 1 && rgb.len() == 3));

    // An image_url part without a url is a typed refusal, not an empty image.
    let broken = serde_json::json!({
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {}}
        ]}]
    });
    let err = request_images(&broken, true, 4, false, "/v1/chat/completions")
        .expect_err("a missing url is refused");
    assert!(
        err.downcast_ref::<crate::modality::ModalityRefusal>()
            .is_some_and(|r| r.code == "unsupported_content_part"),
        "{err:#}"
    );
}

/// The silent upload is refused at the audio front end, before
/// `request_audio` can return the `AudioInputs` that `chat_input` needs to
/// plan a ladder. There is therefore no `audio*` graph for this request:
/// the audible control is the same envelope with AC energy and returns the
/// inputs the ladder would use.
#[test]
fn a_silent_upload_is_refused_as_no_speech_before_the_audio_ladder() {
    let cap = audio_capacity(16_000);
    let silent = audio_request(vec![audio_part(&audio_wav(16_000, 16_000, 1), "wav")]);
    let err = request_audio(&silent, Some(&cap)).expect_err("silence must not be staged");
    let message = format!("{err:#}");
    assert!(message.contains("no_speech"), "{message}");
    let lower = message.to_lowercase();
    assert!(
        lower.contains("rms") && lower.contains("floor"),
        "the metric and threshold must be visible: {message}"
    );

    let audible = audio_request(vec![audio_part(
        &audio_wav_pcm(&audible_pcm(16_000), 16_000, 1),
        "wav",
    )]);
    let upload = request_audio(&audible, Some(&cap))
        .expect("audible upload remains admissible")
        .expect("one upload");
    assert!(upload.inputs.num_tokens > 1);

    // The same planner that would receive those inputs inserts the audio
    // tower; the silent request never reaches it. The graph kinds are the
    // numeric contract values (1 init, 4 prefill, 5 decode, 13 audio).
    let graph = |name: &str, kind: u64| ember_core::GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    };
    let pkg = crate::contract_stage::PackageContracts {
        path: std::path::PathBuf::from("/test/audio-gate"),
        model: ember_core::ModelContract {
            version: 1,
            vocabulary: 32,
            vision: Default::default(),
            cache: Default::default(),
            frontend: Default::default(),
            audio: Some(cap.clone()),
            graphs: vec![
                graph("init1", 1),
                graph("prefill64", 4),
                graph("decode1", 5),
                graph("audio64", 13),
            ],
        },
        frontend: Default::default(),
        max_sequence_tokens: 2_048,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    };
    let ladder =
        crate::contract_stage::default_ladder_with_images(&pkg, 3, 8, &[], Some(&upload.inputs))
            .expect("audible ladder");
    assert!(
        ladder.iter().any(|name| name == "audio64"),
        "the audible request plans an audio tower: {ladder:?}"
    );
}

#[test]
fn the_no_speech_refusal_is_a_typed_400_before_any_audio_graph() {
    let cap = audio_capacity(16_000);
    let silent = audio_request(vec![audio_part(&audio_wav(16_000, 16_000, 1), "wav")]);
    let err = request_audio(&silent, Some(&cap)).expect_err("silence must not be staged");
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reject_chat_input(&mut conn, &mut metrics, &err);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
    assert_eq!(body["error"]["code"], "invalid_request", "{body}");
    let message = body["error"]["message"].as_str().expect("a message");
    assert!(message.contains("no_speech"), "{message}");
    assert!(
        message.contains("RMS") && message.contains("floor"),
        "the metric and threshold must be visible: {message}"
    );
    assert_eq!(metrics.errors, 1, "the refusal is counted once");
}

#[test]
fn the_no_speech_floor_is_configurable_at_the_seam() {
    let cap = audio_capacity(16_000);
    let audible = audio_request(vec![audio_part(
        &audio_wav_pcm(&audible_pcm(16_000), 16_000, 1),
        "wav",
    )]);
    assert!(
        request_audio_with_floor(&audible, Some(&cap), 0.0)
            .unwrap()
            .is_some(),
        "0.0 disables the gate for a diagnostic replay"
    );
    assert!(
        request_audio_with_floor(&audible, Some(&cap), 0.2).is_err(),
        "a floor above the clip's RMS refuses speech-like audio too"
    );
    let silent = audio_request(vec![audio_part(&audio_wav(16_000, 16_000, 1), "wav")]);
    assert!(
        request_audio_with_floor(&silent, Some(&cap), 0.0)
            .unwrap()
            .is_some(),
        "the bypass is the explicit 0.0 floor, not silent acceptance"
    );
    assert!(
        request_audio_with_floor(&silent, Some(&cap), -1.0).is_err(),
        "an invalid floor must not silently disable the gate"
    );
}

#[test]
fn a_request_error_message_drops_host_paths() {
    let err = anyhow::anyhow!("reading image /home/someone/private.png");
    assert_eq!(safe_request_message(&err), "invalid request");
    let err = anyhow::anyhow!("image is not valid base64");
    assert_eq!(
        safe_request_message(&err),
        "invalid request: image is not valid base64"
    );
}

/// A complete test boot key at `page_tokens`, with `content` as its
/// package-content digest. Variants change exactly one fact.
pub(crate) fn test_boot(content: u8, page_tokens: u32) -> PrefixBoot {
    PrefixBoot {
        content_id: Some(ContentDigest::new([content; 32])),
        content_origin: Some(ContentOrigin::Declared),
        weights: Some(ContentDigest::new([0x22; 32])),
        tokenizer: Some(ContentDigest::new([0x33; 32])),
        namespace: "test-namespace".to_string(),
        mode: ContinuationMode::Ordinary,
        context: ContextGeometry {
            context_tokens: 4096,
            page_tokens,
        },
        adapter: AdapterIdentity::Base,
        engram: EngramIdentity::Legacy,
        capacity_pages: Some(64),
        page_bytes: 65_536,
    }
}

pub(crate) fn test_render() -> RenderIdentity {
    RenderIdentity {
        style: 0,
        thinking: false,
    }
}

pub(crate) fn identity_for(boot: &PrefixBoot, tokens: &[u32]) -> PackageIdentity {
    boot.key(tokens.to_vec(), test_render())
}

/// The session boundary of a synthetic prompt: these prompts have no
/// rendered assistant header, so every prompt token is a token a replay
/// reproduces and the rule reduces to "last whole page that leaves one
/// token to decode from". Requests rendered by the encoder use the header
/// offset instead (`ChatInput::session_boundary`).
pub(crate) fn synthetic_span(ids_len: usize, page_tokens: usize) -> usize {
    session_prompt_span(ids_len, page_tokens, ids_len)
}

pub(crate) fn cached(tokens: &[u32], slot: i64, base: i64, pages: usize) -> CachedPrefix {
    cached_for(&test_boot(0x11, 16), tokens, slot, base, pages)
}

pub(crate) fn cached_for(
    boot: &PrefixBoot,
    tokens: &[u32],
    slot: i64,
    base: i64,
    pages: usize,
) -> CachedPrefix {
    let key = boot.key(tokens.to_vec(), test_render());
    let chain = std::sync::Arc::new(crate::session_cache::BlockChain::new(
        16,
        key.domain_digest(),
        key.prefix.tokens.as_slice(),
    ));
    CachedPrefix {
        key,
        slot,
        page_base: base,
        pages: Vec::new(),
        lease: None,
        stored_pages: tokens.len().div_ceil(16),
        page_count: pages,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        writer: None,
        seq: slot as u64,
        last_used: slot as u64,
        last_active_ms: 0,
        arm: crate::prefix_cache::StateArm::Dense,
        chain: Some(chain),
        link: None,
    }
}

/// Copy a legacy fixture entry. Production entries own their pages through
/// `lease`; a fixture is legacy-only and must not duplicate a lease.
pub(crate) fn duplicate(entry: &CachedPrefix) -> CachedPrefix {
    assert!(entry.lease.is_none(), "the duplicate helper is legacy-only");
    CachedPrefix {
        key: entry.key.clone(),
        slot: entry.slot,
        page_base: entry.page_base,
        pages: entry.pages.clone(),
        lease: None,
        stored_pages: entry.stored_pages,
        page_count: entry.page_count,
        snapshot_pages: entry.snapshot_pages.clone(),
        in_use: entry.in_use,
        shared_readers: entry.shared_readers,
        row_reuse_inflight: entry.row_reuse_inflight,
        poisoned: entry.poisoned,
        host_origin: entry.host_origin,
        writer: entry.writer,
        seq: entry.seq,
        last_used: entry.last_used,
        last_active_ms: entry.last_active_ms,
        arm: crate::prefix_cache::StateArm::Dense,
        chain: entry.chain.clone(),
        link: entry.link,
    }
}

#[test]
fn pinned_alias_does_not_hide_the_first_parent_from_a_pinned_child() {
    let linked = |slot, parent, token| {
        let mut entry = cached(&[token; 16], slot, 0, 1);
        entry.link = Some(crate::serve::ChainLink {
            parent: Some(parent),
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        });
        entry
    };
    let mut ring = std::collections::VecDeque::from([
        cached(&[1; 16], 10, 0, 1),
        cached(&[2; 16], 20, 0, 1),
        linked(30, 10, 3),
        linked(30, 20, 4),
        linked(40, 30, 5),
        cached(&[6; 16], 50, 0, 1),
    ]);
    let pins = [3, 4]
        .map(|idx| {
            let chain = ring[idx].chain.as_ref().unwrap();
            (chain.domain(), *chain.hashes().last().unwrap())
        })
        .into_iter()
        .collect();
    let ctx = crate::serve::cache::EvictionContext::default().with_pinned_anchors(Some(&pins));
    for _ in 0..2 {
        let blocked = crate::serve::cache::extra_reclaim_blocks(&ring, &ctx, true);
        assert_eq!(blocked.len(), 4);
        assert!([10, 20, 30, 40].iter().all(|s| blocked.contains(s)));
        ring.swap(3, 4);
    }
}

#[test]
fn idle_alias_cannot_evict_a_pinned_or_live_slot() {
    use crate::serve::cache::{idle_victim_index_with, EvictionContext};
    let pool = ember_core::PagePool::new(16);
    for slot in [10, 70_000] {
        let mut ring = std::collections::VecDeque::from([
            cached(&[1; 16], slot, 0, 1),
            cached(&[2; 16], slot, 0, 1),
            cached(&[3; 16], 20, 0, 1),
        ]);
        for e in &mut ring {
            e.lease = Some(pool.lease(1).unwrap());
        }
        let chain = ring[1].chain.as_ref().unwrap();
        let pins =
            std::collections::HashSet::from([(chain.domain(), *chain.hashes().last().unwrap())]);
        for anchor in [true, false] {
            let keys = anchor.then_some(&pins);
            let ctx = EvictionContext::default().with_pinned_anchors(keys);
            for _ in 0..2 {
                assert_eq!(
                    idle_cached_reclaimable_pages_with_pinned_anchors(&ring, keys),
                    1
                );
                assert_eq!(idle_victim_index_with(&ring, 0, &ctx), Some(2));
                ring.swap(0, 1);
            }
            ring[1].in_use = true;
        }
        ring.pop_back();
        assert_eq!(
            idle_victim_index_with(&ring, 0, &EvictionContext::default()),
            None
        );
        ring[1].in_use = false;
        assert_eq!(idle_cached_reclaimable_pages_fast(&ring), 2);
    }
}

#[test]
fn idle_reclaimable_pages_exclude_pinned_anchors_and_their_ancestor_chain() {
    use crate::serve::{CachedPrefix, ChainLink};
    use ember_core::{KvHygiene, PagePool};
    use std::collections::HashSet;

    fn with_parent(
        mut entry: CachedPrefix,
        pool: &PagePool,
        pages: usize,
        parent: Option<i64>,
    ) -> CachedPrefix {
        entry.lease = Some(pool.lease(pages).expect("fixture lease"));
        entry.link = Some(ChainLink {
            parent,
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        });
        entry
    }
    fn pin_key(entry: &CachedPrefix) -> crate::serve::continuations::AnchorPinKey {
        let chain = entry.chain.as_ref().expect("fixture chain");
        (
            chain.domain(),
            *chain.hashes().last().expect("fixture chain tip"),
        )
    }

    let pool = PagePool::with_hygiene(32, KvHygiene::Off);
    let ancestor = with_parent(cached(&[1u32; 16], 10, 0, 1), &pool, 3, None);
    let pinned_mid = with_parent(cached(&[1u32; 32], 11, 0, 2), &pool, 2, Some(10));
    let child = with_parent(cached(&[1u32; 48], 12, 0, 3), &pool, 1, Some(11));
    let sibling = with_parent(cached(&[2u32; 16], 13, 0, 4), &pool, 4, None);
    let mid_key = pin_key(&pinned_mid);
    let ancestor_key = pin_key(&ancestor);
    let mut ring = std::collections::VecDeque::from([ancestor, pinned_mid, child, sibling]);

    // No pins: every idle entry is reclaimable headroom (3 + 2 + 1 + 4 pages).
    assert_eq!(
        idle_cached_reclaimable_pages_with_pinned_anchors(&ring, None),
        10
    );
    assert_eq!(
        idle_cached_reclaimable_pages_with_pinned_anchors(&ring, Some(&HashSet::new())),
        10
    );

    // Pinning the mid anchor protects that entry AND its ancestor chain; the
    // sibling and the pinned entry's own child leaf stay reclaimable.
    let mid_pins = HashSet::from([mid_key]);
    assert_eq!(
        idle_cached_reclaimable_pages_with_pinned_anchors(&ring, Some(&mid_pins)),
        5,
        "ancestor (3) + pinned mid (2) are protected; sibling (4) + child (1) are reclaimable"
    );

    // Pinning the head protects only the head itself; descendants remain
    // peelable leaf-up because the head is not removed by eviction.
    let head_pins = HashSet::from([ancestor_key]);
    assert_eq!(
        idle_cached_reclaimable_pages_with_pinned_anchors(&ring, Some(&head_pins)),
        7
    );

    // in_use and pinned protection share one union: overlapping ancestors are
    // not double-subtracted (mid in_use already protects ancestor + mid).
    ring[1].in_use = true;
    assert_eq!(
        idle_cached_reclaimable_pages_with_pinned_anchors(&ring, None),
        5
    );
    assert_eq!(
        idle_cached_reclaimable_pages_with_pinned_anchors(&ring, Some(&mid_pins)),
        5
    );

    // The fast unpinned path agrees with the old counter.
    ring[1].in_use = false;
    assert_eq!(
        idle_cached_reclaimable_pages_with_pinned_anchors(&ring, None),
        idle_cached_reclaimable_pages_fast(&ring)
    );
}

/// An in-memory device for the strict-clear seams: every byte starts at
/// 0xA5, a memset writes zeroes, and fences are recorded in order.
pub(crate) struct RecordingClear {
    pub(crate) bytes: std::cell::RefCell<std::collections::BTreeMap<u64, u8>>,
    pub(crate) fences: std::cell::RefCell<Vec<u64>>,
}

impl RecordingClear {
    pub(crate) fn over(ranges: &[(u64, u64)]) -> Self {
        let mut bytes = std::collections::BTreeMap::new();
        for &(va, len) in ranges {
            for at in va..va + len {
                bytes.insert(at, 0xA5);
            }
        }
        Self {
            bytes: std::cell::RefCell::new(bytes),
            fences: std::cell::RefCell::new(Vec::new()),
        }
    }

    pub(crate) fn zeroed(&self, va: u64, len: u64) -> bool {
        let bytes = self.bytes.borrow();
        (va..va + len).all(|at| bytes.get(&at) == Some(&0))
    }

    pub(crate) fn untouched(&self, va: u64, len: u64) -> bool {
        let bytes = self.bytes.borrow();
        (va..va + len).all(|at| bytes.get(&at) == Some(&0xA5))
    }
}

impl crate::session::KvClearDevice for RecordingClear {
    fn clear_bytes(&self, va: u64, len: usize) -> anyhow::Result<()> {
        let mut bytes = self.bytes.borrow_mut();
        for at in va..va + len as u64 {
            bytes.insert(at, 0);
        }
        Ok(())
    }

    fn fence_stream(&self, stream: u64) -> anyhow::Result<()> {
        self.fences.borrow_mut().push(stream);
        Ok(())
    }
}

pub(crate) fn two_planes() -> Vec<crate::session::KvPlane> {
    vec![
        crate::session::KvPlane {
            va: 0x1000,
            page_bytes: 16,
            pages: 8,
            ..Default::default()
        },
        crate::session::KvPlane {
            va: 0x2000,
            page_bytes: 32,
            pages: 8,
            ..Default::default()
        },
    ]
}

#[test]
fn a_strict_window_clear_zeroes_only_the_pages_after_the_cached_prefix() {
    let planes = two_planes();
    let device = RecordingClear::over(&[(0x1000, 8 * 16), (0x2000, 8 * 32)]);
    let window: Vec<i32> = (0..4).collect();
    // prefix_len 16 with 16 tokens/page = one whole page owned by the entry.
    let cleared = strict_clear_window_with(&device, 7, &planes, 16, 16, &window).expect("clear");
    assert_eq!(cleared, 3, "ids 1, 2 and 3 are newly owned");
    assert!(
        device.untouched(0x1000, 16),
        "the entry's page survives in K"
    );
    assert!(
        device.untouched(0x2000, 32),
        "the entry's page survives in V"
    );
    for plane in &planes {
        for id in 1..4u64 {
            let at = plane.va + id * plane.page_bytes;
            assert!(
                device.zeroed(at, plane.page_bytes),
                "page {id} at {at:#x} must be zero in every plane"
            );
        }
    }
    assert_eq!(*device.fences.borrow(), vec![7, 0]);
}

#[test]
fn a_strict_span_clear_covers_pages_times_page_bytes_in_every_plane() {
    let planes = two_planes();
    let device = RecordingClear::over(&[(0x1000, 8 * 16), (0x2000, 8 * 32)]);
    let cleared = strict_clear_span_with(&device, 3, &planes, 2, 4).expect("clear");
    assert_eq!(cleared, 4);
    for plane in &planes {
        assert!(
            device.zeroed(plane.va + 2 * plane.page_bytes, 4 * plane.page_bytes),
            "the whole span is zero in every plane"
        );
        assert!(
            device.untouched(plane.va, 2 * plane.page_bytes),
            "pages below the span are untouched"
        );
    }
    assert_eq!(*device.fences.borrow(), vec![3, 0]);
}

#[test]
fn a_released_alias_is_refused_while_an_entry_still_names_it() {
    let planes = two_planes();
    let device = RecordingClear::over(&[(0x1000, 8 * 16), (0x2000, 8 * 32)]);
    let mut named = cached(&[1u32; 48], 9, 0, 4);
    named.snapshot_pages = 1..3;
    let cached_entries = std::collections::VecDeque::from([named]);
    let cleared =
        strict_release_alias_with(&device, 5, &planes, Some(1..3), &cached_entries).expect("skip");
    assert_eq!(cleared, 0);
    assert!(device.fences.borrow().is_empty(), "no device work");
    assert!(device.untouched(0x1000, 8 * 16));

    let cleared = strict_release_alias_with(
        &device,
        5,
        &planes,
        Some(1..3),
        &std::collections::VecDeque::new(),
    )
    .expect("clear");
    assert_eq!(cleared, 2);
    for plane in &planes {
        assert!(device.zeroed(plane.va + plane.page_bytes, 2 * plane.page_bytes));
    }
    assert_eq!(*device.fences.borrow(), vec![5, 0]);
}

/// A released row can be the only place an entry's checkpoint state lives
/// even when the entry's stored **prefix** sits elsewhere. The strict
/// release clear must ask what the entry *names* (stored prefix **or**
/// snapshot state), not only where its prefix pages are: zeroing a state
/// row an entry still relies on destroys the bytes its next restore reads.
#[test]
fn a_released_alias_stays_while_an_entry_names_it_as_state() {
    let planes = two_planes();
    let device = RecordingClear::over(&[(0x1000, 8 * 16), (0x2000, 8 * 32)]);
    // Stored prefix pages 0..3; checkpoint state in the disjoint row 5..7.
    let mut named = cached(&[1u32; 48], 9, 0, 4);
    named.snapshot_pages = 5..7;
    let cached_entries = std::collections::VecDeque::from([named]);
    let cleared =
        strict_release_alias_with(&device, 5, &planes, Some(5..7), &cached_entries).expect("skip");
    assert_eq!(cleared, 0, "the entry's state row is not released");
    assert!(device.fences.borrow().is_empty(), "no device work");
    assert!(
        device.untouched(0x1000, 8 * 16),
        "the checkpoint bytes survive"
    );

    // The control: with no entry naming the row, the same alias is cleared.
    let cleared = strict_release_alias_with(
        &device,
        5,
        &planes,
        Some(5..7),
        &std::collections::VecDeque::new(),
    )
    .expect("clear");
    assert_eq!(cleared, 2);
    assert_eq!(*device.fences.borrow(), vec![5, 0]);
}

#[test]
fn released_entry_pages_drop_ids_a_surviving_entry_still_owns() {
    let first = cached(&[1u32; 48], 9, 0, 4);
    let mut second = cached(&[1u32; 16], 10, 2, 4);
    second.snapshot_pages = 2..4;
    let live = std::collections::VecDeque::from([second]);
    let (prefix, alias) = released_entry_pages(&first, &live);
    assert_eq!(prefix, vec![0, 1], "page 2 is owned by the survivor");
    assert!(alias.is_empty(), "the survivor aliases pages 2..4");

    let (prefix, alias) = released_entry_pages(&first, &std::collections::VecDeque::new());
    assert_eq!(prefix, vec![0, 1, 2]);
    assert!(alias.is_empty());
}

#[test]
fn released_entry_pages_with_resident_index_matches_linear_oracle() {
    let reference = |entry: &CachedPrefix,
                     live: &std::collections::VecDeque<CachedPrefix>|
     -> (Vec<i32>, Vec<i32>) {
        let mut prefix = std::collections::BTreeSet::new();
        if entry.pages.is_empty() {
            let lo = entry.page_base.max(0);
            let hi = entry
                .page_base
                .saturating_add(entry.stored_pages as i64)
                .max(lo);
            for page in lo..hi {
                if let Ok(page) = i32::try_from(page) {
                    prefix.insert(page);
                }
            }
        } else {
            prefix.extend(entry.pages.iter().copied());
        }
        let named = |id: i32| {
            let id_u32 = id as u32;
            live.iter().any(|other| {
                other.owns_page(i64::from(id)) || other.snapshot_pages.contains(&id_u32)
            })
        };
        prefix.retain(|id| !named(*id));
        let alias = entry
            .snapshot_pages
            .clone()
            .map(|p| p as i32)
            .filter(|id| !named(*id))
            .collect();
        (prefix.into_iter().collect(), alias)
    };

    // Mix pooled (including negative + huge sparse-fallback ids), legacy ranges
    // (overlapping spans that coalesce), and snapshot aliases.
    for sparse_high in [false, true] {
        let mut live = std::collections::VecDeque::new();
        let mut pooled_surv = cached(&[1u32; 48], 1, 0, 4);
        pooled_surv.pages = if sparse_high {
            vec![10, 20, -3, i32::MAX - 2]
        } else {
            vec![10, 20, -3, 128]
        };
        pooled_surv.snapshot_pages = 50..54;
        live.push_back(pooled_surv);

        let mut legacy_a = cached(&[2u32; 64], 2, 100, 4);
        legacy_a.snapshot_pages = 52..56;
        live.push_back(legacy_a);

        let legacy_b = cached(&[3u32; 64], 3, 102, 4);
        live.push_back(legacy_b);

        let resident = ResidentOwnedPages::build(&live);

        let mut evicted_pooled = cached(&[4u32; 48], 9, 0, 4);
        evicted_pooled.pages = vec![
            105,
            10,
            -3,
            -2,
            10,
            51,
            55,
            56,
            100,
            104,
            if sparse_high { i32::MAX - 2 } else { 128 },
            if sparse_high { i32::MAX - 1 } else { 129 },
        ];
        evicted_pooled.snapshot_pages = 49..58;

        let mut evicted_legacy = cached(&[5u32; 128], 10, 99, 4);
        evicted_legacy.snapshot_pages = 19..22;

        for evicted in [&evicted_pooled, &evicted_legacy] {
            let expected = reference(evicted, &live);
            assert_eq!(released_entry_pages(evicted, &live), expected);
            assert_eq!(released_entry_pages_with(evicted, &resident), expected);
        }
    }
}

#[test]
fn a_released_cache_entry_zeroes_its_prefix_and_alias_on_the_device() {
    let planes = two_planes();
    let device = RecordingClear::over(&[(0x1000, 8 * 16), (0x2000, 8 * 32)]);
    let mut entry = cached(&[1u32; 48], 9, 0, 4);
    entry.snapshot_pages = 6..8;
    let (prefix, alias, ids, failed) = clear_released_entry_with(
        &device,
        11,
        &planes,
        &entry,
        &std::collections::VecDeque::new(),
    )
    .expect("release clear");
    assert_eq!((prefix, alias, failed), (3, 2, false));
    assert_eq!(ids, vec![0, 1, 2, 6, 7]);
    for plane in &planes {
        for id in [0u64, 1, 2] {
            assert!(
                device.zeroed(plane.va + id * plane.page_bytes, plane.page_bytes),
                "prefix page {id} must be zero"
            );
        }
        for id in [6u64, 7] {
            assert!(
                device.zeroed(plane.va + id * plane.page_bytes, plane.page_bytes),
                "alias page {id} must be zero"
            );
        }
        assert!(
            device.untouched(plane.va + 3 * plane.page_bytes, 3 * plane.page_bytes),
            "pages between the prefix and alias stay untouched"
        );
    }
}

/// B4.1: the same-slot insertion invalidates the previous owner and pushes
/// a new entry that owns the same snapshot row. Claiming the row before the
/// release clear is what keeps that clear from zeroing the new request's
/// freshly written state. This drives `prefix_store` itself, so a future
/// reordering of the claim and the release clear fails here.
#[test]
fn a_same_slot_store_claims_the_snapshot_alias_before_release_clears_it() {
    let planes = two_planes();
    let device = Rc::new(RecordingClear::over(&[(0x1000, 8 * 16), (0x2000, 8 * 32)]));
    let mut serving = replay_serving(false, &[], false);
    serving.prefix_cache = true;
    serving.prefix_boot = Some(test_boot(0x11, 16));
    serving.slot_hi = 9;
    serving.snapshot_row_lo = 9;
    serving.snapshot_pages = std::iter::once(1..3).collect();
    serving.hygiene = KvHygiene::Strict;
    serving.kv_planes = planes.clone();
    serving.clear_probe = Some(device.clone());
    let mut previous = cached(&[1u32; 48], 9, 4, 4);
    previous.snapshot_pages = 1..3;
    serving.cached.push_back(previous);

    assert!(
        serving.prefix_store(
            &[2u32; 48],
            48,
            48,
            false,
            9,
            7,
            &[],
            None,
            4,
            crate::prefix_cache::StateArm::Dense,
            &[],
            false
        ),
        "the same-slot store succeeds"
    );
    assert_eq!(serving.cached.len(), 1, "the old entry is released");
    assert_eq!(serving.cached[0].slot, 9);
    assert_eq!(
        serving.cached[0].snapshot_pages,
        1..3,
        "the new entry owns the snapshot row"
    );
    assert_eq!(
        serving.pages_cleared_on_reuse, 3,
        "only the released prefix pages are cleared"
    );
    for plane in &planes {
        for id in [4u64, 5, 6] {
            assert!(device.zeroed(plane.va + id * plane.page_bytes, plane.page_bytes));
        }
        for id in [1u64, 2] {
            assert!(
                device.untouched(plane.va + id * plane.page_bytes, plane.page_bytes),
                "the new request's snapshot row must survive the release clear"
            );
        }
    }
}

/// B4.2: the abort path releases a lane through the same body a finished
/// lane uses, so its lease pages and its static suffix are zeroed before the
/// lease returns.
#[test]
fn a_released_lane_zeroes_its_pooled_lease_and_static_suffix() {
    let planes = two_planes();
    let device = RecordingClear::over(&[(0x1000, 8 * 16), (0x2000, 8 * 32)]);
    let pool = PagePool::with_hygiene(8, KvHygiene::Strict);
    let first = pool.lease(3).expect("three of seven pages");
    let ids: Vec<i32> = first.pages().iter().map(|page| *page as i32).collect();
    drop(first);
    let lease = pool.lease(3).expect("the same pages are reused");
    assert_eq!(
        lease.clear_list(),
        ids.iter().map(|id| *id as u64).collect::<Vec<_>>()
    );
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.pages = ids.clone();
    lane.pool_lease = Some(lease);
    let mut cleared = 0;
    release_lane_pages_with(
        &device,
        4,
        &planes,
        Some(&pool),
        16,
        &mut cleared,
        &mut lane,
    );
    assert_eq!(cleared, 3);
    assert_eq!(pool.stats().pages_cleared_on_reuse, 3);
    assert!(lane.pool_lease.is_none(), "release takes the lease");
    for plane in &planes {
        for id in &ids {
            assert!(device.zeroed(plane.va + *id as u64 * plane.page_bytes, plane.page_bytes));
        }
    }

    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.resume.prefix_len = 16;
    lane.pages = vec![0, 1, 2];
    let mut cleared = 0;
    release_lane_pages_with(&device, 5, &planes, None, 16, &mut cleared, &mut lane);
    assert_eq!(cleared, 2, "the restored prefix page is not cleared");
    for plane in &planes {
        assert!(device.zeroed(plane.va + plane.page_bytes, 2 * plane.page_bytes));
        assert!(
            device.untouched(plane.va, plane.page_bytes),
            "the inherited prefix page survives"
        );
    }
}

/// B4.2: every `finish_lane` exit, including a per-lane failure and a
/// client cancellation, runs the release wrapper. A failed lane's pooled
/// lease and a gone lane's static suffix are zeroed before the lease drops,
/// not only on the successful completion path.
#[test]
fn every_finish_lane_exit_clears_the_lane_pages() {
    let planes = two_planes();
    let device = Rc::new(RecordingClear::over(&[(0x1000, 8 * 16), (0x2000, 8 * 32)]));
    let pool = PagePool::with_hygiene(8, KvHygiene::Strict);
    let mut serving = replay_serving(false, &[], false);
    serving.hygiene = KvHygiene::Strict;
    serving.kv_planes = planes.clone();
    serving.kv_pool = Some(pool);
    serving.clear_probe = Some(device.clone());

    let first = serving
        .kv_pool
        .as_ref()
        .expect("the pool")
        .lease(3)
        .expect("three of seven pages");
    let ids: Vec<i32> = first.pages().iter().map(|page| *page as i32).collect();
    drop(first);
    let lease = serving
        .kv_pool
        .as_ref()
        .expect("the pool")
        .lease(3)
        .expect("the same pages are reused");
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.pages = ids.clone();
    lane.pool_lease = Some(lease);
    lane.failure = Some(anyhow::anyhow!("a per-lane failure"));
    let mut first_error = None;
    assert!(
        serving.finish_lane(lane, &mut first_error).is_none(),
        "no pending world fact"
    );
    assert!(first_error.is_some(), "the failure is reported");
    assert_eq!(
        serving.pages_cleared_on_reuse, 3,
        "the failed lane's pooled lease is cleared"
    );
    for plane in &planes {
        for id in &ids {
            assert!(device.zeroed(plane.va + *id as u64 * plane.page_bytes, plane.page_bytes));
        }
    }

    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.resume.prefix_len = 16;
    lane.pages = vec![0, 4, 5];
    lane.gone = true;
    assert!(
        serving.finish_lane(lane, &mut first_error).is_none(),
        "no pending world fact"
    );
    assert_eq!(
        serving.pages_cleared_on_reuse, 5,
        "the cancelled lane's static suffix is cleared too"
    );
    for plane in &planes {
        assert!(
            device.zeroed(plane.va + 4 * plane.page_bytes, 2 * plane.page_bytes),
            "the owned suffix is zero"
        );
        assert!(
            device.untouched(plane.va, plane.page_bytes),
            "the inherited prefix page survives"
        );
    }
}

#[test]
fn hygiene_metrics_distinguish_off_from_a_selected_mode() {
    let off = metrics_body_serving(
        &Metrics::default(),
        None,
        None,
        HygieneCounters::default(),
        EngramResidentCounters::default(),
    );
    assert!(!off.contains("ember_kv_pages_cleared_total"), "{off}");

    let strict = HygieneCounters {
        active: true,
        pages_cleared_on_reuse: 7,
        alias_pages_cleared: 2,
        reserved_pages: 1,
    };
    let body = metrics_body_serving(
        &Metrics::default(),
        None,
        None,
        strict,
        EngramResidentCounters::default(),
    );
    assert!(body.contains("ember_kv_pages_cleared_total 7"), "{body}");
    assert!(
        body.contains("ember_kv_alias_pages_cleared_total 2"),
        "{body}"
    );
    assert!(body.contains("ember_kv_reserved_pages 1"), "{body}");
    let json = metrics_json_serving(
        &Metrics::default(),
        None,
        None,
        strict,
        EngramResidentCounters::default(),
    );
    assert_eq!(json["ember_kv_pages_cleared_total"], 7);
}

/// The residency series exist only for an installed plan, and a running
/// pass reports the same numbers in both formats. The gate is the point:
/// an Engram-less or static boot must not imply a pass that never existed.
#[test]
fn engram_resident_series_are_gated_and_carry_the_pass() {
    let quiet = metrics_body(&Metrics::default());
    assert!(!quiet.contains("ember_engram_resident_"), "{quiet}");
    assert!(!quiet.contains("ember_engram_warm"), "{quiet}");
    let quiet_json = metrics_json(&Metrics::default(), None);
    assert!(quiet_json.get("ember_engram_resident_bytes").is_none());
    assert!(quiet_json.get("ember_engram_warm{state=\"off\"}").is_none());

    let running = EngramResidentCounters {
        active: true,
        state: "running",
        total_bytes: 8 << 30,
        warmed_bytes: 3 << 30,
        resident_bytes: 2 << 30,
        locked_bytes: 1 << 30,
        ..EngramResidentCounters::default()
    };
    let body = metrics_body_serving(
        &Metrics::default(),
        None,
        None,
        HygieneCounters::default(),
        running,
    );
    for line in [
        "ember_engram_resident_bytes 2147483648",
        "ember_engram_resident_fraction 0.250000",
        "ember_engram_resident_total_bytes 8589934592",
        "ember_engram_resident_warmed_bytes_total 3221225472",
        "ember_engram_resident_locked_bytes 1073741824",
        "ember_engram_resident_done 0",
        "ember_engram_resident_state{state=\"running\"} 1",
        "ember_engram_warm{state=\"warming\"} 1",
    ] {
        assert!(
            body.contains(&format!("\n{line}\n")),
            "missing {line}:\n{body}"
        );
    }

    let json = metrics_json_serving(
        &Metrics::default(),
        None,
        None,
        HygieneCounters::default(),
        running,
    );
    assert_eq!(json["ember_engram_resident_bytes"], 2u64 << 30);
    assert_eq!(json["ember_engram_resident_fraction"], 0.25);
    assert_eq!(json["ember_engram_resident_total_bytes"], 8u64 << 30);
    assert_eq!(json["ember_engram_resident_warmed_bytes_total"], 3u64 << 30);
    assert_eq!(json["ember_engram_resident_locked_bytes"], 1u64 << 30);
    assert_eq!(json["ember_engram_resident_done"], 0);
    assert_eq!(json["ember_engram_resident_state{state=\"running\"}"], 1);
    assert_eq!(json["ember_engram_warm{state=\"warming\"}"], 1);

    let done = EngramResidentCounters {
        state: "done",
        ..running
    };
    let body = metrics_body_serving(
        &Metrics::default(),
        None,
        None,
        HygieneCounters::default(),
        done,
    );
    assert!(body.contains("\nember_engram_resident_done 1\n"), "{body}");
    assert!(
        body.contains("\nember_engram_warm{state=\"done\"} 1\n"),
        "{body}"
    );
}

/// A skipped warm says why it is not warming, and an inactive install
/// renders nothing at all. The skip token is the stable `/metrics` name,
/// so the mapping is pinned here rather than taken on trust.
#[test]
fn a_skipped_warm_reports_why() {
    for (reason, token) in [
        ("direct", "skipped-direct"),
        ("memory", "skipped-memory"),
        ("spawn-failed", "skipped-spawn-failed"),
        ("no-tables", "skipped-no-tables"),
        ("a-typo", "skipped-no-tables"),
    ] {
        let counters = crate::engram_resident::view(&crate::engram_resident::Installed {
            passes: Vec::new(),
            skipped: Some(reason),
            active: true,
        });
        assert!(counters.active, "{reason}");
        assert_eq!(counters.state, token, "{reason}");
        assert_eq!(counters.total_bytes, 0, "{reason}");
        let body = metrics_body_serving(
            &Metrics::default(),
            None,
            None,
            HygieneCounters::default(),
            counters,
        );
        assert!(
            body.contains(&format!(
                "\nember_engram_resident_state{{state=\"{token}\"}} 1\n"
            )),
            "missing {token}:\n{body}"
        );
        assert!(
            body.contains("\nember_engram_warm{state=\"off\"} 1\n"),
            "a skipped warm is off on /health:\n{body}"
        );
    }
    let inactive = crate::engram_resident::view(&crate::engram_resident::Installed {
        passes: Vec::new(),
        skipped: None,
        active: false,
    });
    assert_eq!(inactive, EngramResidentCounters::default());
    let body = metrics_body_serving(
        &Metrics::default(),
        None,
        None,
        HygieneCounters::default(),
        inactive,
    );
    assert!(!body.contains("ember_engram_resident_"), "{body}");
    assert!(!body.contains("ember_engram_warm"), "{body}");
}

/// Legacy insert: no pooled page ids and no lease.
#[allow(clippy::too_many_arguments)]
pub(crate) fn insert_prefix_legacy(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    page_tokens: usize,
    capacity_pages: Option<u64>,
    key: PackageIdentity,
    slot: i64,
    page_base: i64,
    page_count: usize,
    next_seq: &mut u64,
    hook: &mut ServingPrefixHook,
) -> StoreOutcome {
    insert_prefix(
        cached,
        page_tokens,
        capacity_pages,
        key,
        slot,
        page_base,
        Vec::new(),
        None,
        page_count,
        next_seq,
        hook,
    )
}

#[test]
fn a_pooled_restore_composes_a_non_contiguous_page_table() {
    let pool = ember_core::PagePool::new(64);
    // Leave holes: own ids 0..8 as single-page leases, keep the evens and
    // return the odds, so the next first-fit lease is 1,3,5,7 rather than
    // a contiguous run.
    let mut all = pool.lease(8).expect("eight pages");
    let mut singles: Vec<ember_core::PageLease> = Vec::new();
    for _ in 0..8 {
        singles.push(all.split_prefix(1).expect("one page"));
    }
    let held: Vec<ember_core::PageLease> = singles
        .into_iter()
        .enumerate()
        .filter_map(|(index, lease)| (index % 2 == 0).then_some(lease))
        .collect();
    assert_eq!(held.len(), 4);
    let page_tokens = 16;
    let mut store_lease = pool.lease(4).expect("four fragmented pages");
    let prefix_pages: Vec<i32> = store_lease
        .pages()
        .iter()
        .map(|page| *page as i32)
        .collect();
    assert!(
        prefix_pages.windows(2).any(|pair| pair[1] != pair[0] + 1),
        "the held evens must make the prefix non-contiguous: {prefix_pages:?}"
    );
    let entry_lease = store_lease.split_prefix(4).expect("entry owns the prefix");
    assert_eq!(entry_lease.pages().len(), 4);
    assert!(
        store_lease.is_empty(),
        "the storing request had only its prefix"
    );

    let tokens = vec![7u32; 64];
    let mut entry = cached(&tokens, 9, 0, 12);
    entry.pages = prefix_pages.clone();
    entry.stored_pages = 4;
    entry.lease = Some(entry_lease);
    let total = 9;
    let request_lease = pool.lease(total - 4).expect("the hit's suffix");
    let admission_ids: Vec<i32> = request_lease
        .pages()
        .iter()
        .map(|page| *page as i32)
        .collect();
    let admission = KvPoolAdmission {
        ids: admission_ids,
        lease: request_lease,
    };
    let resume = crate::contract_stage::Resume {
        prefix_len: 64,
        prefix_slot: 9,
        snapshot_slot: 17,
        generation: 2,
        page_base: i64::from(prefix_pages[0]),
    };
    let window = restore_destination(
        &entry,
        100,
        32,
        page_tokens,
        Some(64),
        crate::serve::PrefixExact::Off,
    )
    .expect("a pooled entry is a hit without base arithmetic");
    assert_eq!(window.restored_pages, 4);
    assert_eq!(window.total_pages, total);
    assert_eq!(window.page_base, i64::from(prefix_pages[0]));

    let (pages, suffix) = compose_pool_window(page_tokens, &resume, &entry.pages, admission)
        .expect("the composed table");
    assert_eq!(pages.len(), total, "prefix + suffix page count");
    assert_eq!(&pages[..4], prefix_pages.as_slice());
    assert_eq!(suffix.len(), total - 4);
    assert!(
        pages.windows(2).any(|pair| pair[1] != pair[0] + 1),
        "the staged positions stay non-contiguous: {pages:?}"
    );
    let staged = crate::contract_stage::validated_page_window(
        page_tokens as u32,
        100,
        32,
        resume.page_base,
        Some(64),
        &pages,
    )
    .expect("a composed pooled window is a valid staging list");
    assert_eq!(staged, pages);
    assert_eq!(
        pool.in_use(),
        held.len() + entry.pages.len() + suffix.len(),
        "held + entry + suffix, and every id still uniquely owned"
    );
}

/// Review 178 blocking 2, second half: staging trusts neither admission's
/// `pages` nor `resume` alone. A stale hit-to-miss repair leaves the
/// composed hit list behind; if that list reached the device, the lane would
/// prefill over a cached entry's prefix and later store ids that disagree
/// with its suffix-only lease.
#[test]
fn a_pooled_miss_must_stage_exactly_its_own_lease() {
    let pool = ember_core::PagePool::new(16);
    let lease = pool.lease(3).expect("three suffix pages");
    let suffix: Vec<i32> = lease.pages().iter().map(|page| *page as i32).collect();
    let miss = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: 8,
        generation: 2,
        page_base: 0,
    };
    assert!(
        verify_pooled_stage(16, &miss, &[], &suffix, &lease).is_ok(),
        "a miss stages exactly its lease"
    );

    let stale = [vec![0, 1], suffix.clone()].concat();
    let err = verify_pooled_stage(16, &miss, &[], &stale, &lease)
        .expect_err("a repaired miss may not stage the old composed hit list");
    assert!(err.to_string().contains("staged"), "{err}");

    let hit = crate::contract_stage::Resume {
        prefix_len: 32,
        prefix_slot: 9,
        snapshot_slot: 9,
        generation: 3,
        page_base: 0,
    };
    let prefix = vec![0, 1];
    let composed = [prefix.clone(), suffix.clone()].concat();
    assert!(
        verify_pooled_stage(16, &hit, &prefix, &composed, &lease).is_ok(),
        "a hit stages the source's ids followed by the same lease"
    );
    assert!(
        verify_pooled_stage(16, &hit, &[0, 2], &composed, &lease).is_err(),
        "the prefix half must be the source entry's exact ids"
    );
    assert!(
        verify_pooled_stage(16, &hit, &[], &composed, &lease).is_err(),
        "a hit whose source row vanished cannot validate a stale list"
    );
}

#[test]
fn a_pinned_pooled_prefix_is_never_a_capacity_victim() {
    let pool = ember_core::PagePool::new(32);
    let boot = test_boot(0x11, 16);
    let mut seq = 0u64;
    let mut hook = ServingPrefixHook::new();
    let mut entries = std::collections::VecDeque::new();
    let tokens = vec![5u32; 32];

    let mut first_lease = pool.lease(2).expect("two pages");
    let first_ids: Vec<i32> = first_lease.pages().iter().map(|p| *p as i32).collect();
    assert_eq!(
        insert_prefix(
            &mut entries,
            16,
            Some(2),
            identity_for(&boot, &tokens),
            9,
            i64::from(first_ids[0]),
            first_ids.clone(),
            Some(&mut first_lease),
            2,
            &mut seq,
            &mut hook,
        ),
        StoreOutcome::Stored
    );
    assert!(first_lease.is_empty(), "the entry took the whole prefix");
    entries[0].in_use = true;
    let pinned_pages = first_ids.len();

    // Capacity is two pages and the only resident entry is pinned: there is
    // no legal victim, so the store is refused rather than stealing it.
    let mut second_lease = pool.lease(2).expect("another two pages");
    let second_ids: Vec<i32> = second_lease.pages().iter().map(|p| *p as i32).collect();
    let outcome = insert_prefix(
        &mut entries,
        16,
        Some(2),
        identity_for(&boot, &[6u32; 32]),
        10,
        i64::from(second_ids[0]),
        second_ids,
        Some(&mut second_lease),
        2,
        &mut seq,
        &mut hook,
    );
    assert!(matches!(
        outcome,
        StoreOutcome::Rejected(crate::prefix_cache::CacheError::PinDuringEviction { .. })
    ));
    assert_eq!(entries.len(), 1, "the pinned entry survived");
    assert_eq!(entries[0].slot, 9);
    assert!(entries[0].in_use);
    assert!(
        pool.in_use() >= pinned_pages + second_lease.len(),
        "the pinned entry's lease and the refused request's lease are both accounted"
    );

    // Unpinned, the next store may choose it; eviction drops its lease.
    entries[0].in_use = false;
    let mut third_lease = pool.lease(2).expect("the refused lease is still held");
    let third_ids: Vec<i32> = third_lease.pages().iter().map(|p| *p as i32).collect();
    assert_eq!(
        insert_prefix(
            &mut entries,
            16,
            Some(2),
            identity_for(&boot, &[7u32; 32]),
            11,
            i64::from(third_ids[0]),
            third_ids,
            Some(&mut third_lease),
            2,
            &mut seq,
            &mut hook,
        ),
        StoreOutcome::Stored
    );
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].slot, 11, "LRU evicted the unpinned entry");
    assert_eq!(hook.metrics().evictions, 1);
}

#[test]
fn a_failed_restore_unpins_and_keeps_the_entries_lease() {
    let pool = ember_core::PagePool::new(16);
    let boot = test_boot(0x11, 16);
    let mut seq = 0u64;
    let mut hook = ServingPrefixHook::new();
    let mut entries = std::collections::VecDeque::new();
    let mut lease = pool.lease(2).expect("two pages");
    let ids: Vec<i32> = lease.pages().iter().map(|p| *p as i32).collect();
    assert_eq!(
        insert_prefix(
            &mut entries,
            16,
            Some(8),
            identity_for(&boot, &[3u32; 32]),
            9,
            i64::from(ids[0]),
            ids,
            Some(&mut lease),
            2,
            &mut seq,
            &mut hook,
        ),
        StoreOutcome::Stored
    );
    entries[0].in_use = true; // a hit pinned its source
    assert_eq!(pool.in_use(), 2);
    // The restore fails before staging: the caller abandons the hit.
    unpin_prefix(&mut entries, 9);
    assert!(!entries[0].in_use);
    assert_eq!(pool.in_use(), 2, "the entry still owns its prefix bytes");
    entries.clear(); // a later eviction/invalidation
    assert_eq!(
        pool.in_use(),
        0,
        "dropping the entry returns its lease exactly once"
    );
    assert_eq!(pool.free_pages(), pool.capacity());
}

#[test]
fn every_pooled_store_refusal_returns_the_request_lease() {
    let pool = ember_core::PagePool::new(16);
    let boot = test_boot(0x11, 16);
    let mut seq = 0u64;
    let mut hook = ServingPrefixHook::new();
    let mut entries = std::collections::VecDeque::new();

    // A lease shorter than the advertised prefix: typed and unchanged.
    let mut short = pool.lease(2).expect("two pages");
    let ids: Vec<i32> = short.pages().iter().map(|p| *p as i32).collect();
    let outcome = insert_prefix(
        &mut entries,
        16,
        Some(16),
        identity_for(&boot, &[1u32; 48]),
        9,
        i64::from(ids[0]),
        vec![ids[0], ids[1], 99],
        Some(&mut short),
        8,
        &mut seq,
        &mut hook,
    );
    assert_eq!(
        outcome,
        StoreOutcome::Rejected(crate::prefix_cache::CacheError::LeaseTooShort {
            wanted: 3,
            got: 2
        })
    );
    assert_eq!(short.len(), 2, "a refused store moved no id");
    assert_eq!(pool.in_use(), 2);

    // An entry larger than the whole capacity is refused before any split.
    let mut large = pool.lease(4).expect("four pages");
    let ids: Vec<i32> = large.pages().iter().map(|p| *p as i32).collect();
    let outcome = insert_prefix(
        &mut entries,
        16,
        Some(1),
        identity_for(&boot, &[2u32; 64]),
        10,
        i64::from(ids[0]),
        ids,
        Some(&mut large),
        8,
        &mut seq,
        &mut hook,
    );
    assert!(matches!(
        outcome,
        StoreOutcome::Rejected(crate::prefix_cache::CacheError::EntryTooLarge { .. })
    ));
    assert_eq!(large.len(), 4, "refusal left the request lease whole");
    assert!(entries.is_empty());
    assert_eq!(pool.in_use(), 6);

    // A composition refusal drops the fresh admission lease (no leak).
    let before = pool.in_use();
    let admission = KvPoolAdmission {
        ids: Vec::new(),
        lease: pool.lease(3).expect("three pages"),
    };
    let resume = crate::contract_stage::Resume {
        prefix_len: 32,
        prefix_slot: 9,
        snapshot_slot: 17,
        generation: 1,
        page_base: 0,
    };
    assert!(compose_pool_window(16, &resume, &[], admission).is_err());
    assert_eq!(pool.in_use(), before, "the failed hit returned its lease");

    // Dropping the request leases returns every page.
    drop(short);
    drop(large);
    assert_eq!(pool.in_use(), 0);
    assert_eq!(pool.free_pages(), pool.capacity());
}

/// Review 178 blocking 2, third half: an entry may only keep ids its lease
/// actually owns, and they must be the lease's leading ids. Without this a
/// repaired lane could insert `pages = old_prefix_ids` backed by a suffix
/// lease, leaving the entry and its lease claiming different bytes.
#[test]
fn a_pooled_store_rejects_ids_that_are_not_the_lease_prefix() {
    let pool = ember_core::PagePool::new(16);
    let boot = test_boot(0x11, 16);
    let mut seq = 0u64;
    let mut hook = ServingPrefixHook::new();
    let mut entries = std::collections::VecDeque::new();
    let mut lease = pool.lease(4).expect("four pages");
    let ids: Vec<i32> = lease.pages().iter().map(|page| *page as i32).collect();

    let mut permuted = ids.clone();
    permuted.rotate_left(1);
    let outcome = insert_prefix(
        &mut entries,
        16,
        Some(16),
        identity_for(&boot, &[1u32; 64]),
        9,
        i64::from(permuted[0]),
        permuted,
        Some(&mut lease),
        4,
        &mut seq,
        &mut hook,
    );
    assert_eq!(
        outcome,
        StoreOutcome::Rejected(crate::prefix_cache::CacheError::LeaseMismatch { pages: 4 }),
        "a list that is not the lease's prefix must not become an entry"
    );
    assert!(entries.is_empty());
    assert_eq!(lease.len(), 4, "a refused store moved no id");
    assert_eq!(pool.in_use(), 4);

    // The leading ids are accepted, and the split entry owns exactly the
    // ids it names.
    let prefix = ids[..2].to_vec();
    assert_eq!(
        insert_prefix(
            &mut entries,
            16,
            Some(16),
            identity_for(&boot, &[2u32; 32]),
            10,
            i64::from(prefix[0]),
            prefix.clone(),
            Some(&mut lease),
            4,
            &mut seq,
            &mut hook,
        ),
        StoreOutcome::Stored
    );
    assert_eq!(entries[0].pages, prefix);
    assert_eq!(
        entries[0]
            .lease
            .as_ref()
            .expect("the entry owns its prefix lease")
            .pages(),
        prefix
            .iter()
            .map(|page| u64::from(*page as u32))
            .collect::<Vec<_>>()
    );
    assert_eq!(lease.len(), 2, "the request kept its answer tail");
    drop(entries);
    drop(lease);
    assert_eq!(pool.in_use(), 0);
}

#[test]
fn a_thousand_pooled_insert_evict_cycles_keep_the_accounting_exact() {
    let pool = ember_core::PagePool::new(64);
    let boot = test_boot(0x11, 16);
    let capacity = 8u64;
    let mut seq = 0u64;
    let mut hook = ServingPrefixHook::new();
    let mut entries = std::collections::VecDeque::new();

    for cycle in 0..1_000usize {
        let wanted = 1 + cycle % 4;
        let mut lease = pool.lease(wanted).expect("the previous cycle returned");
        let ids: Vec<i32> = lease.pages().iter().map(|p| *p as i32).collect();
        let tokens = vec![cycle as u32; 16 * wanted];
        let _ = insert_prefix(
            &mut entries,
            16,
            Some(capacity),
            identity_for(&boot, &tokens),
            1 + (cycle % 16) as i64,
            i64::from(ids[0]),
            ids,
            Some(&mut lease),
            wanted,
            &mut seq,
            &mut hook,
        );
        drop(lease); // the request's answer tail
        if cycle % 7 == 0 && !entries.is_empty() {
            entries.pop_back(); // an explicit eviction
        }
        let resident: u64 = entries.iter().map(|entry| entry.pages(16)).sum();
        assert_eq!(
            pool.in_use() as u64,
            resident,
            "cycle {cycle} leaked or over-counted a page"
        );
        assert!(
            resident <= capacity,
            "cycle {cycle} exceeded the entry capacity"
        );
    }
    entries.clear();
    assert_eq!(pool.in_use(), 0);
    assert_eq!(pool.free_pages(), pool.capacity());
}

/// Every path that abandons admitted lanes must unpin the prefix each lane
/// was reading and drop its snapshot reservation. The leases come from real
/// `Live` lanes, with prefix and snapshot slots distinct, so a field swap in
/// `lane_leases` cannot pass. A survivor here is a permanent
/// `503 page_lease_busy` for later media requests.
#[test]
fn aborting_a_wave_releases_every_lane_lease() {
    let mut lane_a = test_live(pair().0);
    lane_a.resume = crate::contract_stage::Resume {
        prefix_len: 32,
        prefix_slot: 4,
        snapshot_slot: 6,
        generation: 3,
        page_base: 64,
    };
    let mut lane_b = test_live(pair().0);
    lane_b.resume = crate::contract_stage::Resume {
        prefix_len: 16,
        prefix_slot: 7,
        snapshot_slot: 9,
        generation: 4,
        page_base: 128,
    };
    let lives = [lane_a, lane_b];
    let mut entries = std::collections::VecDeque::from([
        CachedPrefix {
            in_use: true,
            ..cached(&[1, 2], 4, 64, 1)
        },
        CachedPrefix {
            in_use: true,
            ..cached(&[3, 4], 7, 128, 1)
        },
        CachedPrefix {
            in_use: true,
            ..cached(&[5, 6], 12, 32, 1)
        },
    ]);
    let mut reserved = std::collections::BTreeSet::from([6i64, 9, 11]);
    let leases = lane_leases(&lives);
    assert_eq!(
        leases,
        [(4, 6), (7, 9)],
        "a lane's lease is its source prefix and its own snapshot row"
    );
    release_lease_pairs(&leases, &mut entries, &mut reserved);
    assert!(!entries[0].in_use, "lane 0's source prefix is unpinned");
    assert!(!entries[1].in_use, "lane 1's source prefix is unpinned");
    assert!(entries[2].in_use, "a prefix outside the wave keeps its pin");
    assert_eq!(
        reserved,
        std::collections::BTreeSet::from([11]),
        "only the abandoned lanes' snapshot rows are dropped"
    );
}

/// Releasing one lane's pair is per-lane, not per-wave: a sibling still
/// decoding keeps its source prefix pinned and its snapshot row reserved.
#[test]
fn releasing_one_wave_lane_keeps_another_rows_source_pinned_and_row_reserved() {
    let mut lane_a = test_live(pair().0);
    lane_a.resume = crate::contract_stage::Resume {
        prefix_len: 32,
        prefix_slot: 4,
        snapshot_slot: 6,
        generation: 3,
        page_base: 64,
    };
    let mut lane_b = test_live(pair().0);
    lane_b.resume = crate::contract_stage::Resume {
        prefix_len: 16,
        prefix_slot: 7,
        snapshot_slot: 9,
        generation: 4,
        page_base: 128,
    };
    let lives = [lane_a, lane_b];
    let leases = lane_leases(&lives);
    let mut entries = std::collections::VecDeque::from([
        CachedPrefix {
            in_use: true,
            ..cached(&[1, 2], 4, 64, 1)
        },
        CachedPrefix {
            in_use: true,
            ..cached(&[3, 4], 7, 128, 1)
        },
    ]);
    let mut reserved = std::collections::BTreeSet::from([6i64, 9]);

    release_lease_pairs(&leases[..1], &mut entries, &mut reserved);
    assert!(!entries[0].in_use, "lane 0's released source is unpinned");
    assert!(
        entries[1].in_use,
        "lane 1's source stays pinned while it runs"
    );
    assert_eq!(
        reserved,
        std::collections::BTreeSet::from([9]),
        "lane 1's snapshot row is still reserved"
    );
}

/// Review 311 blocker 2 at the decode-step seam: after admission, a
/// `decode_step` error must release every lane's prefix pin and snapshot
/// reservation, fail every queued/held row, return the held permits, and
/// leave the ring usable for the next admission.
///
/// `decode_or_abandon` is the seam `handle_batch` uses for `decode_step`;
/// the closure supplies the same `Err` a real step returns. The two lanes
/// have already sent SSE headers, which is the decode seam's real state, so
/// they are closed without a second status line — the deferred and held
/// rows have not started and get the typed 500. Removing the `abandon_wave`
/// call from the seam fails this test on the lease, reply, permit and
/// allocation assertions.
#[test]
fn a_decode_step_failure_closes_started_streams_and_releases_leases() {
    let (conn_a, client_a) = pair();
    let (conn_b, client_b) = pair();
    let (deferred_conn, deferred_client) = pair();
    let (held_conn, held_client) = pair();
    let mut lane_a = test_live(conn_a);
    lane_a.sink.begin_sse().expect("lane-a SSE headers");
    lane_a.resume = crate::contract_stage::Resume {
        prefix_len: 32,
        prefix_slot: 3,
        snapshot_slot: 5,
        generation: 3,
        page_base: 64,
    };
    let mut lane_b = test_live(conn_b);
    lane_b.sink.begin_sse().expect("lane-b SSE headers");
    lane_b.resume = crate::contract_stage::Resume {
        prefix_len: 16,
        prefix_slot: 4,
        snapshot_slot: 6,
        generation: 4,
        page_base: 128,
    };
    let mut lives = vec![lane_a, lane_b];
    // The package declares a four-row ring above batch 2: rows 3..=6.
    // Two rows are cached sources, two are the admitted lanes'
    // destinations; with both pins and reservations held, a follow-up
    // allocation has no row and answers `503 snapshot_capacity`.
    let mut entries = std::collections::VecDeque::from([
        CachedPrefix {
            in_use: true,
            ..cached(&[1, 2], 3, 64, 1)
        },
        CachedPrefix {
            in_use: true,
            ..cached(&[3, 4], 4, 128, 1)
        },
        CachedPrefix {
            in_use: true,
            ..cached(&[5, 6], 7, 32, 1)
        },
    ]);
    let mut reserved = std::collections::BTreeSet::from([5i64, 6]);
    let mut deferred = DeferredWave::default();
    deferred.push((
        deferred_conn.stream,
        "POST".to_string(),
        "/v1/responses".to_string(),
        Vec::new(),
        String::new(),
    ));
    // The held row's permit is charged here, exactly as the reader does at
    // enqueue; a test-local counter keeps the process-global PENDING_JOBS out
    // of the unit suite (and fails if the abort stops dropping held rows).
    static TEST_PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let mut held = std::collections::VecDeque::from([Job {
        stream: held_conn.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            Vec::new(),
            String::new(),
        )),
        enqueued_at: std::time::Instant::now(),
        wave: None,
        wave_checked: false,
        permit: Some(PendingPermit::acquire(&TEST_PENDING, 4).expect("held row slot")),
    }]);
    assert_eq!(
        TEST_PENDING.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "the held job owns one permit"
    );
    let mut metrics = Metrics::default();
    let mut hook = ServingPrefixHook::new();

    let result = decode_or_abandon(
        |_: &mut Vec<Live>| -> Result<Vec<Live>> {
            Err(anyhow::anyhow!("forced decode_step failure"))
        },
        &mut lives,
        &mut Vec::new(),
        &mut deferred,
        &mut held,
        None,
        &mut crate::admission::Queue::new(),
        &mut entries,
        &mut reserved,
        &mut hook,
        &mut metrics,
        false,
        &[],
    );
    assert!(result.is_err(), "the decode error must propagate");
    assert!(
        entries.iter().all(|entry| !entry.in_use || entry.slot == 7),
        "every abandoned lane's prefix pin must be released"
    );
    assert!(
        reserved.is_empty(),
        "every abandoned lane's snapshot reservation must be dropped"
    );
    assert_eq!(
        metrics.errors, 4,
        "two lanes, one deferred row and one held job each get one typed failure"
    );
    assert_eq!(
        TEST_PENDING.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "the held row's admission permit must be returned"
    );
    drop(lives);
    for (client, label) in [(client_a, "lane-a"), (client_b, "lane-b")] {
        let reply = read_reply(client);
        assert_eq!(
            reply.matches("HTTP/1.1").count(),
            1,
            "{label} must not get a second status line: {reply:?}"
        );
        assert!(
            reply.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
            "{label} lost its started stream: {reply:?}"
        );
        assert!(
            reply.contains("\"error\""),
            "{label} must get the typed terminal frame, not an empty close: {reply:?}"
        );
        assert!(
            !reply.contains("data: [DONE]"),
            "{label} must not get a success tail after the failure: {reply:?}"
        );
    }
    for (client, label) in [(deferred_client, "deferred"), (held_client, "held")] {
        let reply = read_reply(client);
        assert!(
            status_line(&reply).starts_with("HTTP/1.1 500"),
            "{label} received no failure response: {reply:?}"
        );
        assert_eq!(
            json_body(&reply)["error"]["code"],
            "internal_error",
            "{label} did not get the typed failure body"
        );
    }

    let mut next = 3;
    let slot = allocate_snapshot_slot_where(3, 6, &mut next, &mut entries, &mut reserved, |_| true)
        .expect("a later admission must not answer 503 snapshot_capacity");
    assert!((3..=6).contains(&slot));
    lease_pages(&mut entries, std::iter::empty(), 64, 1, true)
        .expect("a later admission must not answer 503 page_lease_busy");
}

/// The pre-SSE wave-abort state: an admitted non-streaming lane has not
/// sent headers, so the abort still writes the typed 500. This occurs at the
/// stage/prepare and initial-admission exits, and at the decode seam for a
/// non-streaming lane; the started-SSE decode case is covered above.
#[test]
fn an_unstarted_wave_abort_answers_each_admitted_lane() {
    let (conn_a, client_a) = pair();
    let (conn_b, client_b) = pair();
    let mut lane_a = test_live(conn_a);
    lane_a.streaming = false;
    lane_a.resume.prefix_slot = 3;
    lane_a.resume.snapshot_slot = 5;
    let mut lane_b = test_live(conn_b);
    lane_b.streaming = false;
    lane_b.resume.prefix_slot = 4;
    lane_b.resume.snapshot_slot = 6;
    let mut lives = vec![lane_a, lane_b];
    let mut entries = std::collections::VecDeque::new();
    let mut reserved = std::collections::BTreeSet::new();
    let mut deferred = DeferredWave::default();
    let mut held = std::collections::VecDeque::new();
    let mut metrics = Metrics::default();
    let mut hook = ServingPrefixHook::new();

    let result = decode_or_abandon(
        |_: &mut Vec<Live>| -> Result<Vec<Live>> {
            Err(anyhow::anyhow!("forced decode_step failure"))
        },
        &mut lives,
        &mut Vec::new(),
        &mut deferred,
        &mut held,
        None,
        &mut crate::admission::Queue::new(),
        &mut entries,
        &mut reserved,
        &mut hook,
        &mut metrics,
        false,
        &[],
    );
    assert!(result.is_err());
    assert_eq!(metrics.errors, 2, "both admitted lanes fail once");
    drop(lives);
    for (client, label) in [(client_a, "lane-a"), (client_b, "lane-b")] {
        let reply = read_reply(client);
        assert!(
            status_line(&reply).starts_with("HTTP/1.1 500"),
            "{label} received no failure response: {reply:?}"
        );
        assert_eq!(
            json_body(&reply)["error"]["code"],
            "internal_error",
            "{label} did not get the typed failure body"
        );
    }
}

/// A joiner can read a rank-local fact after the boundary plan was
/// submitted, so it is still in `joining` when the same iteration's decode
/// fails. The abort must spend that fact and answer the lane, not drop it
/// with its socket closed (the `LaneHolds` tripwire would panic the test).
#[test]
fn a_held_joiner_is_answered_by_a_decode_abort() {
    let (conn, client) = pair();
    let mut lane = test_live(conn);
    // A joiner's header is committed at admission; the abort's terminal is
    // a typed SSE frame, not a fresh buffered error.
    start_batch_streams(std::slice::from_mut(&mut lane), Duration::ZERO);
    lane.sink.hold(LaneFact::RestoreRefused);
    let mut lives = Vec::new();
    let mut joining = vec![lane];
    let mut entries = std::collections::VecDeque::new();
    let mut reserved = std::collections::BTreeSet::new();
    let mut deferred = DeferredWave::default();
    let mut held = std::collections::VecDeque::new();
    let mut metrics = Metrics::default();
    let mut hook = ServingPrefixHook::new();
    let result = decode_or_abandon(
        |_: &mut Vec<Live>| -> Result<Vec<Live>> {
            Err(anyhow::anyhow!("forced decode_step failure"))
        },
        &mut lives,
        &mut joining,
        &mut deferred,
        &mut held,
        None,
        &mut crate::admission::Queue::new(),
        &mut entries,
        &mut reserved,
        &mut hook,
        &mut metrics,
        false,
        &[],
    );
    assert!(result.is_err());
    assert!(joining.is_empty(), "the abort consumed the joining set");
    drop(lives);
    let reply = read_reply(client);
    assert!(
        reply.starts_with("HTTP/1.1 200"),
        "the joiner's committed SSE header must not be replaced: {reply:?}"
    );
    assert_eq!(
        reply.matches("data: ").count(),
        1,
        "the held joiner got no typed terminal frame (a silent close): {reply:?}"
    );
    assert!(
        reply.contains("\"type\":\"server_error\""),
        "the held joiner's terminal is the typed failure: {reply:?}"
    );
    assert_eq!(metrics.requests, 0, "an abort is not an answered request");
    assert_eq!(
        metrics.completion_tokens, 0,
        "an abort counts no answer tokens"
    );
    assert_eq!(
        metrics.time_to_first_token_seconds.count, 0,
        "an abort samples no TTFT"
    );
    assert_eq!(
        metrics.request_cached_tokens.count, 0,
        "an abort samples no cached tokens"
    );
    assert_eq!(metrics.errors, 1, "the abort is counted once as an error");
    assert!(
        crate::serve_log::take_last_request_line().is_none(),
        "an abort publishes no [ request ] line"
    );
}

/// A joiner whose `prepare_live` fails after its 200 was committed, and
/// which holds no world fact, is answered with the typed terminal but is a
/// batch-level error: no `[ request ]` line and no request/token/TTFT/cached
/// accounting. A fact-holding joiner is adopted instead; the boundary plan
/// retires it and the finalizer publishes its record
/// (`four_ranks_record_a_held_lane_the_world_retires`).
#[test]
fn a_post_header_joiner_prepare_failure_without_a_world_fact_is_errors_only() {
    let (conn, client) = pair();
    let mut lane = test_live(conn);
    start_batch_streams(std::slice::from_mut(&mut lane), Duration::ZERO);
    assert!(lane.sink.started(), "the joiner's 200 is committed");
    assert!(lane.sink.is_sse(), "the joiner's 200 is an SSE stream");
    let mut serving = replay_serving(false, &[], false);
    let mut lives = Vec::new();
    let mut first_error = None;
    serving.settle_mid_wave_prepare_error(
        lane,
        anyhow::anyhow!("forced prepare_live failure"),
        &mut lives,
        &mut first_error,
    );
    assert!(lives.is_empty(), "the failed joiner does not join the wave");
    assert!(first_error.is_some(), "the failure is reported");
    assert_eq!(
        serving.metrics.requests, 0,
        "a prepare failure is not an answered request"
    );
    assert_eq!(
        serving.metrics.completion_tokens, 0,
        "a prepare failure counts no answer tokens"
    );
    assert_eq!(
        serving.metrics.time_to_first_token_seconds.count, 0,
        "a prepare failure samples no TTFT"
    );
    assert_eq!(
        serving.metrics.request_cached_tokens.count, 0,
        "a prepare failure samples no cached tokens"
    );
    assert_eq!(serving.metrics.errors, 1, "the failure is counted once");
    assert!(
        crate::serve_log::take_last_request_line().is_none(),
        "a prepare failure publishes no [ request ] line"
    );
    drop(serving);
    let reply = read_reply(client);
    assert!(
        reply.starts_with("HTTP/1.1 200"),
        "the committed 200 is not replaced: {reply:?}"
    );
    assert_eq!(
        reply.matches("data: ").count(),
        1,
        "the joiner got one typed terminal frame: {reply:?}"
    );
    assert!(
        reply.contains("\"type\":\"server_error\""),
        "the terminal is the typed failure: {reply:?}"
    );
}

/// A request's lease covers prompt and answer. The cache selector and the
/// page table must agree at page boundaries, including an empty budget.
#[test]
fn page_leases_round_up_prompt_plus_answer() {
    assert_eq!(page_count_for(16, 0, 0), 0);
    assert_eq!(page_count_for(16, 1, 0), 1);
    assert_eq!(page_count_for(16, 16, 0), 1);
    assert_eq!(page_count_for(16, 17, 0), 2);
    assert_eq!(page_count_for(16, 31, 1), 2);
    assert_eq!(page_count_for(16, 32, 1), 3);
}

/// Selection rejects a busy source, a different conversation and an entry
/// whose recorded window is shorter than its own stored span. It does **not**
/// reject a prompt that needs more pages than the stored window: those extra
/// pages belong to the new request (PX7).
#[test]
fn cache_selection_rejects_in_use_identity_and_a_lying_window() {
    let ids = vec![7u32; 40];
    let tokens = &ids[..16];
    let boot = test_boot(0x11, 16);
    let live = identity_for(&boot, &ids);
    let reader = ContinuationMode::Ordinary;
    let good = cached(tokens, 9, 16, 4);
    let mut entries = std::collections::VecDeque::from([duplicate(&good)]);
    assert_eq!(
        select_prefix(&entries, &live, ids.len(), 12, 16, reader).index,
        Some(0)
    );
    // Selection is a read: the same entry is still the source for the next
    // identical request (the single-use regression).
    assert_eq!(
        select_prefix(&entries, &live, ids.len(), 12, 16, reader).index,
        Some(0)
    );

    let mut busy = duplicate(&good);
    busy.in_use = true;
    entries = std::collections::VecDeque::from([busy]);
    let busy_lookup = select_prefix(&entries, &live, ids.len(), 12, 16, reader);
    assert_eq!(busy_lookup.index, None);
    assert_eq!(busy_lookup.reason, "in_use");

    // A window that cannot even hold the advertised span is malformed; it
    // is not a licence to restore bytes the entry never owned.
    let lying = cached(tokens, 9, 16, 0);
    entries = std::collections::VecDeque::from([lying]);
    assert_eq!(
        select_prefix(&entries, &live, ids.len(), 12, 16, reader).index,
        None
    );

    let wrong = cached(&[8u32; 16], 9, 16, 4);
    entries = std::collections::VecDeque::from([wrong]);
    assert_eq!(
        select_prefix(&entries, &live, ids.len(), 12, 16, reader).index,
        None
    );
}

/// The store seam publishes only when a reader exists and the span is whole.
/// Reuse off, image/audio requests, a restored request and a prompt with no
/// whole page all leave nothing a hit could consume. An MTP lane is not a
/// store gate: its own resume ladder snapshots the same page boundary.
#[test]
fn a_prefix_is_published_only_when_a_reader_can_use_it() {
    assert_eq!(storable_span(true, false, false, 64, 16), Some(48));
    for (name, span) in [
        ("reuse off", storable_span(false, false, false, 64, 16)),
        ("image", storable_span(true, true, false, 64, 16)),
        ("audio", storable_span(true, false, true, 64, 16)),
        ("no whole page", storable_span(true, false, false, 16, 16)),
    ] {
        assert_eq!(span, None, "{name} published a prefix no hit can use");
    }

    // A directly inserted span is page-rounded and takes its row.
    let boot = test_boot(0x11, 16);
    let ids: Vec<u32> = (0..64).collect();
    let mut entries = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0;
    let outcome = insert_prefix_legacy(
        &mut entries,
        16,
        Some(64),
        identity_for(&boot, &ids[..48]),
        9,
        0,
        4,
        &mut seq,
        &mut hook,
    );
    assert_eq!(outcome, StoreOutcome::Stored);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].key.span(), 48, "only whole pages are advertised");
}

/// Invalidation is a real loss, not a flag the selector can ignore: once a
/// fresh lease overwrites the entry's pages, the same request must miss.
#[test]
fn a_hit_after_page_invalidation_is_not_selectable() {
    let ids = vec![7u32; 40];
    let boot = test_boot(0x11, 16);
    let live = identity_for(&boot, &ids);
    let reader = ContinuationMode::Ordinary;
    let mut entries = std::collections::VecDeque::from([cached(&ids[..16], 9, 0, 4)]);
    assert_eq!(
        select_prefix(&entries, &live, ids.len(), 12, 16, reader).index,
        Some(0)
    );
    evict_pages(&mut entries, 0, 2);
    assert!(entries.is_empty());
    assert_eq!(
        select_prefix(&entries, &live, ids.len(), 12, 16, reader).index,
        None,
        "the overwritten pages cannot be restored"
    );
}

#[test]
fn snapshot_alias_writes_evict_only_conflicting_unpinned_entries() {
    let mut aliased = cached(&[1, 2], 9, 0, 2);
    aliased.snapshot_pages = 100..102;
    let mut other = cached(&[3, 4], 10, 8, 2);
    other.snapshot_pages = 200..202;
    let mut entries = std::collections::VecDeque::from([duplicate(&aliased), duplicate(&other)]);
    evict_fresh_pages(&mut entries, 50, 10).unwrap();
    assert_eq!(
        entries.len(),
        2,
        "disjoint KV and alias ranges both survive"
    );
    evict_fresh_pages(&mut entries, 101, 1).unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(
        entries[0].slot, 10,
        "the disjoint prefix pages do not hide the alias conflict"
    );

    aliased.in_use = true;
    let mut pinned = std::collections::VecDeque::from([aliased]);
    assert!(evict_fresh_pages(&mut pinned, 100, 1).is_err());
    assert_eq!(
        pinned.len(),
        1,
        "a refused write cannot drop its pinned source"
    );
    assert!(pinned[0].in_use);
}

#[test]
fn an_aliased_snapshot_remains_selectable_for_an_ordinary_prefix_restore() {
    let ids = vec![7u32; 40];
    let boot = test_boot(0x11, 16);
    let live = identity_for(&boot, &ids);
    let reader = ContinuationMode::Ordinary;
    let mut entry = cached(&ids[..16], 9, 16, 4);
    entry.snapshot_pages = 1_000..1_008;
    let entries = std::collections::VecDeque::from([entry]);
    assert_eq!(
        select_prefix(&entries, &live, ids.len(), 12, 16, reader).index,
        Some(0)
    );
}

#[test]
fn pinned_source_restore_suffix_admits_but_source_alias_conflict_is_refused() {
    let mut source = cached(&[1, 2], 9, 16, 8);
    source.in_use = true;
    source.snapshot_pages = 100..108;
    let mut entries = std::collections::VecDeque::from([duplicate(&source)]);
    evict_restore_suffix(&mut entries, 20, 4, 9)
        .expect("the source's own suffix is its writable lease");
    assert_eq!(entries.len(), 1);
    assert!(entries[0].in_use);

    source.snapshot_pages = 20..24;
    let mut entries = std::collections::VecDeque::from([source]);
    assert!(evict_restore_suffix(&mut entries, 20, 4, 9).is_err());
    assert_eq!(
        entries.len(),
        1,
        "the refused write leaves its source pinned"
    );
}

#[test]
fn candidate_kv_is_checked_against_live_snapshot_aliases() {
    let aliases = vec![100..104, 200..204];
    let wave = [(0, 4, 9), (100, 4, 10)];
    assert!(validate_wave_aliases(&wave, 9, &aliases).is_err());
    let reversed = [(100, 4, 9), (0, 4, 10)];
    assert!(validate_wave_aliases(&reversed, 9, &aliases).is_err());
}

/// Review 1797 found a documentation claim the then-current boot
/// contradicted: MTP pooled page lists were claimed while
/// `--kv-pool-pages --mtp` was refused. The refusal is gone: an `--mtp` boot
/// takes the same paged path, and the historical statements are pinned
/// behind an amendment banner in `docs/105` and `docs/92` that names
/// `docs/442`.
#[test]
fn the_mtp_page_list_scope_shares_the_paged_boot() {
    let boot = kv_pool_boot(
        1,
        true,
        false,
        16,
        16,
        true,
        16_384,
        40_000,
        Some(backed_pages(8)),
    )
    .expect("an MTP boot takes the paged path")
    .expect("a positive capacity boots");
    assert_eq!(boot.capacity_pages, 1, "the requested page is the capacity");
    let integration = include_str!("../../../../../docs/history/105-mtp-mainline-integration.md");
    assert!(
        integration.contains("docs/442"),
        "the integration map names the amendment that supersedes its MTP pool refusal"
    );
    assert!(
        integration.contains("superseded"),
        "the integration map marks the MTP pool refusal as historical"
    );
    let acceptance = include_str!("../../../../../docs/history/92-mtp-acceptance.md");
    assert!(
        acceptance.contains("docs/442"),
        "docs/92 names the cache-restore amendment"
    );
    assert!(
        acceptance.contains("continuation-mode namespace"),
        "docs/92 names the mode namespace its pooled lane keys under"
    );
}

#[test]
fn kv_pool_boot_requests_dedicated_state_geometry() {
    // A paged boot without reuse requests only its dedicated execution rows so
    // `map_declared_planes` does not back the unused snapshot tail of the pool.
    assert_eq!(
        cache_state_rows_for(true, 4, 33, 128, false, None).unwrap(),
        Some(crate::session::StateRows {
            execution: 9,
            rows: 9,
            aliased: false,
        })
    );
    assert_eq!(
        cache_state_rows_for(true, 64, 512, 1, false, Some(1)).unwrap(),
        Some(crate::session::StateRows {
            execution: 65,
            rows: 65,
            aliased: false,
        })
    );
    assert_eq!(
        cache_state_rows_for(true, 4, 33, 0, false, None).unwrap(),
        Some(crate::session::StateRows {
            execution: 9,
            rows: 34,
            aliased: true,
        })
    );
    // M8: a paged boot with reuse gets the same ring, backed by dedicated
    // state instead of KV aliases.
    assert_eq!(
        cache_state_rows_for(true, 4, 33, 128, true, None).unwrap(),
        Some(crate::session::StateRows {
            execution: 9,
            rows: 34,
            aliased: false,
        })
    );
    assert_eq!(
        cache_state_rows_for(false, 4, 33, 0, false, None).unwrap(),
        None,
        "template snapshot1 destinations are outside the contract ownership protocol"
    );
}

#[test]
fn configured_snapshots_caps_without_widening_for_abi6_and_dense() {
    // 0 keeps the package's signed declaration unchanged.
    assert_eq!(configured_snapshots_for(512, 0, 64, Some(1)), 512);
    assert_eq!(configured_snapshots_for(256, 0, 32, None), 256);

    // ABI-6 wide/unified (execution = 65, declared = 512): cap shrinks to
    // requested snapshots and never widens past 512.
    assert_eq!(configured_snapshots_for(512, 32, 64, Some(1)), 32);
    assert_eq!(configured_snapshots_for(512, 65, 64, Some(1)), 65);
    assert_eq!(configured_snapshots_for(512, 1024, 64, Some(1)), 512);
    let capped_abi6 = cache_state_rows_for(
        true,
        64,
        configured_snapshots_for(512, 32, 64, Some(1)),
        1,
        true,
        Some(1),
    )
    .unwrap();
    assert_eq!(
        capped_abi6,
        Some(crate::session::StateRows {
            execution: 65,
            rows: 97,
            aliased: false,
        })
    );

    // Dense (batch = 32 -> live_end = 64, declared inclusive end = 256):
    // cap of 32 snapshots produces inclusive end 96 (rows 65..=96 -> 97 total),
    // and cap of 500 never widens past 256.
    assert_eq!(configured_snapshots_for(256, 32, 32, None), 96);
    assert_eq!(configured_snapshots_for(256, 500, 32, None), 256);
    let capped_dense = cache_state_rows_for(
        true,
        32,
        configured_snapshots_for(256, 32, 32, None),
        1,
        true,
        None,
    )
    .unwrap();
    assert_eq!(
        capped_dense,
        Some(crate::session::StateRows {
            execution: 65,
            rows: 97,
            aliased: false,
        })
    );
}

/// The boot geometry follows the ABI-6 **format**, not the declared row
/// count: a legal catalogue whose graphs all declare one row lays requests
/// out at `1 + slot * 1`, while the dense/ABI-4 arm keeps two rows per
/// request. DSV41's eight-row block produces Flare's 257 live rows and the
/// package's full 256-row declaration (`257..=512`); the mapper clips it to
/// the device, never a runtime constant.
#[test]
fn abi6_boot_geometry_uses_the_block_not_a_row_count_sentinel() {
    assert_eq!(
        cache_state_rows_for(true, 32, 256, 0, false, Some(8)).unwrap(),
        Some(crate::session::StateRows {
            execution: 257,
            rows: 513,
            aliased: true,
        })
    );
    assert_eq!(
        cache_state_rows_for(true, 32, 256, 0, false, Some(1)).unwrap(),
        Some(crate::session::StateRows {
            execution: 33,
            rows: 289,
            aliased: true,
        }),
        "an ABI-6 catalogue with one-row graphs owns one row per request"
    );
    assert_eq!(
        cache_state_rows_for(true, 32, 256, 0, false, None).unwrap(),
        Some(crate::session::StateRows {
            execution: 65,
            rows: 257,
            aliased: true,
        }),
        "the dense/ABI-4 two-row geometry uses the declared 256-row ring"
    );
    assert_eq!(
        snapshot_ring_for_boot(false, 256, 32, Some(8)).unwrap(),
        (257, 512)
    );
    assert_eq!(
        snapshot_ring_for_boot(false, 256, 32, Some(1)).unwrap(),
        (33, 288)
    );
    assert_eq!(
        snapshot_ring_for_boot(false, 256, 32, None).unwrap(),
        (65, 256)
    );
}

#[test]
fn tower_repaired_wave_is_revalidated_with_new_snapshot_rows() {
    let aliases = vec![200..204, 300..304, 100..104];
    let admitted = [(0, 4, 9), (100, 4, 10)];
    assert!(validate_wave_aliases(&admitted, 9, &aliases).is_ok());
    let repaired = [(0, 4, 9), (100, 4, 11)];
    assert!(validate_wave_aliases(&repaired, 9, &aliases).is_err());
}

#[test]
fn tower_repair_uses_high_lane_after_an_earlier_lane_is_dropped() {
    let aliases = vec![100..104, 200..204];
    // The compacted survivor is physical lane 1. Its replacement must be
    // checked at base 100, not the initial slot-0/base-0 admission value.
    let mut repaired = tower_repair_windows(vec![(0, 4, 10), (100, 4, 10)], 1, 100, 4);
    repaired.last_mut().unwrap().2 = 9;
    assert!(validate_wave_aliases(&repaired, 9, &aliases).is_err());
    let mut stale_base = tower_repair_windows(vec![(0, 4, 10), (100, 4, 10)], 1, 0, 4);
    stale_base.last_mut().unwrap().2 = 9;
    assert!(validate_wave_aliases(&stale_base, 9, &aliases).is_ok());
}

#[test]
fn snapshot_allocator_skips_a_conflicting_first_free_row() {
    let aliases = vec![0..8, 100..108];
    let windows = [(2, 4, 9)];
    assert!(validate_wave_aliases(&windows, 9, &aliases).is_err());
    let windows = [(2, 4, 10)];
    assert!(validate_wave_aliases(&windows, 9, &aliases).is_ok());
    let mut cached = std::collections::VecDeque::new();
    let mut reserved = std::collections::BTreeSet::new();
    let mut next = 9;
    let slot = allocate_snapshot_slot_where(9, 10, &mut next, &mut cached, &mut reserved, |slot| {
        validate_wave_aliases(&[(2, 4, slot)], 9, &aliases).is_ok()
    });
    assert_eq!(slot, Some(10));
    assert!(reserved.contains(&10));
}

#[test]
fn snapshot_capacity_uses_inclusive_ring_end_for_every_batch_cap() {
    let shared = |execution, rows| {
        Some(crate::session::StateRows {
            execution,
            rows,
            aliased: true,
        })
    };
    assert_eq!(
        cache_state_rows_for(true, 1, 33, 0, false, None).unwrap(),
        shared(3, 34)
    );
    assert_eq!(
        cache_state_rows_for(true, 8, 33, 0, false, None).unwrap(),
        shared(17, 34)
    );
    assert_eq!(
        cache_state_rows_for(true, 1, 118, 0, false, None).unwrap(),
        shared(3, 119)
    );
    assert_eq!(
        cache_state_rows_for(true, 4, 118, 0, false, None).unwrap(),
        shared(9, 119)
    );
}

/// A ring that exists but has no row this request can use is the typed
/// `PrefixNoRow` refusal, not a silent scratch row. Callers turn it into
/// the `503 snapshot_capacity` body. The old path fell back to a scratch
/// row, so the request served but its checkpoint could never be retained.
#[test]
fn a_full_snapshot_ring_answers_the_typed_refusal() {
    let mut serving = replay_serving(false, &[], false);
    serving.slot_lo = 1;
    serving.slot_hi = 8;
    serving.snapshot_row_lo = 1;
    serving.next_slot = 1;
    serving.cached = (1..=8)
        .map(|slot| CachedPrefix {
            in_use: true,
            ..cached(&[1, 2], slot, slot * 16, 1)
        })
        .collect();
    let result = serving.prefix_admit(
        PrefixRoute::ChatCompletions,
        &[],
        0,
        &[1, 2, 3],
        4,
        false,
        false,
        &[],
        false,
        PrefixOwnership::Single,
        0,
        true,
    );
    assert!(
        matches!(result, Err(PrefixNoRow)),
        "a pinned full ring is the typed snapshot-capacity refusal"
    );
}

/// The boot may advertise only the rows the mapper backed. This is the
/// seam that turns a declared 256-row ring into the 192 dense / 256 ABI-6
/// rows a DSV41 8 GiB boot actually maps, and it must also express "the
/// mapper backed no ring" as an empty range.
#[test]
fn the_boot_ring_is_clipped_to_the_rows_the_mapper_backed() {
    assert_eq!(backed_snapshot_hi(65, 256, Some(192)), 256);
    assert_eq!(backed_snapshot_hi(3, 118, Some(105)), 107);
    assert_eq!(backed_snapshot_hi(65, 256, Some(300)), 256);
    assert_eq!(backed_snapshot_hi(65, 256, Some(0)), 64);
    assert_eq!(backed_snapshot_hi(65, 256, None), 256);
    assert_eq!(backed_snapshot_hi(1, 8, Some(1)), 1);
}

/// The acceptance boot's ring arithmetic, end to end without a device:
/// DSV41 declares 256 rows; dense batch 32 backs 192 (65..=256) and the
/// ABI-6 block backs all 256 (257..=512). This is the pair of `Cache.`
/// lines a GPU cell must confirm.
#[test]
fn dsv41_boot_ring_is_192_dense_and_256_abi6() {
    let dense = cache_state_rows_for(true, 32, 256, 0, true, None)
        .unwrap()
        .expect("dense contract boot has a shared ring");
    assert_eq!((dense.execution, dense.rows), (65, 257));
    let (lo, hi) = snapshot_ring_for_boot(true, 256, 32, None).unwrap();
    assert_eq!((lo, hi), (65, 256));
    assert_eq!(backed_snapshot_hi(lo, hi, Some(192)), 256);
    assert_eq!(hi - lo + 1, 192);

    let abi6 = cache_state_rows_for(true, 32, 256, 0, true, Some(8))
        .unwrap()
        .expect("ABI-6 contract boot has a shared ring");
    assert_eq!((abi6.execution, abi6.rows), (257, 513));
    let (lo, hi) = snapshot_ring_for_boot(false, 256, 32, Some(8)).unwrap();
    assert_eq!((lo, hi), (257, 512));
    assert_eq!(backed_snapshot_hi(lo, hi, Some(256)), 512);
    assert_eq!(hi - lo + 1, 256);
}

/// A ring with free rows whose aliases conflict with this request is not
/// full: docs/43 requires the turn to run on a scratch row (retention
/// impossible), never a 503. Only all-reserved/all-pinned rows refuse.
#[test]
fn an_alias_conflict_on_a_reclaimable_ring_uses_a_scratch_row() {
    let aliases = vec![0u32..8, 0u32..8];
    let mut cached = std::collections::VecDeque::new();
    let mut reserved = std::collections::BTreeSet::new();
    let mut next = 9;
    let mut released = Vec::new();
    let mut park_victims = Vec::new();
    let mut ring = SnapshotRing {
        slot_lo: 9,
        slot_hi: 10,
        snapshot_row_lo: 9,
        page_tokens: 16,
        max_batch: 1,
        snapshot_pages: &aliases,
        next_slot: &mut next,
        cached: &mut cached,
        reserved_snapshots: &mut reserved,
        released: &mut released,
        park_victims: &mut park_victims,
    };
    let (slot, removed) = ring.fresh_slot(&[], 0, &[1, 2], 4, 0, None);
    assert_eq!(slot, Some(2), "a conflicting alias falls back to scratch");
    assert_eq!(removed, 0);

    let mut reserved = std::collections::BTreeSet::from([9i64, 10]);
    let mut next = 9;
    let mut ring = SnapshotRing {
        slot_lo: 9,
        slot_hi: 10,
        snapshot_row_lo: 9,
        page_tokens: 16,
        max_batch: 1,
        snapshot_pages: &aliases,
        next_slot: &mut next,
        cached: &mut cached,
        reserved_snapshots: &mut reserved,
        released: &mut released,
        park_victims: &mut park_victims,
    };
    let (slot, _) = ring.fresh_slot(&[], 0, &[1, 2], 4, 0, None);
    assert_eq!(slot, None, "a fully reserved ring is the typed refusal");
}

#[test]
fn scratch_rows_are_lane_local_valid_and_never_retained() {
    assert_eq!(scratch_snapshot_row(1, 0), 2);
    assert_ne!(
        scratch_snapshot_row(1, 0),
        1,
        "single live source differs from scratch"
    );
    let single_aliases = std::iter::once(100..104).collect::<Vec<_>>();
    assert!(snapshot_alias_at(3, &single_aliases, 2).is_none());
    assert!(snapshot_alias_at(3, &single_aliases, 3).is_some());

    let batch_aliases = std::iter::once(100..104).collect::<Vec<_>>();
    for lane in 0..4 {
        let scratch = scratch_snapshot_row(4, lane);
        assert_eq!(scratch, 5 + lane as i64);
        assert_ne!(
            scratch,
            1 + lane as i64,
            "batch live source differs from scratch"
        );
        assert!(snapshot_alias_at(9, &batch_aliases, scratch).is_none());
    }
    assert!(snapshot_alias_at(9, &batch_aliases, 9).is_some());
}

#[test]
fn reference_pool_extent_counts_as_dedicated_scratch_coverage() {
    let base = ember_core::cache::SNAPSHOT_BASE;
    let bytes = ember_core::cache::SNAPSHOT_BYTES;
    assert!(reference_snapshot_pool_covers(
        true, false, true, base, bytes, bytes
    ));
    assert!(!reference_snapshot_pool_covers(
        true,
        false,
        true,
        base,
        bytes + 1,
        bytes
    ));
    assert!(!reference_snapshot_pool_covers(
        true,
        false,
        true,
        base + 1,
        bytes,
        bytes
    ));
    assert!(!reference_snapshot_pool_covers(
        true, true, true, base, bytes, bytes
    ));
    assert!(!reference_snapshot_pool_covers(
        false, false, true, base, bytes, bytes
    ));
    assert!(!reference_snapshot_pool_covers(
        true, false, false, base, bytes, bytes
    ));
}
#[test]
fn continuous_admission_demotes_earlier_conflicting_alias() {
    let aliases = vec![100..104, 200..204];
    let live = [(0, 4, 9), (100, 4, 10)];
    let mut slot_zero = test_live(pair().0);
    slot_zero.slot = 0;
    assert_eq!(scratch_snapshot_row_for_lane(&[slot_zero], 0, 4), 5);
    let mut replacement = test_live(pair().0);
    replacement.slot = 0;
    let survivor = test_live(pair().0);
    assert_eq!(
        scratch_snapshot_row_for_lane(&[survivor, replacement], 1, 4),
        6
    );
    let mut physical_two = test_live(pair().0);
    physical_two.slot = 2;
    // Physical slot 2 owns row 7, not the vector index's row 5.
    assert_eq!(scratch_snapshot_row_for_lane(&[physical_two], 0, 4), 7);
    let conflicts = conflicting_live_snapshots(&live, 100, 4, 9, &aliases);
    assert_eq!(
        conflicts,
        vec![0],
        "the earlier lane must publish nothing after the overwrite"
    );
    let scratch = scratch_snapshot_row(4, 2);
    assert_eq!(scratch, 7, "physical slot 2 owns scratch row 7");
    assert_ne!(
        scratch,
        scratch_snapshot_row(4, 0),
        "vector index 0 owns another lane's scratch"
    );
    assert!(snapshot_alias_at(9, &aliases, scratch).is_none());
}

#[test]
fn snapshot_writes_ignore_other_rows_partial_page_hulls() {
    let mut other = cached(&[1, 2], 10, 500, 2);
    other.snapshot_pages = 100..108;
    other.in_use = true;
    let mut entries = std::collections::VecDeque::from([other]);
    evict_snapshot_write(&mut entries, 100, 8)
        .expect("different snapshot rows may share only a partial-page hull");
    assert_eq!(entries.len(), 1);
}

/// KV leases are disjoint by page id. Adjacent ranges are safe; touching
/// ranges invalidate a cached entry before a fresh prefill writes them.
#[test]
fn page_lease_overlap_is_half_open() {
    assert!(!page_ranges_overlap(0, 4, 4, 4));
    assert!(page_ranges_overlap(0, 5, 4, 4));
    assert!(page_ranges_overlap(4, 4, 0, 5));
    assert!(!page_ranges_overlap(0, 0, 0, 4));
    assert!(!page_ranges_overlap(8, 2, 0, 4));
}

/// H0.1 at the boot seam: reuse can only restore physical pages if both
/// contracts agree on the page size. Removing the guard makes this test
/// fail, unlike a test of `Geometry::build` alone.
#[test]
fn a_boot_refuses_page_sizes_that_would_restore_the_wrong_stride() {
    // The subject is the page-size refusal; the ring range is the boot
    // decision's own (declared 64 rows), so derive it instead of pinning a
    // row constant this change could invalidate again.
    let (slot_lo, slot_hi) = snapshot_ring_for_boot(true, 64, 1, None)
        .expect("a 64-row declaration fits above one live row");
    let expected = BootCache { slot_lo, slot_hi };
    assert_eq!(expected.slot_lo, 3);
    assert_eq!(expected.slot_hi, 64);
    assert_eq!(boot_cache(true, 16, 16, 64, 1, None).unwrap(), expected);
    // A zero serving value means the declaration is absent, not zero-sized.
    assert_eq!(boot_cache(true, 16, 0, 64, 1, None).unwrap(), expected);
    // Without reuse no entry names a page, so the serving sizing is allowed
    // to differ.
    assert_eq!(boot_cache(false, 16, 32, 64, 1, None).unwrap(), expected);
    let err = boot_cache(true, 16, 32, 64, 1, None)
        .expect_err("a disagreeing page size must refuse the boot");
    assert!(
        err.contains("page size disagrees"),
        "the refusal names the mismatch: {err}"
    );
    assert!(
        boot_cache(true, 16, 16, 0, 1, None).is_err(),
        "a ring refusal must reach the boot seam too"
    );
}

/// `--session-cache on` with the shipped `--kv-pool-pages 0` leases the
/// package's whole mapped page set. The pool adds no device KV memory; it
/// is the allocator over the existing mapping and the only path that can
/// hand a suffix to a resident entry. Explicit flags and packages without
/// the paged prerequisites keep their old arms.
#[test]
fn session_cache_auto_pages_compact_defaults_and_explicit_flags_win() {
    assert!(
        session_cache_auto_pool(0, true, true, 128, 128, true),
        "the shipped defaults must auto-page the session cache"
    );
    assert!(
        !session_cache_auto_pool(0, false, true, 128, 128, true),
        "reuse stays opt-in"
    );
    assert!(
        !session_cache_auto_pool(0, true, true, 128, 128, false),
        "a package without page_tables keeps the static slices"
    );
    assert!(
        !session_cache_auto_pool(0, true, true, 128, 64, true),
        "a page-width disagreement is not auto-paged"
    );
    assert!(
        !session_cache_auto_pool(4_096, true, true, 128, 128, true),
        "an explicit capacity is never replaced"
    );
    let backed = Some(BackedPages {
        pages: 106_496,
        page_bytes: 8_704,
    });
    assert_eq!(session_auto_pool_capacity(backed, None), 106_496);
    assert_eq!(session_auto_pool_capacity(None, None), 0);

    // Four rank servings that map different page counts must size one pool.
    // The default builder boot maps 94,063 pages on rank 0 and 94,045 on
    // ranks 1/2; every rank's capacity is the world minimum, so capacity is
    // identical by construction (docs/414 section 5.5).
    let rank_pages = [94_063u64, 94_045, 94_045, 94_063];
    let world_min = rank_pages.iter().copied().min().expect("four ranks");
    assert_eq!(world_min, 94_045);
    for pages in rank_pages {
        let local = Some(BackedPages {
            pages,
            page_bytes: 8_704,
        });
        let clamped = world_clamped_backing(local, Some(world_min)).expect("mapped rank");
        assert_eq!(clamped.pages, world_min, "rank mapping {pages}");
        assert_eq!(
            session_auto_pool_capacity(Some(clamped), Some(world_min)),
            world_min as usize,
            "rank mapping {pages} sizes the world pool"
        );
    }
    // A rank that mapped nothing sets the world minimum to zero: no page is
    // backed on every rank, so no rank may lease one.
    let zero = world_clamped_backing(backed, Some(0)).expect("mapped rank");
    assert_eq!(zero.pages, 0);
    assert_eq!(session_auto_pool_capacity(Some(zero), Some(0)), 0);
    // Without a world the local mapping is the capacity.
    assert_eq!(session_auto_pool_capacity(backed, None), 106_496);
    // The same capacity is one the paged boot accepts; a zero request is
    // still the explicit legacy opt-out.
    assert_eq!(
        kv_pool_boot(106_496, true, true, 128, 128, true, 8_192, 1_048_576, backed,)
            .unwrap()
            .unwrap()
            .capacity_pages,
        106_496
    );
    assert_eq!(
        kv_pool_boot(0, true, true, 128, 128, true, 8_192, 1_048_576, backed).unwrap(),
        None
    );
}

/// The review-369 blocker: `--session-cache on` on a package without every
/// paged prerequisite must print the static fallback and name the failed
/// fact, not boot silently on the old slices. The boot calls
/// `session_cache_auto_pool_note` with the blocker this test pins.
#[test]
fn a_session_cache_without_the_paged_prerequisites_names_the_static_fallback() {
    let cases = [
        ((false, 128, 128, true), "not a contract boot"),
        ((true, 0, 128, true), "no cache page width"),
        ((true, 128, 64, true), "page width disagrees"),
        ((true, 128, 128, false), "no page_tables buffer"),
    ];
    for ((contract, cache, serving, table), needle) in cases {
        assert!(
            !session_cache_auto_pool(0, true, contract, cache, serving, table),
            "missing {needle} must keep the static arm"
        );
        let blocker = session_cache_auto_pool_blocker(contract, cache, serving, table)
            .unwrap_or_else(|| panic!("missing {needle} must name its blocker"));
        assert!(blocker.contains(needle), "{blocker}");
        let note = session_cache_auto_pool_note(blocker);
        assert!(note.contains(&format!("({blocker})")), "{note}");
        assert!(note.contains("restore but not grow"), "{note}");
    }
    assert_eq!(
        session_cache_auto_pool_blocker(true, 128, 128, true),
        None,
        "the shipped defaults have no blocker"
    );
    assert_eq!(
        session_cache_auto_pool_note("the plan declares no page_tables buffer"),
        "[  NOTE  ] KV pool. the session cache cannot auto-page this package (the plan \
             declares no page_tables buffer); it stays on the legacy static slices and its \
             hits will restore but not grow"
    );
    // Explicit capacity and the off switch are not fallbacks.
    assert!(!session_cache_auto_pool(4_096, true, true, 128, 128, true));
    assert!(!session_cache_auto_pool(0, false, true, 128, 128, true));
}

/// I9 at the boot seam: the snapshot ring starts above every live state
/// row, with or without reuse, and a package that cannot provide the rows
/// is refused instead of having a row invented or borrowed. With reuse on
/// the ring keeps the two rows I8 assumes and never widens the declared pool
/// or shrinks below the live-row floor.
#[test]
fn the_boot_ring_is_disjoint_from_live_rows_and_reuse_never_fabricates() {
    for batch in 1..=8usize {
        let (lo, hi) = snapshot_ring_for_boot(true, 64, batch, None).unwrap();
        assert!(
            lo > batch as i64,
            "prefix-cache live rows overlap: {lo}..={hi}"
        );
        assert!(hi > lo, "prefix-cache needs two ring rows: {lo}..={hi}");
        let (lo, hi) = snapshot_ring_for_boot(false, 64, batch, None).unwrap();
        assert!(
            lo > batch as i64,
            "cache-off live rows overlap: {lo}..={hi}"
        );
        assert!(hi >= lo, "cache-off ring is empty: {lo}..={hi}");
    }
    assert_eq!(snapshot_ring_for_boot(true, 18, 8, None).unwrap(), (17, 18));
    assert_eq!(
        snapshot_ring_for_boot(true, 118, 1, None).unwrap(),
        (3, 118)
    );
    assert_eq!(
        snapshot_ring_for_boot(true, 118, 4, None).unwrap(),
        (9, 118)
    );
    for batch in [1, 4] {
        let (_, hi) = snapshot_ring_for_boot(true, 118, batch, None).unwrap();
        assert_eq!(hi, 118, "the declared ring end is not capped by a constant");
    }
    assert!(
        snapshot_ring_for_boot(true, 2, 1, None).is_err(),
        "a one-row declared ring is not the two rows reuse needs"
    );
    assert!(
        snapshot_ring_for_boot(false, 8, 8, None).is_err(),
        "live state rows would overlap the legacy ring start"
    );
    assert_eq!(
        snapshot_ring_for_boot(false, 3, 1, None).unwrap(),
        (3, 3),
        "a declared row above the single lane's scratch row is usable"
    );
    assert!(
        snapshot_ring_for_boot(false, 1, 1, None).is_err(),
        "a declared one-row ring does not reach the first ring row above live row 1"
    );
    assert!(
        snapshot_ring_for_boot(false, 2, 2, None).is_err(),
        "a two-row declaration does not reach the first ring row above live row 2"
    );
    assert!(
        snapshot_ring_for_boot(true, 9, 8, None).is_err(),
        "one ring row cannot satisfy I8"
    );
    assert!(
        snapshot_ring_for_boot(false, 0, 4, None).is_err(),
        "no declared ring exists above four live rows"
    );
}

/// Two admissions on a full ring must never receive the same destination.
#[test]
fn full_ring_snapshot_allocations_are_distinct_and_reserved() {
    let mut entries =
        std::collections::VecDeque::from([cached(&[1], 9, 0, 1), cached(&[2], 10, 1, 1)]);
    let mut reserved = std::collections::BTreeSet::new();
    let mut next = 9;
    let first =
        allocate_snapshot_slot_where(9, 10, &mut next, &mut entries, &mut reserved, |_| true);
    let second =
        allocate_snapshot_slot_where(9, 10, &mut next, &mut entries, &mut reserved, |_| true);
    assert_ne!(first, second, "two live requests received one snapshot row");
    assert_eq!(reserved, std::collections::BTreeSet::from([9, 10]));
    // The reclaim pass takes the LRU leaf first (slot 9, then slot 10), so
    // the last removal leaves the cursor on 9; a cursor left anywhere else
    // would mean the ring picked its victim by deque order again.
    assert_eq!(next, 9, "the reclaimed-row arm must advance the cursor");
}

/// A ring whose rows all belong to in-flight requests has no fallback row.
#[test]
fn snapshot_allocation_fails_closed_when_every_row_is_reserved() {
    let mut entries = std::collections::VecDeque::new();
    let mut reserved = std::collections::BTreeSet::from([9, 10]);
    let mut next = 9;
    assert_eq!(
        allocate_snapshot_slot_where(9, 10, &mut next, &mut entries, &mut reserved, |_| true),
        None
    );
}

/// #998 card c57916 arm (d): a ring whose every row is an exact checkpoint
/// whose only child is a reply leaf held outside the ring (a `--reply-ring` /
/// `--snapshot-overflow` virtual row) refused every admission — each row is a
/// parent, and the reply-only victim looks inside the ring. The allocator
/// retires the least-recently used such leaf and takes its parent's row; a
/// pinned leaf or a parent with a second child is never taken.
#[test]
fn snapshot_allocation_retires_an_outside_reply_leaf_for_its_parents_row() {
    let link = |parent, reply| {
        Some(crate::serve::cache::ChainLink {
            parent,
            reply,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        })
    };
    let mut entries = std::collections::VecDeque::new();
    for (slot, parent, reply, last_used) in [
        (9, None, false, 1),
        (10, None, false, 2),
        (11, None, false, 3),
        // 9's leaf is the oldest but pinned by a live restore.
        (100, Some(9), true, 4),
        (101, Some(10), true, 5),
        (102, Some(11), true, 6),
        // 11 also parents an exact child outside the ring.
        (103, Some(11), false, 7),
    ] {
        let mut entry = cached(&[slot as u32], slot, 0, 1);
        entry.link = link(parent, reply);
        entry.last_used = last_used;
        entry.in_use = slot == 100;
        entries.push_back(entry);
    }
    let mut reserved = std::collections::BTreeSet::new();
    let mut next = 9;
    assert_eq!(
        allocate_snapshot_slot_where(9, 11, &mut next, &mut entries, &mut reserved, |_| true),
        Some(10),
        "the unpinned LRU pair whose leaf is its parent's only child"
    );
    let slots: Vec<i64> = entries.iter().map(|entry| entry.slot).collect();
    assert_eq!(slots, vec![9, 11, 100, 102, 103], "10 and its leaf left");
    assert_eq!(reserved, std::collections::BTreeSet::from([10]));
    assert_eq!(
        allocate_snapshot_slot_where(9, 11, &mut next, &mut entries, &mut reserved, |_| true),
        None,
        "no other pair qualifies: 9's leaf is pinned, 11 has two children"
    );
}

/// A pinned LRU row is not a reclamation candidate. Once the only other
/// row is reserved, allocation fails instead of evicting the live source.
#[test]
fn snapshot_allocation_never_reclaims_a_live_restore() {
    let mut pinned = cached(&[2], 10, 1, 1);
    pinned.in_use = true;
    let mut entries = std::collections::VecDeque::from([cached(&[1], 9, 0, 1), pinned]);
    let mut reserved = std::collections::BTreeSet::new();
    let mut next = 9;
    assert_eq!(
        allocate_snapshot_slot_where(9, 10, &mut next, &mut entries, &mut reserved, |_| true),
        Some(9)
    );
    assert!(entries.iter().any(|entry| entry.slot == 10 && entry.in_use));
    assert_eq!(
        allocate_snapshot_slot_where(9, 10, &mut next, &mut entries, &mut reserved, |_| true),
        None
    );
}

/// F2/PX7: a fresh lane skips an entry's **stored** pages when its slice has
/// room above them; a genuinely full slice keeps the eviction fallback. The
/// storing request's larger window used to be skipped even though its tail
/// was not stored.
#[test]
fn fresh_lane_skips_a_published_stored_page() {
    let mut entries = std::collections::VecDeque::from([cached(&[1], 9, 0, 2)]);
    let base = free_page_base(&entries, 0, 1, Some(120)).unwrap();
    assert_eq!(base, 1, "only page 0 is stored; the window tail is free");
    lease_pages(&mut entries, [], base, 1, true).unwrap();
    assert!(entries.iter().any(|entry| entry.slot == 9));
    assert_eq!(
        free_page_base(&entries, 0, 1, Some(1)),
        None,
        "a slice with no room above the stored page falls back"
    );
}

/// Page eviction drops stale unpinned advertisements but never a source a
/// live restore still reads.
#[test]
fn page_eviction_honours_restore_pins() {
    let mut pinned = cached(&[1], 9, 0, 2);
    pinned.in_use = true;
    let mut entries =
        std::collections::VecDeque::from([pinned, cached(&[2], 10, 1, 2), cached(&[3], 11, 8, 2)]);
    evict_pages(&mut entries, 0, 4);
    assert_eq!(entries.len(), 2);
    assert!(entries.iter().any(|entry| entry.slot == 9 && entry.in_use));
    assert!(entries.iter().any(|entry| entry.slot == 11));
}

/// An inline single-path request can publish after initial admission but
/// before staging. The staging pass must invalidate that entry again, while
/// still refusing to overwrite a pinned source.
#[test]
fn staging_revalidates_fresh_pages_after_inline_publication() {
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.pages = vec![0, 1, 2];
    let lives = vec![lane];
    let mut entries =
        std::collections::VecDeque::from([cached(&[1], 20, 0, 3), cached(&[2], 21, 8, 2)]);
    evict_fresh_lane_pages(&mut entries, &lives).unwrap();
    assert!(!entries.iter().any(|entry| entry.slot == 20));
    assert!(entries.iter().any(|entry| entry.slot == 21));

    let mut pinned = cached(&[3], 22, 0, 3);
    pinned.in_use = true;
    entries.push_front(pinned);
    assert!(evict_fresh_lane_pages(&mut entries, &lives).is_err());
    assert!(entries.iter().any(|entry| entry.slot == 22 && entry.in_use));
}

/// A fresh sibling may not evict or write a range leased by a live restore.
#[test]
fn restored_pages_cannot_be_evicted_by_a_fresh_sibling() {
    let mut source = cached(&[1, 2], 9, 8, 4);
    source.in_use = true;
    let mut entries = std::collections::VecDeque::from([source]);
    let admitted = lease_pages(&mut entries, [(8, 4)], 8, 4, true);
    assert!(
        admitted.is_err(),
        "an overlapping fresh lease must be refused"
    );
    assert_eq!(entries.len(), 1, "refusal happens before cache eviction");
    assert!(
        entries[0].in_use,
        "the restored source must stay pinned and advertised"
    );
}

/// A hit that adopts an already leased base is refused, not converted into
/// a second writer of the same range.
#[test]
fn restored_hit_with_a_leased_base_is_refused() {
    let mut entries = std::collections::VecDeque::new();
    assert!(lease_pages(&mut entries, [(8, 4)], 8, 4, false).is_err());
    assert!(lease_pages(&mut entries, [(8, 4)], 12, 4, false).is_ok());
}

/// Two requests may not hold one physical page range: the second writer
/// would overwrite the first request's KV while it is still decoding. The
/// refusal must happen before any cache eviction, and an adjacent range is
/// still admissible.
#[test]
fn duplicate_page_leases_are_refused_before_staging() {
    let mut entries = std::collections::VecDeque::from([cached(&[1], 9, 16, 4)]);
    let mut admitted: Vec<(i64, usize)> = Vec::new();
    let base = 8;
    lease_pages(&mut entries, admitted.iter().copied(), base, 4, true)
        .expect("the first lease is free");
    admitted.push((base, 4));
    let err = lease_pages(&mut entries, admitted.iter().copied(), base, 4, true)
        .expect_err("the duplicate lease must be refused");
    assert!(
        err.to_string().contains("overlaps a live lane"),
        "the refusal names the live range: {err}"
    );
    assert_eq!(entries.len(), 1, "a refusal must not evict anything");
    lease_pages(&mut entries, admitted.iter().copied(), base + 4, 4, true)
        .expect("an adjacent range is disjoint");
}

/// The grammar mask buffer is RequestRow-indexed: a mask must land on the
/// lane's physical slot, not its compact position. Covers the exact-width
/// sub-wave (8,9) and a hole (0,2), each with a constrained and an
/// unconstrained lane.
#[test]
fn dense_grammar_masks_follow_the_physical_slot() {
    fn words_of(write: &ember_core::FrameWrite) -> Vec<u32> {
        write
            .data
            .as_ref()
            .expect("mask bytes")
            .chunks(4)
            .map(|word| u32::from_le_bytes(word.try_into().expect("one word")))
            .collect()
    }

    let writes = batch_grammar_writes([(8, Some(&[1u32, 2][..])), (9, None)], 2);
    assert_eq!(writes.len(), 2);
    assert_eq!(writes[0].buffer, "sampling_grammar_mask");
    assert_eq!(writes[0].offset, 8 * 2 * 4, "slot 8, not compact row 0");
    assert_eq!(words_of(&writes[0]), vec![1, 2]);
    assert_eq!(writes[1].offset, 9 * 2 * 4, "slot 9, not compact row 1");
    assert_eq!(words_of(&writes[1]), vec![u32::MAX; 2]);

    let writes = batch_grammar_writes([(0, None), (2, Some(&[3u32, 4][..]))], 2);
    assert_eq!(writes.len(), 2);
    assert_eq!(
        writes[0].offset, 0,
        "slot 0, not compact row 0 by luck only"
    );
    assert_eq!(words_of(&writes[0]), vec![u32::MAX; 2]);
    assert_eq!(writes[1].offset, 2 * 2 * 4, "slot 2, not compact row 1");
    assert_eq!(words_of(&writes[1]), vec![3, 4]);
}

/// `decode_batch`'s plan stages disabled mask rows at compact 0..n-1. A
/// sub-wave must replace those rows, not append physical rows beside them:
/// leaving the compact rows would write another group's slots even though
/// this launch reads its own physical rows.
#[test]
fn dense_batch_grammar_replaces_the_planned_compact_rows() {
    let mut first = test_live(pair().0);
    first.slot = 8;
    let mut second = test_live(pair().0);
    second.slot = 9;
    let disabled = vec![u32::MAX; 2];
    let mut frame = ember_core::Frame {
        writes: vec![
            crate::grammar_serve::mask_write(0, 0, 2, &disabled),
            crate::grammar_serve::mask_write(0, 1, 2, &disabled),
        ],
        host: Vec::new(),
        launch_streams: vec![None, None],
        launches: 1,
        unresolved: Vec::new(),
    };
    stage_batch_grammar(&mut frame, &[first, second], 2);
    let mut offsets: Vec<u64> = frame
        .writes
        .iter()
        .filter(|write| write.buffer == "sampling_grammar_mask")
        .map(|write| write.offset)
        .collect();
    offsets.sort_unstable();
    assert_eq!(
        offsets,
        vec![8 * 2 * 4, 9 * 2 * 4],
        "only the lanes' physical rows remain"
    );
}

/// A completion row left by a previous request in the same physical slot
/// is not this request's publication. The row is accepted only when both
/// its generation and this launch's sequence match; otherwise the sampler's
/// own pending write is the fallback (or no token for a pending-input
/// graph). This is the cross-assignment the C32 wave exposed: slot-only
/// attribution committed another lane's answer.
#[test]
fn a_stale_completion_row_is_not_committed_to_a_new_generation() {
    let mut lane = test_live(pair().0);
    lane.slot = 0;
    lane.resume.generation = 7;
    let lives = [lane];
    let stale = crate::session::BulkRow {
        tokens: vec![460],
        status: 1,
        pending: -1,
        generation: 6,
        sequence: 9,
    };
    let (sampled, terminal) = decode_readback(
        &lives,
        false,
        &[false],
        &[stale],
        9,
        |_| panic!("a non-rich lane must not read the row"),
        |_| panic!("a non-rich lane must not read pending"),
    );
    assert_eq!(
        sampled,
        [-1],
        "a previous request's row is not a publication"
    );
    assert!(!terminal[0]);

    // The staged sentinel makes a non-negative pending value this launch's
    // own sample, so a stale record can still be recovered from the page.
    let stale_with_pending = crate::session::BulkRow {
        tokens: vec![460],
        status: 1,
        pending: 20,
        generation: 6,
        sequence: 9,
    };
    let (sampled, _) = decode_readback(
        &lives,
        false,
        &[false],
        &[stale_with_pending],
        9,
        |_| panic!("a non-rich lane must not read the row"),
        |_| panic!("a non-rich lane must not read pending"),
    );
    assert_eq!(sampled, [20], "the pending page is this launch's own write");

    // The row must also be this launch's, not merely this generation's:
    // another launch in the other completion frame is not a publication.
    let other_step = crate::session::BulkRow {
        tokens: vec![41],
        status: 1,
        pending: -1,
        generation: 7,
        sequence: 8,
    };
    let (sampled, _) = decode_readback(
        &lives,
        false,
        &[false],
        &[other_step],
        9,
        |_| panic!("a non-rich lane must not read the row"),
        |_| panic!("a non-rich lane must not read pending"),
    );
    assert_eq!(sampled, [-1], "a row from another step is not this step's");
}

/// `sampled_prefill_tokens` never appends a non-sampling launch's row, and
/// accepts a record only for the lane's own generation.
#[test]
fn a_non_sampling_prefill_launch_publishes_nothing() {
    assert!(sampled_prefill_tokens(Some((vec![460], 7)), 7, -1, false, false).is_empty());
    assert_eq!(
        sampled_prefill_tokens(Some((vec![460], 7)), 7, -1, true, false),
        vec![460]
    );
    assert!(
        sampled_prefill_tokens(Some((vec![460], 6)), 7, -1, true, false).is_empty(),
        "a previous generation's row is not this lane's answer"
    );
    assert_eq!(
        sampled_prefill_tokens(Some((Vec::new(), 6)), 7, 20, true, false),
        vec![20],
        "a stale record falls back to this launch's pending sample"
    );
    assert!(
        sampled_prefill_tokens(Some((vec![460], 6)), 7, 20, true, true).is_empty(),
        "a pending-input graph's page is its input, never its publication"
    );
}

/// A finished physical slot leaves a hole: live slots [0, 2] read their
/// own rows, not compact positions [0, 1]. A second launch (8+2) or a
/// hole-bearing wave must not read the first group's rows, and the bulk
/// table is indexed by physical slot for exactly that reason: entry 1 is
/// the hole, and neither of this wave's lanes may read it.
#[test]
fn hole_wave_fallback_reads_the_lanes_physical_row() {
    let (first, _first_client) = pair();
    let (survivor, _survivor_client) = pair();
    let mut lives = vec![test_live(first), test_live(survivor)];
    lives[1].slot = 2;
    let bulk = vec![
        crate::session::BulkRow {
            tokens: Vec::new(),
            status: 1,
            pending: 10,
            generation: 1,
            sequence: 9,
        },
        crate::session::BulkRow {
            tokens: vec![7],
            status: 2,
            pending: 71,
            generation: 1,
            sequence: 9,
        },
        crate::session::BulkRow {
            tokens: Vec::new(),
            status: 1,
            pending: 99,
            generation: 1,
            sequence: 9,
        },
    ];
    let (sampled, terminal) = decode_readback(
        &lives,
        false,
        &[false, false],
        &bulk,
        9,
        |row| panic!("a non-rich lane must not read record {row}"),
        |row| panic!("a non-rich lane must not read pending {row}"),
    );
    assert_eq!(sampled, [10, 99], "slots 0 and 2, never the hole's row 1");
    assert_eq!(terminal, [false, false]);
}

/// A graph that consumes the pending page must not have the page read as a
/// publication when its record is empty: the page holds the *input* token.
/// The verdict is the record/status, so the row is `-1` (no publication)
/// and the decode loop's existing fail-closed check fires.
#[test]
fn a_pending_input_decode_does_not_read_its_input_as_a_publication() {
    let lives = [test_live(pair().0)];
    let rich = [false];
    let no_reads = |row: i64| -> (Vec<u32>, i64, i64, i64) {
        panic!("a non-rich lane must not read record {row}")
    };
    let no_pending = |row: i64| -> i64 { panic!("a non-rich lane must not read pending {row}") };
    let row = |tokens: Vec<u32>, status: i64| crate::session::BulkRow {
        tokens,
        status,
        pending: 7,
        generation: 1,
        sequence: 9,
    };
    let (sampled, terminal) = decode_readback(
        &lives,
        true,
        &rich,
        &[row(Vec::new(), 0)],
        9,
        &no_reads,
        &no_pending,
    );
    assert_eq!(sampled, [-1], "the consumed token is not a publication");
    assert_eq!(terminal, [false]);
    // A terminal record publishes no token by design; its status still
    // finishes the lane, so treating it as `-1` must not be a failure.
    let (sampled, terminal) = decode_readback(
        &lives,
        true,
        &rich,
        &[row(Vec::new(), 2)],
        9,
        &no_reads,
        &no_pending,
    );
    assert_eq!(sampled, [-1]);
    assert_eq!(terminal, [true]);
    // A real record token wins over the page in both modes.
    let (sampled, _) = decode_readback(
        &lives,
        true,
        &rich,
        &[row(vec![41], 1)],
        9,
        &no_reads,
        &no_pending,
    );
    assert_eq!(sampled, [41]);
}

/// Only a lane that needs the typed record (a logprob or a grammar
/// request) pays for the per-lane read; every other lane's tokens, status
/// and pending fallback come from the supplied bulk table.
#[test]
fn non_rich_rows_never_touch_the_per_row_readers() {
    let mut first = test_live(pair().0);
    first.slot = 0;
    let mut second = test_live(pair().0);
    second.slot = 2;
    let lives = [first, second];
    let bulk = vec![
        crate::session::BulkRow {
            tokens: vec![5, 6],
            status: 1,
            pending: -1,
            generation: 1,
            sequence: 9,
        },
        crate::session::BulkRow {
            tokens: vec![70],
            status: 2,
            pending: 70,
            generation: 1,
            sequence: 9,
        },
        crate::session::BulkRow {
            tokens: vec![8],
            status: 0,
            pending: -1,
            generation: 1,
            sequence: 9,
        },
    ];
    let mut records = Vec::new();
    let mut pendings = Vec::new();
    let (sampled, terminal) = decode_readback(
        &lives,
        false,
        &[false, true],
        &bulk,
        9,
        |row| {
            records.push(row);
            (Vec::new(), 2, 1, 9)
        },
        |row| {
            pendings.push(row);
            7
        },
    );
    assert_eq!(
        sampled,
        [6, 7],
        "bulk row 0, then the rich lane's pending page"
    );
    assert_eq!(terminal, [false, true]);
    assert_eq!(records, [2], "only the rich lane reads its record");
    assert_eq!(pendings, [2], "only the rich lane reads its pending page");
}

/// A prefetched launch is matched to its own request, not merely to a
/// reused physical slot. A replacement with a new generation must never
/// consume the previous owner's late row.
#[test]
fn an_inflight_row_is_matched_by_slot_and_generation() {
    let mut lane = test_live(pair().0);
    lane.slot = 2;
    lane.resume.generation = 7;
    let inflight = DenseInflight {
        sequence: 9,
        frame: 1,
        slots: vec![2],
        generations: vec![7],
        prefix_tags: vec![0],
        lease_tags: vec![0],
        event: None,
        timeline: None,
        engram: None,
        staged: None,
        plan_us: 0,
        stage_us: 0,
        build_us: 0,
        launch_us: 0,
    };
    assert_eq!(inflight.row_for(&lane), Some(0));
    assert!(inflight.covers(&[&lane]));
    lane.resume.generation = 8;
    assert_eq!(inflight.row_for(&lane), None);
    assert!(!inflight.covers(&[&lane]), "a reused slot is not covered");
    lane.resume.generation = 7;
    lane.slot = 3;
    assert_eq!(inflight.row_for(&lane), None, "a hole is not the row");
}

pub(crate) fn tag_probe_inflight(
    slots: Vec<i64>,
    generations: Vec<i64>,
    prefix_tags: Vec<u64>,
    lease_tags: Vec<u64>,
    destroys: Arc<std::sync::atomic::AtomicUsize>,
    waits: Arc<std::sync::atomic::AtomicUsize>,
) -> DenseInflight {
    DenseInflight {
        sequence: 9,
        frame: 1,
        slots,
        generations,
        prefix_tags,
        lease_tags,
        event: Some(DenseEvent::probe_counting(destroys, waits)),
        timeline: None,
        engram: None,
        staged: None,
        plan_us: 0,
        stage_us: 0,
        build_us: 0,
        launch_us: 0,
    }
}

/// #675 GPU (ember#603 c31281): the serial group round served the one-lane
/// C1 cells and priced `RoundCosts::observe` only, so the width
/// controller's `rounds()` stayed 0 and every choice stayed in
/// `CostCalibration` at the widest rung. This drives the production
/// planner and the serial commit's record method with the recorded
/// acceptance: the sampled cell must leave calibration and hold width 2-3,
/// the agent cell must move to and hold width 8.
#[test]
fn a_serial_group_round_feeds_the_width_controller() {
    use crate::mtp_serve::{RoundCosts, RoundKind};
    use crate::mtp_width::WIDTH_COST_CALIBRATION_SAMPLES;

    /// The P8 arm's post-sweep round p50 per width (ember#603 c30846), µs.
    fn round_cost(width: usize) -> u64 {
        match width {
            2 => 8_620,
            3 => 9_412,
            4 => 9_938,
            5 => 11_024,
            6 => 11_537,
            7 => 12_515,
            _ => 13_143,
        }
    }

    /// The recorded P8 post-sweep acceptance histogram, 650 width-8 rounds
    /// (ember#603 c30846): counts for `accepted = 0..=7`.
    const P8_ACCEPTED: [usize; 8] = [139, 84, 48, 45, 33, 71, 68, 162];

    fn p8_sequence() -> Vec<usize> {
        let mut sequence = Vec::new();
        for (accepted, count) in P8_ACCEPTED.iter().enumerate() {
            sequence.extend(std::iter::repeat_n(accepted, *count));
        }
        sequence
    }

    let catalog = crate::mtp_serve::packed_device_catalog(&[
        "packed-speculative1x8-drafts7-tokens2",
        "packed-speculative1x8-drafts7-tokens3",
        "packed-speculative1x8-drafts7-tokens4",
        "packed-speculative1x8-drafts7-tokens5",
        "packed-speculative1x8-drafts7-tokens6",
        "packed-speculative1x8-drafts7-tokens7",
        "packed-speculative1x8-drafts7-tokens8",
    ]);
    let policy = crate::mtp_serve::VerificationPolicy {
        draft_tokens: 7,
        adaptive: true,
        max_verification_tokens: 0,
        alpha: 1.0,
    };
    let (mut lane, _) = mtp_seam_lane(0, 53, 65, 512, 4096);
    // The first decode round is the only `fresh_request`; the calibration
    // branch runs before it anyway. Park the lane past it so every plan
    // after the sweep is a steady decision.
    lane.lane.generated = 30;

    // Sampled C1: the recorded 2.404 accepted drafts per width-8 round
    // (ember#603 c31281) is a low-acceptance cell for the model. It must
    // leave the cold prior and hold 2-3; the wide recensor probe is one
    // round in nine, so the narrow rung keeps >= 80 % post-calibration.
    let mut sampled = replay_serving(false, &[1, 2, 3], false);
    let costs = RoundCosts::new().with_ttl(Duration::MAX);
    sampled.mtp_round_costs = costs.clone();
    sampled.measured_round_costs = costs.clone();
    let mut sampled_widths = Vec::new();
    for _ in 0..101 {
        let plan = catalog
            .plan_with_costs(
                std::slice::from_ref(&lane),
                &policy,
                &sampled.serial_round_costs(),
            )
            .expect("the sampled cell plans");
        let width = plan.lengths[0].expect("one live lane is planned");
        let accepted = 2.min(width.saturating_sub(1));
        sampled.record_serial_spec_round(
            &plan.named.name,
            1,
            1 + accepted,
            1,
            width - 1,
            accepted,
            round_cost(width),
            RoundKind::Steady,
        );
        // The board installs the leader's live table as the world table on
        // every rank; a single-rank test loop is the leader and its own board.
        sampled.mtp_round_costs = sampled.measured_round_costs.clone();
        sampled_widths.push(width);
    }
    let estimate = sampled.mtp_round_costs.width_estimate();
    assert!(estimate.rounds() > 0, "the serial round fed the controller");
    for width in 2..=8 {
        assert!(
            estimate.cost_samples(width) >= WIDTH_COST_CALIBRATION_SAMPLES,
            "width {width} left calibration: {} samples",
            estimate.cost_samples(width)
        );
    }
    let post = &sampled_widths[WIDTH_COST_CALIBRATION_SAMPLES * 7..];
    assert!(
        sampled_widths[WIDTH_COST_CALIBRATION_SAMPLES * 7] <= 3,
        "the first post-calibration choice is narrow: {sampled_widths:?}"
    );
    let narrow = post.iter().filter(|width| **width <= 3).count();
    assert!(
        narrow * 5 >= post.len() * 4,
        "the sampled cell must choose <= 3 on >= 80 % of post-calibration \
             rounds: {narrow}/{} ({sampled_widths:?})",
        post.len()
    );

    // Agent acceptance: the recorded P8 histogram, spread over the cell by
    // a fixed coprime stride so the EWMA sees the recorded distribution
    // rather than one turn's run of rejects.
    let sequence = p8_sequence();
    let mut agent = replay_serving(false, &[1, 2, 3], false);
    agent.mtp_round_costs = costs.clone();
    agent.measured_round_costs = costs;
    let mut agent_widths = Vec::new();
    for round in 0..sequence.len() {
        let plan = catalog
            .plan_with_costs(
                std::slice::from_ref(&lane),
                &policy,
                &agent.serial_round_costs(),
            )
            .expect("the agent cell plans");
        let width = plan.lengths[0].expect("one live lane is planned");
        let accepted = sequence[(round * 271) % sequence.len()].min(width.saturating_sub(1));
        agent.record_serial_spec_round(
            &plan.named.name,
            1,
            1 + accepted,
            1,
            width - 1,
            accepted,
            round_cost(width),
            RoundKind::Steady,
        );
        // The board installs the leader's live table as the world table on
        // every rank; a single-rank test loop is the leader and its own board.
        agent.mtp_round_costs = agent.measured_round_costs.clone();
        agent_widths.push(width);
    }
    let estimate = agent.mtp_round_costs.width_estimate();
    assert!(
        estimate.rounds() >= sequence.len() as u64,
        "the agent rounds fed the controller: {}",
        estimate.rounds()
    );
    assert!(
        agent_widths.iter().rev().take(20).all(|width| *width == 8),
        "the agent cell holds the widest rung at the end: {:?}",
        &agent_widths[agent_widths.len() - 20..]
    );
}

/// The idle census without a profiler: a round's window runs from the
/// previous round's observed device end to its own launch, split at the
/// staging start. A cold pipe (`None`) claims no idle — the gap belongs to
/// whatever ran before the wave — but still prices its own pre-launch
/// work.
#[test]
fn an_idle_window_is_split_at_the_staging_start() {
    let end = std::time::Instant::now();
    let stage = end + std::time::Duration::from_micros(300);
    let launch = stage + std::time::Duration::from_micros(450);
    let warm = idle_window(Some(end), stage, launch);
    assert_eq!(warm.idle_us, Some(750), "the whole device-idle window");
    assert_eq!(warm.pre_us, 300, "readbacks + tail + boundary + plan");
    assert_eq!(warm.arm_us, 450, "staging + arming + gate + launch");
    assert_eq!(
        idle_window(None, stage, launch),
        IdleWindow {
            idle_us: None,
            pre_us: 0,
            arm_us: 450,
        },
        "a cold pipe reports no inherited window"
    );
}

/// An async-capable in-memory `KvClearDevice` mirroring `ember_cuda::Cuda`
/// (`supports_async_clear() == true`), recording stream-tagged async clears,
/// legacy sync clears, and stream fences separately.
struct AsyncRecordingClear {
    inner: RecordingClear,
    async_clears: std::cell::RefCell<Vec<(u64, u64, usize)>>,
    sync_clears: std::cell::RefCell<Vec<(u64, usize)>>,
}

impl AsyncRecordingClear {
    fn over(ranges: &[(u64, u64)]) -> Self {
        Self {
            inner: RecordingClear::over(ranges),
            async_clears: std::cell::RefCell::new(Vec::new()),
            sync_clears: std::cell::RefCell::new(Vec::new()),
        }
    }

    fn zeroed(&self, va: u64, len: u64) -> bool {
        self.inner.zeroed(va, len)
    }

    fn untouched(&self, va: u64, len: u64) -> bool {
        self.inner.untouched(va, len)
    }

    fn fences(&self) -> Vec<u64> {
        self.inner.fences.borrow().clone()
    }
}

impl crate::session::KvClearDevice for AsyncRecordingClear {
    fn clear_bytes(&self, va: u64, len: usize) -> anyhow::Result<()> {
        self.sync_clears.borrow_mut().push((va, len));
        self.inner.clear_bytes(va, len)
    }

    fn fence_stream(&self, stream: u64) -> anyhow::Result<()> {
        self.inner.fence_stream(stream)
    }

    fn supports_async_clear(&self) -> bool {
        true
    }

    fn clear_bytes_on(&self, stream: u64, va: u64, len: usize) -> anyhow::Result<()> {
        self.async_clears.borrow_mut().push((stream, va, len));
        self.inner.clear_bytes(va, len)
    }
}

#[test]
fn async_strict_clear_ops_collapse_fences_to_one_stream_sync_and_match_bytes() {
    let planes = two_planes();
    let ranges = &[(0x1000, 8 * 16), (0x2000, 8 * 32)];
    let legacy = RecordingClear::over(ranges);
    let async_dev = AsyncRecordingClear::over(ranges);
    let window: Vec<i32> = (0..4).collect();
    let empty = std::collections::VecDeque::new();

    assert_eq!(
        strict_clear_window_with(&legacy, 7, &planes, 16, 16, &window).unwrap(),
        strict_clear_window_with(&async_dev, 7, &planes, 16, 16, &window).unwrap()
    );
    assert_eq!(*legacy.fences.borrow(), vec![7, 0]);
    assert_eq!(async_dev.fences(), vec![7]);
    assert!(async_dev.sync_clears.borrow().is_empty());
    assert!(async_dev
        .async_clears
        .borrow()
        .iter()
        .all(|&(s, _, _)| s == 7));
    assert_eq!(*legacy.bytes.borrow(), *async_dev.inner.bytes.borrow());

    let legacy_span = RecordingClear::over(ranges);
    let async_span = AsyncRecordingClear::over(ranges);
    assert_eq!(
        strict_clear_span_with(&legacy_span, 3, &planes, 2, 4).unwrap(),
        strict_clear_span_with(&async_span, 3, &planes, 2, 4).unwrap()
    );
    assert_eq!(*legacy_span.fences.borrow(), vec![3, 0]);
    assert_eq!(async_span.fences(), vec![3]);
    assert_eq!(
        *legacy_span.bytes.borrow(),
        *async_span.inner.bytes.borrow()
    );

    let legacy_alias = RecordingClear::over(ranges);
    let async_alias = AsyncRecordingClear::over(ranges);
    assert_eq!(
        strict_release_alias_with(&legacy_alias, 5, &planes, Some(1..3), &empty).unwrap(),
        strict_release_alias_with(&async_alias, 5, &planes, Some(1..3), &empty).unwrap()
    );
    assert_eq!(*legacy_alias.fences.borrow(), vec![5, 0]);
    assert_eq!(async_alias.fences(), vec![5]);
    assert_eq!(
        *legacy_alias.bytes.borrow(),
        *async_alias.inner.bytes.borrow()
    );
}

#[test]
fn async_strict_batch_lanes_coalesces_pooled_and_static_with_zero_syncs() {
    let planes = two_planes();
    let ranges = &[(0x1000, 8 * 16), (0x2000, 8 * 32)];
    let pool = PagePool::with_hygiene(8, KvHygiene::Strict);
    let seed = pool.lease(3).unwrap();
    drop(seed);

    let make_lanes = || {
        let lease = pool.lease(3).unwrap();
        let pooled_ids: Vec<i32> = lease.pages().iter().map(|p| *p as i32).collect();
        let (c0, _k0) = pair();
        let mut l0 = test_live(c0);
        l0.resume.prefix_len = 16; // first page restored, next two newly owned
        l0.pages = pooled_ids;
        l0.pool_lease = Some(lease);

        let (c1, _k1) = pair();
        let mut l1 = test_live(c1);
        l1.resume.page_base = 4;
        l1.resume.prefix_len = 0;
        l1.pages = vec![4, 5, 6];
        vec![l0, l1]
    };

    let legacy = RecordingClear::over(ranges);
    let mut legacy_lanes = make_lanes();
    let legacy_cleared =
        strict_clear_batch_lanes_with(&legacy, 7, &planes, 16, &mut legacy_lanes).unwrap();
    // Re-dirty the pool pages so the async run starts from the exact same dirty state.
    drop(legacy_lanes);
    let re_seed = pool.lease(3).unwrap();
    drop(re_seed);

    let async_dev = AsyncRecordingClear::over(ranges);
    let mut async_lanes = make_lanes();
    let async_cleared =
        strict_clear_batch_lanes_with(&async_dev, 7, &planes, 16, &mut async_lanes).unwrap();

    assert_eq!(async_cleared, legacy_cleared);
    assert_eq!(
        *legacy.bytes.borrow(),
        *async_dev.inner.bytes.borrow(),
        "async coalesced batch clear must zero the exact same VRAM bytes as legacy"
    );
    assert!(
        async_dev.fences().is_empty(),
        "stream-ordered batch admission clear needs zero host syncs: {:?}",
        async_dev.fences()
    );
    assert_eq!(
        async_dev.async_clears.borrow().len(),
        planes.len(),
        "adjacent pooled [2,3] and static [4,5,6] lanes coalesce into 1 async memset per plane"
    );
    assert!(
        legacy.fences.borrow().len() >= 3,
        "legacy path performed per-lane syncs"
    );
    assert!(
        async_lanes[0]
            .pool_lease
            .as_ref()
            .unwrap()
            .clear_list()
            .is_empty(),
        "successful batch clear must consume pooled lease dirty marks"
    );
    // Out-of-bounds lane must refuse before writing any byte or clearing lease marks.
    let err_dev = AsyncRecordingClear::over(ranges);
    let (c_bad, _k_bad) = pair();
    let mut bad_lane = test_live(c_bad);
    bad_lane.resume.page_base = 7;
    bad_lane.pages = vec![7, 8]; // page 8 is OOB for 8-page plane
    let mut bad_lanes = vec![bad_lane];
    assert!(strict_clear_batch_lanes_with(&err_dev, 7, &planes, 16, &mut bad_lanes).is_err());
    assert!(err_dev.untouched(0x1000, 8 * 16));
    assert!(err_dev.untouched(0x2000, 8 * 32));
}

#[test]
fn async_clear_released_entries_batches_burst_to_one_fence_and_isolates_errors() {
    let planes = two_planes();
    let ranges = &[(0x1000, 8 * 16), (0x2000, 8 * 32)];
    let make_serving = || {
        let mut s = replay_serving(false, &[], false);
        s.hygiene = KvHygiene::Strict;
        s.kv_planes = planes.clone();
        s.stream = 11;
        // Survivor owns page 0 and alias 7..8.
        let mut surv = cached(&[1u32; 16], 1, 0, 1);
        surv.pages = vec![0];
        surv.snapshot_pages = 7..8;
        s.cached.push_back(surv);
        s
    };
    let make_entries = || {
        let mut e0 = cached(&[2u32; 32], 2, 0, 2);
        e0.pages = vec![0, 1, 2]; // 0 owned by survivor; 1, 2 clearable
        e0.snapshot_pages = 5..6;
        let mut e1 = cached(&[3u32; 32], 3, 0, 2);
        e1.pages = vec![2, 3]; // shares page 2 with e0
        e1.snapshot_pages = 6..8; // 7 owned by survivor; 6 clearable
        vec![e0, e1]
    };

    let legacy_dev = RecordingClear::over(ranges);
    let mut s_legacy = make_serving();
    s_legacy.clear_released_entries_with(&legacy_dev, make_entries());

    let async_dev = AsyncRecordingClear::over(ranges);
    let mut s_async = make_serving();
    s_async.clear_released_entries_with(&async_dev, make_entries());

    assert_eq!(
        *legacy_dev.bytes.borrow(),
        *async_dev.inner.bytes.borrow(),
        "batched async eviction burst must match legacy cleared bytes bit-for-bit"
    );
    assert_eq!(
        s_async.pages_cleared_on_reuse,
        s_legacy.pages_cleared_on_reuse
    );
    assert_eq!(s_async.alias_pages_cleared, s_legacy.alias_pages_cleared);
    assert_eq!(
        async_dev.fences(),
        vec![11],
        "entire 2-entry prefix+alias eviction burst fences once instead of 8 times"
    );
    assert_eq!(legacy_dev.fences.borrow().len(), 8);
    // Pages 1,2,3 and 5,6 are contiguous runs [1..4) and [5..7) -> 2 calls per plane = 4 calls.
    assert_eq!(async_dev.async_clears.borrow().len(), 4);
    assert!(async_dev.untouched(0x1000, 16), "survivor page 0 untouched");
    assert!(
        async_dev.untouched(0x1000 + 7 * 16, 16),
        "survivor alias 7 untouched"
    );

    // Partial error isolation: one bad entry (OOB page 9) must fall back so the
    // valid entry still clears cleanly while the bad entry is left failed.
    let err_dev = AsyncRecordingClear::over(ranges);
    let mut s_err = make_serving();
    let mut good = cached(&[4u32; 16], 4, 0, 1);
    good.pages = vec![4];
    let mut bad = cached(&[5u32; 16], 5, 0, 1);
    bad.pages = vec![9];
    s_err.clear_released_entries_with(&err_dev, vec![good, bad]);
    assert!(err_dev.zeroed(0x1000 + 4 * 16, 16));
    assert!(err_dev.zeroed(0x2000 + 4 * 32, 32));
    assert_eq!(s_err.pages_cleared_on_reuse, 1);
}

#[test]
fn async_clear_abandoned_lanes_batches_leases_and_aliases_to_one_fence() {
    let planes = two_planes();
    let ranges = &[(0x1000, 8 * 16), (0x2000, 8 * 32)];
    let dev = Rc::new(AsyncRecordingClear::over(ranges));
    let mut s = replay_serving(false, &[], false);
    s.hygiene = KvHygiene::Strict;
    s.kv_planes = planes.clone();
    s.stream = 13;
    s.snapshot_row_lo = 1;
    s.snapshot_pages = vec![5..6, 6..7];
    // Survivor owns alias 6..7 (slot 2), so only alias 5..6 (slot 1) may be cleared.
    let mut surv = cached(&[9u32; 16], 2, 0, 1);
    surv.snapshot_pages = 6..7;
    s.cached.push_back(surv);
    s.clear_probe = Some(dev.clone());

    let (c0, _k0) = pair();
    let mut l0 = test_live(c0);
    l0.resume.prefix_len = 16;
    l0.resume.snapshot_slot = 1;
    l0.pages = vec![0, 1, 2];

    let (c1, _k1) = pair();
    let mut l1 = test_live(c1);
    l1.resume.prefix_len = 0;
    l1.resume.snapshot_slot = 2;
    l1.pages = vec![3, 4];

    let mut lives = vec![l0, l1];
    s.clear_abandoned_lanes(&mut lives);

    assert_eq!(
        dev.fences(),
        vec![13],
        "abandoned wave clears all lanes + unowned aliases in one single fence"
    );
    for plane in &planes {
        assert!(
            dev.untouched(plane.va, plane.page_bytes),
            "restored page 0 survives"
        );
        assert!(
            dev.zeroed(plane.va + plane.page_bytes, 4 * plane.page_bytes),
            "pages 1..5 zeroed"
        );
        assert!(
            dev.zeroed(plane.va + 5 * plane.page_bytes, plane.page_bytes),
            "unowned alias 5 zeroed"
        );
        assert!(
            dev.untouched(plane.va + 6 * plane.page_bytes, plane.page_bytes),
            "survivor alias 6 untouched"
        );
    }
    assert_eq!(s.pages_cleared_on_reuse, 5);
    assert_eq!(s.alias_pages_cleared, 1);
}

#[test]
fn batched_idle_eviction_matches_sequential_oracle_across_chains_aliases_and_collapses_fences() {
    let planes = vec![
        crate::session::KvPlane {
            va: 0x1000,
            page_bytes: 16,
            pages: 32,
            ..Default::default()
        },
        crate::session::KvPlane {
            va: 0x2000,
            page_bytes: 32,
            pages: 32,
            ..Default::default()
        },
    ];
    let ranges = &[(0x1000, 32 * 16), (0x2000, 32 * 32)];

    let build_fixture = |use_async: bool| -> (
        Serving,
        Option<Rc<AsyncRecordingClear>>,
        Option<Rc<RecordingClear>>,
    ) {
        let mut s = replay_serving(false, &[], false);
        s.page_tokens = 16;
        s.stream = 19;
        s.cache_now_override = Some(100_000);
        s.hygiene = KvHygiene::Strict;
        s.kv_planes = planes.clone();
        let (async_dev, sync_dev) = if use_async {
            let d = Rc::new(AsyncRecordingClear::over(ranges));
            s.clear_probe = Some(d.clone());
            (Some(d), None)
        } else {
            let d = Rc::new(RecordingClear::over(ranges));
            s.clear_probe = Some(d.clone());
            (None, Some(d))
        };
        // Capacity 25 under Strict => 24 usable pages (pages 0..24; canary at 24).
        let pool = PagePool::with_hygiene(25, KvHygiene::Strict);

        // Chain A (inactive, depth 3, reply leaf on turn 2; 0-page exact leaf on turn 3):
        // evicting turn 3 (0 pages) + turn 2 (reply, 2 pages) unlocks turn 1 (2 pages) -> turn 0 (2 pages).
        let mut accum_a = Vec::new();
        for (depth, (slot, last_used, pages_n, reply, alias)) in [
            (10i64, 5u64, 2usize, false, 25u32..26),
            (11, 6, 2, false, 26..27),
            (12, 7, 2, true, 26..27), // shares alias 26..27 with slot 11
            (13, 8, 0, true, 27..28), // 0-page entry (lease: None)
        ]
        .into_iter()
        .enumerate()
        {
            let lease = if pages_n > 0 {
                let hold = pool.lease(pages_n).expect("chain A pages");
                accum_a.extend(hold.pages().iter().map(|&p| p as i32));
                Some(hold)
            } else {
                None
            };
            let mut e = cached(&[1], slot, 0, accum_a.len());
            e.pages = accum_a.clone();
            e.stored_pages = accum_a.len();
            e.lease = lease;
            e.snapshot_pages = alias;
            e.seq = depth as u64 + 1;
            e.last_used = last_used;
            e.last_active_ms = 10_000;
            e.link = Some(ChainLink {
                parent: if depth == 0 { None } else { Some(slot - 1) },
                reply,
                stored_alloc: depth as u64 + 1,
                stored_turns: depth as u64 + 1,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            });
            s.cached.push_back(e);
        }

        // Chain B (inactive, depth 2, interleaved priorities):
        let mut accum_b = Vec::new();
        for (depth, (slot, last_used, alias)) in [(20i64, 1u64, 28u32..29), (21, 9, 29..30)]
            .into_iter()
            .enumerate()
        {
            let hold = pool.lease(3).expect("chain B pages");
            accum_b.extend(hold.pages().iter().map(|&p| p as i32));
            let mut e = cached(&[2], slot, 0, accum_b.len());
            e.pages = accum_b.clone();
            e.stored_pages = accum_b.len();
            e.lease = Some(hold);
            e.snapshot_pages = alias;
            e.seq = 10 + depth as u64;
            e.last_used = last_used;
            e.last_active_ms = 10_000;
            e.link = Some(ChainLink {
                parent: if depth == 0 { None } else { Some(20) },
                reply: false,
                stored_alloc: 10 + depth as u64,
                stored_turns: depth as u64 + 1,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            });
            s.cached.push_back(e);
        }

        // Chain C (active window, unpinned, 2 turns × 3 pages):
        let mut accum_c = Vec::new();
        for (depth, (slot, last_used)) in [(30i64, 2u64), (31, 3)].into_iter().enumerate() {
            let hold = pool.lease(3).expect("chain C pages");
            accum_c.extend(hold.pages().iter().map(|&p| p as i32));
            let mut e = cached(&[3], slot, 0, accum_c.len());
            e.pages = accum_c.clone();
            e.stored_pages = accum_c.len();
            e.lease = Some(hold);
            e.seq = 20 + depth as u64;
            e.last_used = last_used;
            e.last_active_ms = 95_000; // inside CACHE_ACTIVE_WINDOW_MS
            e.link = Some(ChainLink {
                parent: if depth == 0 { None } else { Some(30) },
                reply: false,
                stored_alloc: 20 + depth as u64,
                stored_turns: depth as u64 + 1,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            });
            s.cached.push_back(e);
        }

        // Chain D (pinned leaf blocks parent from eviction):
        let mut accum_d = Vec::new();
        for (depth, (slot, in_use)) in [(40i64, false), (41, true)].into_iter().enumerate() {
            let hold = pool.lease(3).expect("chain D pages");
            accum_d.extend(hold.pages().iter().map(|&p| p as i32));
            let mut e = cached(&[4], slot, 0, accum_d.len());
            e.pages = accum_d.clone();
            e.stored_pages = accum_d.len();
            e.lease = Some(hold);
            e.seq = 30 + depth as u64;
            e.last_used = 1;
            e.last_active_ms = 1_000;
            e.in_use = in_use;
            e.link = Some(ChainLink {
                parent: if depth == 0 { None } else { Some(40) },
                reply: false,
                stored_alloc: 30 + depth as u64,
                stored_turns: depth as u64 + 1,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            });
            s.cached.push_back(e);
        }

        assert_eq!(pool.free_pages(), 0);
        s.kv_pool = Some(pool);
        (s, async_dev, sync_dev)
    };

    // Reference sequential oracle reproducing the pre-PR #64 one-by-one loop.
    let run_oracle = |s: &mut Serving, want_free: usize| -> usize {
        let mut evicted = 0;
        while s
            .kv_pool
            .as_ref()
            .is_some_and(|pool| pool.free_pages() < want_free)
        {
            let Some(index) = idle_victim_index(&s.cached, s.cache_now_ms()) else {
                break;
            };
            let slot = s.cached[index].slot;
            let mut removed = take_with_descendants(&mut s.cached, |entry| entry.slot == slot);
            s.prefix_hook.evicted();
            s.note_reply_releases(&removed, "idle");
            s.park_policy_victims(&mut removed);
            s.clear_released_entries_caused(removed, "idle");
            evicted += 1;
        }
        evicted
    };

    // 1. Async batched eviction vs sequential oracle across 14 pages (evicts 7 entries across chains A, B, C).
    let (mut oracle, oracle_dev, _) = build_fixture(true);
    let (mut batched, batched_dev, _) = build_fixture(true);
    let oracle_evicted = run_oracle(&mut oracle, 14);
    let batched_evicted = batched.evict_idle_prefixes_until(14);
    assert_eq!(batched_evicted, oracle_evicted);
    assert!(batched_evicted >= 6, "multi-victim batch exercised");
    assert_eq!(
        batched.cached.iter().map(|e| e.slot).collect::<Vec<_>>(),
        oracle.cached.iter().map(|e| e.slot).collect::<Vec<_>>(),
        "surviving deque order must match oracle exactly"
    );
    assert_eq!(
        batched.pages_cleared_on_reuse, oracle.pages_cleared_on_reuse,
        "parent-child chains must not double-count cleared prefix pages"
    );
    assert_eq!(
        batched.alias_pages_cleared, oracle.alias_pages_cleared,
        "shared aliases across evicted chain members must not double-count"
    );
    assert_eq!(
        batched.kv_pool.as_ref().unwrap().free_pages(),
        oracle.kv_pool.as_ref().unwrap().free_pages()
    );
    assert_eq!(
        *batched_dev.as_ref().unwrap().inner.bytes.borrow(),
        *oracle_dev.as_ref().unwrap().inner.bytes.borrow(),
        "cleared KV plane bytes must match byte-for-byte"
    );
    assert_eq!(
        batched_dev.as_ref().unwrap().fences(),
        vec![19],
        "multi-victim eviction collapses K fences into 1 stream sync"
    );
    assert!(
        oracle_dev.as_ref().unwrap().fences().len() > 1,
        "oracle used multiple fences"
    );

    // 2. Sync device fallback (`supports_async_clear() == false`) matches exact bytes and counts.
    let (mut sync_batched, _, sync_dev) = build_fixture(false);
    let sync_evicted = sync_batched.evict_idle_prefixes_until(14);
    assert_eq!(sync_evicted, oracle_evicted);
    assert_eq!(
        sync_batched.pages_cleared_on_reuse,
        oracle.pages_cleared_on_reuse
    );
    assert_eq!(sync_batched.alias_pages_cleared, oracle.alias_pages_cleared);
    assert_eq!(
        *sync_dev.as_ref().unwrap().bytes.borrow(),
        *oracle_dev.as_ref().unwrap().inner.bytes.borrow()
    );

    // 3. Frozen pool drains every unpinned entry cleanly without looping forever.
    let (mut frozen_s, _, _) = build_fixture(true);
    frozen_s.kv_pool.as_ref().unwrap().freeze();
    let frozen_evicted = frozen_s.evict_idle_prefixes_until(14);
    assert_eq!(
        frozen_evicted, 8,
        "all 8 unpinned entries drain while pinned chain D (slots 40, 41) survives"
    );
    assert_eq!(
        frozen_s.cached.iter().map(|e| e.slot).collect::<Vec<_>>(),
        vec![40, 41]
    );

    // 4. Synthetic duplicate-slot cache exercises the single-victim fallback identically.
    let mut dup_s = replay_serving(false, &[], false);
    let dup_pool = PagePool::new(4);
    for seq in [1u64, 2] {
        let hold = dup_pool.lease(1).unwrap();
        let mut e = cached(&[seq as u32], 7, 0, 1);
        e.pages = hold.pages().iter().map(|&p| p as i32).collect();
        e.stored_pages = 1;
        e.lease = Some(hold);
        e.seq = seq;
        e.last_used = seq;
        dup_s.cached.push_back(e);
    }
    dup_s.kv_pool = Some(dup_pool);
    assert_eq!(dup_s.evict_idle_prefixes_until(4), 1);
    assert!(dup_s.cached.is_empty());
}

#[test]
fn reuse_async_clears_only_dirty_reused_pages_on_stream_with_zero_fences_and_no_release_clear() {
    let planes = two_planes();
    let ranges = &[(0x1000, 8 * 16), (0x2000, 8 * 32)];
    let dev = Rc::new(AsyncRecordingClear::over(ranges));
    let pool = PagePool::with_hygiene(8, KvHygiene::ReuseAsync);
    assert_eq!(
        pool.stats().reserved_pages,
        0,
        "reuse-async must not withhold physical page 0"
    );

    let mut serving = replay_serving(false, &[], false);
    serving.stream = 19;
    serving.hygiene = KvHygiene::ReuseAsync;
    serving.kv_planes = planes.clone();
    serving.kv_pool = Some(pool.clone());
    serving.clear_probe = Some(dev.clone());

    // 1. Fresh first-use lease has an empty clear_list -> zero memsets and zero fences.
    let mut first = pool.lease(3).expect("first 3 pages");
    assert!(first.clear_list().is_empty());
    serving.clear_lease_pages(&mut first);
    assert!(dev.async_clears.borrow().is_empty());
    assert!(dev.sync_clears.borrow().is_empty());
    assert!(dev.fences().is_empty());
    assert_eq!(serving.pages_cleared_on_reuse, 0);

    // 2. Releasing via `release_leased_pages` under ReuseAsync must NOT clear or fence;
    //    it only returns the pages and marks them dirty in the pool bitset.
    let reused_ids: Vec<u64> = first.pages().to_vec();
    serving.release_leased_pages(first);
    assert!(
        dev.async_clears.borrow().is_empty(),
        "reuse-async must do zero GPU work on release"
    );
    assert!(dev.fences().is_empty());
    assert_eq!(serving.pages_cleared_on_reuse, 0);

    // 3. Re-leasing 4 pages gets the 3 dirty reused ids + 1 clean fresh id:
    //    only the 3 dirty ids are cleared via stream-ordered async memsets on
    //    `serving.stream` with ZERO host `fence_stream` calls.
    let mut second = pool.lease(4).expect("3 dirty + 1 fresh");
    assert_eq!(second.clear_list(), reused_ids.as_slice());
    let fresh_id = second
        .pages()
        .iter()
        .copied()
        .find(|id| !reused_ids.contains(id))
        .expect("one never-used page");
    serving.clear_lease_pages(&mut second);
    assert!(
        dev.fences().is_empty(),
        "reuse-async must enqueue zero cuStreamSynchronize fences"
    );
    assert!(dev.sync_clears.borrow().is_empty());
    assert!(
        !dev.async_clears.borrow().is_empty()
            && dev.async_clears.borrow().iter().all(|&(s, _, _)| s == 19),
        "all clears must target serving.stream"
    );
    assert!(second.clear_list().is_empty());
    assert_eq!(serving.pages_cleared_on_reuse, 3);
    assert_eq!(pool.stats().pages_cleared_on_reuse, 3);
    for plane in &planes {
        for &id in &reused_ids {
            assert!(dev.zeroed(plane.va + id * plane.page_bytes, plane.page_bytes));
        }
        assert!(
            dev.untouched(plane.va + fresh_id * plane.page_bytes, plane.page_bytes),
            "fresh never-used page must not be redundantly cleared"
        );
    }

    // 4. `window_page_deficit` stays active under ReuseAsync (unlike Strict).
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.pages = vec![0];
    lane.ids = std::sync::Arc::new(vec![1; 32]);
    lane.pool_lease = Some(second);
    assert!(
        serving.window_page_deficit(&lane).is_some(),
        "reuse-async keeps pipelined successor window funding enabled"
    );
    serving.hygiene = KvHygiene::Strict;
    assert!(
        serving.window_page_deficit(&lane).is_none(),
        "strict control still disables window_page_deficit"
    );

    // 5. Releasing a finished lane under ReuseAsync also pays zero GPU clears/fences.
    serving.hygiene = KvHygiene::ReuseAsync;
    let clears_before = dev.async_clears.borrow().len();
    serving.release_lane_pages(&mut lane);
    assert_eq!(dev.async_clears.borrow().len(), clears_before);
    assert!(dev.fences().is_empty());

    // 6. Narrow follower mirror tail/decode allocation (`alloc_rank_mirror_page_for_write`)
    //    clears dirty reused pages asynchronously on `serving.stream` with zero fences.
    drop(lane.pool_lease.take());
    let mut fallback_next = 900u32;
    let (_pid, mirror_lease) = serving
        .alloc_rank_mirror_page_for_write(&mut fallback_next)
        .expect("mirror page lease");
    let mirror_lease = mirror_lease.expect("pooled mirror lease");
    assert!(
        mirror_lease.clear_list().is_empty(),
        "mirror write allocation must consume dirty bits via clear_lease_pages"
    );
    assert!(
        dev.async_clears.borrow().len() > clears_before,
        "reused dirty mirror page must enqueue async clear on serving.stream"
    );
    assert!(dev.fences().is_empty());
}

#[test]
fn reuse_async_batch_clear_coalesces_only_dirty_lanes_with_zero_fences_and_falls_back_on_sync() {
    let planes = two_planes();
    let ranges = &[(0x1000, 8 * 16), (0x2000, 8 * 32)];
    let pool = PagePool::with_hygiene(8, KvHygiene::ReuseAsync);

    // Make pages 0..2 dirty, keep pages 2..4 clean.
    let dirty_seed = pool.lease(2).expect("seed 2 pages");
    let dirty_ids: Vec<u64> = dirty_seed.pages().to_vec();
    drop(dirty_seed);

    let l0 = pool.lease(2).expect("reused dirty pages");
    let l1 = pool.lease(2).expect("fresh clean pages");
    assert_eq!(l0.clear_list(), dirty_ids.as_slice());
    assert!(l1.clear_list().is_empty());

    let (c0, _k0) = pair();
    let mut lane0 = test_live(c0);
    lane0.pool_lease = Some(l0);
    let (c1, _k1) = pair();
    let mut lane1 = test_live(c1);
    lane1.pool_lease = Some(l1);
    let mut lives = vec![lane0, lane1];

    let async_dev = AsyncRecordingClear::over(ranges);
    let cleared = reuse_async_clear_batch_lanes_with(&async_dev, 23, &planes, &mut lives).unwrap();
    assert_eq!(cleared, 2);
    assert!(async_dev.fences().is_empty());
    assert!(async_dev.sync_clears.borrow().is_empty());
    assert!(async_dev
        .async_clears
        .borrow()
        .iter()
        .all(|&(s, _, _)| s == 23));
    assert!(lives[0]
        .pool_lease
        .as_ref()
        .unwrap()
        .clear_list()
        .is_empty());
    // Re-running on already-cleared leases is a zero-work no-op.
    let again = reuse_async_clear_batch_lanes_with(&async_dev, 23, &planes, &mut lives).unwrap();
    assert_eq!(again, 0);

    // Sync device fallback (`supports_async_clear() == false`) still clears & fences safely.
    let sync_dev = RecordingClear::over(ranges);
    let sync_cleared = async_clear_ids_with(&sync_dev, 29, &planes, &[1, 3]).unwrap();
    assert_eq!(sync_cleared, 2);
    assert_eq!(*sync_dev.fences.borrow(), vec![29, 0]);
    for plane in &planes {
        assert!(sync_dev.zeroed(plane.va + plane.page_bytes, plane.page_bytes));
        assert!(sync_dev.zeroed(plane.va + 3 * plane.page_bytes, plane.page_bytes));
    }
}

#[test]
fn reuse_async_failed_clear_leaves_dirty_bits_marked_fail_closed() {
    struct FailingAsyncClear;
    impl crate::session::KvClearDevice for FailingAsyncClear {
        fn clear_bytes(&self, _va: u64, _len: usize) -> anyhow::Result<()> {
            anyhow::bail!("injected sync clear failure")
        }
        fn fence_stream(&self, _stream: u64) -> anyhow::Result<()> {
            Ok(())
        }
        fn supports_async_clear(&self) -> bool {
            true
        }
        fn clear_bytes_on(&self, _stream: u64, _va: u64, _len: usize) -> anyhow::Result<()> {
            anyhow::bail!("injected async clear failure")
        }
    }

    let pool = PagePool::with_hygiene(4, KvHygiene::ReuseAsync);
    let first = pool.lease(2).expect("seed");
    let expected: Vec<u64> = first.pages().to_vec();
    drop(first);

    let mut second = pool.lease(2).expect("reused");
    let mut serving = replay_serving(false, &[], false);
    serving.hygiene = KvHygiene::ReuseAsync;
    serving.kv_planes = two_planes();
    serving.kv_pool = Some(pool.clone());
    serving.clear_probe = Some(Rc::new(FailingAsyncClear));

    serving.clear_lease_pages(&mut second);
    assert_eq!(
        second.clear_list(),
        expected.as_slice(),
        "failed clear must keep lease dirty"
    );
    assert_eq!(serving.pages_cleared_on_reuse, 0);
    drop(second);
    let third = pool.lease(2).expect("re-leased after failure");
    assert_eq!(
        third.clear_list(),
        expected.as_slice(),
        "dirty pages remain marked for the next lease to retry"
    );
}

#[test]
fn alloc_rank_mirror_pages_for_write_batches_clears_evicts_and_respects_vram_tier() {
    let planes = two_planes();
    let ranges = &[(0x1000, 8 * 16), (0x2000, 8 * 32)];
    let pool = PagePool::with_hygiene(8, KvHygiene::ReuseAsync);

    // Dirty all 8 pages in one contiguous seed lease, then release.
    let seed = pool.lease(8).expect("seed 8 dirty pages");
    drop(seed);

    let dev = Rc::new(AsyncRecordingClear::over(ranges));
    let mut serving = replay_serving(false, &[], false);
    serving.hygiene = KvHygiene::ReuseAsync;
    serving.kv_planes = planes.clone();
    serving.kv_pool = Some(pool.clone());
    serving.clear_probe = Some(dev.clone());

    // 1. Batch-allocating 6 dirty pages must coalesce the contiguous run into
    //    ONE async clear per KV plane (2 clears total, NOT 6 × 2 = 12),
    //    return 6 independent 1-page clean leases, and release 1 page at a time.
    let mut fallback = 900u32;
    let mut leased = serving
        .alloc_rank_mirror_pages_for_write(6, &mut fallback)
        .expect("batch lease 6 mirror pages");
    assert_eq!(leased.len(), 6);
    assert_eq!(pool.free_pages(), 2);
    assert_eq!(
        dev.async_clears.borrow().len(),
        planes.len(),
        "6 contiguous dirty mirror pages must coalesce into 1 async clear per plane"
    );
    assert!(dev.fences().is_empty());
    for (pid, lease) in &leased {
        let l = lease.as_ref().expect("1-page lease");
        assert_eq!(l.len(), 1);
        assert_eq!(l.pages()[0], u64::from(*pid));
        assert!(l.clear_list().is_empty());
    }
    // Dropping a single split lease returns exactly 1 page to the pool.
    let _ = leased.pop();
    assert_eq!(pool.free_pages(), 3);
    drop(leased);
    assert_eq!(pool.free_pages(), 8);

    // 2. Eviction headroom: park 5 unpinned peer_block_cache pages (leaving 3
    //    free) and request 5 mirror pages -> must evict only the 2 missing
    //    peer pages and preserve the remaining 3 warm peer blocks.
    for i in 0..5u8 {
        let l = pool.lease(1).expect("peer page");
        let pid = l.pages()[0] as u32;
        serving.peer_block_cache.insert([i + 1; 16], pid, Some(l));
    }
    assert_eq!(pool.free_pages(), 3);
    assert_eq!(serving.peer_block_cache.len(), 5);
    let evicted_batch = serving
        .alloc_rank_mirror_pages_for_write(5, &mut fallback)
        .expect("evict exact deficit from peer_block_cache");
    assert_eq!(evicted_batch.len(), 5);
    assert_eq!(
        serving.peer_block_cache.len(),
        3,
        "batch mirror alloc must evict only the 2-page deficit from peer_block_cache"
    );
    drop(evicted_batch);

    // 3. Two-Tier Host-VMM pool: batch allocation must strictly lease PageTier::Vram
    //    and fail closed when VRAM lacks `count` even if Host-VMM has ample pages.
    let tiered = PagePool::with_tiers(
        6,
        32,
        KvHygiene::ReuseAsync,
        ember_core::PageAllocPolicy::default(),
    );
    serving.kv_pool = Some(tiered.clone());
    serving.peer_block_cache = Default::default();
    assert!(
        serving
            .alloc_rank_mirror_pages_for_write(8, &mut fallback)
            .is_err(),
        "Two-Tier VMM batch mirror alloc must refuse when VRAM has < count pages"
    );
    assert_eq!(tiered.tier_stats().host_vmm_in_use, 0);
    let vram_batch = serving
        .alloc_rank_mirror_pages_for_write(6, &mut fallback)
        .expect("6 VRAM mirror pages");
    assert_eq!(vram_batch.len(), 6);
    assert_eq!(tiered.tier_stats().vram_in_use, 6);
    assert_eq!(tiered.tier_stats().host_vmm_in_use, 0);
    drop(vram_batch);

    // 4. Single-tier idle prefix eviction when `0 < free_now < count` and
    //    `missing <= free_now` (regression for passing delta instead of target
    //    floor to `evict_idle_prefixes_until`): 8 total pages, 5 held by idle
    //    prefixes (3 free), request 6 (`missing = 3 <= free_now = 3`).
    serving.kv_pool = Some(pool.clone());
    serving.peer_block_cache = Default::default();
    serving.cached.clear();
    for (seq, (slot, n_pages)) in [(10i64, 2usize), (11, 2), (12, 1)].into_iter().enumerate() {
        let hold = pool.lease(n_pages).expect("idle prefix lease");
        let mut e = cached(&[seq as u32 + 1], slot, 0, n_pages);
        e.pages = hold.pages().iter().map(|&p| p as i32).collect();
        e.stored_pages = n_pages;
        e.lease = Some(hold);
        e.seq = seq as u64 + 1;
        e.last_used = seq as u64 + 1;
        serving.cached.push_back(e);
    }
    assert_eq!(pool.free_pages(), 3);
    let evicted_single = serving
        .alloc_rank_mirror_pages_for_write(6, &mut fallback)
        .expect("evict_idle_prefixes_until must reach absolute target floor count=6");
    assert_eq!(evicted_single.len(), 6);
    assert_eq!(pool.free_pages(), 1);
    drop(evicted_single);
    serving.cached.clear();

    // 5. Two-Tier VMM idle VRAM prefix eviction when `0 < vram_free < count`
    //    and `missing < vram_free`: 6 VRAM + 32 Host-VMM, 3 VRAM held by idle
    //    VRAM prefixes (3 VRAM free), request 5 (`missing = 2 < vram_free = 3`).
    serving.kv_pool = Some(tiered.clone());
    for (seq, (slot, n_pages)) in [(20i64, 2usize), (21, 1)].into_iter().enumerate() {
        let hold = tiered
            .lease_in_tier(ember_core::PageTier::Vram, n_pages)
            .expect("idle VRAM prefix lease");
        let mut e = cached(&[seq as u32 + 10], slot, 0, n_pages);
        e.pages = hold.pages().iter().map(|&p| p as i32).collect();
        e.stored_pages = n_pages;
        e.lease = Some(hold);
        e.seq = seq as u64 + 1;
        e.last_used = seq as u64 + 1;
        serving.cached.push_back(e);
    }
    assert_eq!(tiered.tier_stats().vram_free, 3);
    let evicted_vram = serving
        .alloc_rank_mirror_pages_for_write(5, &mut fallback)
        .expect("evict_idle_vram_prefixes_until must reach absolute target floor count=5");
    assert_eq!(evicted_vram.len(), 5);
    assert_eq!(tiered.tier_stats().vram_in_use, 6);
    assert_eq!(tiered.tier_stats().host_vmm_in_use, 0);
    drop(evicted_vram);
}
