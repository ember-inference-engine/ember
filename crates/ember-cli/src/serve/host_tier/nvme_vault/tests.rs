use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use crate::prefix_cache::{
    CacheSalt, ContinuationMode, PackageIdentity, PrefixIdentity, RenderIdentity,
};
use crate::serve::cache::{ChainLink, PrefixBoot};
use crate::serve::continuations::AnchorPinKey;
use crate::serve::tests::{replay_serving, test_boot};
use crate::session_cache::BlockChain;

fn unique_vault_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "ember-nvme-vault-test-{}-{}-{tag}",
        std::process::id(),
        id
    ))
}

fn make_meta(
    boot: Option<&PrefixBoot>,
    tokens: &[u32],
    page_tokens: u32,
    arm: StateArm,
    origin: [u8; 32],
) -> CachedPrefix {
    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };
    let key = if let Some(b) = boot {
        b.key(tokens.to_vec(), render)
    } else {
        PackageIdentity::new(PrefixIdentity {
            tokens: tokens.to_vec().into(),
            render,
            images: Vec::new(),
            page_tokens,
        })
    };
    let chain = Some(Arc::new(BlockChain::new(
        (page_tokens as usize).max(1),
        key.domain_digest(),
        tokens,
    )));
    let pages = tokens.len() / (page_tokens as usize).max(1);
    CachedPrefix {
        key,
        slot: 0,
        page_base: 0,
        pages: Vec::new(),
        lease: None,
        stored_pages: pages,
        page_count: pages,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some(origin),
        seq: 1,
        last_used: 1,
        last_active_ms: 0,
        arm,
        chain,
        link: Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        }),
        writer: Some((1, 1)),
    }
}

fn make_image(
    pages: usize,
    page_bytes: u64,
    page_tokens: u32,
    row_bytes: usize,
    seed: u8,
) -> HostImage {
    let total = pages * (page_bytes as usize) + row_bytes;
    let payload: Vec<u8> = (0..total)
        .map(|i| seed.wrapping_add((i % 251) as u8))
        .collect();
    HostImage::test_payload(payload, vec![page_bytes], page_tokens, row_bytes)
        .expect("valid sealed HostImage")
}

fn make_record(
    origin: [u8; 32],
    meta: CachedPrefix,
    image: HostImage,
    backing_key: Option<BackingStoreKey>,
    session: Option<SessionKey>,
) -> HostRecord {
    HostRecord {
        id: 0,
        origin,
        meta,
        image: Arc::new(image),
        pages_kind: RecordPages::Full,
        backing_key,
        peer_sourced: false,
        session,
    }
}

#[test]
fn vault_rejects_zero_budget() {
    let dir = unique_vault_dir("zero-budget");
    assert!(NvmeVault::new(NvmeVaultConfig::new(dir.clone(), 0)).is_err());
    assert!(!dir.exists());
}

#[test]
fn ram_eviction_spills_to_nvme_and_restores_bit_exact() {
    let dir = unique_vault_dir("spill-restore");
    let page_bytes = 256u64;
    let row_bytes = 64usize;
    let pages = 4usize;
    let img1 = make_image(pages, page_bytes, 4, row_bytes, 0x11);
    let expected_bytes = img1.payload_slice().to_vec();
    let expected_digest = img1.digest();
    let rec1_meta = make_meta(None, &[1; 16], 4, StateArm::Speculative, [0xA1; 32]);
    let bk = BackingStoreKey::for_checkpoint(
        [0x55; 32],
        StateArm::Speculative,
        4,
        std::iter::once(page_bytes),
        row_bytes,
        Some("tenant-alpha"),
    );
    let rec1 = make_record([0xA1; 32], rec1_meta, img1, Some(bk), None);
    let rec1_ram_bytes = rec1.bytes();

    // Size RAM bound so rec1 fits, but adding rec2 evicts rec1 into the NVMe vault.
    let mut tier = HostTier::with_bound(rec1_ram_bytes + 64);
    tier.attach_nvme_vault(NvmeVaultConfig::new(dir.clone(), 1 << 20))
        .expect("attach vault");
    let metrics_handle = tier
        .nvme_vault_metrics()
        .expect("vault metrics handle attached");
    assert_eq!(metrics_handle.snapshot().records, 0);
    assert!(tier.insert_record(rec1));
    assert_eq!(tier.records.len(), 1);
    assert!(tier.nvme_vault.as_ref().unwrap().is_empty());

    let img2 = make_image(pages, page_bytes, 4, row_bytes, 0x22);
    let rec2_meta = make_meta(None, &[2; 16], 4, StateArm::Speculative, [0xA2; 32]);
    let rec2 = make_record([0xA2; 32], rec2_meta, img2, Some(bk), None);
    assert!(tier.insert_record(rec2));
    assert_eq!(tier.records.len(), 1);

    // Wait for background NVMe spill to commit.
    let vault = tier.nvme_vault.as_mut().unwrap();
    vault.flush_background();
    assert_eq!(metrics_handle.snapshot().records, 1);
    assert_eq!(vault.len(), 1);
    assert_eq!(vault.live_bytes(), expected_bytes.len() as u64);

    // Exercise origin-keyed prefetch through `HostTier` wrapper too.
    assert!(tier.prefetch_vault_origin([0xA1; 32]));
    let vault = tier.nvme_vault.as_mut().unwrap();
    vault.flush_background();

    let vault_id = *vault.origin_to_id.get(&[0xA1; 32]).expect("origin vaulted");
    assert_ne!(vault_id & VAULT_CANDIDATE_ID_BIT, 0);
    assert_eq!(vault_id & PEER_CANDIDATE_ID_BIT, 0);
    let kv_path = vault.entries.get(&vault_id).unwrap().path.clone();
    assert!(kv_path.exists());

    // Restore and verify bit-exact bytes, digest, BackingStoreKey, and unlinking.
    let restored = vault
        .take_and_load(vault_id, 99)
        .expect("verified vault read")
        .expect("vault entry present");
    assert_eq!(restored.id, 99);
    assert_eq!(restored.origin, [0xA1; 32]);
    assert_eq!(restored.backing_key, Some(bk));
    assert_eq!(restored.image.payload_slice(), expected_bytes.as_slice());
    assert_eq!(restored.image.digest(), expected_digest);
    assert!(!kv_path.exists(), "restored .kv file must be unlinked");

    let snap = vault.metrics_snapshot();
    assert_eq!(snap.spills_total, 1);
    assert_eq!(snap.restores_total, 1);
    assert_eq!(snap.restore_bytes_total, expected_bytes.len() as u64);
    assert_eq!(snap.records, 0);
    assert_eq!(snap.bytes, 0);
    assert_eq!(snap.corrupt_rejects_total, 0);
}

#[test]
fn vault_enforces_disk_budget_via_lru_eviction_and_unlinks_files() {
    let dir = unique_vault_dir("lru-evict");
    let img_len = (4 * 256 + 64) as u64;
    let mut vault =
        NvmeVault::new(NvmeVaultConfig::new(dir.clone(), img_len * 2)).expect("create vault");

    let mut paths = Vec::new();
    for i in 1u8..=4 {
        let origin = [i; 32];
        let meta = make_meta(None, &[u32::from(i); 16], 4, StateArm::Dense, origin);
        let rec = make_record(origin, meta, make_image(4, 256, 4, 64, i), None, None);
        assert!(vault.enqueue_spill(&rec));
        vault.flush_background();
        let id = *vault.origin_to_id.get(&origin).expect("spilled");
        paths.push(vault.entries.get(&id).unwrap().path.clone());
    }

    assert_eq!(vault.len(), 2);
    assert_eq!(vault.live_bytes(), img_len * 2);
    assert!(!vault.origin_to_id.contains_key(&[1; 32]));
    assert!(!vault.origin_to_id.contains_key(&[2; 32]));
    assert!(vault.origin_to_id.contains_key(&[3; 32]));
    assert!(vault.origin_to_id.contains_key(&[4; 32]));
    assert!(!paths[0].exists(), "evicted file 1 must be unlinked");
    assert!(!paths[1].exists(), "evicted file 2 must be unlinked");
    assert!(paths[2].exists());
    assert!(paths[3].exists());

    let snap = vault.metrics_snapshot();
    assert_eq!(snap.spills_total, 4);
    assert_eq!(snap.evictions_total, 2);
    assert_eq!(snap.records, 2);
}

#[test]
fn vault_fails_closed_on_payload_header_truncation_junk_and_key_tamper() {
    let dir = unique_vault_dir("corruption");
    let mut vault =
        NvmeVault::new(NvmeVaultConfig::new(dir.clone(), 4 << 20)).expect("create vault");
    let bk = BackingStoreKey::for_checkpoint(
        [0x77; 32],
        StateArm::Speculative,
        4,
        std::iter::once(256u64),
        64,
        Some("tenant-secure"),
    );

    let spill_one = |vault: &mut NvmeVault, tag: u8| -> (u64, PathBuf) {
        let origin = [tag; 32];
        let meta = make_meta(
            None,
            &[u32::from(tag); 16],
            4,
            StateArm::Speculative,
            origin,
        );
        let rec = make_record(origin, meta, make_image(4, 256, 4, 64, tag), Some(bk), None);
        assert!(vault.enqueue_spill(&rec));
        vault.flush_background();
        let id = *vault.origin_to_id.get(&origin).expect("spilled");
        let path = vault.entries.get(&id).unwrap().path.clone();
        (id, path)
    };

    // 1. Payload byte flip.
    let (id1, p1) = spill_one(&mut vault, 1);
    {
        let mut f = OpenOptions::new().read(true).write(true).open(&p1).unwrap();
        let len = f.metadata().unwrap().len();
        f.seek(SeekFrom::Start(len - 5)).unwrap();
        f.write_all(&[0xFF]).unwrap();
    }
    assert!(vault.take_and_load(id1, 10).is_err());
    assert!(!p1.exists(), "corrupt payload file must be unlinked");

    // 2. Header byte flip (inside magic/origin).
    let (id2, p2) = spill_one(&mut vault, 2);
    {
        let mut f = OpenOptions::new().read(true).write(true).open(&p2).unwrap();
        f.seek(SeekFrom::Start(16)).unwrap();
        f.write_all(&[0xEE]).unwrap();
    }
    assert!(vault.take_and_load(id2, 11).is_err());
    assert!(!p2.exists());

    // 3. Truncated payload.
    let (id3, p3) = spill_one(&mut vault, 3);
    {
        let f = OpenOptions::new().write(true).open(&p3).unwrap();
        let len = f.metadata().unwrap().len();
        f.set_len(len - 17).unwrap();
    }
    assert!(vault.take_and_load(id3, 12).is_err());
    assert!(!p3.exists());

    // 4. Trailing junk bytes appended.
    let (id4, p4) = spill_one(&mut vault, 4);
    {
        let mut f = OpenOptions::new().append(true).open(&p4).unwrap();
        f.write_all(&[0x42]).unwrap();
    }
    assert!(vault.take_and_load(id4, 13).is_err());
    assert!(!p4.exists());

    // 5. BackingStoreKey mismatch rewritten with valid header digest (cross-tenant tamper).
    let (id5, p5) = spill_one(&mut vault, 5);
    {
        let mut raw = fs::read(&p5).unwrap();
        // Mutate one byte inside the 98-byte BackingStoreKey (offset 45..143)
        // and recompute header_digest so only BackingStoreKey check catches it.
        raw[50] ^= 0x01;
        let hdr_body_len = 8 + 4 + 32 + 1 + 98 + 16 + 4 + 8 + 8 + 4 + 8 + 8;
        let new_hdr_digest = xxhash_rust::xxh3::xxh3_128(&raw[..hdr_body_len]).to_le_bytes();
        raw[hdr_body_len..hdr_body_len + 16].copy_from_slice(&new_hdr_digest);
        fs::write(&p5, &raw).unwrap();
    }
    assert!(vault.take_and_load(id5, 14).is_err());
    assert!(!p5.exists());

    let snap = vault.metrics_snapshot();
    assert_eq!(snap.corrupt_rejects_total, 5);
    assert_eq!(snap.restores_total, 0);
    assert_eq!(snap.records, 0);
}

#[test]
fn vault_background_prefetch_serves_ram_hit_and_respects_budget() {
    let dir = unique_vault_dir("prefetch");
    let img_len = (4 * 256 + 64) as u64;
    let mut cfg = NvmeVaultConfig::new(dir.clone(), 4 << 20);
    cfg.max_prefetch_entries = 2;
    cfg.max_prefetch_bytes = img_len * 2;
    let mut vault = NvmeVault::new(cfg).expect("create vault");

    let session_a: SessionKey = (
        CacheSalt::from_raw("tenant-1"),
        Arc::<str>::from("sess-prefetch"),
    );
    let img = make_image(4, 256, 4, 64, 0x33);
    let expected = img.payload_slice().to_vec();
    let rec = make_record(
        [0xB1; 32],
        make_meta(None, &[7; 16], 4, StateArm::Dense, [0xB1; 32]),
        img,
        None,
        Some(session_a.clone()),
    );
    assert!(vault.enqueue_spill(&rec));
    vault.flush_background();

    let id = *vault.origin_to_id.get(&[0xB1; 32]).unwrap();
    assert_eq!(vault.request_prefetch_session(&session_a), 1);
    vault.flush_background();
    assert_eq!(vault.metrics_snapshot().prefetch_bytes, img_len);

    // Even if we remove the file after prefetch, restore succeeds directly from
    // the verified prefetch buffer and increments `prefetch_hits_total`.
    let path = vault.entries.get(&id).unwrap().path.clone();
    fs::remove_file(&path).unwrap();

    let loaded = vault
        .take_and_load(id, 42)
        .expect("prefetch hit")
        .expect("present");
    assert_eq!(loaded.image.payload_slice(), expected.as_slice());
    let snap = vault.metrics_snapshot();
    assert_eq!(snap.prefetch_hits_total, 1);
    assert_eq!(snap.prefetch_bytes, 0);
    assert_eq!(snap.restores_total, 1);
}

#[test]
fn vault_session_purge_deletes_private_files_and_keeps_shared_and_pinned() {
    let dir = unique_vault_dir("session-purge");
    let mut tier = HostTier::with_bound(64 << 20);
    tier.attach_nvme_vault(NvmeVaultConfig::new(dir.clone(), 4 << 20))
        .expect("attach vault");

    let sess_a: SessionKey = (CacheSalt::from_raw("t"), Arc::<str>::from("sess-a"));
    let sess_b: SessionKey = (CacheSalt::from_raw("t"), Arc::<str>::from("sess-b"));

    let private_meta = make_meta(None, &[10; 16], 4, StateArm::Dense, [0xC1; 32]);
    let mut shared_meta = make_meta(None, &[20; 16], 4, StateArm::Dense, [0xC2; 32]);
    shared_meta.link.as_mut().unwrap().shared_or_forked = true;
    let pinned_meta = make_meta(None, &[30; 16], 4, StateArm::Dense, [0xC3; 32]);
    let pinned_chain = pinned_meta.chain.as_ref().expect("pinned chain");
    let pin_key: AnchorPinKey = (
        pinned_chain.domain(),
        *pinned_chain.hashes().last().expect("pinned chain tip"),
    );
    let other_meta = make_meta(None, &[40; 16], 4, StateArm::Dense, [0xC4; 32]);

    let vault = tier.nvme_vault.as_mut().unwrap();
    for (origin, meta, sess) in [
        ([0xC1; 32], private_meta, Some(sess_a.clone())),
        ([0xC2; 32], shared_meta, Some(sess_a.clone())),
        ([0xC3; 32], pinned_meta, Some(sess_a.clone())),
        ([0xC4; 32], other_meta, Some(sess_b.clone())),
    ] {
        let rec = make_record(
            origin,
            meta,
            make_image(4, 256, 4, 64, origin[0]),
            None,
            sess,
        );
        assert!(vault.enqueue_spill(&rec));
    }
    vault.flush_background();
    assert_eq!(vault.len(), 4);

    let priv_path = vault
        .entries
        .get(vault.origin_to_id.get(&[0xC1; 32]).unwrap())
        .unwrap()
        .path
        .clone();
    let shared_path = vault
        .entries
        .get(vault.origin_to_id.get(&[0xC2; 32]).unwrap())
        .unwrap()
        .path
        .clone();

    let mut pinned_set: std::collections::HashSet<AnchorPinKey> = std::collections::HashSet::new();
    pinned_set.insert(pin_key);
    let ctx = EvictionContext::default().with_pinned_anchors(Some(&pinned_set));
    let (purged_entries, purged_pages) = tier.purge_session_with_ctx(&sess_a, &ctx);
    assert_eq!(purged_entries, 1);
    assert_eq!(purged_pages, 4);

    let vault = tier.nvme_vault.as_ref().unwrap();
    assert!(!priv_path.exists(), "deleted session .kv must be unlinked");
    assert!(shared_path.exists(), "shared head must survive delete");
    assert!(!vault.origin_to_id.contains_key(&[0xC1; 32]));
    assert!(vault.origin_to_id.contains_key(&[0xC2; 32]));
    assert!(vault.origin_to_id.contains_key(&[0xC3; 32]));
    assert!(vault.origin_to_id.contains_key(&[0xC4; 32]));
    assert_eq!(vault.metrics_snapshot().session_purges_total, 1);
}

#[test]
fn vault_never_spills_orphaned_delta_records() {
    let dir = unique_vault_dir("no-delta");
    let mut vault =
        NvmeVault::new(NvmeVaultConfig::new(dir.clone(), 4 << 20)).expect("create vault");
    let mut rec = make_record(
        [0xD1; 32],
        make_meta(None, &[9; 16], 4, StateArm::Dense, [0xD1; 32]),
        make_image(2, 256, 4, 64, 9),
        None,
        None,
    );
    rec.pages_kind = RecordPages::Delta {
        base_origin: [0xD0; 32],
        base_span: 8,
        base_pages: 2,
    };
    assert!(!vault.enqueue_spill(&rec));
    vault.flush_background();
    assert!(vault.is_empty());
    assert_eq!(vault.metrics_snapshot().spills_total, 0);
}

#[test]
fn select_best_host_candidate_prefers_ram_on_tie_and_longer_nvme_over_shorter_ram() {
    let dir = unique_vault_dir("select-rank");
    let page_tokens = 4usize;
    let boot = test_boot(0xE1, page_tokens as u32);
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = page_tokens;
    serving.prefix_boot = Some(boot.clone());
    serving.host_tier = HostTier::with_bound(64 << 20);
    serving
        .host_tier
        .attach_nvme_vault(NvmeVaultConfig::new(dir.clone(), 4 << 20))
        .expect("attach vault");

    let tokens_12: Vec<u32> = (100..112).collect();
    let tokens_8 = &tokens_12[..8];
    let tokens_4 = &tokens_12[..4];

    // Insert 4-token (1-page) checkpoint in RAM and 8-token (2-page) checkpoint in NVMe vault.
    let ram_meta = make_meta(
        Some(&boot),
        tokens_4,
        page_tokens as u32,
        StateArm::Dense,
        [0xE1; 32],
    );
    assert!(serving.host_tier.insert_record(make_record(
        [0xE1; 32],
        ram_meta,
        make_image(1, 64, page_tokens as u32, 32, 1),
        None,
        None,
    )));

    let nvme_8_meta = make_meta(
        Some(&boot),
        tokens_8,
        page_tokens as u32,
        StateArm::Dense,
        [0xE2; 32],
    );
    let nvme_8_img = make_image(2, 64, page_tokens as u32, 32, 2);
    let nvme_8_bytes = nvme_8_img.bytes() as u64;
    let nvme_8_rec = make_record([0xE2; 32], nvme_8_meta, nvme_8_img, None, None);
    assert!(serving
        .host_tier
        .nvme_vault
        .as_mut()
        .unwrap()
        .enqueue_spill(&nvme_8_rec));
    serving
        .host_tier
        .nvme_vault
        .as_mut()
        .unwrap()
        .flush_background();

    let render = RenderIdentity {
        style: 0,
        thinking: false,
    };
    let live_key = boot.key(tokens_12.clone(), render);
    let live_chain = BlockChain::new(page_tokens, live_key.domain_digest(), &tokens_12);

    // While the 8-token NVMe entry is still cold on disk, the non-blocking
    // selector MUST NOT advertise it as an immediate blocking read; it selects
    // the immediately ready 4-token RAM entry and kicks off a background
    // prefetch for the longer 8-token NVMe entry.
    let chosen_cold = serving
        .select_best_host_candidate(
            &live_key,
            &tokens_12,
            &live_chain,
            0,
            ContinuationMode::Ordinary,
            false,
            PrefixExact::Off,
        )
        .expect("ready RAM candidate selected while NVMe prefetches");
    assert_eq!(chosen_cold.0, 4);
    assert_eq!(chosen_cold.1 & VAULT_CANDIDATE_ID_BIT, 0);
    assert_eq!(chosen_cold.2, [0xE1; 32]);

    // Wait for the auto-triggered background prefetch to materialize in RAM.
    serving
        .host_tier
        .nvme_vault
        .as_mut()
        .unwrap()
        .flush_background();
    assert_eq!(
        serving
            .host_tier
            .nvme_vault
            .as_ref()
            .unwrap()
            .metrics_snapshot()
            .prefetch_bytes,
        nvme_8_bytes
    );

    // Strictly longer prefetched NVMe prefix (8 tokens) now beats shorter RAM prefix (4 tokens).
    let chosen = serving
        .select_best_host_candidate(
            &live_key,
            &tokens_12,
            &live_chain,
            0,
            ContinuationMode::Ordinary,
            false,
            PrefixExact::Off,
        )
        .expect("prefetched vault candidate selected");
    assert_eq!(chosen.0, 8);
    assert_ne!(chosen.1 & VAULT_CANDIDATE_ID_BIT, 0);
    assert_eq!(chosen.2, [0xE2; 32]);
    assert_eq!(serving.host_candidate_bytes(chosen.1), Some(nvme_8_bytes));

    // Add an equal-span 8-token record into RAM with a distinct origin: RAM MUST win the tie!
    let ram_8_meta = make_meta(
        Some(&boot),
        tokens_8,
        page_tokens as u32,
        StateArm::Dense,
        [0xE3; 32],
    );
    assert!(serving.host_tier.insert_record(make_record(
        [0xE3; 32],
        ram_8_meta,
        make_image(2, 64, page_tokens as u32, 32, 3),
        None,
        None,
    )));
    let chosen_tie = serving
        .select_best_host_candidate(
            &live_key,
            &tokens_12,
            &live_chain,
            0,
            ContinuationMode::Ordinary,
            false,
            PrefixExact::Off,
        )
        .expect("RAM candidate wins tie");
    assert_eq!(chosen_tie.0, 8);
    assert_eq!(chosen_tie.1 & VAULT_CANDIDATE_ID_BIT, 0);
    assert_eq!(chosen_tie.2, [0xE3; 32]);

    // Re-inserting the vaulted origin `[0xE2; 32]` into RAM automatically evicts
    // its stale NVMe copy so no duplicate remains on disk.
    let ram_reinsert_meta = make_meta(
        Some(&boot),
        tokens_8,
        page_tokens as u32,
        StateArm::Dense,
        [0xE2; 32],
    );
    assert!(serving.host_tier.insert_record(make_record(
        [0xE2; 32],
        ram_reinsert_meta,
        make_image(2, 64, page_tokens as u32, 32, 4),
        None,
        None,
    )));
    assert!(serving.host_tier.nvme_vault.as_ref().unwrap().is_empty());
}

#[test]
fn ephemeral_drop_cleans_up_files_and_directory() {
    let dir = unique_vault_dir("ephemeral-drop");
    let kv_path = {
        let mut vault =
            NvmeVault::new(NvmeVaultConfig::new(dir.clone(), 4 << 20)).expect("create vault");
        let rec = make_record(
            [0xF1; 32],
            make_meta(None, &[1; 16], 4, StateArm::Dense, [0xF1; 32]),
            make_image(4, 256, 4, 64, 1),
            None,
            None,
        );
        assert!(vault.enqueue_spill(&rec));
        vault.flush_background();
        let id = *vault.origin_to_id.get(&[0xF1; 32]).unwrap();
        let path = vault.entries.get(&id).unwrap().path.clone();
        assert!(path.exists());
        path
    };
    assert!(!kv_path.exists(), "ephemeral drop must remove .kv files");
    assert!(!dir.exists(), "ephemeral drop must remove empty vault dir");
}

#[test]
fn take_prefetched_never_blocks_on_cold_entry_and_preserves_file_until_prefetched() {
    let dir = unique_vault_dir("nonblocking-take");
    let mut vault =
        NvmeVault::new(NvmeVaultConfig::new(dir.clone(), 4 << 20)).expect("create vault");
    let img = make_image(4, 256, 4, 64, 0x5A);
    let expected = img.payload_slice().to_vec();
    let rec = make_record(
        [0x5A; 32],
        make_meta(None, &[5; 16], 4, StateArm::Dense, [0x5A; 32]),
        img,
        None,
        None,
    );
    assert!(vault.enqueue_spill(&rec));
    vault.flush_background();

    let id = *vault.origin_to_id.get(&[0x5A; 32]).unwrap();
    let path = vault.entries.get(&id).unwrap().path.clone();

    // Cold entry is NOT prefetched yet: `take_prefetched` returns `None`
    // immediately without blocking or unlinking, and schedules background prefetch.
    assert!(vault.take_prefetched(id, 77).is_none());
    assert!(path.exists(), "cold miss must not unlink .kv file");
    assert!(vault.entries.contains_key(&id));

    vault.flush_background();
    let restored = vault
        .take_prefetched(id, 77)
        .expect("prefetched entry claims non-blockingly");
    assert_eq!(restored.id, 77);
    assert_eq!(restored.image.payload_slice(), expected.as_slice());
    assert!(!path.exists(), "claimed .kv file must be unlinked");
    assert_eq!(vault.metrics_snapshot().prefetch_hits_total, 1);
    assert_eq!(vault.metrics_snapshot().restores_total, 1);
}

#[test]
fn background_prefetch_fails_closed_on_corrupt_file_and_prunes_index() {
    let dir = unique_vault_dir("prefetch-corrupt");
    let mut vault =
        NvmeVault::new(NvmeVaultConfig::new(dir.clone(), 4 << 20)).expect("create vault");
    let rec = make_record(
        [0x6B; 32],
        make_meta(None, &[6; 16], 4, StateArm::Dense, [0x6B; 32]),
        make_image(4, 256, 4, 64, 0x6B),
        None,
        None,
    );
    assert!(vault.enqueue_spill(&rec));
    vault.flush_background();

    let id = *vault.origin_to_id.get(&[0x6B; 32]).unwrap();
    let path = vault.entries.get(&id).unwrap().path.clone();
    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let len = f.metadata().unwrap().len();
        f.seek(SeekFrom::Start(len - 3)).unwrap();
        f.write_all(&[0xAA]).unwrap();
    }

    assert!(vault.request_prefetch_origin([0x6B; 32]));
    vault.flush_background();

    assert!(!path.exists(), "corrupt file must be unlinked by worker");
    assert!(vault.is_empty(), "corrupt entry must be pruned on poll");
    assert_eq!(vault.live_bytes(), 0);
    assert_eq!(vault.metrics_snapshot().corrupt_rejects_total, 1);
    assert_eq!(vault.metrics_snapshot().prefetch_bytes, 0);
}

#[test]
fn purge_session_protects_actively_spilling_pinned_anchor() {
    let dir = unique_vault_dir("active-spill-pin");
    let mut vault =
        NvmeVault::new(NvmeVaultConfig::new(dir.clone(), 4 << 20)).expect("create vault");
    let sess: SessionKey = (CacheSalt::from_raw("t"), Arc::<str>::from("sess-active"));
    let pinned_meta = make_meta(None, &[88; 16], 4, StateArm::Dense, [0x71; 32]);
    let pin_key = meta_anchor_pin_key(&pinned_meta).expect("pinned chain tip");

    let mut pinned_set: std::collections::HashSet<AnchorPinKey> = std::collections::HashSet::new();
    pinned_set.insert(pin_key);
    let ctx = EvictionContext::default().with_pinned_anchors(Some(&pinned_set));

    // Active spill carrying a pinned anchor must NOT be cancelled.
    {
        let mut state = vault.shared.state.lock().unwrap();
        state.active_spill = Some(ActiveSpillMeta {
            origin: [0x71; 32],
            session: Some(sess.clone()),
            shared_or_forked: false,
            pin_key: Some(pin_key),
        });
    }
    let _ = vault.purge_session(&sess, &ctx);
    assert!(
        !vault
            .shared
            .state
            .lock()
            .unwrap()
            .cancelled_origins
            .contains(&[0x71; 32]),
        "pinned active spill must survive session purge"
    );

    // Unpinned private active spill MUST be cancelled.
    {
        let mut state = vault.shared.state.lock().unwrap();
        state.active_spill = Some(ActiveSpillMeta {
            origin: [0x72; 32],
            session: Some(sess.clone()),
            shared_or_forked: false,
            pin_key: None,
        });
    }
    let _ = vault.purge_session(&sess, &ctx);
    assert!(
        vault
            .shared
            .state
            .lock()
            .unwrap()
            .cancelled_origins
            .contains(&[0x72; 32]),
        "unpinned private active spill must be cancelled on session purge"
    );
}

#[test]
fn vault_lru_compacts_stale_ids_under_disk_budget() {
    let dir = unique_vault_dir("lru-compact");
    // Budget large enough that capacity eviction never triggers.
    let mut vault =
        NvmeVault::new(NvmeVaultConfig::new(dir.clone(), 64 << 20)).expect("create vault");
    for i in 0u32..160 {
        let mut origin = [0u8; 32];
        origin[0..4].copy_from_slice(&i.to_le_bytes());
        let meta = make_meta(None, &[i; 16], 4, StateArm::Dense, origin);
        let rec = make_record(origin, meta, make_image(1, 64, 4, 32, i as u8), None, None);
        assert!(vault.enqueue_spill(&rec));
        vault.flush_background();
        vault.remove_origin(origin);
    }
    assert!(vault.is_empty());
    assert!(
        vault.lru.len() <= vault.entries.len() * 2 + 64,
        "stale LRU IDs leaked: lru.len() = {}",
        vault.lru.len()
    );
}

#[test]
fn non_ephemeral_vault_syncs_and_keeps_files_across_drop() {
    let dir = unique_vault_dir("persistent");
    let kv_path = {
        let mut cfg = NvmeVaultConfig::new(dir.clone(), 4 << 20);
        cfg.ephemeral = false;
        let mut vault = NvmeVault::new(cfg).expect("create persistent vault");
        let rec = make_record(
            [0xF2; 32],
            make_meta(None, &[2; 16], 4, StateArm::Dense, [0xF2; 32]),
            make_image(2, 128, 4, 32, 2),
            None,
            None,
        );
        assert!(vault.enqueue_spill(&rec));
        vault.flush_background();
        let id = *vault.origin_to_id.get(&[0xF2; 32]).unwrap();
        vault.entries.get(&id).unwrap().path.clone()
    };
    assert!(kv_path.exists(), "non-ephemeral drop must retain .kv files");
    let _ = fs::remove_file(&kv_path);
    let _ = fs::remove_dir(&dir);
}

#[test]
fn remove_origin_evicts_queued_spill_immediately_and_allows_respill() {
    let dir = unique_vault_dir("remove-origin-queued-spill");
    let mut vault =
        NvmeVault::new(NvmeVaultConfig::new(dir.clone(), 4 << 20)).expect("create vault");
    let origin = [0x81; 32];
    let img = make_image(4, 256, 4, 64, 0x81);
    let expected = img.payload_slice().to_vec();
    let rec = make_record(
        origin,
        make_meta(None, &[81; 16], 4, StateArm::Dense, origin),
        img,
        None,
        None,
    );
    let payload_bytes = rec.image_bytes();

    // Seed a queued (not yet active) spill directly before the worker spawns,
    // simulating a spill waiting behind an earlier slow write.
    {
        let mut state = vault.shared.state.lock().unwrap();
        state.inflight_origins.insert(origin);
        state.inflight_spill_count = 1;
        state.inflight_spill_bytes = payload_bytes;
        state.spill_queue.push_back(SpillJob {
            seq: 1,
            origin,
            meta: stripped_meta(&rec.meta, origin),
            backing_key: None,
            session: None,
            image: Arc::clone(&rec.image),
            payload_bytes,
            path: dir.join("queued.kv"),
            tmp_path: dir.join("queued.tmp"),
            sync_all: false,
        });
    }
    assert_eq!(Arc::strong_count(&rec.image), 2);

    // `remove_origin` must immediately evict the queued spill, drop its
    // `Arc<HostImage>` RAM hold, and clear inflight origin/byte accounting.
    vault.remove_origin(origin);
    assert_eq!(
        Arc::strong_count(&rec.image),
        1,
        "evicted queued spill must release Arc<HostImage> immediately"
    );
    {
        let state = vault.shared.state.lock().unwrap();
        assert!(state.spill_queue.is_empty());
        assert_eq!(state.inflight_spill_count, 0);
        assert_eq!(state.inflight_spill_bytes, 0);
        assert!(!state.inflight_origins.contains(&origin));
        assert!(!state.cancelled_origins.contains(&origin));
    }

    // Immediate re-eviction of the same origin must enqueue cleanly (not drop).
    assert!(
        vault.enqueue_spill(&rec),
        "re-spilling removed origin must not be blocked by stale queued entry"
    );
    assert_eq!(vault.metrics_snapshot().spill_drops_total, 0);
    vault.flush_background();
    let id = *vault
        .origin_to_id
        .get(&origin)
        .expect("re-spilled origin committed");
    let loaded = vault
        .take_and_load(id, 55)
        .expect("verified restore")
        .expect("present");
    assert_eq!(loaded.image.payload_slice(), expected.as_slice());

    // Complementary case: when `origin` is actively being written (`active_spill`),
    // `remove_origin` must mark `cancelled_origins` so the worker discards it.
    let active_origin = [0x82; 32];
    {
        let mut state = vault.shared.state.lock().unwrap();
        state.inflight_origins.insert(active_origin);
        state.active_spill = Some(ActiveSpillMeta {
            origin: active_origin,
            session: None,
            shared_or_forked: false,
            pin_key: None,
        });
    }
    vault.remove_origin(active_origin);
    {
        let mut state = vault.shared.state.lock().unwrap();
        assert!(
            state.cancelled_origins.contains(&active_origin),
            "actively writing spill must still be marked cancelled"
        );
        // Clean synthetic active_spill state before drop.
        state.active_spill = None;
        state.inflight_origins.remove(&active_origin);
        state.cancelled_origins.remove(&active_origin);
    }
}

#[test]
fn remove_entry_evicts_queued_prefetch_and_frees_inflight_prefetch_slot() {
    let dir = unique_vault_dir("evict-queued-prefetch");
    let mut cfg = NvmeVaultConfig::new(dir.clone(), 4 << 20);
    cfg.max_prefetch_entries = 1;
    let mut vault = NvmeVault::new(cfg).expect("create vault");

    let origin_a = [0x91; 32];
    let origin_b = [0x92; 32];
    let img_b = make_image(4, 256, 4, 64, 0x92);
    let expected_b = img_b.payload_slice().to_vec();
    let rec_a = make_record(
        origin_a,
        make_meta(None, &[91; 16], 4, StateArm::Dense, origin_a),
        make_image(4, 256, 4, 64, 0x91),
        None,
        None,
    );
    let rec_b = make_record(
        origin_b,
        make_meta(None, &[92; 16], 4, StateArm::Dense, origin_b),
        img_b,
        None,
        None,
    );
    assert!(vault.enqueue_spill(&rec_a));
    assert!(vault.enqueue_spill(&rec_b));
    vault.flush_background();

    let id_a = *vault.origin_to_id.get(&origin_a).unwrap();
    let id_b = *vault.origin_to_id.get(&origin_b).unwrap();

    // Pause the worker cleanly so we can stage a deterministic queued prefetch
    // occupying the sole `max_prefetch_entries = 1` slot.
    {
        let mut state = vault.shared.state.lock().unwrap();
        state.shutdown = true;
        vault.shared.wake.notify_all();
    }
    if let Some(handle) = vault.worker.take() {
        handle.join().expect("join worker");
    }
    {
        let entry_a = vault.entries.get(&id_a).unwrap();
        let mut state = vault.shared.state.lock().unwrap();
        state.shutdown = false;
        state.inflight_prefetch_ids.insert(id_a);
        state.inflight_prefetch_count = 1;
        state.prefetch_queue.push_back(PrefetchJob {
            id: id_a,
            origin: entry_a.origin,
            backing_key: entry_a.backing_key,
            path: entry_a.path.clone(),
            payload_bytes: entry_a.payload_bytes,
            pages: entry_a.pages,
            page_tokens: entry_a.page_tokens,
            row_bytes: entry_a.row_bytes,
            plane_widths: entry_a.plane_widths.clone(),
            digest: entry_a.digest,
        });
    }

    // While `id_a`'s queued prefetch occupies the single slot, removing `origin_a`
    // must immediately evict it from `prefetch_queue` and free `inflight_prefetch_count`.
    vault.remove_origin(origin_a);
    {
        let state = vault.shared.state.lock().unwrap();
        assert!(state.prefetch_queue.is_empty());
        assert_eq!(state.inflight_prefetch_count, 0);
        assert!(!state.inflight_prefetch_ids.contains(&id_a));
        assert!(!state.cancelled_prefetch_ids.contains(&id_a));
    }

    // Now prefetching `origin_b` immediately succeeds on the real worker and serves a RAM hit.
    assert!(
        vault.request_prefetch_origin(origin_b),
        "freed inflight prefetch slot must accept origin_b immediately"
    );
    vault.flush_background();
    let loaded = vault
        .take_prefetched(id_b, 88)
        .expect("prefetched origin_b ready in RAM");
    assert_eq!(loaded.image.payload_slice(), expected_b.as_slice());

    // Active (already-popped) prefetch IDs not in `prefetch_queue` still use
    // `cancelled_prefetch_ids` so the worker discards them on completion.
    let active_id = VAULT_CANDIDATE_ID_BIT | 999;
    {
        let mut state = vault.shared.state.lock().unwrap();
        state.inflight_prefetch_ids.insert(active_id);
        state.inflight_prefetch_count = 1;
    }
    vault.drop_prefetched_id(active_id);
    {
        let mut state = vault.shared.state.lock().unwrap();
        assert!(
            state.cancelled_prefetch_ids.contains(&active_id),
            "active mid-read prefetch must still be marked cancelled"
        );
        // Clean synthetic active prefetch state before drop.
        state.inflight_prefetch_ids.remove(&active_id);
        state.cancelled_prefetch_ids.remove(&active_id);
        state.inflight_prefetch_count = 0;
    }
}
