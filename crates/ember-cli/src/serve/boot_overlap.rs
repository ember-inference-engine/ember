//! Overlap CPU/disk boot stages with GPU cache mapping and boot-time KV zeroing.
//!
//! During `ember serve` boot, three CPU/disk-bound steps previously ran strictly
//! after `map_cache_and_patch` + `hygiene_boot.finish` + `world.report_capacity`:
//! 1. Payload-2 `EngramCatalog::from_payload2` + `EngramBootSources::open_shared`
//!    (reading resident Engram scale planes and mmapping read-only weight planes;
//!    `mlock` remains deferred until `engram_resident::start` after host pinnings).
//! 2. Tokenizer SHA-256 + `Tokenizer::from_json` (plus Payload-2 asset read/verify).
//! 3. `GrammarEngine::from_package` (when the package declares a grammar claim and
//!    `sampling_grammar_mask` width), reusing the same `Arc<[u8]>` tokenizer blob
//!    so the tokenizer asset is never read and SHA-256-verified twice.
//!
//! None of these touch CUDA or mutate `Session`. Spawning them immediately before
//! `map_cache_and_patch` hides their wall time behind CUDA VMM mapping and async
//! KV-plane zeroing while preserving exact log order, error precedence, and
//! single-flight world sharing. `Drop` joins every unconsumed worker so early `?`
//! exits never detach or leak threads.

use anyhow::{Context, Result};
use sha2::{Digest as ShaDigest, Sha256};
use std::collections::VecDeque;
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread::JoinHandle;

const MAX_STASHED_TOKENIZERS: usize = 2;

type VerifiedTokenizerStash = Mutex<VecDeque<([u8; 32], [u8; 32], Arc<[u8]>)>>;

fn verified_tokenizer_stash() -> &'static VerifiedTokenizerStash {
    static STASH: OnceLock<VerifiedTokenizerStash> = OnceLock::new();
    STASH.get_or_init(|| Mutex::new(VecDeque::new()))
}

/// Hand off a Payload-2 verified `tokenizer` blob and its manifest SHA-256
/// digest from MTP preflight (`serve::net`) to the immediately following
/// `BootOverlap::spawn` matching the same `(package_id, digest)`.
///
/// The stash is bounded to [`MAX_STASHED_TOKENIZERS`] entries, consumed
/// one-shot by [`take_stashed_verified_tokenizer`], and cleared on preflight
/// refusal via [`clear_stashed_verified_tokenizer`]. If an intermediate gate
/// exits before `BootOverlap::spawn` without clearing it, at most
/// [`MAX_STASHED_TOKENIZERS`] blobs remain bounded in the FIFO until evicted.
pub(crate) fn stash_verified_tokenizer(package_id: [u8; 32], blob: Arc<[u8]>, digest: [u8; 32]) {
    let mut stash = verified_tokenizer_stash()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    stash.retain(|(id, d, _)| *id != package_id || *d != digest);
    while stash.len() >= MAX_STASHED_TOKENIZERS {
        stash.pop_front();
    }
    stash.push_back((package_id, digest, blob));
}

/// Evict a stashed tokenizer entry when preflight refuses after stashing so
/// rejected boots do not retain verified tokenizer bytes.
pub(crate) fn clear_stashed_verified_tokenizer(package_id: [u8; 32], digest: [u8; 32]) {
    let mut stash = verified_tokenizer_stash()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    stash.retain(|(id, d, _)| *id != package_id || *d != digest);
}

fn decode_hex_32(s: &str) -> Option<[u8; 32]> {
    let bytes = s.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let nibble = |b: u8| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    };
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = nibble(bytes[i * 2])?;
        let lo = nibble(bytes[i * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

fn take_stashed_verified_tokenizer(
    package_id: [u8; 32],
    expected_digest: [u8; 32],
) -> Option<(Arc<[u8]>, [u8; 32])> {
    let mut stash = verified_tokenizer_stash()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let idx = stash
        .iter()
        .position(|(id, d, _)| *id == package_id && *d == expected_digest)?;
    let (_, digest, blob) = stash.remove(idx)?;
    Some((blob, digest))
}

/// Result of overlapping Payload-2 Engram catalog parsing and row-source opening.
pub(crate) enum EngramOverlapOutcome {
    CatalogErr(ember_core::Error),
    Ready {
        catalog: ember_core::engram::EngramCatalog,
        sources: Option<ember_core::Result<ember_core::engram::EngramBootSources>>,
    },
}

/// Handle to a background `GrammarEngine::from_package` build.
///
/// Consumed by `grammar_serve::detect_with_prebuilt_engine` only **after**
/// `grammar_claim::validate_claim` succeeds, preserving claim-refusal error
/// precedence. Dropping unconsumed joins the worker cleanly.
pub(crate) struct PrebuiltGrammarEngine {
    words: usize,
    eos_ids: Vec<u32>,
    handle: Option<JoinHandle<Result<ember_core::grammar::GrammarEngine>>>,
}

impl PrebuiltGrammarEngine {
    pub(crate) fn take_if_matching(
        &mut self,
        words: usize,
        eos_ids: &[u32],
    ) -> Option<Result<ember_core::grammar::GrammarEngine>> {
        if self.words != words || self.eos_ids.as_slice() != eos_ids {
            return None;
        }
        let handle = self.handle.take()?;
        Some(
            handle
                .join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("grammar boot prebuild worker panicked"))),
        )
    }

    #[cfg(test)]
    pub(crate) fn from_handle_for_test(
        words: usize,
        eos_ids: Vec<u32>,
        handle: JoinHandle<Result<ember_core::grammar::GrammarEngine>>,
    ) -> Self {
        Self {
            words,
            eos_ids,
            handle: Some(handle),
        }
    }
}

impl Drop for PrebuiltGrammarEngine {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

enum TokenizerOverlapSlot {
    /// Deferred asset-read failure on V4/V6 so earlier boot errors keep precedence.
    Immediate(Result<(Arc<ember_core::Tokenizer>, [u8; 32])>),
    Worker(JoinHandle<Result<(Arc<ember_core::Tokenizer>, [u8; 32])>>),
}

type VerifiedTokenizerMsg = std::result::Result<(Arc<[u8]>, [u8; 32]), String>;

enum GrammarBlobSource {
    Bytes(Arc<[u8]>, [u8; 32]),
    Channel(mpsc::Receiver<VerifiedTokenizerMsg>),
}

/// Parse a tokenizer JSON blob using a pre-verified SHA-256 digest (avoiding
/// redundant multi-megabyte SHA-256 passes during boot).
pub(crate) fn parse_tokenizer_bytes_with_digest(
    blob: &[u8],
    digest: [u8; 32],
) -> Result<(Arc<ember_core::Tokenizer>, [u8; 32])> {
    let tok = ember_core::Tokenizer::from_json(blob)?;
    Ok((Arc::new(tok), digest))
}

/// Parse a tokenizer JSON blob and return `(Arc<Tokenizer>, sha256)`.
pub(crate) fn parse_tokenizer_bytes(blob: &[u8]) -> Result<(Arc<ember_core::Tokenizer>, [u8; 32])> {
    let digest: [u8; 32] = Sha256::digest(blob).into();
    parse_tokenizer_bytes_with_digest(blob, digest)
}

/// Background CPU/disk boot workers overlapped with `map_cache_and_patch` and
/// `hygiene_boot.finish`.
pub(crate) struct BootOverlap {
    engram: Option<JoinHandle<EngramOverlapOutcome>>,
    tokenizer: Option<TokenizerOverlapSlot>,
    grammar_engine: Option<PrebuiltGrammarEngine>,
}

impl BootOverlap {
    /// Spawn eligible background boot workers right before `map_cache_and_patch`.
    ///
    /// Thread-spawn failures (`EAGAIN`) degrade silently to `None` so the caller
    /// falls back to the original serial boot path without failing the boot.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn(
        pkg: &mut ember_core::Package,
        meta: &ember_core::Metadata<'_>,
        plan: &ember_core::LoadPlan,
        contracts: &crate::contract_stage::PackageContracts,
        rank: Option<usize>,
        engram_mode: crate::engram_delivery::EngramMode,
        engram_placement: &ember_core::engram::EngramPlacementPolicy,
        contract_mode: bool,
        world: Option<Arc<crate::rank_group::RankWorld>>,
    ) -> Self {
        let p2 = match meta {
            ember_core::Metadata::P2(p2) => Some(Arc::clone(p2)),
            _ => None,
        };
        let rank_usize = rank.unwrap_or(0);
        let rank_u32 = u32::try_from(rank_usize).unwrap_or(0);

        // 1. Payload-2 Engram catalog + resident scale planes + read-only weight
        //    mmaps. Only open row sources when the later boot gate will actually
        //    use them (`!(engram_mode.full() && !contract_mode)`).
        let engram = p2.as_ref().and_then(|p2| {
            let p2 = Arc::clone(p2);
            let open_sources = (contract_mode || !engram_mode.full())
                && crate::engram_delivery::boots_row_sources(engram_mode);
            let shared = world.as_ref().map(|w| Arc::clone(w.engram_planes()));
            let placement = engram_placement.clone();
            std::thread::Builder::new()
                .name("ember-boot-engram".into())
                .spawn(move || {
                    match ember_core::engram::EngramCatalog::from_payload2(p2.as_ref(), rank_u32) {
                        Ok(catalog) => {
                            let sources = if open_sources {
                                Some(
                                    ember_core::engram::EngramBootSources::open_shared_with_policy(
                                        p2.as_ref(),
                                        &catalog,
                                        shared.as_deref(),
                                        &placement,
                                    ),
                                )
                            } else {
                                None
                            };
                            EngramOverlapOutcome::Ready { catalog, sources }
                        }
                        Err(error) => EngramOverlapOutcome::CatalogErr(error),
                    }
                })
                .ok()
        });

        // 2 & 3. Tokenizer + optional GrammarEngine prebuild on the leader rank
        //    (or any single-rank boot). Follower ranks in a `--gpus` world hit
        //    `world.boot_tokenizer` / `world.boot_grammar_engine` single-flight
        //    caches populated by rank 0's workers.
        let is_leader = world.is_none() || rank_usize == 0;
        let (tokenizer, grammar_engine) = if is_leader {
            let grammar_spec = grammar_prebuild_spec(meta, plan, contracts);
            Self::spawn_tokenizer_and_grammar(pkg, p2, grammar_spec, world)
        } else {
            (None, None)
        };

        Self {
            engram,
            tokenizer,
            grammar_engine,
        }
    }

    fn spawn_tokenizer_and_grammar(
        pkg: &mut ember_core::Package,
        p2: Option<Arc<ember_core::Payload2>>,
        grammar_spec: Option<(usize, Vec<u32>)>,
        world: Option<Arc<crate::rank_group::RankWorld>>,
    ) -> (Option<TokenizerOverlapSlot>, Option<PrebuiltGrammarEngine>) {
        if let Some(p2) = p2 {
            // Payload-2: read and verify "tokenizer" off the main thread (or
            // consume the one-shot verified blob handed off by MTP preflight)
            // and reuse its verified manifest SHA-256 across both tokenizer
            // parsing and grammar-engine compilation (zero extra SHA-256 passes).
            let expected_digest = p2
                .assets
                .iter()
                .find(|asset| asset.name == "tokenizer")
                .and_then(|asset| decode_hex_32(&asset.sha256));
            let stashed = expected_digest
                .and_then(|digest| take_stashed_verified_tokenizer(p2.package_id, digest));
            let (grammar_tx, grammar_rx) = if grammar_spec.is_some() && stashed.is_none() {
                let (tx, rx) = mpsc::sync_channel::<VerifiedTokenizerMsg>(1);
                (Some(tx), Some(rx))
            } else {
                (None, None)
            };
            let stashed_for_grammar = stashed.as_ref().map(|(b, d)| (Arc::clone(b), *d));
            let tok_world = world.clone();
            let tok_handle = std::thread::Builder::new()
                .name("ember-boot-tokenizer".into())
                .spawn(move || {
                    if let Some((blob, digest)) = stashed {
                        let load = move || parse_tokenizer_bytes_with_digest(&blob, digest);
                        if let Some(world) = tok_world {
                            world.boot_tokenizer(load)
                        } else {
                            load()
                        }
                    } else if let Some(tx) = grammar_tx {
                        let blob_res = p2
                            .read_asset_verified_with_digest("tokenizer")
                            .map(|(b, d)| (Arc::<[u8]>::from(b), d));
                        match &blob_res {
                            Ok((blob, digest)) => {
                                let _ = tx.send(Ok((Arc::clone(blob), *digest)));
                            }
                            Err(error) => {
                                let _ = tx.send(Err(error.to_string()));
                            }
                        }
                        let load = move || -> Result<(Arc<ember_core::Tokenizer>, [u8; 32])> {
                            let (blob, digest) = blob_res?;
                            parse_tokenizer_bytes_with_digest(&blob, digest)
                        };
                        if let Some(world) = tok_world {
                            world.boot_tokenizer(load)
                        } else {
                            load()
                        }
                    } else {
                        let load = move || -> Result<(Arc<ember_core::Tokenizer>, [u8; 32])> {
                            let (blob, digest) = p2.read_asset_verified_with_digest("tokenizer")?;
                            parse_tokenizer_bytes_with_digest(&blob, digest)
                        };
                        if let Some(world) = tok_world {
                            world.boot_tokenizer(load)
                        } else {
                            load()
                        }
                    }
                })
                .ok();
            let tokenizer = tok_handle.map(TokenizerOverlapSlot::Worker);
            let grammar_engine = if tokenizer.is_some() {
                if let Some((blob, digest)) = stashed_for_grammar {
                    grammar_spec.and_then(|(words, eos_ids)| {
                        spawn_grammar_worker(
                            GrammarBlobSource::Bytes(blob, digest),
                            words,
                            eos_ids,
                            world,
                        )
                    })
                } else {
                    grammar_spec
                        .zip(grammar_rx)
                        .and_then(|((words, eos_ids), rx)| {
                            spawn_grammar_worker(
                                GrammarBlobSource::Channel(rx),
                                words,
                                eos_ids,
                                world,
                            )
                        })
                }
            } else {
                None
            };
            (tokenizer, grammar_engine)
        } else {
            // V4 / V6: read and hash "tokenizer" once before `map_cache_and_patch`
            // and share both the `Arc<[u8]>` and `[u8; 32]` SHA-256 digest between
            // tokenizer parsing and grammar-engine compilation.
            // Never return an error early: defer it to `take_tokenizer()`.
            match pkg.read_blob("tokenizer") {
                Ok(bytes) => {
                    let digest: [u8; 32] = Sha256::digest(&bytes).into();
                    let blob: Arc<[u8]> = Arc::from(bytes);
                    let tok_blob = Arc::clone(&blob);
                    let tok_world = world.clone();
                    let tokenizer = std::thread::Builder::new()
                        .name("ember-boot-tokenizer".into())
                        .spawn(move || {
                            let load = || parse_tokenizer_bytes_with_digest(&tok_blob, digest);
                            if let Some(world) = tok_world {
                                world.boot_tokenizer(load)
                            } else {
                                load()
                            }
                        })
                        .ok()
                        .map(TokenizerOverlapSlot::Worker);
                    let grammar_engine = grammar_spec.and_then(|(words, eos_ids)| {
                        spawn_grammar_worker(
                            GrammarBlobSource::Bytes(Arc::clone(&blob), digest),
                            words,
                            eos_ids,
                            world,
                        )
                    });
                    (tokenizer, grammar_engine)
                }
                Err(error) => (
                    Some(TokenizerOverlapSlot::Immediate(Err(error.into()))),
                    None,
                ),
            }
        }
    }

    /// Spawn tokenizer and optional grammar-engine prebuilds directly from an
    /// already-loaded tokenizer blob. Used by unit tests and paired benchmarks.
    #[cfg(test)]
    pub(crate) fn spawn_from_tokenizer_blob_for_test(
        blob: Arc<[u8]>,
        grammar_spec: Option<(usize, Vec<u32>)>,
        world: Option<Arc<crate::rank_group::RankWorld>>,
    ) -> Self {
        let digest: [u8; 32] = Sha256::digest(&blob).into();
        let tok_blob = Arc::clone(&blob);
        let tok_world = world.clone();
        let tokenizer = std::thread::Builder::new()
            .name("ember-boot-tokenizer-test".into())
            .spawn(move || {
                let load = || parse_tokenizer_bytes_with_digest(&tok_blob, digest);
                if let Some(world) = tok_world {
                    world.boot_tokenizer(load)
                } else {
                    load()
                }
            })
            .ok()
            .map(TokenizerOverlapSlot::Worker);
        let grammar_engine = grammar_spec.and_then(|(words, eos_ids)| {
            spawn_grammar_worker(
                GrammarBlobSource::Bytes(blob, digest),
                words,
                eos_ids,
                world,
            )
        });
        Self {
            engram: None,
            tokenizer,
            grammar_engine,
        }
    }

    pub(crate) fn take_engram(&mut self) -> Option<EngramOverlapOutcome> {
        let handle = self.engram.take()?;
        handle.join().ok()
    }

    pub(crate) fn take_tokenizer(
        &mut self,
    ) -> Option<Result<(Arc<ember_core::Tokenizer>, [u8; 32])>> {
        match self.tokenizer.take()? {
            TokenizerOverlapSlot::Immediate(result) => Some(result),
            TokenizerOverlapSlot::Worker(handle) => Some(
                handle
                    .join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("tokenizer boot worker panicked"))),
            ),
        }
    }

    pub(crate) fn take_grammar_engine(&mut self) -> Option<PrebuiltGrammarEngine> {
        self.grammar_engine.take()
    }
}

impl Drop for BootOverlap {
    fn drop(&mut self) {
        if let Some(handle) = self.engram.take() {
            let _ = handle.join();
        }
        if let Some(TokenizerOverlapSlot::Worker(handle)) = self.tokenizer.take() {
            let _ = handle.join();
        }
        // `self.grammar_engine` joins via `PrebuiltGrammarEngine::drop`.
    }
}

fn grammar_prebuild_spec(
    meta: &ember_core::Metadata<'_>,
    plan: &ember_core::LoadPlan,
    contracts: &crate::contract_stage::PackageContracts,
) -> Option<(usize, Vec<u32>)> {
    let has_grammar_fact = meta.facts().ok().and_then(|facts| facts.grammar).is_some();
    let has_packed_mask = plan
        .buffers
        .iter()
        .any(|buffer| buffer.name == "packed_grammar_mask");
    if !has_grammar_fact && !has_packed_mask {
        return None;
    }
    let words = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == ember_core::grammar_claim::SAMPLING_MASK)
        .and_then(|buffer| buffer.shape.get(1).copied())
        .map(|w| w as usize)
        .unwrap_or(0);
    if words == 0 {
        return None;
    }
    let eos_ids = contracts.eos_ids();
    if eos_ids.is_empty() {
        return None;
    }
    Some((words, eos_ids))
}

fn spawn_grammar_worker(
    blob_source: GrammarBlobSource,
    words: usize,
    eos_ids: Vec<u32>,
    world: Option<Arc<crate::rank_group::RankWorld>>,
) -> Option<PrebuiltGrammarEngine> {
    let worker_eos = eos_ids.clone();
    let cache_eos = eos_ids.clone();
    let handle = std::thread::Builder::new()
        .name("ember-boot-grammar".into())
        .spawn(move || {
            let build = move || -> Result<ember_core::grammar::GrammarEngine> {
                let (blob, digest): (Arc<[u8]>, [u8; 32]) = match blob_source {
                    GrammarBlobSource::Bytes(bytes, digest) => (bytes, digest),
                    GrammarBlobSource::Channel(rx) => match rx.recv() {
                        Ok(Ok(pair)) => pair,
                        Ok(Err(message)) => anyhow::bail!("{message}"),
                        Err(_) => {
                            anyhow::bail!("tokenizer prefetch worker exited before sending bytes")
                        }
                    },
                };
                ember_core::grammar::GrammarEngine::from_package_with_digest(
                    &blob,
                    digest,
                    &worker_eos,
                    words,
                )
                .context("building the grammar engine from the package tokenizer")
            };
            if let Some(world) = world {
                world.boot_grammar_engine(words, &cache_eos, build)
            } else {
                build()
            }
        })
        .ok()?;
    Some(PrebuiltGrammarEngine {
        words,
        eos_ids,
        handle: Some(handle),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn load_grammar_compatible_tokenizer_bytes() -> Arc<[u8]> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let zst = std::fs::read(root.join("fixtures/deepseek-recipe/tokenizer.json.zst"))
            .expect("read frozen DSV41 tokenizer fixture");
        let raw = zstd::stream::decode_all(zst.as_slice()).expect("decompress tokenizer");
        // Adapt the non-ByteLevel fullwidth sentinel pieces identically to
        // `ember_core::grammar::tests::a_tool_schema_mask_step_costs_what_the_note_reports`
        // so both `Tokenizer::from_json` and `GrammarEngine::from_package` parse
        // the full 128k-vocab BPE tokenizer.
        let mut value: serde_json::Value = serde_json::from_slice(&raw).expect("tokenizer json");
        value
            .as_object_mut()
            .expect("object")
            .insert("added_tokens".into(), serde_json::json!([]));
        let vocab = value
            .get_mut("model")
            .expect("model")
            .get_mut("vocab")
            .expect("vocab")
            .as_object_mut()
            .expect("vocab map");
        let old = std::mem::take(vocab);
        for (token, id) in old {
            if token.contains('\u{ff5c}') {
                vocab.insert(format!("z{id}"), id);
            } else {
                vocab.insert(token, id);
            }
        }
        Arc::from(serde_json::to_vec(&value).expect("serialize adapted tokenizer"))
    }

    #[test]
    fn overlapped_tokenizer_and_grammar_match_serial_outputs_exactly() {
        let blob = load_grammar_compatible_tokenizer_bytes();
        let (serial_tok, serial_digest) = parse_tokenizer_bytes(&blob).expect("serial tokenizer");
        let words = (serial_tok.id_space() as usize).div_ceil(32) + 17;
        let eos_ids = vec![1u32];
        let serial_grammar =
            ember_core::grammar::GrammarEngine::from_package(&blob, &eos_ids, words)
                .expect("serial grammar engine");

        let mut overlap = BootOverlap::spawn_from_tokenizer_blob_for_test(
            Arc::clone(&blob),
            Some((words, eos_ids.clone())),
            None,
        );
        let (ov_tok, ov_digest) = overlap
            .take_tokenizer()
            .expect("tokenizer worker spawned")
            .expect("overlapped tokenizer");
        let mut prebuilt = overlap
            .take_grammar_engine()
            .expect("grammar worker spawned");
        let ov_grammar = prebuilt
            .take_if_matching(words, &eos_ids)
            .expect("matching grammar key")
            .expect("overlapped grammar engine");

        assert_eq!(ov_digest, serial_digest);
        assert_eq!(ov_tok.id_space(), serial_tok.id_space());
        assert_eq!(
            ov_tok
                .encode("Hello from unified boot overlap!")
                .expect("ov encode"),
            serial_tok
                .encode("Hello from unified boot overlap!")
                .expect("serial encode")
        );
        assert_eq!(ov_grammar.vocab_size(), serial_grammar.vocab_size());
        assert_eq!(ov_grammar.mask_words(), serial_grammar.mask_words());
        assert_eq!(ov_grammar.eos_ids(), serial_grammar.eos_ids());
        assert_eq!(
            ov_grammar.skipped_stop_ids(),
            serial_grammar.skipped_stop_ids()
        );
    }

    #[test]
    fn prebuilt_grammar_rejects_mismatched_key_and_drop_joins_cleanly() {
        let finished = Arc::new(AtomicBool::new(false));
        let done_flag = Arc::clone(&finished);
        let handle = std::thread::spawn(move || {
            let mut acc = 0u64;
            for i in 0..50_000u64 {
                acc = acc.wrapping_mul(6364136223846793005).wrapping_add(i);
            }
            std::hint::black_box(acc);
            done_flag.store(true, Ordering::Release);
            Err(anyhow::anyhow!("synthetic build error"))
        });

        let mut prebuilt = PrebuiltGrammarEngine::from_handle_for_test(64, vec![1], handle);
        // Mismatched words or eos_ids must not consume the prebuilt worker.
        assert!(prebuilt.take_if_matching(128, &[1]).is_none());
        assert!(prebuilt.take_if_matching(64, &[2]).is_none());
        // Dropping unconsumed must join the background thread before returning.
        drop(prebuilt);
        assert!(
            finished.load(Ordering::Acquire),
            "PrebuiltGrammarEngine::drop must join unconsumed worker thread"
        );
    }

    #[test]
    fn boot_overlap_drop_joins_unconsumed_engram_and_tokenizer_workers() {
        let engram_done = Arc::new(AtomicBool::new(false));
        let tok_done = Arc::new(AtomicBool::new(false));
        let e_flag = Arc::clone(&engram_done);
        let t_flag = Arc::clone(&tok_done);

        let overlap = BootOverlap {
            engram: Some(std::thread::spawn(move || {
                let mut acc = 1u64;
                for i in 0..40_000u64 {
                    acc = acc.wrapping_mul(2862933555777941757).wrapping_add(i);
                }
                std::hint::black_box(acc);
                e_flag.store(true, Ordering::Release);
                EngramOverlapOutcome::CatalogErr(ember_core::Error::Manifest("synthetic".into()))
            })),
            tokenizer: Some(TokenizerOverlapSlot::Worker(std::thread::spawn(
                move || {
                    let mut acc = 2u64;
                    for i in 0..40_000u64 {
                        acc = acc.wrapping_mul(2862933555777941757).wrapping_add(i);
                    }
                    std::hint::black_box(acc);
                    t_flag.store(true, Ordering::Release);
                    Err(anyhow::anyhow!("synthetic tokenizer error"))
                },
            ))),
            grammar_engine: None,
        };

        // Simulate early `?` exit before any worker is consumed.
        drop(overlap);
        assert!(engram_done.load(Ordering::Acquire));
        assert!(tok_done.load(Ordering::Acquire));
    }

    #[test]
    fn immediate_tokenizer_error_is_deferred_until_take_tokenizer() {
        let mut overlap = BootOverlap {
            engram: None,
            tokenizer: Some(TokenizerOverlapSlot::Immediate(Err(anyhow::anyhow!(
                "missing tokenizer asset"
            )))),
            grammar_engine: None,
        };
        let err = overlap
            .take_tokenizer()
            .expect("immediate error present")
            .err()
            .expect("must surface deferred error");
        assert!(err.to_string().contains("missing tokenizer asset"));
        assert!(overlap.take_tokenizer().is_none());
    }

    #[test]
    fn leader_overlap_warms_rank_world_single_flight_caches_for_followers() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        let blob = load_grammar_compatible_tokenizer_bytes();
        let (expected_tok, expected_digest) =
            parse_tokenizer_bytes(&blob).expect("serial tokenizer");
        let words = (expected_tok.id_space() as usize).div_ceil(32) + 23;
        let eos_ids = vec![1u32];
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            Duration::from_secs(10),
        )
        .expect("four-rank world");

        let mut leader_overlap = BootOverlap::spawn_from_tokenizer_blob_for_test(
            Arc::clone(&blob),
            Some((words, eos_ids.clone())),
            Some(Arc::clone(&world)),
        );
        let (leader_tok, leader_digest) = leader_overlap
            .take_tokenizer()
            .expect("leader tokenizer worker")
            .expect("leader tokenizer ok");
        let mut prebuilt = leader_overlap
            .take_grammar_engine()
            .expect("leader grammar worker");
        let leader_grammar = prebuilt
            .take_if_matching(words, &eos_ids)
            .expect("matching grammar key")
            .expect("leader grammar ok");

        assert_eq!(leader_digest, expected_digest);
        assert_eq!(leader_tok.id_space(), expected_tok.id_space());

        // Followers hitting `world.boot_tokenizer` and `world.boot_grammar_engine`
        // must hit the single-flight cache populated by rank 0's overlap workers
        // without running their fallback closures at all.
        let tok_fallbacks = AtomicUsize::new(0);
        let grammar_fallbacks = AtomicUsize::new(0);
        for _follower in 1..4 {
            let (tok, digest) = world
                .boot_tokenizer(|| -> Result<_> {
                    tok_fallbacks.fetch_add(1, Ordering::Relaxed);
                    anyhow::bail!("follower tokenizer fallback must not run")
                })
                .expect("follower tokenizer cache hit");
            assert!(Arc::ptr_eq(&tok, &leader_tok));
            assert_eq!(digest, leader_digest);

            let grammar = world
                .boot_grammar_engine(words, &eos_ids, || -> Result<_> {
                    grammar_fallbacks.fetch_add(1, Ordering::Relaxed);
                    anyhow::bail!("follower grammar fallback must not run")
                })
                .expect("follower grammar cache hit");
            assert_eq!(grammar.vocab_size(), leader_grammar.vocab_size());
            assert_eq!(grammar.mask_words(), leader_grammar.mask_words());
        }
        assert_eq!(tok_fallbacks.load(Ordering::Relaxed), 0);
        assert_eq!(grammar_fallbacks.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn verified_tokenizer_stash_is_one_shot_and_bounded() {
        let id1 = [0xA1u8; 32];
        let id2 = [0xA2u8; 32];
        let id3 = [0xA3u8; 32];
        let b1: Arc<[u8]> = Arc::from(b"tok1".as_slice());
        let b2: Arc<[u8]> = Arc::from(b"tok2".as_slice());
        let b3: Arc<[u8]> = Arc::from(b"tok3".as_slice());
        let d1 = [1u8; 32];
        let d2 = [2u8; 32];
        let d3 = [3u8; 32];

        stash_verified_tokenizer(id1, Arc::clone(&b1), d1);
        stash_verified_tokenizer(id2, Arc::clone(&b2), d2);
        // Pushing a 3rd distinct entry evicts the oldest (id1) due to MAX_STASHED_TOKENIZERS=2.
        stash_verified_tokenizer(id3, Arc::clone(&b3), d3);

        assert!(take_stashed_verified_tokenizer(id1, d1).is_none());
        // Manifest-digest mismatch must not consume the stashed blob.
        assert!(take_stashed_verified_tokenizer(id2, [0xFFu8; 32]).is_none());
        let (got_b2, got_d2) = take_stashed_verified_tokenizer(id2, d2).expect("id2 present");
        assert!(Arc::ptr_eq(&got_b2, &b2));
        assert_eq!(got_d2, d2);
        // One-shot consume leaves zero bytes retained.
        assert!(take_stashed_verified_tokenizer(id2, d2).is_none());

        // Explicit clear on preflight refusal evicts the entry immediately.
        clear_stashed_verified_tokenizer(id3, d3);
        assert!(take_stashed_verified_tokenizer(id3, d3).is_none());
    }
}
