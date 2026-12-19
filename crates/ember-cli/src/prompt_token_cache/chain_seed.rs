//! Lock-free `BlockChain` seed planning, durable shared-system preamble seeds,
//! and checkpoint-aligned partial-prefix reuse for [`super::PromptTokenCache`].
//!
//! `RankWorld` shares one `Mutex<PromptTokenCache>` across all DP-EP / TP rank
//! threads and HTTP tokenization workers. [`PromptTokenCache::chain_for_mutex`]
//! holds the mutex only for the seed lookup and final attachment while running
//! all SHA-256 block hashing outside the lock, eliminating cross-rank lock
//! serialization during long-context cold prefill and concurrent C64–C512
//! admission bursts.

use std::sync::{Arc, Mutex};

use crate::session_cache::BlockChain;

use super::slru::SlotId;
use super::{hash_ids_tail, slices_eq_rev, ChainSeed, PromptTokenCache};

/// Result of the brief locked seed lookup before lock-free SHA-256 hashing.
enum ChainPlan {
    /// Exact resident `Arc<BlockChain>` hit; zero hashing required.
    Exact(Arc<BlockChain>),
    /// Verified prefix seed (`covered` whole-block tokens); hash only the tail.
    Extend {
        source: Arc<BlockChain>,
        covered: usize,
    },
    /// No verified prefix seed found; hash from block 0.
    Cold,
}

impl PromptTokenCache {
    /// O(1) exact token-ID lookup via `(ids.len(), ids_tail_hash)` secondary index.
    pub(super) fn exact_ids_slot(&self, ids: &[u32]) -> Option<SlotId> {
        let tail = hash_ids_tail(ids);
        let bucket = self.entry_indices.by_ids_tail.get(&(ids.len(), tail))?;
        let slots = bucket.as_slice();
        // Fast pointer-identity check before falling back to reverse content comparison.
        for &slot in slots {
            let entry = self.entries.slot(slot);
            if entry.ids.as_ptr() == ids.as_ptr() {
                return Some(slot);
            }
        }
        for &slot in slots {
            let entry = self.entries.slot(slot);
            if slices_eq_rev(&entry.ids, ids) {
                return Some(slot);
            }
        }
        None
    }

    #[cfg(test)]
    pub(super) fn exact_ids_index(&self, ids: &[u32]) -> Option<usize> {
        let target = self.exact_ids_slot(ids)?;
        self.entries
            .iter_slots()
            .position(|(slot, _)| slot == target)
    }

    /// Reuse admission's completed chain for an exact prompt-end checkpoint.
    /// A same-length fork can inherit this allocation even though only the
    /// blocks through `covered` were proved to belong to its render.
    pub(crate) fn exact_chain(
        &self,
        ids: &[u32],
        block_tokens: usize,
        domain: [u8; 32],
    ) -> Option<Arc<BlockChain>> {
        let entry = self.entries.slot(self.exact_ids_slot(ids)?);
        let seed = entry.chains.matching(block_tokens, domain)?;
        (seed.chain.tokens() == ids.len() && seed.covered == seed.chain.covered_tokens())
            .then(|| Arc::clone(&seed.chain))
    }

    /// Resolve the best verified seed under lock without running SHA-256.
    fn prepare_chain_plan(&self, ids: &[u32], block_tokens: usize, domain: [u8; 32]) -> ChainPlan {
        let max_covered = (ids.len() / block_tokens) * block_tokens;
        let attach = self.exact_ids_slot(ids);
        let mut best: Option<(&Arc<BlockChain>, usize)> = None;
        let mut attach_had_seed = false;

        if let Some(slot) = attach {
            if let Some(seed) = self
                .entries
                .slot(slot)
                .chains
                .matching(block_tokens, domain)
            {
                let covered = if seed.covered > max_covered {
                    seed.chain.resumable_tokens(max_covered)
                } else {
                    seed.covered
                };
                if covered > 0 {
                    attach_had_seed = true;
                    best = Some((&seed.chain, covered));
                }
            }
        }

        // Durable shared leading-system preambles (`<= 8` entries): survives
        // after the originating Turn-0 `Entry` is superseded by Turn 1 or
        // evicted from the token ring, so every later Turn-0 burst reuses the
        // ~18k system+tools SHA-256 chain in O(1).
        if best.is_none_or(|(_, covered)| covered < max_covered) && !ids.is_empty() {
            for sys_entry in &self.shared_systems {
                let Some(sys) = sys_entry.tokens.as_ref() else {
                    continue;
                };
                let Some(seed) = sys_entry.chains.matching(block_tokens, domain) else {
                    continue;
                };
                let cap = max_covered.min(sys.ids.len());
                let covered = if seed.covered > cap {
                    seed.chain.resumable_tokens(cap)
                } else {
                    seed.covered
                };
                if covered == 0
                    || best.is_some_and(|(_, cur)| covered <= cur)
                    || ids[0] != sys.ids[0]
                    || ids[covered - 1] != sys.ids[covered - 1]
                    || !slices_eq_rev(&ids[..covered], &sys.ids[..covered])
                {
                    continue;
                }
                best = Some((&seed.chain, covered));
                if covered == max_covered {
                    break;
                }
            }
        }

        if best.is_none_or(|(_, covered)| covered < max_covered) {
            // When `attach` already carried an explicit inherited `ChainSeed`,
            // keep exact full-prefix matching against peers so same-length
            // siblings never change their explicit verified-prefix accounting.
            // Otherwise (cold Turn-0, forked multi-turn conversations, or
            // non-cached truncated spans), also match saved checkpoint-aligned
            // partial prefixes so shared preambles are never rehashed.
            let allow_partial = !attach_had_seed;
            for (slot, entry) in self.entries.iter_slots() {
                if attach == Some(slot) || best.is_some_and(|(_, n)| entry.ids.len() <= n) {
                    continue;
                }
                let Some(seed) = entry.chains.matching(block_tokens, domain) else {
                    continue;
                };
                let floor = best.map_or(0, |(_, cur)| cur);
                let matched = if allow_partial {
                    let cap = max_covered.min(seed.covered);
                    seed.chain
                        .longest_matching_resumable_prefix(ids, &entry.ids, cap, floor)
                } else {
                    // The checkpoint being stored can be shorter than the
                    // prompt just admitted. Restart at a saved full digest
                    // inside the requested span, never beyond the seed's
                    // verified coverage.
                    let covered = if seed.covered > max_covered {
                        seed.chain.resumable_tokens(max_covered)
                    } else {
                        seed.covered
                    };
                    (covered > floor
                        && covered > 0
                        && slices_eq_rev(&ids[..covered], &entry.ids[..covered]))
                    .then_some(covered)
                };
                let Some(covered) = matched else {
                    continue;
                };
                best = Some((&seed.chain, covered));
                if covered == max_covered {
                    break;
                }
            }
        }

        match best {
            Some((source, covered)) => {
                let exact_reuse =
                    covered == source.covered_tokens() && source.tokens() == ids.len();
                // A test readout counts work for this call, not the original build.
                #[cfg(test)]
                let exact_reuse = exact_reuse && source.hashed_blocks() == 0;
                if exact_reuse {
                    ChainPlan::Exact(Arc::clone(source))
                } else {
                    ChainPlan::Extend {
                        source: Arc::clone(source),
                        covered,
                    }
                }
            }
            None => ChainPlan::Cold,
        }
    }

    /// Seed any matching [`super::shared_system::SharedSystemEntry`] whose
    /// `(block_tokens, domain)` chain does not yet cover `sys.ids`'s resumable
    /// prefix. Runs at most once per `(shared_system, block_tokens, domain)`.
    fn seed_matching_shared_systems(&mut self, ids: &[u32], chain: &Arc<BlockChain>) {
        let width = chain.block_tokens();
        let domain = chain.domain();
        let covered_total = chain.covered_tokens();
        if covered_total == 0 || ids.is_empty() {
            return;
        }
        for sys_entry in &mut self.shared_systems {
            let Some(sys) = sys_entry.tokens.as_ref() else {
                continue;
            };
            let sys_len = sys.ids.len();
            if ids.len() < sys_len {
                continue;
            }
            let sys_covered = chain.resumable_tokens(sys_len.min(covered_total));
            if sys_covered == 0 {
                continue;
            }
            if sys_entry
                .chains
                .matching(width, domain)
                .is_some_and(|old| old.covered >= sys_covered)
            {
                continue;
            }
            if ids[0] != sys.ids[0]
                || ids[sys_covered - 1] != sys.ids[sys_covered - 1]
                || !slices_eq_rev(&ids[..sys_covered], &sys.ids[..sys_covered])
            {
                continue;
            }
            let sys_id_bytes = std::mem::size_of_val(sys.ids.as_ref());
            sys_entry.chains.attach(
                ChainSeed {
                    chain: Arc::clone(chain),
                    covered: sys_covered,
                },
                self.chain_ranks,
                sys_id_bytes,
            );
        }
    }

    /// Attach a freshly computed chain to its matching resident render entry
    /// (if still resident) and to any matching shared leading-system preamble.
    fn attach_chain_result(&mut self, ids: &[u32], chain: &Arc<BlockChain>) {
        if let Some(slot) = self.exact_ids_slot(ids) {
            let chain_ranks = self.chain_ranks;
            self.entries.slot_mut(slot).chains.attach(
                ChainSeed {
                    chain: Arc::clone(chain),
                    covered: chain.covered_tokens(),
                },
                chain_ranks,
                std::mem::size_of_val(ids),
            );
        }
        self.seed_matching_shared_systems(ids, chain);
    }

    /// The block-chain view of `ids` at `block_tokens` and `domain`, reusing
    /// the longest whole-block prefix a resident render or shared system
    /// preamble already hashed.
    ///
    /// The ids can continue a previous conversation or share only its leading
    /// portion. Each seed ends at a full digest for its verified prefix, so
    /// only the remaining whole blocks need hashing. Without a matching seed
    /// the method falls back to [`BlockChain::new`].
    ///
    /// The new chain is attached to the cache entry whose ids are this render's,
    /// so the next turn reuses it. A render that was too large to cache still
    /// gets a correct chain; it just cannot seed a later turn.
    #[cfg(test)]
    pub(crate) fn chain_for(
        &mut self,
        ids: &[u32],
        block_tokens: usize,
        domain: [u8; 32],
    ) -> Arc<BlockChain> {
        let block_tokens = block_tokens.max(1);
        let chain = match self.prepare_chain_plan(ids, block_tokens, domain) {
            ChainPlan::Exact(chain) => {
                self.seed_matching_shared_systems(ids, &chain);
                return chain;
            }
            ChainPlan::Extend { source, covered } => {
                match source.extend_from_prefix(ids, covered) {
                    Some(extended) => Arc::new(extended),
                    None => Arc::new(BlockChain::new(block_tokens, domain, ids)),
                }
            }
            ChainPlan::Cold => Arc::new(BlockChain::new(block_tokens, domain, ids)),
        };
        self.attach_chain_result(ids, &chain);
        chain
    }

    /// Lock-free-hashing counterpart to [`Self::chain_for`] for shared
    /// `Mutex<PromptTokenCache>` callers (`cache_admit`, `cache_glue`,
    /// `publication`).
    ///
    /// Acquires `cache` only for the seed lookup and final seed attachment,
    /// releasing the lock before running any SHA-256 block hashing.
    pub(crate) fn chain_for_mutex(
        cache: &Mutex<Self>,
        ids: &[u32],
        block_tokens: usize,
        domain: [u8; 32],
    ) -> Arc<BlockChain> {
        let block_tokens = block_tokens.max(1);
        let plan = {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            let plan = guard.prepare_chain_plan(ids, block_tokens, domain);
            if let ChainPlan::Exact(ref chain) = plan {
                guard.seed_matching_shared_systems(ids, chain);
            }
            plan
        };
        let chain = match plan {
            ChainPlan::Exact(chain) => return chain,
            ChainPlan::Extend { source, covered } => {
                match source.extend_from_prefix(ids, covered) {
                    Some(extended) => Arc::new(extended),
                    None => Arc::new(BlockChain::new(block_tokens, domain, ids)),
                }
            }
            ChainPlan::Cold => Arc::new(BlockChain::new(block_tokens, domain, ids)),
        };
        {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            guard.attach_chain_result(ids, &chain);
        }
        chain
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier, Mutex};
    use std::time::Instant;

    use serde_json::json;

    use crate::dual_mode::digest_cache::DualModeDigestCache;
    use crate::prompt_token_cache::chunked::{ChunkedRanges, ChunkedText};
    use crate::prompt_token_cache::{
        ChainSeeds, Entry, PromptTokenCache, RenderKey, RenderStore, RenderTools,
        SharedRenderedPrompt,
    };
    use crate::serve::request_messages_for_dsml_with_raw;
    use crate::session_cache::BlockChain;
    use ember_core::dsml::DsmlEncoder;
    use ember_core::{RenderOptions, Tokenizer};

    fn test_tokenizer() -> Tokenizer {
        let zst = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/deepseek-recipe/tokenizer.json.zst"),
        )
        .expect("read tokenizer fixture");
        let json = zstd::stream::decode_all(&zst[..]).expect("decompress tokenizer fixture");
        Tokenizer::from_json(&json).expect("recipe tokenizer")
    }

    fn synthetic_entry(ids: Vec<u32>) -> Entry {
        let max_id = ids.iter().copied().max().unwrap_or(0);
        Entry::new(
            ChunkedText::from_string(String::new()),
            ChunkedRanges::from_vec(Vec::new()),
            ids,
            Vec::new(),
            0,
            0,
            max_id,
            0,
            0,
            ChainSeeds::default(),
        )
    }

    #[test]
    fn shared_system_chain_seed_survives_origin_turn_supersede_and_eviction() {
        let tok = test_tokenizer();
        let enc = DsmlEncoder::from_builtin_asset();
        let opts = RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(true),
            preserve_thinking: Some(true),
            ..RenderOptions::default()
        };
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a workspace file by path and optional line range.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"}
                    },
                    "required": ["path"]
                }
            }
        })];
        let key = RenderKey {
            thinking: true,
            drop_thinking: false,
            effort: None,
            tool_choice_required: false,
            response_format: None,
            tools: RenderTools::Owned(tools.clone()),
        };
        let domain = [0x3cu8; 32];
        let page = 32usize;

        let sys0 = "Shared DSV4.1 agent system policy block with detailed guidance.\n".repeat(35);
        let sys1 = "Workspace rules, verification steps, and coding conventions.\n".repeat(40);
        let cache = Mutex::new(PromptTokenCache::for_world(4));

        // 1. Session A Turn 0 populates `shared_systems` and seeds its `BlockChain`.
        let req_a0 = json!({
            "tools": tools,
            "messages": [
                {"role": "system", "content": sys0},
                {"role": "system", "content": sys1},
                {"role": "user", "content": "Inspect crates/ember-cli/src/serve/chat.rs."}
            ]
        });
        let (msgs_a0, raw_a0) =
            request_messages_for_dsml_with_raw(&req_a0, "", None, true).unwrap();
        let rendered_a0 =
            SharedRenderedPrompt::from(enc.render_prompt(&msgs_a0, Some(&tools), &opts).unwrap());
        let stored_a0 = cache
            .lock()
            .unwrap()
            .store_render_with_raw(
                msgs_a0,
                raw_a0,
                RenderStore::Full(key.clone()),
                3,
                &rendered_a0,
            )
            .expect("store session A0");
        let (ids_a0, _, _, _) = PromptTokenCache::encode_shared_arc_with_hint(
            &cache,
            &tok,
            rendered_a0.text.clone(),
            rendered_a0.special_ranges.clone(),
            rendered_a0.replay_end.unwrap(),
            rendered_a0.leading_system_end,
            None,
            Some((&stored_a0.prefix, rendered_a0.continues_marker)),
        )
        .unwrap();
        if let Some((sys_pfx, _)) = stored_a0.system_prefix.as_ref() {
            cache
                .lock()
                .unwrap()
                .attach_shared_system_tokens(sys_pfx, &ids_a0);
        }
        let chain_a0 = PromptTokenCache::chain_for_mutex(&cache, &ids_a0, page, domain);
        assert_eq!(
            chain_a0.hashes(),
            BlockChain::new(page, domain, &ids_a0).hashes()
        );

        // 2. Evict Session A Turn 0 from `entries` and clear `render.tokenized`
        //    so `sys.source_ids.upgrade()` is `None` (exactly what happens once
        //    Session A advances to Turn 1 and supersedes its Turn-0 entry).
        {
            let mut guard = cache.lock().unwrap();
            guard.clear_entries_for_test();
            guard.render.for_each_mut(|r| r.tokenized = None);
        }
        drop(ids_a0);
        {
            let guard = cache.lock().unwrap();
            let sys = guard.shared_systems[0].tokens.as_ref().expect("sys tokens");
            assert!(
                sys.source_ids.upgrade().is_none(),
                "originating Turn-0 Weak handle must be dead"
            );
            assert!(
                guard.shared_systems[0]
                    .chains
                    .matching(page, domain)
                    .is_some(),
                "durable SharedSystemEntry must retain its BlockChain seed"
            );
        }

        // 3. Session B Turn 0 arrives with a different user prompt after origin
        //    eviction: must still reuse the durable system-preamble chain seed.
        let req_b0 = json!({
            "tools": tools,
            "messages": [
                {"role": "system", "content": sys0},
                {"role": "system", "content": sys1},
                {"role": "user", "content": "Refactor crates/ember-cli/src/session_cache.rs for speed."}
            ]
        });
        let (msgs_b0, _) = request_messages_for_dsml_with_raw(&req_b0, "", None, true).unwrap();
        let rendered_b0 =
            SharedRenderedPrompt::from(enc.render_prompt(&msgs_b0, Some(&tools), &opts).unwrap());
        let ids_b0 = tok
            .encode_prompt(
                &rendered_b0.text.to_cow_flat(),
                &rendered_b0.special_ranges.to_cow_flat(),
            )
            .unwrap();
        let fresh_b0 = BlockChain::new(page, domain, &ids_b0);
        let chain_b0 = PromptTokenCache::chain_for_mutex(&cache, &ids_b0, page, domain);
        assert_eq!(chain_b0.hashes(), fresh_b0.hashes());
        assert!(
            chain_b0.hashed_blocks() <= 8,
            "expected durable SharedSystemEntry seed to skip system blocks (hashed {} of {})",
            chain_b0.hashed_blocks(),
            fresh_b0.blocks()
        );
    }

    #[test]
    fn chain_for_mutex_reuses_partial_checkpoint_prefix_for_forked_multiturn_prompts() {
        const PAGE: usize = 128;
        let domain = [0x71u8; 32];
        let cache = Mutex::new(PromptTokenCache::for_world(4));

        // Resident 40k-token conversation (312 blocks).
        let base: Vec<u32> = (0..40_000u32)
            .map(|i| i.wrapping_mul(19) ^ 0x55aa_1234)
            .collect();
        cache
            .lock()
            .unwrap()
            .store(synthetic_entry(base.clone()), None, None);
        let base_chain = PromptTokenCache::chain_for_mutex(&cache, &base, PAGE, domain);
        assert_eq!(base_chain.hashed_blocks(), base.len() / PAGE);

        // Forked 45k-token conversation sharing first 32,000 tokens (250 blocks ->
        // checkpoint at 248 blocks = 31,744 tokens) with `base`, then diverging.
        let mut forked = base[..32_000].to_vec();
        forked.extend((0..13_000u32).map(|i| 0x6000_0000 + i));
        let fresh = BlockChain::new(PAGE, domain, &forked);
        let got = PromptTokenCache::chain_for_mutex(&cache, &forked, PAGE, domain);
        assert_eq!(got.hashes(), fresh.hashes());
        assert_eq!(got.tokens(), forked.len());
        assert_eq!(
            got.hashed_blocks(),
            fresh.blocks() - 248,
            "forked prompt must reuse 248 checkpoint blocks"
        );

        // Interior single-token mutation inside block 2 must NOT falsely reuse a seed.
        let mut mutated = forked.clone();
        mutated[2 * PAGE + 11] ^= 0x100;
        let fresh_mut = BlockChain::new(PAGE, domain, &mutated);
        let got_mut = PromptTokenCache::chain_for_mutex(&cache, &mutated, PAGE, domain);
        assert_eq!(got_mut.hashes(), fresh_mut.hashes());
        assert_eq!(got_mut.hashed_blocks(), fresh_mut.blocks());
    }

    #[test]
    fn chain_for_mutex_parallel_four_rank_calls_match_oracle_without_starvation() {
        const PAGE: usize = 128;
        let cache = Arc::new(Mutex::new(PromptTokenCache::for_world(4)));
        let system: Vec<u32> = (0..18_000u32)
            .map(|i| i.wrapping_mul(13) ^ 0x2468_ace0)
            .collect();
        let barrier = Arc::new(Barrier::new(4));

        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for rank in 0..4usize {
                let cache = Arc::clone(&cache);
                let barrier = Arc::clone(&barrier);
                let sys = system.clone();
                handles.push(s.spawn(move || {
                    let domain = [rank as u8 + 1; 32];
                    barrier.wait();
                    for req in 0..6u32 {
                        let mut ids = sys.clone();
                        ids.extend(
                            (0..2_048u32)
                                .map(|i| 0x3000_0000 + (rank as u32) * 100_000 + req * 4096 + i),
                        );
                        if req == 0 {
                            cache
                                .lock()
                                .unwrap()
                                .store(synthetic_entry(ids.clone()), None, None);
                        }
                        let got = PromptTokenCache::chain_for_mutex(&cache, &ids, PAGE, domain);
                        let oracle = BlockChain::new(PAGE, domain, &ids);
                        assert_eq!(got.hashes(), oracle.hashes());
                        if req > 0 {
                            assert!(
                                got.hashed_blocks() <= 24,
                                "rank {rank} req {req} should reuse 136 system blocks (hashed {})",
                                got.hashed_blocks()
                            );
                        }
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });
    }

    #[test]
    #[ignore = "CPU microbenchmark: run with --release -- --ignored --nocapture"]
    fn bench_dsv41_blockchain_and_prompt_cache_chain_for_ab() {
        const PAGE: usize = 128;
        let domain = [0x11u8; 32];

        // 1. 63-session DSV4.1 Turn-0 burst (18k shared system + 1k user) when
        //    originating Turn-0 `Weak` handle is dead (old: rehashes all 148 blocks/req;
        //    new: reuses 136 system blocks -> hashes only 12 suffix blocks/req).
        let sys_18k: Vec<u32> = (0..18_000u32)
            .map(|i| i.wrapping_mul(31) ^ 0x1122_3344)
            .collect();
        let turn0_reqs: Vec<Vec<u32>> = (0..64u32)
            .map(|s| {
                let mut v = sys_18k.clone();
                v.extend((0..1_024u32).map(|i| 0x5000_0000 + s * 2048 + i));
                v
            })
            .collect();
        let mut seed_cache = PromptTokenCache::for_world(4);
        let first_turn0 = turn0_reqs[0].clone();
        seed_cache.store(synthetic_entry(first_turn0.clone()), None, None);
        let _ = seed_cache.chain_for(&first_turn0, PAGE, domain);
        for req in &turn0_reqs[1..] {
            seed_cache.store(synthetic_entry(req.clone()), None, None);
        }
        let reps_burst = 10;
        let t_b0 = Instant::now();
        for _ in 0..reps_burst {
            for req in &turn0_reqs[1..] {
                std::hint::black_box(BlockChain::new(PAGE, domain, req));
            }
        }
        let burst_before_us = t_b0.elapsed().as_secs_f64() * 1e6 / reps_burst as f64;
        let cache_mutex = Mutex::new(seed_cache);
        let t_b1 = Instant::now();
        for _ in 0..reps_burst {
            {
                let mut g = cache_mutex.lock().unwrap();
                g.entries.for_each_mut(|e| {
                    if e.ids.as_slice() != first_turn0.as_slice() {
                        e.chains = ChainSeeds::default();
                    }
                });
            }
            for req in &turn0_reqs[1..] {
                std::hint::black_box(PromptTokenCache::chain_for_mutex(
                    &cache_mutex,
                    req,
                    PAGE,
                    domain,
                ));
            }
        }
        let burst_after_us = t_b1.elapsed().as_secs_f64() * 1e6 / reps_burst as f64;

        // 2. Forked 45k multi-turn prompt sharing 32k tokens with a 40k resident entry.
        let base_40k: Vec<u32> = (0..40_000u32)
            .map(|i| i.wrapping_mul(17) ^ 0x7788_99aa)
            .collect();
        let mut fork_45k = base_40k[..32_000].to_vec();
        fork_45k.extend((0..13_000u32).map(|i| 0x6000_0000 + i));
        let fork_cache = Mutex::new(PromptTokenCache::for_world(4));
        fork_cache
            .lock()
            .unwrap()
            .store(synthetic_entry(base_40k.clone()), None, None);
        let _ = PromptTokenCache::chain_for_mutex(&fork_cache, &base_40k, PAGE, domain);
        let reps_fork = 40;
        let t_f0 = Instant::now();
        for _ in 0..reps_fork {
            std::hint::black_box(BlockChain::new(PAGE, domain, &fork_45k));
        }
        let fork_before_us = t_f0.elapsed().as_secs_f64() * 1e6 / reps_fork as f64;
        let t_f1 = Instant::now();
        for _ in 0..reps_fork {
            std::hint::black_box(PromptTokenCache::chain_for_mutex(
                &fork_cache,
                &fork_45k,
                PAGE,
                domain,
            ));
        }
        let fork_after_us = t_f1.elapsed().as_secs_f64() * 1e6 / reps_fork as f64;

        // 3. DP4-EP4 4-rank concurrent 64k cold admission wave (mutex-held vs lock-free).
        let rank_prompts: Vec<Vec<u32>> = (0..4u32)
            .map(|r| {
                (0..65_536u32)
                    .map(|i| (r + 1).wrapping_mul(0x0100_0001) ^ i.wrapping_mul(29))
                    .collect()
            })
            .collect();
        let reps_4r = 12;
        let shared_locked = Arc::new(Mutex::new(PromptTokenCache::for_world(4)));
        let t_4b = Instant::now();
        for _ in 0..reps_4r {
            let b = Arc::new(Barrier::new(4));
            std::thread::scope(|s| {
                for (r, p) in rank_prompts.iter().enumerate() {
                    let c = Arc::clone(&shared_locked);
                    let b = Arc::clone(&b);
                    s.spawn(move || {
                        b.wait();
                        let mut g = c.lock().unwrap();
                        std::hint::black_box(g.chain_for(p, PAGE, [r as u8 + 1; 32]));
                    });
                }
            });
        }
        let four_before_us = t_4b.elapsed().as_secs_f64() * 1e6 / reps_4r as f64;
        let shared_lockfree = Arc::new(Mutex::new(PromptTokenCache::for_world(4)));
        let t_4a = Instant::now();
        for _ in 0..reps_4r {
            let b = Arc::new(Barrier::new(4));
            std::thread::scope(|s| {
                for (r, p) in rank_prompts.iter().enumerate() {
                    let c = Arc::clone(&shared_lockfree);
                    let b = Arc::clone(&b);
                    s.spawn(move || {
                        b.wait();
                        std::hint::black_box(PromptTokenCache::chain_for_mutex(
                            &c,
                            p,
                            PAGE,
                            [r as u8 + 1; 32],
                        ));
                    });
                }
            });
        }
        let four_after_us = t_4a.elapsed().as_secs_f64() * 1e6 / reps_4r as f64;

        // 4. DualModeDigestCache 32-lane Narrow Turn-0 burst (18k shared sys + 1k user).
        let narrow_turn0: Vec<Arc<Vec<u32>>> = turn0_reqs[..32]
            .iter()
            .map(|v| Arc::new(v.clone()))
            .collect();
        let reps_dm = 10;
        let t_d0 = Instant::now();
        for _ in 0..reps_dm {
            for ids in &narrow_turn0 {
                std::hint::black_box(BlockChain::new(PAGE, [0u8; 32], ids));
            }
        }
        let dm_before_us = t_d0.elapsed().as_secs_f64() * 1e6 / reps_dm as f64;
        let t_d1 = Instant::now();
        for _ in 0..reps_dm {
            let mut dc = DualModeDigestCache::default();
            for (idx, ids) in narrow_turn0.iter().enumerate() {
                std::hint::black_box(dc.lane_block_digests(idx as u64 + 1, ids, &[], 148, PAGE));
            }
        }
        let dm_after_us = t_d1.elapsed().as_secs_f64() * 1e6 / reps_dm as f64;

        println!("\n=== DSV4.1 BlockChain & PromptTokenCache::chain_for A/B (page=128) ===");
        println!(
            "  DSV4.1 63-session Turn-0 burst (18k sys + 1k user, dead Weak)   | before={burst_before_us:8.2} us | after={burst_after_us:8.2} us | speedup={:5.2}x",
            burst_before_us / burst_after_us
        );
        println!(
            "  DSV4.1 forked 45k multi-turn (32k shared w/ 40k resident)       | before={fork_before_us:8.2} us | after={fork_after_us:8.2} us | speedup={:5.2}x",
            fork_before_us / fork_after_us
        );
        println!(
            "  DP4-EP4 4-rank concurrent 64k cold admission (locked -> free)   | before={four_before_us:8.2} us | after={four_after_us:8.2} us | speedup={:5.2}x",
            four_before_us / four_after_us
        );
        println!(
            "  DualMode Narrow 32-lane Turn-0 burst (18k sys + 1k user)        | before={dm_before_us:8.2} us | after={dm_after_us:8.2} us | speedup={:5.2}x",
            dm_before_us / dm_after_us
        );
    }
}
