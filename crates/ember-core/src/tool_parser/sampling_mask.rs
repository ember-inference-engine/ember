//! A sparse producer for the sampler's LSB-first token mask. The index is
//! shared by requests using the same package tokenizer; rows are per position.

use super::dsml_candidates::closed_keys::{
    classify_key_token, make_sorted_key, KeyIntersect, ScannedKeyIndex, SortedKey, SpacedEntry,
    FLAG_ADDED, FLAG_HAS_EQ, FLAG_HAS_GT, FLAG_TERMINATOR,
};
use super::dsml_gap::{GapIndex, GapScanData, GapTagMask};
use super::simd::{self, fast_map_new, FastMap};
use super::tag_byte_closes;
use super::{EmitMode, Mode, NativeParseError, NativeParser, ParserConfig, RepeatHint};
use crate::Tokenizer;
use std::borrow::Borrow;
use std::cell::RefCell;
use std::sync::{Arc, OnceLock};

struct TrialScratch {
    parser: NativeParser,
    tail: Vec<u8>,
}

fn idle_trial_config() -> &'static Arc<ParserConfig> {
    static IDLE: OnceLock<Arc<ParserConfig>> = OnceLock::new();
    IDLE.get_or_init(|| {
        Arc::new(ParserConfig::new(super::NativeToolFormat::Dsml {
            tag_separator: String::new(),
        }))
    })
}

struct TrialRelease<'a>(&'a mut TrialScratch);

impl Drop for TrialRelease<'_> {
    fn drop(&mut self) {
        self.0.parser.release_trial_resources(idle_trial_config());
        self.0.tail.clear();
        if self.0.tail.capacity() > 64 {
            self.0.tail = Vec::new();
        }
    }
}

thread_local! {
    static SURVIVING: RefCell<Vec<(u32, u16)>> = const { RefCell::new(Vec::new()) };
    static TRIAL_SCRATCH: RefCell<Option<TrialScratch>> = const { RefCell::new(None) };
}

/// A verifier window either has a compact exact description or has already
/// been written in full to the caller's scratch space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftMaskRows {
    AllOnes,
    /// The first `n` positions veto only the lane's stop IDs; the rest are
    /// unreachable and therefore all ones.
    StopsOnly(usize),
    Written,
}

impl DraftMaskRows {
    pub fn materialize(self, rows: &mut [u32], words: usize, stop_ids: &[u32]) {
        match self {
            Self::AllOnes => rows.fill(u32::MAX),
            Self::StopsOnly(n) => {
                rows.fill(u32::MAX);
                for row in rows.chunks_exact_mut(words).take(n) {
                    for &id in stop_ids {
                        clear(row, id);
                    }
                }
            }
            Self::Written => {}
        }
    }
}

/// A sufficient mask proof for one unchanged committed prefix and signed
/// verifier shape. No proposal IDs have been inspected at issuance.
/// The returned lifetime borrows the issuer's parser, UTF-8 tail and stops:
/// safe Rust cannot advance that parser and then reuse the ticket. A device
/// copy is outside that borrow and must be bound to the same request epoch.
pub struct DraftMaskCertificate<'a> {
    valid_ids: &'a [u32],
    plain_ids: &'a [u32],
    stop_ids: &'a [u32],
    active_vocab: usize,
    depth: usize,
    veto_stops: bool,
}

impl DraftMaskCertificate<'_> {
    /// Whether reachable rows select the resident stop-veto template.
    pub fn veto_stops(&self) -> bool {
        self.veto_stops
    }

    pub fn active_vocab(&self) -> usize {
        self.active_vocab
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn stop_ids(&self) -> &[u32] {
        self.stop_ids
    }

    /// Select resident row templates, or require exact verification of the
    /// original proposals. `row_words` includes padding in the last word;
    /// `total_words` covers all target positions, including the bonus.
    pub fn validate(
        &self,
        drafts: &[u32],
        row_words: usize,
        total_words: usize,
    ) -> Option<DraftMaskRows> {
        if drafts.len() != self.depth
            || row_words != self.active_vocab.div_ceil(32)
            || (self.depth + 1).checked_mul(row_words) != Some(total_words)
        {
            return None;
        }
        let mut first_stop = self.depth;
        for (pos, &id) in drafts.iter().enumerate() {
            // Validate even the unreachable suffix: padding and tokenizer
            // holes are not proposal IDs.
            if id as usize >= self.active_vocab || !contains_id(self.valid_ids, id) {
                return None;
            }
            if pos >= first_stop {
                continue;
            }
            if self.stop_ids.contains(&id) {
                if !self.veto_stops {
                    return None;
                }
                first_stop = pos;
            } else if !contains_id(self.plain_ids, id) {
                return None;
            }
        }
        Some(if self.veto_stops {
            DraftMaskRows::StopsOnly(first_stop + 1)
        } else {
            DraftMaskRows::AllOnes
        })
    }
}

fn contains_id(bits: &[u32], id: u32) -> bool {
    bits.get(id as usize / 32)
        .is_some_and(|word| word & (1 << (id % 32)) != 0)
}

/// Optional, tokenizer-specific P8 index. Construct once per vocabulary;
/// the ordinary sampler does not allocate or compute these bitmaps.
pub struct DraftMaskIndex<'a, T> {
    vocab: &'a DsmlMaskVocabulary<T>,
    longest_plain: Option<u32>,
    valid_ids: Vec<u32>,
    plain_ids: Vec<u32>,
}

impl<T: Borrow<Tokenizer>> DraftMaskIndex<'_, T> {
    /// Tokenizer-defined IDs, packed LSB first. Missing words are zero.
    pub fn valid_ids(&self) -> &[u32] {
        &self.valid_ids
    }

    /// Nonempty visible UTF-8 IDs with ordinary (non-added) provenance.
    /// Stop IDs must still be checked separately for this request.
    pub fn plain_ids(&self) -> &[u32] {
        &self.plain_ids
    }

    /// Try to certify a P8 verifier window (zero through seven drafts) before
    /// proposal. Supply the complete lane stop set, including EOS. `None`
    /// requires exact fallback, not a neutral mask.
    pub fn certify_draft_masks<'a>(
        &'a self,
        parser: &'a NativeParser,
        undecoded: &'a [u8],
        stop_ids: &'a [u32],
        depth: usize,
        active_vocab: usize,
    ) -> Option<DraftMaskCertificate<'a>> {
        if depth > 7
            || active_vocab == 0
            || active_vocab < self.vocab.tokenizer.borrow().id_bound()
            || stop_ids.iter().any(|&id| id as usize >= active_vocab)
            || !undecoded.is_empty()
            || parser.error.is_some()
            || !matches!(parser.config.format, super::NativeToolFormat::Dsml { .. })
        {
            return None;
        }
        // The longest visible plain piece bounds every eligible prefix's
        // byte budget. Do not let a lane stop that happens to equal this
        // witness truncate the synthetic trial.
        let witness = [self.longest_plain?; 7];
        let veto_stops =
            match self
                .vocab
                .classify_draft_masks(parser, undecoded, &[], &witness[..depth])
            {
                Some(DraftMaskRows::AllOnes) => false,
                Some(DraftMaskRows::StopsOnly(n)) if n == depth + 1 => true,
                _ => return None,
            };
        Some(DraftMaskCertificate {
            valid_ids: &self.valid_ids,
            plain_ids: &self.plain_ids,
            stop_ids,
            active_vocab,
            depth,
            veto_stops,
        })
    }
}

/// Precomputed word-level veto intersection. Uses compact `(u32, u32)` entries
/// (8 bytes each) when `<= 1/8` of the row is touched, and switches to a dense
/// `Box<[u32]>` otherwise so application compiles to straight-line SIMD `vpand`
/// instead of scattered indexed read-modify-writes.
#[derive(Debug, PartialEq, Eq)]
enum VetoMask {
    Sparse(Box<[(u32, u32)]>),
    Dense(Box<[u32]>),
}

impl VetoMask {
    fn compile(words: Vec<u32>) -> Self {
        let limit = words.len() / 8;
        let occupied = simd::bitmask_count_ne(&words, u32::MAX);
        if occupied <= limit {
            let mut entries = Vec::with_capacity(occupied);
            for (i, keep) in words.into_iter().enumerate() {
                if keep != u32::MAX {
                    entries.push((i as u32, keep));
                }
            }
            Self::Sparse(entries.into_boxed_slice())
        } else {
            Self::Dense(words.into_boxed_slice())
        }
    }

    #[inline]
    fn apply(&self, row: &mut [u32]) {
        match self {
            Self::Sparse(entries) => {
                for &(i, keep) in entries.iter() {
                    row[i as usize] &= keep;
                }
            }
            Self::Dense(words) => {
                simd::bitmask_and_in_place(row, words);
            }
        }
    }

    /// Initialize an uninitialized fresh row directly from this veto mask and
    /// clear `stop_ids`, avoiding a redundant prior `row.fill(u32::MAX)` +
    /// read-modify-write when `self` is dense; otherwise intersect in place.
    #[inline]
    fn apply_maybe_fresh(&self, row: &mut [u32], uninit: &mut bool, stop_ids: &[u32]) {
        if *uninit {
            match self {
                Self::Sparse(entries) => {
                    row.fill(u32::MAX);
                    for &(i, keep) in entries.iter() {
                        row[i as usize] = keep;
                    }
                }
                Self::Dense(words) => {
                    let n = words.len();
                    row[..n].copy_from_slice(words);
                    row[n..].fill(u32::MAX);
                }
            }
            for &id in stop_ids {
                clear(row, id);
            }
            *uninit = false;
        } else {
            self.apply(row);
        }
    }
}

struct InvokeGapEnds {
    groups: Vec<(usize, Vec<u32>)>,
    /// Leading groups with an `=` before the tag close.
    with_equals: usize,
    /// Precomputed veto intersection clearing every ID across all `groups`
    /// when `header.name.is_some()` (the common post-name invoke header case).
    all: VetoMask,
}

pub struct DsmlMaskVocabulary<T> {
    tokenizer: T,
    /// Sorted by rendered bytes (not vocabulary spelling or token id).
    terminators: Vec<u32>,
    /// Offsets into `terminators` by first rendered byte, with an end sentinel.
    terminators_first_byte: [usize; 257],
    /// Precomputed non-added terminator completions for partial parameter
    /// openers (`held` starting with `"<｜DSML｜"`), avoiding repeated binary
    /// searches over the 51k space-prefixed terminator bucket.
    partial_param_open_terms: FastMap<&'static str, Box<[u32]>>,
    /// In a header without a partial name, the piece must contain the whole
    /// key followed by a delimiter. Index by the byte *before* that delimiter.
    by_key_end: [Vec<u32>; 256],
    /// Pieces which can decide an empty name without its opening quote
    /// already held, or can commit `name=` (whole or split at a token edge).
    empty_names: Vec<u32>,
    name_equals: [Vec<u32>; 5],
    /// Leading split-key IDs in each nonzero `name_equals` bucket that
    /// can finish the first name value without closing the tag.
    split_name_ends: [usize; 4],
    /// Precomputed veto mask in `name_equals[typed][..split_name_ends]`
    /// when no prior or pending parameter keys exist (empty-name / duplicate
    /// vetoes only).
    split_empty_name_vetoes: [VetoMask; 4],
    gaps: GapIndex,
    closed_keys: super::dsml_candidates::closed_keys::KeyIndex,
    /// Group tokens by their bytes through the first unquoted `>`. Once a
    /// parameter header closes, the rest of this token is its value, so one
    /// validation covers the group. Select by quote state at the cursor.
    header_ends: [Vec<Vec<u32>>; 3],
    /// At an attribute boundary with no active literal flag, only a whole
    /// `string=true` assignment before `>` can introduce a schema veto.
    literal_ends: Vec<usize>,
    /// Quoted-header (`'` = 0, `"` = 1) counterpart of `literal_ends`: indices
    /// into `header_ends[1/2]` containing both `"string"` and `"true"`.
    literal_ends_quoted: [Vec<usize>; 2],
    /// Precomputed `header_ends[0]` vetoes before the first invoke name
    /// (without `name_equals[0]`, since invoke headers only veto duplicate
    /// `name=` assignments).
    common_ends_before_invoke: VetoMask,
    /// Combined `header_ends[0]` + `name_equals[0]` vetoes before the
    /// first parameter `name` at an attribute boundary (with no prior keys).
    common_before_name_boundary: VetoMask,
    /// Subset of `name_equals[0]` surviving `common_before_name_boundary` that
    /// complete a non-empty `name=<val>` attribute (only probed when prior or
    /// pending parameter keys exist).
    whole_name_completers: Vec<u32>,
    /// Combined `header_ends[0]` + `name_equals[0]` + `split_empty_name_vetoes`
    /// vetoes when `tail.trim_start()` is `"n"`, `"na"`, `"nam"`, or
    /// `"name"` with no trailing whitespace.
    common_split_name_header: [VetoMask; 4],
    /// Tokens surviving `common_split_name_header[typed - 1]` that complete a
    /// non-empty `name=<val>` attribute (only probed when prior/pending keys
    /// exist).
    split_name_completers: [Vec<u32>; 4],
    /// Combined `header_ends[0]` + `name_equals[0]` vetoes after a
    /// complete `name` at an attribute boundary (when `properties` admits
    /// literals, or with `literal_ends` checked separately).
    common_after_name_boundary: VetoMask,
    /// Combined `header_ends[0]` + `name_equals[0]` vetoes after a
    /// complete `name` inside a non-`name` partial attribute key (` string`)
    /// when `properties` cannot veto `string="true"`.
    common_after_name_mid_key: VetoMask,
    /// Combined `header_ends[1/2]` + `name_equals[0]` vetoes after a
    /// complete `name` inside a quoted non-`name` value (`string="..."`) when
    /// `properties` cannot veto `string="true"`. Index 0 = `'`, index 1 = `"`.
    common_quoted_after_name: [VetoMask; 2],
    /// `common_quoted_after_name[q_idx]` combined with clearing every token
    /// beginning with the matching quote (`'` or `"`), for empty quoted
    /// parameter names (`name='` or `name="`).
    common_quoted_empty_name: [VetoMask; 2],
    /// Combined `header_ends[0]` + duplicate-only `name_equals[0]` vetoes at
    /// `name=` before the invoke name value.
    common_before_value_invoke: VetoMask,
    /// Combined `header_ends[0]` + `name_equals[0]` + `empty_names` vetoes at
    /// `name=` before a parameter name value.
    common_before_value_param: VetoMask,
    /// Combined `header_ends[0]` + `name_equals[0]` vetoes inside an unquoted
    /// non-empty `name=<val>` attribute (`HeaderProbe::invoke(" name=_")`).
    common_bare_name: VetoMask,
    /// A declared invoke enters a structural gap at `>`; a parameter enters
    /// its value instead. Keep the suffix veto separate from header validity.
    /// Each group shares bytes before the close (of the indicated length)
    /// and provenance. Only IDs with illegal suffixes are in the index.
    invoke_gap_ends: [InvokeGapEnds; 3],
    /// Leading unquoted end groups without an `=` before the tag close.
    /// Intersect all their vetoes at once when no attribute could complete.
    ends_without_equals: (usize, VetoMask),
}

impl<T: Borrow<Tokenizer>> DsmlMaskVocabulary<T> {
    pub fn draft_mask_index(&self) -> DraftMaskIndex<'_, T> {
        let tokenizer = self.tokenizer.borrow();
        let words = tokenizer.id_bound().div_ceil(32);
        let mut valid_ids = vec![0u32; words];
        let mut plain_ids = vec![0u32; words];
        let mut longest_plain = None;
        let mut max_len = 0;
        for id in 0..tokenizer.id_space() {
            if tokenizer.token(id).is_none() {
                continue;
            }
            let word = id as usize / 32;
            let bit = 1 << (id % 32);
            valid_ids[word] |= bit;
            if let Some(text) = tokenizer
                .visible_plain_utf8(id)
                .filter(|_| !tokenizer.is_added(id))
            {
                plain_ids[word] |= bit;
                if text.len() > max_len {
                    longest_plain = Some(id);
                    max_len = text.len();
                }
            }
        }
        DraftMaskIndex {
            vocab: self,
            longest_plain,
            valid_ids,
            plain_ids,
        }
    }

    pub fn new(owner: T) -> Self {
        let tokenizer = owner.borrow();
        let parallel_workers = if tokenizer.id_space() >= 4096 {
            std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
                .clamp(1, 8)
        } else {
            1
        };
        Self::new_with_workers(owner, parallel_workers)
    }

    fn new_with_workers(owner: T, parallel_workers: usize) -> Self {
        use super::dsml_candidates::closed_keys::{
            merge_bucket_assignments, sort_key_bucket, sort_spaced_bucket, BucketAssignments,
            KeyIndex, SpacedBucketDone,
        };
        let tokenizer = owner.borrow();
        let word_count = tokenizer.id_bound().div_ceil(32);
        let gap_mask = GapTagMask::compute();

        // Phase 1: single fused vocabulary scan over `0..tokenizer.id_space()`,
        // split on 32-token word boundaries across workers (zero overlapping
        // bitmap writes, deterministic ascending-ID merge, zero redundant
        // `token_bytes_slice` / `is_special` / `is_added` / `>` / `=` passes).
        let scan_workers = if parallel_workers >= 2 && word_count >= 128 {
            parallel_workers.min(8)
        } else {
            1
        };
        let chunk_scans: Vec<VocabChunkScan<'_>> =
            if scan_workers >= 2 {
                let chunk_words = word_count.div_ceil(scan_workers);
                let gap_mask_ref = &gap_mask;
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(scan_workers - 1);
                    for w in 1..scan_workers {
                        let start_w = (w * chunk_words).min(word_count);
                        let end_w = ((w + 1) * chunk_words).min(word_count);
                        handles.push(scope.spawn(move || {
                            scan_vocab_range(tokenizer, start_w, end_w, gap_mask_ref)
                        }));
                    }
                    let first_end = chunk_words.min(word_count);
                    let mut out = Vec::with_capacity(scan_workers);
                    out.push(scan_vocab_range(tokenizer, 0, first_end, gap_mask_ref));
                    for h in handles {
                        out.push(h.join().expect("DSML vocab scan worker panicked"));
                    }
                    out
                })
            } else {
                vec![scan_vocab_range(tokenizer, 0, word_count, &gap_mask)]
            };

        let (mut scanned_keys, gap_raw, groups, quote_term_ids) =
            merge_vocab_scans(chunk_scans, word_count, tokenizer, gap_mask);

        let rep_bytes: [Vec<&[u8]>; 3] = std::array::from_fn(|q| {
            groups.header_ends[q]
                .iter()
                .map(|g| tokenizer.token_bytes_slice(g[0]).unwrap())
                .collect()
        });
        let name_eq0_bytes: Vec<(&[u8], u32)> = groups.name_equals[0]
            .iter()
            .map(|&id| (tokenizer.token_bytes_slice(id).unwrap(), id))
            .collect();
        let ctx = CommonMaskCtx {
            tokenizer,
            word_count,
            header_ends: &groups.header_ends,
            rep_bytes: &rep_bytes,
            name_equals: &groups.name_equals,
            name_eq0_bytes: &name_eq0_bytes,
            split_name_ends: &groups.split_name_ends,
            empty_names: &groups.empty_names,
            quote_term_ids: &quote_term_ids,
        };

        let mut key_done: [Option<BucketAssignments>; 256] = std::array::from_fn(|_| None);
        let mut spaced_done: [Option<SpacedBucketDone>; 256] = std::array::from_fn(|_| None);

        // Phase 2: unified LPT worker pool for sharded `KeyIndex` sorting
        // (which also extracts `terminators` in the same pass via
        // `FLAG_TERMINATOR`), `spaced_bare` sorting, `GapIndex::from_scan`,
        // and the `common_*` `VetoMask` builds.
        let (masks, gaps) = if parallel_workers >= 2 {
            enum WorkJob<'a> {
                Key(usize, usize, Vec<(SortedKey, &'a [u8])>),
                Spaced(usize, Vec<SpacedEntry<'a>>),
                CommonMask(usize),
                GapFinish(Box<GapScanData<'a>>),
            }
            impl WorkJob<'_> {
                fn weight(&self) -> usize {
                    match self {
                        Self::Key(_, _, v) => v.len(),
                        Self::Spaced(_, v) => v.len(),
                        Self::CommonMask(_) => 2500,
                        Self::GapFinish(_) => 10_000,
                    }
                }
            }
            enum WorkDone {
                Key(usize, usize, BucketAssignments),
                Spaced(usize, SpacedBucketDone),
                CommonMask(usize, CommonMaskPart),
                GapFinish(Box<GapIndex>),
            }

            let sort_workers = parallel_workers.min(8);
            let mut key_shard_counts = [0usize; 256];
            let mut jobs: Vec<WorkJob<'_>> = Vec::with_capacity(512);
            jobs.push(WorkJob::GapFinish(Box::new(GapScanData {
                invisible: &scanned_keys.invisible,
                empty_any: gap_raw.empty_any,
                empty_slash_ids: gap_raw.empty_slash_ids,
                invoke_tails: gap_raw.invoke_tails,
                empty_call_ends: gap_raw.empty_call_ends,
                by_first: gap_raw.by_first,
                space_len1: gap_raw.space_len1,
                space_by_second: gap_raw.space_by_second,
                cont_plain: gap_raw.cont_plain,
                mask: gap_raw.mask,
            })));
            for task_id in 0..NUM_COMMON_MASK_TASKS {
                jobs.push(WorkJob::CommonMask(task_id));
            }
            for (b, shard_count) in key_shard_counts.iter_mut().enumerate() {
                let kb = std::mem::take(&mut scanned_keys.sorted_buckets[b]);
                if !kb.is_empty() {
                    if kb.len() >= 4096 {
                        let shards = shard_by_second_byte(kb, sort_workers, |x| x.1);
                        *shard_count = shards.len();
                        for (s, shard) in shards.into_iter().enumerate() {
                            jobs.push(WorkJob::Key(b, s, shard));
                        }
                    } else {
                        *shard_count = 1;
                        jobs.push(WorkJob::Key(b, 0, kb));
                    }
                }
                let sb = std::mem::take(&mut scanned_keys.spaced_buckets[b]);
                if !sb.is_empty() {
                    jobs.push(WorkJob::Spaced(b, sb));
                }
            }

            let run_job = |job: WorkJob<'_>| match job {
                WorkJob::Key(b, s, v) => WorkDone::Key(b, s, sort_key_bucket(v)),
                WorkJob::Spaced(b, v) => WorkDone::Spaced(b, sort_spaced_bucket(v)),
                WorkJob::CommonMask(id) => WorkDone::CommonMask(id, run_common_mask_task(&ctx, id)),
                WorkJob::GapFinish(scan) => {
                    WorkDone::GapFinish(Box::new(GapIndex::from_scan(*scan)))
                }
            };

            jobs.sort_unstable_by_key(WorkJob::weight);
            let queue = std::sync::Mutex::new(jobs);
            let chunks = std::thread::scope(|work_scope| {
                let mut handles = Vec::with_capacity(sort_workers - 1);
                for _ in 1..sort_workers {
                    handles.push(work_scope.spawn(|| {
                        let mut out = Vec::new();
                        loop {
                            let next = {
                                let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
                                q.pop()
                            };
                            let Some(job) = next else { break };
                            out.push(run_job(job));
                        }
                        out
                    }));
                }
                let mut local = Vec::new();
                loop {
                    let next = {
                        let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
                        q.pop()
                    };
                    let Some(job) = next else { break };
                    local.push(run_job(job));
                }
                let mut all = Vec::with_capacity(sort_workers);
                all.push(local);
                for h in handles {
                    all.push(h.join().expect("DSML bucket sort worker panicked"));
                }
                all
            });

            let mut key_shards: [Vec<Option<BucketAssignments>>; 256] = std::array::from_fn(|b| {
                if key_shard_counts[b] > 1 {
                    (0..key_shard_counts[b]).map(|_| None).collect()
                } else {
                    Vec::new()
                }
            });
            let mut mask_parts: [Option<CommonMaskPart>; NUM_COMMON_MASK_TASKS] =
                std::array::from_fn(|_| None);
            let mut gaps = None;

            for chunk in chunks {
                for done in chunk {
                    match done {
                        WorkDone::Key(b, s, v) => {
                            if key_shard_counts[b] > 1 {
                                key_shards[b][s] = Some(v);
                            } else {
                                key_done[b] = Some(v);
                            }
                        }
                        WorkDone::Spaced(b, v) => spaced_done[b] = Some(v),
                        WorkDone::CommonMask(id, part) => mask_parts[id] = Some(part),
                        WorkDone::GapFinish(g) => gaps = Some(*g),
                    }
                }
            }
            for b in 0..256 {
                if key_shard_counts[b] > 1 {
                    let parts: Vec<BucketAssignments> = key_shards[b]
                        .drain(..)
                        .map(|opt| opt.expect("missing key shard"))
                        .collect();
                    key_done[b] = Some(merge_bucket_assignments(parts));
                }
            }
            (
                assemble_common_masks(mask_parts),
                gaps.expect("missing GapIndex"),
            )
        } else {
            let gaps = GapIndex::from_scan(GapScanData {
                invisible: &scanned_keys.invisible,
                empty_any: gap_raw.empty_any,
                empty_slash_ids: gap_raw.empty_slash_ids,
                invoke_tails: gap_raw.invoke_tails,
                empty_call_ends: gap_raw.empty_call_ends,
                by_first: gap_raw.by_first,
                space_len1: gap_raw.space_len1,
                space_by_second: gap_raw.space_by_second,
                cont_plain: gap_raw.cont_plain,
                mask: gap_raw.mask,
            });
            let mask_parts: [Option<CommonMaskPart>; NUM_COMMON_MASK_TASKS] =
                std::array::from_fn(|id| Some(run_common_mask_task(&ctx, id)));
            let masks = assemble_common_masks(mask_parts);
            for b in 0..256 {
                let kb = std::mem::take(&mut scanned_keys.sorted_buckets[b]);
                if !kb.is_empty() {
                    key_done[b] = Some(sort_key_bucket(kb));
                }
                let sb = std::mem::take(&mut scanned_keys.spaced_buckets[b]);
                if !sb.is_empty() {
                    spaced_done[b] = Some(sort_spaced_bucket(sb));
                }
            }
            (masks, gaps)
        };

        let MainVocabGroups {
            by_key_end,
            empty_names,
            name_equals,
            split_name_ends,
            header_ends,
            literal_ends,
            literal_ends_quoted,
            invoke_gap_ends,
            ends_without_equals,
        } = groups;
        let CommonMasks {
            split_empty_name_vetoes,
            common_ends_before_invoke,
            common_before_name_boundary,
            whole_name_completers,
            common_split_name_header,
            split_name_completers,
            common_after_name_boundary,
            common_after_name_mid_key,
            common_quoted_after_name,
            common_quoted_empty_name,
            common_before_value_invoke,
            common_before_value_param,
            common_bare_name,
        } = masks;

        let total_terms: usize = key_done.iter().flatten().map(|b| b.terminators.len()).sum();
        let mut terminators = Vec::with_capacity(total_terms);
        let mut terminators_first_byte = [0usize; 257];
        for (b, bucket) in key_done.iter().enumerate() {
            terminators_first_byte[b] = terminators.len();
            if let Some(bucket) = bucket {
                terminators.extend_from_slice(&bucket.terminators);
            }
        }
        terminators_first_byte[256] = terminators.len();
        let mut partial_param_open_terms: FastMap<&'static str, Box<[u32]>> = fast_map_new();
        let dsml_marker_end = "<｜DSML｜".len();
        for &tag in super::DSML_PARAMETER_OPEN {
            for (at, _) in tag.char_indices() {
                if at < dsml_marker_end {
                    continue;
                }
                let held = &tag[..at];
                partial_param_open_terms.entry(held).or_insert_with(|| {
                    let mut ids = Vec::new();
                    for rest in super::DSML_PARAMETER_OPEN
                        .iter()
                        .filter_map(|t| t.strip_prefix(held))
                    {
                        let prefix = rest.as_bytes();
                        let Some(&first) = prefix.first() else {
                            continue;
                        };
                        let bucket = &terminators[terminators_first_byte[usize::from(first)]
                            ..terminators_first_byte[usize::from(first) + 1]];
                        let start = bucket.partition_point(|&id| {
                            tokenizer.token_bytes_slice(id).unwrap() < prefix
                        });
                        for &id in &bucket[start..] {
                            let piece = tokenizer.token_bytes_slice(id).unwrap();
                            if !piece.starts_with(prefix) {
                                break;
                            }
                            if piece.len() > prefix.len() && !tokenizer.is_added(id) {
                                ids.push(id);
                            }
                        }
                    }
                    ids.into_boxed_slice()
                });
            }
        }
        let closed_keys = KeyIndex::assemble(tokenizer, scanned_keys, key_done, spaced_done);
        Self {
            tokenizer: owner,
            terminators,
            terminators_first_byte,
            partial_param_open_terms,
            by_key_end,
            empty_names,
            name_equals,
            split_name_ends,
            split_empty_name_vetoes,
            gaps,
            closed_keys,
            header_ends,
            literal_ends,
            literal_ends_quoted,
            common_ends_before_invoke,
            common_before_name_boundary,
            whole_name_completers,
            common_split_name_header,
            split_name_completers,
            common_after_name_boundary,
            common_after_name_mid_key,
            common_quoted_after_name,
            common_quoted_empty_name,
            common_before_value_invoke,
            common_before_value_param,
            common_bare_name,
            invoke_gap_ends,
            ends_without_equals,
        }
    }

    #[inline]
    fn terminators_for(&self, first: u8) -> &[u32] {
        let b = usize::from(first);
        &self.terminators[self.terminators_first_byte[b]..self.terminators_first_byte[b + 1]]
    }

    fn mask_invoke_gap_ends(
        &self,
        header: &super::dsml_candidates::HeaderProbe<'_>,
        index: usize,
        tools: Option<&[String]>,
        undecoded: &[u8],
        row: &mut [u32],
    ) {
        if header
            .name
            .is_some_and(|name| tools.is_some_and(|tools| !tools.iter().any(|t| t == name)))
        {
            return; // An undeclared name under auto is text.
        }
        let ends = &self.invoke_gap_ends[index];
        if header.name.is_some() {
            ends.all.apply(row);
            return;
        }
        let tokenizer = self.tokenizer.borrow();
        let mut groups = &ends.groups[..];
        if undecoded.is_empty() && header.requires_equals_to_close() {
            groups = &groups[..ends.with_equals];
        }
        let mut joined = Vec::new();
        for (len, ids) in groups {
            if !ids
                .iter()
                .any(|&id| (row[id as usize / 32] & (1u32 << (id % 32))) != 0)
            {
                continue;
            }
            let id = ids[0];
            let bytes = &tokenizer.token_bytes_slice(id).unwrap()[..*len];
            let prefix = header_bytes(bytes, tokenizer.is_added(id), undecoded, &mut joined);
            if !header.completes_call_name(prefix, tools) {
                continue;
            }
            for &id in ids {
                clear(row, id);
            }
        }
    }

    /// Advance a mask-only parser through one model token. Keep an incomplete
    /// plain UTF-8 suffix until another plain piece (or an added-token boundary).
    pub fn advance_token(
        &self,
        parser: &mut NativeParser,
        undecoded: &mut Vec<u8>,
        id: u32,
    ) -> Result<(), NativeParseError> {
        let tokenizer = self.tokenizer.borrow();
        if tokenizer.is_special(id) {
            return Ok(());
        }
        let bytes = tokenizer
            .token_bytes_slice(id)
            .ok_or_else(|| NativeParseError::emit(format!("no token for id {id}")))?;
        let prev = parser.emit_mode;
        parser.emit_mode = EmitMode::Discard;
        let result = (|| {
            if tokenizer.is_added(id) {
                if !undecoded.is_empty() {
                    parser.feed_kind("\u{fffd}", false)?;
                    undecoded.clear();
                }
                parser.feed_kind(&String::from_utf8_lossy(bytes), true)?;
            } else if let Some(text) = tokenizer
                .visible_plain_utf8(id)
                .filter(|_| undecoded.is_empty())
            {
                // The reasoning close consists entirely of added bytes. A
                // nonempty plain token cannot complete it, even after a held
                // partial close. With no trailing CR/LF to hold for that
                // close, a mask-only parser would discard the entire prefix.
                if parser.mask_only
                    && parser.mode == Mode::Reasoning
                    && parser.error.is_none()
                    && !text.ends_with(['\r', '\n'])
                {
                    parser.drain_buf(parser.buf.len());
                } else {
                    parser.feed_kind(text, false)?;
                }
            } else {
                undecoded.extend_from_slice(bytes);
                let mut at = 0;
                while at < undecoded.len() {
                    match std::str::from_utf8(&undecoded[at..]) {
                        Ok(text) => {
                            parser.feed_kind(text, false)?;
                            at = undecoded.len();
                        }
                        Err(error) => {
                            let end = at + error.valid_up_to();
                            parser.feed_kind(
                                std::str::from_utf8(&undecoded[at..end]).unwrap(),
                                false,
                            )?;
                            at = end;
                            let Some(n) = error.error_len() else { break };
                            parser.feed_kind("\u{fffd}", false)?;
                            at += n;
                        }
                    }
                }
                undecoded.drain(..at);
            }
            Ok(())
        })();
        parser.emit_mode = prev;
        result
    }

    /// Returns `true` when every target row (`0..=drafts.len()`) that
    /// [`Self::write_draft_masks`] would produce is provably unconstrained
    /// (all `u32::MAX`). Callers with an already-neutral resident mask row
    /// can skip filling, diffing, and uploading on ordinary prose/reasoning
    /// tokens without changing any mask bit.
    pub fn drafts_unconstrained(&self, parser: &NativeParser, drafts: &[u32]) -> bool {
        if parser.dsml_frame_open() {
            return false;
        }
        if parser.mode == Mode::Reasoning {
            // Even with a partial </think> held, reaching a bare DSML
            // invoke needs four distinct pieces: added close, plain '<',
            // added marker, plain invoke header. A framed call needs more.
            let Some(early) = drafts.len().checked_sub(3) else {
                return true;
            };
            let added = |&id: &u32| self.tokenizer.borrow().is_visible_added(id);
            return drafts[..early]
                .iter()
                .position(added)
                .is_none_or(|first| !drafts[first + 2..drafts.len() - 1].iter().any(added));
        }
        drafts.is_empty()
            || (parser.plain_drafts_unconstrained()
                && !drafts
                    .iter()
                    .any(|&id| self.tokenizer.borrow().is_visible_added(id)))
    }

    /// From a value with no held control marker, leaving for a sibling or the
    /// invoke close needs two tags: the depth-zero parameter close *and* its
    /// confirming follower. One added DSML marker can supply at most one tag.
    /// Until the second marker, even the row after the first close vetoes
    /// only stops. A rejected stop makes the rest of the window unreachable.
    fn value_stop_only_successors(
        &self,
        parser: &NativeParser,
        undecoded: &[u8],
        stop_ids: &[u32],
        drafts: &[u32],
    ) -> Option<usize> {
        if parser.mode != Mode::DsmlValue
            || !is_plain_dsml_tag_prefix(parser)
            || !undecoded.is_empty()
            || parser.error.is_some()
        {
            return None;
        }
        // Before the first value chunk, opening the JSON key can itself
        // exceed the call bound. Leave that transition to the real parser.
        let value = parser.value_output.as_ref()?;
        let tokenizer = self.tokenizer.borrow();
        let mut bytes = parser.buf.len();
        let mut count = 0;
        let mut saw_marker = false;
        for &id in drafts {
            if stop_ids.contains(&id) {
                break;
            }
            let text = tokenizer.visible_plain_utf8(id)?;
            if tokenizer.is_added(id) {
                // A prior close discarded as content can make a lone invoke
                // close a parser error rather than value text (TC-019).
                if saw_marker || parser.dsml_value_discarded_close || text != super::DSML_TOKEN {
                    return None;
                }
                saw_marker = true;
            }
            bytes = bytes.checked_add(text.len())?;
            count += 1;
        }
        let raw = parser.raw_len().checked_add(bytes)?;
        if raw > parser.config.max_arguments_bytes {
            return None;
        }
        if let Some(limit) = parser.config.max_call_bytes {
            let call = parser.calls.last()?;
            let held = match value.kind {
                super::ValueOutputKind::Buffered => raw,
                // A pending fragment can flush along with these bytes. One
                // input byte expands to at most six JSON bytes (`\u0000`).
                super::ValueOutputKind::String => value
                    .buffered_body_len()
                    .checked_add(value.pending_len())?
                    .checked_add(bytes)?
                    .checked_mul(6)?,
                super::ValueOutputKind::Probe => return None,
            };
            if call
                .name
                .len()
                .checked_add(call.streamed)?
                .checked_add(held)?
                > limit
            {
                return None;
            }
        }
        Some(count)
    }

    /// Classify a verifier window without touching scratch memory when every
    /// bit is known cheaply (`AllOnes` or `StopsOnly`). Returns `None` when
    /// full `write_mask` / speculative replay is required.
    pub fn classify_draft_masks(
        &self,
        parser: &NativeParser,
        undecoded: &[u8],
        stop_ids: &[u32],
        drafts: &[u32],
    ) -> Option<DraftMaskRows> {
        if self.drafts_unconstrained(parser, drafts) {
            return Some(DraftMaskRows::AllOnes);
        }
        self.value_stop_only_successors(parser, undecoded, stop_ids, drafts)
            .map(|n| DraftMaskRows::StopsOnly(1 + n))
    }

    /// Fill target rows at the committed prefix, after each proposal, and at
    /// the bonus. Never publish speculative parser state. The suffix after a
    /// zero-probability proposal is unreachable but must still normalize.
    pub fn write_draft_masks(
        &self,
        parser: &NativeParser,
        undecoded: &[u8],
        stop_ids: &[u32],
        drafts: &[u32],
        rows: &mut [u32],
        words: usize,
    ) -> Result<(), NativeParseError> {
        self.prepare_draft_masks(parser, undecoded, stop_ids, drafts, rows, words)?
            .materialize(rows, words, stop_ids);
        Ok(())
    }

    /// Like `write_draft_masks`, but leave scratch untouched when every bit is
    /// known from the returned description. A packed publisher can reuse an
    /// identical resident window without constructing or diffing its words.
    pub fn prepare_draft_masks(
        &self,
        parser: &NativeParser,
        undecoded: &[u8],
        stop_ids: &[u32],
        drafts: &[u32],
        rows: &mut [u32],
        words: usize,
    ) -> Result<DraftMaskRows, NativeParseError> {
        if words == 0
            || words < self.tokenizer.borrow().id_bound().div_ceil(32)
            || drafts
                .len()
                .checked_add(1)
                .and_then(|n| n.checked_mul(words))
                != Some(rows.len())
        {
            return Err(NativeParseError::emit("invalid packed grammar mask extent"));
        }
        if let Some(fast) = self.classify_draft_masks(parser, undecoded, stop_ids, drafts) {
            return Ok(fast);
        }
        let (mut row, mut rest) = rows.split_at_mut(words);
        self.write_mask_fresh(parser, undecoded, stop_ids, row);
        if drafts.is_empty() {
            return Ok(DraftMaskRows::Written);
        }
        // Defer deep `NativeParser` and UTF-8 tail cloning until draft 0 passes
        // row 0's mask: a vetoed first proposal leaves every trailing row neutral.
        let first = drafts[0];
        if row
            .get(first as usize / 32)
            .is_none_or(|w| w & (1 << (first % 32)) == 0)
        {
            rest.fill(u32::MAX);
            return Ok(DraftMaskRows::Written);
        }
        TRIAL_SCRATCH.with_borrow_mut(|slot| {
            let scratch = slot.get_or_insert_with(|| TrialScratch {
                parser: NativeParser::new_mask_only(Arc::clone(idle_trial_config())),
                tail: Vec::with_capacity(8),
            });
            let guard = TrialRelease(scratch);
            let TrialScratch {
                parser: trial,
                tail,
            } = &mut *guard.0;
            trial.reset_for_mask_trial(parser);
            tail.clear();
            tail.extend_from_slice(undecoded);
            for (idx, &id) in drafts.iter().enumerate() {
                if idx > 0
                    && row
                        .get(id as usize / 32)
                        .is_none_or(|w| w & (1 << (id % 32)) == 0)
                {
                    rest.fill(u32::MAX);
                    break;
                }
                // A malformed hypothetical prefix must not abort another lane or
                // change P at the deciding token. If committed, normal publication
                // handles the parser failure; no DSML state exists beyond it.
                if self.advance_token(trial, tail, id).is_err() {
                    rest.fill(u32::MAX);
                    break;
                }
                let rem_drafts = &drafts[idx + 1..];
                if let Some(fast) = self.classify_draft_masks(trial, tail, stop_ids, rem_drafts) {
                    fast.materialize(rest, words, stop_ids);
                    break;
                }
                let (next, after) = rest.split_at_mut(words);
                self.write_mask_fresh(trial, tail, stop_ids, next);
                row = next;
                rest = after;
            }
        });
        Ok(DraftMaskRows::Written)
    }

    /// Inside a value, `</parameter>` is still literal text until its follower
    /// confirms it. A confirmed framed invoke ends in an outer gap; a bare
    /// invoke returns to ordinary text.
    fn veto_invalid_invoke_follower(&self, parser: &NativeParser, row: &mut [u32]) {
        if parser.dsml_value_param_depth != 0 || !parser.buf.starts_with("</") {
            return;
        }
        let Some(end) =
            super::dsml_marker_len(&parser.buf, &parser.kinds, super::DSML_PARAMETER_CLOSE)
        else {
            return;
        };
        let held = parser.buf[end..].trim_start();
        // A single ordinary candidate can finish a structural tag only after
        // the accepted prefix contains its entire added marker.
        if !held.starts_with("</｜DSML｜") {
            return;
        }
        let missing = super::dsml_gap::missing_required_key(parser, Some(&parser.key));
        if parser.dsml_bare_invoke && !missing {
            return;
        }
        let offset = parser.buf.len() - held.len();
        let tokenizer = self.tokenizer.borrow();
        for &tag in super::DSML_INVOKE_CLOSE {
            if !super::partial_marker_fits(&parser.kinds, &parser.buf, offset, tag) {
                continue;
            }
            let rest = &tag.as_bytes()[held.len()..];
            let bucket = rest
                .first()
                .map_or(self.terminators.as_slice(), |&b| self.terminators_for(b));
            let start =
                bucket.partition_point(|&id| tokenizer.token_bytes_slice(id).unwrap() < rest);
            for &id in &bucket[start..] {
                let Some(tail) = tokenizer.token_bytes_slice(id).unwrap().strip_prefix(rest) else {
                    break;
                };
                if !tokenizer.is_added(id) && (missing || !super::dsml_gap::at_gap(tail, false)) {
                    clear(row, id);
                }
            }
        }
    }

    /// Intersect `row` with the vetoes at `parser`'s current prefix, before
    /// normalization or top-k. Start from a fresh base row at each position;
    /// this operation never enables a bit. `stop_ids` are model terminal ids,
    /// not client stop strings or a budget.
    /// `undecoded` is the ordinary decoder's not-yet-fed UTF-8 tail (0..3 bytes).
    pub fn write_mask(
        &self,
        parser: &NativeParser,
        undecoded: &[u8],
        stop_ids: &[u32],
        row: &mut [u32],
    ) {
        self.write_mask_inner(parser, undecoded, stop_ids, row, false);
    }

    /// Initialize a logically all-ones `row` directly in L1d cache without a
    /// prior `u32::MAX` fill when `GapRow` or sparse `ClosedKeys` governs the
    /// row. Bit-identical to `row.fill(u32::MAX); self.write_mask(...)`.
    fn write_mask_fresh(
        &self,
        parser: &NativeParser,
        undecoded: &[u8],
        stop_ids: &[u32],
        row: &mut [u32],
    ) {
        self.write_mask_inner(parser, undecoded, stop_ids, row, true);
    }

    fn write_mask_inner(
        &self,
        parser: &NativeParser,
        undecoded: &[u8],
        stop_ids: &[u32],
        row: &mut [u32],
        fresh: bool,
    ) {
        if !parser.dsml_frame_open() {
            if fresh {
                row.fill(u32::MAX);
            }
            return;
        }
        let tokenizer = self.tokenizer.borrow();
        assert!(row.len() >= tokenizer.id_bound().div_ceil(32));
        if parser.mode == Mode::DsmlValue && is_plain_dsml_tag_prefix(parser) {
            if fresh {
                row.fill(u32::MAX);
            }
            for &id in stop_ids {
                clear(row, id);
            }
            return;
        }
        let gap = self.gaps.row(parser, undecoded);
        let (closed_keys_ctx, invoke_attrs, hint, prepared, header_quote, param_properties) =
            if parser.mode == Mode::DsmlOuter {
                let ck = super::dsml_candidates::closed_keys::ClosedKeys::new(parser);
                let inv = super::DSML_INVOKE_OPEN
                    .iter()
                    .find_map(|s| parser.buf.strip_prefix(*s));
                let prep = inv.and_then(super::dsml_candidates::HeaderProbe::invoke);
                let mut q = 0u8;
                if inv.is_some() {
                    for b in parser.buf.bytes() {
                        tag_byte_closes(&mut q, b);
                    }
                }
                (ck, inv, RepeatHint::Inactive, prep, q, None)
            } else {
                let analysis = parser.analyze_parameter_header();
                (
                    analysis.closed_keys,
                    None,
                    analysis.hint,
                    analysis.prepared,
                    analysis.quote,
                    analysis.properties,
                )
            };
        let allow_exact_quote = undecoded.is_empty()
            && prepared
                .as_ref()
                .is_some_and(|p| p.exact_quoted_name_common());

        let mut body = |mut surviving: Option<&mut Vec<(u32, u16)>>| {
            let mut closed_done = false;
            let mut gap_done = false;
            let mut key_intersect = KeyIntersect::Normal;
            // Inside a parameter header with no gap or closed-key filter, every
            // pre-header pass (`malformed_value_close_suffixes`, `veto_invalid_invoke_follower`,
            // `veto_empty_calls`, `veto_exhausted_opener`) is a guaranteed no-op;
            // defer initializing `row` so a dense `VetoMask` can copy directly
            // instead of filling with `u32::MAX` and immediately ANDing over it.
            let mut uninit = false;
            if fresh {
                if let Some(allowed) = gap.filter(|g| !g.is_veto_sparse()) {
                    allowed.write_fresh(row);
                    gap_done = true;
                } else if let (Some(ref keys), Some(surviving)) =
                    (&closed_keys_ctx, surviving.as_deref_mut())
                {
                    if let Some(outcome) = self.closed_keys.intersect_fresh(
                        keys,
                        tokenizer,
                        undecoded,
                        allow_exact_quote,
                        row,
                        surviving,
                    ) {
                        key_intersect = outcome;
                        closed_done = true;
                    } else if let Some(allowed) = gap {
                        allowed.write_fresh(row);
                        gap_done = true;
                    } else {
                        row.fill(u32::MAX);
                    }
                } else if let Some(allowed) = gap {
                    allowed.write_fresh(row);
                    gap_done = true;
                } else if parser.mode == Mode::DsmlInvoke && &*parser.buf != "<" {
                    uninit = true;
                } else {
                    row.fill(u32::MAX);
                }
            }
            let ensure_init = |row: &mut [u32], uninit: &mut bool| {
                if *uninit {
                    row.fill(u32::MAX);
                    for &id in stop_ids {
                        clear(row, id);
                    }
                    *uninit = false;
                }
            };
            if !uninit {
                if undecoded.is_empty() {
                    // Each suffix ends in `>`, so every possible completion is in
                    // this sorted index. A pending UTF-8 scalar breaks the marker.
                    for suffix in parser.malformed_value_close_suffixes() {
                        let bucket = suffix
                            .first()
                            .map_or(self.terminators.as_slice(), |&b| self.terminators_for(b));
                        let start = bucket.partition_point(|&id| {
                            tokenizer.token_bytes_slice(id).unwrap() < suffix
                        });
                        for &id in &bucket[start..] {
                            if !tokenizer.token_bytes_slice(id).unwrap().starts_with(suffix) {
                                break;
                            }
                            if !tokenizer.is_added(id) {
                                clear(row, id);
                            }
                        }
                    }
                }
                for &id in stop_ids {
                    clear(row, id);
                }
                if parser.mode == Mode::DsmlValue && undecoded.is_empty() {
                    self.veto_invalid_invoke_follower(parser, row);
                }
                if !gap_done {
                    if let Some(allowed) = gap {
                        allowed.intersect(row);
                    }
                }
                self.gaps
                    .veto_empty_calls(parser, tokenizer, undecoded, row);
                if parser.config.schemas.is_some() && undecoded.is_empty() {
                    self.closed_keys
                        .veto_exhausted_opener(parser, tokenizer, row);
                }
            }
            if !closed_done {
                if let (Some(ref keys), Some(surviving)) =
                    (&closed_keys_ctx, surviving.as_deref_mut())
                {
                    if parser.mode == Mode::DsmlInvoke
                        && undecoded.is_empty()
                        && super::DSML_PARAMETER_OPEN.contains(&parser.buf.as_ref())
                    {
                        // The opener holds no attribute bytes. A closed-key veto
                        // therefore needs the entire `name` key and its `=` in this
                        // piece, even if another attribute comes first.
                        for &id in &self.name_equals[0] {
                            let bytes = tokenizer.token_bytes_slice(id).unwrap();
                            if !keys.allows(bytes, tokenizer.is_added(id)) {
                                clear(row, id);
                            }
                        }
                    } else {
                        key_intersect = self.closed_keys.intersect(
                            keys,
                            &self.name_equals,
                            tokenizer,
                            undecoded,
                            allow_exact_quote,
                            row,
                            surviving,
                        );
                    }
                }
            }
            if let KeyIntersect::ExactQuotedClose { quote_idx } = key_intersect {
                if let (Some(_), Some(header), None) = (invoke_attrs, &prepared, gap) {
                    self.mask_invoke_gap_ends(
                        header,
                        quote_idx + 1,
                        parser.config.declared_tools.as_deref(),
                        undecoded,
                        row,
                    );
                } else if let RepeatHint::Name { typed, .. } = hint {
                    if super::dsml_candidates::excludes_literal_name(param_properties, typed) {
                        if let Some(header) = &prepared {
                            for &id in self.closed_keys.closing_quote_literal_vetoes(quote_idx) {
                                if (row[id as usize / 32] & (1u32 << (id % 32))) != 0
                                    && !header.allows(tokenizer.token_bytes_slice(id).unwrap())
                                {
                                    clear(row, id);
                                }
                            }
                        }
                    }
                }
                return;
            }
            // Later outer gaps already validate a merged keyword + attributes
            // when compiling the gap row. A prompt-forced first invoke has no
            // such gap row. Only a plain piece after the accepted added marker
            // can both finish this keyword and contain a duplicate assignment.
            if parser.mode == Mode::DsmlOuter
                && gap.is_none()
                && invoke_attrs.is_none()
                && undecoded.is_empty()
                && parser.buf.starts_with("<｜DSML｜")
            {
                for &opener in super::DSML_INVOKE_OPEN {
                    if !super::partial_marker_fits(&parser.kinds, &parser.buf, 0, opener) {
                        continue;
                    }
                    let rest = &opener.as_bytes()[parser.buf.len()..];
                    for &id in &self.name_equals[0] {
                        if tokenizer.is_added(id) {
                            continue;
                        }
                        let piece = tokenizer.token_bytes_slice(id).unwrap();
                        if let Some(attrs) = piece.strip_prefix(rest) {
                            if super::dsml_candidates::invoke_repeats_name(None, "", attrs) {
                                clear(row, id);
                            }
                        }
                    }
                }
            }
            let allows = |piece: &[u8], added| match (&prepared, invoke_attrs) {
                (Some(header), _) => header.allows(piece),
                (None, Some(attrs)) => super::dsml_candidates::invoke_header_allows(attrs, piece),
                (None, None) => parser.dsml_allows_piece(piece, added),
            };
            let mut joined = Vec::new();
            let mut probe = |id| {
                let added = tokenizer.is_added(id);
                let bytes = tokenizer.token_bytes_slice(id).unwrap();
                allows(header_bytes(bytes, added, undecoded, &mut joined), added)
            };
            if !undecoded.is_empty() && !matches!(hint, RepeatHint::Inactive) {
                ensure_init(row, &mut uninit);
                // A BPE piece may finish both an unfinished scalar and a name.
                // Its raw bytes alone need not start with the remaining name.
                for &id in &self.terminators {
                    if !probe(id) {
                        clear(row, id);
                    }
                }
                return;
            }
            // When `ClosedKeys` narrowed `row` to `invisible` plus a small
            // surviving set, every remaining header/repeat veto only inspects
            // those surviving non-invisible IDs.
            if let (KeyIntersect::Sparse { excludes_repeats }, Some(surviving)) =
                (key_intersect, surviving.as_deref())
            {
                if undecoded.is_empty() && surviving.len() <= 512 {
                    if let Some(header) = &prepared {
                        if let Some(attrs) = invoke_attrs {
                            let open_quote = header_quote;
                            let tools = parser.config.declared_tools.as_deref();
                            let undeclared_auto = header.name.is_some_and(|n| {
                                tools.is_some_and(|ts| !ts.iter().any(|t| t == n))
                            });
                            for &(id, flags) in surviving.iter() {
                                if (flags & (FLAG_HAS_GT | FLAG_HAS_EQ)) == 0 {
                                    continue;
                                }
                                if (row[id as usize / 32] & (1u32 << (id % 32))) == 0 {
                                    continue;
                                }
                                let bytes = tokenizer.token_bytes_slice(id).unwrap();
                                if (flags & FLAG_HAS_GT) != 0 {
                                    let mut q = open_quote;
                                    if let Some(end) =
                                        bytes.iter().position(|&b| tag_byte_closes(&mut q, b))
                                    {
                                        if !header.allows(bytes) {
                                            clear(row, id);
                                            continue;
                                        }
                                        if gap.is_none() && !undeclared_auto {
                                            let suffix = &bytes[end + 1..];
                                            let added = (flags & FLAG_ADDED) != 0;
                                            if !suffix.is_empty()
                                                && !super::dsml_gap::at_gap(suffix, added)
                                                && (header.name.is_some()
                                                    || header
                                                        .completes_call_name(&bytes[..end], tools))
                                            {
                                                clear(row, id);
                                                continue;
                                            }
                                        }
                                    }
                                }
                                if (flags & FLAG_HAS_EQ) != 0
                                    && super::dsml_candidates::invoke_repeats_name(
                                        Some(header),
                                        attrs,
                                        bytes,
                                    )
                                {
                                    clear(row, id);
                                }
                            }
                            return;
                        } else if let RepeatHint::Name { .. } = hint {
                            for &(id, flags) in surviving.iter() {
                                if excludes_repeats && (flags & (FLAG_HAS_GT | FLAG_HAS_EQ)) == 0 {
                                    continue;
                                }
                                if (row[id as usize / 32] & (1u32 << (id % 32))) == 0 {
                                    continue;
                                }
                                if !probe(id) {
                                    clear(row, id);
                                }
                            }
                            return;
                        }
                    }
                }
            }
            // A token completing a partial parameter opener parses its attributes
            // from scratch. All vetoes require a terminator (including `=`); no
            // prior key, quote or attribute can straddle this token boundary.
            if let RepeatHint::PartialOpener(held) = hint {
                ensure_init(row, &mut uninit);
                if let Some(ids) = self.partial_param_open_terms.get(held) {
                    for &id in ids.iter() {
                        if (row[id as usize / 32] & (1u32 << (id % 32))) != 0 && !probe(id) {
                            clear(row, id);
                        }
                    }
                } else {
                    for rest in super::DSML_PARAMETER_OPEN
                        .iter()
                        .filter_map(|tag| tag.strip_prefix(held))
                    {
                        let prefix = rest.as_bytes();
                        let bucket = prefix
                            .first()
                            .map_or(self.terminators.as_slice(), |&b| self.terminators_for(b));
                        let start = bucket.partition_point(|&id| {
                            tokenizer.token_bytes_slice(id).unwrap() < prefix
                        });
                        for &id in &bucket[start..] {
                            let piece = tokenizer.token_bytes_slice(id).unwrap();
                            if !piece.starts_with(prefix) {
                                break;
                            }
                            if piece.len() > prefix.len()
                                && !tokenizer.is_added(id)
                                && (row[id as usize / 32] & (1u32 << (id % 32))) != 0
                                && !probe(id)
                            {
                                clear(row, id);
                            }
                        }
                    }
                }
                return;
            }
            let mut split_name_done = false;
            let mut empty_quoted_name_done = false;
            let mut before_value_empty_names_done = false;
            if invoke_attrs.is_some() || !matches!(hint, RepeatHint::Inactive) {
                let quote = header_quote;
                let index = match quote {
                    b'\'' => 1,
                    b'"' => 2,
                    _ => 0,
                };
                let boundary = prepared.as_ref().and_then(|p| p.boundary_named());
                let mut name_equals_zero_done = false;
                // A pending scalar can become whitespace or a replacement byte
                // before `>`; the precomputed rows assume a clean UTF-8 boundary.
                if undecoded.is_empty() && boundary == Some(true) && quote == 0 {
                    self.common_after_name_boundary
                        .apply_maybe_fresh(row, &mut uninit, stop_ids);
                    name_equals_zero_done = true;
                    if prepared
                        .as_ref()
                        .is_some_and(|p| p.schema_can_veto_literal())
                    {
                        for &i in &self.literal_ends {
                            let ids = &self.header_ends[0][i];
                            if ids
                                .iter()
                                .any(|&id| (row[id as usize / 32] & (1u32 << (id % 32))) != 0)
                                && !probe(ids[0])
                            {
                                for &id in ids {
                                    clear(row, id);
                                }
                            }
                        }
                    }
                } else if undecoded.is_empty()
                    && quote == 0
                    && prepared
                        .as_ref()
                        .is_some_and(|p| p.after_name_mid_key_common())
                {
                    self.common_after_name_mid_key
                        .apply_maybe_fresh(row, &mut uninit, stop_ids);
                    name_equals_zero_done = true;
                } else if undecoded.is_empty() && quote != 0 {
                    if let Some(q_idx) =
                        prepared.as_ref().and_then(|p| p.after_name_quoted_common())
                    {
                        self.common_quoted_after_name[q_idx].apply_maybe_fresh(
                            row,
                            &mut uninit,
                            stop_ids,
                        );
                        name_equals_zero_done = true;
                    } else if invoke_attrs.is_none()
                        && prepared
                            .as_ref()
                            .is_some_and(|p| p.exact_quoted_name_common())
                    {
                        let q_idx = usize::from(quote == b'"');
                        if matches!(hint, RepeatHint::Name { typed: "", .. }) {
                            self.common_quoted_empty_name[q_idx].apply_maybe_fresh(
                                row,
                                &mut uninit,
                                stop_ids,
                            );
                            empty_quoted_name_done = true;
                        } else {
                            self.common_quoted_after_name[q_idx].apply_maybe_fresh(
                                row,
                                &mut uninit,
                                stop_ids,
                            );
                        }
                        name_equals_zero_done = true;
                        if prepared
                            .as_ref()
                            .is_some_and(|p| p.schema_can_veto_literal())
                        {
                            for &i in &self.literal_ends_quoted[q_idx] {
                                let ids = &self.header_ends[q_idx + 1][i];
                                if ids
                                    .iter()
                                    .any(|&id| (row[id as usize / 32] & (1u32 << (id % 32))) != 0)
                                    && !probe(ids[0])
                                {
                                    for &id in ids {
                                        clear(row, id);
                                    }
                                }
                            }
                        }
                    } else {
                        ensure_init(row, &mut uninit);
                        for ids in &self.header_ends[index] {
                            if ids
                                .iter()
                                .any(|&id| (row[id as usize / 32] & (1u32 << (id % 32))) != 0)
                                && !probe(ids[0])
                            {
                                for &id in ids {
                                    clear(row, id);
                                }
                            }
                        }
                    }
                } else if invoke_attrs.is_none()
                    && undecoded.is_empty()
                    && quote == 0
                    && prepared
                        .as_ref()
                        .is_some_and(|p| p.before_name_boundary_common())
                {
                    self.common_before_name_boundary
                        .apply_maybe_fresh(row, &mut uninit, stop_ids);
                    name_equals_zero_done = true;
                    if prepared.as_ref().is_some_and(|p| p.has_prior_keys()) {
                        for &id in &self.whole_name_completers {
                            if (row[id as usize / 32] & (1u32 << (id % 32))) != 0 && !probe(id) {
                                clear(row, id);
                            }
                        }
                    }
                    if prepared
                        .as_ref()
                        .is_some_and(|p| p.schema_can_veto_literal())
                    {
                        for &i in &self.literal_ends {
                            let ids = &self.header_ends[0][i];
                            if ids
                                .iter()
                                .any(|&id| (row[id as usize / 32] & (1u32 << (id % 32))) != 0)
                                && !probe(ids[0])
                            {
                                for &id in ids {
                                    clear(row, id);
                                }
                            }
                        }
                    }
                } else if let Some(typed) =
                    (invoke_attrs.is_none() && undecoded.is_empty() && quote == 0)
                        .then(|| prepared.as_ref().and_then(|p| p.split_name_header_common()))
                        .flatten()
                {
                    self.common_split_name_header[typed - 1].apply_maybe_fresh(
                        row,
                        &mut uninit,
                        stop_ids,
                    );
                    name_equals_zero_done = true;
                    split_name_done = true;
                    if prepared.as_ref().is_some_and(|p| p.has_prior_keys()) {
                        for &id in &self.split_name_completers[typed - 1] {
                            if (row[id as usize / 32] & (1u32 << (id % 32))) != 0 && !probe(id) {
                                clear(row, id);
                            }
                        }
                    }
                    if prepared
                        .as_ref()
                        .is_some_and(|p| p.schema_can_veto_literal())
                    {
                        for &i in &self.literal_ends {
                            let ids = &self.header_ends[0][i];
                            if ids
                                .iter()
                                .any(|&id| (row[id as usize / 32] & (1u32 << (id % 32))) != 0)
                                && !probe(ids[0])
                            {
                                for &id in ids {
                                    clear(row, id);
                                }
                            }
                        }
                    }
                } else if undecoded.is_empty()
                    && quote == 0
                    && prepared.as_ref().is_some_and(|p| p.before_value_common())
                {
                    if invoke_attrs.is_some() {
                        self.common_before_value_invoke.apply_maybe_fresh(
                            row,
                            &mut uninit,
                            stop_ids,
                        );
                    } else {
                        self.common_before_value_param.apply_maybe_fresh(
                            row,
                            &mut uninit,
                            stop_ids,
                        );
                        before_value_empty_names_done = true;
                    }
                    name_equals_zero_done = true;
                    if prepared
                        .as_ref()
                        .is_some_and(|p| p.schema_can_veto_literal())
                    {
                        for &i in &self.literal_ends {
                            let ids = &self.header_ends[0][i];
                            if ids
                                .iter()
                                .any(|&id| (row[id as usize / 32] & (1u32 << (id % 32))) != 0)
                                && !probe(ids[0])
                            {
                                for &id in ids {
                                    clear(row, id);
                                }
                            }
                        }
                    }
                } else if undecoded.is_empty()
                    && quote == 0
                    && prepared.as_ref().is_some_and(|p| p.bare_name_common())
                {
                    self.common_bare_name
                        .apply_maybe_fresh(row, &mut uninit, stop_ids);
                    name_equals_zero_done = true;
                    if prepared
                        .as_ref()
                        .is_some_and(|p| p.schema_can_veto_literal())
                    {
                        for &i in &self.literal_ends {
                            let ids = &self.header_ends[0][i];
                            if ids
                                .iter()
                                .any(|&id| (row[id as usize / 32] & (1u32 << (id % 32))) != 0)
                                && !probe(ids[0])
                            {
                                for &id in ids {
                                    clear(row, id);
                                }
                            }
                        }
                    }
                } else if boundary == Some(false) && quote == 0 && undecoded.is_empty() {
                    self.common_ends_before_invoke
                        .apply_maybe_fresh(row, &mut uninit, stop_ids);
                } else {
                    let mut groups = &self.header_ends[index][..];
                    if quote == 0
                        && prepared
                            .as_ref()
                            .is_some_and(|p| p.requires_equals_to_close())
                    {
                        let (n, keep) = &self.ends_without_equals;
                        keep.apply_maybe_fresh(row, &mut uninit, stop_ids);
                        groups = &groups[*n..];
                    } else {
                        ensure_init(row, &mut uninit);
                    }
                    for ids in groups {
                        if ids
                            .iter()
                            .any(|&id| (row[id as usize / 32] & (1u32 << (id % 32))) != 0)
                            && !probe(ids[0])
                        {
                            for &id in ids {
                                clear(row, id);
                            }
                        }
                    }
                }
                // Inside a complete invoke opener, a gap row exists only for a
                // forced first invoke. It already vetoed every illegal suffix,
                // regardless of what name this candidate would complete. Run
                // after the header-end vetoes so dead groups are skipped.
                if let (Some(_), Some(header), None) = (invoke_attrs, &prepared, gap) {
                    ensure_init(row, &mut uninit);
                    self.mask_invoke_gap_ends(
                        header,
                        index,
                        parser.config.declared_tools.as_deref(),
                        undecoded,
                        row,
                    );
                }
                if let Some(attrs) = invoke_attrs {
                    // A second `name=` straddling this boundary requires a
                    // complete first name before the partial key. Otherwise its
                    // whole key must be in the candidate (name_equals[0]), even
                    // for `na` + `me='a' name=`. Keep the conservative path for
                    // unprepared headers and pending UTF-8.
                    let split = if undecoded.is_empty()
                        && prepared
                            .as_ref()
                            .is_some_and(|header| header.name.is_none())
                    {
                        None
                    } else {
                        let tail = attrs.trim_end();
                        (1..=4).rev().find(|&n| tail.ends_with(&"name"[..n]))
                    };
                    let mut check = |id| {
                        if (row[id as usize / 32] & (1u32 << (id % 32))) == 0 {
                            return;
                        }
                        let bytes = tokenizer.token_bytes_slice(id).unwrap();
                        let piece =
                            header_bytes(bytes, tokenizer.is_added(id), undecoded, &mut joined);
                        if super::dsml_candidates::invoke_repeats_name(
                            prepared.as_ref(),
                            attrs,
                            piece,
                        ) {
                            clear(row, id);
                        }
                    };
                    if !name_equals_zero_done {
                        for &id in &self.name_equals[0] {
                            check(id);
                        }
                    }
                    if let Some(n) = split {
                        for &id in &self.name_equals[n] {
                            check(id);
                        }
                    }
                    if !undecoded.is_empty() && split == Some(4) {
                        // `name` followed by a split Unicode separator and `=`.
                        // The raw piece starts with continuation bytes, not
                        // whitespace, so the equals bucket alone cannot find it.
                        let cont = &self.terminators
                            [self.terminators_first_byte[0x80]..self.terminators_first_byte[0xc0]];
                        for &id in cont {
                            let bytes = tokenizer.token_bytes_slice(id).unwrap();
                            if bytes.contains(&b'=') {
                                check(id);
                            }
                        }
                    }
                    return;
                }
                if !name_equals_zero_done {
                    for &id in &self.name_equals[0] {
                        if (row[id as usize / 32] & (1u32 << (id % 32))) != 0 && !probe(id) {
                            clear(row, id);
                        }
                    }
                }
            }
            match hint {
                RepeatHint::Inactive | RepeatHint::PartialOpener(_) => {
                    ensure_init(row, &mut uninit);
                }
                RepeatHint::AfterName { typed } => {
                    if typed != 0 {
                        for &id in &self.name_equals[typed] {
                            if (row[id as usize / 32] & (1u32 << (id % 32))) != 0 && !probe(id) {
                                clear(row, id);
                            }
                        }
                    }
                }
                RepeatHint::Header { previous, pending } => {
                    if split_name_done {
                        return;
                    }
                    if let Some(typed) = prepared.as_ref().and_then(|p| p.split_name_prefix()) {
                        // All closing pieces and whole `name=` keys were checked
                        // above. With no held value, only a split assignment
                        // deciding its value can still veto an empty/repeated key.
                        if typed != 0 {
                            if previous.is_empty() && pending.is_none() {
                                self.split_empty_name_vetoes[typed - 1].apply(row);
                            } else {
                                for &id in
                                    &self.name_equals[typed][..self.split_name_ends[typed - 1]]
                                {
                                    if (row[id as usize / 32] & (1u32 << (id % 32))) != 0
                                        && !probe(id)
                                    {
                                        clear(row, id);
                                    }
                                }
                            }
                        }
                        return;
                    }
                    if !before_value_empty_names_done {
                        for &id in &self.empty_names {
                            if (row[id as usize / 32] & (1u32 << (id % 32))) != 0 && !probe(id) {
                                clear(row, id);
                            }
                        }
                    }
                    for name in previous.keys().map(String::as_str).chain(pending) {
                        let Some(&last) = name.as_bytes().last() else {
                            continue;
                        };
                        for &id in &self.by_key_end[last as usize] {
                            if (row[id as usize / 32] & (1u32 << (id % 32))) == 0 {
                                continue;
                            }
                            let piece = tokenizer.token_bytes_slice(id).unwrap();
                            if (piece.windows(name.len()).any(|s| s == name.as_bytes())
                                || name.contains('\u{fffd}'))
                                && !probe(id)
                            {
                                clear(row, id);
                            }
                        }
                    }
                }
                RepeatHint::RecoveringClose {
                    indexed_prefix: Some(held),
                } => {
                    // Ordinary tag ends and whole name assignments were checked
                    // above. A plain piece completing this marker may instead
                    // recover the header even if its `>` is inside an open quote.
                    for suffix in super::DSML_PARAMETER_CLOSE
                        .iter()
                        .filter_map(|tag| tag.strip_prefix(held))
                        .map(str::as_bytes)
                    {
                        let bucket = suffix
                            .first()
                            .map_or(self.terminators.as_slice(), |&b| self.terminators_for(b));
                        let start = bucket.partition_point(|&id| {
                            tokenizer.token_bytes_slice(id).unwrap() < suffix
                        });
                        for &id in &bucket[start..] {
                            if !tokenizer.token_bytes_slice(id).unwrap().starts_with(suffix) {
                                break;
                            }
                            if !tokenizer.is_added(id)
                                && (row[id as usize / 32] & (1u32 << (id % 32))) != 0
                                && !probe(id)
                            {
                                clear(row, id);
                            }
                        }
                    }
                }
                RepeatHint::RecoveringClose {
                    indexed_prefix: None,
                } => {
                    for &id in &self.terminators {
                        if (row[id as usize / 32] & (1u32 << (id % 32))) != 0 && !probe(id) {
                            clear(row, id);
                        }
                    }
                }
                RepeatHint::Name {
                    typed,
                    quote,
                    previous,
                    pending,
                } => {
                    let empty = (!empty_quoted_name_done).then_some("");
                    for name in previous
                        .keys()
                        .map(String::as_str)
                        .chain(pending)
                        .chain(empty)
                    {
                        let Some(rest) = name.strip_prefix(typed) else {
                            continue;
                        };
                        if rest.contains('\u{fffd}') {
                            // Several invalid UTF-8 spellings can decode to the
                            // same replacement character, so raw ordering is not
                            // an index into this particular name's spellings.
                            for &id in &self.terminators {
                                if (row[id as usize / 32] & (1u32 << (id % 32))) != 0 && !probe(id)
                                {
                                    clear(row, id);
                                }
                            }
                            return;
                        }
                        // Find tokens beginning with the remainder *and* its quote.
                        // `command` must never veto the `er` that makes `commander`.
                        let prefix = || rest.bytes().chain(quote);
                        let n = rest.len() + usize::from(quote.is_some());
                        let bucket = rest
                            .as_bytes()
                            .first()
                            .copied()
                            .or(quote)
                            .map_or(self.terminators.as_slice(), |b| self.terminators_for(b));
                        let begin = bucket.partition_point(|&id| {
                            let piece = tokenizer.token_bytes_slice(id).unwrap();
                            piece.iter().copied().take(n).cmp(prefix()).is_lt()
                        });
                        for &id in &bucket[begin..] {
                            let piece = tokenizer.token_bytes_slice(id).unwrap();
                            if !piece.iter().copied().take(n).eq(prefix()) {
                                break;
                            }
                            if (row[id as usize / 32] & (1u32 << (id % 32))) != 0
                                && (quote.is_some() || !probe(id))
                            {
                                clear(row, id);
                            }
                        }
                    }
                }
            }
        };
        if closed_keys_ctx.is_some() {
            SURVIVING.with_borrow_mut(|surviving| {
                surviving.clear();
                body(Some(surviving));
            });
        } else {
            body(None);
        }
    }
}

// As in advance_token: plain bytes extend a pending scalar; a visible added
// piece flushes it as U+FFFD before its own bytes reach the header parser.
pub(super) fn header_bytes<'a>(
    bytes: &'a [u8],
    added: bool,
    undecoded: &[u8],
    joined: &'a mut Vec<u8>,
) -> &'a [u8] {
    if undecoded.is_empty() {
        return bytes;
    }
    joined.clear();
    joined.extend_from_slice(if added {
        "\u{fffd}".as_bytes()
    } else {
        undecoded
    });
    joined.extend_from_slice(bytes);
    joined
}

fn shard_by_second_byte<'a, T>(
    items: Vec<T>,
    target_shards: usize,
    bytes_of: impl Fn(&T) -> &'a [u8],
) -> Vec<Vec<T>> {
    let total = items.len();
    let mut sub: [Vec<T>; 257] = std::array::from_fn(|_| Vec::new());
    for item in items {
        let b = bytes_of(&item);
        let idx = b.get(1).map_or(0, |&b1| 1 + usize::from(b1));
        sub[idx].push(item);
    }
    let target = (total / target_shards.max(1)).max(512);
    let mut shards = Vec::with_capacity(target_shards + 1);
    let mut cur = Vec::new();
    for bucket in sub {
        if bucket.is_empty() {
            continue;
        }
        if !cur.is_empty() && cur.len() + bucket.len() > target && shards.len() + 1 < target_shards
        {
            shards.push(std::mem::take(&mut cur));
        }
        cur.extend(bucket);
    }
    if !cur.is_empty() {
        shards.push(cur);
    }
    shards
}

struct GapRawParts<'a> {
    empty_any: Vec<u32>,
    empty_slash_ids: Vec<u32>,
    invoke_tails: [Vec<u32>; 3],
    empty_call_ends: [Vec<(u32, usize)>; 3],
    by_first: [Vec<(&'a [u8], u32, bool)>; 256],
    space_len1: Vec<(&'a [u8], u32, bool)>,
    space_by_second: [Vec<(&'a [u8], u32, bool)>; 256],
    cont_plain: Vec<(&'a [u8], u32)>,
    mask: GapTagMask,
}

struct VocabChunkScan<'a> {
    start_word: usize,
    end_word: usize,
    // Disjoint local bitmap windows (`end_word - start_word` words each).
    invisible: Vec<u32>,
    before_value_base: Vec<u32>,
    bare_ends: Vec<u32>,
    empty_any: Vec<u32>,
    invoke_tails: [Vec<u32>; 3],
    // KeyIndex buckets
    sorted_buckets: [Vec<(SortedKey, &'a [u8])>; 256],
    spaced_buckets: [Vec<SpacedEntry<'a>>; 256],
    opening: [Vec<(u32, usize)>; 2],
    recovery_ends: Vec<u32>,
    // MainVocab buckets
    by_key_end: [Vec<u32>; 256],
    empty_names: Vec<u32>,
    name_eq0: Vec<u32>,
    split_front: [Vec<u32>; 4],
    split_back: [Vec<u32>; 4],
    end_entries: [Vec<(&'a [u8], bool, u32)>; 3],
    invoke_gap_entries: [Vec<(&'a [u8], bool, u32)>; 3],
    // GapIndex buckets (flat vectors avoid 2×256 per-worker `Vec` allocations)
    empty_slash_ids: Vec<u32>,
    empty_call_ends: [Vec<(u32, usize)>; 3],
    gap_first_entries: Vec<(u8, &'a [u8], u32, bool)>,
    space_len1: Vec<(&'a [u8], u32, bool)>,
    space_second_entries: Vec<(u8, &'a [u8], u32, bool)>,
    cont_plain: Vec<(&'a [u8], u32)>,
}

struct MainVocabGroups {
    by_key_end: [Vec<u32>; 256],
    empty_names: Vec<u32>,
    name_equals: [Vec<u32>; 5],
    split_name_ends: [usize; 4],
    header_ends: [Vec<Vec<u32>>; 3],
    literal_ends: Vec<usize>,
    literal_ends_quoted: [Vec<usize>; 2],
    invoke_gap_ends: [InvokeGapEnds; 3],
    ends_without_equals: (usize, VetoMask),
}

struct CommonMasks {
    split_empty_name_vetoes: [VetoMask; 4],
    common_ends_before_invoke: VetoMask,
    common_before_name_boundary: VetoMask,
    whole_name_completers: Vec<u32>,
    common_split_name_header: [VetoMask; 4],
    split_name_completers: [Vec<u32>; 4],
    common_after_name_boundary: VetoMask,
    common_after_name_mid_key: VetoMask,
    common_quoted_after_name: [VetoMask; 2],
    common_quoted_empty_name: [VetoMask; 2],
    common_before_value_invoke: VetoMask,
    common_before_value_param: VetoMask,
    common_bare_name: VetoMask,
}

const NUM_COMMON_MASK_TASKS: usize = 11;

struct CommonMaskCtx<'a> {
    tokenizer: &'a Tokenizer,
    word_count: usize,
    header_ends: &'a [Vec<Vec<u32>>; 3],
    rep_bytes: &'a [Vec<&'a [u8]>; 3],
    name_equals: &'a [Vec<u32>; 5],
    name_eq0_bytes: &'a [(&'a [u8], u32)],
    split_name_ends: &'a [usize; 4],
    empty_names: &'a [u32],
    quote_term_ids: &'a [Vec<u32>; 2],
}

enum CommonMaskPart {
    BeforeInvokeAndName(VetoMask, VetoMask, Vec<u32>),
    AfterNameBoundary(VetoMask),
    AfterNameMidKey(VetoMask),
    QuotedSingle(VetoMask, VetoMask),
    QuotedDouble(VetoMask, VetoMask),
    BeforeValue(VetoMask, VetoMask),
    BareName(VetoMask),
    SplitName(usize, VetoMask, VetoMask, Vec<u32>),
}

fn build_header_probe_words(
    ctx: &CommonMaskCtx<'_>,
    probe: &super::dsml_candidates::HeaderProbe<'_>,
    quote_idx: usize,
) -> Vec<u32> {
    let mut words = vec![u32::MAX; ctx.word_count];
    for (group, &bytes) in ctx.header_ends[quote_idx]
        .iter()
        .zip(ctx.rep_bytes[quote_idx].iter())
    {
        if !probe.allows(bytes) {
            for &id in group {
                clear(&mut words, id);
            }
        }
    }
    words
}

fn build_combined_probe_words(ctx: &CommonMaskCtx<'_>, attrs: &str, quote_idx: usize) -> Vec<u32> {
    let probe = super::dsml_candidates::HeaderProbe::invoke(attrs).unwrap();
    let mut words = build_header_probe_words(ctx, &probe, quote_idx);
    for &(bytes, id) in ctx.name_eq0_bytes {
        if !probe.allows(bytes) {
            clear(&mut words, id);
        }
    }
    words
}

fn run_common_mask_task(ctx: &CommonMaskCtx<'_>, task_id: usize) -> CommonMaskPart {
    match task_id {
        0 => {
            let probe = super::dsml_candidates::HeaderProbe::invoke("").unwrap();
            let base = build_header_probe_words(ctx, &probe, 0);
            let mut combined = base.clone();
            let mut whole_name_completers = Vec::new();
            for &(bytes, id) in ctx.name_eq0_bytes {
                if !probe.allows(bytes) {
                    clear(&mut combined, id);
                } else if super::dsml_candidates::finishes_name_after("", bytes) {
                    whole_name_completers.push(id);
                }
            }
            CommonMaskPart::BeforeInvokeAndName(
                VetoMask::compile(base),
                VetoMask::compile(combined),
                whole_name_completers,
            )
        }
        1 => CommonMaskPart::AfterNameBoundary(VetoMask::compile(build_combined_probe_words(
            ctx,
            " name='_'",
            0,
        ))),
        2 => CommonMaskPart::AfterNameMidKey(VetoMask::compile(build_combined_probe_words(
            ctx,
            " name='_' _",
            0,
        ))),
        3 => {
            let single = build_combined_probe_words(ctx, " name='_' _='", 1);
            let mut empty = single.clone();
            for &id in &ctx.quote_term_ids[0] {
                clear(&mut empty, id);
            }
            CommonMaskPart::QuotedSingle(VetoMask::compile(single), VetoMask::compile(empty))
        }
        4 => {
            let double = build_combined_probe_words(ctx, " name='_' _=\"", 2);
            let mut empty = double.clone();
            for &id in &ctx.quote_term_ids[1] {
                clear(&mut empty, id);
            }
            CommonMaskPart::QuotedDouble(VetoMask::compile(double), VetoMask::compile(empty))
        }
        5 => {
            let probe = super::dsml_candidates::HeaderProbe::invoke(" name=").unwrap();
            let base = build_header_probe_words(ctx, &probe, 0);
            let mut inv_words = base.clone();
            for &(bytes, id) in ctx.name_eq0_bytes {
                if !probe.allows_duplicate_only(bytes) {
                    clear(&mut inv_words, id);
                }
            }
            let mut param_words = base;
            for &(bytes, id) in ctx.name_eq0_bytes {
                if !probe.allows(bytes) {
                    clear(&mut param_words, id);
                }
            }
            for &id in ctx.empty_names {
                if !probe.allows(ctx.tokenizer.token_bytes_slice(id).unwrap()) {
                    clear(&mut param_words, id);
                }
            }
            CommonMaskPart::BeforeValue(
                VetoMask::compile(inv_words),
                VetoMask::compile(param_words),
            )
        }
        6 => CommonMaskPart::BareName(VetoMask::compile(build_combined_probe_words(
            ctx, " name=_", 0,
        ))),
        7..=10 => {
            let idx = task_id - 7;
            let typed = idx + 1;
            let prefix = &"name"[..typed];
            let probe = super::dsml_candidates::HeaderProbe::invoke(prefix).unwrap();
            let mut split_words = vec![u32::MAX; ctx.word_count];
            for &id in &ctx.name_equals[typed][..ctx.split_name_ends[idx]] {
                if !probe.allows(ctx.tokenizer.token_bytes_slice(id).unwrap()) {
                    clear(&mut split_words, id);
                }
            }
            let split_empty = VetoMask::compile(split_words);
            let mut words = build_header_probe_words(ctx, &probe, 0);
            for &(bytes, id) in ctx.name_eq0_bytes {
                if !probe.allows(bytes) {
                    clear(&mut words, id);
                }
            }
            split_empty.apply(&mut words);
            let hdr = VetoMask::compile(words);
            let mut completers = Vec::new();
            for &id in ctx.name_equals[typed].iter().chain(&ctx.name_equals[0]) {
                let bytes = ctx.tokenizer.token_bytes_slice(id).unwrap();
                if probe.allows(bytes) && super::dsml_candidates::finishes_name_after(prefix, bytes)
                {
                    completers.push(id);
                }
            }
            completers.sort_unstable();
            completers.dedup();
            CommonMaskPart::SplitName(idx, split_empty, hdr, completers)
        }
        _ => unreachable!(),
    }
}

fn assemble_common_masks(parts: [Option<CommonMaskPart>; NUM_COMMON_MASK_TASKS]) -> CommonMasks {
    let mut split_empty_name_vetoes: [Option<VetoMask>; 4] = std::array::from_fn(|_| None);
    let mut common_split_name_header: [Option<VetoMask>; 4] = std::array::from_fn(|_| None);
    let mut split_name_completers: [Vec<u32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut common_ends_before_invoke = None;
    let mut common_before_name_boundary = None;
    let mut whole_name_completers = Vec::new();
    let mut common_after_name_boundary = None;
    let mut common_after_name_mid_key = None;
    let mut quoted_after_0 = None;
    let mut quoted_after_1 = None;
    let mut quoted_empty_0 = None;
    let mut quoted_empty_1 = None;
    let mut common_before_value_invoke = None;
    let mut common_before_value_param = None;
    let mut common_bare_name = None;

    for part in parts.into_iter().flatten() {
        match part {
            CommonMaskPart::BeforeInvokeAndName(inv, boundary, completers) => {
                common_ends_before_invoke = Some(inv);
                common_before_name_boundary = Some(boundary);
                whole_name_completers = completers;
            }
            CommonMaskPart::AfterNameBoundary(m) => common_after_name_boundary = Some(m),
            CommonMaskPart::AfterNameMidKey(m) => common_after_name_mid_key = Some(m),
            CommonMaskPart::QuotedSingle(after, empty) => {
                quoted_after_0 = Some(after);
                quoted_empty_0 = Some(empty);
            }
            CommonMaskPart::QuotedDouble(after, empty) => {
                quoted_after_1 = Some(after);
                quoted_empty_1 = Some(empty);
            }
            CommonMaskPart::BeforeValue(inv, param) => {
                common_before_value_invoke = Some(inv);
                common_before_value_param = Some(param);
            }
            CommonMaskPart::BareName(m) => common_bare_name = Some(m),
            CommonMaskPart::SplitName(idx, empty_v, hdr, completers) => {
                split_empty_name_vetoes[idx] = Some(empty_v);
                common_split_name_header[idx] = Some(hdr);
                split_name_completers[idx] = completers;
            }
        }
    }

    CommonMasks {
        split_empty_name_vetoes: split_empty_name_vetoes.map(|m| m.unwrap()),
        common_ends_before_invoke: common_ends_before_invoke.unwrap(),
        common_before_name_boundary: common_before_name_boundary.unwrap(),
        whole_name_completers,
        common_split_name_header: common_split_name_header.map(|m| m.unwrap()),
        split_name_completers,
        common_after_name_boundary: common_after_name_boundary.unwrap(),
        common_after_name_mid_key: common_after_name_mid_key.unwrap(),
        common_quoted_after_name: [quoted_after_0.unwrap(), quoted_after_1.unwrap()],
        common_quoted_empty_name: [quoted_empty_0.unwrap(), quoted_empty_1.unwrap()],
        common_before_value_invoke: common_before_value_invoke.unwrap(),
        common_before_value_param: common_before_value_param.unwrap(),
        common_bare_name: common_bare_name.unwrap(),
    }
}

fn record_name_equals_chunk(
    id: u32,
    text: &str,
    name_eq0: &mut Vec<u32>,
    split_front: &mut [Vec<u32>; 4],
    split_back: &mut [Vec<u32>; 4],
) {
    for (at, _) in text.match_indices('=') {
        let before = text[..at].trim_end();
        let typed = if before.ends_with("name") {
            0 // complete `name=` somewhere within this piece
        } else if before.len() < 4 && "name".ends_with(before) {
            4 - before.len() // piece starts with the remainder of `name`
        } else {
            continue;
        };
        if typed == 0 {
            if name_eq0.last() != Some(&id) {
                name_eq0.push(id);
            }
        } else {
            let idx = typed - 1;
            if split_front[idx].last() == Some(&id) || split_back[idx].last() == Some(&id) {
                continue;
            }
            if super::dsml_candidates::finishes_split_name(typed, text) {
                split_front[idx].push(id);
            } else {
                split_back[idx].push(id);
            }
        }
    }
}

const CLS_TERM: u8 = 1 << 0;
const CLS_EQ: u8 = 1 << 1;
const CLS_GT: u8 = 1 << 2;
const CLS_NON_ASCII: u8 = 1 << 3;

const VOCAB_BYTE_CLASS: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let mut c = 0u8;
        if b >= 0x80 {
            c |= CLS_NON_ASCII;
        } else {
            if b == b'=' {
                c |= CLS_EQ;
            }
            if b == b'>' {
                c |= CLS_GT;
            }
            if matches!(
                b,
                b'\'' | b'"' | b'>' | b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c
            ) {
                c |= CLS_TERM;
            }
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn scan_vocab_range<'a>(
    tokenizer: &'a Tokenizer,
    start_word: usize,
    end_word: usize,
    gap_mask: &GapTagMask,
) -> VocabChunkScan<'a> {
    let local_words = end_word.saturating_sub(start_word);
    let mut invisible = vec![0u32; local_words];
    let mut before_value_base = vec![0u32; local_words];
    let mut bare_ends = vec![0u32; local_words];
    let mut empty_any = vec![0u32; local_words];
    let mut invoke_tails = std::array::from_fn(|_| vec![u32::MAX; local_words]);

    let mut sorted_buckets: [Vec<(SortedKey, &[u8])>; 256] = std::array::from_fn(|_| Vec::new());
    let mut spaced_buckets: [Vec<SpacedEntry<'_>>; 256] = std::array::from_fn(|_| Vec::new());
    let mut opening: [Vec<(u32, usize)>; 2] = Default::default();
    let mut recovery_ends = Vec::new();

    let mut by_key_end: [Vec<u32>; 256] = std::array::from_fn(|_| Vec::new());
    let mut empty_names = Vec::new();
    let mut name_eq0 = Vec::new();
    let mut split_front: [Vec<u32>; 4] = Default::default();
    let mut split_back: [Vec<u32>; 4] = Default::default();
    let mut end_entries: [Vec<(&[u8], bool, u32)>; 3] = Default::default();
    let mut invoke_gap_entries: [Vec<(&[u8], bool, u32)>; 3] = Default::default();

    let mut empty_slash_ids = Vec::new();
    let mut empty_call_ends: [Vec<(u32, usize)>; 3] = Default::default();
    let mut gap_first_entries = Vec::new();
    let mut space_len1 = Vec::new();
    let mut space_second_entries = Vec::new();
    let mut cont_plain = Vec::new();

    let start_id = (start_word * 32) as u32;
    let end_id = ((end_word * 32) as u32).min(tokenizer.id_space());

    for id in start_id..end_id {
        let Some(bytes) = tokenizer.token_bytes_slice(id) else {
            continue;
        };
        let lw = (id as usize / 32) - start_word;
        let bit = 1u32 << (id % 32);
        if tokenizer.is_special(id) || bytes.is_empty() {
            invisible[lw] |= bit;
            before_value_base[lw] |= bit;
            empty_any[lw] |= bit;
            continue;
        }
        let added = tokenizer.is_added(id);
        let b0 = bytes[0];
        let b0_idx = usize::from(b0);

        let mut flags = 0u8;
        let mut inner_term = false;
        let mut has_empty_quote = false;
        let mut prev = 0u8;
        for (at, &b) in bytes.iter().enumerate() {
            let c = VOCAB_BYTE_CLASS[b as usize];
            flags |= c;
            if at != 0 {
                if (c & CLS_TERM) != 0 {
                    inner_term = true;
                }
                if (b == b'\'' && prev == b'\'') || (b == b'"' && prev == b'"') {
                    has_empty_quote = true;
                }
            }
            prev = b;
        }

        // 1. Shared `>` close handling for both MainVocab and GapIndex.
        if (flags & CLS_GT) != 0 {
            for (index, mut quote) in [0, b'\'', b'"'].into_iter().enumerate() {
                if let Some(end) = bytes.iter().position(|&b| tag_byte_closes(&mut quote, b)) {
                    let suffix = &bytes[end + 1..];
                    let suffix_at_gap = suffix.is_empty() || super::dsml_gap::at_gap(suffix, added);
                    if !suffix_at_gap {
                        invoke_tails[index][lw] &= !bit;
                        invoke_gap_entries[index].push((&bytes[..end], added, id));
                    } else if suffix.ends_with(b"</") {
                        empty_call_ends[index].push((id, end));
                    }
                    end_entries[index].push((&bytes[..=end], added, id));
                }
            }
        }

        // 2. GapIndex prefix/continuation/empty-gap classification.
        if b0 == b' ' {
            if gap_mask.space_at_tag_end {
                gap_first_entries.push((b0, bytes, id, added));
            } else if bytes.len() == 1 {
                space_len1.push((bytes, id, added));
            } else if gap_mask.needed_space_second[usize::from(bytes[1])] {
                space_second_entries.push((bytes[1], bytes, id, added));
            }
        } else if gap_mask.needed_first[b0_idx] {
            gap_first_entries.push((b0, bytes, id, added));
        }
        if (0x80..0xc0).contains(&b0) && !added {
            cont_plain.push((bytes, id));
        }
        if (b0 >= 0x80 || b0 == b'<' || matches!(b0, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c))
            && super::dsml_gap::at_gap(bytes, added)
        {
            empty_any[lw] |= bit;
            if bytes.ends_with(b"</") {
                empty_slash_ids.push(id);
            }
        }

        // 3. MainVocab terminator / key_end / empty_names / name_equals.
        let is_term = if (flags & CLS_NON_ASCII) == 0 {
            if inner_term {
                let mut p = b0;
                for &b in &bytes[1..] {
                    if (VOCAB_BYTE_CLASS[b as usize] & CLS_TERM) != 0 {
                        let ids = &mut by_key_end[p as usize];
                        if ids.last() != Some(&id) {
                            ids.push(id);
                        }
                    }
                    p = b;
                }
            }
            if has_empty_quote {
                empty_names.push(id);
            }
            if (flags & CLS_EQ) != 0 {
                let text = std::str::from_utf8(bytes).expect("ASCII is valid UTF-8");
                record_name_equals_chunk(
                    id,
                    text,
                    &mut name_eq0,
                    &mut split_front,
                    &mut split_back,
                );
            }
            (flags & (CLS_TERM | CLS_EQ)) != 0
        } else {
            let text = String::from_utf8_lossy(bytes);
            if has_empty_quote || text.contains("''") || text.contains("\"\"") {
                empty_names.push(id);
            }
            let has_eq = (flags & CLS_EQ) != 0;
            if has_eq {
                record_name_equals_chunk(
                    id,
                    &text,
                    &mut name_eq0,
                    &mut split_front,
                    &mut split_back,
                );
            }
            let mut terminates = false;
            for (at, ch) in text.char_indices() {
                if matches!(ch, '\'' | '"' | '>') || ch.is_whitespace() {
                    terminates = true;
                    if at != 0 {
                        let ids = &mut by_key_end[text.as_bytes()[at - 1] as usize];
                        if ids.last() != Some(&id) {
                            ids.push(id);
                        }
                    }
                }
            }
            // A byte-fallback token might complete a Unicode separator.
            terminates || has_eq || matches!(text, std::borrow::Cow::Owned(_))
        };

        // 4. KeyIndex pre-packed `SortedKey` + `value_start`/`name_end`.
        let mut key_flags = u16::from(added) * FLAG_ADDED;
        if (flags & CLS_GT) != 0 {
            key_flags |= FLAG_HAS_GT;
        }
        if (flags & CLS_EQ) != 0 {
            key_flags |= FLAG_HAS_EQ;
        }
        if is_term {
            key_flags |= FLAG_TERMINATOR;
        }
        sorted_buckets[b0_idx].push((make_sorted_key(bytes, id, key_flags), bytes));

        let (start, is_bare_end) = classify_key_token(bytes);
        match start {
            None | Some((Some(_), b"")) => {
                before_value_base[lw] |= bit;
            }
            Some((None, rest)) if rest.len() < bytes.len() => {
                spaced_buckets[usize::from(rest[0])].push((rest, (id, bytes.len() - rest.len())));
            }
            Some((Some(quote), rest)) => {
                opening[usize::from(quote == b'"')].push((id, bytes.len() - rest.len()));
            }
            Some((None, _)) => {}
        }
        if is_bare_end {
            bare_ends[lw] |= bit;
        } else if !added && matches!(bytes, b"<" | b"</") {
            recovery_ends.push(id);
        }
    }

    VocabChunkScan {
        start_word,
        end_word,
        invisible,
        before_value_base,
        bare_ends,
        empty_any,
        invoke_tails,
        sorted_buckets,
        spaced_buckets,
        opening,
        recovery_ends,
        by_key_end,
        empty_names,
        name_eq0,
        split_front,
        split_back,
        end_entries,
        invoke_gap_entries,
        empty_slash_ids,
        empty_call_ends,
        gap_first_entries,
        space_len1,
        space_second_entries,
        cont_plain,
    }
}

fn concat_chunks<'a, T>(
    chunks: &mut [VocabChunkScan<'a>],
    mut take: impl FnMut(&mut VocabChunkScan<'a>) -> Vec<T>,
) -> Vec<T> {
    if chunks.len() == 1 {
        return take(&mut chunks[0]);
    }
    let mut parts: Vec<Vec<T>> = chunks.iter_mut().map(take).collect();
    let total: usize = parts.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for p in parts.drain(..) {
        out.extend(p);
    }
    out
}

fn merge_vocab_scans<'a>(
    mut chunks: Vec<VocabChunkScan<'a>>,
    word_count: usize,
    tokenizer: &'a Tokenizer,
    gap_mask: GapTagMask,
) -> (
    ScannedKeyIndex<'a>,
    GapRawParts<'a>,
    MainVocabGroups,
    [Vec<u32>; 2],
) {
    let (invisible, before_value_base, bare_ends, empty_any, invoke_tails) = if chunks.len() == 1 {
        let c = &mut chunks[0];
        (
            std::mem::take(&mut c.invisible),
            std::mem::take(&mut c.before_value_base),
            std::mem::take(&mut c.bare_ends),
            std::mem::take(&mut c.empty_any),
            std::array::from_fn(|i| std::mem::take(&mut c.invoke_tails[i])),
        )
    } else {
        let mut invisible = vec![0u32; word_count];
        let mut before_value_base = vec![0u32; word_count];
        let mut bare_ends = vec![0u32; word_count];
        let mut empty_any = vec![0u32; word_count];
        let mut invoke_tails: [Vec<u32>; 3] = std::array::from_fn(|_| vec![u32::MAX; word_count]);
        for c in &chunks {
            let r = c.start_word..c.end_word;
            invisible[r.clone()].copy_from_slice(&c.invisible);
            before_value_base[r.clone()].copy_from_slice(&c.before_value_base);
            bare_ends[r.clone()].copy_from_slice(&c.bare_ends);
            empty_any[r.clone()].copy_from_slice(&c.empty_any);
            for (dst_tail, src_tail) in invoke_tails.iter_mut().zip(&c.invoke_tails) {
                dst_tail[r.clone()].copy_from_slice(src_tail);
            }
        }
        (
            invisible,
            before_value_base,
            bare_ends,
            empty_any,
            invoke_tails,
        )
    };

    let sorted_buckets: [Vec<(SortedKey, &'a [u8])>; 256] = std::array::from_fn(|b| {
        concat_chunks(&mut chunks, |c| std::mem::take(&mut c.sorted_buckets[b]))
    });
    let mut first_byte = [0usize; 257];
    for b in 0..256 {
        first_byte[1 + b] = first_byte[b] + sorted_buckets[b].len();
    }
    let quote_term_ids: [Vec<u32>; 2] = [b'\'', b'"'].map(|q| {
        sorted_buckets[usize::from(q)]
            .iter()
            .filter_map(|&(k, _)| ((k.flags & FLAG_TERMINATOR) != 0).then_some(k.id))
            .collect()
    });
    let spaced_buckets: [Vec<SpacedEntry<'a>>; 256] = std::array::from_fn(|b| {
        concat_chunks(&mut chunks, |c| std::mem::take(&mut c.spaced_buckets[b]))
    });
    let opening: [Vec<(u32, usize)>; 2] =
        std::array::from_fn(|i| concat_chunks(&mut chunks, |c| std::mem::take(&mut c.opening[i])));
    let recovery_ends = concat_chunks(&mut chunks, |c| std::mem::take(&mut c.recovery_ends));

    let scanned_keys = ScannedKeyIndex {
        sorted_buckets,
        spaced_buckets,
        first_byte,
        opening,
        invisible,
        before_value_base,
        bare_ends,
        recovery_ends,
    };

    let by_key_end: [Vec<u32>; 256] = std::array::from_fn(|b| {
        concat_chunks(&mut chunks, |c| std::mem::take(&mut c.by_key_end[b]))
    });
    let empty_names = concat_chunks(&mut chunks, |c| std::mem::take(&mut c.empty_names));

    let mut name_equals: [Vec<u32>; 5] = Default::default();
    let mut split_name_ends = [0usize; 4];
    name_equals[0] = concat_chunks(&mut chunks, |c| std::mem::take(&mut c.name_eq0));
    for idx in 0..4 {
        let mut bucket = concat_chunks(&mut chunks, |c| std::mem::take(&mut c.split_front[idx]));
        split_name_ends[idx] = bucket.len();
        let back = concat_chunks(&mut chunks, |c| std::mem::take(&mut c.split_back[idx]));
        bucket.extend_from_slice(&back);
        name_equals[idx + 1] = bucket;
    }

    type EndGroupMap<'b> = FastMap<(&'b [u8], bool), Vec<u32>>;
    let mut ends: [EndGroupMap<'a>; 3] = std::array::from_fn(|_| fast_map_new());
    let mut invoke_gap_ends_map: [EndGroupMap<'a>; 3] = std::array::from_fn(|_| fast_map_new());
    for c in &chunks {
        for i in 0..3 {
            for &(prefix, added, id) in &c.invoke_gap_entries[i] {
                invoke_gap_ends_map[i]
                    .entry((prefix, added))
                    .or_default()
                    .push(id);
            }
            for &(through_close, added, id) in &c.end_entries[i] {
                ends[i].entry((through_close, added)).or_default().push(id);
            }
        }
    }

    let invoke_gap_ends = invoke_gap_ends_map.map(|by_prefix| {
        let mut groups = Vec::with_capacity(by_prefix.len());
        let mut with_equals = 0;
        let mut denied_all = vec![u32::MAX; word_count];
        for ((prefix, _), ids) in by_prefix {
            for &id in &ids {
                clear(&mut denied_all, id);
            }
            let end = groups.len();
            groups.push((prefix.len(), ids));
            if prefix.contains(&b'=') {
                groups.swap(with_equals, end);
                with_equals += 1;
            }
        }
        InvokeGapEnds {
            groups,
            with_equals,
            all: VetoMask::compile(denied_all),
        }
    });
    let [unquoted, single, double] = ends;
    let mut groups = Vec::with_capacity(unquoted.len());
    let mut n = 0;
    let mut denied = vec![u32::MAX; word_count];
    for ((through_close, _), ids) in unquoted {
        let end = groups.len();
        groups.push(ids);
        if !through_close.contains(&b'=') {
            for &id in &groups[end] {
                clear(&mut denied, id);
            }
            groups.swap(n, end);
            n += 1;
        }
    }
    let ends_without_equals = (n, VetoMask::compile(denied));
    let header_ends = [
        groups,
        single.into_values().collect(),
        double.into_values().collect(),
    ];
    let has_literal_hint = |ids: &[u32]| {
        // A match after `>` is harmless: the header probe ignores
        // the body, and all IDs in the group share the same header.
        let bytes = tokenizer.token_bytes_slice(ids[0]).unwrap();
        bytes.windows(6).any(|w| w == b"string") && bytes.windows(4).any(|w| w == b"true")
    };
    let literal_ends = header_ends[0]
        .iter()
        .enumerate()
        .skip(n)
        .filter_map(|(i, ids)| has_literal_hint(ids).then_some(i))
        .collect();
    let literal_ends_quoted = [1usize, 2usize].map(|q| {
        header_ends[q]
            .iter()
            .enumerate()
            .filter_map(|(i, ids)| has_literal_hint(ids).then_some(i))
            .collect()
    });

    let main_groups = MainVocabGroups {
        by_key_end,
        empty_names,
        name_equals,
        split_name_ends,
        header_ends,
        literal_ends,
        literal_ends_quoted,
        invoke_gap_ends,
        ends_without_equals,
    };

    let empty_slash_ids = concat_chunks(&mut chunks, |c| std::mem::take(&mut c.empty_slash_ids));
    let empty_call_ends = std::array::from_fn(|i| {
        concat_chunks(&mut chunks, |c| std::mem::take(&mut c.empty_call_ends[i]))
    });
    let mut gap_by_first: [Vec<(&'a [u8], u32, bool)>; 256] = std::array::from_fn(|_| Vec::new());
    let mut space_by_second: [Vec<(&'a [u8], u32, bool)>; 256] =
        std::array::from_fn(|_| Vec::new());
    for c in &chunks {
        for &(b0, bytes, id, added) in &c.gap_first_entries {
            gap_by_first[usize::from(b0)].push((bytes, id, added));
        }
        for &(b1, bytes, id, added) in &c.space_second_entries {
            space_by_second[usize::from(b1)].push((bytes, id, added));
        }
    }
    let space_len1 = concat_chunks(&mut chunks, |c| std::mem::take(&mut c.space_len1));
    let cont_plain = concat_chunks(&mut chunks, |c| std::mem::take(&mut c.cont_plain));

    let gap_raw = GapRawParts {
        empty_any,
        empty_slash_ids,
        invoke_tails,
        empty_call_ends,
        by_first: gap_by_first,
        space_len1,
        space_by_second,
        cont_plain,
        mask: gap_mask,
    };

    (scanned_keys, gap_raw, main_groups, quote_term_ids)
}

impl NativeParser {
    /// Returns `true` when the parser is outside any open DSML frame and in a
    /// state where appending arbitrary plain (non-visible-added) draft tokens
    /// leaves every target mask row (`0..=drafts.len()`) provably unconstrained
    /// (`AllOnes`).
    #[must_use]
    pub fn plain_drafts_unconstrained(&self) -> bool {
        if self.dsml_frame_open() {
            return false;
        }
        match self.mode {
            Mode::Text if matches!(self.config.format, super::NativeToolFormat::Dsml { .. }) => {
                is_plain_dsml_tag_prefix(self)
            }
            // An auto outer opener is still text until the first real invoke.
            // Plain pieces alone cannot supply its added DSML marker. Once
            // that marker is held, ordinary bytes *can* finish the header.
            Mode::DsmlOuter if !self.config.starts_in_tool_calls && self.dsml_invokes == 0 => {
                is_plain_dsml_tag_prefix(self)
            }
            Mode::Reasoning => true,
            Mode::Text | Mode::Start | Mode::AfterReasoning => self.buf.is_empty(),
            _ => false,
        }
    }

    /// Returns `Some(max_extra_bytes)` when the parser is inside a DSML
    /// parameter value (`Mode::DsmlValue`) where any sequence of plain
    /// (non-stop, non-added, complete UTF-8) tokens whose cumulative byte
    /// length is `<= max_extra_bytes` keeps every target mask row
    /// (`0..=drafts.len()`) provably equal to `DraftMaskRows::StopsOnly`.
    ///
    /// Mirrors [`DsmlMaskVocabulary::value_stop_only_successors`] exactly
    /// (with `saw_marker = false`, because SA filtering forbids added tokens).
    #[must_use]
    pub fn dsml_value_sa_byte_headroom(&self, undecoded: &[u8]) -> Option<usize> {
        if self.mode != Mode::DsmlValue
            || !is_plain_dsml_tag_prefix(self)
            || !undecoded.is_empty()
            || self.error.is_some()
        {
            return None;
        }
        let value = self.value_output.as_ref()?;
        let base_raw = self.raw_len().checked_add(self.buf.len())?;
        if base_raw > self.config.max_arguments_bytes {
            return None;
        }
        let mut max_extra = self.config.max_arguments_bytes - base_raw;
        if let Some(limit) = self.config.max_call_bytes {
            let call = self.calls.last()?;
            let fixed = call.name.len().checked_add(call.streamed)?;
            if fixed > limit {
                return None;
            }
            let call_rem = limit - fixed;
            let call_extra = match value.kind {
                super::ValueOutputKind::Buffered => call_rem.checked_sub(base_raw)?,
                super::ValueOutputKind::String => {
                    let base_str = value
                        .buffered_body_len()
                        .checked_add(value.pending_len())?
                        .checked_add(self.buf.len())?;
                    (call_rem / 6).checked_sub(base_str)?
                }
                super::ValueOutputKind::Probe => return None,
            };
            max_extra = max_extra.min(call_extra);
        }
        Some(max_extra)
    }
}

/// Whether `parser.buf` is empty or holds only a plain `<` / `</` prefix that
/// cannot complete any DSML marker without a subsequent added `｜DSML｜` token.
#[inline]
fn is_plain_dsml_tag_prefix(parser: &NativeParser) -> bool {
    parser.buf.is_empty()
        || (matches!(&*parser.buf, "<" | "</")
            && parser.kinds.iter().all(|&k| k == super::Provenance::Plain))
}

#[inline]
fn clear(row: &mut [u32], id: u32) {
    // The signed package's sampled vocabulary may include padding or holes.
    if let Some(word) = row.get_mut((id / 32) as usize) {
        *word &= !(1 << (id % 32));
    }
}

#[cfg(test)]
mod fast_index_tests {
    use super::*;
    use serde_json::json;
    use std::path::Path;
    use std::sync::Arc;

    fn dsv41_tokenizer() -> Tokenizer {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let zst = std::fs::read(root.join("fixtures/deepseek-recipe/tokenizer.json.zst"))
            .expect("read frozen DSV41 tokenizer");
        let raw = zstd::stream::decode_all(zst.as_slice()).expect("decompress");
        Tokenizer::from_json(&raw).expect("parse tokenizer")
    }

    fn closed_schema_config() -> super::super::ParserConfig {
        let mut cfg = super::super::ParserConfig::new(super::super::NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        });
        cfg.starts_in_tool_calls = true;
        cfg.require_call = true;
        cfg.declared_tools = Some(vec!["run".into(), "edit_file".into(), "read_file".into()]);
        let mut schemas = serde_json::Map::new();
        schemas.insert(
            "edit_file".into(),
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["path", "target"],
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "dry_run": {"type": "boolean"}
                }
            }),
        );
        cfg.schemas = Some(Arc::new(schemas));
        cfg.reject_duplicate_parameters = true;
        cfg
    }

    fn feed_dsml_text(p: &mut NativeParser, s: &str) {
        for part in s.split_inclusive(super::super::DSML_TOKEN) {
            if let Some(plain) = part.strip_suffix(super::super::DSML_TOKEN) {
                p.feed_kind(plain, false).unwrap();
                p.feed_kind(super::super::DSML_TOKEN, true).unwrap();
            } else {
                p.feed_kind(part, false).unwrap();
            }
        }
    }

    #[test]
    fn parallel_and_serial_vocab_builds_are_bit_identical_on_dsv41() {
        let tok = dsv41_tokenizer();
        let serial = DsmlMaskVocabulary::new_with_workers(&tok, 1);
        for workers in [4usize, 8] {
            let parallel = DsmlMaskVocabulary::new_with_workers(&tok, workers);

            assert_eq!(
                serial.terminators, parallel.terminators,
                "workers={workers}"
            );
            assert_eq!(serial.by_key_end, parallel.by_key_end, "workers={workers}");
            assert_eq!(
                serial.empty_names, parallel.empty_names,
                "workers={workers}"
            );
            assert_eq!(
                serial.name_equals, parallel.name_equals,
                "workers={workers}"
            );
            assert_eq!(
                serial.split_name_ends, parallel.split_name_ends,
                "workers={workers}"
            );
            assert_eq!(
                serial.ends_without_equals, parallel.ends_without_equals,
                "workers={workers}"
            );
            assert_eq!(
                serial.common_ends_before_invoke, parallel.common_ends_before_invoke,
                "workers={workers}"
            );
            assert_eq!(
                serial.common_before_name_boundary, parallel.common_before_name_boundary,
                "workers={workers}"
            );
            assert_eq!(
                serial.whole_name_completers, parallel.whole_name_completers,
                "workers={workers}"
            );
            assert_eq!(
                serial.common_split_name_header, parallel.common_split_name_header,
                "workers={workers}"
            );
            assert_eq!(
                serial.split_name_completers, parallel.split_name_completers,
                "workers={workers}"
            );
            assert_eq!(
                serial.common_before_value_invoke, parallel.common_before_value_invoke,
                "workers={workers}"
            );
            assert_eq!(
                serial.common_before_value_param, parallel.common_before_value_param,
                "workers={workers}"
            );
            assert_eq!(
                serial.common_bare_name, parallel.common_bare_name,
                "workers={workers}"
            );

            let cfg = closed_schema_config();
            let stop = tok.encode("x").unwrap()[0];
            let words = tok.id_bound().div_ceil(32);
            let mut row_s = vec![u32::MAX; words];
            let mut row_p = vec![u32::MAX; words];
            let prefixes = [
                "",
                "<",
                "<｜DSML｜",
                "<｜DSML｜invoke",
                "<｜DSML｜invoke ",
                "<｜DSML｜invoke name=\"edit_",
                "<｜DSML｜invoke name=\"edit_file\">",
                "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter",
                "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter ",
                "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"p",
                "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path\" ",
                "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path\" string=\"true\">src/",
            ];
            for prefix in prefixes {
                let mut p = NativeParser::new_mask_only(cfg.clone());
                feed_dsml_text(&mut p, prefix);
                row_s.fill(u32::MAX);
                row_p.fill(u32::MAX);
                serial.write_mask(&p, &[], &[stop], &mut row_s);
                parallel.write_mask(&p, &[], &[stop], &mut row_p);
                assert_eq!(
                    row_s, row_p,
                    "mask mismatch at prefix {prefix:?} workers={workers}"
                );
            }
        }
    }

    #[test]
    fn closed_keys_header_attributes_filter_matches_bruteforce_on_synthetic_and_dsv41() {
        // Synthetic tokenizer packed with tricky name= splits, whitespace (incl. VT 0x0b & NBSP),
        // quotes, trailing incomplete UTF-8, invalid UTF-8, and added/special tokens.
        let syn_tok = Tokenizer::from_json(
            r#"{
                "model": {
                    "type": "BPE",
                    "vocab": {
                        "name='run'": 0,
                        "name='bad'": 1,
                        "x='1'Ġname='bad'": 2,
                        "='bad'": 3,
                        "Ġ='bad'": 4,
                        "e='bad'": 5,
                        "me='bad'": 6,
                        "ame='bad'": 7,
                        "='run'": 8,
                        "me='run'": 9,
                        "string='true'": 10,
                        "foo='bar'": 11,
                        "'>name='bad'": 12,
                        "\"Ġname='bad'": 13,
                        "Âł='bad'": 14,
                        "Ġname='path'": 15,
                        "Ġname='bogus'": 16,
                        "Ġname=\"bogus\"": 17,
                        "Ġname=bogusĠ": 18,
                        "Ġname=pathĠ": 19,
                        "Ġ": 20,
                        "x": 21
                    }
                },
                "added_tokens": [
                    {"id": 22, "content": "name='bad'", "special": false},
                    {"id": 23, "content": "\u000b='bad'", "special": false},
                    {"id": 24, "content": "<eos>", "special": true}
                ]
            }"#
            .as_bytes(),
        )
        .unwrap();

        let cfg = closed_schema_config();
        let header_tails = [
            "",
            " ",
            " n",
            " na",
            " nam",
            " name",
            " name ",
            " string='true' ",
            " string='true' n",
            " string='true' na",
            " string='true' nam",
            " string='true' name",
            " a=b'c ",
            " a=b'c name",
            " a=b'c na",
            " x=\"1\" ",
            " x=\"unclosed",
        ];

        for (label, tok) in [("synthetic", &syn_tok), ("dsv41", &dsv41_tokenizer())] {
            let vocab = DsmlMaskVocabulary::new(tok);
            let words = tok.id_bound().div_ceil(32);
            let mut actual = vec![u32::MAX; words];
            let mut expected = vec![u32::MAX; words];

            for base_prefix in [
                "<｜DSML｜invoke",
                "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter",
            ] {
                for tail in header_tails {
                    let full = format!("{base_prefix}{tail}");
                    let mut p = NativeParser::new_mask_only(cfg.clone());
                    feed_dsml_text(&mut p, &full);
                    let Some(keys) =
                        super::super::dsml_candidates::closed_keys::ClosedKeys::new(&p)
                    else {
                        continue;
                    };
                    actual.fill(u32::MAX);
                    expected.fill(u32::MAX);
                    let mut surviving = Vec::new();
                    vocab.closed_keys.intersect(
                        &keys,
                        &vocab.name_equals,
                        tok,
                        &[],
                        false,
                        &mut actual,
                        &mut surviving,
                    );
                    for id in 0..tok.id_space() {
                        if tok.is_special(id) {
                            continue;
                        }
                        let Some(bytes) = tok.token_bytes_slice(id) else {
                            continue;
                        };
                        if bytes.is_empty() {
                            continue;
                        }
                        if !keys.allows(bytes, tok.is_added(id)) {
                            expected[id as usize / 32] &= !(1 << (id % 32));
                        }
                    }
                    assert_eq!(
                        actual, expected,
                        "{label}: closed_keys.intersect diverged from brute-force at {full:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn write_mask_fresh_and_header_fast_paths_match_bruteforce_on_synthetic_and_dsv41() {
        // Synthetic vocab packed with boundary tokens for every fast path:
        // empty/incomplete/complete assignments, recovery suffixes `<`/`</`,
        // closing quote + string=true vetoes, mismatched stray quotes (`note=a'b`),
        // duplicate `name=`, mid-key and quoted post-name headers, NUL bytes,
        // and added/special tokens.
        let syn_tok = Tokenizer::from_json(
            r#"{
                "model": {
                    "type": "BPE",
                    "vocab": {
                        "=": 0,
                        "=Ġ": 1,
                        "=\"": 2,
                        "='": 3,
                        "=>": 4,
                        "=\"\"": 5,
                        "=''": 6,
                        "=path": 7,
                        "=pathĠ": 8,
                        "=path>": 9,
                        "=path<": 10,
                        "=path</": 11,
                        "=path<x": 12,
                        "=pa": 13,
                        "=bogus": 14,
                        "=\"path\"": 15,
                        "=\"path": 16,
                        "=\"pa": 17,
                        "='path'": 18,
                        "='bogus'": 19,
                        "=\"path\"Ġstring=\"true\">": 20,
                        "\">": 21,
                        "'>": 22,
                        "\"Ġ'>": 23,
                        "\"ĠxĠ'>": 24,
                        "\"Ġstring=\"true\">": 25,
                        "\"Ġstring=\"false\">": 26,
                        "\"Ġname=\"target\"": 27,
                        "\"Ġstring": 28,
                        "\"": 29,
                        "'": 30,
                        "Ġstring=\"true\">": 31,
                        "Ġstring=\"false\">": 32,
                        "=\"true\">": 33,
                        "=\"false\">": 34,
                        "=\"true\"Ġname=\"x\"": 35,
                        "=\"true\">body": 36,
                        "\"Ġname=\"x\"": 37,
                        "x='1'Ġname='bad'": 38,
                        "=\"path\"Ġname=\"target\"": 39,
                        "th\"": 40,
                        "th\">": 41,
                        "th_extra\"": 42,
                        "thĠ": 43,
                        "th>": 44,
                        "th<": 45,
                        "th</": 46,
                        "Ġname=\"target\">": 47,
                        "Ġname=\"dry_run\"Ġstring=\"true\">": 48,
                        "Ġname=\"dry_run\"Ġstring=\"false\">": 49,
                        "Ġname='bad'>": 50,
                        "file\">": 51,
                        "file\">bad": 52,
                        "file\"Ġname=\"run\">": 53,
                        "me=\"path\">": 54,
                        "me=\"\">": 55,
                        "Ġ": 56,
                        ">": 57,
                        "x": 58
                    }
                },
                "added_tokens": [
                    {"id": 59, "content": "=path<", "special": false},
                    {"id": 60, "content": "\"Ġstring=\"true\">", "special": false},
                    {"id": 61, "content": "<eos>", "special": true}
                ]
            }"#
            .as_bytes(),
        )
        .unwrap();

        let mut cfg = closed_schema_config();
        let mut schemas = serde_json::Map::new();
        schemas.insert(
            "edit_file".into(),
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["path", "target"],
                "properties": {
                    "path": {"type": "string"},
                    "path_extra": {"type": "string"},
                    "target": {"type": "string"},
                    "dry_run": {"type": "boolean"}
                }
            }),
        );
        cfg.schemas = Some(Arc::new(schemas));

        let open = "<｜DSML｜invoke name=\"edit_file\">";
        let first_param = "<｜DSML｜parameter name=\"path\">a</｜DSML｜parameter>";
        let sibling_val = "<｜DSML｜parameter name=\"path\">a</｜DSML｜parameter>";

        let param_tails = [
            "<｜DSML｜",
            "<｜DSML｜ par",
            "<｜DSML｜parameter",
            "<｜DSML｜parameter ",
            "<｜DSML｜parameter n",
            "<｜DSML｜parameter na",
            "<｜DSML｜parameter nam",
            "<｜DSML｜parameter name",
            "<｜DSML｜parameter name ",
            "<｜DSML｜parameter name=",
            "<｜DSML｜parameter name= ",
            "<｜DSML｜parameter name=pa",
            "<｜DSML｜parameter name=path",
            "<｜DSML｜parameter name=dry_run",
            "<｜DSML｜parameter name=\"",
            "<｜DSML｜parameter name=\"p",
            "<｜DSML｜parameter name=\"pa",
            "<｜DSML｜parameter name=\"path",
            "<｜DSML｜parameter name=\"path_extra",
            "<｜DSML｜parameter name=\"target",
            "<｜DSML｜parameter name=\"dry_run",
            "<｜DSML｜parameter name='dry_run",
            "<｜DSML｜parameter string=\"true\" name=\"dry_run",
            "<｜DSML｜parameter string=\"true\" string=\"false\" name=\"dry_run",
            "<｜DSML｜parameter note=a'b name=\"target",
            "<｜DSML｜parameter note=a'b name=\"dry_run",
            "<｜DSML｜parameter name=\"target\" ",
            "<｜DSML｜parameter name=\"target\" string",
            "<｜DSML｜parameter name=\"target\" string=\"",
            "<｜DSML｜parameter name=\"target\" string=\"true",
            "<｜DSML｜parameter name=\"target\" string='",
            "<｜DSML｜parameter name=\"target\" x=\"1",
            "<｜DSML｜parameter name=\"target\" na",
            "<｜DSML｜parameter name=\"target\" name",
            "<｜DSML｜parameter name=\"dry_run\" ",
            "<｜DSML｜parameter name=\"dry_run\" string",
            "<｜DSML｜parameter name=\"dry_run\" string=\"",
            "<｜DSML｜parameter name=\"dry_run\" string=\"true",
            "<｜DSML｜parameter name=\"dry_run\" string=\"true\" ",
            "<｜DSML｜parameter name=\"dry_run\" na",
        ];
        let invoke_prefixes = [
            "<｜DSML｜invoke ",
            "<｜DSML｜invoke name=\"",
            "<｜DSML｜invoke name=\"edit_",
            "<｜DSML｜invoke name=\"edit_file",
            "<｜DSML｜invoke name=\"edit_file\" ",
        ];

        for (label, tok) in [("synthetic", &syn_tok), ("dsv41", &dsv41_tokenizer())] {
            let vocab = DsmlMaskVocabulary::new(tok);
            let words = tok.id_bound().div_ceil(32);
            let stop = if label == "synthetic" {
                61
            } else {
                tok.encode("x").unwrap()[0]
            };
            let mut row_fresh = vec![0u32; words];
            let mut row_std = vec![0u32; words];
            let mut row_pre = vec![0u32; words];
            let pre_mask: Vec<u32> = (0..words)
                .map(|i| if i % 2 == 0 { 0xAAAA_AAAA } else { 0x5555_5555 })
                .collect();

            let mut check_parser = |p: &NativeParser, ctx: &str, check_bruteforce: bool| {
                row_fresh.fill(0xDEAD_BEEF);
                vocab.write_mask_fresh(p, &[], &[stop], &mut row_fresh);

                row_std.fill(u32::MAX);
                vocab.write_mask(p, &[], &[stop], &mut row_std);
                assert_eq!(row_fresh, row_std, "{label}: fresh vs write_mask at {ctx}");

                row_pre.copy_from_slice(&pre_mask);
                vocab.write_mask(p, &[], &[stop], &mut row_pre);
                let expected_pre: Vec<u32> = row_fresh
                    .iter()
                    .zip(&pre_mask)
                    .map(|(&a, &m)| a & m)
                    .collect();
                assert_eq!(
                    row_pre, expected_pre,
                    "{label}: pre-cleared write_mask mismatch at {ctx}"
                );

                if check_bruteforce && vocab.gaps.row(p, &[]).is_none() {
                    for id in 0..tok.id_space() {
                        if tok.token(id).is_none() {
                            continue;
                        }
                        let actual_bit = (row_fresh[id as usize / 32] & (1u32 << (id % 32))) != 0;
                        let expected_bit = if id == stop {
                            false
                        } else if tok.is_special(id) {
                            true
                        } else {
                            let bytes = tok.token_bytes_slice(id).unwrap();
                            p.dsml_allows_piece(bytes, tok.is_added(id))
                        };
                        assert_eq!(
                            actual_bit,
                            expected_bit,
                            "{label}: brute-force mismatch at {ctx} for id={id} ({:?}, added={})",
                            tok.token_bytes_slice(id).map(String::from_utf8_lossy),
                            tok.is_added(id),
                        );
                    }
                }
            };

            // Parameter headers (0 prior args, and 1 prior arg `path`).
            let dsv41_bf_tails = [
                "<｜DSML｜parameter ",
                "<｜DSML｜parameter name",
                "<｜DSML｜parameter name=",
                "<｜DSML｜parameter name=pa",
                "<｜DSML｜parameter name=\"p",
                "<｜DSML｜parameter name=\"path",
                "<｜DSML｜parameter name=\"target",
                "<｜DSML｜parameter name=\"dry_run",
                "<｜DSML｜parameter string=\"true\" name=\"dry_run",
                "<｜DSML｜parameter note=a'b name=\"dry_run",
                "<｜DSML｜parameter name=\"target\" ",
                "<｜DSML｜parameter name=\"target\" string",
                "<｜DSML｜parameter name=\"target\" string=\"true",
                "<｜DSML｜parameter name=\"dry_run\" string=\"true",
            ];
            for with_first in [false, true] {
                for tail in param_tails {
                    let full = if with_first {
                        format!("{open}{first_param}{tail}")
                    } else {
                        format!("{open}{tail}")
                    };
                    let mut p = NativeParser::new_mask_only(cfg.clone());
                    feed_dsml_text(&mut p, &full);
                    let do_bf = label == "synthetic"
                        || (!with_first
                            && (!cfg!(debug_assertions) || dsv41_bf_tails.contains(&tail)));
                    check_parser(&p, &full, do_bf);
                }
            }

            // Sibling header inside Mode::DsmlValue (pending = Some("path")).
            for tail in [
                "<｜DSML｜parameter name=\"target",
                "<｜DSML｜parameter name=\"dry_run",
                "<｜DSML｜parameter name",
                "<｜DSML｜parameter name=\"target\" string=\"true",
            ] {
                let full = format!("{open}{sibling_val}{tail}");
                let mut p = NativeParser::new_mask_only(cfg.clone());
                feed_dsml_text(&mut p, &full);
                check_parser(&p, &full, true);
            }

            // Invoke headers (`KeyIntersect::Sparse` with `invoke_attrs`).
            for full in invoke_prefixes {
                let mut p = NativeParser::new_mask_only(cfg.clone());
                feed_dsml_text(&mut p, full);
                check_parser(&p, full, false);
            }

            // Open-schema parameter headers (exercising deferred `write_mask_fresh`
            // init, `common_before_name_boundary`, `common_split_name_header`,
            // `exact_quoted_name_common`, `common_quoted_empty_name`, and
            // `Mode::DsmlValue` plain-prefix fast return) against full brute force.
            let mut open_cfg = cfg.clone();
            open_cfg.schemas = None;
            open_cfg.declared_tools = None;
            for with_first in [false, true] {
                for tail in [
                    "<｜DSML｜parameter",
                    "<｜DSML｜parameter ",
                    "<｜DSML｜parameter n",
                    "<｜DSML｜parameter na",
                    "<｜DSML｜parameter nam",
                    "<｜DSML｜parameter name",
                    "<｜DSML｜parameter name ",
                    "<｜DSML｜parameter name=\"",
                    "<｜DSML｜parameter name='",
                    "<｜DSML｜parameter name=\"p",
                    "<｜DSML｜parameter name=\"path",
                    "<｜DSML｜parameter name=\"target\" ",
                    "<｜DSML｜parameter name=\"target\" string",
                    "<｜DSML｜parameter name=\"target\" string=\"",
                    "<｜DSML｜parameter name=\"target\" string=\"true",
                    "<｜DSML｜parameter name=\"target\" string=\"true\">val",
                    "<｜DSML｜parameter name=\"target\" string=\"true\">val<",
                    "<｜DSML｜parameter name=\"target\" string=\"true\">val</",
                ] {
                    let full = if with_first {
                        format!("{open}{first_param}{tail}")
                    } else {
                        format!("{open}{tail}")
                    };
                    let mut p = NativeParser::new_mask_only(open_cfg.clone());
                    feed_dsml_text(&mut p, &full);
                    check_parser(&p, &full, true);
                }
            }

            // Second-invoke headers (exercising `invoke_gap_ends.all` and
            // `invoke_attrs` reuse of `common_after_name_*`).
            let second_invoke = "<｜DSML｜invoke name=\"edit_file\"></｜DSML｜invoke>";
            for tail in [
                "<｜DSML｜invoke ",
                "<｜DSML｜invoke name=\"edit_file\"",
                "<｜DSML｜invoke name=\"edit_file\" ",
                "<｜DSML｜invoke name=\"edit_file\" note",
                "<｜DSML｜invoke name=\"edit_file\" note=\"x",
                "<｜DSML｜invoke name=\"edit_file\" note='x",
            ] {
                let full = format!("{second_invoke}{tail}");
                let mut p = NativeParser::new_mask_only(open_cfg.clone());
                feed_dsml_text(&mut p, &full);
                check_parser(&p, &full, false);
            }
        }
    }

    #[test]
    fn prepare_draft_masks_mid_window_fast_exit_matches_serial_write_mask() {
        let tok = dsv41_tokenizer();
        let vocab = DsmlMaskVocabulary::new(&tok);
        let cfg = closed_schema_config();
        let stop = tok.encode("x").unwrap()[0];
        let words = tok.id_bound().div_ceil(32);

        let verify_window = |prefix: &str, drafts: &[u32], label: &str| {
            let mut p = NativeParser::new_mask_only(cfg.clone());
            feed_dsml_text(&mut p, prefix);

            let total = (drafts.len() + 1) * words;
            let mut actual = vec![0xDEAD_BEEF; total];
            vocab
                .write_draft_masks(&p, &[], &[stop], drafts, &mut actual, words)
                .unwrap();

            // Serial reference: always initialize all ones, advance one token at a time,
            // call write_mask, stop on veto or advance error.
            let mut expected = vec![u32::MAX; total];
            let mut serial_p = p.clone();
            let mut serial_tail = Vec::new();
            vocab.write_mask(&serial_p, &serial_tail, &[stop], &mut expected[..words]);
            for (idx, &id) in drafts.iter().enumerate() {
                let prev = &expected[idx * words..(idx + 1) * words];
                if prev
                    .get(id as usize / 32)
                    .is_none_or(|w| (w & (1 << (id % 32))) == 0)
                {
                    break;
                }
                if vocab
                    .advance_token(&mut serial_p, &mut serial_tail, id)
                    .is_err()
                {
                    break;
                }
                let next = &mut expected[(idx + 1) * words..(idx + 2) * words];
                vocab.write_mask(&serial_p, &serial_tail, &[stop], next);
            }
            assert_eq!(actual, expected, "write_draft_masks mismatch for {label}");
        };

        let tok_id = |s: &str| -> u32 {
            let ids = tok.encode(s).unwrap();
            assert_eq!(ids.len(), 1, "expected single token for {s:?}, got {ids:?}");
            ids[0]
        };

        // 1. Header -> `>` -> Mode::DsmlValue (mid-window StopsOnly)
        let prefix1 = "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path";
        let d_val = tok
            .encode("\" string=\"true\">hello world foo bar")
            .unwrap();
        verify_window(prefix1, &d_val[..d_val.len().min(7)], "header_into_value");

        // 2. Header -> `>` -> value -> stop_id -> trailing tokens (partial StopsOnly)
        let mut d_stop = tok.encode("\">hello").unwrap();
        d_stop.push(stop);
        d_stop.extend(tok.encode(" world").unwrap());
        verify_window(prefix1, &d_stop, "header_into_value_with_stop");

        // 3. Vetoed draft 0 (early exit before clone_for_mask_trial)
        let d_veto0 = vec![tok_id("hello"), tok_id(" world"), tok_id(" foo")];
        verify_window(prefix1, &d_veto0, "vetoed_draft_0");

        // 4. Allowed draft 0 (`"`), vetoed draft 1 (`name="target"` invalid duplicate)
        let mut d_veto1 = vec![tok_id("\"")];
        d_veto1.extend(tok.encode(" bogus>").unwrap());
        verify_window(prefix1, &d_veto1, "vetoed_mid_window");

        // 5. Invoke close into Mode::Text (mid-window AllOnes)
        let mut auto_cfg = closed_schema_config();
        auto_cfg.starts_in_tool_calls = false;
        auto_cfg.require_call = false;
        let mut p_close = NativeParser::new_mask_only(auto_cfg);
        feed_dsml_text(
            &mut p_close,
            "<｜DSML｜function_calls><｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path\">a</｜DSML｜parameter><｜DSML｜parameter name=\"target\">b</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜",
        );
        let d_close = tok.encode("function_calls>Done editing.").unwrap();
        let total = (d_close.len() + 1) * words;
        let mut actual = vec![0xDEAD_BEEF; total];
        vocab
            .write_draft_masks(&p_close, &[], &[stop], &d_close, &mut actual, words)
            .unwrap();
        let mut expected = vec![u32::MAX; total];
        let mut sp = p_close.clone();
        let mut st = Vec::new();
        vocab.write_mask(&sp, &st, &[stop], &mut expected[..words]);
        for (idx, &id) in d_close.iter().enumerate() {
            let prev = &expected[idx * words..(idx + 1) * words];
            if prev
                .get(id as usize / 32)
                .is_none_or(|w| (w & (1 << (id % 32))) == 0)
            {
                break;
            }
            if vocab.advance_token(&mut sp, &mut st, id).is_err() {
                break;
            }
            vocab.write_mask(
                &sp,
                &st,
                &[stop],
                &mut expected[(idx + 1) * words..(idx + 2) * words],
            );
        }
        assert_eq!(
            actual, expected,
            "write_draft_masks mismatch for close_to_text"
        );
    }

    #[test]
    fn before_value_bare_name_and_invoke_exact_quote_match_bruteforce_synthetic_and_dsv41() {
        // Synthetic tokenizer exercising bare/spaced/opening/quote/recovery/non-ASCII/>9B keys.
        let syn_tok = Tokenizer::from_json(
            r#"{
                "model": {
                    "type": "BPE",
                    "vocab": {
                        "path": 0,
                        "path>": 1,
                        "pathĠ": 2,
                        "path<": 3,
                        "path</": 4,
                        "pathname": 5,
                        "pathname>": 6,
                        "paths": 7,
                        "Ġpath": 8,
                        "Ġpath>": 9,
                        "ĠpathĠ": 10,
                        "Ġpathname": 11,
                        "'path": 12,
                        "'path'": 13,
                        "'path'>": 14,
                        "\"path": 15,
                        "\"path\"": 16,
                        "\"path\">": 17,
                        "Ġ\"path\"": 18,
                        "Ġ'path": 19,
                        "\"\"": 20,
                        "''": 21,
                        "\"": 22,
                        "'": 23,
                        "\">": 24,
                        "\">bad": 25,
                        "\"Ġstring=\"true\">": 26,
                        "Ġstring=\"true\">": 27,
                        "pathĠstring=\"true\">": 28,
                        "pathĠname='x'": 29,
                        "''Ġfoo=name=": 30,
                        ">bad": 31,
                        "path>bad": 32,
                        "long_key_name_123": 33,
                        "long_key_name_123>": 34,
                        "long_key_name_123Ġ": 35,
                        "\"long_key_name_123\"": 36,
                        "Ġlong_key_name_123": 37,
                        "dry_run": 38,
                        "dry_run>": 39,
                        "\"dry_run\"": 40,
                        "pathÂł": 41,
                        "p": 42,
                        "pa": 43,
                        "pat": 44,
                        "Ġp": 45,
                        "Ġpa": 46,
                        "<": 47,
                        "</": 48,
                        "Ġ": 49,
                        ">": 50,
                        "x": 51,
                        "edit_file": 52,
                        "\"edit_file\">bad": 53,
                        "edit_file>bad": 54
                    }
                },
                "added_tokens": [
                    {"id": 55, "content": "<|eos|>", "special": true},
                    {"id": 56, "content": "path<", "special": false}
                ]
            }"#
            .as_bytes(),
        )
        .unwrap();
        let syn_vocab = DsmlMaskVocabulary::new(&syn_tok);
        let syn_words = syn_tok.id_bound().div_ceil(32);

        let verify_against_bruteforce =
            |vocab: &DsmlMaskVocabulary<&Tokenizer>,
             tok: &Tokenizer,
             p: &NativeParser,
             stop: u32,
             label: &str,
             check_allows: bool| {
                let words = tok.id_bound().div_ceil(32);
                // Verify both exact row length and padded row length (`words + 4`)
                // so `GapRow::VetoSparse` trailing-zero behavior is exercised.
                for extra in [0usize, 4usize] {
                    let row_len = words + extra;
                    let mut fresh = vec![0xDEAD_BEEFu32; row_len];
                    vocab.write_mask_fresh(p, &[], &[stop], &mut fresh);

                    let mut from_ones = vec![u32::MAX; row_len];
                    vocab.write_mask(p, &[], &[stop], &mut from_ones);
                    assert_eq!(
                        fresh, from_ones,
                        "write_mask_fresh != fill+write_mask (extra={extra}) at {label:?}"
                    );

                    // Non-trivial seed row for `!fresh` intersection parity.
                    let seed_val = 0xA55A_5AA5u32;
                    let mut seeded = vec![seed_val; row_len];
                    vocab.write_mask(p, &[], &[stop], &mut seeded);
                    let expected_seeded: Vec<u32> =
                        from_ones.iter().map(|&w| w & seed_val).collect();
                    assert_eq!(
                        seeded, expected_seeded,
                        "seeded write_mask != (ones & seed) (extra={extra}) at {label:?}"
                    );
                }
                if check_allows {
                    let mut row = vec![u32::MAX; words];
                    vocab.write_mask(p, &[], &[stop], &mut row);
                    for id in 0..tok.id_space() {
                        let Some(bytes) = tok.token_bytes_slice(id) else {
                            continue;
                        };
                        let expected = if id == stop {
                            false
                        } else if tok.is_special(id) || bytes.is_empty() {
                            true
                        } else {
                            p.dsml_allows_piece(bytes, tok.is_added(id))
                        };
                        let actual = (row[id as usize / 32] & (1u32 << (id % 32))) != 0;
                        assert_eq!(
                            actual, expected,
                            "bruteforce mismatch at {label:?} token id={id} bytes={bytes:?}"
                        );
                    }
                }
            };

        // 1. Synthetic closed-schema configs including overlapping keys (`path`/`pathname`),
        // >9-byte key (`long_key_name_123`), non-string property (`dry_run`), quote-restricted
        // keys (`"has space"`, `"has'sq"`, `"has\"dq"`), and U+FFFD fallback.
        let mut syn_cfg = closed_schema_config();
        syn_cfg.declared_tools = Some(vec!["edit_file".into(), "long_key_name_123".into()]);
        let mut schemas = serde_json::Map::new();
        schemas.insert(
            "edit_file".into(),
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["path"],
                "properties": {
                    "path": {"type": "string"},
                    "pathname": {"type": "string"},
                    "dry_run": {"type": "boolean"},
                    "long_key_name_123": {"type": "string"}
                }
            }),
        );
        schemas.insert(
            "long_key_name_123".into(),
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "has space": {"type": "string"},
                    "a'b": {"type": "string"}
                }
            }),
        );
        syn_cfg.schemas = Some(Arc::new(schemas));
        let syn_stop = 51u32;
        assert!(syn_words >= 2);
        for prefix in [
            "<｜DSML｜invoke name=",
            "<｜DSML｜invoke name = ",
            "<｜DSML｜invoke name=edit_file",
            "<｜DSML｜invoke name=long_key_name_123",
            "<｜DSML｜invoke name=\"edit_file",
            "<｜DSML｜invoke name='edit_file",
            "<｜DSML｜invoke name=\"long_key_name_123",
            "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=",
            "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name = ",
            "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter string=\"true\" name=",
            "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=pa",
            "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=path",
            "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=dry_run",
            "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=long_key_name_123",
            "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter string=\"true\" name=dry_run",
            "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path\">v</｜DSML｜parameter><｜DSML｜parameter name=",
            "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path\">v</｜DSML｜parameter><｜DSML｜parameter name=path",
            "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path\">v</｜DSML｜parameter><｜DSML｜parameter name=pa",
            // Sibling inside Mode::DsmlValue (pending = "path")
            "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path\">v</｜DSML｜parameter><｜DSML｜parameter name=",
            // Bare-unreachable (`has space` only, `a'b` bare-allowed): tests quote-restricted buckets
            "<｜DSML｜invoke name=\"long_key_name_123\"><｜DSML｜parameter name=",
            "<｜DSML｜invoke name=\"long_key_name_123\"><｜DSML｜parameter name=\"a'b\">x</｜DSML｜parameter><｜DSML｜parameter name=",
        ] {
            let mut p = NativeParser::new_mask_only(syn_cfg.clone());
            feed_dsml_text(&mut p, prefix);
            let check_allows = !prefix.ends_with("edit_file")
                && !prefix.ends_with("long_key_name_123")
                && p.mode != Mode::DsmlOuter;
            verify_against_bruteforce(&syn_vocab, &syn_tok, &p, syn_stop, prefix, check_allows);
        }

        // Open-schema synthetic check (exercises `common_before_value_param` / `common_bare_name`
        // without `ClosedKeys`).
        let mut open_syn_cfg = syn_cfg.clone();
        open_syn_cfg.schemas = None;
        open_syn_cfg.declared_tools = None;
        for prefix in [
            "<｜DSML｜invoke name=",
            "<｜DSML｜invoke name=edit_file",
            "<｜DSML｜invoke name=\"edit_file",
            "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=",
            "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=path",
            "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path\">v</｜DSML｜parameter><｜DSML｜parameter name=",
            "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path\">v</｜DSML｜parameter><｜DSML｜parameter name=path",
        ] {
            let mut p = NativeParser::new_mask_only(open_syn_cfg.clone());
            feed_dsml_text(&mut p, prefix);
            let check_allows = p.mode != Mode::DsmlOuter;
            verify_against_bruteforce(&syn_vocab, &syn_tok, &p, syn_stop, prefix, check_allows);
        }

        // 2. Frozen DSV4.1 129,280-token vocabulary brute-force parity across all new hot paths.
        let tok = dsv41_tokenizer();
        let vocab = DsmlMaskVocabulary::new(&tok);
        let cfg = closed_schema_config();
        let stop = tok.encode("x").unwrap()[0];
        let mut open_cfg = cfg.clone();
        open_cfg.schemas = None;
        open_cfg.declared_tools = None;

        for (use_open, prefix) in [
            (false, "<｜DSML｜invoke name="),
            (false, "<｜DSML｜invoke name = "),
            (false, "<｜DSML｜invoke name=\"ed"),
            (false, "<｜DSML｜invoke name=\"edit_file"),
            (false, "<｜DSML｜invoke name='edit_file"),
            (false, "<｜DSML｜invoke name=edit_file"),
            (false, "<｜DSML｜invoke name=run"),
            (false, "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name="),
            (false, "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=pa"),
            (false, "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=path"),
            (false, "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=dry_run"),
            (false, "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter string=\"true\" name=dry_run"),
            (false, "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path\">v</｜DSML｜parameter><｜DSML｜parameter name="),
            (false, "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path\">v</｜DSML｜parameter><｜DSML｜parameter name=target"),
            (false, "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path\">v</｜DSML｜parameter><｜DSML｜parameter name=pa"),
            (true, "<｜DSML｜invoke name="),
            (true, "<｜DSML｜invoke name=\"edit_file"),
            (true, "<｜DSML｜invoke name=edit_file"),
            (true, "<｜DSML｜invoke name=\"run\"><｜DSML｜parameter name="),
            (true, "<｜DSML｜invoke name=\"run\"><｜DSML｜parameter name=cmd"),
            (true, "<｜DSML｜invoke name=\"run\"><｜DSML｜parameter name=\"cmd\">x</｜DSML｜parameter><｜DSML｜parameter name="),
            (true, "<｜DSML｜invoke name=\"run\"><｜DSML｜parameter name=\"cmd\">x</｜DSML｜parameter><｜DSML｜parameter name=cmd"),
        ] {
            let mut p = NativeParser::new_mask_only(if use_open {
                open_cfg.clone()
            } else {
                cfg.clone()
            });
            feed_dsml_text(&mut p, prefix);
            let check_allows = p.mode != Mode::DsmlOuter;
            verify_against_bruteforce(&vocab, &tok, &p, stop, prefix, check_allows);
        }
    }

    #[test]
    fn trial_scratch_reuse_matches_fresh_clone_and_releases_config() {
        let tok = dsv41_tokenizer();
        let vocab = DsmlMaskVocabulary::new(&tok);
        let words = tok.id_bound().div_ceil(32);
        let stop = tok.encode("x").unwrap()[0];

        let cfg1 = Arc::new(closed_schema_config());
        let mut cfg2_raw = closed_schema_config();
        cfg2_raw.reject_duplicate_parameters = false;
        let cfg2 = Arc::new(cfg2_raw);

        let verify = |p: &NativeParser, undecoded: &[u8], drafts: &[u32], label: &str| {
            let total = (drafts.len() + 1) * words;
            let mut actual = vec![0xDEAD_BEEF; total];
            let res = vocab
                .prepare_draft_masks(p, undecoded, &[stop], drafts, &mut actual, words)
                .unwrap();
            res.materialize(&mut actual, words, &[stop]);

            let mut expected = vec![u32::MAX; total];
            let mut serial = p.clone_for_mask_trial();
            let mut tail = undecoded.to_vec();
            for pos in 0..=drafts.len() {
                let row = &mut expected[pos * words..(pos + 1) * words];
                vocab.write_mask(&serial, &tail, &[stop], row);
                if pos == drafts.len() {
                    break;
                }
                let id = drafts[pos];
                if (row[id as usize / 32] & (1u32 << (id % 32))) == 0 {
                    break;
                }
                if vocab.advance_token(&mut serial, &mut tail, id).is_err() {
                    break;
                }
            }
            assert_eq!(actual, expected, "trial scratch reuse mismatch: {label}");
        };

        let drafts_hdr: Vec<u32> = tok
            .encode("get\" string=\"true\">")
            .unwrap()
            .into_iter()
            .take(4)
            .collect();
        let drafts_inv: Vec<u32> = tok
            .encode("_file\"><｜DSML｜")
            .unwrap()
            .into_iter()
            .take(4)
            .collect();
        let drafts_val: Vec<u32> = tok
            .encode("hello world")
            .unwrap()
            .into_iter()
            .take(3)
            .collect();

        // Sequence of diverse parser states sharing the same thread-local `TRIAL_SCRATCH`:
        // 1) 0 committed args, invoke header
        let mut p1 = NativeParser::new_mask_only(Arc::clone(&cfg1));
        feed_dsml_text(&mut p1, "<｜DSML｜invoke name=\"edit");
        verify(&p1, &[], &drafts_inv, "mask_only_0args");

        // 2) Full parser with 2 committed args (string + boolean)
        let mut p2 = NativeParser::new(Arc::clone(&cfg1));
        feed_dsml_text(
            &mut p2,
            "<｜DSML｜invoke name=\"edit_file\">\
             <｜DSML｜parameter name=\"path\" string=\"true\">src/lib.rs</｜DSML｜parameter>\
             <｜DSML｜parameter name=\"dry_run\" string=\"false\">true</｜DSML｜parameter>\
             <｜DSML｜parameter name=\"tar",
        );
        verify(&p2, &[], &drafts_hdr, "full_2args_first");
        // Repeat immediately with same call & args (exercises zero-rebuild `same == true` path)
        verify(&p2, &[], &drafts_hdr, "full_2args_repeat");

        // 3) Different config (`cfg2`) with overwritten duplicate parameter (updates `arg_json_lens` in-place)
        let mut p3 = NativeParser::new(Arc::clone(&cfg2));
        feed_dsml_text(
            &mut p3,
            "<｜DSML｜invoke name=\"edit_file\">\
             <｜DSML｜parameter name=\"path\" string=\"true\">a</｜DSML｜parameter>\
             <｜DSML｜parameter name=\"path\" string=\"true\">a_much_longer_path_with_\"quotes\"</｜DSML｜parameter>\
             <｜DSML｜parameter name=\"tar",
        );
        verify(&p3, &[], &drafts_hdr, "full_overwritten_dup_key");

        // 4) Non-empty undecoded UTF-8 tail
        verify(&p3, &[0xC3], &drafts_val, "full_nonempty_utf8_tail");

        // 5) Ended call tombstone followed by second invoke
        let mut p4 = NativeParser::new_mask_only(Arc::clone(&cfg1));
        feed_dsml_text(
            &mut p4,
            "<｜DSML｜invoke name=\"edit_file\">\
             <｜DSML｜parameter name=\"path\" string=\"true\">x</｜DSML｜parameter>\
             <｜DSML｜parameter name=\"target\" string=\"true\">y</｜DSML｜parameter>\
             </｜DSML｜invoke><｜DSML｜invoke name=\"edit",
        );
        verify(&p4, &[], &drafts_inv, "second_invoke_after_ended");

        // 6) Verify TLS `TRIAL_SCRATCH` released caller `Arc<ParserConfig>` references!
        drop(p1);
        drop(p2);
        drop(p3);
        drop(p4);
        assert_eq!(
            Arc::strong_count(&cfg1),
            1,
            "TRIAL_SCRATCH leaked cfg1 Arc reference"
        );
        assert_eq!(
            Arc::strong_count(&cfg2),
            1,
            "TRIAL_SCRATCH leaked cfg2 Arc reference"
        );
    }

    #[test]
    fn dsml_value_sa_byte_headroom_matches_value_stop_only_and_full_mask_oracle() {
        let tokenizer = Arc::new(dsv41_tokenizer());
        let vocab = DsmlMaskVocabulary::new(Arc::clone(&tokenizer));
        let eos = tokenizer
            .special_id("<｜end▁of▁sentence｜>")
            .expect("EOS token");
        let words = tokenizer.id_bound().div_ceil(32);
        let stops = [eos];

        let mut cfg = ParserConfig::new(super::super::NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        });
        cfg.declared_tools = Some(vec!["edit_file".to_string()]);
        cfg.max_arguments_bytes = 512;
        cfg.max_call_bytes = Some(400);
        let cfg = Arc::new(cfg);

        // Build 15 plain UTF-8 non-stop non-added draft tokens (`width = 16`).
        let plain_drafts: Vec<u32> = tokenizer
            .encode("fn compute_sum(xs: &[u64]) -> u64 { xs.iter().copied().sum() }\n")
            .unwrap()
            .into_iter()
            .filter(|&id| {
                !stops.contains(&id)
                    && !tokenizer.is_added(id)
                    && tokenizer.visible_plain_utf8(id).is_some()
            })
            .take(15)
            .collect();
        assert_eq!(plain_drafts.len(), 15);
        let plain_bytes: usize = plain_drafts
            .iter()
            .map(|&id| tokenizer.visible_plain_utf8(id).unwrap().len())
            .sum();

        let assert_stops_only_oracle = |parser: &NativeParser, drafts: &[u32], label: &str| {
            assert_eq!(
                vocab.classify_draft_masks(parser, &[], &stops, drafts),
                Some(DraftMaskRows::StopsOnly(1 + drafts.len())),
                "{label}: classify_draft_masks must return StopsOnly({})",
                1 + drafts.len()
            );
            let mut expected = vec![0u32; (1 + drafts.len()) * words];
            DraftMaskRows::StopsOnly(1 + drafts.len()).materialize(&mut expected, words, &stops);
            // Replay real parser token-by-token (`write_mask`) across all 16 positions.
            let mut replay = parser.clone();
            let mut actual = vec![u32::MAX; (1 + drafts.len()) * words];
            for pos in 0..=drafts.len() {
                vocab.write_mask(
                    &replay,
                    &[],
                    &stops,
                    &mut actual[pos * words..(pos + 1) * words],
                );
                if pos < drafts.len() {
                    let piece = tokenizer.visible_plain_utf8(drafts[pos]).unwrap();
                    replay.feed_kind(piece, false).unwrap();
                }
            }
            assert_eq!(
                actual, expected,
                "{label}: 16-row StopsOnly must match full write_mask replay bit-for-bit"
            );
        };

        // 1. String parameter (`string="true"`), empty buf, `<` buf, `</` buf, and discarded close.
        for (label, suffix) in [
            ("string_empty_buf", "let x = 1;\n"),
            ("string_lt_buf", "let x = 1; a <"),
            ("string_lt_slash_buf", "let x = 1; </"),
            (
                "string_discarded_close",
                "let x = 1;</｜DSML｜ invoke>still value",
            ),
        ] {
            let mut p = NativeParser::new_mask_only(Arc::clone(&cfg));
            feed_dsml_text(
                &mut p,
                &format!(
                    "<｜DSML｜ calls><｜DSML｜ invoke name=\"edit_file\">\
                     <｜DSML｜ parameter name=\"new_string\" string=\"true\">{suffix}"
                ),
            );
            let headroom = p
                .dsml_value_sa_byte_headroom(&[])
                .unwrap_or_else(|| panic!("{label}: expected Some(headroom)"));
            assert!(
                headroom > 0,
                "{label}: expected positive headroom, got {headroom}"
            );
            // Keep maximal prefix within `headroom`.
            let mut rem = headroom;
            let mut fit = 0usize;
            for &id in &plain_drafts {
                let len = tokenizer.visible_plain_utf8(id).unwrap().len();
                if len <= rem {
                    rem -= len;
                    fit += 1;
                } else {
                    break;
                }
            }
            assert!(fit > 0, "{label}: expected at least 1 fitting token");
            assert_stops_only_oracle(&p, &plain_drafts[..fit], label);
        }

        // 2. Buffered parameter (`string="false"`) with generous cap: all 15 tokens fit.
        let mut cfg_big = (*cfg).clone();
        cfg_big.max_arguments_bytes = 4096;
        cfg_big.max_call_bytes = Some(4096);
        let cfg_big = Arc::new(cfg_big);
        let mut p_buf = NativeParser::new_mask_only(Arc::clone(&cfg_big));
        feed_dsml_text(
            &mut p_buf,
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"edit_file\">\
             <｜DSML｜ parameter name=\"line\" string=\"false\">42",
        );
        let buf_headroom = p_buf
            .dsml_value_sa_byte_headroom(&[])
            .expect("buffered value headroom");
        assert!(buf_headroom >= plain_bytes);
        assert_stops_only_oracle(&p_buf, &plain_drafts, "buffered_full_15");

        // 3. Exact byte cap boundary: tighten `max_arguments_bytes` so only the
        //    first 3 tokens fit, and verify adding token 4 causes `classify_draft_masks` to bail.
        let tok3_bytes: usize = plain_drafts[..3]
            .iter()
            .map(|&id| tokenizer.visible_plain_utf8(id).unwrap().len())
            .sum();
        let mut cfg_tight = (*cfg_big).clone();
        cfg_tight.max_call_bytes = None;
        cfg_tight.max_arguments_bytes = p_buf.raw_len() + p_buf.buf.len() + tok3_bytes;
        let mut p_tight = NativeParser::new_mask_only(Arc::new(cfg_tight));
        feed_dsml_text(
            &mut p_tight,
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"edit_file\">\
             <｜DSML｜ parameter name=\"line\" string=\"false\">42",
        );
        assert_eq!(p_tight.dsml_value_sa_byte_headroom(&[]), Some(tok3_bytes));
        assert_stops_only_oracle(&p_tight, &plain_drafts[..3], "tight_exact_fit");
        assert_eq!(
            vocab.classify_draft_masks(&p_tight, &[], &stops, &plain_drafts[..4]),
            None,
            "exceeding headroom by 1 token must fall back from StopsOnly"
        );

        // 4. Right after opening `>` (token 0 of a parameter value): already eligible!
        let mut p_just_opened = NativeParser::new_mask_only(Arc::clone(&cfg_big));
        feed_dsml_text(
            &mut p_just_opened,
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"edit_file\">\
             <｜DSML｜ parameter name=\"new_string\" string=\"true\">",
        );
        assert!(p_just_opened
            .dsml_value_sa_byte_headroom(&[])
            .is_some_and(|h| h >= plain_bytes));
        assert_stops_only_oracle(&p_just_opened, &plain_drafts, "right_after_param_open");

        // 5. Ineligible states must return None: non-empty undecoded, parameter header,
        //    open invoke header, partial DSML marker.
        assert_eq!(p_buf.dsml_value_sa_byte_headroom(&[0xC3]), None);
        let mut p_param_hdr = NativeParser::new_mask_only(Arc::clone(&cfg_big));
        feed_dsml_text(
            &mut p_param_hdr,
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"edit_file\">\
             <｜DSML｜ parameter name=\"new_string\"",
        );
        assert_eq!(p_param_hdr.dsml_value_sa_byte_headroom(&[]), None);
        let mut p_invoke = NativeParser::new_mask_only(Arc::clone(&cfg_big));
        feed_dsml_text(
            &mut p_invoke,
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"edit_file\">",
        );
        assert_eq!(p_invoke.dsml_value_sa_byte_headroom(&[]), None);
        let mut p_marker = NativeParser::new_mask_only(Arc::clone(&cfg_big));
        feed_dsml_text(
            &mut p_marker,
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"edit_file\">\
             <｜DSML｜ parameter name=\"new_string\" string=\"true\">abc<｜DSML｜",
        );
        assert_eq!(p_marker.dsml_value_sa_byte_headroom(&[]), None);
    }

    #[test]
    fn enforce_declared_tools_masks_disallowed_invoke_names_in_auto_mode() {
        let mut cfg = ParserConfig::new(super::super::NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        });
        cfg.declared_tools = Some(vec!["read_file".to_string()]);
        cfg.require_call = false;
        cfg.selected_tool = None;
        cfg.enforce_declared_tools = true;

        let mut parser = NativeParser::new_mask_only(Arc::new(cfg.clone()));
        feed_dsml_text(&mut parser, "<｜DSML｜ calls><｜DSML｜ invoke name=\"");
        assert!(
            parser.dsml_allows_piece(b"read_file\"", false),
            "allowed tool name must pass DSML sampling mask in auto mode"
        );
        assert!(
            !parser.dsml_allows_piece(b"edit_file\"", false),
            "disallowed tool name must be masked out when enforce_declared_tools is set"
        );
        assert!(
            !parser.dsml_allows_piece(b"bash\"", false),
            "disallowed tool name must be masked out when enforce_declared_tools is set"
        );

        // Contrast: plain auto (`enforce_declared_tools = false`) preserves historical
        // open-invoke behavior so an example invoke can be emitted verbatim as text.
        cfg.enforce_declared_tools = false;
        let mut plain_auto = NativeParser::new_mask_only(Arc::new(cfg));
        feed_dsml_text(&mut plain_auto, "<｜DSML｜ calls><｜DSML｜ invoke name=\"");
        assert!(
            plain_auto.dsml_allows_piece(b"edit_file\"", false),
            "plain auto retains verbatim-text invoke pass-through"
        );
    }
}
