//! Live serve/session integration for the merged generation-logprob contract.
//!
//! The pure package decoder and HTTP mapping live in `ember_core::logprobs` and
//! `logprobs_serve`. This module owns only the device boundary: construct the
//! whole per-launch input vectors, read each matching completion record after
//! the caller's stream sync, then read and decode the same frame of the logprob
//! table. It also owns the small amount of transcript bookkeeping needed to
//! keep SSE entries aligned with visible output.

use crate::logprobs_serve::{
    ensure_finite, published_entries, ChatLogprobRequest, LogprobHttpError,
};
use crate::session::{read_bytes, record_frame};
use crate::Session;
use anyhow::Result;
use ember_core::logprobs::{
    decode_frame_bounded, frame_slice, LogprobGeometry, TokenLogprob, MAX_LOGPROB_TOKEN_IDS,
};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// One submission row's request. `lane` identifies the owner in the caller's
/// batch array; `slot` is the actual record/logprob row staged for this launch.
/// Those differ when an earlier batch lane has finished and the active rows are
/// compacted for the next decode.
#[derive(Clone, Copy)]
pub(crate) struct RequestedLane<'a> {
    pub lane: usize,
    pub slot: usize,
    /// The request generation this lane owns. The physical slot is reused by a
    /// later request, and the row it leaves behind is not this lane's answer.
    pub generation: i64,
    /// The launch's `submission_sequence` when the caller knows it. `Some`
    /// also rejects a row written by another launch of the same request;
    /// `None` keeps only the generation check (a prefill publishes one
    /// sampling launch per request, so its generation is the full witness).
    pub sequence: Option<i64>,
    pub request: Option<&'a ChatLogprobRequest>,
    /// Remaining public output budget. `None` means no additional truncation;
    /// logprob requests always pass `Some` so a multi-token record cannot leak
    /// entries past `max_tokens`.
    pub max_tokens: Option<usize>,
}

/// The pure bytes staged before a sampling launch. All vectors cover the whole
/// declared package geometry; unused rows are zero rather than inherited from a
/// previous request.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LogprobStaging {
    pub flags: Vec<i32>,
    pub counts: Option<Vec<i32>>,
    pub ids: Option<Vec<i32>>,
}

/// Maximum lane count covered by the zero-allocation bitset shadow fast path
/// (512 lanes = `[u64; 8]`).
const FAST_SHADOW_MAX_LANES: usize = 512;
const FAST_SHADOW_WORDS: usize = FAST_SHADOW_MAX_LANES / 64;

/// Summary returned by [`validate_lanes`] with zero heap allocations.
struct ValidatedLanes {
    any_requested: bool,
    any_selection_ids: bool,
    /// When `geometry.lanes <= FAST_SHADOW_MAX_LANES` and no two requesting
    /// entries share a slot, bit `s` is set iff slot `s` has `request.is_some()`.
    req_mask: [u64; FAST_SHADOW_WORDS],
    /// When `geometry.lanes <= FAST_SHADOW_MAX_LANES` and no two requesting
    /// entries share a slot, bit `s` is set iff slot `s` has non-empty
    /// `logprob_token_ids`.
    sel_mask: [u64; FAST_SHADOW_WORDS],
    /// True when `geometry.lanes <= FAST_SHADOW_MAX_LANES` and every requesting
    /// entry has a distinct slot, allowing O(active_slots) shadow hit checks
    /// without materializing scratch vectors.
    fast_mask_valid: bool,
}

/// Validate all requested lane slots and explicit token-id selections in the
/// exact error precedence order of [`staging_bytes`], returning
/// [`ValidatedLanes`] with zero heap allocations.
fn validate_lanes(
    geometry: &LogprobGeometry,
    lanes: &[RequestedLane<'_>],
) -> Result<ValidatedLanes> {
    let mut any_requested = false;
    let mut fast_mask_valid = geometry.lanes <= FAST_SHADOW_MAX_LANES;
    let mut req_mask = [0u64; FAST_SHADOW_WORDS];
    for lane in lanes {
        if lane.request.is_some() {
            any_requested = true;
            if lane.slot >= geometry.lanes {
                return Err(ember_core::Error::Execution(format!(
                    "logprob flag slot {} is outside a {}-lane table",
                    lane.slot, geometry.lanes
                ))
                .into());
            }
            if fast_mask_valid {
                let word = lane.slot >> 6;
                let bit = 1u64 << (lane.slot & 63);
                if (req_mask[word] & bit) != 0 {
                    fast_mask_valid = false;
                } else {
                    req_mask[word] |= bit;
                }
            }
        }
    }
    if !any_requested || !geometry.selection_ids {
        return Ok(ValidatedLanes {
            any_requested,
            any_selection_ids: false,
            req_mask,
            sel_mask: [0u64; FAST_SHADOW_WORDS],
            fast_mask_valid,
        });
    }
    let mut any_selection_ids = false;
    let mut sel_mask = [0u64; FAST_SHADOW_WORDS];
    for lane in lanes {
        let Some(request) = lane.request else {
            continue;
        };
        if request.logprob_token_ids.len() > MAX_LOGPROB_TOKEN_IDS {
            anyhow::bail!("logprob selection exceeds the package's declared width");
        }
        if !request.logprob_token_ids.is_empty() {
            any_selection_ids = true;
            if fast_mask_valid {
                sel_mask[lane.slot >> 6] |= 1u64 << (lane.slot & 63);
            }
            for &id in &request.logprob_token_ids {
                let _ = i32::try_from(id)
                    .map_err(|_| anyhow::anyhow!("logprob token id {id} does not fit int32"))?;
            }
        }
    }
    Ok(ValidatedLanes {
        any_requested: true,
        any_selection_ids,
        req_mask,
        sel_mask,
        fast_mask_valid,
    })
}

/// Build the complete `logprob_requested` vector and, for a widened selection
/// export, the complete count/id tables. First-occurrence de-duplication already
/// happened in `parse_chat_logprobs`; this function preserves that request order.
#[cfg(test)]
pub(crate) fn staging_bytes(
    geometry: &LogprobGeometry,
    lanes: &[RequestedLane<'_>],
) -> Result<LogprobStaging> {
    let valid = validate_lanes(geometry, lanes)?;
    let mut flags = vec![0i32; geometry.lanes];
    if valid.any_requested {
        for lane in lanes {
            if lane.request.is_some() {
                flags[lane.slot] = 1;
            }
        }
    }
    if !geometry.selection_ids {
        return Ok(LogprobStaging {
            flags,
            counts: None,
            ids: None,
        });
    }
    let mut counts = vec![0i32; geometry.lanes];
    let mut ids = vec![0i32; geometry.lanes * MAX_LOGPROB_TOKEN_IDS];
    if valid.any_selection_ids {
        for lane in lanes {
            let Some(request) = lane.request else {
                continue;
            };
            counts[lane.slot] = request.logprob_token_ids.len() as i32;
            let start = lane.slot * MAX_LOGPROB_TOKEN_IDS;
            for (at, &id) in request.logprob_token_ids.iter().enumerate() {
                ids[start + at] = id as i32;
            }
        }
    }
    Ok(LogprobStaging {
        flags,
        counts: Some(counts),
        ids: Some(ids),
    })
}

/// Maximum number of per-session logprob shadows retained process-wide. Covers
/// multi-rank TP worlds plus concurrent tests without unbounded growth.
const STAGE_SHADOW_MAX_ENTRIES: usize = 32;

/// Identifies one session's host-written logprob control buffers on a specific
/// [`ember_cuda::Cuda`] context instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StageShadowKey {
    cuda_instance_id: u64,
    flags_va: u64,
    counts_va: Option<u64>,
    ids_va: Option<u64>,
    lanes: usize,
    selection_ids: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LogprobBuffer {
    Flags,
    Counts,
    Ids,
}

impl LogprobBuffer {
    fn name(self) -> &'static str {
        match self {
            Self::Flags => "logprob_requested",
            Self::Counts => "logprob_token_id_counts",
            Self::Ids => "logprob_token_ids",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SelectionShadow {
    AllZero,
    Explicit {
        /// Valid bitmask of non-zero count slots when `counts.len() <= 512` and
        /// every slot was produced by distinct requesting lanes (`Some`).
        sel_mask: Option<[u64; FAST_SHADOW_WORDS]>,
        counts: Vec<i32>,
        ids: Vec<i32>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ShadowContent {
    AllZero,
    Active {
        flags_mask: Option<[u64; FAST_SHADOW_WORDS]>,
        flags: Vec<i32>,
        selection: SelectionShadow,
    },
}

impl ShadowContent {
    /// O(active_slots + active_token_ids) exact match check without touching
    /// `STAGE_SCRATCH` (no 16 KiB zero-fill or memcmp on steady-state hits).
    fn fast_matches(
        &self,
        geometry: &LogprobGeometry,
        lanes: &[RequestedLane<'_>],
        valid: &ValidatedLanes,
    ) -> bool {
        match self {
            Self::AllZero => !valid.any_requested,
            Self::Active {
                flags_mask,
                selection,
                ..
            } => {
                if !valid.any_requested || !valid.fast_mask_valid {
                    return false;
                }
                if *flags_mask != Some(valid.req_mask) {
                    return false;
                }
                if !geometry.selection_ids {
                    return true;
                }
                match selection {
                    SelectionShadow::AllZero => !valid.any_selection_ids,
                    SelectionShadow::Explicit {
                        sel_mask,
                        counts,
                        ids,
                    } => {
                        if !valid.any_selection_ids || *sel_mask != Some(valid.sel_mask) {
                            return false;
                        }
                        for lane in lanes {
                            let Some(request) = lane.request else {
                                continue;
                            };
                            if request.logprob_token_ids.is_empty() {
                                continue;
                            }
                            if counts[lane.slot] != request.logprob_token_ids.len() as i32 {
                                return false;
                            }
                            let start = lane.slot * MAX_LOGPROB_TOKEN_IDS;
                            let row = &ids[start..start + request.logprob_token_ids.len()];
                            if !row
                                .iter()
                                .zip(request.logprob_token_ids.iter())
                                .all(|(&a, &b)| a == b as i32)
                            {
                                return false;
                            }
                        }
                        true
                    }
                }
            }
        }
    }
}

#[derive(Default)]
struct StageShadowTable {
    entries: Vec<(StageShadowKey, ShadowContent)>,
}

impl StageShadowTable {
    fn get_and_touch(&mut self, key: StageShadowKey) -> Option<&ShadowContent> {
        let pos = self.entries.iter().position(|(k, _)| *k == key)?;
        if pos != 0 {
            self.entries[..=pos].rotate_right(1);
        }
        Some(&self.entries[0].1)
    }

    fn remove(&mut self, key: StageShadowKey) -> Option<ShadowContent> {
        let pos = self.entries.iter().position(|(k, _)| *k == key)?;
        Some(self.entries.remove(pos).1)
    }

    fn remove_and_bump(&mut self, key: StageShadowKey) -> Option<ShadowContent> {
        let prev = self.remove(key);
        if prev.is_some() {
            SHADOW_EPOCH.fetch_add(1, Ordering::Release);
        }
        prev
    }

    fn insert_and_bump(&mut self, key: StageShadowKey, value: ShadowContent) -> u64 {
        self.remove(key);
        if self.entries.len() >= STAGE_SHADOW_MAX_ENTRIES {
            self.entries.pop();
        }
        self.entries.insert(0, (key, value));
        SHADOW_EPOCH.fetch_add(1, Ordering::Release) + 1
    }
}

static STAGE_SHADOW: OnceLock<Mutex<StageShadowTable>> = OnceLock::new();

/// Monotonic invalidation epoch for [`STAGE_SHADOW`], incremented under its
/// mutex whenever an entry is inserted or an existing entry is removed. Rank
/// threads cache their own `(StageShadowKey, ShadowContent)` in [`LOCAL_SHADOW`]
/// tagged with the epoch they observed so steady-state decode rounds hit
/// thread-locally with zero global mutex contention across TP ranks.
static SHADOW_EPOCH: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct LocalShadowCache {
    epoch: u64,
    entry: Option<(StageShadowKey, ShadowContent)>,
}

fn stage_shadow() -> &'static Mutex<StageShadowTable> {
    STAGE_SHADOW.get_or_init(|| Mutex::new(StageShadowTable::default()))
}

#[derive(Default)]
struct StageScratch {
    zeros: Vec<i32>,
    flags: Vec<i32>,
    counts: Vec<i32>,
    ids: Vec<i32>,
}

impl StageScratch {
    fn zeros_slice(&mut self, len: usize) -> &[i32] {
        if self.zeros.len() < len {
            self.zeros.resize(len, 0);
        }
        &self.zeros[..len]
    }
}

thread_local! {
    static STAGE_SCRATCH: RefCell<StageScratch> = RefCell::new(StageScratch::default());
    static LOCAL_SHADOW: RefCell<LocalShadowCache> = RefCell::new(LocalShadowCache::default());
    static FRAME_TABLE_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn state_write_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("EMBER_STATE_WRITE").is_some())
}

/// Core zero-allocation, device-shadow-elided logprob staging implementation.
///
/// The GPU logprob producer kernels only *read* `logprob_requested`,
/// `logprob_token_id_counts`, and `logprob_token_ids` (never write them back),
/// and the shadow entry is invalidated before any device write begins so any
/// driver error forces a full refresh on the next launch. Setting `bypass`
/// (e.g. `EMBER_STATE_WRITE`) clears any cached shadow and writes every buffer
/// unconditionally.
#[cfg(test)]
fn stage_requests_shadowed(
    key: StageShadowKey,
    geometry: &LogprobGeometry,
    lanes: &[RequestedLane<'_>],
    bypass: bool,
    write: impl FnMut(LogprobBuffer, &[i32]) -> Result<()>,
) -> Result<()> {
    let valid = validate_lanes(geometry, lanes)?;
    stage_requests_shadowed_validated(key, geometry, lanes, &valid, bypass, write)
}

fn stage_requests_shadowed_validated(
    key: StageShadowKey,
    geometry: &LogprobGeometry,
    lanes: &[RequestedLane<'_>],
    valid: &ValidatedLanes,
    bypass: bool,
    mut write: impl FnMut(LogprobBuffer, &[i32]) -> Result<()>,
) -> Result<()> {
    let any_requested = valid.any_requested;
    let any_selection_ids = valid.any_selection_ids;
    let ids_len = if geometry.selection_ids {
        geometry.lanes * MAX_LOGPROB_TOKEN_IDS
    } else {
        0
    };

    // Fast hit check for ALL steady-state modes (no logprobs, top_logprobs, AND
    // explicit logprob_token_ids) without borrowing `STAGE_SCRATCH` or locking
    // the process-wide `STAGE_SHADOW` mutex across TP ranks.
    if !bypass {
        let epoch = SHADOW_EPOCH.load(Ordering::Acquire);
        let local_hit = LOCAL_SHADOW.with(|cell| {
            let local = cell.borrow();
            local.epoch == epoch
                && local
                    .entry
                    .as_ref()
                    .is_some_and(|(k, v)| *k == key && v.fast_matches(geometry, lanes, valid))
        });
        if local_hit {
            return Ok(());
        }
        let mut table = stage_shadow()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(prev) = table.get_and_touch(key) {
            if prev.fast_matches(geometry, lanes, valid) {
                let epoch_now = SHADOW_EPOCH.load(Ordering::Acquire);
                let snapshot = prev.clone();
                drop(table);
                LOCAL_SHADOW.with(|cell| {
                    let mut local = cell.borrow_mut();
                    local.epoch = epoch_now;
                    local.entry = Some((key, snapshot));
                });
                return Ok(());
            }
        }
        if !any_requested {
            // Transitioning to AllZero (first launch or post-active clear).
            // Remove and bump epoch before unlocking so a failing write leaves
            // no stale global or thread-local state.
            let prev = table.remove_and_bump(key);
            drop(table);
            let sel_already_zero = matches!(
                prev,
                Some(ShadowContent::Active {
                    selection: SelectionShadow::AllZero,
                    ..
                })
            );
            let write_sel = geometry.selection_ids && !sel_already_zero;
            STAGE_SCRATCH.with(|cell| -> Result<()> {
                let mut scratch = cell.borrow_mut();
                write(LogprobBuffer::Flags, scratch.zeros_slice(geometry.lanes))?;
                if write_sel {
                    write(LogprobBuffer::Counts, scratch.zeros_slice(geometry.lanes))?;
                    write(LogprobBuffer::Ids, scratch.zeros_slice(ids_len))?;
                }
                Ok(())
            })?;
            let epoch_now = {
                let mut table = stage_shadow()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                table.insert_and_bump(key, ShadowContent::AllZero)
            };
            LOCAL_SHADOW.with(|cell| {
                let mut local = cell.borrow_mut();
                local.epoch = epoch_now;
                local.entry = Some((key, ShadowContent::AllZero));
            });
            return Ok(());
        }
    }

    STAGE_SCRATCH.with(|cell| -> Result<()> {
        let mut scratch = cell.borrow_mut();
        scratch.flags.clear();
        scratch.flags.resize(geometry.lanes, 0);
        if any_requested {
            for lane in lanes {
                if lane.request.is_some() {
                    scratch.flags[lane.slot] = 1;
                }
            }
        }
        if geometry.selection_ids && any_selection_ids {
            scratch.counts.clear();
            scratch.counts.resize(geometry.lanes, 0);
            scratch.ids.clear();
            scratch.ids.resize(ids_len, 0);
            for lane in lanes {
                let Some(request) = lane.request else {
                    continue;
                };
                scratch.counts[lane.slot] = request.logprob_token_ids.len() as i32;
                let start = lane.slot * MAX_LOGPROB_TOKEN_IDS;
                for (at, &id) in request.logprob_token_ids.iter().enumerate() {
                    scratch.ids[start + at] = id as i32;
                }
            }
        }

        let (write_flags, write_counts, write_ids) = {
            let mut table = stage_shadow()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if bypass {
                table.remove_and_bump(key);
                (true, geometry.selection_ids, geometry.selection_ids)
            } else {
                let (wf, wc, wi) = match table.get_and_touch(key) {
                    None => (true, geometry.selection_ids, geometry.selection_ids),
                    Some(ShadowContent::AllZero) => (
                        any_requested,
                        geometry.selection_ids && any_selection_ids,
                        geometry.selection_ids && any_selection_ids,
                    ),
                    Some(ShadowContent::Active {
                        flags, selection, ..
                    }) => {
                        let wf = flags.as_slice() != scratch.flags.as_slice();
                        let (wc, wi) = if !geometry.selection_ids {
                            (false, false)
                        } else if !any_selection_ids {
                            match selection {
                                SelectionShadow::AllZero => (false, false),
                                SelectionShadow::Explicit { .. } => (true, true),
                            }
                        } else {
                            match selection {
                                SelectionShadow::AllZero => (true, true),
                                SelectionShadow::Explicit { counts, ids, .. } => (
                                    counts.as_slice() != scratch.counts.as_slice(),
                                    ids.as_slice() != scratch.ids.as_slice(),
                                ),
                            }
                        };
                        (wf, wc, wi)
                    }
                };
                if !wf && !wc && !wi {
                    return Ok(());
                }
                // Invalidate before issuing any device write so partial errors
                // force a full refresh on the next launch.
                table.remove_and_bump(key);
                (wf, wc, wi)
            }
        };

        if write_flags {
            write(LogprobBuffer::Flags, &scratch.flags)?;
        }
        if write_counts {
            if any_selection_ids {
                write(LogprobBuffer::Counts, &scratch.counts)?;
            } else {
                write(LogprobBuffer::Counts, scratch.zeros_slice(geometry.lanes))?;
            }
        }
        if write_ids {
            if any_selection_ids {
                write(LogprobBuffer::Ids, &scratch.ids)?;
            } else {
                write(LogprobBuffer::Ids, scratch.zeros_slice(ids_len))?;
            }
        }

        if !bypass {
            let confirmed = if !any_requested {
                ShadowContent::AllZero
            } else {
                let selection = if !geometry.selection_ids || !any_selection_ids {
                    SelectionShadow::AllZero
                } else {
                    SelectionShadow::Explicit {
                        sel_mask: valid.fast_mask_valid.then_some(valid.sel_mask),
                        counts: scratch.counts.clone(),
                        ids: scratch.ids.clone(),
                    }
                };
                ShadowContent::Active {
                    flags_mask: valid.fast_mask_valid.then_some(valid.req_mask),
                    flags: scratch.flags.clone(),
                    selection,
                }
            };
            let epoch_now = {
                let mut table = stage_shadow()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                table.insert_and_bump(key, confirmed.clone())
            };
            LOCAL_SHADOW.with(|cell| {
                let mut local = cell.borrow_mut();
                local.epoch = epoch_now;
                local.entry = Some((key, confirmed));
            });
        }
        Ok(())
    })
}

fn ranges_overlap_or_wrap(a: (u64, u64), b: (u64, u64)) -> bool {
    let Some(a_end) = a.0.checked_add(a.1) else {
        return true;
    };
    let Some(b_end) = b.0.checked_add(b.1) else {
        return true;
    };
    a.0 < b_end && b.0 < a_end
}

fn buffers_overlap(
    geometry: &LogprobGeometry,
    flags_va: u64,
    counts_va: Option<u64>,
    ids_va: Option<u64>,
) -> bool {
    let flag_bytes = (geometry.lanes as u64).saturating_mul(4);
    let flags_range = (flags_va, flag_bytes);
    if flags_va.checked_add(flag_bytes).is_none() {
        return true;
    }
    if let (Some(counts_va), Some(ids_va)) = (counts_va, ids_va) {
        let counts_range = (counts_va, flag_bytes);
        let ids_bytes = (geometry.lanes as u64)
            .saturating_mul(MAX_LOGPROB_TOKEN_IDS as u64)
            .saturating_mul(4);
        let ids_range = (ids_va, ids_bytes);
        return ranges_overlap_or_wrap(flags_range, counts_range)
            || ranges_overlap_or_wrap(flags_range, ids_range)
            || ranges_overlap_or_wrap(counts_range, ids_range);
    }
    false
}

/// Upload the logprob inputs immediately before every sampling launch. A
/// package without the capability has no buffers to touch. A capable package
/// gets zero flags for every non-requesting slot even when no active lane asked,
/// which clears a previous request without changing ordinary sampling; unchanged
/// device buffers are elided against a per-context shadow so steady-state decode
/// launches avoid redundant heap allocations and synchronous HtoD barriers.
pub(crate) fn stage_requests(
    session: &mut Session,
    geometry: Option<&LogprobGeometry>,
    lanes: &[RequestedLane<'_>],
) -> Result<()> {
    let Some(geometry) = geometry else {
        return Ok(());
    };
    // Preserve exact error precedence: validate lane slots and token-id bounds
    // before resolving scheduler buffer VAs.
    let valid = validate_lanes(geometry, lanes)?;
    let flags_va = session.staging.scheduler_va("logprob_requested")?;
    let (counts_va, ids_va) = if geometry.selection_ids {
        (
            Some(session.staging.scheduler_va("logprob_token_id_counts")?),
            Some(session.staging.scheduler_va("logprob_token_ids")?),
        )
    } else {
        (None, None)
    };
    let key = StageShadowKey {
        cuda_instance_id: session.cuda.instance_id(),
        flags_va,
        counts_va,
        ids_va,
        lanes: geometry.lanes,
        selection_ids: geometry.selection_ids,
    };
    let bypass = state_write_enabled() || buffers_overlap(geometry, flags_va, counts_va, ids_va);
    stage_requests_shadowed_validated(key, geometry, lanes, &valid, bypass, |buffer, values| {
        crate::session::write_buffer_i32s(session, buffer.name(), values)
    })
}

/// Tokens one launch may publish, stopping before EOS and applying the
/// remaining output budget. The boolean records an EOS/stop-id hit, not budget
/// exhaustion (which remains `finish_reason=length`).
pub(crate) fn published_record_tokens(
    recorded: &[u32],
    eos: &[u32],
    max_tokens: Option<usize>,
) -> (Vec<u32>, bool) {
    let cap = max_tokens.map_or(recorded.len(), |limit| recorded.len().min(limit));
    let mut out = Vec::with_capacity(cap);
    let mut stopped = false;
    for &token in recorded {
        if eos.contains(&token) {
            stopped = true;
            break;
        }
        if max_tokens.is_some_and(|left| out.len() >= left) {
            break;
        }
        out.push(token);
    }
    (out, stopped)
}

/// The record-aligned result for one requested lane. `recorded` is retained for
/// diagnostics; `tokens` and `entries` are the same accepted prefix.
#[derive(Debug)]
pub(crate) struct LanePublication {
    pub lane: usize,
    pub recorded: Vec<u32>,
    pub tokens: Vec<u32>,
    pub stopped: bool,
    pub entries: Vec<TokenLogprob>,
}

/// One completion row as the logprob hook consumes it. The generation and
/// sequence are the attribution witnesses: the same physical slot answers a
/// different request after a reuse, and the same request has a different row
/// on every launch.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct LogprobRow {
    pub tokens: Vec<u32>,
    pub status: i64,
    pub generation: i64,
    pub sequence: i64,
}

/// The device reads needed by the serving hook. Keeping this tiny trait makes
/// the exact order and the row attribution testable without pretending a CPU
/// test ran CUDA.
pub(crate) trait LogprobRead {
    /// The row at `slot` in the launch's staged `frame`, read with the same
    /// generation/frame/sequence attribution as the dense bulk readback.
    /// `sequence` is `None` only where the caller cannot name the launch (the
    /// legacy frame ladder); the generation check always applies.
    fn row(
        &self,
        slot: usize,
        frame: usize,
        generation: i64,
        sequence: Option<i64>,
    ) -> Result<LogprobRow>;
    fn frame(&self) -> Result<usize>;
    fn table(&self, bytes: usize) -> Result<Vec<u8>>;
    /// Read only the live `frame` slice (`geometry.frame_bytes()`) of
    /// `completion_logprobs`. Defaults to reading the whole table and slicing
    /// so mock readers keep their existing contract; live [`Session`] overrides
    /// it to avoid copying inactive double-buffered frames over PCIe D2H.
    fn frame_table(&self, geometry: &LogprobGeometry, frame: usize) -> Result<Vec<u8>> {
        let table = self.table(geometry.table_bytes())?;
        let slice = frame_slice(&table, geometry, frame)
            .map_err(|error| LogprobHttpError::invalid_output(error.to_string()))?;
        Ok(slice.to_vec())
    }
    /// Populate `dst` with only the live `frame` slice (`geometry.frame_bytes()`)
    /// of `completion_logprobs`, reusing `dst`'s backing buffer across launches
    /// so large frames avoid per-step heap/mmap allocations.
    fn read_frame_table_into(
        &self,
        geometry: &LogprobGeometry,
        frame: usize,
        dst: &mut Vec<u8>,
    ) -> Result<()> {
        *dst = self.frame_table(geometry, frame)?;
        Ok(())
    }
}

impl LogprobRead for Session {
    fn row(
        &self,
        slot: usize,
        frame: usize,
        generation: i64,
        sequence: Option<i64>,
    ) -> Result<LogprobRow> {
        let slot = i64::try_from(slot).map_err(|_| anyhow::anyhow!("logprob slot overflow"))?;
        let publication = match sequence {
            Some(sequence) => {
                crate::session::read_record_publication_at(self, frame, slot, generation, sequence)?
            }
            None => crate::session::read_prefill_publication_at(self, frame, slot, generation)?,
        };
        Ok(publication.map_or_else(
            || LogprobRow {
                status: 1,
                ..LogprobRow::default()
            },
            |(tokens, generation, status, sequence)| LogprobRow {
                tokens,
                status,
                generation,
                sequence,
            },
        ))
    }

    fn frame(&self) -> Result<usize> {
        let layout = self
            .staging
            .record_layout
            .ok_or_else(|| anyhow::anyhow!("completion_records has no declared frame geometry"))?;
        Ok(record_frame(self, &layout))
    }

    fn table(&self, bytes: usize) -> Result<Vec<u8>> {
        read_bytes(self, "completion_logprobs", bytes)
    }

    fn frame_table(&self, geometry: &LogprobGeometry, frame: usize) -> Result<Vec<u8>> {
        let mut raw = Vec::new();
        self.read_frame_table_into(geometry, frame, &mut raw)?;
        Ok(raw)
    }

    fn read_frame_table_into(
        &self,
        geometry: &LogprobGeometry,
        frame: usize,
        dst: &mut Vec<u8>,
    ) -> Result<()> {
        if frame >= geometry.frames {
            return Err(LogprobHttpError::invalid_output(
                ember_core::Error::Execution(format!(
                    "generation logprob frame {frame} is outside a {}-frame table",
                    geometry.frames
                ))
                .to_string(),
            )
            .into());
        }
        let va = match self.staging.buffer_va("completion_logprobs") {
            Some(va) => va,
            None => {
                let _ = read_bytes(self, "completion_logprobs", 0)?;
                anyhow::bail!("completion_logprobs has no device backing");
            }
        };
        let frame_bytes = geometry.frame_bytes();
        let offset = (frame * frame_bytes) as u64;
        if dst.len() != frame_bytes {
            dst.resize(frame_bytes, 0);
        }
        self.readback().read(
            crate::session::readback::Site::SchedulerBytes,
            &mut dst[..frame_bytes],
            va + offset,
        )
    }
}

/// Read requested lanes after the matching launch's `stream_sync`. Every record
/// is read before the logprob table and from the frame the launch staged; no
/// table read is hidden in a staging or pre-sync path. A row is this lane's
/// only when its request generation (and this launch's sequence, when known)
/// match; a stale row publishes nothing. The decoder receives only the
/// accepted/published token prefix, so EOS, stop ids and max-token truncation
/// cannot leak entries.
pub(crate) fn read_launch<R: LogprobRead>(
    reader: &R,
    geometry: &LogprobGeometry,
    vocabulary: u32,
    eos: &[u32],
    frame: Option<usize>,
    lanes: &[RequestedLane<'_>],
) -> Result<Vec<LanePublication>> {
    // The frame belongs to this launch, not to the device's mutable word: a
    // prefetched launch may already have advanced `frame_index`. A caller that
    // cannot name the staged frame (the legacy ladder) falls back to the live
    // word, but every contract launch passes `Report.frame`.
    let frame = match frame {
        Some(frame) => frame,
        None => reader.frame()?,
    };
    let mut publications = Vec::new();
    for lane in lanes {
        let Some(request) = lane.request else {
            continue;
        };
        let row = reader.row(lane.slot, frame, lane.generation, lane.sequence)?;
        let sequence_matches = lane
            .sequence
            .is_none_or(|sequence| row.sequence == 0 || row.sequence == sequence);
        let attributed = row.generation == lane.generation && sequence_matches;
        if attributed && row.status == 3 {
            return Err(LogprobHttpError::invalid_output(format!(
                "completion record for slot {} reports a failed launch",
                lane.slot
            ))
            .into());
        }
        // A row from a previous tenant of this physical slot (or from another
        // launch of this request) is not a publication for this lane. It is
        // dropped, exactly like the dense bulk readback's unattributed row,
        // rather than decoded into this answer.
        let recorded = if attributed { row.tokens } else { Vec::new() };
        let (tokens, stopped) = published_record_tokens(&recorded, eos, lane.max_tokens);
        publications.push((lane, request, recorded, tokens, stopped));
    }
    if publications.is_empty()
        || publications
            .iter()
            .all(|(_, _, _, tokens, _)| tokens.is_empty())
    {
        return Ok(publications
            .into_iter()
            .map(|(lane, _, recorded, tokens, stopped)| LanePublication {
                lane: lane.lane,
                recorded,
                tokens,
                stopped,
                entries: Vec::new(),
            })
            .collect());
    }

    // The frame index belongs to the records just read. Reading the table before
    // this point would make a double-buffered frame-1 result look like stale 0s.
    // Reuse a thread-local scratch buffer so large frames (258 KiB+ on DSV41)
    // avoid per-step heap/mmap allocations and page-fault zeroing.
    let decoded = FRAME_TABLE_SCRATCH.with(|cell| -> Result<Vec<Vec<TokenLogprob>>> {
        let mut scratch = cell.borrow_mut();
        reader.read_frame_table_into(geometry, frame, &mut scratch)?;
        let mut decode_lanes = Vec::with_capacity(publications.len());
        for (lane, request, _, tokens, _) in &publications {
            if !tokens.is_empty() {
                decode_lanes.push(ember_core::logprobs::LaneTokens::selected(
                    lane.slot,
                    tokens,
                    &request.logprob_token_ids,
                ));
            }
        }
        // The live decoder carries the signed model vocabulary. The continuation
        // bytes are checked here, not only in a unit fixture: a stale/wrong-frame
        // row naming an id the model cannot emit is an output fault, never a token.
        decode_frame_bounded(&scratch, &decode_lanes, geometry, Some(vocabulary))
            .map_err(|error| LogprobHttpError::invalid_output(error.to_string()).into())
    })?;
    let mut decoded = decoded.into_iter();
    let mut out = Vec::with_capacity(publications.len());
    for (lane, _, recorded, tokens, stopped) in publications {
        let entries = if tokens.is_empty() {
            Vec::new()
        } else {
            let entries = decoded.next().ok_or_else(|| {
                LogprobHttpError::invalid_output("logprob decoder omitted a requested lane")
            })?;
            // Keep the serving contract's independent token-id check at the
            // exact publication boundary as well as the core decoder's check.
            published_entries(&entries, &tokens)?;
            ensure_finite(&entries)?;
            entries
        };
        out.push(LanePublication {
            lane: lane.lane,
            recorded,
            tokens,
            stopped,
            entries,
        });
    }
    Ok(out)
}

#[derive(Debug, Default)]
struct StreamLogprobsState {
    claimed: usize,
    /// Visible (held-back) string length at `claimed`.
    visible: usize,
    /// Completed groups whose text delta has not been written yet.
    owed: Vec<TokenLogprob>,
    /// The group currently being assembled (no text has advanced yet).
    open: Vec<TokenLogprob>,
    closed: bool,
}

impl StreamLogprobsState {
    fn offer_projected(
        &mut self,
        out: &[u32],
        entries: &[TokenLogprob],
        content_start: usize,
        stop_char_at: Option<usize>,
        is_special: impl Fn(u32) -> bool,
        mut length_at: impl FnMut(usize) -> Result<usize>,
    ) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        if entries.len() != out.len() {
            return Err(LogprobHttpError::invalid_output(format!(
                "published {} tokens but the transcript has {} logprob positions",
                out.len(),
                entries.len()
            ))
            .into());
        }
        if stop_char_at.is_some_and(|stop| stop <= self.visible) {
            // The stop begins in text already published (or exactly at the
            // boundary): close the projection without inventing an error or
            // entries for tokens at/after the stop.
            self.open.clear();
            self.claimed = out.len();
            self.closed = true;
            return Ok(());
        }
        let mut previous = self.visible;
        for at in self.claimed..out.len() {
            if !is_special(out[at]) {
                self.open.push(entries[at].clone());
            }
            let current = length_at(at)?;
            if current > previous {
                let before_stop = stop_char_at.is_none_or(|stop| previous < stop);
                let in_content = current > content_start;
                if before_stop && in_content {
                    self.owed.append(&mut self.open);
                } else {
                    self.open.clear();
                }
            }
            previous = current;
        }
        self.claimed = out.len();
        self.visible = previous;
        if stop_char_at.is_some() {
            self.closed = true;
        }
        Ok(())
    }
}

/// State for the token-to-SSE boundary. Tokens whose bytes do not yet produce
/// visible text wait in `pending`; the entry is released with the first delta
/// that publishes its bytes. Entries before the answer-content start (reasoning
/// and markers) and groups that start at or after a stop string are never
/// pended, matching the non-stream projection's span rule.
#[derive(Default)]
pub(crate) struct StreamLogprobs {
    state: StreamLogprobsState,
    /// Incremental visible-text cursor for [`Self::offer`], keeping per-token
    /// boundary tracking O(1) amortized instead of re-decoding the full prefix.
    decoder: crate::serve::IncrementalVisibleText,
}

impl std::fmt::Debug for StreamLogprobs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamLogprobs")
            .field("claimed", &self.state.claimed)
            .field("visible", &self.state.visible)
            .field("owed", &self.state.owed)
            .field("open", &self.state.open)
            .field("closed", &self.state.closed)
            .finish()
    }
}

impl StreamLogprobs {
    pub fn is_closed(&self) -> bool {
        self.state.closed
    }

    /// Offer the cumulative output and its index-aligned decoded entries.
    ///
    /// `content_start` is the first answer-content byte in the visible string
    /// (the reasoning split). `stop_char_at` is the first byte of the stop
    /// string in the same visible string, if the client sent one that matched.
    /// A token group is pended only when its published span intersects the
    /// answer content and begins before the stop boundary; a token that starts
    /// exactly at the stop is excluded, while one straddling it is kept.
    pub fn offer(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        out: &[u32],
        entries: &[TokenLogprob],
        content_start: usize,
        stop_char_at: Option<usize>,
    ) -> Result<()> {
        let decoder = &mut self.decoder;
        if decoder.seen > out.len() || (self.state.claimed == 0 && decoder.seen != 0) {
            *decoder = crate::serve::IncrementalVisibleText::default();
        }
        self.state.offer_projected(
            out,
            entries,
            content_start,
            stop_char_at,
            |id| tokenizer.is_special(id),
            |at| {
                // `IncrementalVisibleText::ingest` advances only from
                // `decoder.seen` to `at + 1` and holds a trailing replacement
                // character back identically to `decode_visible` + strip_suffix.
                decoder.ingest(tokenizer, &out[..=at], false)?;
                Ok(decoder.ends()[at])
            },
        )
    }

    /// The streaming form of [`Self::offer`]: the caller's incremental decoder
    /// already recorded the non-final visible length after each token, so a
    /// publication does not decode a prefix per new token.
    pub fn offer_ends(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        out: &[u32],
        entries: &[TokenLogprob],
        content_start: usize,
        stop_char_at: Option<usize>,
        ends: &[usize],
    ) -> Result<()> {
        if ends.len() != out.len() {
            return Err(LogprobHttpError::invalid_output(format!(
                "incremental decode has {} token boundaries for {} tokens",
                ends.len(),
                out.len()
            ))
            .into());
        }
        self.state.offer_projected(
            out,
            entries,
            content_start,
            stop_char_at,
            |id| tokenizer.is_special(id),
            |at| Ok(ends[at]),
        )
    }

    /// Take the entries carried by one non-empty text delta. With no delta they
    /// stay pending for the next delta.
    pub fn take_for_delta(&mut self, has_delta: bool) -> Vec<TokenLogprob> {
        if has_delta {
            std::mem::take(&mut self.state.owed)
        } else {
            Vec::new()
        }
    }

    /// Entries still owed when the stream finishes, including a final token
    /// whose bytes were held back until the answer ended.
    pub fn take_pending(&mut self) -> Vec<TokenLogprob> {
        let mut entries = std::mem::take(&mut self.state.owed);
        entries.append(&mut self.state.open);
        entries
    }

    /// Reproject from the beginning with the final content/stop boundary. Used
    /// by the finish flush when a reasoning-gated stream sent no text yet.
    pub fn restart(&mut self) {
        self.state.claimed = 0;
        self.state.visible = 0;
        self.state.owed.clear();
        self.state.open.clear();
        self.state.closed = false;
        self.decoder = crate::serve::IncrementalVisibleText::default();
    }

    /// Drop entries accumulated before the reasoning boundary was known. Their
    /// text was deliberately not sent either, so the answer stream starts at
    /// the boundary and the two projections agree.
    pub fn discard_before_answer(&mut self) {
        self.state.owed.clear();
        self.state.open.clear();
    }
}

/// Project a completed transcript onto the exact answer-content byte range.
/// `content_start..content_end` are offsets in `decode_visible(out)`: reasoning
/// is excluded by the start offset and a stop string truncates the end. A token
/// straddling the stop keeps its full entry, while all later tokens are omitted.
#[cfg(test)]
pub(crate) fn content_entries(
    tokenizer: &ember_core::Tokenizer,
    out: &[u32],
    entries: &[TokenLogprob],
    content_start: usize,
    content_end: usize,
) -> Result<Vec<TokenLogprob>> {
    content_entries_borrowed_with_visible(tokenizer, out, entries, content_start, content_end, None)
        .map(std::borrow::Cow::into_owned)
}

/// Zero-clone variant of [`content_entries`] that borrows a contiguous slice of
/// `entries` directly (`Cow::Borrowed`) whenever the selected answer span has
/// no interior special tokens, avoids cloning discarded pre-answer (reasoning)
/// entries, and reuses an already-finalized [`crate::serve::IncrementalVisibleText`]
/// when its per-token `ends` index is present.
pub(crate) fn content_entries_borrowed_with_visible<'a>(
    tokenizer: &ember_core::Tokenizer,
    out: &[u32],
    entries: &'a [TokenLogprob],
    content_start: usize,
    content_end: usize,
    predecoded: Option<&crate::serve::IncrementalVisibleText>,
) -> Result<std::borrow::Cow<'a, [TokenLogprob]>> {
    if entries.len() != out.len() {
        return Err(LogprobHttpError::invalid_output(format!(
            "published {} tokens but the transcript has {} logprob positions",
            out.len(),
            entries.len()
        ))
        .into());
    }
    if content_start >= content_end {
        return Ok(std::borrow::Cow::Borrowed(&[]));
    }
    // Reuse the caller's finalized incremental decode when its per-token `ends`
    // vector was recorded; otherwise perform a single O(T) decode here.
    let owned_visible;
    let visible = match predecoded
        .filter(|v| v.finalized && v.pending.is_empty() && v.ends().len() == out.len())
    {
        Some(v) => v,
        None => {
            let mut decoded = crate::serve::IncrementalVisibleText::default();
            decoded.ingest(tokenizer, out, true)?;
            owned_visible = decoded;
            &owned_visible
        }
    };
    let full = visible.text();
    if content_end > full.len()
        || !full.is_char_boundary(content_start)
        || !full.is_char_boundary(content_end)
    {
        return Err(LogprobHttpError::invalid_output(
            "answer-content span is outside the decoded token stream",
        )
        .into());
    }

    // Group tokens by visible-text progress: a byte-fallback or mid-character
    // token publishes no text on its own and must travel with the token that
    // completes the character, exactly as the SSE projection does. Special
    // tokens publish nothing and never acquire an entry.
    let ends = visible.ends();
    let last = out.len().saturating_sub(1);
    let mut selected_range: Option<std::ops::Range<usize>> = None;
    let mut selected_owned: Vec<TokenLogprob> = Vec::new();
    let mut pending_start = 0usize;
    let mut previous_len = 0usize;
    for (at, &end_len) in ends.iter().enumerate().take(out.len()) {
        // During generation a trailing replacement character is held back. At
        // the final token it is real output and must retain its token entry.
        let current_len = if at < last { end_len } else { full.len() };
        if current_len > previous_len {
            if current_len > content_start && previous_len < content_end {
                for idx in pending_start..=at {
                    if !tokenizer.is_special(out[idx]) {
                        if selected_owned.is_empty() {
                            match &mut selected_range {
                                None => selected_range = Some(idx..idx + 1),
                                Some(range) if range.end == idx => range.end = idx + 1,
                                Some(range) => {
                                    let existing = range.clone();
                                    selected_owned
                                        .reserve(out.len().saturating_sub(existing.start));
                                    selected_owned.extend_from_slice(&entries[existing]);
                                    selected_owned.push(entries[idx].clone());
                                    selected_range = None;
                                }
                            }
                        } else {
                            selected_owned.push(entries[idx].clone());
                        }
                    }
                }
            }
            pending_start = at + 1;
        }
        previous_len = current_len;
        if current_len >= content_end {
            break;
        }
    }
    let selected: std::borrow::Cow<'a, [TokenLogprob]> = if !selected_owned.is_empty() {
        std::borrow::Cow::Owned(selected_owned)
    } else if let Some(range) = selected_range {
        std::borrow::Cow::Borrowed(&entries[range])
    } else {
        std::borrow::Cow::Borrowed(&[])
    };
    ensure_finite(&selected)?;
    Ok(selected)
}

/// An operator-specified raw-logit window dumped after every sampling launch.
///
/// `EMBER_SERVE_LOGITS_DUMP=<va>:<len>` names the terminal reduction node's first
/// argument, resolved from the package's decrypted graph (`ember map`) rather
/// than hardcoded here. `EMBER_SERVE_LOGITS_DUMP_FILE=<path>` appends each
/// `LDump[n] ... data=<hex>` line to a file for `tools/logprobs-accept.py`;
/// without it the line goes to stdout. Every dump also prints the protocol's
/// provenance object (path, sha256 of the bytes, byte size and dump index), so
/// no numerical receipt can cite an unpinned window.
pub(crate) struct LogitsDump {
    /// One or more `(address, length)` windows. The single-window env form is
    /// the production logits dump; a comma-separated list is the probe form
    /// used to capture a step's state/KV without a blanket device dump.
    ///
    /// An address may be absolute (`0x...`) or symbolic (`@<name>:<off>`), in
    /// which case `<name>` is a plan allocation or scheduler buffer and the
    /// window follows that object on every rank. A same-process TP world maps
    /// each rank's allocations at a different VA, so symbolic windows are the
    /// only portable form for a four-rank dump.
    windows: Vec<(DumpAddress, usize)>,
    file: Option<std::path::PathBuf>,
    launch: u64,
    /// Split one `EMBER_SERVE_LOGITS_DUMP_FILE` into one file per rank
    /// (`<name>.rank<N>`). A same-process TP world runs every rank in a
    /// thread, so the probe needs the rank in the path to pair the dumps.
    ranked: bool,
}

/// A dump window address: absolute, or a plan object plus offset.
#[derive(Clone, Debug, PartialEq, Eq)]
enum DumpAddress {
    Absolute(u64),
    Named { name: String, offset: u64 },
}

impl DumpAddress {
    fn parse(address: &str) -> anyhow::Result<Self> {
        if let Some(rest) = address.trim().strip_prefix('@') {
            let (name, offset) = rest.rsplit_once(':').ok_or_else(|| {
                anyhow::anyhow!("@<name>:<offset> wants a colon, got {address:?}")
            })?;
            if name.is_empty() {
                anyhow::bail!("@<name>:<offset> wants a name, got {address:?}");
            }
            let offset = u64::from_str_radix(offset.trim().trim_start_matches("0x"), 16)
                .map_err(|_| anyhow::anyhow!("bad symbolic offset {offset:?}"))?;
            return Ok(Self::Named {
                name: name.to_string(),
                offset,
            });
        }
        let va =
            u64::from_str_radix(address.trim().trim_start_matches("0x"), 16).map_err(|_| {
                anyhow::anyhow!("EMBER_SERVE_LOGITS_DUMP has a bad address {address:?}")
            })?;
        Ok(Self::Absolute(va))
    }

    /// Resolve a symbolic address against the rank's plan. Allocation names
    /// win; a scheduler buffer resolves through its device allocation and its
    /// own offset, so `@state_pool:0` and `@continuations:0` name the same
    /// word.
    fn resolve(&self, session: &Session) -> anyhow::Result<u64> {
        let (name, offset) = match self {
            Self::Absolute(va) => return Ok(*va),
            Self::Named { name, offset } => (name.as_str(), *offset),
        };
        if let Some(a) = session.plan.allocations.iter().find(|a| a.name == name) {
            return Ok(a.va.saturating_add(offset));
        }
        if let Some(b) = session.plan.buffers.iter().find(|b| b.name == name) {
            let device = b
                .device
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("dump window @{name}: plan buffer has no device"))?;
            let a = session
                .plan
                .allocations
                .iter()
                .find(|a| a.name == device)
                .ok_or_else(|| anyhow::anyhow!("dump window @{name}: unknown device {device}"))?;
            return Ok(a
                .va
                .saturating_add(b.offset.unwrap_or(0))
                .saturating_add(offset));
        }
        anyhow::bail!("dump window @{name}: no plan allocation or buffer with that name")
    }
}

/// Copy every resolved window after `drain` has waited for the producers that
/// can still write them.
///
/// The order is the receipt's correctness property, not an implementation
/// detail: the prefill Engram lookahead queues the next rung's HtoD on its own
/// `CU_STREAM_NON_BLOCKING` transfer stream while the current graph runs, so a
/// copy issued first can read rung k while a later window already holds rung
/// k+1. `drain` runs before the first copy and a failure copies nothing, so a
/// partial dump never mixes two rungs (`docs/566`). A CPU build has no CUDA
/// context, so the order is pinned with a recording copy instead.
fn read_windows_after_drain<D, C, T>(
    windows: &[(u64, usize)],
    drain: D,
    mut copy: C,
) -> Result<Vec<T>>
where
    D: FnOnce() -> Result<()>,
    C: FnMut(u64, usize) -> Result<T>,
{
    drain()?;
    windows
        .iter()
        .map(|(va, bytes)| copy(*va, *bytes))
        .collect()
}

impl LogitsDump {
    pub(crate) fn detect() -> anyhow::Result<Option<Self>> {
        let Ok(spec) = std::env::var("EMBER_SERVE_LOGITS_DUMP") else {
            return Ok(None);
        };
        let spec = spec.trim();
        if spec.is_empty() {
            return Ok(None);
        }
        let mut windows = Vec::new();
        for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (address, length) = part.rsplit_once(':').ok_or_else(|| {
                anyhow::anyhow!("EMBER_SERVE_LOGITS_DUMP wants <va>:<len>, got {part:?}")
            })?;
            let address = DumpAddress::parse(address)?;
            let bytes = length.trim().parse::<usize>().map_err(|_| {
                anyhow::anyhow!("EMBER_SERVE_LOGITS_DUMP has a bad length {length:?}")
            })?;
            if bytes == 0 {
                anyhow::bail!("EMBER_SERVE_LOGITS_DUMP length must be nonzero");
            }
            windows.push((address, bytes));
        }
        let file = std::env::var("EMBER_SERVE_LOGITS_DUMP_FILE")
            .ok()
            .filter(|path| !path.trim().is_empty())
            .map(std::path::PathBuf::from);
        Ok(Some(Self {
            windows,
            file,
            launch: 0,
            ranked: std::env::var_os("EMBER_SERVE_LOGITS_DUMP_RANKED").is_some(),
        }))
    }

    /// Read every window after the caller's `stream_sync` and the Engram
    /// transfer drain, and record the exact bytes.
    ///
    /// The serving-stream sync is not enough for a window the prefill Engram
    /// lookahead stages: its HtoD runs on a per-table `CU_STREAM_NON_BLOCKING`
    /// transfer stream, so `copy_dtoh` on the legacy stream is unordered
    /// against it. `engram` is that delivery; its transfer streams are drained
    /// before the first copy (`docs/566`). Returns the provenance so a caller
    /// can attach it where useful.
    pub(crate) fn after_launch(
        &mut self,
        session: &Session,
        engram: Option<&crate::engram_delivery::MailboxDelivery>,
    ) -> anyhow::Result<crate::logprobs_serve::LogitsDumpProvenance> {
        self.launch += 1;
        let windows: Vec<(u64, usize)> = self
            .windows
            .iter()
            .map(|(address, bytes)| Ok((address.resolve(session)?, *bytes)))
            .collect::<anyhow::Result<_>>()?;
        let mut first: Option<Vec<u8>> = None;
        let lines = read_windows_after_drain(
            &windows,
            || match engram {
                Some(delivery) => delivery.sync_transfer_streams(),
                None => Ok(()),
            },
            |va, bytes| {
                let mut data = vec![0u8; bytes];
                session.readback().read(
                    crate::session::readback::Site::LogitsDump,
                    &mut data,
                    va,
                )?;
                if first.is_none() {
                    first = Some(data.clone());
                }
                Ok(crate::session::ldump_line(self.launch as usize, va, &data))
            },
        )?;
        let first = first.unwrap_or_default();
        let rank = session.rank_ctx.as_ref().map(|ctx| ctx.rank).unwrap_or(0);
        let file = self.file.as_ref().map(|path| {
            if self.ranked {
                let name = path
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "ldump.txt".to_string());
                path.with_file_name(format!("{name}.rank{rank}"))
            } else {
                path.clone()
            }
        });
        let path = file
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "<stdout>".to_string());
        let provenance =
            crate::logprobs_serve::LogitsDumpProvenance::from_bytes(path, &first, self.launch);
        if let Some(file) = &file {
            use std::io::Write;
            // The first dump of this boot truncates; later launches append.
            // A rerun into the same directory therefore never mixes windows
            // from a previous server with the new provenance.
            let mut options = std::fs::OpenOptions::new();
            options.create(true).write(true);
            if self.launch == 1 {
                options.truncate(true);
            } else {
                options.append(true);
            }
            let mut out = options.open(file)?;
            for line in &lines {
                writeln!(out, "{line}")?;
            }
        } else {
            for line in &lines {
                serve_out!("{line}");
            }
        }
        serve_err!("[ logits ] {}", provenance.value());
        Ok(provenance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::logprobs::{LogprobPlan, ResponseOptions};
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    fn geometry(selection: bool) -> LogprobGeometry {
        LogprobGeometry {
            frames: 2,
            lanes: 2,
            positions: 8,
            fields: if selection { 258 } else { 4 },
            top_k: 1,
            selection_ids: selection,
        }
    }

    fn request(selection: Vec<u32>) -> ChatLogprobRequest {
        ChatLogprobRequest {
            plan: LogprobPlan {
                top: 1,
                selection: !selection.is_empty(),
            },
            tokens_as_token_ids: true,
            logprob_token_ids: selection,
        }
    }

    #[test]
    fn staging_covers_every_slot_and_clears_unrequested_rows() {
        let requested = request(Vec::new());
        let lanes = [
            RequestedLane {
                lane: 0,
                slot: 0,
                generation: 1,
                sequence: Some(1),
                request: None,
                max_tokens: None,
            },
            RequestedLane {
                lane: 1,
                slot: 1,
                generation: 1,
                sequence: Some(1),
                request: Some(&requested),
                max_tokens: Some(8),
            },
        ];
        let staged = staging_bytes(&geometry(false), &lanes).unwrap();
        assert_eq!(staged.flags, vec![0, 1]);
        assert_eq!(staged.counts, None);

        let selected = request(vec![41, 42]);
        let lanes = [RequestedLane {
            lane: 0,
            slot: 1,
            generation: 1,
            sequence: Some(1),
            request: Some(&selected),
            max_tokens: Some(8),
        }];
        let staged = staging_bytes(&geometry(true), &lanes).unwrap();
        assert_eq!(staged.flags, vec![0, 1]);
        assert_eq!(staged.counts.as_deref(), Some(&[0, 2][..]));
        let ids = staged.ids.unwrap();
        assert_eq!(&ids[128..130], &[41, 42]);
        assert!(ids[..128].iter().all(|id| *id == 0));
        assert!(ids[130..].iter().all(|id| *id == 0));
    }

    #[test]
    fn eos_and_budget_cut_the_record_before_decoding() {
        let (tokens, stopped) = published_record_tokens(&[10, 11, 99, 12], &[99], Some(8));
        assert_eq!(tokens, vec![10, 11]);
        assert!(stopped);
        let (tokens, stopped) = published_record_tokens(&[10, 11, 12], &[99], Some(2));
        assert_eq!(tokens, vec![10, 11]);
        assert!(!stopped);
        let (tokens, stopped) = published_record_tokens(&[99, 10], &[99], Some(2));
        assert!(tokens.is_empty());
        assert!(stopped);
    }

    struct FakeRead {
        rows: BTreeMap<usize, LogprobRow>,
        table: Vec<u8>,
        frame: usize,
        log: RefCell<Vec<String>>,
    }

    fn row(tokens: &[u32], status: i64) -> LogprobRow {
        LogprobRow {
            tokens: tokens.to_vec(),
            status,
            generation: 1,
            sequence: 1,
        }
    }

    impl LogprobRead for FakeRead {
        fn row(
            &self,
            slot: usize,
            frame: usize,
            generation: i64,
            sequence: Option<i64>,
        ) -> Result<LogprobRow> {
            self.log.borrow_mut().push(format!(
                "row:{slot}:{frame}:{generation}:{}",
                sequence.map_or_else(|| "-".to_string(), |sequence| sequence.to_string())
            ));
            Ok(self.rows.get(&slot).cloned().unwrap_or_default())
        }

        fn frame(&self) -> Result<usize> {
            self.log.borrow_mut().push("frame".into());
            Ok(self.frame)
        }

        fn table(&self, bytes: usize) -> Result<Vec<u8>> {
            self.log.borrow_mut().push(format!("table:{bytes}"));
            Ok(self.table.clone())
        }
    }

    fn table_with(frame: usize, slot: usize, token: u32, geometry: &LogprobGeometry) -> Vec<u8> {
        let mut words = vec![0i32; geometry.table_bytes() / 4];
        let base = ((frame * geometry.lanes + slot) * geometry.positions) * geometry.fields;
        words[base] = token as i32;
        words[base + 1] = (-1.25f32).to_bits() as i32;
        words[base + 2] = 77;
        words[base + 3] = (-0.5f32).to_bits() as i32;
        words
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>()
    }

    /// Exact serve-hook order: after the caller's sync, the matching physical
    /// record is read before the frame and table. Frame 1/slot 1 proves this is
    /// not a base-row read. EOS and the later token never reach the decoder.
    #[test]
    fn serve_hook_reads_the_matching_record_then_live_logprob_frame() {
        let geometry = geometry(false);
        let requested = request(Vec::new());
        let reader = FakeRead {
            rows: BTreeMap::from([(1, row(&[42, 99, 100], 0))]),
            table: table_with(1, 1, 42, &geometry),
            // Deliberately not the staged frame: the reader must use the
            // launch's `Some(1)`, never the mutable device word.
            frame: 0,
            log: RefCell::new(vec!["sync".into()]),
        };
        let lanes = [RequestedLane {
            lane: 7,
            slot: 1,
            generation: 1,
            sequence: Some(1),
            request: Some(&requested),
            max_tokens: Some(8),
        }];
        let publication = read_launch(&reader, &geometry, 1000, &[99], Some(1), &lanes).unwrap();
        assert_eq!(
            reader.log.into_inner(),
            vec!["sync", "row:1:1:1:1", "table:512"]
        );
        assert_eq!(publication.len(), 1);
        assert_eq!(publication[0].lane, 7);
        assert_eq!(publication[0].recorded, vec![42, 99, 100]);
        assert_eq!(publication[0].tokens, vec![42]);
        assert!(publication[0].stopped);
        assert_eq!(publication[0].entries.len(), 1);
        assert_eq!(publication[0].entries[0].token, 42);
        assert_eq!(publication[0].entries[0].top, vec![(77, -0.5)]);
    }

    /// A row that belongs to a previous request in the same physical slot is
    /// not this lane's publication. Its tokens, status and logprob entries are
    /// dropped, and the table is not decoded. A row from another launch of the
    /// same request is likewise not this launch's.
    #[test]
    fn a_stale_generation_row_is_not_published_as_logprobs() {
        let geometry = geometry(false);
        let requested = request(Vec::new());
        let lanes = [RequestedLane {
            lane: 0,
            slot: 1,
            generation: 7,
            sequence: Some(9),
            request: Some(&requested),
            max_tokens: Some(8),
        }];

        // The previous tenant's row: generation 6, and even a failed status.
        let stale = FakeRead {
            rows: BTreeMap::from([(
                1,
                LogprobRow {
                    tokens: vec![42],
                    status: 3,
                    generation: 6,
                    sequence: 9,
                },
            )]),
            table: table_with(0, 1, 42, &geometry),
            frame: 0,
            log: RefCell::new(Vec::new()),
        };
        let publication = read_launch(&stale, &geometry, 1000, &[99], Some(0), &lanes).unwrap();
        assert!(publication[0].recorded.is_empty());
        assert!(publication[0].tokens.is_empty());
        assert!(publication[0].entries.is_empty());
        assert_eq!(stale.log.into_inner(), vec!["row:1:0:7:9"]);

        // Same request generation, but another launch wrote the row.
        let other_step = FakeRead {
            rows: BTreeMap::from([(
                1,
                LogprobRow {
                    tokens: vec![42],
                    status: 1,
                    generation: 7,
                    sequence: 8,
                },
            )]),
            table: table_with(0, 1, 42, &geometry),
            frame: 0,
            log: RefCell::new(Vec::new()),
        };
        let publication =
            read_launch(&other_step, &geometry, 1000, &[99], Some(0), &lanes).unwrap();
        assert!(publication[0].recorded.is_empty());
        assert!(publication[0].tokens.is_empty());
        assert!(publication[0].entries.is_empty());
        assert_eq!(other_step.log.into_inner(), vec!["row:1:0:7:9"]);
    }

    #[test]
    fn live_chosen_id_outside_the_signed_vocabulary_is_refused() {
        let geometry = geometry(false);
        let requested = request(Vec::new());
        let reader = FakeRead {
            rows: BTreeMap::from([(0, row(&[42], 0))]),
            table: table_with(0, 0, 42, &geometry),
            frame: 0,
            log: RefCell::new(Vec::new()),
        };
        let lanes = [RequestedLane {
            lane: 0,
            slot: 0,
            generation: 1,
            sequence: Some(1),
            request: Some(&requested),
            max_tokens: Some(8),
        }];
        // The same live frame is accepted at a bound that contains 42 and
        // refused when the signed vocabulary ends before it.
        let accepted = read_launch(&reader, &geometry, 100, &[99], Some(0), &lanes)
            .expect("an in-vocabulary chosen id is decoded");
        assert_eq!(accepted[0].entries[0].token, 42);

        let error = read_launch(&reader, &geometry, 42, &[99], Some(0), &lanes)
            .expect_err("chosen id 42 is outside a 42-id vocabulary");
        let error = error
            .downcast_ref::<LogprobHttpError>()
            .expect("a typed output refusal");
        assert_eq!(error.code(), "invalid_logprob_output");
        assert!(error.message().contains("outside the package vocabulary"));
    }

    #[test]
    fn live_alternative_outside_the_signed_vocabulary_is_refused() {
        let geometry = geometry(false);
        let requested = request(Vec::new());
        // table_with stores chosen 42 and alternative 77.
        let reader = FakeRead {
            rows: BTreeMap::from([(0, row(&[42], 0))]),
            table: table_with(0, 0, 42, &geometry),
            frame: 0,
            log: RefCell::new(Vec::new()),
        };
        let lanes = [RequestedLane {
            lane: 0,
            slot: 0,
            generation: 1,
            sequence: Some(1),
            request: Some(&requested),
            max_tokens: Some(8),
        }];
        let accepted = read_launch(&reader, &geometry, 78, &[99], Some(0), &lanes)
            .expect("an in-vocabulary alternative is decoded");
        assert_eq!(accepted[0].entries[0].top, vec![(77, -0.5)]);

        let error = read_launch(&reader, &geometry, 77, &[99], Some(0), &lanes)
            .expect_err("alternative 77 is outside a 77-id vocabulary");
        let error = error
            .downcast_ref::<LogprobHttpError>()
            .expect("a typed output refusal");
        assert_eq!(error.code(), "invalid_logprob_output");
        assert!(error.message().contains("alternative 77"));
    }

    #[test]
    fn budget_zero_does_not_read_a_stale_table() {
        let geometry = geometry(false);
        let requested = request(Vec::new());
        let reader = FakeRead {
            rows: BTreeMap::from([(0, row(&[42], 0))]),
            table: Vec::new(),
            frame: 0,
            log: RefCell::new(Vec::new()),
        };
        let lanes = [RequestedLane {
            lane: 0,
            slot: 0,
            generation: 1,
            sequence: Some(1),
            request: Some(&requested),
            max_tokens: Some(0),
        }];
        let publication = read_launch(&reader, &geometry, 1000, &[99], Some(0), &lanes).unwrap();
        assert!(publication[0].tokens.is_empty());
        assert!(publication[0].entries.is_empty());
        assert_eq!(reader.log.into_inner(), vec!["row:0:0:1:1"]);
    }

    fn tokenizer() -> ember_core::Tokenizer {
        ember_core::Tokenizer::from_json(
            br#"{
              "version":"1.0",
              "added_tokens":[{"id":90,"content":"<special>","special":true}],
              "model":{"vocab":{"hel":1,"loSTOP":2,"tail":3,"thought":4,"</think>":5,"answer":6,"A":7,"B":8,"<0xC3>":9,"<0xA9>":10,"\n":11},"merges":[],"byte_fallback":true},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
        )
        .unwrap()
    }

    fn entries(ids: &[u32]) -> Vec<TokenLogprob> {
        ids.iter()
            .map(|&token| TokenLogprob {
                token,
                logprob: -1.0,
                top: Vec::new(),
            })
            .collect()
    }

    #[test]
    fn completed_content_excludes_reasoning_and_clips_at_the_straddling_token() {
        let tokenizer = tokenizer();
        let out = [4, 5, 1, 2, 3];
        let full = tokenizer.decode_visible(&out).unwrap();
        let answer_start = full.find("hel").unwrap();
        let answer_end = answer_start + "hello".len();
        let selected =
            content_entries(&tokenizer, &out, &entries(&out), answer_start, answer_end).unwrap();
        assert_eq!(
            selected.iter().map(|e| e.token).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(tokenizer.decode_visible(&[1, 2]).unwrap(), "helloSTOP");
    }

    #[test]
    fn completed_content_groups_split_utf8_and_keeps_final_replacement() {
        let tokenizer = tokenizer();
        let out = [9, 10];
        let selected = content_entries(&tokenizer, &out, &entries(&out), 0, "é".len()).unwrap();
        assert_eq!(
            selected.len(),
            2,
            "both byte tokens belong to the published character"
        );
        let out = [9];
        let selected = content_entries(&tokenizer, &out, &entries(&out), 0, "�".len()).unwrap();
        assert_eq!(selected.len(), 1);
    }

    #[test]
    fn stream_projection_waits_for_text_and_never_publishes_past_stop() {
        let tokenizer = tokenizer();
        let out = [90, 9];
        let mut stream = StreamLogprobs::default();
        stream
            .offer(&tokenizer, &out, &entries(&out), 0, None)
            .unwrap();
        assert!(stream.take_for_delta(false).is_empty());

        let out = [90, 9, 10];
        stream
            .offer(&tokenizer, &out, &entries(&out), 0, None)
            .unwrap();
        let published = stream.take_for_delta(true);
        assert_eq!(
            published.iter().map(|e| e.token).collect::<Vec<_>>(),
            vec![9, 10]
        );

        let out = [1, 2, 3];
        let mut stream = StreamLogprobs::default();
        stream
            .offer(&tokenizer, &out, &entries(&out), 0, Some(5))
            .unwrap();
        let published = stream.take_for_delta(true);
        assert_eq!(
            published.iter().map(|e| e.token).collect::<Vec<_>>(),
            vec![1, 2]
        );
        stream
            .offer(&tokenizer, &out, &entries(&out), 0, None)
            .unwrap();
        assert!(stream.take_for_delta(true).is_empty());
    }

    #[test]
    fn a_streamed_reasoning_prefix_gets_no_content_entries() {
        let tokenizer = tokenizer();
        let out = [4, 5, 6]; // "thought" + "</think>" + "answer"
        let entries = entries(&out);
        let mut stream = StreamLogprobs::default();
        let reasoning_expected = true;
        let mut started = !reasoning_expected;
        let mut sent = 0usize;
        for end in 1..=out.len() {
            let (content_start, marker_seen) =
                crate::serve::answer_content_state(&tokenizer, &out[..end]).unwrap();
            if reasoning_expected && !marker_seen {
                stream
                    .offer(&tokenizer, &out[..end], &entries[..end], 0, None)
                    .unwrap();
                continue;
            }
            if reasoning_expected && !started {
                stream.discard_before_answer();
                started = true;
                sent = content_start;
            }
            stream
                .offer(
                    &tokenizer,
                    &out[..end],
                    &entries[..end],
                    content_start,
                    None,
                )
                .unwrap();
            let text = tokenizer.decode_visible(&out[..end]).unwrap();
            let delta = text.len() > sent;
            sent = text.len();
            let published = stream.take_for_delta(delta);
            if end < out.len() {
                assert!(
                    published.is_empty(),
                    "no answer entry may be published before the answer token"
                );
            } else {
                assert_eq!(
                    published
                        .iter()
                        .map(|entry| entry.token)
                        .collect::<Vec<_>>(),
                    vec![6]
                );
            }
        }
        let full = tokenizer.decode_visible(&out).unwrap();
        let completed = content_entries(
            &tokenizer,
            &out,
            &entries,
            "thought</think>".len(),
            full.len(),
        )
        .unwrap();
        assert_eq!(
            completed
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            vec![6]
        );
    }

    /// Review 172's regression: an empty thinking body (`[</think>, answer]`,
    /// no thought text) is still a reasoning stream, so the marker is not
    /// answer content and the first answer entry starts after it.
    #[test]
    fn an_empty_reasoning_body_starts_the_answer_after_the_marker() {
        let tokenizer = tokenizer();
        let out = [5, 6]; // "</think>" + "answer", no thought text
        let entries = entries(&out);
        let marker = "</think>".len();
        let (start, seen) = crate::serve::answer_content_state(&tokenizer, &out[..1]).unwrap();
        assert_eq!((start, seen), (marker, true));

        let mut stream = StreamLogprobs::default();
        stream.discard_before_answer();
        stream
            .offer(&tokenizer, &out[..1], &entries[..1], start, None)
            .unwrap();
        assert!(
            stream.take_for_delta(true).is_empty(),
            "the close marker is not answer content"
        );
        stream
            .offer(&tokenizer, &out, &entries, start, None)
            .unwrap();
        assert_eq!(
            stream
                .take_for_delta(true)
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            vec![6]
        );

        let full = tokenizer.decode_visible(&out).unwrap();
        assert_eq!(full.len(), marker + "answer".len());
        let completed = content_entries(&tokenizer, &out, &entries, start, full.len()).unwrap();
        assert_eq!(
            completed
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            vec![6],
            "the completed projection agrees with the stream"
        );
    }

    #[test]
    fn a_stop_inside_already_published_text_closes_without_an_error() {
        let tokenizer = tokenizer();
        let out = [1, 2]; // "hel" + "loSTOP"
        let entries = entries(&out);
        let mut stream = StreamLogprobs::default();
        stream
            .offer(&tokenizer, &out[..1], &entries[..1], 0, None)
            .unwrap();
        assert_eq!(stream.take_for_delta(true).len(), 1);
        // The stop begins at byte 2, inside text already published as "hel".
        stream
            .offer(&tokenizer, &out, &entries, 0, Some(2))
            .expect("a split stop must not be an error");
        assert!(stream.is_closed());
        assert!(stream.take_pending().is_empty());
    }

    #[test]
    fn newlines_after_the_close_marker_are_not_answer_content() {
        let tokenizer = tokenizer();
        let out = [4, 5, 11, 6]; // thought, close marker, newline, answer
        let entries = entries(&out);
        let (content_start, marker_seen) =
            crate::serve::answer_content_state(&tokenizer, &out).unwrap();
        assert!(marker_seen);
        assert_eq!(content_start, "thought</think>\n".len());
        let mut stream = StreamLogprobs::default();
        stream
            .offer(&tokenizer, &out, &entries, content_start, None)
            .unwrap();
        assert_eq!(
            stream
                .take_for_delta(true)
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            vec![6],
            "the newline token belongs to the separator, not the answer"
        );
    }

    #[test]
    fn channel_reasoning_is_not_released_before_the_close_marker() {
        let tokenizer = ember_core::Tokenizer::from_json(
            br#"{
              "version":"1.0",
              "added_tokens":[
                {"id":91,"content":"<|channel>","special":true},
                {"id":92,"content":"<channel|>","special":true}
              ],
              "model":{"vocab":{"thought":4,"answer":6},"merges":[],"byte_fallback":false},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
        )
        .unwrap();
        let open = [91u32, 4];
        let (_, marker) = crate::serve::answer_content_state(&tokenizer, &open).unwrap();
        assert!(
            !marker,
            "an open channel without its close is still reasoning"
        );
        let closed = [91u32, 4, 92, 6];
        let (start, marker) = crate::serve::answer_content_state(&tokenizer, &closed).unwrap();
        assert!(marker);
        assert_eq!(start, "thought".len());
        let entries = entries(&closed);
        let mut stream = StreamLogprobs::default();
        stream
            .offer(&tokenizer, &closed, &entries, start, None)
            .unwrap();
        assert_eq!(
            stream
                .take_for_delta(true)
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            vec![6]
        );
    }

    #[test]
    fn a_held_stream_reprojects_with_the_final_stop_boundary() {
        let tokenizer = tokenizer();
        let out = [1, 2, 3]; // "hel" + "loSTOP" + "tail", stop starts at byte 5
        let entries = entries(&out);
        let mut stream = StreamLogprobs::default();
        // The reasoning gate holds the first token without a known boundary.
        stream
            .offer(&tokenizer, &out[..1], &entries[..1], 0, None)
            .unwrap();
        // The finish flush restarts with the real answer start and stop.
        stream.restart();
        stream
            .offer(&tokenizer, &out, &entries, 0, Some(5))
            .unwrap();
        assert_eq!(
            stream
                .take_pending()
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            vec![1, 2],
            "a stop inside the held prefix is honoured by the final projection"
        );
    }

    #[test]
    fn a_failed_completion_record_is_not_decoded() {
        let geometry = geometry(false);
        let requested = request(Vec::new());
        let reader = FakeRead {
            rows: BTreeMap::from([(0, row(&[42], 3))]),
            table: table_with(0, 0, 42, &geometry),
            frame: 0,
            log: RefCell::new(Vec::new()),
        };
        let lanes = [RequestedLane {
            lane: 0,
            slot: 0,
            generation: 1,
            sequence: Some(1),
            request: Some(&requested),
            max_tokens: Some(8),
        }];
        let error = read_launch(&reader, &geometry, 1000, &[99], Some(0), &lanes).unwrap_err();
        assert!(error.to_string().contains("failed launch"), "{error}");
        assert_eq!(reader.log.into_inner(), vec!["row:0:0:1:1"]);
    }

    #[test]
    fn staging_with_no_logprob_requests_uploads_zeroed_vectors() {
        let lanes = [
            RequestedLane {
                lane: 0,
                slot: 0,
                generation: 1,
                sequence: Some(1),
                request: None,
                max_tokens: None,
            },
            RequestedLane {
                lane: 1,
                slot: 1,
                generation: 1,
                sequence: Some(1),
                request: None,
                max_tokens: None,
            },
        ];
        let staged = staging_bytes(&geometry(false), &lanes).unwrap();
        assert_eq!(staged.flags, vec![0, 0]);
        let staged = staging_bytes(&geometry(true), &lanes).unwrap();
        assert_eq!(staged.counts.as_deref(), Some(&[0, 0][..]));
        assert!(staged.ids.unwrap().iter().all(|id| *id == 0));
    }

    #[test]
    fn stop_projection_keeps_a_straddling_token_and_drops_tokens_after_it() {
        let tokenizer = tokenizer();
        let out = [1, 2, 3]; // "hel" + "loSTOP" + "tail", stop starts at byte 5
        let entries = entries(&out);
        let mut stream = StreamLogprobs::default();
        stream
            .offer(&tokenizer, &out[..1], &entries[..1], 0, None)
            .unwrap();
        assert_eq!(stream.take_for_delta(true).len(), 1);
        stream
            .offer(&tokenizer, &out, &entries, 0, Some(5))
            .unwrap();
        let owed = stream.take_pending();
        assert_eq!(
            owed.iter().map(|entry| entry.token).collect::<Vec<_>>(),
            vec![2],
            "the straddling token is kept; the token that starts at the stop is not"
        );
        assert!(stream.is_closed());
        assert!(stream.take_pending().is_empty());

        // The completed projection agrees: token 1 exits the answer span before
        // it, token 2 straddles the end, token 3 starts at the end.
        let full = tokenizer.decode_visible(&out).unwrap();
        let completed = content_entries(&tokenizer, &out, &entries, 0, 5).unwrap();
        assert_eq!(
            completed
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(full.len(), 13);
    }

    #[test]
    fn a_final_held_back_token_is_owed_at_finish() {
        let tokenizer = tokenizer();
        let out = [9, 10]; // a split UTF-8 character: the first token is held back
        let entries = entries(&out);
        let mut stream = StreamLogprobs::default();
        stream
            .offer(&tokenizer, &out[..1], &entries[..1], 0, None)
            .unwrap();
        assert!(
            stream.take_for_delta(false).is_empty(),
            "the held-back byte token publishes no text yet"
        );
        stream.offer(&tokenizer, &out, &entries, 0, None).unwrap();
        // The handler's finish flush takes the pending group.
        assert_eq!(
            stream
                .take_pending()
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            vec![9, 10]
        );
    }

    #[test]
    fn stream_and_completed_projection_agree_on_the_same_transcript() {
        let tokenizer = tokenizer();
        let out = [1, 2, 3];
        let entries = entries(&out);
        let full = tokenizer.decode_visible(&out).unwrap();
        let completed = content_entries(&tokenizer, &out, &entries, 0, full.len()).unwrap();

        let mut stream = StreamLogprobs::default();
        let mut streamed = Vec::new();
        for end in 1..=out.len() {
            stream
                .offer(&tokenizer, &out[..end], &entries[..end], 0, None)
                .unwrap();
            let published = stream.take_for_delta(true);
            assert_eq!(published.len(), 1, "one text delta per token");
            streamed.extend(published);
        }
        assert_eq!(
            streamed.iter().map(|entry| entry.token).collect::<Vec<_>>(),
            completed
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            "streamed entries and the non-streaming content list describe the same tokens"
        );
        assert_eq!(streamed, completed);
    }

    #[test]
    fn dump_windows_accept_absolute_and_symbolic_addresses() {
        assert_eq!(
            DumpAddress::parse("0x8133ae00000").expect("absolute"),
            DumpAddress::Absolute(0x0813_3ae0_0000)
        );
        assert_eq!(
            DumpAddress::parse("@device-384:0").expect("symbolic"),
            DumpAddress::Named {
                name: "device-384".to_string(),
                offset: 0
            }
        );
        assert_eq!(
            DumpAddress::parse("@continuations:0x294000").expect("hex offset"),
            DumpAddress::Named {
                name: "continuations".to_string(),
                offset: 0x29_4000
            }
        );
        // A name may carry hyphens but the offset is the final colon field.
        assert_eq!(
            DumpAddress::parse("@cache.layer2.latent_page:0x1000").expect("dotted"),
            DumpAddress::Named {
                name: "cache.layer2.latent_page".to_string(),
                offset: 0x1000
            }
        );
        assert!(DumpAddress::parse("@device-384").is_err());
        assert!(DumpAddress::parse("@:0").is_err());
        assert!(DumpAddress::parse("@device-384:zz").is_err());
    }

    /// The row-identity dump must drain the Engram transfer streams before it
    /// copies the first window. The lookahead arms the next rung's HtoD on a
    /// `CU_STREAM_NON_BLOCKING` stream while the current graph runs, so a copy
    /// that runs first can capture two rungs (`docs/566`). A CPU build has no
    /// CUDA context, so the order the production helper imposes is pinned with
    /// a recording copy.
    #[test]
    fn the_dump_drains_the_engram_transfers_before_the_first_copy() {
        let windows = [(0x1000_u64, 4_usize), (0x2000, 2)];
        let order = std::cell::RefCell::new(Vec::new());
        let copied = read_windows_after_drain(
            &windows,
            || {
                order.borrow_mut().push("drain");
                Ok(())
            },
            |va, bytes| {
                order.borrow_mut().push(match va {
                    0x1000 => "copy weights",
                    _ => "copy hashes",
                });
                Ok(bytes)
            },
        )
        .expect("ordered copy");
        assert_eq!(copied, [4, 2]);
        assert_eq!(
            *order.borrow(),
            ["drain", "copy weights", "copy hashes"],
            "the transfer drain precedes the first and every later copy"
        );
    }

    /// A drain failure copies nothing: a partially ordered dump is a receipt
    /// that mixes two rungs, which is worse than no dump.
    #[test]
    fn a_failed_drain_copies_no_window() {
        let copied = std::cell::RefCell::new(0_usize);
        let error = read_windows_after_drain(
            &[(0x1000_u64, 4_usize)],
            || Err(anyhow::anyhow!("transfer stream did not drain")),
            |_, bytes| {
                *copied.borrow_mut() += 1;
                Ok(bytes)
            },
        )
        .expect_err("a failed drain must fail the dump");
        assert!(error.to_string().contains("did not drain"));
        assert_eq!(
            *copied.borrow(),
            0,
            "no window is copied after a failed drain"
        );
    }

    #[test]
    fn response_options_remain_available_through_the_live_request() {
        let requested = request(Vec::new());
        assert_eq!(
            requested.response_options(),
            ResponseOptions {
                top: 1,
                token_ids: true,
                selection: false
            }
        );
    }

    #[test]
    fn incremental_logprob_projections_match_prefix_decode_oracle() {
        let tok = tokenizer();
        // Mix normal ASCII, split UTF-8 (9, 10), special token (4), and a
        // trailing incomplete UTF-8 lead byte (9) so both mid-stream holdback
        // and final-token U+FFFD retention are exercised.
        let sequences: &[&[u32]] = &[
            &[1, 9, 10, 4, 2, 3, 9],
            &[9, 9, 10, 1, 4, 9, 10, 2],
            &[9],
            &[4, 1, 2, 3],
        ];
        for &out in sequences {
            let ents = entries(out);
            let full = tok.decode_visible(out).unwrap();
            let boundaries: Vec<usize> = (0..=full.len())
                .filter(|&i| full.is_char_boundary(i))
                .collect();
            for &start in &boundaries {
                for &end in &boundaries {
                    if start >= end {
                        assert!(content_entries(&tok, out, &ents, start, end)
                            .unwrap()
                            .is_empty());
                        continue;
                    }
                    // Reference O(T^2) prefix-decode oracle.
                    let mut oracle = Vec::new();
                    let mut pending = Vec::new();
                    let mut prev = 0usize;
                    for at in 0..out.len() {
                        if !tok.is_special(out[at]) {
                            pending.push(ents[at].clone());
                        }
                        let mut prefix = tok.decode_visible(&out[..=at]).unwrap();
                        if at + 1 < out.len() {
                            if let Some(whole) = prefix.strip_suffix('\u{FFFD}') {
                                prefix.truncate(whole.len());
                            }
                        }
                        let cur = prefix.len();
                        if cur > prev {
                            if cur > start && prev < end {
                                oracle.append(&mut pending);
                            } else {
                                pending.clear();
                            }
                        }
                        prev = cur;
                        if cur >= end {
                            break;
                        }
                    }
                    let fast = content_entries(&tok, out, &ents, start, end).unwrap();
                    assert_eq!(fast, oracle, "out={out:?} span={start}..{end}");
                }
            }

            // StreamLogprobs::offer stepping 1..=len, plus restart() reprojection.
            let mut stream = StreamLogprobs::default();
            let mut vis = crate::serve::IncrementalVisibleText::default();
            let mut stream_by_ends = StreamLogprobs::default();
            let mut streamed = Vec::new();
            let mut streamed_ends = Vec::new();
            for end in 1..=out.len() {
                vis.ingest(&tok, &out[..end], false).unwrap();
                stream
                    .offer(&tok, &out[..end], &ents[..end], 0, None)
                    .unwrap();
                stream_by_ends
                    .offer_ends(&tok, &out[..end], &ents[..end], 0, None, vis.ends())
                    .unwrap();
                streamed.extend(stream.take_for_delta(true));
                streamed_ends.extend(stream_by_ends.take_for_delta(true));
            }
            streamed.extend(stream.take_pending());
            streamed_ends.extend(stream_by_ends.take_pending());
            assert_eq!(streamed, streamed_ends, "offer vs offer_ends on {out:?}");

            stream.restart();
            stream.offer(&tok, out, &ents, 0, None).unwrap();
            let restarted = stream.take_pending();
            assert_eq!(restarted, streamed, "restart parity on {out:?}");
        }
    }

    #[test]
    fn frame_table_single_frame_read_matches_full_table_read_and_frame_bounds() {
        use std::cell::Cell;

        struct FullTableReader {
            rows: BTreeMap<usize, LogprobRow>,
            table: Vec<u8>,
            bytes_read: Cell<usize>,
        }
        impl LogprobRead for FullTableReader {
            fn row(
                &self,
                slot: usize,
                _frame: usize,
                _generation: i64,
                _sequence: Option<i64>,
            ) -> Result<LogprobRow> {
                Ok(self.rows.get(&slot).cloned().unwrap_or_default())
            }
            fn frame(&self) -> Result<usize> {
                Ok(0)
            }
            fn table(&self, bytes: usize) -> Result<Vec<u8>> {
                self.bytes_read.set(self.bytes_read.get() + bytes);
                Ok(self.table[..bytes].to_vec())
            }
        }

        struct SingleFrameReader {
            rows: BTreeMap<usize, LogprobRow>,
            table: Vec<u8>,
            bytes_read: Cell<usize>,
        }
        impl LogprobRead for SingleFrameReader {
            fn row(
                &self,
                slot: usize,
                _frame: usize,
                _generation: i64,
                _sequence: Option<i64>,
            ) -> Result<LogprobRow> {
                Ok(self.rows.get(&slot).cloned().unwrap_or_default())
            }
            fn frame(&self) -> Result<usize> {
                Ok(0)
            }
            fn table(&self, bytes: usize) -> Result<Vec<u8>> {
                self.bytes_read.set(self.bytes_read.get() + bytes);
                Ok(self.table[..bytes].to_vec())
            }
            fn frame_table(&self, geometry: &LogprobGeometry, frame: usize) -> Result<Vec<u8>> {
                if frame >= geometry.frames {
                    return Err(LogprobHttpError::invalid_output(
                        ember_core::Error::Execution(format!(
                            "generation logprob frame {frame} is outside a {}-frame table",
                            geometry.frames
                        ))
                        .to_string(),
                    )
                    .into());
                }
                let len = geometry.frame_bytes();
                let start = frame * len;
                self.bytes_read.set(self.bytes_read.get() + len);
                Ok(self.table[start..start + len].to_vec())
            }
        }

        let geometry = geometry(false);
        assert_eq!(geometry.frames, 2);
        let mut table = table_with(0, 0, 42, &geometry);
        let frame1 = table_with(1, 1, 55, &geometry);
        let half = geometry.frame_bytes();
        table[half..].copy_from_slice(&frame1[half..]);
        let req = request(Vec::new());

        for (frame, slot, token) in [(0usize, 0usize, 42u32), (1usize, 1usize, 55u32)] {
            let rows = BTreeMap::from([(slot, row(&[token], 0))]);
            let full = FullTableReader {
                rows: rows.clone(),
                table: table.clone(),
                bytes_read: Cell::new(0),
            };
            let single = SingleFrameReader {
                rows,
                table: table.clone(),
                bytes_read: Cell::new(0),
            };
            let lanes = [RequestedLane {
                lane: 0,
                slot,
                generation: 1,
                sequence: Some(1),
                request: Some(&req),
                max_tokens: Some(8),
            }];
            let want = read_launch(&full, &geometry, 1024, &[], Some(frame), &lanes).unwrap();
            let got = read_launch(&single, &geometry, 1024, &[], Some(frame), &lanes).unwrap();
            assert_eq!(got.len(), want.len(), "frame={frame} slot={slot}");
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.lane, w.lane);
                assert_eq!(g.recorded, w.recorded);
                assert_eq!(g.tokens, w.tokens);
                assert_eq!(g.stopped, w.stopped);
                assert_eq!(g.entries, w.entries);
            }
            assert_eq!(full.bytes_read.get(), geometry.table_bytes());
            assert_eq!(single.bytes_read.get(), geometry.frame_bytes());
        }

        // Out-of-bounds frame refusal text matches `frame_slice` verbatim.
        let rows = BTreeMap::from([(0usize, row(&[42], 0))]);
        let full = FullTableReader {
            rows: rows.clone(),
            table: table.clone(),
            bytes_read: Cell::new(0),
        };
        let single = SingleFrameReader {
            rows,
            table,
            bytes_read: Cell::new(0),
        };
        let lanes = [RequestedLane {
            lane: 0,
            slot: 0,
            generation: 1,
            sequence: Some(1),
            request: Some(&req),
            max_tokens: Some(8),
        }];
        let want_err = read_launch(&full, &geometry, 1024, &[], Some(2), &lanes)
            .unwrap_err()
            .to_string();
        let got_err = read_launch(&single, &geometry, 1024, &[], Some(2), &lanes)
            .unwrap_err()
            .to_string();
        assert_eq!(got_err, want_err);
    }

    #[test]
    fn shadow_elides_steady_state_and_tracks_all_transitions_exact() {
        let geom = LogprobGeometry {
            frames: 2,
            lanes: 4,
            positions: 8,
            fields: 258,
            top_k: 5,
            selection_ids: true,
        };
        let key = StageShadowKey {
            cuda_instance_id: 0xAA00_0001,
            flags_va: 0x10_0000,
            counts_va: Some(0x20_0000),
            ids_va: Some(0x30_0000),
            lanes: geom.lanes,
            selection_ids: geom.selection_ids,
        };
        let mut dev_flags = vec![-1i32; geom.lanes];
        let mut dev_counts = vec![-1i32; geom.lanes];
        let mut dev_ids = vec![-1i32; geom.lanes * MAX_LOGPROB_TOKEN_IDS];

        let apply_and_check = |lanes: &[RequestedLane<'_>],
                               dev_flags: &mut [i32],
                               dev_counts: &mut [i32],
                               dev_ids: &mut [i32]|
         -> Vec<LogprobBuffer> {
            let mut written = Vec::new();
            stage_requests_shadowed(key, &geom, lanes, false, |buf, vals| {
                written.push(buf);
                match buf {
                    LogprobBuffer::Flags => dev_flags.copy_from_slice(vals),
                    LogprobBuffer::Counts => dev_counts.copy_from_slice(vals),
                    LogprobBuffer::Ids => dev_ids.copy_from_slice(vals),
                }
                Ok(())
            })
            .unwrap();
            let oracle = staging_bytes(&geom, lanes).unwrap();
            assert_eq!(dev_flags, oracle.flags.as_slice());
            assert_eq!(dev_counts, oracle.counts.as_deref().unwrap());
            assert_eq!(dev_ids, oracle.ids.as_deref().unwrap());
            written
        };

        fn make_lane<'a>(slot: usize, req: Option<&'a ChatLogprobRequest>) -> RequestedLane<'a> {
            RequestedLane {
                lane: slot,
                slot,
                generation: 1,
                sequence: Some(1),
                request: req,
                max_tokens: Some(64),
            }
        }
        let top_only = request(Vec::new());
        let sel_a = request(vec![11, 22, 33]);
        let sel_b = request(vec![44, 55]);

        // 1. First launch (no logprobs): writes all 3 zeroed buffers.
        let none_lanes = [make_lane(0, None), make_lane(1, None)];
        assert_eq!(
            apply_and_check(&none_lanes, &mut dev_flags, &mut dev_counts, &mut dev_ids),
            vec![
                LogprobBuffer::Flags,
                LogprobBuffer::Counts,
                LogprobBuffer::Ids
            ]
        );
        // 2. Repeated no-logprobs launches: 0 writes!
        assert!(
            apply_and_check(&none_lanes, &mut dev_flags, &mut dev_counts, &mut dev_ids).is_empty()
        );

        // 3. Transition AllZero -> top_logprobs (empty selection): only `Flags` writes!
        let top_lanes = [make_lane(0, Some(&top_only)), make_lane(1, None)];
        assert_eq!(
            apply_and_check(&top_lanes, &mut dev_flags, &mut dev_counts, &mut dev_ids),
            vec![LogprobBuffer::Flags]
        );
        // 4. Repeated top_logprobs: 0 writes!
        assert!(
            apply_and_check(&top_lanes, &mut dev_flags, &mut dev_counts, &mut dev_ids).is_empty()
        );
        // 5. Transition top_logprobs -> AllZero: only `Flags` writes (`counts`/`ids` still zero)!
        assert_eq!(
            apply_and_check(&none_lanes, &mut dev_flags, &mut dev_counts, &mut dev_ids),
            vec![LogprobBuffer::Flags]
        );

        // 6. Transition AllZero -> explicit selection: all 3 write.
        let sel_lanes = [make_lane(0, Some(&sel_a)), make_lane(2, Some(&sel_b))];
        assert_eq!(
            apply_and_check(&sel_lanes, &mut dev_flags, &mut dev_counts, &mut dev_ids),
            vec![
                LogprobBuffer::Flags,
                LogprobBuffer::Counts,
                LogprobBuffer::Ids
            ]
        );
        // 7. Repeated identical explicit selection: 0 writes!
        assert!(
            apply_and_check(&sel_lanes, &mut dev_flags, &mut dev_counts, &mut dev_ids).is_empty()
        );

        // 8. Adding a top_only lane alongside unchanged explicit selection: ONLY `Flags` writes!
        let mixed_lanes = [
            make_lane(0, Some(&sel_a)),
            make_lane(1, Some(&top_only)),
            make_lane(2, Some(&sel_b)),
        ];
        assert_eq!(
            apply_and_check(&mixed_lanes, &mut dev_flags, &mut dev_counts, &mut dev_ids),
            vec![LogprobBuffer::Flags]
        );

        // 9. Returning to AllZero from explicit selection clears all 3 buffers.
        assert_eq!(
            apply_and_check(&none_lanes, &mut dev_flags, &mut dev_counts, &mut dev_ids),
            vec![
                LogprobBuffer::Flags,
                LogprobBuffer::Counts,
                LogprobBuffer::Ids
            ]
        );

        // 10. Duplicate-slot fallback (>1 entry targeting the same slot) stays exact.
        let dup_lanes = [make_lane(0, Some(&sel_a)), make_lane(0, Some(&top_only))];
        assert_eq!(
            apply_and_check(&dup_lanes, &mut dev_flags, &mut dev_counts, &mut dev_ids),
            vec![
                LogprobBuffer::Flags,
                LogprobBuffer::Counts,
                LogprobBuffer::Ids
            ]
        );
        assert!(
            apply_and_check(&dup_lanes, &mut dev_flags, &mut dev_counts, &mut dev_ids).is_empty()
        );

        // 11. Wide geometry (>64 lanes) bypasses 64-bit mask cleanly and still elides.
        let wide_geom = LogprobGeometry {
            frames: 2,
            lanes: 72,
            positions: 8,
            fields: 4,
            top_k: 5,
            selection_ids: false,
        };
        let wide_key = StageShadowKey {
            cuda_instance_id: 0xAA00_0002,
            flags_va: 0x40_0000,
            counts_va: None,
            ids_va: None,
            lanes: 72,
            selection_ids: false,
        };
        let wide_lanes = [make_lane(70, Some(&top_only))];
        let mut wide_dev = vec![-1i32; 72];
        let mut wide_writes = 0usize;
        stage_requests_shadowed(wide_key, &wide_geom, &wide_lanes, false, |_, vals| {
            wide_writes += 1;
            wide_dev.copy_from_slice(vals);
            Ok(())
        })
        .unwrap();
        assert_eq!(wide_writes, 1);
        assert_eq!(
            wide_dev,
            staging_bytes(&wide_geom, &wide_lanes).unwrap().flags
        );
        stage_requests_shadowed(wide_key, &wide_geom, &wide_lanes, false, |_, _| {
            wide_writes += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(wide_writes, 1);
    }

    #[test]
    fn shadow_isolates_cuda_instance_ids_invalidates_on_error_and_respects_bypass() {
        let geom = LogprobGeometry {
            frames: 2,
            lanes: 4,
            positions: 8,
            fields: 258,
            top_k: 5,
            selection_ids: true,
        };
        let key_ctx1 = StageShadowKey {
            cuda_instance_id: 0xBB00_0001,
            flags_va: 0x10_0000,
            counts_va: Some(0x20_0000),
            ids_va: Some(0x30_0000),
            lanes: geom.lanes,
            selection_ids: geom.selection_ids,
        };
        let key_ctx2 = StageShadowKey {
            cuda_instance_id: 0xBB00_0002,
            ..key_ctx1
        };
        let none_lanes: [RequestedLane<'_>; 0] = [];
        let req_sel = request(vec![7, 8]);
        let sel_lanes = [RequestedLane {
            lane: 0,
            slot: 0,
            generation: 1,
            sequence: Some(1),
            request: Some(&req_sel),
            max_tokens: Some(16),
        }];

        // 1. Recreated context at the exact same VAs must NOT inherit ctx1's shadow.
        let mut w1 = 0usize;
        stage_requests_shadowed(key_ctx1, &geom, &none_lanes, false, |_, _| {
            w1 += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(w1, 3);
        let mut w2 = 0usize;
        stage_requests_shadowed(key_ctx2, &geom, &none_lanes, false, |_, _| {
            w2 += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(w2, 3, "new CUDA instance id must upload fresh zero buffers");

        // 2. Partial write failure invalidates the shadow so the next call
        //    refreshes all 3 buffers unconditionally.
        let mut calls = 0usize;
        let err = stage_requests_shadowed(key_ctx1, &geom, &sel_lanes, false, |_, _| {
            calls += 1;
            if calls == 2 {
                anyhow::bail!("injected HtoD failure on counts");
            }
            Ok(())
        })
        .unwrap_err();
        assert!(err.to_string().contains("injected HtoD failure"));
        let mut retry_writes = Vec::new();
        stage_requests_shadowed(key_ctx1, &geom, &none_lanes, false, |buf, _| {
            retry_writes.push(buf);
            Ok(())
        })
        .unwrap();
        assert_eq!(
            retry_writes,
            vec![
                LogprobBuffer::Flags,
                LogprobBuffer::Counts,
                LogprobBuffer::Ids
            ]
        );

        // 3. `bypass = true` (`EMBER_STATE_WRITE`) clears any cached shadow and
        //    writes all buffers unconditionally.
        let mut bypass_writes = Vec::new();
        stage_requests_shadowed(key_ctx1, &geom, &none_lanes, true, |buf, _| {
            bypass_writes.push(buf);
            Ok(())
        })
        .unwrap();
        assert_eq!(
            bypass_writes,
            vec![
                LogprobBuffer::Flags,
                LogprobBuffer::Counts,
                LogprobBuffer::Ids
            ]
        );
        // Next non-bypass call must also refresh since bypass cleared the entry.
        let mut post_bypass = 0usize;
        stage_requests_shadowed(key_ctx1, &geom, &none_lanes, false, |_, _| {
            post_bypass += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(post_bypass, 3);

        // 4. Overlapping VA guard detects aliased or wrapping ranges.
        assert!(!buffers_overlap(
            &geom,
            0x10_0000,
            Some(0x20_0000),
            Some(0x30_0000)
        ));
        assert!(buffers_overlap(
            &geom,
            0x10_0000,
            Some(0x10_0008),
            Some(0x30_0000)
        ));
        assert!(buffers_overlap(
            &geom,
            u64::MAX - 4,
            Some(0x20_0000),
            Some(0x30_0000)
        ));
    }

    #[test]
    fn tls_shadow_cache_handles_tp4_concurrency_handoff_and_cross_thread_invalidation() {
        let geom = LogprobGeometry {
            frames: 2,
            lanes: 32,
            positions: 8,
            fields: 258,
            top_k: 5,
            selection_ids: true,
        };
        let top_only = request(Vec::new());
        let sel = request(vec![17, 29, 43]);

        // 1. 4 concurrent TP rank threads exercising lock-free TLS steady-state
        //    hits and mode transitions with independent `cuda_instance_id`s.
        std::thread::scope(|s| {
            for rank in 0..4u64 {
                let geom = &geom;
                let top_only = &top_only;
                let sel = &sel;
                s.spawn(move || {
                    let key = StageShadowKey {
                        cuda_instance_id: 0xCC00_0100 + rank,
                        flags_va: 0x10_0000,
                        counts_va: Some(0x20_0000),
                        ids_va: Some(0x30_0000),
                        lanes: geom.lanes,
                        selection_ids: geom.selection_ids,
                    };
                    let none_lanes: [RequestedLane<'_>; 0] = [];
                    let top_lanes = [RequestedLane {
                        lane: 0,
                        slot: 0,
                        generation: 1,
                        sequence: Some(1),
                        request: Some(top_only),
                        max_tokens: Some(32),
                    }];
                    let sel_lanes = [RequestedLane {
                        lane: 0,
                        slot: 3,
                        generation: 1,
                        sequence: Some(1),
                        request: Some(sel),
                        max_tokens: Some(32),
                    }];

                    let mut writes = 0usize;
                    for _ in 0..250 {
                        stage_requests_shadowed(key, geom, &none_lanes, false, |_, _| {
                            writes += 1;
                            Ok(())
                        })
                        .unwrap();
                    }
                    assert_eq!(
                        writes, 3,
                        "rank {rank}: AllZero steady state must upload once"
                    );

                    for _ in 0..250 {
                        stage_requests_shadowed(key, geom, &top_lanes, false, |_, _| {
                            writes += 1;
                            Ok(())
                        })
                        .unwrap();
                    }
                    assert_eq!(
                        writes, 4,
                        "rank {rank}: top_logprobs transition writes Flags once"
                    );

                    for _ in 0..250 {
                        stage_requests_shadowed(key, geom, &sel_lanes, false, |_, _| {
                            writes += 1;
                            Ok(())
                        })
                        .unwrap();
                    }
                    assert_eq!(
                        writes, 7,
                        "rank {rank}: explicit selection transition writes 3 buffers once"
                    );

                    for _ in 0..250 {
                        stage_requests_shadowed(key, geom, &none_lanes, false, |_, _| {
                            writes += 1;
                            Ok(())
                        })
                        .unwrap();
                    }
                    assert_eq!(
                        writes, 10,
                        "rank {rank}: clear to AllZero writes 3 buffers once"
                    );
                });
            }
        });

        // 2. Cross-thread handoff + invalidation: a bypass or state mutation on
        //    another thread must bump `SHADOW_EPOCH` and invalidate this thread's
        //    `LOCAL_SHADOW` entry before the next launch.
        let shared_key = StageShadowKey {
            cuda_instance_id: 0xCC00_0999,
            flags_va: 0x50_0000,
            counts_va: Some(0x60_0000),
            ids_va: Some(0x70_0000),
            lanes: geom.lanes,
            selection_ids: geom.selection_ids,
        };
        let none_lanes: [RequestedLane<'_>; 0] = [];
        let mut init_writes = 0usize;
        stage_requests_shadowed(shared_key, &geom, &none_lanes, false, |_, _| {
            init_writes += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(init_writes, 3);

        // Warm `LOCAL_SHADOW` on this thread via steady-state hit.
        stage_requests_shadowed(shared_key, &geom, &none_lanes, false, |_, _| {
            anyhow::bail!("unexpected write on warm steady-state hit")
        })
        .unwrap();

        // Another thread runs `bypass = true`, clearing the global shadow and
        // bumping `SHADOW_EPOCH`.
        let peer_geom = geom.clone();
        std::thread::spawn(move || {
            let mut peer_writes = 0usize;
            stage_requests_shadowed(shared_key, &peer_geom, &[], true, |_, _| {
                peer_writes += 1;
                Ok(())
            })
            .unwrap();
            assert_eq!(peer_writes, 3);
        })
        .join()
        .unwrap();

        // This thread MUST observe the cross-thread epoch bump and re-upload.
        let mut post_invalidation_writes = 0usize;
        stage_requests_shadowed(shared_key, &geom, &none_lanes, false, |_, _| {
            post_invalidation_writes += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            post_invalidation_writes, 3,
            "cross-thread invalidation must invalidate LOCAL_SHADOW"
        );
    }

    #[test]
    fn read_frame_table_into_reuses_thread_local_scratch_without_realloc() {
        use std::cell::Cell;

        struct ReusingReader {
            rows: BTreeMap<usize, LogprobRow>,
            table: Vec<u8>,
            last_ptr: Cell<usize>,
            last_cap: Cell<usize>,
            reused_count: Cell<usize>,
        }
        impl LogprobRead for ReusingReader {
            fn row(
                &self,
                slot: usize,
                _frame: usize,
                _generation: i64,
                _sequence: Option<i64>,
            ) -> Result<LogprobRow> {
                Ok(self.rows.get(&slot).cloned().unwrap_or_default())
            }
            fn frame(&self) -> Result<usize> {
                Ok(0)
            }
            fn table(&self, bytes: usize) -> Result<Vec<u8>> {
                Ok(self.table[..bytes].to_vec())
            }
            fn read_frame_table_into(
                &self,
                geometry: &LogprobGeometry,
                frame: usize,
                dst: &mut Vec<u8>,
            ) -> Result<()> {
                let len = geometry.frame_bytes();
                let start = frame * len;
                let prev_ptr = dst.as_ptr() as usize;
                let prev_cap = dst.capacity();
                if dst.len() != len {
                    dst.resize(len, 0);
                }
                dst[..len].copy_from_slice(&self.table[start..start + len]);
                let cur_ptr = dst.as_ptr() as usize;
                let cur_cap = dst.capacity();
                if self.last_ptr.get() != 0 && cur_ptr == prev_ptr && cur_cap == prev_cap {
                    self.reused_count.set(self.reused_count.get() + 1);
                }
                self.last_ptr.set(cur_ptr);
                self.last_cap.set(cur_cap);
                Ok(())
            }
        }

        let geom = geometry(false);
        let mut table = table_with(0, 0, 42, &geom);
        let frame1 = table_with(1, 1, 55, &geom);
        let half = geom.frame_bytes();
        table[half..].copy_from_slice(&frame1[half..]);
        let req = request(Vec::new());

        let reader = ReusingReader {
            rows: BTreeMap::from([(0, row(&[42], 0)), (1, row(&[55], 0))]),
            table,
            last_ptr: Cell::new(0),
            last_cap: Cell::new(0),
            reused_count: Cell::new(0),
        };
        for step in 0..8usize {
            let frame = step & 1;
            let slot = frame;
            let expected_tok = if frame == 0 { 42 } else { 55 };
            let lanes = [RequestedLane {
                lane: 0,
                slot,
                generation: 1,
                sequence: Some(1),
                request: Some(&req),
                max_tokens: Some(8),
            }];
            let pubs = read_launch(&reader, &geom, 1024, &[], Some(frame), &lanes).unwrap();
            assert_eq!(pubs.len(), 1);
            assert_eq!(pubs[0].tokens, vec![expected_tok]);
            assert_eq!(pubs[0].entries.len(), 1);
            assert_eq!(pubs[0].entries[0].token, expected_tok);
        }
        assert_eq!(
            reader.reused_count.get(),
            7,
            "FRAME_TABLE_SCRATCH must be reused in-place on every subsequent launch"
        );
    }

    #[test]
    fn shadowed_fast_mask_covers_512_lanes_with_exact_hits_and_transitions() {
        let mut geom = geometry(true);
        geom.lanes = 512;
        let key = StageShadowKey {
            cuda_instance_id: 0xAA51_2001,
            flags_va: 0x80_0000,
            counts_va: Some(0x90_0000),
            ids_va: Some(0xA0_0000),
            lanes: geom.lanes,
            selection_ids: geom.selection_ids,
        };
        let req_plain = request(Vec::new());
        let req_sel = request(vec![11, 22, 33]);
        let req_sel_alt = request(vec![11, 22, 99]);

        let make_lanes = |slots: &[(usize, bool)]| -> Vec<RequestedLane<'_>> {
            slots
                .iter()
                .enumerate()
                .map(|(i, &(slot, with_sel))| RequestedLane {
                    lane: i,
                    slot,
                    generation: 1,
                    sequence: Some(1),
                    request: Some(if with_sel { &req_sel } else { &req_plain }),
                    max_tokens: Some(8),
                })
                .collect()
        };

        let active_slots = [
            (0, false),
            (63, true),
            (64, false),
            (128, true),
            (255, false),
            (256, true),
            (511, true),
        ];
        let lanes = make_lanes(&active_slots);

        let valid = validate_lanes(&geom, &lanes).unwrap();
        assert!(valid.fast_mask_valid);
        assert!(valid.any_requested);
        assert!(valid.any_selection_ids);

        let mut writes = 0usize;
        stage_requests_shadowed(key, &geom, &lanes, false, |_, _| {
            writes += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(writes, 3, "initial cold 512-lane stage writes all 3 tables");

        // Steady-state repeat hits the 512-bit fast shadow with zero device writes.
        for _ in 0..16 {
            stage_requests_shadowed(key, &geom, &lanes, false, |_, _| {
                anyhow::bail!("unexpected write on warm 512-lane steady hit")
            })
            .unwrap();
        }

        // Changing a single selection token id on slot 511 must miss and re-upload Ids.
        let mut mutated = lanes.clone();
        mutated[6].request = Some(&req_sel_alt);
        let mut mutated_writes = Vec::new();
        stage_requests_shadowed(key, &geom, &mutated, false, |buf, _| {
            mutated_writes.push(buf);
            Ok(())
        })
        .unwrap();
        assert_eq!(mutated_writes, vec![LogprobBuffer::Ids]);

        // Adding a lane at slot 510 (distinct bit in word 7) must miss and re-upload Flags.
        let mut added = mutated.clone();
        added.push(RequestedLane {
            lane: 7,
            slot: 510,
            generation: 1,
            sequence: Some(1),
            request: Some(&req_plain),
            max_tokens: Some(8),
        });
        let mut added_writes = Vec::new();
        stage_requests_shadowed(key, &geom, &added, false, |buf, _| {
            added_writes.push(buf);
            Ok(())
        })
        .unwrap();
        assert_eq!(added_writes, vec![LogprobBuffer::Flags]);
    }

    #[test]
    fn content_entries_borrowed_matches_owned_and_borrows_contiguous_spans() {
        let tok = tokenizer();
        // Token 90 is special (`<special>`), 1="hel", 2="loSTOP", 3="tail",
        // 4="thought", 5="</think>", 9="<0xC3>", 10="<0xA9>" (split UTF-8 `é`).
        let contiguous_out = [4, 5, 1, 9, 10, 2, 3];
        let contiguous_entries: Vec<TokenLogprob> = contiguous_out
            .iter()
            .enumerate()
            .map(|(i, &token)| TokenLogprob {
                token,
                logprob: -0.1 * (i as f32 + 1.0),
                top: vec![(token, -0.1 * (i as f32 + 1.0)), (1, -1.5)],
            })
            .collect();
        let full = tok.decode_visible(&contiguous_out).unwrap();
        let start = full.find("hel").unwrap();
        let end = start + "helélo".len();

        let mut predecoded = crate::serve::IncrementalVisibleText::default();
        predecoded.ingest(&tok, &contiguous_out, true).unwrap();
        let mut unindexed = crate::serve::IncrementalVisibleText::default();
        unindexed.ingest(&tok, &contiguous_out, true).unwrap();
        unindexed.ends.clear();

        let expected =
            content_entries(&tok, &contiguous_out, &contiguous_entries, start, end).unwrap();
        for pre in [None, Some(&predecoded), Some(&unindexed)] {
            let borrowed = content_entries_borrowed_with_visible(
                &tok,
                &contiguous_out,
                &contiguous_entries,
                start,
                end,
                pre,
            )
            .unwrap();
            assert!(
                matches!(borrowed, std::borrow::Cow::Borrowed(_)),
                "contiguous span must borrow without cloning TokenLogprob entries"
            );
            assert_eq!(borrowed.as_ref(), expected.as_slice());
        }

        // An interior special token splits the span: must fall back to Owned with exact parity.
        let split_out = [1, 90, 2, 3];
        let split_entries = entries(&split_out);
        let split_full = tok.decode_visible(&split_out).unwrap();
        let expected_split =
            content_entries(&tok, &split_out, &split_entries, 0, split_full.len()).unwrap();
        let actual_split = content_entries_borrowed_with_visible(
            &tok,
            &split_out,
            &split_entries,
            0,
            split_full.len(),
            None,
        )
        .unwrap();
        assert!(matches!(actual_split, std::borrow::Cow::Owned(_)));
        assert_eq!(actual_split.as_ref(), expected_split.as_slice());

        // Leading special token followed by contiguous text still borrows cleanly.
        let lead_out = [90, 1, 2];
        let lead_entries = entries(&lead_out);
        let lead_full = tok.decode_visible(&lead_out).unwrap();
        let actual_lead = content_entries_borrowed_with_visible(
            &tok,
            &lead_out,
            &lead_entries,
            0,
            lead_full.len(),
            None,
        )
        .unwrap();
        assert!(matches!(actual_lead, std::borrow::Cow::Borrowed(_)));
        assert_eq!(actual_lead.as_ref(), &lead_entries[1..]);
    }
}
