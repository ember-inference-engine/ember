//! The one device-to-host read the serving path takes.
//!
//! Every byte the host reads back from the device while `ember serve` runs is
//! copied here, at a named [`Site`]. The copy lands in a page-locked staging
//! arena the host pre-filled with a sentinel, so the DMA writes the arena
//! directly and there is no driver staging buffer in between. Under PCIe relaxed ordering (see
//! `settle`) the copy's completion can be observed before all of its data has
//! landed. A word that has not landed then still holds this copy's sentinel,
//! not the previous copy's bytes, and the read copies again.
//!
//! A site whose bytes carry no in-band witness (a frame index, a pending
//! token, a hash mailbox, a status word) is read as [`Witness::Agree`]: two
//! consecutive landed copies must agree byte for byte. A site whose rows carry
//! their own generation and submission sequence, or whose bytes are a bulk
//! page with no stale source once the destination is pinned, is read as
//! [`Witness::Landed`]. The caller's `settle_read` predicates stay the
//! semantic check above this one.
//!
//! Copies are bounded by [`RECOPY_LIMIT`]. A read that needed more than its
//! minimum copies logs one `[readback] site=<site> layer=copy …` line. A read
//! that never settles returns [`Unsettled`] instead of the unlanded bytes.
//!
//! The crate's `clippy.toml` disallows the raw `Cuda::copy_dtoh*` methods
//! everywhere else, so a new raw read fails `cargo clippy -D warnings`.
//!
//! [`fault`] is the CPU test double: it replaces a chosen copy at a chosen
//! site with zeros, with the previous copy's bytes, or with nothing landed.
use super::RECOPY_LIMIT;
use anyhow::Result;
use ember_cuda::{Cuda, Pinned};
use std::sync::{Mutex, PoisonError};

pub(super) mod writer_stream;

/// Whether a copy needs a second copy to agree before it is used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Witness {
    /// One copy with every word landed. For rows that carry a generation and
    /// sequence the caller checks, and for bulk pages.
    Landed,
    /// Two consecutive landed copies that agree byte for byte. For control
    /// words and data with nothing in-band to tell a stale copy from a fresh one.
    Agree,
}

macro_rules! sites {
    ($($variant:ident => $name:literal, $witness:ident;)+) => {
        /// Every device-to-host read the serving path takes, by reader.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub(crate) enum Site {
            $($variant,)+
        }

        impl Site {
            /// Every site, for the per-site fault tests.
            pub(crate) const ALL: &'static [Site] = &[$(Site::$variant,)+];

            /// The name a `[readback]` line uses.
            pub(crate) const fn name(self) -> &'static str {
                match self {
                    $(Site::$variant => $name,)+
                }
            }

            /// What a copy at this site has to show before it is used.
            pub(crate) const fn witness(self) -> Witness {
                match self {
                    $(Site::$variant => Witness::$witness,)+
                }
            }
        }
    };
}

sites! {
    // session.rs readers
    SchedulerWords => "scheduler-words", Agree;
    SchedulerBytes => "scheduler-bytes", Agree;
    FrameIndex => "frame-index", Agree;
    FeedbackFrame => "feedback-frame", Agree;
    CompletionTable => "completion-table", Landed;
    CompletionTableAsync => "completion-table-async", Landed;
    CompletionRow => "completion-row", Landed;
    CompletionHeader => "completion-header", Landed;
    RecordDump => "record-dump", Landed;
    PendingWord => "pending-word", Agree;
    PendingPage => "pending-page", Agree;
    PendingWords => "pending-words", Agree;
    PleHashes => "ple-hashes", Agree;
    // serve readers
    QueuedPendingWord => "queued-pending-word", Landed;
    DensePendingSnapshot => "dense-pending-snapshot", Agree;
    EngramHashes => "engram-hashes", Agree;
    TuningStatus => "tuning-status", Agree;
    ParkPlane => "park-plane", Landed;
    ParkStateRow => "park-state-row", Agree;
    // diagnostics reachable from serve
    VerifyMismatches => "verify-mismatches", Agree;
    RepeatLogits => "repeat-logits", Landed;
    LogitsDump => "logits-dump", Landed;
    GraphPeek => "graph-peek", Landed;
    Capture => "capture", Landed;
}

impl Site {
    #[cfg(test)]
    fn named(name: &str) -> Option<Site> {
        Site::ALL.iter().copied().find(|site| site.name() == name)
    }
}

/// The two sentinels a copy's staging half is pre-filled with, alternately.
/// Consecutive copies use different sentinels, so a word that holds the
/// current copy's sentinel and held the same value in the previous copy is
/// data, not an unlanded word.
const SENTINELS: [u32; 2] = [0xA5C3_5A3C, 0x3C5A_C3A5];

/// The largest piece one settled copy covers. A longer read (a parked KV
/// plane) is settled piece by piece through an arena of twice this.
const CHUNK: usize = 1 << 20;

/// The smallest synchronous staging arena allocated (`Staging`).
const MIN_ARENA: usize = 4096;

/// Minimum pinned arena size for stream read-ahead slots (`WaveAhead`),
/// covering full C64 feedback/pending/header frames on first allocation so
/// batch ramps avoid mid-serve `cuMemHostAlloc` global CUDA sync stalls.
const AHEAD_MIN_ARENA: usize = 64 << 10;

/// Byte alignment for each span's double-half slice inside a shared
/// read-ahead slab ([`Device::enqueue_ahead_batch`]).
pub(crate) const AHEAD_SLAB_ALIGN: usize = 64;

/// One span in a coalesced [`Device::enqueue_ahead_batch`] submission:
/// `(site, device_src, len, min_bytes)`.
pub(crate) type AheadBatchSpec = (Site, u64, usize, usize);

/// Target pinned arena byte size for an ahead read of `len` bytes with a
/// per-slot single-copy floor `min_bytes` (e.g. a table's full `frame_bytes()`).
pub(crate) fn ahead_arena_bytes(len: usize, min_bytes: usize) -> usize {
    let target_len = len.max(min_bytes.min(CHUNK));
    (2 * target_len).max(AHEAD_MIN_ARENA).next_power_of_two()
}

/// Compute per-span starting offsets and required pinned slab capacity for a
/// coalesced read-ahead batch.
///
/// Each eligible span (`1..=CHUNK`) reserves `2 * len` bytes (two alternating
/// `settle` halves) at a [`AHEAD_SLAB_ALIGN`]-aligned offset so every span's
/// read and recopy window is strictly disjoint. `min_bytes` acts as a per-span
/// single-copy floor when sizing the slab so batch ramps avoid mid-serve
/// `cuMemHostAlloc` global CUDA sync stalls.
pub(crate) fn ahead_batch_layout<const N: usize>(
    specs: &[Option<AheadBatchSpec>; N],
) -> ([Option<usize>; N], usize) {
    let mut offsets = [None; N];
    let mut cursor = 0usize;
    let mut floor_total = 0usize;
    let align_up =
        |n: usize| -> usize { n.saturating_add(AHEAD_SLAB_ALIGN - 1) & !(AHEAD_SLAB_ALIGN - 1) };
    for (i, spec) in specs.iter().enumerate() {
        let Some(&(_, _, len, min_bytes)) = spec.as_ref() else {
            continue;
        };
        if len == 0 || len > CHUNK {
            continue;
        }
        offsets[i] = Some(cursor);
        cursor = cursor.saturating_add(align_up(len.saturating_mul(2)));
        let floor_len = len.max(min_bytes.min(CHUNK));
        floor_total = floor_total.saturating_add(align_up(floor_len.saturating_mul(2)));
    }
    if cursor == 0 {
        return (offsets, 0);
    }
    let want = cursor.max(floor_total).max(AHEAD_MIN_ARENA);
    let cap = want.checked_next_power_of_two().unwrap_or(want);
    (offsets, cap)
}

/// A read whose copies never settled within [`RECOPY_LIMIT`].
#[derive(Debug, thiserror::Error)]
#[error(
    "readback at {} never settled: {copies} copies, {unlanded} unlanded word(s), \
     {disagreements} disagreement(s)",
    site.name()
)]
pub(crate) struct Unsettled {
    pub(crate) site: Site,
    pub(crate) copies: u32,
    pub(crate) unlanded: usize,
    pub(crate) disagreements: u32,
}

/// Whether a read fault is the completion-header row a restore validates.
///
/// Only an all-unlanded run is retried: a copy that landed another request's
/// bytes is a semantic refusal, and a disagreement means the row is changing
/// under the reader, so neither may be smoothed over.
fn completion_header_unlanded(error: &anyhow::Error, len: usize) -> bool {
    error.downcast_ref::<Unsettled>().is_some_and(|unsettled| {
        unsettled.site == Site::CompletionHeader
            && unsettled.unlanded > 0
            && unsettled.unlanded == len.div_ceil(4) * unsettled.copies as usize
            && unsettled.disagreements == 0
    })
}

/// One completion-header read, re-read once through `reread` when every copy
/// exhausted its staging sentinel.
///
/// A device-to-host copy that reports success while writing nothing leaves the
/// whole header in sentinel words (`c82801-C-2`, rank 1: 9 copies x 16 words,
/// 0 disagreements). The row is the launch's own and no other launch runs
/// before it is validated, so a second independent read is the same row; a
/// read that lands the row is usable, and the caller still validates its
/// generation/sequence/counters. `reread` binds this rank's context, so a
/// thread whose current context drifted from the rank cannot repeat the empty
/// copy. The retry is bounded to one and never relaxes the sentinel check.
pub(crate) fn read_completion_header(
    dst: &mut [u8],
    mut read: impl FnMut(&mut [u8]) -> Result<()>,
    mut reread: impl FnMut(&mut [u8]) -> Result<()>,
) -> Result<()> {
    match read(dst) {
        Err(error) if completion_header_unlanded(&error, dst.len()) => {
            serve_err!("[readback] site=completion-header layer=copy action=retry reason=unlanded");
            reread(dst)
        }
        other => other,
    }
}

/// A planned restore that exhausted its synchronous copies with wholly or
/// partly unlanded words can still read its own row on the writer stream
/// before any suffix runs. Never retry other sites or transport errors.
pub(crate) fn read_mtp_restore_header(
    dst: &mut [u8],
    read: impl FnOnce(&mut [u8]) -> Result<()>,
    reread: impl FnOnce(&mut [u8]) -> Result<()>,
) -> Result<()> {
    match read(dst) {
        Err(error) if diagnose::completion_unlanded(&error) => {
            serve_err!("[readback] site=completion-header layer=copy action=retry via=writer-stream reason={error:#}");
            match reread(dst) {
                Err(unavailable) if unavailable.is::<writer_stream::Unavailable>() => {
                    Err(error.context(unavailable))
                }
                other => other,
            }
        }
        other => other,
    }
}

/// Read a staged completion-header row (`frame`, `slot`) keeping both initial
/// fallback copies and recopies stream-ordered on `stream` (`Via::Stream` when
/// `stream != 0`), avoiding legacy stream-0 `cuMemcpyDtoH_v2` against
/// non-blocking producer streams.
///
/// If the guarded copies still exhaust with wholly or partly unlanded sentinel
/// words (`diagnose::completion_unlanded`, e.g. `114/144` or `144/144` with
/// `disagreements == 0`), take at most one bounded independent fresh-`Pinned`
/// copy on `stream` (`writer_stream::recover_header`), gated by
/// `allow_recovery` and per-rank [`writer_stream::RecoverySlot`]. Never
/// relaxes sentinel or semantic validation.
pub(crate) fn read_record_header_on_stream_or_ahead(
    s: &crate::Session,
    frame: usize,
    slot: i64,
    rank: usize,
    stream: u64,
    allow_recovery: &std::cell::Cell<bool>,
    mut ahead: Option<(Ahead, &mut Option<Pinned>)>,
) -> Result<ember_core::completion::RecordHeader> {
    super::read_record_header_with(s, Some(frame), slot, |va, dst| {
        if stream == 0 {
            return read_completion_header(
                dst,
                |dst| {
                    s.readback()
                        .read_or_ahead(Site::CompletionHeader, ahead.take(), dst, va)
                },
                |dst| {
                    s.readback().read_in_context(
                        Site::CompletionHeader,
                        s.cuda.context_handle(),
                        dst,
                        va,
                    )
                },
            );
        }
        let first = s.readback().read_on_or_ahead(
            Site::CompletionHeader,
            Some(stream),
            ahead.take(),
            dst,
            va,
        );
        if first.is_ok() || !allow_recovery.get() {
            return first;
        }
        let Some(permit) = writer_stream::RecoverySlot::claim(rank) else {
            return first;
        };
        read_mtp_restore_header(
            dst,
            |_| first,
            |dst| {
                allow_recovery.set(false);
                writer_stream::recover_header(s, permit, stream, va, dst)
            },
        )
    })
}

pub(crate) const RESTORE_HEADER_SENTINEL: u32 = 0x5A11_EDC0;

/// The independent copy has no preceding half: any remaining sentinel word
/// refuses the entire header, including when only half of an i64 is missing.
pub(crate) fn copy_landed_restore_header(dst: &mut [u8], fresh: &[u8]) -> Result<()> {
    anyhow::ensure!(
        dst.len() == fresh.len(),
        "restore header copy length mismatch"
    );
    if has_unlanded_word(fresh, &RESTORE_HEADER_SENTINEL.to_le_bytes()) {
        let unlanded = unlanded_words(fresh, &RESTORE_HEADER_SENTINEL.to_le_bytes(), None);
        return Err(Unsettled {
            site: Site::CompletionHeader,
            copies: 1,
            unlanded,
            disagreements: 0,
        }
        .into());
    }
    dst.copy_from_slice(fresh);
    Ok(())
}

/// The page-locked arena reads are staged through, grown on demand and reused.
/// A `Mutex` so a capture sink shared across rank threads can own one too.
#[derive(Default)]
pub(crate) struct Staging(Mutex<Option<Pinned>>);

/// The arena a read of `len` bytes needs when the current one holds `current`
/// bytes: `None` when it fits, else the length to allocate. A growth is a
/// `cuMemHostAlloc` and the replaced arena's `cuMemFreeHost`, both on the
/// serving thread; it happens on a read longer than any before it, so a
/// boot's first wave meets it and a later wave does not.
pub(crate) fn arena_growth(current: Option<usize>, len: usize) -> Option<usize> {
    let want = (2 * len.min(CHUNK)).max(MIN_ARENA);
    current
        .is_none_or(|have| have < want)
        .then(|| want.next_power_of_two())
}

/// A device to read from and the arena to stage through.
#[derive(Clone, Copy)]
pub(crate) struct Device<'a> {
    cuda: &'a Cuda,
    staging: &'a Staging,
}

#[derive(Clone, Copy)]
enum Via {
    Sync,
    Stream(u64),
    Context(u64),
}

impl crate::Session {
    /// This session's device and staging arena.
    pub(crate) fn readback(&self) -> Device<'_> {
        Device::new(&self.cuda, &self.readback)
    }
}

impl<'a> Device<'a> {
    pub(crate) fn new(cuda: &'a Cuda, staging: &'a Staging) -> Self {
        Device { cuda, staging }
    }

    /// Copy `dst.len()` bytes from `src` with the synchronous copy.
    pub(crate) fn read(self, site: Site, dst: &mut [u8], src: u64) -> Result<()> {
        self.read_via(site, Via::Sync, dst, src)
    }

    /// Copy on `side` and wait for that stream alone (`Cuda::copy_dtoh_on`),
    /// or with the synchronous copy when `side` is `None`.
    pub(crate) fn read_on(
        self,
        site: Site,
        side: Option<u64>,
        dst: &mut [u8],
        src: u64,
    ) -> Result<()> {
        let via = side.map_or(Via::Sync, Via::Stream);
        self.read_via(site, via, dst, src)
    }

    /// Copy from a peer context's device (the capture sink's peer read).
    pub(crate) fn read_in_context(
        self,
        site: Site,
        context: u64,
        dst: &mut [u8],
        src: u64,
    ) -> Result<()> {
        self.read_via(site, Via::Context(context), dst, src)
    }

    fn read_via(self, site: Site, via: Via, dst: &mut [u8], src: u64) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let mut arena = self
            .staging
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(len) = arena_growth(arena.as_ref().map(Pinned::len), dst.len()) {
            *arena = Some(Pinned::new(len)?);
        }
        for (index, piece) in dst.chunks_mut(CHUNK).enumerate() {
            let len = piece.len();
            let at = src + (index * CHUNK) as u64;
            let accepted = match via {
                Via::Stream(stream) => {
                    let mut ops = self.cuda;
                    settle_stream_with(&mut ops, site, stream, &mut arena, len, at)?
                }
                Via::Sync | Via::Context(_) => {
                    let Some(pinned) = arena.as_mut() else {
                        anyhow::bail!("the readback arena was not allocated");
                    };
                    let halves = &mut pinned.as_mut_slice()[..2 * len];
                    settle(site, halves, len, |slot| match via {
                        #[allow(clippy::disallowed_methods)] // the guarded primitive
                        Via::Sync => self.cuda.copy_dtoh(slot, at),
                        #[allow(clippy::disallowed_methods)] // the guarded primitive
                        Via::Context(context) => self.cuda.copy_dtoh_in_context(context, slot, at),
                        Via::Stream(_) => unreachable!(),
                    })?
                }
            };
            let Some(pinned) = arena.as_ref() else {
                anyhow::bail!("the readback arena was not allocated");
            };
            piece.copy_from_slice(&pinned.as_slice()[accepted..accepted + len]);
        }
        Ok(())
    }

    /// Enqueue an asynchronous copy into `dst`, a pinned buffer the caller
    /// pre-filled with its own sentinel and keeps until `stream` passes the
    /// copy. The caller reads it back through [`observe_async`] and settles
    /// it on that sentinel.
    pub(crate) fn enqueue_async(self, stream: u64, dst: &mut [u8], src: u64) -> Result<()> {
        #[allow(clippy::disallowed_methods)] // the guarded split-phase primitive
        self.cuda.copy_dtoh_async(stream, dst, src)
    }

    /// Enqueue `site`'s minimum copies of `len` bytes from `src` on `stream`,
    /// before the host waits on it: one for a [`Witness::Landed`] site, two
    /// for [`Witness::Agree`], each into its own half of `arena`, pre-filled
    /// with the sentinel [`settle`] gives that copy. The caller keeps `arena`
    /// untouched until `stream` has passed the copies, then settles them with
    /// [`Device::read_or_ahead`]. `None` for a read longer than one settled
    /// piece: the caller reads it with [`Device::read`].
    pub(crate) fn enqueue_ahead(
        self,
        site: Site,
        stream: u64,
        arena: &mut Option<Pinned>,
        src: u64,
        len: usize,
    ) -> Result<Option<Ahead>> {
        self.enqueue_ahead_with_min_bytes(site, stream, arena, src, len, 0)
    }

    /// [`Self::enqueue_ahead`] with a per-slot single-copy capacity floor
    /// `min_bytes` (e.g. a completion table's full `frame_bytes()`) so the
    /// slot's pinned arena allocates once at its full-batch size instead of
    /// triggering `cuMemHostAlloc` global CUDA syncs as concurrency ramps.
    pub(crate) fn enqueue_ahead_with_min_bytes(
        self,
        site: Site,
        stream: u64,
        arena: &mut Option<Pinned>,
        src: u64,
        len: usize,
        min_bytes: usize,
    ) -> Result<Option<Ahead>> {
        let mut ops = self.cuda;
        enqueue_ahead_with_min_bytes(&mut ops, site, stream, arena, src, len, min_bytes)
    }

    /// Enqueue up to `N` read-ahead spans into one shared pinned `slab` using
    /// at most two batched D2H submissions (`cuMemcpyBatchAsync_v2`) on
    /// `stream`: Pass 0 copies every active span's first half and Pass 1 copies
    /// every [`Witness::Agree`] span's second half in strict stream order
    /// behind Pass 0.
    pub(crate) fn enqueue_ahead_batch<const N: usize>(
        self,
        stream: u64,
        slab: &mut Option<Pinned>,
        specs: &[Option<AheadBatchSpec>; N],
    ) -> Result<[Option<Ahead>; N]> {
        let mut ops = self.cuda;
        enqueue_ahead_batch_with(&mut ops, stream, slab, specs)
    }
}

/// [`Device::enqueue_ahead_with_min_bytes`] generic over [`PinnedD2hOps`] so
/// CPU tests exercise the exact production sizing, sentinel pre-fill, and
/// witness-copy submission contract.
pub(crate) fn enqueue_ahead_with_min_bytes<D: PinnedD2hOps>(
    ops: &mut D,
    site: Site,
    stream: u64,
    arena: &mut Option<Pinned>,
    src: u64,
    len: usize,
    min_bytes: usize,
) -> Result<Option<Ahead>> {
    if len == 0 || len > CHUNK {
        return Ok(None);
    }
    let want = ahead_arena_bytes(len, min_bytes);
    if arena.as_ref().is_none_or(|arena| arena.len() < want) {
        *arena = Some(Pinned::new(want)?);
    }
    let Some(arena) = arena.as_mut() else {
        anyhow::bail!("the read-ahead arena was not allocated");
    };
    let halves = &mut arena.as_mut_slice()[..2 * len];
    for (half, slot) in halves
        .chunks_exact_mut(len)
        .take(witness_copies(site))
        .enumerate()
    {
        fill_with(slot, &SENTINELS[half].to_le_bytes());
        ops.copy_dtoh_async(stream, slot, src)?;
    }
    Ok(Some(Ahead {
        site,
        src,
        len,
        offset: 0,
    }))
}

/// Dedicated narrow-decode completion-header read-ahead slab.
///
/// Enqueues every ready owner lane's `Site::CompletionHeader` D2H copy into
/// one shared, 64-byte-aligned pinned slab (`>= 64 KiB`, holding up to 512
/// 64-byte headers in a single allocation) via `copy_dtoh_batch_async` behind
/// the narrow cohort graph launch and before its single `stream_sync`. Never
/// aliases `WaveAhead::transfer_header` or `LocalStateBurstArena`, and honors
/// `#563` by forgetting the slab if the graph sync fails or the guard drops
/// while DMA is still in flight.
#[derive(Default)]
pub(crate) struct NarrowHeaderAhead {
    slab: Option<Pinned>,
    aheads: Vec<(i64, Option<Ahead>)>,
    in_flight: bool,
    #[cfg(test)]
    leaked_arenas: usize,
    #[cfg(test)]
    slab_allocations: usize,
}

impl NarrowHeaderAhead {
    /// Enqueue one `Site::CompletionHeader` copy per supplied `(slot, span)`
    /// into the shared pinned slab via one batched D2H submission.
    ///
    /// Never returns `Err`: allocation or copy failure leaves lanes with `None`
    /// tokens so `read_record_header_on_stream_or_ahead` falls back unchanged
    /// while the caller still runs its single unconditional graph `stream_sync`.
    pub(crate) fn enqueue_with<D: PinnedD2hOps>(
        &mut self,
        ops: &mut D,
        stream: u64,
        spans: &[(i64, Option<(u64, usize)>)],
    ) -> usize {
        assert!(
            !self.in_flight,
            "narrow header ahead reused while in flight"
        );
        self.aheads.clear();
        let mut cursor = 0usize;
        let mut planned: Vec<(i64, Option<(u64, usize, usize)>)> = Vec::with_capacity(spans.len());
        for &(slot, span) in spans {
            if let Some((src, len)) = span {
                if len > 0 && len <= CHUNK {
                    if let Some(two_len) = len.checked_mul(2) {
                        let off = cursor;
                        if let Some(end) = off
                            .checked_add(two_len)
                            .and_then(|e| e.checked_add(AHEAD_SLAB_ALIGN - 1))
                        {
                            cursor = end & !(AHEAD_SLAB_ALIGN - 1);
                            planned.push((slot, Some((src, len, off))));
                            continue;
                        }
                    }
                }
            }
            planned.push((slot, None));
        }
        if cursor == 0 {
            return 0;
        }
        let Some(want) = cursor.max(AHEAD_MIN_ARENA).checked_next_power_of_two() else {
            return 0;
        };
        if self.slab.as_ref().is_none_or(|slab| slab.len() < want) {
            match Pinned::new(want) {
                Ok(pinned) => {
                    self.slab = Some(pinned);
                    #[cfg(test)]
                    {
                        self.slab_allocations += 1;
                    }
                }
                Err(_) => return 0,
            }
        }
        let Some(slab) = self.slab.as_mut() else {
            return 0;
        };
        let buf = slab.as_mut_slice();
        let mut copies: Vec<(usize, u64, usize)> = Vec::with_capacity(planned.len());
        for &(slot, entry) in &planned {
            if let Some((src, len, off)) = entry {
                debug_assert_eq!(witness_copies(Site::CompletionHeader), 1);
                fill_with(&mut buf[off..off + len], &SENTINELS[0].to_le_bytes());
                copies.push((off, src, len));
                self.aheads.push((
                    slot,
                    Some(Ahead {
                        site: Site::CompletionHeader,
                        src,
                        len,
                        offset: off,
                    }),
                ));
            } else {
                self.aheads.push((slot, None));
            }
        }
        if copies.is_empty() {
            self.aheads.clear();
            return 0;
        }
        if ops.copy_dtoh_batch_async(stream, buf, &copies).is_err() {
            // Conservative `#563`: partial batch submission may have queued DMA
            // into `slab`, so mark `in_flight = true` and clear tokens; the
            // caller's unconditional `stream_sync` + `passed(ok)` decides reuse
            // versus forget.
            self.in_flight = true;
            for (_, ahead) in &mut self.aheads {
                *ahead = None;
            }
            return 0;
        }
        self.in_flight = true;
        copies.len()
    }

    /// Record the outcome of the graph's single `stream_sync`.
    ///
    /// `synced == false` forgets the pinned slab (`#563`) and clears all tokens
    /// so unproven DMA targets are never freed or reused; `true` unlocks the
    /// landed tokens for `take_for_slot` and keeps the slab for later rounds.
    pub(crate) fn passed(&mut self, synced: bool) {
        if !self.in_flight {
            return;
        }
        self.in_flight = false;
        if !synced {
            if let Some(slab) = self.slab.take() {
                std::mem::forget(slab);
                #[cfg(test)]
                {
                    self.leaked_arenas += 1;
                }
            }
            for (_, ahead) in &mut self.aheads {
                *ahead = None;
            }
        }
    }

    /// Consume the synced read-ahead token for `slot` together with the shared
    /// pinned slab, returning `None` while `in_flight`, after a failed sync,
    /// for mapped/unrequested slots, or on a second call for the same slot.
    pub(crate) fn take_for_slot(&mut self, slot: i64) -> Option<(Ahead, &mut Option<Pinned>)> {
        if self.in_flight {
            return None;
        }
        let ai = self
            .aheads
            .iter()
            .position(|(s, a)| *s == slot && a.is_some())?;
        let ahead = self.aheads[ai].1.take()?;
        Some((ahead, &mut self.slab))
    }

    #[cfg(test)]
    pub(crate) fn leaked_arenas_for_test(&self) -> usize {
        self.leaked_arenas
    }

    #[cfg(test)]
    pub(crate) fn slab_allocations_for_test(&self) -> usize {
        self.slab_allocations
    }
}

impl Drop for NarrowHeaderAhead {
    fn drop(&mut self) {
        if self.in_flight {
            if let Some(slab) = self.slab.take() {
                std::mem::forget(slab);
            }
        }
    }
}

/// [`Device::enqueue_ahead_batch`] generic over [`PinnedD2hOps`] so CPU tests
/// exercise the exact same layout, sentinel pre-fill, and two-pass batch
/// submission contract as production CUDA runs.
pub(crate) fn enqueue_ahead_batch_with<D: PinnedD2hOps, const N: usize>(
    ops: &mut D,
    stream: u64,
    slab: &mut Option<Pinned>,
    specs: &[Option<AheadBatchSpec>; N],
) -> Result<[Option<Ahead>; N]> {
    let mut out: [Option<Ahead>; N] = std::array::from_fn(|_| None);
    let (offsets, want) = ahead_batch_layout(specs);
    if want == 0 {
        return Ok(out);
    }
    if slab.as_ref().is_none_or(|arena| arena.len() < want) {
        *slab = Some(Pinned::new(want)?);
    }
    let Some(arena) = slab.as_mut() else {
        anyhow::bail!("the read-ahead slab was not allocated");
    };
    let buf = arena.as_mut_slice();
    let mut pass0 = [(0usize, 0u64, 0usize); N];
    let mut pass0_len = 0usize;
    let mut pass1 = [(0usize, 0u64, 0usize); N];
    let mut pass1_len = 0usize;
    for i in 0..N {
        let (Some((site, src, len, _)), Some(offset)) = (specs[i], offsets[i]) else {
            continue;
        };
        fill_with(&mut buf[offset..offset + len], &SENTINELS[0].to_le_bytes());
        pass0[pass0_len] = (offset, src, len);
        pass0_len += 1;
        if witness_copies(site) > 1 {
            fill_with(
                &mut buf[offset + len..offset + 2 * len],
                &SENTINELS[1].to_le_bytes(),
            );
            pass1[pass1_len] = (offset + len, src, len);
            pass1_len += 1;
        }
        out[i] = Some(Ahead {
            site,
            src,
            len,
            offset,
        });
    }
    if pass0_len > 0 {
        ops.copy_dtoh_batch_async(stream, buf, &pass0[..pass0_len])?;
    }
    if pass1_len > 0 {
        ops.copy_dtoh_batch_async(stream, buf, &pass1[..pass1_len])?;
    }
    Ok(out)
}

/// Settle pre-enqueued copies in `arena_slot` starting at byte offset `0`.
#[cfg(test)]
pub(crate) fn settle_ahead_slot(
    site: Site,
    arena_slot: &mut Option<Pinned>,
    len: usize,
    recopy: impl FnMut(&mut [u8]) -> Result<()>,
) -> Result<usize> {
    settle_ahead_slot_at(site, arena_slot, 0, len, recopy)
}

/// Settle pre-enqueued copies at `offset..offset + 2 * len` inside `arena_slot`,
/// returning the accepted half's absolute byte offset inside the arena. Detaches
/// and forgets the pinned allocation if a recopy fails mid-flight so no caller
/// (even one that discards the error) can free or reuse an unproven DMA target
/// (#563).
pub(crate) fn settle_ahead_slot_at(
    site: Site,
    arena_slot: &mut Option<Pinned>,
    offset: usize,
    len: usize,
    mut recopy: impl FnMut(&mut [u8]) -> Result<()>,
) -> Result<usize> {
    let mut recopied = false;
    let settled = {
        let arena = arena_slot
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("the read-ahead arena was not allocated"))?;
        let end = offset
            .checked_add(len.saturating_mul(2))
            .ok_or_else(|| anyhow::anyhow!("read-ahead arena slice overflow"))?;
        anyhow::ensure!(
            arena.len() >= end,
            "read-ahead arena too small: need {end} B, have {} B",
            arena.len()
        );
        let halves = &mut arena.as_mut_slice()[offset..end];
        let ready = u32::try_from(witness_copies(site)).unwrap_or(u32::MAX);
        settle_from(site, halves, len, ready, |slot| {
            recopied = true;
            recopy(slot)
        })
        .map(|accepted| offset + accepted)
    };
    match settled {
        Ok(accepted) => Ok(accepted),
        Err(error) => {
            if recopied {
                if let Some(unproven) = arena_slot.take() {
                    std::mem::forget(unproven);
                }
            }
            Err(error)
        }
    }
}

impl Device<'_> {
    /// Read `dst.len()` bytes of `site` from `src`: from `ahead`'s enqueued
    /// copies when they are this read's (same site, source and length), once
    /// their stream has passed them, otherwise with [`Device::read`]. The
    /// enqueued copies are the first copies of [`settle`]; a copy that did not
    /// land or agree is taken again synchronously, exactly as `read` would.
    pub(crate) fn read_or_ahead(
        self,
        site: Site,
        ahead: Option<(Ahead, &mut Option<Pinned>)>,
        dst: &mut [u8],
        src: u64,
    ) -> Result<()> {
        self.read_on_or_ahead(site, None, ahead, dst, src)
    }

    /// [`Device::read_or_ahead`] whose fallback/recopy path uses `side`
    /// (`Cuda::copy_dtoh_on(Some(stream), ...)` when `side` is `Some`), so a
    /// pipelined side-stream readback never falls back to the default stream
    /// while a successor runs on the serving stream.
    pub(crate) fn read_on_or_ahead(
        self,
        site: Site,
        side: Option<u64>,
        ahead: Option<(Ahead, &mut Option<Pinned>)>,
        dst: &mut [u8],
        src: u64,
    ) -> Result<()> {
        let len = dst.len();
        let Some((ahead, arena_slot)) = ahead.filter(|(ahead, arena_slot)| {
            ahead.site == site
                && ahead.src == src
                && ahead.len == len
                && ahead
                    .offset
                    .checked_add(len.saturating_mul(2))
                    .is_some_and(|end| arena_slot.as_ref().is_some_and(|arena| arena.len() >= end))
        }) else {
            return self.read_on(site, side, dst, src);
        };
        let via = side.map_or(Via::Sync, Via::Stream);
        let accepted =
            settle_ahead_slot_at(site, arena_slot, ahead.offset, len, |slot| match via {
                #[allow(clippy::disallowed_methods)] // the guarded primitive
                Via::Sync => self.cuda.copy_dtoh(slot, src),
                #[allow(clippy::disallowed_methods)] // the guarded primitive
                Via::Stream(stream) => self.cuda.copy_dtoh_on(Some(stream), slot, src),
                #[allow(clippy::disallowed_methods)] // the guarded primitive
                Via::Context(context) => self.cuda.copy_dtoh_in_context(context, slot, src),
            })?;
        let arena = arena_slot
            .as_ref()
            .expect("arena_slot stays populated when settle_ahead_slot_at succeeds");
        dst.copy_from_slice(&arena.as_slice()[accepted..accepted + len]);
        Ok(())
    }

    /// Settle `len` bytes of `site` from `src` (reusing `ahead`'s enqueued
    /// copies when they match) and pass the settled pinned slice directly to
    /// `f`, avoiding an intermediate heap `Vec<u8>` copy on the steady path.
    pub(crate) fn read_or_ahead_with<T>(
        self,
        site: Site,
        ahead: Option<(Ahead, &mut Option<Pinned>)>,
        len: usize,
        src: u64,
        f: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        self.read_on_or_ahead_with(site, None, ahead, len, src, f)
    }

    /// [`Device::read_or_ahead_with`] whose fallback/recopy path uses `side`
    /// (`Cuda::copy_dtoh_on(Some(stream), ...)` when `side` is `Some`).
    pub(crate) fn read_on_or_ahead_with<T>(
        self,
        site: Site,
        side: Option<u64>,
        ahead: Option<(Ahead, &mut Option<Pinned>)>,
        len: usize,
        src: u64,
        f: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        if len == 0 {
            return f(&[]);
        }
        if let Some((ahead, arena_slot)) = ahead.filter(|(ahead, arena_slot)| {
            ahead.site == site
                && ahead.src == src
                && ahead.len == len
                && ahead
                    .offset
                    .checked_add(len.saturating_mul(2))
                    .is_some_and(|end| arena_slot.as_ref().is_some_and(|arena| arena.len() >= end))
        }) {
            let via = side.map_or(Via::Sync, Via::Stream);
            let accepted =
                settle_ahead_slot_at(site, arena_slot, ahead.offset, len, |slot| match via {
                    #[allow(clippy::disallowed_methods)] // the guarded primitive
                    Via::Sync => self.cuda.copy_dtoh(slot, src),
                    #[allow(clippy::disallowed_methods)] // the guarded primitive
                    Via::Stream(stream) => self.cuda.copy_dtoh_on(Some(stream), slot, src),
                    #[allow(clippy::disallowed_methods)] // the guarded primitive
                    Via::Context(context) => self.cuda.copy_dtoh_in_context(context, slot, src),
                })?;
            let arena = arena_slot
                .as_ref()
                .expect("arena_slot stays populated when settle_ahead_slot_at succeeds");
            return f(&arena.as_slice()[accepted..accepted + len]);
        }
        self.read_on_with(site, side, len, src, f)
    }

    /// Read `len` bytes straight from a mapped host allocation (`mmap` +
    /// `cuMemHostRegister(PORTABLE|DEVICEMAP)`) after the producing GPU stream
    /// or event has been synchronized, avoiding a blocking host-to-host
    /// `cuMemcpyDtoHAsync` on mapped host memory while preserving `settle`'s
    /// `Witness::Agree` double-read and fault-injection discipline.
    ///
    /// # Safety
    ///
    /// `src..src + len` must lie inside an active mapped host allocation owned
    /// by this process (`LoadPlan::is_mapped_host_range` on a live session),
    /// and the producing stream or event must already have completed so no
    /// concurrent device write races with the host reads.
    pub(crate) unsafe fn read_mapped_host_with<T>(
        self,
        site: Site,
        len: usize,
        src: u64,
        f: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        // SAFETY: forwarded from caller's mapped-host and post-sync contract.
        unsafe { read_mapped_host_into_staging(self.staging, site, len, src, f) }
    }

    /// Settle `len` bytes on `side` (or synchronously when `side` is `None`)
    /// and pass the settled slice directly to `f`.
    pub(crate) fn read_on_with<T>(
        self,
        site: Site,
        side: Option<u64>,
        len: usize,
        src: u64,
        f: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        if len == 0 {
            return f(&[]);
        }
        if len <= CHUNK {
            let via = side.map_or(Via::Sync, Via::Stream);
            let mut arena = self
                .staging
                .0
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(grow) = arena_growth(arena.as_ref().map(Pinned::len), len) {
                *arena = Some(Pinned::new(grow)?);
            }
            let accepted = match via {
                Via::Stream(stream) => {
                    let mut ops = self.cuda;
                    settle_stream_with(&mut ops, site, stream, &mut arena, len, src)?
                }
                Via::Sync | Via::Context(_) => {
                    let Some(pinned) = arena.as_mut() else {
                        anyhow::bail!("the readback arena was not allocated");
                    };
                    let halves = &mut pinned.as_mut_slice()[..2 * len];
                    settle(site, halves, len, |slot| match via {
                        #[allow(clippy::disallowed_methods)] // the guarded primitive
                        Via::Sync => self.cuda.copy_dtoh(slot, src),
                        #[allow(clippy::disallowed_methods)] // the guarded primitive
                        Via::Context(context) => self.cuda.copy_dtoh_in_context(context, slot, src),
                        Via::Stream(_) => unreachable!(),
                    })?
                }
            };
            let Some(pinned) = arena.as_ref() else {
                anyhow::bail!("the readback arena was not allocated");
            };
            return f(&pinned.as_slice()[accepted..accepted + len]);
        }
        let mut raw = vec![0u8; len];
        self.read_on(site, side, &mut raw, src)?;
        f(&raw)
    }
}

/// A read whose first copies [`Device::enqueue_ahead`] or
/// [`Device::enqueue_ahead_batch`] put on a stream behind the work that writes
/// its bytes. It names what was copied and its byte offset inside the pinned
/// arena/slab, so a reader can tell it is reading the bytes it asked for.
#[derive(Debug)]
pub(crate) struct Ahead {
    site: Site,
    src: u64,
    len: usize,
    offset: usize,
}

impl Ahead {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[cfg(test)]
    pub(crate) fn site(&self) -> Site {
        self.site
    }

    #[cfg(test)]
    pub(crate) fn offset(&self) -> usize {
        self.offset
    }

    #[cfg(test)]
    pub(crate) fn for_test(site: Site, src: u64, len: usize) -> Self {
        Self {
            site,
            src,
            len,
            offset: 0,
        }
    }
}

/// The copies `site`'s witness needs before it accepts one.
fn witness_copies(site: Site) -> usize {
    match site.witness() {
        Witness::Landed => 1,
        Witness::Agree => 2,
    }
}

/// Read back the bytes of an [`Device::enqueue_async`] copy the caller has
/// waited for. The bytes are the pinned destination's; a word that still
/// holds the caller's sentinel is unlanded, and the caller reads again after
/// another wait. This is where the fault double replaces such a copy.
pub(crate) fn observe_async(site: Site, bytes: &mut [u8], sentinel: &[u8]) {
    fault::inject(site, bytes, |slot| fill_with(slot, sentinel));
}

/// Settle one piece: copy into alternate halves of `halves` (each `len`
/// bytes) until a copy meets `site`'s witness, and return the byte offset of
/// the accepted half. `copy` performs one device copy into the slice it is
/// given.
pub(crate) fn settle(
    site: Site,
    halves: &mut [u8],
    len: usize,
    copy: impl FnMut(&mut [u8]) -> Result<()>,
) -> Result<usize> {
    settle_from(site, halves, len, 0, copy)
}

/// Settle a stream-ordered D2H read into `arena_slot`, fusing both initial
/// copies of a [`Witness::Agree`] site behind one `stream_sync` (`2 -> 1`
/// stream sync round-trips on the healthy path, hitting the single-pass
/// [`slices_agree_and_landed`] check) while preserving identical recopy,
/// fault-injection, and unproven-DMA arena leak safety (#563).
pub(crate) fn settle_stream_with<D: PinnedD2hOps>(
    ops: &mut D,
    site: Site,
    stream: u64,
    arena_slot: &mut Option<Pinned>,
    len: usize,
    src: u64,
) -> Result<usize> {
    if len == 0 {
        return Ok(0);
    }
    let initial = witness_copies(site);
    let mut in_flight = false;
    let mut drain_failed = false;
    let settled = {
        let arena = arena_slot
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("the readback arena was not allocated"))?;
        if arena.len() < len.saturating_mul(2) {
            anyhow::bail!(
                "a {len} B settled stream read needs {} B of pinned staging, not {} B",
                len.saturating_mul(2),
                arena.len()
            );
        }
        let halves = &mut arena.as_mut_slice()[..2 * len];
        let pre = (|| -> Result<()> {
            let (low, high) = halves.split_at_mut(len);
            for (half, slot) in [low, high].into_iter().take(initial).enumerate() {
                fill_with(slot, &SENTINELS[half].to_le_bytes());
                in_flight = true;
                if let Err(error) = ops.copy_dtoh_async(stream, slot, src) {
                    if ops.stream_sync(stream).is_ok() {
                        in_flight = false;
                    } else {
                        drain_failed = true;
                    }
                    return Err(error);
                }
            }
            match ops.stream_sync(stream) {
                Ok(()) => {
                    in_flight = false;
                    Ok(())
                }
                Err(error) => {
                    if ops.stream_sync(stream).is_ok() {
                        in_flight = false;
                    } else {
                        drain_failed = true;
                    }
                    Err(error)
                }
            }
        })();
        match pre {
            Ok(()) => settle_from(site, halves, len, initial as u32, |slot| {
                in_flight = true;
                if let Err(error) = ops.copy_dtoh_async(stream, slot, src) {
                    if ops.stream_sync(stream).is_ok() {
                        in_flight = false;
                    } else {
                        drain_failed = true;
                    }
                    return Err(error);
                }
                match ops.stream_sync(stream) {
                    Ok(()) => {
                        in_flight = false;
                        Ok(())
                    }
                    Err(error) => {
                        if ops.stream_sync(stream).is_ok() {
                            in_flight = false;
                        } else {
                            drain_failed = true;
                        }
                        Err(error)
                    }
                }
            }),
            Err(error) => Err(error),
        }
    };
    if settled.is_err() && (in_flight || drain_failed) {
        if let Some(unproven) = arena_slot.take() {
            std::mem::forget(unproven);
        }
    }
    settled
}

/// Low-level asynchronous D2H stream/event operations for settled pinned
/// transfers ([`settle_pinned_with`], [`gather_plane_batches_pinned`]).
pub(crate) trait PinnedD2hOps {
    fn copy_dtoh_async(&mut self, stream: u64, dst: &mut [u8], src: u64) -> Result<()>;
    fn copy_dtoh_batch_async(
        &mut self,
        stream: u64,
        dst: &mut [u8],
        copies: &[(usize, u64, usize)],
    ) -> Result<()> {
        for &(offset, src, len) in copies {
            if len > 0 {
                self.copy_dtoh_async(stream, &mut dst[offset..offset + len], src)?;
            }
        }
        Ok(())
    }
    fn event_record(&mut self, event: u64, stream: u64) -> Result<()>;
    fn event_sync(&mut self, event: u64) -> Result<()>;
    fn stream_sync(&mut self, stream: u64) -> Result<()>;
}

impl PinnedD2hOps for &Cuda {
    fn copy_dtoh_async(&mut self, stream: u64, dst: &mut [u8], src: u64) -> Result<()> {
        #[allow(clippy::disallowed_methods)] // the guarded primitive
        Cuda::copy_dtoh_async(self, stream, dst, src)
    }

    fn copy_dtoh_batch_async(
        &mut self,
        stream: u64,
        dst: &mut [u8],
        copies: &[(usize, u64, usize)],
    ) -> Result<()> {
        #[allow(clippy::disallowed_methods)] // the guarded primitive
        Cuda::copy_dtoh_batch_async(self, stream, dst, copies)
    }

    fn event_record(&mut self, event: u64, stream: u64) -> Result<()> {
        Cuda::event_record(self, event, stream)
    }

    fn event_sync(&mut self, event: u64) -> Result<()> {
        Cuda::event_sync(self, event)
    }

    fn stream_sync(&mut self, stream: u64) -> Result<()> {
        Cuda::stream_sync(self, stream)
    }
}

/// One physical KV-plane piece packed into a batched D2H staging half.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct D2hBatchPiece {
    pub(crate) va: u64,
    /// Byte offset inside the staging half (`0..chunk`).
    pub(crate) offset: usize,
    pub(crate) len: usize,
}

/// A settled device-to-host copy into the caller's own pinned staging window,
/// returning the accepted half's bytes.
///
/// This is the only raw asynchronous D2H primitive outside [`Device`]: a park
/// or host-tier read stages through a caller-owned [`Pinned`] allocation and
/// needs the same sentinel/recopy rule as every other serving read. `pinned`
/// must hold at least `2 * len` bytes; the halves alternate exactly as
/// [`settle`] expects.
///
/// For [`Witness::Agree`] sites (`Site::ParkStateRow`), both initial copies are
/// pre-filled with alternating sentinels and enqueued back-to-back on `stream`
/// before a single `event_record` + `event_sync` fence (`2 -> 1` syncs on the
/// healthy path), while preserving identical recopy semantics. If any step
/// fails after an enqueue, the helper drains `stream` so a caller can choose
/// to reuse the window. `quiesced` reports whether that drain completed: on
/// `Err` with `quiesced == false`, a copy may still be writing into
/// `pinned`, so the caller must poison the window instead of reusing it.
pub(crate) fn settle_pinned<'a>(
    cuda: &Cuda,
    site: Site,
    stream: u64,
    event: u64,
    pinned: &'a mut Pinned,
    len: usize,
    src: u64,
    quiesced: &mut bool,
) -> Result<&'a [u8]> {
    let mut ops = cuda;
    settle_pinned_with(
        &mut ops,
        site,
        stream,
        event,
        pinned.as_mut_slice(),
        len,
        src,
        quiesced,
    )
}

/// [`settle_pinned`] generic over [`PinnedD2hOps`] and a caller-provided slice
/// so both production CUDA staging and CPU tests share the exact same
/// single-fence double-copy and drain logic.
#[allow(clippy::too_many_arguments)]
pub(crate) fn settle_pinned_with<'a, D: PinnedD2hOps>(
    ops: &mut D,
    site: Site,
    stream: u64,
    event: u64,
    buf: &'a mut [u8],
    len: usize,
    src: u64,
    quiesced: &mut bool,
) -> Result<&'a [u8]> {
    *quiesced = true;
    if len == 0 {
        return Ok(&[]);
    }
    if buf.len() < len.saturating_mul(2) {
        anyhow::bail!(
            "a {len} B settled read needs {} B of pinned staging, not {} B",
            len.saturating_mul(2),
            buf.len()
        );
    }
    let initial = witness_copies(site);
    let mut in_flight = false;
    let mut drain_failed = false;
    let result = {
        let halves = &mut buf[..2 * len];
        let pre = (|| -> Result<()> {
            let (low, high) = halves.split_at_mut(len);
            for (half, slot) in [low, high].into_iter().take(initial).enumerate() {
                fill_with(slot, &SENTINELS[half].to_le_bytes());
                // Treat the copy as possibly enqueued before the call returns, so
                // every failure below tries to drain the stream once.
                in_flight = true;
                if let Err(error) = ops.copy_dtoh_async(stream, slot, src) {
                    if ops.stream_sync(stream).is_ok() {
                        in_flight = false;
                    } else {
                        drain_failed = true;
                    }
                    return Err(error);
                }
            }
            if let Err(error) = ops.event_record(event, stream) {
                if ops.stream_sync(stream).is_ok() {
                    in_flight = false;
                } else {
                    drain_failed = true;
                }
                return Err(error);
            }
            match ops.event_sync(event) {
                Ok(()) => {
                    in_flight = false;
                    Ok(())
                }
                Err(error) => {
                    if ops.stream_sync(stream).is_ok() {
                        in_flight = false;
                    } else {
                        drain_failed = true;
                    }
                    Err(error)
                }
            }
        })();
        match pre {
            Ok(()) => settle_from(site, halves, len, initial as u32, |slot| {
                in_flight = true;
                if let Err(error) = ops.copy_dtoh_async(stream, slot, src) {
                    if ops.stream_sync(stream).is_ok() {
                        in_flight = false;
                    } else {
                        drain_failed = true;
                    }
                    return Err(error);
                }
                if let Err(error) = ops.event_record(event, stream) {
                    if ops.stream_sync(stream).is_ok() {
                        in_flight = false;
                    } else {
                        drain_failed = true;
                    }
                    return Err(error);
                }
                match ops.event_sync(event) {
                    Ok(()) => {
                        in_flight = false;
                        Ok(())
                    }
                    Err(error) => {
                        if ops.stream_sync(stream).is_ok() {
                            in_flight = false;
                        } else {
                            drain_failed = true;
                        }
                        Err(error)
                    }
                }
            }),
            Err(error) => Err(error),
        }
    };
    match result {
        Ok(accepted) => Ok(&buf[accepted..accepted + len]),
        Err(error) => {
            if in_flight {
                *quiesced = !drain_failed && ops.stream_sync(stream).is_ok();
            }
            Err(error)
        }
    }
}

/// Tile size (64 KiB) for L1/L2-resident fused sentinel verification and batch
/// consumption inside [`gather_plane_batches_pinned`].
const CONSUME_TILE_BYTES: usize = 64 * 1024;

/// Streaming consumer events emitted by [`gather_plane_batches_pinned`] so
/// sentinel verification, hashing and payload append stay fused in L1/L2 tiles
/// with a clean rollback hook on the rare recopy path.
pub(crate) enum BatchConsumerEvent<'a> {
    Begin(usize),
    Chunk(&'a [u8]),
    Rollback,
}

/// Double-buffered batched D2H gather for [`Site::ParkPlane`] (`Witness::Landed`)
/// pieces using two `chunk`-byte halves of a single pinned staging buffer.
///
/// Packs consecutive physical pieces into each batch (up to `chunk` bytes),
/// enqueues all `copy_dtoh_async` calls in the batch behind one `event_record`,
/// and pipelines batch `b + 1` into the opposite half BEFORE waiting on batch
/// `b`'s event — collapsing per-piece `cuEventSynchronize` barriers to one per
/// batch while overlapping PCIe D2H DMA with host sentinel scans, hashing, and
/// payload copies.
///
/// On the healthy word-aligned path, sentinel verification and `Chunk`
/// consumption run fused in 64 KiB L1/L2-resident tiles so each batch streams
/// through DRAM once rather than three times. If any piece retains a sentinel
/// word (or receives an injected fault), `Rollback` resets the current batch's
/// partial output, the pre-enqueued batch `b + 1` is fenced and canceled so the
/// opposite half is free, only the unlanded piece(s) run the full
/// alternating-sentinel [`RECOPY_LIMIT`] loop (`settle_two_slices_from`), and
/// the settled batch is emitted cleanly before batch `b + 1` is re-enqueued.
/// Any error while DMA is in flight drains `stream` once and reports
/// `*quiesced` so callers poison/leak the staging window if the drain fails
/// (#563).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_plane_batches_pinned<D: PinnedD2hOps>(
    ops: &mut D,
    stream: u64,
    events: [u64; 2],
    buf: &mut [u8],
    chunk: usize,
    batches: &[&[D2hBatchPiece]],
    read_pending: &mut [bool; 2],
    quiesced: &mut bool,
    mut on_event: impl FnMut(BatchConsumerEvent<'_>) -> Result<()>,
) -> Result<()> {
    *quiesced = true;
    if batches.is_empty() {
        return Ok(());
    }
    if chunk == 0 || buf.len() < chunk.saturating_mul(2) {
        anyhow::bail!(
            "batched D2H gather needs {} B of pinned staging for {chunk} B halves, not {} B",
            chunk.saturating_mul(2),
            buf.len()
        );
    }
    let s0 = SENTINELS[0].to_le_bytes();
    let enqueue_batch = |ops: &mut D,
                         event: u64,
                         half_buf: &mut [u8],
                         batch: &[D2hBatchPiece],
                         pending_flag: &mut bool,
                         copy_specs: &mut Vec<(usize, u64, usize)>|
     -> Result<usize> {
        let mut total = 0usize;
        let mut all_word_aligned = true;
        copy_specs.clear();
        for p in batch {
            if p.offset != total {
                anyhow::bail!(
                    "batched D2H piece offset {} is not contiguous with {total}",
                    p.offset
                );
            }
            let next_total = total
                .checked_add(p.len)
                .ok_or_else(|| anyhow::anyhow!("batched D2H byte count overflows"))?;
            if next_total > chunk {
                anyhow::bail!("batched D2H length {next_total} B exceeds {chunk} B staging half");
            }
            if !p.len.is_multiple_of(4) {
                all_word_aligned = false;
            }
            if p.len > 0 {
                copy_specs.push((p.offset, p.va, p.len));
            }
            total = next_total;
        }
        if all_word_aligned {
            fill_with(&mut half_buf[..total], &s0);
        } else {
            for p in batch {
                fill_with(&mut half_buf[p.offset..p.offset + p.len], &s0);
            }
        }
        // Mark this half pending before the first async enqueue so any error
        // triggers a stream drain (#563).
        *pending_flag = true;
        if !copy_specs.is_empty() {
            ops.copy_dtoh_batch_async(stream, &mut half_buf[..total], copy_specs)?;
        }
        ops.event_record(event, stream)?;
        Ok(total)
    };

    let (half0, rest) = buf.split_at_mut(chunk);
    let half1 = &mut rest[..chunk];
    let mut copy_specs: Vec<(usize, u64, usize)> = Vec::new();
    let run = (|| -> Result<()> {
        let mut batch_bytes = [0usize; 2];
        batch_bytes[0] = enqueue_batch(
            ops,
            events[0],
            half0,
            batches[0],
            &mut read_pending[0],
            &mut copy_specs,
        )?;
        for b in 0..batches.len() {
            let cur = b & 1;
            let next = 1 - cur;
            if !read_pending[cur] {
                let cur_buf = if cur == 0 { &mut *half0 } else { &mut *half1 };
                batch_bytes[cur] = enqueue_batch(
                    ops,
                    events[cur],
                    cur_buf,
                    batches[b],
                    &mut read_pending[cur],
                    &mut copy_specs,
                )?;
            }
            if b + 1 < batches.len() && !read_pending[next] {
                let next_buf = if next == 0 { &mut *half0 } else { &mut *half1 };
                batch_bytes[next] = enqueue_batch(
                    ops,
                    events[next],
                    next_buf,
                    batches[b + 1],
                    &mut read_pending[next],
                    &mut copy_specs,
                )?;
            }
            ops.event_sync(events[cur])?;
            read_pending[cur] = false;

            let batch = batches[b];
            let total_len = batch_bytes[cur];
            let all_word_aligned = batch.iter().all(|p| p.len.is_multiple_of(4));
            let (cur_buf, other_buf) = if cur == 0 {
                (&mut *half0, &mut *half1)
            } else {
                (&mut *half1, &mut *half0)
            };
            #[cfg(test)]
            for p in batch {
                if p.len > 0 {
                    let slice = &mut cur_buf[p.offset..p.offset + p.len];
                    fault::inject(Site::ParkPlane, slice, |slot| fill_with(slot, &s0));
                }
            }

            on_event(BatchConsumerEvent::Begin(b))?;
            let mut any_unlanded = false;
            if all_word_aligned {
                // Fuse sentinel check + hash + copy in 64 KiB L1/L2-hot tiles.
                for tile in cur_buf[..total_len].chunks(CONSUME_TILE_BYTES) {
                    if has_unlanded_word(tile, &s0) {
                        any_unlanded = true;
                        break;
                    }
                    on_event(BatchConsumerEvent::Chunk(tile))?;
                }
            } else {
                for p in batch {
                    if p.len == 0 {
                        continue;
                    }
                    let slice = &cur_buf[p.offset..p.offset + p.len];
                    if has_unlanded_word(slice, &s0) {
                        any_unlanded = true;
                        break;
                    }
                    on_event(BatchConsumerEvent::Chunk(slice))?;
                }
            }

            if any_unlanded {
                on_event(BatchConsumerEvent::Rollback)?;
                if read_pending[next] {
                    ops.event_sync(events[next])?;
                    read_pending[next] = false;
                }
                for p in batch {
                    if p.len == 0 {
                        continue;
                    }
                    let piece_slice = &mut cur_buf[p.offset..p.offset + p.len];
                    if !has_unlanded_word(piece_slice, &s0) {
                        continue;
                    }
                    let recopy_slot = &mut other_buf[..p.len];
                    let accepted = settle_two_slices_from(
                        Site::ParkPlane,
                        piece_slice,
                        recopy_slot,
                        1,
                        1,
                        |slot| {
                            read_pending[cur] = true;
                            read_pending[next] = true;
                            ops.copy_dtoh_async(stream, slot, p.va)?;
                            ops.event_record(events[cur], stream)?;
                            ops.event_sync(events[cur])?;
                            read_pending[cur] = false;
                            read_pending[next] = false;
                            Ok(())
                        },
                    )?;
                    if accepted == 1 {
                        piece_slice.copy_from_slice(&recopy_slot[..p.len]);
                    }
                }
                for tile in cur_buf[..total_len].chunks(CONSUME_TILE_BYTES) {
                    on_event(BatchConsumerEvent::Chunk(tile))?;
                }
            }
        }
        Ok(())
    })();
    match run {
        Ok(()) => Ok(()),
        Err(error) => {
            if read_pending[0] || read_pending[1] {
                if ops.stream_sync(stream).is_ok() {
                    *read_pending = [false; 2];
                    *quiesced = true;
                } else {
                    *quiesced = false;
                }
            }
            Err(error)
        }
    }
}

/// Enqueue one [`Site::ParkPlane`] batch onto `stream` into the first `chunk`
/// bytes of `buf` (`half0`), pre-filling with `SENTINELS[0]` and recording
/// `event` without calling `event_sync`.
///
/// Paired with [`complete_plane_batch_pinned`] for shadow-overlapped D2H
/// pre-parking behind GPU decode waves. On enqueue failure, drains `stream`
/// once and sets `*quiesced` (#563).
#[allow(clippy::too_many_arguments)]
pub(crate) fn enqueue_plane_batch_pinned<D: PinnedD2hOps>(
    ops: &mut D,
    stream: u64,
    event: u64,
    buf: &mut [u8],
    chunk: usize,
    batch: &[D2hBatchPiece],
    pending_flag: &mut bool,
    quiesced: &mut bool,
) -> Result<usize> {
    *quiesced = true;
    if batch.is_empty() {
        return Ok(0);
    }
    if chunk == 0 || buf.len() < chunk.saturating_mul(2) {
        anyhow::bail!(
            "batched D2H gather needs {} B of pinned staging for {chunk} B halves, not {} B",
            chunk.saturating_mul(2),
            buf.len()
        );
    }
    let s0 = SENTINELS[0].to_le_bytes();
    let half0 = &mut buf[..chunk];
    let mut total = 0usize;
    let mut all_word_aligned = true;
    let mut copy_specs: Vec<(usize, u64, usize)> = Vec::with_capacity(batch.len());
    for p in batch {
        if p.offset != total {
            anyhow::bail!(
                "batched D2H piece offset {} is not contiguous with {total}",
                p.offset
            );
        }
        let next_total = total
            .checked_add(p.len)
            .ok_or_else(|| anyhow::anyhow!("batched D2H byte count overflows"))?;
        if next_total > chunk {
            anyhow::bail!("batched D2H length {next_total} B exceeds {chunk} B staging half");
        }
        if !p.len.is_multiple_of(4) {
            all_word_aligned = false;
        }
        if p.len > 0 {
            copy_specs.push((p.offset, p.va, p.len));
        }
        total = next_total;
    }
    if all_word_aligned {
        fill_with(&mut half0[..total], &s0);
    } else {
        for p in batch {
            fill_with(&mut half0[p.offset..p.offset + p.len], &s0);
        }
    }
    *pending_flag = true;
    let enq = (|| -> Result<()> {
        if !copy_specs.is_empty() {
            ops.copy_dtoh_batch_async(stream, &mut half0[..total], &copy_specs)?;
        }
        ops.event_record(event, stream)?;
        Ok(())
    })();
    match enq {
        Ok(()) => Ok(total),
        Err(error) => {
            if ops.stream_sync(stream).is_ok() {
                *pending_flag = false;
                *quiesced = true;
            } else {
                *quiesced = false;
            }
            Err(error)
        }
    }
}

/// Synchronize and consume one [`Site::ParkPlane`] batch previously submitted
/// by [`enqueue_plane_batch_pinned`], preserving the exact fused 64 KiB
/// sentinel verification and `Site::ParkPlane` recopy path of
/// [`gather_plane_batches_pinned`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn complete_plane_batch_pinned<D: PinnedD2hOps>(
    ops: &mut D,
    stream: u64,
    event: u64,
    buf: &mut [u8],
    chunk: usize,
    batch: &[D2hBatchPiece],
    total_len: usize,
    read_pending: &mut [bool; 2],
    quiesced: &mut bool,
    mut on_event: impl FnMut(BatchConsumerEvent<'_>) -> Result<()>,
) -> Result<()> {
    *quiesced = true;
    if batch.is_empty() || total_len == 0 {
        read_pending[0] = false;
        return Ok(());
    }
    if chunk == 0 || buf.len() < chunk.saturating_mul(2) {
        anyhow::bail!(
            "batched D2H gather needs {} B of pinned staging for {chunk} B halves, not {} B",
            chunk.saturating_mul(2),
            buf.len()
        );
    }
    let s0 = SENTINELS[0].to_le_bytes();
    let (half0, rest) = buf.split_at_mut(chunk);
    let half1 = &mut rest[..chunk];
    let run = (|| -> Result<()> {
        ops.event_sync(event)?;
        read_pending[0] = false;

        let all_word_aligned = batch.iter().all(|p| p.len.is_multiple_of(4));
        #[cfg(test)]
        for p in batch {
            if p.len > 0 {
                let slice = &mut half0[p.offset..p.offset + p.len];
                fault::inject(Site::ParkPlane, slice, |slot| fill_with(slot, &s0));
            }
        }

        on_event(BatchConsumerEvent::Begin(0))?;
        let mut any_unlanded = false;
        if all_word_aligned {
            for tile in half0[..total_len].chunks(CONSUME_TILE_BYTES) {
                if has_unlanded_word(tile, &s0) {
                    any_unlanded = true;
                    break;
                }
                on_event(BatchConsumerEvent::Chunk(tile))?;
            }
        } else {
            for p in batch {
                if p.len == 0 {
                    continue;
                }
                let slice = &half0[p.offset..p.offset + p.len];
                if has_unlanded_word(slice, &s0) {
                    any_unlanded = true;
                    break;
                }
                on_event(BatchConsumerEvent::Chunk(slice))?;
            }
        }

        if any_unlanded {
            on_event(BatchConsumerEvent::Rollback)?;
            for p in batch {
                if p.len == 0 {
                    continue;
                }
                let piece_slice = &mut half0[p.offset..p.offset + p.len];
                if !has_unlanded_word(piece_slice, &s0) {
                    continue;
                }
                let recopy_slot = &mut half1[..p.len];
                let accepted = settle_two_slices_from(
                    Site::ParkPlane,
                    piece_slice,
                    recopy_slot,
                    1,
                    1,
                    |slot| {
                        read_pending[0] = true;
                        read_pending[1] = true;
                        ops.copy_dtoh_async(stream, slot, p.va)?;
                        ops.event_record(event, stream)?;
                        ops.event_sync(event)?;
                        read_pending[0] = false;
                        read_pending[1] = false;
                        Ok(())
                    },
                )?;
                if accepted == 1 {
                    piece_slice.copy_from_slice(&recopy_slot[..p.len]);
                }
            }
            for tile in half0[..total_len].chunks(CONSUME_TILE_BYTES) {
                on_event(BatchConsumerEvent::Chunk(tile))?;
            }
        }
        Ok(())
    })();
    match run {
        Ok(()) => Ok(()),
        Err(error) => {
            if read_pending[0] || read_pending[1] {
                if ops.stream_sync(stream).is_ok() {
                    *read_pending = [false; 2];
                    *quiesced = true;
                } else {
                    *quiesced = false;
                }
            }
            Err(error)
        }
    }
}

/// Enqueue the initial `witness_copies(site)` settled copies into `buf[..2*len]`
/// behind one `event_record`, returning without waiting so the PCIe D2H copies
/// overlap with GPU compute on another stream.
#[allow(clippy::too_many_arguments)]
pub(crate) fn enqueue_settled_pinned_with<D: PinnedD2hOps>(
    ops: &mut D,
    site: Site,
    stream: u64,
    event: u64,
    buf: &mut [u8],
    len: usize,
    src: u64,
    read_pending: &mut [bool; 2],
    quiesced: &mut bool,
) -> Result<()> {
    *quiesced = true;
    if len == 0 {
        return Ok(());
    }
    if buf.len() < len.saturating_mul(2) {
        anyhow::bail!(
            "a {len} B settled read needs {} B of pinned staging, not {} B",
            len.saturating_mul(2),
            buf.len()
        );
    }
    let initial = witness_copies(site);
    let halves = &mut buf[..2 * len];
    let (low, high) = halves.split_at_mut(len);
    let enq = (|| -> Result<()> {
        for (half, slot) in [low, high].into_iter().take(initial).enumerate() {
            fill_with(slot, &SENTINELS[half].to_le_bytes());
            read_pending[half] = true;
            ops.copy_dtoh_async(stream, slot, src)?;
        }
        ops.event_record(event, stream)?;
        Ok(())
    })();
    match enq {
        Ok(()) => Ok(()),
        Err(error) => {
            if read_pending[0] || read_pending[1] {
                if ops.stream_sync(stream).is_ok() {
                    *read_pending = [false; 2];
                    *quiesced = true;
                } else {
                    *quiesced = false;
                }
            }
            Err(error)
        }
    }
}

/// Synchronize and verify a settled copy previously submitted by
/// [`enqueue_settled_pinned_with`], applying the exact `settle_from` witness
/// comparison and recopy loop of [`settle_pinned_with`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn complete_settled_pinned_with<'a, D: PinnedD2hOps>(
    ops: &mut D,
    site: Site,
    stream: u64,
    event: u64,
    buf: &'a mut [u8],
    len: usize,
    src: u64,
    read_pending: &mut [bool; 2],
    quiesced: &mut bool,
) -> Result<&'a [u8]> {
    *quiesced = true;
    if len == 0 {
        *read_pending = [false; 2];
        return Ok(&[]);
    }
    if buf.len() < len.saturating_mul(2) {
        anyhow::bail!(
            "a {len} B settled read needs {} B of pinned staging, not {} B",
            len.saturating_mul(2),
            buf.len()
        );
    }
    let initial = witness_copies(site);
    let mut in_flight = read_pending[0] || read_pending[1];
    let mut drain_failed = false;
    let result = {
        let halves = &mut buf[..2 * len];
        let sync = match ops.event_sync(event) {
            Ok(()) => {
                *read_pending = [false; 2];
                in_flight = false;
                Ok(())
            }
            Err(error) => {
                if ops.stream_sync(stream).is_ok() {
                    *read_pending = [false; 2];
                    in_flight = false;
                } else {
                    drain_failed = true;
                }
                Err(error)
            }
        };
        match sync {
            Ok(()) => settle_from(site, halves, len, initial as u32, |slot| {
                read_pending[0] = true;
                read_pending[1] = true;
                in_flight = true;
                if let Err(error) = ops.copy_dtoh_async(stream, slot, src) {
                    if ops.stream_sync(stream).is_ok() {
                        *read_pending = [false; 2];
                        in_flight = false;
                    } else {
                        drain_failed = true;
                    }
                    return Err(error);
                }
                if let Err(error) = ops.event_record(event, stream) {
                    if ops.stream_sync(stream).is_ok() {
                        *read_pending = [false; 2];
                        in_flight = false;
                    } else {
                        drain_failed = true;
                    }
                    return Err(error);
                }
                match ops.event_sync(event) {
                    Ok(()) => {
                        *read_pending = [false; 2];
                        in_flight = false;
                        Ok(())
                    }
                    Err(error) => {
                        if ops.stream_sync(stream).is_ok() {
                            *read_pending = [false; 2];
                            in_flight = false;
                        } else {
                            drain_failed = true;
                        }
                        Err(error)
                    }
                }
            }),
            Err(error) => Err(error),
        }
    };
    match result {
        Ok(accepted) => Ok(&buf[accepted..accepted + len]),
        Err(error) => {
            if in_flight {
                *quiesced = !drain_failed && ops.stream_sync(stream).is_ok();
                if *quiesced {
                    *read_pending = [false; 2];
                }
            }
            Err(error)
        }
    }
}

/// [`settle`] whose first `ready` copies are already in their halves, each
/// pre-filled with its sentinel before an asynchronous copy landed there
/// ([`Device::enqueue_ahead`]). They are judged exactly as copies `settle`
/// took itself would be; only the copies after them call `copy`.
fn settle_from(
    site: Site,
    halves: &mut [u8],
    len: usize,
    ready: u32,
    copy: impl FnMut(&mut [u8]) -> Result<()>,
) -> Result<usize> {
    debug_assert_eq!(halves.len(), 2 * len);
    let (low, high) = halves.split_at_mut(len);
    settle_two_slices_from(site, low, high, ready, 0, copy).map(|half| half * len)
}

/// Bounded geometric retry delay on consecutive unlanded-sentinel recopies.
///
/// Attempt 1 (`unlanded_retries == 1`) returns `Duration::ZERO` so a legitimate
/// static payload colliding with `SENTINELS[0]` on copy 0 pays zero sleep
/// latency. Subsequent consecutive unlanded retries pause `25 -> 50 -> 100 ->
/// 200 -> 400 -> 800 -> 1000 µs` (`2.575 ms` worst-case total across all 8
/// retries) so in-flight PCIe posted writes can drain instead of burning all 9
/// recopies inside a single microseconds-wide posting window
/// across peer transfers.
#[inline]
pub(super) fn unlanded_recopy_backoff(attempt: u32) -> std::time::Duration {
    match attempt {
        0 | 1 => std::time::Duration::ZERO,
        2 => std::time::Duration::from_micros(25),
        3 => std::time::Duration::from_micros(50),
        4 => std::time::Duration::from_micros(100),
        5 => std::time::Duration::from_micros(200),
        6 => std::time::Duration::from_micros(400),
        7 => std::time::Duration::from_micros(800),
        _ => std::time::Duration::from_micros(1_000),
    }
}

/// Core sentinel-and-witness settlement loop over two equal-length mutable
/// halves `low` (even copies, `SENTINELS[0]`) and `high` (odd copies,
/// `SENTINELS[1]`), returning `0` when `low` is accepted or `1` when `high` is
/// accepted. Copies `< ready` were already enqueued and fenced by the caller;
/// copies `< already_fault_observed` already passed through `fault::inject`.
fn settle_two_slices_from(
    site: Site,
    low: &mut [u8],
    high: &mut [u8],
    ready: u32,
    already_fault_observed: u32,
    copy: impl FnMut(&mut [u8]) -> Result<()>,
) -> Result<usize> {
    settle_two_slices_with_backoff(
        site,
        low,
        high,
        ready,
        already_fault_observed,
        copy,
        |attempt| {
            let delay = unlanded_recopy_backoff(attempt);
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
        },
    )
}

fn settle_two_slices_with_backoff(
    site: Site,
    low: &mut [u8],
    high: &mut [u8],
    ready: u32,
    already_fault_observed: u32,
    mut copy: impl FnMut(&mut [u8]) -> Result<()>,
    mut on_unlanded_retry: impl FnMut(u32),
) -> Result<usize> {
    debug_assert_eq!(low.len(), high.len());
    let witness = site.witness();
    // Fast path for the healthy `Witness::Landed` read-ahead case (`ready >= 1`
    // copy already landed and fenced on the stream, no fault double active):
    // scan `low` once with AVX2 early-exit `has_unlanded_word`, skipping the
    // scalar counting pass. Any sentinel match or test fault falls through to
    // the exact full alternating-sentinel loop.
    if witness == Witness::Landed
        && ready >= 1
        && already_fault_observed == 0
        && !fault::is_active()
        && !has_unlanded_word(low, &SENTINELS[0].to_le_bytes())
    {
        return Ok(0);
    }
    // Fast path for the healthy `Witness::Agree` read-ahead case (`ready >= 2`
    // copies already landed and fenced on the stream, no fault double active):
    // verify `low == high` and `!has_sentinel(low, SENTINELS[0])` in ONE fused
    // pass. Because `low == high`, every word of `high` equals `low`, so
    // `unlanded_words(high, SENTINELS[1], Some(low))` is algebraically zero
    // even when real payload bytes equal `SENTINELS[1]`. Any mismatch,
    // sentinel match, or test fault falls through to the exact full loop.
    if witness == Witness::Agree
        && ready >= 2
        && already_fault_observed == 0
        && !fault::is_active()
        && slices_agree_and_landed(low, high, &SENTINELS[0].to_le_bytes())
    {
        return Ok(1);
    }
    let mut previous_landed = false;
    let mut unlanded = 0usize;
    let mut unlanded_retries = 0u32;
    let mut disagreements = 0u32;
    let mut copies = 0u32;
    while copies <= RECOPY_LIMIT {
        let half = (copies % 2) as usize;
        let sentinel = SENTINELS[half].to_le_bytes();
        let (current, other) = if half == 0 {
            (&mut *low, &*high)
        } else {
            (&mut *high, &*low)
        };
        if copies >= ready {
            fill_with(current, &sentinel);
            copy(current)?;
        }
        if copies >= already_fault_observed {
            fault::inject(site, current, |slot| fill_with(slot, &sentinel));
        }
        let previous = (copies > 0).then_some(other);
        copies += 1;
        // Healthy `Witness::Agree` once the previous half landed: byte-for-byte
        // equality `previous == current` algebraically implies zero unlanded
        // words against `previous` (even when real payload bytes collide with
        // `sentinel`), avoiding a redundant full scan before `==`.
        if witness == Witness::Agree && previous_landed && previous == Some(&*current) {
            if unlanded > 0 || disagreements > 0 {
                log(site, copies, unlanded, disagreements, true);
            }
            return Ok(half);
        }
        let has_missing = match previous {
            None => has_unlanded_word(current, &sentinel),
            Some(prev) => has_unlanded_word_with_prev(current, &sentinel, prev),
        };
        if has_missing {
            let missing = unlanded_words(current, &sentinel, previous);
            debug_assert!(missing > 0);
            unlanded += missing;
            unlanded_retries = unlanded_retries.saturating_add(1);
            previous_landed = false;
            if copies <= RECOPY_LIMIT && copies >= ready {
                on_unlanded_retry(unlanded_retries);
            }
            continue;
        }
        let accepted = match witness {
            Witness::Landed => true,
            Witness::Agree if previous_landed => {
                let agree = previous.is_some_and(|previous| previous == &*current);
                disagreements += u32::from(!agree);
                agree
            }
            Witness::Agree => false,
        };
        if accepted {
            if unlanded > 0 || disagreements > 0 {
                log(site, copies, unlanded, disagreements, true);
            }
            return Ok(half);
        }
        previous_landed = true;
    }
    log(site, copies, unlanded, disagreements, false);
    Err(Unsettled {
        site,
        copies,
        unlanded,
        disagreements,
    }
    .into())
}

fn log(site: Site, copies: u32, unlanded: usize, disagreements: u32, settled: bool) {
    let minimum = match site.witness() {
        Witness::Landed => 1,
        Witness::Agree => 2,
    };
    serve_err!(
        "[readback] site={} layer=copy unlanded_words={unlanded} disagreements={disagreements} \
         recopies={} settled={}",
        site.name(),
        copies.saturating_sub(minimum),
        if settled { "yes" } else { "no" }
    );
}

/// Cached runtime detection of x86_64 AVX2 (Zen 3+ safe, no AVX-512).
#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_readback() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    // 0 = uninitialized, 1 = absent, 2 = present
    static AVX2_STATE: AtomicU8 = AtomicU8::new(0);
    match AVX2_STATE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let detected = std::arch::is_x86_feature_detected!("avx2");
            AVX2_STATE.store(if detected { 2 } else { 1 }, Ordering::Relaxed);
            detected
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_u32_avx2(slot: &mut [u8], p4: [u8; 4]) {
    use std::arch::x86_64::*;
    let word = u32::from_ne_bytes(p4) as i32;
    let vec = _mm256_set1_epi32(word);
    let mut ptr = slot.as_mut_ptr();
    let mut left = slot.len();
    while left >= 128 {
        _mm256_storeu_si256(ptr.cast::<__m256i>(), vec);
        _mm256_storeu_si256(ptr.add(32).cast::<__m256i>(), vec);
        _mm256_storeu_si256(ptr.add(64).cast::<__m256i>(), vec);
        _mm256_storeu_si256(ptr.add(96).cast::<__m256i>(), vec);
        ptr = ptr.add(128);
        left -= 128;
    }
    while left >= 32 {
        _mm256_storeu_si256(ptr.cast::<__m256i>(), vec);
        ptr = ptr.add(32);
        left -= 32;
    }
    if left > 0 {
        let tail = std::slice::from_raw_parts_mut(ptr, left);
        let (chunks, rem) = tail.as_chunks_mut::<4>();
        for chunk in chunks {
            *chunk = p4;
        }
        for (byte, &value) in rem.iter_mut().zip(p4.iter()) {
            *byte = value;
        }
    }
}

fn fill_with(slot: &mut [u8], pattern: &[u8]) {
    if pattern.len() == 4 {
        let p4 = [pattern[0], pattern[1], pattern[2], pattern[3]];
        // Keep the AVX2 fill crossover at 128 B: for 32..127 B, LLVM lowers
        // the inlined 64-byte `p64` block store below to SSE2 `movups` without
        // a non-inlined `#[target_feature(enable = "avx2")]` call or `vzeroupper`
        // transition (~6.0 ns vs ~9.2 ns at 64 B), whereas scan/compare helpers
        // win 2.3x-5.6x starting at 32 B.
        #[cfg(target_arch = "x86_64")]
        if slot.len() >= 128 && has_avx2_readback() {
            // SAFETY: `has_avx2_readback()` verified AVX2 support at runtime.
            unsafe { fill_u32_avx2(slot, p4) };
            return;
        }
        let p8 = [p4[0], p4[1], p4[2], p4[3], p4[0], p4[1], p4[2], p4[3]];
        let mut p64 = [0u8; 64];
        for lane in p64.chunks_exact_mut(8) {
            lane.copy_from_slice(&p8);
        }
        let (blocks, rem64) = slot.as_chunks_mut::<64>();
        for block in blocks {
            *block = p64;
        }
        let (chunks, rem) = rem64.as_chunks_mut::<8>();
        for chunk in chunks {
            *chunk = p8;
        }
        for (byte, &value) in rem.iter_mut().zip(p4.iter().cycle()) {
            *byte = value;
        }
        return;
    }
    if pattern.is_empty() {
        return;
    }
    for (byte, value) in slot.iter_mut().zip(pattern.iter().cycle()) {
        *byte = *value;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn has_unlanded_word_avx2(current: &[u8], sentinel: &[u8; 4]) -> bool {
    use std::arch::x86_64::*;
    let target = u32::from_ne_bytes(*sentinel);
    let vec = _mm256_set1_epi32(target as i32);
    let mut ptr = current.as_ptr();
    let mut left = current.len();
    while left >= 128 {
        let c0 = _mm256_cmpeq_epi32(_mm256_loadu_si256(ptr.cast::<__m256i>()), vec);
        let c1 = _mm256_cmpeq_epi32(_mm256_loadu_si256(ptr.add(32).cast::<__m256i>()), vec);
        let c2 = _mm256_cmpeq_epi32(_mm256_loadu_si256(ptr.add(64).cast::<__m256i>()), vec);
        let c3 = _mm256_cmpeq_epi32(_mm256_loadu_si256(ptr.add(96).cast::<__m256i>()), vec);
        let any = _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3));
        if _mm256_testz_si256(any, any) == 0 {
            return true;
        }
        ptr = ptr.add(128);
        left -= 128;
    }
    while left >= 32 {
        let c = _mm256_cmpeq_epi32(_mm256_loadu_si256(ptr.cast::<__m256i>()), vec);
        if _mm256_testz_si256(c, c) == 0 {
            return true;
        }
        ptr = ptr.add(32);
        left -= 32;
    }
    if left == 0 {
        return false;
    }
    let tail = std::slice::from_raw_parts(ptr, left);
    let (chunks, rem) = tail.as_chunks::<4>();
    for chunk in chunks {
        if u32::from_ne_bytes(*chunk) == target {
            return true;
        }
    }
    !rem.is_empty() && rem == &sentinel[..rem.len()]
}

/// Fast early-exit check equivalent to `unlanded_words(current, sentinel, None) > 0`.
fn has_unlanded_word(current: &[u8], sentinel: &[u8; 4]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if current.len() >= 32 && has_avx2_readback() {
        // SAFETY: `has_avx2_readback()` verified AVX2 support at runtime.
        return unsafe { has_unlanded_word_avx2(current, sentinel) };
    }
    unlanded_words(current, sentinel, None) > 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn has_unlanded_word_with_prev_avx2(
    current: &[u8],
    sentinel: &[u8; 4],
    previous: &[u8],
) -> bool {
    use std::arch::x86_64::*;
    debug_assert_eq!(current.len(), previous.len());
    let target = u32::from_ne_bytes(*sentinel);
    let vec = _mm256_set1_epi32(target as i32);
    let mut cp = current.as_ptr();
    let mut pp = previous.as_ptr();
    let mut left = current.len();
    while left >= 128 {
        // SAFETY: `left >= 128` ensures 128-byte unaligned loads from both
        // `current` and `previous` stay in bounds.
        let b0 = _mm256_andnot_si256(
            _mm256_cmpeq_epi32(_mm256_loadu_si256(pp.cast::<__m256i>()), vec),
            _mm256_cmpeq_epi32(_mm256_loadu_si256(cp.cast::<__m256i>()), vec),
        );
        let b1 = _mm256_andnot_si256(
            _mm256_cmpeq_epi32(_mm256_loadu_si256(pp.add(32).cast::<__m256i>()), vec),
            _mm256_cmpeq_epi32(_mm256_loadu_si256(cp.add(32).cast::<__m256i>()), vec),
        );
        let b2 = _mm256_andnot_si256(
            _mm256_cmpeq_epi32(_mm256_loadu_si256(pp.add(64).cast::<__m256i>()), vec),
            _mm256_cmpeq_epi32(_mm256_loadu_si256(cp.add(64).cast::<__m256i>()), vec),
        );
        let b3 = _mm256_andnot_si256(
            _mm256_cmpeq_epi32(_mm256_loadu_si256(pp.add(96).cast::<__m256i>()), vec),
            _mm256_cmpeq_epi32(_mm256_loadu_si256(cp.add(96).cast::<__m256i>()), vec),
        );
        let any = _mm256_or_si256(_mm256_or_si256(b0, b1), _mm256_or_si256(b2, b3));
        if _mm256_testz_si256(any, any) == 0 {
            return true;
        }
        cp = cp.add(128);
        pp = pp.add(128);
        left -= 128;
    }
    while left >= 32 {
        // SAFETY: `left >= 32` ensures 32-byte unaligned loads from both slices stay in bounds.
        let bad = _mm256_andnot_si256(
            _mm256_cmpeq_epi32(_mm256_loadu_si256(pp.cast::<__m256i>()), vec),
            _mm256_cmpeq_epi32(_mm256_loadu_si256(cp.cast::<__m256i>()), vec),
        );
        if _mm256_testz_si256(bad, bad) == 0 {
            return true;
        }
        cp = cp.add(32);
        pp = pp.add(32);
        left -= 32;
    }
    if left == 0 {
        return false;
    }
    let ctail = std::slice::from_raw_parts(cp, left);
    let ptail = std::slice::from_raw_parts(pp, left);
    let (cchunks, crem) = ctail.as_chunks::<4>();
    let (pchunks, prem) = ptail.as_chunks::<4>();
    for (c, p) in cchunks.iter().zip(pchunks.iter()) {
        if u32::from_ne_bytes(*c) == target && u32::from_ne_bytes(*p) != target {
            return true;
        }
    }
    !crem.is_empty() && crem == &sentinel[..crem.len()] && prem != crem
}

/// Fast early-exit check equivalent to `unlanded_words(current, sentinel, Some(previous)) > 0`.
fn has_unlanded_word_with_prev(current: &[u8], sentinel: &[u8; 4], previous: &[u8]) -> bool {
    if current.len() == previous.len() {
        #[cfg(target_arch = "x86_64")]
        if current.len() >= 32 && has_avx2_readback() {
            // SAFETY: `has_avx2_readback()` verified AVX2 support at runtime
            // and `current.len() == previous.len()`.
            return unsafe { has_unlanded_word_with_prev_avx2(current, sentinel, previous) };
        }
        let target = u32::from_ne_bytes(*sentinel);
        let (cchunks, crem) = current.as_chunks::<4>();
        let (pchunks, prem) = previous.as_chunks::<4>();
        for (c, p) in cchunks.iter().zip(pchunks.iter()) {
            if u32::from_ne_bytes(*c) == target && u32::from_ne_bytes(*p) != target {
                return true;
            }
        }
        return !crem.is_empty() && crem == &sentinel[..crem.len()] && prem != crem;
    }
    unlanded_words(current, sentinel, Some(previous)) > 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn slices_agree_and_landed_avx2(low: &[u8], high: &[u8], sentinel: &[u8; 4]) -> bool {
    use std::arch::x86_64::*;
    let target = u32::from_ne_bytes(*sentinel);
    let vec = _mm256_set1_epi32(target as i32);
    let mut lp = low.as_ptr();
    let mut hp = high.as_ptr();
    let mut left = low.len();
    while left >= 128 {
        let l0 = _mm256_loadu_si256(lp.cast::<__m256i>());
        let h0 = _mm256_loadu_si256(hp.cast::<__m256i>());
        let l1 = _mm256_loadu_si256(lp.add(32).cast::<__m256i>());
        let h1 = _mm256_loadu_si256(hp.add(32).cast::<__m256i>());
        let l2 = _mm256_loadu_si256(lp.add(64).cast::<__m256i>());
        let h2 = _mm256_loadu_si256(hp.add(64).cast::<__m256i>());
        let l3 = _mm256_loadu_si256(lp.add(96).cast::<__m256i>());
        let h3 = _mm256_loadu_si256(hp.add(96).cast::<__m256i>());
        let diff = _mm256_or_si256(
            _mm256_or_si256(_mm256_xor_si256(l0, h0), _mm256_xor_si256(l1, h1)),
            _mm256_or_si256(_mm256_xor_si256(l2, h2), _mm256_xor_si256(l3, h3)),
        );
        let hits = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi32(l0, vec), _mm256_cmpeq_epi32(l1, vec)),
            _mm256_or_si256(_mm256_cmpeq_epi32(l2, vec), _mm256_cmpeq_epi32(l3, vec)),
        );
        let bad = _mm256_or_si256(diff, hits);
        if _mm256_testz_si256(bad, bad) == 0 {
            return false;
        }
        lp = lp.add(128);
        hp = hp.add(128);
        left -= 128;
    }
    while left >= 32 {
        let l = _mm256_loadu_si256(lp.cast::<__m256i>());
        let h = _mm256_loadu_si256(hp.cast::<__m256i>());
        let bad = _mm256_or_si256(_mm256_xor_si256(l, h), _mm256_cmpeq_epi32(l, vec));
        if _mm256_testz_si256(bad, bad) == 0 {
            return false;
        }
        lp = lp.add(32);
        hp = hp.add(32);
        left -= 32;
    }
    if left == 0 {
        return true;
    }
    let lrem = std::slice::from_raw_parts(lp, left);
    let hrem = std::slice::from_raw_parts(hp, left);
    let (lc, lt) = lrem.as_chunks::<4>();
    let (hc, ht) = hrem.as_chunks::<4>();
    for (l, h) in lc.iter().zip(hc.iter()) {
        let lw = u32::from_ne_bytes(*l);
        let hw = u32::from_ne_bytes(*h);
        if lw != hw || lw == target {
            return false;
        }
    }
    if lt != ht {
        return false;
    }
    if !lt.is_empty() && lt == &sentinel[..lt.len()] {
        return false;
    }
    true
}

/// Single-pass SIMD-friendly check that `low == high` and no 4-byte word (or
/// trailing sub-word) of `low` holds `sentinel`.
///
/// Returning `false` is always conservative: the caller falls through to the
/// full alternating-sentinel recopy loop.
fn slices_agree_and_landed(low: &[u8], high: &[u8], sentinel: &[u8; 4]) -> bool {
    debug_assert_eq!(low.len(), high.len());
    #[cfg(target_arch = "x86_64")]
    if low.len() >= 32 && has_avx2_readback() {
        // SAFETY: `has_avx2_readback()` verified AVX2 support at runtime.
        return unsafe { slices_agree_and_landed_avx2(low, high, sentinel) };
    }
    let target = u32::from_ne_bytes(*sentinel);
    let (low_chunks, low_tail) = low.as_chunks::<4>();
    let (high_chunks, high_tail) = high.as_chunks::<4>();
    let (low_blocks, low_rest) = low_chunks.as_chunks::<64>();
    let (high_blocks, high_rest) = high_chunks.as_chunks::<64>();
    for (lb, hb) in low_blocks.iter().zip(high_blocks.iter()) {
        let mut diff = 0u32;
        let mut hits = 0u32;
        for (l, h) in lb.iter().zip(hb.iter()) {
            let lw = u32::from_ne_bytes(*l);
            let hw = u32::from_ne_bytes(*h);
            diff |= lw ^ hw;
            hits += u32::from(lw == target);
        }
        if (diff | hits) != 0 {
            return false;
        }
    }
    for (l, h) in low_rest.iter().zip(high_rest.iter()) {
        let lw = u32::from_ne_bytes(*l);
        let hw = u32::from_ne_bytes(*h);
        if lw != hw || lw == target {
            return false;
        }
    }
    if low_tail != high_tail {
        return false;
    }
    if !low_tail.is_empty() && low_tail == &sentinel[..low_tail.len()] {
        return false;
    }
    true
}

/// Words of `current` that still hold `sentinel`. A word that held the same
/// value in `previous` (a copy pre-filled with the other sentinel) is data.
fn unlanded_words(current: &[u8], sentinel: &[u8; 4], previous: Option<&[u8]>) -> usize {
    let target = u32::from_ne_bytes(*sentinel);
    let (chunks, tail) = current.as_chunks::<4>();
    let mut missing = 0usize;
    match previous {
        None => {
            // Accumulate in `u32` over 64-word (256 B) blocks so LLVM stays in
            // 32-bit SIMD lanes (`pcmpeqd` + `psubd`) instead of widening every
            // comparison to `usize` (`u64`) per word.
            let (blocks, rest) = chunks.as_chunks::<64>();
            for block in blocks {
                let mut block_hits = 0u32;
                for chunk in block {
                    block_hits += u32::from(u32::from_ne_bytes(*chunk) == target);
                }
                missing += block_hits as usize;
            }
            for chunk in rest {
                missing += usize::from(u32::from_ne_bytes(*chunk) == target);
            }
            if !tail.is_empty() && tail == &sentinel[..tail.len()] {
                missing += 1;
            }
        }
        Some(prev) => {
            if prev.len() == current.len() {
                let (prev_chunks, prev_tail) = prev.as_chunks::<4>();
                let (blocks, rest) = chunks.as_chunks::<64>();
                let (prev_blocks, prev_rest) = prev_chunks.as_chunks::<64>();
                for (block, prev_block) in blocks.iter().zip(prev_blocks.iter()) {
                    let mut block_hits = 0u32;
                    for (chunk, prev_chunk) in block.iter().zip(prev_block.iter()) {
                        block_hits += u32::from(
                            u32::from_ne_bytes(*chunk) == target
                                && u32::from_ne_bytes(*prev_chunk) != target,
                        );
                    }
                    missing += block_hits as usize;
                }
                for (chunk, prev_chunk) in rest.iter().zip(prev_rest.iter()) {
                    missing += usize::from(
                        u32::from_ne_bytes(*chunk) == target
                            && u32::from_ne_bytes(*prev_chunk) != target,
                    );
                }
                if !tail.is_empty() && tail == &sentinel[..tail.len()] && prev_tail != tail {
                    missing += 1;
                }
            } else {
                for (index, chunk) in chunks.iter().enumerate() {
                    if u32::from_ne_bytes(*chunk) == target
                        && prev.get(index * 4..index * 4 + 4) != Some(chunk.as_slice())
                    {
                        missing += 1;
                    }
                }
                if !tail.is_empty() && tail == &sentinel[..tail.len()] {
                    let off = chunks.len() * 4;
                    if prev.get(off..off + tail.len()) != Some(tail) {
                        missing += 1;
                    }
                }
            }
        }
    }
    missing
}

/// The CPU fault double: replace chosen copies with zeros, with the bytes of
/// the copy before them at the same site, or with nothing landed.
///
/// A plan comes from [`fault::install`], which arms it on the installing
/// thread. Copy `n` (1-based, per site) is faulted when `n >= first` and
/// `(n - first) % every < count`; `count` defaults to 1 and `every` to never
/// repeating.
pub(crate) mod fault {
    use super::Site;
    #[cfg(test)]
    use std::collections::HashMap;

    #[cfg(test)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Kind {
        /// The copy wrote zeros.
        Zeros,
        /// The copy left the bytes the previous copy at this site returned
        /// (the reused driver staging buffer).
        Previous,
        /// The copy's data never landed: the destination keeps its pre-fill.
        Unlanded,
    }

    #[cfg(test)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Plan {
        /// Bit [`Plan::bit`] of a site set faults that site; every bit set
        /// (`*`) faults every site.
        pub(crate) sites: u64,
        pub(crate) kind: Kind,
        pub(crate) first: u64,
        pub(crate) count: u64,
        pub(crate) every: u64,
    }

    const _: () = assert!(Site::ALL.len() <= u64::BITS as usize);

    #[cfg(test)]
    impl Plan {
        pub(crate) fn bit(site: Site) -> u64 {
            1 << site as u32
        }

        pub(crate) fn parse(text: &str) -> anyhow::Result<Plan> {
            let parts: Vec<&str> = text.split(':').collect();
            if !(3..=5).contains(&parts.len()) {
                anyhow::bail!(
                    "want <site[,site…]|*>:<kind>:<first>[:<count>[:<every>]], got {text:?}"
                );
            }
            let sites = match parts[0] {
                "*" => u64::MAX,
                names => names.split(',').try_fold(0, |sites, name| {
                    Site::named(name)
                        .map(|site| sites | Plan::bit(site))
                        .ok_or_else(|| anyhow::anyhow!("unknown readback site {name:?}"))
                })?,
            };
            let kind = match parts[1] {
                "zeros" => Kind::Zeros,
                "previous" => Kind::Previous,
                "unlanded" => Kind::Unlanded,
                other => anyhow::bail!("unknown fault kind {other:?}"),
            };
            let number = |at: usize, default: u64| -> anyhow::Result<u64> {
                parts.get(at).map_or(Ok(default), |text| {
                    text.parse::<u64>()
                        .ok()
                        .filter(|value| *value > 0)
                        .ok_or_else(|| anyhow::anyhow!("{text:?} is not a positive count"))
                })
            };
            Ok(Plan {
                sites,
                kind,
                first: number(2, 1)?,
                count: number(3, 1)?,
                every: number(4, u64::MAX)?,
            })
        }

        fn faults(&self, copy: u64) -> bool {
            copy >= self.first && (copy - self.first) % self.every < self.count
        }
    }

    #[cfg(test)]
    struct State {
        plan: Plan,
        copies: HashMap<Site, u64>,
        last: HashMap<Site, Vec<u8>>,
        injected: u64,
    }

    #[cfg(test)]
    impl State {
        fn new(plan: Plan) -> State {
            State {
                plan,
                copies: HashMap::new(),
                last: HashMap::new(),
                injected: 0,
            }
        }

        /// Apply the plan to one copy; the copy's per-site number when it was
        /// faulted.
        fn apply(
            &mut self,
            site: Site,
            bytes: &mut [u8],
            unland: &dyn Fn(&mut [u8]),
        ) -> Option<u64> {
            if self.plan.sites & Plan::bit(site) == 0 {
                return None;
            }
            let copy = self.copies.entry(site).or_insert(0);
            *copy += 1;
            let copy = *copy;
            let landed = bytes.to_vec();
            let faulted = self.plan.faults(copy);
            if faulted {
                match self.plan.kind {
                    Kind::Zeros => bytes.fill(0),
                    Kind::Unlanded => unland(bytes),
                    Kind::Previous => {
                        let last = self.last.get(&site).map(Vec::as_slice).unwrap_or(&[]);
                        bytes.fill(0);
                        let n = last.len().min(bytes.len());
                        bytes[..n].copy_from_slice(&last[..n]);
                    }
                }
                self.injected += 1;
            }
            self.last.insert(site, landed);
            faulted.then_some(copy)
        }
    }

    #[cfg(test)]
    thread_local! {
        static LOCAL: std::cell::RefCell<Option<State>> = const { std::cell::RefCell::new(None) };
    }

    /// Whether a fault double plan is currently installed on this thread.
    /// Compiles to a constant `false` in production builds.
    #[inline]
    pub(super) fn is_active() -> bool {
        #[cfg(test)]
        {
            LOCAL.with(|local| local.borrow().is_some())
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    /// Fault `bytes`, one copy at `site`, when a test plan installed on this
    /// thread says so. `unland` restores the copy's pre-fill.
    pub(super) fn inject(site: Site, bytes: &mut [u8], unland: impl Fn(&mut [u8])) {
        #[cfg(test)]
        LOCAL.with(|local| {
            if let Some(state) = local.borrow_mut().as_mut() {
                state.apply(site, bytes, &unland);
            }
        });
        #[cfg(not(test))]
        let _ = (site, bytes, unland);
    }

    /// A thread's installed test plan; dropping it removes the plan.
    #[cfg(test)]
    pub(crate) struct Installed(());

    #[cfg(test)]
    impl Installed {
        /// How many copies the plan has faulted so far.
        pub(crate) fn injected(&self) -> u64 {
            LOCAL.with(|local| local.borrow().as_ref().map_or(0, |state| state.injected))
        }
    }

    #[cfg(test)]
    impl Drop for Installed {
        fn drop(&mut self) {
            LOCAL.with(|local| local.borrow_mut().take());
        }
    }

    /// Install `plan` on this thread until the returned guard drops.
    #[cfg(test)]
    pub(crate) fn install(plan: Plan) -> Installed {
        LOCAL.with(|local| *local.borrow_mut() = Some(State::new(plan)));
        Installed(())
    }
}

/// The failure-only evidence probe for a completion row whose copies never
/// landed. It is never on a healthy read path and never feeds bytes back.
pub(crate) mod diagnose;

#[cfg(test)]
mod batched_d2h_unit_tests {
    use super::*;

    #[test]
    fn unlanded_words_blocked_matches_scalar_reference() {
        let s0 = SENTINELS[0].to_le_bytes();
        // Cover > 64 words (multiple 256 B SIMD blocks) plus 0..=3 tail bytes.
        for tail_len in 0..4usize {
            let len = 64 * 4 * 3 + 7 * 4 + tail_len;
            let mut cur = vec![0x11u8; len];
            let mut prev = vec![0x22u8; len];
            // Place sentinel hits at block boundaries (word 0, 63, 64, 192, tail).
            for w in [0usize, 63, 64, 127, 128, 192, 198] {
                cur[w * 4..w * 4 + 4].copy_from_slice(&s0);
            }
            // Mark two of those words as real data (also present in `prev`).
            for w in [63usize, 128] {
                prev[w * 4..w * 4 + 4].copy_from_slice(&s0);
            }
            if tail_len > 0 {
                let off = len - tail_len;
                cur[off..].copy_from_slice(&s0[..tail_len]);
                if tail_len == 2 {
                    prev[off..].copy_from_slice(&s0[..tail_len]);
                }
            }
            let expected_none = 7 + usize::from(tail_len > 0);
            let expected_prev = 5 + usize::from(tail_len > 0 && tail_len != 2);
            assert_eq!(unlanded_words(&cur, &s0, None), expected_none);
            assert_eq!(unlanded_words(&cur, &s0, Some(&prev)), expected_prev);
        }
    }

    #[test]
    fn agree_fast_path_matches_full_loop_across_sentinels_tails_and_faults() {
        let s0 = SENTINELS[0].to_le_bytes();
        let s1 = SENTINELS[1].to_le_bytes();

        for len in [0usize, 1, 2, 3, 4, 7, 255, 256, 257, 260, 1024, 1027] {
            // 1. Healthy identical copies, including legitimate SENTINELS[1]
            // words at 4-byte boundaries: fast path accepts copy 1 with zero
            // recopies.
            let mut payload = vec![0x42u8; len];
            if len >= 8 {
                let aligned_end = len & !3;
                payload[0..4].copy_from_slice(&s1);
                payload[aligned_end - 4..aligned_end].copy_from_slice(&s1);
            }
            assert!(slices_agree_and_landed(&payload, &payload, &s0));
            let mut low = payload.clone();
            let mut high = payload.clone();
            let mut recopies = 0usize;
            let accepted =
                settle_two_slices_from(Site::FeedbackFrame, &mut low, &mut high, 2, 0, |_| {
                    recopies += 1;
                    Ok(())
                })
                .unwrap();
            assert_eq!(accepted, 1);
            assert_eq!(recopies, 0);

            // 2. Single-byte disagreement anywhere -> fast path rejects and
            // slow loop recopies to settle on the true payload.
            if len > 0 {
                for diff_at in [0usize, len / 2, len - 1] {
                    let mut low = payload.clone();
                    let mut high = payload.clone();
                    high[diff_at] ^= 0xFF;
                    assert!(!slices_agree_and_landed(&low, &high, &s0));
                    let mut recopies = 0usize;
                    let accepted = settle_two_slices_from(
                        Site::FeedbackFrame,
                        &mut low,
                        &mut high,
                        2,
                        0,
                        |slot| {
                            recopies += 1;
                            slot.copy_from_slice(&payload);
                            Ok(())
                        },
                    )
                    .unwrap();
                    let chosen = if accepted == 0 { &low } else { &high };
                    assert_eq!(chosen, &payload);
                    assert!(recopies >= 1);
                }
            }

            // 3. Legitimate SENTINELS[0] payload bytes -> fast path declines
            // conservatively and slow loop settles identically.
            if len >= 4 {
                let mut s0_payload = payload.clone();
                s0_payload[0..4].copy_from_slice(&s0);
                assert!(!slices_agree_and_landed(&s0_payload, &s0_payload, &s0));
                let mut low = s0_payload.clone();
                let mut high = s0_payload.clone();
                let mut recopies = 0usize;
                let accepted = settle_two_slices_from(
                    Site::FeedbackFrame,
                    &mut low,
                    &mut high,
                    2,
                    0,
                    |slot| {
                        recopies += 1;
                        slot.copy_from_slice(&s0_payload);
                        Ok(())
                    },
                )
                .unwrap();
                let chosen = if accepted == 0 { &low } else { &high };
                assert_eq!(chosen, &s0_payload);
                assert!(recopies >= 1);
            }
        }

        // 4. Installed fault plan bypasses the fast path so fault injection
        // still fires on ready copies.
        let plan = fault::Plan::parse("feedback-frame:zeros:1:1").unwrap();
        let guard = fault::install(plan);
        let payload = vec![0x55u8; 512];
        let mut low = payload.clone();
        let mut high = payload.clone();
        let mut recopies = 0usize;
        let accepted =
            settle_two_slices_from(Site::FeedbackFrame, &mut low, &mut high, 2, 0, |slot| {
                recopies += 1;
                slot.copy_from_slice(&payload);
                Ok(())
            })
            .unwrap();
        assert_eq!(guard.injected(), 1);
        assert!(recopies >= 1);
        let chosen = if accepted == 0 { &low } else { &high };
        assert_eq!(chosen, &payload);
    }

    #[test]
    fn read_mapped_host_with_settles_exact_bytes_and_preserves_fault_injection() {
        let staging = Staging::default();
        // Small frame (<= CHUNK): realistic 32-slot x 7-depth FP32 proposal_confidence half-frame.
        let small: Vec<f32> = (0..(32 * 7))
            .map(|i| ((i % 97) as f32 + 0.5) / 100.0)
            .collect();
        let small_bytes = std::mem::size_of_val(small.as_slice());
        // SAFETY: `small` lives for the duration of the call and is read-only.
        let decoded_small = unsafe {
            read_mapped_host_into_staging(
                &staging,
                Site::FeedbackFrame,
                small_bytes,
                small.as_ptr() as u64,
                |raw| {
                    Ok(raw
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect::<Vec<f32>>())
                },
            )
        }
        .expect("mapped host small read");
        assert_eq!(decoded_small, small);

        // Large buffer (> CHUNK): exercises the heap-backed fallback path.
        let large: Vec<u8> = (0..(CHUNK + 128))
            .map(|i| ((i * 31) ^ 0xA5) as u8)
            .collect();
        // SAFETY: `large` lives for the duration of the call and is read-only.
        let decoded_large = unsafe {
            read_mapped_host_into_staging(
                &staging,
                Site::FeedbackFrame,
                large.len(),
                large.as_ptr() as u64,
                |raw| Ok(raw.to_vec()),
            )
        }
        .expect("mapped host large read");
        assert_eq!(decoded_large, large);

        // Fault injection must still fire and recopy cleanly through `settle`.
        let plan = fault::Plan::parse("feedback-frame:zeros:1:1").unwrap();
        let guard = fault::install(plan);
        // SAFETY: `small` lives for the duration of the call and is read-only.
        let recovered = unsafe {
            read_mapped_host_into_staging(
                &staging,
                Site::FeedbackFrame,
                small_bytes,
                small.as_ptr() as u64,
                |raw| {
                    Ok(raw
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect::<Vec<f32>>())
                },
            )
        }
        .expect("mapped host recopy after injected zero fault");
        assert_eq!(guard.injected(), 1);
        assert_eq!(recovered, small);

        // `Witness::Landed` stack fast path also returns exact bytes without
        // touching the staging mutex.
        // SAFETY: `small` lives for the duration of the call and is read-only.
        let landed_small = unsafe {
            read_mapped_host_into_staging(
                &staging,
                Site::CompletionTable,
                small_bytes,
                small.as_ptr() as u64,
                |raw| {
                    Ok(raw
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect::<Vec<f32>>())
                },
            )
        }
        .expect("mapped host landed read");
        assert_eq!(landed_small, small);
    }

    #[test]
    fn feedback_frames_up_to_16k_use_lock_free_stack_path() {
        // Half-frame byte extents for `float32[2, slots, depth]` feedback
        // buffers at depth 15: C=1 (1 slot), C=128 (32/64/128 local rows) and
        // C=256 (256 fleet rows). Every one of these must stay off the
        // Staging mutex/arena path.
        for slots in [1usize, 32, 64, 128, 256] {
            let len = slots * 15 * 4;
            assert!(
                len <= MAPPED_HOST_FEEDBACK_STACK_LIMIT,
                "feedback frame {len} B must fit the lock-free feedback stack path"
            );
            let payload: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(31) ^ 0xA5) & 0xff) as u8)
                .collect();
            let staging = Staging::default();
            // SAFETY: `payload` lives through the call and is read-only.
            let decoded = unsafe {
                read_mapped_host_into_staging(
                    &staging,
                    Site::FeedbackFrame,
                    len,
                    payload.as_ptr() as u64,
                    |raw| Ok(raw.to_vec()),
                )
            }
            .expect("mapped host feedback frame");
            assert_eq!(decoded, payload, "exact bytes at len {len}");
            assert!(
                staging.0.lock().unwrap().is_none(),
                "len {len} must not allocate a staging arena"
            );
        }

        // The exact 16 KiB boundary is still stack-served; the Agree witness
        // compares two stack copies and returns the exact bytes.
        let at_limit: Vec<u8> = (0..MAPPED_HOST_FEEDBACK_STACK_LIMIT)
            .map(|i| (i & 0xff) as u8)
            .collect();
        let staging = Staging::default();
        // SAFETY: `at_limit` lives through the call and is read-only.
        let decoded = unsafe {
            read_mapped_host_into_staging(
                &staging,
                Site::FeedbackFrame,
                at_limit.len(),
                at_limit.as_ptr() as u64,
                |raw| Ok(raw.to_vec()),
            )
        }
        .expect("16 KiB feedback frame");
        assert_eq!(decoded, at_limit);
        assert!(staging.0.lock().unwrap().is_none());

        // Above 16 KiB, feedback frames fall back to the settled Staging path.
        let over_limit: Vec<u8> = (0..MAPPED_HOST_FEEDBACK_STACK_LIMIT + 4)
            .map(|i| ((i.wrapping_mul(17) ^ 0x5A) & 0xff) as u8)
            .collect();
        let staging_over = Staging::default();
        // SAFETY: `over_limit` lives through the call and is read-only.
        let decoded_over = unsafe {
            read_mapped_host_into_staging(
                &staging_over,
                Site::FeedbackFrame,
                over_limit.len(),
                over_limit.as_ptr() as u64,
                |raw| Ok(raw.to_vec()),
            )
        }
        .expect("over-16 KiB feedback frame fallback");
        assert_eq!(decoded_over, over_limit);
        assert!(
            staging_over.0.lock().unwrap().is_some(),
            "frames above 16 KiB must use the Staging arena fallback"
        );

        // Non-feedback sites above the generic 4 KiB stack limit keep using the
        // Staging arena path rather than the 16 KiB feedback instantiation.
        let non_fb: Vec<u8> = (0..MAPPED_HOST_STACK_LIMIT + 4)
            .map(|i| (i & 0xff) as u8)
            .collect();
        let staging_non_fb = Staging::default();
        // SAFETY: `non_fb` lives through the call and is read-only.
        let decoded_non_fb = unsafe {
            read_mapped_host_into_staging(
                &staging_non_fb,
                Site::CompletionRow,
                non_fb.len(),
                non_fb.as_ptr() as u64,
                |raw| Ok(raw.to_vec()),
            )
        }
        .expect("non-feedback >4 KiB read fallback");
        assert_eq!(decoded_non_fb, non_fb);
        assert!(
            staging_non_fb.0.lock().unwrap().is_some(),
            "non-feedback reads above 4 KiB must stay off the 16 KiB feedback stack"
        );
    }

    #[test]
    fn avx2_fill_scan_and_agree_match_scalar_across_lengths_and_positions() {
        let sentinel = SENTINELS[0].to_le_bytes();
        let lengths = [
            0usize, 1, 2, 3, 4, 5, 31, 32, 33, 63, 64, 65, 127, 128, 129, 131, 159, 160, 163, 255,
            256, 257, 259, 4097,
        ];
        for len in lengths {
            // fill_with must match byte-by-byte cyclic pattern for every length.
            let mut buf = vec![0u8; len];
            fill_with(&mut buf, &sentinel);
            for (i, &b) in buf.iter().enumerate() {
                assert_eq!(b, sentinel[i % 4], "fill_with mismatch len={len} i={i}");
            }
            if len > 0 {
                assert!(
                    has_unlanded_word(&buf, &sentinel),
                    "sentinel-filled len={len} must report unlanded"
                );
            } else {
                assert!(!has_unlanded_word(&buf, &sentinel));
            }

            // Clean buffer without sentinel words or matching partial tail.
            let mut low: Vec<u8> = (0..len).map(|i| ((i * 37 + 13) & 0xff) as u8).collect();
            for chunk in low.chunks_exact_mut(4) {
                if chunk == sentinel {
                    chunk[0] ^= 0x01;
                }
            }
            let rem = len % 4;
            if rem > 0 && low[len - rem..] == sentinel[..rem] {
                low[len - 1] ^= 0x01;
            }
            let high = low.clone();
            assert_eq!(
                has_unlanded_word(&low, &sentinel),
                unlanded_words(&low, &sentinel, None) > 0,
                "clean scan parity len={len}"
            );
            assert!(
                slices_agree_and_landed(&low, &high, &sentinel),
                "clean agree len={len}"
            );

            // Single-byte mismatch at start, middle, and end.
            if len > 0 {
                for pos in [0, len / 2, len - 1] {
                    let mut bad_high = high.clone();
                    bad_high[pos] ^= 0x80;
                    assert!(
                        !slices_agree_and_landed(&low, &bad_high, &sentinel),
                        "mismatch len={len} pos={pos}"
                    );
                }
            }

            // Sentinel word at aligned positions across AVX2/tail boundaries.
            if len >= 4 {
                let last_word = (len / 4 - 1) * 4;
                for off in [0, 32.min(last_word), 124.min(last_word), last_word] {
                    let mut poisoned = low.clone();
                    poisoned[off..off + 4].copy_from_slice(&sentinel);
                    assert!(
                        has_unlanded_word(&poisoned, &sentinel),
                        "poisoned scan len={len} off={off}"
                    );
                    assert!(
                        !slices_agree_and_landed(&poisoned, &poisoned, &sentinel),
                        "poisoned agree len={len} off={off}"
                    );
                }
            }
            // Partial sentinel tail (`len % 4 != 0`).
            if rem > 0 {
                let mut tail_poison = low.clone();
                tail_poison[len - rem..].copy_from_slice(&sentinel[..rem]);
                assert!(
                    has_unlanded_word(&tail_poison, &sentinel),
                    "partial tail scan len={len}"
                );
                assert!(
                    !slices_agree_and_landed(&tail_poison, &tail_poison, &sentinel),
                    "partial tail agree len={len}"
                );
            }
        }
    }

    #[test]
    fn settle_stream_with_fuses_agree_copies_into_single_sync_and_preserves_fault_and_leak_safety()
    {
        struct FakeStreamOps {
            payload: Vec<u8>,
            copies: usize,
            syncs: usize,
            fail_sync_at: Option<usize>,
        }
        impl PinnedD2hOps for FakeStreamOps {
            fn copy_dtoh_async(&mut self, _stream: u64, dst: &mut [u8], _src: u64) -> Result<()> {
                self.copies += 1;
                dst.copy_from_slice(&self.payload[..dst.len()]);
                Ok(())
            }
            fn event_record(&mut self, _event: u64, _stream: u64) -> Result<()> {
                Ok(())
            }
            fn event_sync(&mut self, _event: u64) -> Result<()> {
                Ok(())
            }
            fn stream_sync(&mut self, _stream: u64) -> Result<()> {
                self.syncs += 1;
                if self.fail_sync_at.is_some_and(|at| self.syncs >= at) {
                    anyhow::bail!("injected stream_sync failure");
                }
                Ok(())
            }
        }

        let payload: Vec<u8> = (0..1024).map(|i| ((i * 37) ^ 0x5A) as u8).collect();
        let mut arena = Some(Pinned::new(4096).unwrap());

        // 1. Healthy `Witness::Agree`: 2 async copies fused behind ONE `stream_sync`.
        let mut ops = FakeStreamOps {
            payload: payload.clone(),
            copies: 0,
            syncs: 0,
            fail_sync_at: None,
        };
        let accepted = settle_stream_with(
            &mut ops,
            Site::FeedbackFrame,
            7,
            &mut arena,
            payload.len(),
            0x1000,
        )
        .unwrap();
        assert_eq!(ops.copies, 2, "Agree site must enqueue two copies");
        assert_eq!(
            ops.syncs, 1,
            "Agree site must fuse both initial copies behind one stream_sync"
        );
        assert_eq!(
            &arena.as_ref().unwrap().as_slice()[accepted..accepted + payload.len()],
            payload.as_slice()
        );

        // 2. Healthy `Witness::Landed`: 1 async copy behind ONE `stream_sync`.
        let mut landed_ops = FakeStreamOps {
            payload: payload.clone(),
            copies: 0,
            syncs: 0,
            fail_sync_at: None,
        };
        let accepted_landed = settle_stream_with(
            &mut landed_ops,
            Site::CompletionTable,
            7,
            &mut arena,
            payload.len(),
            0x2000,
        )
        .unwrap();
        assert_eq!((landed_ops.copies, landed_ops.syncs), (1, 1));
        assert_eq!(
            &arena.as_ref().unwrap().as_slice()[accepted_landed..accepted_landed + payload.len()],
            payload.as_slice()
        );

        // 3. Fault injection triggers recopy and still settles exact bytes.
        let plan = fault::Plan::parse("feedback-frame:zeros:1:1").unwrap();
        let guard = fault::install(plan);
        let mut fault_ops = FakeStreamOps {
            payload: payload.clone(),
            copies: 0,
            syncs: 0,
            fail_sync_at: None,
        };
        let recovered = settle_stream_with(
            &mut fault_ops,
            Site::FeedbackFrame,
            7,
            &mut arena,
            payload.len(),
            0x1000,
        )
        .unwrap();
        assert_eq!(guard.injected(), 1);
        assert!(
            fault_ops.copies >= 3,
            "fault must trigger at least one recopy"
        );
        assert!(fault_ops.syncs >= 2);
        assert_eq!(
            &arena.as_ref().unwrap().as_slice()[recovered..recovered + payload.len()],
            payload.as_slice()
        );
        drop(guard);

        // 4. Persistent `stream_sync` failure detaches and leaks the unproven arena (#563).
        let mut err_ops = FakeStreamOps {
            payload: payload.clone(),
            copies: 0,
            syncs: 0,
            fail_sync_at: Some(1),
        };
        let err = settle_stream_with(
            &mut err_ops,
            Site::FeedbackFrame,
            7,
            &mut arena,
            payload.len(),
            0x1000,
        );
        assert!(err.is_err());
        assert!(
            arena.is_none(),
            "unproven in-flight arena must be detached and leaked on failed drain"
        );
    }

    #[test]
    fn ahead_arena_bytes_pre_sizes_full_frame_without_mid_ramp_reallocation() {
        // C1 -> C16 -> C64 -> C512 ramp with full 512-lane frame_bytes = 98,304 B:
        // first allocation picks 256 KiB and never reallocates as rows grow.
        let full_frame = 512 * 192;
        let first = ahead_arena_bytes(192, full_frame);
        assert_eq!(first, 256 << 10);
        for active_bytes in [192usize, 16 * 192, 64 * 192, 256 * 192, full_frame] {
            let want = ahead_arena_bytes(active_bytes, full_frame);
            assert!(
                want <= first,
                "active_bytes={active_bytes} wanted {want} > {first}"
            );
        }
        // Small feedback/pending/header slots get AHEAD_MIN_ARENA (64 KiB) immediately.
        assert_eq!(ahead_arena_bytes(64, 0), AHEAD_MIN_ARENA);
        assert_eq!(ahead_arena_bytes(16 << 10, 0), AHEAD_MIN_ARENA);
    }

    #[test]
    fn avx2_readback_fastpaths_match_scalar_across_lengths_and_faults() {
        let s0 = SENTINELS[0].to_le_bytes();
        let s1 = SENTINELS[1].to_le_bytes();

        // 1) Exhaustive length sweep (0..=260, covering <32, 32..128, 128, >128, tails).
        for len in 0..=260usize {
            let mut cur: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(29) ^ 0x13) & 0x7F) as u8)
                .collect();
            let mut prev = cur.clone();

            assert_eq!(
                has_unlanded_word(&cur, &s0),
                unlanded_words(&cur, &s0, None) > 0,
                "clean none len={len}"
            );
            assert_eq!(
                has_unlanded_word_with_prev(&cur, &s1, &prev),
                unlanded_words(&cur, &s1, Some(&prev)) > 0,
                "clean prev len={len}"
            );
            assert_eq!(
                slices_agree_and_landed(&cur, &prev, &s0),
                unlanded_words(&cur, &s0, None) == 0 && cur == prev,
                "clean agree len={len}"
            );

            // Inject sentinel at every 4-byte word boundary on short/medium lengths
            // and at strategic boundaries on longer lengths.
            let words = len / 4;
            let probes: Vec<usize> = if words <= 34 {
                (0..words).collect()
            } else {
                vec![0, 1, 7, 8, 15, 16, 31, 32, words - 2, words - 1]
            };
            for w in probes {
                let off = w * 4;
                // Only `cur` has s1 -> unlanded!
                cur[off..off + 4].copy_from_slice(&s1);
                assert!(
                    has_unlanded_word(&cur, &s1),
                    "single s1 none len={len} w={w}"
                );
                assert!(
                    has_unlanded_word_with_prev(&cur, &s1, &prev),
                    "single s1 prev!=s1 len={len} w={w}"
                );
                // Both `cur` and `prev` hold s1 -> legitimate data, NOT unlanded!
                prev[off..off + 4].copy_from_slice(&s1);
                assert!(
                    !has_unlanded_word_with_prev(&cur, &s1, &prev),
                    "shared s1 data len={len} w={w}"
                );
                assert_eq!(unlanded_words(&cur, &s1, Some(&prev)), 0);
                // Restore.
                cur[off..off + 4].fill(0x21);
                prev[off..off + 4].fill(0x21);
            }

            // Trailing partial-word (<4 B) sentinel parity with and without prev match.
            let rem = len % 4;
            if rem > 0 {
                cur[len - rem..].copy_from_slice(&s1[..rem]);
                prev[len - rem..].fill(0x11);
                assert!(
                    has_unlanded_word_with_prev(&cur, &s1, &prev),
                    "partial tail unlanded len={len}"
                );
                prev[len - rem..].copy_from_slice(&s1[..rem]);
                assert!(
                    !has_unlanded_word_with_prev(&cur, &s1, &prev),
                    "partial tail shared data len={len}"
                );
            }
        }

        // 2) Mismatched-length fallback parity for `has_unlanded_word_with_prev`.
        let mut short_cur = vec![0x22u8; 64];
        short_cur[60..64].copy_from_slice(&s1);
        assert!(has_unlanded_word_with_prev(&short_cur, &s1, &[0x22u8; 32]));
        let mut long_prev = vec![0x22u8; 72];
        long_prev[60..64].copy_from_slice(&s1);
        assert!(!has_unlanded_word_with_prev(&short_cur, &s1, &long_prev));

        // 3) `Witness::Landed` read-ahead (`ready=1`) and synchronous (`ready=0`) fast paths.
        for len in [32usize, 48, 64, 96, 128, 192, 4096] {
            let payload: Vec<u8> = (0..len).map(|i| ((i * 17 + 3) & 0x7F) as u8).collect();
            let mut low = payload.clone();
            let mut high = vec![0u8; len];
            let mut copies = 0usize;
            let accepted =
                settle_two_slices_from(Site::CompletionHeader, &mut low, &mut high, 1, 0, |_| {
                    copies += 1;
                    Ok(())
                })
                .unwrap();
            assert_eq!(accepted, 0);
            assert_eq!(copies, 0, "ready=1 Landed fast path must take 0 copies");

            // Non-ahead `Witness::Landed` (`ready=0`): 1 copy.
            let mut low2 = vec![0u8; len];
            let mut high2 = vec![0u8; len];
            let mut copies2 = 0usize;
            let accepted2 = settle_two_slices_from(
                Site::CompletionTable,
                &mut low2,
                &mut high2,
                0,
                0,
                |slot| {
                    copies2 += 1;
                    slot.copy_from_slice(&payload);
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(accepted2, 0);
            assert_eq!(copies2, 1);
            assert_eq!(low2, payload);

            // Non-ahead `Witness::Agree` (`ready=0`): 2 copies, including payload
            // that legitimately contains BOTH `SENTINELS[0]` and `SENTINELS[1]`.
            let mut tricky = payload.clone();
            tricky[0..4].copy_from_slice(&s0);
            tricky[len - 4..len].copy_from_slice(&s1);
            let mut low3 = vec![0u8; len];
            let mut high3 = vec![0u8; len];
            let mut copies3 = 0usize;
            let accepted3 =
                settle_two_slices_from(Site::FeedbackFrame, &mut low3, &mut high3, 0, 0, |slot| {
                    copies3 += 1;
                    slot.copy_from_slice(&tricky);
                    Ok(())
                })
                .unwrap();
            // Copy 0 (low, s0) sees s0 -> unlanded; Copy 1 (high, s1) sees s1 also in low -> landed;
            // Copy 2 (low, s0) agrees with high -> accepted half 0!
            assert_eq!(accepted3, 0);
            assert_eq!(copies3, 3);
            assert_eq!(low3, tricky);

            // Clean non-ahead `Witness::Agree`: exactly 2 copies, accepted half 1.
            let mut low4 = vec![0u8; len];
            let mut high4 = vec![0u8; len];
            let mut copies4 = 0usize;
            let accepted4 =
                settle_two_slices_from(Site::FeedbackFrame, &mut low4, &mut high4, 0, 0, |slot| {
                    copies4 += 1;
                    slot.copy_from_slice(&payload);
                    Ok(())
                })
                .unwrap();
            assert_eq!(accepted4, 1);
            assert_eq!(copies4, 2);
            assert_eq!(high4, payload);
        }

        // 4) `copy_landed_restore_header` healthy + exact unlanded count.
        let mut dst = vec![0u8; 64];
        let clean = vec![0x33u8; 64];
        copy_landed_restore_header(&mut dst, &clean).unwrap();
        assert_eq!(dst, clean);
        let mut bad = clean.clone();
        bad[8..12].copy_from_slice(&RESTORE_HEADER_SENTINEL.to_le_bytes());
        bad[60..64].copy_from_slice(&RESTORE_HEADER_SENTINEL.to_le_bytes());
        let err = copy_landed_restore_header(&mut dst, &bad).unwrap_err();
        let unsettled = err.downcast_ref::<Unsettled>().unwrap();
        assert_eq!(unsettled.unlanded, 2);
        assert_eq!(unsettled.copies, 1);
        assert_eq!(unsettled.disagreements, 0);
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark for readback AVX2 Landed/Agree and 32B-threshold fast paths"]
    fn bench_readback_avx2_fastpaths() {
        let s0 = SENTINELS[0].to_le_bytes();
        let s1 = SENTINELS[1].to_le_bytes();

        // Scalar baseline helper mirroring pre-PR behavior for `< 128 B`.
        fn old_slices_agree_scalar(low: &[u8], high: &[u8], sentinel: &[u8; 4]) -> bool {
            let target = u32::from_ne_bytes(*sentinel);
            let (lc, lt) = low.as_chunks::<4>();
            let (hc, ht) = high.as_chunks::<4>();
            for (l, h) in lc.iter().zip(hc.iter()) {
                let lw = u32::from_ne_bytes(*l);
                let hw = u32::from_ne_bytes(*h);
                if lw != hw || lw == target {
                    return false;
                }
            }
            lt == ht && (lt.is_empty() || lt != &sentinel[..lt.len()])
        }

        // 1) 64 B CompletionHeader (`Witness::Landed` scan): AVX2 `has_unlanded_word`
        // (>= 32 B) vs scalar `unlanded_words` (apples-to-apples, excluding
        // `#[cfg(test)]`-only `fault::is_active()` TLS overhead).
        let hdr_iters = 400_000u32;
        let hdr_low = [0x33u8; 64];
        let mut hdr_new_ns = 0.0f64;
        let mut hdr_old_ns = 0.0f64;
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            for _ in 0..(hdr_iters / 20) {
                let miss = has_unlanded_word(std::hint::black_box(&hdr_low), &s0);
                std::hint::black_box(miss);
            }
            hdr_new_ns += t0.elapsed().as_secs_f64() * 1e9;

            let t1 = std::time::Instant::now();
            for _ in 0..(hdr_iters / 20) {
                let miss = unlanded_words(std::hint::black_box(&hdr_low), &s0, None) > 0;
                std::hint::black_box(miss);
            }
            hdr_old_ns += t1.elapsed().as_secs_f64() * 1e9;
        }
        let hdr_new_ns = hdr_new_ns / f64::from(hdr_iters);
        let hdr_old_ns = hdr_old_ns / f64::from(hdr_iters);

        // 2) 64 B FeedbackFrame (`Witness::Agree` ready=2).
        let fb_iters = 400_000u32;
        let fb_low = [0x2Au8; 64];
        let fb_high = [0x2Au8; 64];
        let mut fb_new_ns = 0.0f64;
        let mut fb_old_ns = 0.0f64;
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            for _ in 0..(fb_iters / 20) {
                std::hint::black_box(slices_agree_and_landed(
                    std::hint::black_box(&fb_low),
                    std::hint::black_box(&fb_high),
                    &s0,
                ));
            }
            fb_new_ns += t0.elapsed().as_secs_f64() * 1e9;

            let t1 = std::time::Instant::now();
            for _ in 0..(fb_iters / 20) {
                std::hint::black_box(old_slices_agree_scalar(
                    std::hint::black_box(&fb_low),
                    std::hint::black_box(&fb_high),
                    &s0,
                ));
            }
            fb_old_ns += t1.elapsed().as_secs_f64() * 1e9;
        }
        let fb_new_ns = fb_new_ns / f64::from(fb_iters);
        let fb_old_ns = fb_old_ns / f64::from(fb_iters);

        // 3) 16 KiB `CompletionTable` (`Witness::Landed` ready=1): AVX2 vs scalar unlanded_words.
        let tbl_iters = 40_000u32;
        let mut tbl_low = vec![0x55u8; 16 * 1024];
        let mut tbl_high = vec![0x55u8; 16 * 1024];
        let mut tbl_new_ns = 0.0f64;
        let mut tbl_old_ns = 0.0f64;
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            for _ in 0..(tbl_iters / 20) {
                let ok = settle_two_slices_from(
                    Site::CompletionTable,
                    std::hint::black_box(&mut tbl_low),
                    std::hint::black_box(&mut tbl_high),
                    1,
                    0,
                    |_| unreachable!(),
                )
                .unwrap();
                std::hint::black_box(ok);
            }
            tbl_new_ns += t0.elapsed().as_secs_f64() * 1e9;

            let t1 = std::time::Instant::now();
            for _ in 0..(tbl_iters / 20) {
                let miss = unlanded_words(std::hint::black_box(&tbl_low), &s0, None);
                std::hint::black_box(miss);
            }
            tbl_old_ns += t1.elapsed().as_secs_f64() * 1e9;
        }
        let tbl_new_ns = tbl_new_ns / f64::from(tbl_iters);
        let tbl_old_ns = tbl_old_ns / f64::from(tbl_iters);

        // 4) 16 KiB `has_unlanded_word_with_prev` + non-ahead `Witness::Agree` copy-1 check.
        let prev_iters = 40_000u32;
        let mut prev_new_ns = 0.0f64;
        let mut prev_old_ns = 0.0f64;
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            for _ in 0..(prev_iters / 20) {
                let miss = has_unlanded_word_with_prev(
                    std::hint::black_box(&tbl_high),
                    &s1,
                    std::hint::black_box(&tbl_low),
                );
                std::hint::black_box(miss);
            }
            prev_new_ns += t0.elapsed().as_secs_f64() * 1e9;

            let t1 = std::time::Instant::now();
            for _ in 0..(prev_iters / 20) {
                let miss = unlanded_words(
                    std::hint::black_box(&tbl_high),
                    &s1,
                    Some(std::hint::black_box(&tbl_low)),
                ) > 0;
                std::hint::black_box(miss);
            }
            prev_old_ns += t1.elapsed().as_secs_f64() * 1e9;
        }
        let prev_new_ns = prev_new_ns / f64::from(prev_iters);
        let prev_old_ns = prev_old_ns / f64::from(prev_iters);

        // 5) 16 KiB non-ahead `Witness::Agree` (`ready=0`, copy-0 + copy-1 overhead excluding DMA).
        let agree_iters = 20_000u32;
        let mut agree_new_ns = 0.0f64;
        let mut agree_old_ns = 0.0f64;
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            for _ in 0..(agree_iters / 20) {
                // Copy 0: AVX2 check; Copy 1: single-pass equality short-circuit.
                let c0 = has_unlanded_word(std::hint::black_box(&tbl_low), &s0);
                let c1 = std::hint::black_box(&tbl_low) == std::hint::black_box(&tbl_high);
                std::hint::black_box((c0, c1));
            }
            agree_new_ns += t0.elapsed().as_secs_f64() * 1e9;

            let t1 = std::time::Instant::now();
            for _ in 0..(agree_iters / 20) {
                let m0 = unlanded_words(std::hint::black_box(&tbl_low), &s0, None);
                let m1 = unlanded_words(
                    std::hint::black_box(&tbl_high),
                    &s1,
                    Some(std::hint::black_box(&tbl_low)),
                );
                let eq = std::hint::black_box(&tbl_low) == std::hint::black_box(&tbl_high);
                std::hint::black_box((m0, m1, eq));
            }
            agree_old_ns += t1.elapsed().as_secs_f64() * 1e9;
        }
        let agree_new_ns = agree_new_ns / f64::from(agree_iters);
        let agree_old_ns = agree_old_ns / f64::from(agree_iters);

        eprintln!(
            "BENCH_READBACK hdr64={hdr_old_ns:.1}->{hdr_new_ns:.1}ns ({:.2}x) | fb64={fb_old_ns:.1}->{fb_new_ns:.1}ns ({:.2}x) | landed16k={tbl_old_ns:.1}->{tbl_new_ns:.1}ns ({:.2}x) | with_prev16k={prev_old_ns:.1}->{prev_new_ns:.1}ns ({:.2}x) | agree16k_sync={agree_old_ns:.1}->{agree_new_ns:.1}ns ({:.2}x)",
            hdr_old_ns / hdr_new_ns,
            fb_old_ns / fb_new_ns,
            tbl_old_ns / tbl_new_ns,
            prev_old_ns / prev_new_ns,
            agree_old_ns / agree_new_ns,
        );
    }
}

/// Maximum mapped-host frame size served straight through an uninitialized
/// stack buffer on the generic path without taking the `Staging` mutex,
/// allocating a CUDA pinned arena, or running sentinel pre-fills.
const MAPPED_HOST_STACK_LIMIT: usize = 4096;

/// Maximum feedback-frame size served on the lock-free stack path.
///
/// `proposal_confidence` and `completion_speculative_survival` are
/// `float32[2, request_slots, depth]` half-frames: a 15-draft SA verifier at
/// C=64..C=256 (up to 256 fleet rows / 128 local rows) is 3,840–15,360 B,
/// past the generic 4 KiB cut-off. Keeping those frames out of the
/// `Staging` mutex + pinned arena + 2× sentinel fill/scan path saves the
/// per-round feedback readback overhead while generic small reads keep their
/// 4 KiB stack frame. Larger frames retain the heap/arena settled fallback.
const MAPPED_HOST_FEEDBACK_STACK_LIMIT: usize = 16 * 1024;

/// Result of the lock-free stack read: either `f` consumed the settled bytes,
/// or a `Witness::Agree` mismatch left `f` unconsumed for the caller's settled
/// staging fallback.
enum StackRead<T, F> {
    Done(Result<T>),
    Retry(F),
}

/// Lock-free `Witness`-checked stack read of `len <= N` mapped-host bytes.
///
/// Kept out of line so each caller's stack frame carries only the `N` its
/// site needs: the generic 4 KiB path stays small while feedback frames get
/// their 16 KiB buffer only on the dedicated instantiation.
///
/// # Safety
///
/// Same preconditions as [`read_mapped_host_into_staging`], plus `len <= N`.
#[inline(never)]
unsafe fn read_mapped_host_on_stack<T, F, const N: usize>(
    site: Site,
    len: usize,
    src: u64,
    f: F,
) -> StackRead<T, F>
where
    F: FnOnce(&[u8]) -> Result<T>,
{
    debug_assert!(len <= N);
    let mut low = [std::mem::MaybeUninit::<u8>::uninit(); N];
    // SAFETY: caller proved `src..src + len` is a valid, post-sync mapped
    // host slice in this process; `low` is a disjoint stack buffer of
    // `N >= len` bytes, so `low[..len]` is fully initialized by
    // `copy_nonoverlapping`.
    let low_slice: &[u8] = unsafe {
        let dst = low.as_mut_ptr().cast::<u8>();
        std::ptr::copy_nonoverlapping(src as *const u8, dst, len);
        std::slice::from_raw_parts(dst, len)
    };
    if site.witness() == Witness::Landed {
        return StackRead::Done(f(low_slice));
    }
    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
    let mut high = [std::mem::MaybeUninit::<u8>::uninit(); N];
    // SAFETY: same mapped-host and stack-buffer bounds as `low` above;
    // `high[..len]` is fully initialized before forming `high_slice`.
    let high_slice: &[u8] = unsafe {
        let dst = high.as_mut_ptr().cast::<u8>();
        std::ptr::copy_nonoverlapping(src as *const u8, dst, len);
        std::slice::from_raw_parts(dst, len)
    };
    if low_slice == high_slice {
        return StackRead::Done(f(high_slice));
    }
    StackRead::Retry(f)
}

/// Core implementation of [`Device::read_mapped_host_with`] operating directly
/// on a readback [`Staging`] arena.
///
/// # Safety
///
/// Same preconditions as [`Device::read_mapped_host_with`].
unsafe fn read_mapped_host_into_staging<T>(
    staging: &Staging,
    site: Site,
    len: usize,
    src: u64,
    mut f: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    if len == 0 {
        return f(&[]);
    }
    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
    // Lock-free stack fast path for small mapped-host reads when no test fault
    // double is active: avoids the `Staging` mutex, CUDA pinned staging arena,
    // and sentinel pre-fill/scan while preserving `Witness::Agree`'s
    // double-read byte-equality check across an explicit Acquire fence.
    if !fault::is_active() {
        if len <= MAPPED_HOST_STACK_LIMIT {
            // SAFETY: caller proved `src..src + len` is a valid, post-sync
            // mapped host slice in this process, and the guard above ensures
            // `len <= MAPPED_HOST_STACK_LIMIT`.
            match unsafe {
                read_mapped_host_on_stack::<T, _, MAPPED_HOST_STACK_LIMIT>(site, len, src, f)
            } {
                StackRead::Done(result) => return result,
                StackRead::Retry(retry) => f = retry,
            }
        } else if site == Site::FeedbackFrame && len <= MAPPED_HOST_FEEDBACK_STACK_LIMIT {
            // SAFETY: same mapped-host and synchronization precondition as the
            // generic stack path above, and the guard above ensures
            // `len <= MAPPED_HOST_FEEDBACK_STACK_LIMIT`.
            match unsafe {
                read_mapped_host_on_stack::<T, _, MAPPED_HOST_FEEDBACK_STACK_LIMIT>(
                    site, len, src, f,
                )
            } {
                StackRead::Done(result) => return result,
                StackRead::Retry(retry) => f = retry,
            }
        }
    }
    let copy_from_host = |dst: &mut [u8]| -> Result<()> {
        // SAFETY: caller proved `src..src + len` is a mapped host range in
        // this process and synchronized the producing GPU work; `dst` is a
        // disjoint writable staging slice of length `len`.
        unsafe {
            std::ptr::copy_nonoverlapping(src as *const u8, dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    };
    if len <= CHUNK {
        let mut arena = staging.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(grow) = arena_growth(arena.as_ref().map(Pinned::len), len) {
            *arena = Some(Pinned::new(grow)?);
        }
        let Some(arena) = arena.as_mut() else {
            anyhow::bail!("the readback arena was not allocated");
        };
        let halves = &mut arena.as_mut_slice()[..2 * len];
        let accepted = settle(site, halves, len, copy_from_host)?;
        return f(&halves[accepted..accepted + len]);
    }
    let mut halves = vec![0u8; 2 * len];
    let accepted = settle(site, &mut halves, len, copy_from_host)?;
    f(&halves[accepted..accepted + len])
}

#[cfg(test)]
mod tests;
