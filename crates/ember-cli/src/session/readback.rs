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

/// The smallest arena allocated, so small reads never reallocate.
const MIN_ARENA: usize = 4096;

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

pub(crate) const RESTORE_HEADER_SENTINEL: u32 = 0x5A11_EDC0;

/// The independent copy has no preceding half: any remaining sentinel word
/// refuses the entire header, including when only half of an i64 is missing.
pub(crate) fn copy_landed_restore_header(dst: &mut [u8], fresh: &[u8]) -> Result<()> {
    anyhow::ensure!(
        dst.len() == fresh.len(),
        "restore header copy length mismatch"
    );
    let unlanded = unlanded_words(fresh, &RESTORE_HEADER_SENTINEL.to_le_bytes(), None);
    if unlanded != 0 {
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
        let Some(arena) = arena.as_mut() else {
            anyhow::bail!("the readback arena was not allocated");
        };
        for (index, piece) in dst.chunks_mut(CHUNK).enumerate() {
            let len = piece.len();
            let at = src + (index * CHUNK) as u64;
            let halves = &mut arena.as_mut_slice()[..2 * len];
            let accepted = settle(site, halves, len, |slot| match via {
                #[allow(clippy::disallowed_methods)] // the guarded primitive
                Via::Sync => self.cuda.copy_dtoh(slot, at),
                #[allow(clippy::disallowed_methods)] // the guarded primitive
                Via::Stream(stream) => self.cuda.copy_dtoh_on(Some(stream), slot, at),
                #[allow(clippy::disallowed_methods)] // the guarded primitive
                Via::Context(context) => self.cuda.copy_dtoh_in_context(context, slot, at),
            })?;
            piece.copy_from_slice(&halves[accepted..accepted + len]);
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
        if len == 0 || len > CHUNK {
            return Ok(None);
        }
        let want = (2 * len).max(MIN_ARENA);
        if arena.as_ref().is_none_or(|arena| arena.len() < want) {
            *arena = Some(Pinned::new(want.next_power_of_two())?);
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
            #[allow(clippy::disallowed_methods)] // the guarded split-phase primitive
            self.cuda.copy_dtoh_async(stream, slot, src)?;
        }
        Ok(Some(Ahead { site, src, len }))
    }
}

pub(crate) fn settle_ahead_slot(
    site: Site,
    arena_slot: &mut Option<Pinned>,
    len: usize,
    mut recopy: impl FnMut(&mut [u8]) -> Result<()>,
) -> Result<usize> {
    let mut recopied = false;
    let settled = {
        let arena = arena_slot
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("the read-ahead arena was not allocated"))?;
        let halves = &mut arena.as_mut_slice()[..2 * len];
        let ready = u32::try_from(witness_copies(site)).unwrap_or(u32::MAX);
        settle_from(site, halves, len, ready, |slot| {
            recopied = true;
            recopy(slot)
        })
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
        let Some((_, arena_slot)) = ahead.filter(|(ahead, arena_slot)| {
            ahead.site == site
                && ahead.src == src
                && ahead.len == len
                && arena_slot
                    .as_ref()
                    .is_some_and(|arena| arena.len() >= 2 * len)
        }) else {
            return self.read_on(site, side, dst, src);
        };
        let via = side.map_or(Via::Sync, Via::Stream);
        let accepted = settle_ahead_slot(site, arena_slot, len, |slot| match via {
            #[allow(clippy::disallowed_methods)] // the guarded primitive
            Via::Sync => self.cuda.copy_dtoh(slot, src),
            #[allow(clippy::disallowed_methods)] // the guarded primitive
            Via::Stream(stream) => self.cuda.copy_dtoh_on(Some(stream), slot, src),
            #[allow(clippy::disallowed_methods)] // the guarded primitive
            Via::Context(context) => self.cuda.copy_dtoh_in_context(context, slot, src),
        })?;
        let arena = arena_slot
            .as_ref()
            .expect("arena_slot stays populated when settle_ahead_slot succeeds");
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
        if let Some((_, arena_slot)) = ahead.filter(|(ahead, arena_slot)| {
            ahead.site == site
                && ahead.src == src
                && ahead.len == len
                && arena_slot
                    .as_ref()
                    .is_some_and(|arena| arena.len() >= 2 * len)
        }) {
            let via = side.map_or(Via::Sync, Via::Stream);
            let accepted = settle_ahead_slot(site, arena_slot, len, |slot| match via {
                #[allow(clippy::disallowed_methods)] // the guarded primitive
                Via::Sync => self.cuda.copy_dtoh(slot, src),
                #[allow(clippy::disallowed_methods)] // the guarded primitive
                Via::Stream(stream) => self.cuda.copy_dtoh_on(Some(stream), slot, src),
                #[allow(clippy::disallowed_methods)] // the guarded primitive
                Via::Context(context) => self.cuda.copy_dtoh_in_context(context, slot, src),
            })?;
            let arena = arena_slot
                .as_ref()
                .expect("arena_slot stays populated when settle_ahead_slot succeeds");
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
            let Some(arena) = arena.as_mut() else {
                anyhow::bail!("the readback arena was not allocated");
            };
            let halves = &mut arena.as_mut_slice()[..2 * len];
            let accepted = settle(site, halves, len, |slot| match via {
                #[allow(clippy::disallowed_methods)] // the guarded primitive
                Via::Sync => self.cuda.copy_dtoh(slot, src),
                #[allow(clippy::disallowed_methods)] // the guarded primitive
                Via::Stream(stream) => self.cuda.copy_dtoh_on(Some(stream), slot, src),
                #[allow(clippy::disallowed_methods)] // the guarded primitive
                Via::Context(context) => self.cuda.copy_dtoh_in_context(context, slot, src),
            })?;
            return f(&halves[accepted..accepted + len]);
        }
        let mut raw = vec![0u8; len];
        self.read_on(site, side, &mut raw, src)?;
        f(&raw)
    }
}

/// A read whose first copies [`Device::enqueue_ahead`] put on a stream behind
/// the work that writes its bytes. It names what was copied, so a reader can
/// tell it is reading the bytes it asked for.
#[derive(Debug)]
pub(crate) struct Ahead {
    site: Site,
    src: u64,
    len: usize,
}

impl Ahead {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[cfg(test)]
    pub(crate) fn for_test(site: Site, src: u64, len: usize) -> Self {
        Self { site, src, len }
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

/// Low-level asynchronous D2H stream/event operations for settled pinned
/// transfers ([`settle_pinned_with`], [`gather_plane_batches_pinned`]).
pub(crate) trait PinnedD2hOps {
    fn copy_dtoh_async(&mut self, stream: u64, dst: &mut [u8], src: u64) -> Result<()>;
    fn event_record(&mut self, event: u64, stream: u64) -> Result<()>;
    fn event_sync(&mut self, event: u64) -> Result<()>;
    fn stream_sync(&mut self, stream: u64) -> Result<()>;
}

impl PinnedD2hOps for &Cuda {
    fn copy_dtoh_async(&mut self, stream: u64, dst: &mut [u8], src: u64) -> Result<()> {
        #[allow(clippy::disallowed_methods)] // the guarded primitive
        Cuda::copy_dtoh_async(self, stream, dst, src)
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
                         pending_flag: &mut bool|
     -> Result<usize> {
        let mut total = 0usize;
        let mut all_word_aligned = true;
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
            total = next_total;
        }
        if all_word_aligned {
            fill_with(&mut half_buf[..total], &s0);
        } else {
            for p in batch {
                fill_with(&mut half_buf[p.offset..p.offset + p.len], &s0);
            }
        }
        *pending_flag = true;
        for p in batch {
            if p.len > 0 {
                ops.copy_dtoh_async(stream, &mut half_buf[p.offset..p.offset + p.len], p.va)?;
            }
        }
        ops.event_record(event, stream)?;
        Ok(total)
    };

    let (half0, rest) = buf.split_at_mut(chunk);
    let half1 = &mut rest[..chunk];
    let run = (|| -> Result<()> {
        let mut batch_bytes = [0usize; 2];
        batch_bytes[0] = enqueue_batch(ops, events[0], half0, batches[0], &mut read_pending[0])?;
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
    mut copy: impl FnMut(&mut [u8]) -> Result<()>,
) -> Result<usize> {
    debug_assert_eq!(low.len(), high.len());
    let witness = site.witness();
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
        let missing = unlanded_words(current, &sentinel, previous);
        if missing > 0 {
            unlanded += missing;
            previous_landed = false;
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
        #[cfg(target_arch = "x86_64")]
        if slot.len() >= 128 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support.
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
    if current.len() >= 128 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support.
        return unsafe { has_unlanded_word_avx2(current, sentinel) };
    }
    unlanded_words(current, sentinel, None) > 0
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
    if low.len() >= 128 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support.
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
}

/// Maximum mapped-host frame size served straight through an uninitialized
/// stack buffer without taking the `Staging` mutex, allocating a CUDA pinned
/// arena, or running sentinel pre-fills (`proposal_confidence` is typically
/// 896–1,792 bytes).
const MAPPED_HOST_STACK_LIMIT: usize = 4096;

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
    f: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    if len == 0 {
        return f(&[]);
    }
    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
    // Lock-free stack fast path for small mapped-host reads when no test fault
    // double is active: avoids the `Staging` mutex, CUDA pinned staging arena,
    // and sentinel pre-fill/scan while preserving `Witness::Agree`'s
    // double-read byte-equality check across an explicit Acquire fence.
    if len <= MAPPED_HOST_STACK_LIMIT && !fault::is_active() {
        let mut low = [std::mem::MaybeUninit::<u8>::uninit(); MAPPED_HOST_STACK_LIMIT];
        // SAFETY: caller proved `src..src + len` is a valid, post-sync mapped
        // host slice in this process; `low` is a disjoint stack buffer of
        // `MAPPED_HOST_STACK_LIMIT >= len` bytes, so `low[..len]` is fully
        // initialized by `copy_nonoverlapping`.
        let low_slice: &[u8] = unsafe {
            let dst = low.as_mut_ptr().cast::<u8>();
            std::ptr::copy_nonoverlapping(src as *const u8, dst, len);
            std::slice::from_raw_parts(dst, len)
        };
        if site.witness() == Witness::Landed {
            return f(low_slice);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        let mut high = [std::mem::MaybeUninit::<u8>::uninit(); MAPPED_HOST_STACK_LIMIT];
        // SAFETY: same mapped-host and stack-buffer bounds as `low` above;
        // `high[..len]` is fully initialized before forming `high_slice`.
        let high_slice: &[u8] = unsafe {
            let dst = high.as_mut_ptr().cast::<u8>();
            std::ptr::copy_nonoverlapping(src as *const u8, dst, len);
            std::slice::from_raw_parts(dst, len)
        };
        if low_slice == high_slice {
            return f(high_slice);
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
