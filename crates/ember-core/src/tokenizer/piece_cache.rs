//! Lock-free, tokenizer-isolated thread-local multi-ID piece cache and
//! zero-allocation per-call overflow scratch for BPE encoding.
//!
//! Over 97% of multi-ID BPE pieces are `<= 16` bytes and emit `<= 3` token IDs.
//! Packing two 32-byte entries into one 64-byte cache line gives each active
//! encoder thread an 8,192-entry 2-way set-associative cache in 256 KiB (plus a
//! compact 512-entry secondary table for `17..=28` byte or `4..=6` ID pieces),
//! eliminating birthday-paradox thrashing with zero locks and zero per-call
//! heap allocations.

use std::cell::RefCell;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

/// Monotonic identifier assigned to every constructed [`super::Tokenizer`] so
/// thread-local cache entries never alias across distinct tokenizer instances.
static NEXT_TOKENIZER_UID: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(super) fn next_tokenizer_uid() -> u64 {
    let uid = NEXT_TOKENIZER_UID.fetch_add(1, Ordering::Relaxed);
    debug_assert!(uid != 0);
    uid
}

/// 4,096 cache-line sets × 2 ways = 8,192 entries (`256 KiB`).
const SHORT_SETS: usize = 4096;
const SHORT_MAX_KEY: usize = 16;
const SHORT_MAX_IDS: usize = 3;

/// Secondary table for rarer `17..=28` byte or `4..=6` ID pieces (`512 * 64 B = 32 KiB`).
const MED_SLOTS: usize = 512;
const MED_MAX_KEY: usize = 28;
const MED_MAX_IDS: usize = 6;

#[repr(C)]
#[derive(Clone, Copy)]
struct ShortSlot {
    epoch: u16,
    key_len: u8,
    ids_len: u8,
    key: [u8; SHORT_MAX_KEY],
    ids: [u32; SHORT_MAX_IDS],
}

const _: () = assert!(std::mem::size_of::<ShortSlot>() == 32);

impl ShortSlot {
    const EMPTY: Self = Self {
        epoch: 0,
        key_len: 0,
        ids_len: 0,
        key: [0; SHORT_MAX_KEY],
        ids: [0; SHORT_MAX_IDS],
    };
}

/// Two 32-byte slots packed into one 64-byte cache line (2-way associative).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct ShortSet {
    ways: [ShortSlot; 2],
}

const _: () = assert!(std::mem::size_of::<ShortSet>() == 64);

impl ShortSet {
    const EMPTY: Self = Self {
        ways: [ShortSlot::EMPTY; 2],
    };
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct MedSlot {
    tok_uid: u64,
    key: [u8; MED_MAX_KEY],
    key_len: u8,
    ids_len: u8,
    _pad: u16,
    ids: [u32; MED_MAX_IDS],
}

const _: () = assert!(std::mem::size_of::<MedSlot>() == 64);

impl MedSlot {
    const EMPTY: Self = Self {
        tok_uid: 0,
        key: [0; MED_MAX_KEY],
        key_len: 0,
        ids_len: 0,
        _pad: 0,
        ids: [0; MED_MAX_IDS],
    };
}

struct TlPieceTable {
    active_uid: u64,
    epoch: u16,
    has_short_med: bool,
    short_sets: Box<[ShortSet]>,
    short_mask: usize,
    med_slots: Box<[MedSlot]>,
    med_mask: usize,
}

impl TlPieceTable {
    fn new(short_sets: usize, med_slots: usize) -> Self {
        debug_assert!(short_sets.is_power_of_two());
        debug_assert!(med_slots.is_power_of_two());
        Self {
            active_uid: 0,
            epoch: 0,
            has_short_med: false,
            short_sets: vec![ShortSet::EMPTY; short_sets].into_boxed_slice(),
            short_mask: short_sets - 1,
            med_slots: vec![MedSlot::EMPTY; med_slots].into_boxed_slice(),
            med_mask: med_slots - 1,
        }
    }

    #[cold]
    #[inline(never)]
    fn switch_tokenizer(&mut self, tok_uid: u64) {
        self.active_uid = tok_uid;
        self.has_short_med = false;
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.short_sets.fill(ShortSet::EMPTY);
            self.epoch = 1;
        }
    }
}

thread_local! {
    static TL_PIECE_CACHE: RefCell<Option<TlPieceTable>> = const { RefCell::new(None) };
}

/// Look up a multi-ID piece (`<= 28` bytes) in the current thread's lock-free
/// piece cache; on miss, invoke `encode` (which must not re-enter
/// `TL_PIECE_CACHE`) and populate the slot if the emitted IDs fit inline.
/// Returns `Ok(true)` if the piece was handled (hit or populated) and
/// `Ok(false)` only if `encode` produced `> 6` IDs.
#[inline]
pub(super) fn tl_get_or_encode<E>(
    tok_uid: u64,
    hash: usize,
    key: &[u8],
    out: &mut Vec<u32>,
    encode: impl FnOnce(&mut Vec<u32>) -> Result<(), E>,
) -> Result<bool, E> {
    let len = key.len();
    TL_PIECE_CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let table = guard.get_or_insert_with(|| TlPieceTable::new(SHORT_SETS, MED_SLOTS));
        if len <= SHORT_MAX_KEY {
            if table.active_uid != tok_uid {
                table.switch_tokenizer(tok_uid);
            }
            let epoch = table.epoch;
            let set = &mut table.short_sets[hash & table.short_mask];
            let w0 = &set.ways[0];
            if w0.epoch == epoch && usize::from(w0.key_len) == len && &w0.key[..len] == key {
                out.extend_from_slice(&w0.ids[..usize::from(w0.ids_len)]);
                return Ok(true);
            }
            let w1 = &set.ways[1];
            if w1.epoch == epoch && usize::from(w1.key_len) == len && &w1.key[..len] == key {
                out.extend_from_slice(&w1.ids[..usize::from(w1.ids_len)]);
                // Promote hit to way 0 (MRU) inside the same cache line.
                set.ways.swap(0, 1);
                return Ok(true);
            }
            // Also check secondary table if any short key for this tokenizer
            // emitted 4..=6 IDs earlier.
            if table.has_short_med {
                let mslot = &table.med_slots[hash & table.med_mask];
                if mslot.tok_uid == tok_uid
                    && usize::from(mslot.key_len) == len
                    && &mslot.key[..len] == key
                {
                    out.extend_from_slice(&mslot.ids[..usize::from(mslot.ids_len)]);
                    return Ok(true);
                }
            }
            let start = out.len();
            encode(out)?;
            let emitted = &out[start..];
            if emitted.len() <= SHORT_MAX_IDS {
                // Demote MRU way 0 to way 1 and write new entry to way 0.
                set.ways[1] = set.ways[0];
                let dst = &mut set.ways[0];
                dst.epoch = epoch;
                dst.key_len = len as u8;
                dst.ids_len = emitted.len() as u8;
                dst.key[..len].copy_from_slice(key);
                dst.ids[..emitted.len()].copy_from_slice(emitted);
                return Ok(true);
            }
            if emitted.len() <= MED_MAX_IDS {
                table.has_short_med = true;
                let mslot = &mut table.med_slots[hash & table.med_mask];
                mslot.tok_uid = tok_uid;
                mslot.key[..len].copy_from_slice(key);
                mslot.key_len = len as u8;
                mslot.ids[..emitted.len()].copy_from_slice(emitted);
                mslot.ids_len = emitted.len() as u8;
                return Ok(true);
            }
            return Ok(false);
        }

        let mslot = &mut table.med_slots[hash & table.med_mask];
        if mslot.tok_uid == tok_uid && usize::from(mslot.key_len) == len && &mslot.key[..len] == key
        {
            out.extend_from_slice(&mslot.ids[..usize::from(mslot.ids_len)]);
            return Ok(true);
        }
        let start = out.len();
        encode(out)?;
        let emitted = &out[start..];
        if emitted.len() <= MED_MAX_IDS {
            mslot.tok_uid = tok_uid;
            mslot.key[..len].copy_from_slice(key);
            mslot.key_len = len as u8;
            mslot.ids[..emitted.len()].copy_from_slice(emitted);
            mslot.ids_len = emitted.len() as u8;
            Ok(true)
        } else {
            Ok(false)
        }
    })
}

/// Temporarily resize the current thread's piece cache to `slot_count` sets
/// (must be a power of two) to force hash collisions in tests, restoring the
/// default table on drop.
#[cfg(test)]
pub(super) fn with_tl_cache_slots<R>(slot_count: usize, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<TlPieceTable>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TL_PIECE_CACHE.with(|cell| {
                *cell.borrow_mut() = self.0.take();
            });
        }
    }
    let prev = TL_PIECE_CACHE.with(|cell| {
        cell.borrow_mut()
            .replace(TlPieceTable::new(slot_count, slot_count))
    });
    let _restore = Restore(prev);
    body()
}

/// Per-call memo and scratch for rare long/overflow multi-ID pieces (`> 28`
/// bytes or `> 6` IDs) and SentencePiece symbol buffers.
///
/// Allocates zero heap memory on construction and stays zero-allocation for
/// every call whose pieces all fit the direct vocabulary or the thread-local
/// inline multi-ID cache.
pub(super) struct PieceCache<'a> {
    pub(super) syms: Vec<u32>,
    pub(super) slots: Vec<Option<(&'a [u8], Range<usize>)>>,
    pub(super) slot_count: usize,
    pub(super) use_tl: bool,
}

impl<'a> PieceCache<'a> {
    #[inline]
    pub(super) fn with_capacity(pieces_hint: usize) -> Self {
        Self::new(pieces_hint, true)
    }

    /// Cache bypassing the thread-local table (retained for unit tests
    /// comparing uncached/ephemeral paths against the thread-local fast path).
    #[cfg(test)]
    #[inline]
    pub(super) fn ephemeral(pieces_hint: usize) -> Self {
        Self::new(pieces_hint, false)
    }

    #[inline]
    fn new(pieces_hint: usize, use_tl: bool) -> Self {
        let slot_count = (pieces_hint / 4)
            .clamp(4, super::MAX_PIECE_CACHE_ENTRIES)
            .next_power_of_two();
        Self {
            syms: Vec::new(),
            slots: Vec::new(),
            slot_count,
            use_tl,
        }
    }

    #[inline(always)]
    pub(super) fn allows_tl(&self) -> bool {
        self.use_tl
    }
}

/// Maximum piece byte length handled inline by the thread-local multi-ID cache.
pub(super) const INLINE_PIECE_MAX_BYTES: usize = MED_MAX_KEY;
