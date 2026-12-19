//! Request-owned vision feature slots.
//!
//! A package declares `vision.feature_slots` slots, all sized for one request's
//! feature window (`features_per_request`). That count is about concurrent
//! *requests*, not images: every image of one request publishes into the same
//! leased slot at the offset the previous image filled. Leasing the slot for the
//! request's lifetime is what keeps two in-flight image requests from publishing
//! over each other, and it makes the `vision_feature_slot` value the serve path
//! stages a lease-owned slot rather than a per-image index. The current pool has
//! one slot, so the staged value is always 0; the pool exists so that using a
//! measured second slot is a pool-capacity change, not a new staging rule.
//!
//! Pure std-only so the ownership rules are testable without a GPU or a package.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

#[derive(Debug)]
struct FeatureSlotPoolInner {
    capacity: u64,
    leased: BTreeSet<u64>,
}

/// RAII lease on one vision feature slot. Dropping the lease automatically
/// returns the slot to its [`FeatureSlotPool`] so error, cancellation, and
/// wave-abort exits cannot leak feature slots.
#[derive(Debug)]
pub(crate) struct FeatureSlotLease {
    inner: Arc<Mutex<FeatureSlotPoolInner>>,
    slot: i64,
}

impl FeatureSlotLease {
    /// The leased zero-based vision feature slot index.
    #[inline]
    pub(crate) fn slot(&self) -> i64 {
        self.slot
    }
}

impl Drop for FeatureSlotLease {
    fn drop(&mut self) {
        if let Ok(slot) = u64::try_from(self.slot) {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.leased.remove(&slot);
        }
    }
}

/// A fixed pool of feature slots. A slot is either leased by exactly one request
/// or free; releasing an unleased slot is a no-op and never frees another owner's
/// slot.
#[derive(Debug)]
pub(crate) struct FeatureSlotPool {
    inner: Arc<Mutex<FeatureSlotPoolInner>>,
}

impl FeatureSlotPool {
    /// A pool with `capacity` slots. Callers that preserve legacy single-image
    /// staging on a package that declares no slot pass at least one.
    pub fn new(capacity: u64) -> Self {
        Self {
            inner: Arc::new(Mutex::new(FeatureSlotPoolInner {
                capacity,
                leased: BTreeSet::new(),
            })),
        }
    }

    /// Total declared slot capacity of this pool.
    #[inline]
    pub fn capacity(&self) -> u64 {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.capacity
    }

    /// Number of currently unleased slots available for immediate acquisition.
    #[inline]
    pub fn available(&self) -> usize {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        usize::try_from(guard.capacity)
            .unwrap_or(usize::MAX)
            .saturating_sub(guard.leased.len())
    }

    #[cfg(test)]
    pub fn leased(&self) -> usize {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.leased.len()
    }

    /// Lease the lowest-numbered free slot. `None` means every slot is owned by a
    /// live request; the caller must refuse or defer, never stage a colliding slot.
    pub fn acquire(&mut self) -> Option<i64> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = (0..guard.capacity).find(|slot| !guard.leased.contains(slot))?;
        guard.leased.insert(slot);
        Some(slot as i64)
    }

    /// Lease the lowest-numbered free slot behind an RAII [`FeatureSlotLease`]
    /// whose `Drop` returns the slot to this pool.
    pub fn acquire_lease(&mut self) -> Option<FeatureSlotLease> {
        let slot = self.acquire()?;
        Some(FeatureSlotLease {
            inner: Arc::clone(&self.inner),
            slot,
        })
    }

    /// Release a slot this pool leased. Returns whether the slot was leased, so a
    /// double release is visible to the caller instead of silently succeeding.
    pub fn release(&mut self, slot: i64) -> bool {
        let Ok(slot) = u64::try_from(slot) else {
            return false;
        };
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.leased.remove(&slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_slot_is_reused_after_its_request_finishes() {
        let mut pool = FeatureSlotPool::new(1);
        assert_eq!(pool.acquire(), Some(0));
        assert_eq!(pool.acquire(), None, "a held slot is never leased twice");
        assert!(pool.release(0));
        assert_eq!(pool.acquire(), Some(0), "the released row is reusable");
    }

    #[test]
    fn concurrent_requests_get_disjoint_slots() {
        let mut pool = FeatureSlotPool::new(3);
        assert_eq!(pool.acquire(), Some(0));
        assert_eq!(pool.acquire(), Some(1));
        assert_eq!(pool.acquire(), Some(2));
        assert_eq!(pool.acquire(), None);
        assert_eq!(pool.leased(), 3);
        assert!(pool.release(1));
        assert_eq!(pool.acquire(), Some(1), "the lowest free slot is reused");
    }

    #[test]
    fn a_request_holds_one_slot_for_all_of_its_images() {
        let mut pool = FeatureSlotPool::new(1);
        let slot = pool.acquire().expect("the request owns the only slot");
        // Three images publish at cumulative offsets inside this one slot; they
        // do not ask the pool for slots 1 and 2.
        assert_eq!(slot, 0);
        assert_eq!(pool.acquire(), None);
        assert!(pool.release(slot));
        assert_eq!(pool.acquire(), Some(0));
    }

    #[test]
    fn release_rejects_unowned_or_invalid_slots() {
        let mut pool = FeatureSlotPool::new(2);
        assert!(!pool.release(0), "no slot was leased");
        assert_eq!(pool.acquire(), Some(0));
        assert!(!pool.release(1), "slot 1 belongs to nobody");
        assert!(!pool.release(-1), "a negative slot is not an owner");
        assert!(!pool.release(2), "an out-of-range slot is not an owner");
        assert_eq!(pool.leased(), 1, "the real lease is still held");
        assert!(pool.release(0));
        assert!(!pool.release(0), "double release is reported, not hidden");
    }

    #[test]
    fn a_zero_capacity_pool_never_leases() {
        let mut pool = FeatureSlotPool::new(0);
        assert_eq!(pool.capacity(), 0);
        assert_eq!(pool.available(), 0);
        assert_eq!(pool.acquire(), None);
        assert!(pool.acquire_lease().is_none());
        assert_eq!(pool.leased(), 0);
        assert!(!pool.release(0));
    }

    #[test]
    fn raii_lease_releases_slot_on_drop_and_tracks_available() {
        let mut pool = FeatureSlotPool::new(4);
        assert_eq!(pool.capacity(), 4);
        assert_eq!(pool.available(), 4);

        let l0 = pool.acquire_lease().expect("slot 0");
        let l1 = pool.acquire_lease().expect("slot 1");
        let l2 = pool.acquire_lease().expect("slot 2");
        let l3 = pool.acquire_lease().expect("slot 3");
        assert_eq!((l0.slot(), l1.slot(), l2.slot(), l3.slot()), (0, 1, 2, 3));
        assert_eq!(pool.available(), 0);
        assert_eq!(pool.leased(), 4);
        assert!(pool.acquire_lease().is_none(), "pool exhausted at 4 slots");

        // Dropping an interior lease immediately makes that exact lowest free
        // slot available without manual release calls.
        drop(l1);
        assert_eq!(pool.available(), 1);
        assert_eq!(pool.leased(), 3);
        let reused = pool.acquire_lease().expect("reused slot 1");
        assert_eq!(reused.slot(), 1);
        assert_eq!(pool.available(), 0);

        drop((l0, reused, l2, l3));
        assert_eq!(pool.available(), 4);
        assert_eq!(pool.leased(), 0);
    }

    #[test]
    fn raii_lease_coexists_with_manual_acquire_and_release() {
        let mut pool = FeatureSlotPool::new(2);
        let manual = pool.acquire().expect("manual slot 0");
        assert_eq!(manual, 0);
        let lease = pool.acquire_lease().expect("lease slot 1");
        assert_eq!(lease.slot(), 1);
        assert_eq!(pool.available(), 0);
        assert!(pool.acquire().is_none());
        assert!(pool.acquire_lease().is_none());

        drop(lease);
        assert_eq!(pool.available(), 1);
        assert!(pool.release(manual));
        assert_eq!(pool.available(), 2);
        assert_eq!(pool.leased(), 0);
    }
}
