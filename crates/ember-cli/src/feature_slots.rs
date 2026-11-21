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

/// A fixed pool of feature slots. A slot is either leased by exactly one request
/// or free; releasing an unleased slot is a no-op and never frees another owner's
/// slot.
#[derive(Debug, Clone)]
pub(crate) struct FeatureSlotPool {
    capacity: u64,
    leased: BTreeSet<u64>,
}

impl FeatureSlotPool {
    /// A pool with `capacity` slots. Callers that preserve legacy single-image
    /// staging on a package that declares no slot pass at least one.
    pub fn new(capacity: u64) -> Self {
        Self {
            capacity,
            leased: BTreeSet::new(),
        }
    }

    #[cfg(test)]
    pub fn leased(&self) -> usize {
        self.leased.len()
    }

    /// Lease the lowest-numbered free slot. `None` means every slot is owned by a
    /// live request; the caller must refuse or defer, never stage a colliding slot.
    pub fn acquire(&mut self) -> Option<i64> {
        let slot = (0..self.capacity).find(|slot| !self.leased.contains(slot))?;
        self.leased.insert(slot);
        Some(slot as i64)
    }

    /// Release a slot this pool leased. Returns whether the slot was leased, so a
    /// double release is visible to the caller instead of silently succeeding.
    pub fn release(&mut self, slot: i64) -> bool {
        let Ok(slot) = u64::try_from(slot) else {
            return false;
        };
        self.leased.remove(&slot)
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
        assert_eq!(pool.acquire(), None);
        assert_eq!(pool.leased(), 0);
        assert!(!pool.release(0));
    }
}
