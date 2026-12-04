use ember_core::kv_hygiene::KvHygiene;
use ember_core::page_pool::{KvPoolExhausted, PagePool};

#[test]
fn page_clear_ownership_follows_live_pages_only() {
    for seam in [64usize, 4096] {
        let pool = PagePool::with_hygiene(seam + 3, KvHygiene::Strict);
        // Page zero is reserved. Pin the low ids so the five-page window
        // crosses a word boundary without leasing thousands of pages per case.
        let _pin = pool.lease(seam - 3).unwrap();
        let [a, b, c, d, e] = [0, 1, 2, 3, 4].map(|i| (seam - 2) as u64 + i);
        drop(pool.lease(5).unwrap());
        let mut cleared = 0;
        for mask in 0..32u32 {
            // All five pages just returned. Model every possible subset whose
            // release-time clear was missed, independently of the pool's lists.
            let dirty = |page: u64| mask & (1 << (page - a)) != 0;
            let pending = |ids: &[u64]| {
                ids.iter()
                    .copied()
                    .filter(|&p| dirty(p))
                    .collect::<Vec<_>>()
            };
            for page in [a, b, c, d, e] {
                if !dirty(page) {
                    pool.note_cleared(&[page]);
                    cleared += 1;
                }
            }

            let [mut low, mut high]: [_; 2] = pool.lease_wave(&[3, 2]).unwrap().try_into().unwrap();
            high.append(&mut low).unwrap(); // now [d, e, a, b, c]
            let mut prefix = high.split_prefix(3).unwrap();
            assert_eq!(prefix.pages(), &[d, e, a]);
            assert_eq!(high.pages(), &[b, c]);
            let prefix_dirty = pending(&[d, e, a]);
            assert_eq!(prefix.clear_list(), prefix_dirty);
            assert_eq!(high.clear_list(), pending(&[b, c]));
            prefix.mark_cleared();
            cleared += prefix_dirty.len() as u64;

            // Abandon the tail without clearing it. Neither an old completion
            // nor a refused wave with a fitting first lane can consume its work.
            high.free().unwrap();
            high.mark_cleared();
            assert_eq!(
                pool.lease_wave(&[1, 2]).unwrap_err(),
                KvPoolExhausted {
                    wanted: 3,
                    available: 2
                }
            );
            let next = pool.lease(2).unwrap();
            assert_eq!(next.pages(), &[b, c]);
            assert_eq!(next.clear_list(), &[b, c], "seam={seam}, mask={mask:05b}");
            assert_eq!(pool.stats().pages_cleared_on_reuse, cleared);
            // Both live leases drop here, making all five pages dirty again.
        }
    }
}
