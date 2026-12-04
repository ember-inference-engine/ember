    use super::*;

    #[test]
    fn the_cache_advances_on_every_request() {
        // The first request is the one that puts a row in the pool.
        let first = CacheState::after_request(None, false, 4, 3, 44);
        assert_eq!(
            first,
            CacheState {
                slot: 4,
                consumed: 44,
                dest: 4,
                generation: 2
            }
        );
        // A resume keeps the slot and the prefix, and advances both counters.
        let resumed = CacheState::after_request(Some(first), true, 9, 9, 0);
        assert_eq!(resumed.slot, 4);
        assert_eq!(resumed.consumed, 44);
        assert_eq!((resumed.dest, resumed.generation), (5, 3));
        // A refused hit must still advance the destination - re-using the previous
        // snapshot's slot is rejected as a destination conflict - and records the
        // prefix it established rather than the one it could not reuse.
        let refused = CacheState::after_request(Some(resumed), false, 1, 7, 44);
        assert_eq!(refused.slot, 1);
        assert_eq!(refused.consumed, 44);
        assert_eq!((refused.dest, refused.generation), (6, 4));
        assert_ne!(refused.dest, resumed.dest, "destinations never repeat");
    }

    #[test]
    fn a_hit_is_reused_only_where_it_is_whole() {
        // Page-aligned and leaving a token to prefill: reusable.
        assert!(hit_is_whole(32, 53, 32, false));
        assert!(hit_is_whole(0, 53, 32, false), "an empty cache is whole");
        // Mid-page: the checkpoint owns no storage for that page.
        assert!(!hit_is_whole(44, 53, 32, false));
        // The whole prompt consumed: nothing left to prefill.
        assert!(!hit_is_whole(32, 32, 32, false));
        // A package that carries the partial page may reuse any endpoint.
        assert!(hit_is_whole(44, 53, 32, true));
        assert!(hit_is_whole(32, 32, 32, true));
        // A zero page size is not a licence to reuse everything.
        assert!(!hit_is_whole(8, 53, 0, false));
    }

