use super::tests::{assert_router_invariants, bid};
use super::*;

/// Verbatim pre-change reference `DpRankAssigner` using default SipHash `HashMap`s,
/// per-batch heap allocations, unguarded `active_cold_by_hash` removals, and
/// separate multi-pass cold-arrival rank scans for differential parity and A/B timing.
struct ReferenceRouter {
    world_size: usize,
    max_lanes_per_rank: usize,
    affinity_slack: usize,
    max_skew: usize,
    affinity_capacity: usize,
    recency_window: usize,
    wide_batch_buckets: Vec<usize>,
    active_lanes: Vec<usize>,
    free_pages: Vec<usize>,
    kv_capacity_pages: Vec<usize>,
    kv_headroom_pages: Vec<usize>,
    owned_affinities: Vec<usize>,
    recent_owned: Vec<usize>,
    recent_order: VecDeque<(u64, u64)>,
    access_seq: u64,
    remaining_pins: Vec<usize>,
    active_by_hash: HashMap<u64, usize>,
    active_cold_pages: Vec<usize>,
    live_prefill_pages: Vec<usize>,
    active_cold_by_hash: HashMap<u64, (usize, usize)>,
    unkeyed_cold_fifo: Vec<VecDeque<usize>>,
    affinity: HashMap<u64, Affinity>,
    affinity_order: VecDeque<u64>,
    next_rr: usize,
    stats: AssignStats,
}

impl ReferenceRouter {
    fn new(
        world_size: usize,
        max_lanes_per_rank: usize,
        pages_per_rank: usize,
        max_skew: usize,
        affinity_capacity: usize,
    ) -> Self {
        let world = world_size.max(1);
        let affinity_cap = affinity_capacity.max(1);
        let recency_window = world
            .saturating_mul(max_lanes_per_rank)
            .saturating_mul(8)
            .max(64)
            .min(affinity_cap);
        Self {
            world_size: world,
            max_lanes_per_rank,
            affinity_slack: 0,
            max_skew,
            affinity_capacity: affinity_cap,
            recency_window,
            wide_batch_buckets: Vec::new(),
            active_lanes: vec![0; world],
            free_pages: vec![pages_per_rank; world],
            kv_capacity_pages: vec![pages_per_rank; world],
            kv_headroom_pages: vec![pages_per_rank; world],
            owned_affinities: vec![0; world],
            recent_owned: vec![0; world],
            recent_order: VecDeque::new(),
            access_seq: 0,
            remaining_pins: vec![0; world],
            active_by_hash: HashMap::new(),
            active_cold_pages: vec![0; world],
            live_prefill_pages: vec![0; world],
            active_cold_by_hash: HashMap::new(),
            unkeyed_cold_fifo: vec![VecDeque::new(); world],
            affinity: HashMap::new(),
            affinity_order: VecDeque::new(),
            next_rr: 0,
            stats: AssignStats::default(),
        }
    }

    fn set_wide_batch_buckets(&mut self, buckets: impl IntoIterator<Item = usize>) {
        let cap = self.max_lanes_per_rank;
        let mut normalized: Vec<usize> =
            buckets.into_iter().filter(|&b| b > 0 && b <= cap).collect();
        normalized.sort_unstable();
        normalized.dedup();
        self.wide_batch_buckets = normalized;
    }

    fn set_affinity_slack(&mut self, slack: usize) {
        self.affinity_slack = slack;
    }

    fn update_free_pages(&mut self, rank: usize, free_pages: usize) {
        if let Some(slot) = self.free_pages.get_mut(rank) {
            *slot = free_pages;
        }
    }

    fn update_kv_headroom(&mut self, rank: usize, headroom_pages: usize, capacity_pages: usize) {
        if rank >= self.world_size {
            return;
        }
        if capacity_pages > 0 {
            self.kv_capacity_pages[rank] = capacity_pages;
        }
        let cap = self.kv_capacity_pages[rank];
        self.kv_headroom_pages[rank] = if cap > 0 {
            headroom_pages.min(cap)
        } else {
            headroom_pages
        };
    }

    fn update_prefill_backlog(&mut self, rank: usize, pending_prefill_pages: usize) {
        if let Some(slot) = self.live_prefill_pages.get_mut(rank) {
            *slot = pending_prefill_pages;
        }
    }

    fn effective_prefill_pages(&self, rank: usize) -> usize {
        self.active_cold_pages[rank].max(self.live_prefill_pages[rank])
    }

    fn is_heavy_prefill_rank(&self, rank: usize) -> bool {
        self.effective_prefill_pages(rank) >= HEAVY_COLD_PREFILL_PAGES
    }

    fn is_kv_tight(&self, rank: usize) -> bool {
        let cap = self.kv_capacity_pages.get(rank).copied().unwrap_or(0);
        cap > 0
            && self
                .kv_headroom_pages
                .get(rank)
                .copied()
                .unwrap_or(cap)
                .saturating_mul(KV_WATERMARK_FREE_DIVISOR)
                < cap
    }

    fn is_kv_pressured(&self, rank: usize) -> bool {
        let cap = self.kv_capacity_pages.get(rank).copied().unwrap_or(0);
        cap > 0
            && self
                .kv_headroom_pages
                .get(rank)
                .copied()
                .unwrap_or(cap)
                .saturating_mul(100)
                < cap.saturating_mul(KV_PRESSURE_FREE_PCT)
    }

    fn total_active_lanes(&self) -> usize {
        self.active_lanes.iter().sum()
    }

    fn increment_active_hash(&mut self, prefix_hash: Option<u64>) {
        if let Some(hash) = prefix_hash {
            *self.active_by_hash.entry(hash).or_insert(0) += 1;
        }
    }

    fn decrement_active_hash(&mut self, prefix_hash: Option<u64>) {
        if let Some(hash) = prefix_hash {
            if let std::collections::hash_map::Entry::Occupied(mut entry) =
                self.active_by_hash.entry(hash)
            {
                let next = entry.get().saturating_sub(1);
                if next == 0 {
                    entry.remove();
                } else {
                    *entry.get_mut() = next;
                }
            }
        }
    }

    fn is_concurrent_duplicate(&self, prefix_hash: Option<u64>) -> bool {
        prefix_hash.map_or(0, |h| self.active_by_hash.get(&h).copied().unwrap_or(0)) >= 2
    }

    fn record_active_cold(
        &mut self,
        prefix_hash: Option<u64>,
        rank: usize,
        estimated_pages: usize,
    ) {
        if let Some(hash) = prefix_hash {
            if estimated_pages == 0 {
                return;
            }
            if let std::collections::hash_map::Entry::Vacant(slot) =
                self.active_cold_by_hash.entry(hash)
            {
                slot.insert((rank, estimated_pages));
                self.active_cold_pages[rank] =
                    self.active_cold_pages[rank].saturating_add(estimated_pages);
            }
        } else if estimated_pages >= COLD_PREFILL_BALANCE_MIN_PAGES {
            self.unkeyed_cold_fifo[rank].push_back(estimated_pages);
            self.active_cold_pages[rank] =
                self.active_cold_pages[rank].saturating_add(estimated_pages);
        } else if !self.unkeyed_cold_fifo[rank].is_empty() {
            self.unkeyed_cold_fifo[rank].push_back(0);
        }
    }

    fn has_heavy_active_cold(&self) -> bool {
        (0..self.world_size).any(|r| self.is_heavy_prefill_rank(r))
    }

    fn clear_active_cold(&mut self, prefix_hash: Option<u64>) {
        if let Some(hash) = prefix_hash {
            if let Some((cold_rank, pages)) = self.active_cold_by_hash.remove(&hash) {
                self.active_cold_pages[cold_rank] =
                    self.active_cold_pages[cold_rank].saturating_sub(pages);
            }
        }
    }

    fn target_bucket_for(&self, total_lanes: usize) -> usize {
        if self.wide_batch_buckets.is_empty() {
            return self.max_lanes_per_rank;
        }
        let ideal_per_rank = total_lanes.div_ceil(self.world_size);
        self.wide_batch_buckets
            .iter()
            .copied()
            .find(|&b| b >= ideal_per_rank)
            .unwrap_or(self.max_lanes_per_rank)
            .min(self.max_lanes_per_rank)
    }

    fn recent_refresh_stride(&self) -> u64 {
        (self.recency_window / 4).max(1) as u64
    }

    fn prune_recent(&mut self) {
        let cutoff = self.access_seq.saturating_sub(self.recency_window as u64);
        while let Some(&(seq, hash)) = self.recent_order.front() {
            if seq > cutoff {
                break;
            }
            self.recent_order.pop_front();
            if let Some(entry) = self.affinity.get_mut(&hash) {
                if entry.last_seq == seq && entry.in_recent {
                    entry.in_recent = false;
                    self.recent_owned[entry.home] = self.recent_owned[entry.home].saturating_sub(1);
                }
            }
        }
    }

    fn touch_recent(&mut self, prefix_hash: u64) {
        let next_seq = self.access_seq.saturating_add(1);
        self.access_seq = next_seq;
        let stride = self.recent_refresh_stride();
        if let Some(entry) = self.affinity.get_mut(&prefix_hash) {
            if !entry.in_recent {
                entry.in_recent = true;
                entry.last_seq = next_seq;
                self.recent_owned[entry.home] = self.recent_owned[entry.home].saturating_add(1);
                self.recent_order.push_back((next_seq, prefix_hash));
            } else if next_seq.saturating_sub(entry.last_seq) >= stride {
                entry.last_seq = next_seq;
                self.recent_order.push_back((next_seq, prefix_hash));
            }
        }
        self.prune_recent();
    }

    fn touch_recent_home_fast(&mut self, prefix_hash: u64, snapshot: Affinity) {
        let next_seq = self.access_seq.saturating_add(1);
        let stride = self.recent_refresh_stride();
        if snapshot.spill_streak == 0
            && snapshot.in_recent
            && next_seq.saturating_sub(snapshot.last_seq) < stride
        {
            self.access_seq = next_seq;
            self.prune_recent();
            return;
        }
        self.access_seq = next_seq;
        if let Some(entry) = self.affinity.get_mut(&prefix_hash) {
            entry.spill_streak = 0;
            if !entry.in_recent {
                entry.in_recent = true;
                entry.last_seq = next_seq;
                self.recent_owned[entry.home] = self.recent_owned[entry.home].saturating_add(1);
                self.recent_order.push_back((next_seq, prefix_hash));
            } else if next_seq.saturating_sub(entry.last_seq) >= stride {
                entry.last_seq = next_seq;
                self.recent_order.push_back((next_seq, prefix_hash));
            }
        }
        self.prune_recent();
    }

    fn record_secondary_use(&mut self, prefix_hash: u64, rank: usize) {
        self.touch_recent(prefix_hash);
        let Some(entry) = self.affinity.get_mut(&prefix_hash) else {
            return;
        };
        entry.mark_warm(rank);
        let old_home = entry.home;
        if old_home == rank {
            entry.spill_streak = 0;
            return;
        }
        let structural_gap = self.recent_owned[old_home]
            >= self.recent_owned[rank]
                .saturating_add(HOME_PROMOTE_OWNED_GAP.max(self.max_lanes_per_rank / 8));
        let promote = if structural_gap {
            true
        } else if entry.last_spill == rank {
            entry.spill_streak = entry.spill_streak.saturating_add(1);
            entry.spill_streak >= HOME_PROMOTE_STREAK
        } else {
            entry.last_spill = rank;
            entry.spill_streak = 1;
            false
        };
        if promote {
            self.owned_affinities[old_home] = self.owned_affinities[old_home].saturating_sub(1);
            self.owned_affinities[rank] = self.owned_affinities[rank].saturating_add(1);
            if entry.in_recent {
                self.recent_owned[old_home] = self.recent_owned[old_home].saturating_sub(1);
                self.recent_owned[rank] = self.recent_owned[rank].saturating_add(1);
            }
            entry.last_spill = old_home;
            entry.home = rank;
            entry.spill_streak = 0;
            self.stats.home_rebalances += 1;
        }
    }

    fn record_affinity(&mut self, prefix_hash: u64, rank: usize) {
        if rank >= self.world_size {
            return;
        }
        if let Some(prev) = self.affinity.get_mut(&prefix_hash) {
            let old = prev.home;
            if old != rank {
                self.owned_affinities[old] = self.owned_affinities[old].saturating_sub(1);
                self.owned_affinities[rank] = self.owned_affinities[rank].saturating_add(1);
                if prev.in_recent {
                    self.recent_owned[old] = self.recent_owned[old].saturating_sub(1);
                    self.recent_owned[rank] = self.recent_owned[rank].saturating_add(1);
                }
                prev.home = rank;
                prev.last_spill = rank;
                prev.spill_streak = 0;
                prev.warm_mask = Affinity::rank_bit(rank);
            }
            self.touch_recent(prefix_hash);
            return;
        }
        self.insert_new_affinity(prefix_hash, rank);
    }

    fn insert_new_affinity(&mut self, prefix_hash: u64, rank: usize) {
        if self.affinity.len() >= self.affinity_capacity {
            while let Some(evicted) = self.affinity_order.pop_front() {
                if let Some(old) = self.affinity.remove(&evicted) {
                    self.owned_affinities[old.home] =
                        self.owned_affinities[old.home].saturating_sub(1);
                    if old.in_recent {
                        self.recent_owned[old.home] = self.recent_owned[old.home].saturating_sub(1);
                    }
                    break;
                }
            }
        }
        let next_seq = self.access_seq.saturating_add(1);
        self.access_seq = next_seq;
        self.affinity.insert(
            prefix_hash,
            Affinity {
                home: rank,
                last_spill: rank,
                spill_streak: 0,
                in_recent: true,
                multiplexed: false,
                last_seq: next_seq,
                warm_mask: Affinity::rank_bit(rank),
            },
        );
        self.owned_affinities[rank] = self.owned_affinities[rank].saturating_add(1);
        self.recent_owned[rank] = self.recent_owned[rank].saturating_add(1);
        self.recent_order.push_back((next_seq, prefix_hash));
        self.affinity_order.push_back(prefix_hash);
        self.prune_recent();
    }

    fn has_capacity(&self, rank: usize, estimated_pages: usize) -> bool {
        self.active_lanes[rank] < self.max_lanes_per_rank
            && self.free_pages[rank] >= estimated_pages
    }

    fn large_cache_skew_limit(&self, base_skew: usize, cached_pages: usize) -> usize {
        if self.max_skew == 0 || cached_pages < LARGE_CACHE_MIN_PAGES {
            return base_skew;
        }
        let bonus = cached_pages / LARGE_CACHE_PAGES_PER_SKEW_LANE;
        base_skew
            .max(self.max_skew)
            .saturating_add(bonus)
            .min(self.max_lanes_per_rank)
    }

    fn large_cache_extra_slack(&self, allow_slack: bool, cached_pages: usize) -> usize {
        if !allow_slack || self.affinity_slack == 0 || cached_pages < LARGE_CACHE_MIN_PAGES {
            return 0;
        }
        (cached_pages / LARGE_CACHE_PAGES_PER_SLACK_LANE)
            .min(self.max_lanes_per_rank / 2)
            .min(LARGE_CACHE_MAX_EXTRA_SLACK)
    }

    fn has_affinity_capacity(
        &self,
        rank: usize,
        estimated_pages: usize,
        allow_slack: bool,
    ) -> bool {
        self.has_affinity_capacity_with_extra_slack(rank, estimated_pages, allow_slack, 0)
    }

    fn has_affinity_capacity_with_extra_slack(
        &self,
        rank: usize,
        estimated_pages: usize,
        allow_slack: bool,
        extra_slack: usize,
    ) -> bool {
        let cap = if allow_slack {
            self.max_lanes_per_rank
                .saturating_add(self.affinity_slack)
                .saturating_add(extra_slack)
        } else {
            self.max_lanes_per_rank
        };
        self.active_lanes[rank] < cap && self.free_pages[rank] >= estimated_pages
    }

    fn needs_pin_lookahead(&self, bids: &[DpLaneBid]) -> bool {
        if bids.len() <= 1 {
            return false;
        }
        let total_next = self.total_active_lanes().saturating_add(bids.len());
        let cap = self.target_bucket_for(total_next);
        if cap
            .checked_sub(bids.len())
            .is_some_and(|limit| self.active_lanes.iter().all(|&active| active <= limit))
        {
            return false;
        }
        let min_pages = *self.free_pages.iter().min().unwrap();
        bids.iter().all(|bid| bid.estimated_pages <= min_pages)
    }

    fn assign_batch_with_slack(&mut self, bids: &mut [DpLaneBid], allow_slack: bool) {
        if bids.len() <= 1 {
            for bid in bids {
                bid.owner = self.assign_inner::<false>(
                    bid.prefix_hash,
                    bid.estimated_pages,
                    allow_slack,
                    false,
                );
            }
            return;
        }
        let mut batch_counts: HashMap<u64, usize> = HashMap::with_capacity(bids.len());
        let mut has_batch_dups = false;
        for bid in bids.iter() {
            if let Some(hash) = bid.prefix_hash {
                let count = batch_counts.entry(hash).or_insert(0);
                *count += 1;
                if *count >= 2 {
                    has_batch_dups = true;
                }
            }
        }
        if !self.needs_pin_lookahead(bids) {
            for bid in bids {
                let batch_dup = has_batch_dups
                    && bid
                        .prefix_hash
                        .is_some_and(|h| batch_counts.get(&h).copied().unwrap_or(0) >= 2);
                bid.owner = self.assign_inner::<false>(
                    bid.prefix_hash,
                    bid.estimated_pages,
                    allow_slack,
                    batch_dup,
                );
            }
            return;
        }
        let mut pinned_seen: HashMap<u64, ()> = HashMap::new();
        for bid in bids.iter_mut() {
            bid.owner = bid.prefix_hash.and_then(|hash| {
                if self.is_concurrent_duplicate(Some(hash)) || pinned_seen.contains_key(&hash) {
                    return None;
                }
                let home = self.affinity.get(&hash).map(|a| a.home)?;
                if self.active_lanes[home] < self.max_lanes_per_rank {
                    pinned_seen.insert(hash, ());
                    Some(home)
                } else {
                    None
                }
            });
            if let Some(r) = bid.owner {
                self.remaining_pins[r] += 1;
            }
        }
        for bid in bids {
            if let Some(r) = bid.owner {
                self.remaining_pins[r] -= 1;
            }
            let batch_dup = has_batch_dups
                && bid
                    .prefix_hash
                    .is_some_and(|h| batch_counts.get(&h).copied().unwrap_or(0) >= 2);
            bid.owner = self.assign_inner::<true>(
                bid.prefix_hash,
                bid.estimated_pages,
                allow_slack,
                batch_dup,
            );
        }
    }

    fn assign_narrow_batch(&mut self, bids: &mut [DpLaneBid]) {
        if bids.len() <= 1 {
            for bid in bids {
                bid.owner =
                    self.assign_narrow_inner::<false>(bid.prefix_hash, bid.estimated_pages, false);
            }
            return;
        }
        let mut batch_counts: HashMap<u64, usize> = HashMap::with_capacity(bids.len());
        let mut has_batch_dups = false;
        for bid in bids.iter() {
            if let Some(hash) = bid.prefix_hash {
                let count = batch_counts.entry(hash).or_insert(0);
                *count += 1;
                if *count >= 2 {
                    has_batch_dups = true;
                }
            }
        }
        let mut pinned_seen: HashMap<u64, ()> = HashMap::new();
        for bid in bids.iter_mut() {
            bid.owner = bid.prefix_hash.and_then(|hash| {
                if self.is_concurrent_duplicate(Some(hash)) || pinned_seen.contains_key(&hash) {
                    return None;
                }
                let home = self.affinity.get(&hash).map(|a| a.home)?;
                if self.has_capacity(home, bid.estimated_pages) {
                    pinned_seen.insert(hash, ());
                    Some(home)
                } else {
                    None
                }
            });
            if let Some(r) = bid.owner {
                self.remaining_pins[r] += 1;
            }
        }
        for bid in bids {
            if let Some(r) = bid.owner {
                self.remaining_pins[r] -= 1;
            }
            let batch_dup = has_batch_dups
                && bid
                    .prefix_hash
                    .is_some_and(|h| batch_counts.get(&h).copied().unwrap_or(0) >= 2);
            bid.owner =
                self.assign_narrow_inner::<true>(bid.prefix_hash, bid.estimated_pages, batch_dup);
        }
    }

    fn assign_narrow_inner<const LOOKAHEAD: bool>(
        &mut self,
        prefix_hash: Option<u64>,
        estimated_pages: usize,
        batch_dup: bool,
    ) -> Option<usize> {
        let world = self.world_size;
        let min_active = (0..world)
            .filter(|&r| self.has_capacity(r, estimated_pages))
            .map(|r| self.active_lanes[r])
            .min();
        let Some(min_active) = min_active else {
            self.stats.refusals += 1;
            return None;
        };
        let affinity = prefix_hash.and_then(|hash| self.affinity.get(&hash).copied());
        let concurrent_dup = self.is_concurrent_duplicate(prefix_hash);
        if affinity.is_some() && !concurrent_dup {
            self.clear_active_cold(prefix_hash);
        }
        if concurrent_dup {
            let hash = prefix_hash.unwrap();
            let chosen = (self.next_rr..world)
                .chain(0..self.next_rr)
                .filter(|&r| {
                    self.has_capacity(r, estimated_pages) && self.active_lanes[r] == min_active
                })
                .min_by_key(|&r| {
                    let wanted_later = LOOKAHEAD && self.remaining_pins[r] > 0;
                    let warm = affinity.is_some_and(|a| a.is_warm(r));
                    let is_home = affinity.is_some_and(|a| a.home == r);
                    (
                        wanted_later,
                        !warm,
                        self.is_heavy_prefill_rank(r),
                        !is_home,
                        self.recent_owned[r],
                    )
                });
            let Some(rank) = chosen else {
                self.stats.refusals += 1;
                return None;
            };
            self.next_rr = if rank + 1 == world { 0 } else { rank + 1 };
            self.active_lanes[rank] += 1;
            self.increment_active_hash(Some(hash));
            self.stats.total_assignments += 1;
            match affinity {
                None => {
                    self.stats.load_balanced += 1;
                    self.insert_new_affinity(hash, rank);
                }
                Some(a) => {
                    if a.is_warm(rank) {
                        self.stats.affinity_hits += 1;
                        if rank != a.home {
                            self.stats.secondary_affinity_hits += 1;
                        }
                    } else {
                        self.stats.load_balanced += 1;
                        if let Some(entry) = self.affinity.get_mut(&hash) {
                            entry.mark_warm(rank);
                        }
                    }
                    self.touch_recent(hash);
                }
            }
            return Some(rank);
        }
        let total_active: usize = self.active_lanes.iter().sum();
        let target_bucket = self.target_bucket_for(total_active.saturating_add(1));
        let any_below_bucket_all = !self.wide_batch_buckets.is_empty()
            && (0..world).any(|r| {
                self.has_capacity(r, estimated_pages) && self.active_lanes[r] < target_bucket
            });
        let narrow_skew = self.max_skew.min(2);
        let mut preferred_lacked_pages = false;
        if let Some(a) = affinity {
            let preferred = a.home;
            if self.has_capacity(preferred, estimated_pages) {
                let batch_dup_blocked = batch_dup
                    && any_below_bucket_all
                    && self.active_lanes[preferred] >= target_bucket;
                let within_narrow_skew = self.active_lanes[preferred]
                    <= min_active
                        .saturating_add(self.large_cache_skew_limit(narrow_skew, estimated_pages));
                if !batch_dup_blocked && within_narrow_skew {
                    self.active_lanes[preferred] += 1;
                    self.increment_active_hash(prefix_hash);
                    self.stats.total_assignments += 1;
                    self.stats.affinity_hits += 1;
                    if let Some(hash) = prefix_hash {
                        self.touch_recent_home_fast(hash, a);
                    }
                    return Some(preferred);
                }
                self.stats.skew_overrides += 1;
            } else if self.free_pages[preferred] < estimated_pages {
                preferred_lacked_pages = true;
            }
        }
        let balance_fresh_owned = affinity.is_none() && prefix_hash.is_some();
        let any_below_bucket = balance_fresh_owned && any_below_bucket_all;
        let steer_kv = affinity.is_none();
        let any_heavy_cold = affinity.is_none() && min_active > 0 && self.has_heavy_active_cold();
        let balance_cold_pages = affinity.is_none()
            && min_active > 0
            && (estimated_pages >= COLD_PREFILL_BALANCE_MIN_PAGES || any_heavy_cold);
        let eligible_narrow_window = |r: usize| -> bool {
            self.has_capacity(r, estimated_pages)
                && if balance_fresh_owned {
                    self.active_lanes[r] <= min_active.saturating_add(1)
                        && !(any_below_bucket && self.active_lanes[r] >= target_bucket)
                } else {
                    self.active_lanes[r] == min_active
                }
        };
        let any_non_tight =
            steer_kv && (0..world).any(|r| eligible_narrow_window(r) && !self.is_kv_tight(r));
        let any_kv_pressured =
            steer_kv && (0..world).any(|r| eligible_narrow_window(r) && self.is_kv_pressured(r));
        let max_kv_headroom = if any_kv_pressured {
            (0..world)
                .filter(|&r| eligible_narrow_window(r) && (!any_non_tight || !self.is_kv_tight(r)))
                .map(|r| self.kv_headroom_pages[r])
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        let min_recent = if (balance_cold_pages || any_kv_pressured) && balance_fresh_owned {
            (0..world)
                .filter(|&r| {
                    eligible_narrow_window(r) && !(steer_kv && any_non_tight && self.is_kv_tight(r))
                })
                .map(|r| self.recent_owned[r])
                .min()
                .unwrap_or(0)
        } else {
            0
        };
        let min_cold_pages = if balance_cold_pages {
            (0..world)
                .filter(|&r| {
                    eligible_narrow_window(r)
                        && !(steer_kv && any_non_tight && self.is_kv_tight(r))
                        && (!balance_fresh_owned
                            || self.recent_owned[r]
                                <= min_recent.saturating_add(COLD_PREFILL_MAX_RECENT_SLACK))
                })
                .map(|r| self.effective_prefill_pages(r))
                .min()
                .unwrap_or(0)
        } else {
            0
        };
        let chosen = (self.next_rr..world)
            .chain(0..self.next_rr)
            .filter(|&r| {
                self.has_capacity(r, estimated_pages)
                    && if balance_fresh_owned {
                        self.active_lanes[r] <= min_active.saturating_add(1)
                    } else {
                        self.active_lanes[r] == min_active
                    }
            })
            .min_by_key(|&r| {
                let over_bucket = any_below_bucket && self.active_lanes[r] >= target_bucket;
                let wanted_later = LOOKAHEAD && self.remaining_pins[r] > 0;
                let revisit = affinity.is_some_and(|a| a.is_warm(r));
                let kv_tight = steer_kv && any_non_tight && self.is_kv_tight(r);
                let kv_bucket = if any_kv_pressured {
                    max_kv_headroom.saturating_sub(self.kv_headroom_pages[r])
                        / KV_HEADROOM_SKEW_PAGES
                } else {
                    0
                };
                let cold_pages = if balance_cold_pages {
                    self.effective_prefill_pages(r)
                } else {
                    0
                };
                let recent_over_slack = (balance_cold_pages || any_kv_pressured)
                    && balance_fresh_owned
                    && self.recent_owned[r]
                        > min_recent.saturating_add(COLD_PREFILL_MAX_RECENT_SLACK);
                let cold_overloaded = balance_cold_pages
                    && cold_pages >= min_cold_pages.saturating_add(COLD_PREFILL_SKEW_PAGES);
                if balance_fresh_owned {
                    (
                        over_bucket,
                        wanted_later,
                        !revisit,
                        kv_tight,
                        recent_over_slack,
                        cold_overloaded,
                        kv_bucket,
                        self.recent_owned[r],
                        cold_pages,
                        self.active_lanes[r],
                    )
                } else {
                    (
                        false,
                        wanted_later,
                        !revisit,
                        kv_tight,
                        false,
                        cold_overloaded,
                        kv_bucket,
                        self.active_lanes[r],
                        cold_pages,
                        self.recent_owned[r],
                    )
                }
            });
        let Some(rank) = chosen else {
            self.stats.refusals += 1;
            return None;
        };
        self.next_rr = if rank + 1 == world { 0 } else { rank + 1 };
        self.active_lanes[rank] += 1;
        self.increment_active_hash(prefix_hash);
        if affinity.is_none() {
            self.record_active_cold(prefix_hash, rank, estimated_pages);
        }
        self.stats.total_assignments += 1;
        self.stats.load_balanced += 1;
        if let Some(hash) = prefix_hash {
            match affinity {
                None => self.insert_new_affinity(hash, rank),
                Some(_) if preferred_lacked_pages => self.record_affinity(hash, rank),
                Some(a) => {
                    if let Some(entry) = self.affinity.get_mut(&hash) {
                        if a.last_spill != rank {
                            entry.last_spill = rank;
                        }
                        entry.mark_warm(rank);
                    }
                    self.touch_recent(hash);
                }
            }
        }
        Some(rank)
    }

    fn assign_inner<const LOOKAHEAD: bool>(
        &mut self,
        prefix_hash: Option<u64>,
        estimated_pages: usize,
        allow_slack: bool,
        batch_dup: bool,
    ) -> Option<usize> {
        let affinity = prefix_hash.and_then(|hash| self.affinity.get(&hash).copied());
        let concurrent_dup = self.is_concurrent_duplicate(prefix_hash);
        if affinity.is_some() && !concurrent_dup {
            self.clear_active_cold(prefix_hash);
        }
        let effective_allow_slack = allow_slack && !concurrent_dup && !batch_dup;
        if !concurrent_dup && !batch_dup {
            if let Some(a) = affinity {
                let preferred = a.home;
                if a.last_spill == preferred
                    && self.has_affinity_capacity(preferred, estimated_pages, effective_allow_slack)
                    && self.active_lanes[preferred] <= self.max_skew
                {
                    let hash = prefix_hash.unwrap();
                    self.active_lanes[preferred] += 1;
                    self.increment_active_hash(Some(hash));
                    self.stats.total_assignments += 1;
                    self.stats.affinity_hits += 1;
                    self.touch_recent_home_fast(hash, a);
                    return Some(preferred);
                }
            }
        }
        let world = self.world_size;
        let mut min_active = usize::MAX;
        let mut total_active = 0usize;
        for r in 0..world {
            let active = self.active_lanes[r];
            total_active = total_active.saturating_add(active);
            if self.has_capacity(r, estimated_pages) && active < min_active {
                min_active = active;
            }
        }
        if min_active == usize::MAX {
            if effective_allow_slack {
                if let Some(a) = affinity {
                    let extra_slack = self.large_cache_extra_slack(true, estimated_pages);
                    if self.has_affinity_capacity_with_extra_slack(
                        a.home,
                        estimated_pages,
                        true,
                        extra_slack,
                    ) {
                        for r in 0..world {
                            if self.free_pages[r] >= estimated_pages {
                                min_active = min_active.min(self.active_lanes[r]);
                            }
                        }
                    }
                }
            }
            if min_active == usize::MAX {
                self.stats.refusals += 1;
                return None;
            }
        }
        let has_buckets = !self.wide_batch_buckets.is_empty();
        let target_bucket = if has_buckets {
            self.target_bucket_for(total_active.saturating_add(1))
        } else {
            self.max_lanes_per_rank
        };
        let any_below_bucket = has_buckets && min_active < target_bucket;
        let is_binding = |rank: usize, active: usize| -> bool {
            if !LOOKAHEAD {
                return false;
            }
            let pins = self.remaining_pins[rank];
            if pins == 0 {
                return false;
            }
            let hard = pins >= self.max_lanes_per_rank.saturating_sub(active);
            let bucket = has_buckets && active < target_bucket && pins >= target_bucket - active;
            hard || bucket
        };
        if concurrent_dup {
            let hash = prefix_hash.unwrap();
            let chosen = (self.next_rr..world)
                .chain(0..self.next_rr)
                .filter(|&r| {
                    self.has_capacity(r, estimated_pages) && self.active_lanes[r] == min_active
                })
                .min_by_key(|&r| {
                    let active = self.active_lanes[r];
                    let binding = is_binding(r, active);
                    let warm = affinity.is_some_and(|a| a.is_warm(r));
                    let is_home = affinity.is_some_and(|a| a.home == r);
                    (
                        binding,
                        !warm,
                        self.is_heavy_prefill_rank(r),
                        !is_home,
                        self.recent_owned[r],
                    )
                });
            let Some(rank) = chosen else {
                self.stats.refusals += 1;
                return None;
            };
            self.next_rr = if rank + 1 == world { 0 } else { rank + 1 };
            self.active_lanes[rank] += 1;
            self.increment_active_hash(Some(hash));
            self.stats.total_assignments += 1;
            match affinity {
                None => {
                    self.stats.load_balanced += 1;
                    self.insert_new_affinity(hash, rank);
                }
                Some(a) => {
                    if a.is_warm(rank) {
                        self.stats.affinity_hits += 1;
                        if rank != a.home {
                            self.stats.secondary_affinity_hits += 1;
                        }
                    } else {
                        self.stats.load_balanced += 1;
                        if let Some(entry) = self.affinity.get_mut(&hash) {
                            entry.mark_warm(rank);
                        }
                    }
                    self.touch_recent(hash);
                }
            }
            return Some(rank);
        }
        let skew_limit = min_active.saturating_add(self.max_skew);
        if !batch_dup {
            if let Some(a) = affinity {
                let preferred = a.home;
                if a.last_spill == preferred
                    && self.has_affinity_capacity(preferred, estimated_pages, effective_allow_slack)
                    && self.active_lanes[preferred] <= skew_limit
                {
                    let hash = prefix_hash.unwrap();
                    self.active_lanes[preferred] += 1;
                    self.increment_active_hash(Some(hash));
                    self.stats.total_assignments += 1;
                    self.stats.affinity_hits += 1;
                    self.touch_recent_home_fast(hash, a);
                    return Some(preferred);
                }
            }
        }
        let mut preferred_lacked_pages = false;
        if let Some(a) = affinity {
            let hash = prefix_hash.unwrap();
            let preferred = a.home;
            let alt = a.last_spill;
            let alt_usable = alt != preferred
                && self.has_capacity(alt, estimated_pages)
                && self.active_lanes[alt] <= skew_limit
                && !is_binding(alt, self.active_lanes[alt])
                && !(batch_dup && any_below_bucket && self.active_lanes[alt] >= target_bucket);
            let home_extra_slack =
                self.large_cache_extra_slack(effective_allow_slack, estimated_pages);
            let home_skew_limit = min_active
                .saturating_add(self.large_cache_skew_limit(self.max_skew, estimated_pages));
            let home_has_cap = self.has_affinity_capacity_with_extra_slack(
                preferred,
                estimated_pages,
                effective_allow_slack,
                home_extra_slack,
            );
            let home_within_skew = home_has_cap && self.active_lanes[preferred] <= home_skew_limit;
            let batch_dup_over_bucket =
                batch_dup && any_below_bucket && self.active_lanes[preferred] >= target_bucket;
            let bucket_redirect = home_within_skew
                && a.spill_streak > 0
                && any_below_bucket
                && alt_usable
                && self.active_lanes[preferred] >= target_bucket
                && self.active_lanes[alt] < target_bucket;
            if home_within_skew && !bucket_redirect && !batch_dup_over_bucket {
                self.active_lanes[preferred] += 1;
                self.increment_active_hash(Some(hash));
                self.stats.total_assignments += 1;
                self.stats.affinity_hits += 1;
                self.touch_recent_home_fast(hash, a);
                return Some(preferred);
            }
            if home_has_cap && !bucket_redirect {
                self.stats.skew_overrides += 1;
            } else if !home_has_cap && self.free_pages[preferred] < estimated_pages {
                preferred_lacked_pages = true;
            }
            if alt_usable {
                self.active_lanes[alt] += 1;
                self.increment_active_hash(Some(hash));
                self.stats.total_assignments += 1;
                self.stats.affinity_hits += 1;
                self.stats.secondary_affinity_hits += 1;
                if preferred_lacked_pages {
                    self.record_affinity(hash, alt);
                } else {
                    self.record_secondary_use(hash, alt);
                }
                return Some(alt);
            }
        }
        let balance_fresh_owned = affinity.is_none() && prefix_hash.is_some() && min_active > 0;
        let fresh_window = (min_active / FRESH_WINDOW_DIV).clamp(1, self.max_skew.max(1));
        let heavy_cold_window = self.max_skew.min(HEAVY_COLD_MAX_SKEW);
        let steer_kv = affinity.is_none();
        let any_heavy_cold = affinity.is_none() && min_active > 0 && self.has_heavy_active_cold();
        let balance_cold_pages = affinity.is_none()
            && min_active > 0
            && (estimated_pages >= COLD_PREFILL_BALANCE_MIN_PAGES || any_heavy_cold);
        let eligible_wide_window = |r: usize| -> bool {
            if !self.has_capacity(r, estimated_pages) {
                return false;
            }
            let active = self.active_lanes[r];
            if is_binding(r, active) {
                return false;
            }
            if balance_fresh_owned {
                !(any_below_bucket && active >= target_bucket)
                    && active <= min_active.saturating_add(fresh_window)
            } else if any_heavy_cold {
                !(any_below_bucket && active >= target_bucket)
                    && active <= min_active.saturating_add(heavy_cold_window)
            } else {
                active == min_active
            }
        };
        let any_non_tight =
            steer_kv && (0..world).any(|r| eligible_wide_window(r) && !self.is_kv_tight(r));
        let any_kv_pressured =
            steer_kv && (0..world).any(|r| eligible_wide_window(r) && self.is_kv_pressured(r));
        let max_kv_headroom = if any_kv_pressured {
            (0..world)
                .filter(|&r| eligible_wide_window(r) && (!any_non_tight || !self.is_kv_tight(r)))
                .map(|r| self.kv_headroom_pages[r])
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        let min_recent = if (balance_cold_pages || any_kv_pressured) && balance_fresh_owned {
            (0..world)
                .filter(|&r| {
                    eligible_wide_window(r) && !(steer_kv && any_non_tight && self.is_kv_tight(r))
                })
                .map(|r| self.recent_owned[r])
                .min()
                .unwrap_or(0)
        } else {
            0
        };
        let min_cold_pages = if balance_cold_pages {
            (0..world)
                .filter(|&r| {
                    eligible_wide_window(r)
                        && !(steer_kv && any_non_tight && self.is_kv_tight(r))
                        && (!balance_fresh_owned
                            || self.recent_owned[r]
                                <= min_recent.saturating_add(COLD_PREFILL_MAX_RECENT_SLACK))
                })
                .map(|r| self.effective_prefill_pages(r))
                .min()
                .unwrap_or(0)
        } else {
            0
        };
        let chosen = (self.next_rr..world)
            .chain(0..self.next_rr)
            .filter(|&r| self.has_capacity(r, estimated_pages))
            .min_by_key(|&r| {
                let active = self.active_lanes[r];
                let binding = is_binding(r, active);
                let revisit = affinity.is_some_and(|a| a.is_warm(r));
                let recent = self.recent_owned[r];
                let kv_tight = steer_kv && any_non_tight && self.is_kv_tight(r);
                let kv_bucket = if any_kv_pressured {
                    max_kv_headroom.saturating_sub(self.kv_headroom_pages[r])
                        / KV_HEADROOM_SKEW_PAGES
                } else {
                    0
                };
                let cold_pages = if balance_cold_pages {
                    self.effective_prefill_pages(r)
                } else {
                    0
                };
                let recent_over_slack = (balance_cold_pages || any_kv_pressured)
                    && balance_fresh_owned
                    && recent > min_recent.saturating_add(COLD_PREFILL_MAX_RECENT_SLACK);
                let cold_overloaded = balance_cold_pages
                    && cold_pages >= min_cold_pages.saturating_add(COLD_PREFILL_SKEW_PAGES);
                if balance_fresh_owned {
                    let over_bucket = any_below_bucket && active >= target_bucket;
                    let over_window = active > min_active.saturating_add(fresh_window);
                    (
                        usize::from(over_bucket),
                        binding,
                        over_window,
                        kv_tight,
                        recent_over_slack,
                        cold_overloaded,
                        kv_bucket,
                        recent,
                        cold_pages,
                        active,
                    )
                } else if any_heavy_cold {
                    let over_bucket = any_below_bucket && active >= target_bucket;
                    let over_window = active > min_active.saturating_add(heavy_cold_window);
                    (
                        usize::from(over_bucket),
                        binding,
                        over_window,
                        kv_tight,
                        false,
                        cold_overloaded,
                        kv_bucket,
                        active,
                        cold_pages,
                        recent,
                    )
                } else {
                    (
                        active,
                        binding,
                        !revisit,
                        kv_tight,
                        false,
                        cold_overloaded,
                        kv_bucket,
                        recent,
                        cold_pages,
                        active,
                    )
                }
            });
        let Some(rank) = chosen else {
            self.stats.refusals += 1;
            return None;
        };
        self.next_rr = if rank + 1 == world { 0 } else { rank + 1 };
        self.active_lanes[rank] += 1;
        self.increment_active_hash(prefix_hash);
        if affinity.is_none() {
            self.record_active_cold(prefix_hash, rank, estimated_pages);
        }
        self.stats.total_assignments += 1;
        self.stats.load_balanced += 1;
        if let Some(hash) = prefix_hash {
            match affinity {
                None => self.insert_new_affinity(hash, rank),
                Some(_) if preferred_lacked_pages => self.record_affinity(hash, rank),
                Some(_) => self.record_secondary_use(hash, rank),
            }
        }
        Some(rank)
    }

    fn release_with_hash(&mut self, rank: usize, prefix_hash: Option<u64>) {
        if let Some(slot) = self.active_lanes.get_mut(rank) {
            *slot = slot.saturating_sub(1);
        }
        self.decrement_active_hash(prefix_hash);
        if prefix_hash.is_some() {
            self.clear_active_cold(prefix_hash);
        } else if let Some(fifo) = self.unkeyed_cold_fifo.get_mut(rank) {
            if let Some(pages) = fifo.pop_front() {
                if pages > 0 {
                    self.active_cold_pages[rank] =
                        self.active_cold_pages[rank].saturating_sub(pages);
                }
            }
        }
        if rank < self.world_size
            && self.active_lanes[rank] == 0
            && !self.unkeyed_cold_fifo[rank].is_empty()
        {
            let leftover: usize = self.unkeyed_cold_fifo[rank].drain(..).sum();
            self.active_cold_pages[rank] = self.active_cold_pages[rank].saturating_sub(leftover);
        }
        if self.total_active_lanes() == 0 {
            self.active_by_hash.clear();
            self.active_cold_by_hash.clear();
            for fifo in &mut self.unkeyed_cold_fifo {
                fifo.clear();
            }
            self.active_cold_pages.fill(0);
        }
    }
}

#[test]
fn dp_rank_assigner_differential_parity_matches_reference() {
    let mut state = 0xCAFE_BABE_1234_5678u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    for (max_skew, cap, with_buckets, slack) in [
        (0usize, 32usize, false, 0usize),
        (4, 96, true, 0),
        (16, 256, true, 8),
    ] {
        let mut opt = DpRankAssigner::new(4, 32, 70_000, max_skew, cap);
        let mut ref_r = ReferenceRouter::new(4, 32, 70_000, max_skew, cap);
        if with_buckets {
            let buckets = [1, 2, 4, 8, 16, 32];
            opt.set_wide_batch_buckets(buckets);
            ref_r.set_wide_batch_buckets(buckets);
        }
        opt.set_affinity_slack(slack);
        ref_r.set_affinity_slack(slack);
        let mut leased = Vec::new();
        for step in 0..1_500u64 {
            let next_pages = |rng: &mut dyn FnMut() -> u64| -> usize {
                let r = rng();
                if r.is_multiple_of(5) {
                    (r % 1_800 + 256) as usize
                } else {
                    (r % 200 + 1) as usize
                }
            };
            match next_u64() % 12 {
                0..=2 => {
                    let key = (next_u64() % 5 != 0).then(|| next_u64() % 180);
                    let pages = next_pages(&mut next_u64);
                    let allow_slack = next_u64() % 2 == 0;
                    let a = opt.assign_with_slack(key, pages, allow_slack);
                    let b = ref_r.assign_inner::<false>(key, pages, allow_slack, false);
                    assert_eq!(a, b, "assign mismatch step={step}");
                    if let Some(r) = a {
                        leased.push((r, key));
                    }
                }
                3..=4 => {
                    let n = (next_u64() % 12 + 1) as usize;
                    let allow_slack = next_u64() % 2 == 0;
                    let mut bids_a: Vec<_> = (0..n)
                        .map(|_| {
                            let key = (next_u64() % 4 != 0).then(|| next_u64() % 180);
                            bid(key, next_pages(&mut next_u64))
                        })
                        .collect();
                    let mut bids_b = bids_a.clone();
                    if step % 2 == 0 {
                        opt.assign_batch_with_slack(&mut bids_a, allow_slack);
                        ref_r.assign_batch_with_slack(&mut bids_b, allow_slack);
                    } else {
                        opt.assign_narrow_batch(&mut bids_a);
                        ref_r.assign_narrow_batch(&mut bids_b);
                    }
                    let owners_a: Vec<_> = bids_a.iter().map(|x| x.owner).collect();
                    let owners_b: Vec<_> = bids_b.iter().map(|x| x.owner).collect();
                    assert_eq!(owners_a, owners_b, "batch mismatch step={step}");
                    for x in bids_a {
                        if let Some(r) = x.owner {
                            leased.push((r, x.prefix_hash));
                        }
                    }
                }
                5 => {
                    let key = (next_u64() % 4 != 0).then(|| next_u64() % 180);
                    let pages = next_pages(&mut next_u64);
                    let a = opt.assign_narrow_balanced(key, pages);
                    let b = ref_r.assign_narrow_inner::<false>(key, pages, false);
                    assert_eq!(a, b, "narrow mismatch step={step}");
                    if let Some(r) = a {
                        leased.push((r, key));
                    }
                }
                6 => {
                    let k = next_u64() % 180;
                    let r = (next_u64() % 4) as usize;
                    opt.record_affinity(k, r);
                    ref_r.record_affinity(k, r);
                }
                7 => {
                    let r = (next_u64() % 4) as usize;
                    let pages = if next_u64() % 8 == 0 { 50 } else { 70_000 };
                    opt.update_free_pages(r, pages);
                    ref_r.update_free_pages(r, pages);
                }
                8 => {
                    let r = (next_u64() % 4) as usize;
                    let hr = match next_u64() % 4 {
                        0 => 1_200,
                        1 => 9_000,
                        2 => 15_000,
                        _ => 50_000,
                    };
                    opt.update_kv_headroom(r, hr, 70_000);
                    ref_r.update_kv_headroom(r, hr, 70_000);
                }
                9 => {
                    let r = (next_u64() % 4) as usize;
                    let pages = match next_u64() % 5 {
                        0 => 0,
                        1 => 32,
                        2 => 64,
                        3 => 160,
                        _ => 512,
                    };
                    opt.update_prefill_backlog(r, pages);
                    ref_r.update_prefill_backlog(r, pages);
                }
                _ => {
                    if !leased.is_empty() {
                        let idx = (next_u64() as usize) % leased.len();
                        let (r, key) = leased.swap_remove(idx);
                        opt.release_with_hash(r, key);
                        ref_r.release_with_hash(r, key);
                    }
                }
            }
            if leased.len() > 110 {
                for _ in 0..24 {
                    let idx = (next_u64() as usize) % leased.len();
                    let (r, key) = leased.swap_remove(idx);
                    opt.release_with_hash(r, key);
                    ref_r.release_with_hash(r, key);
                }
            }
            assert_eq!(opt.stats(), ref_r.stats, "stats mismatch step={step}");
            assert_eq!(
                opt.active_lanes, ref_r.active_lanes,
                "active mismatch step={step}"
            );
            assert_eq!(opt.next_rr, ref_r.next_rr, "next_rr mismatch step={step}");
            assert_eq!(opt.owned_affinities, ref_r.owned_affinities);
            assert_eq!(opt.recent_owned, ref_r.recent_owned);
            assert_eq!(opt.active_cold_pages, ref_r.active_cold_pages);
            assert_eq!(opt.live_prefill_pages, ref_r.live_prefill_pages);
            if step % 50 == 0 {
                assert_router_invariants(&opt);
            }
        }
        for (r, key) in leased {
            opt.release_with_hash(r, key);
            ref_r.release_with_hash(r, key);
        }
        assert_eq!(opt.stats(), ref_r.stats);
        assert_router_invariants(&opt);
    }
}

#[test]
#[ignore = "CPU release microbenchmark for DpRankAssigner PrefixU64Hasher, scratch batch, and fused scans A/B"]
fn bench_dp_rank_assigner_ab() {
    use std::hint::black_box;
    use std::time::Instant;

    // 1. Warm steady-state high-load (`active = [48; 4] > max_skew = 16`, 64-bid wave + release).
    {
        let mut opt = DpRankAssigner::new(4, 128, 70_000, 16, 16_384);
        let mut ref_r = ReferenceRouter::new(4, 128, 70_000, 16, 16_384);
        let buckets = [1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128];
        opt.set_wide_batch_buckets(buckets);
        ref_r.set_wide_batch_buckets(buckets);
        for i in 0..256u64 {
            let r = (i % 4) as usize;
            opt.record_affinity(10_000 + i, r);
            ref_r.record_affinity(10_000 + i, r);
        }
        opt.active_lanes = vec![48; 4];
        ref_r.active_lanes = vec![48; 4];
        let template: Vec<DpLaneBid> = (0..64u64).map(|i| bid(Some(10_000 + i), 32)).collect();
        let iters = 10_000usize;
        let mut ref_runs = [0u128; 3];
        let mut opt_runs = [0u128; 3];
        for run in 0..3 {
            let mut bids_r = template.clone();
            let t0 = Instant::now();
            for _ in 0..iters {
                ref_r.assign_batch_with_slack(&mut bids_r, true);
                for b in &bids_r {
                    ref_r.release_with_hash(b.owner.unwrap(), b.prefix_hash);
                }
            }
            black_box(&bids_r);
            ref_runs[run] = t0.elapsed().as_nanos();

            let mut bids_o = template.clone();
            let t1 = Instant::now();
            for _ in 0..iters {
                opt.assign_batch_with_slack(&mut bids_o, true);
                for b in &bids_o {
                    opt.release_with_hash(b.owner.unwrap(), b.prefix_hash);
                }
            }
            black_box(&bids_o);
            opt_runs[run] = t1.elapsed().as_nanos();
        }
        ref_runs.sort_unstable();
        opt_runs.sort_unstable();
        let ref_us = ref_runs[1] as f64 / (iters as f64 * 1_000.0);
        let opt_us = opt_runs[1] as f64 / (iters as f64 * 1_000.0);
        eprintln!(
            "BENCH_DPEP warm_steady_high_load_b64: ref_med={ref_us:.2}us/wave opt_med={opt_us:.2}us/wave speedup={:.2}x",
            ref_us / opt_us
        );
    }

    // 2. Cold-storm batch (`64` fresh cold prompts per wave under KV pressure + cold-prefill balancing).
    {
        let mut opt = DpRankAssigner::new(4, 256, 70_000, 16, 16_384);
        let mut ref_r = ReferenceRouter::new(4, 256, 70_000, 16, 16_384);
        let buckets = [1, 2, 4, 8, 16, 32, 64, 128, 256];
        opt.set_wide_batch_buckets(buckets);
        ref_r.set_wide_batch_buckets(buckets);
        for (r, hr) in [(0, 9_000), (1, 14_000), (2, 8_500), (3, 1_200)] {
            opt.update_kv_headroom(r, hr, 70_000);
            ref_r.update_kv_headroom(r, hr, 70_000);
        }
        opt.active_lanes = vec![32; 4];
        ref_r.active_lanes = vec![32; 4];
        let iters = 4_000usize;
        let mut ref_runs = [0u128; 3];
        let mut opt_runs = [0u128; 3];
        let mut key_base = 1_000_000u64;
        for run in 0..3 {
            let mut bids_r = vec![bid(None, 140); 64];
            let mut bids_o = vec![bid(None, 140); 64];
            let start_key = key_base;
            let t0 = Instant::now();
            for it in 0..iters {
                let base = start_key + (it as u64) * 64;
                for (j, b) in bids_r.iter_mut().enumerate() {
                    b.prefix_hash = Some(base + j as u64);
                }
                ref_r.assign_batch_with_slack(&mut bids_r, false);
                for b in &bids_r {
                    ref_r.release_with_hash(b.owner.unwrap(), b.prefix_hash);
                }
            }
            black_box(&bids_r);
            ref_runs[run] = t0.elapsed().as_nanos();

            let t1 = Instant::now();
            for it in 0..iters {
                let base = start_key + (it as u64) * 64;
                for (j, b) in bids_o.iter_mut().enumerate() {
                    b.prefix_hash = Some(base + j as u64);
                }
                opt.assign_batch_with_slack(&mut bids_o, false);
                for b in &bids_o {
                    opt.release_with_hash(b.owner.unwrap(), b.prefix_hash);
                }
            }
            black_box(&bids_o);
            opt_runs[run] = t1.elapsed().as_nanos();
            key_base += (iters as u64) * 64;
        }
        ref_runs.sort_unstable();
        opt_runs.sort_unstable();
        let ref_us = ref_runs[1] as f64 / (iters as f64 * 1_000.0);
        let opt_us = opt_runs[1] as f64 / (iters as f64 * 1_000.0);
        eprintln!(
            "BENCH_DPEP cold_storm_kv_pressured_b64: ref_med={ref_us:.2}us/wave opt_med={opt_us:.2}us/wave speedup={:.2}x",
            ref_us / opt_us
        );
    }

    // 3. Narrow batch (`16` bids per wave, mixed warm + cold, lookahead always active).
    {
        let mut opt = DpRankAssigner::new(4, 128, 70_000, 16, 16_384);
        let mut ref_r = ReferenceRouter::new(4, 128, 70_000, 16, 16_384);
        let buckets = [1, 2, 4, 8, 16, 32, 64, 128];
        opt.set_wide_batch_buckets(buckets);
        ref_r.set_wide_batch_buckets(buckets);
        for i in 0..32u64 {
            let r = (i % 4) as usize;
            opt.record_affinity(50_000 + i, r);
            ref_r.record_affinity(50_000 + i, r);
        }
        let iters = 10_000usize;
        let mut ref_runs = [0u128; 3];
        let mut opt_runs = [0u128; 3];
        let mut key_base = 5_000_000u64;
        for run in 0..3 {
            let mut bids_r = vec![bid(None, 64); 16];
            let mut bids_o = vec![bid(None, 64); 16];
            let start_key = key_base;
            let t0 = Instant::now();
            for it in 0..iters {
                for (j, b) in bids_r.iter_mut().enumerate() {
                    b.prefix_hash = Some(if j < 12 {
                        50_000 + ((it + j) as u64 % 32)
                    } else {
                        start_key + (it as u64) * 4 + (j - 12) as u64
                    });
                }
                ref_r.assign_narrow_batch(&mut bids_r);
                for b in &bids_r {
                    ref_r.release_with_hash(b.owner.unwrap(), b.prefix_hash);
                }
            }
            black_box(&bids_r);
            ref_runs[run] = t0.elapsed().as_nanos();

            let t1 = Instant::now();
            for it in 0..iters {
                for (j, b) in bids_o.iter_mut().enumerate() {
                    b.prefix_hash = Some(if j < 12 {
                        50_000 + ((it + j) as u64 % 32)
                    } else {
                        start_key + (it as u64) * 4 + (j - 12) as u64
                    });
                }
                opt.assign_narrow_batch(&mut bids_o);
                for b in &bids_o {
                    opt.release_with_hash(b.owner.unwrap(), b.prefix_hash);
                }
            }
            black_box(&bids_o);
            opt_runs[run] = t1.elapsed().as_nanos();
            key_base += (iters as u64) * 4;
        }
        ref_runs.sort_unstable();
        opt_runs.sort_unstable();
        let ref_us = ref_runs[1] as f64 / (iters as f64 * 1_000.0);
        let opt_us = opt_runs[1] as f64 / (iters as f64 * 1_000.0);
        eprintln!(
            "BENCH_DPEP narrow_mixed_b16: ref_med={ref_us:.2}us/wave opt_med={opt_us:.2}us/wave speedup={:.2}x",
            ref_us / opt_us
        );
    }
}

#[test]
fn live_prefill_backlog_steers_cold_shared_warm_and_dup_arrivals_without_breaking_affinity() {
    let mut router = DpRankAssigner::new(4, 256, 100_000, 16, 65_536);
    router.set_wide_batch_buckets([1, 2, 4, 6, 8, 16, 32, 64, 128, 256]);
    router.active_lanes = vec![8, 8, 8, 8];

    // All 4 ranks are warm on the shared coding-agent system preamble; rank 0
    // was last touched (`last_rank = 0`), while session `77_001` has unique
    // affinity on rank 0 (`home = 0`).
    let mut shared_preamble = ContentPrefixes::EMPTY;
    shared_preamble.push(0xAA01_0001, 4_096);
    for r in [1, 2, 3, 0] {
        router.record_content_prefixes(&shared_preamble, r);
    }
    router.record_affinity(77_001, 0);

    // Rank 0 begins chewing through a 64k-token returning-turn tool-output
    // prefill (`512` pages >= `HEAVY_COLD_PREFILL_PAGES = 128`), while
    // `active_cold_pages` stays `[0, 0, 0, 0]`.
    router.update_prefill_backlog(0, 512);
    assert_eq!(router.active_cold_pages, vec![0, 0, 0, 0]);
    assert!(router.has_heavy_active_cold());

    // 1. Wide shared-preamble content match must steer to a warm, prefill-free
    //    peer (`!= 0`) instead of `last_rank = 0`.
    let mut shared_turn = shared_preamble;
    shared_turn.push(0xAA01_0002, 8_192);
    let picked_shared_wide = router
        .assign_with_slack_and_content(None, shared_turn, 32, true)
        .expect("shared preamble wide");
    assert_ne!(
        picked_shared_wide, 0,
        "Wide shared-preamble arrival must avoid live-prefill-heavy rank 0"
    );
    router.release_with_hash(picked_shared_wide, None);

    // 2. Narrow shared-preamble content match must also steer around rank 0.
    let picked_shared_narrow = router
        .assign_narrow_balanced_with_content(None, shared_turn, 32)
        .expect("shared preamble narrow");
    assert_ne!(
        picked_shared_narrow, 0,
        "Narrow shared-preamble arrival must avoid live-prefill-heavy rank 0"
    );
    router.release_with_hash(picked_shared_narrow, None);

    // 3. Brand-new short cold arrivals (both keyed and headerless) steer onto
    //    clean siblings `{1, 2, 3}` while keeping skew <= `HEAVY_COLD_MAX_SKEW + 1`.
    let mut fresh_leased = Vec::new();
    for i in 0..6u64 {
        let key = (i % 2 == 0).then_some(88_000 + i);
        let r = router.assign(key, 8).expect("fresh short arrival");
        assert_ne!(
            r, 0,
            "fresh arrival #{i} must steer away from live-prefill-heavy rank 0 (active={:?})",
            router.active_lanes
        );
        fresh_leased.push((r, key));
    }
    let min_a = *router.active_lanes.iter().min().unwrap();
    let max_a = *router.active_lanes.iter().max().unwrap();
    assert!(
        max_a - min_a <= HEAVY_COLD_MAX_SKEW + 1,
        "live prefill steering must preserve content_skew bound (active={:?})",
        router.active_lanes
    );
    for (r, key) in fresh_leased {
        router.release_with_hash(r, key);
    }

    // 4. Returning single-home warm session (`77_001` on rank 0) MUST keep its
    //    warm `home = 0` affinity rather than spilling cold.
    let picked_home = router.assign(Some(77_001), 32).expect("warm home turn");
    assert_eq!(picked_home, 0);
    router.release_with_hash(0, Some(77_001));

    // 5. Concurrent same-prefix duplicate (`concurrent_dup`, active_hash >= 2)
    //    with two warm ranks (`0` heavy-prefill, `1` clean) at `min_active`
    //    picks clean warm rank 1.
    let mut dup_router = DpRankAssigner::new(4, 64, 100_000, 8, 1_024);
    dup_router.record_affinity(91_000, 0);
    dup_router.record_secondary_use(91_000, 1);
    assert_eq!(dup_router.assign(Some(91_000), 16), Some(0));
    assert_eq!(dup_router.assign(Some(91_000), 16), Some(0));
    dup_router.active_lanes = vec![4, 4, 4, 4];
    dup_router.update_prefill_backlog(0, 256);
    let third = dup_router.assign(Some(91_000), 16).expect("third dup");
    assert_eq!(
        third, 1,
        "concurrent_dup must prefer clean warm rank 1 over heavy-prefill warm rank 0"
    );

    // 6. Clearing rank 0's live prefill backlog restores normal routing immediately.
    router.update_prefill_backlog(0, 0);
    assert!(!router.has_heavy_active_cold());
    assert_router_invariants(&router);
}

#[test]
fn rank_world_publish_prefill_backlog_quantizes_and_resets_cleanly() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .unwrap(),
        )
        .unwrap();
    world.init_dp_ep_router(64, 100_000);

    // Below one quantum (< 32 pages / 4k tokens) stays at 0 without steering.
    world.dp_ep_publish_prefill_backlog(0, 31);
    assert_eq!(
        world.dp_ep_router_live_prefill_pages().unwrap(),
        vec![0, 0, 0, 0]
    );

    // Crossing 32, 64 (skew), and 128 (heavy) boundaries preserves exact regimes.
    world.dp_ep_publish_prefill_backlog(0, 63);
    assert_eq!(world.dp_ep_router_live_prefill_pages().unwrap()[0], 32);
    world.dp_ep_publish_prefill_backlog(0, 127);
    assert_eq!(world.dp_ep_router_live_prefill_pages().unwrap()[0], 96);
    world.dp_ep_publish_prefill_backlog(0, 130);
    assert_eq!(world.dp_ep_router_live_prefill_pages().unwrap()[0], 128);

    // Resetting to 0 (e.g. prefill finished / epoch Done) clears backlog cleanly.
    world.dp_ep_publish_prefill_backlog(0, 0);
    assert_eq!(
        world.dp_ep_router_live_prefill_pages().unwrap(),
        vec![0, 0, 0, 0]
    );
}
