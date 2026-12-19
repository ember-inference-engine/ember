//! Bounded single-flight decoded-resource cache shared across ranks (and
//! intra-rank duplicate cubins) of a same-process [`Payload2`] world.
//!
//! During a 4-rank DSV4.1 boot, each rank writes its own per-rank
//! `kernels.safetensors` container (distinct `payload_id` and `stored.offset`)
//! and frequently emits duplicate copies of identical cubin bitstreams within a
//! single rank (e.g. 40,931 total module resources across 4 ranks backed by
//! only 4,240 unique compressed cubin chains). Keying on container location
//! (`payload_id`, `stored.offset`) yields a 0% hit rate on real multi-rank
//! packages.
//!
//! Entries are keyed strictly by the Ed25519-signed cryptographic content
//! identity of the stored [`Resource`] (`stored.nbytes`, `decoded_nbytes`,
//! `chunk_nbytes`, `chunk_count`, and the ordered `chunk_sha256` list; single-
//! chunk resources copy their existing 32-byte digest with zero extra SHA-256
//! work). Every caller still verifies authentication, its own `planned_resource`,
//! its own backing file's admission stamp, and its rank-scoped payload
//! descriptor bounds before consulting the cache; explicit/background
//! whole-payload verification passes bypass this cache entirely. Under
//! SHA-256 collision resistance, a cache hit can only ever return the exact
//! plaintext committed to by the caller's signed `chunk_sha256` chain.
//!
//! Each in-flight decode owns its own per-entry [`Condvar`] waiter so sibling
//! ranks never wake on unrelated cubins and never re-lock the global cache map
//! after their cubin completes. Decoded buffers are wrapped zero-copy in
//! `Arc<Vec<u8>>`, evicted immediately once the final expected occurrence is
//! consumed, and capped at 512 MiB resident via FIFO eviction under rank skew.

use super::Payload2RankView;
use super::Resource;
use crate::Result;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Maximum decoded size of a single cached resource (64 MiB). Covers large
/// shared cubins (e.g. 43 MiB / 24 MiB on DSV4.1) while bypassing oversized
/// resources directly per reader.
pub(super) const MAX_ENTRY_BYTES: usize = 64 << 20;

/// Maximum resident decoded bytes retained simultaneously across ready entries
/// (512 MiB). Absorbs cross-rank boot skew across ~342–450 MiB of unique DSV4.1
/// cubins without evicting before trailing ranks consume them; every entry is
/// still evicted immediately on its final read so steady-state residency drops
/// to 0 B once module loading completes.
const MAX_RESIDENT_BYTES: usize = 512 << 20;

/// Stack-allocated cryptographic content identity of one signed executable
/// [`Resource`], independent of per-rank container `payload_id` and offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct SharedResourceKey {
    stored_nbytes: u64,
    decoded_nbytes: u64,
    chunk_nbytes: u32,
    chunk_count: u64,
    chunks_digest: [u8; 32],
}

impl SharedResourceKey {
    pub(super) fn from_resource(resource: &Resource) -> Self {
        let chunk_count = resource.chunk_sha256.len() as u64;
        let chunks_digest = match resource.chunk_sha256.as_slice() {
            [single] => *single,
            chunks => {
                let mut hasher = Sha256::new();
                hasher.update(chunk_count.to_le_bytes());
                for chunk in chunks {
                    hasher.update(chunk);
                }
                hasher.finalize().into()
            }
        };
        Self {
            stored_nbytes: resource.stored.nbytes,
            decoded_nbytes: resource.decoded_nbytes,
            chunk_nbytes: resource.chunk_nbytes,
            chunk_count,
            chunks_digest,
        }
    }

    /// True only when the resource carries well-formed nonzero lengths and a
    /// matching signed chunk-digest count. Malformed resources bypass the cache
    /// so `resource_bounds` reports the exact per-resource manifest error.
    #[inline]
    fn is_cacheable(&self) -> bool {
        self.stored_nbytes > 0
            && self.decoded_nbytes > 0
            && self.chunk_nbytes > 0
            && self.chunk_count > 0
            && self.chunk_count == self.stored_nbytes.div_ceil(u64::from(self.chunk_nbytes))
    }
}

enum InFlightOutcome {
    Pending,
    Done(Arc<Vec<u8>>),
    Failed,
}

struct InFlightWaiter {
    outcome: Mutex<InFlightOutcome>,
    ready: Condvar,
}

impl InFlightWaiter {
    fn new() -> Self {
        Self {
            outcome: Mutex::new(InFlightOutcome::Pending),
            ready: Condvar::new(),
        }
    }

    fn wait(&self) -> Option<Arc<Vec<u8>>> {
        let mut guard = self
            .outcome
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            match &*guard {
                InFlightOutcome::Pending => {
                    guard = self
                        .ready
                        .wait(guard)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                }
                InFlightOutcome::Done(bytes) => return Some(Arc::clone(bytes)),
                InFlightOutcome::Failed => return None,
            }
        }
    }

    fn complete(&self, bytes: Arc<Vec<u8>>) {
        let mut guard = self
            .outcome
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = InFlightOutcome::Done(bytes);
        self.ready.notify_all();
    }

    fn fail(&self) {
        let mut guard = self
            .outcome
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = InFlightOutcome::Failed;
        self.ready.notify_all();
    }
}

enum Slot {
    InFlight {
        waiter: Arc<InFlightWaiter>,
        waiters: usize,
    },
    Ready {
        bytes: Arc<Vec<u8>>,
        remaining: usize,
        seq: u64,
    },
}

#[derive(Default)]
struct CacheState {
    entries: HashMap<SharedResourceKey, Slot>,
    fifo: VecDeque<(u64, SharedResourceKey)>,
    resident_bytes: usize,
    next_seq: u64,
    decodes: usize,
    hits: usize,
}

/// Process-local single-flight cache of authenticated, decompressed executable
/// resources shared across ranks reading the same [`super::Payload2`].
pub(super) struct ResourceDecodeCache {
    state: Mutex<CacheState>,
    /// Lazy exact `(total_across_ranks, max_per_rank)` content multiplicity
    /// across `Payload2::rank_views`, populated only on multi-rank boots so
    /// single-rank boots pay zero setup.
    multiplicities: OnceLock<HashMap<SharedResourceKey, (usize, usize)>>,
    max_resident_bytes: usize,
}

impl Default for ResourceDecodeCache {
    fn default() -> Self {
        Self::with_capacity(MAX_RESIDENT_BYTES)
    }
}

impl std::fmt::Debug for ResourceDecodeCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResourceDecodeCache")
            .field("max_resident_bytes", &self.max_resident_bytes)
            .finish()
    }
}

struct InFlightGuard<'a> {
    cache: &'a ResourceDecodeCache,
    key: Option<SharedResourceKey>,
    waiter: Option<Arc<InFlightWaiter>>,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if let (Some(key), Some(waiter)) = (self.key.take(), self.waiter.take()) {
            let mut state = self
                .cache
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(Slot::InFlight {
                waiter: current, ..
            }) = state.entries.get(&key)
            {
                if Arc::ptr_eq(current, &waiter) {
                    state.entries.remove(&key);
                }
            }
            drop(state);
            waiter.fail();
        }
    }
}

fn count_resource_multiplicities<'a>(
    ranks: impl IntoIterator<Item = &'a [Resource]>,
) -> HashMap<SharedResourceKey, (usize, usize)> {
    let mut map: HashMap<SharedResourceKey, (usize, usize)> = HashMap::new();
    let mut per_rank: HashMap<SharedResourceKey, usize> = HashMap::new();
    for resources in ranks {
        per_rank.clear();
        for resource in resources {
            let k = SharedResourceKey::from_resource(resource);
            if k.is_cacheable() {
                *per_rank.entry(k).or_insert(0) += 1;
            }
        }
        for (k, rank_count) in per_rank.drain() {
            let entry = map.entry(k).or_insert((0, 0));
            entry.0 = entry.0.saturating_add(rank_count);
            entry.1 = entry.1.max(rank_count);
        }
    }
    map
}

fn resolve_expected_readers(
    counts: &HashMap<SharedResourceKey, (usize, usize)>,
    rank_count: usize,
    key: SharedResourceKey,
    expected_readers: usize,
) -> usize {
    if expected_readers <= 1 || !key.is_cacheable() {
        return 1;
    }
    let Some(&(total, max_per_rank)) = counts.get(&key) else {
        return 1;
    };
    if expected_readers >= rank_count {
        total
    } else {
        max_per_rank.saturating_mul(expected_readers).min(total)
    }
}

impl ResourceDecodeCache {
    pub(super) fn with_capacity(max_resident_bytes: usize) -> Self {
        Self {
            state: Mutex::new(CacheState::default()),
            multiplicities: OnceLock::new(),
            max_resident_bytes,
        }
    }

    /// Expected number of reads that will request `key` in this world,
    /// counting both cross-rank sharing and intra-rank duplicate cubins.
    ///
    /// For multi-rank packages (`rank_views.len() > 1`), counts exact content
    /// occurrences across every rank view: full-world boots
    /// (`expected_readers >= rank_views.len()`) get the exact total so each
    /// entry evicts immediately on its final consumer, partial-world callers
    /// scale by `max_per_rank * expected_readers` (capped at `total`), and
    /// unique or malformed resources return `1` to bypass the cache. For
    /// single-rank packages with synthetic multi-reader callers, honors
    /// `expected_readers` directly.
    pub(super) fn readers_for(
        &self,
        rank_views: &[Payload2RankView],
        key: SharedResourceKey,
        expected_readers: usize,
    ) -> usize {
        if expected_readers <= 1 || !key.is_cacheable() {
            return 1;
        }
        if rank_views.len() <= 1 {
            return expected_readers;
        }
        let counts = self.multiplicities.get_or_init(|| {
            count_resource_multiplicities(
                rank_views.iter().map(|view| view.body.resources.as_slice()),
            )
        });
        resolve_expected_readers(counts, rank_views.len(), key, expected_readers)
    }

    /// Return the authenticated plaintext for `key`, deduplicating concurrent
    /// decodes across ranks and evicting the entry as soon as the final
    /// expected reader consumes it.
    pub(super) fn get_or_decode<F>(
        &self,
        key: SharedResourceKey,
        expected_readers: usize,
        decode: F,
    ) -> Result<Arc<Vec<u8>>>
    where
        F: FnOnce() -> Result<Vec<u8>>,
    {
        if expected_readers <= 1 {
            return decode().map(Arc::new);
        }
        let waiter = loop {
            let pending = {
                let mut state = self
                    .state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                match state.entries.get_mut(&key) {
                    Some(Slot::InFlight { waiter, waiters }) => {
                        *waiters = waiters.saturating_add(1);
                        Some(Arc::clone(waiter))
                    }
                    Some(Slot::Ready {
                        bytes, remaining, ..
                    }) => {
                        let out = Arc::clone(bytes);
                        *remaining = remaining.saturating_sub(1);
                        let exhausted = *remaining == 0;
                        state.hits += 1;
                        if exhausted {
                            state.entries.remove(&key);
                            state.resident_bytes = state.resident_bytes.saturating_sub(out.len());
                            if state.entries.is_empty() {
                                state.fifo.clear();
                            }
                        }
                        return Ok(out);
                    }
                    None => {
                        let waiter = Arc::new(InFlightWaiter::new());
                        state.entries.insert(
                            key,
                            Slot::InFlight {
                                waiter: Arc::clone(&waiter),
                                waiters: 0,
                            },
                        );
                        break waiter;
                    }
                }
            };
            if let Some(pending_waiter) = pending {
                if let Some(bytes) = pending_waiter.wait() {
                    return Ok(bytes);
                }
            }
        };

        let mut guard = InFlightGuard {
            cache: self,
            key: Some(key),
            waiter: Some(Arc::clone(&waiter)),
        };
        let bytes = Arc::new(decode()?);

        {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.key = None;
            guard.waiter = None;
            state.decodes += 1;
            let arrived_waiters = match state.entries.remove(&key) {
                Some(Slot::InFlight { waiters, .. }) => waiters,
                _ => 0,
            };
            state.hits += arrived_waiters;
            let remaining = expected_readers.saturating_sub(1 + arrived_waiters);
            let need = bytes.len();
            if remaining > 0 && need <= MAX_ENTRY_BYTES && need <= self.max_resident_bytes {
                while state.resident_bytes.saturating_add(need) > self.max_resident_bytes {
                    let Some((evict_seq, evict_key)) = state.fifo.pop_front() else {
                        break;
                    };
                    let matches_seq = matches!(
                        state.entries.get(&evict_key),
                        Some(Slot::Ready { seq, .. }) if *seq == evict_seq
                    );
                    if matches_seq {
                        if let Some(Slot::Ready { bytes: old, .. }) =
                            state.entries.remove(&evict_key)
                        {
                            state.resident_bytes = state.resident_bytes.saturating_sub(old.len());
                        }
                    }
                }
                if state.resident_bytes.saturating_add(need) <= self.max_resident_bytes {
                    let seq = state.next_seq;
                    state.next_seq = state.next_seq.wrapping_add(1);
                    state.resident_bytes += need;
                    state.fifo.push_back((seq, key));
                    state.entries.insert(
                        key,
                        Slot::Ready {
                            bytes: Arc::clone(&bytes),
                            remaining,
                            seq,
                        },
                    );
                }
            }
        }
        waiter.complete(Arc::clone(&bytes));
        Ok(bytes)
    }

    #[cfg(test)]
    pub(super) fn stats(&self) -> (usize, usize, usize) {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (state.decodes, state.hits, state.resident_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;

    fn key_with_hash(id: u64, decoded_nbytes: u64, chunk_hash: [u8; 32]) -> SharedResourceKey {
        let resource = Resource {
            resource_id: id,
            kind: 1,
            stored: super::super::PayloadSlice {
                payload_id: vec![0x11; 32],
                offset: id * 1024,
                nbytes: 512,
            },
            decoded_nbytes,
            chunk_nbytes: 4096,
            chunk_sha256: vec![chunk_hash],
        };
        SharedResourceKey::from_resource(&resource)
    }

    fn key(id: u64, decoded_nbytes: u64) -> SharedResourceKey {
        key_with_hash(id, decoded_nbytes, [id as u8; 32])
    }

    #[test]
    fn four_rank_single_flight_decodes_once_and_evicts_on_last_reader() {
        let cache = Arc::new(ResourceDecodeCache::default());
        let decodes = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(4));
        let k = key(7, 4096);

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let cache = Arc::clone(&cache);
                let decodes = Arc::clone(&decodes);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    cache
                        .get_or_decode(k, 4, || {
                            decodes.fetch_add(1, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(15));
                            Ok(vec![0xABu8; 4096])
                        })
                        .expect("decode succeeds")
                })
            })
            .collect();

        for h in handles {
            let got = h.join().unwrap();
            assert_eq!(got.len(), 4096);
            assert!(got.iter().all(|&b| b == 0xAB));
        }
        assert_eq!(decodes.load(Ordering::SeqCst), 1);
        assert_eq!(cache.stats(), (1, 3, 0));
    }

    #[test]
    fn decode_error_releases_inflight_waiters_without_deadlock() {
        let cache = Arc::new(ResourceDecodeCache::default());
        let attempts = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(2));
        let k = key(9, 128);

        let handles: Vec<_> = (0..2)
            .map(|_| {
                let cache = Arc::clone(&cache);
                let attempts = Arc::clone(&attempts);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    cache.get_or_decode(k, 2, || {
                        let n = attempts.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(10));
                        if n == 0 {
                            Err(crate::Error::Container("injected decode error".into()))
                        } else {
                            Ok(vec![0x5Cu8; 128])
                        }
                    })
                })
            })
            .collect();

        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(results.iter().filter(|r| r.is_err()).count(), 1);
        assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn fifo_capacity_cap_evicts_oldest_ready_entries_without_exceeding_bound() {
        let cache = ResourceDecodeCache::with_capacity(2048);
        for i in 0..5u64 {
            let out = cache
                .get_or_decode(key(i, 1024), 4, || Ok(vec![i as u8; 1024]))
                .unwrap();
            assert_eq!(out[0], i as u8);
            let (_, _, resident) = cache.stats();
            assert!(
                resident <= 2048,
                "resident {resident} exceeded 2048 B cap at i={i}"
            );
        }
        // Only the two newest keys (3 and 4) remain resident; key 4 hits cache.
        let hit = cache
            .get_or_decode(key(4, 1024), 4, || panic!("key 4 must hit cache"))
            .unwrap();
        assert_eq!(hit[0], 4);
        assert_eq!(cache.stats().1, 1);
    }

    #[test]
    fn distinct_chunk_hashes_never_collide() {
        let cache = ResourceDecodeCache::default();
        let k1 = key_with_hash(1, 64, [1u8; 32]);
        let k2 = key_with_hash(1, 64, [2u8; 32]);
        let a = cache.get_or_decode(k1, 4, || Ok(vec![1u8; 64])).unwrap();
        let b = cache.get_or_decode(k2, 4, || Ok(vec![2u8; 64])).unwrap();
        assert_eq!(a[0], 1);
        assert_eq!(b[0], 2);
        assert_eq!(cache.stats().0, 2);
        assert_eq!(cache.stats().1, 0);
    }

    #[test]
    fn payload_reader_read_resource_shared_deduplicates_four_ranks_on_real_fixture() {
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let pub_raw = std::fs::read(fixtures.join("publisher-abi5-fixture.json")).unwrap();
        let pub_val: serde_json::Value = serde_json::from_slice(&pub_raw).unwrap();
        let entry = pub_val.as_array().map(|a| &a[0]).unwrap_or(&pub_val);
        let mut p2_key = [0u8; 32];
        for (i, b) in entry["public_key"].as_array().unwrap().iter().enumerate() {
            p2_key[i] = u8::try_from(b.as_u64().unwrap()).unwrap();
        }
        let mut pkg = crate::Package::open(fixtures.join("abi5-ple-spec.safetensors")).unwrap();
        pkg.verify_serving(&p2_key).unwrap();
        let p2 = pkg.payload2_shared().unwrap();
        let raw = pkg.manifest_raw.clone();
        let meta = pkg.metadata_of(&raw).unwrap();
        let dir = meta.directory().unwrap();
        let spans: Vec<(u64, u64)> = dir
            .graphs
            .iter()
            .filter_map(|g| dir.file(&g.file).map(|f| (f.offset, f.size)))
            .collect();
        assert!(!spans.is_empty());

        let mut seq_reader = p2.reader().unwrap();
        let expected: Vec<Vec<u8>> = spans
            .iter()
            .map(|&(off, sz)| seq_reader.read_resource(off, sz).unwrap())
            .collect();

        let barrier = Arc::new(Barrier::new(4));
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let p2 = Arc::clone(&p2);
                let spans = spans.clone();
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    let mut reader = p2.reader().unwrap();
                    barrier.wait();
                    spans
                        .iter()
                        .map(|&(off, sz)| reader.read_resource_shared(off, sz, 4).unwrap().to_vec())
                        .collect::<Vec<_>>()
                })
            })
            .collect();

        for h in handles {
            assert_eq!(h.join().unwrap(), expected);
        }
        let (decodes, hits, resident) = seq_reader.resource_cache_stats();
        assert_eq!(decodes, spans.len());
        assert_eq!(hits, spans.len() * 3);
        assert_eq!(resident, 0);
    }

    fn make_res(
        pid_byte: u8,
        offset: u64,
        stored_nbytes: u64,
        decoded_nbytes: u64,
        chunk_nbytes: u32,
        chunks: Vec<[u8; 32]>,
    ) -> Resource {
        Resource {
            resource_id: offset,
            kind: 1,
            stored: super::super::PayloadSlice {
                payload_id: vec![pid_byte; 32],
                offset,
                nbytes: stored_nbytes,
            },
            decoded_nbytes,
            chunk_nbytes,
            chunk_sha256: chunks,
        }
    }

    #[test]
    fn content_key_deduplicates_distinct_containers_and_separates_fields() {
        let r0 = make_res(0x11, 0, 512, 4096, 4096, vec![[0xAB; 32]]);
        let r1 = make_res(0x22, 98_304, 512, 4096, 4096, vec![[0xAB; 32]]);
        let k0 = SharedResourceKey::from_resource(&r0);
        let k1 = SharedResourceKey::from_resource(&r1);
        assert_eq!(
            k0, k1,
            "per-rank containers with identical content must share a key"
        );
        assert!(k0.is_cacheable());

        // Changing any content-defining field yields a distinct key.
        assert_ne!(
            k0,
            SharedResourceKey::from_resource(&make_res(0x11, 0, 513, 4096, 4096, vec![[0xAB; 32]]))
        );
        assert_ne!(
            k0,
            SharedResourceKey::from_resource(&make_res(0x11, 0, 512, 4097, 4096, vec![[0xAB; 32]]))
        );
        assert_ne!(
            k0,
            SharedResourceKey::from_resource(&make_res(0x11, 0, 512, 4096, 8192, vec![[0xAB; 32]]))
        );
        assert_ne!(
            k0,
            SharedResourceKey::from_resource(&make_res(0x11, 0, 512, 4096, 4096, vec![[0xAC; 32]]))
        );

        // Multi-chunk order sensitivity and isolation from single-chunk keys.
        let m_ab = SharedResourceKey::from_resource(&make_res(
            0x11,
            0,
            5000,
            16_384,
            4096,
            vec![[1; 32], [2; 32]],
        ));
        let m_ba = SharedResourceKey::from_resource(&make_res(
            0x22,
            12_288,
            5000,
            16_384,
            4096,
            vec![[2; 32], [1; 32]],
        ));
        assert!(m_ab.is_cacheable());
        assert_ne!(m_ab, m_ba, "chunk order must distinguish multi-chunk keys");

        // Malformed resources are not cacheable (bypass to resource_bounds).
        assert!(
            !SharedResourceKey::from_resource(&make_res(0x11, 0, 512, 4096, 4096, vec![]))
                .is_cacheable()
        );
        assert!(!SharedResourceKey::from_resource(&make_res(
            0x11,
            0,
            0,
            4096,
            4096,
            vec![[1; 32]]
        ))
        .is_cacheable());
        assert!(
            !SharedResourceKey::from_resource(&make_res(0x11, 0, 512, 0, 4096, vec![[1; 32]]))
                .is_cacheable()
        );
        assert!(!SharedResourceKey::from_resource(&make_res(
            0x11,
            0,
            5000,
            8192,
            4096,
            vec![[1; 32]]
        ))
        .is_cacheable());
    }

    #[test]
    fn multiplicity_counts_cross_rank_and_intra_rank_duplicates_without_degree_clamp() {
        let shared_once = [0x01; 32];
        let dup_many = [0x02; 32];
        let intra_only = [0x03; 32];
        let unique = [0x04; 32];

        let rank0 = vec![
            make_res(0, 0, 100, 512, 4096, vec![shared_once]),
            make_res(0, 100, 200, 1024, 4096, vec![dup_many]),
            make_res(0, 300, 200, 1024, 4096, vec![dup_many]),
            make_res(0, 500, 200, 1024, 4096, vec![dup_many]),
            make_res(0, 700, 150, 768, 4096, vec![intra_only]),
            make_res(0, 850, 150, 768, 4096, vec![intra_only]),
            make_res(0, 1000, 90, 256, 4096, vec![unique]),
            make_res(0, 1090, 90, 256, 4096, vec![]), // malformed
        ];
        let rank1 = vec![
            make_res(1, 0, 100, 512, 4096, vec![shared_once]),
            make_res(1, 100, 200, 1024, 4096, vec![dup_many]),
            make_res(1, 300, 200, 1024, 4096, vec![dup_many]),
            make_res(1, 500, 200, 1024, 4096, vec![dup_many]),
        ];
        let rank2 = vec![
            make_res(2, 0, 100, 512, 4096, vec![shared_once]),
            make_res(2, 100, 200, 1024, 4096, vec![dup_many]),
            make_res(2, 300, 200, 1024, 4096, vec![dup_many]),
            make_res(2, 500, 200, 1024, 4096, vec![dup_many]),
        ];
        let rank3 = vec![
            make_res(3, 0, 100, 512, 4096, vec![shared_once]),
            make_res(3, 100, 200, 1024, 4096, vec![dup_many]),
            make_res(3, 300, 200, 1024, 4096, vec![dup_many]),
        ];
        let counts = count_resource_multiplicities([
            rank0.as_slice(),
            rank1.as_slice(),
            rank2.as_slice(),
            rank3.as_slice(),
        ]);

        let k_shared = SharedResourceKey::from_resource(&rank0[0]);
        let k_dup = SharedResourceKey::from_resource(&rank0[1]);
        let k_intra = SharedResourceKey::from_resource(&rank0[4]);
        let k_unique = SharedResourceKey::from_resource(&rank0[6]);
        let k_bad = SharedResourceKey::from_resource(&rank0[7]);

        assert_eq!(resolve_expected_readers(&counts, 4, k_shared, 4), 4);
        assert_eq!(resolve_expected_readers(&counts, 4, k_shared, 2), 2);
        assert_eq!(resolve_expected_readers(&counts, 4, k_dup, 4), 11);
        assert_eq!(resolve_expected_readers(&counts, 4, k_dup, 2), 6);
        assert_eq!(resolve_expected_readers(&counts, 4, k_intra, 4), 2);
        assert_eq!(resolve_expected_readers(&counts, 4, k_unique, 4), 1);
        assert_eq!(resolve_expected_readers(&counts, 4, k_bad, 4), 1);
        assert_eq!(resolve_expected_readers(&counts, 4, k_dup, 1), 1);

        // Consuming all 11 occurrences decodes once, hits 10 times, and leaves 0 B + empty FIFO.
        let cache = ResourceDecodeCache::default();
        let mut decode_calls = 0usize;
        for _ in 0..11 {
            let out = cache
                .get_or_decode(k_dup, 11, || {
                    decode_calls += 1;
                    Ok(vec![0x5Eu8; 1024])
                })
                .unwrap();
            assert_eq!(out.len(), 1024);
            assert_eq!(out[0], 0x5E);
        }
        assert_eq!(decode_calls, 1);
        assert_eq!(cache.stats(), (1, 10, 0));
        assert!(cache.state.lock().unwrap().fifo.is_empty());
    }
}
