//! Budget sizing, versioned backing-store identity, delta-chain page
//! representation, and lineage/eligibility helpers for [`super::HostTier`].

use super::*;
use sha2::{Digest, Sha256};

/// Upper bound on the host tier across the whole world, before per-rank
/// division. Scales dynamically with usable memory above the OS safety floor
/// up to 256 GiB (4× the original 64 GiB cap) so 256–512 GiB returning-user
/// hosts (`c118601`) keep multi-hour sessions warm in host DRAM while never
/// promising a terabyte on a 1 TiB host or exceeding cgroup v2 headroom.
pub(super) const WORLD_HOST_TIER_CAP_BYTES: u64 = 256 << 30;

/// Host RAM safety floor preserved for OS, runtime, and sibling host tiers
/// (`32 GiB`, sharing the canonical constant with
/// [`crate::session::vmm_tier::AUTO_HOST_VMM_OS_HEADROOM_BYTES`]). On smaller
/// hosts (`< 128 GiB` total RAM / cgroup limit), [`host_tier_os_reserve_bytes`]
/// scales the floor to a quarter of the total limit so small dev/CI machines
/// keep 25% headroom without disabling the tier prematurely.
pub(super) const HOST_TIER_OS_RESERVE_BYTES: u64 =
    crate::session::vmm_tier::AUTO_HOST_VMM_OS_HEADROOM_BYTES;

/// Minimum wall-clock interval between live `/proc/meminfo` + cgroup v2
/// headroom probes on active park/pre-park/restore paths (`250 ms`), keeping
/// multi-victim eviction bursts to one OS read and preventing feedback
/// over-trimming within a single burst.
pub(super) const LIVE_HEADROOM_REFRESH_INTERVAL: Duration = Duration::from_millis(250);

/// Minimum wall-clock interval between background wave-boundary headroom
/// maintenance checks (`1 s`) when `HostTier` holds reclaimable bytes.
pub(super) const BACKGROUND_HEADROOM_REFRESH_INTERVAL: Duration = Duration::from_secs(1);

/// Retry cooldown (`5 s`) when initial host-tier activation finds readable OS
/// memory temporarily at or below the OS reserve floor (distinct from
/// unreadable cgroup v1 / missing `/proc/meminfo`, which still fails closed).
pub(super) const LOW_MEMORY_PROBE_RETRY_INTERVAL: Duration = Duration::from_secs(5);

/// Compute the OS safety reserve floor from the host's effective total memory
/// limit (`min(MemTotal, cgroup memory.max)`): `min(limit / 4, 32 GiB)` when
/// known (`32 GiB` on `>= 128 GiB` servers, `16 GiB` on `64 GiB`, `8 GiB` on
/// `32 GiB`), or conservatively [`HOST_TIER_OS_RESERVE_BYTES`] (`32 GiB`) when
/// unreadable.
pub(super) fn host_tier_os_reserve_bytes(host_total_limit: Option<u64>) -> u64 {
    match host_total_limit {
        Some(limit) => (limit / 4).min(HOST_TIER_OS_RESERVE_BYTES),
        None => HOST_TIER_OS_RESERVE_BYTES,
    }
}

/// One staging window a rank keeps for every park and return. It is never
/// larger than an eighth of the rank's budget.
pub(super) const STAGING_TARGET_BYTES: u64 = 64 << 20;
pub(super) const MIN_USEFUL_TIER_BYTES: u64 = 8 << 20;

/// Freed image payloads a rank keeps for later parks, so a park writes into
/// memory that is already faulted in and a commit or drop does not unmap a
/// whole image on the scheduler thread.
pub(super) const MAX_SPARE_BUFFERS: usize = 8;
/// 256 MiB holds two full ~96 MB long-context images per rank; spares are
/// charged to the tier's bound like records and freed first under pressure.
pub(super) const MAX_SPARE_BYTES: u64 = 256 << 20;

/// Maximum completed shadow-preparked images kept ready for O(1) promotion on
/// victim eviction. Also capped to a quarter of the rank's tier budget and
/// always freed before any real `records` entry under memory pressure.
pub(super) const MAX_PREPARKED_RECORDS: usize = 4;

/// Trigger shadow pre-parking once free KV pool pages drop to or below
/// `PREPARK_KV_FREE_NUM / PREPARK_KV_FREE_DEN` (20% free, i.e., >=80% full).
pub(super) const PREPARK_KV_FREE_NUM: usize = 1;
pub(super) const PREPARK_KV_FREE_DEN: usize = 5;

/// Distinct decode-round boundaries a candidate must stay unchanged and idle
/// before shadow D2H starts without serializing `read_stream` behind
/// `Serving::stream`. Two distinct round boundaries guarantee retirement of
/// every prior `snapshot1` and async `overflow_copy`, including under 1-deep
/// C=1 queued speculative pipelining (`queued.rs`).
pub(super) const PREPARK_QUIESCE_ROUNDS: u8 = 2;

/// Schema version for [`BackingStoreKey`] envelopes, allowing future NVMe L2
/// backing stores to reject incompatible on-disk metadata cleanly.
pub(super) const HOST_BACKING_STORE_FORMAT_VERSION: u16 = 1;

/// Compute the per-rank host-tier byte budget from a usable host-memory
/// reading, an explicit OS safety `reserve_bytes` floor, and world `degree`:
/// takes `min(usable / 2, usable.saturating_sub(reserve_bytes))`, clamps to
/// [`WORLD_HOST_TIER_CAP_BYTES`], divides evenly across ranks, and fails
/// closed (`None`) below [`MIN_USEFUL_TIER_BYTES`].
pub(super) fn resolve_per_rank_tier_bound_with_reserve(
    usable: Option<u64>,
    reserve_bytes: u64,
    degree: usize,
) -> Option<u64> {
    let available = usable?;
    let above_reserve = available.saturating_sub(reserve_bytes);
    let total = (available / 2)
        .min(above_reserve)
        .min(WORLD_HOST_TIER_CAP_BYTES);
    let per_rank = total / degree.max(1) as u64;
    (per_rank >= MIN_USEFUL_TIER_BYTES).then_some(per_rank)
}

/// Compute the per-rank host-tier byte budget using the default
/// [`HOST_TIER_OS_RESERVE_BYTES`] (`32 GiB`) safety floor.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn resolve_per_rank_tier_bound(usable: Option<u64>, degree: usize) -> Option<u64> {
    resolve_per_rank_tier_bound_with_reserve(usable, HOST_TIER_OS_RESERVE_BYTES, degree)
}

/// Compute the live per-rank effective host-tier byte ceiling from a fresh OS
/// `usable` reading, the rank's `current_charged` footprint, the OS safety
/// `reserve_bytes`, world `degree`, and the initial probed `static_bound`:
/// - When `usable >= reserve_bytes`, each rank may grow by at most
///   `(usable - reserve_bytes) / degree` above its current footprint (clamped
///   to `static_bound`). At `usable == reserve_bytes`, net growth stops and
///   new parks switch to steady-state LRU replacement.
/// - When `usable < reserve_bytes`, each rank shrinks its target by
///   `(reserve_bytes - usable).div_ceil(degree)` so the world collectively
///   returns the deficit to the OS without oscillating.
/// - When `usable` is `None` (unreadable / cgroup v1), fails closed to `0`.
pub(super) fn compute_live_per_rank_bound(
    static_bound: u64,
    current_charged: u64,
    usable: Option<u64>,
    reserve_bytes: u64,
    degree: usize,
) -> u64 {
    let Some(available) = usable else {
        return 0;
    };
    let ranks = degree.max(1) as u64;
    let live = if available >= reserve_bytes {
        let surplus_per_rank = (available - reserve_bytes) / ranks;
        current_charged.saturating_add(surplus_per_rank)
    } else {
        let deficit_per_rank = (reserve_bytes - available).div_ceil(ranks);
        current_charged.saturating_sub(deficit_per_rank)
    };
    live.min(static_bound)
}

/// Versioned `(world_domain, deployment_config, user_group)` identity stamped
/// onto every parked checkpoint record (`deepinfer` §KV cache storage).
///
/// `world_domain_digest` carries `PrefixBoot::world_domain_digest(render)` —
/// the rank-neutral signed package domain (package `content_id` covering weight
/// payload bytes, tokenizer, context, adapter, engram, and render identity)
/// shared across DP-EP ranks, while per-rank mapped weights plans are validated
/// separately against `PrefixBoot::key().same_domain()`. This prevents
/// cross-package, cross-config, or cross-tenant aliasing both in host DRAM and
/// in cross-rank / optional NVMe L2 returning-user backing stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BackingStoreKey {
    pub(super) format_version: u16,
    pub(super) world_domain_digest: [u8; 32],
    pub(super) deployment_config_digest: [u8; 32],
    pub(super) user_group_digest: [u8; 32],
}

impl BackingStoreKey {
    pub(super) fn for_checkpoint(
        world_domain_digest: [u8; 32],
        arm: StateArm,
        page_tokens: usize,
        plane_widths: impl ExactSizeIterator<Item = u64>,
        row_bytes: usize,
        user_group: Option<&str>,
    ) -> Self {
        let mut cfg_hasher = Sha256::new();
        cfg_hasher.update(b"ember-host-backing-deployment-v1");
        cfg_hasher.update([match arm {
            StateArm::Dense => 0,
            StateArm::Speculative => 1,
        }]);
        cfg_hasher.update((page_tokens as u64).to_le_bytes());
        cfg_hasher.update((plane_widths.len() as u64).to_le_bytes());
        for width in plane_widths {
            cfg_hasher.update(width.to_le_bytes());
        }
        cfg_hasher.update((row_bytes as u64).to_le_bytes());
        let mut deployment_config_digest = [0u8; 32];
        deployment_config_digest.copy_from_slice(&cfg_hasher.finalize());

        let mut grp_hasher = Sha256::new();
        grp_hasher.update(b"ember-host-backing-user-group-v1");
        match user_group {
            Some(ns) => {
                grp_hasher.update([1u8]);
                grp_hasher.update((ns.len() as u64).to_le_bytes());
                grp_hasher.update(ns.as_bytes());
            }
            None => {
                grp_hasher.update([0u8]);
            }
        }
        let mut user_group_digest = [0u8; 32];
        user_group_digest.copy_from_slice(&grp_hasher.finalize());

        Self {
            format_version: HOST_BACKING_STORE_FORMAT_VERSION,
            world_domain_digest,
            deployment_config_digest,
            user_group_digest,
        }
    }

    /// Canonical 98-byte binary representation `(format_version ||
    /// world_domain || deployment_config || user_group)` used for equality
    /// checks and ready as a cross-rank / NVMe L2 key prefix.
    pub(super) fn encoded_bytes(&self) -> [u8; 98] {
        let mut out = [0u8; 98];
        out[0..2].copy_from_slice(&self.format_version.to_le_bytes());
        out[2..34].copy_from_slice(&self.world_domain_digest);
        out[34..66].copy_from_slice(&self.deployment_config_digest);
        out[66..98].copy_from_slice(&self.user_group_digest);
        out
    }

    pub(super) fn matches(&self, expected: &Self) -> bool {
        self.format_version == HOST_BACKING_STORE_FORMAT_VERSION
            && self.encoded_bytes() == expected.encoded_bytes()
    }
}

/// Which logical KV pages a parked [`HostImage`] stores for its checkpoint.
///
/// Delta depth in host RAM is bounded to at most 1: any checkpoint whose own
/// `origin` is already referenced by a parked `Delta` record always parks as
/// [`Self::Full`], so restoring that single base immediately makes every
/// dependent delta restorable in one hop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RecordPages {
    /// Standalone image holding every whole page `0..total_pages` plus the
    /// checkpoint's continuation state row.
    Full,
    /// Delta-chain image holding only the tail KV pages `base_pages..total_pages`
    /// plus the endpoint's continuation state row. Requires a compatible
    /// resident ancestor covering exact prefix `0..base_span` (`base_pages`
    /// whole pages) on GPU before this record is offered or restored.
    Delta {
        base_origin: [u8; 32],
        base_span: usize,
        base_pages: usize,
    },
}

impl RecordPages {
    #[inline]
    pub(super) fn base_pages(self) -> usize {
        match self {
            Self::Full => 0,
            Self::Delta { base_pages, .. } => base_pages,
        }
    }

    #[inline]
    pub(super) fn base_origin(self) -> Option<[u8; 32]> {
        match self {
            Self::Full => None,
            Self::Delta { base_origin, .. } => Some(base_origin),
        }
    }

    #[inline]
    pub(super) fn expected_image_pages(self, total_pages: usize) -> Option<usize> {
        match self {
            Self::Full => Some(total_pages),
            Self::Delta { base_pages, .. } => {
                (base_pages > 0 && base_pages <= total_pages).then_some(total_pages - base_pages)
            }
        }
    }
}

/// Whether a spare of `capacity` bytes may carry a `need`-byte image: large
/// enough, and at most a quarter larger, so a small image never pins a much
/// larger allocation.
pub(super) fn spare_fits(capacity: usize, need: usize) -> bool {
    capacity >= need && capacity - need <= need / 4
}

/// Whether `desc` is a non-reply, strictly longer checkpoint on the exact same
/// domain, arm and token prefix as `anc` (so `desc` supersedes `anc` for any
/// linear continuation of this conversation).
pub(super) fn is_strict_lineage_descendant(desc: &CachedPrefix, anc: &CachedPrefix) -> bool {
    let anc_span = anc.key.span();
    let desc_span = desc.key.span();
    if anc_span == 0 || desc_span <= anc_span || desc.is_reply() || desc.arm != anc.arm {
        return false;
    }
    if let (Some(anc_chain), Some(desc_chain)) = (anc.chain.as_ref(), desc.chain.as_ref()) {
        let anc_blocks = anc_chain.hashes();
        if !anc_blocks.is_empty()
            && desc_chain.hashes().get(anc_blocks.len() - 1) != anc_blocks.last()
        {
            return false;
        }
    }
    desc.key.same_domain(&anc.key) && desc.key.prefix.tokens.starts_with(&anc.key.prefix.tokens)
}

/// Order indices `0..victims.len()` so strictly longer eligible non-reply
/// lineage descendants park before their non-forked linear ancestors in the
/// same eviction burst.
pub(super) fn plan_victim_park_order(
    victims: &[CachedPrefix],
    is_eligible: impl Fn(&CachedPrefix) -> bool,
) -> Vec<usize> {
    let n = victims.len();
    if n <= 1 {
        return (0..n).collect();
    }
    let eligible: Vec<bool> = victims.iter().map(is_eligible).collect();
    let mut primary = Vec::with_capacity(n);
    let mut deferred = Vec::new();
    for i in 0..n {
        let superseded_in_batch = eligible[i]
            && victims[i].in_chain()
            && !victims[i].is_shared_or_forked()
            && (0..n).any(|j| {
                j != i && eligible[j] && is_strict_lineage_descendant(&victims[j], &victims[i])
            });
        if superseded_in_batch {
            deferred.push(i);
        } else {
            primary.push(i);
        }
    }
    deferred.sort_by(|&a, &b| {
        victims[b]
            .key
            .span()
            .cmp(&victims[a].key.span())
            .then_with(|| b.cmp(&a))
    });
    primary.extend(deferred);
    primary
}

/// Host bytes one record's metadata occupies besides its image payload.
/// Counted in the budget so a long prompt's token list is not free.
pub(super) fn metadata_bytes(meta: &CachedPrefix) -> u64 {
    let tokens = meta.key.prefix.tokens.len() as u64 * 4;
    let images = meta.key.prefix.images.len() as u64
        * std::mem::size_of::<crate::prefix_cache::ImageSpan>() as u64;
    let chain = meta
        .chain
        .as_ref()
        .map_or(0, |chain| chain.metadata_bytes() as u64);
    let namespace = meta
        .key
        .namespace
        .as_ref()
        .map_or(0, |namespace| namespace.as_str().len() as u64);
    (std::mem::size_of::<CachedPrefix>() as u64)
        .saturating_add(tokens)
        .saturating_add(images)
        .saturating_add(chain)
        .saturating_add(namespace)
        .saturating_add(256)
}

/// Rank-neutral publication identity for one parked checkpoint (domain,
/// tokens, writer, arm, reply flag, plane widths, row stride, and optional
/// tenant `namespace` for strict multi-user isolation).
#[allow(clippy::too_many_arguments)]
pub(super) fn host_origin_with_widths_and_namespace(
    domain: [u8; 32],
    tokens: &[u32],
    writer: (i64, i64),
    arm: StateArm,
    reply: bool,
    page_tokens: usize,
    plane_widths: impl ExactSizeIterator<Item = u64>,
    row_bytes: usize,
    namespace: Option<&str>,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"ember-host-image-origin-v1");
    hasher.update(domain);
    hasher.update((tokens.len() as u64).to_le_bytes());
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `u32` has no padding bytes and on little-endian targets its
        // memory layout is identical to `token.to_le_bytes()`.
        let token_bytes = unsafe {
            std::slice::from_raw_parts(tokens.as_ptr().cast::<u8>(), std::mem::size_of_val(tokens))
        };
        hasher.update(token_bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut buf = [0u8; 4096];
        for chunk in tokens.chunks(buf.len() / 4) {
            let mut offset = 0;
            for token in chunk {
                buf[offset..offset + 4].copy_from_slice(&token.to_le_bytes());
                offset += 4;
            }
            hasher.update(&buf[..offset]);
        }
    }
    hasher.update(writer.0.to_le_bytes());
    hasher.update(writer.1.to_le_bytes());
    hasher.update([match arm {
        StateArm::Dense => 0,
        StateArm::Speculative => 1,
    }]);
    hasher.update([u8::from(reply)]);
    hasher.update((page_tokens as u64).to_le_bytes());
    hasher.update((plane_widths.len() as u64).to_le_bytes());
    for width in plane_widths {
        hasher.update(width.to_le_bytes());
    }
    hasher.update((row_bytes as u64).to_le_bytes());
    // Isolate named user-group namespaces while keeping un-namespaced origins
    // bit-identical to v1.
    if let Some(ns) = namespace {
        hasher.update([1u8]);
        hasher.update((ns.len() as u64).to_le_bytes());
        hasher.update(ns.as_bytes());
    }
    let mut origin = [0u8; 32];
    origin.copy_from_slice(&hasher.finalize());
    origin
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn host_origin(
    domain: [u8; 32],
    tokens: &[u32],
    writer: (i64, i64),
    arm: StateArm,
    reply: bool,
    page_tokens: usize,
    plane_widths: &[u64],
    row_bytes: usize,
) -> [u8; 32] {
    host_origin_with_widths_and_namespace(
        domain,
        tokens,
        writer,
        arm,
        reply,
        page_tokens,
        plane_widths.iter().copied(),
        row_bytes,
        None,
    )
}

pub(super) fn origin_hex(origin: [u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 64];
    for (idx, byte) in origin.iter().copied().enumerate() {
        out[idx * 2] = HEX[(byte >> 4) as usize];
        out[idx * 2 + 1] = HEX[(byte & 0x0f) as usize];
    }
    // SAFETY: every byte comes from the ASCII slice `HEX`.
    String::from(unsafe { std::str::from_utf8_unchecked(&out) })
}

/// A stripped copy of a resident entry for the host index. The device
/// ownership fields are cleared: they describe the *source* placement, which
/// is about to be returned to the pool.
pub(super) fn stripped_meta(entry: &CachedPrefix, origin: [u8; 32]) -> CachedPrefix {
    let stored_alloc = entry.link.map_or(0, |link| link.stored_alloc);
    let stored_turns = entry.link.map_or(0, |link| link.stored_turns);
    let shared_or_forked = entry.is_shared_or_forked();
    let reused = entry.is_reused();
    let reply = entry.is_reply();
    CachedPrefix {
        key: entry.key.clone(),
        // No device slot: a restore publishes its own fresh row.
        slot: 0,
        page_base: 0,
        pages: Vec::new(),
        lease: None,
        stored_pages: entry.stored_pages,
        page_count: entry.page_count,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some(origin),
        seq: entry.seq,
        last_used: entry.last_used,
        last_active_ms: entry.last_active_ms,
        arm: entry.arm,
        chain: entry.chain.clone(),
        // Device parent slots are boot-local; restore re-attaches onto any
        // compatible resident ancestor when publishing back to GPU.
        link: Some(ChainLink {
            parent: None,
            reply,
            stored_alloc,
            stored_turns,
            had_child: false,
            shared_or_forked,
            reused,
        }),
        writer: entry.writer,
    }
}

/// Whether a resident checkpoint may be copied out before its device bytes are
/// released. The row must be a real package or overflow row, and no reader may
/// still name the entry.
pub(super) fn park_eligible(
    entry: &CachedPrefix,
    _mtp: bool,
    ring: bool,
    overflow_virtual: bool,
) -> bool {
    if entry.in_use
        || entry.shared_readers > 0
        || entry.poisoned
        || entry.row_reuse_inflight
        || entry.writer.is_none()
        || entry.key.span() == 0
    {
        return false;
    }
    ring || overflow_virtual
}

/// The admission that requested a restore can be off the scheduler stack by
/// the time it finishes. Carry its journal attribution with the upload.
pub(super) struct RestoreJournal {
    pub(super) owner: Option<u64>,
    started: Instant,
    event: cache_events::ResidencyEvent,
}

impl RestoreJournal {
    pub(super) fn begin(record: &HostRecord, events: &cache_events::CacheEvents) -> Self {
        Self {
            owner: events.owner(),
            started: Instant::now(),
            event: cache_events::ResidencyEvent {
                op: "restore",
                at_us: cache_events::now_us(),
                cause: "host_tier",
                outcome: "failed",
                origin: Some(origin_hex(record.origin)),
                slot: record.meta.slot,
                span: record.meta.key.span(),
                pages: record.image.pages() as u64,
                bytes: Some(record.image_bytes()),
                duration_us: 0,
                age_ms: None,
                was_hit: None,
                reply: None,
                chained: None,
            },
        }
    }

    pub(super) fn finish(mut self, events: &mut cache_events::CacheEvents, outcome: &'static str) {
        self.event.outcome = outcome;
        self.event.duration_us = elapsed_us(self.started, Instant::now());
        events.push_for(self.owner, self.event);
    }
}

/// The device address of one state row, package pool or overflow virtual row.
/// This is the same translation the state-transfer rows use; the host tier
/// never replays a physical row id as a lease tag.
pub(super) fn state_row_va(
    plan: &ember_core::LoadPlan,
    overflow: Option<&SnapshotOverflow>,
    slot: i64,
    row_bytes: usize,
) -> Result<u64> {
    if let Some(tier) = overflow.filter(|tier| tier.is_virtual(slot)) {
        return tier
            .row_va(slot)
            .with_context(|| format!("virtual state row {slot} has no host-transfer address"));
    }
    let pool = crate::warm_restart::state_pool(plan)
        .context("the host tier needs the package's mapped state pool")?;
    let slot = u64::try_from(slot).map_err(|_| anyhow::anyhow!("negative state row {slot}"))?;
    let row_bytes = u64::try_from(row_bytes).context("the state row stride does not fit u64")?;
    let offset = slot
        .checked_mul(row_bytes)
        .context("the state row address overflows")?;
    let end = offset
        .checked_add(row_bytes)
        .context("the state row size overflows")?;
    if end > pool.bytes {
        anyhow::bail!(
            "state row {slot} ends at {end} B, past the state pool's {} B",
            pool.bytes
        );
    }
    pool.base
        .checked_add(offset)
        .context("the state row address overflows")
}
