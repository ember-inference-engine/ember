//! Rank safety: who may own a rank, a device and a VA range.
//!
//! This is the implementation slice behind and
//!   (B0/B1). It is **pure**: no CUDA,
//! no sockets, no threads, no package payload. It decides the questions that must
//! be answered before any device is touched:
//!
//! * how many ranks a package has (the directory-record count, never `plan.tp`);
//! * which directory record belongs to rank `r` (the rank **field**, with `None`
//!   meaning 0, not the record's position;
//! * which device ordinal each rank owns (exactly one per rank, all distinct);
//! * whether the requested topology is consistent with the package, and whether
//!   this build is allowed to execute it (it is not: a selected multi-rank rank
//!   is verified, then refused by name before a CUDA context exists);
//! * whether two ranks' graph/buffer layouts agree before the first launch;
//! * whether a rank has poisoned the world, and which rank owns a VA range.
//!
//! `crate::rank_transport` models the launch/transport protocol on top of these
//! types, and [`transport`] adds the boot-time loopback rendezvous (real sockets,
//! no tensor path). [`package`] adds the product seam: explicit local-rank
//! selection (`--rank`/`EMBER_RANK`), per-rank signed `StoredData` spans, a
//! per-rank `LoadPlan`/`LoadSchedule`, and the CPU two-rank probe over a real
//! rendezvous. `session::prepare_session_with_required` uses that seam, so a
//! multi-rank process never falls back to rank 0. [`graph`] adds the CPU half
//! of TP-5: rank-local graph loading plus typed address-space validation and
//! pointer lowering. Execution is still refused after selection/verification
//! until a device launcher consumes those lowered graphs.

pub mod boot;
pub mod executor;
pub mod graph;
pub mod launch;
pub mod tensor_transport;
pub mod transport;

pub mod package;
pub mod plan;
pub mod schedule;

pub use boot::{
    boot_rank, RankBootError, RankBootEvidence, RankBootOptions, BOOT_FRAME_BYTES, MAX_BOOT_DEGREE,
};
pub use package::{
    plan_rank, requested_rank, run_rank_probe, run_rank_probe_shared_va, select_local_rank,
    select_package_rank, stored_spans, RankExecutionError, RankPackageError, RankPlanView,
    RankProbe, RankProbeError, RankSelection, RankSelectionError, RankSpanError, RankStoredSpan,
};
pub use plan::RankPlan;

use crate::format6::Format6;
use crate::manifest::{Directory, Manifest, Reservation, SchedulerBuffer};
use crate::payload::Metadata;
use crate::{Error, LoadPlan, LoadSchedule, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub use graph::{
    lower_graph, validate_graph_set, validate_rank_tensors, LowerContext, LoweredGraph,
    OwnArgumentAudit, OwnUnmappedArgument, RankGraph, RankGraphError,
};
pub use launch::{
    validate_payload2_world, CapacityError, LockstepError, LockstepGraph, MappingError, PeerError,
    PeerLink, PeerTopology, PeerView, RankCapacity, RankMapping, RankPhase, ValidatedWorld,
    WorldCapacity, WorldError, WorldMapping,
};

pub mod collective;

/// A zero-based rank index inside one package.
pub type RankId = usize;

/// A host index inside a multi-rank launch. Same-process TP has one host (0).
pub type HostId = usize;

/// The host-scoped identity of a device.
///
/// A CUDA ordinal is only unique **on its host**: `cuda:0` on host 1 is a
/// different device from `cuda:0` on host 2. A global `DeviceSet` therefore
/// cannot describe a multi-host launch (it would refuse the normal case where
/// every host runs its single GPU at ordinal 0); [`RankPlacements`] is the
/// host-scoped ownership table for both rank shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DevicePlacement {
    pub host: HostId,
    pub ordinal: i32,
}

impl DevicePlacement {
    pub fn new(host: HostId, ordinal: i32) -> Self {
        Self { host, ordinal }
    }
}

// ---------------------------------------------------------------------------
// Rank records and the rank set

/// The bytes a rank record points at, in the shape the envelope carries them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankPayload<'a> {
    /// Format 4: a section-5 payload, `{ rank? = 1; bundle = 2 }`.
    Directory(&'a [u8]),
    /// Format 6: a `RankProtection.bundle` (a bare `BundleIndex`).
    Bundle(&'a [u8]),
}

/// One directory record and the rank it declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RankRecord<'a> {
    pub rank: RankId,
    pub payload: RankPayload<'a>,
}

impl RankRecord<'_> {
    /// Parse this record into ember's [`Directory`] view.
    pub fn directory(&self) -> Result<Directory> {
        match self.payload {
            RankPayload::Directory(payload) => Directory::parse(payload),
            RankPayload::Bundle(bundle) => Directory::parse_bundle(crate::pb::Msg::new(bundle)),
        }
    }
}

/// A package's directory records, indexed by the rank **field**.
///
/// The degree is the record count. Selection never uses the record's position:
/// `directories()` returns section order, and a rank-0 record omits the field, so
/// `directories()[r]` is not rank `r` in general.
#[derive(Debug, Clone)]
pub struct RankSet<'a> {
    records: Vec<RankRecord<'a>>,
}

impl<'a> RankSet<'a> {
    /// Select from a format-4 manifest's id-4 records.
    pub fn from_manifest(manifest: &'a Manifest<'a>) -> Result<Self> {
        let records = manifest
            .directories()
            .into_iter()
            .map(|(rank, payload)| RankRecord {
                rank: rank.unwrap_or(0) as usize,
                payload: RankPayload::Directory(payload),
            })
            .collect::<Vec<_>>();
        Self::from_records(records)
    }

    /// Select from a format-6 envelope's per-rank protection records.
    ///
    /// Format 6 already signs its rank groups in order and refuses a mismatch
    /// between `declared_ranks` and the group count; this repeats the same
    /// completeness rules so the two envelopes share one rank contract.
    pub fn from_format6(envelope: &'a Format6<'a>) -> Result<Self> {
        let records = envelope
            .ranks
            .iter()
            .map(|rank| RankRecord {
                rank: rank.rank as usize,
                payload: RankPayload::Bundle(rank.bundle),
            })
            .collect::<Vec<_>>();
        Self::from_records(records)
    }

    /// Select through the serving facade (`Metadata`), for either envelope.
    pub fn from_metadata(metadata: &'a Metadata<'a>) -> Result<Self> {
        match metadata {
            Metadata::V4(manifest) => Self::from_manifest(manifest),
            Metadata::V6(envelope) => Self::from_format6(envelope),
            // Payload format 2 materializes only the selected deployment; its
            // signed rank bodies are not retained as per-rank bundles, so the
            // generic rank set has nothing to select. `select_package_rank` and
            // `plan_rank` handle the single materialized deployment directly
            // and refuse a TP payload-2 package through `refuse_multi_rank`.
            Metadata::P2(p) => Err(Error::Unsupported {
                feature: "payload2-rank-set",
                detail: format!(
                    "payload-format-2 package declares {} rank(s); its signed rank bodies are \
                     not retained for per-rank directory selection",
                    p.ranks
                ),
            }),
        }
    }

    fn from_records(mut records: Vec<RankRecord<'a>>) -> Result<Self> {
        if records.is_empty() {
            return Err(Error::Manifest(
                "package has no directory/rank record".into(),
            ));
        }
        let degree = records.len();
        let ids: Vec<u64> = records.iter().map(|r| r.rank as u64).collect();

        let mut seen = BTreeSet::new();
        let mut duplicate = BTreeSet::new();
        for record in &records {
            if !seen.insert(record.rank) {
                duplicate.insert(record.rank);
            }
        }
        if !duplicate.is_empty() {
            return Err(Error::Manifest(format!(
                "rank records {ids:?} repeat rank(s) {duplicate:?}; each rank must appear exactly once"
            )));
        }

        let mut outside = BTreeSet::new();
        let mut missing = BTreeSet::new();
        for record in &records {
            if record.rank >= degree {
                outside.insert(record.rank);
            }
        }
        for expected in 0..degree {
            if !seen.contains(&expected) {
                missing.insert(expected);
            }
        }
        if !outside.is_empty() || !missing.is_empty() {
            return Err(Error::Manifest(format!(
                "rank records {ids:?} with {degree} record(s): out-of-range {outside:?}, missing {missing:?}"
            )));
        }

        records.sort_by_key(|record| record.rank);
        Ok(Self { records })
    }

    /// The package's tensor-parallel degree: the number of rank records.
    pub fn degree(&self) -> usize {
        self.records.len()
    }

    pub fn get(&self, rank: RankId) -> Result<&RankRecord<'a>> {
        self.records.get(rank).ok_or_else(|| {
            Error::Manifest(format!(
                "rank {rank} is outside 0..{} (the package has {} rank record(s))",
                self.degree(),
                self.degree()
            ))
        })
    }

    pub fn iter(&self) -> impl Iterator<Item = &RankRecord<'a>> {
        self.records.iter()
    }

    pub fn rank_ids(&self) -> impl Iterator<Item = RankId> + '_ {
        self.records.iter().map(|record| record.rank)
    }
}

// ---------------------------------------------------------------------------
// Device ownership

/// One device ordinal per rank, all distinct. This is the ownership table:
/// `owner(ordinal)` is the one rank allowed to create a context, map memory or
/// launch graphs on that GPU.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceSet {
    ordinals: Vec<i32>,
}

impl DeviceSet {
    fn new(ordinals: Vec<i32>) -> Result<Self> {
        if ordinals.is_empty() {
            return Err(Error::Execution(
                "a rank set needs at least one device".into(),
            ));
        }
        let mut seen = BTreeSet::new();
        for ordinal in &ordinals {
            if *ordinal < 0 {
                return Err(Error::Execution(format!(
                    "device ordinal {ordinal} is negative"
                )));
            }
            if !seen.insert(*ordinal) {
                return Err(Error::Execution(format!(
                    "device ordinal {ordinal} is assigned to more than one rank"
                )));
            }
        }
        Ok(Self { ordinals })
    }

    pub fn ordinals(&self) -> &[i32] {
        &self.ordinals
    }

    pub fn len(&self) -> usize {
        self.ordinals.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ordinals.is_empty()
    }

    /// The ordinal rank `rank` owns.
    pub fn ordinal(&self, rank: RankId) -> Result<i32> {
        self.ordinals.get(rank).copied().ok_or_else(|| {
            Error::Execution(format!(
                "rank {rank} has no device (the set has {} rank(s))",
                self.ordinals.len()
            ))
        })
    }

    /// The rank that owns `ordinal`, if any. Used by the one-writer-per-GPU
    /// checks; an ordinal outside the set is not owned by this world.
    pub fn owner(&self, ordinal: i32) -> Option<RankId> {
        self.ordinals.iter().position(|value| *value == ordinal)
    }
}

/// Validate a device list before CUDA is initialised.
///
/// * `requested == None`: the first `degree` visible ordinals, in visible order.
/// * `requested == Some(list)`: exactly `degree` distinct visible ordinals. Fewer
///   is under-provisioned; **more** is the replication case, not
///   TP, and is refused rather than silently selecting a prefix.
pub fn choose_devices(
    visible: &[i32],
    degree: usize,
    requested: Option<&[i32]>,
) -> Result<DeviceSet> {
    if degree == 0 {
        return Err(Error::Execution(
            "a package with no rank cannot select devices".into(),
        ));
    }
    if visible.is_empty() {
        return Err(Error::Execution(
            "no visible CUDA device; cannot select a rank's device".into(),
        ));
    }
    let mut seen_visible = BTreeSet::new();
    for ordinal in visible {
        if *ordinal < 0 {
            return Err(Error::Execution(format!(
                "visible device ordinal {ordinal} is negative"
            )));
        }
        if !seen_visible.insert(*ordinal) {
            return Err(Error::Execution(format!(
                "visible device list repeats ordinal {ordinal}"
            )));
        }
    }

    let picked = match requested {
        None => {
            if visible.len() < degree {
                return Err(Error::Execution(format!(
                    "package has {degree} rank(s) but only {} visible device(s); exactly {degree} distinct devices are required",
                    visible.len()
                )));
            }
            visible[..degree].to_vec()
        }
        Some(requested) => {
            if requested.len() != degree {
                return Err(Error::Execution(format!(
                    "device list names {} device(s) but the package has {degree} rank(s); exactly {degree} distinct visible devices are required (more than the rank count is replication, not TP)",
                    requested.len()
                )));
            }
            let mut seen = BTreeSet::new();
            for ordinal in requested {
                if *ordinal < 0 {
                    return Err(Error::Execution(format!(
                        "requested device ordinal {ordinal} is negative"
                    )));
                }
                if !seen_visible.contains(ordinal) {
                    return Err(Error::Execution(format!(
                        "requested device ordinal {ordinal} is not visible (visible: {visible:?})"
                    )));
                }
                if !seen.insert(*ordinal) {
                    return Err(Error::Execution(format!(
                        "requested device ordinal {ordinal} is named more than once"
                    )));
                }
            }
            requested.to_vec()
        }
    };
    DeviceSet::new(picked)
}

// ---------------------------------------------------------------------------
// Topologies

/// The launch shape a caller is declaring for a package.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Topology {
    /// One rank, one process, one device. Today's serving path.
    SingleRank,
    /// Several ranks as threads in one process, each owning its own context.
    /// Modelled by `rank_transport`; **not executable in this build**.
    SameProcessTp,
    /// Rank zero owns the HTTP front, every host runs one rank. Modelled by
    /// `rank_transport`; **not executable in this build**.
    MultiHost { hosts: usize },
}

impl Topology {
    /// Classify a package's degree against a requested topology.
    ///
    /// With no request, a multi-rank package is refused as unsupported: the
    /// degree is never inferred from a flag. The returned error is the product's
    /// fail-closed message, not a hint to try rank 0.
    pub fn classify(degree: usize, requested: Option<Topology>) -> Result<Self> {
        if degree == 0 {
            return Err(Error::Manifest("package has no rank record".into()));
        }
        match (degree, requested) {
            (1, None) | (1, Some(Topology::SingleRank)) => Ok(Topology::SingleRank),
            (1, Some(_)) => Err(Error::Manifest(
                "the requested multi-rank topology needs at least 2 ranks; this package has 1".into(),
            )),
            (_, Some(Topology::SingleRank)) => Err(Error::Manifest(format!(
                "the package has {degree} ranks but the single-rank topology was requested"
            ))),
            (_, Some(Topology::SameProcessTp)) => Ok(Topology::SameProcessTp),
            (_, Some(Topology::MultiHost { hosts })) => {
                if hosts != degree {
                    return Err(Error::Manifest(format!(
                        "multi-host topology declares {hosts} host(s) but the package has {degree} rank(s); each host runs exactly one rank"
                    )));
                }
                Ok(Topology::MultiHost { hosts })
            }
            (_, None) => Err(Error::Execution(format!(
                "tensor-parallel package ({degree} ranks); ember does not execute TP on this build — refusing rather than serving rank 0"
            ))),
        }
    }

    /// Rank zero owns the API in both multi-rank shapes.
    pub fn api_owner(self) -> RankId {
        0
    }

    /// The host count, when the topology fixes it. `SameProcessTp` takes its
    /// degree from the package, so it is `None` here.
    pub fn hosts(self) -> Option<usize> {
        match self {
            Topology::SingleRank => Some(1),
            Topology::SameProcessTp => None,
            Topology::MultiHost { hosts } => Some(hosts),
        }
    }

    /// Only the single-rank path is executable in this build.
    pub fn execution_supported(self) -> bool {
        matches!(self, Topology::SingleRank)
    }

    /// The product gate for callers that are about to execute.
    pub fn require_execution_supported(self) -> Result<()> {
        if self.execution_supported() {
            Ok(())
        } else {
            Err(Error::Execution(format!(
                "{self:?} is a modelled contract in this build; no multi-rank rank launch, collective or transport is implemented"
            )))
        }
    }
}

/// The legacy whole-package guard: refuse every package with more than one rank
/// before a caller can reach `Metadata::directory()`.
///
/// The product CLI has migrated to [`package::plan_rank`], which selects a rank
/// and refuses execution by name; this function remains for a library caller
/// that has not selected a rank and must not silently take rank 0. The rank
/// records are validated even for a single-rank package. A rank field that is
/// present but malformed (wrong wire type, repeated) is already refused at
/// `Manifest::parse`, before this guard can see it, so it cannot be served as
/// rank 0; a valid single-rank package is unchanged.
pub fn refuse_multi_rank(metadata: &Metadata<'_>) -> Result<()> {
    if let Some(p) = metadata.as_payload2() {
        // The payload-2 envelope's rank records are its signed rank bodies; the
        // reader keeps the count (and the selected deployment), which is all
        // this guard needs. Content-id consumers have their own, stricter
        // committed-set gate in `Payload2::refuse_multi_rank`; this guard
        // keeps the serving path's historical whole-envelope refusal.
        if p.ranks == 0 {
            return Err(Error::Manifest("package has no rank record".into()));
        }
        if p.ranks > 1 {
            return Err(Error::Execution(format!(
                "tensor-parallel package ({} ranks); ember does not execute TP on this build — refusing rather than serving rank 0",
                p.ranks
            )));
        }
        return Ok(());
    }
    let set = RankSet::from_metadata(metadata)?;
    if set.degree() > 1 {
        return Err(Error::Execution(format!(
            "tensor-parallel package ({} ranks); ember does not execute TP on this build — refusing rather than serving rank 0",
            set.degree()
        )));
    }
    Ok(())
}

/// B0.2: the serving path's fail-closed package check.
///
/// Verifies **every signed group** in the package against the publisher's
/// Ed25519 key and requires that the directory record for `rank` is one of the
/// groups that verified:
///
/// * format 4 — `crypto::verify_all` over all sections, then a signed id-4
///   record whose rank field is `rank` (an omitted field means 0);
/// * format 6 — `Format6::verify` (the signer fingerprint, every shared and
///   rank group, then the membership rules, then a rank group for `rank`.
///
/// This is what `serve`/`infer` run before any load plan, CUDA context,
/// mapping or session exists, matching what `ember load`/`ember verify` check
/// rather than trusting AEAD alone. There is no warn-only or on-request mode:
/// an unknown publisher key, a tampered group body, a missing signature or a
/// rank the package does not sign is an error. Format-6 stored data and
/// resource digests are verified alongside this by `Package::verify_payload`
///
/// .
pub fn verify_rank(
    metadata: &Metadata<'_>,
    publisher_public_key: &[u8; 32],
    rank: RankId,
) -> Result<()> {
    match metadata {
        Metadata::V4(manifest) => {
            if manifest.version != 4 {
                return Err(Error::Manifest(format!(
                    "unsupported section-manifest version {}; this reader supports 4",
                    manifest.version
                )));
            }
            let ids: Vec<u64> = manifest.sections.iter().map(|s| s.id).collect();
            // One section 1-3 each, then one directory record (id 4) per rank.
            // A tensor-parallel package legitimately repeats id 4.
            let valid =
                ids.len() >= 4 && ids[..3] == [1, 2, 3] && ids[3..].iter().all(|id| *id == 4);
            if !valid {
                return Err(Error::Manifest(format!(
                    "section ids are {ids:?}; a format-4 package must carry [1, 2, 3] and \
                     one or more directory records (id 4)"
                )));
            }
            let facts = manifest.facts()?;
            if let Some(base) = facts.info.base.as_ref() {
                if base.plan.tp != 1 {
                    return Err(Error::Manifest(format!(
                        "format-4 prepared plan declares version {}; expected 1",
                        base.plan.tp
                    )));
                }
            }
            let dir = manifest.directory()?;
            let scheduler = dir.scheduler.as_ref().ok_or_else(|| {
                Error::Manifest(
                    "format-4 bundle has no execution block; ABI 3 is required and the block \
                     also declares concurrency"
                        .into(),
                )
            })?;
            if scheduler.abi_version != 3 {
                return Err(Error::Manifest(format!(
                    "format-4 execution ABI is {}; expected 3",
                    scheduler.abi_version
                )));
            }
            crate::crypto::verify_all(manifest, publisher_public_key)?;
            let covered = manifest.sections.iter().any(|s| {
                s.id == 4 && s.signature.is_some() && s.rank.unwrap_or(0) as RankId == rank
            });
            if covered {
                Ok(())
            } else {
                Err(Error::Crypto(format!(
                    "no signed directory record covers rank {rank}; refusing to serve it"
                )))
            }
        }
        Metadata::V6(f6) => {
            f6.verify(publisher_public_key)?;
            if f6.ranks.iter().any(|r| r.rank as RankId == rank) {
                Ok(())
            } else {
                Err(Error::Crypto(format!(
                    "no signed rank group covers rank {rank}; refusing to serve it"
                )))
            }
        }
        // A payload-format-2 envelope signs the exact package, deployment and
        // rank bodies under `flare-package-signature-v5`. Verify all of them
        // under the trusted key, then require a signed body for the requested
        // rank. A wrong key, a tampered body, a missing body or an unsigned
        // rank is a refusal; there is no warn-only or accept-unsigned mode.
        Metadata::P2(p2) => {
            let rank = u32::try_from(rank).map_err(|_| {
                Error::Crypto(format!(
                    "rank {rank} is outside the payload-2 envelope's rank range"
                ))
            })?;
            p2.verify_rank(publisher_public_key, rank)
        }
    }
}

// ---------------------------------------------------------------------------
// Host-scoped rank/device ownership

/// Which host and device each rank owns.
///
/// This is the launch-side counterpart of [`DeviceSet`]. The two shapes differ
/// in the question that matters:
///
/// * **same-process TP** has one host and needs globally distinct ordinals
///   (two rank threads in one process must not create a context on the same
///   GPU);
/// * **multi-host** has one rank per host, so every rank may legitimately use
///   ordinal 0 on **its own** host. Comparing ordinals across hosts would
///   refuse the normal deployment, so ownership is keyed by `(host, ordinal)`.
///
/// Both constructors are fail-closed: a negative ordinal, an invisible ordinal,
/// two ranks on one host, a missing host, a topology/placement mismatch, or a
/// duplicate ordinal inside one host is refused before any device is opened.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankPlacements {
    topology: Topology,
    placements: Vec<DevicePlacement>,
}

impl RankPlacements {
    /// One host, one distinct ordinal per rank (the same-process TP shape).
    pub fn same_process(ordinals: &[i32]) -> Result<Self> {
        let placements = ordinals
            .iter()
            .map(|ordinal| DevicePlacement::new(0, *ordinal))
            .collect();
        Self::validate(Topology::SameProcessTp, placements)
    }

    /// One rank per host, rank `r` on host `r`. The ordinal may repeat across
    /// hosts because each host has its own device namespace.
    pub fn multi_host(ordinals: &[i32]) -> Result<Self> {
        let hosts = ordinals.len();
        let placements = ordinals
            .iter()
            .enumerate()
            .map(|(rank, ordinal)| DevicePlacement::new(rank, *ordinal))
            .collect();
        Self::validate(Topology::MultiHost { hosts }, placements)
    }

    /// Adapt the legacy global [`DeviceSet`]. A multi-host set built this way
    /// still needs globally distinct ordinals, so it is only a compatibility
    /// path; use [`Self::multi_host`] or [`Self::choose`] for the real shape.
    pub fn from_device_set(topology: Topology, devices: &DeviceSet) -> Result<Self> {
        let placements = match topology {
            Topology::SingleRank => {
                if devices.len() != 1 {
                    return Err(Error::Execution(format!(
                        "single-rank topology needs exactly 1 device, got {}",
                        devices.len()
                    )));
                }
                vec![DevicePlacement::new(0, devices.ordinal(0)?)]
            }
            Topology::SameProcessTp => devices
                .ordinals()
                .iter()
                .map(|ordinal| DevicePlacement::new(0, *ordinal))
                .collect(),
            Topology::MultiHost { hosts } => {
                if devices.len() != hosts {
                    return Err(Error::Execution(format!(
                        "multi-host topology declares {hosts} host(s) but {} device(s) were assigned",
                        devices.len()
                    )));
                }
                devices
                    .ordinals()
                    .iter()
                    .enumerate()
                    .map(|(rank, ordinal)| DevicePlacement::new(rank, *ordinal))
                    .collect()
            }
        };
        Self::validate(topology, placements)
    }

    /// Select placements for a package of `degree` ranks from the devices
    /// visible **on each host**.
    ///
    /// * same-process / single-rank: `visible_per_host` is the one host's list;
    ///   the default is its first `degree` ordinals and a request must name
    ///   exactly `degree` distinct visible ordinals on host 0;
    /// * multi-host: `visible_per_host[h]` is host `h`'s list; the default picks
    ///   the first visible ordinal on each rank's host, and a request must name
    ///   exactly one rank per host, with that ordinal visible on that host.
    ///
    /// More devices than ranks is the replication case and is refused, exactly
    /// as [`choose_devices`] refuses it.
    pub fn choose(
        topology: Topology,
        visible_per_host: &[Vec<i32>],
        degree: usize,
        requested: Option<&[DevicePlacement]>,
    ) -> Result<Self> {
        if degree == 0 {
            return Err(Error::Execution(
                "a package with no rank cannot select devices".into(),
            ));
        }
        match topology {
            Topology::SingleRank if degree != 1 => {
                return Err(Error::Execution(format!(
                    "single-rank topology needs 1 rank, got {degree}"
                )))
            }
            Topology::MultiHost { hosts } if hosts != degree => {
                return Err(Error::Execution(format!(
                    "multi-host topology declares {hosts} host(s) but the package has {degree} rank(s); each host runs exactly one rank"
                )))
            }
            _ => {}
        }
        let expected_hosts = match topology {
            Topology::SingleRank | Topology::SameProcessTp => 1,
            Topology::MultiHost { hosts } => hosts,
        };
        if visible_per_host.len() != expected_hosts {
            return Err(Error::Execution(format!(
                "{topology:?} needs {expected_hosts} host device list(s), got {}",
                visible_per_host.len()
            )));
        }
        for (host, visible) in visible_per_host.iter().enumerate() {
            if visible.is_empty() {
                return Err(Error::Execution(format!(
                    "host {host} has no visible CUDA device; cannot select a rank's device"
                )));
            }
            let mut seen = BTreeSet::new();
            for ordinal in visible {
                if *ordinal < 0 {
                    return Err(Error::Execution(format!(
                        "host {host} visible device ordinal {ordinal} is negative"
                    )));
                }
                if !seen.insert(*ordinal) {
                    return Err(Error::Execution(format!(
                        "host {host} visible device list repeats ordinal {ordinal}"
                    )));
                }
            }
        }

        let placements = match requested {
            None => match topology {
                Topology::MultiHost { hosts } => (0..hosts)
                    .map(|rank| DevicePlacement::new(rank, visible_per_host[rank][0]))
                    .collect::<Vec<_>>(),
                Topology::SingleRank | Topology::SameProcessTp => {
                    let visible = &visible_per_host[0];
                    if visible.len() < degree {
                        return Err(Error::Execution(format!(
                            "package has {degree} rank(s) but only {} visible device(s); exactly {degree} distinct devices are required",
                            visible.len()
                        )));
                    }
                    visible[..degree]
                        .iter()
                        .map(|ordinal| DevicePlacement::new(0, *ordinal))
                        .collect()
                }
            },
            Some(requested) => {
                if requested.len() != degree {
                    return Err(Error::Execution(format!(
                        "device placement names {} device(s) but the package has {degree} rank(s); exactly {degree} distinct placements are required (more than the rank count is replication, not TP)",
                        requested.len()
                    )));
                }
                for placement in requested {
                    let visible = visible_per_host.get(placement.host).ok_or_else(|| {
                        Error::Execution(format!(
                            "placement {placement:?} names host {} but only {} host(s) are available",
                            placement.host,
                            visible_per_host.len()
                        ))
                    })?;
                    if placement.ordinal < 0 {
                        return Err(Error::Execution(format!(
                            "requested device ordinal {} on host {} is negative",
                            placement.host, placement.ordinal
                        )));
                    }
                    if !visible.contains(&placement.ordinal) {
                        return Err(Error::Execution(format!(
                            "requested device ordinal {} is not visible on host {} (visible: {:?})",
                            placement.ordinal, placement.host, visible
                        )));
                    }
                }
                requested.to_vec()
            }
        };
        Self::validate(topology, placements)
    }

    fn validate(topology: Topology, placements: Vec<DevicePlacement>) -> Result<Self> {
        if placements.is_empty() {
            return Err(Error::Execution(
                "a rank set needs at least one device placement".into(),
            ));
        }
        for placement in &placements {
            if placement.ordinal < 0 {
                return Err(Error::Execution(format!(
                    "device ordinal {} is negative (host {})",
                    placement.ordinal, placement.host
                )));
            }
        }
        match topology {
            Topology::SingleRank => {
                if placements.len() != 1 {
                    return Err(Error::Execution(format!(
                        "single-rank topology needs 1 placement, got {}",
                        placements.len()
                    )));
                }
                if placements[0].host != 0 {
                    return Err(Error::Execution(format!(
                        "single-rank placement {} is not on host 0",
                        placements[0].host
                    )));
                }
            }
            Topology::SameProcessTp => {
                if placements.iter().any(|placement| placement.host != 0) {
                    return Err(Error::Execution(
                        "same-process TP runs every rank in one process on host 0; a placement names another host".into(),
                    ));
                }
                let mut seen = BTreeSet::new();
                for placement in &placements {
                    if !seen.insert(placement.ordinal) {
                        return Err(Error::Execution(format!(
                            "device ordinal {} is assigned to more than one rank in the same process",
                            placement.ordinal
                        )));
                    }
                }
            }
            Topology::MultiHost { hosts } => {
                if placements.len() != hosts {
                    return Err(Error::Execution(format!(
                        "multi-host topology declares {hosts} host(s) but {} placement(s) were supplied; each host runs exactly one rank",
                        placements.len()
                    )));
                }
                let mut per_host: BTreeMap<HostId, BTreeSet<i32>> = BTreeMap::new();
                for placement in &placements {
                    if placement.host >= hosts {
                        return Err(Error::Execution(format!(
                            "placement host {} is outside 0..{hosts}",
                            placement.host
                        )));
                    }
                    let seen = per_host.entry(placement.host).or_default();
                    if !seen.insert(placement.ordinal) {
                        return Err(Error::Execution(format!(
                            "device ordinal {} is assigned to more than one rank on host {}",
                            placement.ordinal, placement.host
                        )));
                    }
                }
                for (host, ordinals) in &per_host {
                    if ordinals.len() > 1 {
                        return Err(Error::Execution(format!(
                            "host {host} has {} ranks; each host runs exactly one rank",
                            ordinals.len()
                        )));
                    }
                }
                if per_host.len() != hosts {
                    let missing: Vec<HostId> = (0..hosts)
                        .filter(|host| !per_host.contains_key(host))
                        .collect();
                    return Err(Error::Execution(format!(
                        "multi-host placements leave host(s) {missing:?} without a rank; each host runs exactly one rank"
                    )));
                }
            }
        }
        Ok(Self {
            topology,
            placements,
        })
    }

    pub fn topology(&self) -> Topology {
        self.topology
    }

    pub fn degree(&self) -> usize {
        self.placements.len()
    }

    pub fn placements(&self) -> &[DevicePlacement] {
        &self.placements
    }

    /// Rank -> ordinal on that rank's own host.
    pub fn ordinals(&self) -> Vec<i32> {
        self.placements.iter().map(|p| p.ordinal).collect()
    }

    pub fn get(&self, rank: RankId) -> Result<DevicePlacement> {
        self.placements.get(rank).copied().ok_or_else(|| {
            Error::Execution(format!(
                "rank {rank} has no placement (the set has {} rank(s))",
                self.placements.len()
            ))
        })
    }

    /// The ordinal rank `rank` owns **on its host**.
    pub fn ordinal(&self, rank: RankId) -> Result<i32> {
        Ok(self.get(rank)?.ordinal)
    }

    pub fn host(&self, rank: RankId) -> Result<HostId> {
        Ok(self.get(rank)?.host)
    }

    /// The one rank that owns `(host, ordinal)`, if any. This is the one-writer
    /// rule; an ordinal is looked up **within** the host namespace.
    pub fn owner(&self, host: HostId, ordinal: i32) -> Option<RankId> {
        self.placements
            .iter()
            .position(|placement| placement.host == host && placement.ordinal == ordinal)
    }

    /// The rank placed on `host`. Both multi-rank shapes have at most one rank
    /// per host; the single-host shape returns rank 0.
    pub fn rank_on_host(&self, host: HostId) -> Option<RankId> {
        self.placements
            .iter()
            .position(|placement| placement.host == host)
    }

    /// The number of distinct hosts, not the number of ranks.
    pub fn hosts(&self) -> usize {
        self.placements
            .iter()
            .map(|placement| placement.host)
            .collect::<BTreeSet<_>>()
            .len()
    }

    /// The global [`DeviceSet`] view, available only when the ordinals are
    /// distinct across hosts. Multi-host deployments normally reuse ordinal 0
    /// on every host, which this legacy view deliberately cannot represent.
    pub fn as_device_set(&self) -> Result<DeviceSet> {
        let ordinals: Vec<i32> = self.placements.iter().map(|p| p.ordinal).collect();
        DeviceSet::new(ordinals).map_err(|error| {
            Error::Execution(format!(
                "placements are not representable as one global DeviceSet: {error}"
            ))
        })
    }
}

// ---------------------------------------------------------------------------
// Layout agreement

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphDecl {
    pub name: String,
    pub kind: u64,
    pub edge_records: u64,
    pub non_edge_records: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferDecl {
    pub name: String,
    pub capacity: u64,
    pub dtype: String,
    pub shape: Vec<u64>,
}

/// A rank-local layout summary that may cross ranks before the first step.
///
/// It deliberately excludes addresses, reservations and file offsets: those are
/// rank-local (or host-local) and must never be compared or sent. What must
/// agree is the thing the graphs and the staging code depend on: graph names,
/// kinds and node-record counts, scheduler geometry, and buffer names, capacities,
/// dtypes and shapes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayoutDigest {
    pub magic: Vec<u8>,
    pub scheduler_version: u64,
    pub concurrency: u64,
    pub state_pool_bytes: u64,
    pub graphs: Vec<GraphDecl>,
    pub buffers: Vec<BufferDecl>,
}

impl LayoutDigest {
    pub fn from_directory(directory: &Directory) -> Result<Self> {
        let mut graphs: Vec<GraphDecl> = directory
            .graphs
            .iter()
            .map(|graph| GraphDecl {
                name: graph.name.clone(),
                kind: graph.kind,
                edge_records: graph.edge_records,
                non_edge_records: graph.non_edge_records,
            })
            .collect();
        graphs.sort_by(|a, b| a.name.cmp(&b.name));
        for pair in graphs.windows(2) {
            if pair[0].name == pair[1].name {
                return Err(Error::Manifest(format!(
                    "directory declares duplicate graph name {:?}",
                    pair[0].name
                )));
            }
        }

        let (scheduler_version, concurrency, state_pool_bytes, mut buffers) =
            match &directory.scheduler {
                Some(scheduler) => (
                    scheduler.abi_version,
                    scheduler.concurrency,
                    scheduler.state_pool_bytes,
                    scheduler
                        .buffers
                        .iter()
                        .map(buffer_decl)
                        .collect::<Vec<_>>(),
                ),
                None => (0, 0, 0, Vec::new()),
            };
        buffers.sort_by(|a, b| a.name.cmp(&b.name));
        for pair in buffers.windows(2) {
            if pair[0].name == pair[1].name {
                return Err(Error::Manifest(format!(
                    "directory declares duplicate scheduler buffer {:?}",
                    pair[0].name
                )));
            }
        }

        Ok(Self {
            magic: directory.magic.clone(),
            scheduler_version,
            concurrency,
            state_pool_bytes,
            graphs,
            buffers,
        })
    }

    /// Compare against another rank's digest, naming the first difference and
    /// both ranks. The caller compares every rank against the rank-zero layout.
    pub fn agree(&self, other: &Self, rank_a: RankId, rank_b: RankId) -> Result<()> {
        if self.magic != other.magic {
            return Err(Error::Manifest(format!(
                "rank {rank_a} bundle magic {} differs from rank {rank_b} bundle magic {}",
                hex::encode(&self.magic),
                hex::encode(&other.magic)
            )));
        }
        for (label, a, b) in [
            (
                "scheduler version",
                self.scheduler_version,
                other.scheduler_version,
            ),
            ("scheduler concurrency", self.concurrency, other.concurrency),
            (
                "state pool bytes",
                self.state_pool_bytes,
                other.state_pool_bytes,
            ),
        ] {
            if a != b {
                return Err(Error::Manifest(format!(
                    "rank {rank_a} {label} {a} differs from rank {rank_b} {label} {b}"
                )));
            }
        }

        let graphs_a: BTreeMap<&str, &GraphDecl> =
            self.graphs.iter().map(|g| (g.name.as_str(), g)).collect();
        let graphs_b: BTreeMap<&str, &GraphDecl> =
            other.graphs.iter().map(|g| (g.name.as_str(), g)).collect();
        for (name, a) in &graphs_a {
            let Some(b) = graphs_b.get(name) else {
                return Err(Error::Manifest(format!(
                    "rank {rank_a} declares graph {name:?} but rank {rank_b} does not"
                )));
            };
            if a.kind != b.kind {
                return Err(Error::Manifest(format!(
                    "graph {name:?}: rank {rank_a} kind {} differs from rank {rank_b} kind {}",
                    a.kind, b.kind
                )));
            }
            if a.edge_records != b.edge_records {
                return Err(Error::Manifest(format!(
                    "graph {name:?}: rank {rank_a} edge_records {} differs from rank {rank_b} edge_records {}",
                    a.edge_records, b.edge_records
                )));
            }
            if a.non_edge_records != b.non_edge_records {
                return Err(Error::Manifest(format!(
                    "graph {name:?}: rank {rank_a} non_edge_records {} differs from rank {rank_b} non_edge_records {}",
                    a.non_edge_records, b.non_edge_records
                )));
            }
        }
        for name in graphs_b.keys() {
            if !graphs_a.contains_key(name) {
                return Err(Error::Manifest(format!(
                    "rank {rank_b} declares graph {name:?} but rank {rank_a} does not"
                )));
            }
        }

        let buffers_a: BTreeMap<&str, &BufferDecl> =
            self.buffers.iter().map(|b| (b.name.as_str(), b)).collect();
        let buffers_b: BTreeMap<&str, &BufferDecl> =
            other.buffers.iter().map(|b| (b.name.as_str(), b)).collect();
        for (name, a) in &buffers_a {
            let Some(b) = buffers_b.get(name) else {
                return Err(Error::Manifest(format!(
                    "rank {rank_a} declares scheduler buffer {name:?} but rank {rank_b} does not"
                )));
            };
            if a.capacity != b.capacity {
                return Err(Error::Manifest(format!(
                    "scheduler buffer {name:?}: rank {rank_a} capacity {} differs from rank {rank_b} capacity {}",
                    a.capacity, b.capacity
                )));
            }
            if a.dtype != b.dtype {
                return Err(Error::Manifest(format!(
                    "scheduler buffer {name:?}: rank {rank_a} dtype {:?} differs from rank {rank_b} dtype {:?}",
                    a.dtype, b.dtype
                )));
            }
            if a.shape != b.shape {
                return Err(Error::Manifest(format!(
                    "scheduler buffer {name:?}: rank {rank_a} shape {:?} differs from rank {rank_b} shape {:?}",
                    a.shape, b.shape
                )));
            }
        }
        for name in buffers_b.keys() {
            if !buffers_a.contains_key(name) {
                return Err(Error::Manifest(format!(
                    "rank {rank_b} declares scheduler buffer {name:?} but rank {rank_a} does not"
                )));
            }
        }
        Ok(())
    }
}

fn buffer_decl(buffer: &SchedulerBuffer) -> BufferDecl {
    BufferDecl {
        name: buffer.name.clone(),
        capacity: buffer.capacity,
        dtype: buffer.dtype.clone(),
        shape: buffer.shape.clone(),
    }
}

/// Compare two parsed directories' layouts. Addresses are intentionally excluded.
pub fn agree_layout(a: &Directory, b: &Directory, rank_a: RankId, rank_b: RankId) -> Result<()> {
    LayoutDigest::from_directory(a)?.agree(&LayoutDigest::from_directory(b)?, rank_a, rank_b)
}

// ---------------------------------------------------------------------------
// World poison

/// The world is either healthy or permanently poisoned by one rank. Once
/// poisoned, no new step is admitted and a drain is refused; the caller must
/// fail in-flight requests and let the process leak rather than free memory the
/// GPU may still reference.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum World {
    #[default]
    Healthy,
    Poisoned {
        rank: RankId,
        reason: String,
    },
}

impl World {
    pub fn new() -> Self {
        Self::Healthy
    }

    /// Record a rank failure. Returns `true` when this call poisoned the world;
    /// repeated failures are idempotent and keep the first poison, so later
    /// errors cannot rewrite the reported cause.
    pub fn on_rank_error(&mut self, rank: RankId, reason: impl Into<String>) -> bool {
        if self.admits() {
            *self = World::Poisoned {
                rank,
                reason: reason.into(),
            };
            true
        } else {
            false
        }
    }

    pub fn admits(&self) -> bool {
        matches!(self, World::Healthy)
    }

    pub fn poisoned_by(&self) -> Option<(RankId, &str)> {
        match self {
            World::Healthy => None,
            World::Poisoned { rank, reason } => Some((*rank, reason)),
        }
    }
}

// ---------------------------------------------------------------------------
// Per-rank plans and VA ownership

/// Everything one rank may touch. This is the ownership boundary: a rank may
/// create, map, write or free only ranges in its own plan. Cross-rank access is
/// a bug until B2 adds explicit peer descriptors.
#[derive(Debug, Clone)]
pub struct LoadRankPlan {
    pub rank: RankId,
    pub directory: Directory,
    pub plan: LoadPlan,
    pub schedule: LoadSchedule,
}

impl LoadRankPlan {
    pub fn build(set: &RankSet<'_>, rank: RankId) -> Result<Self> {
        let directory = set.get(rank)?.directory()?;
        let plan = LoadPlan::build(&directory)?;
        let schedule = LoadSchedule::build(&directory, &plan)?;
        Ok(Self {
            rank,
            directory,
            plan,
            schedule,
        })
    }

    /// The one rule that makes per-rank loading safe: only the owner may touch
    /// the rank's ranges.
    pub fn may_touch(&self, other_rank: RankId) -> bool {
        other_rank == self.rank
    }

    pub fn reservations(&self) -> &[Reservation] {
        &self.directory.reservations
    }
}

/// Reject two ranks claiming the same VA range.
///
/// Same-process TP merges every rank's reservations into one process VA plan, so
/// a range may be mapped by exactly one rank. Multi-host plans are separate
/// address spaces, but this predicate is still the loader's safety check: it is
/// called only for ranks that share a process.
pub fn va_sets_are_disjoint(plans: &[LoadRankPlan]) -> Result<()> {
    let mut seen_ranks = BTreeSet::new();
    for plan in plans {
        if !seen_ranks.insert(plan.rank) {
            return Err(Error::Manifest(format!(
                "rank {} appears in more than one per-rank plan",
                plan.rank
            )));
        }
    }
    for (i, a) in plans.iter().enumerate() {
        for b in &plans[i + 1..] {
            for ra in a.reservations() {
                if ra.size == 0 {
                    continue;
                }
                for rb in b.reservations() {
                    if rb.size == 0 {
                        continue;
                    }
                    if ra.base < rb.base.saturating_add(rb.size)
                        && rb.base < ra.base.saturating_add(ra.size)
                    {
                        return Err(Error::Manifest(format!(
                            "rank {} reservation {:#x}+{} overlaps rank {} reservation {:#x}+{}; per-rank VA sets must be disjoint",
                            a.rank, ra.base, ra.size, b.rank, rb.base, rb.size
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::{
        Backing, Footer, GraphRow, Reservation, SchedulerBuffer, SchedulerLayout,
    };
    use crate::pb::{put_bytes, put_msg, put_str, put_u64};

    // ---------------------------------------------------------- fixtures

    fn manifest_bytes(records: &[Option<u64>], tp: Option<u64>) -> Vec<u8> {
        let mut man = Vec::new();
        put_u64(&mut man, 1, 4);
        put_bytes(&mut man, 2, &[0x11; 32]);
        put_bytes(&mut man, 3, &[0x22; 32]);

        let mut sec1 = Vec::new();
        if let Some(tp) = tp {
            let mut plan = Vec::new();
            put_u64(&mut plan, 1, tp);
            let mut base = Vec::new();
            put_str(&mut base, 1, "synthetic");
            put_msg(&mut base, 3, &plan);
            let mut info = Vec::new();
            put_u64(&mut info, 1, 1);
            put_msg(&mut info, 10, &base);
            put_msg(&mut sec1, 1, &info);
        }
        for (id, payload) in [(1u64, sec1.as_slice()), (2, &[][..]), (3, &[][..])] {
            let mut body = Vec::new();
            put_u64(&mut body, 1, id);
            put_bytes(&mut body, 2, payload);
            put_msg(&mut man, 4, &body);
        }

        for rank in records {
            let mut bundle = Vec::new();
            put_bytes(&mut bundle, 1, b"\x0c\x00");
            let mut execution = Vec::new();
            put_u64(&mut execution, 1, 3);
            put_msg(&mut bundle, 7, &execution);
            put_msg(&mut bundle, 8, &[]);
            let mut payload = Vec::new();
            if let Some(rank) = rank {
                put_u64(&mut payload, 1, *rank);
            }
            put_msg(&mut payload, 2, &bundle);
            let mut record = Vec::new();
            put_u64(&mut record, 1, 4);
            put_bytes(&mut record, 2, &payload);
            put_bytes(&mut record, 3, &[0u8; 64]);
            put_msg(&mut man, 5, &record);
        }
        man
    }

    fn directory(
        graphs: Vec<GraphRow>,
        buffers: Vec<SchedulerBuffer>,
        reservations: Vec<Reservation>,
    ) -> Directory {
        Directory {
            magic: vec![0x0c, 0],
            reservations,
            context: Default::default(),
            scheduler: Some(SchedulerLayout {
                abi_version: 1,
                concurrency: 4,
                state_pool_bytes: 1024,
                buffers,
                graphs: Vec::new(),
                tuning_graphs: Vec::new(),
            }),
            devices: Vec::new(),
            modules: Vec::new(),
            catalog: Vec::new(),
            graphs,
            files: Vec::new(),
            table3: Vec::new(),
            table4: Vec::new(),
            footer: Footer {
                total: 0,
                hash: [0u8; 32],
                external: 0,
            },
            reservations_sha: String::new(),
        }
    }

    fn graph(name: &str, kind: u64) -> GraphRow {
        GraphRow {
            name: name.into(),
            kind,
            flags: None,
            file: String::new(),
            non_edge_records: 11,
            edge_records: 22,
            kernel_ids: Vec::new(),
        }
    }

    fn buffer(name: &str, capacity: u64) -> SchedulerBuffer {
        SchedulerBuffer {
            name: name.into(),
            capacity,
            dtype: "u32".into(),
            shape: vec![capacity / 4],
            layout: Vec::new(),
            backing: Backing::Other {
                name: String::new(),
                extra: Vec::new(),
            },
        }
    }

    fn rank_plan(rank: RankId, reservations: Vec<Reservation>) -> LoadRankPlan {
        let directory = directory(Vec::new(), Vec::new(), reservations);
        let plan = LoadPlan::build(&directory).unwrap();
        let schedule = LoadSchedule::build(&directory, &plan).unwrap();
        LoadRankPlan {
            rank,
            directory,
            plan,
            schedule,
        }
    }

    // ---------------------------------------------------------- rank set

    #[test]
    fn rank_zero_omits_the_field_and_is_selected_by_field_not_position() {
        // Section order deliberately differs from rank order.
        let raw = manifest_bytes(&[Some(1), None, Some(3), Some(2)], None);
        let manifest = Manifest::parse(&raw).unwrap();
        let set = RankSet::from_manifest(&manifest).unwrap();
        assert_eq!(set.degree(), 4);
        assert_eq!(set.rank_ids().collect::<Vec<_>>(), vec![0, 1, 2, 3]);
        for rank in 0..4 {
            assert_eq!(set.get(rank).unwrap().rank, rank);
        }
        // Rank 0 is the record whose field was omitted, not the first record.
        assert_eq!(
            set.get(0).unwrap().payload,
            RankPayload::Directory(manifest.directories()[1].1)
        );
    }

    #[test]
    fn duplicate_rank_is_refused_including_none_plus_some_zero() {
        let raw = manifest_bytes(&[None, Some(0)], None);
        let manifest = Manifest::parse(&raw).unwrap();
        let error = RankSet::from_manifest(&manifest).unwrap_err().to_string();
        assert!(error.contains("repeat rank"), "{error}");
        assert!(error.contains('0'), "{error}");

        let raw = manifest_bytes(&[Some(1), Some(1), Some(0), Some(2)], None);
        let manifest = Manifest::parse(&raw).unwrap();
        let error = RankSet::from_manifest(&manifest).unwrap_err().to_string();
        assert!(error.contains("repeat rank"), "{error}");
        assert!(error.contains('1'), "{error}");
    }

    #[test]
    fn missing_and_out_of_range_ranks_are_refused() {
        let raw = manifest_bytes(&[Some(0), Some(2)], None);
        let manifest = Manifest::parse(&raw).unwrap();
        let error = RankSet::from_manifest(&manifest).unwrap_err().to_string();
        assert!(error.contains("out-of-range"), "{error}");
        assert!(error.contains('2'), "{error}");
        assert!(error.contains("missing"), "{error}");
        assert!(error.contains('1'), "{error}");

        let raw = manifest_bytes(&[Some(0), Some(1), Some(2), Some(3), Some(5)], None);
        let manifest = Manifest::parse(&raw).unwrap();
        let error = RankSet::from_manifest(&manifest).unwrap_err().to_string();
        assert!(error.contains('5'), "{error}");
        assert!(error.contains('4'), "{error}");
    }

    #[test]
    fn degree_is_the_directory_count_not_plan_tp() {
        // A tp4 package declares plan.tp = 1 in the official packages; here the
        // contrast is explicit in both directions.
        let raw = manifest_bytes(&[None, Some(1), Some(2), Some(3)], Some(1));
        let manifest = Manifest::parse(&raw).unwrap();
        let set = RankSet::from_manifest(&manifest).unwrap();
        assert_eq!(set.degree(), 4);
        assert_eq!(
            manifest.facts().unwrap().info.base.unwrap().plan.tp,
            1,
            "the package really declares tp = 1"
        );

        let raw = manifest_bytes(&[None], Some(4));
        let manifest = Manifest::parse(&raw).unwrap();
        let set = RankSet::from_manifest(&manifest).unwrap();
        assert_eq!(set.degree(), 1);
        assert_eq!(
            manifest.facts().unwrap().info.base.unwrap().plan.tp,
            4,
            "plan.tp is a mismatch to report, never a rank count"
        );
        assert_eq!(
            Topology::classify(set.degree(), None).unwrap(),
            Topology::SingleRank
        );
    }

    #[test]
    fn single_rank_package_selects_the_same_parsed_directory_as_today() {
        let raw = manifest_bytes(&[None], None);
        let manifest = Manifest::parse(&raw).unwrap();
        let set = RankSet::from_manifest(&manifest).unwrap();
        assert_eq!(set.degree(), 1);
        let selected = set.get(0).unwrap().directory().unwrap();
        let today = manifest.directory().unwrap();
        assert_eq!(
            serde_json::to_string(&selected).unwrap(),
            serde_json::to_string(&today).unwrap(),
            "single-rank selection must be byte-identical to Metadata::directory()"
        );

        let metadata = Metadata::parse(&raw, u64::MAX).unwrap();
        assert!(refuse_multi_rank(&metadata).is_ok());
    }

    #[test]
    fn format6_single_rank_selects_the_same_parsed_directory_as_today() {
        let fixture = crate::format6::tests::build(crate::format6::tests::Opts::default());
        let envelope =
            crate::format6::Format6::parse(&fixture.envelope, fixture.payload.len() as u64)
                .unwrap();
        let set = RankSet::from_format6(&envelope).unwrap();
        assert_eq!(set.degree(), 1);
        let selected = set.get(0).unwrap().directory().unwrap();
        let today = envelope.directory().unwrap();
        assert_eq!(
            serde_json::to_string(&selected).unwrap(),
            serde_json::to_string(&today).unwrap(),
            "format-6 single-rank selection must match Format6::directory()"
        );
    }

    #[test]
    fn serve_refuses_a_multi_rank_package_with_the_count() {
        let raw = manifest_bytes(&[None, Some(1), Some(2), Some(3)], Some(1));
        let metadata = Metadata::parse(&raw, u64::MAX).unwrap();
        let error = refuse_multi_rank(&metadata).unwrap_err().to_string();
        assert!(error.contains("4 ranks"), "{error}");
        assert!(error.contains("refusing"), "{error}");
        assert!(error.contains("rank 0"), "{error}");
    }

    /// Like [`manifest_bytes`] for a single directory record, but the payload's
    /// field-1 bytes are written by `rank_fields`, so tests can emit malformed
    /// rank fields the valid-only fixture cannot express.
    fn manifest_bytes_raw(rank_fields: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
        let mut man = manifest_bytes(&[], None);
        let mut bundle = Vec::new();
        put_bytes(&mut bundle, 1, b"\x0c\x00");
        put_msg(&mut bundle, 8, &[]);
        let mut payload = Vec::new();
        rank_fields(&mut payload);
        put_msg(&mut payload, 2, &bundle);
        let mut record = Vec::new();
        put_u64(&mut record, 1, 4);
        put_bytes(&mut record, 2, &payload);
        put_bytes(&mut record, 3, &[0u8; 64]);
        put_msg(&mut man, 5, &record);
        man
    }

    #[test]
    fn malformed_rank_field_of_wrong_wire_type_fails_closed_at_parse() {
        let raw = manifest_bytes_raw(|payload| {
            put_bytes(payload, 1, b"x");
        });
        let error = Manifest::parse(&raw).unwrap_err().to_string();
        assert!(
            error.contains("directory record 1 carries rank field 1 as wire type 2, not a varint"),
            "{error}"
        );

        let error = crate::Metadata::parse(&raw, u64::MAX)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("directory record 1 carries rank field 1 as wire type 2, not a varint"),
            "{error}"
        );
    }

    #[test]
    fn repeated_rank_field_fails_closed_at_parse() {
        let raw = manifest_bytes_raw(|payload| {
            put_u64(payload, 1, 0);
            put_u64(payload, 1, 3);
        });
        let error = Manifest::parse(&raw).unwrap_err().to_string();
        assert!(
            error.contains(
                "directory record 1 repeats rank field 1 (varint then varint); the rank field may appear at most once"
            ),
            "{error}"
        );

        let error = crate::Metadata::parse(&raw, u64::MAX)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(
                "directory record 1 repeats rank field 1 (varint then varint); the rank field may appear at most once"
            ),
            "{error}"
        );
    }

    #[test]
    fn present_varint_rank_field_is_honored_and_omission_still_means_rank_0() {
        let raw = manifest_bytes(&[Some(3)], None);
        let manifest = Manifest::parse(&raw).unwrap();
        let directories = manifest.directories();
        assert_eq!(directories.len(), 1);
        assert_eq!(directories[0].0, Some(3));
        let directory = RankRecord {
            rank: 3,
            payload: RankPayload::Directory(directories[0].1),
        }
        .directory()
        .unwrap();
        assert_eq!(directory.magic, vec![0x0c, 0]);

        let raw = manifest_bytes(&[None], None);
        let manifest = Manifest::parse(&raw).unwrap();
        assert_eq!(manifest.directories()[0].0, None);
    }

    // ---------------------------------------------------------- devices

    #[test]
    fn devices_must_match_the_degree() {
        assert!(choose_devices(&[0, 1], 2, None).is_ok());
        assert!(choose_devices(&[0], 2, None).is_err(), "fewer than degree");
        assert!(
            choose_devices(&[0, 1, 2], 2, Some(&[0])).is_err(),
            "fewer requested"
        );
        assert!(
            choose_devices(&[0, 1, 2], 2, Some(&[0, 1, 2])).is_err(),
            "more than degree is replication"
        );
        assert!(
            choose_devices(&[0, 1], 2, Some(&[1, 1])).is_err(),
            "duplicate"
        );
        assert!(
            choose_devices(&[0, 1], 2, Some(&[0, 9])).is_err(),
            "not visible"
        );
        assert!(
            choose_devices(&[0, 1], 2, Some(&[0, -1])).is_err(),
            "negative"
        );
        assert!(
            choose_devices(&[0, 0], 2, None).is_err(),
            "duplicate visible"
        );
        assert!(choose_devices(&[], 1, None).is_err(), "no visible device");
        assert!(choose_devices(&[0], 0, None).is_err(), "degree 0");
        assert!(
            choose_devices(&[-1, 0], 1, None).is_err(),
            "negative visible"
        );
    }

    #[test]
    fn default_devices_are_the_first_visible_ordinals() {
        let set = choose_devices(&[7, 8, 9], 2, None).unwrap();
        assert_eq!(set.ordinals(), &[7, 8]);
        assert_eq!(set.ordinal(0).unwrap(), 7);
        assert_eq!(set.ordinal(1).unwrap(), 8);
        assert_eq!(set.owner(8), Some(1));
        assert_eq!(set.owner(9), None);
        assert!(set.ordinal(2).is_err());
    }

    #[test]
    fn topology_classification_is_fail_closed() {
        assert_eq!(Topology::classify(1, None).unwrap(), Topology::SingleRank);
        assert!(Topology::classify(1, Some(Topology::SameProcessTp)).is_err());
        assert!(
            Topology::classify(2, None).is_err(),
            "no topology is not TP"
        );
        assert_eq!(
            Topology::classify(2, Some(Topology::SameProcessTp)).unwrap(),
            Topology::SameProcessTp
        );
        assert_eq!(
            Topology::classify(2, Some(Topology::MultiHost { hosts: 2 })).unwrap(),
            Topology::MultiHost { hosts: 2 }
        );
        assert!(Topology::classify(2, Some(Topology::MultiHost { hosts: 3 })).is_err());
        assert!(Topology::classify(2, Some(Topology::SingleRank)).is_err());
        assert!(Topology::classify(0, None).is_err());
        assert!(Topology::SingleRank.execution_supported());
        assert!(!Topology::SameProcessTp.execution_supported());
        assert!(!Topology::MultiHost { hosts: 2 }.execution_supported());
        assert!(Topology::SameProcessTp
            .require_execution_supported()
            .is_err());
        assert_eq!(Topology::MultiHost { hosts: 2 }.api_owner(), 0);
    }

    // ---------------------------------------------------------- layout

    #[test]
    fn layout_agreement_names_the_first_difference_and_both_ranks() {
        let base = directory(
            vec![graph("decode1", 1)],
            vec![buffer("page_tables", 64)],
            Vec::new(),
        );

        let mut other = base.clone();
        other.graphs[0].kind = 2;
        let error = agree_layout(&base, &other, 0, 1).unwrap_err().to_string();
        assert!(error.contains("decode1"), "{error}");
        assert!(error.contains("rank 0"), "{error}");
        assert!(error.contains("rank 1"), "{error}");
        assert!(error.contains("kind 1"), "{error}");

        let mut other = base.clone();
        other.scheduler.as_mut().unwrap().buffers[0].capacity = 128;
        let error = agree_layout(&base, &other, 0, 1).unwrap_err().to_string();
        assert!(error.contains("page_tables"), "{error}");
        assert!(error.contains("capacity 64"), "{error}");
        assert!(error.contains("capacity 128"), "{error}");

        let mut other = base.clone();
        other.scheduler.as_mut().unwrap().concurrency = 8;
        let error = agree_layout(&base, &other, 0, 1).unwrap_err().to_string();
        assert!(error.contains("concurrency 4"), "{error}");
        assert!(error.contains("concurrency 8"), "{error}");

        let mut other = base.clone();
        other.graphs.push(graph("decode2", 1));
        let error = agree_layout(&base, &other, 0, 1).unwrap_err().to_string();
        assert!(error.contains("decode2"), "{error}");
    }

    #[test]
    fn layout_duplicate_names_are_refused() {
        let base = directory(
            vec![graph("decode1", 1)],
            vec![buffer("page_tables", 64)],
            Vec::new(),
        );
        let mut dup_graph = base.clone();
        dup_graph.graphs.push(dup_graph.graphs[0].clone());
        assert!(LayoutDigest::from_directory(&dup_graph).is_err());

        let mut dup_buffer = base;
        let duplicate = dup_buffer.scheduler.as_ref().unwrap().buffers[0].clone();
        dup_buffer
            .scheduler
            .as_mut()
            .unwrap()
            .buffers
            .push(duplicate);
        assert!(LayoutDigest::from_directory(&dup_buffer).is_err());
    }

    // ---------------------------------------------------------- poison / plans

    #[test]
    fn poison_is_permanent_and_idempotent() {
        let mut world = World::new();
        assert!(world.admits());
        assert!(world.on_rank_error(1, "refused state command"));
        assert!(!world.admits());
        assert_eq!(world.poisoned_by(), Some((1, "refused state command")));
        assert!(!world.on_rank_error(2, "later error"));
        assert_eq!(world.poisoned_by(), Some((1, "refused state command")));
    }

    #[test]
    fn per_rank_va_sets_are_disjoint_and_only_the_owner_may_touch() {
        let a = rank_plan(
            0,
            vec![Reservation {
                base: 0x1000,
                size: 0x1000,
            }],
        );
        let b = rank_plan(
            1,
            vec![Reservation {
                base: 0x2000,
                size: 0x1000,
            }],
        );
        assert!(va_sets_are_disjoint(&[a.clone(), b.clone()]).is_ok());
        assert!(a.may_touch(0));
        assert!(!a.may_touch(1));

        let overlap = rank_plan(
            1,
            vec![Reservation {
                base: 0x1800,
                size: 0x1000,
            }],
        );
        let error = va_sets_are_disjoint(&[a, overlap]).unwrap_err().to_string();
        assert!(error.contains("overlaps"), "{error}");
        assert!(error.contains("disjoint"), "{error}");

        let duplicate = rank_plan(0, Vec::new());
        assert!(va_sets_are_disjoint(&[rank_plan(0, Vec::new()), duplicate]).is_err());
    }

    // ---------------------------------------------------------- host-scoped placements

    #[test]
    fn host_scoped_placements_allow_the_same_ordinal_on_different_hosts() {
        let placements = RankPlacements::multi_host(&[0, 0, 0]).expect("one GPU per host");
        assert_eq!(placements.degree(), 3);
        assert_eq!(placements.hosts(), 3);
        assert_eq!(placements.get(1).unwrap(), DevicePlacement::new(1, 0));
        assert_eq!(placements.owner(0, 0), Some(0));
        assert_eq!(placements.owner(1, 0), Some(1));
        assert_eq!(placements.owner(2, 0), Some(2));
        assert_eq!(placements.rank_on_host(2), Some(2));
        assert!(
            placements.as_device_set().is_err(),
            "three ordinal-0 devices cannot be one global DeviceSet"
        );
    }

    #[test]
    fn same_process_placements_refuse_a_duplicate_ordinal() {
        let error = RankPlacements::same_process(&[0, 0])
            .unwrap_err()
            .to_string();
        assert!(error.contains("more than one rank"), "{error}");
        let error = RankPlacements::same_process(&[0, -1])
            .unwrap_err()
            .to_string();
        assert!(error.contains("negative"), "{error}");
        assert_eq!(
            RankPlacements::same_process(&[0, 1])
                .unwrap()
                .as_device_set()
                .unwrap()
                .ordinals(),
            &[0, 1]
        );
    }

    #[test]
    fn multi_host_placements_refuse_two_ranks_on_one_host() {
        let error = RankPlacements::validate(
            Topology::MultiHost { hosts: 2 },
            vec![DevicePlacement::new(0, 0), DevicePlacement::new(0, 1)],
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("each host runs exactly one rank"), "{error}");

        let error = RankPlacements::validate(
            Topology::MultiHost { hosts: 2 },
            vec![DevicePlacement::new(0, 0), DevicePlacement::new(2, 0)],
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("outside 0..2"), "{error}");

        let error = RankPlacements::validate(
            Topology::MultiHost { hosts: 3 },
            vec![DevicePlacement::new(0, 0), DevicePlacement::new(1, 0)],
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("exactly one rank"), "{error}");
    }

    #[test]
    fn choose_placements_defaults_and_checks_visibility_per_host() {
        let hosts = vec![vec![2, 4], vec![7], vec![9, 11]];
        let placements =
            RankPlacements::choose(Topology::MultiHost { hosts: 3 }, &hosts, 3, None).unwrap();
        assert_eq!(placements.get(0).unwrap(), DevicePlacement::new(0, 2));
        assert_eq!(placements.get(1).unwrap(), DevicePlacement::new(1, 7));
        assert_eq!(placements.get(2).unwrap(), DevicePlacement::new(2, 9));

        let requested = [
            DevicePlacement::new(0, 4),
            DevicePlacement::new(1, 7),
            DevicePlacement::new(2, 11),
        ];
        let placements = RankPlacements::choose(
            Topology::MultiHost { hosts: 3 },
            &hosts,
            3,
            Some(&requested),
        )
        .unwrap();
        assert_eq!(placements.ordinal(0).unwrap(), 4);
        assert_eq!(placements.ordinal(2).unwrap(), 11);

        let invisible = [
            DevicePlacement::new(0, 7),
            DevicePlacement::new(1, 7),
            DevicePlacement::new(2, 9),
        ];
        let error = RankPlacements::choose(
            Topology::MultiHost { hosts: 3 },
            &hosts,
            3,
            Some(&invisible),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("not visible on host 0"), "{error}");

        let same = RankPlacements::choose(Topology::SameProcessTp, &[vec![3, 1]], 2, None).unwrap();
        assert_eq!(same.ordinals(), &[3, 1]);
        let too_many = [
            DevicePlacement::new(0, 3),
            DevicePlacement::new(0, 1),
            DevicePlacement::new(0, 2),
        ];
        let error = RankPlacements::choose(
            Topology::SameProcessTp,
            &[vec![3, 1, 2]],
            2,
            Some(&too_many),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("replication"), "{error}");
    }

    #[test]
    fn placements_refuse_a_topology_mismatch() {
        let error = RankPlacements::choose(
            Topology::MultiHost { hosts: 2 },
            &[vec![0], vec![0]],
            3,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("each host runs exactly one rank"), "{error}");

        let error = RankPlacements::choose(Topology::SameProcessTp, &[vec![0], vec![1]], 2, None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("needs 1 host"), "{error}");

        let one = choose_devices(&[0], 1, None).unwrap();
        let error = RankPlacements::from_device_set(Topology::MultiHost { hosts: 2 }, &one)
            .unwrap_err()
            .to_string();
        assert!(error.contains("2 host(s) but 1 device"), "{error}");
    }

    // ------------------------------------------------- verify_rank (B0.2)

    /// A signed single-rank manifest whose section bodies are distinctive, so
    /// a tamper test can flip a byte that is provably inside a signed body.
    /// The signatures are computed over the real
    /// `flare-package-signature-v4` transcript (`crypto::signature_message`).
    fn signed_manifest(records: &[Option<u64>], skip_id_4: bool) -> Vec<u8> {
        signed_manifest_with(records, skip_id_4, true)
    }

    fn signed_manifest_with(
        records: &[Option<u64>],
        skip_id_4: bool,
        with_execution: bool,
    ) -> Vec<u8> {
        use ed25519_dalek::SigningKey;
        let key = SigningKey::from_bytes(&[21u8; 32]);
        let hash_a = [0x51u8; 32];
        let hash_b = [0x52u8; 32];
        let mut man = Vec::new();
        put_u64(&mut man, 1, 4);
        put_bytes(&mut man, 2, &hash_a);
        put_bytes(&mut man, 3, &hash_b);
        // Section 1 must be a valid `Facts` message now that the trust path
        // reads the signed declaration. The marker is its signed namespace.
        let mut facts = Vec::new();
        put_str(&mut facts, 2, "verify-rank-section-one");
        for (id, payload) in [
            (1u64, facts.as_slice()),
            (2, b"verify-rank-section-two".as_slice()),
            (3, b"verify-rank-section-three".as_slice()),
        ] {
            let mut body = Vec::new();
            put_u64(&mut body, 1, id);
            put_bytes(&mut body, 2, payload);
            put_bytes(&mut body, 3, &sign_v4(&key, &hash_a, &hash_b, id, payload));
            put_msg(&mut man, 4, &body);
        }
        if skip_id_4 {
            // Four sections, none of them a directory record: parse accepts,
            // so only `verify_rank`'s coverage rule can refuse it.
            let payload = b"verify-rank-section-two".as_slice();
            let mut body = Vec::new();
            put_u64(&mut body, 1, 2);
            put_bytes(&mut body, 2, payload);
            put_bytes(&mut body, 3, &sign_v4(&key, &hash_a, &hash_b, 2, payload));
            put_msg(&mut man, 4, &body);
            return man;
        }
        for rank in records {
            let mut bundle = Vec::new();
            put_bytes(&mut bundle, 1, b"\x0c\x00");
            if with_execution {
                let mut execution = Vec::new();
                put_u64(&mut execution, 1, 3);
                put_msg(&mut bundle, 7, &execution);
            }
            put_msg(&mut bundle, 8, &[]);
            let mut payload = Vec::new();
            if let Some(rank) = rank {
                put_u64(&mut payload, 1, *rank);
            }
            put_msg(&mut payload, 2, &bundle);
            let mut record = Vec::new();
            put_u64(&mut record, 1, 4);
            put_bytes(&mut record, 2, &payload);
            put_bytes(
                &mut record,
                3,
                &sign_v4(&key, &hash_a, &hash_b, 4, &payload),
            );
            put_msg(&mut man, 5, &record);
        }
        man
    }

    fn sign_v4(
        key: &ed25519_dalek::SigningKey,
        hash_a: &[u8; 32],
        hash_b: &[u8; 32],
        id: u64,
        payload: &[u8],
    ) -> [u8; 64] {
        use ed25519_dalek::Signer;
        let mut m = Vec::new();
        crate::crypto::frame(&mut m, b"flare-package-signature-v4");
        crate::crypto::frame(&mut m, &4u32.to_le_bytes());
        crate::crypto::frame(&mut m, hash_a);
        crate::crypto::frame(&mut m, hash_b);
        crate::crypto::frame(&mut m, &(id as u32).to_le_bytes());
        crate::crypto::frame(&mut m, payload);
        key.sign(&m).to_bytes()
    }

    fn signed_key() -> [u8; 32] {
        ed25519_dalek::SigningKey::from_bytes(&[21u8; 32])
            .verifying_key()
            .to_bytes()
    }

    fn parse_v4(raw: &[u8]) -> Metadata<'_> {
        Metadata::parse(raw, u64::MAX).unwrap()
    }

    #[test]
    fn verify_rank_accepts_a_signed_single_rank_package() {
        let raw = signed_manifest(&[None], false);
        let meta = parse_v4(&raw);
        verify_rank(&meta, &signed_key(), 0).unwrap();
        // The reference fixture: a real signed format-4 manifest verified
        // against the real publisher profile (same pair as crypto's
        // all_four_groups_verify, plus the rank-0 coverage rule).
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
        let v: serde_json::Value =
            serde_json::from_slice(&std::fs::read(format!("{base}/publisher.json")).unwrap())
                .unwrap();
        let entry = v.as_array().map(|a| a[0].clone()).unwrap_or(v);
        let mut pk = [0u8; 32];
        for (i, x) in entry["public_key"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .take(32)
        {
            pk[i] = x.as_u64().unwrap() as u8;
        }
        let meta = parse_v4(&raw);
        verify_rank(&meta, &pk, 0).unwrap();
    }

    #[test]
    fn verify_rank_refuses_a_tampered_group_body() {
        let mut raw = signed_manifest(&[None], false);
        let marker = b"verify-rank-section-two";
        let at = raw
            .windows(marker.len())
            .position(|w| w == marker)
            .expect("marker inside the manifest");
        raw[at] ^= 0xff;
        let meta = parse_v4(&raw);
        let err = verify_rank(&meta, &signed_key(), 0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("group 2 signature invalid"), "{err}");
    }

    #[test]
    fn verify_rank_refuses_a_v4_package_without_an_execution_block() {
        let raw = signed_manifest_with(&[None], false, false);
        let meta = parse_v4(&raw);
        let err = verify_rank(&meta, &signed_key(), 0)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("no execution block") && err.contains("ABI 3"),
            "{err}"
        );
    }

    #[test]
    fn verify_rank_refuses_a_foreign_publisher_key() {
        let raw = signed_manifest(&[None], false);
        let meta = parse_v4(&raw);
        let stranger = ed25519_dalek::SigningKey::from_bytes(&[77u8; 32])
            .verifying_key()
            .to_bytes();
        let err = verify_rank(&meta, &stranger, 0).unwrap_err().to_string();
        assert!(err.contains("signature invalid"), "{err}");
    }

    #[test]
    fn verify_rank_refuses_a_rank_the_package_does_not_sign() {
        // Four signed sections but no id-4 record at all: every signature is
        // valid, so only the coverage rule refuses.
        let raw = signed_manifest(&[], true);
        let meta = parse_v4(&raw);
        let err = verify_rank(&meta, &signed_key(), 0)
            .unwrap_err()
            .to_string();
        // A package without an id-4 record also has the wrong section-id
        // sequence; the format gate names that before the coverage rule.
        assert!(err.contains("section ids are"), "{err}");
        // A multi-rank package signs ranks 0 and 1; rank 3 is outside it.
        let raw = signed_manifest(&[None, Some(1)], false);
        let meta = parse_v4(&raw);
        let err = verify_rank(&meta, &signed_key(), 3)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("no signed directory record covers rank 3"),
            "{err}"
        );
        // The serving order still refuses the whole package as multi-rank
        // before verification is reached.
        let err = refuse_multi_rank(&meta).unwrap_err().to_string();
        assert!(err.contains("tensor-parallel"), "{err}");
    }

    #[test]
    fn verify_rank_covers_the_format6_envelope() {
        let f = crate::format6::tests::build(crate::format6::tests::Opts::default());
        let f6 = Format6::parse(&f.envelope, f.payload.len() as u64).unwrap();
        let meta = Metadata::V6(f6);
        let key = f.signing.verifying_key().to_bytes();
        verify_rank(&meta, &key, 0).unwrap();

        // Unknown publisher: the signer fingerprint rule fires first.
        let stranger = ed25519_dalek::SigningKey::from_bytes(&[77u8; 32])
            .verifying_key()
            .to_bytes();
        let err = verify_rank(&meta, &stranger, 0).unwrap_err().to_string();
        assert!(err.contains("does not sign this package"), "{err}");

        // A rank the package does not carry: coverage refuses.
        let err = verify_rank(&meta, &key, 5).unwrap_err().to_string();
        assert!(err.contains("no signed rank group covers rank 5"), "{err}");
    }
}
