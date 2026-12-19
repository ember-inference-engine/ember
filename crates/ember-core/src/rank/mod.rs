//! Rank safety: who may own a rank, a device and a VA range.
//!
//! This is the implementation slice behind `docs/57-scaling-design.md` §3 and
//! `docs/65-scaling-implementation-plan.md` §2 (B0/B1). It is **pure**: no CUDA,
//! no sockets, no threads, no package payload. It decides the questions that must
//! be answered before any device is touched:
//!
//! * how many ranks a package has (the directory-record count, never `plan.tp`);
//! * which directory record belongs to rank `r` (the rank **field**, with `None`
//!   meaning 0, not the record's position);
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
    lower_graph, validate_graph_set, validate_rank_tensors, LowerContext, LowerPlan, LoweredGraph,
    OwnArgumentAudit, OwnUnmappedArgument, RankGraph, RankGraphError, SelectedRankGraph,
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
///   is under-provisioned; **more** is the replication case (`docs/57` §3.1), not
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

    /// Rank zero owns the API in both multi-rank shapes (`docs/57` §3.9).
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
                "{self:?} is a modelled contract in this build; no multi-rank rank launch, collective or transport is implemented (docs/77)"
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

/// B0.2 (docs/57 §3.7, docs/81): the serving path's fail-closed package check.
///
/// Verifies **every signed group** in the package against the publisher's
/// Ed25519 key and requires that the directory record for `rank` is one of the
/// groups that verified:
///
/// * format 4 — `crypto::verify_all` over all sections, then a signed id-4
///   record whose rank field is `rank` (an omitted field means 0);
/// * format 6 — `Format6::verify` (the signer fingerprint, every shared and
///   rank group, then the membership rules), then a rank group for `rank`.
///
/// This is what `serve`/`infer` run before any load plan, CUDA context,
/// mapping or session exists, matching what `ember load`/`ember verify` check
/// rather than trusting AEAD alone. There is no warn-only or on-request mode:
/// an unknown publisher key, a tampered group body, a missing signature or a
/// rank the package does not sign is an error. Format-6 stored data and
/// resource digests are verified alongside this by `Package::verify_payload`
/// (format 4 has no signed payload digest; its executables authenticate at
/// AEAD decryption, docs/81 §2).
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
    /// as [`choose_devices`] refuses it (docs/57 §3.1).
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
/// GPU may still reference (`docs/57` §3.8).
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
    let total: usize = plans.iter().map(|p| p.reservations().len()).sum();
    let mut spans: Vec<(u64, u64, usize)> = Vec::with_capacity(total);
    for (plan_idx, plan) in plans.iter().enumerate() {
        for r in plan.reservations() {
            if r.size == 0 {
                continue;
            }
            let end = r.base.saturating_add(r.size);
            if end == r.base {
                continue;
            }
            spans.push((r.base, end, plan_idx));
        }
    }
    spans.sort_unstable();
    // Sweep in ascending base order keeping the two highest-ending earlier
    // intervals from distinct ranks. For every interval `(base, end, rank_idx)`,
    // at least one of `(top1, top2)` has a different rank and holds the largest
    // possible end among all earlier intervals from any other rank.
    let mut top1: Option<(u64, usize)> = None;
    let mut top2: Option<(u64, usize)> = None;
    let mut has_overlap = false;
    for (base, end, rank_idx) in spans {
        let other_max_end = match top1 {
            Some((e1, r1)) if r1 != rank_idx => Some(e1),
            Some(_) => top2.map(|(e2, _)| e2),
            None => None,
        };
        if other_max_end.is_some_and(|e| base < e) {
            has_overlap = true;
            break;
        }
        match top1 {
            None => top1 = Some((end, rank_idx)),
            Some((e1, r1)) if r1 == rank_idx => {
                if end > e1 {
                    top1 = Some((end, rank_idx));
                }
            }
            Some((e1, _)) if end > e1 => {
                top2 = top1;
                top1 = Some((end, rank_idx));
            }
            Some(_) => {
                if top2.is_none_or(|(e2, _)| end > e2) {
                    top2 = Some((end, rank_idx));
                }
            }
        }
    }
    if has_overlap {
        // Error path only: report the exact first overlapping pair in plan order.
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
    }
    Ok(())
}

#[cfg(test)]
mod test_clock;

#[cfg(test)]
#[rustfmt::skip]
mod tests;

#[cfg(test)]
mod va_disjoint_tests {
    use super::*;
    use crate::manifest::{Footer, SchedulerLayout};

    fn test_plan(rank: RankId, reservations: Vec<Reservation>) -> LoadRankPlan {
        let directory = Directory {
            magic: vec![0x0c, 0],
            reservations,
            context: Default::default(),
            scheduler: Some(SchedulerLayout {
                abi_version: 1,
                concurrency: 4,
                state_pool_bytes: 1024,
                buffers: Vec::new(),
                graphs: Vec::new(),
                tuning_graphs: Vec::new(),
            }),
            devices: Vec::new(),
            modules: Vec::new(),
            catalog: Vec::new(),
            graphs: Vec::new(),
            files: Vec::new(),
            table3: Vec::new(),
            table4: Vec::new(),
            footer: Footer {
                total: 0,
                hash: [0u8; 32],
                external: 0,
            },
            reservations_sha: String::new(),
        };
        let plan = LoadPlan::build(&directory).unwrap();
        let schedule = LoadSchedule::build(&directory, &plan).unwrap();
        LoadRankPlan {
            rank,
            directory,
            plan,
            schedule,
        }
    }

    #[test]
    fn va_sets_are_disjoint_top2_sweep_handles_same_rank_shadow_and_exact_error() {
        let ok_plans = vec![
            test_plan(
                0,
                vec![
                    Reservation {
                        base: 0x1000,
                        size: 0x2000,
                    },
                    Reservation {
                        base: 0x1500,
                        size: 0x0500,
                    },
                    Reservation {
                        base: 0x1800,
                        size: 0,
                    },
                ],
            ),
            test_plan(
                1,
                vec![
                    Reservation {
                        base: 0x3000,
                        size: 0x1000,
                    },
                    Reservation {
                        base: 0x1500,
                        size: 0,
                    },
                ],
            ),
        ];
        va_sets_are_disjoint(&ok_plans).expect("disjoint across ranks");

        let shadowed_overlap = vec![
            test_plan(
                0,
                vec![
                    Reservation {
                        base: 0x1000,
                        size: 0x9000,
                    },
                    Reservation {
                        base: 0x2500,
                        size: 0x0500,
                    },
                ],
            ),
            test_plan(
                1,
                vec![Reservation {
                    base: 0x2000,
                    size: 0x1000,
                }],
            ),
        ];
        let err = va_sets_are_disjoint(&shadowed_overlap)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("rank 0 reservation 0x1000+36864 overlaps rank 1 reservation 0x2000+4096"),
            "{err}"
        );
    }
}
