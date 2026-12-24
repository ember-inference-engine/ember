//! Ember's own payload-2 derivation, stored-byte and tuning validation.
//!
//! The payload-2 format gates live in [`super::facts`]; the derivation,
//! stored-byte and tuning logic below is Ember's own.

pub use super::facts::{
    is_cp_decode_graph_name, is_served_graph_name, strip_cp_decode_graph_prefix,
    NARROW_GRAPH_PREFIX,
};

const CP4_TERMINAL_PREFIX: &str = "cp4_terminal_prefill";
const COEXEC_CP2_PREFILL: &str = "coexec_cp2_prefill";
const COEXEC_PACKED_TERMINAL_FAMILY: &str = "coexec_packed_terminal_prefill";
const COEXEC_PACKED_TERMINAL_PREFIX: &str = "coexec_packed_terminal_prefill-";

/// Parse a wide single-strip packed co-execution terminal graph name
/// `coexec_packed_terminal_prefill-b{B}-w{W}-p{P}[-no-mtp]` (`recipes#92`),
/// returning `(batch, width, packed)` only when the geometry is valid
/// (`B > 1`, `W > 0`, `W <= P <= B * W`).
#[must_use]
pub fn parse_coexec_packed_terminal_prefill(name: &str) -> Option<(u64, u64, u64)> {
    let rest = name.strip_prefix(COEXEC_PACKED_TERMINAL_PREFIX)?;
    let rest = rest.strip_suffix("-no-mtp").unwrap_or(rest);
    let mut parts = rest.split('-');
    let parse_dim = |seg: &str, tag: char| -> Option<u64> {
        let digits = seg.strip_prefix(tag)?;
        if digits.is_empty()
            || digits.starts_with('0')
            || !digits.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        digits.parse::<u64>().ok()
    };
    let batch = parse_dim(parts.next()?, 'b')?;
    let width = parse_dim(parts.next()?, 'w')?;
    let packed = parse_dim(parts.next()?, 'p')?;
    if parts.next().is_some()
        || batch <= 1
        || width == 0
        || packed < width
        || packed > batch.saturating_mul(width)
    {
        return None;
    }
    Some((batch, width, packed))
}

/// Global token capacity of a wide CP4 closing sample, not the per-rank shard.
/// Unlike ordinary CP prefill, only the two signed terminal rungs are served.
#[must_use]
pub fn cp4_terminal_prefill_capacity(name: &str) -> Option<usize> {
    let tail = name.strip_prefix(CP4_TERMINAL_PREFIX)?;
    match tail.strip_suffix("-no-mtp").unwrap_or(tail) {
        "2048" => Some(2048),
        "4096" => Some(4096),
        _ => None,
    }
}

/// Whether `name` belongs to Ember's wide-only DP-EP co-execution or CP prefill
/// families (never allowed with a `narrow-` prefix).
#[inline]
pub(super) fn is_wide_coexec_or_cp_prefill_name(name: &str) -> bool {
    name.starts_with("coexec_prefill")
        || name.starts_with("coexec_terminal_prefill")
        || name.starts_with(COEXEC_PACKED_TERMINAL_FAMILY)
        || name.starts_with(COEXEC_CP2_PREFILL)
        || name.starts_with("cp4_prefill")
        || name.starts_with(CP4_TERMINAL_PREFIX)
        || name.starts_with("cp2_prefill")
}

fn parse_coexec_prefill_capacity(rest: &str) -> Option<u64> {
    let rest = rest.strip_suffix("-no-mtp").unwrap_or(rest);
    if rest.is_empty() || rest.starts_with('0') || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let cap = rest.parse::<u64>().ok()?;
    (cap > 0).then_some(cap)
}

fn parse_cp_prefill_capacity(rest: &str, cp_group: u64) -> Option<u64> {
    let rest = rest.strip_suffix("-no-mtp").unwrap_or(rest);
    if rest.is_empty() || rest.starts_with('0') || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let cap = rest.parse::<u64>().ok()?;
    let align = 2 * cp_group;
    (cap > 0 && cap.is_multiple_of(align)).then_some(cap)
}

/// Validate Ember's wide-only co-execution and CP prefill execution descriptors.
/// Returns `Ok(true)` when `name` belonged to one of those families and passed.
pub(super) fn validate_wide_coexec_or_cp_capacity(
    name: &str,
    kind: &str,
    batch: u64,
    tokens: u64,
    packed: u64,
) -> Result<bool> {
    if name.starts_with(COEXEC_PACKED_TERMINAL_FAMILY) {
        let Some((name_batch, name_width, name_packed)) =
            parse_coexec_packed_terminal_prefill(name)
        else {
            return Err(Error::Manifest(format!(
                "execution graph {name} must follow {COEXEC_PACKED_TERMINAL_PREFIX}b{{B}}-w{{W}}-p{{P}}[-no-mtp]"
            )));
        };
        if kind != "terminal_prefill" {
            return Err(Error::Manifest(format!(
                "execution graph {name} must declare kind \"terminal_prefill\", got {kind:?}"
            )));
        }
        if batch != name_batch || tokens != name_width || packed != name_packed {
            return Err(Error::Manifest(format!(
                "execution graph {name} descriptor (batch_capacity {batch}, token_capacity {tokens}, \
                 packed_token_capacity {packed}) disagrees with name geometry \
                 (b{name_batch}-w{name_width}-p{name_packed})"
            )));
        }
        return Ok(true);
    }
    let coexec = if name.starts_with("coexec_terminal_prefill") {
        let capacity = crate::contract::coexec_terminal_prefill_capacity(name).ok_or_else(|| {
            Error::Manifest(format!(
                "execution graph {name} must follow coexec_terminal_prefill{{256,512,1024}}[-no-mtp]"
            ))
        })?;
        Some(("terminal_prefill", capacity as u64))
    } else if let Some(rest) = name.strip_prefix("coexec_prefill") {
        let capacity = parse_coexec_prefill_capacity(rest).ok_or_else(|| {
            Error::Manifest(format!(
                "execution graph {name} must follow coexec_prefill{{T}}[-no-mtp]"
            ))
        })?;
        Some(("prefill", capacity))
    } else {
        None
    };
    if let Some((expected, name_tokens)) = coexec {
        if kind != expected {
            return Err(Error::Manifest(format!(
                "execution graph {name} must declare kind {expected:?}, got {kind:?}"
            )));
        }
        if batch != 1 || tokens != name_tokens || packed != 0 {
            return Err(Error::Manifest(format!(
                "execution graph {name} descriptor (batch_capacity {batch}, token_capacity {tokens}, \
                 packed_token_capacity {packed}) disagrees with coexec_{expected} geometry \
                 (batch_capacity 1, token_capacity {name_tokens}, packed_token_capacity 0)"
            )));
        }
        return Ok(true);
    }
    let cp = if name.starts_with(CP4_TERMINAL_PREFIX) {
        let capacity = cp4_terminal_prefill_capacity(name).ok_or_else(|| {
            Error::Manifest(format!(
                "execution graph {name} must follow {CP4_TERMINAL_PREFIX}{{2048,4096}}[-no-mtp]"
            ))
        })?;
        Some((CP4_TERMINAL_PREFIX, "terminal_prefill", capacity as u64))
    } else if let Some((cp_group, prefix, rest)) = name
        .strip_prefix("cp4_prefill")
        .map(|r| (4u64, "cp4_prefill", r))
        .or_else(|| {
            name.strip_prefix("cp2_prefill")
                .map(|r| (2u64, "cp2_prefill", r))
        })
        .or_else(|| {
            name.strip_prefix(COEXEC_CP2_PREFILL)
                .map(|r| (2u64, COEXEC_CP2_PREFILL, r))
        })
    {
        let Some(name_tokens) = parse_cp_prefill_capacity(rest, cp_group) else {
            return Err(Error::Manifest(format!(
                "execution graph {name} must follow {prefix}{{T}}[-no-mtp] with T > 0 divisible by {}",
                2 * cp_group
            )));
        };
        Some((prefix, "prefill", name_tokens))
    } else {
        None
    };
    if let Some((prefix, expected_kind, name_tokens)) = cp {
        if kind != expected_kind {
            return Err(Error::Manifest(format!(
                "execution graph {name} must declare kind {expected_kind:?}, got {kind:?}"
            )));
        }
        if batch != 1 || tokens != name_tokens || packed != 0 {
            return Err(Error::Manifest(format!(
                "execution graph {name} descriptor (batch_capacity {batch}, token_capacity {tokens}, \
                 packed_token_capacity {packed}) disagrees with {prefix} geometry \
                 (batch_capacity 1, token_capacity {name_tokens}, packed_token_capacity 0)"
            )));
        }
        return Ok(true);
    }
    Ok(false)
}

/// Required semantic `GraphOperation` for Ember's wide-only bilateral execution
/// / semantic contract families (`cp4_terminal_prefill`, `coexec_cp2_prefill`,
/// `coexec_terminal_prefill`, `coexec_packed_terminal_prefill`).
#[inline]
pub(super) fn required_wide_ember_semantic_op(name: &str) -> Option<u64> {
    if name.starts_with(CP4_TERMINAL_PREFIX)
        || name.starts_with("coexec_terminal_prefill")
        || name.starts_with(COEXEC_PACKED_TERMINAL_FAMILY)
    {
        Some(crate::contract::TERMINAL_PREFILL)
    } else if name.starts_with(COEXEC_CP2_PREFILL) {
        Some(4)
    } else {
        None
    }
}

/// Strip [`NARROW_GRAPH_PREFIX`] when `name` names a served graph inside the
/// embedded TP-Attention + EP-MoE narrow graph family.
///
/// The returned logical name is the grammar and selection key used by the
/// existing unprefixed serving path.
#[must_use]
pub fn strip_narrow_graph_prefix(name: &str) -> Option<&str> {
    // Classify the full spelling: a served wide-only tail (CP or co-exec)
    // does not imply that the embedded narrow catalog can execute it.
    let tail = name.strip_prefix(NARROW_GRAPH_PREFIX)?;
    is_served_graph_name(name).then_some(tail)
}

/// Strip either [`NARROW_GRAPH_PREFIX`] or a CP sharded-KV decode prefix
/// (`cp2_`, `cp4_`) to obtain the underlying logical decode/speculative graph
/// name.
#[must_use]
pub fn strip_logical_decode_graph_prefix(name: &str) -> &str {
    if let Some(tail) = strip_narrow_graph_prefix(name) {
        return tail;
    }
    if let Some((_, tail)) = strip_cp_decode_graph_prefix(name) {
        return tail;
    }
    name
}

/// True when `name` names a served graph inside the embedded
/// TP-Attention + EP-MoE `narrow-*` graph family.
#[must_use]
pub fn is_narrow_graph_name(name: &str) -> bool {
    strip_narrow_graph_prefix(name).is_some()
}
// The gates below are re-exported for the existing `validate::` surface; this
// module consumes most of them, and the glob keeps the fact set available here.
#[allow(unused_imports)]
use super::facts::*;
#[allow(unused_imports)]
pub(super) use super::facts::{
    prepared_view_bytes, validate_execution_shape, validate_graph_flags, validate_head_partitions,
    validate_prepared_catalog, SERVED_GRAPH_KINDS,
};
use super::*;

/// Whether a single span in a sorted, disjoint `(start, end)` list covers
/// `[offset, end)`.
fn sorted_disjoint_spans_cover(spans: &[(u64, u64)], offset: u64, end: u64) -> bool {
    let pos = spans.partition_point(|&(start, _)| start <= offset);
    pos > 0 && end <= spans[pos - 1].1
}

impl Payload2 {
    pub(super) fn validate_authenticated(&self) -> Result<()> {
        let envelope = Msg::new(&self.raw);
        let package_body = envelope
            .bytes(4)?
            .ok_or_else(|| Error::Manifest("payload envelope carries no package body".into()))?;
        self.validate_publisher_body(package_body)?;

        let mut deployment_ids: FastSet<&str> =
            fast_set_with_capacity(self.package_commitments.len());
        for commitment in &self.package_commitments {
            if !deployment_ids.insert(commitment.deployment_id.as_str()) {
                return Err(Error::Manifest(format!(
                    "duplicate deployment id {:?} in the signed package body",
                    commitment.deployment_id
                )));
            }
        }
        for (index, signed) in self.signed_deployments.iter().enumerate() {
            if signed.index != index {
                return Err(Error::Crypto(format!(
                    "signed deployment body index {} is not commitment position {index}",
                    signed.index
                )));
            }
        }
        let deployment_body = self
            .signed_deployments
            .first()
            .ok_or_else(|| Error::Manifest("payload envelope signs no deployment".into()))?;
        let deployment = Msg::new(&deployment_body.body);
        let architecture = deployment.packed_varints(2)?;
        if architecture.len() != 2
            || architecture[0] == 0
            || architecture[0] > 1024
            || architecture[1] > 1024
        {
            return Err(Error::Manifest(
                "deployment architecture must name a compute capability".into(),
            ));
        }
        for (position, commitment) in deployment_body.rank_commitments.iter().enumerate() {
            if commitment.rank as usize != position {
                return Err(Error::Manifest(
                    "rank commitments must be ordered from zero".into(),
                ));
            }
        }
        if deployment_body.rank_commitments.is_empty() {
            return Err(Error::Manifest(
                "deployment signs no rank 0; this reader materializes rank 0".into(),
            ));
        }

        let mut declared_assets = 0usize;
        for field in crate::pb::iter_fields(package_body) {
            let field = field?;
            if field.num == 9 && field.as_bytes().is_some() {
                declared_assets += 1;
            }
        }
        if declared_assets != self.asset_plans.len() {
            return Err(Error::Manifest(format!(
                "package body declares {declared_assets} asset(s) but {} were parsed",
                self.asset_plans.len()
            )));
        }
        let mut asset_names: FastSet<&str> = fast_set_with_capacity(self.asset_plans.len());
        for plan in &self.asset_plans {
            if !asset_names.insert(plan.name.as_str()) {
                return Err(Error::Manifest(format!(
                    "duplicate frontend asset name {:?}",
                    plan.name
                )));
            }
            let length = self.check_use(&plan.source, &[6])?;
            if plan.source.slice.nbytes != length {
                return Err(Error::Manifest(format!(
                    "frontend asset {} must use its whole signed payload",
                    plan.name
                )));
            }
        }

        // A terminal CP4 step samples in lockstep. A signed operation on its
        // own cannot authorize a larger chunk, a different group, or a rank
        // without the corresponding executable.
        for graph in &self.contract.graphs {
            let Some(tokens) = cp4_terminal_prefill_capacity(&graph.name) else {
                continue;
            };
            if !self.parallelism.supports_cp_group(4)
                || tokens > self.parallelism.ep_cp_prefill_max_tokens()
            {
                return Err(Error::Manifest(format!(
                    "graph {} requires signed CP4 prefill capacity of at least {tokens} tokens",
                    graph.name
                )));
            }
            for view in &self.rank_views {
                if !view.directory.graphs.iter().any(|g| g.name == graph.name) {
                    return Err(Error::Manifest(format!(
                        "rank {} lacks CP4 terminal executable {}",
                        view.rank, graph.name
                    )));
                }
            }
        }

        validation::validate_engram(self)?;
        validation::validate_rank_zero(self)?;
        Ok(())
    }

    /// Validate one relocation list against its owner's extent. `owner_spans`
    /// is the initializer coverage of the same allocation, required for
    /// tensor-map descriptors (their 128 bytes must be stored, not zero fill).
    pub(super) fn validate_relocation_bounds(
        &self,
        relocations: &[Relocation],
        extent: u64,
        allocations: &FastMap<&str, (usize, u64)>,
        owner_spans: Option<&[(u64, u64)]>,
    ) -> Result<()> {
        for relocation in relocations {
            let (allocation, target_offset) = relocation
                .target
                .as_ref()
                .ok_or_else(|| Error::Manifest("relocation has no target".into()))?;
            let &(_, target_extent) = allocations.get(allocation.as_str()).ok_or_else(|| {
                Error::Manifest(format!("relocation names absent allocation {allocation:?}"))
            })?;
            if *target_offset >= target_extent {
                return Err(Error::Manifest(format!(
                    "relocation target {allocation}+{target_offset} is outside its {target_extent} B allocation"
                )));
            }
            let width = relocation.width().ok_or_else(|| {
                Error::Manifest(format!(
                    "relocation at {} declares unknown kind {}",
                    relocation.offset, relocation.kind
                ))
            })?;
            let end = relocation
                .offset
                .checked_add(width)
                .ok_or_else(|| Error::Manifest("relocation offset overflow".into()))?;
            if end > extent {
                return Err(Error::Manifest(format!(
                    "relocation at {} (+{width} B) is outside its {extent} B owner",
                    relocation.offset
                )));
            }
            if relocation.kind == 1 {
                let covered = owner_spans.is_some_and(|spans| {
                    sorted_disjoint_spans_cover(spans, relocation.offset, end)
                });
                if !covered {
                    return Err(Error::Manifest(
                        "tensor-map descriptor bytes are not initialized by any source span".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    pub(super) fn refuse_relocations(&self) -> Result<()> {
        let mut records = 0usize;
        for view in &self.rank_views {
            for allocation in &view.body.allocations {
                records += allocation.relocations.len();
            }
            for module in &view.body.modules {
                for global in &module.globals {
                    records += global.relocations.len();
                }
            }
        }
        if records == 0 {
            return Ok(());
        }
        Err(Error::Unsupported {
            feature: "payload-relocations",
            detail: format!(
                "{records} validated relocation record(s) are present; this build authenticates \
                 them but does not apply post-load pointer/TMA fixups"
            ),
        })
    }

    /// Expand, order and hash every `flare.derivations` target. This build
    /// verifies derivation inputs and outputs but does not install derived
    /// payloads, so a verified set is refused by name before materialization.
    pub(super) fn verify_derivations(&self, sources: &mut Sources) -> Result<()> {
        let Some(set) = &self.derivations else {
            return Ok(());
        };
        if set.version != 1 {
            return Err(Error::Manifest(format!(
                "payload-derivations: unsupported derivation set version {}",
                set.version
            )));
        }
        if set.derivations.len() > 1 << 16 {
            return Err(Error::Manifest(
                "payload-derivations: derivation set exceeds its entry limit".into(),
            ));
        }
        let order = derivation_order(&set.derivations)?;

        let mut materialized: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
        for index in order {
            let derivation = &set.derivations[index];
            let length = *self.descriptors.get(&derivation.target).ok_or_else(|| {
                Error::Manifest(format!(
                    "payload-derivations: target {} is not a signed payload descriptor",
                    hex::encode(&derivation.target)
                ))
            })?;
            if length == 0 {
                return Err(Error::Manifest(
                    "payload-derivations: target descriptor has zero length".into(),
                ));
            }
            if length > MAX_RESOURCE_IN_MEMORY {
                return Err(Error::Manifest(format!(
                    "payload-derivations: target {} declares {length} B; this build verifies \
                     derived outputs in memory and is limited to {MAX_RESOURCE_IN_MEMORY} B",
                    hex::encode(&derivation.target)
                )));
            }
            let runs = expand_derivation(derivation, length)?;
            let mut output = vec![
                0u8;
                usize::try_from(length).map_err(|_| {
                    Error::Manifest("payload-derivations: target is too large for this host".into())
                })?
            ];
            for (destination, count, source) in runs {
                write_run(
                    self,
                    derivation,
                    &mut output,
                    destination,
                    count,
                    &source,
                    &mut materialized,
                    sources,
                )?;
            }
            let actual = sha256(&output);
            if actual.as_slice() != derivation.target.as_slice() {
                return Err(Error::Crypto(format!(
                    "payload-derivations: derivation target {} content verification failed: \
                     produced {}",
                    hex::encode(&derivation.target),
                    hex::encode(actual)
                )));
            }
            materialized.insert(derivation.target.clone(), output);
        }
        Err(Error::Unsupported {
            feature: "payload-derivations",
            detail: format!(
                "the package ships {} verified derivation(s); this build hashes every source \
                 and target but does not install derived payloads",
                set.derivations.len()
            ),
        })
    }

    /// Streaming authentication of every stored byte the package ships, for
    /// every rank of the selected deployment — before anything is written
    /// into the synthetic image:
    ///
    /// * every payload slice a consumer materializes (initializers, module
    ///   globals, Engram planes) is re-hashed against its signed descriptor;
    /// * every executable resource's compressed chunk chain, signed payload
    ///   descriptor, single zstd frame and decoded length are verified;
    /// * every frontend asset is re-hashed against its second, independently
    ///   signed digest.
    ///
    /// All three loops read bounded chunks; no payload, resource or asset is
    /// held in memory, so authenticating a package whose image is far larger
    /// than RAM costs one streaming pass, not a full materialization. Errors
    /// name the rank, payload and asset so a tampered slice in any rank fails
    /// by name rather than as a bare digest mismatch.
    pub(super) fn verify_stored_payloads(&self, sources: &mut Sources) -> Result<()> {
        let plan = self.stored_plan()?;
        self.verify_stored_payload_jobs(sources, plan.payloads)?;
        self.verify_stored_resource_jobs(sources, plan.resources)?;
        self.verify_frontend_assets(sources)
    }

    /// Authenticate every unique executable resource, parallelized across cores
    /// on a foreground pass while preserving the lowest-index refusal of a
    /// sequential walk. A paced (deferred) pass keeps a single reader so it
    /// never competes with foreground boot or request I/O.
    fn verify_stored_resource_jobs(
        &self,
        sources: &mut Sources,
        jobs: Vec<(StepScope, usize)>,
    ) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let workers = if sources.pacing.is_none() {
            self.pass_workers(jobs.len())
        } else {
            1
        };
        if workers <= 1 {
            for (scope, index) in jobs {
                self.verify_stored_resource(sources, scope, index)?;
            }
            return Ok(());
        }
        self.run_resource_workers(
            sources,
            &jobs,
            workers,
            |reader, job_scope, resource_index| {
                self.verify_stored_resource(reader, job_scope, resource_index)
            },
        )
    }

    pub(super) fn run_resource_workers<F>(
        &self,
        sources: &mut Sources,
        jobs: &[(StepScope, usize)],
        workers: usize,
        run_job: F,
    ) -> Result<()>
    where
        F: Fn(&mut Sources, StepScope, usize) -> Result<()> + Sync,
    {
        if jobs.is_empty() {
            return Ok(());
        }
        let workers = workers.max(1).min(jobs.len());
        if workers <= 1 {
            for &(scope, index) in jobs {
                run_job(sources, scope, index)?;
            }
            return Ok(());
        }
        // Schedule longest stored resources first (LPT) with dynamic work
        // stealing so large cubins/graphs never pile onto one static slice.
        // `min_failed` allows skipping work strictly above an already-found
        // failure index while preserving the exact lowest-index refusal.
        let mut order: Vec<(usize, u64)> = jobs
            .iter()
            .enumerate()
            .map(|(orig_index, &(job_scope, resource_index))| {
                let size = self
                    .body_for_scope(job_scope)
                    .ok()
                    .and_then(|body| body.resources.get(resource_index))
                    .map_or(0, |resource| resource.stored.nbytes);
                (orig_index, size)
            })
            .collect();
        order.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let next = AtomicUsize::new(0);
        let min_failed = AtomicUsize::new(usize::MAX);
        let worker_current: Vec<AtomicUsize> =
            (0..workers).map(|_| AtomicUsize::new(usize::MAX)).collect();
        let mut refused: Vec<(usize, Error)> = Vec::new();
        let mut workers_done: Vec<Sources> = Vec::with_capacity(workers);
        let run_job_ref = &run_job;
        let order_ref = &order;
        let current_ref = &worker_current;
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            let mut spawn_failed = false;
            for current_slot in current_ref {
                let next = &next;
                let min_failed = &min_failed;
                let work = move || {
                    let mut errors: Vec<(usize, Error)> = Vec::new();
                    let mut reader = match self.new_sources() {
                        Ok(reader) => reader,
                        Err(error) => {
                            min_failed.fetch_min(0, Ordering::AcqRel);
                            return (vec![(0, error)], None);
                        }
                    };
                    loop {
                        let slot = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(orig_index, _)) = order_ref.get(slot) else {
                            break;
                        };
                        if orig_index >= min_failed.load(Ordering::Acquire) {
                            continue;
                        }
                        current_slot.store(orig_index, Ordering::Release);
                        let (job_scope, resource_index) = jobs[orig_index];
                        if let Err(error) = run_job_ref(&mut reader, job_scope, resource_index) {
                            min_failed.fetch_min(orig_index, Ordering::AcqRel);
                            errors.push((orig_index, error));
                        }
                    }
                    (errors, Some(reader))
                };
                match std::thread::Builder::new().spawn_scoped(scope, work) {
                    Ok(handle) => handles.push((current_slot, handle)),
                    Err(_) => spawn_failed = true,
                }
            }
            if spawn_failed || handles.is_empty() {
                loop {
                    let slot = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(orig_index, _)) = order_ref.get(slot) else {
                        break;
                    };
                    if orig_index >= min_failed.load(Ordering::Acquire) {
                        continue;
                    }
                    let (job_scope, resource_index) = jobs[orig_index];
                    if let Err(error) = run_job_ref(sources, job_scope, resource_index) {
                        min_failed.fetch_min(orig_index, Ordering::AcqRel);
                        refused.push((orig_index, error));
                    }
                }
            }
            for (current_slot, handle) in handles {
                match handle.join() {
                    Ok((errors, reader)) => {
                        refused.extend(errors);
                        if let Some(reader) = reader {
                            workers_done.push(reader);
                        }
                    }
                    Err(_) => {
                        let panicked_at = current_slot.load(Ordering::Acquire);
                        refused.push((
                            panicked_at,
                            Error::Container(
                                "executable resource verification worker panicked".into(),
                            ),
                        ));
                    }
                }
            }
        });
        for worker in &workers_done {
            sources.absorb(worker);
        }
        match refused.into_iter().min_by_key(|(index, _)| *index) {
            Some((_, error)) => Err(error),
            None => Ok(()),
        }
    }

    /// One walk of the materialization plan, split into the two kinds of
    /// stored-byte proof: whole payloads that are hashed against their
    /// descriptor id, and executable resources whose compressed chunk chain
    /// is decoded and checked separately.
    ///
    /// A payload is keyed by `(descriptor id, signed length)`, never by id
    /// alone. Two rank scopes may describe one id at different lengths, and
    /// each length is a separate claim about the same bytes; reducing the
    /// pair to the id would silently accept the shorter claim. The first
    /// scope in plan order owns the refusal, so a corrupt payload is named
    /// the same way a sequential pass names it.
    ///
    /// A slice whose bytes are an earlier derivation's output is not stored
    /// at all; the derivation pass proves it.
    pub(super) fn stored_plan(&self) -> Result<StoredPlan> {
        let derived: Option<FastSet<&[u8]>> = self.derivations.as_ref().map(|set| {
            let mut s = fast_set_with_capacity(set.derivations.len());
            for d in &set.derivations {
                s.insert(d.target.as_slice());
            }
            s
        });
        let mut seen_scope_id: FastSet<(StepScope, &[u8])> = fast_set_with_capacity(32);
        let mut claims: FastMap<(&[u8], u64), StepScope> = fast_map_with_capacity(32);
        let mut last_scope_id: Option<(StepScope, &[u8])> = None;
        let mut resources: Vec<(StepScope, usize)> = Vec::new();
        let mut resources_sorted = true;
        for step in &self.steps {
            match &step.op {
                MaterializeOp::Slice(source) => {
                    let id = source.slice.payload_id.as_slice();
                    if derived.as_ref().is_some_and(|set| set.contains(id)) {
                        continue;
                    }
                    let scope_key = (step.scope, id);
                    if last_scope_id == Some(scope_key) {
                        continue;
                    }
                    last_scope_id = Some(scope_key);
                    if !seen_scope_id.insert(scope_key) {
                        continue;
                    }
                    let size = self
                        .descriptors_for_scope(step.scope)?
                        .get(id)
                        .copied()
                        .unwrap_or(0);
                    claims.entry((id, size)).or_insert(step.scope);
                }
                // An asset has its own signed digest; the asset pass below
                // names a missing location as the asset.
                MaterializeOp::Asset(_) => {}
                MaterializeOp::Resource(index) => {
                    let key = (step.scope, *index);
                    if let Some(&prev) = resources.last() {
                        if prev == key {
                            continue;
                        }
                        if prev > key {
                            resources_sorted = false;
                        }
                    }
                    resources.push(key);
                }
            }
        }
        if !resources_sorted {
            resources.sort_unstable();
            resources.dedup();
        }
        let mut claim_entries: Vec<(&[u8], u64, StepScope)> = claims
            .into_iter()
            .map(|((id, size), scope)| (id, size, scope))
            .collect();
        claim_entries.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));
        Ok(StoredPlan {
            payloads: claim_entries
                .into_iter()
                .map(|(id, _length, scope)| (id.to_vec(), scope))
                .collect(),
            resources,
        })
    }

    /// Decode one executable resource and check its stored chain, signed
    /// length and digest. A container error raised below the resource is
    /// prefixed with the resource that owns it, so a truncated tensor or a
    /// missing location is never reported as a bare payload failure.
    fn verify_stored_resource(
        &self,
        sources: &mut Sources,
        scope: StepScope,
        index: usize,
    ) -> Result<()> {
        let body = self.body_for_scope(scope)?;
        let resource = body
            .resources
            .get(index)
            .ok_or_else(|| Error::Manifest("resource plan index is out of range".into()))?;
        let descriptors = self.descriptors_for_scope(scope)?;
        sources
            .verify_resource(resource, descriptors, &self.locations)
            .map_err(|error| match error {
                Error::Container(message) if !message.starts_with("executable resource") => {
                    Error::Container(format!(
                        "executable resource {}: {message}",
                        resource.resource_id
                    ))
                }
                other => other,
            })
            .map_err(|error| self.name_stored_error(scope, &resource.stored.payload_id, error))
    }

    /// Every frontend asset has a second digest signed independently of its
    /// payload descriptor. The asset bytes stream through one hasher; only
    /// the digest is retained, so a large asset is never materialized.
    fn verify_frontend_assets(&self, sources: &mut Sources) -> Result<()> {
        const ASSET_PARALLEL_MIN_BYTES: u64 = 64 << 10;
        let verify_one = |reader: &mut Sources, plan: &AssetPlan| -> Result<()> {
            let actual = stream_digest(
                reader,
                &plan.source.slice,
                &self.descriptors,
                &self.locations,
            )
            .map_err(|error| match error {
                Error::Container(message) => {
                    Error::Container(format!("frontend asset {}: {message}", plan.name))
                }
                Error::Manifest(message) => {
                    Error::Manifest(format!("frontend asset {}: {message}", plan.name))
                }
                other => other,
            })?;
            if actual != plan.sha256 {
                return Err(Error::Container(format!(
                    "asset {}: sha256 mismatch (expected {}, got {})",
                    plan.name,
                    hex::encode(plan.sha256),
                    hex::encode(actual)
                )));
            }
            Ok(())
        };
        let total_bytes: u64 = self
            .asset_plans
            .iter()
            .map(|plan| plan.source.slice.nbytes)
            .sum();
        let workers = if sources.pacing.is_none()
            && self.asset_plans.len() >= 2
            && (total_bytes >= ASSET_PARALLEL_MIN_BYTES || self.asset_plans.len() >= 4)
        {
            self.pass_workers(self.asset_plans.len())
        } else {
            1
        };
        if workers <= 1 {
            for plan in &self.asset_plans {
                verify_one(sources, plan)?;
            }
            return Ok(());
        }
        let mut order: Vec<(usize, u64)> = self
            .asset_plans
            .iter()
            .enumerate()
            .map(|(orig_index, plan)| (orig_index, plan.source.slice.nbytes))
            .collect();
        order.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let next = AtomicUsize::new(0);
        let min_failed = AtomicUsize::new(usize::MAX);
        let worker_current: Vec<AtomicUsize> =
            (0..workers).map(|_| AtomicUsize::new(usize::MAX)).collect();
        let mut refused: Vec<(usize, Error)> = Vec::new();
        let mut workers_done: Vec<Sources> = Vec::with_capacity(workers);
        let order_ref = &order;
        let current_ref = &worker_current;
        let verify_one_ref = &verify_one;
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            let mut spawn_failed = false;
            for current_slot in current_ref {
                let next = &next;
                let min_failed = &min_failed;
                let work = move || {
                    let mut errors: Vec<(usize, Error)> = Vec::new();
                    let mut reader = match self.new_sources() {
                        Ok(reader) => reader,
                        Err(error) => {
                            min_failed.fetch_min(0, Ordering::AcqRel);
                            return (vec![(0, error)], None);
                        }
                    };
                    loop {
                        let slot = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(orig_index, _)) = order_ref.get(slot) else {
                            break;
                        };
                        if orig_index >= min_failed.load(Ordering::Acquire) {
                            continue;
                        }
                        current_slot.store(orig_index, Ordering::Release);
                        if let Err(error) =
                            verify_one_ref(&mut reader, &self.asset_plans[orig_index])
                        {
                            min_failed.fetch_min(orig_index, Ordering::AcqRel);
                            errors.push((orig_index, error));
                        }
                    }
                    (errors, Some(reader))
                };
                match std::thread::Builder::new().spawn_scoped(scope, work) {
                    Ok(handle) => handles.push((current_slot, handle)),
                    Err(_) => spawn_failed = true,
                }
            }
            if spawn_failed || handles.is_empty() {
                loop {
                    let slot = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(orig_index, _)) = order_ref.get(slot) else {
                        break;
                    };
                    if orig_index >= min_failed.load(Ordering::Acquire) {
                        continue;
                    }
                    if let Err(error) = verify_one_ref(sources, &self.asset_plans[orig_index]) {
                        min_failed.fetch_min(orig_index, Ordering::AcqRel);
                        refused.push((orig_index, error));
                    }
                }
            }
            for (current_slot, handle) in handles {
                match handle.join() {
                    Ok((errors, reader)) => {
                        refused.extend(errors);
                        if let Some(reader) = reader {
                            workers_done.push(reader);
                        }
                    }
                    Err(_) => {
                        let panicked_at = current_slot.load(Ordering::Acquire);
                        refused.push((
                            panicked_at,
                            Error::Container("frontend asset verification worker panicked".into()),
                        ));
                    }
                }
            }
        });
        for worker in &workers_done {
            sources.absorb(worker);
        }
        match refused.into_iter().min_by_key(|(index, _)| *index) {
            Some((_, error)) => Err(error),
            None => Ok(()),
        }
    }

    /// Hash every unique stored payload, one worker per core on a foreground
    /// pass.
    ///
    /// The payloads are independent: each is named by its own signed
    /// descriptor id and the package-wide memo
    /// ([`PayloadDigests`]) makes a duplicate key wait for one hash instead of
    /// reading it twice. A paced (deferred) pass stays single-reader so a boot
    /// or request never queues behind several background readers.
    fn verify_stored_payload_jobs(
        &self,
        sources: &mut Sources,
        jobs: Vec<(Vec<u8>, StepScope)>,
    ) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let workers = if sources.pacing.is_none() {
            self.pass_workers(jobs.len())
        } else {
            1
        };
        if workers <= 1 {
            for (id, scope) in jobs {
                let descriptors = self.descriptors_for_scope(scope)?;
                sources
                    .verify_descriptor(&id, descriptors, &self.locations)
                    .map_err(|error| self.name_stored_error(scope, &id, error))?;
            }
            return Ok(());
        }
        // Schedule largest payloads first (LPT) with dynamic work stealing so
        // multi-gigabyte weight/Engram planes never stack onto a single worker
        // while peers finish tiny payloads. Each job keeps its original index
        // and `min_failed` skips only jobs above an earlier failure index, so
        // the lowest failing index is identical to a sequential pass.
        let mut order: Vec<(usize, u64)> = jobs
            .iter()
            .enumerate()
            .map(|(orig_index, (id, job_scope))| {
                let size = self
                    .descriptors_for_scope(*job_scope)
                    .ok()
                    .and_then(|descriptors| descriptors.get(id.as_slice()))
                    .copied()
                    .unwrap_or(0);
                (orig_index, size)
            })
            .collect();
        order.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let next = AtomicUsize::new(0);
        let min_failed = AtomicUsize::new(usize::MAX);
        let worker_current: Vec<AtomicUsize> =
            (0..workers).map(|_| AtomicUsize::new(usize::MAX)).collect();
        let mut refused: Vec<(usize, Error)> = Vec::new();
        let mut workers_done: Vec<Sources> = Vec::with_capacity(workers);
        let jobs_ref = &jobs;
        let order_ref = &order;
        let current_ref = &worker_current;
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            let mut spawn_failed = false;
            for current_slot in current_ref {
                let next = &next;
                let min_failed = &min_failed;
                let work = move || {
                    let mut errors: Vec<(usize, Error)> = Vec::new();
                    let mut reader = match self.new_sources() {
                        Ok(reader) => reader,
                        Err(error) => {
                            min_failed.fetch_min(0, Ordering::AcqRel);
                            return (vec![(0, error)], None);
                        }
                    };
                    loop {
                        let slot = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(orig_index, _)) = order_ref.get(slot) else {
                            break;
                        };
                        if orig_index >= min_failed.load(Ordering::Acquire) {
                            continue;
                        }
                        current_slot.store(orig_index, Ordering::Release);
                        let (id, job_scope) = &jobs_ref[orig_index];
                        let descriptors = match self.descriptors_for_scope(*job_scope) {
                            Ok(descriptors) => descriptors,
                            Err(error) => {
                                min_failed.fetch_min(orig_index, Ordering::AcqRel);
                                errors.push((
                                    orig_index,
                                    self.name_stored_error(*job_scope, id, error),
                                ));
                                continue;
                            }
                        };
                        if let Err(error) = reader
                            .verify_descriptor(id, descriptors, &self.locations)
                            .map_err(|error| self.name_stored_error(*job_scope, id, error))
                        {
                            min_failed.fetch_min(orig_index, Ordering::AcqRel);
                            errors.push((orig_index, error));
                        }
                    }
                    (errors, Some(reader))
                };
                match std::thread::Builder::new().spawn_scoped(scope, work) {
                    Ok(handle) => handles.push((current_slot, handle)),
                    Err(_) => spawn_failed = true,
                }
            }
            if spawn_failed || handles.is_empty() {
                loop {
                    let slot = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(orig_index, _)) = order_ref.get(slot) else {
                        break;
                    };
                    if orig_index >= min_failed.load(Ordering::Acquire) {
                        continue;
                    }
                    let (id, job_scope) = &jobs_ref[orig_index];
                    let descriptors = match self.descriptors_for_scope(*job_scope) {
                        Ok(descriptors) => descriptors,
                        Err(error) => {
                            min_failed.fetch_min(orig_index, Ordering::AcqRel);
                            refused
                                .push((orig_index, self.name_stored_error(*job_scope, id, error)));
                            continue;
                        }
                    };
                    if let Err(error) = sources
                        .verify_descriptor(id, descriptors, &self.locations)
                        .map_err(|error| self.name_stored_error(*job_scope, id, error))
                    {
                        min_failed.fetch_min(orig_index, Ordering::AcqRel);
                        refused.push((orig_index, error));
                    }
                }
            }
            for (current_slot, handle) in handles {
                match handle.join() {
                    Ok((errors, reader)) => {
                        refused.extend(errors);
                        if let Some(reader) = reader {
                            workers_done.push(reader);
                        }
                    }
                    Err(_) => {
                        let panicked_at = current_slot.load(Ordering::Acquire);
                        refused.push((
                            panicked_at,
                            Error::Container("stored payload verification worker panicked".into()),
                        ));
                    }
                }
            }
        });
        for worker in &workers_done {
            sources.absorb(worker);
        }
        match refused.into_iter().min_by_key(|(index, _)| *index) {
            Some((_, error)) => Err(error),
            None => Ok(()),
        }
    }

    /// Keep the lowest job index's refusal so a package with several damaged
    /// payloads names the same one a sequential pass would.
    pub(super) fn record_parallel_failure(
        failure: &Mutex<Option<(usize, Error)>>,
        index: usize,
        error: Error,
    ) {
        let mut slot = failure
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if slot.as_ref().is_none_or(|(seen, _)| index < *seen) {
            *slot = Some((index, error));
        }
    }

    /// `0` means auto: one worker per available CPU, never more than one per
    /// job. A test or a constrained host can pin the count.
    pub(super) fn pass_workers(&self, jobs: usize) -> usize {
        let configured = self.hash_workers.load(Ordering::Relaxed);
        let auto = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let workers = if configured == 0 { auto } else { configured };
        workers.min(jobs).max(1)
    }

    /// Attribute one stored-data failure to the rank that owns the payload,
    /// preserving the refusal's own type. A rank-scoped slice or resource
    /// names its rank; package-scoped ones keep their original message.
    pub(super) fn name_stored_error(&self, scope: StepScope, id: &[u8], error: Error) -> Error {
        let StepScope::Rank(rank) = scope else {
            return error;
        };
        let prefix = format!("rank {rank} payload {}: ", hex::encode(id));
        match error {
            Error::Manifest(message) => Error::Manifest(format!("{prefix}{message}")),
            Error::Container(message) => Error::Container(format!("{prefix}{message}")),
            Error::Crypto(message) => Error::Crypto(format!("{prefix}{message}")),
            other => other,
        }
    }

    /// Write one planned step into the synthetic image at its planned offset.
    /// A resource range is decompressed here, so its compressed chunk chain,
    /// single zstd frame and decoded length are re-checked immediately before
    /// its bytes are published. Assets re-check their independently signed
    /// digest the same way.
    ///
    /// Only called by [`Payload2::ensure_range`], after authentication has
    /// already verified the same bytes; a step's completion bit is set only
    /// once its bytes are fully written, so a failure never leaves a
    /// half-written step readable.
    pub(super) fn write_step(
        &self,
        index: usize,
        sources: &mut Sources,
        out: &mut File,
    ) -> Result<()> {
        let step = &self.steps[index];
        out.seek(SeekFrom::Start(step.offset))?;
        let descriptors = self.descriptors_for_scope(step.scope)?;
        let written = match &step.op {
            MaterializeOp::Slice(source) => {
                sources.copy_slice(&source.slice, descriptors, &self.locations, out)?;
                step.size
            }
            MaterializeOp::Resource(resource_index) => {
                let plain =
                    self.decode_resource(step.scope, *resource_index, sources, descriptors)?;
                out.write_all(&plain)?;
                plain.len() as u64
            }
            MaterializeOp::Asset(asset_index) => {
                let plan = self
                    .asset_plans
                    .get(*asset_index)
                    .ok_or_else(|| Error::Manifest("asset plan index is out of range".into()))?;
                let bytes = self.verified_asset(plan, sources)?;
                out.write_all(&bytes)?;
                bytes.len() as u64
            }
        };
        if written != step.size {
            return Err(Error::Container(format!(
                "synthetic payload step {} wrote {written} B but the signed layout declares {} B",
                step.file, step.size
            )));
        }
        out.flush()?;
        Ok(())
    }

    /// Decode one executable resource from its signed chunk chain. The chain,
    /// the single-frame shape and the decoded length are proved again here,
    /// immediately before the bytes are published into the image.
    fn decode_resource(
        &self,
        scope: StepScope,
        index: usize,
        sources: &mut Sources,
        descriptors: &BTreeMap<Vec<u8>, u64>,
    ) -> Result<Vec<u8>> {
        let body = self.body_for_scope(scope)?;
        let resource = body
            .resources
            .get(index)
            .ok_or_else(|| Error::Manifest("resource plan index is out of range".into()))?;
        let verify_whole = !self.trusts_receipt_whole_payload();
        sources
            .decompress_resource_checked(resource, descriptors, &self.locations, verify_whole)
            .map_err(|error| match error {
                Error::Container(message) if !message.starts_with("executable resource") => {
                    Error::Container(format!(
                        "executable resource {}: {message}",
                        resource.resource_id
                    ))
                }
                other => other,
            })
    }

    /// Read one frontend asset into memory and check its second signed digest.
    /// The caller publishes it immediately, so the bytes are bounded by the
    /// asset's own signed length.
    pub(super) fn verified_asset(
        &self,
        plan: &AssetPlan,
        sources: &mut Sources,
    ) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        sources.copy_slice_into(
            &plan.source.slice,
            &self.descriptors,
            &self.locations,
            &mut bytes,
        )?;
        let actual = sha256(&bytes);
        if actual != plan.sha256 {
            return Err(Error::Container(format!(
                "asset {}: sha256 mismatch (expected {}, got {})",
                plan.name,
                hex::encode(plan.sha256),
                hex::encode(actual)
            )));
        }
        Ok(bytes)
    }
}

/// The two stored-byte jobs one materialization plan produces.
pub(super) struct StoredPlan {
    pub(super) payloads: Vec<(Vec<u8>, StepScope)>,
    pub(super) resources: Vec<(StepScope, usize)>,
}

/// SHA-256 over exactly one signed payload slice, streamed in bounded chunks.
fn stream_digest(
    sources: &mut Sources,
    slice: &PayloadSlice,
    descriptors: &BTreeMap<Vec<u8>, u64>,
    locations: &[Location],
) -> Result<[u8; 32]> {
    let mut hasher = Sha256::new();
    sources.for_each_slice_chunk(slice, descriptors, locations, |chunk| {
        hasher.update(chunk);
        Ok(())
    })?;
    Ok(hasher.finalize().into())
}

/// The extent a validated `Allocation` reserves, applying upstream's
/// runtime-sized (`Sizing`) rules. `Sizing.maximum` is a capacity bound, so the
/// declared extent is `unit_bytes * maximum` rounded up to the alignment.
pub(super) fn allocation_extent(allocation: &Allocation) -> Result<u64> {
    match &allocation.sizing {
        Some(sizing) => {
            if allocation.nbytes != 0
                || allocation.address.is_none()
                || !allocation.relocations.is_empty()
                || allocation.memory != Memory::Device
                || !matches!(sizing.capacity, 0 | 1)
                || sizing.unit_bytes == 0
                || sizing.maximum == 0
            {
                return Err(Error::Manifest(format!(
                    "allocation {} declares an invalid runtime-sized allocation",
                    allocation.name
                )));
            }
            let bytes = sizing
                .unit_bytes
                .checked_mul(sizing.maximum)
                .ok_or_else(|| Error::Manifest("runtime-sized allocation overflow".into()))?;
            bytes
                .div_ceil(allocation.alignment)
                .checked_mul(allocation.alignment)
                .ok_or_else(|| Error::Manifest("runtime-sized allocation extent overflow".into()))
        }
        None => Ok(allocation.nbytes),
    }
}
/// Apply one expanded run to its target image. A fill repeats its pattern; a
/// copy reads a signed payload or an earlier derived output, and never both.
#[allow(clippy::too_many_arguments)]
fn write_run(
    package: &Payload2,
    derivation: &Derivation,
    output: &mut [u8],
    destination: u64,
    count: u64,
    source: &DerivationSource,
    materialized: &mut BTreeMap<Vec<u8>, Vec<u8>>,
    sources: &mut Sources,
) -> Result<()> {
    let start = usize::try_from(destination)
        .map_err(|_| Error::Manifest("payload-derivations: destination is too large".into()))?;
    let count = usize::try_from(count)
        .map_err(|_| Error::Manifest("payload-derivations: run is too large".into()))?;
    let end = start
        .checked_add(count)
        .filter(|end| *end <= output.len())
        .ok_or_else(|| {
            Error::Manifest("payload-derivations: run exceeds the target payload".into())
        })?;
    match source {
        DerivationSource::Fill(operation) => {
            let DerivationOp::Fill { pattern, .. } = &derivation.operations[*operation] else {
                unreachable!("fill run names a fill operation");
            };
            for (position, byte) in output[start..end].iter_mut().enumerate() {
                *byte = pattern[position % pattern.len()];
            }
        }
        DerivationSource::Copy {
            operation,
            source_offset,
        } => {
            let DerivationOp::Copy { source, .. } = &derivation.operations[*operation] else {
                unreachable!("copy run names a copy operation");
            };
            if let Some(bytes) = materialized.get(source) {
                let from = usize::try_from(*source_offset).map_err(|_| {
                    Error::Manifest("payload-derivations: copy source offset is too large".into())
                })?;
                let slice = bytes.get(from..from + count).ok_or_else(|| {
                    Error::Manifest("payload-derivations: copy exceeds a derived source".into())
                })?;
                output[start..end].copy_from_slice(slice);
                return Ok(());
            }
            let slice = PayloadSlice {
                payload_id: source.clone(),
                offset: *source_offset,
                nbytes: count as u64,
            };
            package.check_slice(&slice)?;
            sources.verify_descriptor(
                &slice.payload_id,
                &package.descriptors,
                &package.locations,
            )?;
            let mut bytes = Vec::new();
            sources.copy_slice_into(
                &slice,
                &package.descriptors,
                &package.locations,
                &mut bytes,
            )?;
            if bytes.len() != count {
                return Err(Error::Manifest(
                    "payload-derivations: copy produced the wrong length".into(),
                ));
            }
            output[start..end].copy_from_slice(&bytes);
        }
    }
    Ok(())
}

/// Order the set so every derived target precedes its consumers, and refuse a
/// duplicate target, a cycle or a chain deeper than eight. The order is a
/// breadth-first topological sort: a derivation is ready when every other
/// target it copies from has already been produced.
fn derivation_order(derivations: &[Derivation]) -> Result<Vec<usize>> {
    let mut by_target: BTreeMap<&[u8], usize> = BTreeMap::new();
    for (index, derivation) in derivations.iter().enumerate() {
        if derivation.target.len() != 32 {
            return Err(Error::Manifest(
                "payload-derivations: target identity must be 32 bytes".into(),
            ));
        }
        if by_target
            .insert(derivation.target.as_slice(), index)
            .is_some()
        {
            return Err(Error::Manifest(
                "payload-derivations: duplicate derivation target".into(),
            ));
        }
    }
    let mut waiting = vec![0usize; derivations.len()];
    let mut consumers = vec![Vec::new(); derivations.len()];
    for (index, derivation) in derivations.iter().enumerate() {
        for operation in &derivation.operations {
            let DerivationOp::Copy { source, .. } = operation else {
                continue;
            };
            let Some(&producer) = by_target.get(source.as_slice()) else {
                continue;
            };
            waiting[index] += 1;
            consumers[producer].push(index);
        }
    }
    let mut ready: std::collections::VecDeque<usize> = waiting
        .iter()
        .enumerate()
        .filter(|(_, waiting)| **waiting == 0)
        .map(|(index, _)| index)
        .collect();
    let mut depth = vec![0usize; derivations.len()];
    let mut order = Vec::with_capacity(derivations.len());
    while let Some(index) = ready.pop_front() {
        order.push(index);
        for &consumer in &consumers[index] {
            depth[consumer] = depth[consumer].max(depth[index] + 1);
            if depth[consumer] > 8 {
                return Err(Error::Manifest(
                    "payload-derivations: dependency depth exceeded".into(),
                ));
            }
            waiting[consumer] -= 1;
            if waiting[consumer] == 0 {
                ready.push_back(consumer);
            }
        }
    }
    if order.len() != derivations.len() {
        return Err(Error::Manifest(
            "payload-derivations: dependency cycle".into(),
        ));
    }
    Ok(order)
}

/// Upper bound on the runs one derivation may expand to. The limit is checked
/// before the copy loop starts, so a signed but absurd extent product cannot
/// reach the loop or overflow the running count.
const MAX_DERIVATION_RUNS: usize = 1 << 22;

/// One expanded derivation destination run.
#[derive(Debug)]
pub(super) enum DerivationSource {
    Fill(usize),
    Copy {
        operation: usize,
        source_offset: u64,
    },
}
/// Expand one derivation into destination runs and require them to tile the
/// signed target exactly. Equivalent to upstream `derivation::prepare_runs`:
/// no gaps, no overlaps, at most two outer axes, bounded run count.
pub(super) fn expand_derivation(
    derivation: &Derivation,
    length: u64,
) -> Result<Vec<(u64, u64, DerivationSource)>> {
    const MAX_OPERATIONS: usize = 1 << 20;
    if derivation.operations.is_empty() {
        return Err(Error::Manifest(
            "payload-derivations: derivation has no operations".into(),
        ));
    }
    if derivation.operations.len() > MAX_OPERATIONS {
        return Err(Error::Manifest(
            "payload-derivations: derivation exceeds its operation limit".into(),
        ));
    }
    let mut runs = Vec::new();
    for (operation, body) in derivation.operations.iter().enumerate() {
        match body {
            DerivationOp::Fill {
                destination_offset,
                length: count,
                pattern,
            } => push_fill(
                &mut runs,
                operation,
                *destination_offset,
                *count,
                pattern,
                length,
            )?,
            DerivationOp::Copy {
                source_offset,
                destination_offset,
                contiguous,
                extents,
                source_strides,
                destination_strides,
                ..
            } => push_copy(
                &mut runs,
                operation,
                *source_offset,
                *destination_offset,
                *contiguous,
                extents,
                source_strides,
                destination_strides,
                length,
            )?,
        }
    }
    runs.sort_by_key(|run| run.0);
    let mut next = 0u64;
    for (at, count, _) in &runs {
        if *at != next {
            return Err(Error::Manifest(
                "payload-derivations: destination ranges overlap or leave a gap".into(),
            ));
        }
        next = next
            .checked_add(*count)
            .ok_or_else(|| Error::Manifest("payload-derivations: destination overflow".into()))?;
    }
    if next != length {
        return Err(Error::Manifest(
            "payload-derivations: derivation does not cover its target exactly".into(),
        ));
    }
    Ok(runs)
}

/// One fill becomes one destination run. The pattern must be non-empty and at
/// most 4 KiB; the run must lie inside the target the signed descriptor sizes.
fn push_fill(
    runs: &mut Vec<(u64, u64, DerivationSource)>,
    operation: usize,
    destination: u64,
    count: u64,
    pattern: &[u8],
    target: u64,
) -> Result<()> {
    if count == 0 || pattern.is_empty() || pattern.len() > 4096 {
        return Err(Error::Manifest(
            "payload-derivations: invalid derivation fill".into(),
        ));
    }
    let end = destination
        .checked_add(count)
        .ok_or_else(|| Error::Manifest("payload-derivations: fill destination overflow".into()))?;
    if end > target {
        return Err(Error::Manifest(
            "payload-derivations: derivation fill exceeds the target payload".into(),
        ));
    }
    push_run(runs, destination, count, DerivationSource::Fill(operation))
}

/// One copy becomes `product(extents)` runs. Up to two outer axes are allowed;
/// each run covers `contiguous` bytes at the source offset plus its strides and
/// lands at the destination offset plus its strides. Every arithmetic step and
/// every destination bound is checked.
#[allow(clippy::too_many_arguments)]
fn push_copy(
    runs: &mut Vec<(u64, u64, DerivationSource)>,
    operation: usize,
    source_offset: u64,
    destination_offset: u64,
    contiguous: u64,
    extents: &[u64],
    source_strides: &[u64],
    destination_strides: &[u64],
    target: u64,
) -> Result<()> {
    if contiguous == 0
        || extents.len() > 2
        || source_strides.len() != extents.len()
        || destination_strides.len() != extents.len()
    {
        return Err(Error::Manifest(
            "payload-derivations: invalid derivation copy".into(),
        ));
    }
    let mut count = 1u64;
    for axis in extents {
        if *axis == 0 {
            return Err(Error::Manifest(
                "payload-derivations: derivation copy axis must not be empty".into(),
            ));
        }
        count = count.checked_mul(*axis).ok_or_else(|| {
            Error::Manifest("payload-derivations: copy run count overflow".into())
        })?;
    }
    let limit = MAX_DERIVATION_RUNS as u64;
    if count > limit || runs.len() as u64 > limit - count {
        return Err(Error::Manifest(
            "payload-derivations: derivation exceeds its run limit".into(),
        ));
    }
    let mut indexes = vec![0u64; extents.len()];
    loop {
        let mut source = source_offset;
        let mut destination = destination_offset;
        for axis in 0..extents.len() {
            let source_advance =
                indexes[axis]
                    .checked_mul(source_strides[axis])
                    .ok_or_else(|| {
                        Error::Manifest("payload-derivations: copy source stride overflow".into())
                    })?;
            source = source.checked_add(source_advance).ok_or_else(|| {
                Error::Manifest("payload-derivations: copy source overflow".into())
            })?;
            let destination_advance = indexes[axis]
                .checked_mul(destination_strides[axis])
                .ok_or_else(|| {
                    Error::Manifest("payload-derivations: copy destination stride overflow".into())
                })?;
            destination = destination
                .checked_add(destination_advance)
                .ok_or_else(|| {
                    Error::Manifest("payload-derivations: copy destination overflow".into())
                })?;
        }
        source.checked_add(contiguous).ok_or_else(|| {
            Error::Manifest("payload-derivations: copy source extent overflow".into())
        })?;
        let end = destination.checked_add(contiguous).ok_or_else(|| {
            Error::Manifest("payload-derivations: copy destination extent overflow".into())
        })?;
        if end > target {
            return Err(Error::Manifest(
                "payload-derivations: derivation destination exceeds the target payload".into(),
            ));
        }
        push_run(
            runs,
            destination,
            contiguous,
            DerivationSource::Copy {
                operation,
                source_offset: source,
            },
        )?;
        let mut axis = 0;
        loop {
            if axis == extents.len() {
                return Ok(());
            }
            indexes[axis] += 1;
            if indexes[axis] < extents[axis] {
                break;
            }
            indexes[axis] = 0;
            axis += 1;
        }
    }
}

fn push_run(
    runs: &mut Vec<(u64, u64, DerivationSource)>,
    destination: u64,
    count: u64,
    source: DerivationSource,
) -> Result<()> {
    if runs.len() >= MAX_DERIVATION_RUNS {
        return Err(Error::Manifest(
            "payload-derivations: derivation exceeds its run limit".into(),
        ));
    }
    runs.push((destination, count, source));
    Ok(())
}
/// Adapt payload-2 execution rows into the scheduler layout every consumer
/// reads.
///
/// The row's own fields (name, byte capacity, dtype, shape, strides) cross
/// unchanged. The backing needs one rule:
///
/// * an explicit offset is a device address;
/// * an absent offset on a `kv-*` allocation is the runtime-sized plane
///   selector (`Backing::Kv`), which becomes `arena_selector`;
/// * every other absent offset stays `Backing::Device{offset: 0}`.
///
/// The last arm is deliberately not the format-6 reader's `Backing::Other`.
/// `RequestFrame::address` reports only `Device`; a payload-2 package whose
/// `frame_index`/`completion_records` row is at offset 0 worked because the
/// adapter defaulted the missing offset to zero. Format-6 packages carry
/// `Other` there and resolve it through `LoadPlan`, but switching payload-2 to
/// that shape would change `RequestFrame::address` for every offset-0 row.
/// `LoadPlan::build` gives both shapes the same `BufferBinding`.
///
/// Collapsing *all* absent offsets to `Device` is the defect this function
/// fixes: a `kv-*` allocation with `nbytes == 0` then has no capacity row, so
/// the declared-plane mapper sees zero bytes (docs/142).
pub(super) fn scheduler_buffers(execution: &Execution) -> Vec<SchedulerBuffer> {
    execution
        .buffers
        .iter()
        .map(|buffer| SchedulerBuffer {
            name: buffer.name.clone(),
            capacity: buffer.nbytes,
            dtype: buffer.dtype.clone(),
            shape: buffer.shape.clone(),
            layout: buffer.strides.clone(),
            backing: match &buffer.reference {
                Some(reference) => match reference.offset {
                    Some(offset) => Backing::Device {
                        device: reference.allocation.clone(),
                        offset,
                    },
                    None if reference.allocation.starts_with("kv-") => Backing::Kv {
                        selector: reference.allocation.clone(),
                    },
                    None => Backing::Device {
                        device: reference.allocation.clone(),
                        offset: 0,
                    },
                },
                None => Backing::Other {
                    name: String::new(),
                    extra: Vec::new(),
                },
            },
        })
        .collect()
}
pub(super) fn state_pool_bytes(
    execution: &Execution,
    allocations: &[Allocation],
    state_rows: u64,
) -> Result<u64> {
    if let Some(buffer) = execution.buffers.iter().find(|b| b.name == "state_pool") {
        return Ok(buffer.nbytes);
    }
    let sized: Vec<&Allocation> = allocations
        .iter()
        .filter(|a| {
            a.sizing
                .is_some_and(|s| s.capacity == 0 && s.unit_bytes > 0)
        })
        .collect();
    let pick: Option<&Allocation> = sized
        .iter()
        .copied()
        .find(|a| matches!(a.name.as_str(), "state_pool" | "continuations"))
        .or_else(|| (sized.len() == 1).then(|| sized[0]));
    let Some(allocation) = pick else {
        return Ok(0);
    };
    let sizing = allocation.sizing.expect("filtered above");
    if state_rows == 0 {
        return Err(Error::Manifest(format!(
            "allocation {} is sized in state_rows but the serving contract declares \
             state_rows=0 (Sizing.maximum is {})",
            allocation.name, sizing.maximum
        )));
    }
    if state_rows > sizing.maximum {
        return Err(Error::Manifest(format!(
            "allocation {} needs {state_rows} state rows but its Sizing.maximum is {}",
            allocation.name, sizing.maximum
        )));
    }
    sizing.unit_bytes.checked_mul(state_rows).ok_or_else(|| {
        Error::Manifest(format!(
            "allocation {}: {} x {state_rows} overflows u64 (Sizing.maximum is {})",
            allocation.name, sizing.unit_bytes, sizing.maximum
        ))
    })
}
/// The ABI / prepared-contract gate. ABI 6 and ABI 5 pair with contract 3 and
/// ABI 4 pairs with contract 2; anything else names the offending version.
pub(super) fn check_versions(abi: u32, contract: u32) -> Result<()> {
    if matches!((abi, contract), (6, 3) | (5, 3) | (4, 2)) {
        return Ok(());
    }
    if !matches!(abi, 4..=6) {
        return Err(Error::Unsupported {
            feature: "execution-abi",
            detail: format!(
                "unsupported execution ABI {abi}; this runtime requires ABI 6 or 5 with prepared \
                 model contract 3 (or ABI 4 with contract 2); re-export the model package"
            ),
        });
    }
    if !matches!(contract, 2 | 3) {
        return Err(Error::Unsupported {
            feature: "model-contract",
            detail: format!(
                "unsupported prepared model contract version {contract}; this runtime requires 3"
            ),
        });
    }
    Err(Error::Unsupported {
        feature: "execution-contract-pair",
        detail: format!(
            "execution ABI {abi} requires prepared model contract {}; the package declares \
             contract {contract}",
            if abi == 4 { 2 } else { 3 }
        ),
    })
}
// ------------------------------------------------------------------ preflight
/// Reject an image profile the processor cannot run. The frontend processors
/// otherwise fall back to default bounds or silently clamp a zero axis, which
/// turns a malformed declaration into wrong pixels instead of a refusal.
pub(super) fn validate_frontend_image(image: Option<crate::contract::ImageSettings>) -> Result<()> {
    let Some(image) = image else {
        return Ok(());
    };
    // Presence, not a non-zero value, decides whether the arm is validated.
    if let Some(qwen) = image.qwen {
        qwen.validate().map_err(Error::Manifest)?;
    }
    if let Some(profile) = image.patch_merge {
        profile.validate().map_err(Error::Manifest)?;
    }
    if let Some(profile) = image.gemma4_v6 {
        profile.validate().map_err(Error::Manifest)?;
    }
    if let Some(profile) = image.gemma4 {
        if profile.patch == 0 || profile.pool == 0 || profile.max_soft_tokens == 0 {
            return Err(Error::Manifest(format!(
                "invalid Gemma 4 image settings: patch {}, pool {}, max_soft_tokens {}",
                profile.patch, profile.pool, profile.max_soft_tokens
            )));
        }
    }
    if let Some(profile) = image.siglip {
        if profile.image_size == 0 || profile.patch == 0 || profile.image_seq_length == 0 {
            return Err(Error::Manifest(format!(
                "invalid SigLIP image settings: image_size {}, patch {}, image_seq_length {}",
                profile.image_size, profile.patch, profile.image_seq_length
            )));
        }
    }
    if let Some(profile) = image.deepseek_row_major {
        profile.validate().map_err(Error::Manifest)?;
    }
    Ok(())
}
/// One signed graph this build does not serve: present in the package, never
/// selected, and reported at boot instead of failing the load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnservedGraph {
    pub name: String,
    pub reason: String,
}

/// The reason a signed graph is present but outside this build's surface. The
/// sentence is printed verbatim on the boot line, so each variant names the
/// signed fact that excluded the graph.
#[derive(Clone, Copy)]
enum UnservedVerdict<'a> {
    /// A speculative graph whose round is a copy, not an MTP draft.
    CopyOnly { width: u64 },
    /// A speculative spelling this build does not select.
    Speculative,
    /// A separate proposal/verification operation (10 or 11).
    Proposal(u64),
    /// An `ExecutionGraph.kind` outside every executed operation.
    Kind(&'a str),
    /// A graph in no served name family.
    Name,
    /// A `GraphOperation` this build does not serve.
    Operation(u64),
}

impl UnservedVerdict<'_> {
    fn reason(&self) -> String {
        match *self {
            UnservedVerdict::CopyOnly { width } => format!(
                "copy-only speculative round (draft_source 2, width {width}); this build serves \
                 the MTP round"
            ),
            UnservedVerdict::Speculative => "speculative graph outside the speculative{B}x{W} and \
                 packed-speculative{B}x{W}-drafts{D}-tokens{P} families this build serves"
                .to_string(),
            UnservedVerdict::Proposal(operation) => format!(
                "graph operation {operation} is a separate proposal/verification graph; this \
                 build executes one complete SPECULATIVE (8) operation"
            ),
            UnservedVerdict::Kind(kind) => {
                format!("graph kind {kind:?} is not an operation this build executes")
            }
            UnservedVerdict::Name => {
                "graph name is not in a graph family this build selects".to_string()
            }
            UnservedVerdict::Operation(operation) => {
                format!("graph operation {operation} is not served by this build")
            }
        }
    }
}

/// Classify one scheduler graph by its execution descriptor and, when the
/// contract has a matching row, its `GraphOperation`.
fn classify_execution_unserved(
    kind: &str,
    draft_source: u64,
    token_capacity: u64,
    operation: Option<u64>,
) -> UnservedVerdict<'_> {
    if kind == "speculative" || operation == Some(8) {
        return if draft_source == 2 {
            UnservedVerdict::CopyOnly {
                width: token_capacity,
            }
        } else {
            UnservedVerdict::Speculative
        };
    }
    if matches!(operation, Some(10 | 11)) {
        return UnservedVerdict::Proposal(operation.expect("matched Some"));
    }
    if !SERVED_GRAPH_KINDS.contains(&kind) {
        return UnservedVerdict::Kind(kind);
    }
    UnservedVerdict::Name
}

/// Why one scheduler graph is present but not served.
fn unserved_reason(
    kind: &str,
    draft_source: u64,
    token_capacity: u64,
    operation: Option<u64>,
) -> String {
    classify_execution_unserved(kind, draft_source, token_capacity, operation).reason()
}

/// Classify one semantic graph that has no served execution spelling.
fn unserved_contract_reason(graph: &SemanticGraph) -> String {
    match graph.kind {
        10 | 11 => UnservedVerdict::Proposal(graph.kind),
        8 => UnservedVerdict::Speculative,
        operation => UnservedVerdict::Operation(operation),
    }
    .reason()
}

/// The graphs a package declares that this build does not serve, in
/// declaration order, each with the reason a boot line prints.
///
/// This is the one classifier the load-time validation also uses: a graph this
/// list names is skipped by [`validate_execution_shape`] and by the speculative
/// catalogue, so nothing downstream can select it. A name declared by both
/// catalogs is listed once, on its first declaration.
#[must_use]
pub fn unserved_graphs(directory: &Directory, contract: &SemanticContract) -> Vec<UnservedGraph> {
    let mut out = Vec::new();
    let mut seen: FastSet<&str> = fast_set_with_capacity(
        directory
            .scheduler
            .as_ref()
            .map_or(0, |s| s.graphs.len())
            .max(contract.graphs.len()),
    );
    let mut contract_ops: Option<FastMap<&str, u64>> = None;
    if let Some(scheduler) = directory.scheduler.as_ref() {
        for graph in &scheduler.graphs {
            if is_served_graph_name(&graph.name) || !seen.insert(graph.name.as_str()) {
                continue;
            }
            let ops = contract_ops.get_or_insert_with(|| {
                let mut m = fast_map_with_capacity(contract.graphs.len());
                for candidate in &contract.graphs {
                    m.entry(candidate.name.as_str()).or_insert(candidate.kind);
                }
                m
            });
            let operation = ops.get(graph.name.as_str()).copied();
            out.push(UnservedGraph {
                name: graph.name.clone(),
                reason: unserved_reason(
                    &graph.kind,
                    graph.draft_source,
                    graph.token_capacity,
                    operation,
                ),
            });
        }
    }
    for graph in &contract.graphs {
        if is_served_graph_name(&graph.name) || !seen.insert(graph.name.as_str()) {
            continue;
        }
        out.push(UnservedGraph {
            name: graph.name.clone(),
            reason: unserved_contract_reason(graph),
        });
    }
    out
}

impl Payload2 {
    /// The signed graphs this build does not serve (`copy-speculative…`, an
    /// unknown future kind or reserved operation outside every served family).
    /// The serve boot prints one `[    NOTE  ] Graphs.` line per entry.
    #[must_use]
    pub fn unserved_graphs(&self) -> Vec<UnservedGraph> {
        unserved_graphs(&self.directory, &self.contract)
    }
}

/// A contract-3 ABI 5/6 speculative row must describe exactly the program its
/// signed name locates. The name is a locator, the execution row is the
/// geometry: batch, width, drafts, verified tokens, packed tokens, the
/// enabled bit and the MTP source all have to agree with the parsed name.
///
/// Device prefix allocation is a property of the semantic binding, not the
/// name. A graph that stages `speculative_prefix_limits` must declare exactly
/// the confidence output it was captured with; a host-allocated program keeps
/// whatever the producer declared (an older ABI-5 pack may carry a nonzero
/// descriptor without binding the output).
pub(super) fn validate_speculative_agreement_with(
    graph: &ExecutionGraphRow,
    semantic_graph: Option<&SemanticGraph>,
) -> Result<()> {
    let logical = strip_logical_decode_graph_prefix(&graph.name);
    let (split_phase, spec) = crate::mtp::SpecGraph::from_any_name(logical).ok_or_else(|| {
        Error::Manifest(format!(
            "speculative graph {} is not named speculative{{B}}x{{W}}[p{{P}}], \
             packed-speculative{{B}}x{{W}}-drafts{{D}}-tokens{{P}}, \
             packed-proposal{{B}}x{{W}}-drafts{{D}}, or \
             packed-verify{{B}}x{{W}}-drafts{{D}}-tokens{{P}}",
            graph.name
        ))
    })?;
    let declared = (
        graph.batch_capacity,
        graph.token_capacity,
        graph.draft_tokens,
        graph.verify_tokens,
        graph.packed_token_capacity,
        graph.speculation_enabled,
        graph.draft_source,
    );
    let named = (
        spec.batch as u64,
        spec.width as u64,
        Some(spec.drafts as u64),
        Some(spec.width as u64),
        spec.packed as u64,
        Some(true),
        1u64,
    );
    if declared != named {
        return Err(Error::Manifest(format!(
            "speculative graph {} declares batch {} token {} drafts {:?} verify {:?} \
             packed {} enabled {:?} source {}; the signed name requires batch {} token \
             {} drafts {} verify {} packed {} enabled Some(true) source 1 (MTP)",
            graph.name,
            declared.0,
            declared.1,
            declared.2,
            declared.3,
            declared.4,
            declared.5,
            declared.6,
            named.0,
            named.1,
            spec.drafts,
            spec.width,
            named.4
        )));
    }
    let device_prefix = semantic_graph.is_some_and(|candidate| {
        candidate
            .inputs
            .iter()
            .any(|input| input == crate::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER)
    });
    // Phase-2 split verify graphs consume the persisted proposal state rather
    // than re-writing `proposal_confidence`, so `confidence_width == 0` is
    // legal alongside `spec.drafts`. Complete packed graphs and phase-1
    // proposal graphs must declare `confidence_width == spec.drafts`.
    let confidence_ok = match split_phase {
        Some(crate::mtp::SplitPhase::Verify) => {
            graph.confidence_width == 0 || graph.confidence_width == spec.drafts as u64
        }
        None | Some(crate::mtp::SplitPhase::Proposal) => {
            graph.confidence_width == spec.drafts as u64
        }
    };
    if device_prefix && !confidence_ok {
        return Err(Error::Manifest(format!(
            "speculative graph {} binds speculative_prefix_limits and declares \
             confidence_width {}; the captured {}-draft program requires {}",
            graph.name, graph.confidence_width, spec.drafts, spec.drafts
        )));
    }
    Ok(())
}

/// The ABI 6 completion geometry, derived from the package's own signed
/// declarations rather than matched to a kernel: a record row is
/// [`COMPLETION_HEADER_WORDS`] i64 header words plus one token word for each
/// slot of `Execution.completion_token_capacity` (field 7), the table has two
/// fields and `concurrency.next_power_of_two()` lanes, and survival has one
/// f32 per non-anchor draft (`T - 1`). A row needs at least one token slot.
/// gb202 a60e3d87 declares capacity 8 and concurrency 32, so its tables are
/// `completion_records` i64 `[2, 32, 24]` and
/// `completion_speculative_survival` f32 `[2, 32, 7]`; the builder inspection
/// c59409 confirms both, and
/// `the_official_package_completion_geometry_is_derived_from_its_declaration`
/// pins them.
///
/// `T` is the package's declaration, bounded by `1..=MAX_RECORD_TOKENS` (128):
/// a package may declare a wider table than a given graph uses, while every
/// served speculative graph verifies at most `T` tokens and the reader
/// interprets `16 + T` words. The row width is part of the signed geometry, so
/// this validates the optional completion buffers against the declared capacity
/// and the lane count rather than assuming the ABI-5 implicit `T = 8`.
///
/// ABI 4 and ABI 5 instead read a fixed-width completion row: the complete
/// 24-word record, or the legacy 8-word header-only row the dense reader also
/// accepts. Their declared row width is checked here as well, because a width
/// in `9..=23` would be read at the wrong stride -- the ABI-6 reader would
/// happily treat it as a shallow completion capacity -- so the boot refuses it
/// rather than misreading the table.
pub(super) fn validate_completion_geometry(
    directory: &Directory,
    completion_token_capacity: u64,
) -> Result<()> {
    let Some(scheduler) = directory.scheduler.as_ref() else {
        return Ok(());
    };
    let records = scheduler
        .buffers
        .iter()
        .find(|buffer| buffer.name == "completion_records");
    if scheduler.abi_version != 6 {
        let Some(records) = records else {
            return Ok(());
        };
        let width = records.shape.last().copied().unwrap_or(0);
        if width == COMPLETION_LEGACY_WORDS || width >= COMPLETION_ABI4_WORDS {
            return Ok(());
        }
        return Err(Error::Manifest(format!(
            "completion_records declares dtype {:?} shape {:?}; ABI {} reads the completion table \
             as a 24-word record or an 8-word header-only row, not a {width}-word row",
            records.dtype, records.shape, scheduler.abi_version
        )));
    }
    let capacity = completion_token_capacity;
    if capacity == 0 {
        return Err(Error::Manifest(
            "completion_token_capacity is 0; an ABI 6 completion row needs at least one token \
             slot (16 + T words)"
                .to_string(),
        ));
    }
    if capacity > crate::mtp::MAX_RECORD_TOKENS as u64 {
        return Err(Error::Manifest(format!(
            "completion_token_capacity is {capacity}; an ABI 6 completion row supports at most \
             {} token slots (16 + T words)",
            crate::mtp::MAX_RECORD_TOKENS
        )));
    }
    let Some(row_words) = COMPLETION_HEADER_WORDS.checked_add(capacity) else {
        return Err(Error::Manifest(format!(
            "completion_token_capacity is {capacity}; a 16 + T word row overflows"
        )));
    };
    let Some(lanes) = scheduler.concurrency.checked_next_power_of_two() else {
        return Err(Error::Manifest(format!(
            "scheduler concurrency is {}; its next power-of-two lane count overflows u64",
            scheduler.concurrency
        )));
    };
    let Some(records) = records else {
        // Fixtures and ABI 6 packages that prepare no completion records are
        // not gated on their geometry.
        return Ok(());
    };
    // A speculative graph can only publish a round its table can hold: the
    // record's field 15 width is the graph's token capacity, and a `16 + T`
    // row has T slots. Refuse a wider captured program by name instead of
    // letting the first commit fail structurally.
    for graph in &scheduler.graphs {
        if graph.kind == "speculative"
            && is_served_graph_name(&graph.name)
            && graph.token_capacity > capacity
        {
            return Err(Error::Manifest(format!(
                "speculative graph {} verifies {} tokens; completion_token_capacity is {capacity}, \
                 so its completion row carries only {capacity} token slots",
                graph.name, graph.token_capacity
            )));
        }
    }
    let expected = [2, lanes, row_words];
    if records.dtype != "int64" || records.shape != expected {
        return Err(Error::Manifest(format!(
            "completion_records declares dtype {:?} shape {:?}; ABI 6 reads it as int64 shape \
             {:?}",
            records.dtype, records.shape, expected
        )));
    }
    if let Some(survival) = scheduler
        .buffers
        .iter()
        .find(|buffer| buffer.name == "completion_speculative_survival")
    {
        let expected = [2, lanes, capacity - 1];
        if !matches!(survival.dtype.as_str(), "float32" | "f32" | "float")
            || survival.shape != expected
        {
            return Err(Error::Manifest(format!(
                "completion_speculative_survival declares dtype {:?} shape {:?}; ABI 6 reads it \
                 as float32 shape {:?}",
                survival.dtype, survival.shape, expected
            )));
        }
    }
    if let Some(logprobs) = scheduler
        .buffers
        .iter()
        .find(|buffer| buffer.name == "completion_logprobs")
    {
        if logprobs.shape.len() != 4
            || logprobs.shape[0] != 2
            || logprobs.shape[1] != lanes
            || logprobs.shape[2] != capacity
            || logprobs.shape[3] == 0
        {
            return Err(Error::Manifest(format!(
                "completion_logprobs declares shape {:?}; ABI 6 reads it as four dimensions \
                 [2, {lanes}, {capacity}, fields] with a positive field count",
                logprobs.shape
            )));
        }
    }
    Ok(())
}
pub(super) fn referenced_tuning_graphs(directory: &Directory) -> Vec<String> {
    directory
        .scheduler
        .as_ref()
        .map(|scheduler| {
            scheduler
                .referenced_tuning_graphs()
                .into_iter()
                .map(|g| g.name.clone())
                .collect()
        })
        .unwrap_or_default()
}
/// Startup tuning declarations: the scheduler's producers and status rows, and
/// the contract's identical view of them.
///
/// A tuning graph writes persistent buffers before `ember serve` accepts a
/// request, so every rule below refuses a declaration that could overwrite
/// request traffic, hide a second producer, or exist in only one of the two
/// signed catalogs:
///
/// * names are nonempty and unique; a producer's name is an executable graph
///   in the catalog and its output list is nonempty;
/// * each status row is a unique `int32[1]` buffer and is not also an output;
/// * each output has exactly one producer, and no producer or status buffer
///   shares a name with a scheduler host input or the reserved transport;
/// * a tuned binding names the producer that writes its buffer, at most once
///   per graph;
/// * no protected buffer aliases contract request state (cache regions, page
///   tables, graph inputs or state, pending or draft tokens);
/// * the semantic contract's binding map for each graph equals the execution
///   catalog's.
pub(super) fn validate_tuning(directory: &Directory, contract: &SemanticContract) -> Result<()> {
    let scheduler = directory
        .scheduler
        .as_ref()
        .ok_or_else(|| Error::Manifest("execution manifest carries no scheduler layout".into()))?;
    // Buffer names must be valid even in an untuned catalog. When both signed
    // views are untuned, verify nonempty unique names in a compact `FastSet`
    // without allocating a pointer map.
    let untuned = scheduler.tuning_graphs.is_empty()
        && scheduler.graphs.iter().all(|g| g.tuned_bindings.is_empty())
        && contract.graphs.iter().all(|g| g.tuned_bindings.is_empty());
    if untuned {
        let mut seen: FastSet<&str> = fast_set_with_capacity(scheduler.buffers.len());
        for buffer in &scheduler.buffers {
            if buffer.name.is_empty() || !seen.insert(buffer.name.as_str()) {
                return Err(Error::Manifest(
                    "buffer names must be nonempty and unique".into(),
                ));
            }
        }
        return Ok(());
    }
    let mut buffers: FastMap<&str, &SchedulerBuffer> =
        fast_map_with_capacity(scheduler.buffers.len());
    for buffer in &scheduler.buffers {
        if buffer.name.is_empty() || buffers.insert(buffer.name.as_str(), buffer).is_some() {
            return Err(Error::Manifest(
                "buffer names must be nonempty and unique".into(),
            ));
        }
    }
    let buffer = |name: &str| -> Result<&SchedulerBuffer> {
        buffers
            .get(name)
            .copied()
            .ok_or_else(|| Error::Manifest(format!("tuning references unknown buffer {name}")))
    };

    let mut host_inputs: FastSet<&str> = fast_set_with_capacity(scheduler.graphs.len() * 4);
    for g in &scheduler.graphs {
        for b in &g.input_bindings {
            host_inputs.insert(b.buffer.as_str());
        }
    }
    let mut catalog: FastSet<&str> = fast_set_with_capacity(directory.graphs.len());
    for g in &directory.graphs {
        catalog.insert(g.name.as_str());
    }

    // Producers are ordinary executable graphs, so their names share the
    // scheduler graph namespace.
    let mut graph_names: FastSet<&str> =
        fast_set_with_capacity(scheduler.graphs.len() + scheduler.tuning_graphs.len());
    for g in &scheduler.graphs {
        graph_names.insert(g.name.as_str());
    }
    let mut producers: FastMap<&str, &str> =
        fast_map_with_capacity(scheduler.tuning_graphs.len() * 2);
    let mut statuses: FastSet<&str> = fast_set_with_capacity(scheduler.tuning_graphs.len());
    for graph in &scheduler.tuning_graphs {
        if graph.name.is_empty()
            || !graph_names.insert(graph.name.as_str())
            || graph.outputs.is_empty()
            || !catalog.contains(graph.name.as_str())
        {
            return Err(Error::Manifest(
                "tuning graphs require unique names and persistent outputs".into(),
            ));
        }
        let status = buffer(&graph.status_buffer)?;
        let well_formed = status.dtype == "int32" && status.shape == [1] && status.layout == [1];
        if !well_formed || !statuses.insert(graph.status_buffer.as_str()) {
            return Err(Error::Manifest(
                "tuning status requires a unique int32[1] buffer".into(),
            ));
        }
        for output in &graph.outputs {
            buffer(output)?;
            if producers
                .insert(output.as_str(), graph.name.as_str())
                .is_some()
            {
                return Err(Error::Manifest(
                    "tuning outputs require exactly one producer".into(),
                ));
            }
        }
    }

    for name in producers.keys().copied().chain(statuses.iter().copied()) {
        if host_inputs.contains(name) || RESERVED_TRANSPORT.contains(&name) {
            return Err(Error::Manifest(
                "tuning storage cannot overlap request transport storage".into(),
            ));
        }
    }
    if statuses.iter().any(|name| producers.contains_key(name)) {
        return Err(Error::Manifest(
            "tuning status cannot also be a tuning output".into(),
        ));
    }

    let mut bound: FastSet<&str> = fast_set_with_capacity(8);
    for graph in &scheduler.graphs {
        if graph.tuned_bindings.is_empty() {
            continue;
        }
        bound.clear();
        for binding in &graph.tuned_bindings {
            if !bound.insert(binding.buffer.as_str())
                || producers.get(binding.buffer.as_str()).copied()
                    != Some(binding.tuning_graph.as_str())
            {
                return Err(Error::Manifest(
                    "tuned bindings must name their exact persistent output producer".into(),
                ));
            }
        }
    }

    let protected_len = producers.len() + statuses.len();
    if protected_len > 0 {
        let mut request_state: FastSet<&str> = fast_set_with_capacity(
            contract.cache_regions.len()
                + contract.page_tables.len()
                + contract.graphs.len().saturating_mul(4),
        );
        request_state.extend(contract.cache_regions.iter().map(String::as_str));
        request_state.extend(contract.page_tables.iter().map(String::as_str));
        for g in &contract.graphs {
            request_state.extend(g.inputs.iter().map(String::as_str));
            request_state.extend(g.state.iter().map(String::as_str));
            if let Some(name) = g.pending_token.as_deref() {
                request_state.insert(name);
            }
            if let Some(name) = g.draft_cursor.as_deref() {
                request_state.insert(name);
            }
        }
        if producers
            .keys()
            .copied()
            .chain(statuses.iter().copied())
            .any(|name| request_state.contains(name))
        {
            return Err(Error::Manifest(
                "startup tuning storage overlaps request inputs or state".into(),
            ));
        }
    }

    // The two signed views of a tuned binding must agree exactly; comparing
    // maps detects a differing producer and a repeated buffer at once.
    let mut semantic: FastMap<&str, &SemanticGraph> = fast_map_with_capacity(contract.graphs.len());
    for g in &contract.graphs {
        semantic.insert(g.name.as_str(), g);
    }
    let mut physical: FastMap<&str, &str> = fast_map_with_capacity(8);
    let mut semantic_map: FastMap<&str, &str> = fast_map_with_capacity(8);
    for graph in &scheduler.graphs {
        let declared = semantic.get(graph.name.as_str()).copied();
        let sem_bindings = declared.map_or(&[][..], |g| g.tuned_bindings.as_slice());
        if graph.tuned_bindings.is_empty() && sem_bindings.is_empty() {
            continue;
        }
        if graph.tuned_bindings.len() == 1 && sem_bindings.len() == 1 {
            let p = &graph.tuned_bindings[0];
            let s = &sem_bindings[0];
            if p.buffer != s.buffer || p.tuning_graph != s.tuning_graph {
                return Err(Error::Manifest(
                    "semantic tuned bindings differ from the execution catalog".into(),
                ));
            }
            continue;
        }
        physical.clear();
        for b in &graph.tuned_bindings {
            physical.insert(b.buffer.as_str(), b.tuning_graph.as_str());
        }
        semantic_map.clear();
        for b in sem_bindings {
            semantic_map.insert(b.buffer.as_str(), b.tuning_graph.as_str());
        }
        let physical_complete = physical.len() == graph.tuned_bindings.len();
        let semantic_complete = semantic_map.len() == sem_bindings.len();
        if !physical_complete || !semantic_complete || physical != semantic_map {
            return Err(Error::Manifest(
                "semantic tuned bindings differ from the execution catalog".into(),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod derivation_tests {
    use super::*;

    fn target(value: u8) -> Vec<u8> {
        vec![value; 32]
    }

    fn fill(destination_offset: u64, length: u64, pattern: &[u8]) -> DerivationOp {
        DerivationOp::Fill {
            destination_offset,
            length,
            pattern: pattern.to_vec(),
        }
    }

    fn copy(
        source: u8,
        source_offset: u64,
        destination_offset: u64,
        contiguous: u64,
        extents: &[u64],
        source_strides: &[u64],
        destination_strides: &[u64],
    ) -> DerivationOp {
        DerivationOp::Copy {
            source: target(source),
            source_offset,
            destination_offset,
            contiguous,
            extents: extents.to_vec(),
            source_strides: source_strides.to_vec(),
            destination_strides: destination_strides.to_vec(),
        }
    }

    fn derivation(value: u8, operations: Vec<DerivationOp>) -> Derivation {
        Derivation {
            target: target(value),
            operations,
        }
    }

    fn expand_error(operations: Vec<DerivationOp>, length: u64) -> String {
        expand_derivation(&derivation(7, operations), length)
            .expect_err("the derivation must be refused")
            .to_string()
    }

    #[test]
    fn a_fill_and_a_one_axis_copy_tile_the_target_exactly() {
        let runs = expand_derivation(
            &derivation(
                7,
                vec![
                    fill(0, 2, &[0xaa, 0xbb]),
                    copy(9, 4, 2, 1, &[4], &[1], &[1]),
                ],
            ),
            6,
        )
        .expect("runs");
        let shape: Vec<(u64, u64)> = runs.iter().map(|run| (run.0, run.1)).collect();
        assert_eq!(shape, vec![(0, 2), (2, 1), (3, 1), (4, 1), (5, 1)]);
        match &runs[0].2 {
            DerivationSource::Fill(0) => {}
            other => panic!("first run is not operation 0's fill: {other:?}"),
        }
        for (offset, run) in runs[1..].iter().enumerate() {
            match &run.2 {
                DerivationSource::Copy {
                    operation: 1,
                    source_offset,
                } => assert_eq!(*source_offset, 4 + offset as u64),
                other => panic!("run is not operation 1's copy: {other:?}"),
            }
        }
    }

    #[test]
    fn a_two_axis_copy_advances_both_strides_in_canonical_order() {
        let runs = expand_derivation(
            &derivation(7, vec![copy(9, 100, 0, 2, &[2, 2], &[4, 2], &[4, 2])]),
            8,
        )
        .expect("runs");
        let shape: Vec<(u64, u64, u64)> = runs
            .iter()
            .map(|(at, count, source)| match source {
                DerivationSource::Copy { source_offset, .. } => (*at, *count, *source_offset),
                DerivationSource::Fill(_) => panic!("unexpected fill"),
            })
            .collect();
        assert_eq!(
            shape,
            vec![(0, 2, 100), (2, 2, 102), (4, 2, 104), (6, 2, 106)]
        );
    }

    #[test]
    fn every_malformed_derivation_is_named() {
        for (operations, length, needle) in [
            (vec![], 4, "has no operations"),
            (vec![fill(0, 0, b"x")], 4, "invalid derivation fill"),
            (vec![fill(0, 1, b"")], 4, "invalid derivation fill"),
            (
                vec![fill(0, 1, &vec![0u8; 4097])],
                4,
                "invalid derivation fill",
            ),
            (
                vec![fill(u64::MAX, 2, b"x")],
                u64::MAX,
                "fill destination overflow",
            ),
            (vec![fill(3, 2, b"x")], 4, "fill exceeds the target"),
            (
                vec![copy(9, 0, 0, 0, &[1], &[1], &[1])],
                1,
                "invalid derivation copy",
            ),
            (
                vec![copy(9, 0, 0, 1, &[1, 1, 1], &[1, 1, 1], &[1, 1, 1])],
                1,
                "invalid derivation copy",
            ),
            (
                vec![copy(9, 0, 0, 1, &[1], &[], &[1])],
                1,
                "invalid derivation copy",
            ),
            (
                vec![copy(9, 0, 0, 1, &[0], &[1], &[1])],
                1,
                "axis must not be empty",
            ),
            (
                vec![copy(9, 0, 0, 1, &[2], &[u64::MAX], &[1])],
                4,
                "copy source extent overflow",
            ),
            (
                vec![copy(9, 0, 0, 1, &[u64::MAX, 2], &[1, 1], &[1, 1])],
                1,
                "copy run count overflow",
            ),
            (
                vec![
                    fill(0, 1, b"x"),
                    copy(9, 0, 1, 1, &[u64::MAX, 1], &[1, 1], &[1, 1]),
                ],
                2,
                "derivation exceeds its run limit",
            ),
            (vec![fill(1, 1, b"x")], 2, "overlap or leave a gap"),
            (
                vec![fill(0, 1, b"x")],
                2,
                "does not cover its target exactly",
            ),
        ] {
            let error = expand_error(operations, length);
            assert!(error.contains(needle), "{needle}: {error}");
        }
    }

    #[test]
    fn the_order_places_every_producer_before_its_consumer() {
        let set = vec![
            derivation(1, vec![fill(0, 4, b"a")]),
            derivation(2, vec![copy(1, 0, 0, 4, &[1], &[1], &[1])]),
            derivation(3, vec![copy(2, 0, 0, 4, &[1], &[1], &[1])]),
        ];
        assert_eq!(derivation_order(&set).expect("order"), vec![0, 1, 2]);

        let duplicate = vec![derivation(1, vec![fill(0, 4, b"a")]); 2];
        assert!(derivation_order(&duplicate)
            .unwrap_err()
            .to_string()
            .contains("duplicate derivation target"));

        let short = vec![Derivation {
            target: vec![1; 31],
            operations: vec![fill(0, 4, b"a")],
        }];
        assert!(derivation_order(&short)
            .unwrap_err()
            .to_string()
            .contains("must be 32 bytes"));

        let cycle = vec![
            derivation(1, vec![copy(2, 0, 0, 4, &[1], &[1], &[1])]),
            derivation(2, vec![copy(1, 0, 0, 4, &[1], &[1], &[1])]),
        ];
        assert!(derivation_order(&cycle)
            .unwrap_err()
            .to_string()
            .contains("dependency cycle"));
    }

    #[test]
    fn a_dependency_chain_deeper_than_eight_is_refused() {
        let mut set = vec![derivation(1, vec![fill(0, 4, b"a")])];
        for depth in 2..=10u8 {
            set.push(derivation(
                depth,
                vec![copy(depth - 1, 0, 0, 4, &[1], &[1], &[1])],
            ));
        }
        assert!(derivation_order(&set)
            .unwrap_err()
            .to_string()
            .contains("dependency depth exceeded"));
    }

    #[test]
    fn relocation_span_binary_search_matches_linear_scan() {
        let cases: &[&[(u64, u64)]] = &[
            &[],
            &[(128, 256)],
            &[(0, 128), (128, 256), (512, 768)],
            &[(0, 64), (64, 192), (192, 320), (1024, 2048)],
        ];
        let offsets = [
            0u64, 1, 63, 64, 127, 128, 192, 255, 256, 512, 640, 1024, 1920, 1921,
        ];
        for &spans in cases {
            for &offset in &offsets {
                let end = offset + 128;
                let linear = spans
                    .iter()
                    .any(|&(start, stop)| offset >= start && end <= stop);
                let fast = sorted_disjoint_spans_cover(spans, offset, end);
                assert_eq!(fast, linear, "spans={spans:?} range=[{offset}, {end})");
            }
        }
    }

    #[test]
    fn narrow_graph_prefix_maps_to_the_served_logical_family() {
        assert!(is_served_graph_name("narrow-packed-proposal4x8-drafts7"));
        assert!(is_served_graph_name(
            "narrow-packed-verify4x8-drafts7-tokens32"
        ));
        assert!(is_narrow_graph_name("narrow-packed-proposal4x8-drafts7"));
        assert!(is_narrow_graph_name(
            "narrow-packed-verify4x8-drafts7-tokens32"
        ));
        assert_eq!(
            strip_narrow_graph_prefix("narrow-packed-proposal4x8-drafts7"),
            Some("packed-proposal4x8-drafts7")
        );
        assert_eq!(
            strip_narrow_graph_prefix("narrow-packed-verify4x8-drafts7-tokens32"),
            Some("packed-verify4x8-drafts7-tokens32")
        );
        assert_eq!(
            strip_narrow_graph_prefix("narrow-terminal_prefill4096"),
            Some("terminal_prefill4096")
        );
        assert_eq!(
            strip_narrow_graph_prefix("packed-proposal4x8-drafts7"),
            None
        );
        assert!(!is_narrow_graph_name("packed-proposal4x8-drafts7"));
        assert_eq!(strip_narrow_graph_prefix("narrow-unknown_family"), None);
        assert_eq!(strip_narrow_graph_prefix("narrow-"), None);
        assert!(!is_served_graph_name("narrow-narrow-prefill128"));
        assert_eq!(strip_narrow_graph_prefix("narrow-narrow-prefill128"), None);
        assert!(!is_narrow_graph_name("narrow-narrow-prefill128"));
    }

    #[test]
    fn cp_decode_graph_prefix_validates_served_families_and_rejects_nested_or_prefill() {
        for (name, group, tail) in [
            ("cp4_decode1", 4, "decode1"),
            ("cp4_decode4", 4, "decode4"),
            ("cp4_speculative1x1", 4, "speculative1x1"),
            ("cp4_speculative4x1", 4, "speculative4x1"),
            (
                "cp4_packed-speculative8x6-drafts5-tokens48",
                4,
                "packed-speculative8x6-drafts5-tokens48",
            ),
            (
                "cp2_packed-speculative4x6-drafts5-tokens24",
                2,
                "packed-speculative4x6-drafts5-tokens24",
            ),
            (
                "cp4_packed-proposal1x6-drafts5",
                4,
                "packed-proposal1x6-drafts5",
            ),
            (
                "cp4_packed-verify1x6-drafts5-tokens6",
                4,
                "packed-verify1x6-drafts5-tokens6",
            ),
            (
                "cp4_packed-verify1x16-drafts5-tokens16",
                4,
                "packed-verify1x16-drafts5-tokens16",
            ),
            ("cp2_decode2", 2, "decode2"),
        ] {
            assert!(is_served_graph_name(name), "{name}");
            assert!(is_cp_decode_graph_name(name), "{name}");
            assert!(!is_narrow_graph_name(name), "{name}");
            assert_eq!(strip_cp_decode_graph_prefix(name), Some((group, tail)));
            assert_eq!(strip_logical_decode_graph_prefix(name), tail);
        }

        // CP prefill stays disjoint from CP decode; nested/invalid prefixes fail closed.
        assert!(is_served_graph_name("cp4_prefill16384"));
        assert!(!is_cp_decode_graph_name("cp4_prefill16384"));
        assert_eq!(strip_cp_decode_graph_prefix("cp4_prefill16384"), None);
        for bad in [
            "narrow-cp4_decode1",
            "cp4_narrow-decode1",
            "cp4_cp4_decode1",
            "cp4_resume1",
            "cp8_decode1",
            "narrow-cp4_prefill16384",
        ] {
            assert!(!is_served_graph_name(bad), "unexpected served: {bad}");
            assert!(!is_cp_decode_graph_name(bad), "unexpected cp decode: {bad}");
            assert!(!is_narrow_graph_name(bad), "unexpected narrow: {bad}");
        }

        // validate_packed_capacity enforces exact kind and packed rules on CP decode graphs.
        assert!(validate_packed_capacity("cp4_decode1", "decode", 1, 1, 0).is_ok());
        assert!(validate_packed_capacity("cp4_decode1", "decode", 1, 1, 1).is_err());
        assert!(validate_packed_capacity("cp4_decode1", "prefill", 1, 1, 0).is_err());
        assert!(validate_packed_capacity(
            "cp4_packed-speculative8x6-drafts5-tokens48",
            "speculative",
            8,
            6,
            48
        )
        .is_ok());
        assert!(validate_packed_capacity(
            "cp4_packed-speculative8x6-drafts5-tokens48",
            "decode",
            8,
            6,
            48
        )
        .is_err());
        assert!(validate_packed_capacity(
            "cp4_packed-verify1x16-drafts5-tokens16",
            "speculative",
            1,
            16,
            16
        )
        .is_ok());
        assert!(validate_packed_capacity("cp4_speculative1x1", "decode", 1, 1, 0).is_err());
    }
}
