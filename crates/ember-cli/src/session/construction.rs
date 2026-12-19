//! Session construction: the package entry points that build an admitted session.
use super::*;
/// The implicitly discovered local world and the admission capacity its package signs.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ImplicitWorld {
    pub devices: Vec<i32>,
    pub declared_rank_slots: Option<usize>,
    pub declared_fleet_slots: Option<usize>,
}

/// Before installing an implicit local world, authenticate its declared degree
/// with the operator's key. This verifies metadata, not the weight payload;
/// the rank loaders retain their full admission policy and shared payload-2 view.
pub(crate) fn implicit_tp_devices(
    package: &Path,
    publisher: &Path,
    visible_count: impl FnOnce() -> Result<usize>,
) -> Result<Option<ImplicitWorld>> {
    let pkg = open_package_for_boot(package)?;
    let meta = pkg
        .metadata_of(&pkg.manifest_raw)
        .map_err(crate::serve::config_refusal)?;
    // Format 4 signs individual directory payloads but not their outer rank
    // indices or total count. Leave its existing explicit placement contract
    // intact rather than using those fields to claim physical devices.
    if matches!(meta, Metadata::V4(_)) {
        return Ok(None);
    }
    let degree = ember_core::rank::select_package_rank(&meta, Some(0))
        .map_err(crate::serve::config_refusal)?
        .degree;
    if degree == 1 {
        // No new placement decision. Let the normal single-device boot admit it.
        return Ok(None);
    }
    let key = publisher_key(publisher).map_err(crate::serve::config_refusal)?;
    ember_core::rank::verify_rank(&meta, &key, 0).map_err(crate::serve::config_refusal)?;
    if degree > ember_core::rank::MAX_BOOT_DEGREE {
        return Err(crate::serve::config_refusal(format!(
            "signed package declares {degree} ranks; at most {} are supported",
            ember_core::rank::MAX_BOOT_DEGREE
        )));
    }
    let visible = visible_count()?;
    if visible != degree {
        return Err(crate::serve::config_refusal(format!(
            "signed package declares {degree} ranks but CUDA exposes {visible} devices; \
             expose exactly {degree} or explicitly select the allocation with --gpus"
        )));
    }
    // `max_active` is per rank. DP-EP ranks own independent request-slot
    // tables, so the package's fleet capacity is the signed per-rank value
    // times its signed DP width; TP's shared batch remains the per-rank value.
    // Read the cached payload view directly: cloning its whole `Directory`
    // would copy the graph catalogue just to obtain one integer.
    let declared_rank_slots = meta.as_payload2().and_then(|package| {
        (package.parallelism.is_dp_ep() && package.max_active > 0)
            .then_some(package.max_active as usize)
    });
    let declared_fleet_slots = meta.as_payload2().and_then(|package| {
        (package.max_active > 0).then(|| {
            package
                .parallelism
                .fleet_concurrency(package.max_active as usize)
        })
    });
    Ok(Some(ImplicitWorld {
        devices: (0..degree as i32).collect(),
        declared_rank_slots,
        declared_fleet_slots,
    }))
}

/// As [`prepare_session`], but able to take the mapping from the publisher's own
/// VMM trace instead of reconstructing it.
pub(crate) fn prepare_session_with(
    package: &Path,
    publisher: &Path,
    namespace: &str,
    gpu: i32,
    skip_upload: bool,
    vmm: Option<&ember_core::VmmPlan>,
    rank: Option<usize>,
) -> Result<Session> {
    prepare_session_with_required(
        package,
        publisher,
        namespace,
        gpu,
        skip_upload,
        vmm,
        &[],
        rank,
        RankBootMode::Deferred,
    )
}

/// The one place a package's declared CUDA context reaches the driver.
///
/// Every production path that opens a device goes through this seam: the
/// loader below for `serve`/`infer`, and the ad-hoc `commands` paths. It stays
/// a separate function so a caller cannot drift back to plain `Cuda::new`
/// silently - the context is the package's signed configuration, and dropping
/// it changes flags, cache mode and limits without any visible failure.
pub(crate) fn open_session_device(
    gpu: i32,
    context: &ember_core::manifest::CudaContext,
) -> anyhow::Result<ember_cuda::Cuda> {
    #[cfg(test)]
    {
        LAST_CONFIGURED_CACHE.fetch_max(context.cache, std::sync::atomic::Ordering::SeqCst);
    }
    ember_cuda::Cuda::new_configured(gpu, context)
}

/// Same configured-context seam as [`open_session_device`], but defers
/// `CU_LIMIT_STACK_SIZE` (`id == 0`) so [`super::prepare_session_admitted`] can
/// run ELF64 cubin stack analysis and apply the lowered limit strictly before
/// the first `cuModuleLoadData` call (never pre-sizing the context at the
/// inflated 1,024 B default).
pub(crate) fn open_session_device_defer_stack_limit(
    gpu: i32,
    context: &ember_core::manifest::CudaContext,
) -> anyhow::Result<ember_cuda::Cuda> {
    #[cfg(test)]
    {
        LAST_CONFIGURED_CACHE.fetch_max(context.cache, std::sync::atomic::Ordering::SeqCst);
        LAST_DEFERRED_STACK_LIMIT.store(true, std::sync::atomic::Ordering::SeqCst);
    }
    ember_cuda::Cuda::new_configured_defer_stack_limit(gpu, context)
}

/// Test-only observation of [`open_session_device`] and
/// [`open_session_device_defer_stack_limit`]: the highest cache mode a caller
/// asked the configured constructor to apply.
///
/// The hook sits only in the seam, so a caller reverted to `Cuda::new` leaves
/// the counter at its reset value and the seam test fails.
#[cfg(test)]
pub(crate) static LAST_CONFIGURED_CACHE: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

#[cfg(test)]
pub(crate) static LAST_DEFERRED_STACK_LIMIT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
pub(crate) fn last_configured_cache() -> u32 {
    LAST_CONFIGURED_CACHE.load(std::sync::atomic::Ordering::SeqCst)
}

#[cfg(test)]
pub(crate) fn last_deferred_stack_limit() -> bool {
    LAST_DEFERRED_STACK_LIMIT.load(std::sync::atomic::Ordering::SeqCst)
}

#[cfg(test)]
pub(crate) fn reset_configured_cache() {
    LAST_CONFIGURED_CACHE.store(0, std::sync::atomic::Ordering::SeqCst);
    LAST_DEFERRED_STACK_LIMIT.store(false, std::sync::atomic::Ordering::SeqCst);
}

/// The shared loader, plus the assets the caller's surface requires. `serve`
/// passes `["tokenizer"]`; a replay/infer path that can run from token ids
/// passes none. The check runs after signature/content verification and before
/// `LoadPlan`/`Cuda::new`, so a missing asset is refused before device mapping.
///
/// This entry keeps today's full payload-2 authentication. `serve` uses
/// [`prepare_session_admitted`] with the boot's `--paranoid`/receipt policy.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_session_with_required(
    package: &Path,
    publisher: &Path,
    namespace: &str,
    gpu: i32,
    skip_upload: bool,
    vmm: Option<&ember_core::VmmPlan>,
    required_assets: &[&str],
    rank: Option<usize>,
    boot: RankBootMode,
) -> Result<Session> {
    prepare_session_admitted(
        package,
        publisher,
        namespace,
        gpu,
        skip_upload,
        vmm,
        required_assets,
        rank,
        boot,
        ember_core::payload2::AdmissionOptions::paranoid(),
        crate::kindle::Mode::Auto,
        None,
        None,
    )
}
