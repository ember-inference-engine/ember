//! Session construction: the package entry points that build an admitted session.
use super::*;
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

/// Test-only observation of [`open_session_device`]: the highest cache mode a
/// caller asked the configured constructor to apply.
///
/// The hook sits only in the seam, so a caller reverted to `Cuda::new` leaves
/// the counter at its reset value and the seam test fails.
#[cfg(test)]
pub(crate) static LAST_CONFIGURED_CACHE: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

#[cfg(test)]
pub(crate) fn last_configured_cache() -> u32 {
    LAST_CONFIGURED_CACHE.load(std::sync::atomic::Ordering::SeqCst)
}

#[cfg(test)]
pub(crate) fn reset_configured_cache() {
    LAST_CONFIGURED_CACHE.store(0, std::sync::atomic::Ordering::SeqCst);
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
        None,
    )
}
