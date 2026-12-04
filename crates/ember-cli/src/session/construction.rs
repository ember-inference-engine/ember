//! Session construction: the package entry points that build an admitted session.
#[cfg(test)]
use super::{prepare_session_admitted, RankBootMode, Session};
#[cfg(test)]
use anyhow::Result;
#[cfg(test)]
use std::path::Path;

/// Open a test session with full package verification.
#[cfg(test)]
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

/// Open the device with the signed CUDA context from the package.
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

/// Test entry point with full verification and explicit required assets.
#[cfg(test)]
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
