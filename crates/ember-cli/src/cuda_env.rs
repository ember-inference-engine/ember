//! Pre-`cuInit(0)` CUDA environment defaults for multi-GPU boots (`Refs #2334`).
//!
//! CUDA reads `CUDA_DEVICE_MAX_CONNECTIONS` once during process initialization
//! (default `8`). On multi-GPU SM120 boots, only 8 hardware work queues can
//! alias priority-scheduled captured graphs onto PCIe DMA / copy-engine
//! channels, causing false queue serialization and multi-GPU deadlock hazards
//! (`NVIDIA/hyperflare-inference#961`). Defaulting the connection count to `32`
//! before the earliest `cuInit(0)` — while strictly preserving any explicit
//! operator override — eliminates that aliasing with zero single-GPU impact.

use std::ffi::OsStr;

use crate::Cmd;

/// Environment variable read by the CUDA driver at `cuInit(0)`.
pub(crate) const CUDA_DEVICE_MAX_CONNECTIONS_ENV: &str = "CUDA_DEVICE_MAX_CONNECTIONS";

/// Default `CUDA_DEVICE_MAX_CONNECTIONS` value applied on multi-GPU boots when
/// the operator did not specify one.
pub(crate) const MULTI_GPU_CUDA_DEVICE_MAX_CONNECTIONS: &str = "32";

/// Decide whether Ember should populate `CUDA_DEVICE_MAX_CONNECTIONS` before
/// `cuInit(0)`.
///
/// Returns `Some("32")` only for multi-GPU runs when `existing` is absent or
/// blank. Any non-empty operator-provided value (including non-UTF-8 values)
/// is preserved untouched.
pub(crate) fn resolve_multi_gpu_max_connections(
    multi_gpu: bool,
    existing: Option<&OsStr>,
) -> Option<&'static str> {
    if !multi_gpu {
        return None;
    }
    let has_explicit = match existing {
        None => false,
        Some(value) => match value.to_str() {
            Some(text) => !text.trim().is_empty(),
            None => true,
        },
    };
    if has_explicit {
        None
    } else {
        Some(MULTI_GPU_CUDA_DEVICE_MAX_CONNECTIONS)
    }
}

/// Whether the parsed CLI invocation already names a multi-GPU or multi-rank
/// CUDA execution prior to implicit package discovery.
///
/// Implicit multi-rank `ember serve <pkg>` boots (no `--gpus`, `--gpu`,
/// `--rank`, `--peer`, or launcher env) are handled separately inside
/// `implicit_tp_devices`'s `visible_count` hook immediately after rank-0
/// metadata authenticates `degree > 1` and strictly before `cuInit(0)`.
pub(crate) fn is_multi_gpu_cli(cmd: &Cmd, launcher_ranked: bool) -> bool {
    match cmd {
        Cmd::Serve {
            gpus, rank, peer, ..
        } => {
            gpus.as_deref().is_some_and(|list| {
                crate::serve::parse_gpu_list(list).is_ok_and(|devs| devs.len() > 1)
            }) || rank.is_some()
                || !peer.is_empty()
                || launcher_ranked
        }
        Cmd::DualModeProbe(args) => args.gpus.len() > 1,
        Cmd::Load { rank, .. } | Cmd::Infer { rank, .. } | Cmd::ExecGraph { rank, .. } => {
            rank.is_some() || launcher_ranked
        }
        _ => false,
    }
}

/// Apply the multi-GPU `CUDA_DEVICE_MAX_CONNECTIONS=32` default in the current
/// process environment if eligible and not already set by the operator.
///
/// Must be called while the process is still single-threaded and strictly
/// before the process's first `cuInit(0)`. Returns `true` iff this call wrote
/// the default value.
pub(crate) fn apply_multi_gpu_cuda_connections_default(multi_gpu: bool) -> bool {
    let existing = std::env::var_os(CUDA_DEVICE_MAX_CONNECTIONS_ENV);
    let Some(value) = resolve_multi_gpu_max_connections(multi_gpu, existing.as_deref()) else {
        return false;
    };
    std::env::set_var(CUDA_DEVICE_MAX_CONNECTIONS_ENV, value);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_cli_from;
    use std::ffi::OsString;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvRestore(Option<OsString>);

    impl Drop for EnvRestore {
        fn drop(&mut self) {
            match self.0.take() {
                Some(value) => std::env::set_var(CUDA_DEVICE_MAX_CONNECTIONS_ENV, value),
                None => std::env::remove_var(CUDA_DEVICE_MAX_CONNECTIONS_ENV),
            }
        }
    }

    #[test]
    fn resolves_default_only_for_multi_gpu_when_unset_or_blank() {
        assert_eq!(resolve_multi_gpu_max_connections(false, None), None);
        assert_eq!(
            resolve_multi_gpu_max_connections(false, Some(OsStr::new(""))),
            None
        );
        assert_eq!(
            resolve_multi_gpu_max_connections(false, Some(OsStr::new("8"))),
            None
        );

        assert_eq!(
            resolve_multi_gpu_max_connections(true, None),
            Some(MULTI_GPU_CUDA_DEVICE_MAX_CONNECTIONS)
        );
        assert_eq!(
            resolve_multi_gpu_max_connections(true, Some(OsStr::new(""))),
            Some(MULTI_GPU_CUDA_DEVICE_MAX_CONNECTIONS)
        );
        assert_eq!(
            resolve_multi_gpu_max_connections(true, Some(OsStr::new("   "))),
            Some(MULTI_GPU_CUDA_DEVICE_MAX_CONNECTIONS)
        );

        assert_eq!(
            resolve_multi_gpu_max_connections(true, Some(OsStr::new("8"))),
            None
        );
        assert_eq!(
            resolve_multi_gpu_max_connections(true, Some(OsStr::new("1"))),
            None
        );
        assert_eq!(
            resolve_multi_gpu_max_connections(true, Some(OsStr::new("32"))),
            None
        );
    }

    #[test]
    fn detects_multi_gpu_cli_shapes_and_leaves_single_gpu_and_cpu_commands_off() {
        // Explicit multi-GPU serve shapes.
        for (argv, launcher_ranked) in [
            (&["ember", "serve", "pkg", "--gpus", "0,1,2,3"][..], false),
            (&["ember", "serve", "pkg", "--gpus", "2,3"][..], false),
            (&["ember", "serve", "pkg", "--rank", "0"][..], false),
            (
                &["ember", "serve", "pkg", "--peer", "127.0.0.1:9901"][..],
                false,
            ),
            (&["ember", "serve", "pkg"][..], true),
            (
                &["ember", "dual-mode-probe", "pkg", "--gpus", "0,1,2,3"][..],
                false,
            ),
            (&["ember", "infer", "pkg", "--rank", "1"][..], false),
            (&["ember", "infer", "pkg"][..], true),
            (&["ember", "load", "pkg", "--rank", "0"][..], false),
            (
                &[
                    "ember",
                    "exec-graph",
                    "pkg",
                    "--graph",
                    "decode1",
                    "--rank",
                    "0",
                ][..],
                false,
            ),
        ] {
            let cli = parse_cli_from(argv.iter().copied()).expect("valid multi-GPU CLI");
            assert!(
                is_multi_gpu_cli(&cli.cmd, launcher_ranked),
                "expected multi-GPU detection for argv={argv:?} launcher_ranked={launcher_ranked}"
            );
        }

        // Single-GPU, implicit-discovery (handled via implicit_tp_devices), and CPU-only shapes.
        for (argv, launcher_ranked) in [
            (&["ember", "serve", "pkg"][..], false),
            (&["ember", "serve", "pkg", "--gpu", "0"][..], false),
            (&["ember", "serve", "pkg", "--gpus", "0"][..], false),
            (
                &["ember", "dual-mode-probe", "pkg", "--gpus", "0"][..],
                false,
            ),
            (&["ember", "infer", "pkg"][..], false),
            (&["ember", "load", "pkg"][..], false),
            (&["ember", "inspect", "pkg"][..], true),
            (&["ember", "plan", "pkg", "--rank", "0"][..], true),
        ] {
            let cli = parse_cli_from(argv.iter().copied()).expect("valid non-multi-GPU CLI");
            assert!(
                !is_multi_gpu_cli(&cli.cmd, launcher_ranked),
                "unexpected multi-GPU detection for argv={argv:?} launcher_ranked={launcher_ranked}"
            );
        }
    }

    #[test]
    fn apply_sets_env_when_unset_and_preserves_explicit_override() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = EnvRestore(std::env::var_os(CUDA_DEVICE_MAX_CONNECTIONS_ENV));

        std::env::remove_var(CUDA_DEVICE_MAX_CONNECTIONS_ENV);
        assert!(!apply_multi_gpu_cuda_connections_default(false));
        assert_eq!(std::env::var_os(CUDA_DEVICE_MAX_CONNECTIONS_ENV), None);

        assert!(apply_multi_gpu_cuda_connections_default(true));
        assert_eq!(
            std::env::var_os(CUDA_DEVICE_MAX_CONNECTIONS_ENV),
            Some(OsString::from(MULTI_GPU_CUDA_DEVICE_MAX_CONNECTIONS))
        );

        std::env::set_var(CUDA_DEVICE_MAX_CONNECTIONS_ENV, "8");
        assert!(!apply_multi_gpu_cuda_connections_default(true));
        assert_eq!(
            std::env::var_os(CUDA_DEVICE_MAX_CONNECTIONS_ENV),
            Some(OsString::from("8"))
        );
    }
}
