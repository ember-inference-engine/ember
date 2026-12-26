//! Narrow-split child `CUgraph` template retention for parent graph-pair
//! composition (`B7-60`).
//!
//! Only `narrow-packed-proposal*` and `narrow-packed-verify*` graphs retain
//! their raw `CUgraph` template into [`ember_cuda::Cuda::graph_pair_note_template`],
//! and only when speculative-twin template retention (`retain_template`),
//! capture, and profiler-safe mode are all inactive.

use super::graph::BuiltCudaGraph;
use super::Session;

/// Whether `name` is a narrow two-phase split speculative graph
/// (`narrow-packed-proposal*` or `narrow-packed-verify*`) eligible for
/// child-graph parent composition.
#[must_use]
pub(crate) fn is_narrow_pair_graph_name(name: &str) -> bool {
    ember_core::is_narrow_graph_name(name)
        && ember_core::mtp::SplitSpecGraph::from_name(
            ember_core::strip_logical_decode_graph_prefix(name),
        )
        .is_some()
}

/// Attempt to transfer sole ownership of `built.graph` into `s.cuda`'s
/// narrow-pair template registry for `exec`.
///
/// Returns `true` iff `s.cuda` took ownership (caller must then suppress both
/// `kept_template` return and `cuGraphDestroy`).
pub(crate) fn maybe_retain_pair_template(s: &Session, exec: u64, built: &BuiltCudaGraph) -> bool {
    if !is_narrow_pair_graph_name(&built.name)
        || built.keep_graph
        || s.capture.is_some()
        || ember_cuda::profiler_safe_enabled()
    {
        return false;
    }
    s.cuda.graph_pair_note_template(
        exec,
        built.graph,
        built.peer_bind,
        built.all_binds_built,
        built.flags,
    )
}

/// Retain `(graph, flags)` on a worker-instantiated artifact when `name` is a
/// narrow split pair graph, otherwise invoke `destroy(graph)` immediately.
pub(crate) fn take_or_destroy_worker_template(
    name: &str,
    graph: u64,
    flags: Option<u64>,
    destroy: impl FnOnce(u64),
) -> Option<(u64, Option<u64>)> {
    if is_narrow_pair_graph_name(name) {
        Some((graph, flags))
    } else {
        destroy(graph);
        None
    }
}

/// Finalize a raw `CUgraph` template carried out of a parallel worker's
/// `PrebuiltArtifact::Instantiated`: register it into `s.cuda`'s narrow-pair
/// template registry when eligible, or destroy it (via `destroyer` when
/// available and not profiler-safe, else synchronously) so zero templates leak.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_instantiated_pair_template(
    s: &Session,
    exec: u64,
    name: &str,
    graph: u64,
    peer_bind: bool,
    all_binds_built: bool,
    flags: Option<u64>,
    retain_template: bool,
    destroyer: Option<&super::graph_parallel::AsyncGraphDestroyer>,
) {
    if !retain_template
        && is_narrow_pair_graph_name(name)
        && s.capture.is_none()
        && !ember_cuda::profiler_safe_enabled()
        && s.cuda
            .graph_pair_note_template(exec, graph, peer_bind, all_binds_built, flags)
    {
        return;
    }
    if s.capture.is_some() {
        return;
    }
    if !ember_cuda::profiler_safe_enabled() {
        if let Some(d) = destroyer {
            if d.destroy(graph) {
                return;
            }
        }
    }
    let _ = s.cuda.graph_destroy(graph);
}

#[cfg(test)]
mod tests {
    use super::is_narrow_pair_graph_name;

    #[test]
    fn narrow_pair_name_classifier_matches_only_narrow_split_phases() {
        assert!(is_narrow_pair_graph_name(
            "narrow-packed-proposal1x8-drafts7"
        ));
        assert!(is_narrow_pair_graph_name(
            "narrow-packed-proposal24x8-drafts7"
        ));
        assert!(is_narrow_pair_graph_name(
            "narrow-packed-verify1x8-drafts7-tokens8"
        ));
        assert!(is_narrow_pair_graph_name(
            "narrow-packed-verify4x8-drafts7-tokens32"
        ));

        // Wide split graphs, non-split narrow graphs, prefill, and maintenance
        // graphs must never retain pair templates.
        assert!(!is_narrow_pair_graph_name("packed-proposal4x8-drafts7"));
        assert!(!is_narrow_pair_graph_name(
            "packed-verify4x8-drafts7-tokens32"
        ));
        assert!(!is_narrow_pair_graph_name("narrow-decode1"));
        assert!(!is_narrow_pair_graph_name(
            "narrow-packed-speculative1x8-drafts7-tokens8"
        ));
        assert!(!is_narrow_pair_graph_name("prefill512"));
        assert!(!is_narrow_pair_graph_name("init"));
        assert!(!is_narrow_pair_graph_name(""));
    }
}
