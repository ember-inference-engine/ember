//! Child-graph parent composition (`cuGraphAddChildGraphNode`) and template
//! cache lifecycle for chained narrow-split graph pairs (`B7-60`).
//!
//! `GraphPairRegistry` is pure Rust and compiles under both `feature = "cuda"`
//! and CPU-only test builds so cache ownership, equal-flags gating, stream
//! keying, child-exec eviction, and context-drop cleanup are verified
//! deterministically without a GPU.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
#[cfg(feature = "cuda")]
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TemplateEntry {
    pub(crate) graph: u64,
    pub(crate) peer_bind: bool,
    pub(crate) all_binds_built: bool,
    pub(crate) flags: Option<u64>,
}

#[derive(Default)]
pub(crate) struct GraphPairRegistry {
    /// Retained raw `CUgraph` templates keyed by `(cuda.instance_id, child_exec)`.
    templates: HashMap<(u64, u64), TemplateEntry>,
    /// Cached parent `CUgraphExec` keyed by `(cuda.instance_id, first_exec, second_exec, stream)`.
    parents: HashMap<(u64, u64, u64, u64), u64>,
    /// Pairs whose build/instantiate/upload failed on this stream so subsequent
    /// rounds skip retrying a driver-refused build without destroying reusable
    /// child templates shared across verifier rungs.
    failed_pairs: HashSet<(u64, u64, u64, u64)>,
}

impl GraphPairRegistry {
    pub(crate) fn note_template(
        &mut self,
        instance_id: u64,
        exec: u64,
        graph: u64,
        peer_bind: bool,
        all_binds_built: bool,
        flags: Option<u64>,
    ) -> bool {
        if instance_id == 0 || exec == 0 || graph == 0 {
            return false;
        }
        match self.templates.entry((instance_id, exec)) {
            Entry::Vacant(slot) => {
                slot.insert(TemplateEntry {
                    graph,
                    peer_bind,
                    all_binds_built,
                    flags,
                });
                true
            }
            Entry::Occupied(_) => false,
        }
    }

    pub(crate) fn lookup_parent(
        &self,
        instance_id: u64,
        first_exec: u64,
        second_exec: u64,
        stream: u64,
    ) -> Option<u64> {
        self.parents
            .get(&(instance_id, first_exec, second_exec, stream))
            .copied()
    }

    pub(crate) fn has_parent_for_other_stream(
        &self,
        instance_id: u64,
        first_exec: u64,
        second_exec: u64,
        stream: u64,
    ) -> bool {
        self.parents.keys().any(|&(id, f, s, st)| {
            id == instance_id && f == first_exec && s == second_exec && st != stream
        })
    }

    /// Look up both child templates for a pair build without removing them iff:
    /// - `first_exec != second_exec`,
    /// - this `(instance_id, first_exec, second_exec, stream)` has not already
    ///   failed a build,
    /// - no parent already exists for this pair on another stream,
    /// - both child templates are present for `instance_id`, and
    /// - both carry identical instantiate `flags`.
    ///
    /// Keeps both templates owned by `self.templates` because
    /// `cuGraphAddChildGraphNode` clones each child graph into the parent,
    /// allowing one `proposal_B` template to fuse across multiple
    /// `verify_{B,Pk}` rungs until `evict_child` / `destroy_context`.
    pub(crate) fn lookup_pair_templates(
        &self,
        instance_id: u64,
        first_exec: u64,
        second_exec: u64,
        stream: u64,
    ) -> Option<(TemplateEntry, TemplateEntry)> {
        if first_exec == second_exec
            || self
                .failed_pairs
                .contains(&(instance_id, first_exec, second_exec, stream))
            || self.has_parent_for_other_stream(instance_id, first_exec, second_exec, stream)
        {
            return None;
        }
        let first = *self.templates.get(&(instance_id, first_exec))?;
        let second = *self.templates.get(&(instance_id, second_exec))?;
        if first.flags != second.flags {
            return None;
        }
        Some((first, second))
    }

    pub(crate) fn note_failed_pair(
        &mut self,
        instance_id: u64,
        first_exec: u64,
        second_exec: u64,
        stream: u64,
    ) {
        self.failed_pairs
            .insert((instance_id, first_exec, second_exec, stream));
    }

    pub(crate) fn insert_parent(
        &mut self,
        instance_id: u64,
        first_exec: u64,
        second_exec: u64,
        stream: u64,
        parent_exec: u64,
    ) {
        self.parents
            .insert((instance_id, first_exec, second_exec, stream), parent_exec);
    }

    /// Evict `child_exec`'s retained template (if any) and every cached parent
    /// referencing `child_exec` in `instance_id`. Returns handles to destroy
    /// outside the mutex: `(removed_template_graph, removed_parent_execs)`.
    pub(crate) fn evict_child_handles(
        &mut self,
        instance_id: u64,
        child_exec: u64,
    ) -> (Option<u64>, Vec<u64>) {
        let removed_graph = self
            .templates
            .remove(&(instance_id, child_exec))
            .map(|entry| entry.graph);
        let mut removed_parents = Vec::new();
        self.parents.retain(|&(id, first, second, _), &mut parent| {
            if id == instance_id && (first == child_exec || second == child_exec) {
                removed_parents.push(parent);
                false
            } else {
                true
            }
        });
        self.failed_pairs.retain(|&(id, first, second, _)| {
            !(id == instance_id && (first == child_exec || second == child_exec))
        });
        (removed_graph, removed_parents)
    }

    /// Drain all templates and parent executables belonging to `instance_id`
    /// before its `CUcontext` is destroyed.
    pub(crate) fn destroy_context_handles(&mut self, instance_id: u64) -> (Vec<u64>, Vec<u64>) {
        let mut removed_graphs = Vec::new();
        self.templates.retain(|&(id, _), entry| {
            if id == instance_id {
                removed_graphs.push(entry.graph);
                false
            } else {
                true
            }
        });
        let mut removed_parents = Vec::new();
        self.parents.retain(|&(id, _, _, _), &mut parent| {
            if id == instance_id {
                removed_parents.push(parent);
                false
            } else {
                true
            }
        });
        self.failed_pairs.retain(|&(id, _, _, _)| id != instance_id);
        (removed_graphs, removed_parents)
    }
}

#[cfg(feature = "cuda")]
fn registry() -> &'static Mutex<GraphPairRegistry> {
    static REGISTRY: OnceLock<Mutex<GraphPairRegistry>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(GraphPairRegistry::default()))
}

#[cfg(feature = "cuda")]
mod cuda_ops {
    use super::super::{check, graph_exec_destroy_raw, graph_instantiate_with_flags_raw, Cuda};
    use super::*;
    use cudarc::driver::sys;

    struct RawGraphGuard(u64);

    impl Drop for RawGraphGuard {
        fn drop(&mut self) {
            if self.0 != 0 {
                // SAFETY: `self.0` is a `CUgraph` owned exclusively by this
                // guard and not yet destroyed.
                unsafe {
                    let _ = sys::cuGraphDestroy(self.0 as sys::CUgraph);
                }
            }
        }
    }

    struct RawExecGuard(u64);

    impl Drop for RawExecGuard {
        fn drop(&mut self) {
            if self.0 != 0 {
                let _ = graph_exec_destroy_raw(self.0);
            }
        }
    }

    impl Cuda {
        /// Retain a child `CUgraph` template for subsequent narrow-pair parent
        /// composition (`B7-60`).
        ///
        /// Returns `true` iff this registry took sole ownership of `graph`
        /// (caller must then suppress its own `cuGraphDestroy`). Returns
        /// `false` under capture, profiler-safe mode, invalid handles, or
        /// duplicate registration.
        pub fn graph_pair_note_template(
            &self,
            exec: u64,
            graph: u64,
            peer_bind: bool,
            all_binds_built: bool,
            flags: Option<u64>,
        ) -> bool {
            if self.capture.is_some() || crate::profiler_safe_enabled() {
                return false;
            }
            registry()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .note_template(
                    self.instance_id,
                    exec,
                    graph,
                    peer_bind,
                    all_binds_built,
                    flags,
                )
        }

        /// Return (or lazily compose, instantiate, and stream-upload) a single
        /// parent `CUgraphExec` containing `first_exec` followed by
        /// `second_exec` via `cuGraphAddChildGraphNode`.
        ///
        /// Cache key is `(self.instance_id, first_exec, second_exec, stream)`.
        /// Any build/instantiate/upload refusal cleans up all temporary handles
        /// and returns `Ok(None)` before any gate entry so the caller falls
        /// back cleanly to `[first_exec, second_exec]` at Entry 2.
        pub fn graph_pair_exec(
            &self,
            first_exec: u64,
            second_exec: u64,
            stream: u64,
            launch_label: &str,
        ) -> anyhow::Result<Option<u64>> {
            if self.capture.is_some() || crate::profiler_safe_enabled() {
                return Ok(None);
            }
            let pair = {
                let reg = registry().lock().unwrap_or_else(|e| e.into_inner());
                if let Some(parent) =
                    reg.lookup_parent(self.instance_id, first_exec, second_exec, stream)
                {
                    return Ok(Some(parent));
                }
                reg.lookup_pair_templates(self.instance_id, first_exec, second_exec, stream)
            };
            let Some((first, second)) = pair else {
                return Ok(None);
            };
            // `cuGraphAddChildGraphNode` clones both child `CUgraph`s into
            // `parent_graph`, leaving `first.graph` and `second.graph` owned by
            // `self.templates` for reuse across other verifier rungs until
            // `evict_child` / `destroy_context`.

            let build = (|| -> anyhow::Result<u64> {
                let mut parent_graph: sys::CUgraph = std::ptr::null_mut();
                // SAFETY: `&mut parent_graph` is a live output slot; flags=0.
                unsafe {
                    check("cuGraphCreate", sys::cuGraphCreate(&mut parent_graph, 0))?;
                }
                let _parent_graph_guard = RawGraphGuard(parent_graph as u64);

                let mut first_node: sys::CUgraphNode = std::ptr::null_mut();
                // SAFETY: `parent_graph` and `first.graph` are live `CUgraph`
                // handles owned by this rank; 0 dependencies passes null/0.
                unsafe {
                    check(
                        "cuGraphAddChildGraphNode(proposal)",
                        sys::cuGraphAddChildGraphNode(
                            &mut first_node,
                            parent_graph,
                            std::ptr::null(),
                            0,
                            first.graph as sys::CUgraph,
                        ),
                    )?;
                }

                let mut second_node: sys::CUgraphNode = std::ptr::null_mut();
                // SAFETY: `parent_graph`, `first_node`, and `second.graph` are
                // live handles in this context; `&first_node` has length 1 so
                // proposal strictly precedes verify.
                unsafe {
                    check(
                        "cuGraphAddChildGraphNode(verify)",
                        sys::cuGraphAddChildGraphNode(
                            &mut second_node,
                            parent_graph,
                            &first_node,
                            1,
                            second.graph as sys::CUgraph,
                        ),
                    )?;
                }

                let inst_flags = match first.flags {
                    Some(flags) => flags,
                    None => crate::launch_flags()?.graph_instantiate_flags(),
                };
                let parent_exec =
                    graph_instantiate_with_flags_raw(parent_graph as u64, inst_flags)?;
                let mut exec_guard = RawExecGuard(parent_exec);
                self.graph_upload_async(parent_exec, stream)?;
                exec_guard.0 = 0;
                Ok(parent_exec)
            })();

            let Ok(parent_exec) = build else {
                registry()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .note_failed_pair(self.instance_id, first_exec, second_exec, stream);
                return Ok(None);
            };

            let peer_union = first.peer_bind || second.peer_bind;
            let complete_union = first.all_binds_built && second.all_binds_built;
            self.register_copy_graph(parent_exec, launch_label, peer_union, complete_union);
            registry()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert_parent(
                    self.instance_id,
                    first_exec,
                    second_exec,
                    stream,
                    parent_exec,
                );
            Ok(Some(parent_exec))
        }
    }

    /// Evict a child executable's retained template and destroy any cached
    /// parent executables referencing it. Returns destroyed parent handles so
    /// the caller can drop them from `CopyOrder`.
    pub(crate) fn evict_child(instance_id: u64, child_exec: u64) -> Vec<u64> {
        let (removed_graph, removed_parents) = registry()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .evict_child_handles(instance_id, child_exec);
        for &parent_exec in &removed_parents {
            let _ = graph_exec_destroy_raw(parent_exec);
        }
        if let Some(graph) = removed_graph {
            // SAFETY: `graph` was uniquely owned by the registry and just removed.
            unsafe {
                let _ = sys::cuGraphDestroy(graph as sys::CUgraph);
            }
        }
        removed_parents
    }

    /// Destroy all retained templates and parent executables belonging to
    /// `instance_id` before `cuCtxDestroy_v2`.
    pub(crate) fn destroy_context(instance_id: u64) {
        let (removed_graphs, removed_parents) = registry()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .destroy_context_handles(instance_id);
        for parent_exec in removed_parents {
            let _ = graph_exec_destroy_raw(parent_exec);
        }
        for graph in removed_graphs {
            // SAFETY: `graph` was uniquely owned by the registry and just removed.
            unsafe {
                let _ = sys::cuGraphDestroy(graph as sys::CUgraph);
            }
        }
    }
}

#[cfg(feature = "cuda")]
pub(crate) use cuda_ops::{destroy_context, evict_child};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_enforces_template_presence_equal_flags_and_stream_key() {
        let mut reg = GraphPairRegistry::default();
        // Zero handles are refused.
        assert!(!reg.note_template(0, 10, 100, false, true, Some(0)));
        assert!(!reg.note_template(1, 0, 100, false, true, Some(0)));
        assert!(!reg.note_template(1, 10, 0, false, true, Some(0)));

        // Missing second template returns None and leaves first intact.
        assert!(reg.note_template(1, 10, 100, true, true, Some(0x1)));
        assert!(!reg.note_template(1, 10, 999, false, false, Some(0x1)));
        assert!(reg.lookup_pair_templates(1, 10, 20, 77).is_none());

        // Mismatched instantiate flags return None without destroying templates.
        assert!(reg.note_template(1, 20, 200, false, true, Some(0x8)));
        assert!(reg.lookup_pair_templates(1, 10, 20, 77).is_none());

        // Matching flags (with a third child exec) yield both templates non-destructively.
        assert!(reg.note_template(1, 30, 300, false, false, Some(0x1)));
        let (t1, t2) = reg
            .lookup_pair_templates(1, 10, 30, 77)
            .expect("matching flags must yield both templates");
        assert_eq!(t1.graph, 100);
        assert_eq!(t2.graph, 300);
        assert!(t1.peer_bind || t2.peer_bind);
        assert!(!(t1.all_binds_built && t2.all_binds_built));

        // Cache hit on exact `(instance_id, first, second, stream)`, miss on
        // different stream or different context `instance_id`.
        reg.insert_parent(1, 10, 30, 77, 7000);
        assert_eq!(reg.lookup_parent(1, 10, 30, 77), Some(7000));
        assert_eq!(reg.lookup_parent(1, 10, 30, 88), None);
        assert!(reg.has_parent_for_other_stream(1, 10, 30, 88));
        assert_eq!(reg.lookup_parent(2, 10, 30, 77), None);

        // Stream mismatch refuses duplicate build even though templates remain cached.
        assert!(reg.lookup_pair_templates(1, 10, 30, 88).is_none());
    }

    #[test]
    fn registry_reuses_proposal_template_across_verifier_rungs_and_failed_builds() {
        let mut reg = GraphPairRegistry::default();
        // One proposal (10) shared across three verifier rungs (20, 30, 40).
        assert!(reg.note_template(1, 10, 100, true, true, Some(0x1)));
        assert!(reg.note_template(1, 20, 200, false, true, Some(0x1)));
        assert!(reg.note_template(1, 30, 300, false, true, Some(0x1)));
        assert!(reg.note_template(1, 40, 400, false, true, Some(0x1)));

        // Building (10, 20) keeps template 10 alive for (10, 30).
        let (p1, v1) = reg
            .lookup_pair_templates(1, 10, 20, 77)
            .expect("first verifier rung must resolve");
        assert_eq!((p1.graph, v1.graph), (100, 200));
        reg.insert_parent(1, 10, 20, 77, 7020);

        let (p2, v2) = reg
            .lookup_pair_templates(1, 10, 30, 77)
            .expect("second verifier rung must reuse proposal template");
        assert_eq!((p2.graph, v2.graph), (100, 300));

        // A failed build for (10, 30) suppresses retries of (10, 30) without
        // blocking (10, 40) from reusing proposal template 10.
        reg.note_failed_pair(1, 10, 30, 77);
        assert!(reg.lookup_pair_templates(1, 10, 30, 77).is_none());
        let (p3, v3) = reg
            .lookup_pair_templates(1, 10, 40, 77)
            .expect("third verifier rung must remain fusible after sibling failure");
        assert_eq!((p3.graph, v3.graph), (100, 400));
        reg.insert_parent(1, 10, 40, 77, 7040);

        // Evicting child 30 removes its template and clears its failed_pairs
        // entry while preserving proposal 10 and sibling parents.
        let (removed_g, removed_p) = reg.evict_child_handles(1, 30);
        assert_eq!(removed_g, Some(300));
        assert!(removed_p.is_empty());
        assert!(reg.note_template(1, 30, 301, false, true, Some(0x1)));
        assert_eq!(
            reg.lookup_pair_templates(1, 10, 30, 77)
                .map(|(a, b)| (a.graph, b.graph)),
            Some((100, 301))
        );

        // Context drop drains all remaining templates, parents, and failed pairs.
        reg.note_failed_pair(1, 10, 30, 77);
        let (mut g, mut p) = reg.destroy_context_handles(1);
        g.sort_unstable();
        p.sort_unstable();
        assert_eq!(g, vec![100, 200, 301, 400]);
        assert_eq!(p, vec![7020, 7040]);
        assert!(reg.failed_pairs.is_empty());
    }

    #[test]
    fn registry_child_eviction_and_context_drop_isolate_instance_ids() {
        let mut reg = GraphPairRegistry::default();
        assert!(reg.note_template(1, 10, 100, false, true, None));
        assert!(reg.note_template(1, 20, 200, false, true, None));
        assert!(reg.note_template(2, 10, 9100, false, true, None));
        reg.insert_parent(1, 10, 20, 50, 5000);
        reg.insert_parent(1, 20, 30, 50, 5001);
        reg.insert_parent(2, 10, 20, 50, 9500);

        // Evicting child 20 in instance 1 removes its template and both parents
        // referencing it, leaving instance 1's child 10 template and all of
        // instance 2 untouched.
        let (removed_g, mut removed_p) = reg.evict_child_handles(1, 20);
        removed_p.sort_unstable();
        assert_eq!(removed_g, Some(200));
        assert_eq!(removed_p, vec![5000, 5001]);
        assert_eq!(reg.lookup_parent(1, 10, 20, 50), None);
        assert_eq!(reg.lookup_parent(2, 10, 20, 50), Some(9500));

        // Destroying instance 1 drains only instance 1's remaining template.
        let (g1, p1) = reg.destroy_context_handles(1);
        assert_eq!(g1, vec![100]);
        assert!(p1.is_empty());

        // Instance 2 survives intact until its own context drop.
        assert_eq!(reg.lookup_parent(2, 10, 20, 50), Some(9500));
        let (g2, p2) = reg.destroy_context_handles(2);
        assert_eq!(g2, vec![9100]);
        assert_eq!(p2, vec![9500]);
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cpu_stubs_compile_and_fail_closed_cleanly() {
        let cuda = crate::imp::stub_cuda();
        assert!(!cuda.graph_pair_note_template(1, 2, false, true, None));
        assert_eq!(
            cuda.graph_pair_exec(1, 2, 3, "narrow-packed-verify1x8-drafts7-tokens8")
                .unwrap(),
            None
        );
        let ord_before = cuda.next_gate_ordinal();
        cuda.graph_launch_gate_placeholder(
            1,
            3,
            "narrow-packed-proposal1x8-drafts7",
            crate::BatchFingerprint::unshaped(),
        )
        .unwrap();
        assert_eq!(cuda.next_gate_ordinal(), ord_before + 1);
        let mut submitted = 99usize;
        assert!(cuda
            .graph_launch_pair_observed(
                &[1, 2],
                3,
                "narrow-packed-verify1x8-drafts7-tokens8",
                crate::BatchFingerprint::unshaped(),
                None,
                None,
                &mut submitted,
            )
            .is_err());
        assert_eq!(submitted, 0);
    }
}
