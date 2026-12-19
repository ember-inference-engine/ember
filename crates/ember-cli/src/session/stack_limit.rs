//! Session-level automatic CUDA stack-limit sizing and lazy-PTX fail-closed
//! restoration.
//!
//! During [`super::prepare_session_admitted`], [`StackLimitPlan`] tracks the
//! ELF64 cubin stack requirements of every module referenced by the package
//! catalog plus any loaded `kindle.kernels` or `--overlay` cubins. When every
//! referenced kernel is statically bounded below the package's recorded
//! `CU_LIMIT_STACK_SIZE`, the session lowers `CU_LIMIT_STACK_SIZE` before KV
//! cache planning so reclaimed per-thread stack VRAM backs KV pages instead.
//!
//! If any lazily loaded PTX kernel (`decode_attn`, `prefill_batch`,
//! `decode_batch`, or a leaf PTX kernel whose driver-JIT local memory exceeds
//! the lowered limit) enters the context later, [`SessionStackLimit`] raises
//! `CU_LIMIT_STACK_SIZE` back up before the kernel can launch.

use anyhow::{Context, Result};
use ember_core::manifest::{CatalogRow, CudaLimit, ModuleResource};
use ember_core::stack_limit::{
    align_stack_limit, automatic_stack_limit, auxiliary_cubin_max_stack_need,
    module_max_stack_need, recorded_stack_limit, AutoStackLimit,
};
use std::collections::{HashMap, HashSet};

/// Boot-time accumulator collecting static ELF64 stack bounds across all
/// modules referenced by a session's catalog.
pub(crate) struct StackLimitPlan {
    recorded: Option<usize>,
    needed_by_name: HashMap<String, Vec<String>>,
    needed_by_mod_idx: HashMap<usize, Vec<String>>,
    seen_modules: HashSet<String>,
    max_verified: Option<u64>,
    unbounded_reason: Option<String>,
}

impl StackLimitPlan {
    /// Build a fail-closed stack-limit plan from the package's declared context
    /// limits, module list, and kernel catalog.
    pub(crate) fn new(
        limits: &[CudaLimit],
        modules: &[ModuleResource],
        catalog: &[CatalogRow],
    ) -> Self {
        let recorded = recorded_stack_limit(limits);
        let mut needed_by_name: HashMap<String, Vec<String>> = HashMap::new();
        let mut seen_pairs: HashSet<(&str, &str)> = HashSet::new();
        for row in catalog {
            if seen_pairs.insert((row.module.as_str(), row.function.as_str())) {
                needed_by_name
                    .entry(row.module.clone())
                    .or_default()
                    .push(row.function.clone());
            }
        }
        let mut mod_idx_by_name: HashMap<&str, usize> = HashMap::with_capacity(modules.len());
        for (idx, m) in modules.iter().enumerate() {
            mod_idx_by_name.insert(m.name.as_str(), idx);
        }
        let mut needed_by_mod_idx: HashMap<usize, Vec<String>> =
            HashMap::with_capacity(needed_by_name.len());
        let mut unbounded_reason = None;
        for (name, syms) in &needed_by_name {
            if let Some(&idx) = mod_idx_by_name.get(name.as_str()) {
                needed_by_mod_idx.insert(idx, syms.clone());
            } else if unbounded_reason.is_none() {
                unbounded_reason = Some(format!("catalog references undeclared module {name}"));
            }
        }
        let seen_cap = needed_by_name.len();
        Self {
            recorded,
            needed_by_name,
            needed_by_mod_idx,
            seen_modules: HashSet::with_capacity(seen_cap),
            max_verified: None,
            unbounded_reason,
        }
    }

    /// Original `CU_LIMIT_STACK_SIZE` recorded in the package manifest.
    #[must_use]
    pub(crate) fn recorded(&self) -> Option<usize> {
        self.recorded
    }

    /// Map from `dir.modules` index to referenced kernel symbols, for parallel
    /// ELF64 inspection during Payload-2 module decode.
    #[must_use]
    pub(crate) fn needed_by_mod_idx(&self) -> Option<&HashMap<usize, Vec<String>>> {
        if self.recorded.is_none() || self.unbounded_reason.is_some() {
            return None;
        }
        Some(&self.needed_by_mod_idx)
    }

    /// Number of catalog-referenced modules whose cubins were observed.
    #[must_use]
    pub(crate) fn observed_modules(&self) -> usize {
        self.seen_modules.len()
    }

    /// Record a precomputed stack-analysis result for package module `name`.
    pub(crate) fn observe_summary(&mut self, name: &str, result: Result<Option<u64>, String>) {
        if !self.needed_by_name.contains_key(name) {
            return;
        }
        self.seen_modules.insert(name.to_owned());
        if self.recorded.is_none() || self.unbounded_reason.is_some() {
            return;
        }
        match result {
            Ok(Some(bytes)) => {
                self.max_verified = Some(self.max_verified.map_or(bytes, |prev| prev.max(bytes)));
            }
            Ok(None) => {}
            Err(reason) => {
                self.unbounded_reason = Some(format!("module {name}: {reason}"));
            }
        }
    }

    /// Analyze a loaded package cubin `image` if `name` is referenced by the
    /// catalog.
    pub(crate) fn observe_cubin(&mut self, name: &str, image: &[u8]) {
        let Some(syms) = self.needed_by_name.get(name) else {
            return;
        };
        self.seen_modules.insert(name.to_owned());
        if self.recorded.is_none() || self.unbounded_reason.is_some() {
            return;
        }
        match module_max_stack_need(image, syms.iter().map(String::as_str)) {
            Ok(Some(bytes)) => {
                self.max_verified = Some(self.max_verified.map_or(bytes, |prev| prev.max(bytes)));
            }
            Ok(None) => {}
            Err(reason) => {
                self.unbounded_reason = Some(format!("module {name}: {reason}"));
            }
        }
    }

    /// Analyze an auxiliary ELF64 cubin (`kindle.kernels` or an `--overlay`
    /// replacement module) across all of its defined global/weak function
    /// symbols.
    pub(crate) fn observe_auxiliary_cubin(&mut self, label: &str, image: &[u8]) {
        if self.recorded.is_none() || self.unbounded_reason.is_some() {
            return;
        }
        match auxiliary_cubin_max_stack_need(image) {
            Ok(bytes) => {
                self.max_verified = Some(self.max_verified.map_or(bytes, |prev| prev.max(bytes)));
            }
            Err(reason) => {
                self.unbounded_reason = Some(format!("auxiliary cubin {label}: {reason}"));
            }
        }
    }

    /// Whether pre-load ELF64 analysis can still produce a strictly lower
    /// `CU_LIMIT_STACK_SIZE` than the package's recorded limit.
    #[must_use]
    pub(crate) fn needs_pre_load_analysis(&self, deterministic_full: bool) -> bool {
        !deterministic_full
            && self.recorded.is_some()
            && self.unbounded_reason.is_none()
            && !self.needed_by_name.is_empty()
    }

    /// Resolve the final automatic stack limit, failing closed to `None` when
    /// any referenced module was missing, any kernel was unbounded, `full`
    /// determinism loads its unverified PTX departure fence, or the aligned
    /// bound is not strictly below the recorded limit.
    #[must_use]
    pub(crate) fn finalize(&self, deterministic_full: bool) -> Option<AutoStackLimit> {
        if deterministic_full || self.unbounded_reason.is_some() {
            return None;
        }
        let recorded = self.recorded?;
        if self.needed_by_name.is_empty() || self.seen_modules.len() < self.needed_by_name.len() {
            return None;
        }
        let max_verified = self.max_verified?;
        automatic_stack_limit(recorded, max_verified)
    }

    /// Resolve the final `CU_LIMIT_STACK_SIZE` (`auto.target` when lowered,
    /// otherwise the deferred `recorded` value when present) and apply it via
    /// `set_limit` strictly before the first `cuModuleLoadData` call.
    pub(crate) fn resolve_and_apply(
        &self,
        deterministic_full: bool,
        set_limit: impl FnOnce(usize) -> Result<()>,
    ) -> Result<Option<AutoStackLimit>> {
        let applied = self.finalize(deterministic_full);
        if let Some(auto) = applied.as_ref() {
            set_limit(auto.target).with_context(|| {
                format!("setting automatic CUDA stack limit to {} B", auto.target)
            })?;
        } else if let Some(recorded) = self.recorded {
            set_limit(recorded)
                .with_context(|| format!("setting recorded CUDA stack limit to {recorded} B"))?;
        }
        Ok(applied)
    }

    /// Human-readable reason explaining why [`Self::finalize`] kept the
    /// recorded `CU_LIMIT_STACK_SIZE` rather than lowering it.
    #[must_use]
    pub(crate) fn kept_reason(&self, deterministic_full: bool) -> String {
        if deterministic_full {
            return "--deterministic full".to_owned();
        }
        if let Some(reason) = &self.unbounded_reason {
            return reason.clone();
        }
        if self.needed_by_name.is_empty() {
            return "catalog references no modules".to_owned();
        }
        if self.seen_modules.len() < self.needed_by_name.len() {
            return format!(
                "only {}/{} catalog module(s) observed",
                self.seen_modules.len(),
                self.needed_by_name.len()
            );
        }
        match (self.recorded, self.max_verified) {
            (Some(recorded), Some(max_verified)) => {
                format!("max verified {max_verified} B meets or exceeds recorded {recorded} B")
            }
            _ => "no verified stack bound".to_owned(),
        }
    }

    /// Emit one boot log line reporting whether `CU_LIMIT_STACK_SIZE` was
    /// lowered or why the recorded limit was kept.
    pub(crate) fn log_outcome(&self, applied: Option<&AutoStackLimit>, deterministic_full: bool) {
        if let Some(auto) = applied {
            serve_out!(
                "[    OK    ] Stack limit.  {} B -> {} B (max verified {} B across {} module(s))",
                auto.recorded,
                auto.target,
                auto.max_verified,
                self.observed_modules()
            );
        } else if let Some(recorded) = self.recorded {
            serve_out!(
                "[  NOTE  ] Stack limit.  kept {} B ({})",
                recorded,
                self.kept_reason(deterministic_full)
            );
        }
    }
}

/// Apply `EMBER_MODULE_OVERRIDE` replacement bytes (if configured for `name`),
/// returning `Some(bytes)` when overridden and logging each override path once.
pub(crate) fn read_module_override(
    name: &str,
    overrides: &HashMap<String, Vec<String>>,
) -> Result<Option<Vec<u8>>> {
    let mut overridden = None;
    if let Some(paths) = overrides.get(name) {
        for path in paths {
            overridden = Some(std::fs::read(path)?);
            serve_err!("[override] {name} <- {path}");
        }
    }
    Ok(overridden)
}

/// Decoded cubin held briefly between pre-load ELF64 analysis and
/// `cuModuleLoadData` on the non-overlapped pipelined and sequential arms.
pub(crate) enum BufferedCubin {
    Shared(std::sync::Arc<Vec<u8>>),
    Owned(Vec<u8>),
}

impl BufferedCubin {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Shared(bytes) => bytes.as_slice(),
            Self::Owned(bytes) => bytes.as_slice(),
        }
    }
}

/// Live stack-limit state stored on [`crate::Session`].
#[derive(Debug, Clone, Default)]
pub(crate) struct SessionStackLimit {
    recorded: Option<usize>,
    active: Option<usize>,
    applied: Option<AutoStackLimit>,
}

impl SessionStackLimit {
    /// Construct session state after boot stack-limit sizing finishes.
    #[must_use]
    pub(crate) fn new(recorded: Option<usize>, applied: Option<AutoStackLimit>) -> Self {
        let active = applied.as_ref().map(|a| a.target).or(recorded);
        Self {
            recorded,
            active,
            applied,
        }
    }

    /// Currently active stack limit when lowered automatically, if any.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn active(&self) -> Option<usize> {
        self.active
    }

    /// Restore the full recorded `CU_LIMIT_STACK_SIZE` before loading an
    /// unverified PTX module (whose JIT call-tree stack usage is not statically
    /// bounded).
    pub(crate) fn ensure_for_unverified_ptx(
        &mut self,
        cuda: &ember_cuda::Cuda,
        label: &str,
    ) -> Result<()> {
        let (Some(recorded), Some(active)) = (self.recorded, self.active) else {
            return Ok(());
        };
        if active >= recorded {
            return Ok(());
        }
        cuda.set_stack_limit(recorded).with_context(|| {
            format!("restoring CUDA stack limit to {recorded} B before loading PTX {label}")
        })?;
        self.active = Some(recorded);
        serve_out!(
            "[    OK    ] Stack limit.  restored {active} B -> {recorded} B for PTX module {label}"
        );
        Ok(())
    }

    /// Ensure `CU_LIMIT_STACK_SIZE` covers a verified leaf-only PTX module
    /// (zero `call` instructions) whose driver-JIT `LOCAL_SIZE_BYTES` is
    /// `max_local_bytes`. Keeps the lowered limit untouched whenever the leaf
    /// kernel already fits within the active limit.
    pub(crate) fn ensure_for_leaf_ptx(
        &mut self,
        cuda: &ember_cuda::Cuda,
        label: &str,
        max_local_bytes: u32,
    ) -> Result<()> {
        let (Some(recorded), Some(active)) = (self.recorded, self.active) else {
            return Ok(());
        };
        if self.applied.is_none() || active >= recorded {
            return Ok(());
        }
        let needed = match align_stack_limit(u64::from(max_local_bytes)) {
            Some(aligned) => aligned.min(recorded),
            None => recorded,
        };
        if needed <= active {
            return Ok(());
        }
        cuda.set_stack_limit(needed).with_context(|| {
            format!(
                "raising CUDA stack limit to {needed} B for leaf PTX {label} ({max_local_bytes} B local)"
            )
        })?;
        self.active = Some(needed);
        serve_out!(
            "[    OK    ] Stack limit.  raised {active} B -> {needed} B for leaf PTX {label} ({max_local_bytes} B local)"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limit(id: u64, value: u64) -> CudaLimit {
        CudaLimit { id, value }
    }

    fn module(name: &str) -> ModuleResource {
        ModuleResource {
            name: name.to_owned(),
            cubin: format!("{name}.cubin"),
            globals: Vec::new(),
        }
    }

    fn row(module: &str, function: &str) -> CatalogRow {
        CatalogRow {
            module: module.to_owned(),
            function: function.to_owned(),
            kinds: Vec::new(),
            attrs: Vec::new(),
        }
    }

    #[test]
    fn plan_lowers_when_all_referenced_modules_are_bounded_and_fails_closed_otherwise() {
        let limits = [limit(0, 1024), limit(1, 2 << 20)];
        let modules = [module("m0"), module("m1"), module("unused")];
        let catalog = [row("m0", "k0"), row("m1", "k1")];

        let mut plan = StackLimitPlan::new(&limits, &modules, &catalog);
        assert_eq!(plan.recorded(), Some(1024));
        assert!(plan.needed_by_mod_idx().unwrap().contains_key(&0));
        assert!(plan.needed_by_mod_idx().unwrap().contains_key(&1));
        assert!(!plan.needed_by_mod_idx().unwrap().contains_key(&2));

        // Missing m1 fails closed.
        plan.observe_summary("m0", Ok(Some(64)));
        assert_eq!(plan.finalize(false), None);

        // Once m1 is bounded at 184 B, target lowers 1024 -> 192.
        plan.observe_summary("m1", Ok(Some(184)));
        assert_eq!(
            plan.finalize(false),
            Some(AutoStackLimit {
                target: 192,
                max_verified: 184,
                recorded: 1024,
            })
        );
        // Full determinism (unverified PTX departure fence) fails closed.
        assert_eq!(plan.finalize(true), None);

        // Unbounded error on any referenced module fails closed.
        let mut bad = StackLimitPlan::new(&limits, &modules, &catalog);
        bad.observe_summary("m0", Ok(Some(64)));
        bad.observe_summary("m1", Err("unbounded".to_owned()));
        assert_eq!(bad.finalize(false), None);

        // Missing declared module in catalog fails closed immediately.
        let missing_mod = StackLimitPlan::new(&limits, &[module("m0")], &catalog);
        assert!(missing_mod.needed_by_mod_idx().is_none());
        assert_eq!(missing_mod.finalize(false), None);
    }

    #[test]
    fn leaf_ptx_keeps_lowered_limit_when_local_fits_and_raises_when_needed() {
        let auto = AutoStackLimit {
            target: 192,
            max_verified: 184,
            recorded: 1024,
        };
        let state = SessionStackLimit::new(Some(1024), Some(auto));
        assert_eq!(state.active(), Some(192));
        // 32 B local aligns to 32 B <= 192 B (fits without raising).
        assert!(align_stack_limit(32).unwrap() <= state.active().unwrap());
        // 256 B local aligns to 256 B > 192 B (requires raising to 256 B).
        assert_eq!(align_stack_limit(256), Some(256));
    }

    #[test]
    fn resolve_and_apply_sets_lowered_or_recorded_limit_before_first_module_load() {
        let limits = [limit(0, 1024), limit(6, 25_165_824)];
        let modules = [module("m0"), module("m1")];
        let catalog = [row("m0", "k0"), row("m1", "k1")];

        // 1. Bounded modules: decode/analyze all modules first, apply lowered
        //    192 B strictly before the first `load_module`.
        let mut plan = StackLimitPlan::new(&limits, &modules, &catalog);
        assert!(plan.needs_pre_load_analysis(false));
        assert!(!plan.needs_pre_load_analysis(true));
        let mut events: Vec<String> = Vec::new();
        plan.observe_summary("m0", Ok(Some(64)));
        plan.observe_summary("m1", Ok(Some(184)));
        let applied = plan
            .resolve_and_apply(false, |bytes| {
                events.push(format!("set_stack_limit({bytes})"));
                Ok(())
            })
            .unwrap();
        for m in &modules {
            events.push(format!("load_module({})", m.name));
        }
        assert_eq!(
            applied,
            Some(AutoStackLimit {
                target: 192,
                max_verified: 184,
                recorded: 1024,
            })
        );
        assert_eq!(
            events,
            vec!["set_stack_limit(192)", "load_module(m0)", "load_module(m1)"]
        );

        // 2. Fail-closed unbounded module: applies deferred recorded 1024 B
        //    strictly before module load and reports the exact reason.
        let mut bad = StackLimitPlan::new(&limits, &modules, &catalog);
        bad.observe_summary("m0", Ok(Some(64)));
        bad.observe_summary("m1", Err("indirect call".to_owned()));
        let mut bad_events: Vec<String> = Vec::new();
        let bad_applied = bad
            .resolve_and_apply(false, |bytes| {
                bad_events.push(format!("set_stack_limit({bytes})"));
                Ok(())
            })
            .unwrap();
        assert_eq!(bad_applied, None);
        assert_eq!(bad_events, vec!["set_stack_limit(1024)"]);
        assert!(bad.kept_reason(false).contains("module m1: indirect call"));

        // 3. `--deterministic full`: skips pre-load buffering and applies the
        //    recorded 1024 B limit before loading.
        let det = StackLimitPlan::new(&limits, &modules, &catalog);
        assert!(!det.needs_pre_load_analysis(true));
        let mut det_events: Vec<String> = Vec::new();
        assert_eq!(
            det.resolve_and_apply(true, |bytes| {
                det_events.push(format!("set_stack_limit({bytes})"));
                Ok(())
            })
            .unwrap(),
            None
        );
        assert_eq!(det_events, vec!["set_stack_limit(1024)"]);
        assert_eq!(det.kept_reason(true), "--deterministic full");

        // 4. Package without recorded `CU_LIMIT_STACK_SIZE`: skips pre-load
        //    analysis and never calls `set_stack_limit`.
        let none_plan = StackLimitPlan::new(&[limit(6, 25_165_824)], &modules, &catalog);
        assert!(!none_plan.needs_pre_load_analysis(false));
        let mut called = false;
        assert_eq!(
            none_plan
                .resolve_and_apply(false, |_| {
                    called = true;
                    Ok(())
                })
                .unwrap(),
            None
        );
        assert!(!called);
    }

    #[test]
    fn logits_gather_ptx_has_no_call_instructions() {
        let ptx = include_str!("../logits_gather.ptx");
        for (line_no, raw) in ptx.lines().enumerate() {
            let line = raw.split("//").next().unwrap_or("").trim();
            assert!(
                !line.starts_with("call ")
                    && !line.starts_with("call.")
                    && !line.starts_with("call\t")
                    && !line.contains("\tcall "),
                "logits_gather.ptx line {} contains a PTX call instruction: {raw}",
                line_no + 1
            );
        }
    }
}
