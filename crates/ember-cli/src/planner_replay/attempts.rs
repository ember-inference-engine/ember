//! Match submissions with observations by rank-local attempt, not graph name.
//!
//! A launch is closed by one of two records. An `outcome` carries the observed
//! execution result and its lane rows. A `terminal` carries only the factual
//! disposition of a launched attempt whose custody ended before a read or
//! commit; it is not an outcome, invents no yield and must carry no lane row.
use crate::mtp_cohort::LaneMask;
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

/// Distinguishes a JSON key explicitly set to `null` (`Present(None)`) from a
/// key omitted from the object (`Missing`), avoiding `serde`'s
/// `MissingFieldDeserializer::deserialize_option` returning `Ok(None)`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) enum PresentOption<T> {
    #[default]
    Missing,
    Present(Option<T>),
}

impl<T> PresentOption<T> {
    pub(super) fn into_option(self) -> Option<Option<T>> {
        match self {
            Self::Missing => None,
            Self::Present(v) => Some(v),
        }
    }

    pub(super) fn is_present(&self) -> bool {
        matches!(self, Self::Present(_))
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for PresentOption<T> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Option::<T>::deserialize(deserializer).map(Self::Present)
    }
}

/// Typed launch identity matching the 17 fields verified between `launch` and
/// its closing `outcome` or `terminal` row without allocating a `Value` DOM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct TypedIdentity {
    pub(super) kind: String,
    pub(super) sequence: i64,
    pub(super) decision_id: Option<u64>,
    pub(super) role: Option<String>,
    pub(super) group: Option<u64>,
    pub(super) stage: Option<u64>,
    pub(super) step: Option<u64>,
    pub(super) round: u64,
    pub(super) selected_graph: Option<String>,
    pub(super) executed_graph: Option<String>,
    pub(super) mask: Vec<usize>,
    pub(super) mask_bits: LaneMask,
    pub(super) lengths: Vec<Option<usize>>,
    pub(super) slots: Vec<i64>,
    pub(super) generations: Vec<i64>,
    pub(super) submitted: usize,
    pub(super) build: bool,
}

#[derive(Debug, Deserialize)]
pub(super) struct RawTypedLaunch {
    attempt: u64,
    #[serde(default)]
    queued: bool,
    kind: String,
    sequence: i64,
    #[serde(default)]
    decision_id: PresentOption<u64>,
    #[serde(default)]
    role: PresentOption<String>,
    #[serde(default)]
    group: PresentOption<u64>,
    #[serde(default)]
    stage: PresentOption<u64>,
    #[serde(default)]
    step: PresentOption<u64>,
    round: u64,
    #[serde(default)]
    selected_graph: PresentOption<String>,
    #[serde(default)]
    executed_graph: PresentOption<String>,
    mask: Vec<usize>,
    mask_bits: LaneMask,
    lengths: Vec<Option<usize>>,
    slots: Vec<i64>,
    generations: Vec<i64>,
    submitted: usize,
    build: bool,
}

impl RawTypedLaunch {
    pub(super) fn into_typed(self) -> Option<TypedLaunch> {
        Some(TypedLaunch {
            attempt: self.attempt,
            queued: self.queued,
            identity: TypedIdentity {
                kind: self.kind,
                sequence: self.sequence,
                decision_id: self.decision_id.into_option()?,
                role: self.role.into_option()?,
                group: self.group.into_option()?,
                stage: self.stage.into_option()?,
                step: self.step.into_option()?,
                round: self.round,
                selected_graph: self.selected_graph.into_option()?,
                executed_graph: self.executed_graph.into_option()?,
                mask: self.mask,
                mask_bits: self.mask_bits,
                lengths: self.lengths,
                slots: self.slots,
                generations: self.generations,
                submitted: self.submitted,
                build: self.build,
            },
        })
    }
}

#[derive(Debug)]
pub(super) struct TypedLaunch {
    pub(super) attempt: u64,
    pub(super) queued: bool,
    pub(super) identity: TypedIdentity,
}

#[derive(Debug, Deserialize)]
pub(super) struct RawTypedOutcome {
    attempt: u64,
    #[serde(default)]
    result: String,
    #[serde(default)]
    refusal: Option<String>,
    kind: String,
    sequence: i64,
    #[serde(default)]
    decision_id: PresentOption<u64>,
    #[serde(default)]
    role: PresentOption<String>,
    #[serde(default)]
    group: PresentOption<u64>,
    #[serde(default)]
    stage: PresentOption<u64>,
    #[serde(default)]
    step: PresentOption<u64>,
    round: u64,
    #[serde(default)]
    selected_graph: PresentOption<String>,
    #[serde(default)]
    executed_graph: PresentOption<String>,
    mask: Vec<usize>,
    mask_bits: LaneMask,
    lengths: Vec<Option<usize>>,
    slots: Vec<i64>,
    generations: Vec<i64>,
    submitted: usize,
    build: bool,
}

impl RawTypedOutcome {
    pub(super) fn into_typed(self) -> Option<TypedOutcome> {
        Some(TypedOutcome {
            attempt: self.attempt,
            result: self.result,
            refusal: self.refusal,
            identity: TypedIdentity {
                kind: self.kind,
                sequence: self.sequence,
                decision_id: self.decision_id.into_option()?,
                role: self.role.into_option()?,
                group: self.group.into_option()?,
                stage: self.stage.into_option()?,
                step: self.step.into_option()?,
                round: self.round,
                selected_graph: self.selected_graph.into_option()?,
                executed_graph: self.executed_graph.into_option()?,
                mask: self.mask,
                mask_bits: self.mask_bits,
                lengths: self.lengths,
                slots: self.slots,
                generations: self.generations,
                submitted: self.submitted,
                build: self.build,
            },
        })
    }
}

#[derive(Debug)]
pub(super) struct TypedOutcome {
    pub(super) attempt: u64,
    pub(super) result: String,
    pub(super) refusal: Option<String>,
    pub(super) identity: TypedIdentity,
}

enum OpenLaunch {
    Typed {
        queued: bool,
        identity: TypedIdentity,
    },
    Dynamic(Value),
}

impl OpenLaunch {
    fn is_queued(&self) -> bool {
        match self {
            OpenLaunch::Typed { queued, .. } => *queued,
            OpenLaunch::Dynamic(v) => v["queued"].as_bool() == Some(true),
        }
    }

    fn into_value(self, id: u64) -> Value {
        match self {
            OpenLaunch::Dynamic(v) => v,
            OpenLaunch::Typed { queued, identity } => serde_json::json!({
                "attempt": id,
                "queued": queued,
                "kind": identity.kind,
                "sequence": identity.sequence,
                "decision_id": identity.decision_id,
                "role": identity.role,
                "group": identity.group,
                "stage": identity.stage,
                "step": identity.step,
                "round": identity.round,
                "selected_graph": identity.selected_graph,
                "executed_graph": identity.executed_graph,
                "mask": identity.mask,
                "mask_bits": identity.mask_bits,
                "lengths": identity.lengths,
                "slots": identity.slots,
                "generations": identity.generations,
                "submitted": identity.submitted,
                "build": identity.build,
            }),
        }
    }
}

#[derive(Default)]
pub(super) struct Attempts {
    last: u64,
    open: BTreeMap<u64, OpenLaunch>,
    retired: usize,
}

pub(super) struct Summary {
    pub(super) open: Vec<u64>,
    pub(super) retired: usize,
}

impl Attempts {
    pub(super) fn launch_typed(&mut self, row: TypedLaunch) -> Result<()> {
        let id = row.attempt;
        ensure!(id > self.last, "launch attempt {id} follows {}", self.last);
        self.last = id;
        self.open.insert(
            id,
            OpenLaunch::Typed {
                queued: row.queued,
                identity: row.identity,
            },
        );
        Ok(())
    }

    pub(super) fn outcome_typed(&mut self, row: &TypedOutcome) -> Result<()> {
        let id = row.attempt;
        let launch = self
            .open
            .remove(&id)
            .with_context(|| format!("outcome {id} has no open launch"))?;
        match launch {
            OpenLaunch::Typed { identity, .. } => {
                let obs = &row.identity;
                // Fast direct field comparison without cloning or Value DOMs.
                ensure!(
                    identity.kind == obs.kind,
                    "outcome {id} changed launch kind"
                );
                ensure!(
                    identity.sequence == obs.sequence,
                    "outcome {id} changed launch sequence"
                );
                ensure!(
                    identity.decision_id == obs.decision_id,
                    "outcome {id} changed launch decision_id"
                );
                ensure!(
                    identity.role == obs.role,
                    "outcome {id} changed launch role"
                );
                ensure!(
                    identity.group == obs.group,
                    "outcome {id} changed launch group"
                );
                ensure!(
                    identity.stage == obs.stage,
                    "outcome {id} changed launch stage"
                );
                ensure!(
                    identity.step == obs.step,
                    "outcome {id} changed launch step"
                );
                ensure!(
                    identity.round == obs.round,
                    "outcome {id} changed launch round"
                );
                ensure!(
                    identity.selected_graph == obs.selected_graph,
                    "outcome {id} changed launch selected_graph"
                );
                ensure!(
                    identity.executed_graph == obs.executed_graph,
                    "outcome {id} changed launch executed_graph"
                );
                ensure!(
                    identity.mask == obs.mask,
                    "outcome {id} changed launch mask"
                );
                ensure!(
                    identity.mask_bits == obs.mask_bits,
                    "outcome {id} changed launch mask_bits"
                );
                ensure!(
                    identity.lengths == obs.lengths,
                    "outcome {id} changed launch lengths"
                );
                ensure!(
                    identity.slots == obs.slots,
                    "outcome {id} changed launch slots"
                );
                ensure!(
                    identity.generations == obs.generations,
                    "outcome {id} changed launch generations"
                );
                ensure!(
                    identity.submitted == obs.submitted,
                    "outcome {id} changed launch submitted"
                );
                ensure!(
                    identity.build == obs.build,
                    "outcome {id} changed launch build"
                );
                Ok(())
            }
            OpenLaunch::Dynamic(launch_val) => {
                let outcome_val = OpenLaunch::Typed {
                    queued: false,
                    identity: row.identity.clone(),
                }
                .into_value(id);
                verify_value_keys("outcome", id, &launch_val, &outcome_val)
            }
        }
    }

    pub(super) fn launch(&mut self, data: Value) -> Result<()> {
        let id = data["attempt"].as_u64().context("missing launch attempt")?;
        ensure!(id > self.last, "launch attempt {id} follows {}", self.last);
        self.last = id;
        self.open.insert(id, OpenLaunch::Dynamic(data));
        Ok(())
    }

    pub(super) fn outcome(&mut self, data: &Value) -> Result<()> {
        self.close("outcome", data)
    }

    /// Close a queued launch whose custody ended without a read or commit. The
    /// row is checked as evidence: it names the retired disposition, the launch
    /// identity it belongs to, and no outcome-shaped lane or yield field.
    pub(super) fn terminal(&mut self, data: &Value) -> Result<()> {
        let object = data.as_object().context("terminal data is not an object")?;
        let id = data["attempt"]
            .as_u64()
            .context("missing terminal attempt")?;
        let disposition = data["disposition"]
            .as_str()
            .with_context(|| format!("terminal {id} has no disposition"))?;
        ensure!(
            disposition == "retired",
            "terminal {id} disposition {disposition:?} is not retired"
        );
        let reason = data["reason"]
            .as_str()
            .with_context(|| format!("terminal {id} has no reason"))?;
        ensure!(
            !reason.is_empty()
                && reason
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte == b'_'),
            "terminal {id} reason {reason:?} is not a lowercase token"
        );
        ensure!(
            data["queued"].as_bool() == Some(true),
            "terminal {id} does not close a queued launch"
        );
        for key in [
            "lanes",
            "result",
            "committed",
            "refusal",
            "wall",
            "leader_wall_us",
            "leader_kind",
        ] {
            ensure!(
                !object.contains_key(key),
                "terminal {id} carries outcome field {key}"
            );
        }
        self.close("terminal", data)?;
        self.retired += 1;
        Ok(())
    }

    fn close(&mut self, event: &'static str, data: &Value) -> Result<()> {
        let id = data["attempt"]
            .as_u64()
            .with_context(|| format!("missing {event} attempt"))?;
        let launch = self
            .open
            .remove(&id)
            .with_context(|| format!("{event} {id} has no open launch"))?;
        if event == "terminal" {
            ensure!(
                launch.is_queued(),
                "terminal {id} closes a non-queued launch"
            );
        }
        let launch_val = launch.into_value(id);
        verify_value_keys(event, id, &launch_val, data)
    }

    pub(super) fn finish(self, allow_open: bool) -> Result<Summary> {
        if !allow_open {
            ensure!(
                self.open.is_empty(),
                "sealed ledger has {} launch(es) with no terminal outcome; first attempt {}",
                self.open.len(),
                self.open.first_key_value().unwrap().0
            );
        } else if let Some((id, _)) = self.open.iter().find(|(_, launch)| !launch.is_queued()) {
            anyhow::bail!("non-queued launch {id} has no terminal outcome");
        }
        Ok(Summary {
            open: self.open.into_keys().collect(),
            retired: self.retired,
        })
    }
}

fn verify_value_keys(event: &'static str, id: u64, launch: &Value, data: &Value) -> Result<()> {
    for key in [
        "kind",
        "sequence",
        "decision_id",
        "role",
        "group",
        "stage",
        "step",
        "round",
        "selected_graph",
        "executed_graph",
        "mask",
        "mask_bits",
        "lengths",
        "slots",
        "generations",
        "submitted",
        "build",
    ] {
        let submitted = launch
            .get(key)
            .with_context(|| format!("launch {id} has no {key}"))?;
        ensure!(
            data.get(key) == Some(submitted),
            "{event} {id} changed launch {key}"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn launch_json(attempt: u64, mask: &[usize], mask_bits: Value) -> Value {
        json!({
            "attempt": attempt,
            "queued": false,
            "kind": "spec",
            "sequence": attempt as i64,
            "decision_id": 1u64,
            "role": "primary",
            "group": 0u64,
            "stage": null,
            "step": 1u64,
            "round": 1u64,
            "selected_graph": "speculative512x1",
            "executed_graph": "speculative512x1",
            "mask": mask,
            "mask_bits": mask_bits,
            "lengths": [1],
            "slots": [0],
            "generations": [1],
            "submitted": mask.len(),
            "build": false,
        })
    }

    #[test]
    fn typed_and_dynamic_attempts_accept_legacy_u64_and_512_lane_mask_bits() {
        // Legacy C1-C64 plain u64 wire format round-trips through typed + dynamic paths.
        let low_bits = json!(1u64 | (1u64 << 63));
        let low_launch = launch_json(1, &[0, 63], low_bits.clone());
        let mut low_out = launch_json(1, &[0, 63], low_bits);
        low_out["result"] = json!("success");

        let mut attempts = Attempts::default();
        let typed_l = serde_json::from_value::<RawTypedLaunch>(low_launch.clone())
            .unwrap()
            .into_typed()
            .unwrap();
        let typed_o = serde_json::from_value::<RawTypedOutcome>(low_out.clone())
            .unwrap()
            .into_typed()
            .unwrap();
        assert_eq!(typed_l.identity.mask_bits, 1u64 | (1u64 << 63));
        attempts.launch_typed(typed_l).unwrap();
        attempts.outcome_typed(&typed_o).unwrap();
        attempts.finish(false).unwrap();

        // Wide 512-lane `[u64; 8]` wire format matches in both typed and mixed dynamic paths.
        let wide_bits = json!([1u64, 1u64, 0u64, 0u64, 1u64, 0u64, 0u64, 1u64 << 63]);
        let wide_mask = &[0usize, 64, 256, 511];
        let wide_launch = launch_json(2, wide_mask, wide_bits.clone());
        let mut wide_out = launch_json(2, wide_mask, wide_bits);
        wide_out["result"] = json!("success");

        let mut wide_attempts = Attempts::default();
        let typed_wl = serde_json::from_value::<RawTypedLaunch>(wide_launch.clone())
            .unwrap()
            .into_typed()
            .unwrap();
        let typed_wo = serde_json::from_value::<RawTypedOutcome>(wide_out.clone())
            .unwrap()
            .into_typed()
            .unwrap();
        assert_eq!(
            typed_wl.identity.mask_bits.iter_ones().collect::<Vec<_>>(),
            vec![0, 64, 256, 511]
        );
        wide_attempts.launch_typed(typed_wl).unwrap();
        wide_attempts.outcome_typed(&typed_wo).unwrap();
        wide_attempts.finish(false).unwrap();

        // Dynamic launch closed by typed outcome must also match identical wide mask_bits.
        let mut mixed = Attempts::default();
        mixed.launch(wide_launch.clone()).unwrap();
        mixed.outcome_typed(&typed_wo).unwrap();
        mixed.finish(false).unwrap();

        // Mutating bit 511 -> bit 510 must be rejected.
        let mut tampered_attempts = Attempts::default();
        let typed_wl2 = serde_json::from_value::<RawTypedLaunch>(wide_launch)
            .unwrap()
            .into_typed()
            .unwrap();
        let mut bad_out = wide_out;
        bad_out["mask_bits"] = json!([1u64, 1u64, 0u64, 0u64, 1u64, 0u64, 0u64, 1u64 << 62]);
        let typed_bad = serde_json::from_value::<RawTypedOutcome>(bad_out)
            .unwrap()
            .into_typed()
            .unwrap();
        tampered_attempts.launch_typed(typed_wl2).unwrap();
        let err = tampered_attempts.outcome_typed(&typed_bad).unwrap_err();
        assert!(
            err.to_string().contains("changed launch mask_bits"),
            "unexpected error: {err}"
        );
    }
}
