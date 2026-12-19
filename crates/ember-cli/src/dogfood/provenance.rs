//! Compact per-step speculative and SA-tail token provenance for dogfood
//! failure bundles (`--dogfood-failures` / `--request-log`).
//!
//! Each step records the exact slice `[offset, offset + len)` of
//! `generated_token_ids` partitioned into contiguous `[dspark, sa_tail, target]`
//! sub-ranges, the execution mode (`prefill`, `dense`, `wide_fused`,
//! `wide_split`, `narrow_split`, `cp4_sharded_split`), and whether the lane's
//! incremental DSML sampling mask was active or retired at commit time.
//!
//! When failure capture is disabled (`Serving::capture == None`), lanes never
//! allocate a [`TokenProvenanceLog`], keeping steady-state overhead at zero.

use serde_json::{json, Value};

/// Cap retained per-step entries so a runaway length-capped generation cannot
/// grow per-lane host metadata unboundedly; summary counters remain exact.
pub(crate) const MAX_PROVENANCE_STEPS: usize = 16_384;

/// Execution path that produced a committed token span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProvenanceMode {
    Prefill,
    Dense,
    WideFused,
    WideSplit,
    NarrowSplit,
    Cp4ShardedSplit,
}

impl ProvenanceMode {
    #[inline]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Dense => "dense",
            Self::WideFused => "wide_fused",
            Self::WideSplit => "wide_split",
            Self::NarrowSplit => "narrow_split",
            Self::Cp4ShardedSplit => "cp4_sharded_split",
        }
    }

    #[inline]
    const fn is_speculative(self) -> bool {
        matches!(
            self,
            Self::WideFused | Self::WideSplit | Self::NarrowSplit | Self::Cp4ShardedSplit
        )
    }
}

/// One committed step's attribution over `generated_token_ids[offset..offset + len]`.
///
/// Within the span, published tokens are ordered contiguously as:
/// - `[offset, offset + dspark)`: accepted DSpark drafts,
/// - `[offset + dspark, offset + dspark + sa_tail)`: accepted SA-tail drafts,
/// - `[offset + dspark + sa_tail, offset + len)`: target verifier / bonus /
///   non-speculative sampled tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TokenProvenanceStep {
    pub(crate) offset: u32,
    pub(crate) len: u16,
    pub(crate) mode: ProvenanceMode,
    pub(crate) offered: u16,
    pub(crate) accepted: u16,
    pub(crate) dspark_offered: u16,
    pub(crate) sa_offered: u16,
    pub(crate) dspark: u16,
    pub(crate) sa_tail: u16,
    pub(crate) target: u16,
    pub(crate) mask_active: Option<bool>,
}

/// Parameters describing one speculative commit for [`TokenProvenanceLog::record_mtp`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct MtpStepProvenance<'a> {
    pub(crate) mode: ProvenanceMode,
    pub(crate) start_offset: usize,
    pub(crate) published_len: usize,
    pub(crate) published_usage: &'a [usize],
    pub(crate) offered: usize,
    pub(crate) accepted: usize,
    /// `(dspark_offered, sa_offered)` from [`crate::mtp_serve::sa_tail::SaTailRuntime`],
    /// or `None` when no SA-enabled split round was pending for this lane.
    pub(crate) sa_offers: Option<(usize, usize)>,
    pub(crate) mask_active: Option<bool>,
}

/// Per-lane token provenance log attached to `NativeStream` only when
/// `Serving::capture` is active.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TokenProvenanceLog {
    dsml_mask_present: bool,
    dsml_mask_retired_at_token: Option<u32>,
    omitted_steps: u32,
    steps: Vec<TokenProvenanceStep>,
    // Exact totals even if `steps` hits `MAX_PROVENANCE_STEPS`.
    prefill_tokens: u64,
    dense_tokens: u64,
    dspark_tokens: u64,
    sa_tail_tokens: u64,
    target_tokens: u64,
    sa_draft_rounds: u64,
    sa_drafted_tokens: u64,
    wide_steps: u64,
    narrow_steps: u64,
    cp4_sharded_steps: u64,
}

impl TokenProvenanceLog {
    pub(crate) fn new(dsml_mask_present: bool) -> Self {
        Self {
            dsml_mask_present,
            ..Self::default()
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.steps.is_empty() && self.omitted_steps == 0
    }

    #[cfg(test)]
    pub(crate) fn steps(&self) -> &[TokenProvenanceStep] {
        &self.steps
    }

    fn note_mask_state(&mut self, offset: usize, mask_active: Option<bool>) {
        if let Some(active) = mask_active {
            self.dsml_mask_present = true;
            if !active && self.dsml_mask_retired_at_token.is_none() {
                self.dsml_mask_retired_at_token = Some(u32::try_from(offset).unwrap_or(u32::MAX));
            }
        }
    }

    fn push_step(&mut self, step: TokenProvenanceStep) {
        match step.mode {
            ProvenanceMode::Prefill => {
                self.prefill_tokens = self.prefill_tokens.saturating_add(u64::from(step.len));
            }
            ProvenanceMode::Dense => {
                self.dense_tokens = self.dense_tokens.saturating_add(u64::from(step.len));
            }
            ProvenanceMode::WideFused | ProvenanceMode::WideSplit => {
                self.wide_steps = self.wide_steps.saturating_add(1);
                self.dspark_tokens = self.dspark_tokens.saturating_add(u64::from(step.dspark));
                self.sa_tail_tokens = self.sa_tail_tokens.saturating_add(u64::from(step.sa_tail));
                self.target_tokens = self.target_tokens.saturating_add(u64::from(step.target));
            }
            ProvenanceMode::NarrowSplit => {
                self.narrow_steps = self.narrow_steps.saturating_add(1);
                self.dspark_tokens = self.dspark_tokens.saturating_add(u64::from(step.dspark));
                self.sa_tail_tokens = self.sa_tail_tokens.saturating_add(u64::from(step.sa_tail));
                self.target_tokens = self.target_tokens.saturating_add(u64::from(step.target));
            }
            ProvenanceMode::Cp4ShardedSplit => {
                self.cp4_sharded_steps = self.cp4_sharded_steps.saturating_add(1);
                self.dspark_tokens = self.dspark_tokens.saturating_add(u64::from(step.dspark));
                self.sa_tail_tokens = self.sa_tail_tokens.saturating_add(u64::from(step.sa_tail));
                self.target_tokens = self.target_tokens.saturating_add(u64::from(step.target));
            }
        }
        if step.sa_offered > 0 {
            self.sa_draft_rounds = self.sa_draft_rounds.saturating_add(1);
            self.sa_drafted_tokens = self
                .sa_drafted_tokens
                .saturating_add(u64::from(step.sa_offered));
        }
        if self.steps.len() < MAX_PROVENANCE_STEPS {
            self.steps.push(step);
        } else {
            self.omitted_steps = self.omitted_steps.saturating_add(1);
        }
    }

    /// Record a non-speculative emission (`Prefill` or `Dense`).
    pub(crate) fn record_non_spec(
        &mut self,
        mode: ProvenanceMode,
        start_offset: usize,
        len: usize,
        mask_active: Option<bool>,
    ) {
        if len == 0 {
            return;
        }
        self.note_mask_state(start_offset, mask_active);
        let len_u16 = u16::try_from(len).unwrap_or(u16::MAX);
        self.push_step(TokenProvenanceStep {
            offset: u32::try_from(start_offset).unwrap_or(u32::MAX),
            len: len_u16,
            mode,
            offered: 0,
            accepted: 0,
            dspark_offered: 0,
            sa_offered: 0,
            dspark: 0,
            sa_tail: 0,
            target: len_u16,
            mask_active,
        });
    }

    /// Record one committed speculative round (`WideFused`, `WideSplit`,
    /// `NarrowSplit`, or `Cp4ShardedSplit`), mapping each published token
    /// through `published_usage` to DSpark, SA-tail, or target/bonus.
    pub(crate) fn record_mtp(&mut self, info: MtpStepProvenance<'_>) {
        if info.published_len == 0 {
            return;
        }
        self.note_mask_state(info.start_offset, info.mask_active);

        let (dspark_offered, sa_offered) = match info.sa_offers {
            Some((dspark, sa)) => (dspark, sa),
            None => (info.offered, 0),
        };
        let sa_end = dspark_offered.saturating_add(sa_offered);

        let mut dspark = 0usize;
        let mut sa_tail = 0usize;
        let mut target = 0usize;
        for k in 0..info.published_len {
            let dev_pos = if info.published_usage.is_empty() {
                k
            } else {
                info.published_usage
                    .get(k)
                    .copied()
                    .unwrap_or(k + 1)
                    .saturating_sub(1)
            };
            if dev_pos < info.accepted {
                if sa_offered > 0 && dev_pos >= dspark_offered && dev_pos < sa_end {
                    sa_tail += 1;
                } else {
                    dspark += 1;
                }
            } else {
                target += 1;
            }
        }

        self.push_step(TokenProvenanceStep {
            offset: u32::try_from(info.start_offset).unwrap_or(u32::MAX),
            len: u16::try_from(info.published_len).unwrap_or(u16::MAX),
            mode: info.mode,
            offered: u16::try_from(info.offered).unwrap_or(u16::MAX),
            accepted: u16::try_from(info.accepted).unwrap_or(u16::MAX),
            dspark_offered: u16::try_from(dspark_offered).unwrap_or(u16::MAX),
            sa_offered: u16::try_from(sa_offered).unwrap_or(u16::MAX),
            dspark: u16::try_from(dspark).unwrap_or(u16::MAX),
            sa_tail: u16::try_from(sa_tail).unwrap_or(u16::MAX),
            target: u16::try_from(target).unwrap_or(u16::MAX),
            mask_active: info.mask_active,
        });
    }

    /// Trim recorded spans past `keep_len` when host-stop truncation clips
    /// `live.out` to `keep_len`.
    pub(crate) fn truncate(&mut self, keep_len: usize) {
        let keep_u32 = u32::try_from(keep_len).unwrap_or(u32::MAX);
        while let Some(&last) = self.steps.last() {
            let end = last.offset.saturating_add(u32::from(last.len));
            if end <= keep_u32 {
                break;
            }
            if last.offset >= keep_u32 {
                let removed = self.steps.pop().expect("non-empty steps");
                self.subtract_step_tokens(
                    removed.mode,
                    removed.len,
                    removed.dspark,
                    removed.sa_tail,
                    removed.target,
                );
            } else {
                let new_len = (keep_u32 - last.offset) as u16;
                let cut = last.len.saturating_sub(new_len);
                let step = self.steps.last_mut().expect("non-empty steps");
                let mut rem = cut;
                let cut_target = rem.min(step.target);
                step.target -= cut_target;
                rem -= cut_target;
                let cut_sa = rem.min(step.sa_tail);
                step.sa_tail -= cut_sa;
                rem -= cut_sa;
                let cut_dspark = rem.min(step.dspark);
                step.dspark -= cut_dspark;
                step.len = new_len;
                let mode = step.mode;
                self.subtract_step_tokens(mode, cut, cut_dspark, cut_sa, cut_target);
                break;
            }
        }
    }

    fn subtract_step_tokens(
        &mut self,
        mode: ProvenanceMode,
        len: u16,
        dspark: u16,
        sa_tail: u16,
        target: u16,
    ) {
        match mode {
            ProvenanceMode::Prefill => {
                self.prefill_tokens = self.prefill_tokens.saturating_sub(u64::from(len));
            }
            ProvenanceMode::Dense => {
                self.dense_tokens = self.dense_tokens.saturating_sub(u64::from(len));
            }
            ProvenanceMode::WideFused
            | ProvenanceMode::WideSplit
            | ProvenanceMode::NarrowSplit
            | ProvenanceMode::Cp4ShardedSplit => {
                self.dspark_tokens = self.dspark_tokens.saturating_sub(u64::from(dspark));
                self.sa_tail_tokens = self.sa_tail_tokens.saturating_sub(u64::from(sa_tail));
                self.target_tokens = self.target_tokens.saturating_sub(u64::from(target));
            }
        }
    }

    /// Serialize summary counters and per-step spans for `source.token_provenance`
    /// in a dogfood failure bundle.
    pub(crate) fn to_json(&self, generated_tokens: usize) -> Value {
        let total_tokens = self
            .prefill_tokens
            .saturating_add(self.dense_tokens)
            .saturating_add(self.dspark_tokens)
            .saturating_add(self.sa_tail_tokens)
            .saturating_add(self.target_tokens);
        let steps: Vec<Value> = self
            .steps
            .iter()
            .map(|s| {
                if s.mode.is_speculative() {
                    json!({
                        "offset": s.offset,
                        "len": s.len,
                        "mode": s.mode.as_str(),
                        "mask_active": s.mask_active,
                        "offered": s.offered,
                        "accepted": s.accepted,
                        "dspark_offered": s.dspark_offered,
                        "sa_offered": s.sa_offered,
                        "dspark": s.dspark,
                        "sa_tail": s.sa_tail,
                        "target": s.target,
                    })
                } else {
                    json!({
                        "offset": s.offset,
                        "len": s.len,
                        "mode": s.mode.as_str(),
                        "mask_active": s.mask_active,
                    })
                }
            })
            .collect();
        json!({
            "summary": {
                "total_tokens": total_tokens,
                "generated_tokens": generated_tokens,
                "prefill_tokens": self.prefill_tokens,
                "dense_tokens": self.dense_tokens,
                "dspark_tokens": self.dspark_tokens,
                "sa_tail_tokens": self.sa_tail_tokens,
                "target_tokens": self.target_tokens,
                "sa_draft_rounds": self.sa_draft_rounds,
                "sa_drafted_tokens": self.sa_drafted_tokens,
                "sa_accepted_tokens": self.sa_tail_tokens,
                "wide_steps": self.wide_steps,
                "narrow_steps": self.narrow_steps,
                "cp4_sharded_steps": self.cp4_sharded_steps,
                "dsml_mask_present": self.dsml_mask_present,
                "dsml_mask_retired_at_token": self.dsml_mask_retired_at_token,
                "omitted_steps": self.omitted_steps,
            },
            "steps": steps,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attributes_prefill_wide_sa_narrow_and_cp4_spans_precisely() {
        let mut log = TokenProvenanceLog::new(true);
        // Token 0 from prefill.
        log.record_non_spec(ProvenanceMode::Prefill, 0, 1, Some(true));
        // Wide split + SA round: 5 DSpark offered, 4 SA offered; 7 accepted + 1 target = 8 tokens.
        log.record_mtp(MtpStepProvenance {
            mode: ProvenanceMode::WideSplit,
            start_offset: 1,
            published_len: 8,
            published_usage: &[],
            offered: 9,
            accepted: 7,
            sa_offers: Some((5, 4)),
            mask_active: Some(true),
        });
        // Narrow split round where DSML mask retired before commit: 5 DSpark + 3 SA all accepted + bonus.
        log.record_mtp(MtpStepProvenance {
            mode: ProvenanceMode::NarrowSplit,
            start_offset: 9,
            published_len: 9,
            published_usage: &[],
            offered: 8,
            accepted: 8,
            sa_offers: Some((5, 3)),
            mask_active: Some(false),
        });
        // CP4 sharded-KV split round with no SA offers.
        log.record_mtp(MtpStepProvenance {
            mode: ProvenanceMode::Cp4ShardedSplit,
            start_offset: 18,
            published_len: 4,
            published_usage: &[],
            offered: 5,
            accepted: 3,
            sa_offers: None,
            mask_active: Some(false),
        });

        let val = log.to_json(22);
        let summary = &val["summary"];
        assert_eq!(summary["total_tokens"], 22);
        assert_eq!(summary["generated_tokens"], 22);
        assert_eq!(summary["prefill_tokens"], 1);
        assert_eq!(summary["dense_tokens"], 0);
        assert_eq!(summary["dspark_tokens"], 5 + 5 + 3);
        assert_eq!(summary["sa_tail_tokens"], 2 + 3);
        assert_eq!(summary["sa_accepted_tokens"], 5);
        assert_eq!(summary["target_tokens"], 1 + 1 + 1);
        assert_eq!(summary["sa_draft_rounds"], 2);
        assert_eq!(summary["sa_drafted_tokens"], 4 + 3);
        assert_eq!(summary["wide_steps"], 1);
        assert_eq!(summary["narrow_steps"], 1);
        assert_eq!(summary["cp4_sharded_steps"], 1);
        assert_eq!(summary["dsml_mask_present"], true);
        assert_eq!(summary["dsml_mask_retired_at_token"], 9);

        let steps = val["steps"].as_array().expect("steps array");
        assert_eq!(steps.len(), 4);
        assert_eq!(steps[1]["offset"], 1);
        assert_eq!(steps[1]["dspark"], 5);
        assert_eq!(steps[1]["sa_tail"], 2);
        assert_eq!(steps[1]["target"], 1);
        assert_eq!(steps[2]["mode"], "narrow_split");
        assert_eq!(steps[2]["mask_active"], false);
        assert_eq!(steps[3]["mode"], "cp4_sharded_split");
    }

    #[test]
    fn maps_suppressed_eos_via_published_usage_and_truncates_on_host_stop() {
        let mut log = TokenProvenanceLog::new(true);
        // Raw device positions 0..=7: pos 0..5 DSpark, pos 5..7 SA, pos 7 target.
        // Suppose pos 2 was a suppressed EOS, so published_usage = [1, 2, 4, 5, 6, 7, 8]
        // (7 published tokens: 4 DSpark, 2 SA, 1 target).
        log.record_mtp(MtpStepProvenance {
            mode: ProvenanceMode::WideSplit,
            start_offset: 0,
            published_len: 7,
            published_usage: &[1, 2, 4, 5, 6, 7, 8],
            offered: 7,
            accepted: 7,
            sa_offers: Some((5, 2)),
            mask_active: Some(true),
        });
        assert_eq!(log.steps()[0].dspark, 4);
        assert_eq!(log.steps()[0].sa_tail, 2);
        assert_eq!(log.steps()[0].target, 1);

        // Host stop truncates output to 5 tokens -> drops 1 target + 1 SA token.
        log.truncate(5);
        assert_eq!(log.steps()[0].len, 5);
        assert_eq!(log.steps()[0].dspark, 4);
        assert_eq!(log.steps()[0].sa_tail, 1);
        assert_eq!(log.steps()[0].target, 0);
        let val = log.to_json(5);
        assert_eq!(val["summary"]["total_tokens"], 5);
        assert_eq!(val["summary"]["dspark_tokens"], 4);
        assert_eq!(val["summary"]["sa_tail_tokens"], 1);
        assert_eq!(val["summary"]["target_tokens"], 0);
    }
}
