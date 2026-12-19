//! Zero-live DP4-EP4 split speculative execution (`packed-proposal*` ->
//! midpoint agreement -> `packed-verify*`) without a redundant midpoint
//! `cuStreamSynchronize`.
//!
//! On DP4-EP4 waves with idle ranks (notably 3 of 4 ranks on every C1 decode
//! step, plus skewed partial waves and drain tails), a zero-live rank submits
//! an empty `DpEpSplitMidpointBid::idle` that has zero dependence on Phase 1's
//! GPU output. Previously, `launch_dp_ep_zero_live` called
//! `stage_dp_ep_zero_live(&proposal.name)`, which forced a full
//! `cuStreamSynchronize` on every idle rank after `packed-proposal` before
//! entering `world.dp_ep_split.agree` or `LaunchGate(packed-verify)`:
//! - When DP-EP midpoint depth selection is active (`c64split` default), the
//!   midpoint barrier waited on `max(wake_r0, wake_r1, wake_r2, wake_r3)`
//!   instead of only the active rank(s).
//! - When midpoint selection is off (deterministic or single-verifier batch),
//!   idle ranks' midpoint `cuStreamSynchronize` stalled active ranks' chained `packed-verify` (`#1873`) at `LaunchGate`.
//!
//! Chaining Phase 1 and Phase 2 on `self.stream` for zero-live ranks:
//! 1. Neutralizes padded target mask rows (`packed_grammar_mask`, read only by
//!    `packed-verify`) before launching `packed-proposal` (no-op once resident
//!    `AllOnes`).
//! 2. Stages the zero-live frame once and launches `packed-proposal` without
//!    syncing `self.stream`.
//! 3. Immediately enters `dp_ep_zero_live_midpoint_verify` while
//!    `packed-proposal` executes on the GPU, then enqueues the agreed
//!    `packed-verify` in strict FIFO stream order on `self.stream` behind
//!    `packed-proposal`.
//! 4. Retains the staged `PageableUploadOwner` and any Phase-1 Engram ticket
//!    until one trailing `stream_sync` proves both phases finished (or drains
//!    / retains them under `#563` on every error exit).

use super::mtp::wave_upload::PageableUploadOwner;
use super::shutdown;
use super::Serving;
use anyhow::Result;

/// Fail-closed eligibility gate for chaining Phase 1 (`packed-proposal`) and
/// Phase 2 (`packed-verify`) on a zero-live DP-EP participant without a
/// midpoint `cuStreamSynchronize`.
///
/// Mirrors `split_chain_decision` (`#1873`): disables chaining when capture is
/// armed or when both Phase 1 and any eligible Phase-2 verifier consume Engram
/// mailbox frames simultaneously on the same sequence.
#[must_use]
pub(super) fn zero_live_split_can_chain(
    capture_active: bool,
    prop_engram: bool,
    any_verify_engram: bool,
) -> bool {
    !(capture_active || prop_engram && any_verify_engram)
}

/// Driver seam for [`run_zero_live_split_chained`], implemented by production
/// [`Serving::launch_dp_ep_zero_live_split`] and by deterministic CPU call-order
/// and `#563` fault-injection tests.
pub(super) trait ZeroLiveSplitChainOps {
    type StagedUpload;
    type EngramTicket;

    fn neutralize_masks(&mut self) -> Result<()>;
    fn stage_proposal(&mut self) -> Result<Self::StagedUpload>;
    fn ensure_built(&mut self, graph: &str) -> Result<u64>;
    fn launch_proposal(&mut self, exec: u64) -> Result<Self::EngramTicket>;
    fn enqueue_host_return_shadow(&mut self) -> bool;
    fn finish_host_return_shadow(&mut self);
    fn resolve_verify(&mut self) -> Result<String>;
    fn launch_verify(&mut self, exec: u64, verify_name: &str) -> Result<Self::EngramTicket>;
    fn settle_pre_launch_error(&mut self, staged: Self::StagedUpload);
    fn drain_failed_proposal(
        &mut self,
        staged: Self::StagedUpload,
        prop_ticket: Self::EngramTicket,
    );
    fn sync_verify_and_settle(
        &mut self,
        staged: Self::StagedUpload,
        prop_ticket: Self::EngramTicket,
        verify_ticket: Self::EngramTicket,
    ) -> Result<()>;
}

/// Execute zero-live Phase 1 (`packed-proposal`), midpoint agreement (if
/// enabled), and Phase 2 (`packed-verify`) on one stream with a single
/// trailing `stream_sync`.
pub(super) fn run_zero_live_split_chained<O: ZeroLiveSplitChainOps>(
    ops: &mut O,
    proposal_name: &str,
) -> Result<()> {
    ops.neutralize_masks()?;
    let staged = ops.stage_proposal()?;
    let prop_exec = match ops.ensure_built(proposal_name) {
        Ok(exec) => exec,
        Err(err) => {
            ops.settle_pre_launch_error(staged);
            return Err(err);
        }
    };
    let prop_ticket = match ops.launch_proposal(prop_exec) {
        Ok(ticket) => ticket,
        Err(err) => {
            ops.settle_pre_launch_error(staged);
            return Err(err);
        }
    };
    let host_return_shadow = ops.enqueue_host_return_shadow();
    let verify_name = match ops.resolve_verify() {
        Ok(name) => name,
        Err(err) => {
            ops.drain_failed_proposal(staged, prop_ticket);
            if host_return_shadow {
                ops.finish_host_return_shadow();
            }
            return Err(err);
        }
    };
    let verify_exec = match ops.ensure_built(&verify_name) {
        Ok(exec) => exec,
        Err(err) => {
            ops.drain_failed_proposal(staged, prop_ticket);
            if host_return_shadow {
                ops.finish_host_return_shadow();
            }
            return Err(err);
        }
    };
    let verify_ticket = match ops.launch_verify(verify_exec, &verify_name) {
        Ok(ticket) => ticket,
        Err(err) => {
            ops.drain_failed_proposal(staged, prop_ticket);
            if host_return_shadow {
                ops.finish_host_return_shadow();
            }
            return Err(err);
        }
    };
    let res = ops.sync_verify_and_settle(staged, prop_ticket, verify_ticket);
    if host_return_shadow {
        ops.finish_host_return_shadow();
    }
    res
}

impl Serving {
    /// Execute a zero-live DP-EP split round (`packed-proposal*` + agreed
    /// `packed-verify*`), chaining both phases on `self.stream` without a
    /// midpoint `cuStreamSynchronize` whenever capture is off and at most one
    /// phase consumes Engram rows.
    ///
    /// When `bypass_midpoint` is `true`, pre-Phase-1 host rung pruning already
    /// fixed `graph` across all `W` ranks (`kept_len == 1`), so this rank skips
    /// `world.dp_ep_split.agree` completely and chains `proposal` -> `graph`.
    pub(in crate::serve) fn launch_dp_ep_zero_live_split_with(
        &mut self,
        graph: &str,
        bypass_midpoint: bool,
    ) -> Result<()> {
        let proposal = self.dp_ep_paired_proposal(graph)?.clone();
        #[cfg(test)]
        if self.s.session.is_none() {
            self.stage_dp_ep_zero_live(&proposal.name)?;
            let verify_name = if bypass_midpoint {
                graph.to_string()
            } else {
                self.dp_ep_zero_live_midpoint_verify(&proposal, graph)?
            };
            return self.launch_staged_dp_ep_zero_live(&verify_name, false, self.submission);
        }

        let prop_engram = self.engram_full() && self.engram_consumes(&proposal.name);
        let any_verify_engram = if !prop_engram {
            false
        } else if bypass_midpoint {
            self.engram_consumes(graph)
        } else if let Some(cat) = self.mtp_catalog.as_ref() {
            if let Some(fallback) = cat.split_verifiers().iter().find(|v| v.name == graph) {
                if let Some(verifiers) =
                    self.dp_ep_split_midpoint_verifiers(cat, &proposal, fallback.graph.packed)
                {
                    verifiers.iter().any(|v| self.engram_consumes(&v.name))
                } else {
                    self.engram_consumes(graph)
                }
            } else {
                self.engram_consumes(graph)
            }
        } else {
            self.engram_consumes(graph)
        };

        if !zero_live_split_can_chain(self.s.capture.is_some(), prop_engram, any_verify_engram) {
            self.stage_dp_ep_zero_live(&proposal.name)?;
            if self.s.session.is_some() {
                let rows = proposal.graph.batch;
                if let Some(masks) = self.packed_masks.as_mut() {
                    masks.neutralize_rows(&self.s, self.stream, rows)?;
                }
            }
            let verify_name = if bypass_midpoint {
                graph.to_string()
            } else {
                self.dp_ep_zero_live_midpoint_verify(&proposal, graph)?
            };
            return self.launch_staged_dp_ep_zero_live(&verify_name, false, self.submission);
        }

        struct LiveZeroLiveSplitOps<'a> {
            serving: &'a mut Serving,
            proposal: &'a crate::mtp_serve::NamedSpecGraph,
            fallback_graph: &'a str,
            bypass_midpoint: bool,
            prop_engram: bool,
            seq: i64,
            enqueued_any: bool,
        }

        impl ZeroLiveSplitChainOps for LiveZeroLiveSplitOps<'_> {
            type StagedUpload = PageableUploadOwner;
            type EngramTicket = Option<crate::engram_delivery::EngramTicketGuard>;

            fn neutralize_masks(&mut self) -> Result<()> {
                if self.serving.s.session.is_some() {
                    let rows = self.proposal.graph.batch;
                    if let Some(masks) = self.serving.packed_masks.as_mut() {
                        masks.neutralize_rows(&self.serving.s, self.serving.stream, rows)?;
                    }
                }
                Ok(())
            }

            fn stage_proposal(&mut self) -> Result<Self::StagedUpload> {
                let (seq, _lane, staged, enqueued_any) = self
                    .serving
                    .prepare_dp_ep_zero_live_stage(&self.proposal.name)?;
                self.seq = seq;
                self.enqueued_any = enqueued_any;
                Ok(staged)
            }

            fn ensure_built(&mut self, graph: &str) -> Result<u64> {
                self.serving.ensure_built(graph, false, None, None)
            }

            fn launch_proposal(&mut self, exec: u64) -> Result<Self::EngramTicket> {
                let engram_tokens = if self.prop_engram {
                    self.serving.engram_rows_for(&self.proposal.name)?
                } else {
                    0
                };
                self.serving.launch_with_engram(
                    exec,
                    &self.proposal.name,
                    self.seq,
                    engram_tokens,
                    0,
                )
            }

            fn enqueue_host_return_shadow(&mut self) -> bool {
                self.serving.enqueue_host_return_shadow_uncredited()
            }

            fn finish_host_return_shadow(&mut self) {
                self.serving.finish_host_return_shadow();
            }

            fn resolve_verify(&mut self) -> Result<String> {
                if self.bypass_midpoint {
                    return Ok(self.fallback_graph.to_string());
                }
                self.serving
                    .dp_ep_zero_live_midpoint_verify(self.proposal, self.fallback_graph)
            }

            fn launch_verify(
                &mut self,
                exec: u64,
                verify_name: &str,
            ) -> Result<Self::EngramTicket> {
                let verify_engram =
                    if self.serving.engram_full() && self.serving.engram_consumes(verify_name) {
                        self.serving.engram_rows_for(verify_name)?
                    } else {
                        0
                    };
                // When Phase 2 consumes no Engram rows, call `launch` directly
                // so a Phase-2 launch failure cannot call `delivery.abort()`
                // while Phase 1's armed Engram proposal is still running on
                // `self.stream` (`drain_failed_proposal` syncs Phase 1 first).
                if verify_engram == 0 {
                    self.serving.launch(exec, verify_name).map(|()| None)
                } else {
                    self.serving
                        .launch_with_engram(exec, verify_name, self.seq, verify_engram, 0)
                }
            }

            fn settle_pre_launch_error(&mut self, mut staged: Self::StagedUpload) {
                self.serving
                    .settle_abandoned_prefill_upload(&mut staged, self.enqueued_any);
            }

            fn drain_failed_proposal(
                &mut self,
                mut staged: Self::StagedUpload,
                prop_ticket: Self::EngramTicket,
            ) {
                let drained = !shutdown::requested()
                    && self
                        .serving
                        .sync_stream_watched(
                            "dp-ep zero-live split proposal error drain",
                            super::stall::RoundShape::default(),
                        )
                        .is_ok();
                if drained {
                    staged.mark_drained();
                    self.serving.prefill_upload.synced();
                    if prop_ticket.is_some() {
                        let _ = self.serving.finish_engram_after(Ok(()));
                    }
                }
                self.serving.wave_resident.invalidate();
                // When `!drained`, `staged` keeps `is_enqueued() == true` (so
                // `Drop` leaks its pageable buffer per `#563`),
                // `prefill_upload.unsynced` stays armed, and `prop_ticket`'s
                // stop-aware `Drop` handles abort safely.
                drop(prop_ticket);
            }

            fn sync_verify_and_settle(
                &mut self,
                mut staged: Self::StagedUpload,
                prop_ticket: Self::EngramTicket,
                verify_ticket: Self::EngramTicket,
            ) -> Result<()> {
                let sync_res = self.serving.s.cuda.stream_sync(self.serving.stream);
                if sync_res.is_ok() {
                    staged.mark_drained();
                    self.serving.prefill_upload_synced();
                } else {
                    self.serving.wave_resident.invalidate();
                }
                let final_res = if prop_ticket.is_some() || verify_ticket.is_some() {
                    self.serving.finish_engram_after(sync_res)
                } else {
                    sync_res
                };
                drop(verify_ticket);
                drop(prop_ticket);
                final_res
            }
        }

        let mut ops = LiveZeroLiveSplitOps {
            serving: self,
            proposal: &proposal,
            fallback_graph: graph,
            bypass_midpoint,
            prop_engram,
            seq: 0,
            enqueued_any: false,
        };
        run_zero_live_split_chained(&mut ops, &proposal.name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    };

    #[test]
    fn zero_live_split_can_chain_enforces_capture_and_engram_gates() {
        // Ordinary production DSV4.1 split (no capture, proposal has no Engram,
        // verify may or may not consume Engram): chains cleanly.
        assert!(zero_live_split_can_chain(false, false, false));
        assert!(zero_live_split_can_chain(false, false, true));
        assert!(zero_live_split_can_chain(false, true, false));
        // Fail closed when capture is active or both phases consume Engram.
        assert!(!zero_live_split_can_chain(true, false, false));
        assert!(!zero_live_split_can_chain(true, false, true));
        assert!(!zero_live_split_can_chain(false, true, true));
    }

    #[test]
    fn zero_live_split_chained_halves_stream_syncs_and_retains_upload_on_every_error_exit() {
        struct DropTrackedUpload {
            armed: bool,
            drops: Arc<AtomicUsize>,
            events: Arc<Mutex<Vec<String>>>,
        }

        impl DropTrackedUpload {
            fn mark_drained(&mut self) {
                self.armed = false;
            }
        }

        impl Drop for DropTrackedUpload {
            fn drop(&mut self) {
                if !self.armed {
                    self.drops.fetch_add(1, Ordering::SeqCst);
                    self.events.lock().unwrap().push("upload_drop".into());
                } else {
                    self.events.lock().unwrap().push("upload_leak".into());
                }
            }
        }

        struct RecordingOps {
            events: Arc<Mutex<Vec<String>>>,
            drops: Arc<AtomicUsize>,
            fail_stage: bool,
            fail_build: Option<&'static str>,
            fail_proposal: bool,
            fail_midpoint: bool,
            fail_verify: bool,
            fail_sync: bool,
            drain_ok: bool,
            shutdown: bool,
            prop_engram: bool,
            agreed_verify: &'static str,
        }

        impl ZeroLiveSplitChainOps for RecordingOps {
            type StagedUpload = DropTrackedUpload;
            type EngramTicket = bool;

            fn neutralize_masks(&mut self) -> Result<()> {
                self.events.lock().unwrap().push("neutralize_masks".into());
                Ok(())
            }

            fn stage_proposal(&mut self) -> Result<Self::StagedUpload> {
                self.events.lock().unwrap().push("stage_proposal".into());
                if self.fail_stage {
                    anyhow::bail!("injected stage failure");
                }
                Ok(DropTrackedUpload {
                    armed: true,
                    drops: Arc::clone(&self.drops),
                    events: Arc::clone(&self.events),
                })
            }

            fn ensure_built(&mut self, graph: &str) -> Result<u64> {
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("ensure_built:{graph}"));
                if self.fail_build == Some(graph) {
                    anyhow::bail!("injected build failure for {graph}");
                }
                Ok(1)
            }

            fn launch_proposal(&mut self, _exec: u64) -> Result<Self::EngramTicket> {
                self.events.lock().unwrap().push("launch_proposal".into());
                if self.fail_proposal {
                    anyhow::bail!("injected proposal launch failure");
                }
                Ok(self.prop_engram)
            }

            fn enqueue_host_return_shadow(&mut self) -> bool {
                self.events
                    .lock()
                    .unwrap()
                    .push("enqueue_host_return_shadow".into());
                true
            }

            fn finish_host_return_shadow(&mut self) {
                self.events
                    .lock()
                    .unwrap()
                    .push("finish_host_return_shadow".into());
            }

            fn resolve_verify(&mut self) -> Result<String> {
                self.events.lock().unwrap().push("resolve_verify".into());
                if self.fail_midpoint {
                    anyhow::bail!("injected midpoint agreement failure");
                }
                Ok(self.agreed_verify.to_string())
            }

            fn launch_verify(
                &mut self,
                _exec: u64,
                verify_name: &str,
            ) -> Result<Self::EngramTicket> {
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("launch_verify:{verify_name}"));
                if self.fail_verify {
                    anyhow::bail!("injected verify launch failure");
                }
                Ok(!self.prop_engram)
            }

            fn settle_pre_launch_error(&mut self, mut staged: Self::StagedUpload) {
                let drained = !self.shutdown && self.drain_ok;
                if !self.shutdown {
                    self.events.lock().unwrap().push("pre_launch_drain".into());
                }
                if drained {
                    staged.mark_drained();
                }
            }

            fn drain_failed_proposal(
                &mut self,
                mut staged: Self::StagedUpload,
                prop_ticket: Self::EngramTicket,
            ) {
                let drained = !self.shutdown && self.drain_ok;
                if !self.shutdown {
                    self.events.lock().unwrap().push("proposal_drain".into());
                }
                if drained {
                    staged.mark_drained();
                    if prop_ticket {
                        self.events
                            .lock()
                            .unwrap()
                            .push("finish_prop_engram".into());
                    }
                }
            }

            fn sync_verify_and_settle(
                &mut self,
                mut staged: Self::StagedUpload,
                _prop_ticket: Self::EngramTicket,
                _verify_ticket: Self::EngramTicket,
            ) -> Result<()> {
                self.events.lock().unwrap().push("stream_sync".into());
                if self.fail_sync {
                    anyhow::bail!("injected final sync failure");
                }
                staged.mark_drained();
                Ok(())
            }
        }

        const PROP: &str = "packed-proposal1x8-drafts7";
        const VERIFY: &str = "packed-verify1x8-drafts7-tokens4";
        let run = |fail_stage,
                   fail_build,
                   fail_proposal,
                   fail_midpoint,
                   fail_verify,
                   fail_sync,
                   drain_ok,
                   shutdown,
                   prop_engram| {
            let events = Arc::new(Mutex::new(Vec::new()));
            let drops = Arc::new(AtomicUsize::new(0));
            let mut ops = RecordingOps {
                events: Arc::clone(&events),
                drops: Arc::clone(&drops),
                fail_stage,
                fail_build,
                fail_proposal,
                fail_midpoint,
                fail_verify,
                fail_sync,
                drain_ok,
                shutdown,
                prop_engram,
                agreed_verify: VERIFY,
            };
            let res = run_zero_live_split_chained(&mut ops, PROP);
            let log = events.lock().unwrap().clone();
            (res.is_ok(), drops.load(Ordering::SeqCst), log)
        };

        // 1. Happy path: exactly ONE trailing `stream_sync`, with
        //    `enqueue_host_return_shadow` + `resolve_verify` running BEFORE
        //    any sync (overlapping GPU Phase 1+2) and `upload_drop` +
        //    `finish_host_return_shadow` strictly AFTER `stream_sync`.
        let (ok, drops, log) = run(false, None, false, false, false, false, true, false, false);
        assert!(ok);
        assert_eq!(drops, 1);
        assert_eq!(
            log,
            vec![
                "neutralize_masks".to_string(),
                "stage_proposal".to_string(),
                format!("ensure_built:{PROP}"),
                "launch_proposal".to_string(),
                "enqueue_host_return_shadow".to_string(),
                "resolve_verify".to_string(),
                format!("ensure_built:{VERIFY}"),
                format!("launch_verify:{VERIFY}"),
                "stream_sync".to_string(),
                "upload_drop".to_string(),
                "finish_host_return_shadow".to_string(),
            ]
        );

        // 2. Pre-launch errors (`ensure_built(prop)` / `launch_proposal`):
        //    drain precedes drop on success; failed drain or shutdown leaks upload;
        //    host-return shadow is never armed before `launch_proposal` succeeds.
        for (fb, fp) in [(Some(PROP), false), (None, true)] {
            let (ok, drops, log) = run(false, fb, fp, false, false, false, true, false, false);
            assert!(!ok);
            assert_eq!(drops, 1);
            assert!(
                !log.iter()
                    .any(|e| e == "enqueue_host_return_shadow" || e == "finish_host_return_shadow"),
                "shadow must not arm on pre-launch failure: {log:?}"
            );
            assert!(
                log.iter().position(|e| e == "pre_launch_drain").unwrap()
                    < log.iter().position(|e| e == "upload_drop").unwrap(),
                "{log:?}"
            );
            for (drain_ok, shutdown) in [(false, false), (true, true)] {
                let (ok, drops, log) = run(
                    false, fb, fp, false, false, false, drain_ok, shutdown, false,
                );
                assert!(!ok);
                assert_eq!(drops, 0, "upload leaked on unproven drain: {log:?}");
                assert!(log.iter().any(|e| e == "upload_leak"));
                assert!(
                    !log.iter().any(|e| e == "enqueue_host_return_shadow"),
                    "{log:?}"
                );
            }
        }

        // 3. Post-proposal errors (`resolve_verify`, `ensure_built(verify)`,
        //    `launch_verify`): drains Phase 1 before dropping upload, settles
        //    Phase-1 Engram ticket on healthy drain, and ALWAYS finishes the
        //    armed host-return shadow on every exit (even failed/skipped drain).
        for (fm, fb, fv) in [
            (true, None, false),
            (false, Some(VERIFY), false),
            (false, None, true),
        ] {
            let (ok, drops, log) = run(false, fb, false, fm, fv, false, true, false, true);
            assert!(!ok);
            assert_eq!(drops, 1);
            assert!(
                log.iter().position(|e| e == "proposal_drain").unwrap()
                    < log.iter().position(|e| e == "upload_drop").unwrap(),
                "{log:?}"
            );
            assert!(log.iter().any(|e| e == "finish_prop_engram"), "{log:?}");
            assert!(
                log.iter()
                    .position(|e| e == "enqueue_host_return_shadow")
                    .unwrap()
                    < log
                        .iter()
                        .position(|e| e == "finish_host_return_shadow")
                        .unwrap(),
                "{log:?}"
            );
            for (drain_ok, shutdown) in [(false, false), (true, true)] {
                let (ok, drops, log) =
                    run(false, fb, false, fm, fv, false, drain_ok, shutdown, true);
                assert!(!ok);
                assert_eq!(
                    drops, 0,
                    "upload must leak on failed proposal drain: {log:?}"
                );
                assert!(!log.iter().any(|e| e == "finish_prop_engram"), "{log:?}");
                assert!(
                    log.iter().any(|e| e == "finish_host_return_shadow"),
                    "armed shadow must always finish even on failed/skipped drain: {log:?}"
                );
            }
        }

        // 4. Failed final sync retains staged upload under `#563` and still
        //    finishes the armed host-return shadow unconditionally.
        let (ok, drops, log) = run(false, None, false, false, false, true, true, false, false);
        assert!(!ok);
        assert_eq!(drops, 0, "upload must leak on failed verify sync: {log:?}");
        assert!(log.iter().any(|e| e == "upload_leak"));
        assert!(
            log.iter().any(|e| e == "finish_host_return_shadow"),
            "armed shadow must finish even on failed final sync: {log:?}"
        );

        // 5. Stage failure returns cleanly with no upload armed.
        let (ok, drops, _) = run(true, None, false, false, false, false, true, false, false);
        assert!(!ok);
        assert_eq!(drops, 0);
    }

    #[test]
    fn pre_phase1_forced_rung_bypass_runs_4_rank_lockstep_without_midpoint_agree() {
        use crate::mtp_serve::{PackageEligibility, SpeculativeCatalog};
        use crate::rank_group::DpEpRankStepReport;
        use crate::serve::dp_ep_wave::dp_ep_audit_tests;
        use crate::serve::{sim4, tests::mtp_advanced_live};
        use std::time::Duration;

        const PROPOSAL: &str = "packed-proposal4x8-drafts7";
        const VERIFY_T5: &str = "packed-verify4x8-drafts7-tokens5";
        const VERIFY_T16: &str = "packed-verify4x8-drafts7-tokens16";

        let keep = [PROPOSAL, VERIFY_T5, VERIFY_T16];
        let (mut pkg, _) = crate::contract_spec::measured_packed_gb202(&keep);
        pkg.model.graphs.retain(|g| keep.contains(&g.name.as_str()));
        let PackageEligibility::Eligible(catalog) = SpeculativeCatalog::classify(&pkg.model) else {
            panic!("expected paired B4 split catalog");
        };
        let world = dp_ep_audit_tests::dp4_world();

        std::thread::scope(|scope| {
            for rank in 0..4 {
                let world = Arc::clone(&world);
                let catalog = catalog.clone();
                scope.spawn(move || {
                    let mut serving = sim4::sim::sim_serving(&Default::default(), rank, &world);
                    dp_ep_audit_tests::install_dsml_and_packed_masks(&mut serving);
                    serving.begin_wave(1);
                    serving.mtp_confidence = true;
                    serving.mtp_policy.adaptive = true;
                    serving.mtp_policy.max_verification_tokens = 0;
                    serving.mtp_catalog = Some(catalog.clone());

                    let launches = Arc::new(Mutex::new(Vec::new()));
                    let hooks = sim4::Hooks {
                        world: Arc::clone(&world),
                        rank,
                        ordinal: 0,
                        launches: Arc::clone(&launches),
                        prefill_delay: Duration::ZERO,
                        decode_delay: Arc::new(|_| Duration::ZERO),
                        refuse_next_state: Default::default(),
                        perturbation: None,
                        perturb_calls: Default::default(),
                        perturb_fired: Default::default(),
                    };
                    sim4::with_hooks(hooks, || {
                        // Rank 0 owns 3 drafting lanes (`first_draft_floor = 6 > 5`,
                        // `split_tokens = 24`) on a 2-rung `{5, 16}` split family,
                        // while ranks 1..3 are zero-live. `dp_ep_agree_step` must
                        // naturally bypass the midpoint barrier (`split_midpoint_verify
                        // == Some(VERIFY_T16)`) with zero `world.dp_ep_split.agree` call.
                        let mut report = DpEpRankStepReport::default();
                        report.generation = 1;
                        report.spec_lanes = if rank == 0 { 3 } else { 0 };
                        report.split_tokens = if rank == 0 { 24 } else { 0 };
                        report.split_submitted_lanes = if rank == 0 { 3 } else { 0 };
                        report.split_first_draft_floor = if rank == 0 { 6 } else { 0 };
                        report.split_bounds_shape = Some((8, 8));
                        report.spec_split_midpoint = true;
                        report.masked_verifiers =
                            (rank == 0).then(|| catalog.dp_ep_verifier_rows());

                        let (decision, wave) = world.dp_ep_agree_step(rank, report).unwrap();
                        assert_eq!(decision.graph, VERIFY_T16);
                        assert_eq!(decision.split_midpoint_verify.as_deref(), Some(VERIFY_T16));
                        let exec_graph = decision
                            .split_midpoint_verify
                            .as_deref()
                            .unwrap_or(&decision.graph);
                        let bypass = decision.split_midpoint_verify.is_some();
                        serving.launch_fingerprint = Some(decision.fingerprint);

                        if wave.unwrap().is_idle_participant {
                            serving
                                .launch_dp_ep_zero_live_split_with(exec_graph, bypass)
                                .unwrap();
                        } else {
                            let mut live: Vec<_> = (0..3)
                                .map(|slot| {
                                    let mut l = mtp_advanced_live(41, 7, 16, &[]).0;
                                    l.slot = slot as i64;
                                    l
                                })
                                .collect();
                            serving
                                .dp_ep_run_active_spec_step_tracked_with(
                                    &mut live,
                                    exec_graph,
                                    0,
                                    &mut None,
                                    None,
                                    None,
                                    bypass,
                                )
                                .unwrap();
                        }
                        assert_eq!(
                            world.dp_ep_split.take_rank_agreed(rank),
                            None,
                            "rank {rank} must bypass world.dp_ep_split.agree when split_midpoint_verify is set"
                        );
                    });
                    assert_eq!(
                        *launches.lock().unwrap(),
                        [(1, 1, PROPOSAL.into()), (1, 2, VERIFY_T16.into())],
                        "rank {rank} LaunchGate transcript diverged"
                    );
                });
            }
        });
    }
}
