//! Dense exact-width group executor: moved from `serve/mtp.rs` so the
//! executor-only ledger calls do not push that file past its size guard.
use super::*;

impl Serving {
    /// Run one dense step per exact-width group and return every lane that
    /// finished. The groups partition `live` in order; a lane that finishes in
    /// one group is returned once, and survivors keep their physical `slot`.
    ///
    /// A step with more than one group runs [`dense_step_schedule`]'s
    /// sequential order: each group's launch is followed by its drain, so a
    /// group's readback completes before the next group is staged. The groups,
    /// their order and the staged bytes are the exact-width ladder's own.
    pub(crate) fn decode_dense_groups(
        &mut self,
        live: &mut Vec<Live>,
        launches: &[crate::decode_cover::CoverLaunch],
        trace_step: i64,
    ) -> Result<Vec<Live>> {
        debug_assert_eq!(
            launches.iter().map(|launch| launch.live).sum::<usize>(),
            live.len()
        );
        let schedule = dense_step_schedule(launches.len(), false);
        let mut slots: Vec<Option<Live>> = std::mem::take(live).into_iter().map(Some).collect();
        let mut launched: Vec<Option<LaunchedDenseGroup>> =
            (0..launches.len()).map(|_| None).collect();
        let mut done = Vec::new();
        let mut start = 0usize;
        for action in schedule {
            match action {
                DenseStepAction::Launch(group) => {
                    let launch = launches[group];
                    let indices: Vec<usize> = (start..start + launch.live).collect();
                    start += launch.live;
                    // Finished lanes leave the group vector, so recover each
                    // survivor's physical row by its stable `slot` rather than
                    // by position.
                    let keyed: Vec<(i64, usize)> = indices
                        .iter()
                        .map(|&index| {
                            let slot = slots[index].as_ref().expect("a group lane is present").slot;
                            (slot, index)
                        })
                        .collect();
                    let group_live: Vec<Live> = indices
                        .iter()
                        .map(|&index| slots[index].take().expect("a group lane is present"))
                        .collect();
                    let graph = match self.dense_step_graph(group_live.len(), Some(launch.width)) {
                        Ok(graph) => graph,
                        Err(error) => {
                            restore_dense_groups(&mut slots, group_live, keyed);
                            *live = slots.into_iter().flatten().collect();
                            // Lanes an earlier group already finished are
                            // not in `slots` any more. Return them to the
                            // wave too: the abort must answer them (and spend
                            // any rank-local fact) instead of dropping them
                            // with a closed socket.
                            live.append(&mut done);
                            return Err(error);
                        }
                    };
                    let refs: Vec<&Live> = group_live.iter().collect();
                    // The first group stages on an idle stream; every later
                    // group follows the previous group's drain and records its
                    // own event.
                    match self.launch_dense_step(
                        &refs,
                        &graph,
                        trace_step,
                        0,
                        self.submission + 1,
                        false,
                        false,
                    ) {
                        Ok((inflight, pending_input)) => {
                            launched[group] = Some(LaunchedDenseGroup {
                                inflight,
                                pending_input,
                                lanes: group_live,
                                keyed,
                            });
                        }
                        Err(error) => {
                            restore_dense_groups(&mut slots, group_live, keyed);
                            *live = slots.into_iter().flatten().collect();
                            // Lanes an earlier group already finished are
                            // not in `slots` any more. Return them to the
                            // wave too: the abort must answer them (and spend
                            // any rank-local fact) instead of dropping them
                            // with a closed socket.
                            live.append(&mut done);
                            return Err(error);
                        }
                    }
                }
                DenseStepAction::Drain(group) => {
                    let Some(LaunchedDenseGroup {
                        inflight,
                        pending_input,
                        mut lanes,
                        keyed,
                    }) = launched[group].take()
                    else {
                        continue;
                    };
                    match self.drain_dense_group(inflight, pending_input, &mut lanes, trace_step) {
                        Ok(finished) => {
                            done.extend(finished);
                            for lane in lanes {
                                let at = keyed
                                    .iter()
                                    .position(|(slot, _)| *slot == lane.slot)
                                    .expect("a survivor keeps its physical slot");
                                let (_, index) = keyed[at];
                                slots[index] = Some(lane);
                            }
                        }
                        Err(error) => {
                            // The failed drain already abandoned its own
                            // launch (`drain_dense_group`); its lanes return
                            // to the wave so the abort answers them and
                            // releases their leases into the frozen pool.
                            restore_dense_groups(&mut slots, lanes, keyed);
                            *live = slots.into_iter().flatten().collect();
                            // Lanes an earlier group already finished are
                            // not in `slots` any more. Return them to the
                            // wave too: the abort must answer them (and spend
                            // any rank-local fact) instead of dropping them
                            // with a closed socket.
                            live.append(&mut done);
                            return Err(error);
                        }
                    }
                }
                DenseStepAction::Prefetch => {
                    // A split ladder keeps its per-step launch count (#257);
                    // only the successor scheduler step prefetches.
                }
            }
        }
        *live = slots.into_iter().flatten().collect();
        Ok(done)
    }
}
