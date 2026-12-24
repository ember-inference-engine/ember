//! Wave and batch row identity, the deferred wave, the admission enums and the batch grammar/lane helpers; moved out of `serve.rs` unchanged (wave 0).
use super::*;

/// One already-read request the single path will answer.
pub(crate) type WaveRow = (std::net::TcpStream, String, String, Vec<u8>, String);

/// One row the dispatch loop hands [`Serving::handle_batch`].
///
/// A [`WaveRow`] plus the arrival stamp the front recorded when it queued the
/// request. The stamp travels no further than admission: it is what the
/// per-request `[ request ]` line reports as the queue wait. The deferred and
/// held queues keep the plain row: a row they park and later run on the single
/// path has no stamp to carry, so its record reports `queue_us 0`.
pub(crate) struct BatchRow {
    pub(crate) stream: std::net::TcpStream,
    pub(crate) method: String,
    pub(crate) path: String,
    pub(crate) body: Vec<u8>,
    pub(crate) headers: String,
    pub(crate) enqueued_at: std::time::Instant,
}

impl BatchRow {
    /// The plain row, for a seam that answers without per-request timing.
    pub(crate) fn row(self) -> WaveRow {
        (self.stream, self.method, self.path, self.body, self.headers)
    }
}

/// Canonical request identity for `--deterministic`.
///
/// The normal admission path preserves arrival order, which is a property of
/// sockets and the dispatcher rather than of the work. Deterministic mode sorts
/// a wave by this key so prompt `p` gets the same compact slot on every boot,
/// whether the client sent the cohort concurrently or one connection at a time.
/// Duplicate bodies tie; stable sorting then keeps their arrival order, and two
/// identical requests are interchangeable.
pub(crate) fn deterministic_request_key(path: &str, body: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(path.as_bytes());
    hasher.update([0]);
    hasher.update(body);
    hasher.finalize().into()
}

/// The frame write that puts a forced token into the package's device
/// `request_pending_token` page before decode launch `launch`.
///
/// Packages whose decode graph binds the token as a host input are handled by
/// `stage_launch_block`'s `last_sample` substitution instead; this is for the
/// DSV41 shape, where the page is the only carrier. `None` means the package
/// does not declare the buffer (the host-input form).
pub(crate) fn forced_pending_token_write(
    plan: &ember_core::LoadPlan,
    launch: usize,
    slot: i64,
    token: u32,
) -> Option<ember_core::FrameWrite> {
    let buffer = plan
        .buffers
        .iter()
        .find(|b| b.name == "request_pending_token")?;
    let offset = u64::try_from(slot).ok()?.checked_mul(8)?;
    if offset.checked_add(8)? > buffer.capacity {
        return None;
    }
    Some(ember_core::FrameWrite {
        launch,
        buffer: "request_pending_token".to_string(),
        offset,
        alloc: None,
        data: Some(i64::from(token).to_le_bytes().to_vec()),
        len: 8,
        addr: 0,
        synchronous: false,
        stream: None,
    })
}

/// Sort a deterministic wave by [`deterministic_request_key`], stably.
///
/// `sort_by_cached_key` computes each key once; stable ordering is what makes
/// two identical bodies fall back to the arrival order they already had.
pub(crate) fn deterministic_order<T>(items: &mut [T], key: impl Fn(&T) -> [u8; 32]) {
    items.sort_by_cached_key(key);
}

/// Decide whether a wave loop with no live lane should exit.
///
/// Deterministic mode has no mid-wave admission loop and no world admission
/// context, so a held job cannot be admitted by the next boundary: put every
/// held job back with its original arrival stamp and leave the wave for the
/// outer dispatch. Any other mode keeps looping while held or page-parked work
/// remains, because a decode boundary can still admit it.
///
/// Returns `true` when the loop should break. Splitting this decision out keeps
/// the no-live-lane branch testable without a CUDA session.
pub(crate) fn drain_empty_wave(
    deterministic: bool,
    held: &mut std::collections::VecDeque<Job>,
    page_wait_empty: bool,
    queue: &mut crate::admission::Queue<Job>,
) -> bool {
    if deterministic {
        while let Some(job) = held.pop_front() {
            queue.push(job.enqueued_at, job);
        }
        return true;
    }
    held.is_empty() && page_wait_empty
}

/// Non-batchable rows an initial wave holds back until its lanes drain.
///
/// `route` is the initial wave's copy of `admit_one`'s rule, so a call site
/// cannot accidentally hand-roll a different predicate: a POST behind an
/// admitted lane would rewrite page 0 under that lane's admission-only prefix
/// pin, and its cache drop would answer `503 page_lease_busy` on arrival order
/// alone. `drain` runs the parked rows after the lanes release their leases, so
/// the media write finds no reader to refuse; `take` feeds the abort path,
/// which must answer or fail every row the wave will never run.
#[derive(Default)]
pub(crate) struct DeferredWave {
    pub(crate) rows: Vec<WaveRow>,
    pub(super) reads: Vec<Arc<super::continuations::dispatch::Read>>,
}

impl DeferredWave {
    /// `Some(row)` => caller runs it inline now; `None` => parked for `drain`.
    /// Takes the admitted lane slice (not a count) and derives the method from the
    /// row, so a call site cannot pass a different cardinality or method.
    #[cfg(test)]
    pub(crate) fn route(&mut self, admitted: &[Live], row: WaveRow) -> Option<WaveRow> {
        self.route_count(admitted.len(), row)
    }

    /// Count-based form for the initial wave's validation phase, where the
    /// cohort has been chosen but no `Live` exists yet. Using the planned count
    /// keeps the old rule: a POST behind a planned lane is deferred, not run
    /// against pages that lane is about to own.
    pub(crate) fn route_count(&mut self, admitted_lanes: usize, row: WaveRow) -> Option<WaveRow> {
        if non_batchable_inline(admitted_lanes, &row.1) {
            Some(row)
        } else {
            self.rows.push(row);
            None
        }
    }

    pub(crate) fn push(&mut self, row: WaveRow) {
        self.rows.push(row);
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    pub(crate) fn take(&mut self) -> std::vec::IntoIter<WaveRow> {
        std::mem::take(&mut self.rows).into_iter()
    }

    /// Run parked rows oldest first; return the first error without skipping
    /// later rows.
    pub(crate) fn drain(
        &mut self,
        mut run: impl FnMut(WaveRow) -> Result<()>,
    ) -> Option<anyhow::Error> {
        let mut first_error = None;
        for row in self.take() {
            if let Err(e) = run(row) {
                if first_error.is_none() {
                    first_error = Some(e);
                }
            }
        }
        self.reads.clear();
        first_error
    }
}

/// Whether one continuous boundary may run the single-path rows a wave parked.
///
/// A media or non-chat row runs on the single-request path, which allocates its
/// own state row, page window and feature slot without the wave's live set. It
/// therefore needs a boundary on which the *world* has no live lane (the
/// previous step plan's `world_idle`) and this rank holds none in either
/// `lives` or the joining prefills. The gate is identical on every rank: the
/// plan's idle bit is a world decision, and every rank parked the same rows in
/// the same order.
///
/// That idle bit must not depend on the arrival stream ending. A continuous
/// wave can be kept alive by joins forever, so a parked row also stops the
/// world from adopting them: every rank publishes the park through
/// [`crate::continuous::WorldAdmission::set_deferred`], the boundary offers
/// zero free lanes while `drain_waiting` is true, and the front forms no new
/// join cohorts. The cohort present at the park is finite, so the world reaches
/// this gate after its drain — one cohort tail plus at most two boundaries, not
/// the whole run (FLIPCHECK risk 5, docs/481 §3).
///
/// Wave mode does not use this seam: its wave ends when the lanes drain, and
/// [`Serving::run_deferred`] runs there.
pub(crate) fn deferred_drain_due(
    world_was_idle: bool,
    lives: &[Live],
    joining: &[Live],
    deferred: &DeferredWave,
) -> bool {
    world_was_idle && lives.is_empty() && joining.is_empty() && !deferred.is_empty()
}

/// The front's pending-join counter as this rank samples it.
///
/// SIM4 can perturb the sample without touching the shared counter; the
/// production build reads the counter once, exactly as before.
#[cfg(test)]
pub(crate) fn sampled_pending_joins(admission: &crate::continuous::WorldAdmission) -> usize {
    crate::serve::sim4::sample_pending_joins(admission.pending_joins())
}

#[cfg(not(test))]
pub(crate) fn sampled_pending_joins(admission: &crate::continuous::WorldAdmission) -> usize {
    admission.pending_joins()
}

/// Whether a SIM4 decode injection needs the package's pending-token sentinel
/// path even though the scripted workload declares no such buffer.
#[cfg(test)]
pub(crate) fn pending_sentinel_enabled() -> bool {
    crate::serve::sim4::pending_sentinel_enabled()
}

#[cfg(not(test))]
pub(crate) fn pending_sentinel_enabled() -> bool {
    false
}

/// Report the serving decision on the chat reply. The field is only added when
/// prefix caching is on, so the cache-off reply body is byte-identical.
pub(crate) fn attach_prefix_decision(resp: &mut serde_json::Value, view: PrefixDecisionView) {
    // `ember.prefix` is a rank-local admission diagnostic: the world plan can
    // demote a hit after the local view was built, so two ranks legitimately
    // report different reasons while their answer, usage and completion record
    // agree. The world front compares every other body field, so its
    // normaliser drops this one before the comparison
    // (`world_proxy::normalize_ember_diagnostics`); the bytes still carry the
    // local decision for the client that reads this rank.
    let Some(ember) = resp.get_mut("ember").and_then(|v| v.as_object_mut()) else {
        return;
    };
    ember.insert(
        "prefix".to_string(),
        serde_json::json!({"decision": view.decision, "reason": view.reason}),
    );
}

/// Stop one streamed lane whose client left. Returns false for any other
/// error, which the caller must propagate: only a disconnected socket is a
/// normal cancellation, never a device or logprob failure.
pub(crate) fn cancel_gone_lane(lane: &mut Live, e: &anyhow::Error, metrics: &mut Metrics) -> bool {
    if e.downcast_ref::<ClientGone>().is_none() {
        return false;
    }
    lane.gone = true;
    lane.stopped = true;
    lane.done = true;
    note_offline_completion(metrics, lane.public_id(), lane.out.len());
    true
}

/// One admission decision for a request that arrived while a batch was live.
/// A non-completions request cannot share the device's batch, and an image needs
/// its own vision launch; both are deferred until the active lanes have drained.
/// `Wait` carries the row back because its page window does not fit beside the
/// live lanes yet: the dispatcher parks it and retries at the next decode
/// boundary, instead of answering a 400 the pool could serve later.
pub(crate) enum BatchAdmission {
    Lane(Live),
    Deferred(WaveRow),
    Wait(WaveRow),
}

/// Whether an admission refusal went straight to the socket or is held for the
/// world's membership decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RefusalReply {
    /// The typed refusal is on the wire; the connection is finished.
    Sent,
    /// The refusal is buffered on the connection. The continuous boundary
    /// sends it if every rank refused the lane and discards it when the lane
    /// is retried.
    Deferred,
}

/// One rank-local admission attempt. `Refused` and `Wait` hand the request back
/// so a coordinated admission can retry it at a later boundary.
pub(crate) enum AdmissionAttempt {
    Lane(Live),
    Deferred(WaveRow),
    Wait(WaveRow),
    Refused { conn: NetConn },
}

/// Stage one `sampling_grammar_mask` row per live lane for a batched decode.
///
/// The buffer is RequestRow-indexed, so each row belongs at the lane's physical
/// request slot - the value `BatchLane::slot` carries - never at its compact
/// position in the launch: a sub-wave has slots 8,9 (8+2) or 0,2 (a hole left
/// by a finished sibling). Staging by position would leave those rows holding a
/// previous request's mask. An unconstrained lane gets the all-ones disabled
/// row so a previous request's mask cannot leak.
pub(crate) fn batch_grammar_writes<'a>(
    rows: impl IntoIterator<Item = (i64, Option<&'a [u32]>)>,
    words: usize,
) -> Vec<ember_core::FrameWrite> {
    rows.into_iter()
        .map(|(slot, mask)| match mask {
            Some(m) => crate::grammar_serve::mask_write(0, slot as usize, words, m),
            None => crate::grammar_serve::disabled_mask_write(0, slot as usize, words),
        })
        .collect()
}

/// Replace the plan's dense `sampling_grammar_mask` rows with one row per live
/// lane at its physical request slot.
///
/// `decode_batch` plans with `StageCtx::grammar == None`, so `plan_graph`
/// stages its disabled fallback at compact rows 0..lanes.len(). In a sub-wave
/// those rows belong to an earlier group (8+2) or to dead slots (0,2), and
/// leaving them in the frame makes the physical-row invariant false even when
/// the appended rows are right. The caller runs this only when the boot has a
/// grammar (`words > 0`), so every live lane gets its own row and no planned
/// row is needed.
#[cfg(test)]
pub(crate) fn stage_batch_grammar(fr: &mut ember_core::Frame, live: &[Live], words: usize) {
    let lanes: Vec<&Live> = live.iter().collect();
    stage_batch_grammar_refs(fr, &lanes, words);
}

/// [`stage_batch_grammar`] over borrowed lanes, so the dense prefetch can stage
/// a sub-slice without cloning any `Live`.
pub(crate) fn stage_batch_grammar_refs(fr: &mut ember_core::Frame, live: &[&Live], words: usize) {
    fr.writes
        .retain(|write| write.buffer != "sampling_grammar_mask");
    fr.writes.extend(batch_grammar_writes(
        live.iter()
            .map(|lane| (lane.slot, lane.grammar.as_ref().map(|g| g.launch_mask()))),
        words,
    ));
}

/// Whether a lane that has just committed a step needs one more. The live set
/// has already dropped every done lane, so budget and stop are the only facts
/// that can end it before the prefetched step.
pub(crate) fn dense_lane_live(lane: &Live) -> bool {
    !lane.done && lane.failure.is_none()
}

/// Whether a lane live *before* its current step is still live after that step
/// commits. The prefetched launch is one step ahead of the host's committed
/// state, so the budget must survive both the current token and the next step;
/// a lane that would finish here is left out and gets a normal launch instead.
pub(crate) fn dense_lane_survives_next(lane: &Live) -> bool {
    let committed = lane_committed_tokens(lane);
    dense_lane_live(lane)
        && committed.saturating_add(1) < lane.budget as usize
        && (lane.out.len() as u32).saturating_add(1) < lane.budget
}
