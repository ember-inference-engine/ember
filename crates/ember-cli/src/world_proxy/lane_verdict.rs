//! One continuous lane's own verdict: what its relay proved and the client
//! action it needs.
//!
//! The dispatcher in `world_proxy` runs each lane's relay on its own thread;
//! this module turns that lane's rank answers into a verdict and applies it on
//! the same thread, so a finished lane never waits for a slower sibling before
//! it commits.

use super::*;

/// What one continuous lane's own relay proved, and the client action it needs.
///
/// The old dispatcher decided the whole cohort after every relay had finished,
/// so a lane that ended first waited for its slowest sibling's stream (the C4
/// median turn's 0.635 s client−server decode gap, david/ember#603). A verdict
/// is computed as soon as that lane's relay returns and is applied on that
/// lane's thread; the other lanes never gate it.
pub(super) enum LaneVerdict {
    /// Write the withheld commit block and finish the lane.
    Commit,
    /// Publish rank 0's whole body for a lane the rank answered buffered.
    PublishRaw,
    /// One typed terminal answer, in the lane's own protocol envelope.
    Error { kind: &'static str, message: String },
    /// A world-aborting failure: an unstarted lane gets `503` +
    /// `Retry-After: 1` in its own envelope; a started lane gets the same one
    /// terminal error frame as any abort.
    Abort { kind: &'static str, message: String },
    /// A recorded pre-launch wave failure: one typed retryable 503 with
    /// `Retry-After: 1` (or one terminal frame if the lane somehow started).
    WaveFailed { message: String },
    /// A metadata-only divergence: one typed 502, no text.
    Suppressed { message: String },
    /// A body with no decoded form and no witness: one typed 502.
    UnverifiedJson { rank: usize, lane: usize },
    /// The admission boundary refused this lane before it was admitted.
    Refused { reason: String },
    /// No bytes: the client left, or the lane was canceled at a boundary.
    Skip,
    /// A started stream whose rank copies never carried a commit block. The
    /// client received the served prefix, but the turn is unfinished and must
    /// never be recorded as a complete reply.
    Incomplete,
}

/// The answer a lane's own relay gets: publish its verdict, or abort the world.
pub(super) enum LaneDecision {
    Verdict(LaneVerdict),
    Abort { kind: &'static str, message: String },
}

/// Apply the transport's own terminal verdict to a lane's public record.
///
/// This is the one place a lane's `end`/`complete` pair is written. It names
/// only a branch the dispatcher actually took: a delivered commit is
/// `complete`, a served prefix without its commit is `incomplete`, a client
/// that stopped reading is `client_gone`, and every refusal keeps the typed
/// end its frame carried. No reply text is inspected.
fn mark_lane_capture(
    capture: Option<&mut super::client_capture::IncomingCapture>,
    end: &'static str,
    complete: bool,
) {
    if let Some(capture) = capture {
        capture.mark(end, complete);
    }
}

/// Apply one lane's verdict to its client, record the transport's terminal
/// answer, then close the client's write side. The shutdown is what lets a
/// streaming reader reach EOF at its own commit instead of at the cohort's
/// slowest lane.
pub(super) fn apply_lane_verdict(
    client: &mut ClientStream,
    request: &Request,
    capture: Option<&mut super::client_capture::IncomingCapture>,
    relay: &mut LaneRelay,
    verdict: LaneVerdict,
) {
    match verdict {
        LaneVerdict::Commit => {
            if relay.held_commit.is_empty() {
                mark_lane_capture(capture, "incomplete", false);
                return;
            }
            if client.write_all(&relay.held_commit).is_err() {
                mark_lane_capture(capture, "client_gone", false);
                return;
            }
            if client.flush().is_err() {
                mark_lane_capture(capture, "client_gone", false);
                return;
            }
            mark_lane_capture(capture, "complete", true);
        }
        LaneVerdict::PublishRaw => {
            let Some(first) = relay.responses.first() else {
                mark_lane_capture(capture, "incomplete", false);
                return;
            };
            if client.write_all(&first.raw).is_err() {
                mark_lane_capture(capture, "client_gone", false);
                return;
            }
            if client.flush().is_err() {
                mark_lane_capture(capture, "client_gone", false);
                return;
            }
            mark_lane_capture(
                capture,
                if first.status == 200 {
                    "complete"
                } else {
                    "rank_error"
                },
                first.status == 200,
            );
        }
        LaneVerdict::Error { kind, message } => {
            let mut lane = StreamLane {
                client: &mut *client,
                request,
                capture,
            };
            write_stream_error(&mut lane, relay, kind, &message);
        }
        LaneVerdict::Abort { kind, message } => {
            let mut lane = StreamLane {
                client: &mut *client,
                request,
                capture,
            };
            write_aborted_stream_error(&mut lane, relay, kind, &message);
        }
        LaneVerdict::WaveFailed { message } => {
            if relay.started {
                // The no-200 precondition excludes this; a started lane cannot
                // take a second status line, so it gets the terminal frame.
                let mut lane = StreamLane {
                    client: &mut *client,
                    request,
                    capture,
                };
                write_stream_error(&mut lane, relay, "rank_world_wave_failed", &message);
            } else {
                relay.failed_frame = true;
                write_wave_failed_error(client, &message);
                mark_lane_capture(capture, "world_wave_failed", false);
            }
        }
        LaneVerdict::Suppressed { message } => {
            // A started lane's classifier always aborts; only an unstarted
            // lane can take the typed 502.
            debug_assert!(!relay.started, "a suppressed lane never started");
            if relay.started {
                mark_lane_capture(capture, "incomplete", false);
                return;
            }
            write_json_error(client, 502, "rank_world_disagrees", &message);
            mark_lane_capture(capture, "world_disagrees", false);
        }
        LaneVerdict::UnverifiedJson { rank, lane } => {
            if relay.started {
                mark_lane_capture(capture, "incomplete", false);
                return;
            }
            write_json_error(
                client,
                502,
                "rank_world_unverified",
                &format!(
                    "rank {rank} body on wave lane {lane} could not be compared with rank 0; \
                     no text was published"
                ),
            );
            mark_lane_capture(capture, "world_unverified", false);
        }
        LaneVerdict::Refused { reason } => {
            if relay.started || relay.broken {
                mark_lane_capture(
                    capture,
                    if relay.broken {
                        "client_gone"
                    } else {
                        "incomplete"
                    },
                    false,
                );
                return;
            }
            write_json_error(client, 500, "admission_boundary_stale", &reason);
            mark_lane_capture(capture, "error", false);
        }
        LaneVerdict::Skip => {
            // A canceled lane whose client left, or a lane whose socket write
            // already failed: the client is gone, not an unfinished turn.
            mark_lane_capture(capture, "client_gone", false);
            return;
        }
        LaneVerdict::Incomplete => {
            // The rank's own copies ended without a commit block. The client
            // saw the served prefix; the success signal never existed.
            mark_lane_capture(capture, "incomplete", false);
        }
    }
    client.shutdown_write();
}

/// Decide one finished lane's verdict from its own rank answers, and read that
/// lane's own completion record when the cohort's policy requires a witness.
///
/// Records are written once at a lane's finalization, so a lane's stamp is a
/// stable witness while its siblings still run. That is what makes the lane's
/// commit independent of the cohort instead of waiting for every relay.
#[allow(clippy::too_many_arguments)]
pub(super) fn decide_continuous_lane(
    lane: usize,
    relay: &LaneRelay,
    request: &Request,
    commit: Option<StreamCommit>,
    kind: crate::continuous::CohortKind,
    ports: &[u16],
    world: &RankWorld,
    admission: &crate::continuous::WorldAdmission,
    wave_id: u64,
    refused_before: Option<&str>,
) -> LaneDecision {
    // The front announced this cohort as a join, but the ranks may have
    // promoted it to the next initial wave when its original wave failed
    // before adopting any lane. The decision happens after the relay returns,
    // so re-read the coordinator here: a promoted cohort takes the initial
    // lane-record witness path, while a normal join (already settled and no
    // longer recorded) keeps the kind it was announced with.
    let kind = admission.cohort_kind(wave_id).unwrap_or(kind);
    let key = crate::continuous::LaneKey::new(wave_id, lane);
    let canceled = admission.is_canceled(key);
    let refused = admission
        .refusal(key)
        .or_else(|| refused_before.map(str::to_string));
    if let Some(reason) = refused {
        return LaneDecision::Verdict(LaneVerdict::Refused { reason });
    }
    if canceled || relay.broken || relay.failed_frame {
        return LaneDecision::Verdict(LaneVerdict::Skip);
    }
    if let Some((rank, error)) = &relay.error {
        world.abort(*rank, format!("rank request failed: {error}"));
        return LaneDecision::Abort {
            kind: "rank_world_aborted",
            message: format!("rank {rank} did not answer: {error}; no text was published"),
        };
    }
    if relay.responses.len() != ports.len() {
        world.abort(0, "a rank answered fewer requests than its cohort carried");
        return LaneDecision::Abort {
            kind: "rank_world_aborted",
            message: "a rank answered fewer requests than its cohort carried; no text was \
                      published"
                .to_string(),
        };
    }
    let Some(first) = relay.responses.first() else {
        return LaneDecision::Verdict(LaneVerdict::Skip);
    };
    // This lane names only its own stamp; the buffered dispatcher reads the
    // whole cohort's records. The record is frozen at finalization, so the
    // read can happen while the siblings are still decoding.
    let mut witness: Option<CohortWitness> = None;
    let mut cohort_note: Option<String> = None;
    let mut wave_failure: Option<String> = None;
    if kind == crate::continuous::CohortKind::Initial
        && relay
            .responses
            .iter()
            .all(|response| response.status == 200)
    {
        if let Some(stamp) = request_stamp(request) {
            match cohort_record_witness(ports, &[stamp], world) {
                CohortOutcome::Agrees(agreed) => {
                    serve_out!(
                        "[    OK    ] Rank records.  {} ranks agree on cohort digest {} \
                         ({} initial lanes)",
                        agreed.ranks,
                        &agreed.digest[..agreed.digest.len().min(16)],
                        agreed.lanes
                    );
                    witness = Some(agreed);
                }
                CohortOutcome::Unavailable(why) => {
                    serve_err!(
                        "[  warn  ] Rank records.  no cohort lane record: {why}; the cohort \
                         keeps body and status agreement"
                    );
                    cohort_note = Some(why);
                }
                CohortOutcome::ReadFailed(why) => {
                    // The record read failed, not the ranks: nothing is
                    // written to the rank record, and the body gate decides
                    // below. To the classifier this is an unavailable
                    // witness, so a sampled difference still aborts;
                    // agreement or a metadata-only difference is answered
                    // typed, never committed.
                    serve_err!(
                        "[  warn  ] Rank wave failed.  the initial cohort's lane record read \
                         failed: {why}; the body gate decides this lane"
                    );
                    cohort_note = Some(why.clone());
                    wave_failure = Some(why);
                }
                CohortOutcome::Failed(failure) => {
                    serve_err!(
                        "[  FAIL  ] Rank abort.  the initial cohort's lane records could not \
                         witness it: {}; the world is aborted",
                        failure.message()
                    );
                    return LaneDecision::Abort {
                        kind: failure.kind(),
                        message: failure.message().to_string(),
                    };
                }
            }
        }
    }
    let witnessed = witness.is_some();
    let initial = match (&witness, &cohort_note) {
        (Some(witness), _) => InitialWitness::Agrees(witness),
        (None, Some(_)) => InitialWitness::Unavailable,
        (None, None) => InitialWitness::NotAttempted,
    };
    match compare_lane(
        first,
        relay.responses.iter().enumerate().skip(1),
        commit.is_some(),
    ) {
        LaneComparison::Agree => {
            // The bodies agree, but the cohort's record could not be read:
            // there is no proof of the committed rows, so the lane must not
            // commit or publish. It gets the typed retryable wave failure.
            if let Some(message) = wave_failure {
                return LaneDecision::Verdict(LaneVerdict::WaveFailed { message });
            }
            if relay.started {
                if relay.held_commit.is_empty() {
                    // The frames were served but no rank copy carried the
                    // commit block. That is an unfinished turn, not a
                    // disconnected client, and must not read as either.
                    if commit == Some(StreamCommit::Responses) {
                        LaneDecision::Verdict(LaneVerdict::Error {
                            kind: "rank_world_unverified",
                            message: "rank stream ended before the Responses terminal".into(),
                        })
                    } else {
                        LaneDecision::Verdict(LaneVerdict::Incomplete)
                    }
                } else {
                    LaneDecision::Verdict(LaneVerdict::Commit)
                }
            } else {
                LaneDecision::Verdict(LaneVerdict::PublishRaw)
            }
        }
        LaneComparison::Differs { ranks } => {
            let differing: Vec<(usize, &Response)> = ranks
                .iter()
                .map(|(rank, _)| (*rank, &relay.responses[*rank]))
                .collect();
            let sites: Vec<String> = ranks
                .iter()
                .map(|(rank, site)| format!("rank {rank} at {site}"))
                .collect();
            // A recorded pre-launch failure may answer this lane typed instead
            // of aborting, but only when no rank answered this lane 200: a 200
            // proves a launch, so the record's symmetric-work guarantee is not
            // proven for this lane.
            let any_200 = relay
                .responses
                .iter()
                .any(|response| response.status == 200);
            if let Some(reason) = recorded_wave_failure(world, wave_id, any_200) {
                serve_err!(
                    "[  warn  ] Rank wave failed.  {} on lane {lane}; the ranks recorded a \
                     pre-launch failure for wave {wave_id}, so only that wave fails: {reason}",
                    sites.join(", ")
                );
                return LaneDecision::Verdict(LaneVerdict::WaveFailed { message: reason });
            }
            match classify_continuous_disagreement(
                kind,
                ports,
                first,
                &differing,
                initial,
                relay.started,
                request_stamp(request),
            ) {
                ContinuousVerdict::MetadataOnly(evidence) => {
                    if let Some(message) = wave_failure {
                        // The body gate proved nothing sampled differs, but the
                        // cohort's record could not be read: the lane fails
                        // typed instead of publishing on unproven committed
                        // rows. No abort.
                        serve_err!(
                            "[  warn  ] Rank wave failed.  {} lane {lane} differs only in \
                             metadata, but the cohort's lane record read failed: {message}; \
                             the lane fails typed and the world stays up",
                            sites.join(", ")
                        );
                        return LaneDecision::Verdict(LaneVerdict::WaveFailed { message });
                    }
                    let reason = evidence.reason();
                    serve_err!(
                        "[  warn  ] Rank diverge.  {} lane {lane}; {reason}; the world stays \
                         up and the lane gets its typed 502",
                        sites.join(", ")
                    );
                    LaneDecision::Verdict(LaneVerdict::Suppressed {
                        message: format!(
                            "{} disagreed with rank 0 on lane {lane}; {reason}; no text was \
                             published",
                            sites.join(", ")
                        ),
                    })
                }
                ContinuousVerdict::Abort { rank, site } => {
                    let response = &relay.responses[rank];
                    serve_err!(
                        "[  FAIL  ] Rank abort.  rank {rank} lane {lane} differs at {site} \
                         (status {} vs {}, {} vs {} bytes); the device state is unproven; the \
                         world is aborted",
                        response.status,
                        first.status,
                        response.body().len(),
                        first.body().len()
                    );
                    world.abort(
                        rank,
                        format!(
                            "rank {rank} response for lane {lane} disagrees with rank 0 at \
                             {site} (status {} vs {}, {} vs {} bytes)",
                            response.status,
                            first.status,
                            response.body().len(),
                            first.body().len()
                        ),
                    );
                    LaneDecision::Abort {
                        kind: "rank_world_disagrees",
                        message: format!(
                            "rank {rank} disagreed with rank 0 on lane {lane}; no text was \
                             published"
                        ),
                    }
                }
            }
        }
        LaneComparison::Undecodable { rank, site } => {
            let witness_note = match kind {
                crate::continuous::CohortKind::Initial if witnessed => {
                    "the cohort's lane records agree across every rank, so the committed rows \
                     are proven even though the body is not decodable"
                }
                crate::continuous::CohortKind::Initial => {
                    "no cohort lane record was available, so the body is the only evidence \
                     and it has no decoded form"
                }
                crate::continuous::CohortKind::Join => {
                    "a join cohort's lane record is read only when a decoded difference needs \
                     classifying, so an undecodable body leaves the lane unproven"
                }
            };
            serve_err!(
                "[  warn  ] Rank unverified.  rank {rank} lane {lane} at {site}; the body has \
                 no decoded form, so the comparison proves no content difference; the world \
                 stays up (unverified={}); {witness_note}; a started lane commits only on a \
                 witness that ran and agreed",
                note_unverified_body()
            );
            if !relay.started {
                LaneDecision::Verdict(LaneVerdict::UnverifiedJson { rank, lane })
            } else if !witnessed {
                LaneDecision::Verdict(LaneVerdict::Error {
                    kind: "rank_world_unverified",
                    message: format!(
                        "rank {rank} body on wave lane {lane} could not be compared with rank 0 \
                         and no completion-record witness covers this cohort; the stream is not \
                         committed"
                    ),
                })
            } else {
                LaneDecision::Verdict(LaneVerdict::Commit)
            }
        }
    }
}
