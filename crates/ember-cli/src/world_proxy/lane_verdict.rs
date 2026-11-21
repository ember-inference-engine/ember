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
/// median turn's 0.635 s client−server decode gap,. A verdict
/// is computed as soon as that lane's relay returns and is applied on that
/// lane's thread; the other lanes never gate it.
pub(super) enum LaneVerdict {
    /// Write the withheld commit block and finish the lane.
    Commit,
    /// Publish rank 0's whole body for a lane the rank answered buffered.
    PublishRaw,
    /// One typed terminal answer, in the lane's own protocol envelope.
    Error { kind: &'static str, message: String },
    /// A metadata-only divergence: one typed 502, no text.
    Suppressed { message: String },
    /// A body with no decoded form and no witness: one typed 502.
    UnverifiedJson { rank: usize, lane: usize },
    /// The admission boundary refused this lane before it was admitted.
    Refused { reason: String },
    /// No bytes: the client left, or the lane was canceled at a boundary.
    Skip,
}

/// The answer a lane's own relay gets: publish its verdict, or abort the world.
pub(super) enum LaneDecision {
    Verdict(LaneVerdict),
    Abort { kind: &'static str, message: String },
}

/// Apply one lane's verdict to its client, then close the client's write side.
/// The shutdown is what lets a streaming reader reach EOF at its own commit
/// instead of at the cohort's slowest lane.
pub(super) fn apply_lane_verdict(
    client: &mut ClientStream,
    request: &Request,
    relay: &mut LaneRelay,
    verdict: LaneVerdict,
) {
    match verdict {
        LaneVerdict::Commit => {
            if relay.held_commit.is_empty() {
                return;
            }
            if client.write_all(&relay.held_commit).is_err() {
                return;
            }
            let _ = client.flush();
        }
        LaneVerdict::PublishRaw => {
            let Some(first) = relay.responses.first() else {
                return;
            };
            if client.write_all(&first.raw).is_err() {
                return;
            }
            let _ = client.flush();
        }
        LaneVerdict::Error { kind, message } => {
            let mut lane = StreamLane {
                client: &mut *client,
                request,
            };
            write_stream_error(&mut lane, relay, kind, &message);
        }
        LaneVerdict::Suppressed { message } => {
            // A started lane's classifier always aborts; only an unstarted
            // lane can take the typed 502.
            debug_assert!(!relay.started, "a suppressed lane never started");
            if relay.started {
                return;
            }
            write_json_error(client, 502, "rank_world_disagrees", &message);
        }
        LaneVerdict::UnverifiedJson { rank, lane } => {
            if relay.started {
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
        }
        LaneVerdict::Refused { reason } => {
            if relay.started || relay.broken {
                return;
            }
            write_json_error(client, 500, "admission_boundary_stale", &reason);
        }
        LaneVerdict::Skip => return,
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
            if relay.started {
                if relay.held_commit.is_empty() {
                    LaneDecision::Verdict(LaneVerdict::Skip)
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
                        response.body.len(),
                        first.body.len()
                    );
                    world.abort(
                        rank,
                        format!(
                            "rank {rank} response for lane {lane} disagrees with rank 0 at \
                             {site} (status {} vs {}, {} vs {} bytes)",
                            response.status,
                            first.status,
                            response.body.len(),
                            first.body.len()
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
