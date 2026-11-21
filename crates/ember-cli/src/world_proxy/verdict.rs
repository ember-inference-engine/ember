//! Agreement verdicts: decoded bodies, refusal normalisation, record and
//! cohort witnesses, and the divergence renderers.

use super::*;
/// One decoded rank body. The wire shape decides how agreement is defined:
/// one JSON value (`application/json`), NDJSON lines (Ollama), or SSE blocks
/// (chat/completions `data:` frames and named-event Responses/Messages
/// streams). A body that is none of those has no decoded form and never agrees
/// with a different body.
#[derive(Debug, PartialEq)]
pub(super) enum DecodedBody {
    Json(serde_json::Value),
    Ndjson(Vec<serde_json::Value>),
    Sse(Vec<SseBlock>),
}

#[derive(Debug, PartialEq)]
pub(super) struct SseBlock {
    pub(super) event: Option<String>,
    pub(super) data: SseData,
}

#[derive(Debug, PartialEq)]
pub(super) enum SseData {
    Done,
    Json(serde_json::Value),
}

/// The text of a typed refusal whose message names this rank's allocator
/// state: `KvPoolExhausted` (free pages and shortfall), `PageTagMismatch`
/// (page id and pool tags) and `restore_compose` (pinned/advertised page
/// counts). The status and the typed code are the world facts; the numbers are
/// in the server log and must not decide that the ranks disagree. Matching the
/// text prefix makes the rule independent of the protocol envelope (OpenAI has
/// `error.code`, Anthropic has no code, Ollama has one `error` string).
pub(super) fn is_rank_local_refusal(value: &serde_json::Value) -> bool {
    value.as_str().is_some_and(|message| {
        message.starts_with("kv pool exhausted:")
            || message.starts_with("page tag mismatch at row ")
            || message.starts_with("a hit pins ")
    })
}

/// Replace the local numbers in a typed refusal's message before comparison.
pub(super) fn normalize_rank_local_refusals(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(mut map) => {
            let code_is_local = map
                .get("code")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|code| {
                    matches!(
                        code,
                        "kv_pool_exhausted" | "page_tag_mismatch" | "restore_compose"
                    )
                });
            if code_is_local || map.get("message").is_some_and(is_rank_local_refusal) {
                map.insert("message".to_string(), serde_json::Value::Null);
            }
            if map.get("error").is_some_and(is_rank_local_refusal) {
                map.insert(
                    "error".to_string(),
                    serde_json::Value::String("<rank-local-refusal>".to_string()),
                );
            }
            serde_json::Value::Object(
                map.into_iter()
                    .map(|(key, value)| (key, normalize_rank_local_refusals(value)))
                    .collect(),
            )
        }
        serde_json::Value::Array(items) => serde_json::Value::Array(
            items
                .into_iter()
                .map(normalize_rank_local_refusals)
                .collect(),
        ),
        other => other,
    }
}

/// Decode a rank body in the framing its route uses, normalising every field a
/// rank mints per process/request. Empty and unrecognised bodies return `None`
/// so two different unparseable bodies can never compare equal.
pub(super) fn decode_body(body: &[u8]) -> Option<DecodedBody> {
    let text = std::str::from_utf8(body).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed) {
        return Some(DecodedBody::Json(normalize_rank_local_refusals(
            normalize_volatile(value),
        )));
    }
    let mut lines = Vec::new();
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        match serde_json::from_str::<serde_json::Value>(line) {
            Ok(value) => lines.push(normalize_rank_local_refusals(normalize_volatile(value))),
            Err(_) => {
                lines.clear();
                break;
            }
        }
    }
    if !lines.is_empty() {
        return Some(DecodedBody::Ndjson(lines));
    }
    decode_sse(text)
}

/// Parse SSE blocks. `data: [DONE]` is a terminal sentinel; every other
/// `data:` payload must be JSON. Named events keep their `event:` line as part
/// of the frame, so a Responses or Anthropic stream compares both.
///
/// A line starting with `:` is an SSE comment: it carries no data and every
/// rank's pre-token `: keep-alive` is dropped here, so comment counts are not
/// framing differences. A block with no field at all (only comments and blank
/// lines) is a keep-alive and pushes no frame; a comment-only body therefore
/// decodes to zero events. `id:` and `retry:` - and any other line this
/// comparator was not written for - refuse the body, as does an `event:` with
/// no `data:`.
pub(super) fn decode_sse(text: &str) -> Option<DecodedBody> {
    let text = text.replace("\r\n", "\n");
    let mut blocks = Vec::new();
    for raw in text.split("\n\n") {
        let raw = raw.trim_matches('\n');
        if raw.is_empty() {
            continue;
        }
        let mut event = None;
        let mut data = None;
        let mut carries_field = false;
        for line in raw.lines() {
            if line.starts_with(':') {
                // A comment: no data, no frame identity.
                continue;
            } else if let Some(value) = line.strip_prefix("event: ") {
                event = Some(value.to_string());
                carries_field = true;
            } else if let Some(value) = line.strip_prefix("data: ") {
                data = Some(value);
                carries_field = true;
            } else if line.trim().is_empty() {
                // A blank line inside a block is not a field.
            } else {
                // `id:`, `retry:`, any other line: a stream this comparator
                // was not written for. Refuse rather than call it equal.
                return None;
            }
        }
        if !carries_field {
            // Only comments and blank lines: a keep-alive, not an event.
            continue;
        }
        let data = match data? {
            "[DONE]" => SseData::Done,
            payload => SseData::Json(normalize_rank_local_refusals(normalize_volatile(
                serde_json::from_str(payload).ok()?,
            ))),
        };
        blocks.push(SseBlock { event, data });
    }
    Some(DecodedBody::Sse(blocks))
}

/// The wave-wide completion-record witness shared by both dispatch paths.
pub(super) struct RecordWitness {
    pub(super) ranks: usize,
    pub(super) digest: String,
    pub(super) frame: i64,
}

/// Why the completion-record witness could not be established. The abort
/// reason is already recorded; `kind` and `message` are the client-facing 502.
pub(super) struct RecordFailure {
    pub(super) kind: &'static str,
    pub(super) message: String,
}

impl RecordFailure {
    pub(super) fn aborted(message: String) -> Self {
        Self {
            kind: "rank_world_aborted",
            message,
        }
    }

    pub(super) fn disagrees(message: String) -> Self {
        Self {
            kind: "rank_world_disagrees",
            message,
        }
    }

    pub(super) fn kind(&self) -> &'static str {
        self.kind
    }

    pub(super) fn message(&self) -> &str {
        &self.message
    }
}

/// Read every rank's live completion-record table and require one digest and
/// frame across the world. Only a wave whose every lane answered 200 gets this
/// witness: a per-lane sampling failure has no publication to compare.
pub(super) fn record_witness(ports: &[u16], world: &RankWorld) -> Result<RecordWitness, RecordFailure> {
    let mut digests = Vec::with_capacity(ports.len());
    for (rank, port) in ports.iter().enumerate() {
        match inner_get(*port, "/internal/record") {
            Ok(body) => {
                let value: serde_json::Value = match serde_json::from_slice(&body) {
                    Ok(value) => value,
                    Err(error) => {
                        world.abort(rank, format!("rank {rank} record is not JSON: {error}"));
                        return Err(RecordFailure::aborted(format!(
                            "rank {rank} record is not JSON; no text was published"
                        )));
                    }
                };
                let digest = value
                    .get("digest")
                    .and_then(|d| d.as_str())
                    .unwrap_or("")
                    .to_string();
                let frame = value.get("frame").and_then(|f| f.as_i64()).unwrap_or(-1);
                digests.push((digest, frame));
            }
            Err(error) => {
                world.abort(rank, format!("rank {rank} record read failed: {error}"));
                return Err(RecordFailure::aborted(format!(
                    "rank {rank} record read failed: {error}; no text was published"
                )));
            }
        }
    }
    let Some((first_digest, first_frame)) = digests.first().cloned() else {
        world.abort(0, "rank 0 published no completion record digest");
        return Err(RecordFailure::aborted(
            "rank 0 published no completion record digest; no text was published".to_string(),
        ));
    };
    if first_digest.is_empty() {
        world.abort(0, "rank 0 published no completion record digest");
        return Err(RecordFailure::aborted(
            "rank 0 published no completion record digest; no text was published".to_string(),
        ));
    }
    for (rank, (digest, frame)) in digests.iter().enumerate().skip(1) {
        if digest != &first_digest || *frame != first_frame {
            world.abort(
                rank,
                format!("rank {rank} completion record disagrees with rank 0"),
            );
            return Err(RecordFailure::disagrees(format!(
                "rank {rank} completion record {digest} (frame {frame}) disagrees with rank 0 \
                 {first_digest} (frame {first_frame}); no text was published"
            )));
        }
    }
    Ok(RecordWitness {
        ranks: digests.len(),
        digest: first_digest,
        frame: first_frame,
    })
}

/// Every rank's answer for one witness read: a buffered cohort's lane records
/// or one finished streaming lane's record.
pub(super) struct CohortWitness {
    pub(super) ranks: usize,
    pub(super) lanes: usize,
    pub(super) digest: String,
}

/// What the cohort witness read established.
pub(super) enum CohortOutcome {
    /// Every rank reported one digest over the same named lane records.
    Agrees(CohortWitness),
    /// The named records cannot witness the read: a lane record is missing,
    /// ambiguous, or inexact. The caller keeps body/status agreement and says
    /// so; nothing is aborted on absent evidence.
    Unavailable(String),
    /// A read failed or the ranks' records disagree; the world is aborted.
    Failed(RecordFailure),
}

/// Read each rank's record of exactly the stamps the caller names, and require
/// one digest across the world.
///
/// The stamps are the witness: a rank writes each lane's record once, at that
/// lane's finalization, keyed by the stamp the front put on the lane. The
/// buffered `Initial` dispatcher names the whole cohort's stamps before it
/// publishes; the streaming dispatcher names one finished lane's stamp and
/// commits that lane on its own result. Either way the digest covers exactly
/// the records named and nothing the running wave inserts later: a record is
/// frozen at finalization, so a join finishing another lane cannot change it.
/// The whole-table `/internal/record` digest is deliberately not used here: it
/// is untagged, and a wave that finishes other lanes advances it.
///
/// The read is one internal GET per rank, answered by the rank's front from the
/// shared witness table (`serve/front.rs`) even while the wave runs; only the
/// dispatch route would wait for a wave-idle boundary. Serving it early does
/// not weaken the evidence: the record it names is frozen at finalization
/// .
pub(super) fn cohort_record_witness(ports: &[u16], stamps: &[&str], world: &RankWorld) -> CohortOutcome {
    debug_assert!(
        stamps.iter().all(|stamp| !stamp.contains(',')),
        "a stamp cannot contain the query separator"
    );
    let query = format!("/internal/lane?stamps={}", stamps.join(","));
    let mut digests = Vec::with_capacity(ports.len());
    for (rank, port) in ports.iter().enumerate() {
        match inner_get_status(*port, &query) {
            Ok((200, body)) => {
                let value: serde_json::Value = match serde_json::from_slice(&body) {
                    Ok(value) => value,
                    Err(error) => {
                        world.abort(
                            rank,
                            format!("rank {rank} cohort record is not JSON: {error}"),
                        );
                        return CohortOutcome::Failed(RecordFailure::aborted(format!(
                            "rank {rank} cohort record is not JSON; no text was published"
                        )));
                    }
                };
                let lanes = value
                    .get("lanes")
                    .and_then(|lanes| lanes.as_u64())
                    .and_then(|lanes| usize::try_from(lanes).ok())
                    .unwrap_or(0);
                let exact = value
                    .get("exact")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                let digest = value
                    .get("digest")
                    .and_then(|digest| digest.as_str())
                    .unwrap_or("")
                    .to_string();
                if lanes != stamps.len() || digest.is_empty() {
                    world.abort(
                        rank,
                        format!(
                            "rank {rank} answered {lanes} cohort lane records for {} lanes",
                            stamps.len()
                        ),
                    );
                    return CohortOutcome::Failed(RecordFailure::aborted(format!(
                        "rank {rank} answered {lanes} cohort lane records for {} lanes; no text \
                         was published",
                        stamps.len()
                    )));
                }
                if !exact {
                    return CohortOutcome::Unavailable(format!(
                        "rank {rank}'s record for the cohort is not exact (a suppressed terminal \
                         id)"
                    ));
                }
                digests.push(digest);
            }
            Ok((404, _)) => {
                return CohortOutcome::Unavailable(format!(
                    "rank {rank} has no record for every lane of the cohort"
                ));
            }
            Ok((status, _)) => {
                world.abort(
                    rank,
                    format!("rank {rank} cohort record read answered {status}"),
                );
                return CohortOutcome::Failed(RecordFailure::aborted(format!(
                    "rank {rank} cohort record read answered {status}; no text was published"
                )));
            }
            Err(error) => {
                world.abort(
                    rank,
                    format!("rank {rank} cohort record read failed: {error}"),
                );
                return CohortOutcome::Failed(RecordFailure::aborted(format!(
                    "rank {rank} cohort record read failed: {error}; no text was published"
                )));
            }
        }
    }
    let Some(first) = digests.first().cloned() else {
        world.abort(0, "no rank published a cohort lane record");
        return CohortOutcome::Failed(RecordFailure::aborted(
            "no rank published a cohort lane record; no text was published".to_string(),
        ));
    };
    for (rank, digest) in digests.iter().enumerate().skip(1) {
        if digest != &first {
            world.abort(
                rank,
                format!("rank {rank} cohort lane records disagree with rank 0"),
            );
            return CohortOutcome::Failed(RecordFailure::disagrees(format!(
                "rank {rank} cohort lane record {digest} disagrees with rank 0 {first}; no text \
                 was published"
            )));
        }
    }
    CohortOutcome::Agrees(CohortWitness {
        ranks: digests.len(),
        lanes: stamps.len(),
        digest: first,
    })
}

/// What a lane's body disagreement means for the whole world.
pub(super) enum Disagreement {
    /// Nothing was published, every rank answered 200, and every rank's live
    /// completion table has the same digest and frame. The ranks committed the
    /// same token rows, so the device state advanced identically; only a
    /// rendered value differed. The request still gets its typed 502, but the
    /// world stays up for the next wave.
    MetadataOnly(RecordWitness),
    /// The witness was attempted and failed; `record_witness` already aborted
    /// the world and its typed failure is the client answer.
    WitnessFailure(RecordFailure),
    /// The device state is unproven (not every rank answered 200, something was
    /// already published, or this path has no witness). Abort the world.
    Abort,
}

/// Classify a lane disagreement from the only evidence that survives it: the
/// ranks' completion-record witness. A publish attempt that already put bytes
/// on a client never qualifies, even if the witness agrees.
pub(super) fn classify_disagreement(
    ports: &[u16],
    world: &RankWorld,
    all_ok: bool,
    published: bool,
) -> Disagreement {
    if !all_ok || published {
        return Disagreement::Abort;
    }
    match record_witness(ports, world) {
        Ok(witness) => Disagreement::MetadataOnly(witness),
        Err(failure) => Disagreement::WitnessFailure(failure),
    }
}

/// One rank's answer to the front's internal lane-record read. The record is a
/// digest over the lane's committed token ids, never the ids themselves, so the
/// internal surface exposes no model bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct LaneRecord {
    pub(super) digest: String,
    pub(super) tokens: usize,
    pub(super) usage: usize,
}

/// Read one rank's lane record for a front-assigned request stamp.
///
/// The record is exact only when the rank marked it so: a dense lane whose
/// request suppressed a terminal id (`ignore_eos`/`min_tokens`) cannot prove
/// the intermediate sampled ids from its published answer, so it says
/// `exact: false` and the caller falls back to the body comparison.
pub(super) fn read_lane_record(port: u16, stamp: &str) -> Option<LaneRecord> {
    let body = inner_get(port, &format!("/internal/lane?stamp={stamp}")).ok()?;
    let value: serde_json::Value = serde_json::from_slice(&body).ok()?;
    if value.get("exact").and_then(serde_json::Value::as_bool) != Some(true) {
        return None;
    }
    Some(LaneRecord {
        digest: value.get("digest")?.as_str()?.to_string(),
        tokens: usize::try_from(value.get("tokens")?.as_u64()?).ok()?,
        usage: usize::try_from(value.get("usage")?.as_u64()?).ok()?,
    })
}

/// The front-assigned identity of one lane, exactly as the rank parsed it.
pub(super) fn request_stamp(request: &Request) -> Option<&str> {
    request.headers.iter().rev().find_map(|(name, value)| {
        name.eq_ignore_ascii_case(STAMP_HEADER)
            .then_some(value.as_str())
    })
}

/// The evidence that a continuous lane's disagreement is metadata-only.
pub(super) enum LaneEvidence {
    /// Every rank agrees on one digest over the named lane records: each
    /// lane's committed token ids, read by the front's stamp. The buffered
    /// `Initial` dispatcher reads the cohort's set; a streaming `Initial` lane
    /// reads its own before it publishes, so the evidence is available here;
    /// a `Join` does not use this variant.
    Cohort { digest: String, lanes: usize },
    /// Every rank's own lane record reports the same digest over the committed
    /// token ids. This is the join's primary witness: it is carried rank-side
    /// whether or not the client asked for token ids.
    Tokens { digest: String, tokens: usize },
    /// The lane record was unavailable, so the fallback compared the normalized
    /// bodies outside the metadata whitelist. It proves only that every sampled
    /// byte this front can see agrees; it is not token-row evidence.
    Bodies,
}

impl LaneEvidence {
    /// The clause a 502 and the `Rank diverge` line carry: why the world stays
    /// up and what the difference therefore was.
    pub(super) fn reason(&self) -> String {
        match self {
            LaneEvidence::Cohort { digest, lanes } => format!(
                "every rank agrees on cohort lane-record digest {} over {lanes} lanes, so the \
                 ranks committed the same token rows",
                &digest[..digest.len().min(16)]
            ),
            LaneEvidence::Tokens { digest, tokens } => format!(
                "every rank's lane record digest {} over {tokens} committed token ids agrees, so \
                 the ranks committed the same token rows",
                &digest[..digest.len().min(16)]
            ),
            LaneEvidence::Bodies => "the lane record was unavailable, so the fallback compared \
                                      the bodies outside the metadata whitelist; every sampled \
                                      byte agrees"
                .to_string(),
        }
    }
}

/// What an `Initial` lane's pre-publish witness read established (the buffered
/// dispatcher reads the whole cohort's records in one read).
#[derive(Clone, Copy)]
pub(super) enum InitialWitness<'a> {
    /// Every rank's record for the named lane(s) agrees.
    Agrees(&'a CohortWitness),
    /// The read ran but no exact record covered every named lane; the body
    /// whitelist decides, exactly as a join's fallback does.
    Unavailable,
    /// No witness read was attempted for this lane (its dispatcher's
    /// preconditions did not hold: not every lane was a generation, a lane was
    /// refused or canceled, an answer was missing or not 200, or the lane has
    /// no stamp): the disagreement is unproven and aborts.
    NotAttempted,
}

/// What a continuous lane disagreement means for the world.
pub(super) enum ContinuousVerdict {
    /// One lane gets its typed 502; the world stays up.
    MetadataOnly(LaneEvidence),
    /// The device state is unproven. Abort the world; `rank` and `site` name
    /// the first rank whose evidence failed (which may be a rank whose body
    /// agreed with rank 0 but whose lane record did not).
    Abort { rank: usize, site: String },
}

/// The body-whitelist gate a continuous cohort falls back to when no exact
/// record covers it: every differing rank answered 200 and agrees outside
/// [`METADATA_ONLY_KEYS`]. Returns the first rank that fails, with its
/// divergence site.
pub(super) fn first_body_disagreement(
    first: &Response,
    differing: &[(usize, &Response)],
) -> Option<(usize, String)> {
    let fallback = || {
        differing
            .first()
            .map(|(rank, response)| (*rank, divergence_site(&first.body, &response.body)))
            .unwrap_or((0, String::new()))
    };
    if first.status != 200 {
        return Some(fallback());
    }
    for (rank, response) in differing {
        if response.status != 200 || !sampled_content_agrees(&first.body, &response.body) {
            return Some((*rank, divergence_site(&first.body, &response.body)));
        }
    }
    None
}

/// Classify a continuous lane disagreement from every rank's answer.
///
/// An `Initial` lane's witness is its own lane record, read before this
/// classification ([`cohort_record_witness`]); the buffered dispatcher reads the
/// whole cohort's records instead. A metadata-only difference is one whose
/// records agree, and `initial` carries that result. A record is written once at
/// its lane's finalization, so the running wave cannot advance it; the shared
/// completion table is not consulted for this decision.
///
/// A join has two gates, and both must pass:
///
/// 1. Every differing rank's normalized body must agree outside the
///    metadata-only whitelist. Every other key, including `usage`,
///    `finish_reason`, logprobs and tool-call names, must match exactly; a text
///    difference on any rank aborts.
/// 2. Every rank's own lane record (`/internal/lane?stamp=...`) must agree
///    when all of them are exact. The record is a digest over the lane's
///    committed token ids, recorded rank-side whatever the client asked for,
///    so it catches divergent rows that a rendered body hides. One differing
///    record aborts the world.
///
/// When a record is unavailable (a lane type that does not record one, or an
/// inexact suppressed-terminal lane) the body gate is the fallback witness;
/// it proves only that every sampled byte this front can see agrees.
///
/// A lane that already published a frame never qualifies: those bytes cannot
/// be retracted.
pub(super) fn classify_continuous_disagreement(
    kind: crate::continuous::CohortKind,
    ports: &[u16],
    first: &Response,
    differing: &[(usize, &Response)],
    initial: InitialWitness<'_>,
    published: bool,
    stamp: Option<&str>,
) -> ContinuousVerdict {
    let first_differing = differing
        .first()
        .map(|(rank, response)| (*rank, divergence_site(&first.body, &response.body)));
    if published {
        let (rank, site) = first_differing.unwrap_or((0, String::new()));
        return ContinuousVerdict::Abort { rank, site };
    }
    match kind {
        crate::continuous::CohortKind::Initial => match initial {
            InitialWitness::Agrees(witness) => {
                ContinuousVerdict::MetadataOnly(LaneEvidence::Cohort {
                    digest: witness.digest.clone(),
                    lanes: witness.lanes,
                })
            }
            InitialWitness::Unavailable => match first_body_disagreement(first, differing) {
                Some((rank, site)) => ContinuousVerdict::Abort { rank, site },
                None => ContinuousVerdict::MetadataOnly(LaneEvidence::Bodies),
            },
            InitialWitness::NotAttempted => {
                let (rank, site) = first_differing.unwrap_or((0, String::new()));
                ContinuousVerdict::Abort { rank, site }
            }
        },
        crate::continuous::CohortKind::Join => {
            // The ticket's hard line holds whatever the lane record says: any
            // text difference on any differing rank aborts. A record that
            // disagreed with its own body would be contradictory evidence, not
            // a licence to keep the world up.
            if let Some((rank, site)) = first_body_disagreement(first, differing) {
                return ContinuousVerdict::Abort { rank, site };
            }
            if let Some(stamp) = stamp {
                let records: Vec<Option<LaneRecord>> = ports
                    .iter()
                    .map(|port| read_lane_record(*port, stamp))
                    .collect();
                if records.iter().all(Option::is_some) {
                    let records: Vec<LaneRecord> = records.into_iter().flatten().collect();
                    let first_record = &records[0];
                    let mismatch = records.iter().position(|record| {
                        record.digest != first_record.digest
                            || record.tokens != first_record.tokens
                            || record.usage != first_record.usage
                    });
                    return match mismatch {
                        None => ContinuousVerdict::MetadataOnly(LaneEvidence::Tokens {
                            digest: first_record.digest.clone(),
                            tokens: first_record.tokens,
                        }),
                        Some(rank) => ContinuousVerdict::Abort {
                            rank,
                            site: format!(
                                "lane record {} ({} tokens) vs rank 0 {} ({} tokens)",
                                &records[rank].digest[..records[rank].digest.len().min(16)],
                                records[rank].tokens,
                                &first_record.digest[..first_record.digest.len().min(16)],
                                first_record.tokens
                            ),
                        },
                    };
                }
            }
            ContinuousVerdict::MetadataOnly(LaneEvidence::Bodies)
        }
    }
}

/// The keys whose string values carry generated text. Derived from the
/// renderers' conventions, like [`normalize_volatile`]. This list is **not**
/// the difference rule: [`METADATA_ONLY_KEYS`] is. It only decides whether a
/// body carries a positive sample at all; an empty sample proves nothing about
/// a generation, so it never counts.
pub(super) const SAMPLED_TEXT_KEYS: &[&str] = &[
    "arguments",
    "content",
    "delta",
    "output_text",
    "partial_json",
    "reasoning",
    "reasoning_content",
    "response",
    "text",
    "thinking",
];

/// Keys that may differ between two ranks without changing which tokens they
/// sampled. This is a whitelist, never a blacklist: every key not named here
/// must match exactly, including `usage`, `finish_reason`, logprobs, a tool
/// call's `function.name`, `refusal` and any renderer key this list does not
/// know. [`normalize_volatile`] already neutralises rank-minted ids, clocks and
/// measurements before the comparison, so they need no entry.
///
/// `model` is a configuration string, and `sequence_number` is a frame ordinal
/// the renderer derives from its own emission count; neither can prove which
/// tokens the device committed.
pub(super) const METADATA_ONLY_KEYS: &[&str] = &["model", "sequence_number"];

/// Whether two rank bodies agree outside [`METADATA_ONLY_KEYS`].
///
/// This is the join's fallback when no rank-side lane record is available. It
/// decodes with the same framing and normalisation as [`compare_bodies`], then
/// requires every non-whitelisted value to match exactly. An empty sample
/// proves nothing about a generation - no token byte was rendered to compare -
/// so it never counts and the strict abort stays.
pub(super) fn sampled_content_agrees(first: &[u8], other: &[u8]) -> bool {
    let (Some(first), Some(other)) = (decode_body(first), decode_body(other)) else {
        return false;
    };
    if !body_has_sample(&first) || !body_has_sample(&other) {
        return false;
    }
    metadata_only_agrees(&first, &other)
}

/// Whether a decoded body carries at least one non-empty generated-text
/// fragment: the positive-sample guard for the fallback.
pub(super) fn body_has_sample(body: &DecodedBody) -> bool {
    match body {
        DecodedBody::Json(value) => value_has_sample(value),
        DecodedBody::Ndjson(lines) => lines.iter().any(value_has_sample),
        DecodedBody::Sse(blocks) => blocks.iter().any(|block| match &block.data {
            SseData::Json(value) => value_has_sample(value),
            SseData::Done => false,
        }),
    }
}

pub(super) fn value_has_sample(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Object(map) => map.iter().any(|(key, value)| match value {
            serde_json::Value::String(text) if SAMPLED_TEXT_KEYS.contains(&key.as_str()) => {
                !text.is_empty()
            }
            _ => value_has_sample(value),
        }),
        serde_json::Value::Array(items) => items.iter().any(value_has_sample),
        _ => false,
    }
}

pub(super) fn metadata_only_agrees(first: &DecodedBody, other: &DecodedBody) -> bool {
    match (first, other) {
        (DecodedBody::Json(first), DecodedBody::Json(other)) => {
            value_agrees_outside_metadata(first, other)
        }
        (DecodedBody::Ndjson(first), DecodedBody::Ndjson(other)) => {
            first.len() == other.len()
                && first
                    .iter()
                    .zip(other)
                    .all(|(first, other)| value_agrees_outside_metadata(first, other))
        }
        (DecodedBody::Sse(first), DecodedBody::Sse(other)) => {
            first.len() == other.len()
                && first.iter().zip(other).all(|(first, other)| {
                    first.event == other.event
                        && match (&first.data, &other.data) {
                            (SseData::Done, SseData::Done) => true,
                            (SseData::Json(first), SseData::Json(other)) => {
                                value_agrees_outside_metadata(first, other)
                            }
                            _ => false,
                        }
                })
        }
        _ => false,
    }
}

pub(super) fn value_agrees_outside_metadata(first: &serde_json::Value, other: &serde_json::Value) -> bool {
    match (first, other) {
        (serde_json::Value::Object(first), serde_json::Value::Object(other)) => {
            // A whitelisted key may be present on one side and absent on the
            // other: a renderer that only sometimes emits `model` is a
            // rendering difference, not a sampled one. Every other key must
            // exist on both sides and agree.
            let is_metadata = |key: &str| METADATA_ONLY_KEYS.contains(&key);
            let first_required = first
                .keys()
                .filter(|key| !is_metadata(key.as_str()))
                .count();
            let other_required = other
                .keys()
                .filter(|key| !is_metadata(key.as_str()))
                .count();
            first_required == other_required
                && first
                    .iter()
                    .filter(|(key, _)| !is_metadata(key.as_str()))
                    .all(|(key, value)| {
                        other.get(key).is_some_and(|other_value| {
                            value_agrees_outside_metadata(value, other_value)
                        })
                    })
        }
        (serde_json::Value::Array(first), serde_json::Value::Array(other)) => {
            first.len() == other.len()
                && first
                    .iter()
                    .zip(other)
                    .all(|(first, other)| value_agrees_outside_metadata(first, other))
        }
        _ => first == other,
    }
}

pub(super) fn wait_ready(ports: &[u16], world: &RankWorld) -> anyhow::Result<()> {
    let deadline = Instant::now() + READY_TIMEOUT;
    let mut up = vec![false; ports.len()];
    while !up.iter().all(|u| *u) {
        if crate::serve::shutdown::requested() {
            return Err(crate::serve::shutdown::error());
        }
        if let Some(reason) = world.abort_reason() {
            anyhow::bail!("the rank world aborted before every rank served: {reason}");
        }
        for (rank, port) in ports.iter().enumerate() {
            if up[rank] {
                continue;
            }
            if probe(*port) {
                up[rank] = true;
            }
        }
        if up.iter().all(|ready| *ready) {
            return Ok(());
        }
        if Instant::now() >= deadline {
            let missing: Vec<usize> = up
                .iter()
                .enumerate()
                .filter(|(_, ready)| !**ready)
                .map(|(rank, _)| rank)
                .collect();
            anyhow::bail!(
                "rank servers {missing:?} did not open their ports within {READY_TIMEOUT:?}"
            );
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    Ok(())
}

pub(super) fn probe(port: u16) -> bool {
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ =
        stream.write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    let mut buf = [0u8; 64];
    matches!(stream.read(&mut buf), Ok(n) if n > 0)
}

/// How two rank bodies compare after the framing decode.
#[derive(Debug, PartialEq)]
pub(super) enum BodyAgreement {
    Agree,
    /// Both sides decoded and their decoded content differs (a different JSON
    /// value, NDJSON line, SSE frame, or a different framing).
    Disagree,
    /// At least one side has no decoded form: the content cannot be compared.
    /// This is never a content difference by itself.
    Undecodable,
}

/// Compare two rank responses after replacing every field a rank necessarily
/// mints differently. The model's choices, usage, frame sequence and completion
/// record are still compared exactly; only per-rank bookkeeping is normalised.
///
/// A body with no decoded form on either side is [`BodyAgreement::Undecodable`]
/// rather than a disagreement: it proves nothing about the content, so it never
/// aborts the world. Two blank bodies are both "no content" and agree.
pub(super) fn compare_bodies(a: &[u8], b: &[u8]) -> BodyAgreement {
    if a == b {
        return BodyAgreement::Agree;
    }
    let blank = |body: &[u8]| body.iter().all(u8::is_ascii_whitespace);
    match (blank(a), blank(b)) {
        (true, true) => return BodyAgreement::Agree, // neither carries content
        (true, false) | (false, true) => return BodyAgreement::Disagree,
        (false, false) => {}
    }
    match (decode_body(a), decode_body(b)) {
        (Some(a), Some(b)) if a == b => BodyAgreement::Agree,
        (Some(_), Some(_)) => BodyAgreement::Disagree,
        _ => BodyAgreement::Undecodable,
    }
}

/// The boolean view of [`compare_bodies`] the tests use: only a proven content
/// agreement counts. A four-rank test must use the same normalisation the front
/// uses; production lanes use the three-way verdict so an undecodable body
/// never aborts the world.
#[cfg(test)]
pub(crate) fn bodies_agree(a: &[u8], b: &[u8]) -> bool {
    matches!(compare_bodies(a, b), BodyAgreement::Agree)
}

/// What one lane's rank answer means for the world.
#[derive(Debug, PartialEq)]
pub(super) enum RankComparison {
    Agree,
    Differs,
    Undecodable,
}

pub(super) fn compare_rank(first: &Response, other: &Response, streaming: bool) -> RankComparison {
    if streaming && is_event_stream_response(first) && is_event_stream_response(other) {
        if response_status_line(&first.raw) != response_status_line(&other.raw)
            || response_content_type(&first.raw) != response_content_type(&other.raw)
        {
            return RankComparison::Differs;
        }
    } else if first.status != other.status {
        return RankComparison::Differs;
    }
    match compare_bodies(&first.body, &other.body) {
        BodyAgreement::Agree => RankComparison::Agree,
        BodyAgreement::Disagree => RankComparison::Differs,
        BodyAgreement::Undecodable => RankComparison::Undecodable,
    }
}

/// How one lane's rank answers compare with rank 0's. A proven content
/// difference wins over an undecodable one, whatever the rank order.
pub(super) enum LaneComparison {
    Agree,
    /// Every rank whose normalized body differs from rank 0's, in rank order.
    /// The classifier must decide on all of them: a difference on rank 1 must
    /// never mask a real sampling difference on rank 3.
    Differs {
        ranks: Vec<(usize, String)>,
    },
    Undecodable {
        rank: usize,
        site: String,
    },
}

pub(super) fn compare_lane<'a>(
    first: &Response,
    others: impl IntoIterator<Item = (usize, &'a Response)>,
    streaming: bool,
) -> LaneComparison {
    let mut undecodable = None;
    let mut differing = Vec::new();
    for (rank, other) in others {
        match compare_rank(first, other, streaming) {
            RankComparison::Agree => {}
            RankComparison::Differs => {
                differing.push((rank, divergence_site(&first.body, &other.body)));
            }
            RankComparison::Undecodable => {
                if undecodable.is_none() {
                    undecodable = Some((rank, divergence_site(&first.body, &other.body)));
                }
            }
        }
    }
    if !differing.is_empty() {
        return LaneComparison::Differs { ranks: differing };
    }
    match undecodable {
        Some((rank, site)) => LaneComparison::Undecodable { rank, site },
        None => LaneComparison::Agree,
    }
}

/// Rank bodies this front could not compare because at least one had no
/// decoded form. Process-local; the warn line carries the running value.
pub(super) static UNVERIFIED_BODIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn note_unverified_body() -> u64 {
    UNVERIFIED_BODIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// The placeholder a minted id becomes on every rank. Keeping an id-shaped
/// value (rather than deleting the field) still catches a body that omits the
/// id or puts a non-id there.
pub(super) const EMBER_ID: &str = "<ember-id>";

/// Normalise the fields a rank mints per process or per request.
///
/// The rules are derived from the renderers' conventions, not a hand-kept path
/// or prefix list:
///
/// * **ids**: a field named `id`, `item_id`, `call_id`, `tool_call_id` or
///   `tool_use_id` whose string matches [`is_minted_id`]. That grammar is
///   `[family]-ember-[hex]`, where the family is whatever the renderer chose,
///   with the two wrappers the protocol layer adds around it
///   (`item_<id>_<index>`, `call_<id>_<index>`). A new renderer family needs no
///   change here.
/// * **wall clocks**: `created` (OpenAI seconds) and `created_at` (Responses
///   seconds, Ollama RFC 3339.
/// * **measurements**: any `*_ms`, `*_seconds` or `*_duration` (`ttft_ms`,
///   `itl_ms`, `replay_seconds`, Ollama's `total_duration`/`eval_duration`/....
/// * **Engram warm progress**: `engram_warm.state` and
///   `engram_warm.resident_bytes`. The pass is process-wide background work,
///   and the rank fronts answer `/health` on their own threads: one probe's
///   four polls can sample different resident bytes or straddle the finish.
///   The planned `total_bytes` is identical across ranks by construction, so
///   a different total is a real plan/shard divergence and stays exact. Rank
///   0's body is the one the world publishes.
/// * **catalogue seed progress**: an object that carries `graphs_ready` is a
///   rank's own `/health` seed report. The four rank-local fields are removed
///   and their exact sum is inserted as `graphs_total`: rank fronts answer at
///   different seed instants, but the catalogue plan is shared, so a different
///   total is a real divergence. [`health::take_seed_progress`] documents the
///   rule; the world publishes one merged answer ([`health::merge_body`]).
///
/// Everything else - answers, usage, `sequence_number`, token counts, finish
/// reasons - is compared exactly.
pub(super) fn normalize_volatile(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(mut map) => {
            // The four `graphs_*` fields are rank-local seed progress; only
            // their exact catalogue total is shared by the world.
            let graphs_total = if map.contains_key("graphs_ready") {
                health::take_seed_progress(&mut map)
            } else {
                None
            };
            let mut normalized: serde_json::Map<String, serde_json::Value> = map
                .into_iter()
                .map(|(key, value)| {
                    let value = if is_timestamp_field(&key) || is_measurement_field(&key) {
                        serde_json::Value::Null
                    } else if is_id_field(&key) {
                        match &value {
                            serde_json::Value::String(id) if is_minted_id(id) => {
                                serde_json::Value::String(EMBER_ID.into())
                            }
                            _ => normalize_volatile(value),
                        }
                    } else if key == "ember" {
                        health::normalize_ember_diagnostics(value)
                    } else if key == "engram_warm" {
                        health::normalize_engram_warm(value)
                    } else {
                        normalize_volatile(value)
                    };
                    (key, value)
                })
                .collect();
            if let Some(total) = graphs_total {
                normalized.insert("graphs_total".to_string(), serde_json::Value::from(total));
            }
            serde_json::Value::Object(normalized)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(normalize_volatile).collect())
        }
        other => other,
    }
}

pub(super) fn is_id_field(key: &str) -> bool {
    matches!(
        key,
        "id" | "item_id" | "call_id" | "tool_call_id" | "tool_use_id"
    )
}

pub(super) fn is_timestamp_field(key: &str) -> bool {
    matches!(key, "created" | "created_at")
}

pub(super) fn is_measurement_field(key: &str) -> bool {
    key.ends_with("_ms") || key.ends_with("_seconds") || key.ends_with("_duration")
}

/// Whether `value` is an id this crate's renderers minted.
///
/// Two conventions exist:
///
/// * a per-request id `<family>-ember-<hex>`, optionally wrapped by the
///   Responses item form `item_<id>_<index>` or the native tool-call form
///   `call_<id>_<index>`. Only the convention is checked, so every current and
///   future family is covered: `chatcmpl`, `cmpl`, `msg`, `resp`, `call`, the
///   Responses item id (`item_resp-...`), and a tool-call id derived from any
///   of them;
/// * the model card's process id `modelperm-<created-seconds>-<index>`.
///
/// A model id (`gpt-4o`) and an id that merely ends in `_0` never match.
pub(super) fn is_minted_id(value: &str) -> bool {
    if let Some(rest) = value.strip_prefix("modelperm-") {
        return rest.rsplit_once('-').is_some_and(|(created, index)| {
            !created.is_empty()
                && created.bytes().all(|b| b.is_ascii_digit())
                && !index.is_empty()
                && index.bytes().all(|b| b.is_ascii_digit())
        });
    }
    let core = peel_minted_wrapper(value);
    let Some((family, hex)) = core.rsplit_once("-ember-") else {
        return false;
    };
    !family.is_empty()
        && family
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        && !hex.is_empty()
        && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(super) fn peel_minted_wrapper(value: &str) -> &str {
    for prefix in ["item_", "call_"] {
        if let Some(rest) = value.strip_prefix(prefix) {
            if let Some((inner, index)) = rest.rsplit_once('_') {
                if !index.is_empty() && index.bytes().all(|b| b.is_ascii_digit()) {
                    return inner;
                }
            }
        }
    }
    value
}

/// The first JSON path where two disagreeing decoded bodies differ, with the
/// volatile fields already normalised. Used only for the abort log: it names
/// the field an operator must look at instead of only the byte counts.
pub(super) fn first_divergence(a: &[u8], b: &[u8]) -> String {
    match (decode_body(a), decode_body(b)) {
        (Some(DecodedBody::Json(a)), Some(DecodedBody::Json(b))) => json_divergence("$", &a, &b),
        (Some(DecodedBody::Ndjson(a)), Some(DecodedBody::Ndjson(b))) => {
            if a.len() != b.len() {
                return format!("$ ({} vs {} NDJSON lines)", a.len(), b.len());
            }
            for (index, (a, b)) in a.iter().zip(b.iter()).enumerate() {
                if a != b {
                    return json_divergence(&format!("$line[{index}]"), a, b);
                }
            }
            "$".to_string()
        }
        (Some(DecodedBody::Sse(a)), Some(DecodedBody::Sse(b))) => {
            if a.len() != b.len() {
                return format!("$ ({} vs {} SSE frames)", a.len(), b.len());
            }
            for (index, (a, b)) in a.iter().zip(b.iter()).enumerate() {
                if a.event != b.event {
                    return format!("$frame[{index}].event");
                }
                match (&a.data, &b.data) {
                    (SseData::Json(a), SseData::Json(b)) if a != b => {
                        return json_divergence(&format!("$frame[{index}].data"), a, b);
                    }
                    (SseData::Done, SseData::Done) => {}
                    (SseData::Json(_), SseData::Json(_)) => {}
                    _ => return format!("$frame[{index}].data"),
                }
            }
            "$".to_string()
        }
        _ => "$ (body framing differs)".to_string(),
    }
}

/// The site of a disagreement: the decoded field path plus the first raw byte
/// at which the two bodies differ.
///
/// The path alone cannot name a disagreement inside one string value - two
/// ranks' typed terminal frames embed different minted lane ids in
/// `error.message`, and every normalised field around them agrees. The byte
/// offset and a short excerpt of each side identify that class without a
/// packet capture.
pub(super) fn divergence_site(a: &[u8], b: &[u8]) -> String {
    format!(
        "{} ({})",
        first_divergence(a, b),
        first_byte_difference(a, b)
    )
}

/// The first byte at which two bodies differ, with a short escaped window from
/// each side around it. Equal lengths are not agreement: the minted-id case
/// that aborted boot 1 differed at a fixed offset inside two 253-byte bodies.
pub(super) fn first_byte_difference(a: &[u8], b: &[u8]) -> String {
    let offset = a
        .iter()
        .zip(b.iter())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| a.len().min(b.len()));
    match (a.get(offset), b.get(offset)) {
        (Some(_), Some(_)) => format!(
            "byte {offset}: {:?} vs {:?}",
            excerpt(a, offset),
            excerpt(b, offset)
        ),
        (None, Some(_)) => format!("byte {offset}: end of body vs {:?}", excerpt(b, offset)),
        (Some(_), None) => format!("byte {offset}: {:?} vs end of body", excerpt(a, offset)),
        (None, None) => format!("byte {offset}: identical prefix and length"),
    }
}

/// A short, printable window of `body` around `offset`. Non-ASCII bytes are
/// escaped so a binary or multibyte difference still reads on one log line.
pub(super) fn excerpt(body: &[u8], offset: usize) -> String {
    const RADIUS: usize = 24;
    let start = offset.saturating_sub(RADIUS);
    let end = offset.saturating_add(RADIUS).min(body.len());
    let mut text = String::new();
    if start > 0 {
        text.push('…');
    }
    for byte in &body[start..end] {
        match *byte {
            b'\\' => text.push_str("\\\\"),
            b'"' => text.push_str("\\\""),
            0x20..=0x7e => text.push(char::from(*byte)),
            other => text.push_str(&format!("\\x{other:02x}")),
        }
    }
    if end < body.len() {
        text.push('…');
    }
    text
}

pub(super) fn json_divergence(path: &str, a: &serde_json::Value, b: &serde_json::Value) -> String {
    match (a, b) {
        (serde_json::Value::Object(a), serde_json::Value::Object(b)) => {
            let mut keys: Vec<&String> = a.keys().chain(b.keys()).collect();
            keys.sort_unstable();
            keys.dedup();
            for key in keys {
                match (a.get(key), b.get(key)) {
                    (Some(a), Some(b)) => {
                        if a != b {
                            return json_divergence(&format!("{path}.{key}"), a, b);
                        }
                    }
                    _ => return format!("{path}.{key}"),
                }
            }
            path.to_string()
        }
        (serde_json::Value::Array(a), serde_json::Value::Array(b)) => {
            if a.len() != b.len() {
                return format!("{path} ({} vs {} items)", a.len(), b.len());
            }
            for (index, (a, b)) in a.iter().zip(b.iter()).enumerate() {
                if a != b {
                    return json_divergence(&format!("{path}[{index}]"), a, b);
                }
            }
            path.to_string()
        }
        _ => path.to_string(),
    }
}

/// Compare two rank SSE bodies through the gate the front actually runs:
/// status line, content type and the decoded body. Test-only; the raw bodies
/// are framed as a rank's `200 text/event-stream` answer.
#[cfg(test)]
pub(crate) fn sse_responses_agree(rank0: &[u8], rank1: &[u8]) -> bool {
    let wrap = |body: &[u8]| {
        let mut raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        raw.extend_from_slice(body);
        parse_response(raw)
    };
    match (wrap(rank0), wrap(rank1)) {
        (Ok(first), Ok(other)) => stream_responses_agree(&first, &other),
        _ => false,
    }
}
