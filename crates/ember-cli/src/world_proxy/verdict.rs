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

/// Why the completion-record witness could not be established. The abort (or a
/// wave failure, for a read that failed after every body agreed) is already
/// recorded; `kind` and `message` are the client-facing error.
pub(super) struct RecordFailure {
    pub(super) kind: &'static str,
    pub(super) message: String,
}

/// The one error code a recorded wave failure answers (`docs/35`).
pub(super) const WAVE_FAILED_KIND: &str = "rank_world_wave_failed";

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

    /// A record *read* failed on a wave whose lanes all answered 200 and
    /// whose bodies agreed: the wave is recorded as failed and the caller
    /// answers only its lanes instead of aborting the world.
    pub(super) fn wave_failed(message: String) -> Self {
        Self {
            kind: WAVE_FAILED_KIND,
            message,
        }
    }

    pub(super) fn kind(&self) -> &'static str {
        self.kind
    }

    pub(super) fn message(&self) -> &str {
        &self.message
    }

    /// Whether this failure is a recorded wave failure rather than an abort.
    pub(super) fn is_wave_failed(&self) -> bool {
        self.kind == WAVE_FAILED_KIND
    }
}

/// Read every rank's live completion-record table and require one digest and
/// frame across the world. Only a wave whose every lane answered 200 gets this
/// witness: a per-lane sampling failure has no publication to compare.
///
/// `wave_scoped` is true at a site that has already proven every lane answered
/// 200 and the bodies agreed ([`compare_lane`] `Agree`): a read failure there
/// is the dispatch's own failure, answered `rank_world_wave_failed`, because no
/// lane ran work its peers did not run. False inside a disagreement
/// classification, where bodies differ and the same read failure cannot prove
/// symmetric work: the read aborts the world. Neither branch writes
/// [`RankWorld::fail_wave`]: that record is rank-written evidence about the
/// whole wave, and a front-side read failure must never become an input to
/// [`recorded_wave_failure`] for a sibling lane.
/// Zero-DOM JSON field extractors matching `serde_json::Value::get(..).and_then(..)`
/// semantics identically: a missing key, non-object root, or wrong-typed value
/// falls back to `None` while invalid JSON still returns `Err`.
macro_rules! ignore_other_json_types {
    ($ret:expr, $($skip:ident),* $(,)?) => {
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("any JSON value")
        }
        ignore_other_json_types!(@arm $ret; bool, visit_bool, bool; $($skip),*);
        ignore_other_json_types!(@arm $ret; i64, visit_i64, i64; $($skip),*);
        ignore_other_json_types!(@arm $ret; u64, visit_u64, u64; $($skip),*);
        ignore_other_json_types!(@arm $ret; f64, visit_f64, f64; $($skip),*);
        ignore_other_json_types!(@arm $ret; str, visit_str, &str; $($skip),*);
        fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> { Ok($ret) }
        fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> { Ok($ret) }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
            Ok($ret)
        }
        ignore_other_json_types!(@map $ret; $($skip),*);
    };
    (@arm $ret:expr; $tag:ident, $method:ident, $ty:ty; $($skip:ident),*) => {
        ignore_other_json_types!(@arm_check $ret; $tag, $method, $ty; [$($skip),*]);
    };
    (@arm_check $ret:expr; $tag:ident, $method:ident, $ty:ty; []) => {
        fn $method<E: serde::de::Error>(self, _: $ty) -> Result<Self::Value, E> { Ok($ret) }
    };
    (@arm_check $ret:expr; bool, $method:ident, $ty:ty; [bool $(, $rest:ident)*]) => {};
    (@arm_check $ret:expr; i64, $method:ident, $ty:ty; [i64 $(, $rest:ident)*]) => {};
    (@arm_check $ret:expr; u64, $method:ident, $ty:ty; [u64 $(, $rest:ident)*]) => {};
    (@arm_check $ret:expr; str, $method:ident, $ty:ty; [str $(, $rest:ident)*]) => {};
    (@arm_check $ret:expr; $tag:ident, $method:ident, $ty:ty; [$head:ident $(, $rest:ident)*]) => {
        ignore_other_json_types!(@arm_check $ret; $tag, $method, $ty; [$($rest),*]);
    };
    (@map $ret:expr; map $(, $rest:ident)*) => {};
    (@map $ret:expr; $head:ident $(, $rest:ident)*) => {
        ignore_other_json_types!(@map $ret; $($rest),*);
    };
    (@map $ret:expr;) => {
        fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            while map.next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?.is_some() {}
            Ok($ret)
        }
    };
}

struct LenientString(Option<String>);
impl<'de> serde::Deserialize<'de> for LenientString {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = LenientString;
            ignore_other_json_types!(LenientString(None), str);
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(LenientString(Some(v.to_owned())))
            }
            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(LenientString(Some(v)))
            }
        }
        d.deserialize_any(V)
    }
}

struct LenientI64(Option<i64>);
impl<'de> serde::Deserialize<'de> for LenientI64 {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = LenientI64;
            ignore_other_json_types!(LenientI64(None), i64, u64);
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(LenientI64(Some(v)))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(LenientI64(i64::try_from(v).ok()))
            }
        }
        d.deserialize_any(V)
    }
}

struct LenientUsize(Option<usize>);
impl<'de> serde::Deserialize<'de> for LenientUsize {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = LenientUsize;
            ignore_other_json_types!(LenientUsize(None), u64);
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(LenientUsize(usize::try_from(v).ok()))
            }
        }
        d.deserialize_any(V)
    }
}

struct LenientBool(Option<bool>);
impl<'de> serde::Deserialize<'de> for LenientBool {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = LenientBool;
            ignore_other_json_types!(LenientBool(None), bool);
            fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(LenientBool(Some(v)))
            }
        }
        d.deserialize_any(V)
    }
}

struct RecordBody {
    digest: String,
    frame: i64,
}
impl Default for RecordBody {
    fn default() -> Self {
        Self {
            digest: String::new(),
            frame: -1,
        }
    }
}
impl<'de> serde::Deserialize<'de> for RecordBody {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = RecordBody;
            ignore_other_json_types!(RecordBody::default(), map);
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut out = RecordBody::default();
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    match key.as_ref() {
                        "digest" => {
                            out.digest = map.next_value::<LenientString>()?.0.unwrap_or_default()
                        }
                        "frame" => out.frame = map.next_value::<LenientI64>()?.0.unwrap_or(-1),
                        _ => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                Ok(out)
            }
        }
        d.deserialize_any(V)
    }
}

#[derive(Default)]
struct CohortBody {
    lanes: usize,
    exact: bool,
    digest: String,
}
impl<'de> serde::Deserialize<'de> for CohortBody {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = CohortBody;
            ignore_other_json_types!(CohortBody::default(), map);
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut out = CohortBody::default();
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    match key.as_ref() {
                        "lanes" => out.lanes = map.next_value::<LenientUsize>()?.0.unwrap_or(0),
                        "exact" => out.exact = map.next_value::<LenientBool>()?.0.unwrap_or(false),
                        "digest" => {
                            out.digest = map.next_value::<LenientString>()?.0.unwrap_or_default()
                        }
                        _ => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                Ok(out)
            }
        }
        d.deserialize_any(V)
    }
}

#[derive(Default)]
struct LaneBody {
    exact: bool,
    digest: Option<String>,
    tokens: Option<usize>,
    usage: Option<usize>,
}
impl<'de> serde::Deserialize<'de> for LaneBody {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = LaneBody;
            ignore_other_json_types!(LaneBody::default(), map);
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut out = LaneBody::default();
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    match key.as_ref() {
                        "exact" => out.exact = map.next_value::<LenientBool>()?.0 == Some(true),
                        "digest" => out.digest = map.next_value::<LenientString>()?.0,
                        "tokens" => out.tokens = map.next_value::<LenientUsize>()?.0,
                        "usage" => out.usage = map.next_value::<LenientUsize>()?.0,
                        _ => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                Ok(out)
            }
        }
        d.deserialize_any(V)
    }
}

/// Issue one read-only internal GET to every rank in parallel while returning
/// the raw responses strictly in rank order `0..ports.len()`.
fn fanout_internal_get(ports: &[u16], path: &str) -> Vec<Result<Response, String>> {
    wire::fanout_get(ports, path)
}

pub(super) fn record_witness(
    ports: &[u16],
    world: &RankWorld,
    wave_scoped: bool,
) -> Result<RecordWitness, RecordFailure> {
    let fail_read = |rank: usize, reason: String| -> RecordFailure {
        let message = format!("{reason}; no text was published");
        if wave_scoped {
            RecordFailure::wave_failed(message)
        } else {
            world.abort(rank, reason);
            RecordFailure::aborted(message)
        }
    };
    let responses = fanout_internal_get(ports, "/internal/record");
    let mut digests = Vec::with_capacity(ports.len());
    for (rank, result) in responses.into_iter().enumerate() {
        match result {
            Ok(resp) if resp.status == 200 => {
                let parsed: RecordBody = match serde_json::from_slice(resp.body()) {
                    Ok(value) => value,
                    Err(error) => {
                        return Err(fail_read(
                            rank,
                            format!("rank {rank} record is not JSON: {error}"),
                        ));
                    }
                };
                digests.push((parsed.digest, parsed.frame));
            }
            Ok(resp) => {
                return Err(fail_read(
                    rank,
                    format!(
                        "rank {rank} record read failed: /internal/record answered {}",
                        resp.status
                    ),
                ));
            }
            Err(error) => {
                return Err(fail_read(
                    rank,
                    format!("rank {rank} record read failed: {error}"),
                ));
            }
        }
    }
    let Some((first_digest, first_frame)) = digests.first().cloned() else {
        return Err(fail_read(
            0,
            "rank 0 published no completion record digest".to_string(),
        ));
    };
    if first_digest.is_empty() {
        return Err(fail_read(
            0,
            "rank 0 published no completion record digest".to_string(),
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
    /// The record read itself failed (transport, non-200, unparseable body,
    /// missing `lanes`, empty digest). Nothing was written to the rank record:
    /// the caller must not commit this cohort and lets the body gate decide:
    /// agreeing or metadata-only bodies give one typed
    /// `rank_world_wave_failed`, a sampled difference aborts. The failure is
    /// local to this cohort's read; a sibling lane's `recorded_wave_failure`
    /// must not see it.
    ReadFailed(String),
    /// The records read fine but disagree: the committed rows differ, so the
    /// world is aborted.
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
/// (`docs/517` §2).
///
/// A read *failure* (transport, non-200, unparseable body, missing `lanes`, an
/// empty digest) is not a divergence: the record simply could not be read.
/// It returns [`CohortOutcome::ReadFailed`] and writes no rank record, so the
/// caller keeps the body gate in charge: agreeing or metadata-only bodies fail
/// only this cohort, while a sampled difference still aborts. The failure stays
/// local to this cohort's read; it must never reach
/// [`recorded_wave_failure`] for a sibling lane. A record that reads fine but
/// disagrees stays a [`CohortOutcome::Failed`] abort.
pub(super) fn cohort_record_witness(
    ports: &[u16],
    stamps: &[&str],
    world: &RankWorld,
) -> CohortOutcome {
    debug_assert!(
        stamps.iter().all(|stamp| !stamp.contains(',')),
        "a stamp cannot contain the query separator"
    );
    let fail_read = |reason: String| -> CohortOutcome {
        CohortOutcome::ReadFailed(format!("{reason}; no text was published"))
    };
    let mut digests = Vec::with_capacity(ports.len());
    if let Some(tables) = crate::serve::local_lane_witness_tables(ports) {
        for (rank, table) in tables.iter().enumerate() {
            match crate::serve::cohort_witness_digest(table, stamps) {
                Some((digest, exact)) => {
                    if digest.is_empty() {
                        return fail_read(format!(
                            "rank {rank} answered {} cohort lane records for {} lanes",
                            stamps.len(),
                            stamps.len()
                        ));
                    }
                    if !exact {
                        return CohortOutcome::Unavailable(format!(
                            "rank {rank}'s record for the cohort is not exact (a suppressed \
                             terminal id)"
                        ));
                    }
                    digests.push(digest);
                }
                None => {
                    return CohortOutcome::Unavailable(format!(
                        "rank {rank} has no record for every lane of the cohort"
                    ));
                }
            }
        }
    } else {
        let query = format!("/internal/lane?stamps={}", stamps.join(","));
        let responses = fanout_internal_get(ports, &query);
        for (rank, result) in responses.into_iter().enumerate() {
            match result {
                Ok(resp) if resp.status == 200 => {
                    let parsed: CohortBody = match serde_json::from_slice(resp.body()) {
                        Ok(value) => value,
                        Err(error) => {
                            return fail_read(format!(
                                "rank {rank} cohort record is not JSON: {error}"
                            ));
                        }
                    };
                    if parsed.lanes != stamps.len() || parsed.digest.is_empty() {
                        return fail_read(format!(
                            "rank {rank} answered {} cohort lane records for {} lanes",
                            parsed.lanes,
                            stamps.len()
                        ));
                    }
                    if !parsed.exact {
                        return CohortOutcome::Unavailable(format!(
                            "rank {rank}'s record for the cohort is not exact (a suppressed \
                             terminal id)"
                        ));
                    }
                    digests.push(parsed.digest);
                }
                Ok(resp) if resp.status == 404 => {
                    return CohortOutcome::Unavailable(format!(
                        "rank {rank} has no record for every lane of the cohort"
                    ));
                }
                Ok(resp) => {
                    return fail_read(format!(
                        "rank {rank} cohort record read answered {}",
                        resp.status
                    ));
                }
                Err(error) => {
                    return fail_read(format!("rank {rank} cohort record read failed: {error}"));
                }
            }
        }
    }
    let Some(first) = digests.first().cloned() else {
        return fail_read("no rank published a cohort lane record".to_string());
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

/// A recorded pre-launch wave failure that may answer this wave instead of
/// aborting the world.
///
/// The record is trusted only when **no rank answered 200**: a 200 proves a
/// lane launched, so the symmetric-work guarantee that makes `fail_wave` safe
/// does not hold. A record with a 200 anywhere keeps today's abort path, as do
/// a digest mismatch, a published lane and a missing record. `any_200` is
/// computed over the whole wave (every lane of every rank), not only the lane
/// whose bodies differed.
///
/// Only a **rank-written** record reaches this function: the PR-B writers
/// detect a pre-launch fact about the whole wave. The front's own record-read
/// failures are answered locally ([`RecordFailure::wave_failed`],
/// [`CohortOutcome::ReadFailed`]) and are deliberately never written with
/// [`RankWorld::fail_wave`], because a read failure on one lane proves nothing
/// about a sibling lane's work.
pub(super) fn recorded_wave_failure(world: &RankWorld, wave: u64, any_200: bool) -> Option<String> {
    if any_200 {
        return None;
    }
    world.wave_failure(wave)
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
    // The bodies differ, so a read failure cannot prove the divergent work was
    // symmetric: this read aborts the world and writes no wave record.
    match record_witness(ports, world, false) {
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
fn parse_lane_record_body(body: &[u8]) -> Option<LaneRecord> {
    let parsed: LaneBody = serde_json::from_slice(body).ok()?;
    if !parsed.exact {
        return None;
    }
    Some(LaneRecord {
        digest: parsed.digest?,
        tokens: parsed.tokens?,
        usage: parsed.usage?,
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
            .map(|(rank, response)| (*rank, divergence_site(first.body(), response.body())))
            .unwrap_or((0, String::new()))
    };
    if first.status != 200 {
        return Some(fallback());
    }
    for (rank, response) in differing {
        if response.status != 200 || !sampled_content_agrees(first.body(), response.body()) {
            return Some((*rank, divergence_site(first.body(), response.body())));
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
        .map(|(rank, response)| (*rank, divergence_site(first.body(), response.body())));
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
                let records: Vec<Option<LaneRecord>> =
                    if let Some(tables) = crate::serve::local_lane_witness_tables(ports) {
                        tables
                            .iter()
                            .map(|table| {
                                let rec = table.lookup(stamp)?;
                                if !rec.exact {
                                    return None;
                                }
                                Some(LaneRecord {
                                    digest: rec.digest,
                                    tokens: rec.tokens,
                                    usage: rec.usage,
                                })
                            })
                            .collect()
                    } else {
                        let query = format!("/internal/lane?stamp={stamp}");
                        fanout_internal_get(ports, &query)
                            .into_iter()
                            .map(|res| {
                                let resp = res.ok()?;
                                if resp.status != 200 {
                                    return None;
                                }
                                parse_lane_record_body(resp.body())
                            })
                            .collect()
                    };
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

pub(super) fn value_agrees_outside_metadata(
    first: &serde_json::Value,
    other: &serde_json::Value,
) -> bool {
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

/// Fast RFC 8259 JSON whitespace skip.
#[inline]
fn json_skip_ws(s: &[u8], i: &mut usize) {
    while *i < s.len() && matches!(s[*i], b' ' | b'\t' | b'\r' | b'\n') {
        *i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let yes = std::arch::is_x86_feature_detected!("avx2");
            STATE.store(if yes { 1 } else { 2 }, Ordering::Relaxed);
            yes
        }
    }
}

/// Return the number of leading 32-byte-aligned-stride pure-ASCII bytes (`< 0x80`).
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ascii_prefix_len_avx2(bytes: &[u8]) -> usize {
    use std::arch::x86_64::*;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;
    while i + 64 <= len {
        // SAFETY: `i + 64 <= len` guarantees 64 readable bytes at `ptr.add(i)`.
        let v0 = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        // SAFETY: `i + 64 <= len` guarantees 32 readable bytes at `ptr.add(i + 32)`.
        let v1 = unsafe { _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>()) };
        if _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) != 0 {
            break;
        }
        i += 64;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len` guarantees 32 readable bytes at `ptr.add(i)`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        if _mm256_movemask_epi8(v) != 0 {
            break;
        }
        i += 32;
    }
    i
}

/// Bit-exact UTF-8 validation matching `std::str::from_utf8(bytes).is_ok()`,
/// skipping pure-ASCII spans 64 bytes at a time via AVX2.
///
/// Every multi-byte UTF-8 sequence consists exclusively of bytes `>= 0x80`, so
/// partitioning into maximal `< 0x80` and `>= 0x80` runs never splits a code
/// point.
#[inline]
pub(super) fn is_valid_utf8_fast(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if bytes.len() >= 32 && has_avx2() {
        let mut pos = 0usize;
        while pos < bytes.len() {
            // SAFETY: `has_avx2()` confirmed AVX2 support.
            pos += unsafe { ascii_prefix_len_avx2(&bytes[pos..]) };
            while pos < bytes.len() && bytes[pos] < 0x80 {
                pos += 1;
            }
            if pos == bytes.len() {
                return true;
            }
            let non_ascii_start = pos;
            while pos < bytes.len() && bytes[pos] >= 0x80 {
                pos += 1;
            }
            if std::str::from_utf8(&bytes[non_ascii_start..pos]).is_err() {
                return false;
            }
        }
        return true;
    }
    std::str::from_utf8(bytes).is_ok()
}

/// Find the first byte in `bytes[pos..]` that ends or requires escape handling
/// inside an RFC 8259 JSON string (`< 0x20`, `"` or `\`), returning
/// `Some((index, saw_non_ascii_before_index))`. Portable 8-byte SWAR fallback.
#[inline]
pub(super) fn find_json_string_special_swar(bytes: &[u8], mut pos: usize) -> Option<(usize, bool)> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const SP: u64 = 0x2020_2020_2020_2020;
    const QUOT: u64 = 0x2222_2222_2222_2222;
    const BSLASH: u64 = 0x5c5c_5c5c_5c5c_5c5c;

    let len = bytes.len();
    let mut hi_or = 0u64;
    while pos + 8 <= len {
        let w = u64::from_le_bytes(bytes[pos..pos + 8].try_into().expect("8 bytes"));
        let ctrl = w.wrapping_sub(SP) & !w & HI;
        let xq = w ^ QUOT;
        let quot = xq.wrapping_sub(LO) & !xq & HI;
        let xb = w ^ BSLASH;
        let bslash = xb.wrapping_sub(LO) & !xb & HI;
        let mask = ctrl | quot | bslash;
        if mask != 0 {
            let lane = (mask.trailing_zeros() as usize) >> 3;
            let prefix_mask = if lane == 0 {
                0
            } else {
                u64::MAX >> (64 - lane * 8)
            };
            hi_or |= (w & prefix_mask) & HI;
            return Some((pos + lane, hi_or != 0));
        }
        hi_or |= w & HI;
        pos += 8;
    }
    let mut non_ascii = hi_or != 0;
    while pos < len {
        let b = bytes[pos];
        if b < 0x20 || b == b'"' || b == b'\\' {
            return Some((pos, non_ascii));
        }
        if b >= 0x80 {
            non_ascii = true;
        }
        pos += 1;
    }
    None
}

/// AVX2 32-byte-per-iteration counterpart to [`find_json_string_special_swar`].
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn find_json_string_special_avx2(
    bytes: &[u8],
    mut pos: usize,
) -> Option<(usize, bool)> {
    use std::arch::x86_64::*;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let v_ctrl_hi = _mm256_set1_epi8(0x1f);
    let v_quot = _mm256_set1_epi8(b'"' as i8);
    let v_bslash = _mm256_set1_epi8(b'\\' as i8);
    let mut hi_or = _mm256_setzero_si256();
    while pos + 32 <= len {
        // SAFETY: `pos + 32 <= len` guarantees 32 readable bytes at `ptr.add(pos)`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(pos).cast::<__m256i>()) };
        // Unsigned `v <= 0x1f` iff `max_epu8(v, 0x1f) == 0x1f`.
        let is_ctrl = _mm256_cmpeq_epi8(_mm256_max_epu8(v, v_ctrl_hi), v_ctrl_hi);
        let is_quot = _mm256_cmpeq_epi8(v, v_quot);
        let is_bslash = _mm256_cmpeq_epi8(v, v_bslash);
        let any = _mm256_or_si256(is_ctrl, _mm256_or_si256(is_quot, is_bslash));
        let mask = _mm256_movemask_epi8(any) as u32;
        if mask != 0 {
            let lane = mask.trailing_zeros();
            let prefix_hi = if lane == 0 {
                0
            } else {
                (_mm256_movemask_epi8(v) as u32) & ((1u32 << lane) - 1)
            };
            let non_ascii = _mm256_movemask_epi8(hi_or) != 0 || prefix_hi != 0;
            return Some((pos + lane as usize, non_ascii));
        }
        hi_or = _mm256_or_si256(hi_or, v);
        pos += 32;
    }
    let prev_non_ascii = _mm256_movemask_epi8(hi_or) != 0;
    find_json_string_special_swar(bytes, pos).map(|(idx, tail_na)| (idx, prev_non_ascii || tail_na))
}

#[inline]
fn find_json_string_special(bytes: &[u8], pos: usize) -> Option<(usize, bool)> {
    #[cfg(target_arch = "x86_64")]
    if bytes.len().saturating_sub(pos) >= 32 && has_avx2() {
        // SAFETY: `has_avx2()` confirmed AVX2 support.
        return unsafe { find_json_string_special_avx2(bytes, pos) };
    }
    find_json_string_special_swar(bytes, pos)
}

/// Scan and strictly validate one RFC 8259 JSON string at `s[*i] == b'"'`,
/// proving UTF-8 validity on any non-ASCII bytes encountered.
/// Returns `(content_start, content_end, has_escape)` and advances `*i` past
/// the closing quote.
#[inline]
fn scan_json_string(s: &[u8], i: &mut usize) -> Option<(usize, usize, bool)> {
    if s.get(*i) != Some(&b'"') {
        return None;
    }
    *i += 1;
    let start = *i;
    let mut has_escape = false;
    let mut saw_non_ascii = false;
    loop {
        let (pos, non_ascii) = find_json_string_special(s, *i)?;
        saw_non_ascii |= non_ascii;
        let b = s[pos];
        if b == b'"' {
            if saw_non_ascii && !is_valid_utf8_fast(&s[start..pos]) {
                return None;
            }
            *i = pos + 1;
            return Some((start, pos, has_escape));
        }
        if b < 0x20 {
            return None;
        }
        // `b == b'\\'`
        has_escape = true;
        *i = pos + 1;
        let esc = *s.get(*i)?;
        match esc {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                *i += 1;
            }
            b'u' => {
                *i += 1;
                let code = parse_hex4(s.get(*i..*i + 4)?)?;
                *i += 4;
                if (0xD800..=0xDBFF).contains(&code) {
                    if s.get(*i..*i + 2) != Some(b"\\u") {
                        return None;
                    }
                    *i += 2;
                    let low = parse_hex4(s.get(*i..*i + 4)?)?;
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return None;
                    }
                    *i += 4;
                } else if (0xDC00..=0xDFFF).contains(&code) {
                    return None;
                }
            }
            _ => return None,
        }
    }
}

#[inline]
fn parse_hex4(bytes: &[u8]) -> Option<u16> {
    let mut out = 0u16;
    for &b in bytes {
        let digit = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => return None,
        };
        out = (out << 4) | u16::from(digit);
    }
    Some(out)
}

/// Maximum container nesting depth handled by the zero-DOM fast comparator.
/// Kept strictly below `serde_json`'s 128-container recursion limit so deeply
/// nested bodies always fall back to `decode_body` and inherit `serde_json`'s
/// exact boundary behavior.
const MAX_FAST_JSON_DEPTH: usize = 64;

/// Scan and strictly validate one RFC 8259 JSON number. Rejects very long
/// integers/tokens and validates exponents through `serde_json::Number` so the
/// fast path never accepts a number that `decode_body` rejects as out of range.
#[inline]
fn scan_json_number(s: &[u8], i: &mut usize) -> Option<()> {
    let start = *i;
    if s.get(*i) == Some(&b'-') {
        *i += 1;
    }
    let int_start = *i;
    match *s.get(*i)? {
        b'0' => *i += 1,
        b'1'..=b'9' => {
            *i += 1;
            while *i < s.len() && s[*i].is_ascii_digit() {
                *i += 1;
            }
        }
        _ => return None,
    }
    let int_digits = *i - int_start;
    let mut is_float = false;
    if s.get(*i) == Some(&b'.') {
        is_float = true;
        *i += 1;
        let frac_start = *i;
        while *i < s.len() && s[*i].is_ascii_digit() {
            *i += 1;
        }
        if *i == frac_start {
            return None;
        }
    }
    let has_exp = matches!(s.get(*i), Some(b'e' | b'E'));
    if has_exp {
        is_float = true;
        *i += 1;
        if matches!(s.get(*i), Some(b'+' | b'-')) {
            *i += 1;
        }
        let exp_start = *i;
        while *i < s.len() && s[*i].is_ascii_digit() {
            *i += 1;
        }
        if *i == exp_start {
            return None;
        }
    }
    if *i - start > 64 {
        return None;
    }
    if has_exp {
        // Delegate scientific notation to `serde_json::Number` so mantissa +
        // exponent overflow/underflow matches `decode_body` identically.
        serde_json::from_slice::<serde_json::Number>(&s[start..*i]).ok()?;
    } else if !is_float && int_digits > 18 {
        return None;
    }
    Some(())
}

/// Advance `*i` over a maximal prefix of complete compact non-negative integer
/// elements (`"0,12,345,..."`) using portable 8-byte SWAR, rewinding any
/// trailing incomplete digits so `*i` lands on an exact element boundary.
#[inline]
pub(super) fn scan_compact_uint_prefix_swar(s: &[u8], i: &mut usize) {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const COMMA: u64 = 0x2c2c_2c2c_2c2c_2c2c;
    const ZERO: u64 = 0x3030_3030_3030_3030;
    const NINE_HI: u64 = 0xb9b9_b9b9_b9b9_b9b9;

    let mut prev_was_comma = true;
    let mut prev_was_lead_zero = false;
    let mut cur_digits = 0u32;
    let len = s.len();
    while *i + 8 <= len {
        let w = u64::from_le_bytes(s[*i..*i + 8].try_into().expect("8 bytes"));
        if (w & HI) != 0 {
            break;
        }
        let ge0 = (w | HI).wrapping_sub(ZERO) & HI;
        let le9 = NINE_HI.wrapping_sub(w) & HI;
        let is_digit = ge0 & le9;
        let xc = w ^ COMMA;
        let is_comma = !((xc | HI).wrapping_sub(LO)) & HI;
        if (is_digit | is_comma) != HI {
            break;
        }
        let prev_comma_mask = (is_comma << 8) | if prev_was_comma { 0x80 } else { 0 };
        if (is_comma & prev_comma_mask) != 0 {
            break;
        }
        let xz = w ^ ZERO;
        let is_zero = !((xz | HI).wrapping_sub(LO)) & HI;
        let is_lead_zero = is_zero & prev_comma_mask;
        let prev_lead_zero_mask = (is_lead_zero << 8) | if prev_was_lead_zero { 0x80 } else { 0 };
        if (is_digit & prev_lead_zero_mask) != 0 {
            break;
        }
        if is_comma == 0 {
            let next_digits = cur_digits + 8;
            if next_digits > 18 {
                break;
            }
            cur_digits = next_digits;
        } else {
            let lead = is_comma.trailing_zeros() >> 3;
            if cur_digits + lead > 18 {
                break;
            }
            cur_digits = is_comma.leading_zeros() >> 3;
        }
        prev_was_comma = (is_comma >> 63) != 0;
        prev_was_lead_zero = (is_lead_zero >> 63) != 0;
        *i += 8;
    }
    *i -= cur_digits as usize;
}

/// Check in 5 bitwise ops whether `digit_mask` contains a contiguous run of
/// 19 or more set bits (exceeding the 18-digit exact-u64 bound).
#[inline(always)]
fn has_run_of_19_ones(digit_mask: u32) -> bool {
    let mut r = digit_mask;
    r &= r >> 1; // >= 2
    r &= r >> 2; // >= 4
    r &= r >> 4; // >= 8
    r &= r >> 8; // >= 16
    r &= r >> 3; // >= 19
    r != 0
}

/// AVX2 32-byte-per-iteration counterpart to [`scan_compact_uint_prefix_swar`].
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn scan_compact_uint_prefix_avx2(s: &[u8], i: &mut usize) {
    use std::arch::x86_64::*;
    let len = s.len();
    let ptr = s.as_ptr();
    let v_add50 = _mm256_set1_epi8(0x50u8 as i8);
    let v_lim = _mm256_set1_epi8(-118i8);
    let v_comma = _mm256_set1_epi8(b',' as i8);
    let v_zero = _mm256_set1_epi8(b'0' as i8);

    let mut prev_was_comma = true;
    let mut prev_was_lead_zero = false;
    let mut cur_digits = 0u32;

    while *i + 32 <= len {
        // SAFETY: `*i + 32 <= len` guarantees 32 readable bytes at `ptr.add(*i)`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(*i).cast::<__m256i>()) };
        // Unsigned `'0'..='9'` iff `(v.wrapping_add(0x50) as i8) < -118`.
        let is_digit = _mm256_cmpgt_epi8(v_lim, _mm256_add_epi8(v, v_add50));
        let is_comma = _mm256_cmpeq_epi8(v, v_comma);
        let valid = _mm256_movemask_epi8(_mm256_or_si256(is_digit, is_comma)) as u32;
        if valid != u32::MAX {
            break;
        }
        let comma_mask = _mm256_movemask_epi8(is_comma) as u32;
        let digit_mask = !comma_mask;
        // 32 consecutive digits with no comma necessarily exceeds 18 digits.
        if comma_mask == 0 {
            break;
        }
        let prev_comma_mask = (comma_mask << 1) | u32::from(prev_was_comma);
        if (comma_mask & prev_comma_mask) != 0 {
            break;
        }
        let zero_mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_zero)) as u32;
        let is_lead_zero = zero_mask & prev_comma_mask;
        let prev_lz_mask = (is_lead_zero << 1) | u32::from(prev_was_lead_zero);
        if (digit_mask & prev_lz_mask) != 0 {
            break;
        }
        let lead = comma_mask.trailing_zeros();
        if cur_digits + lead > 18 || has_run_of_19_ones(digit_mask) {
            break;
        }
        cur_digits = comma_mask.leading_zeros();
        prev_was_comma = (comma_mask >> 31) != 0;
        prev_was_lead_zero = (is_lead_zero >> 31) != 0;
        *i += 32;
    }
    *i -= cur_digits as usize;
}

/// Fused single-pass compact non-negative integer array validator and byte
/// comparator for `[0,12,345,...]` arrays (e.g. 173K `prompt_token_ids`).
/// Returns `Some(byte_len)` (including `[` and `]`) iff both slices hold an
/// identical, strictly RFC-8259-valid compact integer array (each element
/// `<= 18` digits, no whitespace, no leading zeros).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_and_match_compact_uint_prefix_avx2(
    a: &[u8],
    b: &[u8],
    off: &mut usize,
    max_len: usize,
) {
    use std::arch::x86_64::*;
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let v_add50 = _mm256_set1_epi8(0x50u8 as i8);
    let v_lim = _mm256_set1_epi8(-118i8);
    let v_comma = _mm256_set1_epi8(b',' as i8);
    let v_zero = _mm256_set1_epi8(b'0' as i8);

    let mut prev_was_comma = true;
    let mut prev_was_lead_zero = false;
    let mut cur_digits = 0u32;

    while *off + 32 <= max_len {
        // SAFETY: `*off + 32 <= max_len <= min(a.len(), b.len())`.
        let va = unsafe { _mm256_loadu_si256(pa.add(*off).cast::<__m256i>()) };
        // SAFETY: `*off + 32 <= max_len <= min(a.len(), b.len())`.
        let vb = unsafe { _mm256_loadu_si256(pb.add(*off).cast::<__m256i>()) };
        let is_digit = _mm256_cmpgt_epi8(v_lim, _mm256_add_epi8(va, v_add50));
        let is_comma = _mm256_cmpeq_epi8(va, v_comma);
        let eq = _mm256_cmpeq_epi8(va, vb);
        let ok = _mm256_and_si256(_mm256_or_si256(is_digit, is_comma), eq);
        if _mm256_movemask_epi8(ok) != -1 {
            break;
        }
        let comma_mask = _mm256_movemask_epi8(is_comma) as u32;
        if comma_mask == 0 {
            break;
        }
        let digit_mask = !comma_mask;
        let prev_comma_mask = (comma_mask << 1) | u32::from(prev_was_comma);
        if (comma_mask & prev_comma_mask) != 0 {
            break;
        }
        let zero_mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(va, v_zero)) as u32;
        let is_lead_zero = zero_mask & prev_comma_mask;
        let prev_lz_mask = (is_lead_zero << 1) | u32::from(prev_was_lead_zero);
        if (digit_mask & prev_lz_mask) != 0 {
            break;
        }
        let lead = comma_mask.trailing_zeros();
        if cur_digits + lead > 18 || has_run_of_19_ones(digit_mask) {
            break;
        }
        cur_digits = comma_mask.leading_zeros();
        prev_was_comma = (comma_mask >> 31) != 0;
        prev_was_lead_zero = (is_lead_zero >> 31) != 0;
        *off += 32;
    }
    *off -= cur_digits as usize;
}

#[inline]
fn scan_and_match_compact_uint_prefix_swar(a: &[u8], b: &[u8], off: &mut usize, max_len: usize) {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const COMMA: u64 = 0x2c2c_2c2c_2c2c_2c2c;
    const ZERO: u64 = 0x3030_3030_3030_3030;
    const NINE_HI: u64 = 0xb9b9_b9b9_b9b9_b9b9;

    let mut prev_was_comma = true;
    let mut prev_was_lead_zero = false;
    let mut cur_digits = 0u32;
    while *off + 8 <= max_len {
        let w = u64::from_le_bytes(a[*off..*off + 8].try_into().expect("8 bytes"));
        let wb = u64::from_le_bytes(b[*off..*off + 8].try_into().expect("8 bytes"));
        if w != wb || (w & HI) != 0 {
            break;
        }
        let ge0 = (w | HI).wrapping_sub(ZERO) & HI;
        let le9 = NINE_HI.wrapping_sub(w) & HI;
        let is_digit = ge0 & le9;
        let xc = w ^ COMMA;
        let is_comma = !((xc | HI).wrapping_sub(LO)) & HI;
        if (is_digit | is_comma) != HI {
            break;
        }
        let prev_comma_mask = (is_comma << 8) | if prev_was_comma { 0x80 } else { 0 };
        if (is_comma & prev_comma_mask) != 0 {
            break;
        }
        let xz = w ^ ZERO;
        let is_zero = !((xz | HI).wrapping_sub(LO)) & HI;
        let is_lead_zero = is_zero & prev_comma_mask;
        let prev_lead_zero_mask = (is_lead_zero << 8) | if prev_was_lead_zero { 0x80 } else { 0 };
        if (is_digit & prev_lead_zero_mask) != 0 {
            break;
        }
        if is_comma == 0 {
            let next_digits = cur_digits + 8;
            if next_digits > 18 {
                break;
            }
            cur_digits = next_digits;
        } else {
            let lead = is_comma.trailing_zeros() >> 3;
            if cur_digits + lead > 18 {
                break;
            }
            cur_digits = is_comma.leading_zeros() >> 3;
        }
        prev_was_comma = (is_comma >> 63) != 0;
        prev_was_lead_zero = (is_lead_zero >> 63) != 0;
        *off += 8;
    }
    *off -= cur_digits as usize;
}

#[inline]
pub(super) fn try_scan_and_match_compact_uint_array(
    a: &[u8],
    start_a: usize,
    b: &[u8],
    start_b: usize,
) -> Option<usize> {
    let sa = a.get(start_a..)?;
    let sb = b.get(start_b..)?;
    if sa.first() != Some(&b'[') || sb.first() != Some(&b'[') {
        return None;
    }
    let first = *sa.get(1)?;
    if !first.is_ascii_digit() || sb.get(1) != Some(&first) {
        return None;
    }
    let max_len = sa.len().min(sb.len());
    let mut off = 1usize;
    #[cfg(target_arch = "x86_64")]
    if max_len >= 33 && has_avx2() {
        // SAFETY: `has_avx2()` confirmed AVX2 support and `max_len <= min(sa.len(), sb.len())`.
        unsafe { scan_and_match_compact_uint_prefix_avx2(sa, sb, &mut off, max_len) };
    } else {
        scan_and_match_compact_uint_prefix_swar(sa, sb, &mut off, max_len);
    }
    #[cfg(not(target_arch = "x86_64"))]
    scan_and_match_compact_uint_prefix_swar(sa, sb, &mut off, max_len);

    while off < max_len {
        let b0 = sa[off];
        if sb[off] != b0 {
            return None;
        }
        let elem_start = off;
        if b0 == b'0' {
            off += 1;
        } else if (b'1'..=b'9').contains(&b0) {
            off += 1;
            while off < max_len && sa[off].is_ascii_digit() {
                if sb[off] != sa[off] {
                    return None;
                }
                off += 1;
            }
            if off - elem_start > 18 {
                return None;
            }
        } else {
            return None;
        }
        if off >= max_len || sb[off] != sa[off] {
            return None;
        }
        match sa[off] {
            b',' => off += 1,
            b']' => return Some(off + 1),
            _ => return None,
        }
    }
    None
}

/// Scan and strictly validate any RFC 8259 JSON value without allocating.
/// Also proves UTF-8 validity on every byte consumed (all non-string JSON
/// tokens are ASCII; `scan_json_string` proves UTF-8 on every string).
fn scan_json_value(s: &[u8], i: &mut usize, depth: usize) -> Option<()> {
    if depth >= MAX_FAST_JSON_DEPTH {
        return None;
    }
    json_skip_ws(s, i);
    match *s.get(*i)? {
        b'"' => {
            scan_json_string(s, i)?;
            Some(())
        }
        b'-' | b'0'..=b'9' => scan_json_number(s, i),
        b't' => {
            if s.get(*i..*i + 4) == Some(b"true") {
                *i += 4;
                Some(())
            } else {
                None
            }
        }
        b'f' => {
            if s.get(*i..*i + 5) == Some(b"false") {
                *i += 5;
                Some(())
            } else {
                None
            }
        }
        b'n' => {
            if s.get(*i..*i + 4) == Some(b"null") {
                *i += 4;
                Some(())
            } else {
                None
            }
        }
        b'[' => {
            *i += 1;
            json_skip_ws(s, i);
            if s.get(*i) == Some(&b']') {
                *i += 1;
                return Some(());
            }
            // Fast 32-byte AVX2 (or 8-byte SWAR fallback) scan for compact
            // non-negative integer arrays such as `prompt_token_ids: [12,345,...]`.
            #[cfg(target_arch = "x86_64")]
            if s.len().saturating_sub(*i) >= 32 && has_avx2() {
                // SAFETY: `has_avx2()` confirmed AVX2 support.
                unsafe { scan_compact_uint_prefix_avx2(s, i) };
            } else {
                scan_compact_uint_prefix_swar(s, i);
            }
            #[cfg(not(target_arch = "x86_64"))]
            scan_compact_uint_prefix_swar(s, i);
            while let Some(&b) = s.get(*i) {
                let elem_start = *i;
                if b == b'0' {
                    *i += 1;
                } else if (b'1'..=b'9').contains(&b) {
                    *i += 1;
                    while *i < s.len() && s[*i].is_ascii_digit() {
                        *i += 1;
                    }
                    if *i - elem_start > 18 {
                        *i = elem_start;
                        break;
                    }
                } else {
                    break;
                }
                match s.get(*i) {
                    Some(&b',') => {
                        *i += 1;
                    }
                    Some(&b']') => {
                        *i += 1;
                        return Some(());
                    }
                    _ => {
                        *i = elem_start;
                        break;
                    }
                }
            }
            loop {
                scan_json_value(s, i, depth + 1)?;
                json_skip_ws(s, i);
                match *s.get(*i)? {
                    b',' => {
                        *i += 1;
                    }
                    b']' => {
                        *i += 1;
                        return Some(());
                    }
                    _ => return None,
                }
            }
        }
        b'{' => {
            *i += 1;
            json_skip_ws(s, i);
            if s.get(*i) == Some(&b'}') {
                *i += 1;
                return Some(());
            }
            loop {
                json_skip_ws(s, i);
                scan_json_string(s, i)?;
                json_skip_ws(s, i);
                if s.get(*i) != Some(&b':') {
                    return None;
                }
                *i += 1;
                scan_json_value(s, i, depth + 1)?;
                json_skip_ws(s, i);
                match *s.get(*i)? {
                    b',' => {
                        *i += 1;
                    }
                    b'}' => {
                        *i += 1;
                        return Some(());
                    }
                    _ => return None,
                }
            }
        }
        _ => None,
    }
}

#[inline]
fn is_id_field_bytes(key: &[u8]) -> bool {
    matches!(
        key,
        b"id" | b"item_id" | b"call_id" | b"tool_call_id" | b"tool_use_id"
    )
}

#[inline]
fn is_timestamp_field_bytes(key: &[u8]) -> bool {
    matches!(key, b"created" | b"created_at")
}

#[inline]
fn is_measurement_field_bytes(key: &[u8]) -> bool {
    key.ends_with(b"_ms")
        || key.ends_with(b"_seconds")
        || key.ends_with(b"_duration")
        || matches!(key, b"prompt_per_second" | b"predicted_per_second")
}

/// Longest identical leading byte prefix of `a` and `b` (portable SWAR fallback).
#[inline]
pub(super) fn common_prefix_len_swar(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 64 <= n {
        if a[i..i + 64] != b[i..i + 64] {
            break;
        }
        i += 64;
    }
    while i + 8 <= n {
        let wa = u64::from_ne_bytes(a[i..i + 8].try_into().expect("8 bytes"));
        let wb = u64::from_ne_bytes(b[i..i + 8].try_into().expect("8 bytes"));
        let diff = wa ^ wb;
        if diff != 0 {
            #[cfg(target_endian = "little")]
            return i + ((diff.trailing_zeros() as usize) >> 3);
            #[cfg(target_endian = "big")]
            return i + ((diff.leading_zeros() as usize) >> 3);
        }
        i += 8;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

/// AVX2 64-byte-per-iteration counterpart to [`common_prefix_len_swar`].
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn common_prefix_len_avx2(a: &[u8], b: &[u8]) -> usize {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    while i + 64 <= n {
        // SAFETY: `i + 64 <= n <= min(a.len(), b.len())`.
        let a0 = unsafe { _mm256_loadu_si256(pa.add(i).cast::<__m256i>()) };
        // SAFETY: `i + 64 <= n <= min(a.len(), b.len())`.
        let b0 = unsafe { _mm256_loadu_si256(pb.add(i).cast::<__m256i>()) };
        // SAFETY: `i + 64 <= n <= min(a.len(), b.len())`.
        let a1 = unsafe { _mm256_loadu_si256(pa.add(i + 32).cast::<__m256i>()) };
        // SAFETY: `i + 64 <= n <= min(a.len(), b.len())`.
        let b1 = unsafe { _mm256_loadu_si256(pb.add(i + 32).cast::<__m256i>()) };
        let eq0 = _mm256_cmpeq_epi8(a0, b0);
        let eq1 = _mm256_cmpeq_epi8(a1, b1);
        if _mm256_movemask_epi8(_mm256_and_si256(eq0, eq1)) != -1 {
            let m0 = _mm256_movemask_epi8(eq0) as u32;
            if m0 != u32::MAX {
                return i + (!m0).trailing_zeros() as usize;
            }
            let m1 = _mm256_movemask_epi8(eq1) as u32;
            return i + 32 + (!m1).trailing_zeros() as usize;
        }
        i += 64;
    }
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n <= min(a.len(), b.len())`.
        let va = unsafe { _mm256_loadu_si256(pa.add(i).cast::<__m256i>()) };
        // SAFETY: `i + 32 <= n <= min(a.len(), b.len())`.
        let vb = unsafe { _mm256_loadu_si256(pb.add(i).cast::<__m256i>()) };
        let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)) as u32;
        if m != u32::MAX {
            return i + (!m).trailing_zeros() as usize;
        }
        i += 32;
    }
    i + common_prefix_len_swar(&a[i..n], &b[i..n])
}

/// Longest identical leading byte prefix of `a` and `b`.
#[inline]
fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if a.len().min(b.len()) >= 32 && has_avx2() {
        // SAFETY: `has_avx2()` confirmed AVX2 support.
        return unsafe { common_prefix_len_avx2(a, b) };
    }
    common_prefix_len_swar(a, b)
}

/// Find the first `\n` or `\r` byte in `bytes[pos..]` via portable 8-byte SWAR.
#[inline]
pub(super) fn find_lf_or_cr_swar(bytes: &[u8], mut pos: usize) -> Option<(usize, u8)> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const LF: u64 = 0x0a0a_0a0a_0a0a_0a0a;
    const CR: u64 = 0x0d0d_0d0d_0d0d_0d0d;

    let len = bytes.len();
    while pos + 8 <= len {
        let w = u64::from_le_bytes(bytes[pos..pos + 8].try_into().expect("8 bytes"));
        let xl = w ^ LF;
        let lf = xl.wrapping_sub(LO) & !xl & HI;
        let xr = w ^ CR;
        let cr = xr.wrapping_sub(LO) & !xr & HI;
        let mask = lf | cr;
        if mask != 0 {
            let idx = pos + ((mask.trailing_zeros() as usize) >> 3);
            return Some((idx, bytes[idx]));
        }
        pos += 8;
    }
    while pos < len {
        let b = bytes[pos];
        if b == b'\n' || b == b'\r' {
            return Some((pos, b));
        }
        pos += 1;
    }
    None
}

/// AVX2 32-byte-per-iteration counterpart to [`find_lf_or_cr_swar`].
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn find_lf_or_cr_avx2(bytes: &[u8], mut pos: usize) -> Option<(usize, u8)> {
    use std::arch::x86_64::*;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let v_lf = _mm256_set1_epi8(b'\n' as i8);
    let v_cr = _mm256_set1_epi8(b'\r' as i8);
    while pos + 32 <= len {
        // SAFETY: `pos + 32 <= len` guarantees 32 readable bytes at `ptr.add(pos)`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(pos).cast::<__m256i>()) };
        let hit = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_lf), _mm256_cmpeq_epi8(v, v_cr));
        let mask = _mm256_movemask_epi8(hit) as u32;
        if mask != 0 {
            let idx = pos + mask.trailing_zeros() as usize;
            return Some((idx, bytes[idx]));
        }
        pos += 32;
    }
    find_lf_or_cr_swar(bytes, pos)
}

/// Find the first `\n` or `\r` byte in `bytes[pos..]`.
#[inline]
fn find_lf_or_cr(bytes: &[u8], pos: usize) -> Option<(usize, u8)> {
    #[cfg(target_arch = "x86_64")]
    if bytes.len().saturating_sub(pos) >= 32 && has_avx2() {
        // SAFETY: `has_avx2()` confirmed AVX2 support.
        return unsafe { find_lf_or_cr_avx2(bytes, pos) };
    }
    find_lf_or_cr_swar(bytes, pos)
}

/// Skip optional rank-local `"snapshot_slot"` / `"prefix"` entries directly
/// inside an `"ember"` object, advancing past the entry (and comma if any).
/// Returns `Some(true)` if the object reached `}` (closed), `Some(false)` if a
/// non-dropped member begins at `*i`, or `None` on malformed/ambiguous syntax.
///
/// When `verify_utf8` is true (peer `b`, whose full buffer was not pre-scanned
/// for UTF-8), every skipped value slice is validated as UTF-8 so no invalid
/// byte can hide inside a rank-local dropped field.
fn skip_dropped_ember_entries(
    s: &[u8],
    i: &mut usize,
    need_comma: &mut bool,
    depth: usize,
    verify_utf8: bool,
) -> Option<bool> {
    loop {
        json_skip_ws(s, i);
        if s.get(*i) == Some(&b'}') {
            *i += 1;
            return Some(true);
        }
        let saved = *i;
        if *need_comma {
            if s.get(*i) != Some(&b',') {
                return None;
            }
            *i += 1;
            json_skip_ws(s, i);
        }
        let (ks, ke, esc) = scan_json_string(s, i)?;
        if esc || !matches!(&s[ks..ke], b"snapshot_slot" | b"prefix") {
            *i = saved;
            return Some(false);
        }
        json_skip_ws(s, i);
        if s.get(*i) != Some(&b':') {
            return None;
        }
        *i += 1;
        // `scan_json_value` proves both RFC 8259 syntax and UTF-8 validity.
        scan_json_value(s, i, depth + 1)?;
        let _ = verify_utf8;
        *need_comma = true;
    }
}

struct CachedNdjsonLine {
    raw_start: usize,
    raw_end: usize,
    trim_start: usize,
    trim_end: usize,
    terminated_by_lf: bool,
    validated: bool,
}

struct CachedSseFrame {
    raw_start: usize,
    raw_end: usize,
    terminated_by_blank: bool,
    event: Option<(usize, usize)>,
    data: Option<(usize, usize)>,
    validated: bool,
}

/// Small inline cache of large (`>= 128 B`) RFC 8259 + UTF-8 validated value
/// spans `(start, end, depth)` in rank 0's trimmed body, keeping the 8 largest
/// spans with zero heap allocations so peers 2..N skip re-scanning `choices`,
/// `prompt_token_ids`, `token_ids`, and `logprobs` and only run `memcmp`.
#[derive(Default)]
struct ValidSpanCache {
    entries: [(usize, usize, usize); 8],
    len: u8,
}

impl ValidSpanCache {
    #[inline]
    fn get(&self, start: usize, depth: usize) -> Option<usize> {
        for &(cs, ce, cd) in &self.entries[..self.len as usize] {
            if cs == start && depth <= cd {
                return Some(ce);
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, start: usize, end: usize, depth: usize) {
        let vlen = end - start;
        if vlen < 128 {
            return;
        }
        let n = self.len as usize;
        for slot in &mut self.entries[..n] {
            if slot.0 == start {
                if depth > slot.2 {
                    slot.2 = depth;
                }
                return;
            }
        }
        if n < self.entries.len() {
            self.entries[n] = (start, end, depth);
            self.len = (n + 1) as u8;
        } else if let Some((min_idx, &(ms, me, _))) = self
            .entries
            .iter()
            .enumerate()
            .min_by_key(|(_, &(s, e, _))| e - s)
        {
            if vlen > me - ms {
                self.entries[min_idx] = (start, end, depth);
            }
        }
    }
}

/// Per-lane validation cache shared across peer comparisons against rank 0's
/// immutable response body.
#[derive(Default)]
struct FirstBodyCache {
    /// Cached UTF-8 validation result for NDJSON/SSE rank-0 bodies
    /// (`Some(true)` = valid UTF-8, `Some(false)` = invalid).
    valid_utf8: Option<bool>,
    /// Up to 8 largest validated value spans `(start, end, depth)` in the
    /// trimmed rank-0 JSON object body.
    valid_spans: ValidSpanCache,
    /// Cached LF-only NDJSON line spans in rank 0's body (`Some(Some(lines))`
    /// when rank 0 has >=2 non-empty lines and no `\r`).
    ndjson_lines: Option<Option<Vec<CachedNdjsonLine>>>,
    /// Prefix of `ndjson_lines` already proven valid RFC 8259 JSON across peers.
    ndjson_validated_prefix: usize,
    /// Cached LF-only SSE frame spans in rank 0's body (when rank 0 has no `\r`
    /// and parses cleanly as SSE; `data == None` represents `[DONE]`).
    sse_frames: Option<Option<Vec<CachedSseFrame>>>,
    /// Prefix of `sse_frames` already proven valid RFC 8259 JSON across peers.
    sse_validated_prefix: usize,
    /// Lazy fallback DOM decode of rank 0, populated only if a peer cannot be
    /// proven on the zero-DOM fast path.
    decoded: Option<Option<DecodedBody>>,
}

/// Compare two JSON arrays in lockstep without allocating a DOM. Returns
/// `Some(true)` only when both arrays are proven valid RFC 8259 JSON whose
/// normalized forms are identical; returns `None` to fall back to `decode_body`.
fn compare_json_arrays_lockstep(
    a: &[u8],
    ia: &mut usize,
    b: &[u8],
    ib: &mut usize,
    depth: usize,
    valid_spans: &mut ValidSpanCache,
) -> Option<bool> {
    if depth >= MAX_FAST_JSON_DEPTH || a.get(*ia) != Some(&b'[') || b.get(*ib) != Some(&b'[') {
        return None;
    }
    *ia += 1;
    *ib += 1;
    json_skip_ws(a, ia);
    json_skip_ws(b, ib);
    if a.get(*ia) == Some(&b']') && b.get(*ib) == Some(&b']') {
        *ia += 1;
        *ib += 1;
        return Some(true);
    }
    loop {
        json_skip_ws(a, ia);
        json_skip_ws(b, ib);
        let va_start = *ia;
        let vb_start = *ib;
        if a.get(va_start) == b.get(vb_start) {
            if let Some(ce) = valid_spans.get(va_start, depth) {
                let vlen = ce - va_start;
                if b.get(vb_start..vb_start + vlen) == Some(&a[va_start..ce]) {
                    *ia = ce;
                    *ib = vb_start + vlen;
                } else if a.get(va_start) == Some(&b'{') {
                    if !compare_json_objects_lockstep(
                        a,
                        ia,
                        b,
                        ib,
                        false,
                        false,
                        depth + 1,
                        valid_spans,
                    )? {
                        return None;
                    }
                } else if a.get(va_start) == Some(&b'[') {
                    if !compare_json_arrays_lockstep(a, ia, b, ib, depth + 1, valid_spans)? {
                        return None;
                    }
                } else {
                    return None;
                }
            } else if depth + 1 < MAX_FAST_JSON_DEPTH && a.get(va_start) == Some(&b'[') {
                if let Some(vlen) = try_scan_and_match_compact_uint_array(a, va_start, b, vb_start)
                {
                    let va_end = va_start + vlen;
                    valid_spans.insert(va_start, va_end, depth);
                    *ia = va_end;
                    *ib = vb_start + vlen;
                } else {
                    scan_json_value(a, ia, depth + 1)?;
                    let va_end = *ia;
                    let vlen = va_end - va_start;
                    valid_spans.insert(va_start, va_end, depth);
                    if b.get(vb_start..vb_start + vlen) == Some(&a[va_start..va_end]) {
                        *ib = vb_start + vlen;
                    } else {
                        *ia = va_start;
                        if !compare_json_arrays_lockstep(a, ia, b, ib, depth + 1, valid_spans)? {
                            return None;
                        }
                    }
                }
            } else {
                scan_json_value(a, ia, depth + 1)?;
                let va_end = *ia;
                let vlen = va_end - va_start;
                valid_spans.insert(va_start, va_end, depth);
                if b.get(vb_start..vb_start + vlen) == Some(&a[va_start..va_end]) {
                    *ib = vb_start + vlen;
                } else {
                    *ia = va_start;
                    if a.get(*ia) == Some(&b'{') {
                        if !compare_json_objects_lockstep(
                            a,
                            ia,
                            b,
                            ib,
                            false,
                            false,
                            depth + 1,
                            valid_spans,
                        )? {
                            return None;
                        }
                    } else {
                        return None;
                    }
                }
            }
        } else {
            return None;
        }
        json_skip_ws(a, ia);
        json_skip_ws(b, ib);
        match (a.get(*ia), b.get(*ib)) {
            (Some(&b','), Some(&b',')) => {
                *ia += 1;
                *ib += 1;
            }
            (Some(&b']'), Some(&b']')) => {
                *ia += 1;
                *ib += 1;
                return Some(true);
            }
            _ => return None,
        }
    }
}

/// Compare two JSON objects in lockstep under `normalize_volatile` +
/// `normalize_rank_local_refusals`, allocating zero heap memory.
///
/// Every byte consumed from `a` and `b` is proven valid UTF-8 and valid RFC
/// 8259 JSON either by ASCII punctuation/whitespace/numbers/literals, by
/// `scan_json_string`, or by byte equality with a previously validated span of
/// `a` — eliminating both full-buffer UTF-8 pre-scans and redundant peer
/// scans.
///
/// Any structural difference, reordered key, `/health` seed merge, or
/// non-volatile mismatch returns `None` so the caller falls back to the exact
/// `decode_body` reference path.
#[allow(clippy::too_many_arguments)]
fn compare_json_objects_lockstep(
    a: &[u8],
    ia: &mut usize,
    b: &[u8],
    ib: &mut usize,
    in_ember: bool,
    in_engram_warm: bool,
    depth: usize,
    valid_spans: &mut ValidSpanCache,
) -> Option<bool> {
    if depth >= MAX_FAST_JSON_DEPTH || a.get(*ia) != Some(&b'{') || b.get(*ib) != Some(&b'{') {
        return None;
    }
    *ia += 1;
    *ib += 1;
    let mut need_comma_a = false;
    let mut need_comma_b = false;
    loop {
        if in_ember {
            let done_a = skip_dropped_ember_entries(a, ia, &mut need_comma_a, depth, false)?;
            let done_b = skip_dropped_ember_entries(b, ib, &mut need_comma_b, depth, true)?;
            if done_a && done_b {
                return Some(true);
            }
            if done_a || done_b {
                return None;
            }
        } else {
            json_skip_ws(a, ia);
            json_skip_ws(b, ib);
            match (a.get(*ia), b.get(*ib)) {
                (Some(&b'}'), Some(&b'}')) => {
                    *ia += 1;
                    *ib += 1;
                    return Some(true);
                }
                (Some(&b'}'), _) | (_, Some(&b'}')) => return None,
                _ => {}
            }
        }
        if need_comma_a {
            if a.get(*ia) != Some(&b',') {
                return None;
            }
            *ia += 1;
            json_skip_ws(a, ia);
        }
        if need_comma_b {
            if b.get(*ib) != Some(&b',') {
                return None;
            }
            *ib += 1;
            json_skip_ws(b, ib);
        }
        let (ksa, kea, esca) = scan_json_string(a, ia)?;
        let (ksb, keb, escb) = scan_json_string(b, ib)?;
        let key = &a[ksa..kea];
        if esca || escb || key != &b[ksb..keb] {
            return None;
        }
        // Defer `/health` seed-merge and `self_test` removal to `decode_body`.
        if matches!(key, b"graphs_ready" | b"self_test") {
            return None;
        }
        json_skip_ws(a, ia);
        json_skip_ws(b, ib);
        if a.get(*ia) != Some(&b':') || b.get(*ib) != Some(&b':') {
            return None;
        }
        *ia += 1;
        *ib += 1;
        json_skip_ws(a, ia);
        json_skip_ws(b, ib);
        let va_start = *ia;
        let vb_start = *ib;
        let mut matched = false;
        let mut scanned_a_end: Option<usize> = None;

        // `ember` and `engram_warm` carry per-rank timing / residency fields
        // that differ on almost every response; recurse directly instead of
        // scanning the whole subobject twice.
        let skip_whole_match = !in_ember
            && !in_engram_warm
            && matches!(key, b"ember" | b"engram_warm")
            && a.get(va_start) == Some(&b'{')
            && b.get(vb_start) == Some(&b'{');

        if !skip_whole_match && a.get(va_start) == b.get(vb_start) {
            if let Some(ce) = valid_spans.get(va_start, depth) {
                let vlen = ce - va_start;
                if b.get(vb_start..vb_start + vlen) == Some(&a[va_start..ce]) {
                    let mut probe = vb_start + vlen;
                    json_skip_ws(b, &mut probe);
                    if matches!(b.get(probe), Some(b',' | b'}')) {
                        *ia = ce;
                        *ib = vb_start + vlen;
                        matched = true;
                    }
                }
                if !matched {
                    scanned_a_end = Some(ce);
                }
            } else if depth + 1 < MAX_FAST_JSON_DEPTH && a.get(va_start) == Some(&b'[') {
                if let Some(vlen) = try_scan_and_match_compact_uint_array(a, va_start, b, vb_start)
                {
                    let va_end = va_start + vlen;
                    valid_spans.insert(va_start, va_end, depth);
                    let mut probe = vb_start + vlen;
                    json_skip_ws(b, &mut probe);
                    if matches!(b.get(probe), Some(b',' | b'}')) {
                        *ia = va_end;
                        *ib = vb_start + vlen;
                        matched = true;
                    } else {
                        scanned_a_end = Some(va_end);
                    }
                } else {
                    scan_json_value(a, ia, depth + 1)?;
                    let va_end = *ia;
                    let vlen = va_end - va_start;
                    valid_spans.insert(va_start, va_end, depth);
                    if b.get(vb_start..vb_start + vlen) == Some(&a[va_start..va_end]) {
                        let mut probe = vb_start + vlen;
                        json_skip_ws(b, &mut probe);
                        if matches!(b.get(probe), Some(b',' | b'}')) {
                            *ib = vb_start + vlen;
                            matched = true;
                        }
                    }
                    if !matched {
                        scanned_a_end = Some(va_end);
                        *ia = va_start;
                    }
                }
            } else {
                scan_json_value(a, ia, depth + 1)?;
                let va_end = *ia;
                let vlen = va_end - va_start;
                valid_spans.insert(va_start, va_end, depth);
                if b.get(vb_start..vb_start + vlen) == Some(&a[va_start..va_end]) {
                    // Ensure the matched slice in `b` ends at a real JSON token
                    // boundary (comma or closing brace, after whitespace), not in
                    // the middle of a longer number such as `12` vs `123`.
                    let mut probe = vb_start + vlen;
                    json_skip_ws(b, &mut probe);
                    if matches!(b.get(probe), Some(b',' | b'}')) {
                        *ib = vb_start + vlen;
                        matched = true;
                    }
                }
                if !matched {
                    scanned_a_end = Some(va_end);
                    *ia = va_start;
                }
            }
        }
        if !matched {
            if in_engram_warm {
                if matches!(key, b"state" | b"resident_bytes" | b"unsettled_bytes") {
                    if let Some(end) = scanned_a_end {
                        *ia = end;
                    } else {
                        scan_json_value(a, ia, depth + 1)?;
                    }
                    // `scan_json_value` proves UTF-8 validity on `b`.
                    scan_json_value(b, ib, depth + 1)?;
                } else if a.get(*ia) == Some(&b'{') && b.get(*ib) == Some(&b'{') {
                    if !compare_json_objects_lockstep(
                        a,
                        ia,
                        b,
                        ib,
                        false,
                        false,
                        depth + 1,
                        valid_spans,
                    )? {
                        return None;
                    }
                } else if a.get(*ia) == Some(&b'[') && b.get(*ib) == Some(&b'[') {
                    if !compare_json_arrays_lockstep(a, ia, b, ib, depth + 1, valid_spans)? {
                        return None;
                    }
                } else {
                    return None;
                }
            } else if is_timestamp_field_bytes(key) || is_measurement_field_bytes(key) {
                if let Some(end) = scanned_a_end {
                    *ia = end;
                } else {
                    scan_json_value(a, ia, depth + 1)?;
                }
                // `scan_json_value` proves UTF-8 validity on `b`.
                scan_json_value(b, ib, depth + 1)?;
            } else if is_id_field_bytes(key)
                && a.get(*ia) == Some(&b'"')
                && b.get(*ib) == Some(&b'"')
            {
                let (sa, ea, ha) = scan_json_string(a, ia)?;
                let (sb, eb, hb) = scan_json_string(b, ib)?;
                if ha || hb {
                    return None;
                }
                let id_a = std::str::from_utf8(&a[sa..ea]).ok()?;
                let id_b = std::str::from_utf8(&b[sb..eb]).ok()?;
                if !is_minted_id(id_a) || !is_minted_id(id_b) {
                    return None;
                }
            } else if key == b"ember" && a.get(*ia) == Some(&b'{') && b.get(*ib) == Some(&b'{') {
                if !compare_json_objects_lockstep(
                    a,
                    ia,
                    b,
                    ib,
                    true,
                    false,
                    depth + 1,
                    valid_spans,
                )? {
                    return None;
                }
            } else if key == b"engram_warm"
                && a.get(*ia) == Some(&b'{')
                && b.get(*ib) == Some(&b'{')
            {
                if !compare_json_objects_lockstep(
                    a,
                    ia,
                    b,
                    ib,
                    false,
                    true,
                    depth + 1,
                    valid_spans,
                )? {
                    return None;
                }
            } else if a.get(*ia) == Some(&b'{') && b.get(*ib) == Some(&b'{') {
                if !compare_json_objects_lockstep(
                    a,
                    ia,
                    b,
                    ib,
                    false,
                    false,
                    depth + 1,
                    valid_spans,
                )? {
                    return None;
                }
            } else if a.get(*ia) == Some(&b'[') && b.get(*ib) == Some(&b'[') {
                if !compare_json_arrays_lockstep(a, ia, b, ib, depth + 1, valid_spans)? {
                    return None;
                }
            } else {
                return None;
            }
        }
        need_comma_a = true;
        need_comma_b = true;
    }
}

/// Trim leading and trailing RFC 8259 JSON whitespace from `bytes`.
#[inline]
fn trim_ascii_ws(mut bytes: &[u8]) -> &[u8] {
    while let Some(&first) = bytes.first() {
        if matches!(first, b' ' | b'\t' | b'\r' | b'\n') {
            bytes = &bytes[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = bytes.last() {
        if matches!(last, b' ' | b'\t' | b'\r' | b'\n') {
            bytes = &bytes[..bytes.len() - 1];
        } else {
            break;
        }
    }
    bytes
}

/// Fast zero-DOM proof that two JSON object bodies agree after volatile and
/// rank-local normalization. Returns `Some(true)` only on a complete RFC 8259
/// proof; returns `None` for any fallback case (NDJSON, SSE, reordered keys,
/// disagreements, or syntax errors).
#[cfg(test)]
pub(super) fn json_objects_agree_fast(a: &[u8], b: &[u8]) -> Option<bool> {
    let mut cache = FirstBodyCache::default();
    json_objects_agree_fast_cached(a, b, &mut cache)
}

fn json_objects_agree_fast_cached(a: &[u8], b: &[u8], cache: &mut FirstBodyCache) -> Option<bool> {
    if cache.valid_utf8 == Some(false) {
        return None;
    }
    let ta = trim_ascii_ws(a);
    let tb = trim_ascii_ws(b);
    if ta.first() != Some(&b'{') || tb.first() != Some(&b'{') {
        return None;
    }
    let mut ia = 0usize;
    let mut ib = 0usize;
    let agreed = compare_json_objects_lockstep(
        ta,
        &mut ia,
        tb,
        &mut ib,
        false,
        false,
        0,
        &mut cache.valid_spans,
    )?;
    if !agreed {
        return None;
    }
    json_skip_ws(ta, &mut ia);
    json_skip_ws(tb, &mut ib);
    (ia == ta.len() && ib == tb.len()).then_some(true)
}

#[inline]
fn validate_json_whole(bytes: &[u8]) -> bool {
    let mut i = 0usize;
    if scan_json_value(bytes, &mut i, 0).is_none() {
        return false;
    }
    json_skip_ws(bytes, &mut i);
    i == bytes.len()
}

/// Compare two JSON payload slices without DOM allocation when both are objects
/// differing only in volatile/rank-local fields. `compare_json_objects_lockstep`
/// proves UTF-8 and RFC 8259 validity on every byte consumed from both slices.
#[inline]
fn json_payload_pair_agrees(a: &[u8], b: &[u8]) -> bool {
    let ta = trim_ascii_ws(a);
    let tb = trim_ascii_ws(b);
    if ta.first() != Some(&b'{') || tb.first() != Some(&b'{') {
        return false;
    }
    let mut ia = 0usize;
    let mut ib = 0usize;
    let mut spans = ValidSpanCache::default();
    let Some(true) =
        compare_json_objects_lockstep(ta, &mut ia, tb, &mut ib, false, false, 0, &mut spans)
    else {
        return false;
    };
    json_skip_ws(ta, &mut ia);
    json_skip_ws(tb, &mut ib);
    ia == ta.len() && ib == tb.len()
}

/// Scan LF-only non-empty NDJSON lines from `bytes` (which caller already
/// proved valid UTF-8). Any `\r` or non-JSON leading byte returns `None` so
/// the caller falls back to `decode_body`.
fn scan_ndjson_lines(bytes: &[u8]) -> Option<Vec<CachedNdjsonLine>> {
    let mut spans = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let raw_start = pos;
        let (line_end, terminated_by_lf) = match find_lf_or_cr(bytes, raw_start) {
            Some((_, b'\r')) => return None,
            Some((idx, _)) => {
                pos = idx + 1;
                (idx, true)
            }
            None => {
                pos = bytes.len();
                (bytes.len(), false)
            }
        };
        let raw_line = &bytes[raw_start..line_end];
        let trimmed = trim_ascii_ws(raw_line);
        if trimmed.is_empty() {
            continue;
        }
        let first = trimmed[0];
        if !matches!(
            first,
            b'{' | b'[' | b'"' | b't' | b'f' | b'n' | b'-' | b'0'..=b'9'
        ) {
            return None;
        }
        let trim_start = trimmed.as_ptr() as usize - bytes.as_ptr() as usize;
        spans.push(CachedNdjsonLine {
            raw_start,
            raw_end: pos,
            trim_start,
            trim_end: trim_start + trimmed.len(),
            terminated_by_lf,
            validated: false,
        });
    }
    (spans.len() >= 2).then_some(spans)
}

/// Skip empty LF-delimited lines in `b`, rejecting `\r` so CRLF falls back to
/// `decode_body`.
#[inline]
fn skip_ndjson_empty_lines(bytes: &[u8], pos: &mut usize) -> Result<(), ()> {
    while *pos < bytes.len() {
        match bytes[*pos] {
            b'\n' => *pos += 1,
            b'\r' => return Err(()),
            _ => break,
        }
    }
    Ok(())
}

/// Fast zero-DOM proof that two multi-line LF-delimited NDJSON bodies (e.g.
/// Ollama streams whose terminal line carries rank-local durations) agree.
/// Returns `Some(true)` only on a complete RFC 8259 proof; any disagreement,
/// CRLF framing, or non-object difference falls back to `decode_body`.
fn ndjson_bodies_agree_fast_cached(a: &[u8], b: &[u8], cache: &mut FirstBodyCache) -> Option<bool> {
    let a_utf8 = *cache
        .valid_utf8
        .get_or_insert_with(|| is_valid_utf8_fast(a));
    if !a_utf8 {
        return None;
    }
    let lines_a = cache
        .ndjson_lines
        .get_or_insert_with(|| scan_ndjson_lines(a))
        .as_mut()?;
    let mut idx = 0usize;
    let mut pos_b = 0usize;
    let total = lines_a.len();
    while idx < total {
        skip_ndjson_empty_lines(b, &mut pos_b).ok()?;
        if pos_b >= b.len() {
            return None;
        }
        let ra = lines_a[idx].raw_start;
        let run = common_prefix_len(&a[ra..], &b[pos_b..]);
        if run > 0 {
            let limit = ra + run;
            let mut end_idx = idx + lines_a[idx..].partition_point(|l| l.raw_end <= limit);
            while end_idx > idx {
                let last = &lines_a[end_idx - 1];
                if last.terminated_by_lf
                    || (last.raw_end == a.len() && pos_b + (last.raw_end - ra) == b.len())
                {
                    break;
                }
                end_idx -= 1;
            }
            if end_idx > idx {
                let val_start = idx.max(cache.ndjson_validated_prefix);
                if val_start < end_idx {
                    for line in &mut lines_a[val_start..end_idx] {
                        if !line.validated {
                            if !validate_json_whole(&a[line.trim_start..line.trim_end]) {
                                return None;
                            }
                            line.validated = true;
                        }
                    }
                }
                if idx <= cache.ndjson_validated_prefix {
                    cache.ndjson_validated_prefix = cache.ndjson_validated_prefix.max(end_idx);
                }
                pos_b += lines_a[end_idx - 1].raw_end - ra;
                idx = end_idx;
                continue;
            }
        }

        // Next non-empty line in `b` did not byte-match `lines_a[idx]` directly.
        let mut trimmed_b: &[u8] = b"";
        while pos_b < b.len() {
            let line_start = pos_b;
            let line_end = match find_lf_or_cr(b, line_start) {
                Some((_, b'\r')) => return None,
                Some((lf, _)) => {
                    pos_b = lf + 1;
                    lf
                }
                None => {
                    pos_b = b.len();
                    b.len()
                }
            };
            let raw_b = &b[line_start..line_end];
            let s_b = std::str::from_utf8(raw_b).ok()?;
            let t = s_b.trim();
            if !t.is_empty() {
                trimmed_b = t.as_bytes();
                break;
            }
        }
        if trimmed_b.is_empty() {
            return None;
        }
        let line_a = &mut lines_a[idx];
        let slice_a = &a[line_a.trim_start..line_a.trim_end];
        if slice_a == trimmed_b {
            if !line_a.validated {
                if !validate_json_whole(slice_a) {
                    return None;
                }
                line_a.validated = true;
            }
        } else if json_payload_pair_agrees(slice_a, trimmed_b) {
            line_a.validated = true;
        } else {
            return None;
        }
        idx += 1;
        if idx == cache.ndjson_validated_prefix + 1 {
            cache.ndjson_validated_prefix = idx;
        }
    }
    while pos_b < b.len() {
        let line_start = pos_b;
        let line_end = match find_lf_or_cr(b, line_start) {
            Some((_, b'\r')) => return None,
            Some((lf, _)) => {
                pos_b = lf + 1;
                lf
            }
            None => {
                pos_b = b.len();
                b.len()
            }
        };
        let s_b = std::str::from_utf8(&b[line_start..line_end]).ok()?;
        if !s_b.trim().is_empty() {
            return None;
        }
    }
    Some(true)
}

/// Parse one LF-only SSE frame from `bytes` starting at `*pos`. Rejects `\r`
/// and unsupported SSE fields so `decode_sse` handles them. When
/// `verify_utf8` is true (peer `b`), validates UTF-8 on every line read so no
/// invalid byte can hide in comments or overwritten duplicate `event:`/`data:`
/// lines.
fn next_sse_frame(
    bytes: &[u8],
    pos: &mut usize,
    verify_utf8: bool,
) -> Result<Option<CachedSseFrame>, ()> {
    let mut raw_start: Option<usize> = None;
    let mut event: Option<(usize, usize)> = None;
    let mut data: Option<Option<(usize, usize)>> = None;
    loop {
        if *pos >= bytes.len() {
            if let Some(rs) = raw_start {
                let payload = data.ok_or(())?;
                return Ok(Some(CachedSseFrame {
                    raw_start: rs,
                    raw_end: *pos,
                    terminated_by_blank: false,
                    event,
                    data: payload,
                    validated: payload.is_none(),
                }));
            }
            return Ok(None);
        }
        let line_start = *pos;
        let (line_end, had_lf) = match find_lf_or_cr(bytes, line_start) {
            Some((_, b'\r')) => return Err(()),
            Some((idx, _)) => {
                *pos = idx + 1;
                (idx, true)
            }
            None => {
                *pos = bytes.len();
                (bytes.len(), false)
            }
        };
        let line = &bytes[line_start..line_end];
        if line.is_empty() {
            if let Some(rs) = raw_start {
                let payload = data.ok_or(())?;
                let terminated_by_blank =
                    had_lf && *pos >= 2 && bytes[*pos - 2] == b'\n' && bytes[*pos - 1] == b'\n';
                return Ok(Some(CachedSseFrame {
                    raw_start: rs,
                    raw_end: *pos,
                    terminated_by_blank,
                    event,
                    data: payload,
                    validated: payload.is_none(),
                }));
            }
            continue;
        }
        if line[0] == b':' {
            if verify_utf8 && !is_valid_utf8_fast(line) {
                return Err(());
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix(b"data: ") {
            if verify_utf8 && !is_valid_utf8_fast(rest) {
                return Err(());
            }
            if raw_start.is_none() {
                raw_start = Some(line_start);
            }
            let val_start = line_start + 6;
            data = Some((rest != b"[DONE]").then_some((val_start, line_end)));
        } else if let Some(rest) = line.strip_prefix(b"event: ") {
            if verify_utf8 && !is_valid_utf8_fast(rest) {
                return Err(());
            }
            if raw_start.is_none() {
                raw_start = Some(line_start);
            }
            let val_start = line_start + 7;
            event = Some((val_start, line_end));
        } else {
            let Ok(s) = std::str::from_utf8(line) else {
                return Err(());
            };
            if !s.trim().is_empty() {
                return Err(());
            }
        }
    }
}

/// Skip leading empty lines and `: ...` SSE comment lines in `bytes` before the
/// next frame begins, validating UTF-8 and rejecting `\r` on skipped comments.
#[inline]
fn skip_sse_leading_ignorable(bytes: &[u8], pos: &mut usize) -> Result<(), ()> {
    while *pos < bytes.len() {
        match bytes[*pos] {
            b'\n' => *pos += 1,
            b'\r' => return Err(()),
            b':' => match find_lf_or_cr(bytes, *pos) {
                Some((_, b'\r')) => return Err(()),
                Some((idx, _)) => {
                    if !is_valid_utf8_fast(&bytes[*pos..idx]) {
                        return Err(());
                    }
                    *pos = idx + 1;
                }
                None => {
                    if !is_valid_utf8_fast(&bytes[*pos..]) {
                        return Err(());
                    }
                    *pos = bytes.len();
                }
            },
            _ => break,
        }
    }
    Ok(())
}

/// Fast zero-DOM proof that two LF-delimited SSE bodies (such as OpenAI,
/// Responses, or Anthropic streams whose `: keep-alive` counts or terminal
/// rank-local timing fields differ across ranks) agree.
///
/// Jumps contiguous byte-identical frame runs via [`common_prefix_len`],
/// validating rank 0's JSON payloads at most once across all peer comparisons
/// and avoiding full-buffer UTF-8 / CR / line scans on matching peer spans.
fn sse_bodies_agree_fast_cached(a: &[u8], b: &[u8], cache: &mut FirstBodyCache) -> Option<bool> {
    let a_utf8 = *cache
        .valid_utf8
        .get_or_insert_with(|| is_valid_utf8_fast(a));
    if !a_utf8 {
        return None;
    }
    let frames_a = cache
        .sse_frames
        .get_or_insert_with(|| {
            let mut frames = Vec::new();
            let mut pos = 0usize;
            while let Some(frame) = next_sse_frame(a, &mut pos, false).ok()? {
                frames.push(frame);
            }
            Some(frames)
        })
        .as_mut()?;

    let mut idx = 0usize;
    let mut pos_b = 0usize;
    let total = frames_a.len();
    while idx < total {
        skip_sse_leading_ignorable(b, &mut pos_b).ok()?;
        if pos_b >= b.len() {
            return None;
        }
        let ra = frames_a[idx].raw_start;
        let run = common_prefix_len(&a[ra..], &b[pos_b..]);
        if run > 0 {
            let limit = ra + run;
            let mut end_idx = idx + frames_a[idx..].partition_point(|f| f.raw_end <= limit);
            while end_idx > idx {
                let last = &frames_a[end_idx - 1];
                if last.terminated_by_blank
                    || (last.raw_end == a.len() && pos_b + (last.raw_end - ra) == b.len())
                {
                    break;
                }
                end_idx -= 1;
            }
            if end_idx > idx {
                let val_start = idx.max(cache.sse_validated_prefix);
                if val_start < end_idx {
                    for frame in &mut frames_a[val_start..end_idx] {
                        if !frame.validated {
                            if let Some((ds, de)) = frame.data {
                                if !validate_json_whole(&a[ds..de]) {
                                    return None;
                                }
                            }
                            frame.validated = true;
                        }
                    }
                }
                if idx <= cache.sse_validated_prefix {
                    cache.sse_validated_prefix = cache.sse_validated_prefix.max(end_idx);
                }
                pos_b += frames_a[end_idx - 1].raw_end - ra;
                idx = end_idx;
                continue;
            }
        }

        let frame_b = next_sse_frame(b, &mut pos_b, true).ok()??;
        let frame_a = &mut frames_a[idx];
        let events_match = match (frame_a.event, frame_b.event) {
            (None, None) => true,
            (Some((sa, ea)), Some((sb, eb))) => a[sa..ea] == b[sb..eb],
            _ => false,
        };
        if !events_match {
            return None;
        }
        match (frame_a.data, frame_b.data) {
            (None, None) => {}
            (Some((sa, ea)), Some((sb, eb))) => {
                let slice_a = &a[sa..ea];
                let slice_b = &b[sb..eb];
                if slice_a == slice_b {
                    if !frame_a.validated {
                        if !validate_json_whole(slice_a) {
                            return None;
                        }
                        frame_a.validated = true;
                    }
                } else if json_payload_pair_agrees(slice_a, slice_b) {
                    frame_a.validated = true;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
        idx += 1;
        if idx == cache.sse_validated_prefix + 1 {
            cache.sse_validated_prefix = idx;
        }
    }
    next_sse_frame(b, &mut pos_b, true)
        .ok()?
        .is_none()
        .then_some(true)
}

/// Compare two rank responses after replacing every field a rank necessarily
/// mints differently. The model's choices, usage, frame sequence and completion
/// record are still compared exactly; only per-rank bookkeeping is normalised.
///
/// A body with no decoded form on either side is [`BodyAgreement::Undecodable`]
/// rather than a disagreement: it proves nothing about the content, so it never
/// aborts the world. Two blank bodies are both "no content" and agree.
#[cfg(test)]
pub(super) fn compare_bodies(a: &[u8], b: &[u8]) -> BodyAgreement {
    let mut cache = FirstBodyCache::default();
    compare_bodies_cached(a, b, &mut cache)
}

/// [`compare_bodies`] reusing per-lane rank-0 validation and decode state
/// across multiple peer comparisons.
fn compare_bodies_cached(a: &[u8], b: &[u8], cache: &mut FirstBodyCache) -> BodyAgreement {
    if a.len() == b.len() && (a.len() < 128 || a[a.len() - 64..] == b[b.len() - 64..]) && a == b {
        return BodyAgreement::Agree;
    }
    let blank = |body: &[u8]| body.iter().all(u8::is_ascii_whitespace);
    match (blank(a), blank(b)) {
        (true, true) => return BodyAgreement::Agree, // neither carries content
        (true, false) | (false, true) => return BodyAgreement::Disagree,
        (false, false) => {}
    }
    if json_objects_agree_fast_cached(a, b, cache) == Some(true)
        || ndjson_bodies_agree_fast_cached(a, b, cache) == Some(true)
        || sse_bodies_agree_fast_cached(a, b, cache) == Some(true)
    {
        return BodyAgreement::Agree;
    }
    let decoded_a = cache.decoded.get_or_insert_with(|| decode_body(a));
    match (decoded_a.as_ref(), decode_body(b)) {
        (Some(a), Some(b)) if a == &b => BodyAgreement::Agree,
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

#[cfg(test)]
pub(super) fn compare_rank(first: &Response, other: &Response, streaming: bool) -> RankComparison {
    let mut cache = FirstBodyCache::default();
    compare_rank_cached(first, other, streaming, &mut cache)
}

fn compare_rank_cached(
    first: &Response,
    other: &Response,
    streaming: bool,
    cache: &mut FirstBodyCache,
) -> RankComparison {
    // Stamped lanes normally have byte-identical headers. In that case the
    // status line and content type cannot differ; still compare both bodies.
    if first.status != other.status
        || (streaming
            && first.status == 200
            && first.head() != other.head()
            && is_event_stream_response(first)
            && is_event_stream_response(other)
            && (response_status_line(&first.raw) != response_status_line(&other.raw)
                || !response_content_types_match(&first.raw, &other.raw)))
    {
        return RankComparison::Differs;
    }
    match compare_bodies_cached(first.body(), other.body(), cache) {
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
    let mut cache = FirstBodyCache::default();
    let mut undecodable = None;
    let mut differing = Vec::new();
    for (rank, other) in others {
        match compare_rank_cached(first, other, streaming, &mut cache) {
            RankComparison::Agree => {}
            RankComparison::Differs => {
                differing.push((rank, divergence_site(first.body(), other.body())));
            }
            RankComparison::Undecodable => {
                if undecodable.is_none() {
                    undecodable = Some((rank, divergence_site(first.body(), other.body())));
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
pub(super) static UNVERIFIED_BODIES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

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
///   seconds, Ollama RFC 3339).
/// * **measurements**: any `*_ms`, `*_seconds` or `*_duration` (`ttft_ms`,
///   `itl_ms`, `replay_seconds`, Ollama's `total_duration`/`eval_duration`/...).
/// * **Engram warm progress**: `engram_warm.state`,
///   `engram_warm.resident_bytes` and `engram_warm.unsettled_bytes`. The pass
///   is process-wide background work, and the rank fronts answer `/health` on
///   their own threads: one probe's four polls can sample different resident
///   bytes, different settle scans, or straddle the finish.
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
            // The boot self-test state is process state, not a rank fact: two
            // ranks can straddle Running/Finished at one poll, and a starting
            // 503 body carries the same field. The world front publishes its
            // own answer.
            map.remove("self_test");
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
    key.ends_with("_ms")
        || key.ends_with("_seconds")
        || key.ends_with("_duration")
        || matches!(key, "prompt_per_second" | "predicted_per_second")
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

#[cfg(test)]
mod fast_stream_verdict_tests {
    use super::*;

    #[test]
    fn lf_stream_verdict_preserves_block_boundaries_and_refusals_across_peers() {
        let first = b"event: message\ndata: 1\n\ndata: [DONE]\n\n";
        let mut cache = FirstBodyCache::default();
        // Empty lines separate blocks. Whitespace-only lines and comments do
        // not, repeated fields take their last value, and EOF ends a block.
        let peer = b"\n\n: ignore\n\n\nevent: old\nevent: message\ndata: bad\n \t\n: ignore\ndata: 1\n\n\n\ndata: [DONE]";
        assert_eq!(
            sse_bodies_agree_fast_cached(first, peer, &mut cache),
            Some(true)
        );
        for (body, expected) in [
            (
                &b"event: message\ndata: 2\n\ndata: [DONE]"[..],
                BodyAgreement::Disagree,
            ),
            (
                &b"event: message\n\ndata: 1\n\ndata: [DONE]"[..],
                BodyAgreement::Undecodable,
            ),
            (
                &b"event: message\ndata: 1\n\ndata: [DONE]\nretry: 3"[..],
                BodyAgreement::Undecodable,
            ),
            (
                &b"event: message\ndata: 1\n\ndata: [DONE]\ndata: bad"[..],
                BodyAgreement::Undecodable,
            ),
        ] {
            assert_eq!(compare_bodies_cached(first, body, &mut cache), expected);
        }
    }

    #[test]
    fn fast_sse_and_ndjson_paths_match_decode_body_on_agree_disagree_and_malformed() {
        // SSE: differing keep-alives, minted ids, created timestamps, rank-local ember, and [DONE].
        let sse0 = b": keep-alive\n\nevent: message\ndata: {\"id\":\"chatcmpl-ember-0001\",\"created\":100,\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"id\":\"chatcmpl-ember-0001\",\"created\":100,\"ember\":{\"elapsed_ms\":12}}\n\ndata: [DONE]\n\n";
        let sse1 = b": keep-alive\n\n: keep-alive\n\nevent: message\ndata: {\"id\":\"chatcmpl-ember-0002\",\"created\":101,\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"id\":\"chatcmpl-ember-0002\",\"created\":101,\"ember\":{\"elapsed_ms\":99}}\n\ndata: [DONE]\n\n";
        let mut cache = FirstBodyCache::default();
        assert_eq!(
            sse_bodies_agree_fast_cached(sse0, sse1, &mut cache),
            Some(true)
        );
        assert_eq!(compare_bodies(sse0, sse1), BodyAgreement::Agree);

        // SSE: real content mismatch must still report Disagree.
        let sse_bad = b": keep-alive\n\nevent: message\ndata: {\"id\":\"chatcmpl-ember-0002\",\"created\":101,\"choices\":[{\"delta\":{\"content\":\"bye\"}}]}\n\ndata: {\"id\":\"chatcmpl-ember-0002\",\"created\":101,\"ember\":{\"elapsed_ms\":99}}\n\ndata: [DONE]\n\n";
        assert_eq!(compare_bodies(sse0, sse_bad), BodyAgreement::Disagree);

        // SSE: identical malformed payload with differing keep-alive count must report Undecodable.
        let sse_mal0 = b": keep-alive\n\ndata: {bad\n\n";
        let sse_mal1 = b": keep-alive\n\n: keep-alive\n\ndata: {bad\n\n";
        assert_eq!(
            compare_bodies(sse_mal0, sse_mal1),
            BodyAgreement::Undecodable
        );

        // NDJSON: Ollama multi-line stream differing only in rank-local durations agrees on fast path.
        let nd0 = b"{\"model\":\"m\",\"message\":{\"content\":\"a\"},\"done\":false}\n{\"model\":\"m\",\"created_at\":\"2026-12-01T00:00:00Z\",\"done\":true,\"total_duration\":100,\"eval_duration\":50}\n";
        let nd1 = b"{\"model\":\"m\",\"message\":{\"content\":\"a\"},\"done\":false}\n{\"model\":\"m\",\"created_at\":\"2026-12-01T00:00:01Z\",\"done\":true,\"total_duration\":200,\"eval_duration\":99}\n";
        let mut nd_cache = FirstBodyCache::default();
        assert_eq!(
            ndjson_bodies_agree_fast_cached(nd0, nd1, &mut nd_cache),
            Some(true)
        );
        assert_eq!(compare_bodies(nd0, nd1), BodyAgreement::Agree);

        // NDJSON: real content mismatch reports Disagree; malformed line reports Undecodable.
        let nd_diff = b"{\"model\":\"m\",\"message\":{\"content\":\"b\"},\"done\":false}\n{\"model\":\"m\",\"created_at\":\"2026-12-01T00:00:01Z\",\"done\":true,\"total_duration\":200,\"eval_duration\":99}\n";
        assert_eq!(compare_bodies(nd0, nd_diff), BodyAgreement::Disagree);
        let nd_mal0 = b"{\"ok\":1}\n{bad\n";
        let nd_mal1 = b"{\"ok\":1}\n\n{bad\n";
        assert_eq!(compare_bodies(nd_mal0, nd_mal1), BodyAgreement::Undecodable);
    }

    #[test]
    fn local_witness_fast_path_matches_http_verdict_for_agree_unavailable_and_disagree() {
        // Reserve 4 unique loopback ports with no active HTTP accept loop:
        // succeeding proves zero TCP traffic occurred on the local fast path.
        let listeners: Vec<std::net::TcpListener> = (0..4)
            .map(|_| std::net::TcpListener::bind("127.0.0.1:0").unwrap())
            .collect();
        let ports: Vec<u16> = listeners
            .iter()
            .map(|l| l.local_addr().unwrap().port())
            .collect();
        let tables: Vec<crate::serve::LaneWitnessTable> = (0..4)
            .map(|_| crate::serve::LaneWitnessTable::default())
            .collect();
        let _guards: Vec<crate::serve::LocalWitnessGuard> = ports
            .iter()
            .zip(&tables)
            .map(|(&p, t)| crate::serve::LocalWitnessGuard::register(p, t.clone()))
            .collect();

        let stamps_owned: Vec<String> = (0..16).map(|i| format!("1.local{i:02}")).collect();
        let stamps: Vec<&str> = stamps_owned.iter().map(String::as_str).collect();
        for table in &tables {
            for (i, s) in stamps_owned.iter().enumerate() {
                table.record(
                    s.clone(),
                    crate::serve::LaneWitnessRecord {
                        digest: format!("{:064x}", i + 1),
                        tokens: 8,
                        usage: 8,
                        exact: true,
                        ambiguous: false,
                    },
                );
            }
        }

        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        match cohort_record_witness(&ports, &stamps, &world) {
            CohortOutcome::Agrees(w) => {
                assert_eq!(w.ranks, 4);
                assert_eq!(w.lanes, 16);
                let (expected, _) =
                    crate::serve::cohort_witness_digest(&tables[0], &stamps).unwrap();
                assert_eq!(w.digest, expected);
            }
            _ => panic!("expected local cohort witness agreement"),
        }
        assert!(world.abort_reason().is_none());

        // Missing stamp -> Unavailable without aborting the world.
        assert!(matches!(
            cohort_record_witness(&ports, &["1.missing"], &world),
            CohortOutcome::Unavailable(_)
        ));
        assert!(world.abort_reason().is_none());

        // Inexact stamp on rank 3 -> Unavailable without aborting the world.
        for (rank, table) in tables.iter().enumerate() {
            table.record(
                "1.inexact".to_string(),
                crate::serve::LaneWitnessRecord {
                    digest: "ab".repeat(32),
                    tokens: 4,
                    usage: 5,
                    exact: rank != 3,
                    ambiguous: false,
                },
            );
        }
        assert!(matches!(
            cohort_record_witness(&ports, &["1.inexact"], &world),
            CohortOutcome::Unavailable(_)
        ));
        assert!(world.abort_reason().is_none());

        // Join lane metadata-only disagreement resolves via local witness tables.
        let b0 = "{\"model\":\"m0\",\"choices\":[{\"message\":{\"content\":\"ok\"}}]}";
        let b1 = "{\"model\":\"m1\",\"choices\":[{\"message\":{\"content\":\"ok\"}}]}";
        let body0 = parse_response(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{b0}",
                b0.len()
            )
            .into_bytes(),
        )
        .unwrap();
        let body1 = parse_response(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{b1}",
                b1.len()
            )
            .into_bytes(),
        )
        .unwrap();
        match classify_continuous_disagreement(
            crate::continuous::CohortKind::Join,
            &ports,
            &body0,
            &[(1, &body1)],
            InitialWitness::NotAttempted,
            false,
            Some("1.local00"),
        ) {
            ContinuousVerdict::MetadataOnly(LaneEvidence::Tokens { tokens, .. }) => {
                assert_eq!(tokens, 8);
            }
            _ => panic!("expected local join witness token agreement"),
        }

        // Digest mismatch on rank 1 -> Failed and aborts the world.
        for (rank, table) in tables.iter().enumerate() {
            table.record(
                "1.diverge".to_string(),
                crate::serve::LaneWitnessRecord {
                    digest: if rank == 1 {
                        "ff".repeat(32)
                    } else {
                        "11".repeat(32)
                    },
                    tokens: 8,
                    usage: 8,
                    exact: true,
                    ambiguous: false,
                },
            );
        }
        assert!(matches!(
            cohort_record_witness(&ports, &["1.diverge"], &world),
            CohortOutcome::Failed(_)
        ));
        assert!(world.abort_reason().is_some());
        drop(_guards);
        drop(listeners);
    }

    #[test]
    fn swar_json_string_and_int_array_validators_match_serde_json_exhaustively() {
        // 1. SWAR string scanner across every ASCII byte 0x00..=0x7f at every alignment 0..=17.
        for b in 0u8..=0x7f {
            for prefix_len in 0..=17 {
                let mut raw = Vec::with_capacity(prefix_len + 4);
                raw.push(b'"');
                raw.extend(std::iter::repeat_n(b'a', prefix_len));
                if b == b'"' {
                    raw.push(b'\\');
                    raw.push(b'"');
                } else if b == b'\\' {
                    raw.push(b'\\');
                    raw.push(b'\\');
                } else {
                    raw.push(b);
                }
                raw.push(b'"');
                let want = serde_json::from_slice::<serde_json::Value>(&raw).is_ok();
                let mut idx = 0usize;
                let got = scan_json_string(&raw, &mut idx).is_some() && idx == raw.len();
                assert_eq!(got, want, "byte=0x{b:02x} prefix={prefix_len}");
            }
        }
        for sample in [
            r#""hello world with multibyte \uD83E\uDD80 and emoji 🦀""#.as_bytes(),
            br#""lone high surrogate \uD800""#,
            br#""lone low surrogate \uDC00""#,
            br#""truncated \u12""#,
            br#""bad escape \x""#,
            br#""unterminated"#,
        ] {
            let want = serde_json::from_slice::<serde_json::Value>(sample).is_ok();
            let mut idx = 0usize;
            let got = scan_json_string(sample, &mut idx).is_some() && idx == sample.len();
            assert_eq!(got, want, "sample={sample:?}");
        }

        // 2. SWAR compact integer-array scanner across chunk-boundary alignments and edge cases.
        let mut big = String::from("[");
        for n in 0..4096 {
            if n > 0 {
                big.push(',');
            }
            big.push_str(&((n * 37) % 200_000).to_string());
        }
        big.push(']');
        assert!(validate_json_whole(big.as_bytes()));

        for valid in [
            "[]",
            "[0]",
            "[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]",
            "[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]",
            "[999999999999999999,0,123456789012345678,0]",
            "[1234567,89012345,0,12345678,9,0,-1,2.5,null,\"x\"]",
            "[123456789012345678]",
        ] {
            assert!(validate_json_whole(valid.as_bytes()), "valid={valid}");
        }

        // Invalid syntax at every 8-byte lane alignment must be rejected.
        for pad_elems in 0..=16 {
            let prefix = if pad_elems == 0 {
                String::new()
            } else {
                (0..pad_elems)
                    .map(|k| ((k % 9) + 1).to_string())
                    .collect::<Vec<_>>()
                    .join(",")
                    + ","
            };
            for bad_tail in [
                "00]",
                "01]",
                "01,2]",
                "0,01,2,3,4,5,6,7,8]",
                ",1]",
                "1,,2,3,4,5,6,7,8]",
                "1,]",
                "1234567890123456789]", // 19 digits -> defers to decode_body
                "1234567890123456789,1,2,3,4,5,6,7]",
                "12345678,01234567]",
            ] {
                let doc = format!("[{prefix}{bad_tail}");
                assert!(
                    !validate_json_whole(doc.as_bytes()),
                    "must reject or defer: {doc}"
                );
            }
        }
        // Leading zero crossing an exact 8-byte chunk boundary (`...0` at lane 7, `1` at lane 0).
        assert!(!validate_json_whole(b"[12,34,01,2,3,4,5,6,7]"));
        assert!(!validate_json_whole(b"[1,23,4,01,2,3,4,5,6,7]"));
        assert!(!validate_json_whole(b"[1,2,3,01,2,3,4,5,6,7,8]"));
        // Leading zero followed by `]` across chunk boundary IS valid!
        assert!(validate_json_whole(b"[12,34,0]"));
        assert!(validate_json_whole(b"[1,23,4,0]"));
        assert!(validate_json_whole(b"[1,2,3,4,0]"));
    }

    #[test]
    fn fast_verdict_rejects_invalid_utf8_in_peer_slices_and_handles_sse_ndjson_jumps() {
        // 1. Invalid UTF-8 in peer `b`'s volatile, dropped ember, engram_warm, or trailing bytes.
        let json_a = br#"{"id":"chatcmpl-ember-0001","prompt_token_ids":[1,2,3,4,5,6,7,8,9,10],"ember":{"ttft_ms":10,"snapshot_slot":1},"engram_warm":{"state":"warm","total_bytes":64}}"#;
        let bad_peers: &[&[u8]] = &[
            b"{\"id\":\"chatcmpl-ember-0002\",\"prompt_token_ids\":[1,2,3,4,5,6,7,8,9,10],\"ember\":{\"ttft_ms\":\"\xff\",\"snapshot_slot\":1},\"engram_warm\":{\"state\":\"warm\",\"total_bytes\":64}}",
            b"{\"id\":\"chatcmpl-ember-0002\",\"prompt_token_ids\":[1,2,3,4,5,6,7,8,9,10],\"ember\":{\"ttft_ms\":12,\"snapshot_slot\":\"\xff\"},\"engram_warm\":{\"state\":\"warm\",\"total_bytes\":64}}",
            b"{\"id\":\"chatcmpl-ember-0002\",\"prompt_token_ids\":[1,2,3,4,5,6,7,8,9,10],\"ember\":{\"ttft_ms\":12,\"snapshot_slot\":1},\"engram_warm\":{\"state\":\"\xff\",\"total_bytes\":64}}",
            b"{\"id\":\"chatcmpl-ember-0002\",\"prompt_token_ids\":[1,2,3,4,5,6,7,8,9,10],\"ember\":{\"ttft_ms\":12,\"snapshot_slot\":1},\"engram_warm\":{\"state\":\"warm\",\"total_bytes\":64}}\xff",
            b"\xff{\"id\":\"chatcmpl-ember-0002\",\"prompt_token_ids\":[1,2,3,4,5,6,7,8,9,10],\"ember\":{\"ttft_ms\":12,\"snapshot_slot\":1},\"engram_warm\":{\"state\":\"warm\",\"total_bytes\":64}}",
        ];
        for (idx, bad) in bad_peers.iter().enumerate() {
            let mut cache = FirstBodyCache::default();
            assert_eq!(
                json_objects_agree_fast_cached(json_a, bad, &mut cache),
                None,
                "bad json peer {idx} must not pass fast path"
            );
            assert_eq!(
                compare_bodies(json_a, bad),
                BodyAgreement::Undecodable,
                "bad json peer {idx} must be Undecodable"
            );
        }

        // 2. Multi-peer SSE with leading + mid-stream keep-alives, jump across identical frames,
        //    EOF without trailing blank line, and invalid UTF-8 in peer comments/overwritten lines.
        let mut sse0 = b": keep-alive\n\n".to_vec();
        for i in 0..40 {
            if i == 20 {
                sse0.extend_from_slice(b": mid-ka\n\n");
            }
            sse0.extend_from_slice(
                format!("data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"tok{i}\"}}}}]}}\n\n")
                    .as_bytes(),
            );
        }
        sse0.extend_from_slice(b"data: {\"ember\":{\"ttft_ms\":11.1}}\n\ndata: [DONE]\n\n");

        let mut sse1 = Vec::new();
        for i in 0..40 {
            if i == 10 {
                sse1.extend_from_slice(b": peer1-ka\n\n");
            }
            sse1.extend_from_slice(
                format!("data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"tok{i}\"}}}}]}}\n\n")
                    .as_bytes(),
            );
        }
        sse1.extend_from_slice(b"data: {\"ember\":{\"ttft_ms\":14.5}}\n\ndata: [DONE]");

        let mut sse2 = b": ka1\n\n: ka2\n\n".to_vec();
        for i in 0..40 {
            sse2.extend_from_slice(
                format!("data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"tok{i}\"}}}}]}}\n\n")
                    .as_bytes(),
            );
        }
        sse2.extend_from_slice(b"data: {\"ember\":{\"ttft_ms\":19.9}}\n\ndata: [DONE]\n\n");

        let mut cache = FirstBodyCache::default();
        assert_eq!(
            sse_bodies_agree_fast_cached(&sse0, &sse1, &mut cache),
            Some(true)
        );
        assert_eq!(
            sse_bodies_agree_fast_cached(&sse0, &sse2, &mut cache),
            Some(true)
        );
        assert!(cache.sse_validated_prefix >= 40);

        // 3. Opt-in `timings` wall-clock fields (`*_ms`, `*_per_second`) agree across ranks
        //    on both buffered JSON and SSE, while token-count mismatches (`cache_n`/`prompt_n`)
        //    still report disagreement.
        let t_rank0 = br#"{"id":"chatcmpl-ember-0001","choices":[{"index":0,"message":{"role":"assistant","content":"ok"}}],"timings":{"cache_n":8,"prompt_n":8,"prompt_total_n":16,"predicted_n":2,"queue_ms":0.5,"prompt_ms":10.0,"prompt_per_token_ms":1.25,"prompt_per_second":800.0,"predicted_ms":20.0,"predicted_per_token_ms":20.0,"predicted_per_second":50.0,"ttft_ms":10.5,"total_ms":30.5,"itl_p50_ms":20.0,"itl_p99_ms":20.0}}"#;
        let t_rank1 = br#"{"id":"chatcmpl-ember-0001","choices":[{"index":0,"message":{"role":"assistant","content":"ok"}}],"timings":{"cache_n":8,"prompt_n":8,"prompt_total_n":16,"predicted_n":2,"queue_ms":1.2,"prompt_ms":11.4,"prompt_per_token_ms":1.425,"prompt_per_second":701.75,"predicted_ms":21.1,"predicted_per_token_ms":21.1,"predicted_per_second":47.39,"ttft_ms":12.6,"total_ms":33.7,"itl_p50_ms":21.1,"itl_p99_ms":21.1}}"#;
        let t_mismatch = br#"{"id":"chatcmpl-ember-0001","choices":[{"index":0,"message":{"role":"assistant","content":"ok"}}],"timings":{"cache_n":0,"prompt_n":16,"prompt_total_n":16,"predicted_n":2,"queue_ms":1.2,"prompt_ms":11.4,"prompt_per_token_ms":0.71,"prompt_per_second":1403.5,"predicted_ms":21.1,"predicted_per_token_ms":21.1,"predicted_per_second":47.39,"ttft_ms":12.6,"total_ms":33.7,"itl_p50_ms":21.1,"itl_p99_ms":21.1}}"#;
        let mut t_cache = FirstBodyCache::default();
        assert_eq!(
            json_objects_agree_fast_cached(t_rank0, t_rank1, &mut t_cache),
            Some(true)
        );
        assert_eq!(compare_bodies(t_rank0, t_rank1), BodyAgreement::Agree);
        assert_eq!(compare_bodies(t_rank0, t_mismatch), BodyAgreement::Disagree);
        let sse_t0 = format!(
            "data: {}\n\ndata: [DONE]\n\n",
            std::str::from_utf8(t_rank0).unwrap()
        );
        let sse_t1 = format!(
            "data: {}\n\ndata: [DONE]\n\n",
            std::str::from_utf8(t_rank1).unwrap()
        );
        let mut sse_t_cache = FirstBodyCache::default();
        assert_eq!(
            sse_bodies_agree_fast_cached(sse_t0.as_bytes(), sse_t1.as_bytes(), &mut sse_t_cache),
            Some(true)
        );

        // Unrelated `*_per_second` keys are NOT neutralized: only the exact
        // `prompt_per_second` and `predicted_per_second` timing rates are.
        let other_rate0 = br#"{"id":"chatcmpl-ember-a","budget_per_second":10.0}"#;
        let other_rate1 = br#"{"id":"chatcmpl-ember-b","budget_per_second":20.0}"#;
        assert_ne!(
            json_objects_agree_fast(other_rate0, other_rate1),
            Some(true)
        );
        assert_eq!(
            compare_bodies(other_rate0, other_rate1),
            BodyAgreement::Disagree
        );

        // Invalid UTF-8 in peer SSE comment, trailing comment, and overwritten event line.
        let sse_base = b"event: msg\ndata: {\"a\":1}\n\ndata: [DONE]\n\n";
        for bad_sse in [
            &b": \xff\n\nevent: msg\ndata: {\"a\":1}\n\ndata: [DONE]\n\n"[..],
            &b"event: msg\ndata: {\"a\":1}\n\ndata: [DONE]\n\n: \xff\n"[..],
            &b"event: \xff\nevent: msg\ndata: {\"a\":1}\n\ndata: [DONE]\n\n"[..],
            &b"event: msg\ndata: \xff\ndata: {\"a\":1}\n\ndata: [DONE]\n\n"[..],
        ] {
            let mut c = FirstBodyCache::default();
            assert_eq!(
                sse_bodies_agree_fast_cached(sse_base, bad_sse, &mut c),
                None
            );
            assert_eq!(
                compare_bodies(sse_base, bad_sse),
                BodyAgreement::Undecodable
            );
        }

        // Identical malformed frame inside a contiguous jumped SSE span must still report Undecodable.
        let bad_jump0 = b": ka\n\ndata: {\"ok\":1}\n\ndata: {broken\n\ndata: [DONE]\n\n";
        let bad_jump1 = b"data: {\"ok\":1}\n\ndata: {broken\n\ndata: [DONE]\n\n";
        assert_eq!(
            compare_bodies(bad_jump0, bad_jump1),
            BodyAgreement::Undecodable
        );

        // 3. Multi-peer NDJSON with blank lines, identical-run jumps, and invalid UTF-8 refusal.
        let mut nd0 = Vec::new();
        let mut nd1 = b"\n".to_vec();
        for i in 0..30 {
            let line = format!(
                "{{\"model\":\"m\",\"message\":{{\"content\":\"t{i}\"}},\"done\":false}}\n"
            );
            nd0.extend_from_slice(line.as_bytes());
            nd1.extend_from_slice(line.as_bytes());
            if i == 15 {
                nd1.push(b'\n');
            }
        }
        nd0.extend_from_slice(b"{\"model\":\"m\",\"done\":true,\"total_duration\":100}\n");
        nd1.extend_from_slice(b"{\"model\":\"m\",\"done\":true,\"total_duration\":250}\n");
        let mut nd_cache = FirstBodyCache::default();
        assert_eq!(
            ndjson_bodies_agree_fast_cached(&nd0, &nd1, &mut nd_cache),
            Some(true)
        );
        assert_eq!(
            ndjson_bodies_agree_fast_cached(&nd0, &nd1, &mut nd_cache),
            Some(true)
        );
        assert!(nd_cache.ndjson_validated_prefix >= 30);

        let mut nd_bad_utf8 = nd1.clone();
        nd_bad_utf8.extend_from_slice(b"\xff\n");
        assert_eq!(
            compare_bodies(&nd0, &nd_bad_utf8),
            BodyAgreement::Undecodable
        );
    }
}
