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
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = RecordBody::default();
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    match key.as_ref() {
                        "digest" => out.digest = map.next_value::<LenientString>()?.0.unwrap_or_default(),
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
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = CohortBody::default();
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    match key.as_ref() {
                        "lanes" => out.lanes = map.next_value::<LenientUsize>()?.0.unwrap_or(0),
                        "exact" => out.exact = map.next_value::<LenientBool>()?.0.unwrap_or(false),
                        "digest" => out.digest = map.next_value::<LenientString>()?.0.unwrap_or_default(),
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
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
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
///
/// A read *failure* (transport, non-200, unparseable body, missing `lanes`, an
/// empty digest) is not a divergence: the record simply could not be read.
/// It returns [`CohortOutcome::ReadFailed`] and writes no rank record, so the
/// caller keeps the body gate in charge: agreeing or metadata-only bodies fail
/// only this cohort, while a sampled difference still aborts. The failure stays
/// local to this cohort's read; it must never reach
/// [`recorded_wave_failure`] for a sibling lane. A record that reads fine but
/// disagrees stays a [`CohortOutcome::Failed`] abort.
pub(super) fn cohort_record_witness(ports: &[u16], stamps: &[&str], world: &RankWorld) -> CohortOutcome {
    debug_assert!(
        stamps.iter().all(|stamp| !stamp.contains(',')),
        "a stamp cannot contain the query separator"
    );
    let fail_read = |reason: String| -> CohortOutcome {
        CohortOutcome::ReadFailed(format!("{reason}; no text was published"))
    };
    let query = format!("/internal/lane?stamps={}", stamps.join(","));
    let responses = fanout_internal_get(ports, &query);
    let mut digests = Vec::with_capacity(ports.len());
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
                        "rank {rank}'s record for the cohort is not exact (a suppressed terminal \
                         id)"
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
            if let Some((rank, site)) = first_body_disagreement(first, differing) {
                return ContinuousVerdict::Abort { rank, site };
            }
            if let Some(stamp) = stamp {
                let query = format!("/internal/lane?stamp={stamp}");
                let records: Vec<Option<LaneRecord>> = fanout_internal_get(ports, &query)
                    .into_iter()
                    .map(|res| {
                        let resp = res.ok()?;
                        if resp.status != 200 {
                            return None;
                        }
                        parse_lane_record_body(resp.body())
                    })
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

/// Fast RFC 8259 JSON whitespace skip.
#[inline]
fn json_skip_ws(s: &[u8], i: &mut usize) {
    while *i < s.len() && matches!(s[*i], b' ' | b'\t' | b'\r' | b'\n') {
        *i += 1;
    }
}

/// Scan and strictly validate one RFC 8259 JSON string at `s[*i] == b'"'`.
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
    while *i < s.len() {
        let b = s[*i];
        if b == b'"' {
            let end = *i;
            *i += 1;
            return Some((start, end, has_escape));
        }
        if b < 0x20 {
            return None;
        }
        if b == b'\\' {
            has_escape = true;
            *i += 1;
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
            continue;
        }
        *i += 1;
    }
    None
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

/// Scan and strictly validate any RFC 8259 JSON value without allocating.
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
            // Fast path for compact non-negative integer arrays such as
            // `prompt_token_ids: [12,345,...]`: validates exact RFC 8259
            // integer syntax without per-element recursion and falls back to
            // the generic loop on whitespace, floats, negatives, or nested
            // values.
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

/// Skip optional rank-local `"snapshot_slot"` / `"prefix"` entries directly
/// inside an `"ember"` object, advancing past the entry (and comma if any).
/// Returns `Some(true)` if the object reached `}` (closed), `Some(false)` if a
/// non-dropped member begins at `*i`, or `None` on malformed/ambiguous syntax.
fn skip_dropped_ember_entries(
    s: &[u8],
    i: &mut usize,
    need_comma: &mut bool,
    depth: usize,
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
        let key = if !esc {
            std::str::from_utf8(&s[ks..ke]).ok()?
        } else {
            *i = saved;
            return Some(false);
        };
        if !matches!(key, "snapshot_slot" | "prefix") {
            *i = saved;
            return Some(false);
        }
        json_skip_ws(s, i);
        if s.get(*i) != Some(&b':') {
            return None;
        }
        *i += 1;
        scan_json_value(s, i, depth + 1)?;
        *need_comma = true;
    }
}

/// Compare two JSON arrays in lockstep without allocating a DOM. Returns
/// `Some(true)` only when both arrays are proven valid RFC 8259 JSON whose
/// normalized forms are identical; returns `None` to fall back to `decode_body`.
/// Per-lane validation cache shared across peer comparisons against rank 0's
/// immutable response body.
#[derive(Default)]
struct FirstBodyCache {
    /// Cached `std::str::from_utf8(a)` validation result (`Some(true)` = valid
    /// UTF-8, `Some(false)` = invalid).
    valid_utf8: Option<bool>,
    /// Largest RFC 8259 value span `(start, end, depth)` already validated in
    /// the trimmed rank-0 body, so peers 2..N skip re-scanning a large
    /// identical array such as `prompt_token_ids` and only run `memcmp`.
    valid_span: Option<(usize, usize, usize)>,
    /// Cached NDJSON trimmed line spans `(start, end, validated)` in rank 0's
    /// body (`Some(Some(lines))` when rank 0 has >=2 non-empty lines).
    ndjson_lines: Option<Option<Vec<(usize, usize, bool)>>>,
    /// Cached SSE frame spans `(event_span, data_span, validated)` in rank 0's
    /// body (when rank 0 has no `\r` and parses cleanly as SSE;
    /// `data_span == None` represents `[DONE]`).
    sse_frames: Option<Option<Vec<(Option<(usize, usize)>, Option<(usize, usize)>, bool)>>>,
    /// Lazy fallback DOM decode of rank 0, populated only if a peer cannot be
    /// proven on the zero-DOM fast path.
    decoded: Option<Option<DecodedBody>>,
}

fn compare_json_arrays_lockstep(
    a: &[u8],
    ia: &mut usize,
    b: &[u8],
    ib: &mut usize,
    depth: usize,
    valid_span: &mut Option<(usize, usize, usize)>,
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
            if let Some((cs, ce, cd)) = *valid_span {
                if cs == va_start && depth <= cd {
                    *ia = ce;
                } else {
                    scan_json_value(a, ia, depth + 1)?;
                }
            } else {
                scan_json_value(a, ia, depth + 1)?;
            }
            let vlen = *ia - va_start;
            if vlen >= 256 && valid_span.is_none_or(|(cs, ce, _)| vlen > ce - cs) {
                *valid_span = Some((va_start, *ia, depth));
            }
            if b.get(vb_start..vb_start + vlen) == Some(&a[va_start..*ia]) {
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
                        valid_span,
                    )? {
                        return None;
                    }
                } else if a.get(*ia) == Some(&b'[') {
                    if !compare_json_arrays_lockstep(a, ia, b, ib, depth + 1, valid_span)? {
                        return None;
                    }
                } else {
                    return None;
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
/// Any byte-identical valid JSON sub-value (such as a 173k `prompt_token_ids`
/// array) is proven equal in one syntax scan + `memcmp` without constructing a
/// `serde_json::Value` tree, because normalization is a pure function of its
/// input. Any structural difference, reordered key, `/health` seed merge, or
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
    valid_span: &mut Option<(usize, usize, usize)>,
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
            let done_a = skip_dropped_ember_entries(a, ia, &mut need_comma_a, depth)?;
            let done_b = skip_dropped_ember_entries(b, ib, &mut need_comma_b, depth)?;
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
        if esca || escb || a[ksa..kea] != b[ksb..keb] {
            return None;
        }
        let key = std::str::from_utf8(&a[ksa..kea]).ok()?;
        // Defer `/health` seed-merge and `self_test` removal to `decode_body`.
        if matches!(key, "graphs_ready" | "self_test") {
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
        if a.get(va_start) == b.get(vb_start) {
            if let Some((cs, ce, cd)) = *valid_span {
                if cs == va_start && depth <= cd {
                    *ia = ce;
                } else {
                    scan_json_value(a, ia, depth + 1)?;
                }
            } else {
                scan_json_value(a, ia, depth + 1)?;
            }
            let vlen = *ia - va_start;
            if vlen >= 256 && valid_span.is_none_or(|(cs, ce, _)| vlen > ce - cs) {
                *valid_span = Some((va_start, *ia, depth));
            }
            if b.get(vb_start..vb_start + vlen) == Some(&a[va_start..*ia]) {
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
                *ia = va_start;
            }
        }
        if !matched {
            if in_engram_warm {
                if matches!(key, "state" | "resident_bytes" | "unsettled_bytes") {
                    scan_json_value(a, ia, depth + 1)?;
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
                        valid_span,
                    )? {
                        return None;
                    }
                } else if a.get(*ia) == Some(&b'[') && b.get(*ib) == Some(&b'[') {
                    if !compare_json_arrays_lockstep(a, ia, b, ib, depth + 1, valid_span)? {
                        return None;
                    }
                } else {
                    return None;
                }
            } else if is_timestamp_field(key) || is_measurement_field(key) {
                scan_json_value(a, ia, depth + 1)?;
                scan_json_value(b, ib, depth + 1)?;
            } else if is_id_field(key) && a.get(*ia) == Some(&b'"') && b.get(*ib) == Some(&b'"') {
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
            } else if key == "ember" && a.get(*ia) == Some(&b'{') && b.get(*ib) == Some(&b'{') {
                if !compare_json_objects_lockstep(a, ia, b, ib, true, false, depth + 1, valid_span)?
                {
                    return None;
                }
            } else if key == "engram_warm" && a.get(*ia) == Some(&b'{') && b.get(*ib) == Some(&b'{')
            {
                if !compare_json_objects_lockstep(a, ia, b, ib, false, true, depth + 1, valid_span)?
                {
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
                    valid_span,
                )? {
                    return None;
                }
            } else if a.get(*ia) == Some(&b'[') && b.get(*ib) == Some(&b'[') {
                if !compare_json_arrays_lockstep(a, ia, b, ib, depth + 1, valid_span)? {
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
    let a_utf8 = *cache
        .valid_utf8
        .get_or_insert_with(|| std::str::from_utf8(a).is_ok());
    if !a_utf8 {
        return None;
    }
    let ta = trim_ascii_ws(a);
    let tb = trim_ascii_ws(b);
    if ta.first() != Some(&b'{') || tb.first() != Some(&b'{') {
        return None;
    }
    if std::str::from_utf8(tb).is_err() {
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
        &mut cache.valid_span,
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
/// differing only in volatile/rank-local fields.
#[inline]
fn json_payload_pair_agrees(a: &[u8], b: &[u8]) -> bool {
    let ta = trim_ascii_ws(a);
    let tb = trim_ascii_ws(b);
    if ta.first() != Some(&b'{') || tb.first() != Some(&b'{') {
        return false;
    }
    let mut ia = 0usize;
    let mut ib = 0usize;
    let mut span = None;
    let Some(true) =
        compare_json_objects_lockstep(ta, &mut ia, tb, &mut ib, false, false, 0, &mut span)
    else {
        return false;
    };
    json_skip_ws(ta, &mut ia);
    json_skip_ws(tb, &mut ib);
    ia == ta.len() && ib == tb.len()
}

/// Fast zero-DOM proof that two multi-line NDJSON bodies (e.g. Ollama streams
/// whose terminal line carries rank-local durations) agree. Returns `Some(true)`
/// only on a complete RFC 8259 proof; any disagreement or non-object difference
/// falls back to `decode_body`.
fn ndjson_bodies_agree_fast_cached(a: &[u8], b: &[u8], cache: &mut FirstBodyCache) -> Option<bool> {
    let a_utf8 = *cache
        .valid_utf8
        .get_or_insert_with(|| std::str::from_utf8(a).is_ok());
    if !a_utf8 {
        return None;
    }
    let lines_a = cache
        .ndjson_lines
        .get_or_insert_with(|| {
            let text_a = std::str::from_utf8(a).ok()?;
            let base = text_a.as_ptr() as usize;
            let mut spans = Vec::new();
            for raw in text_a.lines() {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let first = *trimmed.as_bytes().first()?;
                if !matches!(
                    first,
                    b'{' | b'[' | b'"' | b't' | b'f' | b'n' | b'-' | b'0'..=b'9'
                ) {
                    return None;
                }
                let start = trimmed.as_ptr() as usize - base;
                spans.push((start, start + trimmed.len(), false));
            }
            (spans.len() >= 2).then_some(spans)
        })
        .as_mut()?;
    let text_b = std::str::from_utf8(b).ok()?;
    let mut iter_a = lines_a.iter_mut();
    for raw_b in text_b.lines() {
        let trimmed_b = raw_b.trim();
        if trimmed_b.is_empty() {
            continue;
        }
        let (sa, ea, validated_a) = iter_a.next()?;
        let slice_a = &a[*sa..*ea];
        let slice_b = trimmed_b.as_bytes();
        if slice_a == slice_b {
            if !*validated_a {
                if !validate_json_whole(slice_a) {
                    return None;
                }
                *validated_a = true;
            }
            continue;
        }
        if !json_payload_pair_agrees(slice_a, slice_b) {
            return None;
        }
        *validated_a = true;
    }
    iter_a.next().is_none().then_some(true)
}

/// Parse one `\n`-only SSE block (`decode_sse` semantics) into byte spans into
/// `text`. Returns `Ok(None)` for comment/blank-only keep-alive blocks,
/// `Ok(Some((event, data)))` where `data == None` means `[DONE]`, and `Err(())`
/// for any unsupported line or missing `data:` (triggering fallback).
#[inline]
fn parse_sse_block_spans(
    text: &str,
    raw: &str,
) -> std::result::Result<Option<(Option<(usize, usize)>, Option<(usize, usize)>)>, ()> {
    let raw = raw.trim_matches('\n');
    if raw.is_empty() {
        return Ok(None);
    }
    let base = text.as_ptr() as usize;
    let mut event: Option<(usize, usize)> = None;
    let mut data: Option<&str> = None;
    let mut carries_field = false;
    for line in raw.lines() {
        if line.starts_with(':') {
            continue;
        } else if let Some(value) = line.strip_prefix("event: ") {
            let s = value.as_ptr() as usize - base;
            event = Some((s, s + value.len()));
            carries_field = true;
        } else if let Some(value) = line.strip_prefix("data: ") {
            data = Some(value);
            carries_field = true;
        } else if line.trim().is_empty() {
            // A blank line inside a block is not a field.
        } else {
            return Err(());
        }
    }
    if !carries_field {
        return Ok(None);
    }
    let payload = data.ok_or(())?;
    if payload == "[DONE]" {
        Ok(Some((event, None)))
    } else {
        let s = payload.as_ptr() as usize - base;
        Ok(Some((event, Some((s, s + payload.len())))))
    }
}

/// Fast zero-DOM proof that two LF-delimited SSE bodies (such as OpenAI,
/// Responses, or Anthropic streams whose `: keep-alive` counts or terminal
/// rank-local timing fields differ across ranks) agree.
fn sse_bodies_agree_fast_cached(a: &[u8], b: &[u8], cache: &mut FirstBodyCache) -> Option<bool> {
    let a_utf8 = *cache
        .valid_utf8
        .get_or_insert_with(|| std::str::from_utf8(a).is_ok());
    if !a_utf8 {
        return None;
    }
    let frames_a = cache
        .sse_frames
        .get_or_insert_with(|| {
            if a.contains(&b'\r') {
                return None;
            }
            let text_a = std::str::from_utf8(a).ok()?;
            let mut frames = Vec::new();
            for raw in text_a.split("\n\n") {
                let parsed = parse_sse_block_spans(text_a, raw).ok()?;
                let Some((event, data)) = parsed else {
                    continue;
                };
                frames.push((event, data, data.is_none()));
            }
            Some(frames)
        })
        .as_mut()?;
    if b.contains(&b'\r') {
        return None;
    }
    let text_b = std::str::from_utf8(b).ok()?;
    let mut iter_a = frames_a.iter_mut();
    for raw_b in text_b.split("\n\n") {
        let parsed = parse_sse_block_spans(text_b, raw_b).ok()?;
        let Some((event_b, data_b)) = parsed else {
            continue;
        };
        let (event_a, data_a, validated_a) = iter_a.next()?;
        let events_match = match (*event_a, event_b) {
            (None, None) => true,
            (Some((sa, ea)), Some((sb, eb))) => a[sa..ea] == b[sb..eb],
            _ => false,
        };
        if !events_match {
            return None;
        }
        match (*data_a, data_b) {
            (None, None) => {}
            (Some((sa, ea)), Some((sb, eb))) => {
                let slice_a = &a[sa..ea];
                let slice_b = &b[sb..eb];
                if slice_a == slice_b {
                    if !*validated_a {
                        if !validate_json_whole(slice_a) {
                            return None;
                        }
                        *validated_a = true;
                    }
                    continue;
                }
                if !json_payload_pair_agrees(slice_a, slice_b) {
                    return None;
                }
                *validated_a = true;
            }
            _ => return None,
        }
    }
    iter_a.next().is_none().then_some(true)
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
    if a == b {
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
    if streaming && is_event_stream_response(first) && is_event_stream_response(other) {
        if response_status_line(&first.raw) != response_status_line(&other.raw)
            || response_content_type(&first.raw) != response_content_type(&other.raw)
        {
            return RankComparison::Differs;
        }
    } else if first.status != other.status {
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

#[cfg(test)]
mod fast_stream_verdict_tests {
    use super::*;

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
}
