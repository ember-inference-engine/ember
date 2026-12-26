//! DP-EP `/metrics`: merge the cached rank documents without entering dispatch.
//!
//! TP ranks observe the same requests, so their world front deliberately keeps
//! rank 0's document. DP-EP ranks own disjoint conversations instead. This
//! module fans the public scrape out to every rank front and folds only
//! rank-partitioned series. Process-global, leader-owned, already-folded and
//! last-sample series stay at rank 0's values. Unknown series fail closed so a
//! renderer addition cannot silently turn the public document back into a
//! partial fleet view.

use super::*;
use serde::de::{IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::Number;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt::{self, Write as _};
use std::hash::{BuildHasherDefault, Hasher};

/// Fast 64-bit word-at-a-time non-cryptographic hasher for short ASCII metric
/// keys and Prometheus family names (zero `unsafe`).
#[derive(Default)]
struct FastStrHasher(u64);

impl Hasher for FastStrHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut x = self.0;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h = self.0.wrapping_add(bytes.len() as u64);
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes(chunk.try_into().expect("8-byte chunk"));
            h = (h.rotate_left(5) ^ word).wrapping_mul(K);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            h = (h.rotate_left(5) ^ tail).wrapping_mul(K);
        }
        self.0 = h;
    }
}

type FastBuildHasher = BuildHasherDefault<FastStrHasher>;
type StrMap<'a, V> = HashMap<&'a str, V, FastBuildHasher>;
type StrSet<'a> = HashSet<&'a str, FastBuildHasher>;

#[derive(Clone, Copy, Debug)]
enum SampleValue {
    U64(u64),
    I64(i64),
    F64(f64),
}

impl SampleValue {
    #[inline]
    fn is_f64(self) -> bool {
        matches!(self, Self::F64(_))
    }

    #[inline]
    fn as_u64(self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(v),
            Self::I64(v) => u64::try_from(v).ok(),
            Self::F64(_) => None,
        }
    }

    #[inline]
    fn as_f64(self) -> Option<f64> {
        match self {
            Self::U64(v) => Some(v as f64),
            Self::I64(v) => Some(v as f64),
            Self::F64(v) => Some(v),
        }
    }

    #[inline]
    fn integer_value(self) -> Option<i128> {
        match self {
            Self::U64(v) => Some(i128::from(v)),
            Self::I64(v) => Some(i128::from(v)),
            Self::F64(_) => None,
        }
    }

    #[inline]
    fn from_integer(value: i128) -> Option<Self> {
        if value >= 0 {
            u64::try_from(value).ok().map(Self::U64)
        } else {
            i64::try_from(value).ok().map(Self::I64)
        }
    }

    #[inline]
    fn from_f64(value: f64) -> Option<Self> {
        value.is_finite().then_some(Self::F64(value))
    }

    #[inline]
    fn push_to_string(self, dst: &mut String) {
        match self {
            Self::U64(v) => crate::protocols::push_u64_str(dst, v),
            Self::I64(v) => {
                if v < 0 {
                    dst.push('-');
                    crate::protocols::push_u64_str(dst, v.unsigned_abs());
                } else {
                    crate::protocols::push_u64_str(dst, v as u64);
                }
            }
            Self::F64(v) => {
                if let Some(n) = Number::from_f64(v) {
                    let _ = write!(dst, "{n}");
                }
            }
        }
    }
}

impl fmt::Display for SampleValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::U64(v) => write!(f, "{v}"),
            Self::I64(v) => write!(f, "{v}"),
            Self::F64(v) => match Number::from_f64(v) {
                Some(n) => write!(f, "{n}"),
                None => write!(f, "{v}"),
            },
        }
    }
}

/// Insertion-ordered, zero-copy borrowed metric sample table.
///
/// Rank 0 (`lockstep_prefix == 0`) indexes all entries in `tail_index`.
/// Followers stay zero-HashMap while their leading `0..lockstep_prefix` entries
/// match `rank0.entries[0..lockstep_prefix]` element-by-element (reusing
/// `rank0`'s index for prefix queries and duplicate checks), and only index
/// divergent tail entries `lockstep_prefix..` in `tail_index`.
#[derive(Default)]
struct Samples<'a> {
    entries: Vec<(&'a str, SampleValue)>,
    /// O(1) lookup index covering `entries[lockstep_prefix..]` (all entries on
    /// rank 0; only divergent tail entries on followers; `None` on pure-lockstep
    /// followers).
    tail_index: Option<StrMap<'a, usize>>,
    /// Leading prefix `0..lockstep_prefix` proven equal element-by-element to
    /// rank 0's `entries[0..lockstep_prefix]`.
    lockstep_prefix: usize,
    /// Bitmask of `synthetic_zero_bit(name)` for labelled entries not already
    /// covered by `0..lockstep_prefix`.
    labelled_zero_mask: u8,
}

impl<'a> Samples<'a> {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            tail_index: Some(StrMap::with_capacity_and_hasher(
                capacity,
                FastBuildHasher::default(),
            )),
            lockstep_prefix: 0,
            labelled_zero_mask: 0,
        }
    }

    fn with_capacity_unindexed(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            tail_index: None,
            lockstep_prefix: 0,
            labelled_zero_mask: 0,
        }
    }

    #[inline]
    fn fold_labelled_zero(&mut self, key: &str) {
        let (name, is_labelled) = split_metric_name(key);
        if is_labelled {
            self.labelled_zero_mask |= synthetic_zero_bit(name);
        }
    }

    #[inline]
    fn insert(&mut self, key: &'a str, value: SampleValue) -> Option<SampleValue> {
        use std::collections::hash_map::Entry;
        let map = self.tail_index.get_or_insert_with(|| {
            StrMap::with_capacity_and_hasher(64, FastBuildHasher::default())
        });
        match map.entry(key) {
            Entry::Vacant(entry) => {
                let idx = self.entries.len();
                self.entries.push((key, value));
                entry.insert(idx);
                self.fold_labelled_zero(key);
                None
            }
            Entry::Occupied(entry) => {
                let idx = *entry.get();
                Some(std::mem::replace(&mut self.entries[idx].1, value))
            }
        }
    }

    /// Push `(key, value)` for a follower rank, staying zero-HashMap while
    /// `in_lockstep` matches `rank0.entries[idx].0`. Once diverged, checks
    /// `0..lockstep_prefix` via `rank0`'s existing index and indexes only the
    /// divergent tail `lockstep_prefix..` in `tail_index` (zero rehashing of
    /// the shared stock-metric prefix).
    #[inline]
    fn push_follower_checked(
        &mut self,
        key: &'a str,
        value: SampleValue,
        rank0: &Samples<'_>,
        in_lockstep: &mut bool,
    ) -> Option<SampleValue> {
        if *in_lockstep {
            let idx = self.entries.len();
            if rank0.entries.get(idx).is_some_and(|&(rk, _)| rk == key) {
                self.entries.push((key, value));
                self.lockstep_prefix = idx + 1;
                return None;
            }
            *in_lockstep = false;
        }
        if self.lockstep_prefix > 0 {
            if let Some(prev_idx) = rank0.index_of(key) {
                if prev_idx < self.lockstep_prefix {
                    return Some(std::mem::replace(&mut self.entries[prev_idx].1, value));
                }
            }
        }
        self.insert(key, value)
    }

    #[inline]
    fn index_of(&self, key: &str) -> Option<usize> {
        debug_assert_eq!(self.lockstep_prefix, 0);
        if let Some(ref map) = self.tail_index {
            map.get(key).copied()
        } else {
            self.entries.iter().position(|&(k, _)| k == key)
        }
    }

    #[inline]
    fn get_with_rank0(
        &self,
        key: &str,
        rank0: &Samples<'_>,
        known_absent_in_rank0: bool,
    ) -> Option<SampleValue> {
        if !known_absent_in_rank0 && self.lockstep_prefix > 0 {
            if let Some(idx) = rank0.index_of(key) {
                if idx < self.lockstep_prefix {
                    return Some(self.entries[idx].1);
                }
            }
        }
        self.tail_index
            .as_ref()?
            .get(key)
            .map(|&idx| self.entries[idx].1)
    }

    /// Cursor-accelerated lookup exploiting identical stock-metric ordering
    /// across DP-EP ranks, using O(1) direct indexing inside `lockstep_prefix`
    /// and probing only the compact divergent `tail_index` on drift.
    #[inline]
    fn get_with_cursor(
        &self,
        key: &str,
        rank0_idx: Option<usize>,
        rank0: &Samples<'_>,
        cursor: &mut usize,
    ) -> Option<SampleValue> {
        if let Some(r0_idx) = rank0_idx {
            if r0_idx < self.lockstep_prefix {
                *cursor = r0_idx + 1;
                return Some(self.entries[r0_idx].1);
            }
            // Keys at `r0_idx >= lockstep_prefix` cannot reside in
            // `0..lockstep_prefix` (because `rank0`'s keys are unique); if this
            // follower has no divergent tail, `key` is absent.
            let tail = self.tail_index.as_ref()?;
            if *cursor >= self.lockstep_prefix {
                if let Some(&(k, v)) = self.entries.get(*cursor) {
                    if k == key {
                        *cursor += 1;
                        return Some(v);
                    }
                }
            }
            let &idx = tail.get(key)?;
            *cursor = idx + 1;
            return Some(self.entries[idx].1);
        }
        if let Some(&(k, v)) = self.entries.get(*cursor) {
            if k == key {
                *cursor += 1;
                return Some(v);
            }
        }
        self.get_with_rank0(key, rank0, false)
    }

    #[inline]
    fn contains_key(&self, key: &str) -> bool {
        debug_assert_eq!(self.lockstep_prefix, 0);
        if let Some(ref map) = self.tail_index {
            map.contains_key(key)
        } else {
            self.entries.iter().any(|&(k, _)| k == key)
        }
    }

    #[inline]
    fn iter(&self) -> std::iter::Copied<std::slice::Iter<'_, (&'a str, SampleValue)>> {
        self.entries.iter().copied()
    }
}

/// Output of [`merge_samples`]: rank-0 entries stay index-addressed (avoiding
/// hash insertions and lookups when rendering rank 0's Prometheus template),
/// while follower-only labelled series keep insertion order in `follower_only`.
struct MergedSamples<'a> {
    rank0_values: Vec<Option<SampleValue>>,
    follower_only: Samples<'a>,
}

#[derive(Clone, Copy)]
enum Scope {
    /// Rank 0 is the sole owner, the value is process-global/already folded,
    /// or the series is a last-sample/derived value that cannot be summed.
    Rank0,
    Sum,
    Max,
    SessionTrueHits,
    /// Sum each rank's in-lane prefill count (`ember_queued_prefill_lanes -
    /// ember_admission_queue_depth`) and add the process-global admission
    /// queue depth (`rank0.ember_admission_queue_depth`) once so `PENDING_JOBS`
    /// is never multiplied by `W`.
    QueuedPrefillLanes,
}

/// An unsupported explicit format is a rank-local request error, not a fleet
/// observation. The world front sends it only to rank 0 so `ember_errors_total`
/// increases once rather than once per rank.
pub(super) fn has_unsupported_explicit_format(request: &Request) -> bool {
    request
        .path
        .split_once('?')
        .is_some_and(|(_, query)| crate::serve::metrics_wants_json(query, "").is_err())
}

/// Fetch every rank's cached document and return one public HTTP response.
pub(super) fn forward(
    request: &Request,
    ports: &[u16],
    timeout: Duration,
    client_watch: Option<&TcpStream>,
) -> Result<Vec<u8>, ControlForwardError> {
    let head_only = request.method == "HEAD";
    let get_request;
    let rank_request = if head_only {
        // A HEAD response has no samples to merge. Scrape the same cached GET
        // documents, then publish only the resulting head and content length.
        get_request = Request {
            method: "GET".into(),
            path: request.path.clone(),
            headers: request.headers.clone(),
            body: Vec::new(),
            stream: false,
            body_affinity_hash: None,
            body_content_prefixes: None,
        };
        &get_request
    } else {
        request
    };
    let responses =
        forward_all_control(ports, rank_request, timeout, client_watch).map_err(|e| match e {
            ControlForwardError::ClientDisconnected => ControlForwardError::ClientDisconnected,
            ControlForwardError::Timeout { rank, detail } => ControlForwardError::Timeout {
                rank,
                detail: format!("rank {rank} metrics scrape failed: {detail}"),
            },
            ControlForwardError::Failed { rank, detail } => ControlForwardError::Failed {
                rank,
                detail: format!("rank {rank} metrics scrape failed: {detail}"),
            },
        })?;
    let fail = |detail: String| ControlForwardError::Failed { rank: 0, detail };
    for (rank, response) in responses.iter().enumerate() {
        validate_response_framing(rank, response).map_err(fail)?;
    }
    let first = responses
        .first()
        .ok_or_else(|| fail("a DP-EP metrics scrape needs at least one rank".to_string()))?;

    if responses.iter().any(|response| response.status != 200) {
        // In particular, preserve the rank route's typed unknown-format 400
        // when every rank returned exactly that response. A disagreement or a
        // follower failure is not license to publish rank 0's partial scrape.
        if responses.iter().all(|response| response.raw == first.raw) {
            return Ok(if head_only {
                first.raw[..first.head().len()].to_vec()
            } else {
                first.raw.clone()
            });
        }
        let (rank, response) = responses
            .iter()
            .enumerate()
            .find(|(_, response)| response.status != 200)
            .expect("a non-200 response was found above");
        return Err(fail(format!(
            "rank {rank} metrics scrape returned HTTP {}",
            response.status
        )));
    }

    let json = content_type(first)
        .map(|value| value.starts_with("application/json"))
        .ok_or_else(|| fail("rank 0 metrics response has no Content-Type".to_string()))?;
    for (rank, response) in responses.iter().enumerate().skip(1) {
        if content_type(response) != content_type(first) {
            return Err(fail(format!(
                "rank {rank} metrics Content-Type differs from rank 0"
            )));
        }
    }

    let body = if json {
        merge_json(&responses).map_err(fail)?
    } else {
        merge_prometheus(&responses).map_err(fail)?
    };
    response_with_body(first, &body, head_only).map_err(fail)
}

/// `parse_response` deliberately tolerates early EOF and clips bytes beyond
/// the declared length for ordinary lane handling. A fleet total has a stronger
/// contract: every rank's declared body must be present in full, with no
/// unexamined bytes beyond it. Otherwise a truncated or clipped follower could
/// turn a syntactically valid prefix into a plausible partial aggregate.
fn validate_response_framing(rank: usize, response: &Response) -> Result<(), String> {
    let head = std::str::from_utf8(response.head())
        .map_err(|_| format!("rank {rank} metrics response head is not UTF-8"))?;
    let mut lengths = head.split("\r\n").filter_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.trim()
            .eq_ignore_ascii_case("content-length")
            .then(|| value.trim())
    });
    let declared = lengths
        .next()
        .ok_or_else(|| format!("rank {rank} metrics response has no Content-Length"))?
        .parse::<usize>()
        .map_err(|_| format!("rank {rank} metrics response has an invalid Content-Length"))?;
    if lengths.next().is_some() {
        return Err(format!(
            "rank {rank} metrics response has multiple Content-Length fields"
        ));
    }
    let actual = response.raw.len() - response.head().len();
    if actual != declared || response.body().len() != declared {
        return Err(format!(
            "rank {rank} metrics body framing mismatch: declared {declared} bytes, received {actual}"
        ));
    }
    Ok(())
}

fn content_type(response: &Response) -> Option<&str> {
    let head = std::str::from_utf8(response.head()).ok()?;
    head.split("\r\n").find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.trim()
            .eq_ignore_ascii_case("content-type")
            .then(|| value.trim())
    })
}

fn response_with_body(first: &Response, body: &str, head_only: bool) -> Result<Vec<u8>, String> {
    let head = std::str::from_utf8(first.head())
        .map_err(|_| "rank 0 metrics response head is not UTF-8".to_string())?;
    let head = head
        .strip_suffix("\r\n\r\n")
        .ok_or_else(|| "rank 0 metrics response has no header terminator".to_string())?;
    let mut raw = String::with_capacity(head.len() + body.len() + 32);
    let mut saw_length = false;
    for line in head.split("\r\n") {
        if line
            .split_once(':')
            .is_some_and(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
        {
            raw.push_str("Content-Length: ");
            crate::protocols::push_u64_str(&mut raw, body.len() as u64);
            raw.push_str("\r\n");
            saw_length = true;
        } else {
            raw.push_str(line);
            raw.push_str("\r\n");
        }
    }
    if !saw_length {
        raw.push_str("Content-Length: ");
        crate::protocols::push_u64_str(&mut raw, body.len() as u64);
        raw.push_str("\r\n");
    }
    raw.push_str("\r\n");
    if !head_only {
        raw.push_str(body);
    }
    Ok(raw.into_bytes())
}

struct BorrowedKey<'de>(Cow<'de, str>);

impl<'de> serde::Deserialize<'de> for BorrowedKey<'de> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KeyVisitor;
        impl<'de> Visitor<'de> for KeyVisitor {
            type Value = BorrowedKey<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object key string")
            }
            #[inline]
            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                v: &'de str,
            ) -> Result<Self::Value, E> {
                Ok(BorrowedKey(Cow::Borrowed(v)))
            }
            #[inline]
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(BorrowedKey(Cow::Owned(v.to_owned())))
            }
            #[inline]
            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(BorrowedKey(Cow::Owned(v)))
            }
        }
        deserializer.deserialize_str(KeyVisitor)
    }
}

struct ParsedFieldValue(Option<SampleValue>);

impl<'de> serde::Deserialize<'de> for ParsedFieldValue {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ValueVisitor;
        impl<'de> Visitor<'de> for ValueVisitor {
            type Value = ParsedFieldValue;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON metric value")
            }
            #[inline]
            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                Ok(ParsedFieldValue(Some(SampleValue::U64(v))))
            }
            #[inline]
            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(ParsedFieldValue(Some(SampleValue::I64(v))))
            }
            #[inline]
            fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E> {
                Ok(ParsedFieldValue(SampleValue::from_f64(v)))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(ParsedFieldValue(None))
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(ParsedFieldValue(None))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(ParsedFieldValue(None))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(ParsedFieldValue(None))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(ParsedFieldValue(None))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(ParsedFieldValue(None))
            }
        }
        deserializer.deserialize_any(ValueVisitor)
    }
}

enum ParsedJsonDoc<'de> {
    Object {
        entries: Vec<(Cow<'de, str>, SampleValue)>,
        bad_key: Option<String>,
    },
    NotObject,
}

impl<'de> serde::Deserialize<'de> for ParsedJsonDoc<'de> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct DocVisitor;
        impl<'de> Visitor<'de> for DocVisitor {
            type Value = ParsedJsonDoc<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON metrics object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut entries = Vec::with_capacity(map.size_hint().unwrap_or(256));
                // Track keys whose most recent value was non-numeric so duplicate
                // keys keep exact last-key-wins semantics (`{"k":"x","k":1}`
                // succeeds; `{"k":1,"k":"x"}` fails with `"k"`), with zero
                // overhead on the common all-numeric fast path.
                let mut bad_keys: Vec<Cow<'de, str>> = Vec::new();
                while let Some((BorrowedKey(key), ParsedFieldValue(val))) = map.next_entry()? {
                    match val {
                        Some(v) => {
                            if !bad_keys.is_empty() {
                                bad_keys.retain(|bk| bk.as_ref() != key.as_ref());
                            }
                            entries.push((key, v));
                        }
                        None => {
                            if !bad_keys.iter().any(|bk| bk.as_ref() == key.as_ref()) {
                                bad_keys.push(key.clone());
                            }
                            // Preserve first-seen slot order if a later duplicate
                            // key supplies a numeric value.
                            entries.push((key, SampleValue::U64(0)));
                        }
                    }
                }
                let bad_key = bad_keys.into_iter().next().map(Cow::into_owned);
                Ok(ParsedJsonDoc::Object { entries, bad_key })
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(ParsedJsonDoc::NotObject)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(ParsedJsonDoc::NotObject)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(ParsedJsonDoc::NotObject)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(ParsedJsonDoc::NotObject)
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(ParsedJsonDoc::NotObject)
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(ParsedJsonDoc::NotObject)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(ParsedJsonDoc::NotObject)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(ParsedJsonDoc::NotObject)
            }
        }
        deserializer.deserialize_any(DocVisitor)
    }
}

#[inline]
fn push_json_escaped_key(dst: &mut String, key: &str) {
    dst.push('"');
    let bytes = key.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc = match b {
            b'"' => "\\\"",
            b'\\' => "\\\\",
            0x08 => "\\b",
            0x0c => "\\f",
            b'\n' => "\\n",
            b'\r' => "\\r",
            b'\t' => "\\t",
            0x00..=0x1f => {
                dst.push_str(&key[start..i]);
                let _ = write!(dst, "\\u{b:04x}");
                start = i + 1;
                continue;
            }
            _ => continue,
        };
        dst.push_str(&key[start..i]);
        dst.push_str(esc);
        start = i + 1;
    }
    dst.push_str(&key[start..]);
    dst.push('"');
}

fn merge_json(responses: &[Response]) -> Result<String, String> {
    if let Some(merged) = try_merge_json_flat_fast(responses)? {
        return Ok(merged);
    }
    let mut parsed_docs = Vec::with_capacity(responses.len());
    for (rank, response) in responses.iter().enumerate() {
        let text = std::str::from_utf8(response.body())
            .map_err(|error| format!("rank {rank} metrics JSON does not parse: {error}"))?;
        let parsed: ParsedJsonDoc<'_> = serde_json::from_str(text)
            .map_err(|error| format!("rank {rank} metrics JSON does not parse: {error}"))?;
        match parsed {
            ParsedJsonDoc::NotObject => {
                return Err(format!("rank {rank} metrics JSON is not an object"));
            }
            ParsedJsonDoc::Object {
                bad_key: Some(key), ..
            } => {
                return Err(format!("rank {rank} metric {key:?} is not a number"));
            }
            ParsedJsonDoc::Object { entries, .. } => {
                parsed_docs.push(entries);
            }
        }
    }
    let mut documents: Vec<Samples<'_>> = Vec::with_capacity(parsed_docs.len());
    for (rank, entries) in parsed_docs.iter().enumerate() {
        if rank == 0 {
            let mut samples = Samples::with_capacity(entries.len());
            for (key, value) in entries {
                samples.insert(key.as_ref(), *value);
            }
            documents.push(samples);
        } else {
            let rank0 = &documents[0];
            let mut samples = Samples::with_capacity_unindexed(entries.len());
            let mut in_lockstep = true;
            for (key, value) in entries {
                samples.push_follower_checked(key.as_ref(), *value, rank0, &mut in_lockstep);
            }
            documents.push(samples);
        }
    }
    let merged = merge_samples(&documents)?;
    let mut out = String::with_capacity(
        responses
            .first()
            .map_or(0, |response| response.body().len())
            + 2048,
    );
    out.push('{');
    let mut first_entry = true;
    for (&(key, _), merged_val) in documents[0].entries.iter().zip(merged.rank0_values.iter()) {
        let Some(value) = *merged_val else {
            continue;
        };
        if !first_entry {
            out.push(',');
        }
        first_entry = false;
        push_json_escaped_key(&mut out, key);
        out.push(':');
        value.push_to_string(&mut out);
    }
    for (key, value) in merged.follower_only.iter() {
        if !first_entry {
            out.push(',');
        }
        first_entry = false;
        push_json_escaped_key(&mut out, key);
        out.push(':');
        value.push_to_string(&mut out);
    }
    out.push('}');
    Ok(out)
}

#[derive(Clone, Copy)]
enum FlatKey<'a> {
    Borrowed(&'a str),
    Arena(usize, usize),
    Rank0(usize),
}

struct FlatJsonDoc<'a> {
    arena: String,
    entries: Vec<(FlatKey<'a>, &'a str, SampleValue)>,
}

#[inline]
fn skip_json_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && matches!(bytes[*pos], b' ' | b'\t' | b'\r' | b'\n') {
        *pos += 1;
    }
}

/// Scan a JSON string literal starting at `bytes[*pos] == b'"'` restricting
/// escapes strictly to `\"` and `\\` (bijective with unescaped content).
/// Returns `(raw_inner, had_escape)` or `None` to defer to `serde_json`.
#[inline]
fn scan_flat_json_key<'a>(text: &'a str, pos: &mut usize) -> Option<(&'a str, bool)> {
    let bytes = text.as_bytes();
    if bytes.get(*pos) != Some(&b'"') {
        return None;
    }
    *pos += 1;
    let start = *pos;
    let mut had_escape = false;
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'"' {
            let raw = &text[start..*pos];
            *pos += 1;
            return Some((raw, had_escape));
        }
        if b == b'\\' {
            had_escape = true;
            *pos += 1;
            let esc = *bytes.get(*pos)?;
            if esc != b'"' && esc != b'\\' {
                return None;
            }
            *pos += 1;
            continue;
        }
        if b < 0x20 {
            return None;
        }
        *pos += 1;
    }
    None
}

/// Parse a non-negative plain JSON integer or decimal number (`0 | [1-9][0-9]*`
/// with optional `.[0-9]+`). Any negative number, exponent, non-number, or
/// overflow returns `None` so the caller defers to `serde_json`.
#[inline]
fn scan_flat_json_number(text: &str, pos: &mut usize) -> Option<SampleValue> {
    let bytes = text.as_bytes();
    let start = *pos;
    let first = *bytes.get(start)?;
    if !first.is_ascii_digit() {
        return None;
    }
    let mut i = start;
    let mut acc = 0u64;
    let mut u64_ok = true;
    if first == b'0' {
        i += 1;
        if bytes.get(i).is_some_and(u8::is_ascii_digit) {
            return None;
        }
    } else {
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            let d = u64::from(bytes[i] - b'0');
            if let Some(next) = acc.checked_mul(10).and_then(|v| v.checked_add(d)) {
                acc = next;
            } else {
                u64_ok = false;
            }
            i += 1;
        }
    }
    if bytes.get(i) == Some(&b'.') {
        i += 1;
        let frac_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == frac_start {
            return None;
        }
        if matches!(bytes.get(i), Some(b'e' | b'E')) {
            return None;
        }
        let val = text[start..i].parse::<f64>().ok()?;
        let sv = SampleValue::from_f64(val)?;
        *pos = i;
        return Some(sv);
    }
    if matches!(bytes.get(i), Some(b'e' | b'E')) || !u64_ok {
        return None;
    }
    *pos = i;
    Some(SampleValue::U64(acc))
}

#[inline]
fn unescape_flat_key(raw: &str, arena: &mut String) -> (usize, usize) {
    let start = arena.len();
    let bytes = raw.as_bytes();
    let mut seg = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            arena.push_str(&raw[seg..i]);
            i += 1;
            seg = i;
        }
        i += 1;
    }
    arena.push_str(&raw[seg..]);
    (start, arena.len())
}

/// Fast zero-DOM parser for flat numeric JSON metrics objects emitted by Ember
/// rank fronts (`{"k":123,"m{a=\"b\"}":0.5}`). On any non-standard JSON
/// feature (non-numeric value, `\uXXXX` escapes, negative/exponent numbers, or
/// syntax error), returns `None` so `merge_json` falls back transparently to
/// `serde_json::from_str::<ParsedJsonDoc>` with 100% identical diagnostics.
fn parse_flat_json_object<'a>(
    text: &'a str,
    rank0_raw_keys: Option<&[&str]>,
) -> Option<FlatJsonDoc<'a>> {
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    skip_json_ws(bytes, &mut pos);
    if bytes.get(pos) != Some(&b'{') {
        return None;
    }
    pos += 1;
    skip_json_ws(bytes, &mut pos);

    let est_entries = rank0_raw_keys.map_or((bytes.len() / 48).max(16), <[&str]>::len);
    let mut entries = Vec::with_capacity(est_entries);
    let mut arena = String::new();
    let mut in_lockstep = rank0_raw_keys.is_some();

    if bytes.get(pos) == Some(&b'}') {
        pos += 1;
        skip_json_ws(bytes, &mut pos);
        if pos != bytes.len() {
            return None;
        }
        return Some(FlatJsonDoc { arena, entries });
    }

    loop {
        let (raw_key, had_escape) = scan_flat_json_key(text, &mut pos)?;
        skip_json_ws(bytes, &mut pos);
        if bytes.get(pos) != Some(&b':') {
            return None;
        }
        pos += 1;
        skip_json_ws(bytes, &mut pos);
        let value = scan_flat_json_number(text, &mut pos)?;

        let key = if in_lockstep {
            let idx = entries.len();
            if rank0_raw_keys
                .and_then(|rk| rk.get(idx))
                .is_some_and(|&expected| expected == raw_key)
            {
                FlatKey::Rank0(idx)
            } else {
                in_lockstep = false;
                if had_escape {
                    let (s, e) = unescape_flat_key(raw_key, &mut arena);
                    FlatKey::Arena(s, e)
                } else {
                    FlatKey::Borrowed(raw_key)
                }
            }
        } else if had_escape {
            let (s, e) = unescape_flat_key(raw_key, &mut arena);
            FlatKey::Arena(s, e)
        } else {
            FlatKey::Borrowed(raw_key)
        };
        entries.push((key, raw_key, value));

        skip_json_ws(bytes, &mut pos);
        match bytes.get(pos) {
            Some(&b',') => {
                pos += 1;
                skip_json_ws(bytes, &mut pos);
            }
            Some(&b'}') => {
                pos += 1;
                skip_json_ws(bytes, &mut pos);
                if pos != bytes.len() {
                    return None;
                }
                return Some(FlatJsonDoc { arena, entries });
            }
            _ => return None,
        }
    }
}

fn try_merge_json_flat_fast(responses: &[Response]) -> Result<Option<String>, String> {
    let Some(first_resp) = responses.first() else {
        return Ok(None);
    };
    let Ok(first_text) = std::str::from_utf8(first_resp.body()) else {
        return Ok(None);
    };
    let Some(doc0) = parse_flat_json_object(first_text, None) else {
        return Ok(None);
    };

    let mut rank0_samples = Samples::with_capacity(doc0.entries.len());
    let mut rank0_raw_keys: Vec<&str> = Vec::with_capacity(doc0.entries.len());
    for &(key_span, raw_key, value) in &doc0.entries {
        let key: &str = match key_span {
            FlatKey::Borrowed(s) => s,
            FlatKey::Arena(s, e) => &doc0.arena[s..e],
            FlatKey::Rank0(_) => unreachable!("rank 0 never emits Rank0 key refs"),
        };
        if rank0_samples.insert(key, value).is_none() {
            rank0_raw_keys.push(raw_key);
        }
    }

    let mut follower_docs: Vec<FlatJsonDoc<'_>> =
        Vec::with_capacity(responses.len().saturating_sub(1));
    for response in responses.iter().skip(1) {
        let Ok(text) = std::str::from_utf8(response.body()) else {
            return Ok(None);
        };
        let Some(doc) = parse_flat_json_object(text, Some(&rank0_raw_keys)) else {
            return Ok(None);
        };
        follower_docs.push(doc);
    }

    let mut follower_samples: Vec<Samples<'_>> = Vec::with_capacity(follower_docs.len());
    for fdoc in &follower_docs {
        let mut samples = Samples::with_capacity_unindexed(fdoc.entries.len());
        let mut in_lockstep = true;
        for &(key_span, _, value) in &fdoc.entries {
            match key_span {
                FlatKey::Rank0(idx) if in_lockstep => {
                    let key = rank0_samples.entries[idx].0;
                    samples.entries.push((key, value));
                    samples.lockstep_prefix = idx + 1;
                }
                FlatKey::Rank0(idx) => {
                    let key = rank0_samples.entries[idx].0;
                    samples.insert(key, value);
                }
                FlatKey::Borrowed(s) => {
                    samples.push_follower_checked(s, value, &rank0_samples, &mut in_lockstep);
                }
                FlatKey::Arena(s, e) => {
                    let key = &fdoc.arena[s..e];
                    samples.push_follower_checked(key, value, &rank0_samples, &mut in_lockstep);
                }
            }
        }
        follower_samples.push(samples);
    }

    let mut refs: Vec<&Samples<'_>> = Vec::with_capacity(responses.len());
    refs.push(&rank0_samples);
    for fs in &follower_samples {
        refs.push(fs);
    }
    let merged = merge_samples_refs(&refs)?;

    let mut out = String::with_capacity(first_resp.body().len() + 2048);
    out.push('{');
    let mut first_entry = true;
    for (&raw_key, merged_val) in rank0_raw_keys.iter().zip(merged.rank0_values.iter()) {
        let Some(value) = *merged_val else {
            continue;
        };
        if !first_entry {
            out.push(',');
        }
        first_entry = false;
        out.push('"');
        out.push_str(raw_key);
        out.push_str("\":");
        value.push_to_string(&mut out);
    }
    for (key, value) in merged.follower_only.iter() {
        if !first_entry {
            out.push(',');
        }
        first_entry = false;
        push_json_escaped_key(&mut out, key);
        out.push(':');
        value.push_to_string(&mut out);
    }
    out.push('}');
    Ok(Some(out))
}

struct PrometheusDocument<'a> {
    text: &'a str,
    lines: Vec<PrometheusLine<'a>>,
    samples: Samples<'a>,
}

enum PrometheusLine<'a> {
    Text(&'a str),
    Sample(usize),
}

fn parse_prometheus<'a>(
    rank: usize,
    body: &'a [u8],
    rank0: Option<&Samples<'_>>,
) -> Result<PrometheusDocument<'a>, String> {
    let text = std::str::from_utf8(body)
        .map_err(|_| format!("rank {rank} Prometheus metrics are not UTF-8"))?;
    let keep_lines = rank0.is_none();
    let est_lines = (body.len() / 48).max(16);
    let mut lines = if keep_lines {
        Vec::with_capacity(est_lines)
    } else {
        Vec::new()
    };
    let mut samples = match rank0 {
        None => Samples::with_capacity((est_lines / 2).max(16)),
        Some(r0) => Samples::with_capacity_unindexed(r0.entries.len().max(16)),
    };
    let mut in_lockstep = rank0.is_some();
    for line in text.lines() {
        let bytes = line.as_bytes();
        if bytes.is_empty() || bytes[0] == b'#' {
            if keep_lines {
                lines.push(PrometheusLine::Text(line));
            }
            continue;
        }
        let (key, raw_value) = line
            .rsplit_once(' ')
            .ok_or_else(|| format!("rank {rank} malformed Prometheus sample {line:?}"))?;
        let value = parse_number(raw_value)
            .ok_or_else(|| format!("rank {rank} metric {key:?} has invalid value {raw_value:?}"))?;
        let sample_idx = samples.entries.len();
        let duplicate = match rank0 {
            None => samples.insert(key, value).is_some(),
            Some(r0) => samples
                .push_follower_checked(key, value, r0, &mut in_lockstep)
                .is_some(),
        };
        if duplicate {
            return Err(format!("rank {rank} repeated Prometheus series {key:?}"));
        }
        if keep_lines {
            lines.push(PrometheusLine::Sample(sample_idx));
        }
    }
    Ok(PrometheusDocument {
        text,
        lines,
        samples,
    })
}

/// Find the last `# HELP <family>...` or `# TYPE <family>...` line in `text`
/// matching `str::lines()` + `rest.split(' ').next() == Some(family)` without
/// allocating a per-rank metadata `HashMap`.
fn rfind_prometheus_meta_line<'a>(text: &'a str, prefix: &str, family: &str) -> Option<&'a str> {
    let mut stack_buf = [0u8; 256];
    let heap_buf;
    let needle_len = prefix.len() + family.len();
    let needle: &str = if needle_len <= stack_buf.len() {
        stack_buf[..prefix.len()].copy_from_slice(prefix.as_bytes());
        stack_buf[prefix.len()..needle_len].copy_from_slice(family.as_bytes());
        std::str::from_utf8(&stack_buf[..needle_len]).ok()?
    } else {
        heap_buf = format!("{prefix}{family}");
        heap_buf.as_str()
    };

    let bytes = text.as_bytes();
    let mut hay = text;
    while let Some(pos) = hay.rfind(needle) {
        let at_line_start = pos == 0 || bytes[pos - 1] == b'\n';
        let after = pos + needle.len();
        let exact_family = match bytes.get(after) {
            None | Some(b' ' | b'\n') => true,
            Some(b'\r') => bytes.get(after + 1) == Some(&b'\n'),
            _ => false,
        };
        if at_line_start && exact_family {
            let line_end = text[pos..].find('\n').map_or(text.len(), |rel| pos + rel);
            let raw = &text[pos..line_end];
            return Some(raw.strip_suffix('\r').unwrap_or(raw));
        }
        hay = &hay[..pos];
    }
    None
}

fn merge_prometheus(responses: &[Response]) -> Result<String, String> {
    let mut documents: Vec<PrometheusDocument<'_>> = Vec::with_capacity(responses.len());
    for (rank, response) in responses.iter().enumerate() {
        let rank0 = documents.first().map(|doc| &doc.samples);
        documents.push(parse_prometheus(rank, response.body(), rank0)?);
    }
    let sample_documents: Vec<&Samples<'_>> =
        documents.iter().map(|document| &document.samples).collect();
    let merged = merge_samples_refs(&sample_documents)?;
    let first = &documents[0];
    let mut body = String::with_capacity(
        responses
            .first()
            .map_or(0, |response| response.body().len())
            + 4096,
    );
    for line in &first.lines {
        match *line {
            PrometheusLine::Text(line) => {
                body.push_str(line);
                body.push('\n');
            }
            PrometheusLine::Sample(idx) => {
                if let Some(value) = merged.rank0_values[idx] {
                    body.push_str(first.samples.entries[idx].0);
                    body.push(' ');
                    value.push_to_string(&mut body);
                    body.push('\n');
                }
            }
        }
    }
    // Labelled series first observed on a follower (token names, session
    // slots, refusal reasons) join the union after rank 0's document. A family
    // with no rank-0 sample may have metadata only on a follower; publish each
    // missing HELP/TYPE line lazily before that family's first appended sample.
    if !merged.follower_only.entries.is_empty() {
        let mut metadata_appended: StrSet<'_> = StrSet::default();
        for (key, value) in merged.follower_only.iter() {
            let (family, _) = split_metric_name(key);
            if metadata_appended.insert(family) {
                append_follower_metadata(&mut body, &documents, family);
            }
            body.push_str(key);
            body.push(' ');
            value.push_to_string(&mut body);
            body.push('\n');
        }
    }
    Ok(body)
}

fn append_follower_metadata(body: &mut String, documents: &[PrometheusDocument<'_>], family: &str) {
    let mut has_help = rfind_prometheus_meta_line(documents[0].text, "# HELP ", family).is_some();
    let mut has_type = rfind_prometheus_meta_line(documents[0].text, "# TYPE ", family).is_some();
    if has_help && has_type {
        return;
    }
    for document in documents.iter().skip(1) {
        if !has_help {
            if let Some(help) = rfind_prometheus_meta_line(document.text, "# HELP ", family) {
                body.push_str(help);
                body.push('\n');
                has_help = true;
            }
        }
        if !has_type {
            if let Some(kind) = rfind_prometheus_meta_line(document.text, "# TYPE ", family) {
                body.push_str(kind);
                body.push('\n');
                has_type = true;
            }
        }
        if has_help && has_type {
            break;
        }
    }
}

#[inline]
fn parse_number(raw: &str) -> Option<SampleValue> {
    let bytes = raw.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    // Fast path for non-negative decimal integers (most counters/gauges/buckets).
    if bytes[0].is_ascii_digit() {
        let mut acc = 0u64;
        let mut pure_digits = true;
        for &b in bytes {
            if !b.is_ascii_digit() {
                pure_digits = false;
                break;
            }
            let Some(next) = acc
                .checked_mul(10)
                .and_then(|v| v.checked_add(u64::from(b - b'0')))
            else {
                pure_digits = false;
                break;
            };
            acc = next;
        }
        if pure_digits {
            return Some(SampleValue::U64(acc));
        }
    }
    if !raw.contains(['.', 'e', 'E']) {
        if let Ok(value) = raw.parse::<u64>() {
            return Some(SampleValue::U64(value));
        }
        if let Ok(value) = raw.parse::<i64>() {
            return Some(SampleValue::I64(value));
        }
    }
    SampleValue::from_f64(raw.parse::<f64>().ok()?)
}

#[inline]
fn split_metric_name(key: &str) -> (&str, bool) {
    match key.find('{') {
        Some(pos) => (&key[..pos], true),
        None => (key, false),
    }
}

fn scope(name: &str) -> Option<Scope> {
    use Scope::{Max, QueuedPrefillLanes, Rank0, SessionTrueHits, Sum};

    // Every stock family is named explicitly. A new series must receive a
    // reviewed scope rule; sharing a prefix with an existing family is not
    // evidence that summing (or retaining rank 0) is correct.
    let scope = match name {
        // Area-02 telemetry: process-global keep-alive counters, shared host-cache
        // byte gauges (`rank_group::installed()`), and the shared boot catalogue
        // quarantine count are identical on every rank document (Max avoids
        // multiplying them). Replicated `ContinuationStore` gauges and CRUD
        // counters (`ember_anchors_active`, `ember_continuations_stored_*`,
        // `ember_continuations_evictions_total`,
        // `ember_continuations_budget_rejects_total`) are identical across all
        // ranks via `wire.rs::forward_all` (NOT rank-partitioned KV rows), so
        // authority Rank0 matches `GET /v1/continuations` instead of
        // multiplying by world size.
        // Prefix-guard refusals and committed continuation delta tokens saved
        // belong to the owning DP-EP rank (Sum across disjoint DP-EP).
        "ember_keep_alive_reused_total"
        | "ember_keep_alive_connections_closed_total"
        | "ember_quarantined_unmapped_graphs_total"
        | "ember_prompt_token_cache_bytes"
        | "ember_prompt_token_cache_limit_bytes"
        | "ember_raw_prefix_cache_bytes"
        | "ember_raw_prefix_cache_limit_bytes"
        // Per-GPU NVML hardware telemetry (`serve/gpu_telemetry.rs`): each
        // series carries `{rank="...",gpu="..."}`. Local `--gpus` worlds attach
        // all local cards on rank 0 while multi-node `--peer` worlds attach
        // each node's local card; `Max` preserves every card's labelled series
        // across both topologies without double-counting.
        | "ember_gpu_info"
        | "ember_gpu_power_watts"
        | "ember_gpu_power_limit_watts"
        | "ember_gpu_temperature_celsius"
        | "ember_gpu_utilization_percent"
        | "ember_gpu_memory_utilization_percent"
        | "ember_gpu_memory_used_bytes"
        | "ember_gpu_memory_total_bytes"
        | "ember_gpu_sm_clock_mhz"
        | "ember_gpu_sm_max_clock_mhz"
        | "ember_gpu_mem_clock_mhz"
        | "ember_gpu_mem_max_clock_mhz"
        | "ember_gpu_gpc_clock_vf_offset_mhz"
        | "ember_gpu_mem_clock_vf_offset_mhz" => Max,
        "ember_anchors_active"
        | "ember_continuations_stored_count"
        | "ember_continuations_stored_bytes"
        | "ember_continuations_evictions_total"
        | "ember_continuations_budget_rejects_total" => Rank0,
        "ember_prefix_guard_rejects_total" | "ember_continuations_delta_tokens_saved_total" => Sum,
        "ember_session_cache_true_hits_total" => SessionTrueHits,
        "ember_queued_prefill_lanes" => QueuedPrefillLanes,
        "ember_kv_pool_watermark_pages" | "ember_kv_pool_request_pages_max" => Max,

        // World-round observations and last-request/last-step gauges are not
        // request-partitioned counters. Device performance is already folded
        // to the slowest rank; planner, journal and gate data is leader-owned.
        "ember_prefill_seconds"
        | "ember_decode_seconds"
        | "ember_prefill_active_seconds_total"
        | "ember_decode_active_seconds_total"
        | "ember_hetero_overlap_seconds_total"
        | "ember_phase_steps_total"
        | "ember_prefill_device_seconds_total"
        | "ember_decode_device_seconds_total"
        | "ember_wide_rebalance_checks_total"
        | "ember_wide_rebalance_plans_total"
        | "ember_wide_rebalance_plans_by_reason_total"
        | "ember_wide_rebalance_migrations_total"
        | "ember_wide_rebalance_migrations_by_reason_total"
        | "ember_wide_rebalance_aborts_total"
        | "ember_wide_rebalance_p2p_bytes_total"
        | "ember_wide_rebalance_local_d2d_bytes_total"
        | "ember_wide_rebalance_dedup_saved_p2p_bytes_total"
        | "ember_wide_rebalance_histogram_elided_bytes_total"
        | "ember_dual_mode_narrow_active"
        | "ember_dual_mode_mirror_in_flight"
        | "ember_dual_mode_transitions_total"
        | "ember_dual_mode_widen_by_reason_total"
        | "ember_dual_mode_steps_total"
        | "ember_dual_mode_p2p_bytes_total"
        | "ember_dual_mode_checkpoint_hydrations_total"
        | "ember_wide_peer_hydration_attempts_total"
        | "ember_wide_peer_hydration_hits_total"
        | "ember_wide_peer_hydration_declines_total"
        | "ember_wide_peer_hydration_declines_by_reason_total"
        | "ember_wide_peer_hydration_hydrated_tokens_total"
        | "ember_wide_peer_hydration_recompute_avoided_tokens_total"
        | "ember_wide_peer_hydration_bytes_total"
        | "ember_wide_peer_hydration_evictions_deferred_total"
        | "ember_wide_peer_hydration_rollbacks_total"
        | "ember_shadow_mode"
        | "ember_shadow_slots_per_rank"
        | "ember_shadow_vram_bytes_per_rank"
        | "ember_shadow_populated_slots"
        | "ember_shadow_total_slots"
        | "ember_shadow_oracle_topk_remote_deflected_bps"
        | "ember_shadow_oracle_uniform_k1_bps"
        | "ember_shadow_oracle_uniform_k2_bps"
        | "ember_shadow_oracle_uniform_k4_bps"
        | "ember_shadow_oracle_uniform_k8_bps"
        | "ember_shadow_oracle_uniform_k16_bps"
        | "ember_shadow_oracle_elastic_k1_bps"
        | "ember_shadow_oracle_elastic_k2_bps"
        | "ember_shadow_oracle_elastic_k4_bps"
        | "ember_shadow_oracle_elastic_k8_bps"
        | "ember_shadow_refresh_epochs_total"
        | "ember_shadow_swaps_applied_total"
        | "ember_shadow_swap_p2p_bytes_total"
        | "ember_shadow_remote_deflected_bps"
        | "ember_shadow_wire_sends_eliminated_bps"
        | "ember_shadow_refresh_epoch_latency_seconds"
        | "ember_shadow_refresh_elapsed_seconds_total"
        | "ember_shadow_swap_p2p_mib_per_second"
        | "ember_decode_step_lanes"
        | "ember_step_collective_wait_share"
        | "ember_queue_rejections_total"
        | "ember_connections_active"
        | "ember_connection_rejections_total"
        | "ember_connection_rejections_dropped_total"
        | "ember_http_timeouts_total"
        | "ember_admission_queue_depth"
        | "ember_admission_waves_total"
        | "ember_admission_wave_lanes_total"
        | "ember_admission_waited_microseconds_total"
        | "ember_admission_waited_microseconds_max"
        | "ember_kv_pool_request_pages_last"
        | "ember_round_shape_rounds_total"
        | "ember_round_device_microseconds_total"
        | "ember_round_device_wait_microseconds_total"
        | "ember_round_wall_microseconds_total"
        | "ember_rank0_round_shape_rounds_total"
        | "ember_rank0_round_device_microseconds_total"
        | "ember_rank0_round_device_wait_microseconds_total"
        | "ember_rank0_round_wall_microseconds_total"
        | "ember_gate_degraded_total"
        | "ember_gate_degraded_by_reason_total"
        | "ember_decode_rounds_per_second"
        | "ember_decode_rounds_total"
        | "ember_decode_rounds_queued_total"
        | "ember_decode_rounds_serial_total"
        | "ember_decode_rounds_serial_by_reason_total"
        | "ember_planner_world_rounds_total"
        | "ember_planner_probe_rounds_total"
        | "ember_planner_device_window_rounds_total"
        | "ember_planner_probe_round_share"
        | "ember_planner_device_window_round_share"
        | "ember_planner_launch_shapes_total"
        | "ember_planner_launch_tokens_total"
        | "ember_planner_launch_packed_rows_total"
        | "ember_planner_tokens_per_spec_launch"
        | "ember_planner_tokens_per_packed_row"
        | "ember_journal_queue_full_total"
        | "ember_journal_queue_wait_microseconds_total"
        | "ember_journal_writer_failed"
        | "ember_engram_gather_seconds_bucket"
        | "ember_engram_gather_seconds_count"
        | "ember_engram_gather_seconds_sum"
        | "ember_engram_gather_seconds_max"
        | "ember_engram_gather_rows_total"
        | "ember_engram_gather_major_faults_total"
        | "ember_engram_resident_bytes"
        | "ember_engram_resident_fraction"
        | "ember_engram_resident_total_bytes"
        | "ember_engram_resident_warmed_bytes_total"
        | "ember_engram_resident_locked_bytes"
        | "ember_engram_resident_settle_rounds"
        | "ember_engram_resident_rewarmed_bytes_total"
        | "ember_engram_resident_unsettled_bytes"
        | "ember_engram_resident_done"
        | "ember_engram_resident_state"
        | "ember_engram_warm" => Rank0,

        "ember_requests_total"
        | "ember_sa_tail_rounds_total"
        | "ember_sa_tail_triggered_lanes_total"
        | "ember_sa_tail_draft_tokens_total"
        | "ember_sa_tail_accepted_tokens_total"
        | "ember_sa_tail_h2d_bytes_total"
        | "ember_sa_tail_prefix_cache_bytes"
        | "ember_sa_tail_slot_table_bytes"
        | "ember_shadow_probe_graphs_patched"
        | "ember_shadow_probe_nodes_patched"
        | "ember_shadow_route_launches_total"
        | "ember_shadow_routed_tokens_total"
        | "ember_shadow_native_local_tokens_total"
        | "ember_shadow_remote_routed_tokens_total"
        | "ember_shadow_hit_tokens_total"
        | "ember_shadow_baseline_remote_sends_total"
        | "ember_shadow_actual_remote_sends_total"
        | "ember_shadow_eliminated_remote_sends_total"
        | "ember_prompt_tokens_total"
        | "ember_completion_tokens_total"
        | "ember_cached_tokens_total"
        | "ember_uncached_prompt_tokens_total"
        | "ember_prefill_tokens_total"
        | "ember_decode_tokens_total"
        | "ember_prefill_cached_tokens_total"
        | "ember_live_prefill_tokens_per_second"
        | "ember_live_decode_tokens_per_second"
        | "ember_image_requests_total"
        | "ember_errors_total"
        | "ember_active_requests"
        | "ember_active_decode_lanes"
        | "ember_offline_completions_total"
        | "ember_admission_generation_regressions_total"
        | "ember_unauthorized_total"
        | "ember_kv_pages_cleared_total"
        | "ember_kv_alias_pages_cleared_total"
        | "ember_kv_reserved_pages"
        | "ember_token_requests_total"
        | "ember_token_prompt_tokens_total"
        | "ember_token_completion_tokens_total"
        | "ember_token_cached_tokens_total"
        | "ember_lazy_instantiations_total"
        | "ember_admission_class_total"
        | "ember_kv_pool_capacity_pages"
        | "ember_kv_pool_used_pages"
        | "ember_kv_pool_free_pages"
        | "ember_kv_pool_requests_total"
        | "ember_kv_pool_pages_leased_total"
        | "ember_kv_pool_exhausted_total"
        | "ember_kv_pool_growth_ended_total"
        | "ember_dual_mode_peer_block_cache_pages"
        | "ember_dual_mode_peer_block_cache_reclaimable_pages"
        | "ember_prefix_hits_total"
        | "ember_prefix_misses_total"
        | "ember_prefix_stores_total"
        | "ember_prefix_evictions_total"
        | "ember_prefix_invalidations_total"
        | "ember_prefix_releases_total"
        | "ember_prefix_hook_faults_total"
        | "ember_prefix_refused_restores_total"
        | "ember_session_delete_released_total"
        | "ember_session_delete_entries_total"
        | "ember_session_delete_pages_freed_total"
        | "ember_prefix_refused_snapshots_total"
        | "ember_prefix_bypass_total"
        | "ember_prefix_reused_tokens_total"
        | "ember_prefix_reused_pages_total"
        | "ember_prefix_live_entries"
        | "ember_prefix_pages_live"
        | "ember_prefix_pinned_pages"
        | "ember_prefix_tickets_live"
        | "ember_prefix_tickets_tracked"
        | "ember_prefix_cache_bytes"
        | "ember_prefix_pages_capacity"
        | "ember_prefix_cache_bytes_capacity"
        | "ember_prefix_refusals_total"
        | "ember_prefix_rows_evicted_total"
        | "ember_prefix_rows_evicted_unused_total"
        | "ember_mtp_prefill_ladders_total"
        | "ember_mtp_prefill_closing_rungs_total"
        | "ember_reply_rows_stored_total"
        | "ember_reply_tokens_stored_total"
        | "ember_reply_rows_skipped_total"
        | "ember_reply_rows_skipped_by_reason_total"
        | "ember_reply_rows_refused_total"
        | "ember_reply_rows_continued_total"
        | "ember_reply_snapshot_seconds_total"
        | "ember_reply_rows_evicted_total"
        | "ember_snapshot_rows_reserved"
        | "ember_snapshot_backing_pages"
        | "ember_snapshot_overflow_rows"
        | "ember_snapshot_overflow_rows_capacity"
        | "ember_snapshot_overflow_declared_rows"
        | "ember_snapshot_overflow_host_rows_capacity"
        | "ember_snapshot_overflow_host_rows"
        | "ember_snapshot_overflow_no_scratch_total"
        | "ember_snapshot_overflow_demotions_total"
        | "ember_snapshot_overflow_host_demotions_total"
        | "ember_snapshot_overflow_restores_total"
        | "ember_snapshot_overflow_host_restores_total"
        | "ember_snapshot_overflow_evicted_total"
        | "ember_snapshot_overflow_scratch_admissions_total"
        | "ember_vmm_tier_demoted_pages_total"
        | "ember_vmm_tier_promoted_pages_total"
        | "ember_vmm_tier_demoted_pcie_bytes_total"
        | "ember_vmm_tier_promoted_pcie_bytes_total"
        | "ember_vmm_tier_gddr7_d2d_bytes_total"
        | "ember_vmm_tier_async_migrations_total"
        | "ember_vmm_tier_displaced_leases_retired_total"
        | "ember_vmm_tier_migration_failures_total"
        | "ember_vmm_tier_vram_capacity_pages"
        | "ember_vmm_tier_vram_used_pages"
        | "ember_vmm_tier_host_capacity_pages"
        | "ember_vmm_tier_host_used_pages"
        | "ember_host_tier_records"
        | "ember_host_tier_bytes"
        | "ember_host_tier_records_bytes"
        | "ember_host_tier_preparked_records"
        | "ember_host_tier_preparked_bytes"
        | "ember_host_tier_bound_bytes"
        | "ember_host_tier_configured_bound_bytes"
        | "ember_host_tier_parks_total"
        | "ember_host_tier_parked_bytes_total"
        | "ember_host_tier_restores_total"
        | "ember_host_tier_restored_bytes_total"
        | "ember_host_tier_evictions_total"
        | "ember_host_tier_headroom_trims_total"
        | "ember_host_tier_headroom_declines_total"
        | "ember_session_cache_admission_hits_total"
        | "ember_session_cache_admission_misses_total"
        | "ember_session_cache_hit_tokens_total"
        | "ember_session_cache_miss_tokens_total"
        | "ember_session_cache_suffix_tokens_total"
        | "ember_session_cache_index_builds_total"
        | "ember_session_cache_extensions_total"
        | "ember_session_cache_extension_tokens_total"
        | "ember_session_cache_extension_pages_total"
        | "ember_session_cache_extension_refusals_total"
        | "ember_session_cache_row_reuses_total"
        | "ember_session_cache_row_reuse_invalidations_total"
        | "ember_session_cache_shared_reads_total"
        | "ember_session_cache_replaced_total"
        | "ember_session_cache_evictions_total"
        | "ember_session_cache_world_misses_total"
        | "ember_session_cache_resident_tokens"
        | "ember_session_cache_session_tokens"
        | "ember_session_store_suppressed_total" => Sum,
        _ => {
            let base = histogram_base(name)?;
            match base {
                "ember_time_to_first_token_seconds"
                | "ember_inter_token_seconds"
                | "ember_request_queue_wait_seconds"
                | "ember_request_prefill_seconds"
                | "ember_request_prefill_tokens_per_second"
                | "ember_request_decode_tokens_per_second"
                | "ember_request_cached_tokens"
                | "ember_request_duration_seconds"
                | "ember_request_prompt_tokens"
                | "ember_request_completion_tokens"
                | "ember_request_cached_share"
                | "ember_request_max_tokens" => Sum,
                "ember_decode_lanes"
                | "ember_round_tokens"
                | "ember_step_prefill_turns"
                | "ember_step_stall_us"
                | "ember_step_device_seconds"
                | "ember_step_idle_seconds"
                | "ember_step_collective_wait_seconds" => Rank0,
                _ => return None,
            }
        }
    };
    Some(scope)
}

fn histogram_base(name: &str) -> Option<&str> {
    ["_bucket", "_count", "_sum"]
        .into_iter()
        .find_map(|suffix| name.strip_suffix(suffix))
}

/// Families that render an unlabelled zero only when no labelled series
/// exists. Once any rank has a label, that synthetic zero is not another
/// observation and must disappear from the merged document.
#[inline]
fn synthetic_zero_bit(name: &str) -> u8 {
    match name {
        "ember_token_requests_total" => 1 << 0,
        "ember_token_prompt_tokens_total" => 1 << 1,
        "ember_token_completion_tokens_total" => 1 << 2,
        "ember_token_cached_tokens_total" => 1 << 3,
        "ember_lazy_instantiations_total" => 1 << 4,
        "ember_prefix_refusals_total" => 1 << 5,
        "ember_session_store_suppressed_total" => 1 << 6,
        _ => 0,
    }
}

/// Unlabelled per-rank series emitted only by ranks where an optional tier
/// subsystem initialized (e.g. Two-Tier Host-NUMA VMM when some ranks fall
/// back cleanly to pure VRAM on `cuMemCreate`). Unlike stock unlabelled series
/// (which stay required on every rank so truncated followers fail closed),
/// these may appear on any non-empty subset of ranks and sum across active
/// ranks without aborting `/metrics`.
#[inline]
fn is_optional_per_rank_unlabelled(name: &str) -> bool {
    matches!(
        name,
        "ember_vmm_tier_demoted_pages_total"
            | "ember_vmm_tier_promoted_pages_total"
            | "ember_vmm_tier_demoted_pcie_bytes_total"
            | "ember_vmm_tier_promoted_pcie_bytes_total"
            | "ember_vmm_tier_gddr7_d2d_bytes_total"
            | "ember_vmm_tier_async_migrations_total"
            | "ember_vmm_tier_displaced_leases_retired_total"
            | "ember_vmm_tier_migration_failures_total"
            | "ember_vmm_tier_vram_capacity_pages"
            | "ember_vmm_tier_vram_used_pages"
            | "ember_vmm_tier_host_capacity_pages"
            | "ember_vmm_tier_host_used_pages"
            | "ember_host_tier_records"
            | "ember_host_tier_bytes"
            | "ember_host_tier_records_bytes"
            | "ember_host_tier_preparked_records"
            | "ember_host_tier_preparked_bytes"
            | "ember_host_tier_bound_bytes"
            | "ember_host_tier_configured_bound_bytes"
            | "ember_host_tier_parks_total"
            | "ember_host_tier_parked_bytes_total"
            | "ember_host_tier_restores_total"
            | "ember_host_tier_restored_bytes_total"
            | "ember_host_tier_evictions_total"
            | "ember_host_tier_headroom_trims_total"
            | "ember_host_tier_headroom_declines_total"
    )
}

fn merge_samples<'a>(documents: &[Samples<'a>]) -> Result<MergedSamples<'a>, String> {
    let refs: Vec<&Samples<'a>> = documents.iter().collect();
    merge_samples_refs(&refs)
}

fn merge_samples_refs<'a>(documents: &[&Samples<'a>]) -> Result<MergedSamples<'a>, String> {
    let first = documents
        .first()
        .ok_or_else(|| "metrics merge needs at least one document".to_string())?;
    let labelled_zero_mask: u8 = documents
        .iter()
        .fold(0u8, |mask, doc| mask | doc.labelled_zero_mask);
    let is_synthetic_zero = |name: &str, is_labelled: bool, value: SampleValue| {
        if is_labelled {
            return false;
        }
        let bit = synthetic_zero_bit(name);
        bit != 0 && (labelled_zero_mask & bit) != 0 && value.as_f64() == Some(0.0)
    };

    let mut cursors = [0usize; 16];
    let mut heap_cursors = if documents.len() > cursors.len() {
        vec![0usize; documents.len()]
    } else {
        Vec::new()
    };
    let rank_cursors: &mut [usize] = if documents.len() <= cursors.len() {
        &mut cursors[..documents.len()]
    } else {
        &mut heap_cursors
    };

    // Keep follower cursors synchronized across skipped entries (synthetic
    // zeros, `Scope::Rank0`, and derived series) so subsequent `Sum`/`Max`
    // lookups stay on the O(1) cursor fast path instead of falling back to
    // hash probes.
    let advance_cursors = |rank_cursors: &mut [usize], rank0_idx: usize, key: &str| {
        for (rank, document) in documents.iter().enumerate().skip(1) {
            let cursor = &mut rank_cursors[rank];
            if rank0_idx < document.lockstep_prefix {
                *cursor = rank0_idx + 1;
            } else if let Some(&(k, _)) = document.entries.get(*cursor) {
                if k == key {
                    *cursor += 1;
                }
            }
        }
    };

    let mut rank0_values = Vec::with_capacity(first.entries.len());
    for (rank0_idx, &(key, rank0)) in first.entries.iter().enumerate() {
        let (name, is_labelled) = split_metric_name(key);
        let rule = scope(name).ok_or_else(|| format!("no DP-EP merge rule for metric {name}"))?;
        if is_synthetic_zero(name, is_labelled, rank0) {
            advance_cursors(rank_cursors, rank0_idx, key);
            rank0_values.push(None);
            continue;
        }
        let optional = is_labelled || is_optional_per_rank_unlabelled(name);
        let value = match rule {
            Scope::Rank0 => {
                advance_cursors(rank_cursors, rank0_idx, key);
                rank0
            }
            Scope::Sum => combine(
                documents,
                Some(rank_cursors),
                Some((rank0_idx, rank0)),
                key,
                optional,
                false,
                Combination::Sum,
            )?,
            Scope::Max => combine(
                documents,
                Some(rank_cursors),
                Some((rank0_idx, rank0)),
                key,
                optional,
                false,
                Combination::Max,
            )?,
            Scope::SessionTrueHits => {
                advance_cursors(rank_cursors, rank0_idx, key);
                session_true_hits(documents)?
            }
            Scope::QueuedPrefillLanes => {
                advance_cursors(rank_cursors, rank0_idx, key);
                queued_prefill_lanes(documents)?
            }
        };
        rank0_values.push(Some(value));
    }

    let mut follower_only = Samples::default();
    for document in documents.iter().skip(1) {
        // Entries `0..document.lockstep_prefix` were proven identical to
        // `first.entries[i].0`, so they are guaranteed present in `first` and
        // cannot be follower-only.
        for &(key, value) in &document.entries[document.lockstep_prefix..] {
            if first.contains_key(key) || follower_only.contains_key(key) {
                continue;
            }
            let (name, is_labelled) = split_metric_name(key);
            if is_synthetic_zero(name, is_labelled, value) {
                continue;
            }
            let rule =
                scope(name).ok_or_else(|| format!("no DP-EP merge rule for metric {name}"))?;
            if matches!(rule, Scope::Rank0) {
                continue;
            }
            if !is_labelled && !is_optional_per_rank_unlabelled(name) {
                return Err(format!(
                    "follower metrics contain unlabelled series {key:?} absent from rank 0"
                ));
            }
            let merged_val = match rule {
                Scope::Sum => combine(documents, None, None, key, true, true, Combination::Sum)?,
                Scope::Max => combine(documents, None, None, key, true, true, Combination::Max)?,
                Scope::Rank0 => unreachable!("leader-only follower series was skipped"),
                Scope::SessionTrueHits => {
                    return Err("derived true-hit series must be present on rank 0".into());
                }
                Scope::QueuedPrefillLanes => {
                    return Err("derived queued-prefill series must be present on rank 0".into());
                }
            };
            follower_only.insert(key, merged_val);
        }
    }
    Ok(MergedSamples {
        rank0_values,
        follower_only,
    })
}

#[derive(Clone, Copy)]
enum Combination {
    Sum,
    Max,
}

#[allow(clippy::too_many_arguments)]
fn combine(
    documents: &[&Samples<'_>],
    mut cursors: Option<&mut [usize]>,
    rank0_known: Option<(usize, SampleValue)>,
    key: &str,
    optional: bool,
    known_absent_in_rank0: bool,
    combination: Combination,
) -> Result<SampleValue, String> {
    let required = !optional;
    let first_doc = documents[0];
    let rank0_idx = rank0_known.map(|(idx, _)| idx);

    // Register-resident U64 fast path (covers >95% of stock counters/gauges
    // without staging a temporary slice or widening to `i128`).
    let mut u64_only = true;
    let mut u64_acc = 0u64;
    let mut u64_count = 0usize;

    let mut stack = [SampleValue::U64(0); 16];
    let mut stack_len = 0usize;
    let mut heap: Vec<SampleValue> = Vec::new();
    let use_stack = documents.len() <= stack.len();

    for (rank, document) in documents.iter().enumerate() {
        let found = if rank == 0 {
            if let Some((_, v)) = rank0_known {
                Some(v)
            } else if known_absent_in_rank0 {
                None
            } else {
                document.get_with_rank0(key, first_doc, false)
            }
        } else if let Some(cs) = cursors.as_deref_mut() {
            document.get_with_cursor(key, rank0_idx, first_doc, &mut cs[rank])
        } else if let Some(r0_idx) = rank0_idx {
            if r0_idx < document.lockstep_prefix {
                Some(document.entries[r0_idx].1)
            } else {
                document.get_with_rank0(key, first_doc, false)
            }
        } else {
            document.get_with_rank0(key, first_doc, known_absent_in_rank0)
        };
        match found {
            Some(value) => {
                if u64_only {
                    if let SampleValue::U64(v) = value {
                        match combination {
                            Combination::Sum => {
                                if let Some(next) = u64_acc.checked_add(v) {
                                    u64_acc = next;
                                    u64_count += 1;
                                    if use_stack {
                                        stack[stack_len] = value;
                                        stack_len += 1;
                                    } else {
                                        heap.push(value);
                                    }
                                    continue;
                                }
                            }
                            Combination::Max => {
                                u64_acc = if u64_count == 0 { v } else { u64_acc.max(v) };
                                u64_count += 1;
                                if use_stack {
                                    stack[stack_len] = value;
                                    stack_len += 1;
                                } else {
                                    heap.push(value);
                                }
                                continue;
                            }
                        }
                    }
                    u64_only = false;
                }
                if use_stack {
                    stack[stack_len] = value;
                    stack_len += 1;
                } else {
                    heap.push(value);
                }
            }
            None if required => {
                return Err(format!("rank {rank} is missing required metric {key:?}"));
            }
            None => {}
        }
    }
    if u64_only && u64_count > 0 {
        return Ok(SampleValue::U64(u64_acc));
    }
    let values: &[SampleValue] = if use_stack {
        &stack[..stack_len]
    } else {
        &heap
    };
    let first = values
        .first()
        .copied()
        .ok_or_else(|| format!("no rank supplied metric {key:?}"))?;
    match combination {
        Combination::Max => max_numbers(values),
        Combination::Sum => sum_numbers(values),
    }
    .ok_or_else(|| format!("metric {key:?} value {first} is out of range"))
}

#[inline]
fn sum_numbers(values: &[SampleValue]) -> Option<SampleValue> {
    if values.iter().any(|value| value.is_f64()) {
        let sum = values
            .iter()
            .try_fold(0.0, |sum, value| Some(sum + value.as_f64()?))?;
        return SampleValue::from_f64(sum);
    }
    let sum = values
        .iter()
        .try_fold(0i128, |sum, value| sum.checked_add(value.integer_value()?))?;
    SampleValue::from_integer(sum)
}

#[inline]
fn max_numbers(values: &[SampleValue]) -> Option<SampleValue> {
    if values.iter().any(|value| value.is_f64()) {
        let max = values.iter().try_fold(f64::NEG_INFINITY, |max, value| {
            Some(max.max(value.as_f64()?))
        })?;
        return SampleValue::from_f64(max);
    }
    let mut iter = values.iter().copied();
    let first = iter.next()?;
    let mut best = first;
    let mut best_value = first.integer_value()?;
    for value in iter {
        let integer = value.integer_value()?;
        if integer > best_value {
            best = value;
            best_value = integer;
        }
    }
    Some(best)
}

fn sum_u64(documents: &[&Samples<'_>], key: &str) -> Result<u64, String> {
    let rank0_known = documents[0]
        .index_of(key)
        .map(|idx| (idx, documents[0].entries[idx].1));
    combine(
        documents,
        None,
        rank0_known,
        key,
        false,
        false,
        Combination::Sum,
    )?
    .as_u64()
    .ok_or_else(|| format!("metric {key:?} did not merge to an unsigned integer"))
}

fn session_true_hits(documents: &[&Samples<'_>]) -> Result<SampleValue, String> {
    let hits = sum_u64(documents, "ember_session_cache_admission_hits_total")?;
    let misses = sum_u64(documents, "ember_session_cache_world_misses_total")?;
    Ok(SampleValue::U64(hits.saturating_sub(misses)))
}

fn queued_prefill_lanes(documents: &[&Samples<'_>]) -> Result<SampleValue, String> {
    let first = documents[0];
    let queued_r0_idx = first.index_of("ember_queued_prefill_lanes");
    let pending_r0_idx = first.index_of("ember_admission_queue_depth");
    let mut active_prefill_total = 0u64;
    let mut rank0_pending = 0u64;
    for (rank, document) in documents.iter().enumerate() {
        let queued_val = if let Some(idx) = queued_r0_idx {
            if rank == 0 || idx < document.lockstep_prefix {
                Some(document.entries[idx].1)
            } else {
                document.get_with_rank0("ember_queued_prefill_lanes", first, false)
            }
        } else {
            document.get_with_rank0("ember_queued_prefill_lanes", first, false)
        };
        let queued = queued_val
            .ok_or_else(|| {
                format!("rank {rank} is missing required metric \"ember_queued_prefill_lanes\"")
            })?
            .as_u64()
            .ok_or_else(|| {
                format!(
                    "rank {rank} metric \"ember_queued_prefill_lanes\" is not an unsigned integer"
                )
            })?;
        let pending_val = if let Some(idx) = pending_r0_idx {
            if rank == 0 || idx < document.lockstep_prefix {
                Some(document.entries[idx].1)
            } else {
                document.get_with_rank0("ember_admission_queue_depth", first, false)
            }
        } else {
            document.get_with_rank0("ember_admission_queue_depth", first, false)
        };
        let pending = pending_val.and_then(SampleValue::as_u64).unwrap_or(0);
        if rank == 0 {
            rank0_pending = pending;
        }
        active_prefill_total = active_prefill_total.saturating_add(queued.saturating_sub(pending));
    }
    Ok(SampleValue::U64(
        active_prefill_total.saturating_add(rank0_pending),
    ))
}

#[cfg(test)]
mod tests;
