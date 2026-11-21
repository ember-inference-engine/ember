//! Graph blobs: the execution plan the package ships.
//!
//! A decrypted graph file is a flat stream of `[u32_le len][protobuf]` records
//! that consumes the file exactly. Five record shapes exist, distinguished by
//! which top-level fields they carry:
//!
//! ```text
//! node { 1: NodeMsg } NodeMsg { 1: catalog idx, 2: grid, 3: block,
//!                                        4: smem, 5: {1: arg bytes}*,
//!                                        6: {1: slot, 2: {1: 64B}}* }
//! edge { 1: from, 2: to, 3: 8-byte tag }
//! bind { 3: { 1: {1: src dev, 2: src elem off},
//!              2: {1: dst dev, 2: dst elem off}, 3: byte size } }
//! wait { 5: { 1: event name } } the Node oneof's `event_wait`, emitted by
//!                                   the runtime for each captured Engram wait)
//! meta anything else (flags / fences)
//! ```
//!
//! Node arguments are raw bytes whose width is declared by the kernel catalog
//! entry, so an 8-byte argument is a scalar or a device address and a 128-byte
//! argument is a TMA descriptor. The encoder here reproduces a real blob
//! byte-for-byte, which is the property the exporter depends on.

use crate::pb::{self, Msg, Val};
use crate::{Error, Result};

#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub catalog: u64,
    pub grid: [u64; 3],
    pub block: [u64; 3],
    pub shared: u64,
    pub args: Vec<Vec<u8>>,
    pub slots: Vec<Slot>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Slot {
    pub index: u64,
    pub blob: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
    pub from: u64,
    pub to: u64,
    pub tag: [u8; 8],
}

#[derive(Debug, Clone, PartialEq)]
pub struct Bind {
    pub src: String,
    pub src_offset: u64,
    pub dst: String,
    pub dst_offset: u64,
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Record {
    Node(Node),
    Edge(Edge),
    Bind(Bind),
    /// A memset node: the package's own way of resetting a device word (the
    /// cross-block counters in the sampler) between its users. Field 2 of the
    /// record is `{dst, value, element_size, count}`; the raw body is kept so
    /// re-encoding stays byte-exact.
    Memset(Memset),
    /// A captured external readiness wait: the runtime's `cuGraphAddEventWaitNode`
    /// for one Engram layer. Field 5 of the record is `{1: event name}`; the raw
    /// body is kept so re-encoding stays byte-exact.
    EventWait(EventWait),
    /// Unidentified record, preserved verbatim so re-encoding is lossless.
    Meta(Vec<u8>),
}

/// A graph memset node. `dst` is a device name plus element offset, exactly as
/// binds are addressed.
///
/// The six fields are the official `Memset` message verbatim
/// (`helios/proto/runtime_package.proto`: `destination=1, pitch=2, value=3,
/// element_size=4, width=5, height=6`), not a reshaped subset: the record is
/// lowered with the same `CUDA_MEMSET_NODE_PARAMS` the official runtime passes
/// (`helios/src/runtime_package/mod.rs:885-911`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Memset {
    pub dst: String,
    pub dst_offset: u64,
    pub pitch: u64,
    /// A `uint32` on the wire, not a 64-bit word.
    pub value: u32,
    pub element_size: u32,
    pub width: u64,
    pub height: u64,
    /// The original record body, so `encode` reproduces it byte for byte.
    pub raw: Vec<u8>,
}

/// A captured event wait on an external readiness event (an Engram layer's
/// ready event, or the PLE one). `event` is the name the package's event table
/// declares.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EventWait {
    pub event: String,
    /// The original record body, so `encode` reproduces it byte for byte.
    pub raw: Vec<u8>,
}

#[derive(Debug, Clone, Default)]
pub struct Graph {
    pub records: Vec<Record>,
}

impl Graph {
    pub fn parse(blob: &[u8]) -> Result<Self> {
        let mut records = Vec::new();
        let mut off = 0usize;
        while off + 4 <= blob.len() {
            let n = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap()) as usize;
            if n == 0 || off + 4 + n > blob.len() {
                return Err(Error::Graph(format!(
                    "bad record length {n} at byte {off} (remaining {})",
                    blob.len() - off
                )));
            }
            let body = &blob[off + 4..off + 4 + n];
            records.push(parse_record(body)?);
            off += 4 + n;
        }
        if off != blob.len() {
            return Err(Error::Graph(format!(
                "{} trailing bytes after last record",
                blob.len() - off
            )));
        }
        Ok(Graph { records })
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for r in &self.records {
            let body = encode_record(r);
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(&body);
        }
        out
    }

    pub fn nodes(&self) -> impl Iterator<Item = &Node> {
        self.records.iter().filter_map(|r| match r {
            Record::Node(n) => Some(n),
            _ => None,
        })
    }

    pub fn edges(&self) -> impl Iterator<Item = &Edge> {
        self.records.iter().filter_map(|r| match r {
            Record::Edge(e) => Some(e),
            _ => None,
        })
    }

    /// The edges to add beside the signed ones when the `skipped` records are
    /// left out of a build (`EMBER_SKIP_KERNELS`).
    ///
    /// A captured graph orders most kernels through their stream predecessor
    /// alone, so dropping a record together with its edges also frees
    /// everything behind it to start with the launch: such a build answers
    /// "what if the graph were cut here", not "what if this kernel did no
    /// work". Every signed edge from a skipped record to a kept one is
    /// therefore re-rooted at the skipped record's nearest kept ancestors and
    /// keeps its tag. An edge the graph already signs is not repeated. Empty,
    /// without reading the graph, when nothing is skipped.
    pub fn bridges(&self, skipped: &[usize]) -> Vec<Edge> {
        use std::collections::{HashMap, HashSet};
        if skipped.is_empty() {
            return Vec::new();
        }
        let skipped: HashSet<u64> = skipped.iter().map(|&record| record as u64).collect();
        let mut parents: HashMap<u64, Vec<u64>> = HashMap::new();
        let mut present: HashSet<(u64, u64)> = HashSet::new();
        for edge in self.edges() {
            present.insert((edge.from, edge.to));
            if skipped.contains(&edge.to) {
                parents.entry(edge.to).or_default().push(edge.from);
            }
        }
        let mut bridges = Vec::new();
        let leaving = |edge: &&Edge| skipped.contains(&edge.from) && !skipped.contains(&edge.to);
        for edge in self.edges().filter(leaving) {
            let mut pending = vec![edge.from];
            let mut seen = HashSet::new();
            while let Some(record) = pending.pop() {
                if !seen.insert(record) {
                    continue;
                }
                for &parent in parents.get(&record).map_or(&[][..], Vec::as_slice) {
                    if skipped.contains(&parent) {
                        pending.push(parent);
                    } else if present.insert((parent, edge.to)) {
                        bridges.push(Edge {
                            from: parent,
                            to: edge.to,
                            tag: edge.tag,
                        });
                    }
                }
            }
        }
        bridges
    }

    /// The 12-byte shadow meta the emitter writes after the node block. The
    /// builder lowers it to the record 0 -> 1 dependency no signed edge carries.
    pub const SHADOW: [u8; 12] = [0x10, 0x01, 0x1a, 0x08, 0, 0, 0, 0, 0, 0, 0, 0];

    /// Every edge a build adds beside the signed ones: [`Self::bridges`], and
    /// under `chain` ([`CHAIN_GRAPH_ENV`]) one untagged edge between each pair
    /// of consecutive kept records.
    ///
    /// A chained build is the graph as one stream would have captured it: the
    /// same nodes in record order, with nothing left to overlap, so its device
    /// time minus the signed build's is the overlap the signed build realises.
    /// An edge the build already has (signed, bridged, or the builder's own
    /// record 0 -> 1 edge for a [`Self::SHADOW`] meta) is not repeated: the
    /// driver refuses a dependency it already holds. Record order is an
    /// execution order only when every signed edge runs forward, so a graph
    /// with a backward edge is refused rather than closed into a cycle.
    ///
    /// Only `skipped` records are stepped over. A record the builder leaves
    /// without a node for another reason (a suffix launch, a record limit)
    /// breaks the chain there, and its links show in the build's dangling count.
    pub fn ordering(&self, skipped: &[usize], chain: bool) -> Result<Vec<Edge>> {
        let mut extra = self.bridges(skipped);
        if !chain {
            return Ok(extra);
        }
        if let Some(edge) = self.edges().find(|edge| edge.from >= edge.to) {
            return Err(Error::Graph(format!(
                "a chained build needs forward record order; edge {} -> {} runs backward",
                edge.from, edge.to
            )));
        }
        let signed = self.edges().chain(&extra);
        let mut present: std::collections::HashSet<(u64, u64)> =
            signed.map(|edge| (edge.from, edge.to)).collect();
        // Edges index record slots: every record but the edges themselves.
        let slots = || {
            self.records
                .iter()
                .filter(|r| !matches!(r, Record::Edge(_)))
        };
        let shadow =
            |slot: &Record| matches!(slot, Record::Meta(m) if m.as_slice() == Self::SHADOW);
        if slots().skip(2).any(shadow) {
            present.insert((0, 1));
        }
        let mut previous = None;
        for record in (0..slots().count()).filter(|record| !skipped.contains(record)) {
            let record = record as u64;
            if let Some(from) = previous.replace(record) {
                if present.insert((from, record)) {
                    extra.push(Edge {
                        from,
                        to: record,
                        tag: [0; 8],
                    });
                }
            }
        }
        Ok(extra)
    }

    pub fn binds(&self) -> impl Iterator<Item = &Bind> {
        self.records.iter().filter_map(|r| match r {
            Record::Bind(b) => Some(b),
            _ => None,
        })
    }

    pub fn meta(&self) -> impl Iterator<Item = &[u8]> {
        self.records.iter().filter_map(|r| match r {
            Record::Meta(m) => Some(m.as_slice()),
            _ => None,
        })
    }

    pub fn event_waits(&self) -> impl Iterator<Item = &EventWait> {
        self.records.iter().filter_map(|r| match r {
            Record::EventWait(w) => Some(w),
            _ => None,
        })
    }

    pub fn counts(&self) -> (usize, usize, usize, usize) {
        let n = self.nodes().count();
        let e = self.edges().count();
        let b = self.binds().count();
        // Event waits count as meta: the signed census the manifest records
        // calls them meta.
        (n, e, b, self.records.len() - n - e - b)
    }
}

/// Environment switch naming the graphs to build as one chain, comma-separated
/// ([`Graph::ordering`]). Diagnostic only: a chained graph has nothing to overlap.
pub const CHAIN_GRAPH_ENV: &str = "EMBER_CHAIN_GRAPH";

/// Whether [`CHAIN_GRAPH_ENV`] names `graph`; unset names none.
pub fn chain_selected(graph: &str) -> bool {
    chain_selected_from(std::env::var(CHAIN_GRAPH_ENV).ok().as_deref(), graph)
}

fn chain_selected_from(raw: Option<&str>, graph: &str) -> bool {
    raw.is_some_and(|names| names.split(',').any(|name| name.trim() == graph))
}

fn parse_dims(bytes: &[u8]) -> Result<[u64; 3]> {
    let mut d = [0u64; 3];
    let mut i = 0usize;
    let mut k = 0;
    while i < bytes.len() && k < 3 {
        d[k] = pb::read_varint(bytes, &mut i)?;
        k += 1;
    }
    Ok(d)
}

fn parse_record(body: &[u8]) -> Result<Record> {
    let m = Msg::new(body);
    let fields = pb::fields(body)?;
    let nums: Vec<u32> = {
        let mut v: Vec<u32> = fields.iter().map(|f| f.num).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    match nums.as_slice() {
        // node wrapper: exactly one field, number 1, a message
        [1] if fields[0].wire == 2 => {
            let inner = Msg::new(fields[0].as_bytes().unwrap());
            parse_node(inner)
        }
        // binding: only field 3, a message
        [3] if fields[0].wire == 2 => {
            let sub = Msg::new(fields[0].as_bytes().unwrap());
            let src = sub.msg(1)?.unwrap_or(Msg::new(&[]));
            let dst = sub.msg(2)?.unwrap_or(Msg::new(&[]));
            Ok(Record::Bind(Bind {
                src: src.str_or(1, "")?,
                src_offset: src.u64_or(2, 0)?,
                dst: dst.str_or(1, "")?,
                dst_offset: dst.u64_or(2, 0)?,
                size: sub.u64_or(3, 0)?,
            }))
        }
        // memset: only field 2, the official `Memset` message:
        // destination=1, pitch=2, value=3, element_size=4, width=5, height=6.
        [2] if fields[0].wire == 2 => {
            let sub = Msg::new(fields[0].as_bytes().unwrap());
            let dst = sub.msg(1)?.unwrap_or(Msg::new(&[]));
            let memset = Memset {
                dst: dst.str_or(1, "")?,
                dst_offset: dst.u64_or(2, 0)?,
                pitch: sub.u64_or(2, 0)?,
                // `uint32` fields: a varint wider than 32 bits is not a value
                // the official decoder can hold either.
                value: u32::try_from(sub.u64_or(3, 0)?)
                    .map_err(|_| Error::Graph("memset value exceeds uint32".into()))?,
                element_size: u32::try_from(sub.u64_or(4, 0)?)
                    .map_err(|_| Error::Graph("memset element size exceeds uint32".into()))?,
                width: sub.u64_or(5, 0)?,
                height: sub.u64_or(6, 0)?,
                raw: body.to_vec(),
            };
            // The official package validator refuses these dimensions
            // (`helios/src/runtime_package/format.rs:581-603`); a record that
            // reaches a launch with a zero element size cannot be issued.
            if !matches!(memset.element_size, 1 | 2 | 4)
                || memset
                    .width
                    .checked_mul(u64::from(memset.element_size))
                    .is_none_or(|n| n == 0)
                || memset.height == 0
                || (memset.height > 1
                    && memset.pitch < memset.width * u64::from(memset.element_size))
            {
                return Err(Error::Graph(
                    "invalid memset dimensions (element_size must be 1, 2 or 4; \
                     width*element_size and height must be non-zero; pitch must \
                     cover one row when height > 1)"
                        .into(),
                ));
            }
            Ok(Record::Memset(memset))
        }
        [1, 2, 3] => {
            let tag = m.bytes(3)?.unwrap_or(&[]);
            let mut t = [0u8; 8];
            for (i, b) in tag.iter().take(8).enumerate() {
                t[i] = *b;
            }
            Ok(Record::Edge(Edge {
                from: m.u64_or(1, 0)?,
                to: m.u64_or(2, 0)?,
                tag: t,
            }))
        }
        // event wait: only field 5 (the Node oneof's `event_wait`, which is what
        // the signed graphs carry) or field 6 (the CUDA node kind the capture
        // path switches on), a message {1: event name}
        [5] | [6] if fields[0].wire == 2 => {
            let field = fields[0].as_bytes().unwrap();
            match event_wait_name(field) {
                Some(event) => Ok(Record::EventWait(EventWait {
                    event,
                    raw: body.to_vec(),
                })),
                // Unrecognised payload: stay lossless rather than invent a name.
                None => Ok(Record::Meta(body.to_vec())),
            }
        }
        _ => Ok(Record::Meta(body.to_vec())),
    }
}

/// The event name in an event-wait record's field: `{1: name}`, or a bare
/// string for records whose field holds the name directly.
fn event_wait_name(field: &[u8]) -> Option<String> {
    if let Ok(Some(name)) = Msg::new(field).string(1) {
        if !name.is_empty() {
            return Some(name);
        }
    }
    let bare = !field.is_empty() && field.iter().all(|b| (0x20..0x7f).contains(b));
    if bare {
        return String::from_utf8(field.to_vec()).ok();
    }
    None
}

fn parse_node(m: Msg<'_>) -> Result<Record> {
    // EMBER_NODE_FIELDS reports which field numbers a kernel record carries.
    // The runtime's own serialiser lists an `attributes` member that this
    // parser does not read, so the dump is how the field is located in a real
    // package rather than guessed.
    if std::env::var_os("EMBER_NODE_FIELDS").is_some() {
        let mut nums: Vec<u32> = m
            .fields()
            .map(|f| f.iter().map(|x| x.num).collect())
            .unwrap_or_default();
        nums.sort_unstable();
        nums.dedup();
        eprintln!(
            "NODEFIELDS {:?} len={}",
            nums,
            m.fields().map(|f| f.len()).unwrap_or(0)
        );
    }
    let grid = parse_dims(m.bytes(2)?.unwrap_or(&[]))?;
    let block = parse_dims(m.bytes(3)?.unwrap_or(&[]))?;
    let mut args = Vec::new();
    for a in m.msgs(5)? {
        match a.get(1)? {
            Some(Val::Bytes(b)) => args.push(b.to_vec()),
            Some(Val::Varint(v)) => args.push(v.to_le_bytes().to_vec()),
            _ => args.push(Vec::new()),
        }
    }
    let mut slots = Vec::new();
    for s in m.msgs(6)? {
        let blob = s
            .msg(2)?
            .and_then(|b| b.bytes(1).ok().flatten())
            .unwrap_or(&[])
            .to_vec();
        slots.push(Slot {
            index: s.u64_or(1, 0)?,
            blob,
        });
    }
    Ok(Record::Node(Node {
        catalog: m.u64_or(1, 0)?,
        grid,
        block,
        shared: m.u64_or(4, 0)?,
        args,
        slots,
    }))
}

fn put_dims(out: &mut Vec<u8>, num: u32, d: [u64; 3]) {
    let mut b = Vec::with_capacity(9);
    for x in d {
        pb::put_varint(&mut b, x);
    }
    pb::put_bytes(out, num, &b);
}

pub fn encode_record(r: &Record) -> Vec<u8> {
    let mut out = Vec::new();
    match r {
        Record::Node(n) => {
            let mut inner = Vec::new();
            if n.catalog != 0 {
                pb::put_u64(&mut inner, 1, n.catalog);
            }
            put_dims(&mut inner, 2, n.grid);
            put_dims(&mut inner, 3, n.block);
            if n.shared != 0 {
                pb::put_u64(&mut inner, 4, n.shared);
            }
            for a in &n.args {
                let mut arg = Vec::with_capacity(a.len() + 4);
                pb::put_bytes(&mut arg, 1, a);
                pb::put_msg(&mut inner, 5, &arg);
            }
            for s in &n.slots {
                let mut b = Vec::new();
                pb::put_bytes(&mut b, 1, &s.blob);
                let mut slot = Vec::new();
                pb::put_u64(&mut slot, 1, s.index);
                pb::put_msg(&mut slot, 2, &b);
                pb::put_msg(&mut inner, 6, &slot);
            }
            pb::put_msg(&mut out, 1, &inner);
        }
        Record::Edge(e) => {
            pb::put_u64(&mut out, 1, e.from);
            pb::put_u64(&mut out, 2, e.to);
            pb::put_bytes(&mut out, 3, &e.tag);
        }
        Record::Bind(b) => {
            let mut src = Vec::new();
            pb::put_str(&mut src, 1, &b.src);
            if b.src_offset != 0 {
                pb::put_u64(&mut src, 2, b.src_offset);
            }
            let mut dst = Vec::new();
            pb::put_str(&mut dst, 1, &b.dst);
            if b.dst_offset != 0 {
                pb::put_u64(&mut dst, 2, b.dst_offset);
            }
            let mut sub = Vec::new();
            pb::put_msg(&mut sub, 1, &src);
            pb::put_msg(&mut sub, 2, &dst);
            if b.size != 0 {
                pb::put_u64(&mut sub, 3, b.size);
            }
            pb::put_msg(&mut out, 3, &sub);
        }
        Record::Memset(m) => out.extend_from_slice(&m.raw),
        Record::EventWait(w) => out.extend_from_slice(&w.raw),
        Record::Meta(raw) => out.extend_from_slice(raw),
    }
    out
}

impl Memset {
    /// Bytes the node writes: `(height - 1) * pitch + width * element_size`,
    /// the extent the official validator bounds
    /// (`helios/src/runtime_package/format.rs:581-603`). Zero means the
    /// dimensions cannot describe a write.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        if !matches!(self.element_size, 1 | 2 | 4) || self.height == 0 {
            return 0;
        }
        let Some(row) = self.width.checked_mul(u64::from(self.element_size)) else {
            return 0;
        };
        if row == 0 || (self.height > 1 && self.pitch < row) {
            return 0;
        }
        (self.height - 1)
            .checked_mul(self.pitch)
            .and_then(|head| head.checked_add(row))
            .unwrap_or(0)
    }
}

impl Node {
    /// Decode argument `i` as a little-endian u64 (returns `None` for descriptor
    /// blobs, i.e. any width other than 8).
    pub fn arg_u64(&self, i: usize) -> Option<u64> {
        let a = self.args.get(i)?;
        if a.len() == 8 {
            Some(u64::from_le_bytes(a.as_slice().try_into().unwrap()))
        } else {
            None
        }
    }

    /// Every argument that is exactly 8 bytes, as (index, value).
    pub fn u64_args(&self) -> impl Iterator<Item = (usize, u64)> + '_ {
        self.args.iter().enumerate().filter_map(|(i, a)| {
            if a.len() == 8 {
                Some((i, u64::from_le_bytes(a.as_slice().try_into().unwrap())))
            } else {
                None
            }
        })
    }

    pub fn threads(&self) -> u64 {
        self.block.iter().product()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The MTP graphs reset their cross-block counters with memset nodes, which
    /// are *not* kernel nodes, binds or edges: a record whose only top-level
    /// field is f2 is a memset. Dropping them into `Meta` (and so emitting an
    /// empty graph node) is what made the replay accumulate the counter and lose
    /// every publish after the first.
    #[test]
    fn memset_record_is_decoded_and_re_encoded() {
        // Real bytes from prefill128 record 2146:
        //   f2 { f1 { "device-540", 1914368 } f4=1 f5=4 f6=1 }
        let body: Vec<u8> = vec![
            0x12, 0x18, 0x0a, 0x10, 0x0a, 0x0a, b'd', b'e', b'v', b'i', b'c', b'e', b'-', b'5',
            b'4', b'0', 0x10, 0x80, 0xec, 0x74, 0x20, 0x01, 0x28, 0x04, 0x30, 0x01,
        ];
        let mut blob = (body.len() as u32).to_le_bytes().to_vec();
        blob.extend_from_slice(&body);
        let g = Graph::parse(&blob).expect("parse");
        assert_eq!(g.records.len(), 1);
        match &g.records[0] {
            Record::Memset(m) => {
                // The official schema numbers the fields
                // destination=1, pitch=2, value=3, element_size=4, width=5,
                // height=6. This record carries only f4=1, f5=4, f6=1, so it
                // fills four 1-byte elements with the value 0. Ember used to
                // read those as value=1, element_size=4, count=1 and write a
                // one-word 1 instead: the reset wrote the wrong value.
                assert_eq!(m.dst, "device-540");
                assert_eq!(m.dst_offset, 1_914_368); // 0x1d3600, the counter
                assert_eq!(m.value, 0);
                assert_eq!(m.pitch, 0);
                assert_eq!(m.element_size, 1);
                assert_eq!(m.width, 4);
                assert_eq!(m.height, 1);
                assert_eq!(m.bytes(), 4);
            }
            other => panic!("expected a memset record, got {other:?}"),
        }
        // Re-encoding must be byte-exact: the package is signed over these bytes.
        assert_eq!(g.encode(), blob);
    }

    fn record(body: &[u8]) -> Vec<u8> {
        let mut blob = (body.len() as u32).to_le_bytes().to_vec();
        blob.extend_from_slice(body);
        blob
    }

    /// A record whose only top-level field is 5 is the runtime's event-wait
    /// node: `{5: {1: name}}`. The signed graphs carry one per Engram layer
    /// (`engram_1_ready`, `engram_14_ready`); the dense decode graph carries
    /// `ple_ready`.
    #[test]
    fn event_wait_record_is_decoded_and_re_encoded() {
        let mut inner = Vec::new();
        pb::put_bytes(&mut inner, 1, b"engram_1_ready");
        let mut body = Vec::new();
        pb::put_bytes(&mut body, 5, &inner);
        let blob = record(&body);

        let g = Graph::parse(&blob).expect("parse");
        assert_eq!(g.records.len(), 1);
        match &g.records[0] {
            Record::EventWait(w) => {
                assert_eq!(w.event, "engram_1_ready");
                assert_eq!(w.raw, body);
            }
            other => panic!("expected an event-wait record, got {other:?}"),
        }
        let names: Vec<&str> = g.event_waits().map(|w| w.event.as_str()).collect();
        assert_eq!(names, ["engram_1_ready"]);
        // Re-encoding must be byte-exact: the package is signed over these bytes.
        assert_eq!(g.encode(), blob);
    }

    /// The census in the manifest counts these records as meta, so the fourth
    /// element of `counts()` must keep including them.
    #[test]
    fn event_wait_counts_as_meta() {
        let mut inner = Vec::new();
        pb::put_bytes(&mut inner, 1, b"engram_14_ready");
        let mut wait = Vec::new();
        pb::put_bytes(&mut wait, 5, &inner);
        let node = Node {
            catalog: 7,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            args: Vec::new(),
            slots: Vec::new(),
        };
        let mut blob = Vec::new();
        for body in [encode_record(&Record::Node(node)), wait] {
            blob.extend_from_slice(&record(&body));
        }

        let g = Graph::parse(&blob).expect("parse");
        assert_eq!(g.nodes().count(), 1);
        assert_eq!(g.event_waits().count(), 1);
        assert_eq!(g.counts(), (1, 0, 0, 1));
    }

    /// The capture path switches on CUDA node kind 6, so a field-6 record with
    /// the same inner shape is accepted too.
    #[test]
    fn field_six_event_wait_is_accepted() {
        let mut inner = Vec::new();
        pb::put_bytes(&mut inner, 1, b"engram_1_ready");
        let mut body = Vec::new();
        pb::put_bytes(&mut body, 6, &inner);
        let blob = record(&body);

        let g = Graph::parse(&blob).expect("parse");
        match &g.records[0] {
            Record::EventWait(w) => assert_eq!(w.event, "engram_1_ready"),
            other => panic!("expected an event-wait record, got {other:?}"),
        }
        assert_eq!(g.encode(), blob);
    }

    /// Records with no nested event name are not event waits: they stay opaque
    /// meta so nothing is lost.
    #[test]
    fn unknown_field_six_payload_stays_meta() {
        let mut inner = Vec::new();
        pb::put_u64(&mut inner, 2, 1);
        let mut body = Vec::new();
        pb::put_bytes(&mut body, 6, &inner);
        let blob = record(&body);

        let g = Graph::parse(&blob).expect("parse");
        assert!(matches!(&g.records[0], Record::Meta(m) if *m == body));
        assert_eq!(g.event_waits().count(), 0);
        assert_eq!(g.counts(), (0, 0, 0, 1));
    }

    /// A bare string in the field is the name; the signed graphs use the nested
    /// form, but the direct one is unambiguous.
    #[test]
    fn bare_event_name_is_accepted() {
        let mut body = Vec::new();
        pb::put_bytes(&mut body, 6, b"engram_1_ready");
        let blob = record(&body);

        let g = Graph::parse(&blob).expect("parse");
        match &g.records[0] {
            Record::EventWait(w) => {
                assert_eq!(w.event, "engram_1_ready");
                assert_eq!(w.raw, body);
            }
            other => panic!("expected an event-wait record, got {other:?}"),
        }
    }

    /// The full official `Memset` message: `destination=1, pitch=2, value=3,
    /// element_size=4, width=5, height=6`. Every field survives the parse and
    /// `bytes()` is the extent the official validator bounds.
    #[test]
    fn every_official_memset_field_is_decoded() {
        let body: Vec<u8> = vec![
            0x12, 0x1a, // field 2, 26 bytes
            0x0a, 0x0e, 0x0a, 0x09, b'd', b'e', b'v', b'i', b'c', b'e', b'-', b'7', b'7', 0x10,
            0x80, 0x01, // destination offset 128
            0x10, 0x40, // pitch 64
            0x18, 0x05, // value 5
            0x20, 0x02, // element_size 2
            0x28, 0x10, // width 16
            0x30, 0x03, // height 3
        ];
        let mut blob = (body.len() as u32).to_le_bytes().to_vec();
        blob.extend_from_slice(&body);
        let graph = Graph::parse(&blob).expect("parse");
        match &graph.records[0] {
            Record::Memset(m) => {
                assert_eq!(m.dst, "device-77");
                assert_eq!(m.dst_offset, 128);
                assert_eq!(m.pitch, 64);
                assert_eq!(m.value, 5);
                assert_eq!(m.element_size, 2);
                assert_eq!(m.width, 16);
                assert_eq!(m.height, 3);
                assert_eq!(m.bytes(), 2 * 64 + 32);
            }
            other => panic!("expected a memset record, got {other:?}"),
        }
        assert_eq!(graph.encode(), blob, "re-encoding must stay byte-exact");
    }

    /// The official validator refuses dimensions that describe no write
    /// (`helios/src/runtime_package/format.rs:581-603`); a zero element size
    /// would otherwise reach `cuGraphAddMemsetNode`.
    #[test]
    fn an_invalid_memset_dimension_is_refused_at_parse() {
        for (name, pitch, element_size, width, height) in [
            ("zero element size", 64u64, 0u64, 16u64, 3u64),
            ("element size 3", 64, 3, 16, 1),
            ("zero width", 64, 4, 0, 1),
            ("zero height", 64, 4, 16, 0),
            ("pitch below one row", 8, 4, 16, 2),
        ] {
            let mut sub = Vec::new();
            let mut dst = Vec::new();
            pb::put_str(&mut dst, 1, "device-0");
            pb::put_msg(&mut sub, 1, &dst);
            pb::put_u64(&mut sub, 2, pitch);
            pb::put_u64(&mut sub, 4, element_size);
            pb::put_u64(&mut sub, 5, width);
            pb::put_u64(&mut sub, 6, height);
            let mut body = Vec::new();
            pb::put_msg(&mut body, 2, &sub);
            let mut blob = (body.len() as u32).to_le_bytes().to_vec();
            blob.extend_from_slice(&body);
            let error = Graph::parse(&blob).expect_err(name);
            assert!(
                error.to_string().contains("invalid memset dimensions"),
                "{name}: {error}"
            );
        }
    }

    fn fixture(name: &str) -> Vec<u8> {
        std::fs::read(format!(
            "{}/../../fixtures/{}",
            env!("CARGO_MANIFEST_DIR"),
            name
        ))
        .expect("fixture")
    }

    #[test]
    fn decode_counts_match_the_manifest() {
        let blob = fixture("graph-0-vision16384.bin");
        let g = Graph::parse(&blob).unwrap();
        let (n, e, b, m) = g.counts();
        assert_eq!((n, e, b, m), (503, 582, 81, 1));
    }

    #[test]
    fn reencode_is_byte_identical() {
        for f in ["graph-0-vision16384.bin", "graph-28-decode1.bin"] {
            let blob = fixture(f);
            let g = Graph::parse(&blob).unwrap();
            assert_eq!(g.encode(), blob, "{f} did not round-trip");
        }
    }

    /// The dense decode graph's opaque meta record is the PLE readiness wait,
    /// kept verbatim so the signed bytes survive re-encoding.
    #[test]
    fn decode1_carries_the_ple_ready_wait() {
        let blob = fixture("graph-28-decode1.bin");
        let g = Graph::parse(&blob).unwrap();
        let waits: Vec<&EventWait> = g.event_waits().collect();
        assert_eq!(waits.len(), 1);
        assert_eq!(waits[0].event, "ple_ready");
        assert_eq!(waits[0].raw, b"*\x0b\n\tple_ready".to_vec());

        // The vision graph has no event wait; its one meta record is a fence.
        let vision = Graph::parse(&fixture("graph-0-vision16384.bin")).unwrap();
        assert_eq!(vision.event_waits().count(), 0);
    }

    #[test]
    fn decode1_has_the_documented_record_counts() {
        let blob = fixture("graph-28-decode1.bin");
        let g = Graph::parse(&blob).unwrap();
        let (n, e, b, m) = g.counts();
        // 1595 nodes / 90 binds / 1878 edges / 5 meta
        assert_eq!((n, b, e), (1595, 90, 1878));
        assert_eq!(m, 5);
    }

    #[test]
    fn bind_table_reads_the_staging_windows() {
        let blob = fixture("graph-28-decode1.bin");
        let g = Graph::parse(&blob).unwrap();
        let sizes: std::collections::BTreeSet<u64> = g.binds().map(|b| b.size).collect();
        assert!(sizes.contains(&5120), "expected the 5120 B staging window");
        assert!(sizes.contains(&20480));
        assert!(sizes.contains(&12288));
        assert!(sizes.contains(&1024));
    }

    #[test]
    fn args_carry_device_addresses() {
        let blob = fixture("graph-28-decode1.bin");
        let g = Graph::parse(&blob).unwrap();
        let mut n_addr = 0usize;
        for node in g.nodes() {
            for (_, v) in node.u64_args() {
                if v >= 0x8_0000_0000 {
                    n_addr += 1;
                }
            }
        }
        // 8-byte arguments that look like device addresses (the sibling counts
        // 12 764 address arguments in decode1 across all widths; descriptors
        // are excluded here by construction).
        assert!(n_addr > 5_000, "only {n_addr} address-like 8-byte args");
    }

    fn bridged(edges: &[(u64, u64, u8)], skipped: &[usize]) -> Vec<(u64, u64, u8)> {
        let records = edges.iter().map(|&(from, to, tag)| {
            Record::Edge(Edge {
                from,
                to,
                tag: [tag; 8],
            })
        });
        let graph = Graph {
            records: records.collect(),
        };
        let mut bridged: Vec<_> = graph
            .bridges(skipped)
            .iter()
            .map(|edge| (edge.from, edge.to, edge.tag[0]))
            .collect();
        bridged.sort_unstable();
        bridged
    }

    #[test]
    fn a_run_of_skipped_kernels_keeps_its_successor_behind_its_predecessor() {
        let chain = [(0, 1, 1), (1, 2, 2), (2, 3, 3), (3, 4, 4)];
        assert_eq!(bridged(&chain, &[1, 2]), [(0, 3, 3)]);
        assert_eq!(bridged(&chain, &[]), []);
        // A skipped root has no order to carry, a skipped leaf nothing to hold back.
        assert_eq!(bridged(&chain, &[0]), []);
        assert_eq!(bridged(&chain, &[4]), []);
    }

    #[test]
    fn a_skipped_join_bridges_every_parent_to_every_child_once() {
        // 0 and 1 join at 2, which forks to 3 and 4; the graph also signs 0 -> 3.
        let graph = [(0, 2, 1), (1, 2, 1), (2, 3, 5), (2, 4, 6), (0, 3, 7)];
        assert_eq!(bridged(&graph, &[2]), [(0, 4, 6), (1, 3, 5), (1, 4, 6)]);
    }

    /// One placeholder record per entry of `slots`, then the edges (tag 1): the
    /// index space a build uses. Returns `(from, to, tag[0])` of every added edge.
    fn ordered(slots: &[&[u8]], edges: &[(u64, u64)], skipped: &[usize]) -> Vec<(u64, u64, u8)> {
        let slots = slots.iter().map(|meta| Record::Meta(meta.to_vec()));
        let edges = edges.iter().map(|&(from, to)| {
            Record::Edge(Edge {
                from,
                to,
                tag: [1; 8],
            })
        });
        let graph = Graph {
            records: slots.chain(edges).collect(),
        };
        let bridges = graph.bridges(skipped);
        assert_eq!(graph.ordering(skipped, false).unwrap(), bridges);
        let extra = graph.ordering(skipped, true).unwrap();
        extra.iter().map(|e| (e.from, e.to, e.tag[0])).collect()
    }

    const NODE: &[u8] = &[];

    #[test]
    fn a_chained_build_orders_two_lanes_without_repeating_a_signed_edge() {
        // 0 forks to the lanes 1 -> 3 and 2 -> 4, which join at 5.
        let lanes = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 5)];
        assert_eq!(
            ordered(&[NODE; 6], &lanes, &[]),
            [(1, 2, 0), (2, 3, 0), (3, 4, 0)]
        );
        // A graph that is one chain already gains nothing.
        assert_eq!(ordered(&[NODE; 3], &[(0, 1), (1, 2)], &[]), []);
    }

    #[test]
    fn a_chained_build_steps_over_a_skipped_record_and_the_shadow_edge() {
        // Skipping 2 bridges 0 -> 4 with the tag 2 -> 4 carried; 3 -> 4 closes the chain.
        let lanes = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 5)];
        assert_eq!(ordered(&[NODE; 6], &lanes, &[2]), [(0, 4, 1), (3, 4, 0)]);
        // The builder adds record 0 -> 1 for a shadow meta past the second slot.
        let shadow: &[u8] = &Graph::SHADOW;
        let after = ordered(&[NODE, NODE, NODE, shadow], &[], &[]);
        assert_eq!(after, [(1, 2, 0), (2, 3, 0)]);
        let before = ordered(&[NODE, shadow, NODE], &[], &[]);
        assert_eq!(before, [(0, 1, 0), (1, 2, 0)]);
    }

    #[test]
    fn a_chained_build_refuses_a_graph_whose_record_order_is_not_an_execution_order() {
        let graph = Graph {
            records: vec![
                Record::Meta(Vec::new()),
                Record::Meta(Vec::new()),
                Record::Edge(Edge {
                    from: 1,
                    to: 0,
                    tag: [0; 8],
                }),
            ],
        };
        assert!(graph.ordering(&[], false).unwrap().is_empty());
        let refused = graph.ordering(&[], true).unwrap_err().to_string();
        assert!(refused.contains("edge 1 -> 0 runs backward"), "{refused}");
    }

    #[test]
    fn a_chained_build_is_selected_by_exact_graph_name_only() {
        let pipe = "prefill8192-pipe";
        assert!(!chain_selected_from(None, pipe));
        assert!(!chain_selected_from(Some(""), pipe));
        assert!(!chain_selected_from(Some("prefill8192"), pipe));
        assert!(chain_selected_from(Some(pipe), pipe));
        let both = Some("prefill4096, prefill8192-pipe");
        assert!(chain_selected_from(both, pipe));
    }
}
