//! A captured request frame, parsed back into named staging blocks.
//!
//! `docs/08-frame.md` established *what* the publisher writes; this module turns
//! a capture into data a launcher can replay: every host-to-device write in the
//! log is resolved to the scheduler buffer it lands in (through the plan's
//! allocations and the manifest's buffer table), grouped by the graph launch it
//! precedes.
//!
//! The grouping is the protocol: writes after launch *k* are the frame for
//! launch *k+1*. A capture is also a *check* — if any address fails to resolve to
//! a declared buffer, our model of the scheduler is incomplete and the replay
//! would be writing into a void.

use std::collections::{HashMap, HashSet};

use crate::manifest::Directory;
use crate::plan::LoadPlan;
use crate::{Error, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameWrite {
    /// Launch this write prepares (0 = before the first launch).
    pub launch: usize,
    pub buffer: String,
    /// Offset inside the buffer.
    pub offset: u64,
    /// Set when the write lands in an allocation but in no declared scheduler
    /// buffer (the publisher's boot-time cache patches into stored data).
    pub alloc: Option<String>,
    /// Bytes as logged; `None` when the capture only recorded a length.
    pub data: Option<Vec<u8>>,
    pub len: usize,
    pub addr: u64,
    pub synchronous: bool,
    /// Stream the copy was issued on, when the capture recorded one. Copies on
    /// a stream *other* than the graph's are not ordered with respect to the
    /// launch: the publisher issues its PLE staging that way, and its own
    /// launch-boundary dumps show the data had not landed yet.
    pub stream: Option<u64>,
}

impl FrameWrite {
    #[must_use]
    pub fn int64s(&self) -> Option<Vec<i64>> {
        let d = self.data.as_ref()?;
        if d.len() % 8 != 0 {
            return None;
        }
        Some(
            d.chunks(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        )
    }

    #[must_use]
    pub fn int32s(&self) -> Option<Vec<i32>> {
        let d = self.data.as_ref()?;
        if d.len() % 4 != 0 {
            return None;
        }
        Some(
            d.chunks(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        )
    }

    #[must_use]
    pub fn f32s(&self) -> Option<Vec<f32>> {
        let d = self.data.as_ref()?;
        if d.len() % 4 != 0 {
            return None;
        }
        Some(
            d.chunks(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        )
    }
}

/// A host-memory window the scheduler filled before a launch.
///
/// The publisher serves PLE/Engram embedding rows out of a registered host
/// mailbox (plan buffer `ple_requests`, host allocation `host-0` at
/// `0xc0000000000`) with plain CPU stores: no `cuMemcpyHtoD` is ever issued for
/// it, so a capture of device writes alone cannot reproduce that traffic. The
/// interposer dumps the region itself (`FRAME_HOSTDUMP` -> `HDump[n]` lines) and
/// the replay copies those bytes into its own mapping before launch `n`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostStage {
    /// Launch this content precedes (1 = before the first launch).
    pub launch: usize,
    pub addr: u64,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, Default)]
pub struct Frame {
    pub writes: Vec<FrameWrite>,
    /// Host windows, one set per launch boundary.
    pub host: Vec<HostStage>,
    /// Stream each launch ran on, indexed like `launches` (1-based; entry 0 is
    /// unused).
    pub launch_streams: Vec<Option<u64>>,
    pub launches: usize,
    /// Writes whose address matched no declared buffer.
    pub unresolved: Vec<u64>,
}

/// Flat CSR index grouping a [`Frame`]'s writes by launch number in O(W + L)
/// time so stepping launches `0..L` is O(W) instead of O(W * L).
#[derive(Debug, Clone, Default)]
pub struct LaunchIndex {
    offsets: Vec<usize>,
    indices: Vec<usize>,
}

impl LaunchIndex {
    /// Build a launch index over `writes` preserving each launch's original
    /// staging order.
    #[must_use]
    pub fn build(writes: &[FrameWrite], launches: usize) -> Self {
        let num_launches = writes
            .iter()
            .map(|w| w.launch + 1)
            .max()
            .unwrap_or(0)
            .max(launches);
        let mut offsets = vec![0usize; num_launches + 1];
        for w in writes {
            offsets[w.launch + 1] += 1;
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        let mut cursor = offsets[..num_launches].to_vec();
        let mut indices = vec![0usize; writes.len()];
        for (i, w) in writes.iter().enumerate() {
            let slot = cursor[w.launch];
            indices[slot] = i;
            cursor[w.launch] = slot + 1;
        }
        Self { offsets, indices }
    }

    /// Indices into `Frame::writes` belonging to `launch`, in staging order.
    #[must_use]
    pub fn indices(&self, launch: usize) -> &[usize] {
        if launch + 1 < self.offsets.len() {
            &self.indices[self.offsets[launch]..self.offsets[launch + 1]]
        } else {
            &[]
        }
    }

    /// Writes belonging to `launch`, in staging order.
    #[must_use]
    pub fn block<'a>(&self, writes: &'a [FrameWrite], launch: usize) -> Vec<&'a FrameWrite> {
        self.indices(launch).iter().map(|&i| &writes[i]).collect()
    }
}

impl Frame {
    /// Build an O(W + L) launch index for repeated per-launch block lookups.
    #[must_use]
    pub fn launch_index(&self) -> LaunchIndex {
        LaunchIndex::build(&self.writes, self.launches)
    }

    /// Writes staged between launch `k-1` and launch `k` (0 = before launch 1).
    pub fn block(&self, launch: usize) -> Vec<&FrameWrite> {
        self.writes.iter().filter(|w| w.launch == launch).collect()
    }

    pub fn find(&self, launch: usize, buffer: &str) -> Option<&FrameWrite> {
        self.writes
            .iter()
            .find(|w| w.launch == launch && w.buffer == buffer)
    }

    /// Buffer names in staging order for one block.
    pub fn names(&self, launch: usize) -> Vec<String> {
        self.writes
            .iter()
            .filter(|w| w.launch == launch)
            .map(|w| w.buffer.clone())
            .collect()
    }

    /// Host windows staged before `launch` (1-based).
    pub fn host_for(&self, launch: usize) -> Vec<&HostStage> {
        self.host.iter().filter(|h| h.launch == launch).collect()
    }
}

/// A request, expressed the way the frame expresses it.
///
/// A captured frame is a *request plus the publisher's state machine*. The parts
/// that belong to the request — prompt ids, its length, its positions and the
/// sampling parameters — can be rewritten; the rest (state-transfer slots, page
/// tables as the publisher allocated them, the per-launch wiring) is the
/// machine's and is kept as captured.
#[derive(Debug, Clone, Default)]
pub struct Request {
    pub token_ids: Vec<i64>,
    pub max_new_tokens: Option<i64>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
}

impl Frame {
    /// Rewrite the request-dependent writes from `req` and report how many
    /// changed. Buffers the request does not own are left exactly as captured, so
    /// re-targeting with the capture's own values is a no-op.
    ///
    /// Positions are written in the layout the publisher uses for a speculative
    /// width of three (`[0,0,0,1,1,1,…]`), and `query_lengths[0]` is the prompt
    /// length per launch.
    pub fn retarget(&mut self, req: &Request) -> Result<usize> {
        self.retarget_with_capacity(req, None)
    }

    /// Retarget, allowing the **last** prefill chunk to grow beyond what the
    /// capture happened to stage, up to `last_capacity` tokens. The capture
    /// staged a 9-token tail because the prompt ended there; a longer prompt
    /// needs that chunk staged at its graph's bucket size (256 for
    /// `prefill256`), and the scheduler buffers are far larger than a bucket
    /// (32,768 ids, 32,768 positions).
    pub fn retarget_with_capacity(
        &mut self,
        req: &Request,
        last_capacity: Option<usize>,
    ) -> Result<usize> {
        if req.token_ids.is_empty() {
            return Err(Error::Frame("retarget: empty prompt".into()));
        }
        // The prompt is *chunked* across the prefill launches: the capture stages
        // 44 tokens before `prefill128` and the remaining 9 before `prefill256`,
        // with `prefill_positions` continuing at 44. A prefill block is a launch
        // that stages a `query_lengths` greater than one; per-step blocks stage 1.
        // Collect them in launch order with their token capacities.
        // Identify the prefill blocks by the `prefill_positions` write, which
        // only a prefill launch stages and which retarget never removes, so the
        // classification survives re-running on an already-retargeted frame
        // (`query_lengths` does not: a short prompt zeroes a later block).
        // Single pass in ascending launch order via `BTreeMap`.
        let mut per_launch: std::collections::BTreeMap<usize, (bool, Option<usize>)> =
            std::collections::BTreeMap::new();
        for w in &self.writes {
            if w.data.is_none() {
                continue;
            }
            if w.buffer == "prefill_positions" {
                per_launch.entry(w.launch).or_default().0 = true;
            } else if w.buffer == "token_ids" {
                per_launch
                    .entry(w.launch)
                    .or_default()
                    .1
                    .get_or_insert(w.len / 8);
            }
        }
        let blocks: Vec<(usize, usize)> = per_launch
            .into_iter()
            .filter_map(|(launch, (has_positions, cap))| {
                if has_positions {
                    cap.map(|c| (launch, c))
                } else {
                    None
                }
            })
            .collect();
        if blocks.is_empty() {
            return Err(Error::Frame(
                "retarget: no token_ids write in the frame".into(),
            ));
        }
        let last_block = blocks.last().map(|(l, _)| *l);
        let grow_to = last_capacity.unwrap_or(0);
        let capacity: usize = blocks
            .iter()
            .map(|(l, c)| {
                if Some(*l) == last_block {
                    (*c).max(grow_to)
                } else {
                    *c
                }
            })
            .sum();
        let n = req.token_ids.len();
        if n > capacity {
            return Err(Error::Frame(format!(
                "retarget: prompt of {n} tokens exceeds the captured prefill capacity ({capacity} \
                 tokens over {} block(s)); only the captured request shape is supported",
                blocks.len()
            )));
        }

        // Distribute the prompt across the blocks, filling each in launch order.
        // A block's positions are its *global* offsets, so the second chunk
        // continues where the first stopped.
        let mut plan: Vec<(usize, usize, usize, i64)> = Vec::with_capacity(blocks.len()); // launch, cap, take, start
        let mut offset = 0usize;
        for &(launch, cap) in &blocks {
            let cap = if Some(launch) == last_block {
                cap.max(grow_to)
            } else {
                cap
            };
            let take = (n - offset).min(cap);
            plan.push((launch, cap, take, offset as i64));
            offset += take;
        }
        // The publisher samples in the last prefill chunk that actually carries
        // the tail of the prompt. Hoist once outside the write loop.
        let last_non_empty = plan
            .iter()
            .filter(|(_, _, take, _)| *take > 0)
            .map(|(l, _, _, _)| *l)
            .next_back();

        let mut changed = 0usize;
        for w in &mut self.writes {
            let mut grow_to: Option<usize> = None;
            let Some(data) = w.data.as_mut() else {
                continue;
            };
            let Ok(plan_idx) = plan.binary_search_by_key(&w.launch, |&(l, _, _, _)| l) else {
                // Admission parameters and everything else are launch-agnostic.
                continue;
            };
            let &(_, cap, take, start) = &plan[plan_idx];
            match w.buffer.as_str() {
                "token_ids" => {
                    if take > cap {
                        unreachable!("chunk exceeds its capacity");
                    }
                    let want_len = take * 8;
                    if want_len > data.len() {
                        // Grow the staged chunk: the capture only covered the
                        // tokens its own prompt needed.
                        data.resize(want_len, 0);
                        grow_to = Some(want_len);
                    }
                    let ids = &req.token_ids[start as usize..start as usize + take];
                    let mut diff = false;
                    for (chunk, &id) in data[..want_len].chunks_exact_mut(8).zip(ids) {
                        let bytes = id.to_le_bytes();
                        if chunk != bytes {
                            chunk.copy_from_slice(&bytes);
                            diff = true;
                        }
                    }
                    if diff {
                        changed += 1;
                    }
                }
                "sample_enabled" => {
                    // The publisher samples in the last prefill chunk of a
                    // request: the capture stages 0 before prefill128 and 1
                    // before prefill256. Keep that rule, but follow the chunk
                    // that actually carries the tail of the prompt.
                    if data.len() >= 4 {
                        let want: i32 = if Some(w.launch) == last_non_empty {
                            1
                        } else {
                            0
                        };
                        let v = want.to_le_bytes();
                        if data[..4] != v {
                            data[..4].copy_from_slice(&v);
                            changed += 1;
                        }
                    }
                }
                "query_lengths" => {
                    if data.len() >= 4 {
                        let v = (take as i32).to_le_bytes();
                        if data[..4] != v {
                            data[..4].copy_from_slice(&v);
                            changed += 1;
                        }
                    }
                }
                "prefill_positions" => {
                    // [0,0,0,1,1,1,…] — three lanes per position, continuing at
                    // `start` for a later chunk.
                    let want_len = take * 3 * 8;
                    if want_len > data.len() {
                        data.resize(want_len, 0);
                        grow_to = Some(want_len);
                    }
                    let mut diff = false;
                    for (chunk, i) in data[..want_len]
                        .chunks_exact_mut(24)
                        .zip(start..start + take as i64)
                    {
                        let b = i.to_le_bytes();
                        let mut expected = [0u8; 24];
                        expected[..8].copy_from_slice(&b);
                        expected[8..16].copy_from_slice(&b);
                        expected[16..24].copy_from_slice(&b);
                        if chunk != expected {
                            chunk.copy_from_slice(&expected);
                            diff = true;
                        }
                    }
                    if diff {
                        changed += 1;
                    }
                }
                "admission_parameters" => {
                    if data.len() >= 4 && data.len().is_multiple_of(4) {
                        let mut diff = false;
                        if let Some(t) = req.temperature {
                            let v = t.to_le_bytes();
                            if data[..4] != v {
                                data[..4].copy_from_slice(&v);
                                diff = true;
                            }
                        }
                        if let Some(p) = req.top_p {
                            if data.len() >= 8 {
                                let v = p.to_le_bytes();
                                if data[4..8] != v {
                                    data[4..8].copy_from_slice(&v);
                                    diff = true;
                                }
                            }
                        }
                        if diff {
                            changed += 1;
                        }
                    } else {
                        let mut vals: Vec<f32> = data
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| f32::from_le_bytes(*c))
                            .collect();
                        if let Some(t) = req.temperature {
                            vals[0] = t;
                        }
                        if let Some(p) = req.top_p {
                            if vals.len() > 1 {
                                vals[1] = p;
                            }
                        }
                        let want: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                        if *data != want {
                            *data = want;
                            changed += 1;
                        }
                    }
                }
                "admission_top_k" => {
                    if let Some(k) = req.top_k {
                        let v = k.to_le_bytes();
                        if data.len() >= 4 && data[..4] != v {
                            data[..4].copy_from_slice(&v);
                            changed += 1;
                        }
                    }
                }
                "admission_max_new_tokens" => {
                    if let Some(m) = req.max_new_tokens {
                        let v = m.to_le_bytes();
                        if data.len() >= 8 && data[..8] != v {
                            data[..8].copy_from_slice(&v);
                            changed += 1;
                        }
                    }
                }
                _ => {}
            }
            if let Some(len) = grow_to {
                if w.len < len {
                    w.len = len;
                }
            }
        }
        Ok(changed)
    }
}

/// Parse a frame log (`HtoD addr=… len=… data=…`, `GraphLaunch …`).
///
/// Only the small-write lines carry data; the capture deliberately omits writes
/// above 64 KiB, and this parser rejects rather than guesses when a line is
/// malformed.
pub fn parse(log: &str, plan: &LoadPlan, dir: &Directory) -> Result<Frame> {
    // Buffer start address = allocation VA + the buffer's offset in it.
    let mut alloc_va: HashMap<&str, u64> = HashMap::with_capacity(plan.allocations.len());
    for a in &plan.allocations {
        alloc_va.entry(a.name.as_str()).or_insert(a.va);
    }
    let mut spans: Vec<(u64, u64, &str)> = Vec::with_capacity(plan.buffers.len());
    for b in &plan.buffers {
        let (Some(dev), Some(off)) = (b.device.as_deref(), b.offset) else {
            continue;
        };
        let Some(&va) = alloc_va.get(dev) else {
            continue;
        };
        spans.push((va + off, b.capacity, b.name.as_str()));
    }
    spans.sort_by_key(|s| s.0);
    let mut prefix_max_end: Vec<u64> = Vec::with_capacity(spans.len());
    let mut max_end = 0u64;
    for &(start, cap, _) in &spans {
        max_end = max_end.max(start.saturating_add(cap));
        prefix_max_end.push(max_end);
    }

    // The manifest is the authority on what a name means; a buffer the plan
    // knows but the manifest does not would be a manifest-parsing bug.
    let declared: HashSet<&str> = dir
        .scheduler
        .as_ref()
        .map(|s| s.buffers.iter().map(|b| b.name.as_str()).collect())
        .unwrap_or_default();

    let mut frame = Frame::default();
    let mut launch = 0usize;
    for line in log.lines() {
        let line = line.trim();
        if line.starts_with("GraphLaunch") {
            launch += 1;
            let stream = line
                .split("stream=")
                .nth(1)
                .and_then(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok());
            if frame.launch_streams.len() <= launch {
                frame.launch_streams.resize(launch + 1, None);
            }
            frame.launch_streams[launch] = stream;
            continue;
        }
        // HDump[<n>] addr=0x.. len=N data=<hex>: host memory as it stood before
        // launch <n>. Not a staging write - it lands in a host mapping, not in
        // a scheduler buffer - so it bypasses span resolution entirely.
        if let Some(rest) = line.strip_prefix("HDump[") {
            let (n, rest) = rest
                .split_once(']')
                .ok_or_else(|| Error::Format(format!("bad host dump header: {line}")))?;
            let launch = n
                .trim()
                .parse::<usize>()
                .map_err(|e| Error::Format(format!("bad host dump index {n}: {e}")))?;
            let addr = field_u64(rest, "addr=")?;
            let len = field_u64(rest, "len=")? as usize;
            let hex = rest
                .split("data=")
                .nth(1)
                .ok_or_else(|| Error::Format(format!("host dump without data: {line}")))?;
            let bytes = decode_hex(hex)?;
            if bytes.len() != len {
                return Err(Error::Format(format!(
                    "host dump line length {len} but {} bytes of data",
                    bytes.len()
                )));
            }
            frame.host.push(HostStage {
                launch,
                addr,
                bytes,
            });
            continue;
        }
        let Some(rest) = line
            .strip_prefix("HtoDAsync ")
            .map(|r| (r, false))
            .or_else(|| line.strip_prefix("HtoD ").map(|r| (r, true)))
        else {
            continue;
        };
        let (rest, synchronous) = rest;
        let addr = field_u64(rest, "addr=")?;
        let len = field_u64(rest, "len=")? as usize;
        let stream = rest.split("stream=").nth(1).and_then(|t| {
            let trimmed = t.trim_start();
            let end = trimmed
                .as_bytes()
                .iter()
                .position(|&b| !(b.is_ascii_alphanumeric() || b == b'x'))
                .unwrap_or(trimmed.len());
            let tok = &trimmed[..end];
            u64::from_str_radix(tok.trim_start_matches("0x"), 16).ok()
        });
        // The capture may append ` stream=0x..` after the hex payload.
        let payload = rest
            .split("data=")
            .nth(1)
            .map(|h| h.split(" stream=").next().unwrap_or(h));
        let data = match payload {
            Some(hex) if !hex.starts_with('.') => {
                let bytes = decode_hex(hex)?;
                if bytes.len() != len {
                    return Err(Error::Format(format!(
                        "frame line length {len} but {} bytes of data",
                        bytes.len()
                    )));
                }
                Some(bytes)
            }
            _ => None,
        };

        let lo = prefix_max_end.partition_point(|&m| m <= addr);
        let hit = spans[lo..]
            .iter()
            .take_while(|(start, _, _)| *start <= addr)
            .find(|(start, cap, _)| addr < start.saturating_add(*cap));
        let Some(&(start, _, name)) = hit else {
            // Not a scheduler buffer: it may still be inside a plan allocation,
            // which is where the publisher's boot-time cache patches land.
            let in_alloc = plan
                .allocations
                .iter()
                .find(|a| a.va <= addr && addr < a.va + a.size);
            let Some(a) = in_alloc else {
                frame.unresolved.push(addr);
                frame.writes.push(FrameWrite {
                    launch,
                    buffer: format!("<unresolved@{addr:#x}>"),
                    alloc: None,
                    offset: 0,
                    data,
                    len,
                    addr,
                    synchronous,
                    stream,
                });
                continue;
            };
            frame.writes.push(FrameWrite {
                launch,
                buffer: format!("<{}@{addr:#x}>", a.name),
                alloc: Some(a.name.clone()),
                offset: addr - a.va,
                data,
                len,
                addr,
                synchronous,
                stream,
            });
            continue;
        };
        if !declared.is_empty() && !declared.contains(name) {
            return Err(Error::Format(format!(
                "{name} is in the plan but not a declared scheduler buffer"
            )));
        }
        frame.writes.push(FrameWrite {
            launch,
            buffer: name.to_owned(),
            alloc: None,
            offset: addr - start,
            data,
            len,
            addr,
            synchronous,
            stream,
        });
    }
    // A log may end mid-frame: the protocol templates keep a decode block's
    // staging even when its launch marker was trimmed. Staging belongs to the
    // block it precedes, so the count must cover the highest staged block, not
    // just the number of markers seen.
    let staged_blocks = frame.writes.iter().map(|w| w.launch + 1).max().unwrap_or(0);
    frame.launches = launch.max(staged_blocks);
    Ok(frame)
}

fn field_u64(s: &str, key: &str) -> Result<u64> {
    let start = s
        .find(key)
        .ok_or_else(|| Error::Format(format!("frame line missing {key}: {s}")))?;
    let tail = &s[start + key.len()..];
    let end = tail
        .as_bytes()
        .iter()
        .position(|&b| !(b.is_ascii_alphanumeric() || b == b'x' || b == b'X'))
        .unwrap_or(tail.len());
    let tok = &tail[..end];
    let v = tok
        .strip_prefix("0x")
        .map(|h| u64::from_str_radix(h, 16))
        .unwrap_or_else(|| tok.parse::<u64>());
    v.map_err(|_| Error::Format(format!("frame line has a non-numeric {key}: {s}")))
}

const HEX_LUT: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut b = b'0';
    while b <= b'9' {
        t[b as usize] = b - b'0';
        b += 1;
    }
    let mut b = b'a';
    while b <= b'f' {
        t[b as usize] = b - b'a' + 10;
        b += 1;
    }
    let mut b = b'A';
    while b <= b'F' {
        t[b as usize] = b - b'A' + 10;
        b += 1;
    }
    t
};

pub(crate) fn decode_hex(s: &str) -> Result<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        return Err(Error::Format("odd-length hex in frame line".into()));
    }
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    for pair in b.chunks_exact(2) {
        let hi = HEX_LUT[pair[0] as usize];
        let lo = HEX_LUT[pair[1] as usize];
        if (hi | lo) >= 16 {
            return Err(Error::Format("bad hex in frame line".into()));
        }
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Manifest;

    fn plan_and_dir() -> (LoadPlan, Directory) {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
        let dir = Manifest::parse(&raw).unwrap().directory().unwrap();
        let plan = LoadPlan::build(&dir).unwrap();
        (plan, dir)
    }

    fn fixture(name: &str) -> String {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        std::fs::read_to_string(format!("{base}/{name}")).unwrap()
    }

    /// Host windows are parsed off the same log and belong to the launch they
    /// precede; they never enter `writes`, because they are not device writes.
    #[test]
    fn host_dumps_parse_into_their_launch() {
        let (plan, dir) = plan_and_dir();
        let log = "GraphLaunch exec=0x1 nodes=15\n\
                   HDump[1] addr=0xc0 len=8 data=0001020304050607\n\
                   GraphLaunch exec=0x2 nodes=20\n\
                   HDump[2] addr=0xc8 len=4 data=deadbeef\n";
        let fr = parse(log, &plan, &dir).expect("parse");
        assert_eq!(fr.launches, 2);
        assert!(fr.writes.is_empty(), "host windows are not device writes");
        assert_eq!(fr.host.len(), 2);
        let first = fr.host_for(1);
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].addr, 0xc0);
        assert_eq!(first[0].bytes, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(fr.host_for(2)[0].bytes, vec![0xde, 0xad, 0xbe, 0xef]);
    }

    /// Streams are parsed off both the launch and the write, because they
    /// decide ordering: a copy on another stream is not visible at the boundary.
    #[test]
    fn streams_come_off_the_log() {
        let (plan, dir) = plan_and_dir();
        let log = "GraphLaunch exec=0x1 nodes=15 stream=0x10e0\n\
                   HtoDAsync addr=0x100 len=4 data=01020304 stream=0x8bd0\n\
                   HtoDAsync addr=0x100 len=4 data=01020304 stream=0x10e0\n\
                   HtoD addr=0x100 len=4 data=01020304\n";
        let fr = parse(log, &plan, &dir).expect("parse");
        assert_eq!(fr.launch_streams[1], Some(0x10e0));
        assert_eq!(fr.writes[0].stream, Some(0x8bd0));
        assert_eq!(fr.writes[1].stream, Some(0x10e0));
        assert_eq!(
            fr.writes[2].stream, None,
            "a synchronous copy has no stream"
        );
        // The hex payload must not swallow the stream suffix.
        assert_eq!(fr.writes[0].data.as_deref(), Some(&[1u8, 2, 3, 4][..]));
    }

    /// A host dump whose length disagrees with its payload is a corrupt line,
    /// not a short write: refusing is what keeps a replay from staging rubbish.
    #[test]
    fn a_truncated_host_dump_is_rejected() {
        let (plan, dir) = plan_and_dir();
        let log = "GraphLaunch exec=0x1 nodes=15\nHDump[1] addr=0xc0 len=8 data=0001\n";
        let err = parse(log, &plan, &dir).unwrap_err();
        assert!(format!("{err}").contains("host dump line length"), "{err}");
    }

    /// A capture taken with a 32 KiB dump limit carries the values the earlier
    /// 512-byte limit dropped - positions, ple scales and ple weights - so every
    /// write in the request window has data.
    #[test]
    fn the_full_capture_has_no_undumped_writes() {
        let (plan, dir) = plan_and_dir();
        let fr = parse(&fixture("frame-request-c.log"), &plan, &dir).expect("parse");
        assert!(fr.unresolved.is_empty());
        assert_eq!(fr.launches, 7);
        // The capture dumps up to 32 KiB; one `ple_scales` write (39 296 B) is
        // above that, so it is the only write without data. Everything else -
        // positions, weights, grammar masks - is present.
        let missing: Vec<&str> = fr
            .writes
            .iter()
            .filter(|w| w.data.is_none())
            .map(|w| w.buffer.as_str())
            .collect();
        assert_eq!(missing, vec!["ple_scales"]);
        // The position buffer is 1 056 B = 132 int64 for a 44-token chunk, and
        // the layout is measured: each position appears three times in a row
        // (0,0,0,1,1,1,…) - not one entry per token.
        let pos = fr.find(1, "prefill_positions").unwrap();
        let v = pos.int64s().unwrap();
        assert_eq!(v.len(), 132);
        assert_eq!(v[..6], [0, 0, 0, 1, 1, 1]);
        assert_eq!(v[129..], [43, 43, 43]);
    }

    /// Every address in the capture resolves to a declared scheduler buffer.
    /// This is the check that our scheduler table is complete.
    #[test]
    fn every_captured_write_lands_in_a_named_buffer() {
        let (plan, dir) = plan_and_dir();
        for f in ["frame-request.log", "frame-request-b.log"] {
            let fr = parse(&fixture(f), &plan, &dir).expect("parse");
            assert!(
                fr.unresolved.is_empty(),
                "{f}: unresolved addresses {:?}",
                fr.unresolved
            );
            assert!(
                fr.writes.len() > 100,
                "{f}: only {} writes",
                fr.writes.len()
            );
        }
    }

    /// The admission block is the same 20 writes, in the same order, for both
    /// captured requests - it is the protocol, not a coincidence.
    #[test]
    fn the_admission_block_is_stable_across_requests() {
        let (plan, dir) = plan_and_dir();
        let a = parse(&fixture("frame-request.log"), &plan, &dir).unwrap();
        let b = parse(&fixture("frame-request-b.log"), &plan, &dir).unwrap();
        assert_eq!(a.names(0), b.names(0));
        assert_eq!(a.block(0).len(), 20);
        let lens = |f: &Frame| f.block(0).iter().map(|w| w.len).collect::<Vec<_>>();
        assert_eq!(lens(&a), lens(&b));
    }

    /// Values that identify the request: the chunk, the sampling flag, and the
    /// submission counter.
    #[test]
    fn the_chunk_blocks_carry_the_request() {
        let (plan, dir) = plan_and_dir();
        let a = parse(&fixture("frame-request.log"), &plan, &dir).unwrap();

        let ql = |launch: usize| {
            a.find(launch, "query_lengths")
                .and_then(|w| w.int32s())
                .map(|v| v[0])
        };
        let sample = |launch: usize| {
            a.find(launch, "sample_enabled")
                .and_then(|w| w.int32s())
                .map(|v| v[0])
        };
        assert_eq!(ql(1), Some(44));
        assert_eq!(sample(1), Some(0));
        assert_eq!(ql(3), Some(9));
        assert_eq!(sample(3), Some(1));
        assert_eq!(ql(5), Some(3));
        assert_eq!(ql(6), Some(1));

        // token_ids is int64: 44 tokens = 352 B in the first chunk, 9 = 72 B.
        let toks = a.find(1, "token_ids").unwrap();
        assert_eq!(toks.len, 352);
        let v = toks.int64s().unwrap();
        assert_eq!(v.len(), 44);
        assert_eq!(v[0], 248045);
        assert_eq!(v[43], 846);
        assert_eq!(a.find(3, "token_ids").unwrap().len, 72);

        // The submission counter increments once per staged block.
        let seq = |launch: usize| {
            a.find(launch, "submission_sequence")
                .and_then(|w| w.int64s())
                .map(|v| v[0])
        };
        assert_eq!(seq(0), Some(1));
        assert_eq!(seq(1), Some(2));
        assert_eq!(seq(2), Some(3));
        assert_eq!(seq(3), Some(4));
    }

    /// The admission parameters are the sampling request, in floats.
    #[test]
    fn the_admission_parameters_are_the_sampling_request() {
        let (plan, dir) = plan_and_dir();
        let a = parse(&fixture("frame-request.log"), &plan, &dir).unwrap();
        let w = a.find(0, "admission_parameters").unwrap();
        assert_eq!(w.len, 24);
        assert_eq!(w.f32s().unwrap(), vec![0.7, 0.95, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!(
            a.find(0, "admission_top_k").unwrap().int32s().unwrap(),
            vec![20]
        );
        assert_eq!(
            a.find(0, "admission_max_new_tokens")
                .unwrap()
                .int64s()
                .unwrap(),
            vec![4]
        );
        // Two EOS ids, and the first is <|im_end|>'s neighbour rather than the
        // template marker: measured, not assumed.
        assert_eq!(
            a.find(0, "admission_eos_token_ids")
                .unwrap()
                .int64s()
                .unwrap()[..3],
            [248046, 248044, -1]
        );
        assert_eq!(
            a.find(0, "admission_eos_count").unwrap().int32s().unwrap(),
            vec![2]
        );
    }

    fn wr(launch: usize, buffer: &str, data: Vec<u8>) -> FrameWrite {
        FrameWrite {
            launch,
            buffer: buffer.to_string(),
            offset: 0,
            alloc: None,
            len: data.len(),
            data: Some(data),
            addr: 0,
            synchronous: false,
            stream: None,
        }
    }

    /// Retargeting with the capture's own values must be a no-op, and a different
    /// prompt must land in the prefill block only - the per-step `token_ids`
    /// writes carry single generated tokens and belong to the generation.
    #[test]
    /// The capture splits its 53-token prompt across two prefill launches
    /// (44 before prefill128, 9 before prefill256, positions continuing at 44).
    /// Retarget must reproduce that split, and move `sample_enabled` to whichever
    /// block ends up carrying the tail of the prompt.
    fn retarget_chunks_the_prompt_across_prefill_blocks() {
        let enc = |v: &[i64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let pos = |start: i64, n: i64| -> Vec<u8> {
            let mut p = Vec::new();
            for i in start..start + n {
                for _ in 0..3 {
                    p.extend_from_slice(&i.to_le_bytes());
                }
            }
            p
        };
        let mut f = Frame {
            writes: vec![
                wr(0, "token_ids", enc(&[1, 2, 3, 4])),
                wr(0, "query_lengths", 4i32.to_le_bytes().to_vec()),
                wr(0, "prefill_positions", pos(0, 4)),
                wr(0, "sample_enabled", 0i32.to_le_bytes().to_vec()),
                wr(2, "token_ids", enc(&[5, 6])),
                wr(2, "query_lengths", 2i32.to_le_bytes().to_vec()),
                wr(2, "prefill_positions", pos(4, 2)),
                wr(2, "sample_enabled", 1i32.to_le_bytes().to_vec()),
            ],
            ..Default::default()
        };

        // The capture's own prompt is a no-op, including which block samples.
        let same = Request {
            token_ids: vec![1, 2, 3, 4, 5, 6],
            ..Default::default()
        };
        assert_eq!(f.retarget(&same).unwrap(), 0);

        // A 3-token prompt fills block 0, empties block 1, and block 0 samples.
        let short = Request {
            token_ids: vec![9, 8, 7],
            ..Default::default()
        };
        f.retarget(&short).unwrap();
        assert_eq!(f.writes[0].int64s().unwrap(), vec![9, 8, 7, 4]); // tail stays as captured
        assert_eq!(f.writes[1].int32s().unwrap(), vec![3]);
        assert_eq!(
            f.writes[3].int32s().unwrap(),
            vec![1],
            "block 0 now samples"
        );
        assert_eq!(
            f.writes[5].int32s().unwrap(),
            vec![0],
            "block 1 has no tokens"
        );
        assert_eq!(f.writes[7].int32s().unwrap(), vec![0]);

        // A prompt that spills into the second block continues its positions.
        let long = Request {
            token_ids: vec![11, 12, 13, 14, 15],
            ..Default::default()
        };
        f.retarget(&long).unwrap();
        assert_eq!(f.writes[4].int64s().unwrap()[0], 15);
        // One token lands in block 1, at global position 4; the captured tail
        // beyond it is deliberately left alone.
        assert_eq!(f.writes[4].int64s().unwrap(), vec![15, 6]);
        assert_eq!(&f.writes[6].int64s().unwrap()[..3], &[4, 4, 4]);
        assert_eq!(
            f.writes[7].int32s().unwrap(),
            vec![1],
            "the tail block samples"
        );

        // Beyond the captured capacity is an explicit error, not a truncation.
        let too_long = Request {
            token_ids: (0..7).collect(),
            ..Default::default()
        };
        assert!(f.retarget(&too_long).is_err());
    }

    #[test]
    fn retarget_rewrites_only_the_prompt() {
        let ids: Vec<i64> = (100..112).collect();
        let mut tok = Vec::new();
        for v in &ids {
            tok.extend_from_slice(&v.to_le_bytes());
        }
        let mut pos = Vec::new();
        for i in 0..ids.len() as i64 {
            for _ in 0..3 {
                pos.extend_from_slice(&i.to_le_bytes());
            }
        }
        let qlen = (ids.len() as i32).to_le_bytes().to_vec();
        let step = 777i64.to_le_bytes().to_vec();
        let mut f = Frame {
            writes: vec![
                wr(0, "token_ids", tok.clone()),
                wr(0, "query_lengths", qlen.clone()),
                wr(0, "prefill_positions", pos.clone()),
                wr(4, "token_ids", step.clone()),
            ],
            ..Default::default()
        };

        // Same request: nothing changes.
        let same = Request {
            token_ids: ids.clone(),
            ..Default::default()
        };
        assert_eq!(f.retarget(&same).unwrap(), 0);

        // Different prompt of the same length: the prefill writes change and the
        // per-step token write does not.
        // A shorter prompt changes the ids and query_lengths. The position
        // buffer's prefix is identical (it starts at zero either way) and its
        // tail is beyond query_lengths, so those bytes are left as captured.
        let other = Request {
            token_ids: (200..210).collect(),
            ..Default::default()
        };
        assert_eq!(f.retarget(&other).unwrap(), 2);
        let got: Vec<i64> = f.writes[0].int64s().unwrap().into_iter().take(10).collect();
        assert_eq!(got, (200..210).collect::<Vec<i64>>());
        assert_eq!(f.writes[1].int32s().unwrap()[0], 10);
        assert_eq!(f.writes[3].data.as_deref(), Some(step.as_slice()));
        // Positions are three lanes per index.
        let p = f.writes[2].int64s().unwrap();
        assert_eq!(&p[..6], &[0, 0, 0, 1, 1, 1]);
    }

    #[test]
    fn frame_find_and_names_match_block_across_interleaved_launches() {
        let frame = Frame {
            writes: vec![
                wr(0, "token_ids", vec![1]),
                wr(2, "token_ids", vec![2]),
                wr(0, "query_lengths", vec![3]),
                wr(1, "sampling_params", vec![4]),
                wr(0, "request_pending_token", vec![5]),
                wr(2, "request_pending_token", vec![6]),
            ],
            launches: 3,
            ..Default::default()
        };
        for launch in 0..4 {
            let expected_names: Vec<String> = frame
                .block(launch)
                .iter()
                .map(|w| w.buffer.clone())
                .collect();
            assert_eq!(frame.names(launch), expected_names);
            for buf in [
                "token_ids",
                "query_lengths",
                "request_pending_token",
                "missing",
            ] {
                let want = frame.block(launch).into_iter().find(|w| w.buffer == buf);
                assert_eq!(frame.find(launch, buf), want);
            }
        }
    }

    #[test]
    fn retarget_with_capacity_handles_multi_chunk_growth_and_noop_parity() {
        let mut writes = Vec::new();
        for launch in [1usize, 3] {
            writes.push(wr(launch, "token_ids", vec![0u8; 4 * 8]));
            writes.push(wr(launch, "prefill_positions", vec![0u8; 4 * 3 * 8]));
            writes.push(wr(launch, "query_lengths", vec![0u8; 4]));
            writes.push(wr(launch, "sample_enabled", vec![0u8; 4]));
            writes.push(wr(launch, "admission_parameters", vec![0u8; 8]));
            writes.push(wr(launch, "admission_top_k", vec![0u8; 4]));
            writes.push(wr(launch, "admission_max_new_tokens", vec![0u8; 8]));
        }
        let mut frame = Frame {
            writes,
            launches: 4,
            ..Default::default()
        };
        let req_grow = Request {
            token_ids: (10..20).collect(), // 10 tokens: 4 in launch 1, 6 in launch 3 (grows 4 -> 6)
            max_new_tokens: Some(32),
            temperature: Some(0.5),
            top_p: Some(0.9),
            top_k: Some(16),
        };
        let changed = frame.retarget_with_capacity(&req_grow, Some(8)).unwrap();
        // 2 launches x 7 buffers = 14 writes; only launch 1's sample_enabled stays 0.
        assert_eq!(changed, 13);
        // Second call with identical request is a strict no-op (changed == 0).
        assert_eq!(frame.retarget_with_capacity(&req_grow, Some(8)).unwrap(), 0);
        // Verify grown launch-3 token_ids and positions.
        let tok3 = frame.find(3, "token_ids").unwrap();
        assert_eq!(tok3.len, 6 * 8);
        assert_eq!(tok3.int64s().unwrap(), vec![14, 15, 16, 17, 18, 19]);
        let pos3 = frame.find(3, "prefill_positions").unwrap();
        assert_eq!(pos3.len, 6 * 3 * 8);
        assert_eq!(&pos3.int64s().unwrap()[..6], &[4, 4, 4, 5, 5, 5]);
        assert_eq!(
            frame.find(1, "sample_enabled").unwrap().int32s().unwrap()[0],
            0
        );
        assert_eq!(
            frame.find(3, "sample_enabled").unwrap().int32s().unwrap()[0],
            1
        );
        assert_eq!(
            frame
                .find(1, "admission_parameters")
                .unwrap()
                .f32s()
                .unwrap(),
            vec![0.5, 0.9]
        );

        // Shrink prompt so launch 3 is empty: sample_enabled flips to launch 1.
        let req_short = Request {
            token_ids: vec![10, 11, 12],
            max_new_tokens: Some(32),
            temperature: Some(0.5),
            top_p: Some(0.9),
            top_k: Some(16),
        };
        let c_short = frame.retarget_with_capacity(&req_short, Some(8)).unwrap();
        assert!(c_short > 0);
        assert_eq!(
            frame.find(1, "sample_enabled").unwrap().int32s().unwrap()[0],
            1
        );
        assert_eq!(
            frame.find(3, "sample_enabled").unwrap().int32s().unwrap()[0],
            0
        );
        assert_eq!(
            frame.find(1, "query_lengths").unwrap().int32s().unwrap()[0],
            3
        );
        assert_eq!(
            frame.find(3, "query_lengths").unwrap().int32s().unwrap()[0],
            0
        );
    }

    #[test]
    fn launch_index_matches_linear_block_across_unsorted_and_empty_launches() {
        let mut writes = Vec::new();
        for &(launch, name, val) in &[
            (2usize, "b2_first", 10u64),
            (0, "b0_first", 20),
            (5, "b5_only", 30),
            (2, "b2_second", 40),
            (0, "b0_second", 50),
            (2, "b2_third", 60),
        ] {
            writes.push(FrameWrite {
                launch,
                buffer: name.to_string(),
                offset: val,
                alloc: None,
                data: Some(val.to_le_bytes().to_vec()),
                len: 8,
                addr: 0x1000 + val,
                synchronous: false,
                stream: None,
            });
        }
        let frame = Frame {
            writes,
            host: Vec::new(),
            launch_streams: vec![None; 4],
            launches: 4, // intentionally smaller than max write.launch (5)
            unresolved: Vec::new(),
        };
        let index = frame.launch_index();
        for k in 0..8 {
            assert_eq!(
                index.block(&frame.writes, k),
                frame.block(k),
                "launch {k} mismatch"
            );
        }
        let empty = Frame::default();
        assert!(empty.launch_index().indices(0).is_empty());
    }
}
