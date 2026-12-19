//! The exporter: authoring graph blobs and executable regions.
//!
//! The sibling established the pipeline end to end on hardware
//! (`goldenstar_flare/docs/EXPORTER.md`): capture a launch → relocate its
//! pointers to package VAs → emit `[u32 len][protobuf]` records → encrypt with
//! the resource key → patch table 3 → run. The facts that cost them time and are
//! encoded here:
//!
//! * resources are aligned to **4096**, not 128 (a no-op rebuild is byte
//!   identical only with 4096);
//! * a graph row may only reference catalog ids that exist;
//! * `bind` records put the size in the *destination* submessage's sibling
//!   field 3, not inside the destination.

use ember_core::crypto;
use ember_core::graph::{encode_record_into, encoded_record_len, Bind, Edge, Node, Record, Slot};
use ember_core::manifest::Row;
use sha2::{Digest, Sha256};

pub const RESOURCE_ALIGN: u64 = 4096;

#[derive(Debug, Default)]
pub struct GraphBuilder {
    pub records: Vec<Record>,
    pub node_count: usize,
}

impl GraphBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a node; returns its index (nodes are numbered in call order).
    pub fn node(
        &mut self,
        catalog: u64,
        grid: [u64; 3],
        block: [u64; 3],
        shared: u64,
        args: Vec<Vec<u8>>,
    ) -> usize {
        let idx = self.node_count;
        self.node_count += 1;
        self.records.push(Record::Node(Node {
            catalog,
            grid,
            block,
            shared,
            args,
            slots: Vec::new(),
        }));
        idx
    }

    pub fn node_with_slots(
        &mut self,
        catalog: u64,
        grid: [u64; 3],
        block: [u64; 3],
        shared: u64,
        args: Vec<Vec<u8>>,
        slots: Vec<Slot>,
    ) -> usize {
        let idx = self.node_count;
        self.node_count += 1;
        self.records.push(Record::Node(Node {
            catalog,
            grid,
            block,
            shared,
            args,
            slots,
        }));
        idx
    }

    /// Dependency edge between two nodes (catalog-level DAG for the driver).
    pub fn edge(&mut self, from: usize, to: usize) {
        self.records.push(Record::Edge(Edge {
            from: from as u64,
            to: to as u64,
            tag: [0u8; 8],
        }));
    }

    /// Staging copy: `src[src_offset .. +size] -> dst[dst_offset ..]`.
    pub fn bind(&mut self, src: &str, src_offset: u64, dst: &str, dst_offset: u64, size: u64) {
        self.records.push(Record::Bind(Bind {
            src: src.to_string(),
            src_offset,
            dst: dst.to_string(),
            dst_offset,
            size,
        }));
    }

    /// Opaque record (fences, flags), preserved verbatim.
    pub fn meta(&mut self, raw: Vec<u8>) {
        self.records.push(Record::Meta(raw));
    }

    pub fn encode(&self) -> Vec<u8> {
        let total: usize = self.records.iter().map(|r| 4 + encoded_record_len(r)).sum();
        let mut out = Vec::with_capacity(total);
        for r in &self.records {
            let len_pos = out.len();
            out.extend_from_slice(&[0u8; 4]);
            let body_start = out.len();
            encode_record_into(r, &mut out);
            let body_len = (out.len() - body_start) as u32;
            out[len_pos..len_pos + 4].copy_from_slice(&body_len.to_le_bytes());
        }
        debug_assert_eq!(out.len(), total);
        out
    }

    /// Pad with `meta` records until the blob reaches `len` bytes, preserving
    /// the record stream property (this is how the sibling replaced a graph in
    /// place without moving every later resource).
    pub fn pad_to(&mut self, len: usize) {
        let current: usize = self.records.iter().map(|r| 4 + encoded_record_len(r)).sum();
        if current >= len {
            return;
        }
        let unit = 4 + 2; // Record::Meta([0x10, 0x00]) encodes to 2 raw bytes
        let needed = (len - current).div_ceil(unit);
        self.records.reserve(needed);
        for _ in 0..needed {
            self.records.push(Record::Meta(vec![0x10, 0x00]));
        }
    }
}

/// One authored resource, before layout.
#[derive(Debug, Clone)]
pub struct Resource {
    pub name: String,
    pub plaintext: Vec<u8>,
}

/// Lay out and encrypt a list of resources into one contiguous region.
///
/// Returns the region bytes, the table-3 rows (offset, size, plain, sha256 of
/// the **ciphertext**), and the file-table entries in the same order.
/// The packed region, its rows, and each file's (name, offset, length).
type ResourceBundle = (Vec<u8>, Vec<Row>, Vec<(String, u64, u64)>);

/// Zero-clone variant of [`pack_region`] taking borrowed `(name, plaintext)`
/// slices, pre-sizing the output region once, and encrypting + hashing disjoint
/// slices in parallel across worker threads.
pub fn pack_region_borrowed(
    resources: &[(&str, &[u8])],
    base_offset: u64,
    package_id: &[u8; 32],
    publisher_key: &[u8; 32],
    namespace: &str,
) -> ResourceBundle {
    let mut plan = Vec::with_capacity(resources.len());
    let mut region_len = 0usize;
    for &(name, plaintext) in resources {
        let pos = base_offset + region_len as u64;
        let pad = ((RESOURCE_ALIGN - pos % RESOURCE_ALIGN) % RESOURCE_ALIGN) as usize;
        let rel_start = region_len + pad;
        let offset = base_offset + rel_start as u64;
        let ct_len = crypto::encrypted_resource_len(plaintext.len());
        region_len = rel_start + ct_len;
        plan.push((name, plaintext, pad, offset, ct_len));
    }

    let mut region = vec![0u8; region_len];
    let mut files = Vec::with_capacity(plan.len());
    for &(name, _, _, offset, ct_len) in &plan {
        files.push((name.to_owned(), offset, ct_len as u64));
    }

    // Carve disjoint mutable destination slices out of `region` with zero unsafe.
    let mut slices: Vec<(&[u8], u64, &mut [u8])> = Vec::with_capacity(plan.len());
    let mut rest = region.as_mut_slice();
    for &(_, plaintext, pad, offset, ct_len) in &plan {
        let (_, after_pad) = rest.split_at_mut(pad);
        let (dst, tail) = after_pad.split_at_mut(ct_len);
        rest = tail;
        slices.push((plaintext, offset, dst));
    }

    let total_plain: usize = plan.iter().map(|p| p.1.len()).sum();
    let workers = if slices.len() > 1 && total_plain >= 64 * 1024 {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(slices.len())
            .min(8)
    } else {
        1
    };

    let rows: Vec<Row> = if workers <= 1 {
        slices
            .into_iter()
            .map(|(plaintext, offset, dst)| {
                let key = crypto::derive_resource_key(publisher_key, package_id, namespace, offset);
                crypto::encrypt_resource_into(plaintext, &key, package_id, offset, dst, true)
                    .expect("encrypt is infallible for valid keys");
                let sha: [u8; 32] = Sha256::digest(&*dst).into();
                Row {
                    offset,
                    size: dst.len() as u64,
                    plain: plaintext.len() as u64,
                    sha256: sha,
                }
            })
            .collect()
    } else {
        let per_worker = slices.len().div_ceil(workers);
        let mut all_rows: Vec<Row> = Vec::with_capacity(slices.len());
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            let mut iter = slices.into_iter();
            loop {
                let chunk: Vec<(&[u8], u64, &mut [u8])> = iter.by_ref().take(per_worker).collect();
                if chunk.is_empty() {
                    break;
                }
                handles.push(scope.spawn(move || {
                    let mut out = Vec::with_capacity(chunk.len());
                    for (plaintext, offset, dst) in chunk {
                        let key = crypto::derive_resource_key(
                            publisher_key,
                            package_id,
                            namespace,
                            offset,
                        );
                        crypto::encrypt_resource_into(
                            plaintext, &key, package_id, offset, dst, false,
                        )
                        .expect("encrypt is infallible for valid keys");
                        let sha: [u8; 32] = Sha256::digest(&*dst).into();
                        out.push(Row {
                            offset,
                            size: dst.len() as u64,
                            plain: plaintext.len() as u64,
                            sha256: sha,
                        });
                    }
                    out
                }));
            }
            for handle in handles {
                all_rows.extend(handle.join().expect("pack_region worker panicked"));
            }
        });
        all_rows
    };

    (region, rows, files)
}

pub fn pack_region(
    resources: &[Resource],
    base_offset: u64,
    package_id: &[u8; 32],
    publisher_key: &[u8; 32],
    namespace: &str,
) -> ResourceBundle {
    let borrowed: Vec<(&str, &[u8])> = resources
        .iter()
        .map(|r| (r.name.as_str(), r.plaintext.as_slice()))
        .collect();
    pack_region_borrowed(&borrowed, base_offset, package_id, publisher_key, namespace)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::Graph;

    #[test]
    fn rebuilt_graph_is_byte_identical() {
        let raw = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/graph-0-vision16384.bin"
        ))
        .unwrap();
        let g = Graph::parse(&raw).unwrap();
        let mut b = GraphBuilder::new();
        for r in &g.records {
            b.records.push(r.clone());
        }
        assert_eq!(b.encode(), raw);
    }

    #[test]
    fn authored_graph_reparses() {
        let mut b = GraphBuilder::new();
        let a = b.node(
            7,
            [1, 1, 1],
            [128, 1, 1],
            0,
            vec![1u64.to_le_bytes().to_vec()],
        );
        let c = b.node(9, [2, 1, 1], [128, 1, 1], 16, vec![]);
        b.edge(a, c);
        b.bind("device-540", 0, "device-408", 4096, 5120);
        b.meta(vec![0x10, 0x00]);
        let blob = b.encode();
        let g = Graph::parse(&blob).unwrap();
        assert_eq!(g.counts(), (2, 1, 1, 1));
    }

    #[test]
    fn region_layout_aligns_to_4k_and_reencrypts() {
        let pid = [1u8; 32];
        let pk = [2u8; 32];
        let res = vec![
            Resource {
                name: "module-0.cubin".into(),
                plaintext: vec![0x7f; 1000],
            },
            Resource {
                name: "graph-0.bin".into(),
                plaintext: vec![0x11; 5000],
            },
        ];
        let (region, rows, files) = pack_region(&res, 1_000_000, &pid, &pk, "test");
        assert_eq!(rows[0].offset % RESOURCE_ALIGN, 0);
        assert!(rows[0].offset >= 1_000_000);
        assert_eq!(rows[1].offset % RESOURCE_ALIGN, 0);
        assert_eq!(rows[0].size, 1000 + 16);
        assert_eq!(files.len(), 2);
        // Decrypt back.
        let key = crypto::derive_resource_key(&pk, &pid, "test", rows[0].offset);
        let start = (rows[0].offset - 1_000_000) as usize;
        let back = crypto::decrypt_resource(
            &region[start..start + rows[0].size as usize],
            &key,
            &pid,
            rows[0].offset,
            rows[0].plain,
        )
        .unwrap();
        assert_eq!(back, res[0].plaintext);
    }

    #[test]
    fn pad_to_reaches_target_length_with_minimal_meta_records() {
        let mut gb = GraphBuilder::new();
        gb.node(0, [1, 1, 1], [64, 1, 1], 0, vec![vec![1; 8]]);
        let base_len = gb.encode().len();
        gb.pad_to(base_len);
        assert_eq!(
            gb.encode().len(),
            base_len,
            "pad_to at current length is a no-op"
        );

        let target = base_len + 100;
        gb.pad_to(target);
        let padded = gb.encode();
        assert!(padded.len() >= target);
        assert!(
            padded.len() - target < 6,
            "overshoot must be < 1 meta record"
        );
    }

    #[test]
    fn pack_region_borrowed_and_single_pass_encode_match_serial_reference() {
        // 1. GraphBuilder::encode matches per-record encode_record byte-for-byte.
        let mut gb = GraphBuilder::new();
        let a = gb.node_with_slots(
            5,
            [2, 1, 1],
            [128, 1, 1],
            1024,
            vec![vec![1, 2, 3, 4], vec![5; 16]],
            vec![Slot {
                index: 1,
                blob: vec![0xaa, 0xbb, 0xcc],
            }],
        );
        let b = gb.node(9, [4, 2, 1], [64, 1, 1], 0, vec![]);
        gb.edge(a, b);
        gb.bind("staging", 64, "device-0", 4096, 1024);
        gb.meta(vec![0x10, 0x00]);
        let mut want_blob = Vec::new();
        for r in &gb.records {
            let body = ember_core::graph::encode_record(r);
            want_blob.extend_from_slice(&(body.len() as u32).to_le_bytes());
            want_blob.extend_from_slice(&body);
        }
        assert_eq!(gb.encode(), want_blob);

        // 2. Parallel pack_region / pack_region_borrowed matches serial encrypt_resource
        //    across empty, small, and >64 KiB resources.
        let pid = [0x12u8; 32];
        let pk = [0x34u8; 32];
        let resources: Vec<Resource> = (0..10usize)
            .map(|i| {
                let len = if i == 0 { 0 } else { 12_000 * i + (i * 37) };
                Resource {
                    name: format!("res-{i:02}.bin"),
                    plaintext: (0..len).map(|j| ((j + i * 11) & 0xff) as u8).collect(),
                }
            })
            .collect();
        let (got_region, got_rows, got_files) =
            pack_region(&resources, 12_345, &pid, &pk, "test-ns");
        let borrowed: Vec<(&str, &[u8])> = resources
            .iter()
            .map(|r| (r.name.as_str(), r.plaintext.as_slice()))
            .collect();
        let (b_region, b_rows, b_files) =
            pack_region_borrowed(&borrowed, 12_345, &pid, &pk, "test-ns");
        assert_eq!(got_region, b_region);
        assert_eq!(got_rows.len(), b_rows.len());
        assert_eq!(got_files, b_files);

        // Serial reference check
        let mut want_region = Vec::new();
        for (idx, r) in resources.iter().enumerate() {
            let pos = 12_345u64 + want_region.len() as u64;
            let pad = (RESOURCE_ALIGN - pos % RESOURCE_ALIGN) % RESOURCE_ALIGN;
            want_region.extend(std::iter::repeat_n(0u8, pad as usize));
            let offset = 12_345u64 + want_region.len() as u64;
            let key = crypto::derive_resource_key(&pk, &pid, "test-ns", offset);
            let ct = crypto::encrypt_resource(&r.plaintext, &key, &pid, offset).unwrap();
            let sha: [u8; 32] = Sha256::digest(&ct).into();
            assert_eq!(got_rows[idx].offset, offset);
            assert_eq!(got_rows[idx].size, ct.len() as u64);
            assert_eq!(got_rows[idx].plain, r.plaintext.len() as u64);
            assert_eq!(got_rows[idx].sha256, sha);
            assert_eq!(b_rows[idx].sha256, sha);
            want_region.extend_from_slice(&ct);
        }
        assert_eq!(got_region, want_region);
    }
}
