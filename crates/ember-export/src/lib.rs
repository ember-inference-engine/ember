//! The exporter: authoring graph blobs and executable regions.
//!
//! The sibling established the pipeline end to end on hardware
//! capture a launch → relocate its
//! pointers to package VAs → emit `[u32 len][protobuf]` records → encrypt with
//! the resource key → patch table 3 → run. The facts that cost them time and are
//! encoded here:
//!
//! * resources are aligned to **4096**, not 128 (a no-op rebuild is byte
//!   identical only with 4096;
//! * a graph row may only reference catalog ids that exist;
//! * `bind` records put the size in the *destination* submessage's sibling
//!   field 3, not inside the destination.

use ember_core::crypto;
use ember_core::graph::{encode_record, Bind, Edge, Node, Record, Slot};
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

    /// Staging copy: `src[src_offset.. +size] -> dst[dst_offset..]`.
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
        let mut out = Vec::new();
        for r in &self.records {
            let body = encode_record(r);
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(&body);
        }
        out
    }

    /// Pad with `meta` records until the blob reaches `len` bytes, preserving
    /// the record stream property (this is how the sibling replaced a graph in
    /// place without moving every later resource).
    pub fn pad_to(&mut self, len: usize) {
        while self.encode().len() < len {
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

pub fn pack_region(
    resources: &[Resource],
    base_offset: u64,
    package_id: &[u8; 32],
    publisher_key: &[u8; 32],
    namespace: &str,
) -> ResourceBundle {
    let mut region = Vec::new();
    let mut rows = Vec::new();
    let mut files = Vec::new();
    for r in resources {
        // Align the next resource's absolute payload offset (the publisher's
        // spacing is 4096 relative to the payload, not to the region).
        let pos = base_offset + region.len() as u64;
        let pad = (RESOURCE_ALIGN - pos % RESOURCE_ALIGN) % RESOURCE_ALIGN;
        region.extend(std::iter::repeat_n(0u8, pad as usize));
        let offset = base_offset + region.len() as u64;
        let key = crypto::derive_resource_key(publisher_key, package_id, namespace, offset);
        let ct = crypto::encrypt_resource(&r.plaintext, &key, package_id, offset)
            .expect("encrypt is infallible for valid keys");
        let sha: [u8; 32] = Sha256::digest(&ct).into();
        rows.push(Row {
            offset,
            size: ct.len() as u64,
            plain: r.plaintext.len() as u64,
            sha256: sha,
        });
        files.push((r.name.clone(), offset, ct.len() as u64));
        region.extend_from_slice(&ct);
    }
    (region, rows, files)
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
}
