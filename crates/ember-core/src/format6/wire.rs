//! The format-6 envelope as a declared schema.
//!
//! Format 6 authenticates a package in pieces: one envelope names the package,
//! the publisher key fingerprint, three shared groups and one group per rank.
//! The field numbers below are the format's contract — a producer and a reader
//! that disagree on them cannot exchange a package — so they are declared once
//! here and decoded by [`crate::wire::Message`].
//!
//! ```text
//! ProtectedIndex { version=1, package_id=2, signer=3, groups=4, ranks=5 }
//! SignedGroup    { kind=1, body=2, signature=3 }
//! PublisherMetadata { index=1, namespace=2, official_source=3,
//!                     group_hashes=4, development=5, declared_ranks=6 }
//! RankProtection { rank=1, bundle=2, executables=3, support=4, data=5 }
//! ResourceCatalog { rows=1 }  ProtectedResource { offset=1, stored=2,
//!                     plain=3, sha256=4 }
//! StoredData { nbytes=1, sha256=2, offset=3, parts=4 }  Span { offset=1,
//!                     nbytes=2, filename=3 }
//! ```
//!
//! A field the table does not declare is tolerated (protobuf forward
//! compatibility); a declared field carried in another wire shape is refused
//! at the envelope, naming the message and field. The grammar claim that a
//! publisher may place in `PublisherMetadata.f12` is read by its own decoder
//! in `format6.rs`, not through this table.

use crate::wire::{Field, Schema};

pub(super) static PROTECTED_INDEX: Schema = Schema {
    name: "ProtectedIndex",
    fields: &[
        Field::number(1, "version"),
        Field::bytes(2, "package_id"),
        Field::bytes(3, "signer"),
        Field::message(4, "groups", &SIGNED_GROUP),
        Field::message(5, "ranks", &SIGNED_GROUP),
    ],
};

pub(super) static SIGNED_GROUP: Schema = Schema {
    name: "SignedGroup",
    fields: &[
        Field::number(1, "kind"),
        Field::bytes(2, "body"),
        Field::bytes(3, "signature"),
    ],
};

pub(super) static PUBLISHER_METADATA: Schema = Schema {
    name: "PublisherMetadata",
    fields: &[
        Field::bytes(1, "index"),
        Field::bytes(2, "namespace"),
        Field::bytes(3, "official_source"),
        Field::bytes(4, "group_hashes"),
        Field::number(5, "development"),
        Field::number(6, "declared_ranks"),
    ],
};

pub(super) static RANK_PROTECTION: Schema = Schema {
    name: "RankProtection",
    fields: &[
        Field::number(1, "rank"),
        Field::bytes(2, "bundle"),
        Field::message(3, "executables", &RESOURCE_CATALOG),
        Field::message(4, "support", &RESOURCE_CATALOG),
        Field::message(5, "data", &STORED_DATA),
    ],
};

pub(super) static RESOURCE_CATALOG: Schema = Schema {
    name: "ResourceCatalog",
    fields: &[Field::message(1, "rows", &PROTECTED_RESOURCE)],
};

pub(super) static PROTECTED_RESOURCE: Schema = Schema {
    name: "ProtectedResource",
    fields: &[
        Field::number(1, "offset"),
        Field::number(2, "stored_bytes"),
        Field::number(3, "plain_bytes"),
        Field::bytes(4, "sha256"),
    ],
};

pub(super) static STORED_DATA: Schema = Schema {
    name: "StoredData",
    fields: &[
        Field::number(1, "nbytes"),
        Field::bytes(2, "sha256"),
        Field::number(3, "offset"),
        Field::message(4, "parts", &SPAN),
    ],
};

pub(super) static SPAN: Schema = Schema {
    name: "Span",
    fields: &[
        Field::number(1, "offset"),
        Field::number(2, "nbytes"),
        Field::bytes(3, "filename"),
    ],
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pb::{put_tag, put_varint};
    use crate::wire::{Message, Wire};

    fn all() -> [&'static Schema; 8] {
        [
            &PROTECTED_INDEX,
            &SIGNED_GROUP,
            &PUBLISHER_METADATA,
            &RANK_PROTECTION,
            &RESOURCE_CATALOG,
            &PROTECTED_RESOURCE,
            &STORED_DATA,
            &SPAN,
        ]
    }

    /// One field in a shape the table does not declare must be refused by the
    /// message and field name. This is the check that a wrong rewrite cannot
    /// pass by falling back to the default value.
    #[test]
    fn every_declared_field_refuses_a_contradicting_wire_shape() {
        for schema in all() {
            for field in schema.fields {
                let wrong = match field.wire {
                    Wire::Number | Wire::Varint => 2,
                    Wire::Bytes => 0,
                    Wire::Packed => 5,
                };
                let mut buf = Vec::new();
                put_tag(&mut buf, field.num, wrong);
                match wrong {
                    0 => put_varint(&mut buf, 1),
                    5 => buf.extend_from_slice(&1u32.to_le_bytes()),
                    _ => put_varint(&mut buf, 0),
                }
                let error = Message::decode(&buf, schema).err().unwrap_or_else(|| {
                    panic!("{}.{} accepted wire type {wrong}", schema.name, field.name)
                });
                let text = error.to_string();
                assert!(text.contains(schema.name), "{text}");
                assert!(text.contains(field.name), "{text}");
            }
        }
    }

    #[test]
    fn tables_declare_unique_fields_and_resolve_every_nested_message() {
        for schema in all() {
            for (i, field) in schema.fields.iter().enumerate() {
                assert!(
                    !field.name.is_empty(),
                    "{} field {}",
                    schema.name,
                    field.num
                );
                assert_eq!(
                    schema.field(field.num).map(|f| f.name),
                    Some(field.name),
                    "{} field {} resolves ambiguously",
                    schema.name,
                    field.num
                );
                assert!(
                    !schema.fields[..i].iter().any(|f| f.num == field.num),
                    "{} declares field {} twice",
                    schema.name,
                    field.num
                );
            }
        }
    }

    #[test]
    fn an_unknown_field_is_tolerated_at_every_level() {
        for schema in all() {
            let mut buf = Vec::new();
            put_tag(&mut buf, 31, 0);
            put_varint(&mut buf, 7);
            Message::decode(&buf, schema)
                .unwrap_or_else(|e| panic!("{} refused an undeclared field: {e}", schema.name));
        }
    }
}

/// The fixed numbers of the format-6 envelope and the two records it nests.
///
/// These are format facts, not policy: a producer and a reader that disagree
/// on the envelope version, the execution ABI, the prepared model contract
/// version, the speculative graph kind, the 4 MiB stored chunk or the zstd
/// window cannot exchange a package. Source: `runtime_package/protection.rs`
/// and `runtime_package/format.rs` at `18b16e17` (Apache-2.0), and the signed
/// `ProtectedIndex`/`ModelIndex` records themselves.
pub(super) mod facts {
    /// `ProtectedIndex.version`.
    pub(in crate::format6) const VERSION: u64 = 6;
    /// `BundleIndex.execution.abi` that format 6 requires.
    pub(in crate::format6) const EXECUTION_ABI: u64 = 4;
    /// `ModelContract.version` that prepared format-6 packages carry.
    pub(in crate::format6) const MODEL_CONTRACT_VERSION: u64 = 2;
    /// `GraphDescriptor.kind` of a speculative/proposal graph.
    pub(in crate::format6) const SPECULATIVE_GRAPH_KIND: u64 = 8;
    /// `ModelIndex.version` values this reader accepts (4 primary-only, 5
    /// with companion files).
    pub(in crate::format6) const MODEL_INDEX_VERSIONS: [u64; 2] = [4, 5];
    /// The three shared group kinds, in envelope order.
    pub(in crate::format6) const PUBLISHER_GROUP: u64 = 1;
    pub(in crate::format6) const RESOURCE_GROUP: u64 = 2;
    pub(in crate::format6) const STORED_GROUP: u64 = 3;
    /// The rank-protection group kind.
    pub(in crate::format6) const RANK_GROUP: u64 = 4;
    /// The model-contract version field inside `ModelContract`.
    pub(in crate::format6) const INDEX_VERSION_FIELD: u32 = 1;
    /// `BundleIndex.execution` and its ABI field.
    pub(in crate::format6) const BUNDLE_EXECUTION: u32 = 7;
    pub(in crate::format6) const EXECUTION_ABI_FIELD: u32 = 1;
    /// Stored bytes per authenticated chunk (4 MiB).
    pub(in crate::format6) const CHUNK: u64 = 4 << 20;
    /// One resource's chunk-count bound.
    pub(in crate::format6) const MAX_CHUNKS: u64 = 1 << 20;
    /// The decoder window a stored zstd frame may ask for (`2^23`).
    pub(in crate::format6) const WINDOW_LOG: u32 = 23;

    /// `ModelIndex` field numbers. The same record is carried by format 4's
    /// section 1 and by format 6's `PublisherMetadata.index`.
    pub(in crate::format6) mod index {
        pub(in crate::format6) const VERSION: u32 = 1;
        pub(in crate::format6) const RANKS: u32 = 2;
        pub(in crate::format6) const ASSETS: u32 = 5;
        pub(in crate::format6) const SAMPLING: u32 = 7;
        pub(in crate::format6) const TOKENS: u32 = 8;
        pub(in crate::format6) const CONTRACT: u32 = 10;
        pub(in crate::format6) const GRAMMAR: u32 = 12;
    }

    /// `ServingContract`/`BaseModel` field numbers the native view reads.
    pub(in crate::format6) mod contract {
        pub(in crate::format6) const MODEL_ID: u32 = 1;
        pub(in crate::format6) const COMMIT: u32 = 2;
        pub(in crate::format6) const PLAN: u32 = 3;
        pub(in crate::format6) const MAX_CONTEXT: u32 = 4;
        pub(in crate::format6) const PREFILL_CHUNK: u32 = 5;
        pub(in crate::format6) const PAGES: u32 = 6;
        pub(in crate::format6) const SPEC: u32 = 14;
        pub(in crate::format6) const ARCH: u32 = 17;
    }
}
