//! The payload-2 bodies as declared schema tables.
//!
//! Payload format 2 signs protobuf bodies rather than one monolithic manifest:
//! a location set, one serving contract per deployment, one body per rank, and
//! the Engram, derivation and prepared-weight catalogs a rank refers to. The
//! field numbers below are the format's contract — a producer and a reader that
//! disagree on them cannot exchange a package — so they are declared once here
//! and decoded by [`crate::wire::Message`].
//!
//! ```text
//! LocationSet { version=1, locations=2, deployment_hint=3 }
//! Location { id=1, file=2, tensor=3 }
//! PayloadSlice { payload_id=1, offset=2, nbytes=3 }
//! PayloadUse { slice=1, role=2 }
//! Engram { token_map=1, pad_token_id=2, compressed_vocabulary=3, tables=4 }
//! EngramTable { layer=1, rows=2, embedding_width=3, scale_block=4, weights=5,
//!               scales=6, hash=7, weight_buffer=8, scale_buffer=9,
//!               hash_buffer=10, ready_event=11, encoding=12,
//!               request_buffer=13, global_scale=14, shards=15,
//!               prefetch_buffer=16 }
//! EngramHash { method=1, orders=2, multipliers=3, primes=4, offsets=5 }
//! EngramShard { rank=1, first_row=2, rows=3, weights=4, scales=5 }
//! Relocation { offset=1, target=2, kind=3 }  Reference { name=1, offset=2 }
//! DerivationSet { version=1, entries=2 }
//! Derivation { target=1, operations=2 }
//! DerivationOp { copy=1, fill=2 }
//! PreparedWeightCatalog { version=1, views=2, unavailable=3 }
//! RankBody { rank=1, deployment_id=2, context=3, reservations=4,
//!            allocations=5, initializers=6, descriptors=7, resources=8,
//!            modules=9, functions=10, graphs=11, events=12, execution=14,
//!            prepared_weights=16 }
//! CudaContext { flags=1, cache=2, limits=3 }
//! CudaLimit { id=1, value=2 }
//! ServingContract { model_id=1, identity=2, model_contract=3,
//!                   max_sequence_tokens=4, prefill_chunk_size=5, pages=6,
//!                   state_rows=7, snapshots=8, page_tokens=9,
//!                   speculative_widths=11, speculative_fixed_width=12,
//!                   history_drafts=13, speculative_proposal_source=14,
//!                   max_active=16, served_names=17,
//!                   speculative_token_capacity=24 }
//! ModelContract { version=1, vocabulary=2, cache=5, graphs=6 }
//! ```
//!
//! A field the table does not declare is tolerated (protobuf forward
//! compatibility); a declared field carried in another wire shape is refused
//! at the decoded message, naming the message and field. Numbers the format
//! declares as varints stay varints: a fixed-width or length-delimited value
//! for them is a contradiction, not an alternative encoding.

use crate::wire::{Field, Schema};

use super::GraphExecution;

/// The fixed row geometry of one Engram weight encoding: `(embedding,
/// block, weight_row, scale_row)`.
///
/// `EngramTable.encoding` ids and their widths are the checkpoint format's,
/// not a choice: the staged weight plane is read at these strides. Encoding 1
/// is FP8 (256-wide rows, 32-value scale blocks, 256 + 8 weights per row);
/// encoding 2 is NVFP4 (160-wide rows, 16-value blocks, 80 + 10 per row). An
/// unknown id stages nothing.
///
/// Source: payload-2 `EngramTable.encoding` and the DeepSeek V4.1 checkpoint
/// packing (`docs/136`), Apache-2.0 format facts.
pub(crate) fn engram_encoding_geometry(encoding: u64) -> Option<(u32, u32, u64, u64)> {
    match encoding {
        1 => Some((256, 32, 256, 8)),
        2 => Some((160, 16, 80, 10)),
        _ => None,
    }
}

/// Physical target rows one execution graph covers: the graph's signed
/// `packed_token_capacity`, or the rectangular `batch * token` shape when that
/// capacity is zero. For grouped `prefill` and `terminal_prefill`, an explicit
/// capacity is the total token rows shared across lanes, not rows per lane.
/// A `mixed` graph must leave the signed capacity zero: its physical extent
/// is `prefill_capacity + (batch - 1) * token`.
///
/// Source: payload-2 `GraphDescriptor.packed_token_capacity` and the shape
/// rules in `docs/01-format.md`; a format fact (a).
pub(super) fn packed_tokens(graph: &GraphExecution) -> u64 {
    if graph.packed_token_capacity != 0 {
        return graph.packed_token_capacity;
    }
    if graph.kind == "mixed" {
        graph.prefill_capacity.saturating_add(
            graph
                .batch_capacity
                .saturating_sub(1)
                .saturating_mul(graph.token_capacity),
        )
    } else {
        graph.batch_capacity.saturating_mul(graph.token_capacity)
    }
}

// Format facts: helios/proto/core.proto at f2ca2c41, Apache-2.0.
pub(super) static S_EXTERNAL_BODY: Schema = Schema {
    name: "ExternalBody",
    fields: &[
        Field::bytes(1, "sha256"),
        Field::varint(2, "stored_nbytes"),
        Field::varint(3, "decoded_nbytes"),
    ],
};

pub(super) static S_SIGNED_DEPLOYMENT: Schema = Schema {
    name: "SignedDeployment",
    fields: &[
        Field::varint(1, "index"),
        Field::bytes(2, "body"),
        Field::bytes(3, "signature"),
        Field::message(4, "external_body", &S_EXTERNAL_BODY),
    ],
};

pub(super) static S_SIGNED_RANK: Schema = Schema {
    name: "SignedRank",
    fields: &[
        Field::varint(1, "deployment"),
        Field::varint(2, "rank"),
        Field::bytes(3, "body"),
        Field::bytes(4, "signature"),
        Field::message(5, "external_body", &S_EXTERNAL_BODY),
    ],
};

pub(super) static S_LOCATION_SET: Schema = Schema {
    name: "LocationSet",
    fields: &[
        Field::number(1, "version"),
        Field::message(2, "locations", &S_LOCATION),
        Field::bytes(3, "deployment_hint"),
    ],
};

pub(super) static S_LOCATION: Schema = Schema {
    name: "Location",
    fields: &[
        Field::bytes(1, "id"),
        Field::bytes(2, "file"),
        Field::bytes(3, "tensor"),
    ],
};

pub(super) static S_PAYLOAD_SLICE: Schema = Schema {
    name: "PayloadSlice",
    fields: &[
        Field::bytes(1, "payload_id"),
        Field::number(2, "offset"),
        Field::number(3, "nbytes"),
    ],
};

pub(super) static S_PAYLOAD_USE: Schema = Schema {
    name: "PayloadUse",
    fields: &[
        Field::message(1, "slice", &S_PAYLOAD_SLICE),
        Field::number(2, "role"),
    ],
};

pub(super) static S_ENGRAM: Schema = Schema {
    name: "Engram",
    fields: &[
        Field::packed(1, "token_map"),
        Field::number(2, "pad_token_id"),
        Field::number(3, "compressed_vocabulary"),
        Field::message(4, "tables", &S_ENGRAM_TABLE),
    ],
};

pub(super) static S_ENGRAM_TABLE: Schema = Schema {
    name: "EngramTable",
    fields: &[
        Field::number(1, "layer"),
        Field::number(2, "rows"),
        Field::number(3, "embedding_width"),
        Field::number(4, "scale_block"),
        Field::message(5, "weights", &S_PAYLOAD_USE),
        Field::message(6, "scales", &S_PAYLOAD_USE),
        Field::message(7, "hash", &S_ENGRAM_HASH),
        Field::bytes(8, "weight_buffer"),
        Field::bytes(9, "scale_buffer"),
        Field::bytes(10, "hash_buffer"),
        Field::bytes(11, "ready_event"),
        Field::number(12, "encoding"),
        Field::bytes(13, "request_buffer"),
        Field::number(14, "global_scale"),
        Field::message(15, "shards", &S_ENGRAM_SHARD),
        Field::bytes(16, "prefetch_buffer"),
    ],
};

pub(super) static S_ENGRAM_HASH: Schema = Schema {
    name: "EngramHash",
    fields: &[
        Field::number(1, "method"),
        Field::packed(2, "orders"),
        Field::packed(3, "multipliers"),
        Field::packed(4, "primes"),
        Field::packed(5, "offsets"),
    ],
};

pub(super) static S_ENGRAM_SHARD: Schema = Schema {
    name: "EngramShard",
    fields: &[
        Field::number(1, "rank"),
        Field::number(2, "first_row"),
        Field::number(3, "rows"),
        Field::message(4, "weights", &S_PAYLOAD_USE),
        Field::message(5, "scales", &S_PAYLOAD_USE),
    ],
};

pub(super) static S_RELOCATION: Schema = Schema {
    name: "Relocation",
    fields: &[
        Field::number(1, "offset"),
        Field::message(2, "target", &S_REFERENCE),
        Field::number(3, "kind"),
    ],
};

pub(super) static S_REFERENCE: Schema = Schema {
    name: "Reference",
    fields: &[Field::bytes(1, "name"), Field::number(2, "offset")],
};

pub(super) static S_DERIVATION_SET: Schema = Schema {
    name: "DerivationSet",
    fields: &[
        Field::number(1, "version"),
        Field::message(2, "entries", &S_DERIVATION),
    ],
};

pub(super) static S_DERIVATION: Schema = Schema {
    name: "Derivation",
    fields: &[
        Field::bytes(1, "target"),
        Field::message(2, "operations", &S_DERIVATION_OP),
    ],
};

pub(super) static S_DERIVATION_OP: Schema = Schema {
    name: "DerivationOp",
    fields: &[
        Field::message(1, "copy", &S_DERIVATION_COPY),
        Field::message(2, "fill", &S_DERIVATION_FILL),
    ],
};

pub(super) static S_DERIVATION_COPY: Schema = Schema {
    name: "DerivationCopy",
    fields: &[
        Field::bytes(1, "source"),
        Field::number(2, "source_offset"),
        Field::number(3, "destination_offset"),
        Field::number(4, "contiguous"),
        Field::packed(5, "extents"),
        Field::packed(6, "source_strides"),
        Field::packed(7, "destination_strides"),
    ],
};

pub(super) static S_DERIVATION_FILL: Schema = Schema {
    name: "DerivationFill",
    fields: &[
        Field::number(1, "destination_offset"),
        Field::number(2, "length"),
        Field::bytes(3, "pattern"),
    ],
};

pub(super) static S_PREPARED_WEIGHT_CATALOG: Schema = Schema {
    name: "PreparedWeightCatalog",
    fields: &[
        Field::number(1, "version"),
        Field::message(2, "views", &S_PREPARED_WEIGHT_VIEW),
        Field::bytes(3, "unavailable"),
    ],
};

pub(super) static S_COMPRESSED_PREPARED_WEIGHT_CATALOG: Schema = Schema {
    name: "CompressedPreparedWeightCatalog",
    fields: &[Field::bytes(1, "zstd"), Field::number(2, "decoded_nbytes")],
};

pub(super) static S_PREPARED_WEIGHT_VIEW: Schema = Schema {
    name: "PreparedWeightView",
    fields: &[
        Field::bytes(1, "name"),
        Field::bytes(2, "group"),
        Field::bytes(3, "dtype"),
        Field::number(4, "element_bytes"),
        Field::packed(5, "shape"),
        Field::packed(6, "stride"),
        Field::bytes(7, "layout_type"),
        Field::number(8, "allocation"),
        Field::number(9, "offset"),
        Field::number(10, "nbytes"),
        Field::message(12, "sources", &S_PREPARED_WEIGHT_SOURCE),
    ],
};

pub(super) static S_PREPARED_WEIGHT_SOURCE: Schema = Schema {
    name: "PreparedWeightSource",
    fields: &[
        Field::bytes(1, "tensor"),
        Field::message(2, "ranges", &S_PREPARED_WEIGHT_RANGE),
        Field::number(3, "concatenation_axis"),
        Field::message(4, "pieces", &S_PREPARED_WEIGHT_PIECE),
    ],
};

pub(super) static S_PREPARED_WEIGHT_RANGE: Schema = Schema {
    name: "PreparedWeightRange",
    fields: &[Field::number(1, "begin"), Field::number(2, "end")],
};

pub(super) static S_PREPARED_WEIGHT_PIECE: Schema = Schema {
    name: "PreparedWeightPiece",
    fields: &[
        Field::number(1, "source_offset"),
        Field::number(2, "destination_offset"),
        Field::number(3, "contiguous_bytes"),
        Field::packed(4, "extents"),
        Field::packed(5, "source_strides"),
        Field::packed(6, "destination_strides"),
    ],
};

pub(super) static S_PAYLOAD_DESCRIPTOR: Schema = Schema {
    name: "PayloadDescriptor",
    fields: &[Field::bytes(1, "id"), Field::number(2, "nbytes")],
};

pub(super) static S_CUDA_CONTEXT: Schema = Schema {
    name: "CudaContext",
    fields: &[
        Field::number(1, "flags"),
        Field::number(2, "cache"),
        Field::message(3, "limits", &S_CUDA_LIMIT),
    ],
};

pub(super) static S_CUDA_LIMIT: Schema = Schema {
    name: "CudaLimit",
    fields: &[Field::number(1, "id"), Field::number(2, "value")],
};

pub(super) static S_RANK_BODY: Schema = Schema {
    name: "RankBody",
    fields: &[
        Field::number(1, "rank"),
        Field::bytes(2, "deployment_id"),
        Field::message(3, "context", &S_CUDA_CONTEXT),
        Field::message(4, "reservations", &S_RESERVATION),
        Field::message(5, "allocations", &S_ALLOCATION),
        Field::message(6, "initializers", &S_INITIALIZER),
        Field::message(7, "descriptors", &S_PAYLOAD_DESCRIPTOR),
        Field::message(8, "resources", &S_EXECUTABLE_RESOURCE),
        Field::message(9, "modules", &S_MODULE),
        Field::message(10, "functions", &S_FUNCTION),
        Field::message(11, "graphs", &S_GRAPH),
        Field::bytes(12, "events"),
        Field::message(14, "execution", &S_EXECUTION),
        Field::message(16, "prepared_weights", &S_PREPARED_WEIGHT_CATALOG),
        Field::message(
            17,
            "compressed_prepared_weights",
            &S_COMPRESSED_PREPARED_WEIGHT_CATALOG,
        ),
    ],
};

pub(super) static S_RESERVATION: Schema = Schema {
    name: "Reservation",
    fields: &[Field::number(1, "base"), Field::number(2, "size")],
};

pub(super) static S_ALLOCATION: Schema = Schema {
    name: "Allocation",
    fields: &[
        Field::bytes(1, "name"),
        Field::number(2, "nbytes"),
        Field::number(3, "alignment"),
        Field::number(4, "address"),
        Field::number(5, "memory"),
        Field::message(6, "sizing", &S_SIZING),
        Field::message(7, "relocations", &S_RELOCATION),
    ],
};

pub(super) static S_SIZING: Schema = Schema {
    name: "Sizing",
    fields: &[
        Field::number(1, "capacity"),
        Field::number(2, "unit_bytes"),
        Field::number(3, "maximum"),
    ],
};

pub(super) static S_INITIALIZER: Schema = Schema {
    name: "Initializer",
    fields: &[
        Field::bytes(1, "allocation"),
        Field::number(2, "destination_offset"),
        Field::message(3, "source", &S_PAYLOAD_USE),
    ],
};

pub(super) static S_EXECUTABLE_RESOURCE: Schema = Schema {
    name: "ExecutableResource",
    fields: &[
        Field::number(1, "resource_id"),
        Field::number(2, "kind"),
        Field::message(3, "stored", &S_PAYLOAD_SLICE),
        Field::number(4, "decoded_nbytes"),
        Field::number(5, "chunk_nbytes"),
        Field::bytes(6, "chunk_sha256"),
    ],
};

pub(super) static S_MODULE: Schema = Schema {
    name: "Module",
    fields: &[
        Field::bytes(1, "name"),
        Field::number(2, "cubin"),
        Field::message(3, "globals", &S_MODULE_GLOBAL),
    ],
};

pub(super) static S_MODULE_GLOBAL: Schema = Schema {
    name: "ModuleGlobal",
    fields: &[
        Field::bytes(1, "symbol"),
        Field::number(2, "nbytes"),
        Field::message(3, "contents", &S_PAYLOAD_USE),
        Field::message(4, "relocations", &S_RELOCATION),
    ],
};

pub(super) static S_FUNCTION: Schema = Schema {
    name: "Function",
    fields: &[
        Field::bytes(1, "module"),
        Field::bytes(2, "symbol"),
        Field::packed(3, "parameter_sizes"),
        Field::message(4, "attributes", &S_FUNCTION_ATTRIBUTE),
    ],
};

pub(super) static S_FUNCTION_ATTRIBUTE: Schema = Schema {
    name: "FunctionAttribute",
    fields: &[Field::number(1, "id"), Field::number(2, "value")],
};

pub(super) static S_GRAPH: Schema = Schema {
    name: "Graph",
    fields: &[
        Field::bytes(1, "name"),
        Field::number(2, "flags"),
        Field::number(3, "resource"),
        Field::number(4, "node_count"),
        Field::number(5, "edge_count"),
    ],
};

pub(super) static S_EXECUTION: Schema = Schema {
    name: "Execution",
    fields: &[
        Field::number(1, "abi_version"),
        Field::number(2, "max_active"),
        Field::number(3, "input_frame_bytes"),
        Field::message(4, "buffers", &S_BUFFER),
        Field::message(5, "graphs", &S_GRAPH_EXECUTION),
        Field::message(6, "tuning_graphs", &S_TUNING_GRAPH),
        Field::varint(7, "completion_token_capacity"),
    ],
};

pub(super) static S_BUFFER: Schema = Schema {
    name: "Buffer",
    fields: &[
        Field::bytes(1, "name"),
        Field::number(2, "nbytes"),
        Field::bytes(3, "dtype"),
        Field::packed(4, "shape"),
        Field::packed(5, "strides"),
        Field::message(6, "reference", &S_BUFFER_REFERENCE),
    ],
};

pub(super) static S_BUFFER_REFERENCE: Schema = Schema {
    name: "BufferReference",
    fields: &[Field::bytes(1, "allocation"), Field::number(2, "offset")],
};

pub(super) static S_GRAPH_EXECUTION: Schema = Schema {
    name: "GraphExecution",
    fields: &[
        Field::bytes(1, "name"),
        Field::bytes(2, "kind"),
        Field::bytes(3, "sampling_mode"),
        Field::number(4, "batch_capacity"),
        Field::number(5, "token_capacity"),
        Field::message(6, "input_bindings", &S_INPUT_BINDING),
        Field::number(7, "draft_tokens"),
        Field::number(8, "verify_tokens"),
        Field::number(9, "draft_source"),
        Field::number(10, "speculation_enabled"),
        Field::number(11, "estimated_duration_ns"),
        Field::number(12, "prefill_capacity"),
        Field::number(13, "packed_token_capacity"),
        Field::number(14, "confidence_width"),
        Field::message(15, "tuned_bindings", &S_TUNED_BINDING),
    ],
};

pub(super) static S_INPUT_BINDING: Schema = Schema {
    name: "InputBinding",
    fields: &[
        Field::bytes(1, "buffer"),
        Field::number(2, "host_offset"),
        Field::number(3, "nbytes"),
    ],
};

pub(super) static S_TUNED_BINDING: Schema = Schema {
    name: "TunedBinding",
    fields: &[Field::bytes(1, "buffer"), Field::bytes(2, "tuning_graph")],
};

pub(super) static S_TUNING_GRAPH: Schema = Schema {
    name: "TuningGraph",
    fields: &[
        Field::bytes(1, "name"),
        Field::bytes(2, "outputs"),
        Field::bytes(3, "status_buffer"),
    ],
};

pub(super) static S_SERVING_CONTRACT: Schema = Schema {
    name: "ServingContract",
    fields: &[
        Field::bytes(1, "model_id"),
        Field::bytes(2, "identity"),
        Field::bytes(3, "model_contract"),
        Field::number(4, "max_sequence_tokens"),
        Field::number(5, "prefill_chunk_size"),
        Field::number(6, "pages"),
        Field::number(7, "state_rows"),
        Field::number(8, "snapshots"),
        Field::number(9, "page_tokens"),
        Field::packed(11, "speculative_widths"),
        Field::number(12, "speculative_fixed_width"),
        Field::number(13, "history_drafts"),
        Field::bytes(14, "speculative_proposal_source"),
        Field::number(16, "max_active"),
        Field::bytes(17, "served_names"),
        Field::number(24, "speculative_token_capacity"),
    ],
};

pub(super) static S_MODEL_CONTRACT: Schema = Schema {
    name: "ModelContract",
    fields: &[
        Field::number(1, "version"),
        Field::number(2, "vocabulary"),
        Field::message(5, "cache", &S_MODEL_CACHE),
        Field::message(6, "graphs", &S_GRAPH_CONTRACT),
    ],
};

pub(super) static S_MODEL_CACHE: Schema = Schema {
    name: "ModelCache",
    fields: &[
        Field::number(1, "page_tokens"),
        Field::message(2, "regions", &S_CACHE_REGION),
        Field::message(3, "tables", &S_CACHE_TABLE),
    ],
};

pub(super) static S_CACHE_REGION: Schema = Schema {
    name: "CacheRegion",
    fields: &[Field::message(2, "view", &S_SEMANTIC_VIEW)],
};

pub(super) static S_CACHE_TABLE: Schema = Schema {
    name: "CacheTable",
    fields: &[Field::bytes(1, "name")],
};

pub(super) static S_SEMANTIC_VIEW: Schema = Schema {
    name: "SemanticView",
    fields: &[Field::bytes(1, "name")],
};

pub(super) static S_GRAPH_CONTRACT: Schema = Schema {
    name: "GraphContract",
    fields: &[
        Field::bytes(1, "name"),
        Field::message(2, "inputs", &S_SEMANTIC_VIEW),
        Field::message(3, "state", &S_STATE_ACCESS),
        Field::message(5, "draft_cursor", &S_DRAFT_CURSOR),
        Field::packed(6, "embedding_tables"),
        Field::message(7, "pending_token", &S_SEMANTIC_VIEW),
        Field::number(8, "kind"),
        Field::message(9, "tuned_bindings", &S_TUNED_BINDING),
        Field::number(10, "terminal_prefill_min_tokens"),
    ],
};

pub(super) static S_STATE_ACCESS: Schema = Schema {
    name: "StateAccess",
    fields: &[Field::message(1, "view", &S_SEMANTIC_VIEW)],
};

pub(super) static S_DRAFT_CURSOR: Schema = Schema {
    name: "DraftCursor",
    fields: &[Field::message(1, "view", &S_SEMANTIC_VIEW)],
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pb::{put_bytes, put_tag, put_u64, put_varint};
    use crate::wire::{Message, Wire};

    fn all() -> [&'static Schema; 51] {
        [
            &S_LOCATION_SET,
            &S_LOCATION,
            &S_PAYLOAD_SLICE,
            &S_PAYLOAD_USE,
            &S_ENGRAM,
            &S_ENGRAM_TABLE,
            &S_ENGRAM_HASH,
            &S_ENGRAM_SHARD,
            &S_RELOCATION,
            &S_REFERENCE,
            &S_DERIVATION_SET,
            &S_DERIVATION,
            &S_DERIVATION_OP,
            &S_DERIVATION_COPY,
            &S_DERIVATION_FILL,
            &S_PREPARED_WEIGHT_CATALOG,
            &S_COMPRESSED_PREPARED_WEIGHT_CATALOG,
            &S_PREPARED_WEIGHT_VIEW,
            &S_PREPARED_WEIGHT_SOURCE,
            &S_PREPARED_WEIGHT_RANGE,
            &S_PREPARED_WEIGHT_PIECE,
            &S_PAYLOAD_DESCRIPTOR,
            &S_CUDA_CONTEXT,
            &S_CUDA_LIMIT,
            &S_RANK_BODY,
            &S_RESERVATION,
            &S_ALLOCATION,
            &S_SIZING,
            &S_INITIALIZER,
            &S_EXECUTABLE_RESOURCE,
            &S_MODULE,
            &S_MODULE_GLOBAL,
            &S_FUNCTION,
            &S_FUNCTION_ATTRIBUTE,
            &S_GRAPH,
            &S_EXECUTION,
            &S_BUFFER,
            &S_BUFFER_REFERENCE,
            &S_GRAPH_EXECUTION,
            &S_INPUT_BINDING,
            &S_TUNED_BINDING,
            &S_TUNING_GRAPH,
            &S_SERVING_CONTRACT,
            &S_MODEL_CONTRACT,
            &S_MODEL_CACHE,
            &S_CACHE_REGION,
            &S_CACHE_TABLE,
            &S_SEMANTIC_VIEW,
            &S_GRAPH_CONTRACT,
            &S_STATE_ACCESS,
            &S_DRAFT_CURSOR,
        ]
    }

    /// Every table declares a distinct number and name, and every nested
    /// message resolves to a table in this set.
    #[test]
    fn tables_declare_unique_fields_and_resolve_every_nested_message() {
        let known: Vec<&'static Schema> = all().to_vec();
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
                if let Some(sub) = field.sub {
                    assert!(
                        known.iter().any(|s| std::ptr::eq(*s, sub)),
                        "{} field {} points outside the declared tables",
                        schema.name,
                        field.name
                    );
                }
            }
        }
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

    /// A varint field is not a scalar field: a fixed-width number must not be
    /// silently read as the format's declared varint.
    #[test]
    fn a_declared_varint_refuses_a_fixed_width_number() {
        let mut buf = Vec::new();
        put_tag(&mut buf, 7, 5);
        buf.extend_from_slice(&8u32.to_le_bytes());
        let error = Message::decode(&buf, &S_EXECUTION).err().unwrap();
        assert!(
            error
                .to_string()
                .contains("Execution field 7 (completion_token_capacity)"),
            "{error}"
        );
    }

    /// An unknown field is data this reader does not know, not a contradiction
    /// of what it does know. Every table tolerates one.
    #[test]
    fn an_unknown_field_is_tolerated_at_every_level() {
        for schema in all() {
            let mut buf = Vec::new();
            put_tag(&mut buf, 63, 0);
            put_varint(&mut buf, 7);
            Message::decode(&buf, schema)
                .unwrap_or_else(|e| panic!("{} refused an undeclared field: {e}", schema.name));
        }
    }

    /// Every declared field decodes in the shape the table declares, including
    /// one occurrence of a nested message and the packed and unpacked scalar
    /// forms.
    #[test]
    fn every_declared_field_decodes_in_its_declared_shape() {
        for schema in all() {
            let buf = encode(schema);
            Message::decode(&buf, schema)
                .unwrap_or_else(|e| panic!("{} refused its own declared shape: {e}", schema.name));
        }
    }

    fn encode(schema: &'static Schema) -> Vec<u8> {
        let mut buf = Vec::new();
        for field in schema.fields {
            match field.wire {
                Wire::Number | Wire::Varint => put_u64(&mut buf, field.num, 1),
                Wire::Bytes => match field.sub {
                    Some(sub) => put_bytes(&mut buf, field.num, &encode(sub)),
                    None => put_bytes(&mut buf, field.num, b"x"),
                },
                Wire::Packed => put_bytes(&mut buf, field.num, &[1, 2]),
            }
        }
        buf
    }
}
