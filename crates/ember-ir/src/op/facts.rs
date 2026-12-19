//! Format facts: the b12x operation registry.
//!
//! Every row below is a fact of the publisher's kernel vocabulary, read from
//! `flashinfer/experimental/b12x/_api.py` `_OPS` at
//! lukealonso/b12x `6627d342` (Apache License 2.0; Copyright 2025 the b12x
//! authors), read 2026-10-18. The publisher signs the kernel catalogue by
//! these names, so a reader that changes a row stops classifying the package.
//! `op.rs`'s `the_registry_has_one_row_per_b12x_operation` pins the 36 names.
//! The consuming logic (`Op`, `Op::qualname`, `kindle_ops`, `GLUE_OPS`) lives in
//! `op.rs`; `GLUE_OPS` is Ember's own and is not part of this table.

use super::Op;

/// The b12x operation registry, one row per `_OPS` entry.
pub const OPS: &[Op] = &[
    Op::new("attention", "paged"),
    Op::new("attention", "dense_mla"),
    Op::new("attention", "sparse_mla"),
    Op::new("attention", "compressed_sparse_mla"),
    Op::new("attention", "mla_compress"),
    Op::new("attention", "dsa_indexer"),
    Op::new("attention", "qsa"),
    Op::new("attention", "varlen"),
    Op::new("comm", "pcie"),
    Op::new("comm", "roce"),
    Op::new("gemm", "bf16_gemv"),
    Op::new("gemm", "bf16_vocab_projection"),
    Op::new("gemm", "blockscaled"),
    Op::new("gemm", "block_fp8_linear"),
    Op::new("gemm", "bmm"),
    Op::new("gemm", "mxfp8_linear"),
    Op::new("gemm", "tensor_fp8_linear"),
    Op::new("gemm", "mla_query_projection"),
    Op::new("gemm", "trellis_linear"),
    Op::new("gemm", "wo_projection"),
    Op::new("moe", "fused_moe"),
    Op::new("moe", "ep_moe"),
    Op::new("norm", "hyperconnection"),
    Op::new("norm", "mhc"),
    Op::new("quantization", "mxfp8"),
    Op::new("quantization", "nvfp4"),
    Op::new("quantization", "mxfp6"),
    Op::new("sequence", "ple_hash"),
    Op::new("sequence", "ple_embedding"),
    Op::new("sequence", "ple"),
    Op::new("sequence", "engram"),
    Op::new("sequence", "embedding"),
    Op::new("sequence", "gdn_decode"),
    Op::new("sequence", "kda_prefill"),
    Op::new("sequence", "gdn_prefill"),
    Op::new("sequence", "mtp_feedback"),
];
