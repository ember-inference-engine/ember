//! The operation vocabulary.
//!
//! Flare's kernels are stripped (`module-412._f7`), but the *library they come
//! from* is not a mystery: the publisher is the author of `b12x`, now upstream
//! as `flashinfer.experimental.b12x`, and the catalog signatures line up with
//! that op list. The b12x name table is a format fact and lives in
//! [`facts`]; this module is Ember's own vocabulary logic around it.

use serde::Serialize;

mod facts;

pub use self::facts::OPS;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct Op {
    pub group: &'static str,
    pub name: &'static str,
}

impl Op {
    pub const fn new(group: &'static str, name: &'static str) -> Self {
        Op { group, name }
    }
    pub fn qualname(&self) -> &'static str {
        // Static strings only; this is a lookup helper, not a builder.
        match (self.group, self.name) {
            ("attention", "paged") => "attention.paged",
            ("attention", "dense_mla") => "attention.dense_mla",
            ("attention", "sparse_mla") => "attention.sparse_mla",
            ("attention", "compressed_sparse_mla") => "attention.compressed_sparse_mla",
            ("attention", "mla_compress") => "attention.mla_compress",
            ("attention", "dsa_indexer") => "attention.dsa_indexer",
            ("attention", "qsa") => "attention.qsa",
            ("attention", "varlen") => "attention.varlen",
            ("comm", "pcie") => "comm.pcie",
            ("comm", "roce") => "comm.roce",
            ("gemm", "bf16_gemv") => "gemm.bf16_gemv",
            ("gemm", "bf16_vocab_projection") => "gemm.bf16_vocab_projection",
            ("gemm", "blockscaled") => "gemm.blockscaled",
            ("gemm", "block_fp8_linear") => "gemm.block_fp8_linear",
            ("gemm", "bmm") => "gemm.bmm",
            ("gemm", "mxfp8_linear") => "gemm.mxfp8_linear",
            ("gemm", "tensor_fp8_linear") => "gemm.tensor_fp8_linear",
            ("gemm", "mla_query_projection") => "gemm.mla_query_projection",
            ("gemm", "trellis_linear") => "gemm.trellis_linear",
            ("gemm", "wo_projection") => "gemm.wo_projection",
            ("moe", "fused_moe") => "moe.fused_moe",
            ("moe", "ep_moe") => "moe.ep_moe",
            ("norm", "hyperconnection") => "norm.hyperconnection",
            ("norm", "mhc") => "norm.mhc",
            ("quantization", "mxfp8") => "quantization.mxfp8",
            ("quantization", "nvfp4") => "quantization.nvfp4",
            ("quantization", "mxfp6") => "quantization.mxfp6",
            ("sequence", "ple_hash") => "sequence.ple_hash",
            ("sequence", "ple_embedding") => "sequence.ple_embedding",
            ("sequence", "ple") => "sequence.ple",
            ("sequence", "engram") => "sequence.engram",
            ("sequence", "embedding") => "sequence.embedding",
            ("sequence", "gdn_decode") => "sequence.gdn_decode",
            ("sequence", "kda_prefill") => "sequence.kda_prefill",
            ("sequence", "gdn_prefill") => "sequence.gdn_prefill",
            ("sequence", "mtp_feedback") => "sequence.mtp_feedback",
            ("glue", "rmsnorm") => "glue.rmsnorm",
            ("glue", "residual_add") => "glue.residual_add",
            ("glue", "silu_mul") => "glue.silu_mul",
            ("glue", "rotary") => "glue.rotary",
            ("glue", "fill_u32") => "glue.fill_u32",
            ("glue", "copy") => "glue.copy",
            ("glue", "sampler") => "glue.sampler",
            ("glue", "embedding_gather") => "glue.embedding_gather",
            ("glue", "attention_metadata") => "glue.attention_metadata",
            _ => "unknown",
        }
    }
}

/// Operations that live in Flare's graphs but not in b12x: glue the runtime
/// emits itself. Names are ours; the semantics come from the sibling repos.
pub const GLUE_OPS: &[Op] = &[
    Op::new("glue", "rmsnorm"),
    Op::new("glue", "residual_add"),
    Op::new("glue", "silu_mul"),
    Op::new("glue", "rotary"),
    Op::new("glue", "fill_u32"),
    Op::new("glue", "copy"),
    Op::new("glue", "sampler"),
    Op::new("glue", "embedding_gather"),
    Op::new("glue", "attention_metadata"),
];

pub fn kindle_ops() -> Vec<Op> {
    OPS.to_vec()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Confidence {
    /// Proven against the artifact or the sibling repositories.
    Verified,
    /// Signature or multiplicity strongly implies it; not yet proven.
    Hypothesis,
    /// Only "it is some kernel of this family".
    Family,
    Unknown,
}

#[derive(Debug, Clone, Serialize)]
pub struct Guess {
    pub op: Option<Op>,
    pub confidence: Confidence,
    pub reason: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn the_registry_has_one_row_per_b12x_operation() {
        assert_eq!(OPS.len(), 36);
        let names: BTreeSet<&str> = OPS.iter().map(Op::qualname).collect();
        assert_eq!(names.len(), OPS.len(), "a qualified name repeats");
        assert_eq!(kindle_ops(), OPS);
    }

    #[test]
    fn every_registry_row_has_its_qualified_name() {
        for op in OPS.iter().chain(GLUE_OPS) {
            let qualified = op.qualname();
            assert_ne!(qualified, "unknown", "{} has no qualified name", op.name);
            assert_eq!(qualified, format!("{}.{}", op.group, op.name));
        }
    }

    #[test]
    fn glue_ops_are_not_in_the_signed_registry() {
        let signed: BTreeSet<&str> = OPS.iter().map(Op::qualname).collect();
        for op in GLUE_OPS {
            assert!(!signed.contains(op.qualname()), "{} is also b12x", op.name);
        }
        assert_eq!(GLUE_OPS.len(), 9);
    }
}
