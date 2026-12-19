//! Catalog → operation classification.
//!
//! Flare strips kernel names, so classification is inference. This module keeps
//! the inference *explicit*: every guess carries a confidence and the evidence
//! that produced it, and the only entries marked `Verified` are ones the sibling
//! repositories proved against the artifact (cited inline).
//!
//! This is a work queue, not an oracle. `docs/04-catalog.md` explains how to
//! close each `Hypothesis` entry.

use crate::op::{Confidence, Guess, Op};
use ember_core::{CatalogRow, Node};

/// How often a catalog row is used, which is a strong structural hint: a
/// 96-layer model uses per-layer kernels 96 (or 97 with the head) times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Used exactly once (prologue/epilogue/sampler).
    Single,
    /// Used `layers` times.
    PerLayer,
    /// Used `layers + 1` times (per layer plus the output head).
    PerLayerPlusHead,
    /// Half the layer count: one of the two layer families.
    Half,
    /// Other multiplicities.
    Other,
}

pub fn role(count: usize, layers: usize) -> Role {
    if count == 1 {
        Role::Single
    } else if layers > 0 && count == layers {
        Role::PerLayer
    } else if layers > 0 && count == layers + 1 {
        Role::PerLayerPlusHead
    } else if layers > 0 && count * 2 == layers {
        Role::Half
    } else {
        Role::Other
    }
}

pub struct Classifier {
    layers: usize,
}

impl Classifier {
    pub fn new(layers: usize) -> Self {
        Classifier { layers }
    }

    /// Classify one catalog row, given the node that used it as a sample.
    pub fn classify(
        &self,
        index: u64,
        row: Option<&CatalogRow>,
        node: &Node,
        count: usize,
    ) -> Guess {
        let (module, function, kinds) = match row {
            Some(r) => (r.module.as_str(), r.function.as_str(), r.kinds.as_slice()),
            None => ("", "", &[][..]),
        };
        let zeros: usize = kinds.iter().filter(|k| **k == 8).count();
        let descs: usize = kinds.iter().filter(|k| **k >= 128).count();
        let small: usize = kinds.iter().filter(|k| **k <= 16).count();
        let r = role(count, self.layers);

        // ---- documented, package-independent facts -------------------------
        if module == "module-0" && function == "_f205" && kinds == [4, 4, 8] {
            return Guess {
                op: Some(Op::new("glue", "fill_u32")),
                confidence: Confidence::Verified,
                reason: "module-0._f205 is a u32 fill: SASS-verified in \
                         goldenstar_flare/docs/SIBLING-F205.md, 1460 calls in the \
                         built graphs, result-identical replacement works in any order"
                    .into(),
            };
        }

        // ---- structural families -------------------------------------------
        // A tensor-map GEMM: four or more 128-byte descriptors, a 4-byte count,
        // and interleaved 1-byte flags. This is the b12x blockscaled shape.
        if descs >= 4 && kinds.contains(&1) && zeros >= 4 {
            return Guess {
                op: Some(Op::new("gemm", "blockscaled")),
                confidence: Confidence::Hypothesis,
                reason: format!(
                    "{descs} TMA descriptors + {zeros} u64 args + 1-byte flags; \
                     matches b12x blockscaled (NVFP4/MXFP8 MMA) signature. \
                     Requires disambiguation from gemm.mxfp8_linear by descriptor dtype."
                ),
            };
        }
        // Four 16-byte arguments up front read like a shape/stride struct
        // (int4), then u32 flags, then pointers: the bf16 GEMV family.
        if kinds.len() >= 7 && kinds.iter().take(4).all(|k| *k == 16) && zeros >= 3 {
            let name = if r == Role::PerLayerPlusHead {
                "bf16_vocab_projection"
            } else {
                "bf16_gemv"
            };
            return Guess {
                op: Some(Op::new("gemm", name)),
                confidence: Confidence::Hypothesis,
                reason: format!(
                    "4x16-byte leading struct + {zeros} u64 + trailing u32; \
                     grid {:?} block {:?} smem {}",
                    node.grid, node.block, node.shared
                ),
            };
        }
        // Very wide kernels (>= 40 args) that are not tensor-map based are the
        // sequence/recurrent family in b12x.
        if kinds.len() >= 40 && descs == 0 {
            return Guess {
                op: None,
                confidence: Confidence::Family,
                reason: format!(
                    "wide non-TMA signature ({} args, {small} small): b12x \
                     sequence family (gdn_decode / kda_prefill / mtp_feedback)",
                    kinds.len()
                ),
            };
        }
        if descs >= 1 {
            return Guess {
                op: None,
                confidence: Confidence::Family,
                reason: format!("{descs} descriptor argument(s); tensor-map consumer"),
            };
        }
        Guess {
            op: None,
            confidence: Confidence::Unknown,
            reason: format!(
                "catalog[{index}] {module}.{function}: {} args, kinds {:?}, role {:?}",
                kinds.len(),
                kinds,
                r
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_math() {
        assert_eq!(role(1, 96), Role::Single);
        assert_eq!(role(96, 96), Role::PerLayer);
        assert_eq!(role(97, 96), Role::PerLayerPlusHead);
        assert_eq!(role(48, 96), Role::Half);
        assert_eq!(role(12, 96), Role::Other);
    }
}
