//! Reference (scalar, f32) implementations of the ops.
//!
//! These are not fast and are not meant to be. They are the oracle a GPU
//! implementation is checked against, and the CPU stand-in that lets a graph be
//! interpreted at tiny shapes without a device.
//!
//! Numerics follow the same contracts the publisher's kernels publish in b12x
//! docstrings (b12x is upstream of these shapes: see `docs/04-catalog.md`).

pub mod attention;
pub mod draw;
pub mod gdn;
pub mod grammar;
pub mod logprob;
pub mod nvfp4;
pub mod quant;
pub mod tensor;

pub use grammar::{
    all_ones, allow_mask_from_ids, allows, apply_mask, masked_distribution, sample_argmax,
    sample_seeded, MaskError, MaskParams, MASK_BITS_PER_WORD,
};
pub use tensor::Matrix;
