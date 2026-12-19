//! `ember-ir` — the semantic layer.
//!
//! The publisher's graphs are address-baked CUDA launch records with stripped
//! kernel names. This crate turns them into something a human (or a Rust
//! runtime) can reason about: a census, a layer period, argument provenance,
//! and per-node operation guesses with explicit confidence.

pub mod analysis;
pub mod classify;
pub mod lower;
pub mod op;

pub use analysis::{analyze, Analysis, KernelUse, Period};
pub use classify::{role, Classifier, Role};
pub use lower::{lower, Arg, IrGraph, IrNode};
pub use op::{kindle_ops, Confidence, Guess, Op, GLUE_OPS};
