//! `ember-repro` — signed recipes, deterministic format-4 package assembly,
//! and the content-addressed store that receipts reference.
//!
//! The crate is deliberately CPU-only and has no CUDA dependency. A package
//! built here is a **format-valid v4 assembly** over the recipe's pinned
//! inputs; it is not a tensor planner. Real model packages still need
//! flarepack's plan/walks, which is why the historical-package audit in
//! `docs/reproducible-packages-2026-10-29.md` marks both receipts
//! `UNREPRODUCIBLE` with the exact missing input.

pub mod build;
pub mod recipe;
pub mod store;

pub use build::{build, repro_check, BuildInfo, PackOptions, ReproOutcome};
pub use recipe::{
    Assets, Expected, FilePin, IncludeFlags, Inputs, Model, NamedFilePin, PlanFlags, Publisher,
    Recipe, Tools, PACK_FORMAT, SCHEMA,
};
pub use store::{ContentId, Kind, Store, StoredBlob};

/// Errors from the recipe/package/store machinery.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("recipe: {0}")]
    Recipe(String),
    #[error("package: {0}")]
    Package(String),
    #[error("store: {0}")]
    Store(String),
    #[error("{0}")]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Hex(#[from] hex::FromHexError),
    #[error("{0}")]
    Core(#[from] ember_core::Error),
}
