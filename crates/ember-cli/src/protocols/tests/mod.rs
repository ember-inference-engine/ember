//! The protocol layer tests, split by subject.
use super::*;

mod auth;

#[rustfmt::skip]
mod api_compat;
#[rustfmt::skip]
mod completions;
#[rustfmt::skip]
mod messages;
#[rustfmt::skip]
mod models;
#[rustfmt::skip]
mod ollama;
#[rustfmt::skip]
mod responses;
#[rustfmt::skip]
mod wire;
/// DeepSeek wire-compatibility tests; not skipped, so this module stays
/// rustfmt-clean.
mod deepseek;
/// Independence property tests for the envelopes, the bearer decision, SSE
/// framing and completions parsing, derived from the public schemas.
mod independence;
