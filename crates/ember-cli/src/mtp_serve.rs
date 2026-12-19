//! Serving-side MTP eligibility and per-lane round transactions.
//!
//! The captured graph performs proposal, verification and acceptance on device.
//! This module owns the host boundary around it: only a validated ABI-4 record
//! can move a lane, and only the committed `Publish` prefix can reach serving.
//! No raw record vector is a publication callback. The CUDA launch loops and
//! CPU fixtures use the same types, so a rejected draft cannot take a test-only
//! path around the transaction.

use anyhow::{bail, Context, Result};
use ember_core::completion::RecordLayout;
use ember_core::grammar::GrammarStep;
use ember_core::mtp::{self, EosPolicy, Lane, Limits, Publish, Record, SpecGraph};
use ember_core::{GraphContract, LoadPlan, Metadata, ModelContract};

use crate::mtp_cohort::{adaptive_lengths, cost_width, fixed_lengths, ValueRate};
use crate::mtp_width::{WidthChoice, WidthController, WIDTH_COST_CALIBRATION_SAMPLES};

mod cohort_defaults;
pub(crate) mod crowded;
mod depth_history;
pub(crate) mod dp_ep_split_depth;
mod lane;
mod one_lane;
mod planner;
mod policy;
pub(crate) mod sa_tail;
mod select;
mod spec;
pub(crate) mod split_depth;

pub(crate) use self::dp_ep_split_depth::DpEpSplitMidpointState;

#[rustfmt::skip]
#[cfg(test)]
mod tests;

mod dense_calibration;

#[cfg(test)]
mod acceptance_tests;

#[cfg(test)]
mod probe_tests;

#[cfg(test)]
mod cohort_tests;

#[cfg(test)]
mod sampler_tests;

#[cfg(test)]
mod unserved_graph_tests;

#[cfg(test)]
mod wide_tests;

pub(crate) use self::depth_history::{
    AcceptanceProfile, AcceptanceProfileSnapshot, MULTI_LANE_AGENT_TEXT_PRIOR,
};
pub(crate) use self::lane::*;
pub(crate) use self::one_lane::one_lane_calibration;
pub(crate) use self::planner::*;
pub(crate) use self::policy::*;
pub(crate) use self::select::{
    legacy_choice, partition_groups, DenseAlternative, LegacyChoice, SelectionCatalog,
    SelectionGroupKind, COHORT_PLAN_MIN_LANES,
};
pub(crate) use self::spec::*;

#[cfg(test)]
pub(crate) use tests::packed_device_catalog;
