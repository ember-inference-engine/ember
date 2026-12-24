//! The tensor-parallel width a package's preparation record declares.
//!
//! Older exports write it as `RebuildManifest.tensor_parallel` (field 6). New
//! exports no longer write `RebuildManifest`; they write a
//! `PreparationManifest` whose `parameters` (field 8) list
//! `PreparationParameter { key, scope, value }`, one of them keyed
//! `tensor_parallel` (`helios/proto/runtime_core.proto:85-148`). The loaders
//! cross-check this width against the rank sections the package signs, so a
//! package that carries only the new record must not lose the check.

use crate::pb::Msg;
use crate::{Error, Result};

/// `PreparationManifest.parameters`.
const PARAMETERS: u32 = 8;
/// The parameter key the exporter writes for the tensor-parallel width.
const TENSOR_PARALLEL_KEY: &str = "tensor_parallel";
const DP_EP_KEY: &str = "dp_ep";
const EP_DISPATCH_CODEC_KEY: &str = "ep_dispatch_codec";
const EP_COMBINE_CODEC_KEY: &str = "ep_combine_codec";
const EP_EXPERT_LAYOUT_KEY: &str = "ep_expert_layout";
const EP_PING_PONG_KEY: &str = "ep_ping_pong";
const EP_HETERO_RECV_TOKENS_KEY: &str = "ep_hetero_recv_tokens";
const EP_MAX_LOCAL_TOKENS_KEY: &str = "ep_max_local_tokens";
const EP_TBO_HETERO_RECV_TOKENS_KEY: &str = "ep_tbo_hetero_recv_tokens";
const EP_PREFILL_TBO_MIN_TOKENS_KEY: &str = "ep_prefill_tbo_min_tokens";
const DP_EP_PREFILL_TBO_KEY: &str = "dp_ep_prefill_tbo";
const DP_EP_VERIFY_TBO_KEY: &str = "dp_ep_verify_tbo";
const DP_EP_COEXEC_PREFILL_KEY: &str = "dp_ep_coexec_prefill";
const EP_COEXEC_PREFILL_MAX_TOKENS_KEY: &str = "ep_coexec_prefill_max_tokens";
const DP_EP_CP_PREFILL_KEY: &str = "dp_ep_cp_prefill";
const EP_CP_PREFILL_MAX_TOKENS_KEY: &str = "ep_cp_prefill_max_tokens";
const DP_EP_CP_GROUP_SIZES_KEY: &str = "dp_ep_cp_group_sizes";
const DP_EP_CP_ZIGZAG_KEY: &str = "dp_ep_cp_zigzag";
const DP_EP_CP_SHARDED_KV_DECODE_KEY: &str = "dp_ep_cp_sharded_kv_decode";
const DP_EP_CP_SHARDED_KV_GROUP_SIZE_KEY: &str = "dp_ep_cp_sharded_kv_group_size";
const DP_EP_CP_SHARDED_KV_CAPACITIES_KEY: &str = "dp_ep_cp_sharded_kv_capacities";
const EP_SHADOW_EXPERTS_KEY: &str = "ep_shadow_experts";
const EP_SHADOW_LAYER_EXPERTS_KEY: &str = "ep_shadow_layer_experts";
const EP_SHADOW_CSF_W13_RECORD_CAPACITY_KEY: &str = "ep_shadow_csf_w13_record_capacity";
const EP_SHADOW_CSF_W2_RECORD_CAPACITY_KEY: &str = "ep_shadow_csf_w2_record_capacity";
const EP_SHADOW_SELECTION_KEY: &str = "ep_shadow_selection";
const EP_SHADOW_PROFILE_SHA256_KEY: &str = "ep_shadow_profile_sha256";
const EP_STREAMING_BAR1_KEY: &str = "ep_streaming_bar1";
const DP_EP_NARROW_LANES_KEY: &str = "dp_ep_narrow_lanes";
const DP_EP_NARROW_MAX_FLEET_CONCURRENCY_KEY: &str = "dp_ep_narrow_max_fleet_concurrency";
/// Conservative single-strip local token ceiling when an older `--dp-ep-prefill-tbo`
/// manifest omits `ep_max_local_tokens` (two-strip prefill begins at `T >= 1024`).
const LEGACY_PREFILL_TBO_MAX_LOCAL_TOKENS: usize = 1023;
/// Conservative single-strip local token ceiling when an older `--dp-ep-verify-tbo`
/// manifest omits `ep_max_local_tokens` (two-strip verify begins at `P >= 627`).
const LEGACY_VERIFY_TBO_MAX_LOCAL_TOKENS: usize = 626;
/// `RebuildManifest.tensor_parallel`.
const REBUILD_TENSOR_PARALLEL: u32 = 6;

/// Which record a declared width came from, for the refusal text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Rebuild,
    Preparation,
}

impl Source {
    /// The record's name as a refusal names it.
    #[must_use]
    pub fn manifest(self) -> &'static str {
        match self {
            Self::Rebuild => "rebuild manifest",
            Self::Preparation => "preparation manifest",
        }
    }
}

/// The tensor-parallel width the preparation record declares: the rebuild
/// record's field when it is present and nonzero, else the preparation
/// manifest's `tensor_parallel` parameter. `None` when neither declares one.
///
/// A parameter that is not an integer, a negative one or a repeated key is a
/// typed refusal: a malformed record must not turn the cross-check off.
pub fn declared_tensor_parallel(
    rebuild: Option<Msg<'_>>,
    preparation: Option<Msg<'_>>,
) -> Result<Option<(usize, Source)>> {
    if let Some(rebuild) = rebuild {
        let tp = rebuild.u64_or(REBUILD_TENSOR_PARALLEL, 0)?;
        if tp != 0 {
            return Ok(Some((width(tp)?, Source::Rebuild)));
        }
    }
    let Some(preparation) = preparation else {
        return Ok(None);
    };
    Ok(preparation_tensor_parallel(preparation)?.map(|tp| (tp, Source::Preparation)))
}

/// The `tensor_parallel` parameter of one `PreparationManifest`.
fn preparation_tensor_parallel(preparation: Msg<'_>) -> Result<Option<usize>> {
    let mut found = None;
    for parameter in preparation.msgs(PARAMETERS)? {
        if parameter.str_or(1, "")? != TENSOR_PARALLEL_KEY {
            continue;
        }
        if found.is_some() {
            return Err(refuse("repeats the tensor_parallel parameter"));
        }
        let value = parameter
            .msg(3)?
            .ok_or_else(|| refuse("declares tensor_parallel with no value"))?;
        // `PreparationValue` is a oneof: `int_value = 2`, `uint_value = 3`.
        let tp = match (value.u64(2)?, value.u64(3)?) {
            (None, Some(tp)) => tp,
            (Some(raw), None) => {
                let signed = raw as i64;
                if signed < 0 {
                    return Err(refuse(format!("declares tensor_parallel={signed}")));
                }
                signed as u64
            }
            _ => {
                return Err(refuse(
                    "declares tensor_parallel with a value that is not one integer",
                ))
            }
        };
        found = Some(tp);
    }
    match found {
        Some(0) | None => Ok(None),
        Some(tp) => width(tp).map(Some),
    }
}

fn width(tp: u64) -> Result<usize> {
    usize::try_from(tp).map_err(|_| refuse(format!("declares tensor_parallel={tp}")))
}

/// Resolve the signed [`crate::ParallelismContract`] declared by one
/// `PreparationManifest`, defaulting cleanly to TP when `dp_ep` is absent or
/// false. Malformed or duplicate DP-EP parameters are refused fail-closed.
pub fn declared_parallelism(
    preparation: Option<Msg<'_>>,
    world_size: usize,
) -> Result<crate::ParallelismContract> {
    let Some(preparation) = preparation else {
        return Ok(crate::ParallelismContract::tp_default(world_size));
    };
    let mut dp_ep: Option<bool> = None;
    let mut ep_dispatch: Option<crate::EpCodec> = None;
    let mut ep_combine: Option<crate::EpCodec> = None;
    let mut ep_layout: Option<crate::EpExpertLayout> = None;
    let mut ep_ping_pong: Option<bool> = None;
    let mut ep_hetero_recv_tokens: Option<usize> = None;
    let mut ep_max_local_tokens: Option<usize> = None;
    let mut ep_tbo_hetero_recv_tokens: Option<usize> = None;
    let mut ep_prefill_tbo_min_tokens: Option<usize> = None;
    let mut dp_ep_prefill_tbo: Option<bool> = None;
    let mut dp_ep_verify_tbo: Option<bool> = None;
    let mut dp_ep_coexec_prefill: Option<bool> = None;
    let mut ep_coexec_prefill_max_tokens: Option<usize> = None;
    let mut dp_ep_cp_prefill: Option<bool> = None;
    let mut ep_cp_prefill_max_tokens: Option<usize> = None;
    let mut dp_ep_cp_group_sizes: Option<Vec<usize>> = None;
    let mut dp_ep_cp_zigzag: Option<bool> = None;
    let mut dp_ep_cp_sharded_kv_decode: Option<bool> = None;
    let mut dp_ep_cp_sharded_kv_group_size: Option<usize> = None;
    let mut dp_ep_cp_sharded_kv_capacities: Option<Vec<usize>> = None;
    let mut ep_shadow_experts: Option<usize> = None;
    let mut ep_shadow_layer_experts = None;
    let mut ep_shadow_csf_w13_record_capacity: Option<[u32; 40]> = None;
    let mut ep_shadow_csf_w2_record_capacity: Option<[u32; 40]> = None;
    let mut ep_shadow_selection: Option<crate::EpShadowSelection> = None;
    let mut ep_shadow_profile_sha256: Option<[u8; 32]> = None;
    let mut ep_streaming_bar1: Option<bool> = None;
    let mut dp_ep_narrow_lanes: Option<usize> = None;
    let mut dp_ep_narrow_max_fleet_concurrency: Option<usize> = None;

    for parameter in preparation.msgs(PARAMETERS)? {
        let key = parameter.str_or(1, "")?;
        match key.as_str() {
            DP_EP_KEY => {
                if dp_ep.is_some() {
                    return Err(refuse("repeats the dp_ep parameter"));
                }
                dp_ep = Some(parse_bool_param(&parameter, DP_EP_KEY)?);
            }
            EP_PING_PONG_KEY => {
                if ep_ping_pong.is_some() {
                    return Err(refuse("repeats the ep_ping_pong parameter"));
                }
                ep_ping_pong = Some(parse_bool_param(&parameter, EP_PING_PONG_KEY)?);
            }
            DP_EP_PREFILL_TBO_KEY => {
                if dp_ep_prefill_tbo.is_some() {
                    return Err(refuse("repeats the dp_ep_prefill_tbo parameter"));
                }
                dp_ep_prefill_tbo = Some(parse_bool_param(&parameter, DP_EP_PREFILL_TBO_KEY)?);
            }
            DP_EP_COEXEC_PREFILL_KEY => {
                if dp_ep_coexec_prefill.is_some() {
                    return Err(refuse("repeats the dp_ep_coexec_prefill parameter"));
                }
                dp_ep_coexec_prefill =
                    Some(parse_bool_param(&parameter, DP_EP_COEXEC_PREFILL_KEY)?);
            }
            EP_COEXEC_PREFILL_MAX_TOKENS_KEY => {
                if ep_coexec_prefill_max_tokens.is_some() {
                    return Err(refuse("repeats the ep_coexec_prefill_max_tokens parameter"));
                }
                ep_coexec_prefill_max_tokens = Some(parse_usize_param(
                    &parameter,
                    EP_COEXEC_PREFILL_MAX_TOKENS_KEY,
                )?);
            }
            DP_EP_CP_PREFILL_KEY => {
                if dp_ep_cp_prefill.is_some() {
                    return Err(refuse("repeats the dp_ep_cp_prefill parameter"));
                }
                dp_ep_cp_prefill = Some(parse_bool_param(&parameter, DP_EP_CP_PREFILL_KEY)?);
            }
            EP_CP_PREFILL_MAX_TOKENS_KEY => {
                if ep_cp_prefill_max_tokens.is_some() {
                    return Err(refuse("repeats the ep_cp_prefill_max_tokens parameter"));
                }
                ep_cp_prefill_max_tokens =
                    Some(parse_usize_param(&parameter, EP_CP_PREFILL_MAX_TOKENS_KEY)?);
            }
            DP_EP_CP_GROUP_SIZES_KEY => {
                if dp_ep_cp_group_sizes.is_some() {
                    return Err(refuse("repeats the dp_ep_cp_group_sizes parameter"));
                }
                dp_ep_cp_group_sizes = Some(parse_usize_list_param(
                    &parameter,
                    DP_EP_CP_GROUP_SIZES_KEY,
                )?);
            }
            DP_EP_CP_ZIGZAG_KEY => {
                if dp_ep_cp_zigzag.is_some() {
                    return Err(refuse("repeats the dp_ep_cp_zigzag parameter"));
                }
                dp_ep_cp_zigzag = Some(parse_bool_param(&parameter, DP_EP_CP_ZIGZAG_KEY)?);
            }
            DP_EP_CP_SHARDED_KV_DECODE_KEY => {
                if dp_ep_cp_sharded_kv_decode.is_some() {
                    return Err(refuse("repeats the dp_ep_cp_sharded_kv_decode parameter"));
                }
                dp_ep_cp_sharded_kv_decode = Some(parse_bool_param(
                    &parameter,
                    DP_EP_CP_SHARDED_KV_DECODE_KEY,
                )?);
            }
            DP_EP_CP_SHARDED_KV_GROUP_SIZE_KEY => {
                if dp_ep_cp_sharded_kv_group_size.is_some() {
                    return Err(refuse(
                        "repeats the dp_ep_cp_sharded_kv_group_size parameter",
                    ));
                }
                dp_ep_cp_sharded_kv_group_size = Some(parse_usize_param(
                    &parameter,
                    DP_EP_CP_SHARDED_KV_GROUP_SIZE_KEY,
                )?);
            }
            DP_EP_CP_SHARDED_KV_CAPACITIES_KEY => {
                if dp_ep_cp_sharded_kv_capacities.is_some() {
                    return Err(refuse(
                        "repeats the dp_ep_cp_sharded_kv_capacities parameter",
                    ));
                }
                dp_ep_cp_sharded_kv_capacities = Some(parse_usize_list_param(
                    &parameter,
                    DP_EP_CP_SHARDED_KV_CAPACITIES_KEY,
                )?);
            }
            EP_SHADOW_EXPERTS_KEY => {
                if ep_shadow_experts.is_some() {
                    return Err(refuse("repeats the ep_shadow_experts parameter"));
                }
                ep_shadow_experts = Some(parse_usize_param(&parameter, EP_SHADOW_EXPERTS_KEY)?);
            }
            EP_SHADOW_LAYER_EXPERTS_KEY => {
                if ep_shadow_layer_experts.is_some() {
                    return Err(refuse("repeats the ep_shadow_layer_experts parameter"));
                }
                ep_shadow_layer_experts = Some(parse_shadow_layers(&parameter)?);
            }
            EP_SHADOW_CSF_W13_RECORD_CAPACITY_KEY => {
                if ep_shadow_csf_w13_record_capacity.is_some() {
                    return Err(refuse(
                        "repeats the ep_shadow_csf_w13_record_capacity parameter",
                    ));
                }
                ep_shadow_csf_w13_record_capacity = Some(parse_shadow_csf_capacities(
                    &parameter,
                    EP_SHADOW_CSF_W13_RECORD_CAPACITY_KEY,
                )?);
            }
            EP_SHADOW_CSF_W2_RECORD_CAPACITY_KEY => {
                if ep_shadow_csf_w2_record_capacity.is_some() {
                    return Err(refuse(
                        "repeats the ep_shadow_csf_w2_record_capacity parameter",
                    ));
                }
                ep_shadow_csf_w2_record_capacity = Some(parse_shadow_csf_capacities(
                    &parameter,
                    EP_SHADOW_CSF_W2_RECORD_CAPACITY_KEY,
                )?);
            }
            EP_SHADOW_SELECTION_KEY => {
                if ep_shadow_selection.is_some() {
                    return Err(refuse("repeats the ep_shadow_selection parameter"));
                }
                let raw = parse_str_param(&parameter, EP_SHADOW_SELECTION_KEY)?;
                ep_shadow_selection = Some(crate::EpShadowSelection::parse(&raw)?);
            }
            EP_SHADOW_PROFILE_SHA256_KEY => {
                if ep_shadow_profile_sha256.is_some() {
                    return Err(refuse("repeats the ep_shadow_profile_sha256 parameter"));
                }
                let raw = parse_str_param(&parameter, EP_SHADOW_PROFILE_SHA256_KEY)?;
                ep_shadow_profile_sha256 =
                    Some(crate::EpShadowContract::parse_profile_sha256(&raw)?);
            }
            EP_STREAMING_BAR1_KEY => {
                if ep_streaming_bar1.is_some() {
                    return Err(refuse("repeats the ep_streaming_bar1 parameter"));
                }
                ep_streaming_bar1 = Some(parse_bool_param(&parameter, EP_STREAMING_BAR1_KEY)?);
            }
            DP_EP_VERIFY_TBO_KEY => {
                if dp_ep_verify_tbo.is_some() {
                    return Err(refuse("repeats the dp_ep_verify_tbo parameter"));
                }
                dp_ep_verify_tbo = Some(parse_bool_param(&parameter, DP_EP_VERIFY_TBO_KEY)?);
            }
            EP_DISPATCH_CODEC_KEY => {
                if ep_dispatch.is_some() {
                    return Err(refuse("repeats the ep_dispatch_codec parameter"));
                }
                let raw = parse_str_param(&parameter, EP_DISPATCH_CODEC_KEY)?;
                ep_dispatch = Some(crate::EpCodec::parse(&raw)?);
            }
            EP_COMBINE_CODEC_KEY => {
                if ep_combine.is_some() {
                    return Err(refuse("repeats the ep_combine_codec parameter"));
                }
                let raw = parse_str_param(&parameter, EP_COMBINE_CODEC_KEY)?;
                ep_combine = Some(crate::EpCodec::parse(&raw)?);
            }
            EP_EXPERT_LAYOUT_KEY => {
                if ep_layout.is_some() {
                    return Err(refuse("repeats the ep_expert_layout parameter"));
                }
                let raw = parse_str_param(&parameter, EP_EXPERT_LAYOUT_KEY)?;
                ep_layout = Some(crate::EpExpertLayout::parse(&raw)?);
            }
            EP_HETERO_RECV_TOKENS_KEY => {
                if ep_hetero_recv_tokens.is_some() {
                    return Err(refuse("repeats the ep_hetero_recv_tokens parameter"));
                }
                ep_hetero_recv_tokens =
                    Some(parse_usize_param(&parameter, EP_HETERO_RECV_TOKENS_KEY)?);
            }
            EP_MAX_LOCAL_TOKENS_KEY => {
                if ep_max_local_tokens.is_some() {
                    return Err(refuse("repeats the ep_max_local_tokens parameter"));
                }
                ep_max_local_tokens = Some(parse_usize_param(&parameter, EP_MAX_LOCAL_TOKENS_KEY)?);
            }
            EP_TBO_HETERO_RECV_TOKENS_KEY => {
                if ep_tbo_hetero_recv_tokens.is_some() {
                    return Err(refuse("repeats the ep_tbo_hetero_recv_tokens parameter"));
                }
                ep_tbo_hetero_recv_tokens = Some(parse_usize_param(
                    &parameter,
                    EP_TBO_HETERO_RECV_TOKENS_KEY,
                )?);
            }
            EP_PREFILL_TBO_MIN_TOKENS_KEY => {
                if ep_prefill_tbo_min_tokens.is_some() {
                    return Err(refuse("repeats the ep_prefill_tbo_min_tokens parameter"));
                }
                ep_prefill_tbo_min_tokens = Some(parse_usize_param(
                    &parameter,
                    EP_PREFILL_TBO_MIN_TOKENS_KEY,
                )?);
            }
            DP_EP_NARROW_LANES_KEY => {
                if dp_ep_narrow_lanes.is_some() {
                    return Err(refuse("repeats the dp_ep_narrow_lanes parameter"));
                }
                dp_ep_narrow_lanes = Some(parse_usize_param(&parameter, DP_EP_NARROW_LANES_KEY)?);
            }
            DP_EP_NARROW_MAX_FLEET_CONCURRENCY_KEY => {
                if dp_ep_narrow_max_fleet_concurrency.is_some() {
                    return Err(refuse(format!(
                        "repeats the {DP_EP_NARROW_MAX_FLEET_CONCURRENCY_KEY} parameter"
                    )));
                }
                dp_ep_narrow_max_fleet_concurrency = Some(parse_usize_param(
                    &parameter,
                    DP_EP_NARROW_MAX_FLEET_CONCURRENCY_KEY,
                )?);
            }
            _ => {}
        }
    }

    if !dp_ep.unwrap_or(false) {
        if ep_ping_pong == Some(true) {
            return Err(refuse("declares ep_ping_pong=true without dp_ep=true"));
        }
        if dp_ep_prefill_tbo == Some(true) {
            return Err(refuse("declares dp_ep_prefill_tbo=true without dp_ep=true"));
        }
        if dp_ep_verify_tbo == Some(true) {
            return Err(refuse("declares dp_ep_verify_tbo=true without dp_ep=true"));
        }
        if ep_hetero_recv_tokens.unwrap_or(0) > 0 {
            return Err(refuse(
                "declares ep_hetero_recv_tokens>0 without dp_ep=true",
            ));
        }
        if ep_max_local_tokens.unwrap_or(0) > 0 {
            return Err(refuse("declares ep_max_local_tokens>0 without dp_ep=true"));
        }
        if ep_tbo_hetero_recv_tokens.unwrap_or(0) > 0 {
            return Err(refuse(
                "declares ep_tbo_hetero_recv_tokens>0 without dp_ep=true",
            ));
        }
        if ep_prefill_tbo_min_tokens.unwrap_or(0) > 0 {
            return Err(refuse(
                "declares ep_prefill_tbo_min_tokens>0 without dp_ep=true",
            ));
        }
        if dp_ep_coexec_prefill == Some(true) {
            return Err(refuse(
                "declares dp_ep_coexec_prefill=true without dp_ep=true",
            ));
        }
        if ep_coexec_prefill_max_tokens.unwrap_or(0) > 0 {
            return Err(refuse(
                "declares ep_coexec_prefill_max_tokens>0 without dp_ep=true",
            ));
        }
        if dp_ep_cp_prefill == Some(true) {
            return Err(refuse("declares dp_ep_cp_prefill=true without dp_ep=true"));
        }
        if ep_cp_prefill_max_tokens.unwrap_or(0) > 0 {
            return Err(refuse(
                "declares ep_cp_prefill_max_tokens>0 without dp_ep=true",
            ));
        }
        if dp_ep_cp_group_sizes.as_ref().is_some_and(|v| !v.is_empty()) {
            return Err(refuse("declares dp_ep_cp_group_sizes without dp_ep=true"));
        }
        if dp_ep_cp_zigzag.is_some() {
            return Err(refuse("declares dp_ep_cp_zigzag without dp_ep=true"));
        }
        if dp_ep_cp_sharded_kv_decode == Some(true) {
            return Err(refuse(
                "declares dp_ep_cp_sharded_kv_decode=true without dp_ep=true",
            ));
        }
        if dp_ep_cp_sharded_kv_group_size.unwrap_or(0) > 0 {
            return Err(refuse(
                "declares dp_ep_cp_sharded_kv_group_size>0 without dp_ep=true",
            ));
        }
        if dp_ep_cp_sharded_kv_capacities
            .as_ref()
            .is_some_and(|v| !v.is_empty())
        {
            return Err(refuse(
                "declares dp_ep_cp_sharded_kv_capacities without dp_ep=true",
            ));
        }
        if ep_shadow_layer_experts.is_some() {
            return Err(refuse(
                "declares ep_shadow_layer_experts without dp_ep=true",
            ));
        }
        if ep_shadow_csf_w13_record_capacity.is_some() || ep_shadow_csf_w2_record_capacity.is_some()
        {
            return Err(refuse(
                "declares ep_shadow_csf record capacities without dp_ep=true",
            ));
        }
        if ep_shadow_experts.unwrap_or(0) > 0 {
            return Err(refuse("declares ep_shadow_experts>0 without dp_ep=true"));
        }
        if ep_shadow_selection.is_some() {
            return Err(refuse("declares ep_shadow_selection without dp_ep=true"));
        }
        if ep_shadow_profile_sha256.is_some() {
            return Err(refuse(
                "declares ep_shadow_profile_sha256 without dp_ep=true",
            ));
        }
        if ep_streaming_bar1 == Some(true) {
            return Err(refuse("declares ep_streaming_bar1=true without dp_ep=true"));
        }
        if dp_ep_narrow_lanes.unwrap_or(0) > 0
            || dp_ep_narrow_max_fleet_concurrency.unwrap_or(0) > 0
        {
            return Err(refuse("declares a narrow-mode bound>0 without dp_ep=true"));
        }
        return Ok(crate::ParallelismContract::tp_default(world_size));
    }

    let contract = crate::ParallelismContract::dp_ep(
        world_size,
        ep_dispatch.unwrap_or(crate::EpCodec::Mxfp8),
        ep_combine.unwrap_or(crate::EpCodec::Mxfp8),
        ep_layout.unwrap_or(crate::EpExpertLayout::Interleaved),
        ep_ping_pong.unwrap_or(false),
    )?;
    let narrow_lanes = match (dp_ep_narrow_lanes, dp_ep_narrow_max_fleet_concurrency) {
        (Some(legacy), Some(fleet)) if legacy != fleet => {
            return Err(refuse(format!(
                "declares conflicting {DP_EP_NARROW_LANES_KEY}={legacy} and \
                 {DP_EP_NARROW_MAX_FLEET_CONCURRENCY_KEY}={fleet}"
            )));
        }
        (Some(legacy), Some(_)) | (Some(legacy), None) => legacy,
        (None, Some(fleet)) => fleet,
        (None, None) => 0,
    };
    let resolved_tbo_min = ep_prefill_tbo_min_tokens.unwrap_or(0);
    let mut resolved_max_local = match ep_max_local_tokens {
        Some(v) if v > 0 => v,
        _ => {
            let mut clamped: Option<usize> = None;
            if dp_ep_prefill_tbo == Some(true) {
                let bound = if resolved_tbo_min > 0 {
                    resolved_tbo_min.saturating_sub(1)
                } else {
                    LEGACY_PREFILL_TBO_MAX_LOCAL_TOKENS
                };
                clamped = Some(clamped.map_or(bound, |cur| cur.min(bound)));
            }
            if dp_ep_verify_tbo == Some(true) {
                clamped = Some(clamped.map_or(LEGACY_VERIFY_TBO_MAX_LOCAL_TOKENS, |cur| {
                    cur.min(LEGACY_VERIFY_TBO_MAX_LOCAL_TOKENS)
                }));
            }
            clamped.unwrap_or(0)
        }
    };
    // When legacy boolean `dp_ep_prefill_tbo=true` is declared without an
    // explicit `ep_prefill_tbo_min_tokens`, clamp any explicit
    // `ep_max_local_tokens` to the engine's legacy single-strip ceiling so
    // scheduler and engine strip counts cannot disagree.
    if dp_ep_prefill_tbo == Some(true) && resolved_tbo_min == 0 && resolved_max_local > 0 {
        resolved_max_local = resolved_max_local.min(LEGACY_PREFILL_TBO_MAX_LOCAL_TOKENS);
    }
    // Likewise, `dp_ep_verify_tbo=true` always caps the single-strip verify
    // threshold at `LEGACY_VERIFY_TBO_MAX_LOCAL_TOKENS` (matching
    // `recipe.py::effective_ep_max_local_tokens`), even when an explicit
    // `ep_max_local_tokens` (e.g. `1023` from a combined prefill+verify TBO
    // manifest) is present.
    if dp_ep_verify_tbo == Some(true) && resolved_max_local > 0 {
        resolved_max_local = resolved_max_local.min(LEGACY_VERIFY_TBO_MAX_LOCAL_TOKENS);
    }
    let hetero_recv = ep_hetero_recv_tokens.unwrap_or(0);
    let resolved_coexec_max = match (dp_ep_coexec_prefill, ep_coexec_prefill_max_tokens) {
        (Some(false), Some(v)) if v > 0 => {
            return Err(refuse(
                "declares ep_coexec_prefill_max_tokens>0 while dp_ep_coexec_prefill=false",
            ));
        }
        (Some(true), Some(0)) => {
            return Err(refuse(
                "declares dp_ep_coexec_prefill=true with ep_coexec_prefill_max_tokens=0",
            ));
        }
        (Some(true), Some(v)) | (None, Some(v)) => v,
        (Some(true), None) => hetero_recv.min(4096),
        (Some(false), _) | (None, None) => 0,
    };
    if dp_ep_coexec_prefill == Some(true) && resolved_coexec_max == 0 {
        return Err(refuse(
            "declares dp_ep_coexec_prefill=true without ep_hetero_recv_tokens >= 512",
        ));
    }
    let resolved_cp_prefill = match (
        dp_ep_cp_prefill,
        ep_cp_prefill_max_tokens,
        dp_ep_cp_group_sizes,
        dp_ep_cp_zigzag,
    ) {
        (Some(false), Some(v), _, _) if v > 0 => {
            return Err(refuse(
                "declares ep_cp_prefill_max_tokens>0 while dp_ep_cp_prefill=false",
            ));
        }
        (Some(false), _, Some(ref groups), _) if !groups.is_empty() => {
            return Err(refuse(
                "declares non-empty dp_ep_cp_group_sizes while dp_ep_cp_prefill=false",
            ));
        }
        (Some(false), _, _, Some(_)) => {
            return Err(refuse(
                "declares dp_ep_cp_zigzag while dp_ep_cp_prefill=false",
            ));
        }
        (Some(false), _, _, _) | (None, None, None, None) => None,
        (None, Some(0), None, None) => None,
        (None, _, _, _) => {
            return Err(refuse(
                "declares CP prefill parameters without dp_ep_cp_prefill=true",
            ));
        }
        (Some(true), Some(0), _, _) | (Some(true), None, _, _) => {
            return Err(refuse(
                "declares dp_ep_cp_prefill=true without positive ep_cp_prefill_max_tokens",
            ));
        }
        (Some(true), Some(max_tokens), groups_opt, zz_opt) => {
            let groups = groups_opt.ok_or_else(|| {
                refuse("declares dp_ep_cp_prefill=true without dp_ep_cp_group_sizes")
            })?;
            Some(crate::CpPrefillContract::new(
                max_tokens,
                &groups,
                zz_opt.unwrap_or(true),
            )?)
        }
    };
    let resolved_shadow = match ep_shadow_experts.unwrap_or(0) {
        0 => {
            if ep_shadow_layer_experts.is_some() {
                return Err(refuse(
                    "declares ep_shadow_layer_experts without ep_shadow_experts > 0",
                ));
            }
            if ep_shadow_csf_w13_record_capacity.is_some()
                || ep_shadow_csf_w2_record_capacity.is_some()
            {
                return Err(refuse(
                    "declares ep_shadow_csf record capacities without ep_shadow_experts > 0",
                ));
            }
            if ep_shadow_selection.is_some() {
                return Err(refuse(
                    "declares ep_shadow_selection without ep_shadow_experts > 0",
                ));
            }
            if ep_shadow_profile_sha256.is_some() {
                return Err(refuse(
                    "declares ep_shadow_profile_sha256 without ep_shadow_experts > 0",
                ));
            }
            None
        }
        k => {
            if ep_shadow_selection.is_none()
                && (ep_shadow_profile_sha256.is_some() || ep_shadow_layer_experts.is_some())
            {
                return Err(refuse(
                    "declares ep_shadow_profile_sha256 or ep_shadow_layer_experts without explicit ep_shadow_selection",
                ));
            }
            let selection =
                ep_shadow_selection.unwrap_or(crate::EpShadowSelection::RouterCorrectionBias);
            let mut shadow = crate::EpShadowContract::new_with_layer_experts(
                k,
                selection,
                ep_shadow_profile_sha256,
                ep_shadow_layer_experts,
            )?;
            match (
                ep_shadow_csf_w13_record_capacity,
                ep_shadow_csf_w2_record_capacity,
            ) {
                (None, None) => {}
                (Some(w13), Some(w2)) => {
                    shadow = shadow.with_csf_record_capacities(w13, w2)?;
                }
                _ => {
                    return Err(refuse(
                        "must declare ep_shadow_csf_w13_record_capacity and ep_shadow_csf_w2_record_capacity together",
                    ));
                }
            }
            Some(shadow)
        }
    };
    let resolved_cp_sharded_kv_decode = match (
        dp_ep_cp_sharded_kv_decode,
        dp_ep_cp_sharded_kv_group_size,
        dp_ep_cp_sharded_kv_capacities,
    ) {
        (Some(false), Some(v), _) if v > 0 => {
            return Err(refuse(
                "declares dp_ep_cp_sharded_kv_group_size>0 while dp_ep_cp_sharded_kv_decode=false",
            ));
        }
        (Some(false), _, Some(ref caps)) if !caps.is_empty() => {
            return Err(refuse(
                "declares non-empty dp_ep_cp_sharded_kv_capacities while dp_ep_cp_sharded_kv_decode=false",
            ));
        }
        (Some(false), _, _) | (None, None, None) | (None, Some(0), None) => None,
        (None, Some(0), Some(ref caps)) | (None, None, Some(ref caps)) if caps.is_empty() => None,
        (None, _, _) => {
            return Err(refuse(
                "declares CP sharded-KV decode parameters without dp_ep_cp_sharded_kv_decode=true",
            ));
        }
        (Some(true), None, _) | (Some(true), Some(0), _) => {
            return Err(refuse(
                "declares dp_ep_cp_sharded_kv_decode=true without dp_ep_cp_sharded_kv_group_size",
            ));
        }
        (Some(true), Some(group_size), caps_opt) => {
            let caps = caps_opt.ok_or_else(|| {
                refuse(
                    "declares dp_ep_cp_sharded_kv_decode=true without dp_ep_cp_sharded_kv_capacities",
                )
            })?;
            Some(crate::CpShardedKvDecodeContract::new(group_size, &caps)?)
        }
    };
    contract
        .with_ep_hetero_recv_tokens(hetero_recv)?
        .with_ep_tbo_contract(
            resolved_max_local,
            ep_tbo_hetero_recv_tokens.unwrap_or(0),
            resolved_tbo_min,
        )?
        .with_ep_coexec_prefill_max_tokens(resolved_coexec_max)?
        .with_cp_prefill(resolved_cp_prefill)?
        .with_ep_shadow(resolved_shadow)?
        .with_ep_streaming_bar1(ep_streaming_bar1.unwrap_or(false))?
        .with_dp_ep_narrow_lanes(narrow_lanes)?
        .with_cp_sharded_kv_decode(resolved_cp_sharded_kv_decode)
}

fn parse_bool_param(parameter: &Msg<'_>, key: &str) -> Result<bool> {
    let value = parameter
        .msg(3)?
        .ok_or_else(|| refuse(format!("declares {key} with no value")))?;
    let Some(raw) = value.u64(1)? else {
        return Err(refuse(format!(
            "declares {key} with a value that is not one boolean"
        )));
    };
    if raw > 1 {
        return Err(refuse(format!(
            "declares {key} with non-boolean value {raw}"
        )));
    }
    Ok(raw == 1)
}

fn parse_str_param(parameter: &Msg<'_>, key: &str) -> Result<String> {
    let value = parameter
        .msg(3)?
        .ok_or_else(|| refuse(format!("declares {key} with no value")))?;
    let Some(raw) = value.bytes(5)? else {
        return Err(refuse(format!(
            "declares {key} with a value that is not one string"
        )));
    };
    std::str::from_utf8(raw)
        .map(ToOwned::to_owned)
        .map_err(|_| refuse(format!("declares {key} with invalid UTF-8")))
}

fn parse_usize_value(value: &Msg<'_>, key: &str) -> Result<usize> {
    let raw = match (value.u64(2)?, value.u64(3)?) {
        (None, Some(u)) => u,
        (Some(bits), None) => {
            let signed = bits as i64;
            if signed < 0 {
                return Err(refuse(format!("declares {key}={signed}")));
            }
            signed as u64
        }
        _ => {
            return Err(refuse(format!(
                "declares {key} with a value that is not one integer"
            )));
        }
    };
    usize::try_from(raw).map_err(|_| refuse(format!("declares {key}={raw}")))
}

fn parse_usize_param(parameter: &Msg<'_>, key: &str) -> Result<usize> {
    let value = parameter
        .msg(3)?
        .ok_or_else(|| refuse(format!("declares {key} with no value")))?;
    parse_usize_value(&value, key)
}

// Decode directly into the fixed main-layer table. Filtering out malformed
// repeated fields would silently shift subsequent counts to the wrong layer.
fn parse_shadow_layers(parameter: &Msg<'_>) -> Result<[u8; 40]> {
    use crate::pb::{iter_fields, Val};

    let malformed = || refuse("requires ep_shadow_layer_experts to be a list of 40 integers");
    let mut value = None;
    for field in iter_fields(parameter.0) {
        let field = field?;
        if field.num == 3 {
            if value.is_some() {
                return Err(malformed());
            }
            value = Some(field.as_bytes().ok_or_else(malformed)?);
        }
    }
    let mut fields = iter_fields(value.ok_or_else(malformed)?);
    let list = fields.next().transpose()?.ok_or_else(malformed)?;
    if list.num != 6 || fields.next().is_some() {
        return Err(malformed());
    }
    let mut items = iter_fields(list.as_bytes().ok_or_else(malformed)?);
    let mut layers = [0u8; 40];
    for (layer, slots) in layers.iter_mut().enumerate() {
        let item = items.next().transpose()?.ok_or_else(malformed)?;
        if item.num != 1 {
            return Err(malformed());
        }
        let mut fields = iter_fields(item.as_bytes().ok_or_else(malformed)?);
        let integer = fields.next().transpose()?.ok_or_else(malformed)?;
        let (2 | 3, Val::Varint(raw)) = (integer.num, integer.value) else {
            return Err(malformed());
        };
        if fields.next().is_some() {
            return Err(malformed());
        }
        *slots = u8::try_from(raw).map_err(|_| {
            refuse(format!(
                "declares out-of-range ep_shadow_layer_experts[{layer}]={raw}"
            ))
        })?;
    }
    if items.next().is_some() {
        return Err(malformed());
    }
    Ok(layers)
}

fn parse_shadow_csf_capacities(parameter: &Msg<'_>, key: &str) -> Result<[u32; 40]> {
    use crate::pb::{iter_fields, Val};

    let malformed = || refuse(format!("requires {key} to be a list of 40 integers"));
    let mut value = None;
    for field in iter_fields(parameter.0) {
        let field = field?;
        if field.num == 3 {
            if value.is_some() {
                return Err(malformed());
            }
            value = Some(field.as_bytes().ok_or_else(malformed)?);
        }
    }
    let mut fields = iter_fields(value.ok_or_else(malformed)?);
    let list = fields.next().transpose()?.ok_or_else(malformed)?;
    if list.num != 6 || fields.next().is_some() {
        return Err(malformed());
    }
    let mut items = iter_fields(list.as_bytes().ok_or_else(malformed)?);
    let mut caps = [0u32; 40];
    for (layer, cap) in caps.iter_mut().enumerate() {
        let item = items.next().transpose()?.ok_or_else(malformed)?;
        if item.num != 1 {
            return Err(malformed());
        }
        let mut fields = iter_fields(item.as_bytes().ok_or_else(malformed)?);
        let integer = fields.next().transpose()?.ok_or_else(malformed)?;
        let (2 | 3, Val::Varint(raw)) = (integer.num, integer.value) else {
            return Err(malformed());
        };
        if fields.next().is_some() {
            return Err(malformed());
        }
        *cap = u32::try_from(raw)
            .map_err(|_| refuse(format!("declares out-of-range {key}[{layer}]={raw}")))?;
    }
    if items.next().is_some() {
        return Err(malformed());
    }
    Ok(caps)
}

fn parse_usize_list_param(parameter: &Msg<'_>, key: &str) -> Result<Vec<usize>> {
    let value = parameter
        .msg(3)?
        .ok_or_else(|| refuse(format!("declares {key} with no value")))?;
    let Some(list) = value.msg(6)? else {
        return Err(refuse(format!(
            "declares {key} with a value that is not a list"
        )));
    };
    let mut out = Vec::new();
    for item in list.msgs(1)? {
        out.push(parse_usize_value(&item, key)?);
    }
    Ok(out)
}

fn refuse(detail: impl std::fmt::Display) -> Error {
    Error::Manifest(format!("the preparation manifest {detail}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pb::{put_msg, put_str, put_u64};

    /// One `PreparationParameter` with a oneof field and value.
    fn parameter(key: &str, field: u32, value: u64) -> Vec<u8> {
        let mut oneof = Vec::new();
        put_u64(&mut oneof, field, value);
        let mut parameter = Vec::new();
        put_str(&mut parameter, 1, key);
        put_u64(&mut parameter, 2, 1);
        put_msg(&mut parameter, 3, &oneof);
        parameter
    }

    fn preparation(parameters: &[Vec<u8>]) -> Vec<u8> {
        let mut manifest = Vec::new();
        put_u64(&mut manifest, 1, 1);
        for parameter in parameters {
            put_msg(&mut manifest, PARAMETERS, parameter);
        }
        manifest
    }

    fn rebuild(tp: u64) -> Vec<u8> {
        let mut rebuild = Vec::new();
        put_u64(&mut rebuild, REBUILD_TENSOR_PARALLEL, tp);
        rebuild
    }

    /// The official `1a828e72` record: `tensor_parallel` as `uint_value` 4,
    /// among other keys, with no rebuild record.
    #[test]
    fn the_preparation_parameter_declares_the_width_without_a_rebuild_record() {
        let bytes = preparation(&[
            parameter("max_concurrency", 3, 32),
            parameter("tensor_parallel", 3, 4),
        ]);
        assert_eq!(
            declared_tensor_parallel(None, Some(Msg::new(&bytes))).unwrap(),
            Some((4, Source::Preparation))
        );
        let signed = preparation(&[parameter("tensor_parallel", 2, 2)]);
        assert_eq!(
            declared_tensor_parallel(None, Some(Msg::new(&signed))).unwrap(),
            Some((2, Source::Preparation))
        );
    }

    #[test]
    fn a_nonzero_rebuild_width_wins_and_a_zero_one_falls_through() {
        let prep = preparation(&[parameter("tensor_parallel", 3, 4)]);
        let old = rebuild(2);
        assert_eq!(
            declared_tensor_parallel(Some(Msg::new(&old)), Some(Msg::new(&prep))).unwrap(),
            Some((2, Source::Rebuild))
        );
        let zero = rebuild(0);
        assert_eq!(
            declared_tensor_parallel(Some(Msg::new(&zero)), Some(Msg::new(&prep))).unwrap(),
            Some((4, Source::Preparation))
        );
    }

    #[test]
    fn no_record_or_no_parameter_declares_nothing() {
        assert_eq!(declared_tensor_parallel(None, None).unwrap(), None);
        let bytes = preparation(&[parameter("max_concurrency", 3, 32)]);
        assert_eq!(
            declared_tensor_parallel(None, Some(Msg::new(&bytes))).unwrap(),
            None
        );
    }

    #[test]
    fn a_malformed_parameter_is_refused_rather_than_skipped() {
        let repeated = preparation(&[
            parameter("tensor_parallel", 3, 4),
            parameter("tensor_parallel", 3, 4),
        ]);
        let negative = preparation(&[parameter("tensor_parallel", 2, (-4i64) as u64)]);
        let boolean = preparation(&[parameter("tensor_parallel", 1, 1)]);
        for bytes in [repeated, negative, boolean] {
            let error = declared_tensor_parallel(None, Some(Msg::new(&bytes)))
                .unwrap_err()
                .to_string();
            assert!(error.contains("preparation manifest"), "{error}");
            assert!(error.contains("tensor_parallel"), "{error}");
        }
    }

    fn str_parameter(key: &str, value: &str) -> Vec<u8> {
        let mut oneof = Vec::new();
        put_str(&mut oneof, 5, value);
        let mut param = Vec::new();
        put_str(&mut param, 1, key);
        put_u64(&mut param, 2, 1);
        put_msg(&mut param, 3, &oneof);
        param
    }

    #[test]
    fn declared_parallelism_reads_dp_ep_and_defaults_tp_when_absent() {
        assert_eq!(
            declared_parallelism(None, 4).unwrap(),
            crate::ParallelismContract::tp_default(4)
        );
        let tp_only = preparation(&[parameter("tensor_parallel", 3, 4)]);
        assert!(!declared_parallelism(Some(Msg::new(&tp_only)), 4)
            .unwrap()
            .is_dp_ep());

        let dp_ep_default_codecs =
            preparation(&[parameter("tensor_parallel", 3, 4), parameter("dp_ep", 1, 1)]);
        let parsed = declared_parallelism(Some(Msg::new(&dp_ep_default_codecs)), 4).unwrap();
        assert!(parsed.is_dp_ep());
        assert_eq!(parsed.dp_world_size, 4);
        assert_eq!(parsed.ep_dispatch_codec, crate::EpCodec::Mxfp8);
        assert_eq!(parsed.ep_combine_codec, crate::EpCodec::Mxfp8);
        assert_eq!(parsed.ep_expert_layout, crate::EpExpertLayout::Interleaved);
        assert!(!parsed.ep_ping_pong);

        let dp_ep_full = preparation(&[
            parameter("dp_ep", 1, 1),
            str_parameter("ep_dispatch_codec", "mxfp4"),
            str_parameter("ep_combine_codec", "bf16"),
            str_parameter("ep_expert_layout", "contiguous"),
            parameter("ep_ping_pong", 1, 1),
            parameter("ep_hetero_recv_tokens", 2, 2048),
        ]);
        let parsed_full = declared_parallelism(Some(Msg::new(&dp_ep_full)), 4).unwrap();
        assert!(parsed_full.is_dp_ep());
        assert_eq!(parsed_full.ep_dispatch_codec, crate::EpCodec::Mxfp4);
        assert_eq!(parsed_full.ep_combine_codec, crate::EpCodec::Bf16);
        assert_eq!(
            parsed_full.ep_expert_layout,
            crate::EpExpertLayout::Contiguous
        );
        assert!(parsed_full.ep_ping_pong);
        assert!(parsed_full.supports_hetero_dp_ep());
        assert_eq!(parsed_full.ep_hetero_recv_tokens, 2048);

        let bad_hetero_no_dp = preparation(&[parameter("ep_hetero_recv_tokens", 2, 2048)]);
        assert!(declared_parallelism(Some(Msg::new(&bad_hetero_no_dp)), 4).is_err());

        let bad_hetero_neg = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("ep_hetero_recv_tokens", 2, (-1i64) as u64),
        ]);
        assert!(declared_parallelism(Some(Msg::new(&bad_hetero_neg)), 4).is_err());

        let bad_pp = preparation(&[parameter("ep_ping_pong", 1, 1)]);
        assert!(declared_parallelism(Some(Msg::new(&bad_pp)), 4).is_err());

        let bad_type = preparation(&[parameter("dp_ep", 3, 1)]);
        assert!(declared_parallelism(Some(Msg::new(&bad_type)), 4).is_err());

        let dual_mode = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("dp_ep_narrow_lanes", 3, 24),
        ]);
        let parsed_dual = declared_parallelism(Some(Msg::new(&dual_mode)), 4).unwrap();
        assert!(parsed_dual.supports_narrow_mode());
        assert_eq!(parsed_dual.narrow_max_lanes(), 24);

        let dup_narrow = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("dp_ep_narrow_lanes", 3, 16),
            parameter("dp_ep_narrow_lanes", 3, 24),
        ]);
        assert!(declared_parallelism(Some(Msg::new(&dup_narrow)), 4).is_err());

        let narrow_no_dp = preparation(&[parameter("dp_ep_narrow_lanes", 3, 24)]);
        assert!(declared_parallelism(Some(Msg::new(&narrow_no_dp)), 4).is_err());

        let narrow_neg = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("dp_ep_narrow_lanes", 2, (-8i64) as u64),
        ]);
        assert!(declared_parallelism(Some(Msg::new(&narrow_neg)), 4).is_err());

        let narrow_over_cap = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter(
                "dp_ep_narrow_lanes",
                3,
                (crate::MAX_DP_EP_NARROW_LANES + 1) as u64,
            ),
        ]);
        assert!(declared_parallelism(Some(Msg::new(&narrow_over_cap)), 4).is_err());
    }

    #[test]
    fn upstream_narrow_fleet_bound_matches_legacy_activation() {
        let legacy = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("dp_ep_narrow_lanes", 3, 24),
        ]);
        let upstream = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("dp_ep_narrow_max_fleet_concurrency", 3, 24),
        ]);
        let expected = declared_parallelism(Some(Msg::new(&legacy)), 4).unwrap();
        let parsed = declared_parallelism(Some(Msg::new(&upstream)), 4).unwrap();
        assert_eq!(parsed, expected);
        assert!(parsed.supports_narrow_mode());
        assert_eq!(parsed.narrow_max_lanes(), 24);

        let equal_pair = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("dp_ep_narrow_max_fleet_concurrency", 3, 24),
            parameter("dp_ep_narrow_lanes", 3, 24),
        ]);
        assert_eq!(
            declared_parallelism(Some(Msg::new(&equal_pair)), 4).unwrap(),
            expected
        );
        let conflicting_pair = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("dp_ep_narrow_lanes", 3, 16),
            parameter("dp_ep_narrow_max_fleet_concurrency", 3, 24),
        ]);
        let error = declared_parallelism(Some(Msg::new(&conflicting_pair)), 4)
            .unwrap_err()
            .to_string();
        assert!(error.contains("conflicting"), "{error}");
        assert!(error.contains("dp_ep_narrow_lanes=16"), "{error}");
        assert!(
            error.contains("dp_ep_narrow_max_fleet_concurrency=24"),
            "{error}"
        );

        let no_dp = preparation(&[parameter("dp_ep_narrow_max_fleet_concurrency", 3, 24)]);
        assert!(declared_parallelism(Some(Msg::new(&no_dp)), 4).is_err());
        let negative = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("dp_ep_narrow_max_fleet_concurrency", 2, (-1i64) as u64),
        ]);
        assert!(declared_parallelism(Some(Msg::new(&negative)), 4).is_err());
        let repeated = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("dp_ep_narrow_max_fleet_concurrency", 3, 24),
            parameter("dp_ep_narrow_max_fleet_concurrency", 3, 24),
        ]);
        assert!(declared_parallelism(Some(Msg::new(&repeated)), 4).is_err());
    }

    #[test]
    fn declared_parallelism_parses_ep_tbo_parameters_and_legacy_tbo_fallbacks() {
        // Full recipes#187 two-strip prefill TBO + MXFP4-EP manifest.
        let full = preparation(&[
            parameter("dp_ep", 1, 1),
            str_parameter("ep_dispatch_codec", "mxfp4"),
            parameter("ep_hetero_recv_tokens", 3, 12_288),
            parameter("ep_max_local_tokens", 3, 1023),
            parameter("dp_ep_prefill_tbo", 1, 1),
            parameter("ep_tbo_hetero_recv_tokens", 3, 8192),
            parameter("ep_prefill_tbo_min_tokens", 3, 1024),
        ]);
        let parsed = declared_parallelism(Some(Msg::new(&full)), 4).unwrap();
        assert_eq!(parsed.ep_dispatch_codec, crate::EpCodec::Mxfp4);
        assert_eq!(parsed.ep_hetero_recv_tokens, 12_288);
        assert_eq!(parsed.ep_max_local_tokens, 1023);
        assert_eq!(parsed.ep_tbo_hetero_recv_tokens, 8192);
        assert_eq!(parsed.ep_prefill_tbo_min_tokens, 1024);

        // Legacy dp_ep_prefill_tbo=true without explicit ep_max_local_tokens clamps to 1023.
        let legacy_prefill_tbo = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("ep_hetero_recv_tokens", 3, 12_288),
            parameter("dp_ep_prefill_tbo", 1, 1),
        ]);
        let parsed_prefill = declared_parallelism(Some(Msg::new(&legacy_prefill_tbo)), 4).unwrap();
        assert_eq!(parsed_prefill.ep_max_local_tokens, 1023);
        assert_eq!(parsed_prefill.ep_tbo_hetero_recv_tokens, 0);

        // Legacy dp_ep_verify_tbo=true clamps more tightly to 626 (even alongside prefill_tbo).
        let legacy_verify_tbo = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("ep_hetero_recv_tokens", 3, 12_288),
            parameter("dp_ep_prefill_tbo", 1, 1),
            parameter("dp_ep_verify_tbo", 1, 1),
        ]);
        let parsed_verify = declared_parallelism(Some(Msg::new(&legacy_verify_tbo)), 4).unwrap();
        assert_eq!(parsed_verify.ep_max_local_tokens, 626);

        // Explicit ep_max_local_tokens (e.g. 1023 from a combined prefill+verify
        // TBO manifest) is still clamped to 626 when dp_ep_verify_tbo=true.
        let combined_verify_tbo = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("dp_ep_verify_tbo", 1, 1),
            parameter("ep_max_local_tokens", 3, 1023),
        ]);
        let parsed_combined =
            declared_parallelism(Some(Msg::new(&combined_verify_tbo)), 4).unwrap();
        assert_eq!(parsed_combined.ep_max_local_tokens, 626);

        // Fail closed when any TBO parameter is present without dp_ep=true or malformed.
        for bad in [
            preparation(&[parameter("ep_max_local_tokens", 3, 1023)]),
            preparation(&[parameter("dp_ep_prefill_tbo", 1, 1)]),
            preparation(&[parameter("dp_ep_verify_tbo", 1, 1)]),
            preparation(&[parameter("ep_tbo_hetero_recv_tokens", 3, 8192)]),
            preparation(&[parameter("ep_prefill_tbo_min_tokens", 3, 1024)]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("ep_max_local_tokens", 2, (-1i64) as u64),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_prefill_tbo", 3, 1),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("ep_tbo_hetero_recv_tokens", 3, 8192),
                parameter("ep_prefill_tbo_min_tokens", 3, 1025),
            ]),
        ] {
            assert!(declared_parallelism(Some(Msg::new(&bad)), 4).is_err());
        }
    }

    #[test]
    fn declared_parallelism_parses_coexec_prefill_parameters_and_fails_closed() {
        // Explicit recipes#196 parameters (both alone and alongside prefill TBO).
        let full = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("ep_hetero_recv_tokens", 3, 8192),
            parameter("dp_ep_prefill_tbo", 1, 1),
            parameter("ep_max_local_tokens", 3, 1023),
            parameter("ep_tbo_hetero_recv_tokens", 3, 8192),
            parameter("ep_prefill_tbo_min_tokens", 3, 1024),
            parameter("dp_ep_coexec_prefill", 1, 1),
            parameter("ep_coexec_prefill_max_tokens", 3, 2048),
        ]);
        let parsed = declared_parallelism(Some(Msg::new(&full)), 4).unwrap();
        assert_eq!(parsed.ep_coexec_prefill_max_tokens, 2048);
        assert_eq!(parsed.ep_max_local_tokens, 1023);

        // Boolean flag alone derives min(ep_hetero_recv_tokens, 4096).
        let bool_only = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("ep_hetero_recv_tokens", 3, 8192),
            parameter("dp_ep_coexec_prefill", 1, 1),
        ]);
        let parsed_bool = declared_parallelism(Some(Msg::new(&bool_only)), 4).unwrap();
        assert_eq!(parsed_bool.ep_coexec_prefill_max_tokens, 4096);

        // Explicit dp_ep_coexec_prefill=false keeps 0.
        let disabled = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("ep_hetero_recv_tokens", 3, 8192),
            parameter("dp_ep_coexec_prefill", 1, 0),
        ]);
        assert_eq!(
            declared_parallelism(Some(Msg::new(&disabled)), 4)
                .unwrap()
                .ep_coexec_prefill_max_tokens,
            0
        );

        // Fail-closed refusals.
        for bad in [
            preparation(&[parameter("dp_ep_coexec_prefill", 1, 1)]),
            preparation(&[parameter("ep_coexec_prefill_max_tokens", 3, 2048)]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_coexec_prefill", 1, 1),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("ep_hetero_recv_tokens", 3, 256),
                parameter("dp_ep_coexec_prefill", 1, 1),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("ep_hetero_recv_tokens", 3, 4096),
                parameter("dp_ep_coexec_prefill", 1, 1),
                parameter("ep_coexec_prefill_max_tokens", 3, 0),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("ep_hetero_recv_tokens", 3, 4096),
                parameter("dp_ep_coexec_prefill", 1, 0),
                parameter("ep_coexec_prefill_max_tokens", 3, 2048),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("ep_hetero_recv_tokens", 3, 2048),
                parameter("dp_ep_coexec_prefill", 1, 1),
                parameter("ep_coexec_prefill_max_tokens", 3, 4096),
            ]),
        ] {
            assert!(declared_parallelism(Some(Msg::new(&bad)), 4).is_err());
        }
    }

    fn list_parameter(key: &str, items: &[u64]) -> Vec<u8> {
        let mut list = Vec::new();
        for &item in items {
            let mut elem = Vec::new();
            put_u64(&mut elem, 3, item);
            put_msg(&mut list, 1, &elem);
        }
        let mut oneof = Vec::new();
        put_msg(&mut oneof, 6, &list);
        let mut param = Vec::new();
        put_str(&mut param, 1, key);
        put_u64(&mut param, 2, 1);
        put_msg(&mut param, 3, &oneof);
        param
    }

    #[test]
    fn declared_parallelism_parses_cp_prefill_parameters_and_fails_closed() {
        let full = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("dp_ep_cp_prefill", 1, 1),
            parameter("ep_cp_prefill_max_tokens", 3, 16_384),
            list_parameter("dp_ep_cp_group_sizes", &[2, 4]),
            parameter("dp_ep_cp_zigzag", 1, 1),
        ]);
        let parsed = declared_parallelism(Some(Msg::new(&full)), 4).unwrap();
        let cp = parsed.cp_prefill.expect("cp_prefill parsed");
        assert_eq!(cp.max_tokens, 16_384);
        assert_eq!(cp.group_sizes(), vec![2, 4]);
        assert!(cp.zigzag);

        // Omitted dp_ep_cp_zigzag defaults to true.
        let omitted_zz = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("dp_ep_cp_prefill", 1, 1),
            parameter("ep_cp_prefill_max_tokens", 3, 8_192),
            list_parameter("dp_ep_cp_group_sizes", &[2]),
        ]);
        let parsed_zz = declared_parallelism(Some(Msg::new(&omitted_zz)), 4).unwrap();
        let cp_zz = parsed_zz.cp_prefill.expect("cp_prefill parsed");
        assert_eq!(cp_zz.group_sizes(), vec![2]);
        assert!(cp_zz.zigzag);

        // Explicit dp_ep_cp_prefill=false stays None.
        let disabled = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("dp_ep_cp_prefill", 1, 0),
        ]);
        assert!(declared_parallelism(Some(Msg::new(&disabled)), 4)
            .unwrap()
            .cp_prefill
            .is_none());

        // Fail-closed refusals.
        for bad in [
            preparation(&[parameter("dp_ep_cp_prefill", 1, 1)]),
            preparation(&[parameter("ep_cp_prefill_max_tokens", 3, 16_384)]),
            preparation(&[list_parameter("dp_ep_cp_group_sizes", &[2, 4])]),
            preparation(&[parameter("dp_ep_cp_zigzag", 1, 1)]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_cp_prefill", 1, 1),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_cp_prefill", 1, 1),
                parameter("ep_cp_prefill_max_tokens", 3, 0),
                list_parameter("dp_ep_cp_group_sizes", &[4]),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_cp_prefill", 1, 0),
                parameter("ep_cp_prefill_max_tokens", 3, 16_384),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_cp_prefill", 1, 0),
                list_parameter("dp_ep_cp_group_sizes", &[4]),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_cp_prefill", 1, 1),
                parameter("ep_cp_prefill_max_tokens", 3, 16_384),
                list_parameter("dp_ep_cp_group_sizes", &[]),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_cp_prefill", 1, 1),
                parameter("ep_cp_prefill_max_tokens", 3, 16_384),
                list_parameter("dp_ep_cp_group_sizes", &[4, 2]),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_cp_prefill", 1, 0),
                parameter("dp_ep_cp_zigzag", 1, 1),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("ep_cp_prefill_max_tokens", 3, 16_384),
                list_parameter("dp_ep_cp_group_sizes", &[2, 4]),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_cp_prefill", 1, 1),
                parameter("ep_cp_prefill_max_tokens", 3, 16_384),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_cp_prefill", 1, 1),
                parameter("ep_cp_prefill_max_tokens", 3, 16_384),
                parameter("dp_ep_cp_group_sizes", 3, 4), // non-list scalar
            ]),
        ] {
            assert!(declared_parallelism(Some(Msg::new(&bad)), 4).is_err());
        }
    }

    #[test]
    fn declared_parallelism_preserves_signed_ep_shadow_layer_experts() {
        let base = [
            parameter("dp_ep", 1, 1),
            parameter("ep_shadow_experts", 3, 4),
            str_parameter("ep_shadow_selection", "profile"),
            str_parameter("ep_shadow_profile_sha256", &"ab".repeat(32)),
        ];
        let parse =
            |params: &[Vec<u8>]| declared_parallelism(Some(Msg::new(&preparation(params))), 4);
        let legacy = parse(&base).unwrap().ep_shadow.unwrap();
        assert_eq!(legacy.layer_experts, None);
        assert_eq!(legacy.slots_for_layer(40), 4);
        assert_eq!(legacy.total_slots_per_rank(40), 160);
        assert_eq!(legacy.total_slots_per_rank(usize::MAX), usize::MAX);

        let mut layers = [0; 40];
        layers[0] = 1;
        layers[39] = 4;
        let mut params = base.to_vec();
        params.push(list_parameter(EP_SHADOW_LAYER_EXPERTS_KEY, &layers));
        let shadow = parse(&params).unwrap().ep_shadow.unwrap();
        assert_eq!(shadow.profile_sha256, Some([0xab; 32]));
        assert_eq!(shadow.slots_for_layer(0), 1);
        assert_eq!(shadow.slots_for_layer(1), 0);
        assert_eq!(shadow.slots_for_layer(39), 4);
        assert_eq!(shadow.slots_for_layer(40), 0);
        assert_eq!(shadow.total_slots_per_rank(41), 5);

        params[4] = list_parameter(EP_SHADOW_LAYER_EXPERTS_KEY, &[0; 40]);
        assert_eq!(
            parse(&params).unwrap().ep_shadow.unwrap().layer_experts,
            Some([0; 40])
        );
        for missing in 0..4 {
            let mut bad = params.clone();
            bad.remove(missing);
            assert!(parse(&bad).is_err());
        }
        let mut duplicate = params.clone();
        duplicate.push(params[4].clone());
        assert!(parse(&duplicate).is_err());
        for invalid in [
            parameter(EP_SHADOW_LAYER_EXPERTS_KEY, 3, 4),
            list_parameter(EP_SHADOW_LAYER_EXPERTS_KEY, &[1; 39]),
            list_parameter(EP_SHADOW_LAYER_EXPERTS_KEY, &[1; 41]),
            list_parameter(EP_SHADOW_LAYER_EXPERTS_KEY, &[5; 40]),
            list_parameter(EP_SHADOW_LAYER_EXPERTS_KEY, &[257; 40]),
        ] {
            params[4] = invalid;
            assert!(parse(&params).is_err());
        }
        params[4] = list_parameter(EP_SHADOW_LAYER_EXPERTS_KEY, &layers);
        params[1] = parameter("ep_shadow_experts", 3, 17);
        assert!(parse(&params).is_err());
        assert_eq!(parse(&params[..4]).unwrap().ep_shadow_experts(), 17);

        // Signed CSF per-layer record capacities (paired w13 + w2, 0 on K_l == 0, >=16 & %16 on K_l > 0).
        let mut w13 = [0u64; 40];
        let mut w2 = [0u64; 40];
        w13[0] = 256;
        w2[0] = 192;
        w13[39] = 320;
        w2[39] = 256;
        let mut csf_params = base.to_vec();
        csf_params.push(list_parameter(EP_SHADOW_LAYER_EXPERTS_KEY, &layers));
        csf_params.push(list_parameter(EP_SHADOW_CSF_W13_RECORD_CAPACITY_KEY, &w13));
        csf_params.push(list_parameter(EP_SHADOW_CSF_W2_RECORD_CAPACITY_KEY, &w2));
        let parsed = parse(&csf_params).unwrap().ep_shadow.unwrap();
        assert_eq!(parsed.csf_w13_record_capacity(0), Some(256));
        assert_eq!(parsed.csf_w2_record_capacity(0), Some(192));
        assert_eq!(parsed.csf_w13_record_capacity(1), Some(0));
        assert_eq!(parsed.csf_w13_record_capacity(39), Some(320));
        // Half-present fails closed.
        assert!(parse(&csf_params[..csf_params.len() - 1]).is_err());
        // Unaligned / nonzero on cold layer fails closed.
        let mut bad_w13 = w13;
        bad_w13[0] = 20;
        let mut bad_params = csf_params.clone();
        bad_params[5] = list_parameter(EP_SHADOW_CSF_W13_RECORD_CAPACITY_KEY, &bad_w13);
        assert!(parse(&bad_params).is_err());
    }

    #[test]
    fn declared_parallelism_parses_ep_shadow_and_streaming_bar1_fail_closed() {
        let sha_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

        // Profile-backed shadow + streaming BAR1.
        let full = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("ep_shadow_experts", 3, 4),
            str_parameter("ep_shadow_selection", "profile"),
            str_parameter("ep_shadow_profile_sha256", sha_hex),
            parameter("ep_streaming_bar1", 1, 1),
        ]);
        let parsed = declared_parallelism(Some(Msg::new(&full)), 4).unwrap();
        assert!(parsed.supports_ep_shadow());
        assert_eq!(parsed.ep_shadow_experts(), 4);
        assert!(parsed.ep_streaming_bar1());
        let sh = parsed.ep_shadow.expect("ep_shadow parsed");
        assert_eq!(sh.selection, crate::EpShadowSelection::Profile);
        assert_eq!(sh.profile_sha256_hex().as_deref(), Some(sha_hex));

        // Router-correction-bias default when ep_shadow_selection is omitted.
        let bias_default = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("ep_shadow_experts", 3, 8),
        ]);
        let parsed_bias = declared_parallelism(Some(Msg::new(&bias_default)), 4).unwrap();
        let sh_bias = parsed_bias.ep_shadow.expect("bias shadow");
        assert_eq!(sh_bias.experts_per_rank, 8);
        assert_eq!(
            sh_bias.selection,
            crate::EpShadowSelection::RouterCorrectionBias
        );
        assert!(sh_bias.profile_sha256.is_none());
        assert!(!parsed_bias.ep_streaming_bar1());

        // Explicit ep_shadow_experts=0 and ep_streaming_bar1=false stay off.
        let off = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("ep_shadow_experts", 3, 0),
            parameter("ep_streaming_bar1", 1, 0),
        ]);
        let parsed_off = declared_parallelism(Some(Msg::new(&off)), 4).unwrap();
        assert!(!parsed_off.supports_ep_shadow());
        assert!(!parsed_off.ep_streaming_bar1());

        // Fail-closed refusals.
        for bad in [
            preparation(&[parameter("ep_shadow_experts", 3, 4)]),
            preparation(&[str_parameter("ep_shadow_selection", "profile")]),
            preparation(&[str_parameter("ep_shadow_profile_sha256", sha_hex)]),
            preparation(&[parameter("ep_streaming_bar1", 1, 1)]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                str_parameter("ep_shadow_selection", "profile"),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                str_parameter("ep_shadow_profile_sha256", sha_hex),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("ep_shadow_experts", 3, 4),
                str_parameter("ep_shadow_selection", "router_correction_bias"),
                str_parameter("ep_shadow_profile_sha256", sha_hex),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("ep_shadow_experts", 3, 4),
                str_parameter("ep_shadow_selection", "profile"),
                str_parameter("ep_shadow_profile_sha256", "not-a-sha256"),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("ep_shadow_experts", 3, 4),
                str_parameter("ep_shadow_selection", "unknown_policy"),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("ep_shadow_experts", 3, 65),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("ep_shadow_experts", 3, 4),
                parameter("ep_shadow_experts", 3, 4),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("ep_streaming_bar1", 1, 1),
                parameter("ep_streaming_bar1", 1, 1),
            ]),
        ] {
            assert!(declared_parallelism(Some(Msg::new(&bad)), 4).is_err());
        }
    }

    #[test]
    fn declared_parallelism_accepts_paired_router_correction_bias_named_preset() {
        let sha_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let mut layers = [0u64; 40];
        layers[0] = 8;
        layers[19] = 4;
        layers[39] = 2;

        // Signed PreparationManifest carrying the exact 5-field named elastic preset tuple.
        let paired = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("ep_shadow_experts", 3, 8),
            str_parameter("ep_shadow_selection", "router_correction_bias"),
            str_parameter("ep_shadow_profile_sha256", sha_hex),
            list_parameter(EP_SHADOW_LAYER_EXPERTS_KEY, &layers),
        ]);
        let parsed = declared_parallelism(Some(Msg::new(&paired)), 4).unwrap();
        let sh = parsed.ep_shadow.expect("named preset ep_shadow parsed");
        assert_eq!(sh.experts_per_rank, 8);
        assert_eq!(sh.selection, crate::EpShadowSelection::RouterCorrectionBias);
        assert_eq!(sh.profile_sha256_hex().as_deref(), Some(sha_hex));
        let mut expected = [0u8; 40];
        expected[0] = 8;
        expected[19] = 4;
        expected[39] = 2;
        assert_eq!(sh.layer_experts, Some(expected));

        // Omitting ep_shadow_selection when digest and layers are declared fails closed.
        let omitted_selection = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("ep_shadow_experts", 3, 8),
            str_parameter("ep_shadow_profile_sha256", sha_hex),
            list_parameter(EP_SHADOW_LAYER_EXPERTS_KEY, &layers),
        ]);
        assert!(declared_parallelism(Some(Msg::new(&omitted_selection)), 4).is_err());

        // Fail-closed: unpaired layers, unpaired digest, and first_k with paired fields are rejected.
        for bad in [
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("ep_shadow_experts", 3, 8),
                str_parameter("ep_shadow_selection", "router_correction_bias"),
                list_parameter(EP_SHADOW_LAYER_EXPERTS_KEY, &layers),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("ep_shadow_experts", 3, 8),
                str_parameter("ep_shadow_selection", "router_correction_bias"),
                str_parameter("ep_shadow_profile_sha256", sha_hex),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("ep_shadow_experts", 3, 8),
                str_parameter("ep_shadow_selection", "first_k"),
                str_parameter("ep_shadow_profile_sha256", sha_hex),
                list_parameter(EP_SHADOW_LAYER_EXPERTS_KEY, &layers),
            ]),
        ] {
            assert!(declared_parallelism(Some(Msg::new(&bad)), 4).is_err());
        }
    }

    #[test]
    fn declared_parallelism_parses_cp_sharded_kv_decode_parameters_and_fails_closed() {
        let full = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("dp_ep_narrow_max_fleet_concurrency", 3, 32),
            parameter("dp_ep_cp_prefill", 1, 1),
            parameter("ep_cp_prefill_max_tokens", 3, 16_384),
            list_parameter("dp_ep_cp_group_sizes", &[2, 4]),
            parameter("dp_ep_cp_sharded_kv_decode", 1, 1),
            parameter("dp_ep_cp_sharded_kv_group_size", 3, 4),
            list_parameter("dp_ep_cp_sharded_kv_capacities", &[1, 2, 4]),
        ]);
        let parsed = declared_parallelism(Some(Msg::new(&full)), 4).unwrap();
        assert!(parsed.supports_cp_sharded_kv_decode());
        let sh = parsed
            .cp_sharded_kv_decode
            .expect("cp_sharded_kv_decode parsed");
        assert_eq!(sh.group_size, 4);
        assert_eq!(sh.capacities(), vec![1, 2, 4]);

        // Explicit dp_ep_cp_sharded_kv_decode=false stays None.
        let off = preparation(&[
            parameter("dp_ep", 1, 1),
            parameter("dp_ep_narrow_max_fleet_concurrency", 3, 32),
            parameter("dp_ep_cp_sharded_kv_decode", 1, 0),
        ]);
        let parsed_off = declared_parallelism(Some(Msg::new(&off)), 4).unwrap();
        assert!(!parsed_off.supports_cp_sharded_kv_decode());

        // Fail-closed refusals.
        for bad in [
            preparation(&[parameter("dp_ep_cp_sharded_kv_decode", 1, 1)]),
            preparation(&[parameter("dp_ep_cp_sharded_kv_group_size", 3, 4)]),
            preparation(&[list_parameter("dp_ep_cp_sharded_kv_capacities", &[1, 2, 4])]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_cp_sharded_kv_decode", 1, 1),
                parameter("dp_ep_cp_sharded_kv_group_size", 3, 4),
                list_parameter("dp_ep_cp_sharded_kv_capacities", &[1, 2, 4]),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_narrow_max_fleet_concurrency", 3, 32),
                parameter("dp_ep_cp_sharded_kv_decode", 1, 1),
                list_parameter("dp_ep_cp_sharded_kv_capacities", &[1, 2, 4]),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_narrow_max_fleet_concurrency", 3, 32),
                parameter("dp_ep_cp_sharded_kv_decode", 1, 1),
                parameter("dp_ep_cp_sharded_kv_group_size", 3, 4),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_narrow_max_fleet_concurrency", 3, 32),
                parameter("dp_ep_cp_sharded_kv_decode", 1, 0),
                parameter("dp_ep_cp_sharded_kv_group_size", 3, 4),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_narrow_max_fleet_concurrency", 3, 32),
                parameter("dp_ep_cp_sharded_kv_decode", 1, 0),
                list_parameter("dp_ep_cp_sharded_kv_capacities", &[1]),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_narrow_max_fleet_concurrency", 3, 32),
                parameter("dp_ep_cp_sharded_kv_group_size", 3, 4),
            ]),
            preparation(&[
                parameter("dp_ep", 1, 1),
                parameter("dp_ep_narrow_max_fleet_concurrency", 3, 32),
                parameter("dp_ep_cp_sharded_kv_decode", 1, 1),
                parameter("dp_ep_cp_sharded_kv_decode", 1, 1),
                parameter("dp_ep_cp_sharded_kv_group_size", 3, 4),
                list_parameter("dp_ep_cp_sharded_kv_capacities", &[1, 2, 4]),
            ]),
        ] {
            assert!(declared_parallelism(Some(Msg::new(&bad)), 4).is_err());
        }
    }
}
