//! The `frontend` subcommands: the frontend contract and settings JSON, and
//! the `frontend` printer; moved out of `commands.rs` unchanged.
use super::*;
/// One JSON object for a package's `FrontendContract`, shared by `contract`
/// and `inspect` so the export gate and the operator read the same shape.
pub(crate) fn frontend_contract_json(
    f: &ember_core::contract::FrontendContract,
) -> serde_json::Value {
    serde_json::json!({
        "tools": f.tools.as_ref().map(|tools| serde_json::json!({
            "kind": tools.kind,
            "wrapping_newlines": tools.wrapping_newlines,
            "tag_separator": tools.tag_separator,
        })),
        "reasoning": f.reasoning.as_ref().map(|r| serde_json::json!({
            "kind": r.kind,
            "open": r.open,
            "close": r.close,
            "wrapping_newlines": r.wrapping_newlines,
            "terminal_markers": r.terminal_markers,
        })),
        "rejected_tokens": &f.rejected_tokens,
        "message_end_markers": &f.message_end_markers,
        "prefix_boundary": f.prefix_boundary.as_ref().map(|p| serde_json::json!({
            "roles": p.roles,
            "append_role": p.append_role,
            "continue_final_message": p.continue_final_message,
            "minimum_messages": p.minimum_messages,
            "required_start": p.required_start,
            "required_end": p.required_end,
            "required_marker": p.required_marker,
        })),
        "image_preparation": f.image_preparation,
        "image_layout": f.image_layout,
        "image_layout_name": f.image_layout.map(ember_core::contract::image_layout_name),
        "position_dimensions": f.position_dimensions,
        "image_token": f.image_token,
        "image_span": f.image_span.as_ref().map(|span| serde_json::json!({
            "start_token": span.start_token,
            "end_token": span.end_token,
            "max_tokens": span.max_tokens,
            "interior_tokens": span.interior_tokens,
            "unscoped_tokens": span.unscoped_tokens,
        })),
        "image_patch": f.image_patch,
        "image_pool": f.image_pool,
        "image_soft_tokens": f.image_soft_tokens,
        "boi_token": f.boi_token,
        "eoi_token": f.eoi_token,
        "assistant_marker": &f.assistant_marker,
    })
}

/// One JSON object for a package's `FrontendSettings`, shared by `inspect`
/// and the dedicated frontend command so the export gate and the operator
/// read the same shape.
pub(crate) fn frontend_settings_json(
    fe: &ember_core::contract::FrontendSettings,
) -> serde_json::Value {
    let image = fe.image.map(|i| {
        let qwen = i.qwen;
        let deepseek = i.deepseek_row_major;
        let gemma4 = i.gemma4;
        let patch_merge = i.patch_merge;
        let gemma4_v6 = i.gemma4_v6;
        let siglip = i.siglip;
        serde_json::json!({
            "profile": if qwen.is_some() {
                "qwen"
            } else if deepseek.is_some() {
                "deepseek_row_major"
            } else if gemma4.is_some() {
                "gemma4"
            } else if patch_merge.is_some() {
                "patch_merge"
            } else if gemma4_v6.is_some() {
                "gemma4_v6"
            } else if siglip.is_some() {
                "siglip"
            } else {
                "non-qwen"
            },
            "min_pixels": qwen.map_or(0, |q| q.min_pixels),
            "max_pixels": qwen.map_or(0, |q| q.max_pixels),
            "position_side": qwen.map_or(0, |q| q.position_side),
            "image_token_id": i.image_token_id,
            "video_token_id": qwen.map(|q| q.video_token_id),
            "deepseek_row_major": deepseek.map(|d| serde_json::json!({
                "min_pixels": d.min_pixels,
                "max_tokens": d.max_tokens,
                "max_width_height_ratio": d.max_width_height_ratio,
            })),
            "gemma4": gemma4.map(|g| serde_json::json!({
                "patch": g.patch,
                "pool": g.pool,
                "max_soft_tokens": g.max_soft_tokens,
                "image_token_id": g.image_token_id,
                "boi_token_id": g.boi_token_id,
                "eoi_token_id": g.eoi_token_id,
            })),
            "patch_merge": patch_merge.map(|p| serde_json::json!({
                "patch_size": p.patch_size,
                "min_pixels": p.min_pixels,
                "max_pixels": p.max_pixels,
                "mean_is_finite": p.mean_is_finite,
                "std_is_positive": p.std_is_positive,
                "tokens_are_distinct": p.tokens_are_distinct,
            })),
            "gemma4_v6": gemma4_v6.map(|g| serde_json::json!({
                "patch_size": g.patch_size,
                "max_patches": g.max_patches,
                "tokens_are_distinct": g.tokens_are_distinct,
            })),
            "siglip": siglip.map(|s| serde_json::json!({
                "image_size": s.image_size,
                "patch": s.patch,
                "image_token_id": s.image_token_id,
                "image_seq_length": s.image_seq_length,
            })),
        })
    });
    serde_json::json!({
        "prompt_encoder": fe.prompt_encoder,
        "template_encoding": fe.template_encoding,
        "tokenizer": {
            "bos_token": &fe.tokenizer.bos_token,
            "eos_token": &fe.tokenizer.eos_token,
            "unk_token": &fe.tokenizer.unk_token,
            "sep_token": &fe.tokenizer.sep_token,
            "pad_token": &fe.tokenizer.pad_token,
            "cls_token": &fe.tokenizer.cls_token,
            "mask_token": &fe.tokenizer.mask_token,
            "additional_special_tokens": &fe.tokenizer.additional_special_tokens,
        },
        "eos_token_ids": &fe.eos_token_ids,
        "image_placeholder_token": fe.image_placeholder_token,
        "image": image,
    })
}

/// Print the frontend settings the package declares.
///
/// These were guesses: the resize bounds decide how many patches an image becomes,
/// and the stop ids decide when a request ends.
pub(crate) fn frontend_cmd(package: &Path, json: bool) -> Result<()> {
    // Payload format 2 keeps the settings in the signed package body, not the
    // file tail; a container is read through the same accessor the engine uses.
    let pkg = open_container(package)?;
    let manifest_raw = pkg.as_ref().map(|pkg| pkg.manifest_raw.clone());
    let fe = match (&pkg, manifest_raw.as_deref()) {
        (Some(pkg), Some(raw)) => pkg.metadata_of(raw)?.frontend_settings()?,
        _ => {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = std::fs::File::open(package)
                .with_context(|| format!("opening {}", package.display()))?;
            let size = f.metadata()?.len();
            let tail = size.min(8 << 20);
            f.seek(SeekFrom::Start(size - tail))?;
            let mut buf = vec![0u8; tail as usize];
            f.read_exact(&mut buf)?;
            ember_core::parse_frontend_settings(&buf).context("no frontend settings")?
        }
    };
    if json {
        println!("{}", frontend_settings_json(&fe));
        return Ok(());
    }
    println!("eos_token_ids      {:?}", fe.eos_token_ids);
    println!("image placeholder  {:?}", fe.image_placeholder_token);
    match fe.image.and_then(|i| i.qwen) {
        Some(q) => println!(
            "image pixels       {}..{}  position side {}  image token {:?}  video token {:?}",
            q.min_pixels, q.max_pixels, q.position_side, q.image_token_id, q.video_token_id
        ),
        None => println!("image              (no Qwen profile declared)"),
    }
    Ok(())
}
