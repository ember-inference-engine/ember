//! Audio graph selection and request validation. Moved out of
//! `contract_stage.rs` unchanged.
use super::*;
/// Select the smallest audio bucket that covers the valid soft-token count.
/// An audio-named graph with any other operation is a different/unknown
/// contract, not a decode graph to reinterpret.
pub fn audio_graph(pkg: &PackageContracts, tokens: u32) -> Result<String> {
    for graph in &pkg.model.graphs {
        if graph.name.starts_with("audio") && graph.kind != kind::AUDIO {
            anyhow::bail!(
                "{} declares graph operation {} ({}), not AUDIO (13); refusing an unknown audio graph version",
                graph.name,
                graph.kind,
                ember_core::contract::kind_name(graph.kind)
            );
        }
    }
    pkg.model
        .graphs
        .iter()
        .filter(|g| g.kind == kind::AUDIO)
        .filter_map(|g| {
            g.name
                .strip_prefix("audio")
                .and_then(|n| n.parse::<u32>().ok())
                .map(|cap| (cap, g.name.clone()))
        })
        .filter(|(cap, _)| *cap >= tokens)
        .min_by_key(|(cap, _)| *cap)
        .map(|(_, name)| name)
        .ok_or_else(|| {
            anyhow::anyhow!("the package declares no audio bucket covering {tokens} soft tokens")
        })
}

/// Check the package's audio declaration against the actual staging buffers,
/// graph contracts and prompt before any CUDA work. In particular, the number
/// of `<|audio|>` rows is the tower's valid-row count, not a client hint.
pub fn validate_audio_request(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    ids: &[u32],
    audio: &ember_core::audio::AudioInputs,
) -> Result<()> {
    let capacity = pkg.model.audio.as_ref().ok_or_else(|| {
        anyhow::anyhow!("audio request refused: the package has no audio surface")
    })?;
    if capacity.version != 1 {
        anyhow::bail!(
            "audio request refused: unknown AudioCapacity version {} (supported: 1)",
            capacity.version
        );
    }
    if capacity.sample_rate != 16_000
        || capacity.mel_bins != 128
        || capacity.soft_tokens_per_request != 750
        || capacity.feature_slots != 4
        || capacity.mel_frames_per_request != 2_999
        || capacity.samples_per_request != 480_000
        || capacity.soft_token_buckets != [64, 128, 256, 512, 750]
    {
        anyhow::bail!(
            "audio request refused: unsupported version-1 AudioCapacity geometry {capacity:?}"
        );
    }
    let audio_marks = ids
        .iter()
        .enumerate()
        .filter(|(_, id)| **id == capacity.audio_token)
        .map(|(at, _)| at)
        .collect::<Vec<_>>();
    let tokens = audio_marks.len();
    if tokens == 0 || tokens != audio.num_tokens as usize {
        anyhow::bail!(
            "audio token count mismatch: prompt declares {tokens}, mel produced {}",
            audio.num_tokens
        );
    }
    let boa = ids.iter().filter(|id| **id == capacity.boa_token).count();
    let eoa = ids.iter().filter(|id| **id == capacity.eoa_token).count();
    let contiguous = audio_marks.windows(2).all(|w| w[1] == w[0] + 1);
    let at_begin = audio_marks[0]
        .checked_sub(1)
        .is_some_and(|at| ids[at] == capacity.boa_token);
    let at_end = ids
        .get(audio_marks[audio_marks.len() - 1] + 1)
        .is_some_and(|id| *id == capacity.eoa_token);
    if boa != 1 || eoa != 1 || !contiguous || !at_begin || !at_end {
        anyhow::bail!(
            "audio prompt must carry exactly one contiguous span: begin marker, audio rows, end marker"
        );
    }
    if audio.num_tokens as u64 > capacity.soft_tokens_per_request {
        anyhow::bail!(
            "audio exceeds the package's {}-token per-segment cap",
            capacity.soft_tokens_per_request
        );
    }
    if audio.num_frames == 0
        || audio.num_frames as u64 > capacity.mel_frames_per_request
        || audio.feature_mask.len() as u64 != capacity.mel_frames_per_request
        || audio.features.len() as u64 != capacity.mel_frames_per_request * capacity.mel_bins
        || audio.feature_mask[audio.num_frames as usize..]
            .iter()
            .any(|valid| *valid != 0)
        || ember_core::audio::token_count_for_mask(&audio.feature_mask) != audio.num_tokens
    {
        anyhow::bail!("audio staging extents do not match the padded request arena");
    }
    let graph = audio_graph(pkg, audio.num_tokens)?;
    let bucket = graph
        .strip_prefix("audio")
        .and_then(|n| n.parse::<u64>().ok())
        .unwrap_or(0);
    if capacity.soft_token_buckets.is_empty()
        || !capacity.soft_token_buckets.windows(2).all(|w| w[0] < w[1])
        || capacity.soft_token_buckets.last() != Some(&capacity.soft_tokens_per_request)
    {
        anyhow::bail!(
            "AudioCapacity.soft_token_buckets must be strictly ascending and end at the soft-token cap"
        );
    }
    let mut actual: Vec<u64> = pkg
        .model
        .graphs
        .iter()
        .filter(|g| g.kind == kind::AUDIO)
        .map(|g| {
            g.name
                .strip_prefix("audio")
                .and_then(|n| n.parse::<u64>().ok())
                .ok_or_else(|| anyhow::anyhow!("audio graph {} has no numeric bucket", g.name))
        })
        .collect::<Result<_>>()?;
    actual.sort_unstable();
    if actual != capacity.soft_token_buckets {
        anyhow::bail!(
            "audio bucket declarations differ: capacity {:?}, graphs {actual:?}",
            capacity.soft_token_buckets
        );
    }
    if !capacity.soft_token_buckets.contains(&bucket) {
        anyhow::bail!("audio graph {graph} is absent from AudioCapacity.soft_token_buckets");
    }
    let contract = pkg
        .model
        .graphs
        .iter()
        .find(|g| g.name == graph)
        .expect("selected graph exists");
    for (name, indexing) in [
        ("audio_input_features", 1),
        ("audio_input_features_mask", 1),
        ("audio_num_frames", 1),
        ("audio_feature_slot", 1),
        ("audio_feature_offset", 1),
        ("audio_num_tokens", 1),
        ("audio_generation", 1),
    ] {
        if !contract
            .inputs
            .iter()
            .any(|input| input.name == name && input.source == 40 && input.indexing == indexing)
        {
            anyhow::bail!(
                "{graph} does not bind {name} as AudioTensor (40) with indexing {indexing}"
            );
        }
    }
    let mut prefills = 0usize;
    for prefill in pkg
        .model
        .graphs
        .iter()
        .filter(|g| is_ladder_prefill(&pkg.model.graphs, g))
    {
        prefills += 1;
        for (name, indexing) in [
            ("audio_token_indices", 4),
            ("audio_feature_slot", 1),
            ("audio_feature_offset", 1),
        ] {
            if !prefill
                .inputs
                .iter()
                .any(|input| input.name == name && input.source == 40 && input.indexing == indexing)
            {
                anyhow::bail!(
                    "{} does not bind {name} as AudioTensor (40) with indexing {indexing}; every prefill of an audio package must scatter this request",
                    prefill.name
                );
            }
        }
    }
    if prefills == 0 {
        anyhow::bail!("audio package declares no prefill graph to scatter the tower output");
    }
    let buffer = |name: &str| {
        plan.buffers
            .iter()
            .find(|b| b.name == name)
            .ok_or_else(|| anyhow::anyhow!("audio package lacks staging buffer {name}"))
    };
    let exact = |name: &str, dtype: &str, bytes: u64| -> Result<()> {
        let b = buffer(name)?;
        if b.dtype != dtype || b.capacity != bytes {
            anyhow::bail!(
                "audio buffer {name} is {} B {}, expected {bytes} B {dtype}",
                b.capacity,
                b.dtype
            );
        }
        Ok(())
    };
    exact(
        "audio_input_features",
        "float32",
        capacity.mel_frames_per_request * capacity.mel_bins * 4,
    )?;
    exact(
        "audio_input_features_mask",
        "int32",
        capacity.mel_frames_per_request * 4,
    )?;
    for name in [
        "audio_num_frames",
        "audio_feature_slot",
        "audio_feature_offset",
        "audio_num_tokens",
    ] {
        exact(name, "int32", 4)?;
    }
    exact("audio_generation", "int64", 8)?;
    let indices = buffer("audio_token_indices")?;
    if indices.dtype != "int32" || (ids.len() as u64) * 4 > indices.capacity {
        anyhow::bail!("audio_token_indices cannot hold this request's token rows");
    }
    Ok(())
}

