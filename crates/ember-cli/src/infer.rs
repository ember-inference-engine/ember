//! `ember infer`: replay one request and read back the token the sampler produced.
//!
//! The frame is data (`ember_core::frame`), the graphs are the publisher's own
//! cubins, and the only thing this adds is the scheduler's staging order - so a
//! matching token is a statement about the *package*, not about our inference
//! stack.
//!
//! Everything here is one entry point plus the diagnostics that make a replay
//! observable (`EMBER_DUMP_AFTER`, `EMBER_SKIP_KERNELS`, `EMBER_RESET_ROW`, the
//! poke switches). The helpers it needs from `main` - the session loader, the
//! record reader, the row locator - are imported rather than duplicated.

use anyhow::{bail, Context, Result};
use ember_core::Package;
use std::path::Path;

use crate::session::*;
use crate::*;

/// Replay a captured request from start to finish and read back the token the
/// sampler produced.
///
/// The frame is data (`ember_core::frame`), the graphs are the publisher's own
/// cubins, and the only thing this adds is the scheduler's staging order — so a
/// matching token is a statement about the *package*, not about our inference
/// stack.
pub(crate) fn infer(
    package: &Path,
    frame_path: Option<&Path>,
    publisher: &Path,
    namespace: &str,
    gpu: i32,
    skip_upload: bool,
    graphs: Option<&str>,
    no_launch: bool,
    patches: Option<&PathBuf>,
    no_cache: bool,
    blocks: Option<&str>,
    reads: &[String],
    vmm: Option<&Path>,
    prompt_ids: Option<&str>,
    prompt: Option<&str>,
    decode_steps: Option<usize>,
    spec_steps: Option<usize>,
    spec_width: usize,
    prefix_tokens: Option<usize>,
    resume_from: Option<&str>,
    followup: Option<&str>,
    requests: Option<&Path>,
    spec_auto: bool,
    synth: bool,
    contract: bool,
    mtp: bool,
    prefill_split: Option<usize>,
    synth_template: Option<&std::path::Path>,
    images: &[std::path::PathBuf],
    audio: Option<&std::path::Path>,
    no_thinking: bool,
    reasoning_effort: Option<String>,
    max_new_tokens: Option<i64>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    hygiene: ember_core::KvHygiene,
    rank: Option<usize>,
) -> Result<()> {
    // Resolve `--rank` and its `EMBER_RANK` fallback once, before anything is
    // opened or planned. The dispatcher passes the raw flag, so this call is the
    // only place that reads the environment for `infer`; without it a two-rank
    // package is refused even when `EMBER_RANK` selected a rank.
    let rank = crate::commands::rank_flag(rank)?;
    if audio.is_some() && !contract {
        anyhow::bail!("--audio stages the package's audio surface and requires --contract");
    }
    if audio.is_some() && images.len() > 1 {
        anyhow::bail!("one audio segment beside more than one image is not a servable request");
    }
    // Parse the frame before touching the GPU: a capture that does not resolve
    // is a model bug, not a hardware problem.
    let mut pkg = Package::open(package)?;
    let man_raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&man_raw)?;
    // Select the rank before building anything from the package. A multi-rank
    // package without an explicit selection is refused here; the old
    // `Metadata::directory()` would silently return rank 0. A payload-2 package
    // exposes its single materialized deployment as the rank set and refuses
    // TP>1 rather than serving rank 0.
    let selection = ember_core::rank::select_package_rank(&meta, rank)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    if selection.degree > 1 {
        // Keep the typed multi-rank refusal ahead of publisher resolution and
        // every package read. Do not build an unverified rank plan or a frame
        // for a rank this build cannot execute.
        return Err(crate::session::multi_rank_execution_refusal(
            &meta, selection,
        ));
    }
    // Authenticate before reading an asset, a contract or a payload. A
    // payload-2 package refuses both payload reads and materialization until
    // this call has verified every signed body and stored-data commitment.
    let pk = publisher_key(publisher)?;
    pkg.verify_serving_rank(&pk, selection.rank)?;
    // The payload-2 tuning preflight consumes the selected deployment's
    // contract; it runs only after authentication (a no-op for formats 4/6).
    meta.preflight()?;
    // The authenticated image is now readable; a text prompt can be rendered
    // and encoded without a second open.
    let tokenizer_blob = pkg.read_blob("tokenizer").ok();
    let rank_view = ember_core::rank::plan_rank(&meta, Some(selection.rank))
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let dir = &rank_view.load.directory;
    let plan = &rank_view.load.plan;
    // Either replay a capture, build the request from the protocol template, or
    // stage it from the package's own contracts. The last needs no capture at all.
    let template = if contract {
        ember_core::Frame {
            writes: Vec::new(),
            host: Vec::new(),
            launch_streams: vec![None],
            launches: 0,
            unresolved: Vec::new(),
        }
    } else {
        let template_text = std::fs::read_to_string(if synth {
            synth_template
                .ok_or_else(|| anyhow::anyhow!("--synth-template is required with --synth"))?
        } else {
            frame_path.ok_or_else(|| anyhow::anyhow!("--frame or --synth is required"))?
        })?;
        ember_core::parse_frame(&template_text, plan, dir)?
    };
    let mut fr = template.clone();
    // A ladder derived from the package's contracts, when the caller gave no
    // --graphs list. It has to outlive the request block below because the launch
    // list is read from it.
    let mut derived: Option<Vec<String>> = None;
    // An image is preprocessed first: its patch count decides how many image
    // tokens the prompt carries, and the publisher places them inside the user
    // turn as <|vision_start|> + N x <|image_pad|> + <|vision_end|>.
    // The package's own page size, which its cache planes state as
    // `[pages, page_tokens, kv_heads, head_dim]`: 64 on the reference package, 16 on
    // both packager packages. The capture path used to assume 32, which is what made
    // the two paths disagree about the same prompt.
    // `EMBER_PAGE_TOKENS` overrides it, and exists only to measure the two readings
    // against each other: the package declares 64, while a capture of this package's
    // own scheduler wrote two page-table entries for a 44-token chunk, which reads as
    // 32. Diagnostics, like EMBER_ZERO_RIGHT_CONTEXT - not a serving knob.
    // The package's declarations, read once for the run. A capture replay that
    // stages from its frame never needs them: only a contract-derived ladder and
    // an image's processor do. So this is not a hard `?` — a text-only replay of
    // a package whose manifest carries no model contract keeps working, exactly as
    // it did when each reader was called on its own.
    let contracts = crate::contract_stage::PackageContracts::load_signed(package, &meta).ok();
    if let Some(contracts) = contracts.as_ref() {
        contracts.require_agreeing_page_tokens()?;
    }
    let page_tokens = std::env::var("EMBER_PAGE_TOKENS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or_else(|| contracts.as_ref().map_or(0, |c| c.page_tokens()) as u64);
    let mut vision_all: Vec<ember_core::VisionInputs> = Vec::new();
    for path in images {
        {
            let decoder = png::Decoder::new(std::fs::File::open(path)?);
            let mut reader = decoder.read_info()?;
            let mut buf = vec![0u8; reader.output_buffer_size()];
            let info = reader.next_frame(&mut buf)?;
            let (w, h) = (info.width as usize, info.height as usize);
            let rgb = match info.color_type {
                png::ColorType::Rgb => buf[..w * h * 3].to_vec(),
                png::ColorType::Rgba => buf[..w * h * 4]
                    .chunks(4)
                    .flat_map(|p| [p[0], p[1], p[2]])
                    .collect(),
                other => anyhow::bail!("unsupported PNG colour type {other:?}"),
            };
            // The processor's bounds and front end are package declarations, read
            // on demand: a run with no image never touches them, which is how the
            // per-package readers behaved before they were cached.
            let contracts = contracts.as_ref().ok_or_else(|| {
                anyhow::anyhow!("{} carries no model contract", package.display())
            })?;
            let bounds = crate::contract_stage::image_bounds(contracts)?;
            let frontend = crate::contract_stage::image_geometry(contracts)?;
            let v =
                crate::contract_stage::preprocess_image(contracts, &rgb, w, h, frontend, bounds)?;
            println!(
                "[    OK    ] Image.     {}x{} -> {}x{}  {} patches, {} image tokens",
                w, h, v.width, v.height, v.num_patches, v.image_tokens
            );
            vision_all.push(v);
        }
    }
    let audio_inputs: Option<ember_core::audio::AudioInputs> = match audio {
        Some(path) => {
            let contracts = contracts.as_ref().ok_or_else(|| {
                anyhow::anyhow!("{} carries no model contract", package.display())
            })?;
            let capacity = contracts.model.audio.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "the package has no audio surface; {} cannot be staged",
                    path.display()
                )
            })?;
            let wav =
                std::fs::read(path).with_context(|| format!("read audio {}", path.display()))?;
            let inputs = ember_core::audio::preprocess_wav(&wav, capacity)
                .with_context(|| format!("stage audio {}", path.display()))?;
            println!(
                "[    OK    ] Audio.     {} bytes -> {} frames, {} soft tokens",
                wav.len(),
                inputs.num_frames,
                inputs.num_tokens
            );
            Some(inputs)
        }
        None => None,
    };
    let vision = vision_all.first().cloned();
    let prompt_ids_owned = match (prompt, tokenizer_blob.as_ref()) {
        (Some(text), Some(blob)) => {
            // The package's own template decides what a bare user turn looks
            // like: whether thinking opens by default, and whether the template
            // has a reasoning-effort preamble at all. Hardcoding the reference
            // package's style added 40 tokens of system preamble to a Qwen3.5
            // prompt that declares none (57 tokens where the publisher's request
            // is 17).
            let style = pkg
                .read_blob("chat_template")
                .ok()
                .and_then(|blob| String::from_utf8(blob).ok())
                .map(|text| ember_core::chat::TemplateStyle::of(&text))
                .unwrap_or_default();
            let opts = ember_core::RenderOptions {
                enable_thinking: if no_thinking { Some(false) } else { None },
                style,
                reasoning_effort: reasoning_effort.clone(),
                ..ember_core::RenderOptions::default()
            };
            // The audio span is inserted where its content part sat. A bare text
            // prompt has one part, so the placeholder goes at the end of the user
            // turn; the server's `request_messages_with_audio` builds the same
            // shape for an audio part after the text.
            let user_text = if audio_inputs.is_some() {
                format!("{text}{}", ember_core::chat::AUDIO_PLACEHOLDER)
            } else {
                text.to_string()
            };
            let mut rendered =
                ember_core::render_chat(&[ember_core::Message::user(&user_text)], &opts)?;
            let spans: Vec<u32> = vision_all.iter().map(|v| v.image_tokens).collect();
            ember_core::chat::insert_images(&mut rendered, style.format, &spans);
            if let Some(inputs) = audio_inputs.as_ref() {
                ember_core::chat::insert_audio(&mut rendered, style.format, inputs.num_tokens)?;
            }
            let tok = ember_core::Tokenizer::from_json(blob)?;
            let ids = tok.encode(&rendered)?;
            // DeepSeek V4.1 carries one marker token per image; the prepared
            // span replaces it before admission or staging, exactly as serving
            // does. A refusal here is the CLI's image span refusal.
            let ids = if vision_all.iter().any(|image| image.row_major().is_some()) {
                let contracts = contracts.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("{} carries no model contract", package.display())
                })?;
                let marker = contracts.frontend.image_placeholder_token.ok_or_else(|| {
                    anyhow::anyhow!(
                        "the package declares a row-major image layout but no image \
                         placeholder token"
                    )
                })?;
                ember_core::stage::expand_image_spans(
                    &ids,
                    &vision_all,
                    crate::contract_stage::image_token(contracts),
                    marker,
                )?
            } else {
                ids
            };
            // The package's input guard applies to the CLI path too: a
            // text-only package refuses its excluded placeholder rather than
            // staging it as text.
            if let Some(contracts) = contracts.as_ref() {
                crate::serve::refuse_rejected_prompt_tokens(
                    &ids,
                    &contracts.model.frontend.rejected_tokens,
                )?;
            }
            println!(
                "[    OK    ] Prompt.   {} chars -> {} prompt tokens ({})",
                text.chars().count(),
                ids.len(),
                ids.iter()
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            );
            Some(
                ids.iter()
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
            )
        }
        (Some(_), None) => anyhow::bail!("package has no tokenizer blob; use --prompt-ids"),
        (None, _) => prompt_ids.map(|s| s.to_string()),
    };
    if let Some(ids) = prompt_ids_owned.as_deref() {
        let tokens: Vec<i64> = ids
            .split(',')
            .filter_map(|v| v.trim().parse::<i64>().ok())
            .collect();
        let req = ember_core::frame::Request {
            token_ids: tokens,
            max_new_tokens,
            temperature,
            top_p,
            top_k,
        };
        // The package's input guard applies to caller-supplied ids too. The
        // rendered-prompt path above runs it; `--prompt-ids` bypassed it, so a
        // text-only package accepted its excluded placeholder whenever the
        // caller supplied the ids directly.
        if let Some(contracts) = contracts.as_ref() {
            let ids: Vec<u32> = req.token_ids.iter().map(|t| *t as u32).collect();
            crate::serve::refuse_rejected_prompt_tokens(
                &ids,
                &contracts.model.frontend.rejected_tokens,
            )?;
        }
        // The last prefill graph in the launch list bounds how many tokens its
        // chunk can carry, so a prompt longer than the capture's tail grows that
        // chunk instead of being rejected.
        let last_prefill_capacity: Option<usize> = graphs
            .unwrap_or(DEFAULT_SEQUENCE)
            .split(',')
            .map(|s| s.trim())
            .rfind(|s| s.starts_with("prefill"))
            .and_then(|g| g.trim_start_matches("prefill").parse::<usize>().ok());
        if contract {
            let contracts = contracts.as_ref().ok_or_else(|| {
                anyhow::anyhow!("{} carries no model contract", package.display())
            })?;
            let ids: Vec<u32> = req.token_ids.iter().map(|t| *t as u32).collect();
            // The same admission the HTTP seam runs: the package's declared image
            // limits, bucket coverage for every image (no largest-bucket
            // fallback), and the rendered prompt's image runs. This is what stops
            // `ember infer --contract --image A --image B` from staging a ladder
            // the server would refuse.
            crate::contract_stage::admit_image_request(contracts, &ids, &vision_all)?;
            // No --graphs: the package's own contracts say which graphs a request
            // needs, so the ladder is derived from them.
            let budget = req.max_new_tokens.unwrap_or(16) as u32;
            let vision_slice: Vec<ember_core::VisionInputs> = vision_all.clone();
            let mut windows: Vec<Option<(usize, usize)>> = Vec::new();
            let ladder: Vec<String> = match graphs {
                Some(list) => list
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect(),
                // An image adds a vision launch; the derivation owns that decision so
                // the CLI and the server cannot disagree about where it goes.
                None if mtp => {
                    let (l, w) = crate::contract_stage::default_ladder_publisher(
                        contracts,
                        ids.len(),
                        budget,
                        prefill_split.unwrap_or(0),
                    )?;
                    windows = w;
                    l
                }
                None if !vision_all.is_empty() || audio_inputs.is_some() => {
                    crate::contract_stage::default_ladder_with_images(
                        contracts,
                        ids.len(),
                        budget,
                        &vision_all,
                        audio_inputs.as_ref(),
                    )?
                }
                None => crate::contract_stage::default_ladder(contracts, ids.len(), budget)?,
            };
            // The request's own sampling parameters, not the defaults: a ladder
            // that stages temperature 0.7 while the caller asked for greedy
            // samples a different token and looks like a broken model.
            let sampling = ember_core::stage::Sampling {
                temperature: req.temperature.unwrap_or(0.7),
                top_p: req.top_p.unwrap_or(0.95),
                top_k: req.top_k.unwrap_or(20),
                ..Default::default()
            };
            derived = Some(ladder.clone());
            let names: Vec<&str> = ladder.iter().map(String::as_str).collect();
            let (frame, reports) = crate::contract_stage::ladder_with_audio(
                contracts,
                plan,
                &names,
                &ids,
                None,
                req.max_new_tokens.unwrap_or(16) as u32,
                &sampling,
                &vision_slice,
                audio_inputs.as_ref(),
                &windows,
                crate::contract_stage::Placement::default(),
            )?;
            fr = frame;
            println!(
                "[    OK    ] Stage.     prompt {} tokens -> {} launches, {} write(s), {} B, from the package's contracts",
                ids.len(),
                fr.launches,
                fr.writes.len(),
                reports.iter().map(|r| r.bytes).sum::<usize>()
            );
            for r in &reports {
                if !r.skipped.is_empty() {
                    println!(
                        "[    WARN  ] Stage.     {} skips {} (no value this build derives)",
                        r.graph,
                        r.skipped.join(", ")
                    );
                }
            }
        } else if synth {
            let ids: Vec<u32> = req.token_ids.iter().map(|t| *t as u32).collect();
            // The eos pair is the template's: the manifest's token section does
            // not parse to usable ids for this package.
            let resume = match resume_from {
                Some(spec) => {
                    let (slot, consumed) = spec
                        .split_once(':')
                        .ok_or_else(|| anyhow::anyhow!("--resume-from wants <slot>:<consumed>"))?;
                    Some(ember_core::stage::ResumeSpec {
                        slot: slot.parse()?,
                        consumed: consumed.parse()?,
                        // The first frame's highest snapshot destination plus one,
                        // which is what the warm capture stages (1 -> 5).
                        dest: fr
                            .writes
                            .iter()
                            .filter(|w| w.buffer == "state_destination_slots")
                            .filter_map(|w| w.int64s())
                            .flatten()
                            .max()
                            .unwrap_or(3)
                            + 1,
                        generation: 2,
                    })
                }
                None => None,
            };
            let spec_synth = ember_core::SynthSpec {
                generation: 1,
                page_slot: std::env::var("EMBER_PAGE_SLOT")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0),
                tokens: &ids,
                max_new_tokens: req.max_new_tokens.unwrap_or(16) as u32,
                sampling: ember_core::stage::Sampling {
                    temperature: req.temperature.unwrap_or(0.7),
                    top_p: req.top_p.unwrap_or(0.95),
                    top_k: req.top_k.unwrap_or(20),
                    ..Default::default()
                },
                eos_ids: Vec::new(),
                image: vision.as_ref(),
                capacities: graphs
                    .unwrap_or(DEFAULT_SEQUENCE)
                    .split(',')
                    .filter_map(|g| {
                        let g = g.trim();
                        g.strip_prefix("prefill")
                            .and_then(|n| n.parse::<usize>().ok())
                    })
                    .fold(None::<(usize, usize)>, |acc, n| match acc {
                        None => Some((n, n)),
                        Some((a, _)) => Some((a, n)),
                    }),
                prefix_tokens,
                resume,
                start_seq: 0,
                page_tokens,
            };
            if std::env::var("EMBER_TRACE_SYNTH").is_ok() {
                eprintln!(
                    "[synth] graphs={:?} caps={:?} tokens={} image={}",
                    graphs,
                    spec_synth.capacities,
                    ids.len(),
                    spec_synth.image.is_some()
                );
            }
            fr = ember_core::synthesize(&template, dir, plan, &spec_synth)?;
            // Buffers the template never staged (the vision tensors) come back
            // without an address; resolve them through the plan.
            for w in fr.writes.iter_mut().filter(|w| w.addr == 0) {
                if let Some(b) = plan.buffers.iter().find(|b| b.name == w.buffer) {
                    if let Some(dev) = b.device.as_ref() {
                        if let Some(a) = plan.allocations.iter().find(|a| &a.name == dev) {
                            w.addr = a.va + b.offset.unwrap_or(0) + w.offset;
                        }
                    }
                }
            }
            println!(
                "[    OK    ] Synthesize.  prompt {} tokens -> {} launches, {} writes",
                ids.len(),
                fr.launches,
                fr.writes.len()
            );
        } else {
            let changed = fr.retarget_with_capacity(&req, last_prefill_capacity)?;
            println!(
                "[    OK    ] Retarget.  prompt {} tokens, {} staging write(s) rewritten",
                req.token_ids.len(),
                changed
            );
        }
    }
    // A synthesized request knows its budget, so the loop drives itself unless
    // the caller asked for a specific number of steps.
    let decode_steps = decode_steps.or(if contract {
        // A contract ladder stages its own decode launches, so there is nothing
        // to drive past the frame's end.
        Some(0)
    } else if synth && spec_steps.is_none() {
        Some(max_new_tokens.unwrap_or(16).max(1) as usize + 2)
    } else {
        None
    });
    if !fr.unresolved.is_empty() {
        bail!(
            "{} writes land outside every declared buffer: {:?}",
            fr.unresolved.len(),
            fr.unresolved
        );
    }

    let ladder_text: String;
    let names: Vec<&str> = match (&derived, graphs) {
        (Some(list), _) => list.iter().map(String::as_str).collect(),
        (None, Some(list)) => {
            ladder_text = list.to_string();
            ladder_text
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect()
        }
        (None, None) => DEFAULT_SEQUENCE.split(',').map(str::trim).collect(),
    };
    // A shorter list is a diagnostic, not an error: launching the first k graphs
    // of a frame is how a hang is bisected (the frame still stages block k).
    // A frame can need more launches than --graphs names (a long prompt takes one
    // prefill per bucket plus a snapshot after each); launching fewer would drop the
    // tail of the prompt silently.
    if names.len() < fr.launches {
        bail!(
            "frame needs {} launches but --graphs lists {}; add {} more prefill/snapshot names",
            fr.launches,
            names.len(),
            fr.launches - names.len()
        );
    }
    let launches = names.len().min(fr.launches);
    let staged: Vec<usize> = match blocks {
        Some(list) => {
            let v: Vec<usize> = list
                .split(',')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(|s| s.parse::<usize>())
                .collect::<std::result::Result<_, _>>()
                .with_context(|| format!("parsing --blocks {list}"))?;
            if v.len() < launches {
                bail!("--blocks names {} blocks for {launches} launches", v.len());
            }
            v
        }
        None => (0..launches).collect(),
    };

    println!(
        "frame {}: {} writes in {} blocks; {} of {} launches: {}",
        frame_path
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "synthesized".into()),
        fr.writes.len(),
        fr.launches + 1,
        launches,
        fr.launches,
        names[..launches].join(" -> ")
    );

    // The trace is loaded and checked before the GPU is touched: a layout that
    // does not parse is a fixture bug, not a hardware problem.
    let vmm = match vmm {
        Some(p) => {
            let text = std::fs::read_to_string(p)
                .with_context(|| format!("reading VMM trace {}", p.display()))?;
            Some(ember_core::parse_vmm(&text)?)
        }
        None => None,
    };

    let t0 = std::time::Instant::now();
    let mut s = prepare_session_with(
        package,
        publisher,
        namespace,
        gpu,
        skip_upload,
        vmm.as_ref(),
        rank,
    )?;
    println!(
        "[    OK    ] Load.  {:.1} GiB · {} modules · {:.1}s",
        ember_core::LoadPlan::gib(s.plan.stored_bytes),
        s.modules.len(),
        t0.elapsed().as_secs_f32()
    );
    if let Some(line) = crate::session::load_io_line(&s.load_io) {
        println!("{line}");
    }

    // `infer` replays one frame and bounds no page window: it has no server to answer
    // with a `context_limit`, so the layout is only observed here.
    let (_declared, mut hygiene_boot) = map_cache_and_patch(
        &mut s,
        vmm.as_ref(),
        patches.map(|p| p.as_path()),
        no_cache,
        0,
        None,
        hygiene,
    )?;
    if hygiene.zeroes_at_boot() {
        hygiene_boot.finish(&s.cuda, hygiene, 0)?;
    }

    // Build every distinct graph once; the sequence reuses `snapshot1`.
    let mut built = build_graphs(&mut s, &names[..launches], namespace)?;
    crate::logits_gather::log_boot_line(&mut s);
    // The one value a contract-built frame cannot know in advance: a decode step
    // consumes the token the previous launch sampled, so it is patched in as the
    // loop learns it.
    let mut last_sample: i64 = -1;

    if no_launch {
        println!(
            "[    OK    ] Built {} graphs (no launch requested)",
            built.len()
        );
        return Ok(());
    }

    // Diagnostic pokes: EMBER_POKE="0xva:u32,u32,..." writes little-endian u32s at
    // a device address before the first launch. Used to pre-seed a pipeline
    // counter that a graph waits on, when the counter would normally be produced
    // by work this replay does not perform.
    // Diagnostic: EMBER_POKE_FILE="0xva=/path[;0xva=/path]" copies a file into
    // device memory before the first launch. It is how a buffer that the
    // publisher fills from work this replay does not perform - the Engram row
    // cache, for one - can be supplied from a capture and tested end to end.
    crate::apply_poke_file(&s)?;

    if let Ok(v) = std::env::var("EMBER_POKE") {
        for (va, bytes) in diag::u32_pokes(&v)? {
            s.cuda.copy_htod(va, &bytes)?;
            println!("[    OK    ] Poke.  {va:#x} <- {} bytes", bytes.len());
        }
    }

    if let Ok(path) = std::env::var("EMBER_DUMP_FRAME") {
        let mut out = String::new();
        for w in &fr.writes {
            out.push_str(&format!(
                "{} {} {} {} {:#x} {}\n",
                w.launch,
                w.buffer,
                w.offset,
                w.len,
                w.addr,
                w.data
                    .as_ref()
                    .map(|d| d.iter().map(|b| format!("{b:02x}")).collect::<String>())
                    .unwrap_or_default()
            ));
        }
        std::fs::write(path, out)?;
    }
    let mut generated: Vec<u32> = Vec::new();

    // Stage, launch, repeat: writes after launch k are the frame for launch k+1.
    let stream = s.cuda.stream_create()?;
    let t = std::time::Instant::now();
    let mut staged_writes = 0usize;
    let mut staged_bytes = 0usize;
    // Diagnostic: EMBER_DUMP_AFTER="0xva:len,..." dumps the same device windows
    // after every launch, in the publisher hook's `LDump[n]` format, so the two
    // processes can be diffed launch by launch instead of only at the end.
    let mut per_launch: Vec<(u64, usize)> = match std::env::var("EMBER_DUMP_AFTER") {
        Ok(v) if !v.trim().is_empty() => parse_windows(&v)?,
        _ => Vec::new(),
    };
    // An unmapped window does not return a CUDA error from cuMemcpyDtoH - it
    // faults the process, taking the whole replay with it. Drop uncovered
    // windows up front, with a line that says so.
    // With no VMM trace the mapped ranges are the plan's own allocations, and a
    // window outside them has to be dropped for the same reason: a mis-typed
    // address faults the process instead of reporting anything.
    // `EMBER_DUMP_ONLY=<launch>[,<launch>...]` restricts the per-launch dumps
    // to the listed launch ordinals (0-based). A 717-node audio graph otherwise
    // emits a gigabyte of hex to find one divergent block.
    let dump_only: Option<std::collections::HashSet<usize>> = std::env::var("EMBER_DUMP_ONLY")
        .ok()
        .map(|v| v.split(',').filter_map(|p| p.trim().parse().ok()).collect());
    per_launch.retain(|(va, n)| {
        let end = va.saturating_add(*n as u64);
        let mapped = match vmm.as_ref() {
            Some(v) => v.covers(*va, *n as u64),
            None => s
                .plan
                .allocations
                .iter()
                .any(|a| a.size > 0 && *va >= a.va && end <= a.va + a.size),
        };
        if !mapped {
            eprintln!(
                "[  warn  ] EMBER_DUMP_AFTER window {va:#x}..{end:#x} is not mapped; skipped"
            );
        }
        mapped
    });
    // Speculative rounds stage their PLE rows from the mailbox, which is only
    // populated once the prefill has posted this request's n-grams.
    let hash_va = match ember_core::RequestFrame::address(&s.dir, "ple_hashes") {
        Some((dev, off)) => s
            .plan
            .allocations
            .iter()
            .find(|a| a.name == dev)
            .map(|a| a.va + off),
        None => None,
    };
    let mut ple_table = s
        .pkg
        .metadata_of(&s.man_raw)
        .ok()
        .and_then(|m| ember_core::PleTable::from_metadata(&m).ok());
    for (k, &block) in staged.iter().enumerate().take(launches) {
        // Host-memory staging for this launch: the PLE/Engram mailbox is written
        // by the host with plain stores, so it never shows up as an HtoD. The
        // captured bytes go straight into our own mapping of the same VA.
        for h in fr.host_for(k + 1) {
            // A staging record names its own destination address. It is a host
            // write only when the plan mapped that whole range as process host
            // memory: `is_mapped_host_range` applies the loader's predicate and
            // the allocation's mapped size, so neither a device allocation nor
            // a range that runs past a mapped host allocation can match.
            if !s.plan.is_mapped_host_range(h.addr, h.bytes.len() as u64) {
                bail!(
                    "host stage at {:#x} is outside every mapped host allocation",
                    h.addr
                );
            }
            // SAFETY: the range is inside an allocation `map_host_at` mapped
            // with `mmap` at this VA in this process (the plan refuses a
            // non-page-aligned or zero-sized host allocation, so the mapping
            // exists, and `h.bytes.len()` was bounds-checked against it just
            // above. The kernel may also write the same range, but this is the
            // replay staging point where the host is the writer; the bytes are
            // plain data and the destination is not borrowed by Rust.
            unsafe {
                std::ptr::copy_nonoverlapping(h.bytes.as_ptr(), h.addr as *mut u8, h.bytes.len());
            }
            staged_writes += 1;
            staged_bytes += h.bytes.len();
        }
        // A staging copy issued on a stream other than the graph's is not
        // ordered against the launch: the publisher issues its PLE staging that
        // way, and its own launch-boundary dumps show the data had not landed
        // when the graph ran. Such writes are applied *after* the launch - the
        // bytes still land, just not in front of the kernels that read the same
        // buffer. Writing them early is what fed a dequantiser E4M3 NaN bytes
        // the publisher never saw.
        // Where a cross-stream copy lands relative to the launch is a race in
        // the publisher itself: every staging copy is issued on its staging
        // stream and none of them share the graph stream, yet the graphs
        // generally see them. Applying them in log order reproduces six request
        // shapes exactly; deferring them to after the launch fixes the 64-token
        // one and breaks a 10-token one. So the policy is a switch, not a
        // verdict, and the default is the order that is verified on more cases.
        // EMBER_SKIP_STAGING=<buffer>[,<buffer>]: do not apply the host's copies
        // for a buffer, as a diagnostic. Nothing is skipped by default. The list
        // exists because `ple_scales` used to be here: the template carried rows
        // for the capture's own token, and staging them against mailbox-sourced
        // weights fed the dequantiser mismatched scales. Both planes now come
        // from the same mailbox fetch, which is what the publisher's own
        // `Requests::Device` handshake does (helios/src/engram.rs).
        let round = speculative_width(names[k]);
        let block_writes: Vec<&ember_core::FrameWrite> = fr.block(block);
        // A block's PLE rows are request data, not protocol. The publisher asks
        // the runtime for them through the hash mailbox (`Requests::Device`) and
        // uploads both planes of the fetched rows just before the launch, so a
        // synthesized block does the same: decode steps included, where the rows
        // belong to the token the previous launch sampled. A replayed capture
        // has no mailbox and keeps its own bytes.
        let ple_row =
            |w: &ember_core::FrameWrite| w.buffer == "ple_weights" || w.buffer == "ple_scales";
        let (kept, _skipped): (Vec<_>, Vec<_>) = block_writes
            .into_iter()
            .partition(|w| !skip_staging(w, &s.dir) || ple_row(w));
        let mut rows: Option<(Vec<u8>, Vec<u8>)> = None;
        for w in kept {
            let va = staging_va(w, &s.plan, &s.dir)?;
            // The capture's copy-proposal fields already encode "no proposals":
            // ids -1, count 0, expected_consumed -1, generation 0. Leaving them
            // alone is what the publisher itself stages for this request shape;
            // blanket-zeroing them silently turned expected_consumed into 0.
            let data = if ple_row(w) {
                let width = round.unwrap_or(1);
                let (table, hash_va) = match (ple_table.as_mut(), hash_va) {
                    (Some(table), Some(hash_va)) => (table, hash_va),
                    _ => bail!("PLE rows need a PLE table and a hash mailbox"),
                };
                if rows.is_none() {
                    rows = staging_rows(&mut s, table, hash_va, width)?;
                }
                match rows.as_ref() {
                    Some((weights, scales)) if w.buffer == "ple_weights" => weights.clone(),
                    Some((_, scales)) if w.buffer == "ple_scales" => scales.clone(),
                    // Empty mailbox (a replayed capture): keep the frame's bytes.
                    _ => w.data.clone().unwrap_or_else(|| vec![0u8; w.len]),
                }
            } else if contract && w.buffer == "pending_token_ids" && last_sample >= 0 {
                if w.len == 8 {
                    last_sample.to_le_bytes().to_vec()
                } else {
                    (last_sample as i32).to_le_bytes().to_vec()
                }
            } else {
                match &w.data {
                    Some(d) => d.clone(),
                    None => vec![0u8; w.len],
                }
            };
            s.cuda
                .copy_htod(va, &data)
                .with_context(|| format!("staging {} ({} B at {va:#x})", w.buffer, data.len()))?;
            if std::env::var("EMBER_STAGE_TRACE").is_ok() {
                println!(
                    "[stage] block {block} {:<28} {:>7} B at {va:#x} off {}",
                    w.buffer,
                    data.len(),
                    w.offset
                );
            }
            staged_writes += 1;
            staged_bytes += data.len();
        }
        let name = names[k];
        // Diagnostic: EMBER_TRACE turns this launch into a record-by-record scan
        // of a device window instead of a single graph launch.
        if let Some((tva, tlen, tfrom, tto, tstep)) = trace_spec(name) {
            let man_raw = s.man_raw.clone();
            let meta = s.pkg.metadata_of(&man_raw)?;
            let g = s.pkg.graph(&meta, &s.pk, namespace, name)?;
            trace_graph(&mut s, &g, name, tva, tlen, tfrom, tto, tstep, stream)?;
            continue;
        }
        // Diagnostic: EMBER_SPLIT_* runs this graph as two launches with host
        // writes in between, to test whether a mid-graph buffer is load-bearing.
        if let Some(spec) = split_spec(name) {
            let (at, pokes) = (spec.at, spec.pokes);
            let man_raw = s.man_raw.clone();
            let meta = s.pkg.metadata_of(&man_raw)?;
            let g = s.pkg.graph(&meta, &s.pk, namespace, name)?;
            let mut prev = 0usize;
            let mut segments = 0usize;
            for stop in at.iter().copied().chain(std::iter::once(usize::MAX)) {
                let seg = build_graph_with(&mut s, &g, name, stop, &[], prev)?;
                s.cuda.graph_launch(seg, stream)?;
                s.cuda
                    .stream_sync(stream)
                    .with_context(|| format!("split segment [{prev},{stop}) of {name}"))?;
                s.cuda.graph_exec_destroy(seg)?;
                segments += 1;
                if stop != usize::MAX {
                    for (va, val) in &pokes {
                        s.cuda.copy_htod(*va, &val.to_le_bytes())?;
                    }
                }
                prev = stop;
            }
            println!(
                "[    OK    ] Split {name} into {segments} segment(s) at {at:?}, poked {} word(s)",
                pokes.len()
            );
            continue;
        }
        let exec = built[name];
        if std::env::var("EMBER_STAGE_TRACE").is_ok() {
            eprintln!("[trace] launching {name} (block {block}, exec {exec:#x})");
        }
        s.cuda.graph_launch(exec, stream)?;
        // Sync after every launch: a fault then belongs to the launch that
        // caused it rather than surfacing on the next copy.
        if std::env::var("EMBER_STAGE_TRACE").is_ok() {
            eprintln!("[trace] launched {name}; syncing");
        }
        s.cuda
            .stream_sync(stream)
            .with_context(|| format!("launch {} ({name})", k + 1))?;
        if std::env::var("EMBER_STAGE_TRACE").is_ok() {
            eprintln!("[trace] {name} synced");
        }
        // Read the sampler's slot and the completion record after every step: a
        // -1 that never changes says the graph never wrote one, while a value
        // that changes and then returns to -1 says something cleared it.
        let pending = read_pending(&s, 0);
        // The launch's publications come from its record vector below: the
        // pending slot carries the same last token, so collecting both would
        // publish every launch's final token twice.
        // The sampler hands its token to a memcpy node through the staging arena
        // (`device-540+0`), so read that word too: it separates "the sampler never
        // ran" from "the copy to the pending slot did not".
        //
        // Both addresses belong to the *reference* package's layout. Another
        // lane's package has nothing mapped there - the VAs are reserved
        // PROT_NONE - and reading them faults the whole process, which is what
        // looked like "init1 crashes" for a package built by another packager.
        // Covered means the address is inside an allocation this plan mapped.
        let covered = |va: u64| {
            s.plan
                .allocations
                .iter()
                .any(|a| va >= a.va && va + 8 <= a.va + a.size)
        };
        let arena = if covered(0x08128e200000) {
            read_at(&s, 0x08128e200000)? as i64
        } else {
            i64::MIN
        };
        // prefill256's bind copies the token from arena + 0x400.
        let arena400 = if covered(0x08128e200400) {
            read_at(&s, 0x08128e200400)? as i64
        } else {
            i64::MIN
        };
        let copy_count = read_i64(&s, "copy_token_count").unwrap_or(i64::MIN);
        let rec = read_record(&s)?;
        // A launch publishes through the record's token vector; collecting it
        // here is what makes the speculative frame produce text at all.
        let record_tokens = crate::session::read_record_tokens(&s, 0)?;
        generated.extend(record_tokens.iter().copied());
        if contract {
            last_sample = feedback_token(&record_tokens, pending);
            // A staged request has no host reader behind the Engram mailbox, so the
            // rows the launch just asked for are fetched and staged here, before the
            // next launch consumes them. A package without an Engram table, or a
            // ladder that never runs the graphs that publish requests, costs one copy
            // back and nothing else.
            // Opt-in for now: the read-back of the mailbox faults this package's
            // context after a launch, and the row server is only needed by a ladder
            // that runs the Engram graphs (--mtp), which is not finished either.
            // Turning it on is a measurement, not a default.
            if std::env::var("EMBER_SERVE_PLE").is_err() {
                // off
            } else if let Some(table) = ple_table.as_mut() {
                match crate::session::serve_ple_rows(&mut s, table, round.unwrap_or(1)) {
                    Ok(0) => {}
                    Ok(n) => println!("[    OK    ] Ple.     served {n} row(s)"),
                    Err(e) => eprintln!("[  warn  ] ple: {e}"),
                }
            }
        }
        // host-0 is ordinary host memory in our process, so the snapshot's
        // system-scope atomic can be checked directly: if this value moves, the
        // atomic executed and the fault lies elsewhere.
        // Same for the host mailbox: it exists only where the plan maps host
        // memory. Dereferencing the fixed reference address on a package without
        // one would fault, so the range is checked against the same predicate
        // the loader used before any read happens.
        const HOST_ATOMIC_VA: u64 = 0xc0000080000;
        let host_atomic = if s
            .plan
            .is_mapped_host_range(HOST_ATOMIC_VA, std::mem::size_of::<u64>() as u64)
        {
            // SAFETY: `is_mapped_host_range` proved the eight bytes are inside
            // an allocation `map_host_at` mapped at this VA with `mmap`, so the
            // page table has a live anonymous mapping there. The read is
            // volatile because the device is the writer: this diagnostic
            // observes the mailbox word after a launch and must not be elided
            // or reordered by the compiler. Every bit pattern is a valid u64.
            unsafe { std::ptr::read_volatile(HOST_ATOMIC_VA as *const u64) }
        } else {
            0
        };
        println!(
            "{}[    OK    ] Launch {}.  {name:<16} pending={pending:<7} rec={},{},{},{} hostatomic={} arena0={} arena400={} copy_count={} {:.1}s",
            {
                // The maintenance kernel's inputs, printed before each launch so
                // a rejected snapshot (error 8) can be traced to the field that
                // made it invalid.
                let mut line = String::new();
                if std::env::var("EMBER_TRACE_STATE").is_ok() && name.starts_with("snapshot") {
                    for buf in [
                        "admission_count",
                        "state_num_ops",
                        "admission_slots",
                        "admission_generations",
                        "request_state_rows",
                        "row_generations",
                        "state_request_slots",
                        "state_source_slots",
                        "state_destination_slots",
                        "state_operation",
                        "state_expected_consumed",
                    ] {
                        if let Ok(v) = read_i64(&s, buf) {
                            line.push_str(&format!("{buf}={v} "));
                        }
                    }
                    line.push('\n');
                }
                line
            },
            k + 1,
            rec.0,
            rec.1,
            rec.2,
            rec.3,
            host_atomic,
            arena,
            arena400,
            copy_count,
            t.elapsed().as_secs_f32()
        );
        if dump_only.as_ref().is_some_and(|set| !set.contains(&k)) {
            continue;
        }
        for (va, n) in &per_launch {
            let mut b = vec![0u8; *n];
            match s.cuda.copy_dtoh(&mut b, *va) {
                Ok(()) => println!("{}", ldump_line(k + 1, *va, &b)),
                Err(e) => println!("LDump[{}] addr={:#x} len={} unreadable: {e}", k + 1, va, n),
            }
        }
    }

    // The generation loop. Everything above replays a captured launch list;
    // this drives `decode1` past the capture: the GPU posts the sixteen PLE
    // hashes of the token it embedded, we fetch those rows from the package's
    // planes, stage them with the ten-write decode block and launch again. The
    // token itself never leaves the device.
    if let Some(extra) = decode_steps.filter(|n| *n > 0) {
        // The continuation re-stages whichever block advances the request one
        // step: decode1 on the no-MTP path, the last speculative round on the
        // publisher's default path. Requiring decode1 by name made the MTP
        // template unusable, which is the mode the publisher actually serves.
        let tblock = names
            .iter()
            .zip(staged.iter())
            .take(launches)
            .find(|(n, _)| **n == "decode1")
            .or_else(|| {
                names
                    .iter()
                    .zip(staged.iter())
                    .take(launches)
                    .rev()
                    .find(|(n, _)| ember_core::mtp::is_speculative_name(n))
            })
            .map(|(_, b)| *b)
            .ok_or_else(|| {
                anyhow::anyhow!("--decode-steps needs a decode1 or speculative launch in --graphs")
            })?;
        let template: Vec<ember_core::FrameWrite> = fr.block(tblock).into_iter().cloned().collect();
        let table = ember_core::PleTable::from_metadata(&s.pkg.metadata_of(&s.man_raw)?)?;
        let hash_va = {
            let (dev, off) = ember_core::RequestFrame::address(&s.dir, "ple_hashes")
                .ok_or_else(|| anyhow::anyhow!("ple_hashes has no device backing"))?;
            let alloc = s
                .plan
                .allocations
                .iter()
                .find(|a| a.name == dev)
                .ok_or_else(|| anyhow::anyhow!("unknown allocation {dev}"))?;
            alloc.va + off
        };
        // Continue the frame's sequence rather than the template block's: the
        // synthesized frame already spent one submission per launch, and a
        // repeated sequence makes the runtime reject the record as stale.
        let mut sub = fr
            .writes
            .iter()
            .filter(|w| w.buffer == "submission_sequence")
            .filter_map(|w| {
                w.data
                    .as_ref()
                    .and_then(|d| d.get(..8))
                    .map(|d| i64::from_le_bytes(d.try_into().unwrap()))
            })
            .max()
            .unwrap_or(0);
        // The step's graph: decode1 on the no-MTP path, the speculative round
        // the block came from on the publisher's default path.
        let step_name = names
            .iter()
            .zip(staged.iter())
            .take(launches)
            .nth(tblock)
            .map(|(n, _)| *n)
            .unwrap_or("decode1");
        let exec = built[step_name];
        println!(
            "[    OK    ] Loop.  {} extra decode step(s) from hash mailbox {hash_va:#x}",
            extra
        );
        for step in 1..=extra {
            let mut hb = vec![0u8; 16 * 8];
            s.cuda
                .copy_dtoh(&mut hb, hash_va)
                .with_context(|| format!("reading ple_hashes for loop step {step}"))?;
            let ids: Vec<u64> = hb
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            if ids.iter().all(|&x| x == 0) {
                println!("[  warn  ] loop step {step}: hash mailbox is empty; stopping");
                break;
            }
            let (weights, scales) = table.fetch_rows(&mut s.pkg, std::slice::from_ref(&ids))?;
            sub += 1;
            for w in &template {
                let mut data = w.data.clone().unwrap_or_else(|| vec![0u8; w.len]);
                match w.buffer.as_str() {
                    "submission_sequence" => data = sub.to_le_bytes().to_vec(),
                    "ple_weights" => data = weights.clone(),
                    "ple_scales" => data = scales.clone(),
                    _ => {}
                }
                let va = staging_va(w, &s.plan, &s.dir)?;
                s.cuda.copy_htod(va, &data).with_context(|| {
                    format!("loop staging {} ({} B at {va:#x})", w.buffer, data.len())
                })?;
            }
            s.cuda.graph_launch(exec, stream)?;
            s.cuda
                .stream_sync(stream)
                .with_context(|| format!("loop step {step} (decode1)"))?;
            let pending = read_pending(&s, 0);
            let rec = read_record_full(&s, 0)?;
            println!(
                "[    OK    ] Loop {step}/{extra}.  decode1  pending={pending:<7} rec={},{},{},{} status={}",
                rec.0, rec.1, rec.2, rec.3, rec.5
            );
            if pending >= 0 {
                generated.push(pending as u32);
            }
            // The graph decides when the request is done: status >= 2 is
            // finished (3 is a failure), and the runtime stops on either. The
            // token budget is the fallback the runtime also applies.
            if rec.5 >= 2 {
                println!(
                    "[    OK    ] Stop.    status={} after {step} step(s){}",
                    rec.5,
                    if rec.5 == 3 {
                        format!(" (error {})", rec.6)
                    } else {
                        String::new()
                    }
                );
                break;
            }
        }
        // Text out: the loop's own tokens, decoded with the package's tokenizer.
        if let Some(blob) = tokenizer_blob.as_ref() {
            let tok = ember_core::Tokenizer::from_json(blob)?;
            println!("[    OK    ] Output.   {}", tok.decode(&generated)?);
        }
    }
    // The first generated token is published by the last prefill launch, not by
    // the loop: include it so the decoded text starts where the publisher's does.

    // The speculative loop: same mailbox, but each step verifies `spec_width`
    // drafts, so the block carries width x 1,280 B of weights and width x 160 B
    // of scales and `query_lengths` is the width. Measured against the publisher:
    // staged(k) == fetch(mailbox[0.. width*16]) exactly, for widths 6..1.
    if let Some(extra) = spec_steps {
        let name = format!("speculative1x{spec_width}");
        let tblock = names
            .iter()
            .zip(staged.iter())
            .take(launches)
            .find(|(n, _)| **n == name)
            .map(|(_, b)| *b)
            .or_else(|| {
                names
                    .iter()
                    .zip(staged.iter())
                    .take(launches)
                    .find(|(n, _)| ember_core::mtp::is_speculative_name(n))
                    .map(|(_, b)| *b)
            })
            .ok_or_else(|| {
                anyhow::anyhow!("--spec-steps needs a speculative launch in --graphs")
            })?;
        let template: Vec<ember_core::FrameWrite> = fr.block(tblock).into_iter().cloned().collect();
        let table = ember_core::PleTable::from_metadata(&s.pkg.metadata_of(&s.man_raw)?)?;
        let hash_va = {
            let (dev, off) = ember_core::RequestFrame::address(&s.dir, "ple_hashes")
                .ok_or_else(|| anyhow::anyhow!("ple_hashes has no device backing"))?;
            let alloc = s
                .plan
                .allocations
                .iter()
                .find(|a| a.name == dev)
                .ok_or_else(|| anyhow::anyhow!("unknown allocation {dev}"))?;
            alloc.va + off
        };
        // Continue the frame's sequence, not the template block's: the frame
        // already spent one submission per launch, and reusing a number makes
        // the runtime treat the record as stale.
        let mut sub = fr
            .writes
            .iter()
            .filter(|w| w.buffer == "submission_sequence")
            .filter_map(|w| {
                w.data
                    .as_ref()
                    .and_then(|d| d.get(..8))
                    .map(|d| i64::from_le_bytes(d.try_into().unwrap()))
            })
            .max()
            .unwrap_or(0);
        println!(
            "[    OK    ] Spec loop.  {} step(s), width {}{}",
            extra,
            spec_width,
            if spec_auto { " (adaptive)" } else { "" }
        );
        let mut width = spec_width;
        let mut produced = read_record(&s)?.3.max(0);
        // The budget the request was admitted with: stop when it is spent rather
        // than spending another launch on a step that cannot publish.
        let budget = fr
            .block(staged.iter().copied().next().unwrap_or(0))
            .into_iter()
            .find(|w| w.buffer == "admission_max_new_tokens")
            .and_then(|w| w.data.as_ref())
            .and_then(|d| d.get(..8))
            .map(|d| i64::from_le_bytes(d.try_into().unwrap()))
            .unwrap_or(0);
        for step in 1..=extra {
            if budget > 0 && produced >= budget {
                println!("[    OK    ] Spec.  budget of {budget} tokens reached; stopping");
                break;
            }
            let graph = format!("speculative1x{width}");
            // Widths the adaptive policy reaches for may not be in --graphs yet;
            // build them on demand rather than making the caller enumerate a
            // policy's range up front.
            let exec = match built.get(&graph) {
                Some(e) => *e,
                None => {
                    let man_raw = s.man_raw.clone();
                    let meta = s.pkg.metadata_of(&man_raw)?;
                    let g = s.pkg.graph(&meta, &s.pk, namespace, &graph)?;
                    let e = build_graph(&mut s, &g, &graph)?;
                    println!("[    OK    ] Instantiate {graph} (on demand)");
                    built.insert(graph.clone(), e);
                    e
                }
            };
            let n_hashes = width * 16;
            let mut hb = vec![0u8; n_hashes * 8];
            s.cuda
                .copy_dtoh(&mut hb, hash_va)
                .with_context(|| format!("reading ple_hashes for spec step {step}"))?;
            let ids: Vec<u64> = hb
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            if ids.iter().all(|&x| x == 0) {
                println!("[  warn  ] spec step {step}: hash mailbox is empty; stopping");
                break;
            }
            let (weights, scales) = table.fetch_rows(&mut s.pkg, std::slice::from_ref(&ids))?;
            sub += 1;
            for w in &template {
                let mut data = w.data.clone().unwrap_or_else(|| vec![0u8; w.len]);
                match w.buffer.as_str() {
                    "submission_sequence" => data = sub.to_le_bytes().to_vec(),
                    "ple_weights" => data = weights.clone(),
                    "ple_scales" => data = scales.clone(),
                    "query_lengths" => {
                        // width, then zero padding as captured.
                        let mut d = vec![0u8; w.len.max(4)];
                        d[..4].copy_from_slice(&(width as i32).to_le_bytes());
                        data = d;
                    }
                    _ => {}
                }
                let va = staging_va(w, &s.plan, &s.dir)?;
                s.cuda.copy_htod(va, &data).with_context(|| {
                    format!("spec staging {} ({} B at {va:#x})", w.buffer, data.len())
                })?;
            }
            s.cuda.graph_launch(exec, stream)?;
            s.cuda
                .stream_sync(stream)
                .with_context(|| format!("spec step {step} ({graph})"))?;
            let pending = read_pending(&s, 0);
            let rec = read_record(&s)?;
            generated.extend(crate::session::read_record_tokens(&s, 0)?);
            let accepted = rec.3 - produced;
            produced = rec.3;
            println!(
                "[    OK    ] Spec {step}/{extra}.  {graph:<16} pending={pending:<7} rec={},{},{},{} accepted={accepted}",
                rec.0, rec.1, rec.2, rec.3
            );
            if spec_auto {
                width = if accepted >= width as i64 {
                    (width + 1).min(spec_width)
                } else {
                    (accepted.max(1) as usize).min(spec_width)
                };
            }
        }
        if let Some(blob) = tokenizer_blob.as_ref() {
            let tok = ember_core::Tokenizer::from_json(blob)?;
            println!("[    OK    ] Output.   {}", tok.decode(&generated)?);
        }
    }
    for spec in reads {
        let (va, n) = parse_window(spec)?;
        if let Some(v) = vmm.as_ref() {
            if !v.covers(va, n as u64) {
                println!("[  read  ] {va:#x} len={n} NOT IN THE VMM TRACE");
                continue;
            }
        }
        let mut b = vec![0u8; n];
        if let Err(e) = s.cuda.copy_dtoh(&mut b, va) {
            println!("[  read  ] {va:#x} len={n} unreadable: {e}");
            continue;
        }
        let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
        let f: Vec<f32> = b
            .chunks_exact(4)
            .take(8)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        println!("[  read  ] {va:#x} len={n} f32={f:?}");
        println!("[  read  ] {va:#x} hex={hex}");
    }

    // The publisher finishes a request by snapshotting its state into a new
    // slot: the 16-token capture's last launch stages source 1 -> destination 4
    // at 68 consumed tokens. Ember stopped before that, leaving the request row
    // mid-flight, which is why a follow-up admission is rejected.
    // EMBER_NO_FINISH=1 skips it: the closing snapshot errors 72 on every run
    // measured so far, and it leaves the completion record at status 3, which is
    // what makes a follow-up admission unreadable. Kept switchable so the
    // follow-up path can be exercised without it.
    let finish_enabled = std::env::var("EMBER_NO_FINISH").is_err();
    if let Some(snapshot) = names
        .iter()
        .find(|n| n.starts_with("snapshot"))
        .filter(|_| finish_enabled)
    {
        let rec = read_record_full(&s, 0)?;
        if rec.5 >= 2 {
            let max_dest = fr
                .writes
                .iter()
                .filter(|w| w.buffer == "state_destination_slots")
                .filter_map(|w| w.int64s())
                .filter_map(|v| v.first().copied())
                .max()
                .unwrap_or(1);
            let template = fr.block(2);
            let mut writes = Vec::new();
            for w in template {
                let mut data = w.data.clone().unwrap_or_default();
                let patch = |data: &mut Vec<u8>, value: i64| {
                    if data.len() >= 8 {
                        data[..8].copy_from_slice(&value.to_le_bytes());
                    }
                };
                match w.buffer.as_str() {
                    "state_destination_slots" => patch(&mut data, max_dest + 1),
                    "state_expected_consumed" => patch(&mut data, rec.2),
                    "submission_sequence" => patch(&mut data, rec.1 + 1),
                    _ => {}
                }
                writes.push((w.buffer.clone(), w.offset, data));
            }
            for (buffer, offset, data) in &writes {
                let write = fr
                    .writes
                    .iter()
                    .find(|w| w.buffer == *buffer && w.offset == *offset)
                    .ok_or_else(|| anyhow::anyhow!("closing snapshot lost {buffer}"))?;
                let va = staging_va(write, &s.plan, &s.dir)?;
                s.cuda.copy_htod(va, data)?;
            }
            let man_raw = s.man_raw.clone();
            let meta = s.pkg.metadata_of(&man_raw)?;
            let g = s.pkg.graph(&meta, &s.pk, namespace, snapshot)?;
            let exec = build_graph(&mut s, &g, snapshot)?;
            s.cuda.graph_launch(exec, stream)?;
            s.cuda
                .stream_sync(stream)
                .with_context(|| format!("closing snapshot ({snapshot})"))?;
            let after = read_record_full(&s, 0)?;
            println!(
                "[    OK    ] Finish.   {snapshot} -> slot {} at {} consumed, rec={},{},{},{} status={} err={}",
                max_dest + 1,
                rec.2,
                after.0,
                after.1,
                after.2,
                after.3,
                after.5,
                after.6
            );
            s.cuda.graph_exec_destroy(exec)?;
        }
    }

    // A second request in the same session, resuming from the state the first
    // one cached. The context is still alive, so the cached slot is resident:
    // this is the only place the resume frame can actually be executed.
    // Every prompt after the first is a resume: --followup is one, --requests is a
    // file of them. A server needs exactly this loop.
    let mut prompts: Vec<String> = followup.map(|t| t.to_string()).into_iter().collect();
    if let Some(path) = requests {
        for line in std::fs::read_to_string(path)?.lines() {
            let t = line.trim();
            if !t.is_empty() {
                prompts.push(t.to_string());
            }
        }
    }
    for (ri, text) in prompts.iter().enumerate() {
        let Some(blob) = tokenizer_blob.as_ref() else {
            continue;
        };
        let plan = followup_plan(ri, &fr, prefix_tokens, finish_enabled);
        let generation = plan.generation;
        let dest = plan.dest;
        let consumed = plan.consumed;
        let text = text.as_str();
        match cached_slot(&fr, consumed) {
            None => println!(
                "[  warn  ] Followup.  no snapshot established {consumed} tokens; run the first request with two chunks"
            ),
            Some(slot) => {
                let opts = ember_core::RenderOptions {
                    enable_thinking: if no_thinking { Some(false) } else { None },
                    ..ember_core::RenderOptions::default()
                };
                let rendered = ember_core::render_chat(&[ember_core::Message::user(text)], &opts)?;
                let tok = ember_core::Tokenizer::from_json(blob)?;
                let ids: Vec<u32> = tok.encode(&rendered)?;
                let spec = ember_core::SynthSpec {
                    generation: 1,
                    page_slot: std::env::var("EMBER_PAGE_SLOT")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0),
                    tokens: &ids,
                    max_new_tokens: 8,
                    sampling: ember_core::stage::Sampling::default(),
                    eos_ids: Vec::new(),
                            image: None,
                    capacities: None,
                    prefix_tokens: None,
                    resume: Some(ember_core::stage::ResumeSpec {
                        slot,
                        consumed,
                        dest,
                        generation,
                    }),
                    // Continue the first request's sequence: the runtime requires
                    // it positive and monotonic across requests.
                    start_seq: read_record_full(&s, 0)?.1,
                    page_tokens,
                };
                if std::env::var("EMBER_TRACE_STATE").is_ok() {
                    for buf in [
                        "state_expected_consumed",
                        "state_errors",
                        "admission_count",
                        "state_num_ops",
                        "request_state_rows",
                        "row_generations",
                    ] {
                        if let Some((dev, off)) = ember_core::RequestFrame::address(&s.dir, buf) {
                            if let Some(a) = s.plan.allocations.iter().find(|a| a.name == dev) {
                                let mut raw = vec![0u8; 128];
                                s.cuda.copy_dtoh(&mut raw, a.va + off)?;
                                let v: Vec<i64> = raw
                                    .chunks_exact(8)
                                    .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                                    .take(8)
                                    .collect();
                                println!("[state] {buf:26} {v:?}");
                            }
                        }
                    }
                }
                let resume_frame = ember_core::synthesize(&template, &s.dir, &s.plan, &spec)?;
                if let Ok(path) = std::env::var("EMBER_DUMP_RESUME") {
                    let mut out = String::new();
                    for w in &resume_frame.writes {
                        out.push_str(&format!(
                            "{} {} {} {} {:#x} {}\n",
                            w.launch,
                            w.buffer,
                            w.offset,
                            w.len,
                            w.addr,
                            w.data
                                .as_ref()
                                .map(|d| d.iter().map(|b| format!("{b:02x}")).collect::<String>())
                                .unwrap_or_default()
                        ));
                    }
                    std::fs::write(&path, out)?;
                    println!("[    OK    ] Resume frame.  written to {path}");
                }
                println!(
                    "[    OK    ] Followup.  {} tokens, resuming slot {slot} at {consumed} ({} launches)",
                    ids.len(),
                    resume_frame.launches
                );
                // The resumed frame is: admission preamble, the suffix prefill,
                // the state snapshot it publishes, then the template's tail
                // (speculative rounds and the closing snapshot, or one decode
                // launch for a no-MTP template).
                let prefill = names
                    .iter()
                    .find(|n| n.starts_with("prefill"))
                    .copied()
                    .unwrap_or("prefill128");
                let tail: Vec<&str> = names
                    .iter()
                    .skip_while(|n| !ember_core::mtp::is_speculative_name(n))
                    .copied()
                    .collect();
                let mut fnames: Vec<&str> = vec!["init1", prefill, "snapshot1"];
                fnames.extend(tail);
                // A frame with more launches than names means the caller's
                // --graphs list does not match the template. Bail rather than
                // pad forever: an unbounded pad here is an allocation loop.
                if resume_frame.launches > 256 {
                    bail!(
                        "resume frame has {} launches; that is not a request frame",
                        resume_frame.launches
                    );
                }
                while fnames.len() < resume_frame.launches {
                    fnames.push("decode1");
                }
                let names = fnames;
                // Diagnostic: the runtime's host records a checkpoint's
                // endpoint (the array the restore validates against) outside any
                // staged write. EMBER_POKE_BEFORE_FOLLOWUP="0xva:u64,..." writes
                // those values just before the resumed request runs, so the
                // restore can be tested without implementing the host.
                if let Ok(v) = std::env::var("EMBER_POKE_BEFORE_FOLLOWUP") {
                    for (va, value) in diag::u64_pokes(&v)? {
                        s.cuda.copy_htod(va, &value.to_le_bytes())?;
                        println!("[    OK    ] Poke followup.  {va:#x} <- {value}");
                    }
                }
                // The runtime's row arrays, located from the maintenance
                // kernel's own arguments. `Generation` is the one a checkpoint
                // publication validates against (`epoch == Generation[slot]`),
                // and it is host-owned, so a replay has to write it.
                let row = row_arrays(&mut s, namespace, "init1");
                if std::env::var("EMBER_TRACE_ROWS").is_ok() {
                    match &row {
                        Some(a) => println!("[  rows ] {} arguments, Generation={:#x}", a.len(), a.get(10).copied().unwrap_or(0)),
                        None => println!("[  rows ] maintenance kernel not found"),
                    }
                }
                // The maintenance kernel's pointer arguments, in its own order:
                // 10 is the row's Generation and 11 its Status. Both are
                // host-owned arrays that no frame stages, and a resumed request
                // has to reset them: the row still says "finished" and carries
                // the previous request's epoch, which is what makes a repeat
                // alternate between two answers.
                if std::env::var("EMBER_ROW_MAP").is_ok() {
                    if let Some(a) = row.as_ref() {
                        for (i, va) in a.iter().enumerate() {
                            println!("[  map  ] a{i} = {va:#x}");
                        }
                    }
                }
                if std::env::var("EMBER_RESET_ROW").is_ok() {
                    if let Some(a) = row.as_ref() {
                        reset_request_row(&mut s, a, prefix_tokens.unwrap_or(0) as i64)?;
                    }
                }
                let mut got: Vec<u32> = Vec::new();
                let followup_windows: Option<Vec<(u64, usize)>> =
                    match std::env::var("EMBER_DUMP_AFTER") {
                        Ok(v) if !v.trim().is_empty() => Some(parse_windows(&v)?),
                        _ => None,
                    };
                let mut launch_no = 0usize;
                for (k, name) in names.iter().enumerate() {

                    for w in resume_frame.block(k) {
                        let va = staging_va(w, &s.plan, &s.dir)?;
                        let data = w.data.clone().unwrap_or_default();
                        s.cuda
                            .copy_htod(va, &data)
                            .with_context(|| format!("followup staging {} at {va:#x}", w.buffer))?;
                    }
                    let man_raw = s.man_raw.clone();
                    let meta = s.pkg.metadata_of(&man_raw)?;
                    let g = s.pkg.graph(&meta, &s.pk, namespace, name)?;
                    let exec = build_graph(&mut s, &g, name)?;
                    s.cuda.graph_launch(exec, stream)?;
                    s.cuda
                        .stream_sync(stream)
                        .with_context(|| format!("followup launch {name}"))?;
                    // The same per-launch windows the publisher's interposer
                    // dumps, so a resumed request can be diffed against the live
                    // one launch by launch (see the window diff tool).
                    if let Some(windows) = followup_windows.as_ref() {
                        for (va, len) in windows {
                            let mut raw = vec![0u8; *len];
                            if s.cuda.copy_dtoh(&mut raw, *va).is_ok() {
                                let hex: String =
                                    raw.iter().map(|b| format!("{b:02x}")).collect();
                                println!("LDump[{launch_no}] addr={va:#x} len={len} data={hex}");
                            }
                        }
                        launch_no += 1;
                    }
                    got.extend(crate::session::read_record_tokens(&s, 0)?);
                    let rec = read_record_full(&s, 0)?;
                    let pending = read_pending(&s, 0);
                    println!(
                        "[    OK    ] Followup launch {name:<12} pending={pending:<7} rec={},{},{},{} status={} err={}",
                        rec.0, rec.1, rec.2, rec.3, rec.5, rec.6
                    );
                    if std::env::var("EMBER_TRACE_ROWS").is_ok() {
                        for buf in [
                            "admission_count",
                            "admission_slots",
                            "admission_generations",
                            "row_generations",
                            "request_state_rows",
                            "live_rows",
                        ] {
                            // A state row is a block: `request_state_rows` is eight
                            // int64 per lane, so print the lane's whole row rather
                            // than its first word.
                            let n = if buf == "request_state_rows" { 8 } else { 1 };
                            match read_i64s(&s, buf, n) {
                                Ok(v) if n == 1 => println!("[  trace ] {buf:<22} = {}", v[0]),
                                Ok(v) => println!("[  trace ] {buf:<22} = {v:?}"),
                                Err(e) => println!("[  trace ] {buf:<22} ! {e}"),
                            }
                        }
                    }
                    s.cuda.graph_exec_destroy(exec)?;
                }
                // Continue the way the main path does: each further step stages
                // the decode block again with a new submission sequence and the
                // PLE rows the hash mailbox names for the token just sampled.
                let mut guard: Vec<u32> = Vec::new();
                let generation_bytes = generation.to_le_bytes().to_vec();
                if let (Some(hash_va), Some(table)) = (hash_va, ple_table.as_mut()) {
                    let want = max_new_tokens.unwrap_or(16).max(1) as usize;
                    let mut sub = read_record_full(&s, 0)?.1;
                    // The loop ends when the record advances past its running
                    // status or when the budget is filled. A request whose
                    // admission failed does neither - the record stays at
                    // status 0 forever - so it needs a hard cap: without one
                    // this spins, building and destroying a graph each pass,
                    // and took a machine to 291 GB of RSS.
                    let mut steps = 0usize;
                    let max_steps = want.saturating_mul(2).saturating_add(8);
                    while got.len() < want {
                        steps += 1;
                        if steps > max_steps {
                            bail!(
                                "followup made no progress in {} steps (record {}:{}): \
                                 the request was never admitted",
                                steps,
                                rec_status_word(&s)?,
                                read_record_full(&s, 0)?.6
                            );
                        }
                        let mut hb = vec![0u8; 16 * 8];
                        s.cuda.copy_dtoh(&mut hb, hash_va)?;
                        let ids: Vec<u64> = hb
                            .chunks_exact(8)
                            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                            .collect();
                        if ids.iter().all(|&x| x == 0) {
                            break;
                        }
                        let (weights, scales) =
                            table.fetch_rows(&mut s.pkg, std::slice::from_ref(&ids))?;
                        sub += 1;
                        for w in resume_frame.block(resume_frame.launches - 1) {
                            let mut data = w.data.clone().unwrap_or_else(|| vec![0u8; w.len]);
                            match w.buffer.as_str() {
                                "submission_sequence" => data = sub.to_le_bytes().to_vec(),
                                "ple_weights" => data = weights.clone(),
                                "ple_scales" => data = scales.clone(),
                                "row_generations" | "admission_generations" => {
                                    data = generation_bytes.clone();
                                }
                                _ => {}
                            }
                            let va = staging_va(w, &s.plan, &s.dir)?;
                            s.cuda.copy_htod(va, &data)?;
                        }
                        let man_raw = s.man_raw.clone();
                        let meta = s.pkg.metadata_of(&man_raw)?;
                        let g = s.pkg.graph(&meta, &s.pk, namespace, names[names.len() - 1])?;
                        let exec = build_graph(&mut s, &g, names[names.len() - 1])?;
                        s.cuda.graph_launch(exec, stream)?;
                        s.cuda.stream_sync(stream)?;
                        s.cuda.graph_exec_destroy(exec)?;
                        let pending = read_pending(&s, 0);
                        let rec = read_record_full(&s, 0)?;
                        println!(
                            "[    OK    ] Followup step.  {} pending={pending:<7} rec={},{},{},{} status={} err={}",
                            names[names.len() - 1], rec.0, rec.1, rec.2, rec.3, rec.5, rec.6
                        );
                        if pending >= 0 && !guard.contains(&(pending as u32)) {
                            guard.push(pending as u32);
                            got.push(pending as u32);
                        }
                        if rec.5 >= 2 {
                            break;
                        }
                    }
                }
                println!(
                    "[    OK    ] Followup.  {} token(s) from the resumed prefill: {:?}",
                    got.len(),
                    &got[..got.len().min(8)]
                );
                if !got.is_empty() {
                    println!("[    OK    ] Followup text.  {}", tok.decode(&got)?);
                }
            }
        }
    }

    // Scan the completion table (up to the historical 3 KiB diagnostic window)
    // for a value that could be a token id, and keep the raw bytes as evidence.
    // Clamping to the declared table keeps a shallow ABI-6 `[frames, lanes,
    // 16 + T]` row from copying past its allocation.
    {
        let (dev, off) = ember_core::RequestFrame::address(&s.dir, "completion_records")
            .ok_or_else(|| anyhow::anyhow!("completion_records has no device backing"))?;
        let alloc = s
            .plan
            .allocations
            .iter()
            .find(|a| a.name == dev)
            .ok_or_else(|| anyhow::anyhow!("unknown allocation {dev}"))?;
        let bytes = crate::session::record_layout(&s.plan)
            .map_or(3072, |layout| layout.table_bytes().min(3072));
        let mut raw = vec![0u8; bytes];
        s.cuda.copy_dtoh(&mut raw, alloc.va + off)?;
        std::fs::write("/tmp/ember-record.bin", &raw)?;
        let words: Vec<i64> = raw
            .chunks(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let hits: Vec<(usize, i64)> = words
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, v)| *v >= 0 && *v < 248_320)
            .collect();
        println!(
            "[    OK    ] Record.  {} words, {} in token range: {:?}",
            words.len(),
            hits.len(),
            hits.iter().take(16).collect::<Vec<_>>()
        );
    }
    s.cuda.stream_sync(stream)?;
    if contract {
        match tokenizer_blob.as_ref() {
            Some(blob) if !generated.is_empty() => {
                let tok = ember_core::Tokenizer::from_json(blob)?;
                println!("[    OK    ] Output.   {}", tok.decode(&generated)?);
            }
            _ => println!("[    OK    ] Output.   (no token sampled)"),
        }
    }
    println!(
        "[    OK    ] Replay.  {staged_writes} writes, {} KiB staged, {:.3}s",
        staged_bytes / 1024,
        t.elapsed().as_secs_f32()
    );

    // The sampled token sits in request_pending_token on the reference
    // package; a package that dropped the row publishes through the record only,
    // so the readout reports -1 rather than failing the whole request.
    println!(
        "[    OK    ] Sample.  request_pending_token = {}",
        read_pending(&s, 0)
    );
    Ok(())
}

/// The token the next decode step consumes.
///
/// The completion record is the runtime's own publication of what it sampled, so
/// it wins. `request_pending_token` is the reference package's legacy row and a
/// trap for a foreign package: nothing stages it (it is not a host-frame row), so
/// a replay reads whatever sits beside it - on packager's package, the prompt's
/// own ids, which made every decode step consume a token the request had already
/// processed. It is also one int64 in a sixteen-slot package, so its publisher is
/// dropping it. Absent (-1) is therefore normal, not an error.
fn feedback_token(record_tokens: &[u32], pending: i64) -> i64 {
    match record_tokens.last() {
        Some(t) => i64::from(*t),
        None if pending >= 0 => pending,
        None => -1,
    }
}

/// Where one followup request starts, and where it publishes its state.
///
/// Three separate rules, each of which has been wrong once:
///
/// * the generation advances with the request index, because the runtime publishes
///   a completion record only when the command's epoch equals `Generation[slot]`;
/// * the snapshot destination starts one past the highest destination the first
///   request used, plus one if that request took a closing snapshot - otherwise a
///   resumed snapshot overwrites the slot the capture shows it writing past;
/// * the resumed prefix defaults to the smallest endpoint the first request staged,
///   i.e. the boundary it actually cached, not the CLI's guess.
struct FollowupPlan {
    consumed: usize,
    generation: i64,
    dest: i64,
}

fn followup_plan(
    ri: usize,
    frame: &ember_core::Frame,
    prefix_tokens: Option<usize>,
    finish: bool,
) -> FollowupPlan {
    let generation = 2 + ri as i64;
    let snapshot_dest = frame
        .writes
        .iter()
        .filter(|w| w.buffer == "state_destination_slots")
        .filter_map(|w| w.int64s())
        .flatten()
        .max()
        .unwrap_or(3);
    let dest = snapshot_dest + 1 + i64::from(finish) + ri as i64;
    let consumed = prefix_tokens.unwrap_or_else(|| {
        frame
            .writes
            .iter()
            .filter(|w| w.buffer == "state_expected_consumed")
            .filter_map(|w| w.int64s().and_then(|v| v.first().copied()))
            .min()
            .unwrap_or(44) as usize
    });
    FollowupPlan {
        consumed,
        generation,
        dest,
    }
}

#[cfg(test)]
mod followup_tests {
    use super::*;
    use ember_core::frame::{Frame, FrameWrite};

    /// The completion record wins over the legacy pending row, and a package that
    /// dropped that row still feeds the next step.
    #[test]
    fn a_decode_step_consumes_what_the_record_published() {
        assert_eq!(feedback_token(&[760, 6511], 999), 6511);
        // No record token: the row is all there is.
        assert_eq!(feedback_token(&[], 4271), 4271);
        // No record token and no row (a package that dropped it): nothing sampled.
        assert_eq!(feedback_token(&[], -1), -1);
    }

    fn frame_with(dest: &[i64], consumed: &[i64]) -> Frame {
        let mut writes = Vec::new();
        for (buffer, values) in [
            ("state_destination_slots", dest),
            ("state_expected_consumed", consumed),
        ] {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            writes.push(FrameWrite {
                launch: 0,
                buffer: buffer.to_string(),
                offset: 0,
                alloc: None,
                len: bytes.len(),
                data: Some(bytes),
                addr: 0,
                synchronous: false,
                stream: None,
            });
        }
        Frame {
            writes,
            host: Vec::new(),
            launch_streams: vec![None],
            launches: 1,
            unresolved: Vec::new(),
        }
    }

    #[test]
    fn the_destination_advances_past_the_first_request_and_its_closing_snapshot() {
        let f = frame_with(&[2, 3, 4, -1], &[44]);
        let first = followup_plan(0, &f, None, true);
        assert_eq!((first.generation, first.dest, first.consumed), (2, 6, 44));
        let second = followup_plan(1, &f, None, true);
        assert_eq!((second.generation, second.dest), (3, 7));
        // Without the closing snapshot the first followup takes the slot it would
        // otherwise have taken: no overlap, one less.
        assert_eq!(followup_plan(0, &f, None, false).dest, 5);
    }

    #[test]
    fn the_resumed_prefix_defaults_to_what_the_first_request_cached() {
        let f = frame_with(&[2, -1], &[44, -1]);
        assert_eq!(followup_plan(0, &f, None, true).consumed, 44);
        assert_eq!(followup_plan(0, &f, Some(32), true).consumed, 32);
        // A frame that staged no endpoint keeps the historical default.
        let bare = frame_with(&[2], &[]);
        assert_eq!(followup_plan(0, &bare, None, true).consumed, 44);
    }
}
// `EMBER_RANK` is process-global, while cargo runs the tests of one binary on
// parallel threads. Every test in this file that makes `infer` resolve a rank
// holds this lock, and the guard restores the prior value on drop (including
// during unwinding).
#[cfg(test)]
mod test_env {
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    pub(super) struct RankEnv {
        prior: Option<std::ffi::OsString>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl RankEnv {
        /// Hold `EMBER_RANK` at `value` (`None` removes it) until dropped.
        pub(super) fn hold(value: Option<&str>) -> Self {
            let lock = ENV_LOCK.lock().unwrap_or_else(|error| error.into_inner());
            let prior = std::env::var_os("EMBER_RANK");
            match value {
                Some(value) => std::env::set_var("EMBER_RANK", value),
                None => std::env::remove_var("EMBER_RANK"),
            }
            RankEnv { prior, _lock: lock }
        }
    }

    impl Drop for RankEnv {
        fn drop(&mut self) {
            match self.prior.take() {
                Some(value) => std::env::set_var("EMBER_RANK", value),
                None => std::env::remove_var("EMBER_RANK"),
            }
        }
    }
}

// CLI-seam tests for the multi-rank guard: removing the
// `refuse_multi_rank` call from `infer` must fail these, while the green
// suites stay silent about it.
#[cfg(test)]
mod rank_guard_tests {
    use super::*;
    use ember_core::pb::{put_bytes, put_msg, put_u64};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("ember-infer-rank-guard-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Manifest with one rank record per entry of `records` (a `None` is a
    /// record with no rank field, i.e. rank 0). Mirrors the fixture in
    /// ember-core's rank tests.
    fn manifest_bytes(records: &[Option<u64>]) -> Vec<u8> {
        let mut man = Vec::new();
        put_u64(&mut man, 1, 4);
        put_bytes(&mut man, 2, &[0x11; 32]);
        put_bytes(&mut man, 3, &[0x22; 32]);
        for (id, payload) in [(1u64, &[][..]), (2, &[][..]), (3, &[][..])] {
            let mut body = Vec::new();
            put_u64(&mut body, 1, id);
            put_bytes(&mut body, 2, payload);
            put_msg(&mut man, 4, &body);
        }
        for rank in records {
            let mut bundle = Vec::new();
            put_bytes(&mut bundle, 1, b"\x0c\x00");
            put_msg(&mut bundle, 8, &[]);
            let mut payload = Vec::new();
            if let Some(rank) = rank {
                put_u64(&mut payload, 1, *rank);
            }
            put_msg(&mut payload, 2, &bundle);
            let mut record = Vec::new();
            put_u64(&mut record, 1, 4);
            put_bytes(&mut record, 2, &payload);
            put_bytes(&mut record, 3, &[0u8; 64]);
            put_msg(&mut man, 5, &record);
        }
        man
    }

    fn write_package(dir: &TempDir, records: &[Option<u64>]) -> std::path::PathBuf {
        let payload = [1u8, 2, 3, 4];
        let manifest = manifest_bytes(records);
        let header = serde_json::json!({
            "__metadata__": {"format": "flare"},
            "flare.payload": {
                "dtype": "U8",
                "shape": [payload.len()],
                "data_offsets": [0, payload.len()],
            },
            "flare.metadata": {
                "dtype": "U8",
                "shape": [manifest.len()],
                "data_offsets": [payload.len(), payload.len() + manifest.len()],
            },
        });
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&payload);
        bytes.extend_from_slice(&manifest);
        let path = dir.path().join("pkg.safetensors");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn call_infer(pkg: &std::path::Path, publisher: &std::path::Path) -> Result<()> {
        infer(
            pkg,
            None, // frame_path
            publisher,
            "ns",
            0,
            true,
            None,
            false,
            None,
            false,
            None,
            &[],
            None,
            None,
            None,
            None,
            None, // spec_steps
            0,
            None,
            None,
            None,
            None,
            false,
            false,
            false,
            false,
            None,
            None,
            &[],
            None,
            false,
            None,
            None,
            None,
            None,
            None,
            ember_core::KvHygiene::Off,
            None,
        )
    }

    #[test]
    fn a_multi_rank_package_is_refused_before_the_publisher_is_read() {
        // No selection anywhere: an `EMBER_RANK` from a sibling test must not
        // turn this refusal into a selected-rank one.
        let _env = test_env::RankEnv::hold(None);
        let dir = TempDir::new();
        let pkg = write_package(&dir, &[None, Some(1)]);
        // The package must be well-formed enough to reach the guard.
        let raw = Package::open(&pkg).unwrap();
        ember_core::Metadata::parse(&raw.manifest_raw, raw.payload_len().unwrap()).unwrap();
        let err = call_infer(&pkg, Path::new("publisher-that-must-not-be-read"))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("tensor-parallel package (2 ranks)") && err.contains("--rank"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn a_single_rank_package_gets_past_the_guard() {
        let _env = test_env::RankEnv::hold(None);
        let dir = TempDir::new();
        let f = crate::signed_fixture::build(crate::signed_fixture::Opts::default());
        let pkg = dir.path().join("pkg.safetensors");
        std::fs::write(&pkg, f.container()).unwrap();
        let publisher = dir.path().join("publisher.json");
        std::fs::write(&publisher, f.publisher_profile()).unwrap();
        let err = call_infer(&pkg, &publisher).unwrap_err().to_string();
        assert!(
            !err.contains("tensor-parallel"),
            "single-rank package must not trip the TP guard: {err}"
        );
        // The guard has passed; with neither --frame nor --synth the very
        // next step fails, which proves infer got past open/parse/plan.
        assert!(
            err.contains("--frame or --synth is required"),
            "expected the post-guard missing-input error: {err}"
        );
    }
}

// The same seam from the `infer` command itself: a
// verification failure must leave no session and serve no request. `--contract`
// with no prompt skips capture staging entirely, so the run reaches the loader
// and nothing else.
#[cfg(test)]
mod verify_guard_tests {
    use super::*;
    use crate::signed_fixture::{self, Opts, SECTION_BODIES};

    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new() -> Self {
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("ember-infer-verify-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn call_infer_verified(
        pkg: &std::path::Path,
        publisher: &std::path::Path,
        rank: Option<usize>,
    ) -> Result<()> {
        infer(
            pkg,
            None,      // frame_path
            publisher, // the real profile
            "ns",
            0,
            true, // skip_upload
            None,
            false,
            None,
            false,
            None,
            &[],
            None,
            None,
            None, // prompt
            None,
            None,
            0,
            None,
            None,
            None,
            None,
            false,
            false,
            true, // contract: no capture needed
            false,
            None,
            None,
            &[],
            None,
            false,
            None,
            None,
            None,
            None,
            None,
            ember_core::KvHygiene::Off,
            rank,
        )
    }

    #[test]
    fn a_selected_rank_is_verified_then_refused_before_the_frame() {
        // A valid two-rank package with an explicit rank must pass selection
        // and per-rank verification, then refuse execution by name. If this
        // fails, infer either planned rank 1 before verifying it or silently
        // took rank 0.
        let _env = super::test_env::RankEnv::hold(None);
        let dir = TempDir::new();
        let f = signed_fixture::build(Opts {
            ranks: vec![None, Some(1)],
            ..Opts::default()
        });
        let pkg = dir.path().join("pkg.safetensors");
        std::fs::write(&pkg, f.container()).unwrap();
        let publisher = dir.path().join("publisher.json");
        std::fs::write(&publisher, f.publisher_profile()).unwrap();
        let err = call_infer_verified(&pkg, &publisher, Some(1))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("rank 1 of 2") && err.contains("cannot execute a tensor-parallel rank"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn a_four_rank_package_reaches_the_degree_generic_refusal() {
        // The no-boot infer refusal must stay degree-generic: a 4-rank package
        // is refused as an unexecutable tensor-parallel rank (Unavailable),
        // never as a degree-support refusal, and the refusal fires before the
        // publisher is read or any device work happens.
        let _env = super::test_env::RankEnv::hold(None);
        let dir = TempDir::new();
        let f = signed_fixture::build(Opts {
            ranks: vec![None, Some(1), Some(2), Some(3)],
            ..Opts::default()
        });
        let pkg = dir.path().join("pkg.safetensors");
        std::fs::write(&pkg, f.container()).unwrap();
        let err = call_infer_verified(&pkg, Path::new("publisher-that-must-not-be-read"), Some(0))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("rank 0 of 4") && err.contains("cannot execute a tensor-parallel rank"),
            "unexpected error: {err}"
        );
        assert!(
            !err.contains("supports"),
            "a degree-4 package must not be refused by degree support: {err}"
        );
        assert!(
            !err.to_lowercase().contains("publisher")
                && !err.contains("without the `cuda` feature"),
            "the refusal must fire before publisher or device work: {err}"
        );
    }

    #[test]
    fn infer_honours_ember_rank_fallback() {
        // Earlier item: the dispatcher passes the raw flag to
        // `infer`, so `infer` itself must read `EMBER_RANK`. Without that, a
        // two-rank package is refused as unselected even though the environment
        // selected rank 1.
        let _env = super::test_env::RankEnv::hold(Some("1"));
        let dir = TempDir::new();
        let f = signed_fixture::build(Opts {
            ranks: vec![None, Some(1)],
            ..Opts::default()
        });
        let pkg = dir.path().join("pkg.safetensors");
        std::fs::write(&pkg, f.container()).unwrap();
        let publisher = dir.path().join("publisher.json");
        std::fs::write(&publisher, f.publisher_profile()).unwrap();
        let err = call_infer_verified(&pkg, &publisher, None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("rank 1 of 2") && err.contains("cannot execute a tensor-parallel rank"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn a_tampered_package_serves_no_request_from_infer() {
        let _env = super::test_env::RankEnv::hold(None);
        let dir = TempDir::new();
        let f = signed_fixture::build(Opts::default());
        let mut manifest = f.manifest.clone();
        signed_fixture::flip_byte_inside(&mut manifest, SECTION_BODIES[0]);
        let pkg = dir.path().join("pkg.safetensors");
        std::fs::write(&pkg, signed_fixture::container(&f.payload, &manifest)).unwrap();
        let publisher = dir.path().join("publisher.json");
        std::fs::write(&publisher, f.publisher_profile()).unwrap();

        let err = call_infer_verified(&pkg, &publisher, None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("group 1 signature invalid"),
            "unexpected error: {err}"
        );
        #[cfg(not(feature = "cuda"))]
        assert!(
            !err.contains("without the `cuda` feature"),
            "the refusal must fire before the GPU stage: {err}"
        );
    }

    #[test]
    fn a_valid_signed_package_gets_past_verification_in_infer() {
        let _env = super::test_env::RankEnv::hold(None);
        let dir = TempDir::new();
        let f = signed_fixture::build(Opts::default());
        let pkg = dir.path().join("pkg.safetensors");
        std::fs::write(&pkg, f.container()).unwrap();
        let publisher = dir.path().join("publisher.json");
        std::fs::write(&publisher, f.publisher_profile()).unwrap();

        // The cuda build panics inside cudarc on a driver-less cell when the
        // loader reaches `Cuda::new`; either way the run must have passed
        // verification first.
        let out =
            match signed_fixture::catch_gpu_panic(|| call_infer_verified(&pkg, &publisher, None)) {
                Ok(Ok(())) => "infer completed".to_string(),
                Ok(Err(e)) => e.to_string(),
                Err(panic) => panic,
            };
        assert!(
            !out.contains("signature") && !out.contains("carries no"),
            "a valid signed package must not fail verification: {out}"
        );
    }
}
