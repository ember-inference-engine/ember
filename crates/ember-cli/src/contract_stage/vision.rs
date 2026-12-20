//! Image admission, geometry and vision graph selection. Moved out of
//! `contract_stage.rs` unchanged.
use super::*;
/// The image processor's declared `(min_pixels, max_pixels)`, falling back to the
/// reference package's bounds when a package declares no Qwen arm.
pub fn image_bounds(pkg: &PackageContracts) -> Result<(u64, u64)> {
    let Some(qwen) = pkg.frontend.image.and_then(|image| image.qwen) else {
        return Ok((65_536, 16_777_216));
    };
    // The arm is declared; an all-zero encoding must be refused, not defaulted.
    qwen.validate().map_err(anyhow::Error::msg)?;
    Ok((qwen.min_pixels, qwen.max_pixels))
}

/// The front end a package's image path uses, when it is not the Qwen processor.
#[derive(Debug, Clone, Copy)]
pub enum ImageFrontend {
    /// Gemma 3's fixed-side SigLIP tower (layout 8 in format 4, layout 10 in
    /// the patched v6 schema).
    Siglip(ember_core::Siglip),
    /// Gemma 4's position-aware 16x16-patch tower (layout 9 in format 4,
    /// layout 11 in the patched v6 schema), whose processor geometry is in
    /// the package's `f2.f9` or `f2.f11` profile.
    Gemma4(ember_core::Gemma4),
    /// DeepSeek V4.1 Flash's patch-14 / merge-3 row-major tower (layout 7),
    /// whose resize profile is in `ImageSettings` oneof field 7.
    DeepseekRowMajor(ember_core::contract::DeepseekRowMajorImage),
    /// A layout with no implemented preprocessor: 2 (Mimo), 3 (DeepSeek V4),
    /// 4 (Moonvit), 5 (Step), 6 (Radio). Carried instead of `None` so the
    /// image path refuses by name; `None` means "the Qwen processor", and
    /// these images must never be preprocessed with it.
    Unsupported { layout: u64 },
}

/// The front end a package's image path uses, when it is not the Qwen processor.
///
/// Layouts 8 and 10 are Gemma's SigLIP tower; 10 is the patched v6 tag and
/// carries its declared side/patch/sequence profile in `f2.f10`. Layouts 9 and
/// 11 are Gemma 4, whose profile carries the patch/pool/soft-token numbers;
/// format 6 spells that profile as `PatchMergeImageSettings` (patch side and
/// largest patch count; the pooling window is the plan's
/// `patches_per_feature`) or, in the patched schema, `Gemma4ImageSettings`.
/// A layout-9/11 package with neither shape fails closed rather than being fed
/// the Qwen processor's 2x2 merge (which produced 576 image tokens for an
/// image the checkpoint declares as 256).
pub fn image_geometry(pkg: &PackageContracts) -> Result<Option<ImageFrontend>> {
    let model = &pkg.model;
    match model.frontend.image_layout {
        Some(8) => Ok(Some(ImageFrontend::Siglip(ember_core::Siglip {
            patches_per_feature: model.vision.patches_per_feature.max(1) as usize,
            ..ember_core::Siglip::default()
        }))),
        Some(10) => {
            // The patched v6 schema moved SigLIP from oneof field 8 to field
            // 10 and gave it a declared profile: square side, patch side,
            // image token and text tokens per image. The reference requires
            // that profile, so a layout-10 package without one fails closed
            // instead of being preprocessed at a hard-coded side; a profile
            // the tower cannot run fails closed too.
            let Some(s) = pkg.frontend.image.and_then(|i| i.siglip) else {
                anyhow::bail!(
                    "layout-10 SigLIP package is missing its f2.f10 profile \
                     (image_size, patch_size, image_token_id, image_seq_length)"
                );
            };
            let mut g = ember_core::Siglip::default();
            let side = usize::try_from(s.image_size).unwrap_or(0);
            let patch = usize::try_from(s.patch).unwrap_or(0);
            let seq = usize::try_from(s.image_seq_length).unwrap_or(0);
            if s.image_token_id.is_none() {
                anyhow::bail!(
                    "layout-10 SigLIP package is missing its f2.f10 profile image_token_id \
                     (image_size {side}, patch {patch}, image_seq_length {seq})"
                );
            }
            if side == 0 || patch != g.patch || !side.is_multiple_of(g.patch) || seq == 0 {
                anyhow::bail!(
                    "layout-10 SigLIP package declares an unsupported profile \
                     (image_size {side}, patch {patch}, image_seq_length {seq}); \
                     the SigLIP tower needs {}-pixel patches, a non-zero side \
                     divisible by {}, and a non-zero image_seq_length",
                    g.patch,
                    g.patch
                );
            }
            let side_pixels = side
                .checked_mul(side)
                .filter(|pixels| *pixels <= 64 * 1024 * 1024);
            if side_pixels.is_none() {
                anyhow::bail!(
                    "layout-10 SigLIP package declares an unsupported profile \
                     (image_size {side} exceeds the 64 Mi-pixel staging bound)"
                );
            }
            let grid = side / g.patch;
            let patches = grid * grid;
            if !patches.is_multiple_of(seq) {
                anyhow::bail!(
                    "layout-10 SigLIP image_seq_length {seq} does not divide the \
                     {patches}-patch grid"
                );
            }
            g.side = side;
            g.patches_per_feature = (patches / seq).max(1);
            Ok(Some(ImageFrontend::Siglip(g)))
        }
        Some(9) | Some(11) => {
            // The profile lives in the ImageSettings wrapper (`ModelIndex.f8`
            // in format 6, `Info.f8` in format 4), not in the ModelContract
            // frontend block, which carries only the layout tag and the image
            // token. Read the same tail as the stop ids.
            // Layout 9 is the pre-v6 local tag (field 9 profile); the patched
            // v6 reader moved Gemma 4 to layout/preparation 11 and oneof field
            // 11. Format 6's field 9 is either the pinned upstream
            // `PatchMergeImageSettings` (patch 14, pixel bounds, CLIP-style
            // normalisation) or the local flarepack Gemma 4 dialect (patch 16,
            // field 2 = patch area); both are validated at the contract site.
            if let Some(p) = pkg.frontend.image.and_then(|i| i.patch_merge) {
                p.validate().map_err(anyhow::Error::msg)?;
            }
            if let Some(p) = pkg.frontend.image.and_then(|i| i.gemma4_v6) {
                p.validate().map_err(anyhow::Error::msg)?;
            }
            let from_f8 = pkg.frontend.image.and_then(|i| {
                if let Some(g) = i.gemma4 {
                    if g.patch == 0 || g.pool == 0 || g.max_soft_tokens == 0 {
                        return None;
                    }
                    return Some(ember_core::Gemma4 {
                        patch: g.patch as usize,
                        pool: g.pool as usize,
                        max_soft_tokens: g.max_soft_tokens as usize,
                    });
                }
                if let Some(p) = i.gemma4_v6 {
                    return ember_core::Gemma4::from_patch_merge(
                        u64::from(p.patch_size),
                        p.max_patches,
                        model.vision.patches_per_feature,
                    );
                }
                let p = i.patch_merge?;
                ember_core::Gemma4::from_patch_merge(
                    u64::from(p.patch_size),
                    p.max_patches(),
                    model.vision.patches_per_feature,
                )
            });
            let from_contract = {
                // Keep the ModelContract path as a fallback for a package whose
                // frontend block happens to carry the profile too.
                let f = &model.frontend;
                match (f.image_patch, f.image_pool, f.image_soft_tokens) {
                    (Some(patch), Some(pool), Some(soft)) if patch > 0 && pool > 0 && soft > 0 => {
                        Some(ember_core::Gemma4 {
                            patch: patch as usize,
                            pool: pool as usize,
                            max_soft_tokens: soft as usize,
                        })
                    }
                    _ => None,
                }
            };
            let Some(g) = from_f8.or(from_contract) else {
                anyhow::bail!(
                    "Gemma 4 package (layout 9 or 11) is missing its image \
                     profile (legacy f2.f9.1/.2/.3, v6 f2.f11.1/.2/.3, or the \
                     v6 PatchMergeImageSettings plus \
                     VisionCapacity.patches_per_feature)"
                );
            };
            Ok(Some(ImageFrontend::Gemma4(g)))
        }
        // Layout 7 is DeepSeek V4.1 Flash's row-major tower
        // (`DEEPSEEK_ROW_MAJOR_IMAGE_LAYOUT` in the upstream proto and the
        // ignition DSV41 recipe): patch 14, 3x3 downsample, min 295,936
        // pixels, 1024 prompt tokens, 4 slots, 4096 feature rows per request.
        // The resize profile lives in `ImageSettings` oneof field 7; a package
        // without it fails closed instead of being given another tower's
        // patches.
        Some(7) => {
            let Some(profile) = pkg.frontend.image.and_then(|i| i.deepseek_row_major) else {
                anyhow::bail!(
                    "layout-7 DeepSeek V4.1 row-major package is missing its \
                     ImageSettings.deepseek_row_major profile \
                     (min_pixels, max_tokens, max_width_height_ratio)"
                );
            };
            profile.validate().map_err(anyhow::Error::msg)?;
            if model.vision.patches_per_feature != 9 {
                anyhow::bail!(
                    "layout-7 row-major package declares {} patches per feature; the \
                     DeepSeek V4.1 tower merges 3x3 = 9",
                    model.vision.patches_per_feature
                );
            }
            let Some(span) = model.frontend.image_span.as_ref() else {
                anyhow::bail!(
                    "layout-7 row-major package is missing its FrontendContract.image_tokens \
                     span (start/end/interior ids); the image span cannot be placed"
                );
            };
            if span.interior_tokens.len() != 1
                || span.start_token == span.end_token
                || span.start_token == span.interior_tokens[0]
                || span.end_token == span.interior_tokens[0]
                || model.frontend.image_token.is_none()
                || !span.unscoped_tokens.is_empty()
            {
                anyhow::bail!(
                    "layout-7 row-major package declares an invalid image span \
                     (start {}, end {}, interior {:?}, feature {:?}, unscoped {:?})",
                    span.start_token,
                    span.end_token,
                    span.interior_tokens,
                    model.frontend.image_token,
                    span.unscoped_tokens
                );
            }
            if span.max_tokens < profile.max_tokens {
                anyhow::bail!(
                    "layout-7 row-major package declares a {}-token image span, below the \
                     processor's {} token budget",
                    span.max_tokens,
                    profile.max_tokens
                );
            }
            Ok(Some(ImageFrontend::DeepseekRowMajor(profile)))
        }
        // Layout 3 is the older DeepSeek V4 profile (patch 14, 8:1 width
        // clamp, 381-token budget), not the V4.1 row-major layout. Layouts
        // 2/4/5/6 have no ember processor either. Routing any of them to
        // `None` (the Qwen 2x2 processor) would silently produce another
        // tower's patches, so they refuse by name. Text-only serving is
        // unaffected.
        Some(layout @ 2..=6) => Ok(Some(ImageFrontend::Unsupported { layout })),
        _ => Ok(None),
    }
}

/// The graph bucket an image's patch count will run in. It is also the number
/// of padded patch rows the tower's dense kernels read, so staging uses it as
/// the capacity: the ``widen`` kernel in `vision4104` has grid `4104 * 768`,
/// not `num_patches * 768`. Returns `None` when every declared bucket is
/// smaller than the image: the largest bucket cannot hold it, and staging its
/// rows into that graph's declared capacity would run a launch the graph does
/// not cover.
#[must_use]
pub fn vision_capacity(pkg: &PackageContracts, patches: u32) -> Option<usize> {
    pkg.model
        .vision
        .patch_capacities
        .iter()
        .copied()
        .filter(|cap| *cap >= patches as u64)
        .min()
        .map(|cap| cap as usize)
}

/// Preprocess one image with the front end the package declares.
pub fn preprocess_image(
    pkg: &PackageContracts,
    rgb: &[u8],
    width: usize,
    height: usize,
    frontend: Option<ImageFrontend>,
    bounds: (u64, u64),
) -> Result<ember_core::VisionInputs> {
    match frontend {
        Some(ImageFrontend::Siglip(g)) => Ok(ember_core::preprocess_siglip(rgb, width, height, g)?),
        Some(ImageFrontend::Gemma4(g)) => {
            g.validate().map_err(anyhow::Error::msg)?;
            let patches = g.patches(width, height) as u32;
            let capacity = vision_capacity(pkg, patches).unwrap_or(patches as usize);
            Ok(ember_core::preprocess_gemma4(
                rgb, width, height, g, capacity,
            )?)
        }
        Some(ImageFrontend::DeepseekRowMajor(profile)) => {
            let span = pkg
                .model
                .frontend
                .image_span
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("row-major image span is not declared"))?;
            let interior = span
                .interior_tokens
                .first()
                .copied()
                .ok_or_else(|| anyhow::anyhow!("row-major image span has no interior token"))?;
            Ok(ember_core::preprocess_row_major(
                rgb,
                width,
                height,
                &profile,
                ember_core::vision::RowMajorTokens {
                    start_token: span.start_token,
                    end_token: span.end_token,
                    interior_token: interior,
                },
            )?)
        }
        Some(ImageFrontend::Unsupported { layout }) => {
            Err(anyhow::Error::new(ImageLayoutRefusal {
                layout,
                name: ember_core::contract::image_layout_name(layout),
                patch: pkg.model.frontend.image_patch,
                slots: pkg.model.vision.max_images,
                budget: pkg.model.vision.features_per_request,
            }))
        }
        None => Ok(ember_core::preprocess_image(
            rgb, width, height, bounds.0, bounds.1,
        )?),
    }
}

/// A package whose image layout ember has no preprocessor for (3 DeepSeek
/// row-major, 7 Radio). The refusal is typed so the HTTP surface can name it
/// instead of answering 500; the image never reaches the Qwen processor,
/// which would silently produce a different tower's patches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageLayoutRefusal {
    pub layout: u64,
    pub name: &'static str,
    pub patch: Option<u64>,
    pub slots: u64,
    pub budget: u64,
}

impl std::fmt::Display for ImageLayoutRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "image layout {} ({}) has no implemented preprocessor; the image is refused \
             before the Qwen processor, which would silently produce another tower's \
             patches — the package declares patch {}, {} image slot(s) and a {}-feature \
             visual budget per request",
            self.layout,
            self.name,
            self.patch
                .map_or_else(|| "undeclared".to_string(), |p| p.to_string()),
            self.slots,
            self.budget,
        )
    }
}

impl std::error::Error for ImageLayoutRefusal {}

/// The vision graph's name for an image: the smallest declared `vision<N>` bucket
/// that holds its patch count. Returns `None` when the image is past every
/// declared bucket; falling back to the largest graph would feed it more patch
/// rows than the graph's kernels declare.
#[must_use]
pub fn vision_graph(pkg: &PackageContracts, patches: u32) -> Option<String> {
    let model = &pkg.model;
    let mut buckets: Vec<(usize, String)> = model
        .graphs
        .iter()
        .filter(|c| c.kind == kind::VISION)
        .filter_map(|c| {
            c.name
                .strip_prefix("vision")
                .and_then(|n| n.parse::<usize>().ok())
                .map(|n| (n, c.name.clone()))
        })
        .collect();
    buckets.sort();
    buckets
        .iter()
        .find(|(cap, _)| *cap >= patches as usize)
        .map(|(_, name)| name.clone())
}

/// The largest declared `vision<N>` bucket. Used only to name the package's
/// capacity in a refusal: an image past every bucket must be told which bucket
/// it exceeded, and the smallest fitting bucket does not exist for it.
#[must_use]
pub fn vision_largest_graph(pkg: &PackageContracts) -> Option<String> {
    pkg.model
        .graphs
        .iter()
        .filter(|c| c.kind == kind::VISION)
        .filter_map(|c| {
            c.name
                .strip_prefix("vision")
                .and_then(|n| n.parse::<usize>().ok())
                .map(|n| (n, c.name.clone()))
        })
        .max_by_key(|(cap, _)| *cap)
        .map(|(_, name)| name)
}

/// How this package's vision graphs cover one image's patch count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisionCoverage {
    /// A bucket at or above the patch count.
    Graph(String),
    /// The package has vision graphs, but none covers this image. In a
    /// multi-image request truncating one image would publish fewer features
    /// than its token run reads, so the request may not fall back to the
    /// largest bucket.
    Truncating { largest: String },
    /// The package has vision graphs, but none covers this image and the
    /// single-image request has no fallback either. Refused as a capacity
    /// error naming the largest declared bucket, not as a text-only package.
    PastCapacity { largest: String },
    /// The package declares no vision graph at all.
    Absent,
}

/// `strict` selects the refusal wording for several images; selection never
/// falls back to the largest bucket, for one image or several.
#[must_use]
pub fn vision_coverage(pkg: &PackageContracts, patches: u32, strict: bool) -> VisionCoverage {
    match vision_graph(pkg, patches) {
        Some(name) => VisionCoverage::Graph(name),
        None => match vision_largest_graph(pkg) {
            Some(largest) if strict => VisionCoverage::Truncating { largest },
            Some(largest) => VisionCoverage::PastCapacity { largest },
            None => VisionCoverage::Absent,
        },
    }
}

/// The package dimensions one image request is admitted against.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VisionLimits {
    pub max_images: u64,
    pub features_per_request: u64,
    pub feature_slots: u64,
}

impl VisionLimits {
    #[must_use]
    pub fn of(contracts: &PackageContracts) -> Self {
        let v = &contracts.model.vision;
        Self {
            max_images: v.max_images,
            features_per_request: v.features_per_request,
            feature_slots: v.feature_slots,
        }
    }
}

/// Why a request's images cannot reach this package.
///
/// Pure so the HTTP seam and the CLI take the decision without a GPU or a
/// package: the caller supplies the package's declared limits and vision-graph
/// coverage. A package declares how many images and feature rows one request
/// may carry; either dimension is refused by name. Every image of one request
/// shares the request's single feature slot, so the image count is not checked
/// against `feature_slots` - that field counts concurrent requests.
pub fn image_support_error(
    images: &[ember_core::VisionInputs],
    limits: VisionLimits,
    mut vision_graph: impl FnMut(u32) -> VisionCoverage,
) -> Option<String> {
    for img in images {
        match vision_graph(img.patch_capacity()) {
            VisionCoverage::Graph(_) => {}
            VisionCoverage::Truncating { largest } => {
                return Some(format!(
                    "this package's vision graphs cannot cover {} patches ({} image token(s)) \
                     without truncating the image; a multi-image request may not fall back to \
                     a smaller bucket (largest declared: {largest})",
                    img.patch_capacity(),
                    img.image_tokens
                ));
            }
            VisionCoverage::PastCapacity { largest } => {
                return Some(format!(
                    "this image is {} patches ({} image token(s)), past this package's \
                     largest vision bucket ({largest}); the image cannot reach the model",
                    img.patch_capacity(),
                    img.image_tokens
                ));
            }
            VisionCoverage::Absent => {
                return Some(format!(
                    "this package has no vision graph for {} patches ({} image token(s)), so the \
                     image cannot reach the model - it is a text-only build of a multimodal \
                     checkpoint",
                    img.patch_capacity(),
                    img.image_tokens
                ));
            }
        }
    }
    if limits.max_images > 0 && images.len() as u64 > limits.max_images {
        return Some(format!(
            "{} images in one request exceed this package's declared maximum of {}",
            images.len(),
            limits.max_images
        ));
    }
    if images.len() > 1 && limits.feature_slots == 0 {
        return Some(
            "this package declares no vision feature slot, so a request with several images \
             cannot be staged safely"
                .to_string(),
        );
    }
    if images.len() > 1 && limits.features_per_request == 0 {
        return Some(
            "this package declares no per-request image feature window, so a request with \
             several images cannot prove that their accumulated rows fit"
                .to_string(),
        );
    }
    if limits.features_per_request > 0 {
        let features: u64 = images.iter().map(|i| u64::from(i.image_tokens)).sum();
        if features > limits.features_per_request {
            return Some(format!(
                "this request's images need {features} feature rows, past this package's \
                 {}-row per-request image window",
                limits.features_per_request
            ));
        }
    }
    None
}

/// The token a rendered prompt uses to mark one image span.
#[must_use]
pub fn image_token(pkg: &PackageContracts) -> u32 {
    pkg.frontend
        .image
        .and_then(|i| i.image_token_id)
        .or(pkg.model.frontend.image_token.map(|t| t as u32))
        .unwrap_or(ember_core::stage::IMAGE_TOKEN)
}

/// The shared image admission used by the HTTP seam and `ember infer`.
///
/// The CLI calls this with the rendered prompt before it builds a ladder, and
/// the server takes the same decisions from the same helpers at its own seam
/// ([`image_support_error`] and `ember_core::stage::validate_image_runs`), so
/// `ember infer` cannot stage a ladder the server would refuse: the package's
/// declared limits, bucket coverage for every image (no largest-bucket
/// fallback), and the rendered prompt's image runs are all checked here.
/// `tokens` is the fully rendered prompt, in order; its image tokens delimit
/// one run per image.
/// A request with no images is admitted unconditionally.
pub fn admit_image_request(
    pkg: &PackageContracts,
    tokens: &[u32],
    images: &[ember_core::VisionInputs],
) -> Result<()> {
    if images.is_empty() {
        return Ok(());
    }
    let strict = images.len() > 1;
    if let Some(message) = image_support_error(images, VisionLimits::of(pkg), |patches| {
        vision_coverage(pkg, patches, strict)
    }) {
        anyhow::bail!("{message}");
    }
    if strict || images.iter().any(|image| image.row_major().is_some()) {
        ember_core::stage::validate_image_runs(tokens, images, image_token(pkg))?;
    }
    Ok(())
}

