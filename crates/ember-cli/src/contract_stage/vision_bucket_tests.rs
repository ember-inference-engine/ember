//! Vision graph buckets and the image ladder. Moved out of `contract_stage.rs` unchanged.
use super::*;
use ember_core::contract::{
    CacheContract, ContractInput, DeepseekRowMajorImage, FrontendContract, GraphContract,
    ImageSettings, ImageSpanContract, SiglipImage, VisionCapacity,
};
use ember_core::plan::{Allocation, BufferBinding};

/// A package with the canonical Gemma 4 image profile and the declared
/// vision buckets. The graphs carry no inputs: selection only reads names
/// and kinds, which is exactly what the ladder does.
fn package(capacities: &[u64], graphs: &[&str]) -> PackageContracts {
    PackageContracts {
        path: std::path::PathBuf::from("test-package"),
        model: ModelContract {
            version: 1,
            vocabulary: 262_144,
            vision: VisionCapacity {
                features_per_request: 1824,
                max_images: 4,
                patches_per_feature: 9,
                patch_capacities: capacities.to_vec(),
                feature_slots: 4,
            },
            cache: CacheContract::default(),
            frontend: FrontendContract::default(),
            audio: Default::default(),
            graphs: graphs
                .iter()
                .map(|name| GraphContract {
                    pending_token: None,
                    name: (*name).to_string(),
                    kind: kind::VISION,
                    state_rows_per_request: 1,
                    draft_cursor_lag: None,
                    inputs: Vec::new(),
                })
                .collect(),
        },
        frontend: ember_core::FrontendSettings::default(),
        max_sequence_tokens: 0,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    }
}

fn preprocess(pkg: &PackageContracts, side: usize) -> ember_core::VisionInputs {
    let rgb = vec![0u8; side * side * 3];
    preprocess_image(
        pkg,
        &rgb,
        side,
        side,
        Some(ImageFrontend::Gemma4(ember_core::Gemma4::default())),
        (65_536, 16_777_216),
    )
    .expect("a gemma4 image preprocesses")
}

/// Bucket selection follows the actual patch count: the processor no longer
/// upscales every input onto the largest graph. 256 -> 261, 384 -> 1026,
/// 512 -> 1026, 768 -> 4104.
///
/// The ticket expected 384x384 to select `vision261`. It cannot: 384x384 is
/// 576 patches and `vision261`'s kernels process 261 patch rows (`widen`
/// grid 783 = 3 * 261, `pool_pos` grid 29 = 261 / 9). Feeding it a 576-row
/// image would truncate the image, so the >= rule correctly picks 1026.
#[test]
fn the_image_resolution_selects_the_smallest_bucket_at_or_above_its_patches() {
    let pkg = package(
        &[261, 1026, 4104],
        &["vision261", "vision1026", "vision4104"],
    );
    for (side, patches, capacity, graph) in [
        (256, 256, 261, "vision261"),
        (384, 576, 1026, "vision1026"),
        (512, 1024, 1026, "vision1026"),
        (768, 2304, 4104, "vision4104"),
    ] {
        let v = preprocess(&pkg, side);
        assert_eq!(v.num_patches, patches, "{side}px patch count");
        assert_eq!(
            vision_capacity(&pkg, v.num_patches),
            Some(capacity),
            "{side}px staging capacity"
        );
        assert_eq!(
            vision_graph(&pkg, v.num_patches).as_deref(),
            Some(graph),
            "{side}px graph"
        );
        assert_eq!(
            v.pixel_values.len(),
            capacity * 768,
            "{side}px stages the whole graph bucket"
        );
    }
}

/// The exact `ModelIndex.f8` body from the P9 format-6 package
/// (`fixtures/format6-p9-f8.bin`, 133 B): the v6 `PatchMergeImageSettings`.
const P9_F8: &[u8] = include_bytes!("../../../../fixtures/format6-p9-f8.bin");

/// P9's own image fields produce 256 tokens for 768 px; the legacy read gives 1.
#[test]
fn the_p9_format6_image_block_derives_256_tokens_for_a_768_image() {
    let mut pkg = package(&[261, 1026, 4104], &["vision4104"]);
    pkg.model.frontend.image_layout = Some(9);
    pkg.frontend =
        ember_core::FrontendSettings::parse_record(P9_F8).expect("P9 frontend settings");
    let geometry = image_geometry(&pkg).unwrap().expect("Gemma 4 front end");
    let rgb = vec![0u8; 768 * 768 * 3];
    let v = preprocess_image(&pkg, &rgb, 768, 768, Some(geometry), (0, 0)).unwrap();
    assert_eq!((v.num_patches, v.image_tokens), (2304, 256));
    assert!(pkg.frontend.image.expect("image").gemma4.is_none());
}

/// The patched v6 package carries layout/preparation 11 and the profile in
/// oneof field 11. A 240 px image keeps its resolution under the processor's
/// cap: 225 patches, 25 tokens, and the vision261 bucket.
#[test]
fn the_v6_gemma4_layout_eleven_profile_is_read() {
    let mut pkg = package(
        &[261, 1026, 4104],
        &["vision261", "vision1026", "vision4104"],
    );
    pkg.model.frontend.image_layout = Some(11);
    pkg.frontend = ember_core::FrontendSettings {
        image: Some(ember_core::ImageSettings {
            gemma4: Some(ember_core::contract::Gemma4Image {
                patch: 16,
                pool: 3,
                max_soft_tokens: 280,
                image_token_id: Some(258_880),
                boi_token_id: Some(255_999),
                eoi_token_id: Some(258_882),
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    let geometry = image_geometry(&pkg).unwrap().expect("Gemma 4 front end");
    let v = preprocess_image(
        &pkg,
        &vec![0u8; 240 * 240 * 3],
        240,
        240,
        Some(geometry),
        (0, 0),
    )
    .unwrap();
    assert_eq!((v.num_patches, v.image_tokens), (225, 25));
    assert_eq!(vision_capacity(&pkg, v.num_patches), Some(261));
    assert_eq!(
        vision_graph(&pkg, v.num_patches).as_deref(),
        Some("vision261")
    );
}

/// A package-controlled Gemma 4 geometry must fail closed before the processor
/// multiplies `pool^2 * max_soft_tokens * patch^2` or stages a patch matrix.
/// The legacy f2.f9 profile reaches `preprocess_image` directly; a v6
/// `PatchMergeImageSettings` profile whose declared max_pixels implies an
/// overflowing budget is refused by `Gemma4::from_patch_merge` itself.
#[test]
fn gemma4_profiles_with_overflowing_geometry_are_refused() {
    let mut pkg = package(
        &[261, 1026, 4104],
        &["vision261", "vision1026", "vision4104"],
    );
    pkg.model.frontend.image_layout = Some(9);
    pkg.frontend = ember_core::FrontendSettings {
        image: Some(ember_core::ImageSettings {
            gemma4: Some(ember_core::contract::Gemma4Image {
                patch: 16,
                pool: 3,
                max_soft_tokens: u64::MAX / 2,
                image_token_id: None,
                boi_token_id: None,
                eoi_token_id: None,
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    let geometry = image_geometry(&pkg).unwrap().expect("Gemma 4 front end");
    let err = preprocess_image(&pkg, &[0u8; 3], 1, 1, Some(geometry), (0, 0))
        .unwrap_err()
        .to_string();
    assert!(err.contains("Gemma 4"), "{err}");

    let huge = ember_core::Gemma4 {
        patch: 16,
        pool: 3,
        max_soft_tokens: usize::MAX / 2,
    };
    assert!(
        ember_core::preprocess_gemma4(&[0u8; 3], 1, 1, huge, 261).is_err(),
        "direct preprocess_gemma4 rejects the overflowing profile"
    );
    assert!(
        ember_core::Gemma4::from_patch_merge(16, u64::MAX, 9).is_none(),
        "from_patch_merge rejects a budget that overflows the staging bound"
    );
}

/// Layouts with no implemented preprocessor (2 Mimo, 3 DeepSeek V4,
/// 4 Moonvit, 5 Step, 6 Radio) must name the layout instead of returning
/// `None` — `None` is the Qwen processor, and preprocessing one of those
/// images with it silently produces another tower's patches. Layout 7 is
/// DeepSeek V4.1 and has its own preprocessor (below).
#[test]
fn unsupported_layouts_never_reach_the_qwen_preprocessor() {
    for layout in [2u64, 3, 4, 5, 6] {
        let mut pkg = package(&[1024], &["vision1024"]);
        pkg.model.frontend.image_layout = Some(layout);
        pkg.model.frontend.image_patch = Some(14);
        pkg.model.vision.features_per_request = 4096;
        pkg.model.vision.max_images = 4;
        let geometry = image_geometry(&pkg)
            .unwrap()
            .unwrap_or_else(|| panic!("layout {layout} must select a named front end"));
        match geometry {
            ImageFrontend::Unsupported { layout: named } => assert_eq!(named, layout),
            other => panic!("layout {layout} must not select {other:?}"),
        }
        let err = preprocess_image(
            &pkg,
            &vec![0u8; 56 * 56 * 3],
            56,
            56,
            Some(geometry),
            (65_536, 16_777_216),
        )
        .expect_err("the unsupported layout refuses");
        let refusal = err
            .downcast_ref::<ImageLayoutRefusal>()
            .expect("a typed layout refusal");
        assert_eq!(refusal.layout, layout);
        let message = refusal.to_string();
        assert!(message.contains("no implemented preprocessor"), "{message}");
        assert!(message.contains("patch 14"), "{message}");
        assert!(message.contains("4 image slot"), "{message}");
        assert!(message.contains("4096-feature"), "{message}");
    }
}

/// DeepSeek V4.1's layout (7) uses `ImageSettings.deepseek_row_major`
/// and the declared image span; a profile-less or span-less package fails
/// closed rather than being given another tower's patches.
fn dsv41_package() -> PackageContracts {
    let mut pkg = package(
        &[576, 1152, 2304, 4608, 9216],
        &[
            "vision576",
            "vision1152",
            "vision2304",
            "vision4608",
            "vision9216",
        ],
    );
    pkg.model.frontend.image_layout = Some(7);
    pkg.model.frontend.image_preparation = Some(7);
    pkg.model.frontend.image_token = Some(129_281);
    pkg.model.frontend.image_span = Some(ImageSpanContract {
        start_token: 129_280,
        end_token: 129_283,
        max_tokens: 1024,
        interior_tokens: vec![129_282],
        unscoped_tokens: Vec::new(),
    });
    pkg.model.vision.features_per_request = 4096;
    pkg.model.vision.max_images = 4;
    pkg.frontend = ember_core::FrontendSettings {
        image_placeholder_token: Some(129_264),
        image: Some(ImageSettings {
            deepseek_row_major: Some(DeepseekRowMajorImage {
                min_pixels: 3_136,
                max_tokens: 1024,
                max_width_height_ratio: None,
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    pkg
}

/// The checkpoint config declares 128 tokens/page; the pre-fix DSV41
/// descriptor declared 64. Page ids are physical, so a package that still
/// carries the stale cache page must be refused, not silently resized.
#[test]
fn a_stale_descriptor_page_is_refused_against_the_checkpoint_page() {
    let mut stale = dsv41_package();
    stale.model.cache.page_tokens = 64;
    stale.serving_page_tokens = 128;
    let err = stale.require_agreeing_page_tokens().unwrap_err();
    let message = err.to_string();
    assert!(message.contains("64 tokens/page"), "{message}");
    assert!(message.contains("128"), "{message}");

    let mut checkpoint = dsv41_package();
    checkpoint.model.cache.page_tokens = 128;
    checkpoint.serving_page_tokens = 128;
    assert_eq!(checkpoint.require_agreeing_page_tokens().unwrap(), 128);
}

#[test]
fn the_dsv41_layout_selects_the_row_major_frontend() {
    let pkg = dsv41_package();
    let geometry = image_geometry(&pkg).unwrap().expect("row-major front end");
    assert!(matches!(geometry, ImageFrontend::DeepseekRowMajor(_)));
    let v = preprocess_image(
        &pkg,
        &vec![20u8; 64 * 64 * 3],
        64,
        64,
        Some(geometry),
        (0, u64::MAX),
    )
    .expect("row-major image preprocesses");
    assert_eq!((v.width, v.height), (70, 70));
    assert_eq!(
        (v.image_tokens, v.num_patches, v.patch_capacity()),
        (4, 25, 36)
    );
    assert_eq!(v.pixel_values.len(), 36 * 588);
    assert_eq!(v.position_ids.len(), 72);
    assert_eq!(v.merge_indices.len(), 36);
    assert_eq!(v.cu_seqlens, [0, 25]);
    assert_eq!(v.span_tokens(), 8);
    assert_eq!(
        vision_graph(&pkg, v.patch_capacity()).as_deref(),
        Some("vision576"),
        "the bucket covers the padded patch capacity, not the live 25 patches"
    );
}

#[test]
fn a_layout_seven_package_without_its_profile_fails_closed() {
    let mut pkg = dsv41_package();
    pkg.frontend.image = None;
    let err = image_geometry(&pkg).unwrap_err().to_string();
    assert!(
        err.contains("missing its ImageSettings.deepseek_row_major"),
        "{err}"
    );
}

#[test]
fn a_layout_seven_package_without_its_span_fails_closed() {
    let mut pkg = dsv41_package();
    pkg.model.frontend.image_span = None;
    let err = image_geometry(&pkg).unwrap_err().to_string();
    assert!(
        err.contains("missing its FrontendContract.image_tokens"),
        "{err}"
    );
}

/// The refusal stands on its own: even with Qwen-satisfying bounds and a
/// small image the layout-3 package refuses, so removing the Qwen path
/// cannot make these images silently succeed through it.
#[test]
fn a_layout_three_image_refuses_independently_of_the_qwen_path() {
    let mut pkg = package(&[1024], &["vision1024"]);
    pkg.model.frontend.image_layout = Some(3);
    let geometry = image_geometry(&pkg).unwrap().expect("named front end");
    let err = preprocess_image(
        &pkg,
        &vec![0u8; 64 * 64 * 3],
        64,
        64,
        Some(geometry),
        (0, u64::MAX),
    )
    .expect_err("refused before the Qwen processor");
    assert!(err.downcast_ref::<ImageLayoutRefusal>().is_some());
}

/// The Qwen layouts keep the Qwen processor: layout 1 still selects
/// `None` (the package's own declared bounds apply).
#[test]
fn the_qwen_layout_keeps_the_qwen_preprocessor() {
    let mut pkg = package(&[1024], &["vision1024"]);
    pkg.model.frontend.image_layout = Some(1);
    assert!(image_geometry(&pkg).unwrap().is_none());
}
/// Layout 10 is the patched v6 SigLIP tag, and `f2.f10` carries the
/// processor's declared geometry. A 448 px package must not be fed the
/// hard-coded 896 px Gemma 3 side: 1024 patches / 64 image tokens.
#[test]
fn the_v6_siglip_layout_ten_uses_its_declared_geometry() {
    let mut pkg = package(&[1024], &["vision1024"]);
    pkg.model.frontend.image_layout = Some(10);
    pkg.frontend = ember_core::FrontendSettings {
        image: Some(ImageSettings {
            siglip: Some(SiglipImage {
                image_size: 448,
                patch: 14,
                image_token_id: Some(262_144),
                image_seq_length: 64,
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    let geometry = image_geometry(&pkg).unwrap().expect("SigLIP front end");
    let ImageFrontend::Siglip(g) = geometry else {
        panic!("layout 10 must select the SigLIP front end");
    };
    assert_eq!((g.side, g.patch, g.patches_per_feature), (448, 14, 16));
    let v = preprocess_image(
        &pkg,
        &vec![0u8; 32 * 32 * 3],
        32,
        32,
        Some(geometry),
        (0, 0),
    )
    .unwrap();
    assert_eq!((v.width, v.height), (448, 448));
    assert_eq!((v.num_patches, v.image_tokens), (1024, 64));
}

/// A declared side whose patch grid overflows `usize` (or exceeds the
/// 64 Mi-pixel staging bound) must be refused while reading the profile, not
/// panic or wrap in `(side / patch)^2` and then fail inside preprocessing.
#[test]
fn a_layout_ten_siglip_profile_with_an_overflowing_grid_fails_closed() {
    let mut pkg = package(&[1024], &["vision1024"]);
    pkg.model.frontend.image_layout = Some(10);
    let huge_side = (usize::MAX as u64 / 14) * 14;
    pkg.frontend = ember_core::FrontendSettings {
        image: Some(ImageSettings {
            siglip: Some(SiglipImage {
                image_size: huge_side,
                patch: 14,
                image_token_id: Some(262_144),
                image_seq_length: 64,
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    let err = image_geometry(&pkg).unwrap_err().to_string();
    assert!(err.contains("64 Mi-pixel"), "{err}");
}

/// The pinned upstream contract requires patch 14, non-zero min_pixels,
/// finite means, finite positive stds and distinct tokens. Identity
/// normalisation is not required; a CLIP profile is valid.
#[test]
fn the_upstream_patch_merge_contract_fails_closed_and_accepts_clip() {
    let good = ember_core::contract::PatchMergeImage {
        patch_size: 14,
        min_pixels: 3136,
        max_pixels: 451_584,
        mean_is_finite: true,
        std_is_positive: true,
        tokens_are_distinct: true,
    };
    let mut pkg = package(&[261, 1026, 4104], &["vision4104"]);
    pkg.model.frontend.image_layout = Some(9);
    pkg.frontend = ember_core::FrontendSettings {
        image: Some(ImageSettings {
            patch_merge: Some(good),
            ..Default::default()
        }),
        ..Default::default()
    };
    let geometry = image_geometry(&pkg).unwrap().expect("Gemma 4 front end");
    let ImageFrontend::Gemma4(g) = geometry else {
        panic!("a patch-merge package must select the Gemma 4 front end");
    };
    assert_eq!(g.patch, 14);
    assert_eq!(g.max_soft_tokens, 451_584 / 196 / 9);

    for patch_merge in [
        ember_core::contract::PatchMergeImage {
            patch_size: 15,
            ..good
        },
        ember_core::contract::PatchMergeImage {
            min_pixels: 0,
            ..good
        },
        ember_core::contract::PatchMergeImage {
            max_pixels: 1024,
            ..good
        },
        ember_core::contract::PatchMergeImage {
            std_is_positive: false,
            ..good
        },
        ember_core::contract::PatchMergeImage {
            mean_is_finite: false,
            ..good
        },
        ember_core::contract::PatchMergeImage {
            tokens_are_distinct: false,
            ..good
        },
    ] {
        let mut pkg = package(&[261, 1026, 4104], &["vision4104"]);
        pkg.model.frontend.image_layout = Some(9);
        pkg.frontend = ember_core::FrontendSettings {
            image: Some(ImageSettings {
                patch_merge: Some(patch_merge),
                ..Default::default()
            }),
            ..Default::default()
        };
        let err = image_geometry(&pkg).unwrap_err().to_string();
        assert!(err.contains("invalid temporal patch-merge"), "{err}");
    }
}

#[test]
fn a_local_gemma4_v6_profile_with_bad_tokens_fails_closed() {
    let mut pkg = package(&[261, 1026, 4104], &["vision4104"]);
    pkg.model.frontend.image_layout = Some(9);
    pkg.frontend = ember_core::FrontendSettings {
        image: Some(ImageSettings {
            gemma4_v6: Some(ember_core::contract::PatchMergeGemma4V6 {
                patch_size: 16,
                max_patches: 4104,
                tokens_are_distinct: false,
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    let err = image_geometry(&pkg).unwrap_err().to_string();
    assert!(err.contains("invalid local Gemma 4 patch-merge"), "{err}");
}

/// A declared all-zero Qwen arm must not fall through to the reference
/// bounds: presence is explicit, so `image_bounds` refuses it.
#[test]
fn a_declared_all_zero_qwen_arm_is_refused_instead_of_defaulted() {
    let mut pkg = package(&[], &[]);
    pkg.frontend = ember_core::FrontendSettings {
        image: Some(ImageSettings {
            qwen: Some(ember_core::contract::QwenImage::default()),
            ..Default::default()
        }),
        ..Default::default()
    };
    let err = image_bounds(&pkg).unwrap_err().to_string();
    assert!(
        err.contains("invalid prepared Qwen image settings"),
        "{err}"
    );
}

#[test]
fn invalid_qwen_bounds_are_refused_instead_of_falling_back() {
    for (min, max) in [(0u64, 16_777_216u64), (65_536, 0), (65_536, 1024)] {
        let mut pkg = package(&[], &[]);
        pkg.frontend = ember_core::FrontendSettings {
            image: Some(ImageSettings {
                qwen: Some(ember_core::contract::QwenImage {
                    min_pixels: min,
                    max_pixels: max,
                    position_side: 48,
                    image_token_id: 248_056,
                    video_token_id: 248_057,
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let err = image_bounds(&pkg).unwrap_err().to_string();
        assert!(
            err.contains("invalid prepared Qwen image settings"),
            "{err}"
        );
    }
}

#[test]
fn a_gemma4_profile_with_a_zero_axis_fails_closed() {
    let mut pkg = package(&[261], &["vision261"]);
    pkg.model.frontend.image_layout = Some(11);
    pkg.frontend = ember_core::FrontendSettings {
        image: Some(ImageSettings {
            gemma4: Some(ember_core::contract::Gemma4Image {
                patch: 0,
                pool: 3,
                max_soft_tokens: 280,
                image_token_id: Some(1),
                boi_token_id: Some(2),
                eoi_token_id: Some(3),
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    let err = image_geometry(&pkg).unwrap_err().to_string();
    assert!(err.contains("missing its image profile"), "{err}");
}

/// A layout-10 profile whose patch is not the SigLIP tower's 14 fails
/// closed instead of staging 16x16 Gemma 4 patches into a 588-wide tower.
#[test]
fn a_layout_ten_profile_with_the_wrong_patch_fails_closed() {
    let mut pkg = package(&[1024], &["vision1024"]);
    pkg.model.frontend.image_layout = Some(10);
    pkg.frontend = ember_core::FrontendSettings {
        image: Some(ImageSettings {
            siglip: Some(SiglipImage {
                image_size: 448,
                patch: 16,
                image_token_id: Some(262_144),
                image_seq_length: 64,
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    let err = image_geometry(&pkg).unwrap_err().to_string();
    assert!(
        err.contains("layout-10 SigLIP package declares an unsupported profile"),
        "unexpected refusal: {err}"
    );
}

/// A layout-10 package without `f2.f10` is not silently given the Gemma 3
/// default side; the reference requires the profile.
#[test]
fn a_layout_ten_package_without_a_profile_fails_closed() {
    let mut pkg = package(&[1024], &["vision1024"]);
    pkg.model.frontend.image_layout = Some(10);
    let err = image_geometry(&pkg).unwrap_err().to_string();
    assert!(
        err.contains("is missing its f2.f10 profile"),
        "unexpected refusal: {err}"
    );
}

/// The f2.f10 SigLIP profile must carry its image token id (field 3); a
/// profile that omits it must not fall back to the model or default image
/// token after boot.
#[test]
fn a_layout_ten_profile_without_an_image_token_fails_closed() {
    let mut pkg = package(&[1024], &["vision1024"]);
    pkg.model.frontend.image_layout = Some(10);
    pkg.frontend = ember_core::FrontendSettings {
        image: Some(ImageSettings {
            siglip: Some(SiglipImage {
                image_size: 448,
                patch: 14,
                image_token_id: None,
                image_seq_length: 64,
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    let err = image_geometry(&pkg).unwrap_err().to_string();
    assert!(err.contains("image_token_id"), "unexpected refusal: {err}");
}

/// A package that ships only the largest bucket still covers smaller
/// images: 4104 is at or above every patch count here, so selection does
/// not fall back. The image keeps its own patch count; staging widens to
/// the graph bucket's row count, not to the image's patches (the
/// pre-change processor upscaled, so this assertion failed there too).
#[test]
fn a_package_with_only_the_largest_bucket_covers_smaller_images() {
    let pkg = package(&[4104], &["vision4104"]);
    for (side, patches) in [(256, 256), (384, 576), (512, 1024), (768, 2304)] {
        let v = preprocess(&pkg, side);
        assert_eq!(v.num_patches, patches, "{side}px patch count");
        assert_eq!(vision_capacity(&pkg, v.num_patches), Some(4104));
        assert_eq!(
            vision_graph(&pkg, v.num_patches).as_deref(),
            Some("vision4104")
        );
        assert_eq!(v.pixel_values.len(), 4104 * 768);
    }
}

fn staged_image(num_patches: u32, image_tokens: u32) -> ember_core::VisionInputs {
    ember_core::VisionInputs {
        width: 0,
        height: 0,
        num_patches,
        positions: ember_core::ImagePositions::default(),
        image_tokens,
        published_features: image_tokens,
        cu_seqlens: [0, 0],
        pixel_values: Vec::new(),
        position_ids: Vec::new(),
        interpolation_indices: Vec::new(),
        interpolation_weights: Vec::new(),
        merge_indices: Vec::new(),
    }
}

/// A partial image (span longer than its published band) still advances the
/// next launch's `vision_feature_offset` by its full `image_tokens`: the gap
/// the tower did not fill is part of the slot, and the next image's ordinals
/// must match the offset its launch stages.
#[test]
fn a_partial_image_advances_the_next_offset_by_its_span_length() {
    let pkg = staging_package();
    let plan = staging_plan();
    let mut first = staged_image(1024, 114);
    first.published_features = 113;
    let images = [first, staged_image(2304, 256)];
    let (frame, _) = ladder(
        &pkg,
        &plan,
        &["vision4104", "vision4104", "prefill512"],
        &[7; 4],
        None,
        1,
        &ember_core::stage::Sampling::default(),
        &images,
        &[],
        Placement::default(),
    )
    .expect("the staging ladder builds");
    let offsets: Vec<i32> = frame
        .writes
        .iter()
        .filter(|write| write.buffer == "vision_feature_offset")
        .map(|write| write.int32s().expect("scalar")[0])
        .collect();
    assert_eq!(offsets, vec![0, 114]);
}

fn contract_input(name: &str, source: u64) -> ContractInput {
    ContractInput {
        name: name.to_string(),
        source,
        indexing: ember_core::stage_contract::indexing::SCALAR,
        value_offset: 0,
        padding: 0,
        tensor: None,
    }
}

/// Two vision launches and a prefill that binds the values staged from
/// them, on a plan that can receive the writes.
fn staging_package() -> PackageContracts {
    let vision_inputs = vec![
        contract_input("vision_feature_slot", 38),
        contract_input("vision_feature_offset", 37),
        contract_input("vision_num_patches", 37),
    ];
    let vision = GraphContract {
        pending_token: None,
        name: "vision4104".to_string(),
        kind: kind::VISION,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: vision_inputs,
    };
    PackageContracts {
        path: std::path::PathBuf::from("staging-package"),
        model: ModelContract {
            version: 1,
            vocabulary: 262_144,
            vision: VisionCapacity {
                features_per_request: 1824,
                max_images: 4,
                patches_per_feature: 9,
                patch_capacities: vec![261, 1026, 4104],
                feature_slots: 4,
            },
            cache: CacheContract {
                page_tokens: 16,
                ..CacheContract::default()
            },
            frontend: FrontendContract::default(),
            audio: Default::default(),
            graphs: vec![
                vision.clone(),
                vision,
                GraphContract {
                    pending_token: None,
                    name: "prefill512".to_string(),
                    kind: kind::PREFILL,
                    state_rows_per_request: 1,
                    draft_cursor_lag: None,
                    inputs: vec![contract_input("vision_feature_slot", 38)],
                },
            ],
        },
        frontend: ember_core::FrontendSettings::default(),
        max_sequence_tokens: 0,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    }
}

fn staging_plan() -> LoadPlan {
    let buffer = |name: &str, dtype: &str, capacity: u64| BufferBinding {
        name: name.to_string(),
        capacity,
        dtype: dtype.to_string(),
        shape: vec![capacity / 4],
        device: Some("device-5".to_string()),
        offset: Some(0),
        arena_selector: None,
    };
    LoadPlan {
        reservations: Vec::new(),
        allocations: vec![Allocation {
            name: "device-5".to_string(),
            va: 0x1000_0000,
            size: 1 << 20,
            declared: 1 << 20,
            storage: String::new(),
            extents: 0,
            stored: 0,
            arena: 0,
            memory: ember_core::Memory::Device,
        }],
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 1,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: vec![
            buffer("vision_feature_slot", "int32", 4),
            buffer("vision_feature_offset", "int32", 4),
            buffer("vision_num_patches", "int32", 4),
        ],
        violations: Vec::new(),
        notes: Vec::new(),
    }
}

/// Every image in a request publishes into the one feature slot the request
/// leased (`2` here), and each launch's `feature_offset` accumulates past the
/// previous images' token counts. Reverting the slot to the image's ordinal
/// makes the second tower write a slot the prefill never reads; zeroing the
/// offset makes both image spans read image 0's rows. Both were measured
/// defects.
#[test]
fn every_image_stages_the_leased_slot_at_its_accumulated_offset() {
    let pkg = staging_package();
    let plan = staging_plan();
    let images = [staged_image(2304, 256), staged_image(1024, 114)];
    let (frame, reports) = ladder(
        &pkg,
        &plan,
        &["vision4104", "vision4104", "prefill512"],
        &[7; 4],
        None,
        1,
        &ember_core::stage::Sampling::default(),
        &images,
        &[],
        Placement {
            feature_slot: 2,
            ..Placement::default()
        },
    )
    .expect("the staging ladder builds");
    assert_eq!(reports.len(), 3);

    let values = |name: &str| -> Vec<i32> {
        frame
            .writes
            .iter()
            .filter(|write| write.buffer == name)
            .map(|write| {
                write
                    .int32s()
                    .expect("the staging write is a scalar")
                    .first()
                    .copied()
                    .expect("one scalar")
            })
            .collect()
    };
    assert_eq!(
        values("vision_feature_slot"),
        vec![2, 2, 2],
        "both towers and the prefill name the request's leased slot"
    );
    assert_eq!(
        values("vision_feature_offset"),
        vec![0, 256],
        "image 1 starts where image 0 stopped"
    );
    assert_eq!(
        values("vision_num_patches"),
        vec![2304, 1024],
        "each tower reads its own image's geometry"
    );
}

/// Two images of different sizes stage the prefill's per-token indices and
/// span distances from the whole prompt: image 0 owns rows 0..100, image 1
/// rows 100..356, and each span's right distance ends at its own last token.
/// The small-then-large order is the one that broke on the 12B: image 1's
/// features were readable, image 0's span answered with image 1's colours.
#[test]
fn a_small_then_large_image_pair_stages_disjoint_rows_and_spans() {
    let mut pkg = staging_package();
    let mut vision128 = pkg.model.graphs[0].clone();
    vision128.name = "vision128".to_string();
    let mut vision256 = pkg.model.graphs[0].clone();
    vision256.name = "vision256".to_string();
    let prefill = pkg
        .model
        .graphs
        .iter_mut()
        .find(|g| g.kind == kind::PREFILL)
        .expect("a prefill contract")
        .clone();
    pkg.model.graphs = vec![vision128, vision256, prefill];
    let prefill = pkg
        .model
        .graphs
        .iter_mut()
        .find(|g| g.kind == kind::PREFILL)
        .expect("a prefill contract");
    for (name, source) in [
        ("vision_token_indices", 11),
        ("image_left_context", 12),
        ("image_right_context", 13),
    ] {
        prefill.inputs.push(ContractInput {
            indexing: ember_core::stage_contract::indexing::PACKED_TOKEN,
            ..contract_input(name, source)
        });
    }
    let mut plan = staging_plan();
    let add = |plan: &mut LoadPlan, name: &str, dtype: &str, capacity: u64| {
        plan.buffers.push(BufferBinding {
            name: name.to_string(),
            capacity,
            dtype: dtype.to_string(),
            shape: vec![capacity / 4],
            device: Some("device-5".to_string()),
            offset: Some(0),
            arena_selector: None,
        });
    };
    // The prompt below is 363 tokens (5 text + 100 image + 1 + 256 image +
    // 1). The per-token arrays must hold all of them; a capacity below the
    // prompt would be a device-shape overflow, not a span test.
    add(&mut plan, "vision_token_indices", "int32", 4_096);
    add(&mut plan, "image_left_context", "int64", 8_192);
    add(&mut plan, "image_right_context", "int64", 8_192);
    let images = [staged_image(128, 100), staged_image(256, 256)];
    let mut ids = vec![7u32; 5];
    ids.extend(std::iter::repeat_n(ember_core::stage::IMAGE_TOKEN, 100));
    ids.push(8);
    ids.extend(std::iter::repeat_n(ember_core::stage::IMAGE_TOKEN, 256));
    ids.push(9);
    let (frame, _) = ladder(
        &pkg,
        &plan,
        &["vision128", "vision256", "prefill512"],
        &ids,
        None,
        1,
        &ember_core::stage::Sampling::default(),
        &images,
        &[],
        Placement::default(),
    )
    .expect("the staging ladder builds");

    let prefill_block = frame.block(2);
    let indices = prefill_block
        .iter()
        .find(|w| w.buffer == "vision_token_indices")
        .and_then(|w| w.int32s())
        .expect("the prefill stages vision_token_indices");
    assert_eq!(&indices[..5], &[-1, -1, -1, -1, -1]);
    assert_eq!(&indices[5..105], &(0..100).collect::<Vec<i32>>()[..]);
    assert_eq!(indices[105], -1, "the separator is text");
    assert_eq!(&indices[106..362], &(100..356).collect::<Vec<i32>>()[..]);
    assert_eq!(indices[362], -1);

    let right = prefill_block
        .iter()
        .find(|w| w.buffer == "image_right_context")
        .and_then(|w| w.int64s())
        .expect("the prefill stages image_right_context");
    assert_eq!(right[5], 99, "image 0's first token ends 99 later");
    assert_eq!(
        right[104], 0,
        "image 0's last token cannot see past its span"
    );
    assert_eq!(right[106], 255, "image 1 restarts its own span");
    assert_eq!(right[361], 0);
}

/// An image past every declared bucket has no graph that can process it.
/// Falling back to the largest graph would stage all its patch rows into a
/// smaller tower (`vision4104` reads 4104 rows) and run a launch whose
/// declared capacity the image exceeds. Selection must return `None` and
/// the serving seam must refuse the image by name instead.
#[test]
fn an_image_past_the_largest_bucket_has_no_graph() {
    let pkg = package(
        &[261, 1026, 4104],
        &["vision261", "vision1026", "vision4104"],
    );
    for patches in [4105u32, 15_625] {
        assert_eq!(
            super::vision_capacity(&pkg, patches),
            None,
            "{patches} patches exceed every declared bucket"
        );
        assert_eq!(
            super::vision_graph(&pkg, patches),
            None,
            "{patches} patches must not be assigned the largest graph"
        );
    }
    assert_eq!(
        super::vision_largest_graph(&pkg).as_deref(),
        Some("vision4104"),
        "the refusal names the largest declared bucket"
    );
}
