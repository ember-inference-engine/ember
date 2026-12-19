//! Multi-image admission. Moved out of `contract_stage.rs` unchanged.
use super::*;
use ember_core::contract::{FrontendContract, GraphContract, VisionCapacity};

fn graph(name: &str, kind: u64) -> GraphContract {
    GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    }
}

/// A package with the four text graphs and the declared vision buckets, so
/// `default_ladder` and the bucket lookups have something to select from.
fn package(capacities: &[u64], graphs: &[&str]) -> PackageContracts {
    let mut all = vec![
        graph("init1", kind::INIT),
        graph("prefill64", kind::PREFILL),
        graph("snapshot1", kind::SNAPSHOT),
        graph("decode1", kind::DECODE),
    ];
    all.extend(graphs.iter().map(|name| graph(name, kind::VISION)));
    PackageContracts {
        path: "synthetic-multi-image.safetensors".into(),
        model: ModelContract {
            version: 1,
            vocabulary: 262_144,
            vision: VisionCapacity {
                features_per_request: 4096,
                max_images: 4,
                patches_per_feature: 4,
                patch_capacities: capacities.to_vec(),
                feature_slots: 4,
            },
            cache: Default::default(),
            frontend: FrontendContract::default(),
            audio: None,
            graphs: all,
        },
        frontend: ember_core::FrontendSettings::default(),
        max_sequence_tokens: 4096,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    }
}

fn image(width: usize, height: usize, patches: u32, tokens: u32) -> ember_core::VisionInputs {
    ember_core::VisionInputs {
        width,
        height,
        num_patches: patches,
        positions: ember_core::ImagePositions::MRoPE,
        image_tokens: tokens,
        published_features: tokens,
        cu_seqlens: [0, patches as i32],
        pixel_values: Vec::new(),
        position_ids: Vec::new(),
        interpolation_indices: Vec::new(),
        interpolation_weights: Vec::new(),
        merge_indices: Vec::new(),
    }
}

/// One, two and three images each get one tower launch, in request order,
/// before the prefill. The first image keeps the old single-image ladder.
#[test]
fn every_image_gets_one_tower_launch_in_request_order() {
    let pkg = package(
        &[256, 1024, 4096],
        &["vision256", "vision1024", "vision4096"],
    );
    let one = [image(256, 256, 225, 56)];
    assert_eq!(
        super::default_ladder_with_images(&pkg, 4, 2, &one, None).unwrap(),
        vec![
            "init1",
            "vision256",
            "prefill64",
            "snapshot1",
            "decode1",
            "snapshot1"
        ]
    );

    let two = [image(320, 192, 225, 56), image(192, 320, 576, 144)];
    assert_eq!(
        super::default_ladder_with_images(&pkg, 4, 2, &two, None).unwrap(),
        vec![
            "init1",
            "vision256",
            "vision1024",
            "prefill64",
            "snapshot1",
            "decode1",
            "snapshot1"
        ]
    );

    let three = [
        image(320, 192, 225, 56),
        image(192, 320, 576, 144),
        image(384, 256, 900, 225),
    ];
    assert_eq!(
        super::default_ladder_with_images(&pkg, 4, 2, &three, None).unwrap(),
        vec![
            "init1",
            "vision256",
            "vision1024",
            "vision1024",
            "prefill64",
            "snapshot1",
            "decode1",
            "snapshot1"
        ]
    );
}

/// The single-image ladder is unchanged for an image a bucket covers.
/// An image past every declared bucket has no ladder, single or multi:
/// the largest graph is never used for rows its kernels do not cover.
#[test]
fn an_image_past_every_bucket_has_no_ladder() {
    let pkg = package(&[256, 1024], &["vision256", "vision1024"]);
    let expected = vec![
        "init1",
        "vision256",
        "prefill64",
        "snapshot1",
        "decode1",
        "snapshot1",
    ];
    let one = [image(256, 256, 225, 56)];
    assert_eq!(
        super::default_ladder_with_media(&pkg, 4, 2, Some(&one[0]), None).unwrap(),
        expected,
        "the one-image ladder still starts with vision256 at the same index"
    );
    assert_eq!(
        super::default_ladder_with_images(&pkg, 4, 2, &one, None).unwrap(),
        expected,
        "the new image-slice API reproduces the frozen legacy list"
    );

    let oversized = [image(2048, 2048, 2048, 512)];
    let err = super::default_ladder_with_media(&pkg, 4, 2, Some(&oversized[0]), None)
        .expect_err("one oversized image has no covering bucket");
    assert!(
        format!("{err}").contains("largest vision bucket (vision1024)"),
        "the refusal names the largest declared bucket: {err}"
    );
    let err = super::default_ladder_with_images(&pkg, 4, 2, &oversized, None)
        .expect_err("the image-slice API refuses the same image");
    assert!(
        format!("{err}").contains("largest vision bucket (vision1024)"),
        "the image-slice refusal names the bucket: {err}"
    );

    let mixed = [image(256, 256, 225, 56), image(2048, 2048, 2048, 512)];
    assert!(
        super::default_ladder_with_images(&pkg, 4, 2, &mixed, None).is_err(),
        "a multi-image request may not truncate the oversized image"
    );
}

/// Neither selector falls back when no declared bucket covers the patch
/// count. A single image is a capacity refusal naming the largest bucket;
/// several images additionally get the no-truncation wording.
#[test]
fn bucket_selection_never_falls_back() {
    let pkg = package(&[256, 1024], &["vision256", "vision1024"]);
    assert_eq!(
        super::vision_graph(&pkg, 576).as_deref(),
        Some("vision1024")
    );
    assert_eq!(super::vision_graph(&pkg, 2048), None);
    assert_eq!(
        super::vision_coverage(&pkg, 2048, false),
        super::VisionCoverage::PastCapacity {
            largest: "vision1024".to_string()
        }
    );
    assert_eq!(
        super::vision_coverage(&pkg, 2048, true),
        super::VisionCoverage::Truncating {
            largest: "vision1024".to_string()
        }
    );
    let no_vision = package(&[], &[]);
    assert_eq!(
        super::vision_coverage(&no_vision, 2048, false),
        super::VisionCoverage::Absent
    );
}

/// The CLI and the HTTP seam take the same admission: declared limits,
/// bucket coverage for every image, and the rendered prompt's image runs.
/// `ember infer --contract --image A --image B` must refuse exactly what
/// `ember serve` refuses.
#[test]
fn the_cli_admission_refuses_what_the_server_refuses() {
    let mut pkg = package(&[256, 1024], &["vision256", "vision1024"]);
    pkg.frontend.image = Some(ember_core::contract::ImageSettings {
        image_token_id: Some(1000),
        ..Default::default()
    });
    let first = image(320, 192, 225, 56);
    let second = image(192, 320, 576, 144);
    let admitted = [first.clone(), second];
    let mut tokens = vec![7u32];
    tokens.extend([1000u32; 56]);
    tokens.push(8);
    tokens.extend([1000u32; 144]);
    tokens.push(9);
    assert!(
        super::admit_image_request(&pkg, &tokens, &admitted).is_ok(),
        "two delimited images within the declared limits are admitted"
    );

    let mut collapsed = vec![7u32];
    collapsed.extend([1000u32; 200]);
    collapsed.push(9);
    let err = super::admit_image_request(&pkg, &collapsed, &admitted).unwrap_err();
    assert!(
        format!("{err}").contains("cannot delimit several images"),
        "{err}"
    );

    pkg.model.vision.max_images = 1;
    let err = super::admit_image_request(&pkg, &tokens, &admitted).unwrap_err();
    assert!(format!("{err}").contains("maximum of 1"), "{err}");
    pkg.model.vision.max_images = 4;

    let oversized_multi = [first.clone(), image(2048, 2048, 2048, 512)];
    let mut multi_tokens = vec![7u32];
    multi_tokens.extend([1000u32; 56]);
    multi_tokens.push(8);
    multi_tokens.extend([1000u32; 512]);
    multi_tokens.push(9);
    let err = super::admit_image_request(&pkg, &multi_tokens, &oversized_multi).unwrap_err();
    assert!(
        format!("{err}").contains("without truncating"),
        "the multi-image bucket must not fall back: {err}"
    );

    let no_vision = package(&[], &[]);
    let err = super::admit_image_request(&no_vision, &tokens, &admitted).unwrap_err();
    assert!(format!("{err}").contains("text-only"), "{err}");

    let oversized = [image(2048, 2048, 2048, 512)];
    let mut oversized_tokens = vec![7u32];
    oversized_tokens.extend([1000u32; 512]);
    oversized_tokens.push(9);
    let err = super::admit_image_request(&pkg, &oversized_tokens, &oversized)
        .expect_err("one oversized image has no covering bucket either");
    assert!(
        format!("{err}").contains("largest vision bucket (vision1024)"),
        "the single-image capacity refusal names the largest bucket: {err}"
    );
    assert!(
        !format!("{err}").contains("text-only"),
        "a vision package past capacity is not a text-only build: {err}"
    );
}
