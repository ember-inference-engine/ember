//! Vision request limits: decoded-buffer budgets, image counts, contract refusals, and read caps.
use super::*;

#[test]
fn an_image_above_the_decoded_buffer_budget_is_refused_before_decoding() {
    use base64::Engine as _;
    let png = base64::engine::general_purpose::STANDARD
        .decode(PIXEL_BOMB_PNG)
        .expect("fixture base64");
    assert_eq!(png.len(), 68, "the bomb is tiny");
    let req = serde_json::json!({"images": [PIXEL_BOMB_PNG]});
    let err = request_images(&req, true, 4, false, "/v1/chat/completions")
        .expect_err("the header exceeds the decoded budget");
    let message = format!("{err:#}");
    assert!(
        message.contains("1x100000000")
            && message.contains("400000000")
            && message.contains("image limit"),
        "the refusal names the header and the byte budget: {message}"
    );
    assert_eq!(
        decoded_image_bytes(1, 100_000_000, png::ColorType::Rgba, png::BitDepth::Eight),
        Some(400_000_000),
        "the guard's arithmetic matches png's output_buffer_size for the bomb"
    );

    // A normal fixture still decodes at the same budget.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
    let req = serde_json::json!({"image_path": path});
    let images =
        request_images(&req, true, 4, false, "/v1/chat/completions").expect("a 64x64 fixture fits");
    assert_eq!(images.len(), 1);
    assert_eq!((images[0].0, images[0].1), (64, 64));
    assert_eq!(images[0].2.len(), 64 * 64 * 3);
}

/// `max_pixels` is the resize bound, not an input refusal: 5000x4000 is
/// 20,000,000 pixels, and its 80,000,000-byte RGBA buffer is inside the
/// 256 MiB decoded budget, so it still reaches `smart_resize` and is
/// downscaled rather than 400'd.
#[test]
fn a_twenty_megapixel_image_is_inside_the_budget_and_still_downscales() {
    let bytes = decoded_image_bytes(5000, 4000, png::ColorType::Rgba, png::BitDepth::Eight)
        .expect("a 20 MP header fits in u64");
    assert_eq!(bytes, 80_000_000);
    assert!(bytes <= MAX_DECODED_IMAGE_BYTES);
    let (w, h) = ember_core::vision::smart_resize(5000, 4000, 65_536, 16_777_216);
    assert_eq!((w, h), (4576, 3648), "the Qwen resize still runs");
    assert!(w as u64 * h as u64 <= 16_777_216);
}

/// An image larger than every declared vision bucket is refused by name,
/// not as if the package were text-only. The selector returns no graph for
/// it, and the refusal must say the image is past the largest bucket so the
/// operator knows the package and the image disagree on capacity.
#[test]
fn an_image_past_the_largest_bucket_is_refused_by_name() {
    use crate::contract_stage::{vision_capacity, vision_coverage, vision_graph};
    use ember_core::contract::{GraphContract, VisionCapacity};

    let graph = |name: &str| GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind: 7, // VISION
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    };
    let pkg = crate::contract_stage::PackageContracts {
        path: std::path::PathBuf::from("/test/vision-package"),
        model: ember_core::ModelContract {
            version: 0,
            vocabulary: 32,
            vision: VisionCapacity {
                features_per_request: 1824,
                max_images: 4,
                patches_per_feature: 9,
                patch_capacities: vec![261, 1026, 4104],
                feature_slots: 4,
            },
            cache: Default::default(),
            frontend: Default::default(),
            audio: None,
            graphs: vec![graph("vision261"), graph("vision1026"), graph("vision4104")],
        },
        frontend: Default::default(),
        max_sequence_tokens: 4096,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    };
    let image = vision_image(4489, 499);

    // 4104 is the largest declared bucket; 4105 is past every bucket.
    assert_eq!(vision_capacity(&pkg, 4104), Some(4104));
    assert_eq!(vision_graph(&pkg, 4104).as_deref(), Some("vision4104"));
    assert_eq!(vision_capacity(&pkg, 4105), None);
    assert_eq!(vision_graph(&pkg, 4105), None);
    assert_eq!(
        vision_coverage(&pkg, 4105, false),
        VisionCoverage::PastCapacity {
            largest: "vision4104".to_string(),
        }
    );

    let message = image_support_error(&[image], VisionLimits::of(&pkg), |patches| {
        vision_coverage(&pkg, patches, false)
    })
    .expect("an image past the largest bucket is refused");
    assert!(message.contains("4489 patches"), "{message}");
    assert!(message.contains("499 image token(s)"), "{message}");
    assert!(
        message.contains("largest vision bucket (vision4104)"),
        "{message}"
    );
    assert!(!message.contains("text-only"), "{message}");
}

/// Two images are a normal request: each publishes into the request's one
/// feature slot at its own offset. Only a package-declared dimension can
/// refuse them, and the message names that dimension.
#[test]
fn two_images_are_accepted_when_the_package_declares_room() {
    let limits = image_limits(4);
    let images = [vision_image(2304, 256), vision_image(2304, 256)];
    let message = image_support_error(&images, limits, |_| {
        VisionCoverage::Graph("vision4104".to_string())
    });
    assert_eq!(message, None, "two images fit the declared limits");

    let five = [
        vision_image(2304, 256),
        vision_image(2304, 256),
        vision_image(2304, 256),
        vision_image(2304, 256),
        vision_image(2304, 256),
    ];
    let message = image_support_error(&five, limits, |_| {
        VisionCoverage::Graph("vision4104".to_string())
    })
    .expect("five images exceed the declared image count");
    assert!(message.contains("maximum of 4"), "{message}");
    assert!(message.contains("5 images"), "{message}");

    // Feature rows are the second dimension: two images fit, but a package
    // whose window is smaller than their sum refuses the request.
    let message = image_support_error(
        &images,
        VisionLimits {
            features_per_request: 100,
            ..limits
        },
        |_| VisionCoverage::Graph("vision4104".to_string()),
    )
    .expect("the feature window is exceeded");
    assert!(message.contains("512 feature rows"), "{message}");
    assert!(message.contains("100-row"), "{message}");

    // The raw reader accepts the same two images and returns them in order.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
    let req = serde_json::json!({"images": [path, path]});
    let decoded = request_images(&req, true, 4, false, "/v1/chat/completions")
        .expect("two images fit the raw reader");
    assert_eq!(decoded.len(), 2);
}

/// A package's declared `max_images` is refused from the raw JSON, before
/// any entry is read or decoded; a multi-image request inside the limit
/// reaches the decoder. A non-contract server refuses any image before a
/// read, preserving its documented `contract_required` precedence.
#[test]
fn images_above_the_effective_maximum_are_refused_from_the_raw_json_before_decoding() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
    let five = serde_json::json!({"images": [path, path, path, path, path]});
    let err = request_images(&five, true, 4, false, "/v1/chat/completions")
        .expect_err("five images exceed four");
    let refusal = err
        .downcast_ref::<ImageCountRefusal>()
        .expect("the refusal is the typed 422");
    assert_eq!((refusal.count, refusal.max), (5, 4));
    assert_eq!(refusal.bound, CountBound::Package);
    assert!(refusal.message().contains("maximum of 4"));
    assert!(refusal.message().contains("5 images"));

    // Counted before any path is read: the missing first entry is not the
    // error, and the decoder never sees any entry.
    let dead = serde_json::json!({"images": ["/no/such/image.png", path, path, path, path]});
    let dead_err = request_images(&dead, true, 4, false, "/v1/chat/completions")
        .expect_err("five entries are still refused");
    assert!(dead_err.downcast_ref::<ImageCountRefusal>().is_some());

    // A non-contract server refuses any image before reading it, keeping
    // the documented `contract_required` precedence.
    let contract_err = request_images(&five, false, 4, false, "/v1/chat/completions")
        .expect_err("a non-contract server refuses the image list");
    assert!(contract_err
        .downcast_ref::<ContractRequiredRefusal>()
        .is_some());
    let one = serde_json::json!({"image_path": path});
    let contract_err = request_images(&one, false, 4, false, "/v1/chat/completions")
        .expect_err("a non-contract server refuses one image before reading");
    assert!(contract_err
        .downcast_ref::<ContractRequiredRefusal>()
        .is_some());

    // The typed refusal maps to the established 422 body and counts once.
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reject_chat_input(&mut conn, &mut metrics, &err);
    assert_eq!(metrics.errors, 1);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 422"));
    let body = json_body(&reply);
    assert_eq!(body["error"]["code"], "unsupported_image");
}

#[test]
fn a_package_without_vision_graphs_keeps_a_one_image_raw_bound() {
    assert_eq!(raw_image_limit(false, 0), 1, "text-only default");
    assert_eq!(raw_image_limit(false, 4), 1, "no graph can serve four");
    assert_eq!(
        raw_image_limit(true, 0),
        1,
        "vision package: a zero bound is rejected at boot and floored here"
    );
    assert_eq!(raw_image_limit(true, 4), 4, "vision package: declared cap");

    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
    let two = serde_json::json!({"images": [path, path]});
    let err = request_images(
        &two,
        true,
        raw_image_limit(false, 0),
        false,
        "/v1/chat/completions",
    )
    .expect_err("a package without vision graphs reads one image at most");
    let refusal = err
        .downcast_ref::<ImageCountRefusal>()
        .expect("the refusal is the typed 422");
    assert_eq!((refusal.count, refusal.max), (2, 1));
    assert_eq!(refusal.bound, CountBound::Package);
    assert!(refusal.message().contains("per-request maximum of 1"));
}

/// A declared count wider than the seam's rail is still refused at the rail
/// from the raw JSON, before any entry is read; the rail itself is inclusive.
#[test]
fn a_declared_count_wider_than_the_server_rail_is_bounded_before_reading() {
    // Nonexistent paths prove nothing was read: a read attempt would fail
    // first, so only the counted JSON can produce this refusal.
    let dead = serde_json::json!({
        "images": vec!["/no/such/image.png"; MAX_REQUEST_IMAGES + 1]
    });
    let err = request_images(&dead, true, 64, false, "/v1/chat/completions")
        .expect_err("17 images exceed the rail even when the package declares 64");
    let refusal = err
        .downcast_ref::<ImageCountRefusal>()
        .expect("the refusal is the typed 422");
    assert_eq!(refusal.count, MAX_REQUEST_IMAGES + 1);
    assert_eq!(refusal.max, MAX_REQUEST_IMAGES as u64);
    assert_eq!(
        refusal.bound,
        CountBound::Rail,
        "the rail names itself, not the package's wider count"
    );
    assert!(refusal.message().contains("server's maximum"));

    // The rail is inclusive: exactly the rail is not a count refusal.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
    let at_rail = serde_json::json!({"images": vec![path; MAX_REQUEST_IMAGES]});
    assert_eq!(
        request_images(&at_rail, true, 64, false, "/v1/chat/completions")
            .expect("the rail is inclusive")
            .len(),
        MAX_REQUEST_IMAGES
    );
}

/// The per-image budget does not multiply with the image count: two
/// headers that are each inside 256 MiB sum past the request budget and are
/// refused while reading headers, before either buffer is allocated.
#[test]
fn a_multi_image_request_above_the_decoded_budget_is_refused_from_headers() {
    let declared = decoded_image_bytes(1, 33_554_433, png::ColorType::Rgba, png::BitDepth::Eight)
        .expect("the header fits in u64");
    assert_eq!(declared, 134_217_732);
    assert!(
        declared <= MAX_DECODED_IMAGE_BYTES,
        "one image is inside the per-image budget"
    );

    let two = serde_json::json!({"images": [HALF_BUDGET_PNG, HALF_BUDGET_PNG]});
    let err = request_images(&two, true, 4, false, "/v1/chat/completions")
        .expect_err("two images exceed the per-request budget");
    let message = format!("{err:#}");
    assert!(message.contains("2 images"), "{message}");
    assert!(message.contains("268435464"), "{message}");
    assert!(message.contains("per-request image budget"), "{message}");

    // One such image is inside the request budget and reaches the decoder;
    // this fixture carries no pixel data, so the decode is what fails.
    let one = serde_json::json!({"images": [HALF_BUDGET_PNG]});
    let err = request_images(&one, true, 4, false, "/v1/chat/completions")
        .expect_err("the fixture has no pixel data");
    assert!(
        !format!("{err:#}").contains("budget"),
        "the header budget admitted one image"
    );
}

#[test]
fn the_early_contract_refusal_maps_to_422_contract_required() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let err: anyhow::Error = ContractRequiredRefusal.into();
    reject_chat_input(&mut conn, &mut metrics, &err);
    assert_eq!(metrics.errors, 1);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 422"));
    assert_eq!(json_body(&reply)["error"]["code"], "contract_required");
}

#[test]
fn image_paths_are_regular_files_within_the_read_cap() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
    let bytes = read_image_file(path).expect("the fixture is a regular file");
    assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    let err = read_image_file_at_most(path, 4).expect_err("the fixture is over 4 bytes");
    assert!(
        format!("{err:#}").contains("above the 4-byte image limit"),
        "{err:#}"
    );

    #[cfg(target_os = "linux")]
    {
        let err = read_image_file("/dev/zero").expect_err("a character device is not an image");
        assert!(format!("{err:#}").contains("not a regular file"), "{err:#}");
    }
}

#[test]
fn one_to_three_images_are_admitted_within_declared_limits() {
    let limits = VisionLimits {
        max_images: 4,
        features_per_request: 4096,
        feature_slots: 1,
    };
    let second = vision_image(576, 144);
    let third = vision_image(900, 225);
    for images in [
        vec![vision_image(225, 56)],
        vec![vision_image(225, 56), second.clone()],
        vec![vision_image(225, 56), second, third],
    ] {
        assert_eq!(
            image_support_error(&images, limits, |_| VisionCoverage::Graph(
                "vision4096".to_string()
            )),
            None,
            "{} images fit the declared limits",
            images.len()
        );
    }

    // The count is a package-declared dimension, named in the refusal.
    let three = [
        vision_image(225, 56),
        vision_image(576, 144),
        vision_image(900, 225),
    ];
    let message = image_support_error(
        &three,
        VisionLimits {
            max_images: 2,
            ..limits
        },
        |_| VisionCoverage::Graph("vision4096".to_string()),
    )
    .expect("three images exceed a declared maximum of two");
    assert!(message.contains("3 images"), "{message}");
    assert!(message.contains("maximum of 2"), "{message}");

    // The feature window is the second dimension, and it applies to one
    // image too: a single 300-token image past a 200-row window is refused.
    let message = image_support_error(
        &[vision_image(576, 300)],
        VisionLimits {
            features_per_request: 200,
            ..limits
        },
        |_| VisionCoverage::Graph("vision512".to_string()),
    )
    .expect("one 300-token image exceeds a 200-row window");
    assert!(message.contains("300 feature rows"), "{message}");
    assert!(message.contains("200-row"), "{message}");

    // The feature window is the second dimension.
    let two = [vision_image(576, 300), vision_image(576, 300)];
    let message = image_support_error(
        &two,
        VisionLimits {
            features_per_request: 500,
            ..limits
        },
        |_| VisionCoverage::Graph("vision4096".to_string()),
    )
    .expect("two 300-token images exceed a 500-row window");
    assert!(message.contains("600 feature rows"), "{message}");
    assert!(message.contains("500-row"), "{message}");

    // The feature window must be declared for a multi-image request; a
    // package that omits it cannot prove the cumulative rows fit.
    let message = image_support_error(
        &[vision_image(225, 56), vision_image(225, 56)],
        VisionLimits {
            features_per_request: 0,
            ..limits
        },
        |_| VisionCoverage::Graph("vision256".to_string()),
    )
    .expect("two images need a declared feature window");
    assert!(
        message.contains("no per-request image feature window"),
        "{message}"
    );
    assert_eq!(
        image_support_error(
            &[vision_image(225, 56)],
            VisionLimits {
                features_per_request: 0,
                ..limits
            },
            |_| VisionCoverage::Graph("vision256".to_string())
        ),
        None,
        "a single image keeps the legacy path when the window is undeclared"
    );

    // The boundary is inclusive: exactly the declared window fits, one more
    // row refuses.
    let exact = [vision_image(256, 300), vision_image(256, 300)];
    assert_eq!(
        image_support_error(
            &exact,
            VisionLimits {
                features_per_request: 600,
                ..limits
            },
            |_| VisionCoverage::Graph("vision512".to_string())
        ),
        None
    );
    let over = [vision_image(256, 300), vision_image(256, 301)];
    let message = image_support_error(
        &over,
        VisionLimits {
            features_per_request: 600,
            ..limits
        },
        |_| VisionCoverage::Graph("vision512".to_string()),
    )
    .expect("601 rows exceed a 600-row window");
    assert!(message.contains("601 feature rows"), "{message}");

    // A package that declares no count means no count limit.
    assert_eq!(
        image_support_error(
            &[
                vision_image(225, 56),
                vision_image(225, 56),
                vision_image(225, 56)
            ],
            VisionLimits {
                max_images: 0,
                ..limits
            },
            |_| VisionCoverage::Graph("vision256".to_string())
        ),
        None,
        "max_images 0 is the package's 'undeclared', not one image"
    );

    // A package that declares no slot can still serve the legacy single
    // image, but a multi-image request has no proven place to put the rows.
    assert_eq!(
        image_support_error(
            &[vision_image(225, 56)],
            VisionLimits {
                feature_slots: 0,
                ..limits
            },
            |_| VisionCoverage::Graph("vision256".to_string())
        ),
        None
    );
    let message = image_support_error(
        &[vision_image(225, 56), vision_image(225, 56)],
        VisionLimits {
            feature_slots: 0,
            ..limits
        },
        |_| VisionCoverage::Graph("vision256".to_string()),
    )
    .expect("two images need a declared feature slot");
    assert!(message.contains("no vision feature slot"), "{message}");

    // A missing graph is still the first refusal.
    let message = image_support_error(&[vision_image(225, 56)], limits, |_patches| {
        VisionCoverage::Absent
    })
    .expect("a text-only package has no vision graph");
    assert!(message.contains("no vision graph"), "{message}");
}

#[test]
fn a_non_contract_server_rejects_images() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let images = [vision_image(256, 64)];

    assert!(reject_images_without_contract(
        &mut conn,
        &mut metrics,
        false,
        &images
    ));
    assert_eq!(metrics.errors, 1);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 422"));
    let body = json_body(&reply);
    assert_eq!(body["error"]["code"], "contract_required");

    // A contract server passes this seam; the package lookup decides next.
    let (mut conn, _client) = pair();
    assert!(!reject_images_without_contract(
        &mut conn,
        &mut metrics,
        true,
        &images
    ));
    assert!(!reject_images_without_contract(
        &mut conn,
        &mut metrics,
        false,
        &[]
    ));
    assert_eq!(metrics.errors, 1);
}
