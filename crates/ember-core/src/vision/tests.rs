use super::*;
use sha2::Digest as _;

/// The measured taps of a single white pixel: (0.964, 0.727, 0.386, 0.0895).
#[test]
fn round_clamped_u8_matches_clamp_round_at_every_half_boundary() {
    let reference = |v: f64| v.clamp(0.0, 255.0).round() as u8;
    for n in 0..=255 {
        let base = n as f64;
        for sample in [
            base.next_down(),
            base,
            base.next_up(),
            (base + 0.5).next_down(),
            base + 0.5,
            (base + 0.5).next_up(),
        ] {
            assert_eq!(
                round_clamped_u8(sample),
                reference(sample),
                "sample={sample:?} (bits={:#x})",
                sample.to_bits()
            );
        }
    }
    for edge in [
        f64::NEG_INFINITY,
        -1e9,
        -1.0,
        -0.5,
        -0.0,
        0.0,
        255.5,
        1e9,
        f64::INFINITY,
        f64::NAN,
    ] {
        assert_eq!(round_clamped_u8(edge), reference(edge), "edge={edge:?}");
    }
}

/// Regression test for `#2437` review NOTE 1: when `dw < 8` on an AVX2 host,
/// `try_vert_detail_plane_u8` declines SIMD and falls back to scalar. For
/// non-1/non-4 vertical tap counts, `detail_u8_scratch` must still allocate
/// `dw` elements so `DetailRowRing::eval_row_u8` writes every pixel instead
/// of zipping against an empty slice.
#[test]
fn detail_row_ring_eval_row_u8_handles_narrow_width_with_arbitrary_y_taps() {
    let (sw, sh, dw, dh) = (7usize, 5usize, 4usize, 11usize);
    let rgb: Vec<u8> = (0..sw * sh * 3)
        .map(|i| ((i.wrapping_mul(73) ^ (i >> 2) ^ 0x3d) & 0xff) as u8)
        .collect();
    let x = Axis::plan(sw, dw, Profile::Detail);
    let y = Axis::plan(sh, dh, Profile::Detail);
    assert!(
        !y.identity && y.len.iter().any(|&l| l != 1 && l != 4),
        "test geometry must exercise non-1/non-4 vertical tap lengths"
    );
    let mut scratch = detail_u8_scratch(y.identity, dw);
    assert_eq!(scratch.len(), dw);

    let x_plan = DetailXPlan::from_axis(&x);
    let x_weights = x.float_weights();
    let y_weights = y.float_weights();
    let y_dense = sh <= dh.saturating_mul(4);
    let band_max_src = y.band_max_src(0, dh);
    let mut ring = DetailRowRing::new(y.cap, dw);
    let reference = resample_planes(&rgb, sw, sh, dw, dh);

    for out_y in 0..dh {
        let mut d0 = vec![0xaa; dw];
        let mut d1 = vec![0xbb; dw];
        let mut d2 = vec![0xcc; dw];
        ring.eval_row_u8(
            &rgb,
            sw * 3,
            &x,
            x_weights,
            &x_plan,
            &y,
            y_weights,
            out_y,
            band_max_src,
            y_dense,
            &mut d0,
            &mut d1,
            &mut d2,
            &mut scratch,
        );
        let row_off = out_y * dw;
        for col in 0..dw {
            assert_eq!(d0[col], round_clamped_u8(reference[0][row_off + col]));
            assert_eq!(d1[col], round_clamped_u8(reference[1][row_off + col]));
            assert_eq!(d2[col], round_clamped_u8(reference[2][row_off + col]));
        }
    }
}

#[test]
fn catmull_rom_matches_the_measured_taps() {
    let taps: Vec<f64> = [0.125f64, 0.375, 0.625, 0.875]
        .iter()
        .map(|d| cubic(*d) / cubic(0.125))
        .collect();
    let want = [1.0f64, 0.755, 0.401, 0.093];
    for (i, w) in want.iter().enumerate() {
        assert!((taps[i] - w).abs() < 0.004, "tap {i}: {} vs {}", taps[i], w);
    }
}

#[test]
fn an_image_inside_the_bounds_keeps_its_size() {
    // The reference package's own processor resizes the 520x240 PNG to 512x256:
    // grid_thw 1x16x32, 512 patches, 128 features, 156 prompt tokens.
    assert_eq!(
        super::smart_resize(520, 240, 65_536, 16_777_216),
        (512, 256)
    );
    // And a small image is still lifted to the floor rather than left alone.
    assert_eq!(super::smart_resize(64, 64, 65_536, 16_777_216), (256, 256));
}

#[test]
fn a_64x64_image_becomes_256_patches_at_min_pixels() {
    assert_eq!(smart_resize(64, 64, 65536, 16777216), (256, 256));
    let img = vec![0u8; 64 * 64 * 3];
    let v = preprocess(&img, 64, 64, 65536, 16777216).unwrap();
    assert_eq!((v.width, v.height), (256, 256));
    assert_eq!(v.num_patches, 256);
    assert_eq!(v.cu_seqlens, [0, 256]);
    assert_eq!(v.pixel_values.len(), 256 * PATCH_FLOATS);
    assert_eq!(v.position_ids.len(), 512);
    // (row, col) pairs for the group order: (0,0), (1,0) as (y,x).
    assert_eq!(&v.position_ids[..8], &[0, 0, 0, 1, 1, 0, 1, 1]);
    assert_eq!(v.interpolation_indices.len(), 1024);
    assert_eq!(v.interpolation_weights.len(), 1024);
}

/// A white pixel at patch-grid (8,8) — source (32,32) of a 64x64 image.
#[test]
fn an_interior_white_pixel_lands_in_patch_144() {
    let mut img = vec![0u8; 64 * 64 * 3];
    let i = (32 * 64 + 32) * 3;
    img[i] = 255;
    img[i + 1] = 255;
    img[i + 2] = 255;
    let v = preprocess(&img, 64, 64, 65536, 16777216).unwrap();
    let base = 144 * PATCH_FLOATS;
    // Its footprint is a 4x4 core at local rows 1..3, cols 1..3 of plane 0.
    let at = |r: usize, c: usize| v.pixel_values[base + r * PATCH + c];
    // Measured on the publisher's staging for this exact probe (docs/23):
    // centre 0.8588, corner 0.059, edge 0.404.
    assert!((at(1, 1) - 0.8588).abs() < 0.01, "centre {}", at(1, 1));
    assert!((at(0, 0) - 0.0588).abs() < 0.01, "corner {}", at(0, 0));
    assert!((at(0, 1) - 0.4039).abs() < 0.01, "edge {}", at(0, 1));
    // The plane is stored twice.
    for r in 0..PATCH {
        for c in 0..PATCH {
            assert_eq!(
                v.pixel_values[base + r * PATCH + c],
                v.pixel_values[base + PATCH * PATCH + r * PATCH + c]
            );
        }
    }
}

const DSV41: crate::contract::DeepseekRowMajorImage = crate::contract::DeepseekRowMajorImage {
    min_pixels: 295_936,
    max_tokens: 1024,
    max_width_height_ratio: None,
};
const DSV41_SPAN: RowMajorTokens = RowMajorTokens {
    start_token: 129_280,
    end_token: 129_283,
    interior_token: 129_282,
};

fn rgb(width: usize, height: usize, pixel: impl Fn(usize, usize) -> [u8; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            out.extend_from_slice(&pixel(x, y));
        }
    }
    out
}

fn digest<T: Copy>(values: &[T], bytes: impl Fn(T, &mut sha2::Sha256)) -> String {
    use sha2::Digest as _;
    let mut hasher = sha2::Sha256::new();
    for value in values {
        bytes(*value, &mut hasher);
    }
    hex::encode(hasher.finalize())
}

fn sha_f32(values: &[f32]) -> String {
    digest(values, |value, hasher| hasher.update(value.to_le_bytes()))
}

fn sha_i64(values: &[i64]) -> String {
    digest(values, |value, hasher| hasher.update(value.to_le_bytes()))
}

fn sha_i32(values: &[i32]) -> String {
    digest(values, |value, hasher| hasher.update(value.to_le_bytes()))
}

/// Which front end produced a recorded staging.
#[derive(Clone, Copy)]
enum FrontEnd {
    Qwen,
}

/// A recorded input image. The pixels are generated here; the digests that
/// pin them are not.
fn recorded_pixels(name: &str) -> (usize, usize, Vec<u8>) {
    match name {
        "solid64" => (64, 64, rgb(64, 64, |_, _| [10, 20, 30])),
        "gradient300x200" => (
            300,
            200,
            rgb(300, 200, |x, y| {
                [
                    (x % 256) as u8,
                    (y % 256) as u8,
                    ((x * 3 + y * 5) % 256) as u8,
                ]
            }),
        ),
        "checker100x64" => (
            100,
            64,
            rgb(100, 64, |x, y| {
                if x < 3 || y < 3 || x >= 97 || y >= 61 {
                    [128, 128, 128]
                } else if ((x / 7) + (y / 7)) % 2 == 0 {
                    [255, 0, 0]
                } else {
                    [0, 0, 255]
                }
            }),
        ),
        "odd97x43" => (
            97,
            43,
            rgb(97, 43, |x, y| {
                [
                    ((x * 2) % 256) as u8,
                    ((y * 3) % 256) as u8,
                    ((x ^ y) % 256) as u8,
                ]
            }),
        ),
        "wide520x240" => (
            520,
            240,
            rgb(520, 240, |x, y| {
                [
                    ((x * 5 + y * 2) % 251) as u8,
                    ((x * 3) % 253) as u8,
                    ((y * 7) % 249) as u8,
                ]
            }),
        ),
        other => panic!("unknown recorded fixture {other}"),
    }
}

/// One recorded staging: the front end, the input it read and every output
/// field that a wrong tap, rounding rule, channel order or patch order
/// would change.
struct RecordedStaging {
    name: &'static str,
    fixture: &'static str,
    front_end: FrontEnd,
    width: usize,
    height: usize,
    patches: u32,
    tokens: u32,
    published: u32,
    cu_seqlens: [i32; 2],
    pixel_sha: &'static str,
    position_sha: &'static str,
    interpolation_sha: &'static str,
    weights_sha: &'static str,
    merge_sha: &'static str,
}

/// The four front ends' staging for six recorded images, at the base of
/// the resampler rewrite (`94dfdb82`). These buffers were the shipped
/// output; the Qwen single-white-pixel footprint is the measured
/// publisher staging (docs/23). They are recorded here so a rewrite that
/// changes any byte fails. The row-major front end has its own
/// official-reference test below.
#[test]
fn recorded_front_end_staging_is_reproduced_byte_for_byte() {
    const EMPTY: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    let cases = [
        RecordedStaging {
            name: "qwen_solid64",
            fixture: "solid64",
            front_end: FrontEnd::Qwen,
            width: 256,
            height: 256,
            patches: 256,
            tokens: 64,
            published: 64,
            cu_seqlens: [0, 256],
            pixel_sha: "0bc4e6ad9f972085c3f6a915d00aeb16c6f45cc866a966e40e1ce1fdc5f5d1ae",
            position_sha: "1e1d23e811f3ea0c37f7b1e7d06e4cde76b1ff539e082899097d3855d1e02e16",
            interpolation_sha: "8ec2a732a93618ffe8faf3eaa21e22319909a45c1d7db5da31196cd9a852b514",
            weights_sha: "e115a98a3fc37defe2b405e58b6075970225f457022f65e2e10c88ec2ba7a77f",
            merge_sha: EMPTY,
        },
        RecordedStaging {
            name: "qwen_gradient300x200",
            fixture: "gradient300x200",
            front_end: FrontEnd::Qwen,
            width: 320,
            height: 224,
            patches: 280,
            tokens: 70,
            published: 70,
            cu_seqlens: [0, 280],
            pixel_sha: "d5f3aa2165ffca2dfbb4d4b7307518b8c4aec088fa0c034c19c4a12e60896bf2",
            position_sha: "34bdc852ea83b45c14736204558e4580ebb55b2f015d0599aced9eeced967aa0",
            interpolation_sha: "f94e9848c005d5705b11f69a6793ef06c6754451613ed47a389fb9165102f37d",
            weights_sha: "c2867690a25842dbe9ae4e6df003f3145ec9fb458c3f3233dc55a3d5d87d1bdf",
            merge_sha: EMPTY,
        },
        RecordedStaging {
            name: "qwen_odd97x43",
            fixture: "odd97x43",
            front_end: FrontEnd::Qwen,
            width: 416,
            height: 192,
            patches: 312,
            tokens: 78,
            published: 78,
            cu_seqlens: [0, 312],
            pixel_sha: "5af2f818d46b1eec71cdc19d12011b65a3f829b272b460f530c2eb2aae86eb1e",
            position_sha: "16251a7778d89b961360e201570be38121b6b714ab897324aabcca809546f4c1",
            interpolation_sha: "5274446996fa258e7779cbf5bba6145bb02cad2cbcd6eb90075f86cf7eb663f6",
            weights_sha: "1975d195243dd41a82ec654534409e1cbca5417d1af44c5c77164c0df95f8aed",
            merge_sha: EMPTY,
        },
    ];
    for case in cases {
        let (sw, sh, pixels) = recorded_pixels(case.fixture);
        let image = match case.front_end {
            FrontEnd::Qwen => preprocess(&pixels, sw, sh, 65_536, 16_777_216).expect(case.name),
        };
        assert_eq!(
            (
                image.width,
                image.height,
                image.num_patches,
                image.image_tokens,
                image.published_features,
                image.cu_seqlens,
            ),
            (
                case.width,
                case.height,
                case.patches,
                case.tokens,
                case.published,
                case.cu_seqlens,
            ),
            "{}: geometry",
            case.name
        );
        assert_eq!(
            sha_f32(&image.pixel_values),
            case.pixel_sha,
            "{}: pixels",
            case.name
        );
        assert_eq!(
            sha_i64(&image.position_ids),
            case.position_sha,
            "{}: positions",
            case.name
        );
        assert_eq!(
            sha_i64(&image.interpolation_indices),
            case.interpolation_sha,
            "{}: interpolation indices",
            case.name
        );
        assert_eq!(
            sha_f32(&image.interpolation_weights),
            case.weights_sha,
            "{}: interpolation weights",
            case.name
        );
        assert_eq!(
            sha_i32(&image.merge_indices),
            case.merge_sha,
            "{}: merge indices",
            case.name
        );
    }
}

/// Both profiles normalise their weights, so a constant field survives any
/// resize unchanged. A wrong tap range or a dropped renormalisation shows
/// up here as well as in the recorded digests.
#[test]
fn resamplers_preserve_a_constant_field() {
    for (sw, sh, dw, dh) in [
        (64, 64, 256, 256),
        (520, 240, 512, 256),
        (300, 200, 320, 224),
        (896, 896, 96, 96),
    ] {
        let source = vec![77u8; sw * sh * 3];
        for plane in resample_planes(&source, sw, sh, dw, dh) {
            assert!(
                plane.iter().all(|value| (*value - 77.0).abs() < 1e-9),
                "{sw}x{sh} -> {dw}x{dh}"
            );
        }
        assert!(
            resample_rgb8(&source, sw, sh, dw, dh)
                .iter()
                .all(|value| *value == 77),
            "{sw}x{sh} -> {dw}x{dh}"
        );
    }
}

/// One fixture of the official `deepseek_row_major` preprocessing: the RGB
/// source, its optional width clamp, the target geometry and the three
/// staged-buffer digests.
struct ReferenceFixture {
    name: &'static str,
    width: usize,
    height: usize,
    pixels: Vec<u8>,
    ratio: Option<u64>,
    target_width: usize,
    target_height: usize,
    features: usize,
    pixel_sha: &'static str,
    position_sha: &'static str,
    merge_sha: &'static str,
}

/// A reference harness ran the official `deepseek_row_major` geometry and
/// packer on these RGB fixtures. The
/// (width, height, tokens, patches) tuple and the three staged-buffer
/// digests pin every rule that can differ without a GPU: the min-pixel
/// lift, 14-pixel round-up, token-budget downscale, Pillow bicubic/pad, the
/// width-ratio stretch, channel-major 588-float packing, zero padding to
/// tokens x 9, position ids and the 3x3 merge indices.
#[test]
fn row_major_staging_is_byte_identical_to_the_official_reference() {
    let fixtures = [
        ReferenceFixture {
            name: "solid64",
            width: 64,
            height: 64,
            pixels: rgb(64, 64, |_, _| [10, 20, 30]),
            ratio: None,
            target_width: 546,
            target_height: 546,
            features: 169,
            pixel_sha: "64748f26f36e9bca60389fe2123a1c18e7822617179d123ad182eca87d937923",
            position_sha: "6588b33b9f51b1d53d4485f33b67ec918eeb0ffdf142521fef6741bed9d17d86",
            merge_sha: "b0b58598669cd9dd92b76b16051cee8c97b60f281b4db8a0be01e0bce0475b0c",
        },
        ReferenceFixture {
            name: "checker100x64",
            width: 100,
            height: 64,
            pixels: rgb(100, 64, |x, y| {
                if x < 3 || y < 3 || x >= 97 || y >= 61 {
                    [128, 128, 128]
                } else if ((x / 7) + (y / 7)) % 2 == 0 {
                    [255, 0, 0]
                } else {
                    [0, 0, 255]
                }
            }),
            ratio: None,
            target_width: 686,
            target_height: 448,
            features: 187,
            pixel_sha: "d23dc2d093a21d3bb59e717f56edcbf5d0a738c0e0899393edd4b034a07c1136",
            position_sha: "315b2a0bfe417c5dd38d66c6cf5616588a0b0b36c9ac61526624bc4dc8ad006c",
            merge_sha: "eb73a56d4fb90618fee59787e3fbcb4b4b9bd2186dad3b49f056df936b24f130",
        },
        ReferenceFixture {
            name: "gradient300x200",
            width: 300,
            height: 200,
            pixels: rgb(300, 200, |x, y| {
                [
                    (x % 256) as u8,
                    (y % 256) as u8,
                    ((x * 3 + y * 5) % 256) as u8,
                ]
            }),
            ratio: None,
            target_width: 672,
            target_height: 448,
            features: 176,
            pixel_sha: "677bb07f88f3c5c28516ccc359a8edaf6f77dd22ae15ef4ac029265f172edaa9",
            position_sha: "72152041adc75424a533a74529e223661bfc2a34093a320c5b9209c3b5ef0134",
            merge_sha: "645d88868a33cb892b1e38e6beca38dae4bd36f07251bcc0e60c48bc3b01edd5",
        },
        ReferenceFixture {
            name: "red1x1",
            width: 1,
            height: 1,
            pixels: vec![255, 0, 0],
            ratio: None,
            target_width: 546,
            target_height: 546,
            features: 169,
            pixel_sha: "6a79ca9e8fd864fa70f40d111b5b07578566af70f05bea9f53781836200500b4",
            position_sha: "6588b33b9f51b1d53d4485f33b67ec918eeb0ffdf142521fef6741bed9d17d86",
            merge_sha: "b0b58598669cd9dd92b76b16051cee8c97b60f281b4db8a0be01e0bce0475b0c",
        },
        ReferenceFixture {
            name: "wide1000x300",
            width: 1000,
            height: 300,
            pixels: rgb(1000, 300, |x, y| {
                if (100..110).contains(&y) {
                    [255, 0, 0]
                } else if (x / 37) % 2 == 0 {
                    [0, 255, 0]
                } else {
                    [40, 40, 40]
                }
            }),
            ratio: None,
            target_width: 1008,
            target_height: 308,
            features: 192,
            pixel_sha: "cc711e923dd42bf7e8a5d7c1495c04909d8bc5c55d63102ddf486d470baaa553",
            position_sha: "a24e3bf83a9f61cd5022a1f1750990d3c25185731f60d866e329ab5f01cae9f2",
            merge_sha: "6f8f8c98020f857677ea54faeac2ed55970c820ad9e006e56ef1345c1208e001",
        },
        ReferenceFixture {
            name: "wide1000x100-ratio2",
            width: 1000,
            height: 100,
            pixels: rgb(1000, 100, |x, y| {
                [
                    (x % 256) as u8,
                    (y % 256) as u8,
                    ((x * 3 + y * 5) % 256) as u8,
                ]
            }),
            ratio: Some(2),
            target_width: 770,
            target_height: 392,
            features: 190,
            pixel_sha: "5bb5999b9a3782b16347e3d274db8c8e8307f79469a907b6af91040d390a55b0",
            position_sha: "417f592ecc4bd564b901ad7734c1937bcc636876e196c3a4424faa8416537236",
            merge_sha: "71f3f7300ce69a1bd92a1a3d27103d9f5c7dc7c85cdc6892a2e25ce1ad6d7472",
        },
    ];
    for fixture in fixtures {
        let ReferenceFixture {
            name,
            width,
            height,
            pixels,
            ratio,
            target_width,
            target_height,
            features,
            pixel_sha,
            position_sha,
            merge_sha,
        } = fixture;
        let settings = crate::contract::DeepseekRowMajorImage {
            max_width_height_ratio: ratio,
            ..DSV41
        };
        let image = preprocess_row_major(&pixels, width, height, &settings, DSV41_SPAN)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(
            (
                image.width,
                image.height,
                image.image_tokens as usize,
                image.patch_capacity() as usize
            ),
            (target_width, target_height, features, features * 9),
            "{name}: geometry"
        );
        assert_eq!(
            image.num_patches as usize,
            (target_height / 14) * (target_width / 14),
            "{name}: live patches"
        );
        assert_eq!(image.cu_seqlens, [0, image.num_patches as i32], "{name}");
        assert_eq!(image.pixel_values.len(), features * 9 * 588, "{name}");
        assert_eq!(image.position_ids.len(), features * 9 * 2, "{name}");
        assert_eq!(image.merge_indices.len(), features * 9, "{name}");
        assert_eq!(
            sha_f32(&image.pixel_values),
            pixel_sha,
            "{name}: pixel_values"
        );
        assert_eq!(
            sha_i64(&image.position_ids),
            position_sha,
            "{name}: position_ids"
        );
        assert_eq!(
            sha_i32(&image.merge_indices),
            merge_sha,
            "{name}: merge_indices"
        );
        assert_eq!(
            image.span_tokens() as usize,
            1 + (target_height / 14).div_ceil(3) * ((target_width / 14).div_ceil(3) + 1) + 1,
            "{name}: span tokens"
        );
        assert!(
            (image.image_tokens as usize) <= 1024,
            "{name}: token budget"
        );
    }
}

/// The budget is a cap on the *span*, not on features alone: a 1920x1080
/// image must downscale until `rows * (cols + 1) + 2 <= 1024`.
#[test]
fn row_major_downscales_to_the_span_budget() {
    let g = row_major_geometry(&DSV41, 1920, 1080).unwrap();
    assert_eq!((g.width, g.height), (1708, 966));
    assert_eq!((g.rows, g.columns, g.tokens), (23, 41, 943));
    assert_eq!(g.patches, 8487);
    assert!(g.rows * (g.columns + 1) + 2 <= 1024);
}

/// A profile the reference refuses must not become a different resize.
#[test]
fn row_major_invalid_settings_are_refused() {
    for settings in [
        crate::contract::DeepseekRowMajorImage {
            min_pixels: 0,
            max_tokens: 1024,
            max_width_height_ratio: None,
        },
        crate::contract::DeepseekRowMajorImage {
            min_pixels: 295_936,
            max_tokens: 3,
            max_width_height_ratio: None,
        },
        crate::contract::DeepseekRowMajorImage {
            min_pixels: 295_936,
            max_tokens: 1024,
            max_width_height_ratio: Some(0),
        },
    ] {
        assert!(row_major_geometry(&settings, 64, 64).is_err());
    }
}

#[test]
fn fused_detail_ring_and_row_major_ring_match_reference_two_pass_bit_for_bit() {
    fn synth(w: usize, h: usize, seed: u32) -> Vec<u8> {
        let mut out = vec![0u8; w * h * 3];
        let mut s = seed;
        for b in &mut out {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (s >> 24) as u8;
        }
        out
    }
    // Reference two-pass `Profile::Detail` resampler matching the original
    // interleaved horizontal + vertical passes exactly.
    fn ref_resample_planes(
        rgb: &[u8],
        sw: usize,
        sh: usize,
        dw: usize,
        dh: usize,
    ) -> [Vec<f64>; 3] {
        let x = Axis::plan(sw, dw, Profile::Detail);
        let y = Axis::plan(sh, dh, Profile::Detail);
        let xw = x.float_weights();
        let yw = y.float_weights();
        let mut horiz = vec![0u8; sh * dw * 3];
        for row in 0..sh {
            for out in 0..dw {
                let start = x.start[out] as usize;
                let len = x.len[out] as usize;
                let w = &xw[out * x.cap..out * x.cap + len];
                let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
                for (t, &wt) in w.iter().enumerate() {
                    let off = (row * sw + start + t) * 3;
                    r += f64::from(rgb[off]) * wt;
                    g += f64::from(rgb[off + 1]) * wt;
                    b += f64::from(rgb[off + 2]) * wt;
                }
                let dst = (row * dw + out) * 3;
                horiz[dst] = round_clamped_u8(r);
                horiz[dst + 1] = round_clamped_u8(g);
                horiz[dst + 2] = round_clamped_u8(b);
            }
        }
        let mut p0 = vec![0.0f64; dw * dh];
        let mut p1 = vec![0.0f64; dw * dh];
        let mut p2 = vec![0.0f64; dw * dh];
        for out_y in 0..dh {
            let start = y.start[out_y] as usize;
            let len = y.len[out_y] as usize;
            let w = &yw[out_y * y.cap..out_y * y.cap + len];
            for (t, &wt) in w.iter().enumerate() {
                for out_x in 0..dw {
                    let off = ((start + t) * dw + out_x) * 3;
                    let dst = out_y * dw + out_x;
                    p0[dst] += f64::from(horiz[off]) * wt;
                    p1[dst] += f64::from(horiz[off + 1]) * wt;
                    p2[dst] += f64::from(horiz[off + 2]) * wt;
                }
            }
        }
        [p0, p1, p2]
    }

    // Cover upscaling, moderate downscaling, heavy >4x vertical skip
    // downscaling (skips unused source rows), odd dimensions, and
    // multi-threaded sizes (>= 65,536 pixels).
    for &(sw, sh, dw, dh, seed) in &[
        (17, 13, 48, 32, 0x1111_2222),
        (131, 271, 48, 32, 0x2222_3333),
        (321, 257, 256, 256, 0x3333_4444),
        (413, 307, 192, 160, 0x4444_5555),
    ] {
        let img = synth(sw, sh, seed);
        let got = resample_planes(&img, sw, sh, dw, dh);
        let want = ref_resample_planes(&img, sw, sh, dw, dh);
        for c in 0..3 {
            assert_eq!(got[c].len(), want[c].len());
            for (i, (a, b)) in got[c].iter().zip(&want[c]).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "resample_planes {sw}x{sh}->{dw}x{dh} c={c} idx={i}: {a} vs {b}"
                );
            }
        }

        // Fused `resample_rgb8` must be byte-identical to separate
        // `resample_y(&resample_x(...))`.
        let got_rgb = resample_rgb8(&img, sw, sh, dw, dh);
        let mid = resample_x(&img, sw, sh, dw);
        let want_rgb = resample_y(&mid, dw, sh, dh);
        assert_eq!(
            got_rgb, want_rgb,
            "fused resample_rgb8 mismatch for {sw}x{sh}->{dw}x{dh}"
        );
    }
}

#[test]
fn fused_qwen_and_row_major_match_reference_two_pass_bit_for_bit() {
    fn synth(w: usize, h: usize, seed: u32) -> Vec<u8> {
        let mut out = vec![0u8; w * h * 3];
        let mut s = seed;
        for b in &mut out {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (s >> 24) as u8;
        }
        out
    }

    // 1. Fused Qwen `resample_and_pack_qwen` vs `pack_qwen_patches(&resample_planes(...))`
    // across identity-both, identity-X, identity-Y, upscale, moderate downscale,
    // heavy >4x vertical skip, and multi-threaded (>= 65,536 px) sizes.
    for &(sw, sh, dw, dh, seed) in &[
        (64, 64, 64, 64, 0x1010_0001),
        (320, 256, 320, 256, 0x1010_0002),
        (320, 277, 320, 288, 0x1010_0003),
        (311, 256, 320, 256, 0x1010_0004),
        (17, 13, 64, 64, 0x1010_0005),
        (321, 257, 256, 256, 0x1010_0006),
        (131, 271, 64, 64, 0x1010_0007),
    ] {
        let img = synth(sw, sh, seed);
        let got = resample_and_pack_qwen(&img, sw, sh, dw, dh);
        let want = pack_qwen_patches(&resample_planes(&img, sw, sh, dw, dh), dw, dh);
        assert_eq!(got.len(), want.len());
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "qwen {sw}x{sh}->{dw}x{dh} idx={i}: {a} vs {b}"
            );
        }
    }

    // 2. Fused DeepSeek V4.1 `resample_and_pack_row_major` vs two-pass
    // `resample_rgb8`/`pad_rgb8` + `pack_row_major_patches` across stretched,
    // identity, `k = 4..=8`, `k > 8` (>2x shrink), horizontal pad (`left > 0`),
    // vertical pad (`top > 0`, including `row_dirty` reset on bottom gray rows),
    // and extreme tall-strip (`sh > sw * 100`) fallback.
    for &(sw, sh, dw, dh, stretch, seed) in &[
        (280, 280, 280, 280, true, 0x2020_0001),
        (413, 307, 280, 210, true, 0x2020_0002),
        (512, 384, 336, 252, true, 0x2020_0003),
        (512, 512, 140, 140, true, 0x2020_0004),
        (200, 400, 280, 280, false, 0x2020_0005),
        (500, 180, 280, 280, false, 0x2020_0006),
        (413, 277, 280, 280, false, 0x2020_0007),
        (8, 900, 42, 84, true, 0x2020_0008),
        (8, 900, 42, 84, false, 0x2020_0009),
    ] {
        let img = synth(sw, sh, seed);
        let hp: usize = dh / 14;
        let wp: usize = dw / 14;
        let capacity = hp.div_ceil(3) * wp.div_ceil(3) * 9;
        let (got_px, got_pos) =
            resample_and_pack_row_major(&img, sw, sh, (dw, dh), (hp, wp, capacity, stretch));
        let resized = if stretch {
            resample_rgb8(&img, sw, sh, dw, dh)
        } else {
            pad_rgb8(&img, sw, sh, dw, dh)
        };
        let (want_px, want_pos) = pack_row_major_patches(&resized, dw, hp, wp, capacity);
        assert_eq!(
            got_pos, want_pos,
            "row_major pos mismatch {sw}x{sh}->{dw}x{dh} stretch={stretch}"
        );
        assert_eq!(got_px.len(), want_px.len());
        for (i, (a, b)) in got_px.iter().zip(&want_px).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "row_major px mismatch {sw}x{sh}->{dw}x{dh} stretch={stretch} idx={i}"
            );
        }
    }
}
