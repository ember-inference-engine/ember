use super::*;

/// A Qwen pixel budget with a zero floor, inverted bounds or values past
/// the 64 Mi-pixel staging bound must be refused before `smart_resize` can
/// upscale a tiny image into overflowing staging arithmetic. Without the
/// guard, `u64::MAX` turned a 1x1 RGB into a 2^32 x 2^32 target whose
/// `num_patches * PATCH_FLOATS` overflows `usize`.
#[test]
fn qwen_preprocess_refuses_invalid_or_oversized_pixel_budgets() {
    let rgb = [1u8, 2, 3];
    for (min_pixels, max_pixels) in [
        (0, 1024),
        (2048, 1024),
        (64 * 1024 * 1024 + 1, 64 * 1024 * 1024 + 1),
        (u64::MAX, u64::MAX),
    ] {
        let err = preprocess(&rgb, 1, 1, min_pixels, max_pixels)
            .expect_err("an out-of-bound Qwen pixel budget is refused");
        assert!(err.to_string().contains("Qwen image"), "{err}");
    }
    // Budgets inside the bound still resize and stage normally.
    let img = vec![0u8; 64 * 64 * 3];
    let v = preprocess(&img, 64, 64, 65_536, 16_777_216).unwrap();
    assert_eq!((v.width, v.height), (256, 256));
}

/// A huge declared side must fail closed before `Axis::plan` allocates
/// `side` entries or the grid/patch products overflow.
#[test]
fn siglip_refuses_an_oversized_side_grid() {
    let huge_side = usize::try_from((usize::MAX as u64 / 14) * 14).unwrap();
    let profile = Siglip {
        side: huge_side,
        patch: 14,
        patches_per_feature: 1,
        ..Siglip::default()
    };
    let err = preprocess_siglip(&[1, 2, 3], 1, 1, profile).expect_err("oversized grid");
    assert!(err.to_string().contains("64 Mi-pixel"), "{err}");
}

/// A thin image whose short side rounds below one patch still owns the
/// full soft-token patch budget on its long side. The old cap divided by
/// `pool^2` and multiplied by `pool`, shrinking the default profile to
/// `280 / 3 = 93` patches instead of `280 * 9 = 2520`.
#[test]
fn gemma4_target_size_gives_a_thin_side_the_full_patch_budget() {
    let g = Gemma4::default();
    assert_eq!(g.target_size(4096, 1), (4096, 16));
    assert_eq!(g.target_size(100_000, 1), (40_320, 16));
    assert_eq!(g.patches(100_000, 1), 2_520);

    // The unified 48 px / pool 1 profile already received the full budget.
    let unified = Gemma4 {
        patch: 48,
        pool: 1,
        max_soft_tokens: 280,
    };
    assert_eq!(unified.target_size(48_000, 1), (13_440, 48));
    assert_eq!(unified.patches(48_000, 1), 280);
}

/// Normalisation with a zero, negative, infinite or NaN standard deviation
/// stages `inf`/`NaN` (or reversed-sign) floats into the tower input. Refuse
/// it before resampling, matching the contract's finite-mean/positive-std
/// requirement; a finite positive profile, including a non-power-of-two std,
/// still runs.
#[test]
fn siglip_refuses_invalid_normalisation() {
    for (mean, std) in [
        (0.5, 0.0),
        (0.5, -0.5),
        (f64::NAN, 0.5),
        (f64::INFINITY, 0.5),
        (0.5, f64::NAN),
        (0.5, f64::INFINITY),
    ] {
        let profile = Siglip {
            side: 14,
            patch: 14,
            patches_per_feature: 1,
            mean,
            std,
        };
        assert!(
            preprocess_siglip(&[1, 2, 3], 1, 1, profile).is_err(),
            "mean={mean:?} std={std:?}"
        );
    }
    let valid = Siglip {
        side: 14,
        patch: 14,
        patches_per_feature: 1,
        mean: 0.5,
        std: 0.3,
    };
    let v = preprocess_siglip(&[1, 2, 3], 1, 1, valid).expect("finite positive std");
    assert_eq!(v.num_patches, 1);
    assert!(v.pixel_values.iter().all(|x| x.is_finite()));
}

/// Every frontend rejects a zero-sized image, an overflowing or oversized
/// extent, and a byte slice that is not exactly `width * height * 3` bytes:
/// Qwen used to panic on a 0x0 image, while Gemma 4 and SigLIP silently
/// ignored trailing bytes.
#[test]
fn frontends_reject_invalid_rgb_extents() {
    let gemma = Gemma4::default();
    let siglip = Siglip::default();
    for (sw, sh) in [(0, 0), (0, 8), (8, 0), (usize::MAX, 2), (8192, 8193)] {
        assert!(
            preprocess(&[], sw, sh, 65_536, 16_777_216).is_err(),
            "qwen accepted {sw}x{sh}"
        );
        assert!(
            preprocess_gemma4(&[], sw, sh, gemma, 0).is_err(),
            "gemma4 accepted {sw}x{sh}"
        );
        assert!(
            preprocess_siglip(&[], sw, sh, siglip).is_err(),
            "siglip accepted {sw}x{sh}"
        );
    }

    let rgb = vec![0u8; 4 * 4 * 3];
    let short = &rgb[..rgb.len() - 1];
    let mut long = rgb.clone();
    long.push(0);
    for bytes in [short, long.as_slice()] {
        assert!(
            preprocess(bytes, 4, 4, 65_536, 16_777_216).is_err(),
            "qwen accepted a non-exact RGB extent"
        );
        assert!(
            preprocess_gemma4(bytes, 4, 4, gemma, 0).is_err(),
            "gemma4 accepted a non-exact RGB extent"
        );
        assert!(
            preprocess_siglip(bytes, 4, 4, siglip).is_err(),
            "siglip accepted a non-exact RGB extent"
        );
    }
}

#[test]
fn thin_rounded_images_stay_inside_the_max_pixel_budget() {
    for (sw, sh, want_w, want_h) in [
        (1_000_000, 1, 524_288, 32),
        (600_000, 1, 524_288, 32),
        (1, 1_000_000, 32, 524_288),
        (1, 600_000, 32, 524_288),
    ] {
        let (w, h) = smart_resize(sw, sh, 65_536, 16_777_216);
        assert_eq!((w, h), (want_w, want_h), "{sw}x{sh}");
        assert!(
            w as u64 * h as u64 <= 16_777_216,
            "{sw}x{sh} -> {w}x{h} exceeds max_pixels"
        );
    }
    // The pinned reference resizes keep their exact dimensions.
    assert_eq!(smart_resize(5000, 4000, 65_536, 16_777_216), (4576, 3648));
    assert_eq!(smart_resize(520, 240, 65_536, 16_777_216), (512, 256));
    assert_eq!(smart_resize(64, 64, 65_536, 16_777_216), (256, 256));
}
