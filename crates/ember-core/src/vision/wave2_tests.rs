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

/// Every frontend rejects a zero-sized image, an overflowing or oversized
/// extent, and a byte slice that is not exactly `width * height * 3` bytes.
#[test]
fn frontends_reject_invalid_rgb_extents() {
    for (sw, sh) in [(0, 0), (0, 8), (8, 0), (usize::MAX, 2), (8192, 8193)] {
        assert!(
            preprocess(&[], sw, sh, 65_536, 16_777_216).is_err(),
            "qwen accepted {sw}x{sh}"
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
