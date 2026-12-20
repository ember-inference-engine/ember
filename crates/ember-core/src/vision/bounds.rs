use crate::{Error, Result};

/// The exact RGB8 byte extent of a `sw x sh` image. Every frontend rejects a
/// zero-sized image, an extent whose arithmetic overflows, and a source above
/// the same 64 Mi-pixel bound the row-major front end enforces before it
/// allocates any staging buffer.
pub(super) fn rgb_extent(sw: usize, sh: usize) -> Result<usize> {
    if sw == 0 || sh == 0 {
        return Err(Error::Container(format!(
            "image is {sw}x{sh}, which has no pixels"
        )));
    }
    let pixels = sw
        .checked_mul(sh)
        .filter(|pixels| *pixels <= 64 * 1024 * 1024)
        .ok_or_else(|| Error::Container(format!("image is {sw}x{sh}, outside the input bound")))?;
    pixels
        .checked_mul(3)
        .ok_or_else(|| Error::Container("image extent overflows".into()))
}

/// Validate Gemma 4 processor geometry before any resize or staging arithmetic.
///
/// A package profile controls `patch`, `pool` and the soft-token budget.
/// The processor multiplies all three into its target size and stages
/// `patch * patch * 3` floats per bucket row, so unchecked fields can
/// overflow `usize` or request an unbounded staging allocation. Real
/// Gemma 4 profiles use patch 14/16 (or 48 for the unified tower), pool
/// 1/3 and a budget of 256/280/456; these bounds stay far above those and
/// keep the target image inside the same 64 Mi-pixel input bound every
/// frontend enforces.
pub(super) fn validate_gemma4(
    patch: usize,
    pool: usize,
    max_soft_tokens: usize,
) -> std::result::Result<(), String> {
    if patch == 0 || pool == 0 || max_soft_tokens == 0 {
        return Err(format!(
            "invalid Gemma 4 image settings: patch {patch}, pool {pool}, \
             max_soft_tokens {max_soft_tokens}"
        ));
    }
    if patch > 64 || pool > 64 {
        return Err(format!(
            "invalid Gemma 4 image settings: patch {patch} or pool {pool} exceeds \
             the supported geometry"
        ));
    }
    let pool_squared = pool
        .checked_mul(pool)
        .ok_or_else(|| "Gemma 4 pool extent overflows".to_string())?;
    let max_patches = max_soft_tokens
        .checked_mul(pool_squared)
        .ok_or_else(|| "Gemma 4 patch budget overflows".to_string())?;
    let target_pixels = max_patches
        .checked_mul(patch)
        .and_then(|pixels| pixels.checked_mul(patch))
        .ok_or_else(|| "Gemma 4 target pixel budget overflows".to_string())?;
    if target_pixels > 64 * 1024 * 1024 {
        return Err(format!(
            "Gemma 4 target pixel budget {target_pixels} exceeds the 64 Mi-pixel input bound"
        ));
    }
    Ok(())
}
