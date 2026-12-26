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
