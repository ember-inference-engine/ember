//! Lane prefill geometry helpers and their attention-kernel tests.
/// The shared-memory bytes `attn_prefill_kernel` needs for one prefill chunk:
/// a 32-position K tile and V tile, eight query rows, and eight 32-float
/// probability rows. Mirrors the packager's launch descriptor.
#[must_use]
pub(crate) fn lane_prefill_smem(head_dim: u32) -> u64 {
    let stride = head_dim as u64 + 2;
    2 * 32 * stride * 2 + 8 * stride * 2 + 8 * 32 * 4
}

/// `(rows, heads, head_dim)` when a node is a text prefill attention the lane
/// kernel can replace, from the same 21-argument ABI both kernels declare.
/// `None` for decode (one query row), a sliding window (the mma kernel already
/// has it), or a width the lane kernel's 16-register accumulator cannot hold.
#[must_use]
pub(crate) fn lane_prefill_shape(args: &[Vec<u8>]) -> Option<(u32, u32, u32)> {
    if args.len() != 21 {
        return None;
    }
    let word = |i: usize| -> Option<u32> {
        args.get(i)
            .and_then(|a| a.as_slice().try_into().ok())
            .map(u32::from_le_bytes)
    };
    let rows = word(12)?;
    let heads = word(13)?;
    let head_dim = word(15)?;
    let window = word(19)?;
    (rows > 1 && heads > 0 && window == 0 && head_dim == 512).then_some((rows, heads, head_dim))
}

#[cfg(test)]
mod lane_attn_tests {
    use super::{lane_prefill_shape, lane_prefill_smem};

    /// The 21-argument attention ABI both kernels declare: eleven pointers,
    /// then slot_step, rows, heads, kv_heads, head_dim, page_tokens, scale,
    /// pos_stride, window, page_stride.
    fn attention_args(rows: u32, heads: u32, head_dim: u32, window: u32) -> Vec<Vec<u8>> {
        let mut args = vec![vec![0u8; 8]; 21];
        for (index, value) in [
            (11usize, 0u32),
            (12, rows),
            (13, heads),
            (14, 1),
            (15, head_dim),
            (16, 64),
            (17, 1.0f32.to_bits()),
            (18, 3),
            (19, window),
            (20, 16384),
        ] {
            args[index] = value.to_le_bytes().to_vec();
        }
        args
    }

    #[test]
    fn a_512_wide_text_prefill_is_eligible_for_the_lane_kernel() {
        let args = attention_args(512, 8, 512, 0);
        assert_eq!(lane_prefill_shape(&args), Some((512, 8, 512)));
        assert_eq!(
            lane_prefill_smem(512),
            2 * 32 * 514 * 2 + 8 * 514 * 2 + 8 * 32 * 4
        );
    }

    #[test]
    fn a_sliding_window_and_a_decode_row_keep_their_catalog_kernel() {
        // The mma kernel already handles a sliding window; a one-row launch is
        // decode, where the lane kernel's 8-row tile is not the right shape.
        assert_eq!(lane_prefill_shape(&attention_args(512, 8, 512, 512)), None);
        assert_eq!(lane_prefill_shape(&attention_args(1, 8, 512, 0)), None);
    }

    #[test]
    fn a_256_wide_prefill_and_a_short_argument_list_are_not_substituted() {
        assert_eq!(lane_prefill_shape(&attention_args(512, 8, 256, 0)), None);
        assert_eq!(
            lane_prefill_shape(&attention_args(512, 8, 512, 0)[..20]),
            None
        );
    }
}
