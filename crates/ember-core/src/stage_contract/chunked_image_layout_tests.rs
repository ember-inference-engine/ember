//! The `stage_contract` chunked image-layout tests, moved out of `stage_contract.rs` unchanged.
    use super::*;
    use crate::vision::{ImagePositions, VisionInputs};

    fn image(tokens: u32, side: usize) -> VisionInputs {
        image_with(tokens, side, ImagePositions::Linear)
    }

    fn mrope_image(tokens: u32, side: usize) -> VisionInputs {
        image_with(tokens, side, ImagePositions::MRoPE)
    }

    fn image_with(tokens: u32, side: usize, positions: ImagePositions) -> VisionInputs {
        VisionInputs {
            width: side,
            height: side,
            num_patches: tokens * 9,
            positions,
            image_tokens: tokens,
            published_features: tokens,
            cu_seqlens: [0, (tokens * 9) as i32],
            pixel_values: vec![0.0; 8],
            position_ids: vec![0; 8],
            interpolation_indices: vec![0; 8],
            interpolation_weights: vec![0.0; 8],
            merge_indices: Vec::new(),
        }
    }

    /// A prefill chunk that starts inside the second image must keep the
    /// request-wide feature rows and the full span's right distances. Laying
    /// out the chunk alone restarted both at zero, so the second image's tail
    /// read image 0's rows and the third image read image 1's.
    #[test]
    fn a_chunk_inside_an_image_keeps_global_rows_and_span_distances() {
        let images = [image(4, 64), image(4, 128)];
        // text(2) image0(4) sep(1) image1(4) text(1)
        let prompt = [
            7u32, 8, 1000, 1000, 1000, 1000, 9, 1000, 1000, 1000, 1000, 10,
        ];
        let chunk = &prompt[7..10];
        let layout = windowed_layout(&prompt, chunk, &images, 1000, 7);
        assert_eq!(layout.features, vec![4, 5, 6], "image 1's rows");
        assert_eq!(layout.left, vec![0, 1, 2]);
        assert_eq!(
            layout.right,
            vec![3, 2, 1],
            "distance to the full span end, not this chunk's end"
        );
        assert_eq!(layout.positions, vec![7, 7, 7, 8, 8, 8, 9, 9, 9]);
        assert_eq!(layout.next_position, 10);
    }

    /// A chunk whose first token lies inside a long image run must still take
    /// the whole prompt's feature rows and span distances: two 256-token images
    /// place the 2x768 boundary at token 512, so a 7-token window from 512 is
    /// deep inside image 1.
    #[test]
    fn a_chunk_starting_inside_an_image_run_keeps_global_rows() {
        let images = [image(256, 32), image(256, 32)];
        // text(5) image0(256) separators(2) image1(256) text(1)
        let mut prompt = vec![7u32, 8, 9, 10, 11];
        prompt.extend_from_slice(&[1000u32; 256]);
        prompt.push(12);
        prompt.push(13);
        prompt.extend_from_slice(&[1000u32; 256]);
        prompt.push(14);
        assert_eq!(prompt.len(), 520);
        let chunk = &prompt[512..519];
        assert!(chunk.iter().all(|t| *t == 1000), "7 tokens inside image 1");
        let layout = windowed_layout(&prompt, chunk, &images, 1000, 512);
        assert_eq!(layout.features, (505..512).collect::<Vec<i32>>());
        assert_eq!(layout.left, (249..256).collect::<Vec<i64>>());
        assert_eq!(layout.right, (0..7).rev().collect::<Vec<i64>>());
        let positions: Vec<i64> = (512..519).flat_map(|p| [p, p, p]).collect();
        assert_eq!(layout.positions, positions);
        assert_eq!(layout.next_position, 519);
    }

    /// The mRoPE path must keep the whole-prompt cursor and the image's own
    /// grid axes across a chunk boundary, not restart at the chunk.
    #[test]
    fn a_mrope_chunk_uses_the_global_cursor_and_grid() {
        let images = [mrope_image(4, 64), mrope_image(4, 128)];
        let prompt = [
            7u32, 8, 1000, 1000, 1000, 1000, 9, 1000, 1000, 1000, 1000, 10,
        ];
        let layout = windowed_layout(&prompt, &prompt[7..10], &images, 1000, 7);
        // image 0 (2x2) advances the cursor by 2, the separator by one, and
        // image 1 (4x4) starts at 5: (5,5,5), (5,5,6), (5,5,7).
        assert_eq!(layout.positions, vec![5, 5, 5, 5, 5, 6, 5, 5, 7]);
        assert_eq!(layout.features, vec![4, 5, 6]);
        assert_eq!(layout.right, vec![3, 2, 1]);
    }

    /// A chunk after the images keeps the sequential position cursor when it
    /// has no image tokens of its own.
    #[test]
    fn a_text_chunk_after_images_keeps_the_position_cursor() {
        let images = [image(4, 64), image(4, 128)];
        let prompt = [
            7u32, 8, 1000, 1000, 1000, 1000, 9, 1000, 1000, 1000, 1000, 10,
        ];
        let layout = windowed_layout(&prompt, &prompt[11..12], &images, 1000, 11);
        assert_eq!(layout.features, vec![-1]);
        assert_eq!(layout.left, vec![0]);
        assert_eq!(layout.right, vec![0]);
        assert_eq!(layout.positions, vec![11, 11, 11]);
    }

#[test]
fn token_layout_window_matches_full_token_layout_for_every_slice() {
    for mode in [ImagePositions::MRoPE, ImagePositions::Linear] {
        let images = [image_with(4, 64, mode), image_with(6, 96, mode)];
        let prompt = [
            1u32, 2, 1000, 1000, 1000, 1000, 3, 4, 1000, 1000, 1000, 1000, 1000, 1000, 5, 6, 7,
        ];
        let full = crate::stage::token_layout(&prompt, &images, 1000, 0);
        for start in 0..prompt.len() {
            for end in (start + 1)..=prompt.len() {
                let win = windowed_layout(&prompt, &prompt[start..end], &images, 1000, start);
                assert_eq!(
                    win.positions,
                    full.positions[start * 3..end * 3],
                    "{mode:?} [{start}..{end}) positions"
                );
                assert_eq!(
                    win.features,
                    full.features[start..end],
                    "{mode:?} [{start}..{end}) features"
                );
                assert_eq!(
                    win.left,
                    full.left[start..end],
                    "{mode:?} [{start}..{end}) left"
                );
                assert_eq!(
                    win.right,
                    full.right[start..end],
                    "{mode:?} [{start}..{end}) right"
                );
            }
        }
    }
}

    /// The no-image fast path still lays out its own chunk (no whole prompt
    /// scan for a text-only request).
    #[test]
    fn a_text_only_chunk_uses_the_chunk_local_layout() {
        let prompt = [1u32, 2, 3, 4];
        let layout = windowed_layout(&prompt, &prompt[2..4], &[], 1000, 2);
        assert_eq!(layout.features, vec![-1, -1]);
        assert_eq!(layout.positions, vec![2, 2, 2, 3, 3, 3]);
        assert_eq!(layout.next_position, 4);
    }
