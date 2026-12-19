//! The linear image-position tests, moved out of `stage.rs` unchanged.
    use super::*;
    use crate::vision::{ImagePositions, VisionInputs};

    fn image(positions: ImagePositions, tokens: u32) -> VisionInputs {
        VisionInputs {
            width: 896,
            height: 896,
            num_patches: tokens * 16,
            positions,
            image_tokens: tokens,
            published_features: tokens,
            cu_seqlens: [0, (tokens * 16) as i32],
            pixel_values: vec![0.0; 8],
            position_ids: vec![0; 8],
            interpolation_indices: vec![0; 8],
            interpolation_weights: vec![0.0; 8],
            merge_indices: Vec::new(),
        }
    }

    /// A SigLIP front end (Gemma) gives each image token one position and leaves
    /// the span's right context as `span_end - position`, zero outside.
    #[test]
    fn linear_image_positions_are_one_per_token() {
        let img = image(ImagePositions::Linear, 4);
        let tokens = [7u32, 1000, 1000, 1000, 1000, 8];
        let layout = token_layout(&tokens, std::slice::from_ref(&img), 1000, 0);
        assert_eq!(
            layout.positions,
            vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5]
        );
        assert_eq!(layout.right, vec![0, 3, 2, 1, 0, 0]);
        assert_eq!(layout.features, vec![-1, 0, 1, 2, 3, -1]);
        assert_eq!(layout.next_position, 6);
    }

    /// The mRoPE front end (Qwen) is unchanged by that: positions fan out over the
    /// patch grid and the cursor advances by the merged grid's longer side.
    #[test]
    fn mrope_image_positions_fan_out_over_the_grid() {
        let mut img = image(ImagePositions::MRoPE, 4);
        img.width = 64;
        img.height = 64;
        let tokens = [7u32, 1000, 1000, 1000, 1000, 8];
        let layout = token_layout(&tokens, std::slice::from_ref(&img), 1000, 0);
        // grid_w = grid_h = 2: (t, t+y, t+x) with the cursor advancing by 2, and
        // the trailing text token then advances it by one more.
        assert_eq!(layout.positions[3..9], [1, 1, 1, 1, 1, 2]);
        assert_eq!(layout.next_position, 4);
    }

    /// An image-marker run after the last declared image is text: the tower
    /// never published a span for it, so those tokens must not borrow image 0's
    /// rows or span distances. Before this, `runs` never advanced, so a marker
    /// run past the last image silently became a phantom image 0.
    #[test]
    fn an_image_marker_run_after_the_last_image_is_text() {
        // One 4-token linear image; the trailing two markers have no image.
        let img = image(ImagePositions::Linear, 4);
        let tokens = [7u32, 1000, 1000, 1000, 1000, 8, 1000, 1000, 9];
        let layout = token_layout(&tokens, std::slice::from_ref(&img), 1000, 0);
        assert_eq!(
            layout.positions,
            vec![
                0, 0, 0, // text
                1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, // image 0
                5, 5, 5, // separator
                6, 6, 6, 7, 7, 7, // phantom markers are ordinary text
                8, 8, 8, // trailing text
            ]
        );
        assert_eq!(layout.features, vec![-1, 0, 1, 2, 3, -1, -1, -1, -1]);
        assert_eq!(layout.left, vec![0, 0, 1, 2, 3, 0, 0, 0, 0]);
        assert_eq!(layout.right, vec![0, 3, 2, 1, 0, 0, 0, 0, 0]);
        assert_eq!(layout.next_position, 9);
    }

    /// A span may be one token longer than the feature band the tower publishes:
    /// Gemma 4 lays out `ceil(patches / pool^2)` tokens but `vision_publish_kernel`
    /// writes only whole pooling windows, `patches / pool^2`. The extra tail token
    /// must not be told to inject a row no launch wrote (a cold-boot zero arena
    /// row); it keeps its own embedding and the span still carries its positions
    /// and right context.
    #[test]
    fn a_span_longer_than_the_published_band_leaves_its_tail_uninjected() {
        let mut img = image(ImagePositions::Linear, 114);
        img.num_patches = 1024;
        img.published_features = 113;
        let mut tokens = vec![7u32];
        tokens.extend(std::iter::repeat_n(1000, 114));
        tokens.push(8);
        let layout = token_layout(&tokens, std::slice::from_ref(&img), 1000, 0);
        let expected: Vec<i32> = std::iter::once(-1)
            .chain(0..113)
            .chain(std::iter::once(-1))
            .chain(std::iter::once(-1))
            .collect();
        assert_eq!(layout.features, expected);
        // The run is still 114 tokens: positions, left and right are untouched.
        assert_eq!(layout.right[1], 113);
        assert_eq!(layout.right[114], 0);
        assert_eq!(layout.next_position, 116);
    }

    /// The processor and the layout agree on a partial final pool window: a
    /// 512x512 Gemma 4 image reports 114 span tokens and 113 published rows, and
    /// the layout leaves exactly the 114th token uninjected.
    #[test]
    fn the_gemma4_processor_reports_the_tail_the_layout_skips() {
        let img = crate::vision::preprocess_gemma4(
            &vec![0u8; 512 * 512 * 3],
            512,
            512,
            crate::vision::Gemma4::default(),
            1026,
        )
        .unwrap();
        assert_eq!((img.image_tokens, img.published_features), (114, 113));
        let mut tokens = vec![7u32];
        tokens.extend(std::iter::repeat_n(1000, 114));
        tokens.push(8);
        let layout = token_layout(&tokens, std::slice::from_ref(&img), 1000, 0);
        assert_eq!(layout.features[1], 0);
        assert_eq!(layout.features[113], 112);
        assert_eq!(layout.features[114], -1);
    }

    /// The next image's rows start at the previous span's length, not at its
    /// published row count: the slot keeps the gap the tower did not fill, so the
    /// second image's ordinals match the offset its vision launch stages.
    #[test]
    fn a_later_image_starts_at_the_previous_span_length_not_its_published_rows() {
        let mut first = image(ImagePositions::Linear, 114);
        first.num_patches = 1024;
        first.published_features = 113;
        let second = image(ImagePositions::Linear, 2);
        let images = [first, second];
        let mut tokens = vec![7u32];
        tokens.extend(std::iter::repeat_n(1000, 114));
        tokens.push(8);
        tokens.extend(std::iter::repeat_n(1000, 2));
        tokens.push(9);
        let layout = token_layout(&tokens, &images, 1000, 0);
        assert_eq!(layout.features[114], -1);
        assert_eq!(layout.features[115], -1);
        assert_eq!(layout.features[116], 114);
        assert_eq!(layout.features[117], 115);
    }

    /// The mRoPE path must switch grids between runs too: a 64px image is a 2x2
    /// patch grid, a 128px image a 4x4 one. A single captured grid would place
    /// the second image's four tokens on the first image's two-wide axes and
    /// stop the cursor after two rows instead of four.
    #[test]
    fn a_second_mrope_image_uses_its_own_grid() {
        let mut first = image(ImagePositions::MRoPE, 4);
        first.width = 64;
        first.height = 64;
        let mut second = image(ImagePositions::MRoPE, 4);
        second.width = 128;
        second.height = 128;
        let images = [first, second];
        let tokens = [1000u32, 1000, 1000, 1000, 8, 1000, 1000, 1000, 1000];
        let layout = token_layout(&tokens, &images, 1000, 0);
        // Run 1 advances by max(2,2) = 2; the separator by one; run 2's tokens
        // fan out on the 4-wide grid from 3 and advance it by 4.
        assert_eq!(
            layout.positions,
            vec![
                0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, // run 1 (2x2)
                2, 2, 2, // separator
                3, 3, 3, 3, 3, 4, 3, 3, 5, 3, 3, 6, // run 2 (4x4)
            ]
        );
        assert_eq!(layout.next_position, 7);
    }

    /// Two linear-position images keep request order: each run gets its own
    /// length, positions continue across the concatenation, and the second run's
    /// feature rows start where the first stopped.
    ///
    /// The linear branch is length-only, so this pins cumulative feature rows;
    /// the run-index grid choice is mRoPE-only.
    #[test]
    fn a_second_linear_image_accumulates_its_own_feature_rows() {
        let first = image(ImagePositions::Linear, 4);
        let mut second = image(ImagePositions::Linear, 2);
        second.width = 512;
        second.height = 512;
        let images = [first, second];
        let tokens = [7u32, 1000, 1000, 1000, 1000, 8, 1000, 1000, 9];
        let layout = token_layout(&tokens, &images, 1000, 0);
        assert_eq!(
            layout.positions,
            vec![
                0, 0, 0, // text
                1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, // image 0
                5, 5, 5, // separator
                6, 6, 6, 7, 7, 7, // image 1, positions continue
                8, 8, 8, // trailing text
            ]
        );
        assert_eq!(layout.features, vec![-1, 0, 1, 2, 3, -1, 4, 5, -1]);
        assert_eq!(layout.left, vec![0, 0, 1, 2, 3, 0, 0, 1, 0]);
        assert_eq!(layout.right, vec![0, 3, 2, 1, 0, 0, 1, 0, 0]);
        assert_eq!(layout.next_position, 9);
    }

    /// The mRoPE path switches grids between runs: a 128x64 image is 4x2, a
    /// 64x128 image is 2x4. A single captured grid would place the second image's
    /// rows on the first image's axes.
    #[test]
    fn a_second_mrope_image_uses_its_own_non_square_grid() {
        let mut first = image(ImagePositions::MRoPE, 4);
        first.width = 128;
        first.height = 64; // 4x2
        let mut second = image(ImagePositions::MRoPE, 3);
        second.width = 64;
        second.height = 128; // 2x4
        let images = [first, second];
        let tokens = [1000u32, 1000, 1000, 1000, 8, 1000, 1000, 1000];
        let layout = token_layout(&tokens, &images, 1000, 0);
        // The third second-run token [5, 6, 5] discriminates the 2x4 grid: a
        // fixed 4x2 grid would emit [5, 5, 7].
        assert_eq!(
            layout.positions,
            vec![
                0, 0, 0, 0, 0, 1, 0, 0, 2, 0, 0, 3, // run 1 (4x2)
                4, 4, 4, // separator
                5, 5, 5, 5, 5, 6, 5, 6, 5, // run 2 (2x4)
            ]
        );
        assert_eq!(layout.features, vec![0, 1, 2, 3, -1, 4, 5, 6]);
        assert_eq!(layout.next_position, 9);
    }

    /// Three images of different, non-square shapes share one feature slot: each
    /// run uses its own grid and the feature ordinals accumulate. This is the
    /// row layout the serve path stages for `images: [a, b, c]`.
    #[test]
    fn three_non_square_images_reuse_one_feature_slot() {
        let mut first = image(ImagePositions::MRoPE, 4);
        first.width = 128;
        first.height = 64; // 4x2
        let mut second = image(ImagePositions::MRoPE, 3);
        second.width = 64;
        second.height = 128; // 2x4
        let mut third = image(ImagePositions::MRoPE, 5);
        third.width = 256;
        third.height = 128; // 8x4
        let images = [first, second, third];
        let tokens = [
            7u32, 1000, 1000, 1000, 1000, 8, 1000, 1000, 1000, 9, 1000, 1000, 1000, 1000, 1000, 10,
        ];
        let layout = token_layout(&tokens, &images, 1000, 0);

        assert_eq!(
            layout.positions,
            vec![
                0, 0, 0, // text
                1, 1, 1, 1, 1, 2, 1, 1, 3, 1, 1, 4, // image 0: 4x2
                5, 5, 5, // separator
                6, 6, 6, 6, 6, 7, 6, 7, 6, // image 1: 2x4
                10, 10, 10, // separator
                11, 11, 11, 11, 11, 12, 11, 11, 13, 11, 11, 14, 11, 11, 15, // image 2: 8x4
                19, 19, 19, // trailing text
            ]
        );
        assert_eq!(
            layout.features,
            vec![-1, 0, 1, 2, 3, -1, 4, 5, 6, -1, 7, 8, 9, 10, 11, -1]
        );
        assert_eq!(
            layout.left,
            vec![0, 0, 1, 2, 3, 0, 0, 1, 2, 0, 0, 1, 2, 3, 4, 0]
        );
        assert_eq!(
            layout.right,
            vec![0, 3, 2, 1, 0, 0, 2, 1, 0, 0, 4, 3, 2, 1, 0, 0]
        );
        assert_eq!(layout.next_position, 20);
    }

    /// A multi-image prompt needs one delimited run per image in request order.
    /// A format that renders two bare markers into one run must fail closed, not
    /// let the layout describe both spans as image 0 while two towers published.
    #[test]
    fn multi_image_prompts_require_one_run_per_image() {
        let first = image(ImagePositions::Linear, 2);
        let second = image(ImagePositions::Linear, 3);
        let images = [first, second];
        let separated = [7u32, 1000, 1000, 8, 1000, 1000, 1000, 9];
        assert_eq!(image_run_lengths(&separated, 1000), vec![2, 3]);
        assert!(validate_image_runs(&separated, &images, 1000).is_ok());

        let collapsed = [7u32, 1000, 1000, 1000, 1000, 1000, 9];
        assert_eq!(image_run_lengths(&collapsed, 1000), vec![5]);
        let err = validate_image_runs(&collapsed, &images, 1000).unwrap_err();
        assert!(
            format!("{err}").contains("cannot delimit several images"),
            "{err}"
        );

        let missing = [7u32, 1000, 1000, 9];
        assert!(validate_image_runs(&missing, &images, 1000).is_err());

        // Single image keeps the legacy path and is not newly refused here.
        assert!(validate_image_runs(&collapsed, &images[..1], 1000).is_ok());
    }
