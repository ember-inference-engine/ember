//! The row-major image tests, moved out of `stage.rs` unchanged.
    use super::*;
    use crate::vision::{preprocess_row_major, RowMajorTokens};

    fn image() -> crate::vision::VisionInputs {
        let settings = crate::contract::DeepseekRowMajorImage {
            min_pixels: 3_136,
            max_tokens: 1024,
            max_width_height_ratio: None,
        };
        preprocess_row_major(
            &vec![90u8; 64 * 64 * 3],
            64,
            64,
            &settings,
            RowMajorTokens {
                start_token: 129_280,
                end_token: 129_283,
                interior_token: 129_282,
            },
        )
        .expect("row-major image")
    }

    #[test]
    fn a_row_major_marker_expands_to_the_declared_span() {
        let img = image();
        assert_eq!((img.width, img.height), (70, 70));
        assert_eq!((img.image_tokens, img.num_patches), (4, 25));
        assert_eq!(img.span_tokens(), 8);
        let ids = [10u32, 11, 129_264, 12];
        let expanded =
            expand_image_spans(&ids, std::slice::from_ref(&img), 129_281, 129_264).unwrap();
        assert_eq!(
            expanded,
            vec![
                10, 11, 129_280, 129_281, 129_281, 129_282, 129_281, 129_281, 129_282, 129_283, 12
            ]
        );
        validate_image_runs(&expanded, std::slice::from_ref(&img), 129_281).unwrap();
        let layout = token_layout(&expanded, std::slice::from_ref(&img), 129_281, 0);
        assert_eq!(
            layout.features,
            vec![-1, -1, -1, 0, 1, -1, 2, 3, -1, -1, -1]
        );
        // The span is eight tokens; its first and last are zero-distance ends.
        assert_eq!(&layout.left[2..10], &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(&layout.right[2..10], &[7, 6, 5, 4, 3, 2, 1, 0]);
        assert_eq!(layout.next_position, 11);
    }

    #[test]
    fn two_row_major_spans_accumulate_feature_offsets() {
        let img = image();
        let ids = [129_264u32, 7, 129_264];
        let expanded =
            expand_image_spans(&ids, &[img.clone(), img.clone()], 129_281, 129_264).unwrap();
        assert_eq!(expanded.len(), 8 + 1 + 8);
        let layout = token_layout(&expanded, &[img.clone(), img], 129_281, 0);
        assert_eq!(layout.features[1], 0);
        assert_eq!(layout.features[5], 3);
        assert_eq!(layout.features[9 + 1], 4);
        assert_eq!(layout.features[9 + 5], 7);
    }

    #[test]
    fn a_marker_count_mismatch_is_refused() {
        let img = image();
        let err = expand_image_spans(
            &[129_264, 129_264],
            std::slice::from_ref(&img),
            129_281,
            129_264,
        )
        .unwrap_err();
        assert!(format!("{err}").contains("placeholder"), "{err}");
        let err = expand_image_spans(&[7], &[img], 129_281, 129_264).unwrap_err();
        assert!(format!("{err}").contains("0 image placeholder"), "{err}");
    }

    #[test]
    fn a_span_with_the_wrong_delimiter_is_refused() {
        let img = image();
        let mut ids = vec![
            129_280, 129_281, 129_281, 129_282, 129_281, 129_281, 129_282, 129_283,
        ];
        ids[6] = 7;
        let err = validate_image_runs(&ids, &[img], 129_281).unwrap_err();
        assert!(format!("{err}").contains("newline delimiter"), "{err}");
    }
