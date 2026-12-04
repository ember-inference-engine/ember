//! The row-major vision staging test.
    use super::*;
    /// A row-major image stages its padded patch matrix, merge indices and
    /// feature count. These three are the inputs the DeepSeek vision graph
    /// reads; leaving them skipped would run the tower with no patch mapping.
    #[test]
    fn row_major_vision_tensors_are_staged_from_the_prepared_image() {
        let img = crate::vision::preprocess_row_major(
            &vec![90u8; 64 * 64 * 3],
            64,
            64,
            &crate::contract::DeepseekRowMajorImage {
                min_pixels: 3_136,
                max_tokens: 1024,
                max_width_height_ratio: None,
            },
            crate::vision::RowMajorTokens {
                start_token: 129_280,
                end_token: 129_283,
                interior_token: 129_282,
            },
        )
        .expect("row-major image");
        let tokens = [];
        let pages = [];
        let s = sampling();
        let mut c = ctx(&tokens, &pages, &s);
        c.image = Some(&img);
        let g = graph(7);
        let (_, merge) = stage(
            &input("vision_merge_indices", 37, indexing::SCALAR),
            &buffer("vision_merge_indices", "int32", 36 * 4, &[36]),
            &g,
            &c,
        )
        .expect("merge indices stage");
        assert_eq!(merge, i32s(&img.merge_indices));
        let (_, features) = stage(
            &input("vision_num_features", 37, indexing::SCALAR),
            &buffer("vision_num_features", "int32", 4, &[1]),
            &g,
            &c,
        )
        .expect("feature count stages");
        assert_eq!(&features, &4i32.to_le_bytes());
        let (_, pixels) = stage(
            &input("vision_pixel_values", 37, indexing::SCALAR),
            &buffer("vision_pixel_values", "float32", 36 * 588 * 4, &[36 * 588]),
            &g,
            &c,
        )
        .expect("padded patches stage");
        assert_eq!(pixels.len(), 36 * 588 * 4);
        assert_eq!(pixels, f32s(&img.pixel_values));
    }
