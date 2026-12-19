//! The `commands` tests, moved out of `commands.rs` unchanged.
    use super::{rank_check_cmd, rank_check_degree_gate};
    use std::path::PathBuf;

    /// `frontend_settings_json` is the export gate's view of the settings
    /// half. It serialised only the Qwen and DeepSeek row-major arms, so a
    /// Gemma/SigLIP package printed an image object with no profile at all.
    #[test]
    fn frontend_settings_json_prints_every_image_arm() {
        use ember_core::contract::{
            FrontendSettings, Gemma4Image, ImageSettings, PatchMergeGemma4V6, PatchMergeImage,
            SiglipImage,
        };
        let fe = FrontendSettings {
            image: Some(ImageSettings {
                gemma4: Some(Gemma4Image {
                    patch: 16,
                    pool: 3,
                    max_soft_tokens: 280,
                    image_token_id: Some(1),
                    boi_token_id: Some(2),
                    eoi_token_id: Some(3),
                }),
                patch_merge: Some(PatchMergeImage {
                    patch_size: 14,
                    min_pixels: 1,
                    max_pixels: 2,
                    mean_is_finite: true,
                    std_is_positive: true,
                    tokens_are_distinct: true,
                }),
                gemma4_v6: Some(PatchMergeGemma4V6 {
                    patch_size: 16,
                    max_patches: 10,
                    tokens_are_distinct: true,
                }),
                siglip: Some(SiglipImage {
                    image_size: 448,
                    patch: 14,
                    image_token_id: Some(4),
                    image_seq_length: 64,
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let doc = super::frontend_settings_json(&fe);
        for key in ["gemma4", "patch_merge", "gemma4_v6", "siglip"] {
            assert!(doc["image"][key].is_object(), "{key}: {doc}");
        }
        assert_eq!(doc["image"]["gemma4"]["patch"], 16);
        assert_eq!(doc["image"]["siglip"]["image_seq_length"], 64);
        assert_eq!(doc["image"]["profile"], "gemma4");

        // The live/v5b DeepSeek shape the gate compares: the row-major profile
        // and the placeholder id.
        let fe = FrontendSettings {
            eos_token_ids: vec![1],
            image_placeholder_token: Some(129_264),
            image: Some(ImageSettings {
                deepseek_row_major: Some(ember_core::contract::DeepseekRowMajorImage {
                    min_pixels: 295_936,
                    max_tokens: 1024,
                    max_width_height_ratio: None,
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let doc = super::frontend_settings_json(&fe);
        assert_eq!(doc["image"]["profile"], "deepseek_row_major");
        assert_eq!(doc["image"]["deepseek_row_major"]["min_pixels"], 295_936);
        assert_eq!(doc["image"]["deepseek_row_major"]["max_tokens"], 1024);
        assert_eq!(doc["image_placeholder_token"], 129_264);
        assert_eq!(doc["eos_token_ids"], serde_json::json!([1]));
    }

    fn fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(name)
    }

    #[test]
    fn rank_check_boots_a_genuine_abi5_two_rank_world() {
        let publisher = fixture("publisher-abi5-fixture.json");
        rank_check_cmd(
            &fixture("abi5-ple-spec-tp2.safetensors"),
            &publisher,
            5_000,
            false,
        )
        .expect("the genuine ABI5 TP2 package must boot both ranks");
        rank_check_cmd(
            &fixture("abi5-ple-spec-tp2-prepared.safetensors"),
            &publisher,
            5_000,
            false,
        )
        .expect("the prepared ABI5 TP2 handoff must boot both ranks");
    }

    #[test]
    fn rank_check_refuses_an_incoherent_rank_set() {
        let publisher = fixture("publisher-abi5-fixture.json");
        let error = rank_check_cmd(
            &fixture("tp2-mutants/world-3.safetensors"),
            &publisher,
            5_000,
            false,
        )
        .expect_err("a wrong world size must refuse");
        assert!(
            error
                .to_string()
                .contains("signed cluster declares world 3"),
            "{error}"
        );
        let error = rank_check_cmd(
            &fixture("abi5-ple-spec.safetensors"),
            &publisher,
            5_000,
            false,
        )
        .expect_err("rank-check needs at least two ranks");
        let text = error.to_string();
        assert!(
            text.contains("multi-rank package rank-check supports degrees 2..=16")
                && text.contains("carries 1 rank(s)"),
            "{text}"
        );
    }

    #[test]
    fn rank_check_degree_gate_accepts_two_through_max_boot_degree() {
        let max = ember_core::rank::MAX_BOOT_DEGREE;
        assert_eq!(max, 16);
        for degree in 2..=max {
            rank_check_degree_gate(degree)
                .unwrap_or_else(|error| panic!("degree {degree} must pass the gate: {error}"));
        }
        for degree in [0usize, 1, max + 1] {
            let error = rank_check_degree_gate(degree).unwrap_err();
            let text = error.to_string();
            assert!(
                text.contains(&format!("supports degrees 2..={max}"))
                    && text.contains(&format!("carries {degree} rank(s)")),
                "degree {degree} must refuse by name: {text}"
            );
        }
    }
