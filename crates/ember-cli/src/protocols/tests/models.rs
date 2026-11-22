//! Model-card tests.
use super::*;

    #[test]
    fn model_card_publishes_the_reference_fields() {
        let card = model_card(
            "org/checkpoint",
            1_700_000_000,
            131_072,
            151_936,
            20,
            4,
            2_048,
            64,
            SamplingCard {
                defaults: json!({"temperature": 0.7, "top_p": 0.95, "top_k": 20}),
                ranges: Some(json!({"temperature": [0.0, 2.0]})),
                greedy: false,
            },
            &ImageLimits {
                max_images: 2,
                max_image_tokens: 4096,
                feature_window: 4096,
                max_tokens_per_image: 4096,
                max_pixels: 16_777_216,
                max_bytes: 268_435_456,
            },
            false,
            vec!["text"],
            true,
            true,
            "full",
            true,
        );
        assert_eq!(card["flare"]["tools"], true);
        assert_eq!(card["flare"]["structured_output"], true);
        assert_eq!(card["flare"]["engram"], "full");
        assert_eq!(card["flare"]["engram_conformant"], true);
        assert_eq!(card["id"], "org/checkpoint");
        assert_eq!(card["object"], "model");
        assert_eq!(card["created"], 1_700_000_000);
        assert_eq!(card["owned_by"], "local");
        assert_eq!(card["root"], "org/checkpoint");
        assert_eq!(card["parent"], Value::Null);
        assert_eq!(card["max_model_len"], 131_072);
        assert_eq!(card["permission"][0]["object"], "model_permission");
        assert_eq!(card["permission"][0]["id"], "modelperm-1700000000-0");
        assert_eq!(card["permission"][0]["allow_sampling"], true);
        assert_eq!(card["permission"][0]["allow_logprobs"], true);
        assert_eq!(card["permission"][0]["group"], Value::Null);
        assert_eq!(card["flare"]["vocab_size"], 151_936);
        assert_eq!(card["flare"]["max_top_logprobs"], 20);
        assert_eq!(card["flare"]["max_concurrency"], 4);
        assert_eq!(card["flare"]["default_max_tokens"], 64);
        assert_eq!(card["flare"]["input_modalities"], json!(["text", "image"]));
        assert_eq!(card["flare"]["output_modalities"], json!(["text"]));
        let text_only = model_card(
            "m",
            1,
            8,
            1,
            0,
            1,
            128,
            8,
            SamplingCard {
                defaults: json!({}),
                ranges: None,
                greedy: false,
            },
            &ImageLimits::default(),
            false,
            vec!["text"],
            false,
            false,
            "full",
            true,
        );
        assert_eq!(text_only["flare"]["tools"], false);
        assert_eq!(text_only["flare"]["structured_output"], false);
        assert_eq!(text_only["flare"]["input_modalities"], json!(["text"]));
        assert_eq!(text_only["permission"][0]["allow_logprobs"], false);
    }

