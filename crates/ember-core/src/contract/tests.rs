//! The `contract` tests, moved out of `contract.rs` unchanged.
    use super::*;

    /// One field-2 input: name, source, index.
    fn input(name: &str, source: u64, index: u64) -> Vec<u8> {
        let mut out = vec![0x0a, name.len() as u8];
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&[0x10, source as u8, 0x18, index as u8]);
        out
    }

    /// One field-6 graph contract.
    fn graph(name: &str, inputs: &[(&str, u64, u64)]) -> Vec<u8> {
        let mut body = vec![0x0a, name.len() as u8];
        body.extend_from_slice(name.as_bytes());
        for (n, s, i) in inputs {
            let b = input(n, *s, *i);
            body.push(0x12);
            body.push(b.len() as u8);
            body.extend_from_slice(&b);
        }
        let mut out = vec![0x32, body.len() as u8];
        out.extend_from_slice(&body);
        out
    }

    /// One field-6 graph contract with a field-7 `StateView` pending token.
    fn graph_with_pending(name: &str, kind: u64, pending: &str) -> Vec<u8> {
        let mut body = vec![0x0a, name.len() as u8];
        body.extend_from_slice(name.as_bytes());
        let input = input("request_state_rows", 15, 3);
        body.push(0x12);
        body.push(input.len() as u8);
        body.extend_from_slice(&input);
        let mut view = vec![0x0a, pending.len() as u8];
        view.extend_from_slice(pending.as_bytes());
        body.push(0x3a);
        body.push(view.len() as u8);
        body.extend_from_slice(&view);
        body.extend_from_slice(&[0x40, kind as u8]);
        let mut out = vec![0x32, body.len() as u8];
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn malformed_wire_varints_and_aliasing_field_numbers_are_refused() {
        let overflow = [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x02];
        assert!(varint(&overflow, 0).is_none());
        assert_eq!(
            varint(
                &[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01],
                0
            ),
            Some((u64::MAX, 10))
        );

        let mut aliased = Vec::new();
        // Field number 2^32 + 1 truncates to field 1 if cast to u32.
        crate::pb::put_varint(&mut aliased, ((1u64 << 32) + 1) << 3);
        crate::pb::put_varint(&mut aliased, 7);
        let mut seen = Vec::new();
        assert!(
            visit_wire_fields(&aliased, |num, value| {
                seen.push((num, value));
                Some(())
            })
            .is_none()
        );
        assert!(seen.is_empty(), "aliased field must not reach the visitor");

        let mut ordinary = Vec::new();
        crate::pb::put_u64(&mut ordinary, 1, 7);
        assert!(
            visit_wire_fields(&ordinary, |num, value| {
                assert_eq!((num, value), (1, Val::Varint(7)));
                Some(())
            })
            .is_some()
        );
    }

    #[test]
    fn the_graph_contract_keeps_its_pending_token_view() {
        let mut blob = Vec::new();
        blob.extend(graph_with_pending("decode1", 5, "request_pending_token"));
        blob.extend(graph_with_pending("prefill64", 4, "request_pending_token"));
        let got = parse_contract(&blob);
        assert_eq!(got.len(), 2, "field 7 does not split the record run");
        assert_eq!(
            got[0].pending_token.as_deref(),
            Some("request_pending_token")
        );
        assert_eq!(got[0].kind, 5);
        assert_eq!(
            got[1].pending_token.as_deref(),
            Some("request_pending_token")
        );
        assert_eq!(got[1].kind, 4);

        // A graph without the view keeps `None`; the field is additive and does
        // not change the parse of an older contract.
        let plain = parse_contract(&graph("decode1", &[("request_state_rows", 15, 3)]));
        assert_eq!(plain[0].pending_token, None);
    }

    /// Field 5 is the completion cursor; its field 2 is the declared lag. The
    /// ABI-6 graphs carry it with lag 0, while a graph without the field keeps
    /// `None` so the admission-derived lag stays authoritative.
    #[test]
    fn the_graph_contract_keeps_the_draft_cursor_lag() {
        fn with_cursor(lag: Option<u64>, rows: u64) -> Vec<u8> {
            let mut body = vec![0x0a, 6];
            body.extend_from_slice(b"round1");
            let input = input("request_state_rows", 15, 3);
            body.push(0x12);
            body.push(input.len() as u8);
            body.extend_from_slice(&input);
            body.extend_from_slice(&[0x20, rows as u8]);
            if let Some(lag) = lag {
                body.extend_from_slice(&[0x2a, 0x02, 0x10, lag as u8]);
            }
            body.extend_from_slice(&[0x40, 8]);
            let mut out = vec![0x32, body.len() as u8];
            out.extend_from_slice(&body);
            out
        }

        let zero = parse_contract(&with_cursor(Some(0), 8));
        assert_eq!(zero.len(), 1);
        assert_eq!(zero[0].draft_cursor_lag, Some(0));
        assert_eq!(zero[0].state_rows_per_request, 8);

        let one = parse_contract(&with_cursor(Some(1), 1));
        assert_eq!(one[0].draft_cursor_lag, Some(1));

        let absent = parse_contract(&with_cursor(None, 1));
        assert_eq!(absent[0].draft_cursor_lag, None);
    }

    #[test]
    fn parses_a_run_of_graph_contracts() {
        let mut blob = Vec::new();
        blob.extend(graph(
            "prefill64",
            &[
                ("request_state_rows", 15, 3),
                ("row_slot_ids", 2, 2),
                ("query_lengths", 5, 2),
            ],
        ));
        blob.extend(graph("decode1", &[("request_pending_token", 22, 1)]));
        let got = parse_contract(&blob);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].name, "prefill64");
        assert_eq!(got[0].inputs[0].name, "request_state_rows");
        assert_eq!(got[0].inputs[0].source, 15);
        assert_eq!(got[0].inputs[0].source_name(), "LiveStateRows");
        assert_eq!(got[0].inputs[1].indexing, 2);
        assert_eq!(got[1].name, "decode1");
    }

    #[test]
    fn noise_before_and_after_does_not_break_the_scan() {
        let mut blob = b"\xff\xff garbage \x00".to_vec();
        blob.extend(graph("init1", &[("request_state_rows", 15, 3)]));
        blob.extend(graph("snapshot1", &[("state_row", 16, 2)]));
        blob.extend_from_slice(b"\x32\x01x junk");
        let got = parse_contract(&blob);
        assert_eq!(
            got.iter().map(|g| g.name.as_str()).collect::<Vec<_>>(),
            ["init1", "snapshot1"]
        );
    }

    /// One field-6 graph contract with no field-2 bindings. `kind == 0` leaves
    /// field 8 out; otherwise it is the declared `GraphOperation`.
    fn bare_graph(name: &str, kind: u8) -> Vec<u8> {
        let mut body = vec![0x0a, name.len() as u8];
        body.extend_from_slice(name.as_bytes());
        if kind != 0 {
            body.extend_from_slice(&[0x40, kind]);
        }
        let mut blob = vec![0x32, body.len() as u8];
        blob.extend_from_slice(&body);
        blob
    }

    #[test]
    fn a_record_without_inputs_is_not_a_contract() {
        // A bare name is not a contract, with or without an audio prefix.
        assert!(parse_contract(&bare_graph("init", 0)).is_empty());
        assert!(parse_contract(&bare_graph("audio64", 0)).is_empty());
        // Neither is a non-audio record that declares an operation: the
        // zero-input relaxation exists for flarepack's audio towers, not for
        // every named field-6 record a byte scan might find.
        assert!(parse_contract(&bare_graph("tower64", 5)).is_empty());
    }

    /// A graph contract with no field-2 bindings is still a contract when it is
    /// an audio tower and declares its operation (field 8). flarepack's audio
    /// graphs are exactly this shape: the recovered `runtime_package.proto` has
    /// no audio `ValueSource`, so an audio tower cannot name an input, but it
    /// still carries its name and `kind`. Rejecting these split P2's 52-record
    /// run and lost the whole envelope header.
    #[test]
    fn an_audio_graph_with_no_inputs_declares_its_operation() {
        let got = parse_contract(&bare_graph("audio64", 5));
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].name, "audio64");
        assert_eq!(got[0].kind, 5);
        assert!(got[0].inputs.is_empty());
    }

    /// The envelope the graph run sits in, read from a slice of the real package:
    /// 35,367 bytes carrying all 69 graph contracts plus the runtime's own
    /// configuration. Every number here was previously guessed - `page_tokens` from
    /// a capture's page counts, the vocabulary by dividing a buffer capacity,
    /// the image layout per template family, the image token id per package.
    #[test]
    fn the_model_contract_declares_what_we_were_guessing() {
        let bytes = include_bytes!("../../../../fixtures/flarepack-qwen35-contract.bin");
        let got = parse_model_contract(bytes).expect("model contract");
        assert_eq!(got.version, 1);
        assert_eq!(got.vocabulary, 248_320);
        assert_eq!(got.graphs.len(), 69, "every graph in the run");

        // The cache geometry: 16 tokens per page, and the buffers that hold the
        // tables. The reference package uses 32, which is why a hardcoded value
        // only ever works for one publisher.
        assert_eq!(got.cache.page_tokens, 16);
        assert_eq!(got.cache.regions, 14);
        assert_eq!(
            got.cache
                .page_tables
                .iter()
                .map(|t| (t.buffer.as_str(), t.page_offset))
                .collect::<Vec<_>>(),
            vec![("page_tables", 0), ("draft_page_tables", 1)],
            "the draft table starts one page into its row, not at zero"
        );

        // The vision frontend: Qwen preparation and layout, three mRoPE axes, and
        // the token id that stands for one merged feature.
        assert_eq!(got.frontend.image_preparation, Some(1), "Qwen");
        assert_eq!(got.frontend.image_layout, Some(1), "Qwen");
        assert_eq!(
            image_layout_name(got.frontend.image_layout.unwrap_or(0)),
            "Qwen"
        );
        assert_eq!(got.frontend.position_dimensions, 3);
        assert_eq!(got.frontend.image_token, Some(248_056));
        assert_eq!(got.frontend.assistant_marker, "<|im_start|>assistant\n");

        // The vision capacities the graphs are sized for: 256- and 1024-patch
        // buckets, four patches per feature, four feature slots.
        assert_eq!(got.vision.patch_capacities, vec![256, 1024]);
        assert_eq!(got.vision.patches_per_feature, 4);
        assert_eq!(got.vision.features_per_request, 1024);
        assert_eq!(got.vision.max_images, 4);
        assert_eq!(got.vision.feature_slots, 4);
    }

    /// P2 (text+vision+audio, 26,390 B, sha256 `b03e19ad…`): five audio graph
    /// records with no field-2 inputs sit between `vision4104` and `init1`.
    /// They are valid `GraphContract`s, and the envelope must still read as
    /// version 1 with the full 52-graph run. Before this test the run split at
    /// `audio64` (byte 7634), `graph_run` kept the 32-record tail, and the
    /// header search fell back to (`version 0`, vocabulary 0).
    #[test]
    fn the_gemma4_audio_envelope_keeps_the_model_contract_readable() {
        let bytes = include_bytes!("../../../../fixtures/flarepack-gemma4-audio-contract.bin");
        let got = parse_model_contract(bytes).expect("model contract");
        assert_eq!(got.version, 1);
        assert_eq!(got.vocabulary, 262_144);
        assert_eq!(
            got.graphs.len(),
            52,
            "every graph in the run, audio included"
        );

        let audio = got
            .graphs
            .iter()
            .filter(|g| g.name.starts_with("audio"))
            .collect::<Vec<_>>();
        assert_eq!(
            audio.iter().map(|g| g.name.as_str()).collect::<Vec<_>>(),
            ["audio64", "audio128", "audio256", "audio512", "audio750"]
        );
        assert!(
            audio.iter().all(|g| g.inputs.is_empty()),
            "flarepack cannot bind an audio ValueSource"
        );
        assert!(
            audio.iter().all(|g| g.kind == 5),
            "the packer's audio slots fall through to Decode"
        );

        // No AudioCapacity was written; audio stays refused by name rather
        // than being silently treated as a declared surface.
        assert_eq!(got.audio, None);

        assert_eq!(got.cache.page_tokens, 16);
        assert_eq!(got.cache.regions, 32);
        assert_eq!(
            got.cache
                .page_tables
                .iter()
                .map(|t| (t.buffer.as_str(), t.page_offset))
                .collect::<Vec<_>>(),
            vec![("page_tables", 0), ("draft_page_tables", 1)]
        );

        assert_eq!(got.vision.patch_capacities, vec![261, 1026, 4104]);
        assert_eq!(got.vision.patches_per_feature, 9);
        assert_eq!(got.vision.features_per_request, 1824);
        assert_eq!(got.vision.max_images, 4);
        assert_eq!(got.vision.feature_slots, 4);

        assert_eq!(got.frontend.image_layout, Some(9));
        assert_eq!(image_layout_name(9), "Gemma4");
        assert_eq!(got.frontend.image_preparation, Some(9));
        assert_eq!(got.frontend.position_dimensions, 3);
        assert_eq!(got.frontend.image_token, Some(258_880));
        assert_eq!(got.frontend.assistant_marker, "<|im_start|>assistant\n");
    }

    /// A damaged settings record is refused rather than decoded as a shorter
    /// stop set or a package with no image profile.
    #[test]
    fn a_malformed_frontend_settings_record_is_refused() {
        // Field 3: a packed varint whose continuation bit runs past the body.
        assert!(FrontendSettings::parse_record(&[0x1a, 0x01, 0x80]).is_err());
        // Field 2: an image wrapper with no recognised oneof profile.
        assert!(FrontendSettings::parse_record(&[0x12, 0x02, 0x62, 0x00]).is_err());
        // Field 1: a truncated tokenizer sub-message.
        assert!(FrontendSettings::parse_record(&[0x0a, 0x02, 0x0a]).is_err());
    }

    /// `FrontendSettings` carries the official encoder selector and tokenizer
    /// spellings (`runtime_package.proto:452-477`). Ember used to drop all of
    /// them and infer the encoder from the model identity.
    #[test]
    fn the_frontend_settings_declare_the_encoder_and_tokenizer() {
        use crate::pb::{put_bytes, put_msg, put_str, put_u64};
        let mut tokenizer = Vec::new();
        put_str(&mut tokenizer, 1, "<｜begin▁of▁sentence｜>");
        put_str(&mut tokenizer, 2, "<｜end▁of▁sentence｜>");
        put_str(&mut tokenizer, 3, "<unk>");
        let mut extra = Vec::new();
        put_str(&mut extra, 1, "<｜System｜>");
        put_str(&mut extra, 1, "<｜Assistant｜>");
        put_msg(&mut tokenizer, 8, &extra);
        let mut settings = Vec::new();
        put_msg(&mut settings, 1, &tokenizer);
        put_bytes(&mut settings, 3, &[0x01, 0x80, 0x0e]);
        put_u64(&mut settings, 4, 0);
        put_u64(&mut settings, 5, 2);
        put_u64(&mut settings, 6, 129_264);
        let got = FrontendSettings::parse_record(&settings).expect("settings");
        assert_eq!(got.prompt_encoder, Some(2));
        assert_eq!(got.template_encoding, Some(0));
        assert_eq!(got.image_placeholder_token, Some(129_264));
        assert_eq!(got.eos_token_ids, vec![1, 1792]);
        assert_eq!(
            got.tokenizer.bos_token.as_deref(),
            Some("<｜begin▁of▁sentence｜>")
        );
        assert_eq!(
            got.tokenizer.eos_token.as_deref(),
            Some("<｜end▁of▁sentence｜>")
        );
        assert_eq!(got.tokenizer.unk_token.as_deref(), Some("<unk>"));
        assert_eq!(
            got.tokenizer.additional_special_tokens,
            ["<｜System｜>", "<｜Assistant｜>"]
        );
    }

    /// `FrontendContract.tools` and `message_end_markers` are the package's
    /// tool grammar and turn terminators (`runtime_package.proto:405-419`).
    /// Ember used to ignore both and infer the tool syntax from an asset.
    #[test]
    fn the_frontend_contract_declares_the_tool_parser_and_turn_end_markers() {
        use crate::pb::{put_msg, put_str, put_u64};
        let mut tools = Vec::new();
        put_u64(&mut tools, 1, 3);
        put_u64(&mut tools, 2, 0);
        put_str(&mut tools, 3, " ");
        let mut frontend = Vec::new();
        put_msg(&mut frontend, 1, &tools);
        put_str(&mut frontend, 7, "<｜Assistant｜>");
        put_str(&mut frontend, 8, "<｜User｜>");
        put_str(&mut frontend, 8, "<｜end▁of▁sentence｜>");
        let got = frontend_of(&frontend).expect("frontend");
        let tools = got.tools.expect("tool parser");
        assert_eq!(tools.kind, 3, "DSML");
        assert_eq!(tools.wrapping_newlines, 0);
        assert_eq!(tools.tag_separator, " ");
        assert_eq!(got.assistant_marker, "<｜Assistant｜>");
        assert_eq!(
            got.message_end_markers,
            ["<｜User｜>", "<｜end▁of▁sentence｜>"]
        );
    }

    /// A slice that is not an envelope parses to nothing rather than to a
    /// half-filled contract: staging decisions are made from these numbers.
    #[test]
    fn a_slice_without_an_envelope_is_not_a_contract() {
        assert!(parse_model_contract(&[0u8; 64]).is_none());
        assert!(parse_model_contract(b"no graphs here").is_none());
    }

    /// The frontend settings, from a slice of the real index: the stop ids the
    /// runtime ends a request on, and the processor's own pixel bounds. The bounds
    /// happen to match what `infer` had hardcoded for the reference package; the
    /// stop ids did not exist anywhere in our staging at all (the admission block
    /// was staged with an empty EOS list).
    #[test]
    fn the_frontend_settings_declare_the_stop_ids_and_the_processor() {
        let bytes = include_bytes!("../../../../fixtures/flarepack-qwen35-index.bin");
        let got = parse_frontend_settings(bytes).expect("frontend settings");
        assert_eq!(got.eos_token_ids, vec![248_044, 248_046]);
        let image = got.image.expect("qwen image profile");
        let qwen = image.qwen.expect("declared Qwen arm");
        assert_eq!(qwen.min_pixels, 65_536);
        assert_eq!(qwen.max_pixels, 16_777_216);
        assert_eq!(qwen.position_side, 48);
        assert_eq!(qwen.image_token_id, 248_056);
        assert_eq!(qwen.video_token_id, 248_057);
        assert_eq!(image.image_token_id, Some(248_056));
    }

    /// The same slice still yields the model contract nested inside it, so the two
    /// parsers agree about the same bytes rather than about two copies.
    #[test]
    fn the_index_slice_carries_the_model_contract_too() {
        let bytes = include_bytes!("../../../../fixtures/flarepack-qwen35-index.bin");
        let model = parse_model_contract(bytes).expect("model contract");
        assert_eq!(model.graphs.len(), 69);
        assert_eq!(model.cache.page_tokens, 16);
    }

    /// `ImageSettings` oneof field 7 is DeepSeek V4.1's resize profile; the
    /// placeholder token is a separate FrontendSettings field. A payload-2
    /// package exposes both through the same record.
    #[test]
    fn the_frontend_settings_carry_the_deepseek_row_major_profile() {
        use crate::pb::{put_msg, put_u64};
        let mut profile = Vec::new();
        put_u64(&mut profile, 1, 295_936);
        put_u64(&mut profile, 2, 1024);
        let mut image = Vec::new();
        put_msg(&mut image, 7, &profile);
        let mut record = Vec::new();
        put_msg(&mut record, 2, &image);
        put_u64(&mut record, 6, 129_264);
        let got = FrontendSettings::parse_record(&record).expect("frontend settings");
        let d = got
            .image
            .expect("image settings")
            .deepseek_row_major
            .expect("arm");
        assert_eq!(
            (d.min_pixels, d.max_tokens, d.max_width_height_ratio),
            (295_936, 1024, None)
        );
        assert_eq!(got.image_placeholder_token, Some(129_264));
        assert!(d.validate().is_ok());

        let mut zero_ratio = Vec::new();
        put_u64(&mut zero_ratio, 1, 295_936);
        put_u64(&mut zero_ratio, 2, 1024);
        put_u64(&mut zero_ratio, 3, 0);
        let mut image = Vec::new();
        put_msg(&mut image, 7, &zero_ratio);
        let got = image_settings_of(&image).expect("image settings");
        assert!(got.deepseek_row_major.expect("arm").validate().is_err());
    }

    /// `ImageTokenLayout.span` is the declared row-major image envelope:
    /// start/end ids, one interior newline id per merged row, and the 1024-token
    /// budget. A package that declares only the feature token cannot place the
    /// image span.
    #[test]
    fn the_frontend_contract_carries_the_deepseek_image_span() {
        use crate::pb::{put_msg, put_u64};
        let mut span = Vec::new();
        put_u64(&mut span, 1, 129_280);
        put_u64(&mut span, 2, 129_283);
        put_u64(&mut span, 3, 1024);
        put_u64(&mut span, 4, 129_282);
        let mut layout = Vec::new();
        put_u64(&mut layout, 1, 129_281);
        put_msg(&mut layout, 2, &span);
        let mut frontend = Vec::new();
        put_u64(&mut frontend, 3, 7);
        put_u64(&mut frontend, 4, 7);
        put_msg(&mut frontend, 10, &layout);
        let mut envelope = Vec::new();
        put_u64(&mut envelope, 1, 3);
        put_u64(&mut envelope, 2, 129_280);
        put_u64(&mut envelope, 3, 129_284);
        put_msg(&mut envelope, 4, &[]);
        put_msg(&mut envelope, 5, &[]);
        envelope.extend(graph("prefill64", &[("token_ids", 7, 4)]));
        put_msg(&mut envelope, 7, &frontend);
        let got = parse_model_contract(&envelope).expect("model contract");
        assert_eq!(got.frontend.image_layout, Some(7));
        assert_eq!(got.frontend.image_preparation, Some(7));
        assert_eq!(got.frontend.image_token, Some(129_281));
        let span = got.frontend.image_span.expect("image span");
        assert_eq!(span.start_token, 129_280);
        assert_eq!(span.end_token, 129_283);
        assert_eq!(span.max_tokens, 1024);
        assert_eq!(span.interior_tokens, [129_282]);
        assert!(span.unscoped_tokens.is_empty());
    }

    /// The same `f2.f9` block, read through the FrontendSettings (`Info.f8`)
    /// path that `contract_stage` uses for the loaded package. The image is
    /// declared as a Gemma 4 profile rather than a Qwen pixel bound.
    #[test]
    fn the_frontend_settings_carry_the_gemma4_image_profile() {
        use crate::pb::{put_msg, put_u64};
        let mut profile = Vec::new();
        put_u64(&mut profile, 1, 16);
        put_u64(&mut profile, 2, 3);
        put_u64(&mut profile, 3, 280);
        put_u64(&mut profile, 4, 258_880);
        put_u64(&mut profile, 5, 255_999);
        put_u64(&mut profile, 6, 258_882);
        let mut image = Vec::new();
        put_msg(&mut image, 9, &profile);
        let got = image_settings_of(&image).expect("gemma4 image settings");
        let g = got.gemma4.expect("gemma4 arm");
        assert_eq!((g.patch, g.pool, g.max_soft_tokens), (16, 3, 280));
        assert_eq!(g.image_token_id, Some(258_880));
        assert_eq!(g.boi_token_id, Some(255_999));
        assert_eq!(g.eoi_token_id, Some(258_882));
        assert!(got.qwen.is_none() && got.patch_merge.is_none() && got.gemma4_v6.is_none());
    }

    /// Build the `ImageSettings` body that carries one field-9 profile.
    #[cfg(test)]
    fn field_nine_profile(
        patch_size: u64,
        min_pixels: u64,
        max_pixels: u64,
        mean: &[f32],
        std: &[f32],
        packed: bool,
        tokens: (&str, &str, &str),
    ) -> Vec<u8> {
        use crate::pb::{put_f32, put_msg, put_packed_f32, put_str, put_u64};
        let mut profile = Vec::new();
        put_u64(&mut profile, 1, patch_size);
        put_u64(&mut profile, 2, min_pixels);
        put_u64(&mut profile, 3, max_pixels);
        if packed {
            put_packed_f32(&mut profile, 4, mean);
            put_packed_f32(&mut profile, 5, std);
        } else {
            for value in mean {
                put_f32(&mut profile, 4, *value);
            }
            for value in std {
                put_f32(&mut profile, 5, *value);
            }
        }
        put_str(&mut profile, 6, tokens.0);
        put_str(&mut profile, 7, tokens.1);
        put_str(&mut profile, 8, tokens.2);
        let mut image = Vec::new();
        put_msg(&mut image, 9, &profile);
        image
    }

    const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
    const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

    /// The reference accepts the CLIP normalisation its own `processor()` test
    /// uses. Both legal repeated-float wire forms must parse to the same arm.
    #[test]
    fn a_clip_patch_merge_profile_is_valid_in_both_float_wire_forms() {
        for packed in [false, true] {
            let image = field_nine_profile(
                14,
                3136,
                451_584,
                &CLIP_MEAN,
                &CLIP_STD,
                packed,
                ("image", "start", "end"),
            );
            let got = image_settings_of(&image).expect("patch-merge arm");
            assert!(got.gemma4_v6.is_none());
            let profile = got.patch_merge.expect("upstream PatchMerge arm");
            assert_eq!(
                (profile.patch_size, profile.min_pixels, profile.max_pixels),
                (14, 3136, 451_584)
            );
            assert!(profile.mean_is_finite && profile.std_is_positive);
            assert!(profile.tokens_are_distinct);
            profile.validate().expect("valid CLIP profile");
            assert_eq!(profile.max_patches(), 2_304);
        }
    }

    /// Everything the pinned `patch_merge.rs` refuses must be refused, including
    /// the packed form that used to look like "no normalisation".
    #[test]
    fn upstream_invalid_patch_merge_profiles_are_refused() {
        let identity_mean = [0.0, 0.0, 0.0];
        let identity_std = [1.0, 1.0, 1.0];
        let cases = [
            field_nine_profile(
                15,
                65_536,
                16_777_216,
                &identity_mean,
                &identity_std,
                false,
                ("a", "b", "c"),
            ),
            field_nine_profile(
                14,
                0,
                16_777_216,
                &identity_mean,
                &identity_std,
                false,
                ("a", "b", "c"),
            ),
            field_nine_profile(
                14,
                65_536,
                1024,
                &identity_mean,
                &identity_std,
                false,
                ("a", "b", "c"),
            ),
            field_nine_profile(
                14,
                65_536,
                16_777_216,
                &[f32::NAN, 0.0, 0.0],
                &identity_std,
                false,
                ("a", "b", "c"),
            ),
            field_nine_profile(
                14,
                65_536,
                16_777_216,
                &identity_mean,
                &[0.0, 0.0, 0.0],
                true,
                ("a", "b", "c"),
            ),
            field_nine_profile(
                14,
                65_536,
                16_777_216,
                &identity_mean,
                &[-1.0, 1.0, 1.0],
                false,
                ("a", "b", "c"),
            ),
            field_nine_profile(
                14,
                65_536,
                16_777_216,
                &[0.0, 0.0],
                &identity_std,
                false,
                ("a", "b", "c"),
            ),
            field_nine_profile(
                14,
                65_536,
                16_777_216,
                &identity_mean,
                &[1.0, 1.0, 1.0, 1.0],
                false,
                ("a", "b", "c"),
            ),
            field_nine_profile(
                14,
                65_536,
                16_777_216,
                &identity_mean,
                &identity_std,
                false,
                ("a", "a", "c"),
            ),
            field_nine_profile(
                14,
                65_536,
                16_777_216,
                &identity_mean,
                &identity_std,
                false,
                ("", "b", "c"),
            ),
        ];
        for image in cases {
            let got = image_settings_of(&image).expect("patch-merge arm parses");
            let profile = got.patch_merge.expect("upstream PatchMerge arm");
            let err = profile.validate().expect_err("profile must fail closed");
            assert!(err.contains("invalid temporal patch-merge"), "{err}");
        }

        // A packed body that is not a whole number of f32s is malformed, not
        // "no mean/std": it must fail closed too.
        use crate::pb::{put_bytes, put_msg, put_str, put_u64};
        let mut profile = Vec::new();
        put_u64(&mut profile, 1, 14);
        put_u64(&mut profile, 2, 65_536);
        put_u64(&mut profile, 3, 16_777_216);
        put_bytes(&mut profile, 4, &[0, 0, 0]);
        for token in [6, 7, 8] {
            put_str(&mut profile, token, "token");
        }
        let mut image = Vec::new();
        put_msg(&mut image, 9, &profile);
        let got = image_settings_of(&image).expect("malformed floats still parse");
        let profile = got.patch_merge.expect("upstream PatchMerge arm");
        assert!(!profile.mean_is_finite);
        assert!(profile.validate().is_err());
    }

    /// The local flarepack v6 Gemma 4 profile reuses field 9 with patch 16 and
    /// field 2 = patch area. It stays a separate arm so the upstream patch-14
    /// contract is not weakened and the P9 package still parses.
    #[test]
    fn the_local_format6_gemma4_profile_is_a_separate_arm() {
        let image = field_nine_profile(
            16,
            256,
            1_050_624,
            &[0.0, 0.0, 0.0],
            &[1.0, 1.0, 1.0],
            true,
            ("<|image|>", "<|image>", "<image|>"),
        );
        let got = image_settings_of(&image).expect("local Gemma 4 arm");
        assert!(got.patch_merge.is_none());
        let profile = got.gemma4_v6.expect("local Gemma 4 arm");
        assert_eq!(profile.patch_size, 16);
        assert_eq!(profile.max_patches, 4_104);
        profile.validate().expect("valid local profile");
    }

    /// An all-zero Qwen arm is declared, not absent. Validation, not a non-zero
    /// field, decides whether the package is refused.
    #[test]
    fn an_all_zero_qwen_arm_remains_declared() {
        use crate::pb::{put_msg, put_u64};
        for body in [vec![], {
            let mut arm = Vec::new();
            put_u64(&mut arm, 1, 0);
            put_u64(&mut arm, 2, 0);
            arm
        }] {
            let mut image = Vec::new();
            put_msg(&mut image, 1, &body);
            let got = image_settings_of(&image).expect("declared Qwen arm");
            let qwen = got.qwen.expect("present arm");
            assert_eq!((qwen.min_pixels, qwen.max_pixels), (0, 0));
            assert!(qwen.validate().is_err(), "zero arm must fail validation");
        }
    }

    /// The patched v6 schema moved the Gemma 4 arm from oneof field 9 to field
    /// 11, because field 9 is `PatchMergeImageSettings`. The reader must follow
    /// the current arm; otherwise a layout-11 package is fed the Qwen processor
    /// and answers from the text alone.
    #[test]
    fn a_v6_gemma4_profile_is_read_from_field_eleven() {
        use crate::pb::{put_msg, put_u64};
        let mut profile = Vec::new();
        put_u64(&mut profile, 1, 16);
        put_u64(&mut profile, 2, 3);
        put_u64(&mut profile, 3, 280);
        put_u64(&mut profile, 4, 258_880);
        put_u64(&mut profile, 5, 255_999);
        put_u64(&mut profile, 6, 258_882);
        let mut image = Vec::new();
        put_msg(&mut image, 11, &profile);
        let got = image_settings_of(&image).expect("v6 gemma4 image settings");
        let g = got.gemma4.expect("gemma4 arm");
        assert_eq!((g.patch, g.pool, g.max_soft_tokens), (16, 3, 280));
        assert_eq!(g.image_token_id, Some(258_880));
        assert_eq!(g.boi_token_id, Some(255_999));
        assert_eq!(g.eoi_token_id, Some(258_882));
        assert_eq!(image_layout_name(11), "Gemma4");
        assert_eq!(image_layout_name(10), "Siglip");
    }

    /// Both Gemma 4 wire arms declare their image token inside the profile;
    /// `FrontendSettings::parse_record` lifts it onto `ImageSettings.image_token_id`
    /// the same way Qwen and SigLIP do, so `frontend_settings_json` and
    /// outer-token consumers do not report null and fall back to 248_056.
    #[test]
    fn gemma4_frontend_settings_lift_the_arm_image_token() {
        use crate::pb::{put_msg, put_u64};
        for arm in [9, 11] {
            let mut profile = Vec::new();
            for (field, value) in [
                (1, 16),
                (2, 3),
                (3, 280),
                (4, 258_880),
                (5, 255_999),
                (6, 258_882),
            ] {
                put_u64(&mut profile, field, value);
            }
            let mut image = Vec::new();
            put_msg(&mut image, arm, &profile);
            let mut record = Vec::new();
            put_msg(&mut record, 2, &image);
            let got = FrontendSettings::parse_record(&record)
                .expect("gemma4 frontend settings")
                .image
                .expect("image settings");
            assert_eq!(
                got.image_token_id,
                Some(258_880),
                "arm {arm} outer image token"
            );
            assert_eq!(
                got.gemma4.and_then(|g| g.image_token_id),
                Some(258_880),
                "arm {arm} inner image token"
            );
        }
    }

    /// The current schema's SigLIP arm is oneof field 10 with four varints:
    /// square side, patch side, image token and text tokens per image. The
    /// name mapping alone did not make `image_geometry` consume it.
    #[test]
    fn a_v6_siglip_profile_is_read_from_field_ten() {
        use crate::pb::{put_msg, put_u64};
        let mut profile = Vec::new();
        put_u64(&mut profile, 1, 448);
        put_u64(&mut profile, 2, 14);
        put_u64(&mut profile, 3, 262_144);
        put_u64(&mut profile, 4, 64);
        let mut image = Vec::new();
        put_msg(&mut image, 10, &profile);
        let got = image_settings_of(&image).expect("v6 siglip image settings");
        let s = got.siglip.expect("siglip arm");
        assert_eq!((s.image_size, s.patch, s.image_seq_length), (448, 14, 64));
        assert_eq!(s.image_token_id, Some(262_144));
        assert_eq!(got.image_token_id, Some(262_144));
        assert!(got.gemma4.is_none() && got.patch_merge.is_none() && got.gemma4_v6.is_none());
        assert!(got.qwen.is_none());
    }

    /// `frontend_of` must follow the same arms as `image_settings_of`: field
    /// 11 carries Gemma 4's patch/pool/budget and delimiters, while field 10
    /// carries SigLIP's image token in its field 3 (not a soft-token budget).
    #[test]
    fn frontend_of_reads_the_v6_profile_arms() {
        use crate::pb::{put_msg, put_u64};
        let mut g4 = Vec::new();
        for (field, value) in [
            (1, 16),
            (2, 3),
            (3, 280),
            (4, 258_880),
            (5, 255_999),
            (6, 258_882),
        ] {
            put_u64(&mut g4, field, value);
        }
        let mut image = Vec::new();
        put_msg(&mut image, 11, &g4);
        let mut body = Vec::new();
        put_msg(&mut body, 2, &image);
        let f = frontend_of(&body).expect("frontend");
        assert_eq!(
            (f.image_patch, f.image_pool, f.image_soft_tokens),
            (Some(16), Some(3), Some(280))
        );
        assert_eq!(f.image_token, Some(258_880));
        assert_eq!((f.boi_token, f.eoi_token), (Some(255_999), Some(258_882)));

        let mut siglip = Vec::new();
        for (field, value) in [(1, 896), (2, 14), (3, 262_144), (4, 256)] {
            put_u64(&mut siglip, field, value);
        }
        let mut image = Vec::new();
        put_msg(&mut image, 10, &siglip);
        let mut body = Vec::new();
        put_msg(&mut body, 2, &image);
        let f = frontend_of(&body).expect("frontend");
        assert_eq!(f.image_token, Some(262_144));
        assert_eq!(f.image_patch, None);
        assert_eq!(f.image_soft_tokens, None);
    }

    /// A malformed or extended declaration is refused, not decoded as an
    /// absent one. The old field-2 classifier returned `None` for any tag
    /// outside 1..5, so an extended `ReasoningParser` looked like an image
    /// wrapper and a wrong decode could equal another wrong decode.
    #[test]
    fn a_malformed_frontend_body_is_refused_rather_than_read_as_absent() {
        use crate::pb::{put_msg, put_u64};
        let mut reasoning = Vec::new();
        put_u64(&mut reasoning, 1, 1);
        put_u64(&mut reasoning, 6, 1);
        let mut body = Vec::new();
        put_msg(&mut body, 2, &reasoning);
        assert!(frontend_of(&body).is_none(), "extended reasoning parser");

        // Both shapes in one field-2 body: the wrapper's message profile and
        // the reasoning marker cannot be the same declaration.
        let mut mixed = reasoning.clone();
        let mut qwen = Vec::new();
        put_u64(&mut qwen, 1, 1);
        put_msg(&mut mixed, 1, &qwen);
        let mut body = Vec::new();
        put_msg(&mut body, 2, &mixed);
        assert!(frontend_of(&body).is_none(), "mixed wrapper and parser");

        // Truncated packed tokens and a malformed prefix boundary.
        assert!(frontend_of(&[0x2a, 0x02, 0x80]).is_none(), "packed tokens");
        assert!(frontend_of(&[0x4a, 0x02, 0x08]).is_none(), "prefix");
    }

    /// The two `FrontendContract` bodies a DeepSeek V4.1 export writes, from
    /// the export recipe at pin `94c45add`
    /// (`ignition/recipes/deepseek41/contract.py:16-26,50`): `VISION_FRONTEND`
    /// for the image package and the text-only `FRONTEND` that
    /// `--language-model-only` selects. Both were serialized from that pin's
    /// helper (`ignition/preparation/contract.py:92-100`).
    ///
    /// The only permitted difference is the vision block (3, 4, 10) and the
    /// text-only input guard (5). Everything the chat path reads — tools (1),
    /// the reasoning parser (2), the assistant marker (7), the turn markers
    /// (8) and the prefix boundary (9) — is byte-identical, or the export gate
    /// is a STOP (ember#603).
    const DSV41_VISION_FRONTEND: &str = concat!(
        "0a0508031a0120",
        "1215080112073c7468696e6b3e1a083c2f7468696e6b3e",
        "18072007",
        "3a113cefbd9c417373697374616e74efbd9c3e",
        "420c3cefbd9c55736572efbd9c3e",
        "421b3cefbd9c656e64e296816f66e2968173656e74656e6365efbd9c3e",
        "4a0a0a0673797374656d2001",
        "52160881f20712100880f2071083f207188008220382f207"
    );
    const DSV41_TEXT_FRONTEND: &str = concat!(
        "0a0508031a0120",
        "1215080112073c7468696e6b3e1a083c2f7468696e6b3e",
        "2a03f0f107",
        "3a113cefbd9c417373697374616e74efbd9c3e",
        "420c3cefbd9c55736572efbd9c3e",
        "421b3cefbd9c656e64e296816f66e2968173656e74656e6365efbd9c3e",
        "4a0a0a0673797374656d2001"
    );

    fn unhex(text: &str) -> Vec<u8> {
        assert!(text.len().is_multiple_of(2), "odd hex length");
        (0..text.len())
            .step_by(2)
            .map(|at| u8::from_str_radix(&text[at..at + 2], 16).expect("hex"))
            .collect()
    }

    /// The manifest comparison the export gate runs, in the reader: the two
    /// DeepSeek V4.1 frontends differ only in the vision fields plus the
    /// text-only input guard. A chat-path field that moves is a STOP.
    #[test]
    fn the_ds41_text_and_vision_frontends_carry_the_same_chat_contract() {
        let vision = frontend_of(&unhex(DSV41_VISION_FRONTEND)).expect("vision frontend");
        let text = frontend_of(&unhex(DSV41_TEXT_FRONTEND)).expect("text frontend");
        // Every field the chat path reads: tools, reasoning, markers,
        // prefix boundary, mRoPE axes.
        let chat = |f: &FrontendContract| {
            (
                f.tools.clone(),
                f.reasoning.clone(),
                f.assistant_marker.clone(),
                f.message_end_markers.clone(),
                f.prefix_boundary.clone(),
                f.position_dimensions,
            )
        };
        assert_eq!(chat(&vision), chat(&text), "a chat field differs");

        // The declarations themselves, so a mis-decode cannot pass by both
        // sides landing on the same wrong value.
        let tools = text.tools.clone().expect("tool parser");
        assert_eq!(
            (
                tools.kind,
                tools.wrapping_newlines,
                tools.tag_separator.as_str()
            ),
            (3, 0, " ")
        );
        let reasoning = text.reasoning.clone().expect("reasoning parser");
        assert_eq!(
            (
                reasoning.kind,
                reasoning.open.as_str(),
                reasoning.close.as_str()
            ),
            (1, "<think>", "</think>")
        );
        assert_eq!(
            text.message_end_markers,
            vec!["<｜User｜>", "<｜end▁of▁sentence｜>"]
        );
        assert_eq!(text.assistant_marker, "<｜Assistant｜>");
        let boundary = text.prefix_boundary.clone().expect("prefix boundary");
        assert_eq!(boundary.roles, vec!["system"]);
        assert_eq!(
            (boundary.minimum_messages, boundary.continue_final_message),
            (1, false)
        );

        // The permitted delta: the vision block is present only in the image
        // package, and the text-only package guards its image placeholder.
        assert_eq!(
            (vision.image_preparation, vision.image_layout),
            (Some(7), Some(7))
        );
        let span = vision.image_span.clone().expect("image span");
        assert_eq!(vision.image_token, Some(129_281));
        assert_eq!(
            (
                span.start_token,
                span.end_token,
                span.max_tokens,
                span.interior_tokens
            ),
            (129_280, 129_283, 1024, vec![129_282])
        );
        assert!(vision.rejected_tokens.is_empty());
        assert_eq!(
            (text.image_preparation, text.image_layout, text.image_token),
            (None, None, None)
        );
        assert!(text.image_span.is_none());
        assert_eq!(text.rejected_tokens, vec![129_264]);

        // The unpacked form of a repeated uint32 is legal protobuf too.
        use crate::pb::put_u64;
        let mut body = Vec::new();
        put_u64(&mut body, 5, 129_264);
        assert_eq!(
            frontend_of(&body).expect("frontend").rejected_tokens,
            vec![129_264]
        );
    }

    /// Gemma 4 declares its image processor in `f2.f9` (patch, pooling,
    /// soft-token budget, image/boi/eoi ids). Reading only the Qwen `f2.f1`
    /// profile left layout 9 with no front end, so the E2B was shown a single
    /// `<|image|>` placeholder instead of a 256-token image span.
    #[test]
    fn the_additive_audio_surface_round_trips_before_the_graph_run() {
        use crate::pb::{put_bytes, put_msg, put_u64, put_varint};
        let mut buckets = Vec::new();
        for cap in [64u64, 128, 256, 512, 750] {
            put_varint(&mut buckets, cap);
        }
        let mut audio = Vec::new();
        for (field, value) in [
            (1, 1),
            (2, 4),
            (3, 750),
            (4, 2_999),
            (5, 128),
            (6, 480_000),
            (7, 16_000),
        ] {
            put_u64(&mut audio, field, value);
        }
        put_bytes(&mut audio, 8, &buckets);
        put_u64(&mut audio, 9, 258_881);
        put_u64(&mut audio, 10, 256_000);
        put_u64(&mut audio, 11, 258_883);
        for audio_before_frontend in [false, true] {
            let mut envelope = Vec::new();
            put_u64(&mut envelope, 1, 1);
            put_u64(&mut envelope, 2, 262_144);
            put_u64(&mut envelope, 3, 262_144);
            put_msg(&mut envelope, 4, &[]);
            put_msg(&mut envelope, 5, &[]);
            if audio_before_frontend {
                put_msg(&mut envelope, 8, &audio);
                put_msg(&mut envelope, 7, &[]);
            } else {
                put_msg(&mut envelope, 7, &[]);
                put_msg(&mut envelope, 8, &audio);
            }
            envelope.extend(graph("audio64", &[("audio_num_tokens", 40, 1)]));
            let got = parse_model_contract(&envelope).expect("model contract");
            assert_eq!(got.version, 1);
            assert_eq!(got.vocabulary, 262_144);
            let audio = got.audio.expect("audio surface");
            assert_eq!(audio.version, 1);
            assert_eq!(audio.feature_slots, 4);
            assert_eq!(audio.soft_tokens_per_request, 750);
            assert_eq!(audio.mel_frames_per_request, 2_999);
            assert_eq!(audio.mel_bins, 128);
            assert_eq!(audio.samples_per_request, 480_000);
            assert_eq!(audio.sample_rate, 16_000);
            assert_eq!(audio.soft_token_buckets, [64, 128, 256, 512, 750]);
            assert_eq!(audio.audio_token, 258_881);
            assert_eq!(audio.boa_token, 256_000);
            assert_eq!(audio.eoa_token, 258_883);
            assert_eq!(got.graphs[0].inputs[0].source_name(), "AudioTensor");
            assert_eq!(kind_name(13), "Audio");
        }
    }

    /// Source 40 has two signed meanings. The declared buffer name decides
    /// which: upstream's packed speculative ceiling row or Ember's audio tensor.
    #[test]
    fn source_40_is_named_by_its_declared_buffer() {
        let input = |name: &str| ContractInput {
            name: name.to_string(),
            source: SPECULATIVE_PREFIX_LIMIT,
            indexing: 2,
            value_offset: 0,
            padding: 0,
            tensor: None,
        };
        let prefix = input(SPECULATIVE_PREFIX_LIMIT_BUFFER);
        assert!(prefix.is_speculative_prefix_limit());
        assert!(!prefix.is_audio_tensor());
        assert_eq!(prefix.source_name(), "SpeculativePrefixLimit");

        let audio = input("audio_num_tokens");
        assert!(!audio.is_speculative_prefix_limit());
        assert!(audio.is_audio_tensor());
        assert_eq!(audio.source_name(), "AudioTensor");
    }

    #[test]
    fn a_siglip_profile_is_not_an_audio_surface() {
        use crate::pb::{put_msg, put_u64};
        let mut profile = Vec::new();
        put_u64(&mut profile, 1, 14);
        put_u64(&mut profile, 2, 2);
        put_u64(&mut profile, 3, 256);
        put_u64(&mut profile, 4, 262_144);
        let mut image = Vec::new();
        put_msg(&mut image, 8, &profile);
        let mut frontend = Vec::new();
        put_msg(&mut frontend, 2, &image);
        let mut envelope = Vec::new();
        put_u64(&mut envelope, 1, 1);
        put_u64(&mut envelope, 2, 262_144);
        put_u64(&mut envelope, 3, 262_144);
        put_msg(&mut envelope, 4, &[]);
        put_msg(&mut envelope, 5, &[]);
        put_msg(&mut envelope, 7, &frontend);
        envelope.extend(graph("decode1", &[("request_pending_token", 22, 1)]));

        let got = parse_model_contract(&envelope).expect("model contract");
        assert!(got.audio.is_none(), "vision profile parsed as audio");
        assert_eq!(got.version, 1);
        assert_eq!(got.vocabulary, 262_144);
    }

    #[test]
    fn an_unknown_audio_capacity_version_is_retained_for_a_named_refusal() {
        use crate::pb::put_u64;
        let mut audio = Vec::new();
        put_u64(&mut audio, 1, 9);
        put_u64(&mut audio, 2, 1);
        put_u64(&mut audio, 3, 750);
        let got = audio_of(&audio).expect("audio capacity");
        assert_eq!(got.version, 9);
        assert_eq!(got.soft_tokens_per_request, 750);
    }

    #[test]
    fn wide_token_ids_in_contract_profiles_are_refused_not_aliased() {
        use crate::pb::{put_bytes, put_msg, put_u64, put_varint};
        let wide = |low: u64| (1u64 << 32) + low;

        let mut g4 = Vec::new();
        for (field, value) in [(1, 16), (2, 3), (3, 280), (5, 255_999), (6, 258_882)] {
            put_u64(&mut g4, field, value);
        }
        put_u64(&mut g4, 4, wide(258_880));
        assert!(gemma4_of(&g4).is_none(), "wide Gemma 4 image token");
        let mut image = Vec::new();
        put_msg(&mut image, 11, &g4);
        assert!(image_settings_of(&image).is_none(), "field-11 Gemma 4 arm");
        let mut image = Vec::new();
        put_msg(&mut image, 9, &g4);
        assert!(image_settings_of(&image).is_none(), "field-9 Gemma 4 arm");

        let mut qwen = Vec::new();
        put_u64(&mut qwen, 1, 65_536);
        put_u64(&mut qwen, 2, 1_000_000);
        put_u64(&mut qwen, 3, 48);
        put_u64(&mut qwen, 4, wide(248_056));
        put_u64(&mut qwen, 5, 248_057);
        let mut image = Vec::new();
        put_msg(&mut image, 1, &qwen);
        assert!(image_settings_of(&image).is_none(), "wide Qwen image token");

        let mut qwen = Vec::new();
        put_u64(&mut qwen, 3, wide(48));
        put_u64(&mut qwen, 4, 248_056);
        put_u64(&mut qwen, 5, 248_057);
        let mut image = Vec::new();
        put_msg(&mut image, 1, &qwen);
        assert!(
            image_settings_of(&image).is_none(),
            "wide Qwen position side"
        );

        let mut siglip = Vec::new();
        put_u64(&mut siglip, 1, 448);
        put_u64(&mut siglip, 2, 14);
        put_u64(&mut siglip, 3, wide(262_144));
        put_u64(&mut siglip, 4, 64);
        let mut image = Vec::new();
        put_msg(&mut image, 10, &siglip);
        assert!(image_settings_of(&image).is_none(), "wide SigLIP token");

        let mut audio = Vec::new();
        put_u64(&mut audio, 1, 9);
        put_u64(&mut audio, 9, wide(128));
        assert!(audio_of(&audio).is_none(), "wide audio token");
        let mut ok_audio = Vec::new();
        put_u64(&mut ok_audio, 9, u64::from(u32::MAX));
        assert_eq!(
            audio_of(&ok_audio).expect("u32::MAX token").audio_token,
            u32::MAX
        );

        let mut frontend = Vec::new();
        put_u64(&mut frontend, 5, wide(129_264));
        assert!(
            frontend_of(&frontend).is_none(),
            "wide unpacked rejected token"
        );
        let mut packed = Vec::new();
        put_varint(&mut packed, wide(129_264));
        let mut frontend = Vec::new();
        put_bytes(&mut frontend, 5, &packed);
        assert!(
            frontend_of(&frontend).is_none(),
            "wide packed rejected token"
        );
    }

    #[test]
    fn gemma4s_layout_nine_profile_is_read_from_its_image_wrapper() {
        use crate::pb::{put_msg, put_u64};
        let mut profile = Vec::new();
        put_u64(&mut profile, 1, 16); // patch_size
        put_u64(&mut profile, 2, 3); // pooling_kernel_size
        put_u64(&mut profile, 3, 280); // max_soft_tokens
        put_u64(&mut profile, 4, 258_880); // <|image|>
        put_u64(&mut profile, 5, 255_999); // <|image>
        put_u64(&mut profile, 6, 258_882); // <image|>
        let mut image = Vec::new();
        put_msg(&mut image, 9, &profile); // oneof profile: gemma4
        let mut frontend = Vec::new();
        put_u64(&mut frontend, 3, 9); // ImagePreparationKind
        put_u64(&mut frontend, 4, 9); // ImageLayoutKind
        put_msg(&mut frontend, 2, &image);

        let got = frontend_of(&frontend).expect("frontend");
        assert_eq!(got.image_layout, Some(9));
        assert_eq!(image_layout_name(9), "Gemma4");
        assert_eq!(got.image_patch, Some(16));
        assert_eq!(got.image_pool, Some(3));
        assert_eq!(got.image_soft_tokens, Some(280));
        assert_eq!(got.image_token, Some(258_880));
        assert_eq!(got.boi_token, Some(255_999));
        assert_eq!(got.eoi_token, Some(258_882));
    }

    // The 30-byte envelope from the F1 ticket, as four byte-exact wire orders.
    // Each piece is written out so the tests can assemble them in any order:
    // version=1, vocabulary=5, one field-6 graph (`g`, input `x` source 1,
    // kind 5 DECODE, 14 bytes), and one field-7 frontend (preparation 1,
    // layout 1, 3 position dimensions, marker "a\n", 12 bytes).
    const ENV_VERSION: &[u8] = &[0x08, 0x01];
    const ENV_VOCABULARY: &[u8] = &[0x10, 0x05];
    const ENV_GRAPH: &[u8] = &[
        0x32, 0x0c, // field 6, a 12-byte GraphContract
        0x0a, 0x01, b'g', // name
        0x12, 0x05, 0x0a, 0x01, b'x', 0x10, 0x01, // input `x` <- Constant(1)
        0x40, 0x05, // DECODE
    ];
    const ENV_FRONTEND: &[u8] = &[
        0x3a, 0x0a, // field 7, a 10-byte FrontendContract
        0x18, 0x01, // image_preparation 1
        0x20, 0x01, // image_layout 1
        0x30, 0x03, // position_dimensions 3
        0x3a, 0x02, b'a', b'\n', // assistant_marker
    ];

    fn envelope(parts: &[&[u8]]) -> Vec<u8> {
        parts.concat()
    }

    fn assert_ticket_envelope(got: &ModelContract) {
        assert_eq!(got.version, 1);
        assert_eq!(got.vocabulary, 5);
        assert_eq!(got.graphs.len(), 1, "one graph");
        assert_eq!(got.graphs[0].name, "g");
        assert_eq!(got.graphs[0].kind, 5, "DECODE");
        assert_eq!(got.graphs[0].inputs.len(), 1);
        assert_eq!(got.graphs[0].inputs[0].name, "x");
        assert_eq!(got.graphs[0].inputs[0].source, 1, "Constant");
        assert_eq!(got.frontend.position_dimensions, 3);
        assert_eq!(got.frontend.assistant_marker, "a\n");
        assert_eq!(got.frontend.image_preparation, Some(1));
        assert_eq!(got.frontend.image_layout, Some(1));
    }

    /// Field order is a wire detail, not semantics. Flarepack happened to write
    /// field 7 before field 6, which hid the old parser's assumption that every
    /// envelope field ends at the graph run's start; the official generated
    /// binding writes 6 then 7, and the old parser then returned a default
    /// frontend from the same 30 bytes.
    #[test]
    fn envelope_semantics_do_not_depend_on_field_order() {
        let orders: [(&str, &[&[u8]]); 4] = [
            (
                "envelope-1-2-6-7.bin",
                &[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, ENV_FRONTEND],
            ),
            (
                "envelope-1-7-2-6.bin",
                &[ENV_VERSION, ENV_FRONTEND, ENV_VOCABULARY, ENV_GRAPH],
            ),
            (
                "envelope-6-2-7-1.bin",
                &[ENV_GRAPH, ENV_VOCABULARY, ENV_FRONTEND, ENV_VERSION],
            ),
            (
                "envelope-7-2-1-6.bin",
                &[ENV_FRONTEND, ENV_VOCABULARY, ENV_VERSION, ENV_GRAPH],
            ),
        ];
        for (name, parts) in orders {
            let bytes = envelope(parts);
            assert_eq!(bytes.len(), 30, "{name}: the ticket's exact envelope");
            let got = parse_model_contract(&bytes)
                .unwrap_or_else(|| panic!("{name} is not a model contract"));
            assert_ticket_envelope(&got);
        }
    }

    /// `unknown-field.bin`: a field 15 after the frontend is not part of the
    /// contract and must not change it.
    #[test]
    fn an_unknown_envelope_field_is_ignored() {
        let bytes = envelope(&[
            ENV_VERSION,
            ENV_GRAPH,
            ENV_VOCABULARY,
            ENV_FRONTEND,
            &[0x7a, 0x07, b'u', b'n', b'k', b'n', b'o', b'w', b'n'],
        ]);
        assert_eq!(bytes.len(), 39);
        assert_ticket_envelope(&parse_model_contract(&bytes).expect("unknown field ignored"));
    }

    /// Duplicate singular *messages* merge in protobuf, they are not replaced
    /// wholesale: a field in the first frontend copy and a different field in
    /// the second are both kept (the subfield each copy carries). Repeated
    /// field 6 is not singular: both graph records must survive.
    #[test]
    fn duplicate_envelope_fields_follow_protobuf_rules() {
        // First copy: assistant_marker "first" only.
        let first = [0x3a, 0x07, 0x3a, 0x05, b'f', b'i', b'r', b's', b't'];
        // Second copy: position_dimensions 7 only.
        let second = [0x3a, 0x02, 0x30, 0x07];
        let bytes = envelope(&[ENV_VERSION, ENV_VOCABULARY, &first, &second, ENV_GRAPH]);
        let got = parse_model_contract(&bytes).expect("contract");
        assert_eq!(
            got.frontend.assistant_marker, "first",
            "a message field only in the first copy survives the merge"
        );
        assert_eq!(
            got.frontend.position_dimensions, 7,
            "a scalar only in the second copy is merged in"
        );
        assert_eq!(got.frontend.image_preparation, None);

        // `duplicate-frontend.bin`: an empty first copy followed by a copy
        // carrying the ticket frontend. Last-wins subfields still hold inside
        // the merged message, so the marker is "last\n".
        let last = [
            0x3a, 0x0d, // field 7, 13 bytes
            0x18, 0x01, 0x20, 0x01, 0x30, 0x03, // preparation, layout, 3 axes
            0x3a, 0x05, b'l', b'a', b's', b't', b'\n', // marker "last\n"
        ];
        let bytes = envelope(&[ENV_VERSION, ENV_VOCABULARY, &[0x3a, 0x00], &last, ENV_GRAPH]);
        assert_eq!(bytes.len(), 35);
        let got = parse_model_contract(&bytes).expect("contract");
        assert_eq!(got.frontend.assistant_marker, "last\n");
        assert_eq!(got.frontend.position_dimensions, 3);

        let bytes = envelope(&[
            ENV_VERSION,
            ENV_VOCABULARY,
            ENV_FRONTEND,
            ENV_GRAPH,
            ENV_GRAPH,
        ]);
        let got = parse_model_contract(&bytes).expect("contract");
        assert_eq!(
            got.graphs
                .iter()
                .map(|g| g.name.as_str())
                .collect::<Vec<_>>(),
            ["g", "g"],
            "repeated graph field 6 appends in wire order"
        );
    }

    /// An absent field 7 is the empty frontend message, the shape payload-2
    /// prepared contracts legitimately use. The F1 bug was that a *present*
    /// frontend in the 6-then-7 order was replaced by that default.
    #[test]
    fn an_absent_frontend_is_the_empty_frontend() {
        // missing-frontend.bin: [1, 2, 6]
        let bytes = envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH]);
        assert_eq!(bytes.len(), 18);
        let got = parse_model_contract(&bytes).expect("an absent frontend is empty");
        assert_eq!(got.frontend, FrontendContract::default());
        assert_eq!(got.version, 1);
        assert_eq!(got.vocabulary, 5);
        assert_eq!(got.graphs.len(), 1);
    }

    /// Fields that are genuinely absent or invalid are a refusal: staging
    /// decisions are made from these numbers.
    #[test]
    fn a_missing_or_invalid_envelope_field_fails_closed() {
        // missing-graph.bin: [1, 2, 7]
        let bytes = envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_FRONTEND]);
        assert_eq!(bytes.len(), 16);
        assert!(parse_model_contract(&bytes).is_none(), "no graph");

        let bytes = envelope(&[ENV_VERSION, ENV_FRONTEND, ENV_GRAPH]);
        assert!(parse_model_contract(&bytes).is_none(), "no vocabulary");

        let bytes = envelope(&[ENV_VOCABULARY, ENV_FRONTEND, ENV_GRAPH]);
        assert!(parse_model_contract(&bytes).is_none(), "no version");

        // invalid-frontend-wire.bin: field 7 written as a varint.
        let bytes = envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, &[0x38, 0x01]]);
        assert_eq!(bytes.len(), 20);
        assert!(
            parse_model_contract(&bytes).is_none(),
            "field 7 with the wrong wire type"
        );
    }

    /// A file tail carries a prefix around the envelope, so the exact parse
    /// fails and the graph run is the anchor. The fields after the run must be
    /// read too: the official 6-then-7 order puts the frontend there, and a
    /// trailing cache must combine with the pre-run version/vocabulary.
    #[test]
    fn the_tail_scan_reads_envelope_fields_after_the_graph_run() {
        let mut bytes = b"\xffprefix".to_vec();
        bytes.extend_from_slice(ENV_VERSION);
        bytes.extend_from_slice(ENV_VOCABULARY);
        bytes.extend_from_slice(ENV_GRAPH);
        bytes.extend_from_slice(ENV_FRONTEND);
        bytes.extend_from_slice(&[0x2a, 0x02, 0x08, 0x10]); // cache.page_tokens 16
        assert!(
            crate::pb::fields(&bytes).is_err(),
            "the prefix makes this a tail, not an exact body"
        );
        let got = parse_model_contract(&bytes).expect("tail contract");
        assert_eq!(got.version, 1);
        assert_eq!(got.vocabulary, 5);
        assert_eq!(got.graphs.len(), 1);
        assert_eq!(got.frontend.position_dimensions, 3);
        assert_eq!(got.frontend.assistant_marker, "a\n");
        assert_eq!(got.cache.page_tokens, 16);
    }

    /// The header can also follow the graph run (official 6,2,7,1 order) in a
    /// tail. Absence of a pre-run header must not refuse the slice before the
    /// forward scan has read it.
    #[test]
    fn the_tail_scan_reads_a_header_after_the_graph_run() {
        let mut bytes = b"\xffprefix".to_vec();
        bytes.extend_from_slice(ENV_GRAPH);
        bytes.extend_from_slice(ENV_VOCABULARY);
        bytes.extend_from_slice(ENV_FRONTEND);
        bytes.extend_from_slice(ENV_VERSION);
        assert!(
            crate::pb::fields(&bytes).is_err(),
            "the prefix makes this a tail, not an exact body"
        );
        let got = parse_model_contract(&bytes).expect("tail contract");
        assert_eq!(got.version, 1);
        assert_eq!(got.vocabulary, 5);
        assert_eq!(got.graphs.len(), 1);
        assert_eq!(got.frontend.assistant_marker, "a\n");
        assert_eq!(got.frontend.position_dimensions, 3);
    }

    /// A field 7 body that is not a protobuf message is not an empty frontend:
    /// accepting it would stage a contract that declared nothing.
    #[test]
    fn a_malformed_frontend_or_graph_body_fails_closed() {
        let bytes = envelope(&[
            ENV_VERSION,
            ENV_VOCABULARY,
            &[0x3a, 0x02, 0x0f, 0x01], // wire type 7 inside the frontend
            ENV_GRAPH,
        ]);
        assert!(parse_model_contract(&bytes).is_none(), "malformed frontend");

        // The official 6-then-7 order puts the same malformed frontend after
        // the graph run, where the tail scan must reject it too rather than
        // falling back to the empty frontend.
        let bytes = envelope(&[
            ENV_VERSION,
            ENV_VOCABULARY,
            ENV_GRAPH,
            &[0x3a, 0x02, 0x0f, 0x01], // wire type 7 inside the frontend
        ]);
        assert!(
            parse_model_contract(&bytes).is_none(),
            "malformed trailing frontend"
        );

        // Malformed vision/cache messages before the run are equally a
        // present-but-invalid field, not a default capacity.
        for field in [0x22, 0x2a] {
            let bytes = envelope(&[
                ENV_VERSION,
                ENV_VOCABULARY,
                &[field, 0x02, 0x0f, 0x01],
                ENV_GRAPH,
            ]);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "malformed capacity field {field:#x}"
            );
        }

        let bytes = envelope(&[
            ENV_VERSION,
            ENV_VOCABULARY,
            ENV_FRONTEND,
            &[0x32, 0x02, 0xff, 0xff], // field 6 body is not a GraphContract
        ]);
        assert!(parse_model_contract(&bytes).is_none(), "malformed graph");
    }

    /// The R2 blocker: the official 30-byte envelope minus its last frontend
    /// byte silently returned `Some(frontend.position_dimensions = 0,
    /// assistant_marker = "")`. A present-but-truncated frontend must be a
    /// refusal, never the empty/default message. The pinned official binding
    /// (`prost` 0.14.4) returns `BufferUnderflow` for the same bytes.
    #[test]
    fn a_truncated_frontend_is_not_the_empty_frontend() {
        let complete = envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, ENV_FRONTEND]);
        assert_eq!(complete.len(), 30);
        for cut in 1..ENV_FRONTEND.len() {
            let bytes = &complete[..complete.len() - cut];
            assert!(
                parse_model_contract(bytes).is_none(),
                "frontend truncated by {cut} byte(s)"
            );
        }
        // The exact 29-byte fixture from the review.
        assert!(
            parse_model_contract(&complete[..29]).is_none(),
            "the 29-byte truncated envelope"
        );
        // The same bytes after an opaque prefix take the tail path.
        let mut tail = b"\xfftruncated".to_vec();
        tail.extend_from_slice(&complete[..29]);
        assert!(
            parse_model_contract(&tail).is_none(),
            "the 29-byte truncated envelope in a tail"
        );

        // A graph truncated by one byte is refused by the same rule, not
        // reinterpreted as a shorter graph record.
        let graph_truncated = envelope(&[
            ENV_VERSION,
            ENV_VOCABULARY,
            ENV_FRONTEND,
            &ENV_GRAPH[..ENV_GRAPH.len() - 1],
        ]);
        assert_eq!(graph_truncated.len(), 29);
        assert!(
            parse_model_contract(&graph_truncated).is_none(),
            "truncated graph"
        );
    }

    /// Every known envelope field, present with a truncated value or a
    /// malformed body, is a refusal. This covers all eight numbers, not just
    /// field 7, and both sides of the graph run.
    #[test]
    fn every_known_envelope_field_fails_closed_when_truncated_or_malformed() {
        const PREFIX: &[u8] = b"\xfftruncated-tail";
        let complete = envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, ENV_FRONTEND]);
        // Varint fields 1..=3 lose their value; length-delimited fields 4..=8
        // declare more body bytes than the slice carries.
        let truncated: [(&str, &[u8]); 8] = [
            ("version", &[0x08, 0x80]),
            ("vocabulary", &[0x10, 0x80]),
            ("input vocabulary", &[0x18, 0x80]),
            ("vision", &[0x22, 0x05, 0x08]),
            ("cache", &[0x2a, 0x05, 0x08]),
            ("graphs", &[0x32, 0x05, 0x0a]),
            ("frontend", &[0x3a, 0x05, 0x08]),
            ("audio", &[0x42, 0x05, 0x08]),
        ];
        for (name, trailer) in truncated {
            let mut bytes = PREFIX.to_vec();
            bytes.extend_from_slice(&complete);
            bytes.extend_from_slice(trailer);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "truncated {name} after the envelope"
            );
        }
        // A complete field of the right wire type whose body is not a message
        // is equally a present-but-malformed field.
        let malformed: [(&str, &[u8]); 5] = [
            ("vision", &[0x22, 0x02, 0x0f, 0x01]),
            ("cache", &[0x2a, 0x02, 0x0f, 0x01]),
            ("graphs", &[0x32, 0x02, 0xff, 0xff]),
            ("frontend", &[0x3a, 0x02, 0x0f, 0x01]),
            ("audio", &[0x42, 0x02, 0x0f, 0x01]),
        ];
        for (name, trailer) in malformed {
            let mut bytes = PREFIX.to_vec();
            bytes.extend_from_slice(&complete);
            bytes.extend_from_slice(trailer);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "malformed {name} after the envelope"
            );
        }
        // The same malformed bodies before the graph run, where the backward
        // walk reaches them only because the wire header precedes them.
        for (name, field) in malformed {
            let mut bytes = PREFIX.to_vec();
            bytes.extend_from_slice(ENV_VERSION);
            bytes.extend_from_slice(ENV_VOCABULARY);
            bytes.extend_from_slice(field);
            bytes.extend_from_slice(ENV_GRAPH);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "malformed {name} before the graph run"
            );
        }
        // Truncated varints before the run lose the header and are refused as
        // a missing version/vocabulary rather than parsed as something else.
        for trailer in [&[0x08u8, 0x80][..], &[0x10, 0x80], &[0x18, 0x80]] {
            let mut bytes = PREFIX.to_vec();
            bytes.extend_from_slice(ENV_VERSION);
            bytes.extend_from_slice(ENV_VOCABULARY);
            bytes.extend_from_slice(trailer);
            bytes.extend_from_slice(ENV_GRAPH);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "truncated header field before the graph run"
            );
        }
    }

    /// The official binding parses the same 30 bytes in every field order. The
    /// tail path must agree: all 24 permutations of `1,2,6,7` after an opaque
    /// prefix return the ticket contract.
    #[test]
    fn the_tail_scan_is_field_order_independent_for_every_permutation() {
        const PREFIX: &[u8] = b"\xffpermutation-tail";
        let fields: [&[u8]; 4] = [ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, ENV_FRONTEND];
        let mut seen = 0;
        for a in 0..4 {
            for b in 0..4 {
                if b == a {
                    continue;
                }
                for c in 0..4 {
                    if c == a || c == b {
                        continue;
                    }
                    for d in 0..4 {
                        if d == a || d == b || d == c {
                            continue;
                        }
                        let order = [a, b, c, d];
                        let mut bytes = PREFIX.to_vec();
                        for index in order {
                            bytes.extend_from_slice(fields[index]);
                        }
                        assert!(
                            crate::pb::fields(&bytes).is_err(),
                            "order {order:?} is a tail, not an exact body"
                        );
                        let got = parse_model_contract(&bytes)
                            .unwrap_or_else(|| panic!("tail order {order:?} refused"));
                        assert_ticket_envelope(&got);
                        seen += 1;
                    }
                }
            }
        }
        assert_eq!(seen, 24, "every 1,2,6,7 permutation");
    }

    /// The enclosing record's declared length is the envelope's end. A field
    /// the enclosing record writes afterwards is not contract data even when
    /// its number and wire type fit: here outer field 1 would otherwise
    /// override `version` with 99.
    #[test]
    fn the_enclosing_record_length_bounds_the_tail_envelope() {
        let contract = envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, ENV_FRONTEND]);
        let mut bytes = vec![0x1a, 0x1e]; // length-delimited record, 30 bytes
        bytes.extend_from_slice(&contract);
        bytes.extend_from_slice(&[0x08, 0x63]); // outer field 1 = 99
        assert!(
            parse_exact_model_contract(&bytes).is_none(),
            "the wrapper makes this a tail"
        );
        let got = parse_model_contract(&bytes).expect("wrapped tail contract");
        assert_eq!(got.version, 1, "the outer field is outside the record");
        assert_ticket_envelope(&got);
    }

    /// Duplicate singular messages merge in a tail exactly as they do in an
    /// exact body. Last-wins would drop the first copy's non-default marker.
    #[test]
    fn duplicate_tail_frontends_merge_instead_of_last_wins() {
        let first = [0x3a, 0x07, 0x3a, 0x05, b'f', b'i', b'r', b's', b't'];
        let second = [0x3a, 0x02, 0x30, 0x07];
        for (label, parts) in [
            (
                "both before the run",
                envelope(&[ENV_VERSION, ENV_VOCABULARY, &first, &second, ENV_GRAPH]),
            ),
            (
                "one on each side",
                envelope(&[ENV_VERSION, ENV_VOCABULARY, &first, ENV_GRAPH, &second]),
            ),
        ] {
            let mut bytes = b"\xffduplicate-tail".to_vec();
            bytes.extend_from_slice(&parts);
            let got = parse_model_contract(&bytes)
                .unwrap_or_else(|| panic!("{label}: duplicate tail refused"));
            assert_eq!(got.frontend.assistant_marker, "first", "{label}");
            assert_eq!(got.frontend.position_dimensions, 7, "{label}");
            assert_eq!(got.frontend.image_preparation, None, "{label}");
        }
    }

    // The R4 review's B1 geometries and B2 tail cases. Encodings follow the
    // official `ModelContract` schema: fields 1..=3 varint, 4..=8
    // length-delimited. A malformed field is one complete field whose value is
    // not a message (`0f` is wire type 7); for fields 1..=3 it is the number
    // written with the wrong wire type, which prost reports as
    // `UnexpectedWireType`. Field 8 has no number in the official proto, so a
    // complete malformed field 8 is skipped there; Ember models it as the
    // audio surface and refuses it rather than defaulting.
    const UNKNOWN_ENVELOPE_FIELD: &[u8] = &[0x7a, 0x02, 0x08, 0x01];
    const TRUNCATED_FIELDS: [&[u8]; 8] = [
        &[0x08, 0x80],
        &[0x10, 0x80],
        &[0x18, 0x80],
        &[0x22, 0x05, 0x08],
        &[0x2a, 0x05, 0x08],
        &[0x32, 0x05, 0x0a],
        &[0x3a, 0x05, 0x08],
        &[0x42, 0x05, 0x08],
    ];
    const MALFORMED_FIELDS: [&[u8]; 8] = [
        &[0x0a, 0x02, 0x0f, 0x01],
        &[0x12, 0x02, 0x0f, 0x01],
        &[0x1a, 0x02, 0x0f, 0x01],
        &[0x22, 0x02, 0x0f, 0x01],
        &[0x2a, 0x02, 0x0f, 0x01],
        &[0x32, 0x02, 0x0f, 0x01],
        &[0x3a, 0x02, 0x0f, 0x01],
        &[0x42, 0x02, 0x0f, 0x01],
    ];

    /// B1 geometry 1: the official binding skips an unknown field and then
    /// fails on the truncated known field behind it. The tail scan must keep
    /// scanning after a complete unknown field instead of ending the envelope
    /// at its key. The review's exact 26 bytes (no prefix) must be refused.
    #[test]
    fn an_unknown_field_does_not_hide_a_truncated_field_after_it() {
        let repro = [
            0x08, 0x01, 0x10, 0x05, 0x32, 0x0c, 0x0a, 0x01, b'g', 0x12, 0x05, 0x0a, 0x01, 0x78,
            0x10, 0x01, 0x40, 0x05, 0x7a, 0x02, 0x08, 0x01, 0x3a, 0x0a, 0x18, 0x01,
        ];
        assert_eq!(repro.len(), 26, "the review's exact repro");
        assert!(
            parse_model_contract(&repro).is_none(),
            "an unknown field must not end the envelope before a truncated frontend"
        );
        for (label, bad) in TRUNCATED_FIELDS
            .iter()
            .chain(MALFORMED_FIELDS.iter())
            .enumerate()
        {
            let bytes = envelope(&[
                ENV_VERSION,
                ENV_VOCABULARY,
                ENV_GRAPH,
                UNKNOWN_ENVELOPE_FIELD,
                bad,
                ENV_FRONTEND,
            ]);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "field case {label} after an unknown field must be refused"
            );
        }
    }

    /// B1 geometry 2: a field cut off before the graph is part of the envelope,
    /// not an opaque prefix. The review's 19 bytes (`3a 32` declares a
    /// 50-byte frontend that runs past the slice) and the invalid-wire and
    /// truncated-length variants are all `BufferUnderflow`/`InvalidWireType`
    /// in prost, so they must be `None` here.
    #[test]
    fn a_truncated_field_before_the_graph_is_not_a_prefix() {
        let repro = [
            0x3a, 0x32, 0x0c, 0x0a, 0x01, b'g', 0x12, 0x05, 0x0a, 0x01, 0x78, 0x10, 0x01, 0x40,
            0x05, 0x08, 0x01, 0x10, 0x05,
        ];
        assert_eq!(repro.len(), 19, "the review's exact repro");
        assert!(
            parse_model_contract(&repro).is_none(),
            "a truncated frontend before the graph must not become a prefix"
        );
        for bad in [&[0x3a, 0x80][..], &[0x7f, 0x00], &[0x00], &[0x0f]] {
            let mut bytes = bad.to_vec();
            bytes.extend_from_slice(ENV_GRAPH);
            bytes.extend_from_slice(ENV_VERSION);
            bytes.extend_from_slice(ENV_VOCABULARY);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "pre-graph bytes {bad:02x?} cannot be an opaque prefix"
            );
        }
        for (label, bad) in TRUNCATED_FIELDS
            .iter()
            .chain(MALFORMED_FIELDS.iter())
            .enumerate()
        {
            // Bare: the bad field is the whole prefix. The header follows the
            // graph, so an acceptor would return a defaulted contract.
            let mut bytes = bad.to_vec();
            bytes.extend_from_slice(ENV_GRAPH);
            bytes.extend_from_slice(ENV_VERSION);
            bytes.extend_from_slice(ENV_VOCABULARY);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "truncated/malformed field case {label} before the graph"
            );
            // The same field behind a complete unknown field and header.
            let bytes = envelope(&[
                ENV_VERSION,
                ENV_VOCABULARY,
                UNKNOWN_ENVELOPE_FIELD,
                bad,
                ENV_GRAPH,
            ]);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "field case {label} before the graph behind an unknown field"
            );
        }
    }

    /// B2: a malformed byte sequence after the envelope is a file-tail suffix,
    /// not contract data. Every `1,2,6,7` order followed by `\xffsuffix` must
    /// still read the full ticket envelope; the R4 head refused all 24 because
    /// the forward scan treated an invalid wire type as a truncated field.
    #[test]
    fn an_opaque_suffix_does_not_end_the_contract() {
        let fields = [ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, ENV_FRONTEND];
        let mut seen = 0;
        for a in 0..4 {
            for b in 0..4 {
                if b == a {
                    continue;
                }
                for c in 0..4 {
                    if c == a || c == b {
                        continue;
                    }
                    for d in 0..4 {
                        if d == a || d == b || d == c {
                            continue;
                        }
                        let mut bytes = Vec::new();
                        for index in [a, b, c, d] {
                            bytes.extend_from_slice(fields[index]);
                        }
                        bytes.extend_from_slice(b"\xffsuffix");
                        let got = parse_model_contract(&bytes)
                            .unwrap_or_else(|| panic!("suffix order {a}{b}{c}{d} refused"));
                        assert_ticket_envelope(&got);
                        seen += 1;
                    }
                }
            }
        }
        assert_eq!(seen, 24, "every 1,2,6,7 order with a malformed suffix");

        let mut bytes = b"\xffpermutation-tail".to_vec();
        bytes.extend_from_slice(ENV_VERSION);
        bytes.extend_from_slice(ENV_VOCABULARY);
        bytes.extend_from_slice(ENV_GRAPH);
        bytes.extend_from_slice(ENV_FRONTEND);
        bytes.extend_from_slice(b"\xffsuffix");
        assert_ticket_envelope(&parse_model_contract(&bytes).expect("both edges opaque"));

        // A one-byte key that `field_at` cannot finish is not an opaque
        // suffix: this is the R2 "invalid wire type 7 after the graph" case
        // (official `InvalidWireType`), with and without a frontend behind it.
        for (label, parts) in [
            (
                "invalid wire type at the end",
                envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, &[0x0f, 0x01]]),
            ),
            (
                "invalid wire type before the frontend",
                envelope(&[
                    ENV_VERSION,
                    ENV_VOCABULARY,
                    ENV_GRAPH,
                    &[0x0f, 0x01],
                    ENV_FRONTEND,
                ]),
            ),
            (
                "field zero after the envelope",
                envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, &[0x00]]),
            ),
        ] {
            assert!(
                parse_model_contract(&parts).is_none(),
                "{label} must be refused, not taken as a suffix"
            );
        }
    }

    /// B2: an unknown field between the graph and the frontend (or between a
    /// pre-graph frontend and the graph) is skipped, in an exact body and in a
    /// prefixed tail. Ending the span at the unknown field defaulted the
    /// frontend; the official binding returns the real one.
    #[test]
    fn an_unknown_field_inside_the_tail_keeps_the_frontend() {
        for (label, parts) in [
            (
                "between graph and frontend",
                envelope(&[
                    ENV_VERSION,
                    ENV_VOCABULARY,
                    ENV_GRAPH,
                    UNKNOWN_ENVELOPE_FIELD,
                    ENV_FRONTEND,
                ]),
            ),
            (
                "between frontend and graph",
                envelope(&[
                    ENV_VERSION,
                    ENV_VOCABULARY,
                    ENV_FRONTEND,
                    UNKNOWN_ENVELOPE_FIELD,
                    ENV_GRAPH,
                ]),
            ),
        ] {
            assert_ticket_envelope(
                &parse_model_contract(&parts).unwrap_or_else(|| panic!("{label}: exact body")),
            );
            let mut bytes = b"\xffunknown-tail".to_vec();
            bytes.extend_from_slice(&parts);
            assert_ticket_envelope(
                &parse_model_contract(&bytes).unwrap_or_else(|| panic!("{label}: prefixed tail")),
            );
        }
    }
