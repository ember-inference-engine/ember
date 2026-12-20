//! The `manifest` tests, moved out of `manifest.rs` unchanged.
    use super::*;
    use crate::pb::{put_bytes, put_msg, put_str, put_u64};

    /// A tensor-parallel package: one directory record per rank, the rank index
    /// inside the payload (absent for rank 0), plus the section-3 shard table a
    /// multi-file container uses. Shape taken from the official
    /// DeepSeek-V4.1-Flash-1017-FLARE gb202 package.
    #[test]
    fn a_grammar_capability_is_decoded_and_validated() {
        fn body(schema: Option<&[u8]>) -> Vec<u8> {
            let mut body = Vec::new();
            put_u64(&mut body, 1, 1);
            put_u64(&mut body, 2, 1);
            put_u64(&mut body, 3, 7_760);
            put_u64(&mut body, 4, 1);
            if let Some(schema) = schema {
                put_bytes(&mut body, 5, schema);
            }
            body
        }
        fn facts(body: &[u8]) -> Vec<u8> {
            let mut facts = Vec::new();
            put_msg(&mut facts, 12, body);
            facts
        }

        // Field 5 absent: the old claim still parses and pins no schema.
        let parsed = Facts::parse(&facts(&body(None))).unwrap().grammar.unwrap();
        assert_eq!(parsed.mask_words, 7_760);
        assert_eq!(parsed.consumer, 1);
        assert_eq!(parsed.schema_sha256, None);

        // Field 5 present: exactly 32 bytes become the pinned digest.
        let digest = [0x5au8; 32];
        let parsed = Facts::parse(&facts(&body(Some(&digest))))
            .unwrap()
            .grammar
            .unwrap();
        assert_eq!(parsed.schema_sha256, Some(digest));
        let json = serde_json::to_value(parsed).unwrap();
        assert_eq!(json["mask_words"], 7_760);
        let pinned = json["schema_sha256"].as_array().unwrap();
        assert_eq!(pinned.len(), 32);
        assert!(pinned.iter().all(|b| b.as_u64() == Some(0x5a)));

        // Any other length, or a non-bytes value, is a manifest error naming
        // the field; the byte length is part of the schema, so 31 and 33 both
        // fail.
        for len in [31usize, 33] {
            let err = Facts::parse(&facts(&body(Some(&vec![0u8; len]))))
                .unwrap_err()
                .to_string();
            assert!(err.contains("schema_sha256"), "{err}");
        }
        let mut non_bytes = body(None);
        put_u64(&mut non_bytes, 5, 32);
        let err = Facts::parse(&facts(&non_bytes)).unwrap_err().to_string();
        assert!(err.contains("schema_sha256"), "{err}");

        for (field, value) in [(1u32, 2u64), (2, 0), (4, 2)] {
            let mut body = Vec::new();
            for (id, v) in [(1u32, 1u64), (2, 1), (3, 7_760), (4, 1)] {
                put_u64(&mut body, id, if id == field { value } else { v });
            }
            let mut buf = Vec::new();
            put_msg(&mut buf, 12, &body);
            let err = Facts::parse(&buf).unwrap_err().to_string();
            assert!(err.contains("grammar capability"), "{err}");
        }
    }

    fn synthetic_tp4() -> Vec<u8> {
        let mut man = Vec::new();
        put_u64(&mut man, 1, 4); // version
        put_bytes(&mut man, 2, &[0x11; 32]); // package id
        put_bytes(&mut man, 3, &[0x22; 32]); // key fingerprint

        // Section 1/2 payloads are irrelevant here; sections must exist.
        for id in [1u64, 2] {
            let mut body = Vec::new();
            put_u64(&mut body, 1, id);
            put_bytes(&mut body, 2, &[0u8; 4]);
            put_msg(&mut man, 4, &body);
        }

        // Section 3 (signed): total, sha256, then one record per shard.
        let mut sec3 = Vec::new();
        put_u64(&mut sec3, 1, 202_758_034_112);
        put_bytes(&mut sec3, 2, &[0x33; 32]);
        for (size, name) in [
            (98_305_579_008u64, "pkg-data-01-of-08.safetensors"),
            (3_072_049_344, "pkg-data-02-of-08.safetensors"),
            (98_308_270_592, "pkg-data-03-of-08.safetensors"),
            (3_072_135_168, "pkg-data-04-of-08.safetensors"),
        ] {
            let mut sh = Vec::new();
            put_u64(&mut sh, 2, size);
            put_str(&mut sh, 3, name);
            put_msg(&mut sec3, 4, &sh);
        }
        let mut rec = Vec::new();
        put_u64(&mut rec, 1, 3);
        put_bytes(&mut rec, 2, &sec3);
        put_bytes(&mut rec, 3, &[0u8; 64]);
        put_msg(&mut man, 4, &rec);

        // One directory record per rank: payload = {rank (omitted for 0), bundle}.
        for rank in 0..4u64 {
            let mut bundle = Vec::new();
            put_bytes(&mut bundle, 1, b"\x0c\x00");
            put_msg(&mut bundle, 8, &[]);
            let mut payload = Vec::new();
            if rank > 0 {
                put_u64(&mut payload, 1, rank);
            }
            put_msg(&mut payload, 2, &bundle);
            let mut rec = Vec::new();
            put_u64(&mut rec, 1, 4);
            put_bytes(&mut rec, 2, &payload);
            put_bytes(&mut rec, 3, &[0u8; 64]);
            put_msg(&mut man, 5, &rec);
        }
        man
    }

    #[test]
    fn tensor_parallel_package_reports_ranks_and_shards() {
        let raw = synthetic_tp4();
        let man = Manifest::parse(&raw).unwrap();
        assert_eq!(man.ranks(), 4);
        let idx: Vec<u64> = man
            .directories()
            .iter()
            .map(|(r, _)| r.unwrap_or(0))
            .collect();
        assert_eq!(idx, vec![0, 1, 2, 3]);

        let ext = man.external().unwrap();
        assert_eq!(ext.size, 202_758_034_112);
        assert_eq!(ext.shards.len(), 4);
        assert_eq!(ext.shards[0].size, 98_305_579_008);
        assert_eq!(ext.shards[0].name, "pkg-data-01-of-08.safetensors");
        assert_eq!(
            ext.shards.iter().map(|s| s.size).sum::<u64>(),
            ext.size,
            "the declared shard sizes account for the whole payload"
        );
    }

    #[test]
    fn single_gpu_package_has_one_directory_and_no_shards() {
        let raw = synthetic_tp4();
        // Rebuild with only rank 0 and no section 3 shard records.
        let mut man = Vec::new();
        put_u64(&mut man, 1, 4);
        put_bytes(&mut man, 2, &[0x11; 32]);
        put_bytes(&mut man, 3, &[0x22; 32]);
        for id in [1u64, 2, 3] {
            let mut body = Vec::new();
            put_u64(&mut body, 1, id);
            // Section 3 is the payload description; an empty message is a valid
            // "one file, no shards" statement.
            put_bytes(&mut body, 2, &[0x08, 0x00]);
            put_msg(&mut man, 4, &body);
        }
        let mut bundle = Vec::new();
        put_bytes(&mut bundle, 1, b"\x0c\x00");
        put_msg(&mut bundle, 8, &[]);
        let mut payload = Vec::new();
        put_msg(&mut payload, 2, &bundle);
        let mut rec = Vec::new();
        put_u64(&mut rec, 1, 4);
        put_bytes(&mut rec, 2, &payload);
        put_bytes(&mut rec, 3, &[0u8; 64]);
        put_msg(&mut man, 5, &rec);

        let m = Manifest::parse(&man).unwrap();
        assert_eq!(m.ranks(), 1);
        assert_eq!(m.directories()[0].0, None);
        assert!(m.external().unwrap().shards.is_empty());
        let _ = raw;
    }

    // ---------------------------------------------------------- assets

    fn digest(bytes: &[u8]) -> [u8; 32] {
        use sha2::Digest;
        sha2::Sha256::digest(bytes).into()
    }

    fn asset_record(name: &str, offset: u64, size: u64, sha: &[u8; 32]) -> Vec<u8> {
        asset_record_sha(name, offset, size, &hex::encode(sha))
    }

    fn span(offset: u64, size: u64) -> Vec<u8> {
        let mut span = Vec::new();
        put_u64(&mut span, 1, offset);
        put_u64(&mut span, 2, size);
        span
    }

    fn asset_record_full(name: &str, span: Option<&[u8]>, sha: Option<&[u8]>) -> Vec<u8> {
        let mut asset = Vec::new();
        put_str(&mut asset, 1, name);
        if let Some(span) = span {
            put_msg(&mut asset, 2, span);
        }
        if let Some(sha) = sha {
            // An absent digest is a missing field; a present one is a string.
            // The schema calls this field `sha256`, not `bytes`, but protobuf
            // wire type 2 is identical. Keep raw bytes so non-UTF-8 is
            // representable.
            put_bytes(&mut asset, 3, sha);
        }
        asset
    }

    fn asset_record_sha(name: &str, offset: u64, size: u64, sha: &str) -> Vec<u8> {
        asset_record_full(name, Some(&span(offset, size)), Some(sha.as_bytes()))
    }

    fn asset_record_with_filename(
        name: &str,
        offset: u64,
        size: u64,
        filename: &str,
        sha: &[u8; 32],
    ) -> Vec<u8> {
        let mut payload = span(offset, size);
        put_str(&mut payload, 3, filename);
        asset_record_full(name, Some(&payload), Some(hex::encode(sha).as_bytes()))
    }

    fn section_payload(id: u64, payload: &[u8]) -> Vec<u8> {
        let mut rec = Vec::new();
        put_u64(&mut rec, 1, id);
        put_bytes(&mut rec, 2, payload);
        rec
    }

    fn manifest(sec1: &[u8], sec2: &[u8]) -> Vec<u8> {
        let mut man = Vec::new();
        put_u64(&mut man, 1, 4);
        put_bytes(&mut man, 2, &[0x11; 32]);
        put_bytes(&mut man, 3, &[0x22; 32]);
        for (id, payload) in [(1u64, sec1), (2, sec2), (3, &[][..]), (4, &[][..])] {
            put_msg(&mut man, 4, &section_payload(id, payload));
        }
        man
    }

    fn section1(assets: &[Vec<u8>]) -> Vec<u8> {
        let mut info = Vec::new();
        put_u64(&mut info, 1, 1);
        for asset in assets {
            put_msg(&mut info, 5, asset);
        }
        let mut sec = Vec::new();
        put_msg(&mut sec, 1, &info);
        sec
    }

    fn digest_row(offset: u64, size: u64, plain: u64, sha: &[u8; 32]) -> Vec<u8> {
        let mut row = Vec::new();
        put_u64(&mut row, 1, offset);
        put_u64(&mut row, 2, size);
        put_u64(&mut row, 3, plain);
        put_bytes(&mut row, 4, sha);
        row
    }

    fn section2(rows: &[Vec<u8>]) -> Vec<u8> {
        let mut sec = Vec::new();
        for row in rows {
            put_msg(&mut sec, 1, row);
        }
        sec
    }

    #[test]
    fn assets_join_info_blobs_and_section_two() {
        let sha = digest(b"asset");
        let raw = manifest(
            &section1(&[asset_record("tokenizer", 2, 5, &sha)]),
            &section2(&[digest_row(2, 5, 5, &sha)]),
        );
        let man = Manifest::parse(&raw).unwrap();
        let rows = man.verify_rows().unwrap();
        assert_eq!(rows.len(), 1, "section 2 is a flat repeated row");
        let assets = man.assets().unwrap();
        assert_eq!(assets.len(), 1);
        assert_eq!(assets[0].name, "tokenizer");
        assert_eq!(assets[0].offset, 2);
        assert_eq!(assets[0].size, 5);
        assert_eq!(assets[0].sha256, hex::encode(sha));
        assert_eq!(assets[0].digest().unwrap(), sha);
        assert_eq!(man.asset("tokenizer").unwrap(), assets[0]);
        assert_eq!(man.facts().unwrap().info.assets().len(), 1);
    }

    #[test]
    fn duplicate_asset_names_are_rejected() {
        let sha = digest(b"x");
        let raw = manifest(
            &section1(&[
                asset_record("tokenizer", 0, 1, &sha),
                asset_record("tokenizer", 1, 1, &sha),
            ]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(
            err.to_string().contains("duplicate asset name tokenizer"),
            "{err}"
        );
    }

    #[test]
    fn conflicting_section_two_digest_is_rejected() {
        let raw = manifest(
            &section1(&[asset_record("tokenizer", 0, 2, &digest(b"ok"))]),
            &section2(&[digest_row(0, 2, 2, &digest(b"no"))]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("digest conflicts"), "{err}");
    }

    #[test]
    fn an_unknown_asset_name_is_rejected_in_the_legacy_carrier_too() {
        let sha = digest(b"x");
        let raw = manifest(
            &section1(&[asset_record("vision", 0, 1, &sha)]),
            &section2(&[digest_row(0, 1, 1, &sha)]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(
            err.to_string()
                .contains("unsupported runtime frontend asset \"vision\""),
            "{err}"
        );
    }

    #[test]
    fn section_two_must_name_every_asset() {
        let raw = manifest(
            &section1(&[asset_record("tokenizer", 0, 2, &digest(b"ok"))]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("has no digest row"), "{err}");
    }

    #[test]
    fn section_two_row_without_an_asset_is_rejected() {
        let raw = manifest(
            &section1(&[]),
            &section2(&[digest_row(7, 3, 3, &digest(b"abc"))]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("names no asset"), "{err}");
    }

    #[test]
    fn section_two_plain_length_must_match_the_asset() {
        let raw = manifest(
            &section1(&[asset_record("tokenizer", 0, 2, &digest(b"ok"))]),
            &section2(&[digest_row(0, 2, 3, &digest(b"ok"))]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("plain length"), "{err}");
    }

    #[test]
    fn asset_with_a_non_empty_filename_is_rejected() {
        let raw = manifest(
            &section1(&[asset_record_with_filename(
                "tokenizer",
                0,
                1,
                "part.safetensors",
                &digest(b"x"),
            )]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("payload file"), "{err}");
    }

    #[test]
    fn asset_without_a_payload_span_is_rejected() {
        let raw = manifest(
            &section1(&[asset_record_full(
                "tokenizer",
                None,
                Some(hex::encode(digest(b"x")).as_bytes()),
            )]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("no payload span"), "{err}");
    }

    #[test]
    fn asset_without_a_digest_is_rejected() {
        let raw = manifest(
            &section1(&[asset_record_full("tokenizer", Some(&span(0, 1)), None)]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("no sha256"), "{err}");
    }

    #[test]
    fn asset_with_a_non_utf8_digest_is_rejected() {
        let raw = manifest(
            &section1(&[asset_record_full(
                "tokenizer",
                Some(&span(0, 1)),
                Some(&[0xff, 0xfe]),
            )]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("not UTF-8"), "{err}");
    }

    #[test]
    fn asset_with_an_empty_name_is_rejected() {
        let raw = manifest(
            &section1(&[asset_record("", 0, 1, &digest(b"x"))]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("empty name"), "{err}");
    }

    #[test]
    fn duplicate_digest_rows_for_one_span_are_rejected() {
        let sha = digest(b"ok");
        let raw = manifest(
            &section1(&[asset_record("tokenizer", 0, 2, &sha)]),
            &section2(&[digest_row(0, 2, 2, &sha), digest_row(0, 2, 2, &sha)]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(
            err.to_string().contains("more than one digest row"),
            "{err}"
        );
    }

    #[test]
    fn malformed_asset_digest_is_rejected() {
        let raw = manifest(
            &section1(&[asset_record_sha("tokenizer", 0, 1, "zz")]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("64 hex characters"), "{err}");
    }

    #[test]
    fn overflowing_asset_span_is_rejected() {
        let raw = manifest(
            &section1(&[asset_record("tokenizer", u64::MAX, 2, &digest(b"x"))]),
            &section2(&[]),
        );
        let err = Manifest::parse(&raw).unwrap().assets().unwrap_err();
        assert!(err.to_string().contains("overflows u64"), "{err}");
    }

    #[test]
    fn package_without_assets_has_an_empty_table() {
        let raw = manifest(&section1(&[]), &section2(&[]));
        let man = Manifest::parse(&raw).unwrap();
        assert!(man.verify_rows().unwrap().is_empty());
        assert!(man.assets().unwrap().is_empty());
        assert!(man.asset("tokenizer").is_err());
    }

    #[test]
    fn bundle_context_is_required() {
        let err = Directory::parse_bundle(Msg::new(&[])).unwrap_err();
        assert!(
            err.to_string().contains("bundle has no CUDA context"),
            "{err}"
        );
    }

    #[test]
    fn bundle_context_decodes_flags_cache_and_limits() {
        let mut context = Vec::new();
        put_u64(&mut context, 1, 24);
        put_u64(&mut context, 2, 2);
        let mut limit = Vec::new();
        put_u64(&mut limit, 2, 1024); // omitted id defaults to stack size (0)
        put_msg(&mut context, 3, &limit);
        let mut limit = Vec::new();
        put_u64(&mut limit, 1, 6);
        put_u64(&mut limit, 2, 25_165_824);
        put_msg(&mut context, 3, &limit);
        let mut bundle = Vec::new();
        put_msg(&mut bundle, 8, &context);

        let dir = Directory::parse_bundle(Msg::new(&bundle)).unwrap();
        assert_eq!(dir.context.flags, 24);
        assert_eq!(dir.context.cache, 2);
        assert_eq!(
            dir.context.limits,
            vec![
                CudaLimit { id: 0, value: 1024 },
                CudaLimit {
                    id: 6,
                    value: 25_165_824
                },
            ]
        );
    }

    #[test]
    fn catalog_attribute_id_wider_than_u32_is_refused() {
        fn bundle(attr_id: u64) -> Vec<u8> {
            let mut attr = Vec::new();
            put_u64(&mut attr, 1, attr_id);
            put_u64(&mut attr, 2, 3);
            let mut catalog = Vec::new();
            put_bytes(&mut catalog, 1, b"module");
            put_bytes(&mut catalog, 2, b"function");
            put_bytes(&mut catalog, 3, &[8, 8]);
            put_msg(&mut catalog, 4, &attr);
            let mut bundle = Vec::new();
            put_msg(&mut bundle, 8, &[]);
            put_msg(&mut bundle, 4, &catalog);
            bundle
        }

        let raw = bundle(7);
        let dir = Directory::parse_bundle(Msg::new(&raw)).unwrap();
        assert_eq!(dir.catalog.len(), 1);
        assert_eq!(dir.catalog[0].attrs.len(), 1);
        assert_eq!(dir.catalog[0].attrs[0].id, 7);
        assert_eq!(dir.catalog[0].attrs[0].value, 3);

        let raw = bundle((1u64 << 32) + 7);
        let err = Directory::parse_bundle(Msg::new(&raw))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("attribute id") && err.contains("wider than u32"),
            "{err}"
        );
    }

    #[test]
    fn bundle_context_summary_names_the_applied_configuration() {
        let context = CudaContext {
            flags: 24,
            cache: 3,
            limits: vec![
                CudaLimit { id: 0, value: 1024 },
                CudaLimit {
                    id: 6,
                    value: 25_165_824,
                },
            ],
        };
        assert_eq!(
            context.summary(),
            "flags 24 cache prefer-equal limits stack-size=1024,persisting-l2-cache-size=25165824"
        );
        assert_eq!(
            CudaContext::default().summary(),
            "flags 0 cache prefer-none limits none"
        );
    }

    #[test]
    fn bundle_context_rejects_unsupported_cuda_enums() {
        let mut context = Vec::new();
        put_u64(&mut context, 2, 4);
        let mut bundle = Vec::new();
        put_msg(&mut bundle, 8, &context);
        assert!(Directory::parse_bundle(Msg::new(&bundle)).is_err());

        let mut context = Vec::new();
        let mut limit = Vec::new();
        put_u64(&mut limit, 1, 7);
        put_u64(&mut limit, 2, 1);
        put_msg(&mut context, 3, &limit);
        let mut bundle = Vec::new();
        put_msg(&mut bundle, 8, &context);
        assert!(Directory::parse_bundle(Msg::new(&bundle)).is_err());
    }

    #[test]
    fn gb202_context_matches_the_pinned_package() {
        let raw = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/gb202-manifest.bin"
        ))
        .unwrap();
        let context = Manifest::parse(&raw).unwrap().directory().unwrap().context;
        assert_eq!(context.flags, 24);
        assert_eq!(context.cache, 0);
        assert_eq!(
            context.limits,
            vec![
                CudaLimit { id: 0, value: 1024 },
                CudaLimit {
                    id: 1,
                    value: 9_240_576
                },
                CudaLimit {
                    id: 2,
                    value: 8_388_608
                },
                CudaLimit { id: 4, value: 2048 },
                CudaLimit { id: 5, value: 64 },
                CudaLimit {
                    id: 6,
                    value: 25_165_824
                },
            ]
        );
    }

    #[test]
    fn gb202_assets_match_the_section_two_digests() {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
        let man = Manifest::parse(&raw).unwrap();
        let rows = man.verify_rows().unwrap();
        assert_eq!(rows.len(), 2, "chat_template and tokenizer");
        let assets = man.assets().unwrap();
        assert_eq!(
            assets.iter().map(|a| a.name.as_str()).collect::<Vec<_>>(),
            vec!["chat_template", "tokenizer"]
        );
        for (asset, row) in assets.iter().zip(&rows) {
            assert_eq!(asset.offset, row.offset);
            assert_eq!(asset.size, row.size);
            assert_eq!(asset.digest().unwrap(), row.sha256);
        }
    }
    /// The official package record is `DefaultSamplingParameters`
    /// (`helios/proto/runtime_package.proto:423-451`, commit `18b16e17`):
    /// eight scalar fields and optional ranges. `top_k` is an `int32`, so the
    /// `-1` keep-all sentinel arrives as a sign-extended varint. DSV41's
    /// declared ranges (`deepseek41/recipe.py:55-56`) must survive the parse.
    #[test]
    fn sampling_decodes_the_signed_top_k_and_declared_ranges() {
        use crate::pb::put_f32;
        let mut sampling = Vec::new();
        put_u64(&mut sampling, 1, 42); // seed
        put_f32(&mut sampling, 2, 1.0); // temperature
        put_u64(&mut sampling, 3, u64::MAX); // int32 top_k = -1
        put_f32(&mut sampling, 4, 1.0); // top_p
        put_f32(&mut sampling, 5, 0.0); // min_p
        put_f32(&mut sampling, 6, 1.0); // repetition_penalty
        put_f32(&mut sampling, 7, 0.0); // presence_penalty
        put_f32(&mut sampling, 8, 0.0); // frequency_penalty
        let mut ranges = Vec::new();
        let mut top_p = Vec::new();
        put_f32(&mut top_p, 1, 0.95);
        put_f32(&mut top_p, 2, 1.0);
        put_msg(&mut ranges, 3, &top_p); // SamplingRanges.top_p
        let mut repetition = Vec::new();
        put_f32(&mut repetition, 1, 1.0);
        put_f32(&mut repetition, 2, 1.1);
        put_msg(&mut ranges, 5, &repetition); // repetition_penalty
        put_msg(&mut sampling, 9, &ranges);
        let parsed = sampling_of(crate::pb::Msg::new(&sampling)).expect("official record parses");
        assert_eq!(parsed.seed, 42);
        assert_eq!(parsed.top_k, -1);
        assert_eq!(parsed.temperature, 1.0);
        assert_eq!(parsed.top_p, 1.0);
        assert_eq!(parsed.repeat_penalty, 1.0);
        assert_eq!(
            parsed.ranges.top_p,
            Some(SamplingRange {
                min: 0.95,
                max: 1.0
            })
        );
        assert_eq!(
            parsed.ranges.repetition_penalty,
            Some(SamplingRange { min: 1.0, max: 1.1 })
        );
        assert!(parsed.ranges.temperature.is_none());
    }

    /// A declared `temperature` range (field 1) survives the package decode and
    /// reaches the resolver's refusal, so the client contract is shown to come
    /// from a package rather than a test-injected record.
    #[test]
    fn a_declared_temperature_range_is_decoded_and_refuses_outside_values() {
        use crate::pb::put_f32;
        let mut sampling = Vec::new();
        put_u64(&mut sampling, 1, 0); // seed
        put_f32(&mut sampling, 2, 1.0); // temperature
        put_u64(&mut sampling, 3, u64::MAX); // top_k -1
        put_f32(&mut sampling, 4, 1.0); // top_p
        put_f32(&mut sampling, 5, 0.0); // min_p
        put_f32(&mut sampling, 6, 1.0); // repetition_penalty
        put_f32(&mut sampling, 7, 0.0); // presence_penalty
        put_f32(&mut sampling, 8, 0.0); // frequency_penalty
        let mut ranges = Vec::new();
        let mut temperature = Vec::new();
        put_f32(&mut temperature, 1, 0.01);
        put_f32(&mut temperature, 2, 2.0);
        put_msg(&mut ranges, 1, &temperature); // SamplingRanges.temperature
        put_msg(&mut sampling, 9, &ranges);
        let parsed = sampling_of(crate::pb::Msg::new(&sampling)).expect("temperature range parses");
        assert_eq!(
            parsed.ranges.temperature,
            Some(SamplingRange {
                min: 0.01,
                max: 2.0
            })
        );
        let policy = crate::sampling::SamplingPolicy::package(parsed);
        let refused = policy
            .resolve(&crate::sampling::SamplingRequest {
                temperature: Some(2.5),
                ..crate::sampling::SamplingRequest::default()
            })
            .expect_err("2.5 is outside the decoded window");
        assert_eq!(
            refused,
            "temperature = 2.5 is outside the supported range 0.01..=2.0 \
             (0 resolves to the window minimum)"
        );
    }

    /// An absent `min`/`max` inside a present range is a malformed package, not
    /// a zero bound (`helios/src/runtime_package/protobuf.rs:83-107`).
    #[test]
    fn a_sampling_range_missing_a_bound_is_refused() {
        use crate::pb::put_f32;
        let mut sampling = Vec::new();
        put_f32(&mut sampling, 2, 1.0);
        put_u64(&mut sampling, 3, 20);
        put_f32(&mut sampling, 4, 0.95);
        put_f32(&mut sampling, 5, 0.0);
        put_f32(&mut sampling, 6, 1.0);
        put_f32(&mut sampling, 7, 0.0);
        put_f32(&mut sampling, 8, 0.0);
        let mut ranges = Vec::new();
        let mut top_p = Vec::new();
        put_f32(&mut top_p, 1, 0.5);
        put_msg(&mut ranges, 3, &top_p);
        put_msg(&mut sampling, 9, &ranges);
        let error = sampling_of(crate::pb::Msg::new(&sampling)).expect_err("range has no max");
        assert!(format!("{error}").contains("sampling float range has no max"));
    }

    #[test]
    fn sampling_controls_accept_only_a_usable_domain() {
        let rejected = |sampling: Sampling| {
            sampling
                .validate()
                .expect_err("the control is outside the sampling domain")
        };
        let cases: [(&str, Sampling); 12] = [
            (
                "temperature 0",
                Sampling {
                    temperature: 0.0,
                    ..Sampling::default()
                },
            ),
            (
                "temperature subnormal",
                Sampling {
                    temperature: f32::MIN_POSITIVE / 2.0,
                    ..Sampling::default()
                },
            ),
            (
                "temperature infinite",
                Sampling {
                    temperature: f32::INFINITY,
                    ..Sampling::default()
                },
            ),
            (
                "top_p 0",
                Sampling {
                    top_p: 0.0,
                    ..Sampling::default()
                },
            ),
            (
                "top_p above 1",
                Sampling {
                    top_p: 1.000_1,
                    ..Sampling::default()
                },
            ),
            (
                "top_p negative",
                Sampling {
                    top_p: -0.5,
                    ..Sampling::default()
                },
            ),
            (
                "min_p below 0",
                Sampling {
                    min_p: -0.1,
                    ..Sampling::default()
                },
            ),
            (
                "min_p above 1",
                Sampling {
                    min_p: 1.1,
                    ..Sampling::default()
                },
            ),
            (
                "repetition subnormal",
                Sampling {
                    repeat_penalty: f32::MIN_POSITIVE / 2.0,
                    ..Sampling::default()
                },
            ),
            (
                "repetition negative",
                Sampling {
                    repeat_penalty: -0.5,
                    ..Sampling::default()
                },
            ),
            (
                "presence infinite",
                Sampling {
                    presence_penalty: f32::INFINITY,
                    ..Sampling::default()
                },
            ),
            (
                "top_k below -1",
                Sampling {
                    top_k: -2,
                    ..Sampling::default()
                },
            ),
        ];
        for (name, sampling) in cases {
            let error = rejected(sampling);
            assert!(
                error.contains("sampling") || error.contains("temperature"),
                "{name}: {error}"
            );
        }
        for sampling in [
            Sampling::default(),
            Sampling {
                top_p: 1.0,
                ..Sampling::default()
            },
            Sampling {
                min_p: 1.0,
                ..Sampling::default()
            },
            Sampling {
                top_k: -1,
                ..Sampling::default()
            },
            Sampling {
                top_p: f32::MIN_POSITIVE,
                ..Sampling::default()
            },
            Sampling {
                repeat_penalty: f32::MIN_POSITIVE,
                ..Sampling::default()
            },
            Sampling {
                min_p: 0.0,
                presence_penalty: -2.0,
                ..Sampling::default()
            },
        ] {
            sampling.validate().expect("the value is inside the domain");
        }
    }

    #[test]
    fn backing_keeps_the_absent_offset_distinct_from_zero() {
        match Backing::from_reference("device-1".into(), Some(0), Vec::new()) {
            Backing::Device { device, offset } => {
                assert_eq!((device.as_str(), offset), ("device-1", 0));
            }
            other => panic!("an explicit zero offset is a device: {other:?}"),
        }
        match Backing::from_reference("kv-48-selector".into(), None, Vec::new()) {
            Backing::Kv { selector } => assert_eq!(selector, "kv-48-selector"),
            other => panic!("a kv- selector without an offset stays a selector: {other:?}"),
        }
        match Backing::from_reference("mystery".into(), None, vec![1, 2]) {
            Backing::Other { name, extra } => {
                assert_eq!(name, "mystery");
                assert_eq!(extra, vec![1, 2]);
            }
            other => panic!("an absent offset on any other name stays unresolved: {other:?}"),
        }
    }
