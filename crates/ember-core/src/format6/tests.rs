//! The format-6 package tests, moved out of `format6.rs` unchanged.
    use super::*;
    use crate::pb::{put_bytes, put_msg, put_str, put_u64};
    use ed25519_dalek::{Signer, SigningKey};
    use sha2::Digest as _;

    /// Everything a minimal but fully valid format-6 package needs, small
    /// enough to build and sign in microseconds: a weights range, two zstd
    /// executables (a graph and a cubin), one plaintext asset, and a bundle
    /// whose file table names exactly those resources.
    #[allow(dead_code)]
    pub(crate) struct Fixture {
        pub payload: Vec<u8>,
        pub envelope: Vec<u8>,
        pub signing: SigningKey,
        pub weights: Vec<u8>,
        pub graph_plain: Vec<u8>,
        pub cubin_plain: Vec<u8>,
        pub asset: Vec<u8>,
        pub exe_offsets: [u64; 2],
        pub asset_offset: u64,
    }

    fn sha256(bytes: &[u8]) -> [u8; 32] {
        sha2::Sha256::digest(bytes).into()
    }

    fn chunk_digests(stored: &[u8]) -> Vec<[u8; 32]> {
        stored.chunks(CHUNK as usize).map(sha256).collect()
    }

    fn zstd_compress(plain: &[u8]) -> Vec<u8> {
        zstd::bulk::compress(plain, 3).expect("test zstd compress")
    }

    fn span(offset: u64, nbytes: u64) -> Vec<u8> {
        let mut s = Vec::new();
        put_u64(&mut s, 1, offset);
        put_u64(&mut s, 2, nbytes);
        s
    }

    fn resource_row(offset: u64, stored: u64, plain: u64, digests: &[[u8; 32]]) -> Vec<u8> {
        let mut row = Vec::new();
        put_u64(&mut row, 1, offset);
        put_u64(&mut row, 2, stored);
        put_u64(&mut row, 3, plain);
        for d in digests {
            put_bytes(&mut row, 4, d);
        }
        row
    }

    fn catalog(rows: &[Vec<u8>]) -> Vec<u8> {
        let mut c = Vec::new();
        for row in rows {
            put_msg(&mut c, 1, row);
        }
        c
    }

    fn stored_data(nbytes: u64, sha: [u8; 32], offset: u64) -> Vec<u8> {
        let mut d = Vec::new();
        put_u64(&mut d, 1, nbytes);
        put_bytes(&mut d, 2, sha.as_ref());
        put_u64(&mut d, 3, offset);
        d
    }

    /// Walk the envelope's top-level fields; returns `(field, start, end)`
    /// spans so a test can remove or patch exactly one entry.
    fn top_level_fields(buf: &[u8]) -> Vec<(u32, usize, usize)> {
        fn varint(b: &[u8], i: &mut usize) -> u64 {
            let mut v = 0u64;
            let mut shift = 0;
            while *i < b.len() {
                let x = b[*i];
                *i += 1;
                v |= ((x & 0x7f) as u64) << shift;
                if x & 0x80 == 0 {
                    break;
                }
                shift += 7;
            }
            v
        }
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < buf.len() {
            let start = i;
            let key = varint(buf, &mut i);
            let (num, wire) = ((key >> 3) as u32, (key & 7) as u32);
            match wire {
                0 => {
                    varint(buf, &mut i);
                }
                1 => i += 8,
                5 => i += 4,
                2 => {
                    let len = varint(buf, &mut i) as usize;
                    i += len;
                }
                _ => break,
            }
            out.push((num, start, i));
        }
        out
    }

    /// Build-time tamper options: each produces a correctly signed envelope
    /// (except `envelope`, which mutates the finished bytes so a signature or
    /// commitment must fail).
    /// A post-signing envelope rewriter (the tamper matrix).
    pub(crate) type EnvelopeMutate<'m> = Option<&'m dyn Fn(&mut Vec<u8>)>;

    #[derive(Default)]
    pub(crate) struct Opts<'m> {
        /// Add a correctly signed file-table row that nothing classifies.
        pub stray_file: bool,
        /// Write a wrong digest into the signed support catalog (the asset's).
        pub wrong_asset_digest: bool,
        /// Replace the asset's name (unknown-kind tests).
        pub asset_name: Option<&'static str>,
        /// Replace the asset's declared span (offset, length).
        pub asset_span: Option<(u64, u64)>,
        /// Add a second asset row with this name and span.
        pub extra_asset: Option<(&'static str, u64, u64)>,
        /// Give the asset's span a companion filename (must be refused).
        pub asset_filename: Option<&'static str>,
        /// Write no ModelIndex asset rows at all.
        pub omit_assets: bool,
        /// Rewrite the finished envelope bytes.
        pub envelope: EnvelopeMutate<'m>,
    }

    /// Build the fixture. `mutate` rewrites the finished envelope (tamper
    /// matrix); see [`Opts`] for the signed variants.
    #[allow(clippy::type_complexity)]
    pub(crate) fn build_variant(mutate: EnvelopeMutate<'_>, stray_file: bool) -> Fixture {
        build(Opts {
            stray_file,
            envelope: mutate,
            ..Opts::default()
        })
    }

    /// A fully valid **two-rank** format-6 package: two signed kind-4 groups,
    /// each with its own bundle, executables catalog, support catalog and
    /// `StoredData` range. The per-rank payload ranges are disjoint and both
    /// inside the primary payload, which is what the consumer-side rank and
    /// shard-span tests need without a 10 GB checkpoint.
    #[allow(dead_code)]
    pub(crate) fn build_two_rank() -> Fixture {
        build_two_rank_impl(0)
    }

    /// A two-rank fixture whose `StoredData` uses the explicit `parts` form
    /// (model-index 5 style) instead of the `{offset, nbytes}` shorthand.
    #[allow(dead_code)]
    pub(crate) fn build_two_rank_parts() -> Fixture {
        build_two_rank_impl(1)
    }

    /// A two-rank fixture whose primary range is split into two parts; the
    /// consumer must refuse the ambiguous span rather than collapse it.
    #[allow(dead_code)]
    pub(crate) fn build_two_rank_multipart() -> Fixture {
        build_two_rank_impl(2)
    }

    fn build_two_rank_impl(stored_form: u8) -> Fixture {
        let signing = SigningKey::from_bytes(&[7u8; 32]);
        let align = |n: u64| n.div_ceil(4096) * 4096;
        let weights = [vec![0x5au8; 4096], vec![0x6bu8; 4096]];
        let graph_plain = [
            b"rank 0 graph record blob, padded".to_vec(),
            b"rank 1 graph record blob, padded".to_vec(),
        ];
        let cubin_plain = [
            b"\x7fELF rank 0 cubin image".to_vec(),
            b"\x7fELF rank 1 cubin image".to_vec(),
        ];
        let asset = b"tokenizer-json-bytes".to_vec();
        let graph_stored = [
            zstd_compress(&graph_plain[0]),
            zstd_compress(&graph_plain[1]),
        ];
        let cubin_stored = [
            zstd_compress(&cubin_plain[0]),
            zstd_compress(&cubin_plain[1]),
        ];

        let weights_end = (weights[0].len() + weights[1].len()) as u64;
        let graph0_off = align(weights_end);
        let cubin0_off = graph0_off + align(graph_stored[0].len() as u64);
        let asset_off = cubin0_off + align(cubin_stored[0].len() as u64);
        let graph1_off = asset_off + align(asset.len() as u64);
        let cubin1_off = graph1_off + align(graph_stored[1].len() as u64);
        let payload_len = cubin1_off + cubin_stored[1].len() as u64;
        let offsets = [(graph0_off, cubin0_off), (graph1_off, cubin1_off)];

        let mut payload = vec![0u8; payload_len as usize];
        payload[..weights[0].len()].copy_from_slice(&weights[0]);
        payload[weights[0].len()..weights[0].len() + weights[1].len()].copy_from_slice(&weights[1]);
        payload[graph0_off as usize..graph0_off as usize + graph_stored[0].len()]
            .copy_from_slice(&graph_stored[0]);
        payload[cubin0_off as usize..cubin0_off as usize + cubin_stored[0].len()]
            .copy_from_slice(&cubin_stored[0]);
        payload[asset_off as usize..asset_off as usize + asset.len()].copy_from_slice(&asset);
        payload[graph1_off as usize..graph1_off as usize + graph_stored[1].len()]
            .copy_from_slice(&graph_stored[1]);
        payload[cubin1_off as usize..cubin1_off as usize + cubin_stored[1].len()]
            .copy_from_slice(&cubin_stored[1]);

        let bundle = |rank: usize| {
            let (graph_off, cubin_off) = offsets[rank];
            let mut bundle = Vec::new();
            put_bytes(&mut bundle, 1, b"\x0c\x00");
            put_msg(&mut bundle, 8, &[]);
            let mut file = Vec::new();
            put_str(&mut file, 1, "graph.bin");
            put_msg(
                &mut file,
                2,
                &span(graph_off, graph_stored[rank].len() as u64),
            );
            put_msg(&mut bundle, 9, &file);
            let mut file = Vec::new();
            put_str(&mut file, 1, "module.cubin");
            put_msg(
                &mut file,
                2,
                &span(cubin_off, cubin_stored[rank].len() as u64),
            );
            put_msg(&mut bundle, 9, &file);
            let mut module = Vec::new();
            put_str(
                &mut module,
                1,
                if rank == 0 { "module-0" } else { "module-1" },
            );
            put_str(&mut module, 2, "module.cubin");
            put_msg(&mut bundle, 3, &module);
            let mut graph = Vec::new();
            put_str(&mut graph, 1, "decode1");
            put_str(&mut graph, 3, "graph.bin");
            put_msg(&mut bundle, 5, &graph);
            let mut execution = Vec::new();
            put_u64(&mut execution, 1, 4);
            put_msg(&mut bundle, 7, &execution);
            bundle
        };

        let executables = |rank: usize| {
            let (graph_off, cubin_off) = offsets[rank];
            catalog(&[
                resource_row(
                    graph_off,
                    graph_stored[rank].len() as u64,
                    graph_plain[rank].len() as u64,
                    &chunk_digests(&graph_stored[rank]),
                ),
                resource_row(
                    cubin_off,
                    cubin_stored[rank].len() as u64,
                    cubin_plain[rank].len() as u64,
                    &chunk_digests(&cubin_stored[rank]),
                ),
            ])
        };

        let support_body = catalog(&[resource_row(
            asset_off,
            asset.len() as u64,
            asset.len() as u64,
            &[sha256(&asset)],
        )]);
        let shared_data = stored_data(0, sha256(&[]), 0);

        let mut metadata = Vec::new();
        let mut index = Vec::new();
        put_u64(&mut index, 1, 4);
        let mut asset_row = Vec::new();
        put_str(&mut asset_row, 1, "tokenizer");
        put_msg(&mut asset_row, 2, &span(asset_off, asset.len() as u64));
        put_str(&mut asset_row, 3, &hex::encode(sha256(&asset)));
        put_msg(&mut index, 5, &asset_row);
        let mut model_contract = Vec::new();
        put_u64(&mut model_contract, 1, 2);
        let mut contract = Vec::new();
        put_str(&mut contract, 1, "test/two-rank-tiny-model");
        put_str(&mut contract, 2, "identity");
        put_msg(&mut contract, 3, &model_contract);
        put_msg(&mut index, 10, &contract);
        put_msg(&mut metadata, 1, &index);
        put_str(&mut metadata, 2, "local-development");
        put_str(&mut metadata, 3, "local-development");
        put_bytes(&mut metadata, 4, sha256(&support_body).as_ref());
        put_bytes(&mut metadata, 4, sha256(&shared_data).as_ref());
        put_u64(&mut metadata, 5, 1);
        put_u64(&mut metadata, 6, 2);

        let package_id = [0x42u8; 32];
        let signer = sha256(&signing.verifying_key().to_bytes());
        let signed = |kind: u32, body: &[u8]| -> Vec<u8> {
            let mut g = Vec::new();
            put_u64(&mut g, 1, kind as u64);
            put_bytes(&mut g, 2, body);
            let message =
                crate::crypto::signature_message_v6(&package_id, &signer, kind as u64, body);
            let signature = signing.sign(&message);
            put_bytes(&mut g, 3, signature.to_bytes().as_ref());
            g
        };
        let mut envelope = Vec::new();
        put_u64(&mut envelope, 1, VERSION);
        put_bytes(&mut envelope, 2, package_id.as_ref());
        put_bytes(&mut envelope, 3, signer.as_ref());
        put_msg(&mut envelope, 4, &signed(1, &metadata));
        put_msg(&mut envelope, 4, &signed(2, &support_body));
        put_msg(&mut envelope, 4, &signed(3, &shared_data));
        for rank in 0..2usize {
            let mut body = Vec::new();
            if rank != 0 {
                put_u64(&mut body, 1, rank as u64);
            }
            put_msg(&mut body, 2, &bundle(rank));
            put_msg(&mut body, 3, &executables(rank));
            put_msg(&mut body, 4, &catalog(&[]));
            let offset = if rank == 0 {
                0
            } else {
                weights[0].len() as u64
            };
            let data = match stored_form {
                0 => stored_data(weights[rank].len() as u64, sha256(&weights[rank]), offset),
                1 => {
                    let mut data = Vec::new();
                    put_u64(&mut data, 1, weights[rank].len() as u64);
                    put_bytes(&mut data, 2, sha256(&weights[rank]).as_ref());
                    put_u64(&mut data, 3, 0);
                    put_msg(&mut data, 4, &span(offset, weights[rank].len() as u64));
                    data
                }
                _ => {
                    let half = weights[rank].len() as u64 / 2;
                    let mut data = Vec::new();
                    put_u64(&mut data, 1, weights[rank].len() as u64);
                    put_bytes(&mut data, 2, sha256(&weights[rank]).as_ref());
                    put_u64(&mut data, 3, 0);
                    put_msg(&mut data, 4, &span(offset, half));
                    put_msg(&mut data, 4, &span(offset + half, half));
                    data
                }
            };
            put_msg(&mut body, 5, &data);
            put_msg(&mut envelope, 5, &signed(4, &body));
        }

        Fixture {
            payload,
            envelope,
            signing,
            weights: weights[0].clone(),
            graph_plain: graph_plain[0].clone(),
            cubin_plain: cubin_plain[0].clone(),
            asset,
            exe_offsets: [graph0_off, cubin0_off],
            asset_offset: asset_off,
        }
    }

    pub(crate) fn build(opts: Opts<'_>) -> Fixture {
        let signing = SigningKey::from_bytes(&[7u8; 32]);
        let weights = vec![0x5au8; 8192];
        let graph_plain = b"a graph record blob, padded".to_vec();
        let cubin_plain = b"\x7fELF cubin image".to_vec();
        let asset = b"tokenizer-json-bytes".to_vec();

        let align = |n: u64| n.div_ceil(4096) * 4096;
        let exe0 = align(weights.len() as u64);
        let graph_stored = zstd_compress(&graph_plain);
        let cubin_stored = zstd_compress(&cubin_plain);
        let exe1 = exe0 + align(graph_stored.len() as u64);
        let asset_offset = exe1 + align(cubin_stored.len() as u64);
        let stray_offset = asset_offset + align(asset.len() as u64);
        let stray = b"unclassified-bytes".to_vec();
        // The payload ends exactly at its last resource: membership rejects a
        // primary payload that outlives its classified resources.
        let payload_len = if opts.stray_file {
            stray_offset + stray.len() as u64
        } else {
            asset_offset + asset.len() as u64
        };

        let mut payload = vec![0u8; payload_len as usize];
        payload[..weights.len()].copy_from_slice(&weights);
        payload[exe0 as usize..exe0 as usize + graph_stored.len()].copy_from_slice(&graph_stored);
        payload[exe1 as usize..exe1 as usize + cubin_stored.len()].copy_from_slice(&cubin_stored);
        payload[asset_offset as usize..asset_offset as usize + asset.len()].copy_from_slice(&asset);
        if opts.stray_file {
            payload[stray_offset as usize..].copy_from_slice(&stray);
        }

        // The bundle: a file table with one graph and one module cubin (plus
        // the stray row when requested), an execution block at ABI 4.
        let mut bundle = Vec::new();
        put_bytes(&mut bundle, 1, b"\x0c\x00"); // architecture
        put_msg(&mut bundle, 8, &[]); // default CUDA context
        let mut file = Vec::new();
        put_str(&mut file, 1, "graph.bin");
        put_msg(&mut file, 2, &span(exe0, graph_stored.len() as u64));
        put_msg(&mut bundle, 9, &file);
        let mut file = Vec::new();
        put_str(&mut file, 1, "module.cubin");
        put_msg(&mut file, 2, &span(exe1, cubin_stored.len() as u64));
        put_msg(&mut bundle, 9, &file);
        if opts.stray_file {
            let mut file = Vec::new();
            put_str(&mut file, 1, "stray.bin");
            put_msg(&mut file, 2, &span(stray_offset, stray.len() as u64));
            put_msg(&mut bundle, 9, &file);
        }
        let mut module = Vec::new();
        put_str(&mut module, 1, "module-0");
        put_str(&mut module, 2, "module.cubin");
        put_msg(&mut bundle, 3, &module);
        let mut graph = Vec::new();
        put_str(&mut graph, 1, "decode1");
        put_str(&mut graph, 3, "graph.bin");
        put_msg(&mut bundle, 5, &graph);
        let mut execution = Vec::new();
        put_u64(&mut execution, 1, 4); // ABI 4
        put_msg(&mut bundle, 7, &execution);

        // ModelIndex: version 4, one asset, a serving contract with a
        // version-2 model contract.
        let mut index = Vec::new();
        put_u64(&mut index, 1, 4);
        let asset_name = opts.asset_name.unwrap_or("tokenizer");
        let (asset_row_offset, asset_row_len) = opts
            .asset_span
            .unwrap_or((asset_offset, asset.len() as u64));
        let mut asset_span = span(asset_row_offset, asset_row_len);
        if let Some(filename) = opts.asset_filename {
            put_str(&mut asset_span, 3, filename);
        }
        if !opts.omit_assets {
            let mut asset_row = Vec::new();
            put_str(&mut asset_row, 1, asset_name);
            put_msg(&mut asset_row, 2, &asset_span);
            put_str(&mut asset_row, 3, &hex::encode(sha256(&asset)));
            put_msg(&mut index, 5, &asset_row);
            if let Some((name, off, len)) = opts.extra_asset {
                let mut extra = Vec::new();
                put_str(&mut extra, 1, name);
                put_msg(&mut extra, 2, &span(off, len));
                put_str(&mut extra, 3, &hex::encode(sha256(&asset)));
                put_msg(&mut index, 5, &extra);
            }
        }
        let mut model_contract = Vec::new();
        put_u64(&mut model_contract, 1, 2);
        let mut contract = Vec::new();
        put_str(&mut contract, 1, "test/tiny-model");
        put_str(&mut contract, 2, "identity");
        put_msg(&mut contract, 3, &model_contract);
        put_msg(&mut index, 10, &contract);

        let mut asset_digest = sha256(&asset);
        if opts.wrong_asset_digest {
            asset_digest[0] ^= 0xff;
        }
        let support_body = catalog(&[resource_row(
            asset_offset,
            asset.len() as u64,
            asset.len() as u64,
            &[asset_digest],
        )]);
        let shared_data = stored_data(0, sha256(&[]), 0);
        let executables_body = catalog(&[
            resource_row(
                exe0,
                graph_stored.len() as u64,
                graph_plain.len() as u64,
                &chunk_digests(&graph_stored),
            ),
            resource_row(
                exe1,
                cubin_stored.len() as u64,
                cubin_plain.len() as u64,
                &chunk_digests(&cubin_stored),
            ),
        ]);

        let mut rank = Vec::new();
        put_msg(&mut rank, 2, &bundle);
        put_msg(&mut rank, 3, &executables_body);
        put_msg(&mut rank, 4, &catalog(&[]));
        put_msg(
            &mut rank,
            5,
            &stored_data(weights.len() as u64, sha256(&weights), 0),
        );

        let mut metadata = Vec::new();
        put_msg(&mut metadata, 1, &index);
        put_str(&mut metadata, 2, "local-development");
        put_str(&mut metadata, 3, "local-development");
        put_bytes(&mut metadata, 4, sha256(&support_body).as_ref());
        put_bytes(&mut metadata, 4, sha256(&shared_data).as_ref());
        put_u64(&mut metadata, 5, 1); // development
        put_u64(&mut metadata, 6, 1); // ranks

        let package_id = [0x42u8; 32];
        let signer = sha256(&signing.verifying_key().to_bytes());
        let signed = |kind: u32, body: &[u8]| -> Vec<u8> {
            let mut g = Vec::new();
            put_u64(&mut g, 1, kind as u64);
            put_bytes(&mut g, 2, body);
            let message =
                crate::crypto::signature_message_v6(&package_id, &signer, kind as u64, body);
            let signature = signing.sign(&message);
            put_bytes(&mut g, 3, signature.to_bytes().as_ref());
            g
        };
        let mut envelope = Vec::new();
        put_u64(&mut envelope, 1, VERSION);
        put_bytes(&mut envelope, 2, package_id.as_ref());
        put_bytes(&mut envelope, 3, signer.as_ref());
        put_msg(&mut envelope, 4, &signed(1, &metadata));
        put_msg(&mut envelope, 4, &signed(2, &support_body));
        put_msg(&mut envelope, 4, &signed(3, &shared_data));
        put_msg(&mut envelope, 5, &signed(4, &rank));
        if let Some(mutate) = opts.envelope {
            mutate(&mut envelope);
        }

        Fixture {
            payload,
            envelope,
            signing,
            weights,
            graph_plain,
            cubin_plain,
            asset,
            exe_offsets: [exe0, exe1],
            asset_offset,
        }
    }

    fn parse_ok(f: &Fixture) -> Format6<'_> {
        Format6::parse(&f.envelope, f.payload.len() as u64).expect("fixture parses")
    }

    /// A deterministic view of everything the envelope reader recovered. Two
    /// readers agree on this value only if they agree on every field, offset,
    /// digest and span; the recorded copy is the pre-rewrite reader's.
    pub(crate) fn recorded_view(env: &Format6<'_>) -> serde_json::Value {
        use serde_json::json;
        let digest = |bytes: &[u8]| hex::encode(crate::crypto::sha256(bytes));
        let row = |r: &ProtectedResource| {
            json!({
                "offset": r.offset,
                "stored_bytes": r.stored_bytes,
                "plain_bytes": r.plain_bytes,
                "sha256": r.sha256.iter().map(hex::encode).collect::<Vec<_>>(),
            })
        };
        let data = |d: &StoredData| {
            json!({
                "nbytes": d.nbytes,
                "sha256": hex::encode(d.sha256),
                "offset": d.offset,
                "parts": d.parts.iter().map(|p| json!({
                    "offset": p.offset, "nbytes": p.nbytes, "filename": p.filename,
                })).collect::<Vec<_>>(),
            })
        };
        json!({
            "package_id": hex::encode(env.package_id),
            "signer": hex::encode(env.signer),
            "namespace": env.namespace,
            "source": env.official_source,
            "development": env.development,
            "declared_ranks": env.declared_ranks,
            "index_version": env.index_version,
            "index_sha256": digest(env.index),
            "groups": env.groups.iter().map(|g| json!({
                "kind": g.kind, "body_sha256": digest(g.body),
                "signature": hex::encode(g.signature),
            })).collect::<Vec<_>>(),
            "rank_groups": env.rank_groups.len(),
            "ranks": env.ranks.iter().map(|r| json!({
                "rank": r.rank,
                "bundle_sha256": digest(r.bundle),
                "executables": r.executables.iter().map(row).collect::<Vec<_>>(),
                "support": r.support.iter().map(row).collect::<Vec<_>>(),
                "data": data(&r.data),
            })).collect::<Vec<_>>(),
            "data": env.data.iter().map(data).collect::<Vec<_>>(),
            "resources": env.resources.iter().map(|(offset, (compressed, r))| json!({
                "offset": offset, "compressed": compressed,
                "stored_bytes": r.stored_bytes, "plain_bytes": r.plain_bytes,
                "sha256": r.sha256.iter().map(hex::encode).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
        })
    }

    /// The golden was recorded from the hand-probed reader before the schema
    /// rewrite. It covers every field the envelope reader recovers, on a
    /// one-rank package, a two-rank package and the model-index-5 `parts`
    /// spelling; a wrong offset, digest, span, group kind or signature fails.
    /// Regenerate only for a deliberate format change.
    #[test]
    fn an_envelope_view_matches_the_recorded_reader() {
        let recorded: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/format6_wire_golden.json"))
                .expect("recorded golden is JSON");
        let one = build(Opts::default());
        let two = build_two_rank();
        let parts = build_two_rank_parts();
        for (name, fixture) in [
            ("one_rank", &one),
            ("two_rank", &two),
            ("two_rank_parts", &parts),
        ] {
            assert_eq!(
                recorded_view(&parse_ok(fixture)),
                recorded[name],
                "{name} view differs from the recorded reader"
            );
        }
    }

    fn memory_reader(payload: &[u8]) -> impl FnMut(u64, u64) -> Result<Vec<u8>> + '_ {
        move |off, len| Ok(payload[off as usize..(off + len) as usize].to_vec())
    }

    fn flip(buf: &mut [u8], at: usize) {
        buf[at] ^= 0xff;
    }

    #[test]
    fn stored_data_parts_sum_is_checked_before_formatting() {
        // Two individually valid parts whose total overflows u64. The error is
        // a refusal; computing the sum for the message must not panic.
        let mut body = stored_data(0, [0u8; 32], 0);
        put_msg(&mut body, 4, &span(0, u64::MAX));
        put_msg(&mut body, 4, &span(1, 1));
        let error = parse_stored_data(&body, u64::MAX, 4).unwrap_err();
        assert!(error.to_string().contains("overflowing total"), "{error}");
    }

    #[test]
    fn a_compressed_row_needs_one_digest_per_stored_chunk() {
        for (stored, chunks) in [
            (1u64, 1usize),
            (CHUNK, 1),
            (CHUNK + 1, 2),
            (2 * CHUNK, 2),
            (2 * CHUNK + 1, 3),
        ] {
            let target = 1u64 << 40;
            let body = catalog(&[resource_row(0, stored, 1, &vec![[0u8; 32]; chunks])]);
            let rows = parse_catalog(&body, "test").expect("row parses");
            add_catalog(&mut BTreeMap::new(), rows, true, target, "test")
                .unwrap_or_else(|e| panic!("{stored} B with {chunks} digest(s): {e}"));

            for wrong in [chunks - 1, chunks + 1] {
                let body = catalog(&[resource_row(0, stored, 1, &vec![[0u8; 32]; wrong])]);
                let rows = parse_catalog(&body, "test").expect("row parses");
                let error = add_catalog(&mut BTreeMap::new(), rows, true, target, "test")
                    .expect_err("a digest count that is not the chunk count must be refused");
                assert!(
                    error.to_string().contains("digest(s)"),
                    "stored {stored} B, {wrong} digest(s): {error}"
                );
            }
        }
    }

    #[test]
    fn a_plaintext_row_is_one_digest_over_one_extent() {
        let digest = [[1u8; 32]];
        let ok = catalog(&[resource_row(0, 8, 8, &digest)]);
        add_catalog(
            &mut BTreeMap::new(),
            parse_catalog(&ok, "test").unwrap(),
            false,
            64,
            "test",
        )
        .expect("a plaintext row with one digest");

        for (stored, plain, digests) in [(8u64, 7u64, 1usize), (8, 8, 0), (8, 8, 2)] {
            let body = catalog(&[resource_row(0, stored, plain, &vec![[1u8; 32]; digests])]);
            let error = add_catalog(
                &mut BTreeMap::new(),
                parse_catalog(&body, "test").unwrap(),
                false,
                64,
                "test",
            )
            .expect_err("a plaintext row must store exactly its plaintext, once");
            let text = error.to_string();
            assert!(
                text.contains("plaintext resource") || text.contains("digest(s)"),
                "{text}"
            );
        }
    }

    #[test]
    fn catalog_rows_are_bounded_nonempty_disjoint_and_inside_the_payload() {
        let digest = [[1u8; 32]];
        for (stored, payload_len, needle) in [
            (0u64, 64u64, "empty resource"),
            (65, 64, "exceeds the 64 B payload"),
            (MAX_CHUNKS * CHUNK + 1, u64::MAX, "GiB bound"),
        ] {
            let body = catalog(&[resource_row(0, stored, stored.max(1), &digest)]);
            let error = add_catalog(
                &mut BTreeMap::new(),
                parse_catalog(&body, "test").unwrap(),
                false,
                payload_len,
                "test",
            )
            .expect_err("the row must be refused");
            assert!(error.to_string().contains(needle), "{error}");
        }

        // Two rows at one offset are one resource with two claims on it.
        let body = catalog(&[
            resource_row(0, 8, 8, &digest),
            resource_row(0, 8, 8, &digest),
        ]);
        let error = add_catalog(
            &mut BTreeMap::new(),
            parse_catalog(&body, "test").unwrap(),
            false,
            64,
            "test",
        )
        .expect_err("duplicate offsets must be refused");
        assert!(error.to_string().contains("already catalogued"), "{error}");
    }

    #[test]
    fn stored_data_ranges_fit_the_payload_and_their_parts() {
        let digest = [3u8; 32];
        let ok = stored_data(16, digest, 8);
        parse_stored_data(&ok, 24, 4).expect("range fits");
        let error = parse_stored_data(&ok, 23, 4).expect_err("range exceeds the payload");
        assert!(
            error.to_string().contains("exceeds the 23 B payload"),
            "{error}"
        );

        // The explicit parts form must start at 0 and sum to the declared
        // range. Even a part that fits the primary payload cannot select
        // a companion: the verifier has no way to read that file.
        let with_parts = |nbytes: u64, offset: u64, parts: &[Vec<u8>]| {
            let mut body = Vec::new();
            put_u64(&mut body, 1, nbytes);
            put_bytes(&mut body, 2, digest.as_ref());
            put_u64(&mut body, 3, offset);
            for part in parts {
                put_msg(&mut body, 4, part);
            }
            body
        };
        let one = vec![span(8, 16)];
        let mut named = span(8, 16);
        put_str(&mut named, 3, "weights.bin");
        parse_stored_data(&with_parts(16, 0, &one), 24, 5).expect("parts form");
        for (body, index_version, needle) in [
            (with_parts(17, 0, &one), 5, "parts total 16 B"),
            (with_parts(16, 1, &one), 5, "parts total 16 B"),
            (with_parts(16, 0, &[span(0, 0)]), 5, "parts total 0 B"),
            (with_parts(16, 0, &[span(9, 16)]), 3, "out of range"),
            (
                with_parts(16, 0, std::slice::from_ref(&named)),
                4,
                "companion payload files",
            ),
            (
                with_parts(16, 0, &[named]),
                5,
                "companion payload files are not supported",
            ),
        ] {
            let error = parse_stored_data(&body, 24, index_version)
                .expect_err("the stored-data range must be refused");
            assert!(error.to_string().contains(needle), "{error}");
        }
    }

    #[test]
    fn an_envelope_field_with_a_contradicting_wire_shape_is_named() {
        let f = build(Opts::default());
        let mut envelope = f.envelope.clone();
        let (_, start, _) = top_level_fields(&envelope)
            .into_iter()
            .find(|(num, _, _)| *num == 4)
            .expect("a shared group");
        envelope[start] = 0x20; // field 4, varint (the table declares a message)
        let error = Format6::parse(&envelope, f.payload.len() as u64)
            .expect_err("a group carried as a varint must be refused");
        let text = error.to_string();
        assert!(text.contains("ProtectedIndex"), "{text}");
        assert!(text.contains("groups"), "{text}");
        assert!(text.contains("wire type 0"), "{text}");
    }

    #[test]
    fn an_unknown_envelope_field_is_tolerated() {
        let f = build(Opts::default());
        let mut envelope = f.envelope.clone();
        put_u64(&mut envelope, 31, 7);
        let view = recorded_view(&Format6::parse(&envelope, f.payload.len() as u64).unwrap());
        assert_eq!(view, recorded_view(&parse_ok(&f)));
    }

    #[test]
    fn an_oversized_decoded_frame_is_refused_before_allocating() {
        let error = decompress_single_frame(b"not a frame", (1u64 << 30) + 1).unwrap_err();
        assert!(error.to_string().contains("in-memory resources"), "{error}");
    }

    #[test]
    fn fixture_parses_and_verifies() {
        let f = build(Opts::default());
        let env = parse_ok(&f);
        assert_eq!(env.package_id, [0x42u8; 32]);
        assert_eq!(env.signer, sha256(&f.signing.verifying_key().to_bytes()));
        assert!(env.development);
        assert_eq!(env.ranks.len(), 1);
        let verified = env.verify(&f.signing.verifying_key().to_bytes()).unwrap();
        assert_eq!(verified, vec![1, 2, 3, 4]);
    }

    #[test]
    fn native_views_match_the_fixture() {
        let f = build(Opts::default());
        let env = parse_ok(&f);
        let facts = env.facts().unwrap();
        assert_eq!(facts.namespace, "local-development");
        assert_eq!(facts.info.base.as_ref().unwrap().id, "test/tiny-model");
        let assets = env.assets().unwrap();
        assert_eq!(assets.len(), 1);
        assert_eq!(assets[0].name, "tokenizer");
        let dir = env.directory().unwrap();
        assert_eq!(dir.graphs.len(), 1);
        assert_eq!(dir.graphs[0].name, "decode1");
        assert_eq!(dir.files.len(), 2);
        assert_eq!(dir.modules.len(), 1);
        assert_eq!(facts.info.blobs.len(), 1);
    }

    #[test]
    fn executables_round_trip_through_chunk_digests_and_zstd() {
        let f = build(Opts::default());
        let env = parse_ok(&f);
        for (offset, plain) in [
            (f.exe_offsets[0], &f.graph_plain),
            (f.exe_offsets[1], &f.cubin_plain),
        ] {
            let bytes = env
                .read_resource(offset, &mut memory_reader(&f.payload))
                .unwrap();
            assert_eq!(&bytes, plain);
        }
        env.verify_stored_data(&mut memory_reader(&f.payload))
            .unwrap();
        env.verify_resources(&mut memory_reader(&f.payload))
            .unwrap();
    }

    // ------------------------------------------------- the tamper matrix

    #[test]
    fn a_flipped_zstd_frame_byte_fails_the_chunk_digest_by_name() {
        let f = build(Opts::default());
        let env = parse_ok(&f);
        let mut payload = f.payload.clone();
        flip(&mut payload, f.exe_offsets[0] as usize + 3);
        let err = env
            .read_resource(f.exe_offsets[0], &mut memory_reader(&payload))
            .unwrap_err()
            .to_string();
        assert!(err.contains("stored chunk 0 digest mismatch"), "{err}");
        assert!(err.contains(&format!("+{:#x}", f.exe_offsets[0])), "{err}");
    }

    #[test]
    fn a_flipped_weights_byte_fails_the_stored_data_digest() {
        let f = build(Opts::default());
        let env = parse_ok(&f);
        let mut payload = f.payload.clone();
        flip(&mut payload, 100);
        let err = env
            .verify_stored_data(&mut memory_reader(&payload))
            .unwrap_err()
            .to_string();
        assert!(err.contains("rank stored-data digest mismatch"), "{err}");
    }

    #[test]
    fn a_flipped_asset_byte_fails_the_plaintext_digest() {
        let f = build(Opts::default());
        let env = parse_ok(&f);
        let mut payload = f.payload.clone();
        flip(&mut payload, f.asset_offset as usize + 2);
        let err = env
            .read_resource(f.asset_offset, &mut memory_reader(&payload))
            .unwrap_err()
            .to_string();
        assert!(err.contains("plaintext digest mismatch"), "{err}");
    }

    #[test]
    fn a_tampered_catalog_digest_is_rejected_against_a_correct_payload() {
        // The mirror of the flipped-payload test: the payload is intact and
        // the *signed* digest is wrong (the envelope is rebuilt and re-signed
        // around the wrong digest, so the group hashes and signatures all
        // pass). The asset's own record still carries the true digest, so the
        // signed-catalog join catches the disagreement first, and the
        // byte-level comparison is covered from the other side by
        // `a_flipped_asset_byte_...`.
        let f = build(Opts {
            wrong_asset_digest: true,
            ..Opts::default()
        });
        let env = parse_ok(&f);
        let err = env
            .verify(&f.signing.verifying_key().to_bytes())
            .expect_err("a catalog digest that disagrees with the asset record must fail")
            .to_string();
        assert!(
            err.contains("asset tokenizer digest differs from the publisher catalog"),
            "{err}"
        );
    }

    #[test]
    fn a_tampered_signature_fails_as_a_format6_signature_error() {
        let f = build(Opts::default());
        let mut env_bytes = f.envelope.clone();
        // Flip one byte inside the final 64-byte signature (the rank group's).
        let at = env_bytes.len() - 5;
        flip(&mut env_bytes, at);
        let env = Format6::parse(&env_bytes, f.payload.len() as u64).unwrap();
        let err = env
            .verify(&f.signing.verifying_key().to_bytes())
            .unwrap_err()
            .to_string();
        assert!(err.contains("format-6 signature invalid"), "{err}");
        assert!(
            !err.contains("InvalidTag"),
            "a v6 failure must not surface as the v4 AES error: {err}"
        );
    }

    #[test]
    fn a_tampered_metadata_body_fails_its_signature() {
        let f = build(Opts::default());
        let mut env_bytes = f.envelope.clone();
        // Corrupt one byte of the signed metadata body (the model id string)
        // without changing any length: the signature must fail.
        let pos = env_bytes
            .windows(15)
            .position(|w| w == b"test/tiny-model")
            .expect("model id in envelope");
        flip(&mut env_bytes, pos + 14);
        let env = Format6::parse(&env_bytes, f.payload.len() as u64).unwrap();
        let err = env
            .verify(&f.signing.verifying_key().to_bytes())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("group 1 (publisher metadata)") && err.contains("signature invalid"),
            "{err}"
        );
    }

    #[test]
    fn a_tampered_group_hash_is_rejected_at_parse() {
        let f = build(Opts::default());
        let mut env_bytes = f.envelope.clone();
        // The two group hashes are the first two 32-byte fields (key 0x22 0x20)
        // of the envelope: both live in PublisherMetadata before any catalog
        // digest appears.
        let digest_at = env_bytes
            .windows(2)
            .position(|w| w == [0x22, 0x20])
            .expect("group hash field")
            + 2;
        env_bytes[digest_at] ^= 0xff;
        let err = Format6::parse(&env_bytes, f.payload.len() as u64)
            .expect_err("group-hash mismatch must fail parse");
        assert!(
            err.to_string().contains("group hashes"),
            "{}",
            err.to_string()
        );
    }

    #[test]
    fn truncating_the_payload_fails_the_span_bounds() {
        let f = build(Opts::default());
        let err = Format6::parse(&f.envelope, f.asset_offset + 4)
            .expect_err("spans must fit the payload");
        let msg = err.to_string();
        assert!(
            msg.contains("exceeds the") || msg.contains("out of range"),
            "the error must name the payload bound: {msg}"
        );
    }

    #[test]
    fn an_unclassified_resource_is_rejected_by_membership() {
        let f = build_variant(None, true);
        let env = parse_ok(&f);
        let err = env
            .verify(&f.signing.verifying_key().to_bytes())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("unclassified") && err.contains("stray.bin"),
            "{err}"
        );
    }

    #[test]
    fn abi3_is_rejected_explicitly() {
        let f = build(Opts::default());
        let mut env_bytes = f.envelope.clone();
        // The execution block is `{ 1: 4 }` (field 7, two-byte body): the
        // unique run 0x3a 0x02 0x08 0x04 inside the bundle. Patch the ABI
        // varint; parse must name ABI 3.
        let needle = [0x3au8, 0x02, 0x08, 0x04];
        let at = env_bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("execution block pattern");
        env_bytes[at + 3] = 3;
        let err =
            Format6::parse(&env_bytes, f.payload.len() as u64).expect_err("ABI 3 must be rejected");
        assert!(err.to_string().contains("ABI 3"), "{}", err.to_string());
    }

    #[test]
    fn model_contract_version_1_is_rejected_explicitly() {
        let f = build(Opts::default());
        let mut env_bytes = f.envelope.clone();
        // The model contract is `{ 1: 2 }` (key 0x08, varint 2) directly after
        // the serving contract's field-3 tag (0x1a 0x02). The pattern is
        // unique because no other field pair ends with a length-2 field-3
        // message holding only a version varint.
        let needle = [0x1au8, 0x02, 0x08, 0x02];
        let at = env_bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("model contract version varint");
        env_bytes[at + 3] = 1;
        let err = Format6::parse(&env_bytes, f.payload.len() as u64)
            .expect_err("contract v1 must be rejected");
        assert!(
            err.to_string()
                .contains("prepared model contract version is 1"),
            "{}",
            err
        );
    }

    // ------------------------------------------------------- asset matrix

    #[test]
    fn an_unknown_asset_name_is_refused() {
        let f = build(Opts {
            asset_name: Some("vision"),
            ..Opts::default()
        });
        let env = parse_ok(&f);
        let err = env.assets().unwrap_err().to_string();
        assert!(err.contains("unsupported runtime frontend asset"), "{err}");
        assert!(err.contains("vision"), "{err}");
    }

    #[test]
    fn a_duplicate_asset_name_is_refused() {
        let f = build(Opts {
            extra_asset: Some(("tokenizer", 0, 8)),
            ..Opts::default()
        });
        let env = parse_ok(&f);
        let err = env.assets().unwrap_err().to_string();
        assert!(err.contains("duplicate asset name tokenizer"), "{err}");
    }

    #[test]
    fn an_asset_outside_the_payload_is_refused_before_verify() {
        let f = build(Opts::default());
        let outside = f.payload.len() as u64 + 1;
        let f = build(Opts {
            asset_span: Some((outside, 4)),
            ..Opts::default()
        });
        let env = Format6::parse(&f.envelope, f.payload.len() as u64).unwrap();
        let err = env.assets().unwrap_err().to_string();
        assert!(err.contains("asset tokenizer ends at"), "{err}");
        // A bare envelope has no payload to bound against; inspect can still
        // read the declaration.
        assert!(Format6::parse(&f.envelope, u64::MAX)
            .unwrap()
            .assets()
            .is_ok());
    }

    #[test]
    fn a_zero_length_asset_is_refused() {
        let f = build(Opts {
            asset_span: Some((0, 0)),
            ..Opts::default()
        });
        let env = parse_ok(&f);
        let err = env.assets().unwrap_err().to_string();
        assert!(err.contains("empty payload span"), "{err}");
    }

    #[test]
    fn an_asset_with_a_companion_filename_is_refused() {
        let f = build(Opts {
            asset_filename: Some("companion.safetensors"),
            ..Opts::default()
        });
        let env = parse_ok(&f);
        let err = env.assets().unwrap_err().to_string();
        assert!(err.contains("payload file"), "{err}");
    }

    #[test]
    fn an_omitted_asset_is_visible_as_missing() {
        let f = build(Opts {
            omit_assets: true,
            ..Opts::default()
        });
        let env = parse_ok(&f);
        assert!(env.assets().unwrap().is_empty());
    }

    #[test]
    fn the_wrong_publisher_key_is_named() {
        let f = build(Opts::default());
        let env = parse_ok(&f);
        let other = SigningKey::from_bytes(&[9u8; 32]);
        let err = env
            .verify(&other.verifying_key().to_bytes())
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not sign this package"), "{err}");
    }

    #[test]
    fn v6_needs_three_shared_groups() {
        let f = build(Opts::default());
        let mut env_bytes = f.envelope.clone();
        let fields = top_level_fields(&env_bytes);
        let third: Vec<(usize, usize)> = fields
            .iter()
            .filter(|(num, _, _)| *num == 4)
            .map(|(_, s, e)| (*s, *e))
            .collect();
        let (start, end) = third[2];
        env_bytes.drain(start..end);
        let err = Format6::parse(&env_bytes, f.payload.len() as u64)
            .expect_err("two shared groups must be rejected");
        assert!(err.to_string().contains("shared group"), "{}", err);
    }

    #[test]
    fn mutation_check_the_chunk_digest_comparison_is_load_bearing() {
        // If the chunk-digest comparison were vacuous (digest vs itself, or
        // never executed), a flipped stored byte would slip through. Assert
        // the failure prints two different well-formed digests.
        let f = build(Opts::default());
        let env = parse_ok(&f);
        let mut payload = f.payload.clone();
        flip(&mut payload, f.exe_offsets[0] as usize + 3);
        let err = env
            .read_resource(f.exe_offsets[0], &mut memory_reader(&payload))
            .unwrap_err()
            .to_string();
        let (_, rest) = err.split_once("expected ").expect("digest pair printed");
        let (expected, got) = rest.split_once(", got ").expect("both digests printed");
        let got = got.trim_end_matches(')');
        assert_eq!(expected.len(), 64, "{err}");
        assert_eq!(got.len(), 64, "{err}");
        assert_ne!(expected, got, "the printed digests must differ: {err}");
    }

    #[test]
    fn a_corrupt_zstd_frame_is_named_after_the_digest_passes() {
        // Corrupt the stored frame *and* patch the catalog digest to match, so
        // the digest check passes and the decompression step is the next to
        // speak: the decoder must name the resource, not return garbage.
        let f = build(Opts::default());
        let mut payload = f.payload.clone();
        flip(&mut payload, f.exe_offsets[0] as usize + 3);
        let mut env_bytes = f.envelope.clone();
        // The executables catalog lives in the rank group (the last quarter of
        // the envelope); its first digest is the first 0x22 0x20 run there.
        let rank_start = env_bytes.len() * 3 / 4;
        let mut digest_at = None;
        let mut i = rank_start;
        while i + 2 < env_bytes.len() {
            if env_bytes[i..i + 2] == [0x22, 0x20] {
                digest_at = Some(i + 2);
                break;
            }
            i += 1;
        }
        let digest_at = digest_at.expect("executable digest");
        let stored_len = {
            let env = parse_ok(&f);
            env.resources[&f.exe_offsets[0]].1.stored_bytes as usize
        };
        let stored = &payload[f.exe_offsets[0] as usize..f.exe_offsets[0] as usize + stored_len];
        let now = crate::crypto::sha256(stored);
        env_bytes[digest_at..digest_at + 32].copy_from_slice(&now);
        let env = Format6::parse(&env_bytes, f.payload.len() as u64).unwrap();
        let err = env
            .read_resource(f.exe_offsets[0], &mut memory_reader(&payload))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("zstd") || err.contains("decoded"),
            "the decoder must name its failure: {err}"
        );
    }

    /// A canonical record of the three rule families this file still carries:
    /// membership, the native views and the stored-byte reads. The recorded
    /// copy in `tests/format6_rules_golden.json` was taken from the reader
    /// before the independence rewrite; with `EMBER_RECORD_FORMAT6=1` the test
    /// rewrites it for a deliberate format change.
    fn rules_view(f: &Fixture, payload_len: u64) -> serde_json::Value {
        use serde_json::json;
        let key = f.signing.verifying_key().to_bytes();
        let env = match Format6::parse(&f.envelope, payload_len) {
            Ok(env) => env,
            Err(error) => return json!({ "parse_err": error.to_string() }),
        };
        let view = |result: Result<serde_json::Value>| match result {
            Ok(value) => json!({ "ok": value }),
            Err(error) => json!({ "err": error.to_string() }),
        };
        let mut resources = serde_json::Map::new();
        for (&offset, (compressed, entry)) in &env.resources {
            let intact = env
                .read_resource(offset, &mut memory_reader(&f.payload))
                .map(|plain| {
                    json!({
                        "compressed": compressed,
                        "len": plain.len(),
                        "sha256": hex::encode(crate::crypto::sha256(&plain)),
                    })
                })
                .unwrap_or_else(|error| json!({ "err": error.to_string() }));
            let mut payload = f.payload.clone();
            let at = (offset + (entry.stored_bytes.min(4) - 1)) as usize;
            flip(&mut payload, at);
            let flipped = env
                .read_resource(offset, &mut memory_reader(&payload))
                .map(|_| json!("ok"))
                .unwrap_or_else(|error| json!({ "err": error.to_string() }));
            resources.insert(
                offset.to_string(),
                json!({ "intact": intact, "flipped": flipped }),
            );
        }
        let mut payload = f.payload.clone();
        flip(&mut payload, 0);
        json!({
            "verify": match env.verify(&key) {
                Ok(kinds) => json!({ "ok": kinds }),
                Err(error) => json!({ "err": error.to_string() }),
            },
            "assets": view(env.assets().and_then(|a| serde_json::to_value(a)
                .map_err(|e| Error::Manifest(e.to_string())))),
            "facts": view(env.facts().and_then(|v| serde_json::to_value(v)
                .map_err(|e| Error::Manifest(e.to_string())))),
            "directory": view(env.directory().and_then(|v| serde_json::to_value(v)
                .map_err(|e| Error::Manifest(e.to_string())))),
            "serving_contract": match env.serving_contract() {
                Ok(c) => json!({ "ok": {
                    "model_id": c.model_id, "identity": c.identity,
                    "max_sequence_tokens": c.max_sequence_tokens,
                    "prefill_chunk_size": c.prefill_chunk_size, "pages": c.pages,
                    "state_rows": c.state_rows, "page_tokens": c.page_tokens,
                    "speculative_widths": c.speculative_widths,
                }}),
                Err(error) => json!({ "err": error.to_string() }),
            },
            "model_contract": match env.model_contract() {
                Ok(c) => json!({ "ok": {
                    "version": c.version, "vocabulary": c.vocabulary,
                    "graphs": c.graphs.iter().map(|g| json!({
                        "name": g.name, "kind": g.kind,
                        "inputs": g.inputs.iter().map(|i| json!({
                            "name": i.name, "source": i.source,
                            "indexing": i.indexing,
                        })).collect::<Vec<_>>(),
                    })).collect::<Vec<_>>(),
                }}),
                Err(error) => json!({ "err": error.to_string() }),
            },
            "resources": resources,
            "stored_data": match env.verify_stored_data(&mut memory_reader(&f.payload)) {
                Ok(()) => json!("ok"),
                Err(error) => json!({ "err": error.to_string() }),
            },
            "stored_data_flipped": match env.verify_stored_data(&mut memory_reader(&payload)) {
                Ok(()) => json!("ok"),
                Err(error) => json!({ "err": error.to_string() }),
            },
            "verify_resources": match env.verify_resources(&mut memory_reader(&f.payload)) {
                Ok(rows) => json!({ "ok": rows }),
                Err(error) => json!({ "err": error.to_string() }),
            },
        })
    }

    #[test]
    fn the_rules_match_the_recorded_reader() {
        let one = build(Opts::default());
        let two = build_two_rank();
        let parts = build_two_rank_parts();
        let multipart = build_two_rank_multipart();
        let stray = build_variant(None, true);
        let wrong_digest = build(Opts {
            wrong_asset_digest: true,
            ..Opts::default()
        });
        let unknown = build(Opts {
            asset_name: Some("vision"),
            ..Opts::default()
        });
        let duplicate = build(Opts {
            extra_asset: Some(("tokenizer", 0, 8)),
            ..Opts::default()
        });
        let named = build(Opts {
            asset_filename: Some("companion.safetensors"),
            ..Opts::default()
        });
        let omitted = build(Opts {
            omit_assets: true,
            ..Opts::default()
        });
        let one_len = one.payload.len() as u64;
        let cases = [
            ("one_rank", &one, one_len),
            ("one_rank_bare", &one, u64::MAX),
            ("two_rank", &two, two.payload.len() as u64),
            ("two_rank_bare", &two, u64::MAX),
            ("two_rank_parts", &parts, parts.payload.len() as u64),
            (
                "two_rank_multipart",
                &multipart,
                multipart.payload.len() as u64,
            ),
            ("stray_file", &stray, stray.payload.len() as u64),
            (
                "wrong_asset_digest",
                &wrong_digest,
                wrong_digest.payload.len() as u64,
            ),
            ("unknown_asset", &unknown, unknown.payload.len() as u64),
            (
                "duplicate_asset",
                &duplicate,
                duplicate.payload.len() as u64,
            ),
            ("named_asset", &named, named.payload.len() as u64),
            ("omitted_asset", &omitted, omitted.payload.len() as u64),
            ("truncated", &one, one_len - 1),
        ];
        let mut recorded = serde_json::Map::new();
        for (name, fixture, payload_len) in cases {
            recorded.insert(name.to_string(), rules_view(fixture, payload_len));
        }
        let recorded = serde_json::Value::Object(recorded);
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/format6_rules_golden.json"
        );
        if std::env::var_os("EMBER_RECORD_FORMAT6").is_some() {
            let text = serde_json::to_string_pretty(&recorded).expect("rules view is JSON");
            std::fs::write(path, text + "\n").expect("write the rules golden");
        }
        let golden: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/format6_rules_golden.json"))
                .expect("recorded rules golden is JSON");
        assert_eq!(
            recorded, golden,
            "the rules differ from the recorded reader"
        );
    }
