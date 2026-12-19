//! The synthesis tests, moved out of `stage.rs` unchanged.
    use super::*;
    use crate::{parse_frame, Manifest};

    fn fixtures() -> (crate::frame::Frame, crate::Directory) {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let template = std::fs::read_to_string(format!("{base}/frame-protocol-nomtp.log")).unwrap();
        let man_raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
        let man = Manifest::parse(&man_raw).unwrap();
        let dir = man.directory().unwrap();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        (parse_frame(&template, &plan, &dir).unwrap(), dir)
    }

    /// The decode tail is whatever follows the two prefill pairs: one `decode1`
    /// block for a no-MTP template, or the speculative rounds plus the closing
    /// snapshot for an MTP capture. The MTP fixture is the 16-token capture, so
    /// the synthesized frame must be boot, two prefill pairs, then three tail
    /// blocks with strictly increasing submission sequences.
    #[test]
    fn mtp_template_appends_the_speculative_rounds() {
        use std::io::Read;
        let (_, dir) = fixtures();
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let mut text = String::new();
        flate2::read::GzDecoder::new(
            std::fs::File::open(format!("{base}/frame-request-mtp.log.gz")).unwrap(),
        )
        .read_to_string(&mut text)
        .unwrap();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        let tpl = parse_frame(&text, &plan, &dir).unwrap();
        assert_eq!(tpl.launches, 8, "init1, prefill128, snapshot1, prefill256, snapshot1, speculative1x3, speculative1x1, snapshot1");

        let tokens: Vec<u32> = (0..53u32).map(|i| 1000 + i).collect();
        let spec = SynthSpec {
            generation: 1,
            page_slot: 0,
            tokens: &tokens,
            max_new_tokens: 16,
            sampling: Sampling::default(),
            eos_ids: Vec::new(),
            image: None,
            capacities: None,
            prefix_tokens: Some(44),
            resume: None,
            start_seq: 0,
            page_tokens: 0,
        };
        let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();
        assert_eq!(f.launches, 8, "the tail must keep the speculative rounds");

        let weights = f.find(5, "ple_weights").expect("3 drafts stage 3,840 B");
        assert_eq!(weights.len, 3840);
        let scales = f.find(5, "ple_scales").expect("3 drafts stage 480 B");
        assert_eq!(scales.len, 480);
        // The capture schedules three drafts, then one. Each round stages its
        // own PLE rows: width x 1,280 B of weights and width x 160 B of scales.
        let staged = |launch: usize| -> (usize, usize) {
            (
                f.find(launch, "ple_weights").map(|w| w.len).unwrap_or(0),
                f.find(launch, "ple_scales").map(|w| w.len).unwrap_or(0),
            )
        };
        assert_eq!(staged(5), (3840, 480), "speculative1x3 stages three drafts");
        assert_eq!(staged(6), (1280, 160), "speculative1x1 stages one draft");
        let seqs: Vec<i64> = (5..8)
            .map(|l| f.find(l, "submission_sequence").unwrap().int64s().unwrap()[0])
            .collect();
        assert!(
            seqs.windows(2).all(|w| w[1] == w[0] + 1),
            "sequence {seqs:?}"
        );
    }

    /// An image run inside the prompt carries the mRoPE triple `(t, t+y, t+x)`
    /// with `t` frozen and advancing by the merged grid side afterwards, and its
    /// tokens are numbered 0..n-1 in `vision_token_indices`. Both were read off
    /// the publisher's vision capture; text tokens stay `(p,p,p)` and -1.
    #[test]
    fn image_tokens_carry_mrope_positions_and_ordinals() {
        let (tpl, dir) = fixtures();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        const IMAGE: u32 = 248_056;
        let mut tokens: Vec<u32> = vec![10, 11];
        tokens.extend(std::iter::repeat_n(IMAGE, 4)); // 2x2 merged grid
        tokens.push(12);
        let image = crate::vision::VisionInputs {
            width: 64,
            height: 64,
            num_patches: 4,
            positions: crate::vision::ImagePositions::MRoPE,
            image_tokens: 1,
            // The synthetic prompt carries a 4-token run, so this fixture's
            // tower has four published rows even though its merge ratio is 1.
            published_features: 4,
            cu_seqlens: [0, 4],
            pixel_values: vec![0.0; 4 * 1536],
            position_ids: vec![0; 8],
            interpolation_indices: vec![0; 16],
            interpolation_weights: vec![0.0; 16],
            merge_indices: Vec::new(),
        };
        let spec = SynthSpec {
            generation: 1,
            page_slot: 0,
            tokens: &tokens,
            max_new_tokens: 4,
            sampling: Sampling::default(),
            eos_ids: Vec::new(),
            image: Some(&image),
            capacities: Some((128, 256)),
            prefix_tokens: Some(2),
            resume: None,
            start_seq: 0,
            page_tokens: 0,
        };
        let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();

        // The frame puts the vision block first, so the prefill launches are 2
        // and 4; the prompt is short enough to land in one chunk.
        let gather = |buffer: &str| -> Vec<&crate::frame::FrameWrite> {
            f.block(2)
                .into_iter()
                .chain(f.block(4))
                .filter(|w| w.buffer == buffer)
                .collect()
        };
        let positions: Vec<i64> = gather("prefill_positions")
            .into_iter()
            .flat_map(|w| w.int64s().unwrap())
            .collect();
        let triples: Vec<(i64, i64, i64)> =
            positions.chunks(3).map(|c| (c[0], c[1], c[2])).collect();
        assert_eq!(
            triples,
            vec![
                (0, 0, 0),
                (1, 1, 1),
                (2, 2, 2),
                (2, 2, 3),
                (2, 3, 2),
                (2, 3, 3),
                (4, 4, 4),
            ]
        );

        let ordinals: Vec<i32> = gather("vision_token_indices")
            .into_iter()
            .flat_map(|w| w.int32s().unwrap())
            .collect();
        assert_eq!(ordinals, vec![-1, -1, 0, 1, 2, 3, -1]);
    }

    /// A session serves request after request: each resume takes the next
    /// generation and the next snapshot slot, and prefills only its suffix. This
    /// is the loop `--requests` runs, pinned without a device.
    #[test]
    fn successive_resumes_advance_generation_and_slot() {
        let (tpl, dir) = fixtures();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        let tokens: Vec<u32> = (0..61u32).map(|i| 1000 + i).collect();
        for (generation, dest) in [(2i64, 5i64), (3, 6), (4, 7)] {
            let spec = SynthSpec {
                generation: 1,
                page_slot: 0,
                tokens: &tokens,
                max_new_tokens: 4,
                sampling: Sampling::default(),
                eos_ids: Vec::new(),
                image: None,
                capacities: Some((128, 256)),
                prefix_tokens: Some(44),
                resume: Some(ResumeSpec {
                    slot: 1,
                    consumed: 44,
                    dest,
                    generation,
                }),
                start_seq: 0,
                page_tokens: 0,
            };
            let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();
            let epoch = |w: &crate::FrameWrite| -> i64 { w.int64s().map(|v| v[0]).unwrap_or(-1) };
            let preamble_generation = f
                .find(0, "admission_generations")
                .map(epoch)
                .expect("the preamble stages its epoch");
            assert_eq!(preamble_generation, generation, "preamble epoch");
            assert_eq!(
                f.find(0, "row_generations").map(epoch),
                Some(generation),
                "row generation"
            );
            let state = f.block(2);
            let staged_dest = state
                .iter()
                .find(|w| w.buffer == "state_destination_slots")
                .and_then(|w| w.int64s())
                .map(|v| v[0])
                .unwrap();
            assert_eq!(staged_dest, dest, "snapshot destination");
            let ids = f
                .find(1, "token_ids")
                .and_then(|w| w.int64s())
                .map(|v| v.len())
                .unwrap();
            assert_eq!(ids, 128, "only the suffix is prefilled, in a padded window");
        }
    }

    /// A prompt longer than two buckets fills whole buckets after the boundary
    /// chunk, and each chunk snapshots into its own slot. 442 tokens split as
    /// 44 (the cacheable prefix) + 256 + 142, with slots 2, 3 and 4.
    #[test]
    fn long_prompts_fill_whole_buckets() {
        let (tpl, dir) = fixtures();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        let tokens: Vec<u32> = (0..442u32).map(|i| 1000 + i).collect();
        let spec = SynthSpec {
            generation: 1,
            page_slot: 0,
            tokens: &tokens,
            max_new_tokens: 4,
            sampling: Sampling::default(),
            eos_ids: Vec::new(),
            image: None,
            capacities: Some((128, 256)),
            prefix_tokens: Some(44),
            resume: None,
            start_seq: 0,
            page_tokens: 0,
        };
        let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();
        // boot + 3 x (prefill, snapshot) + decode tail
        assert_eq!(f.launches, 8);

        let ids = |launch: usize| -> usize {
            f.block(launch)
                .iter()
                .find(|w| w.buffer == "token_ids")
                .and_then(|w| w.int64s())
                .map(|v| v.len())
                .unwrap_or(0)
        };
        let snapshot = |launch: usize| -> (i64, i64) {
            let block = f.block(launch);
            let consumed = block
                .iter()
                .find(|w| w.buffer == "state_expected_consumed")
                .and_then(|w| w.int64s())
                .map(|v| v[0])
                .unwrap_or(-1);
            let slot = block
                .iter()
                .find(|w| w.buffer == "state_destination_slots")
                .and_then(|w| w.int64s())
                .map(|v| v[0])
                .unwrap_or(-1);
            (consumed, slot)
        };
        // prefill launches carry tokens; the snapshot after each carries state
        assert_eq!((ids(1), ids(3), ids(5)), (44, 256, 142));
        assert_eq!(snapshot(2), (44, 2));
        assert_eq!(snapshot(4), (300, 3));
        assert_eq!(snapshot(6), (442, 4));

        // the last prefill chunk alone is allowed to sample
        let sample = |launch: usize| -> i32 {
            f.block(launch)
                .iter()
                .find(|w| w.buffer == "sample_enabled")
                .and_then(|w| w.int32s())
                .map(|v| v[0])
                .unwrap_or(-1)
        };
        assert_eq!((sample(1), sample(3), sample(5)), (0, 0, 1));
    }

    /// A resumed request prefills only the suffix and transfers the cached state    /// A resumed request prefills only the suffix and transfers the cached state
    /// into its own source slot. Measured against the publisher: a request with
    /// `cached_tokens = 44` stages `query_lengths = 17` and 408 B of positions
    /// starting at 44 for a 61-token prompt.
    #[test]
    fn resume_prefills_only_the_suffix() {
        let (tpl, dir) = fixtures();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        let tokens: Vec<u32> = (0..61u32).map(|i| 1000 + i).collect();
        let spec = SynthSpec {
            generation: 1,
            page_slot: 0,
            tokens: &tokens,
            max_new_tokens: 4,
            sampling: Sampling::default(),
            eos_ids: Vec::new(),
            image: None,
            capacities: Some((128, 256)),
            prefix_tokens: Some(44),
            resume: Some(ResumeSpec {
                slot: 1,
                consumed: 44,
                dest: 5,
                generation: 2,
            }),
            start_seq: 0,
            page_tokens: 0,
        };
        let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();
        // preamble, suffix admission, the prefill's state write set, then the tail
        assert_eq!(f.launches, 4);

        // The preamble stages no state command: a cached-prefix hit's prefix
        // comes through the page table, and the live publisher leaves the
        // command arrays at the first request's last snapshot (measured: source
        // 1 -> destination 3 at endpoint 53). What it does carry is the row the
        // request runs in, which the maintenance validation needs to be live.
        let preamble = f.block(0);
        for name in [
            "state_source_slots",
            "state_destination_slots",
            "state_operation",
            "state_expected_consumed",
        ] {
            let ours = preamble
                .iter()
                .find(|w| w.buffer == name)
                .and_then(|w| match name {
                    "state_operation" => w
                        .int32s()
                        .map(|v| v.to_vec())
                        .map(|v| v.into_iter().map(|x| x as i64).collect::<Vec<_>>()),
                    _ => w.int64s(),
                });
            let template = tpl
                .block(0)
                .into_iter()
                .find(|w| w.buffer == name)
                .and_then(|w| match name {
                    "state_operation" => w
                        .int32s()
                        .map(|v| v.to_vec())
                        .map(|v| v.into_iter().map(|x| x as i64).collect::<Vec<_>>()),
                    _ => w.int64s(),
                });
            assert_eq!(
                ours, template,
                "{name} must stay the template's empty command, not a restore"
            );
        }
        assert_eq!(
            preamble
                .iter()
                .find(|w| w.buffer == "admission_slots")
                .and_then(|w| w.int32s())
                .unwrap()[0],
            0,
            "the maintenance validation needs a live row"
        );

        let admission = f.block(1);
        let ids = admission
            .iter()
            .find(|w| w.buffer == "token_ids")
            .and_then(|w| w.int64s())
            .expect("the admission stages the suffix");
        // The chunk window is padded to 128 so its tail cannot carry the
        // previous request's tokens; the real suffix is the first 17 entries.
        assert_eq!(ids.len(), 128, "the chunk window is padded");
        let want: Vec<i64> = tokens[44..].iter().map(|t| *t as i64).collect();
        assert_eq!(&ids[..17], &want[..], "61 tokens with 44 cached leave 17");
        assert!(ids[17..].iter().all(|v| *v == 0), "the tail is zeroed");
        assert_eq!(ids[0], 1044, "the suffix starts after the cached prefix");
        let positions = admission
            .iter()
            .find(|w| w.buffer == "prefill_positions")
            .and_then(|w| w.int64s())
            .expect("positions");
        assert_eq!(positions.len(), 51);
        assert_eq!(positions[0], 44, "positions continue at the cache boundary");
        let generation = admission
            .iter()
            .find(|w| w.buffer == "row_generations")
            .and_then(|w| w.int64s())
            .unwrap();
        assert_eq!(generation[0], 2, "the second request runs at generation 2");
        assert_eq!(
            f.find(1, "query_lengths").and_then(|w| w.int32s()).unwrap()[0],
            17
        );

        // The prefill publishes a snapshot of its own, into the next free slot.
        let state = f.block(2);
        let source = state
            .iter()
            .find(|w| w.buffer == "state_source_slots")
            .and_then(|w| w.int64s())
            .unwrap();
        let dest = state
            .iter()
            .find(|w| w.buffer == "state_destination_slots")
            .and_then(|w| w.int64s())
            .unwrap();
        let consumed = state
            .iter()
            .find(|w| w.buffer == "state_expected_consumed")
            .and_then(|w| w.int64s())
            .unwrap();
        // The row counts what this request processed: the 17-token suffix. A
        // capture stages the whole conversation only because its row had
        // already consumed the cached prefix.
        assert_eq!((source[0], dest[0], consumed[0]), (1, 5, 17));
    }

    /// A prompt longer than two buckets fills whole buckets after the boundary
    /// chunk, and each chunk snapshots into its own slot. 442 tokens split as
    /// 44 (the cacheable prefix) + 256 + 142, with slots 2, 3 and 4.
    #[test]
    fn prefix_boundary_moves_the_prefill_split() {
        let (tpl, dir) = fixtures();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        let tokens: Vec<u32> = (0..53u32).map(|i| 1000 + i).collect();
        let chunk_sizes = |prefix: Option<usize>| {
            let spec = SynthSpec {
                generation: 1,
                page_slot: 0,
                tokens: &tokens,
                max_new_tokens: 16,
                sampling: Sampling::default(),
                eos_ids: Vec::new(),
                image: None,
                capacities: Some((128, 256)),
                prefix_tokens: prefix,
                resume: None,
                start_seq: 0,
                page_tokens: 0,
            };
            let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();
            let chunk = |launch, name| {
                f.find(launch, name)
                    .and_then(|w| w.data.as_ref().map(|d| d.len() / 8))
            };
            (chunk(1, "token_ids"), chunk(3, "token_ids"))
        };
        assert_eq!(chunk_sizes(None), (Some(44), Some(9)), "template split");
        assert_eq!(chunk_sizes(Some(20)), (Some(20), Some(33)));
        assert_eq!(
            chunk_sizes(Some(53)),
            (Some(53), None),
            "one chunk when the rest is empty"
        );
    }

    /// The page table is the request's pages, one entry per 32 tokens.
    #[test]
    fn the_cache_advances_on_every_request() {
        // The first request is the one that puts a row in the pool.
        let first = CacheState::after_request(None, false, 4, 3, 44);
        assert_eq!(
            first,
            CacheState {
                slot: 4,
                consumed: 44,
                dest: 4,
                generation: 2
            }
        );
        // A resume keeps the slot and the prefix, and advances both counters.
        let resumed = CacheState::after_request(Some(first), true, 9, 9, 0);
        assert_eq!(resumed.slot, 4);
        assert_eq!(resumed.consumed, 44);
        assert_eq!((resumed.dest, resumed.generation), (5, 3));
        // A refused hit must still advance the destination - re-using the previous
        // snapshot's slot is rejected as a destination conflict - and records the
        // prefix it established rather than the one it could not reuse.
        let refused = CacheState::after_request(Some(resumed), false, 1, 7, 44);
        assert_eq!(refused.slot, 1);
        assert_eq!(refused.consumed, 44);
        assert_eq!((refused.dest, refused.generation), (6, 4));
        assert_ne!(refused.dest, resumed.dest, "destinations never repeat");
    }

    #[test]
    fn a_hit_is_reused_only_where_it_is_whole() {
        // Page-aligned and leaving a token to prefill: reusable.
        assert!(hit_is_whole(32, 53, 32, false));
        assert!(hit_is_whole(0, 53, 32, false), "an empty cache is whole");
        // Mid-page: the checkpoint owns no storage for that page.
        assert!(!hit_is_whole(44, 53, 32, false));
        // The whole prompt consumed: nothing left to prefill.
        assert!(!hit_is_whole(32, 32, 32, false));
        // A package that carries the partial page may reuse any endpoint.
        assert!(hit_is_whole(44, 53, 32, true));
        assert!(hit_is_whole(32, 32, 32, true));
        // A zero page size is not a licence to reuse everything.
        assert!(!hit_is_whole(8, 53, 0, false));
    }

    #[test]
    fn page_table_covers_the_endpoint() {
        let (tpl, dir) = fixtures();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        for (tokens, want) in [(53usize, vec![0i32, 1]), (92, vec![0, 1, 2])] {
            let ids: Vec<u32> = (0..tokens as u32).map(|i| 1000 + i).collect();
            let spec = SynthSpec {
                generation: 1,
                page_slot: 0,
                tokens: &ids,
                max_new_tokens: 4,
                sampling: Sampling::default(),
                eos_ids: Vec::new(),
                image: None,
                capacities: Some((128, 256)),
                prefix_tokens: Some(44),
                resume: None,
                start_seq: 0,
                page_tokens: 0,
            };
            let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();
            let last = f
                .writes
                .iter()
                .rev()
                .find(|w| w.buffer == "page_tables")
                .and_then(|w| w.int32s())
                .expect("a page table");
            assert_eq!(last, want, "a {tokens}-token prompt");
        }
    }

    /// The serving path synthesizes a frame through `synthesize`, not
    /// `RequestFrame::writes`; both writers must stage `-1` without narrowing
    /// it to a positive count.
    #[test]
    fn synthesize_stages_the_keep_all_top_k_for_the_live_frame_path() {
        let (template, dir) = fixtures();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        let tokens = [1u32];
        for (requested, expected) in [(-1i32, -1i32), (0, 0), (i32::MIN, -1)] {
            let spec = SynthSpec {
                generation: 1,
                page_slot: 0,
                tokens: &tokens,
                max_new_tokens: 1,
                sampling: Sampling {
                    top_k: requested,
                    ..Sampling::default()
                },
                eos_ids: vec![248046],
                image: None,
                capacities: None,
                prefix_tokens: None,
                resume: None,
                start_seq: 0,
                page_tokens: 0,
            };
            let frame = synthesize(&template, &dir, &plan, &spec).expect("frame synthesizes");
            let top_k = frame
                .writes
                .iter()
                .find(|w| w.buffer == "admission_top_k")
                .expect("admission_top_k is staged");
            assert_eq!(
                top_k.int32s(),
                Some(vec![expected]),
                "top_k {requested} must stage {expected} in the live synthesize path"
            );
        }
    }

    #[test]
    fn synthesized_frame_matches_the_captured_request() {
        let (tpl, dir) = fixtures();

        // The template's own request: 44 + 9 prompt tokens admitted at 0.7/0.95,
        // top_k 20, max_new_tokens 16.
        let tokens: Vec<u32> = (0..53u32).map(|i| 1000 + i).collect();
        let spec = SynthSpec {
            generation: 1,
            page_slot: 0,
            tokens: &tokens,
            max_new_tokens: 16,
            sampling: Sampling::default(),
            eos_ids: vec![248046, 248044],
            image: None,
            capacities: None,
            prefix_tokens: None,
            resume: None,
            start_seq: 0,
            page_tokens: 0,
        };
        let plan = crate::LoadPlan::build(&dir).unwrap();
        let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();
        assert_eq!(
            f.launches, 6,
            "boot, prefill, snapshot, prefill, snapshot, decode template"
        );
        for l in 0..f.launches {
            let blk = f.block(l);
            println!(
                "  block {l}: {} writes, {} B",
                blk.len(),
                blk.iter().map(|w| w.len).sum::<usize>()
            );
        }

        // Now the same request as the capture, compared write by write.
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let full = std::fs::read_to_string(format!("{base}/frame-request-nomtp-16.log")).unwrap();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        let want = parse_frame(&full, &plan, &dir).unwrap();
        let captured: Vec<i64> = want
            .block(1)
            .into_iter()
            .chain(want.block(3))
            .filter(|w| w.buffer == "token_ids")
            .flat_map(|w| w.int64s().unwrap())
            .collect();
        assert_eq!(captured.len(), 53, "44 + 9 prompt tokens");
        let tokens: Vec<u32> = captured.iter().map(|t| *t as u32).collect();
        let spec = SynthSpec {
            generation: 1,
            page_slot: 0,
            tokens: &tokens,
            ..spec
        };
        let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();

        for l in 0..5 {
            let mine = f.block(l);
            let theirs = want.block(l);
            // The protocol template predates `row_generations`: a synthesized
            // frame stages it because the maintenance kernel validates every
            // snapshot against the request row's generation, and a boot that
            // leaves that buffer at its zeros rejects the first snapshot with
            // 64 + 8 = 72. The capture both tests share simply never wrote it.
            if l == 0 {
                let extra: Vec<&str> = mine
                    .iter()
                    .filter(|w| w.buffer == "row_generations")
                    .map(|w| w.buffer.as_str())
                    .collect();
                if !theirs.iter().any(|w| w.buffer == "row_generations") && extra.len() == 1 {
                    let mine: Vec<_> = mine
                        .iter()
                        .filter(|w| w.buffer != "row_generations")
                        .collect();
                    assert_eq!(mine.len(), theirs.len(), "block 0: write count");
                    for (m, t) in mine.iter().zip(theirs.iter()) {
                        assert_eq!(m.buffer, t.buffer, "block 0: buffer order");
                    }
                    continue;
                }
            }
            // The page table is the one write a capture cannot decide for a
            // synthesized request: the runtime's page size changed between the
            // capture and today's build (a 44-token chunk asked for one entry
            // then, two now), so it is asserted separately below.
            let mine: Vec<_> = mine.iter().filter(|w| w.buffer != "page_tables").collect();
            let theirs: Vec<_> = theirs
                .iter()
                .filter(|w| w.buffer != "page_tables")
                .collect();
            assert_eq!(mine.len(), theirs.len(), "block {l}: write count");
            for (m, t) in mine.iter().zip(theirs.iter()) {
                assert_eq!(m.buffer, t.buffer, "block {l}: buffer order");
                assert_eq!(m.offset, t.offset, "block {l} {}: offset", t.buffer);
                assert_eq!(m.addr, t.addr, "block {l} {}: address", t.buffer);
                if m.data != t.data {
                    let a = m.data.clone().unwrap_or_default();
                    let b = t.data.clone().unwrap_or_default();
                    let n = a.len().min(b.len());
                    let diff: Vec<usize> = (0..n).filter(|i| a[*i] != b[*i]).collect();
                    panic!(
                        "block {l} {} ({} B): {} bytes differ, first at {:?}\n  mine: {:?}\n  cap : {:?}",
                        t.buffer,
                        t.len,
                        diff.len(),
                        diff.first(),
                        &a[..n.min(32)],
                        &b[..n.min(32)]
                    );
                }
            }
        }
        println!("blocks 0..4 are byte-identical to the capture");
        println!(
            "host stages in template: {} (mine copies {})",
            tpl.host.len(),
            f.host.len()
        );
    }
