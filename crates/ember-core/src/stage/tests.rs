//! The stage fixture tests, moved out of `stage.rs` unchanged.
    use super::*;
    use crate::Manifest;

    fn dir() -> Directory {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
        Manifest::parse(&raw).unwrap().directory().unwrap()
    }

    /// The 44 tokens the publisher staged for "Hi" (capture A).
    const HI_44: [u32; 44] = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060,
        1472, 279, 3274, 11, 9307, 1328, 30800, 11, 2814, 47675, 25605, 11, 321, 60445, 55404, 11,
        27224, 11, 321, 30246, 303, 279, 1534, 4087, 13, 248046, 198, 248045, 846,
    ];

    #[test]
    fn admission_matches_the_capture() {
        let d = dir();
        let f = RequestFrame {
            tokens: HI_44.to_vec(),
            max_new_tokens: 4,
            sampling: Sampling {
                temperature: 0.7,
                top_p: 0.95,
                top_k: 20,
                ..Sampling::default()
            },
            ..RequestFrame::default()
        };
        let w = f.writes(&d, 16);
        let get = |name: &str| w.iter().find(|x| x.buffer == name).unwrap();

        let params = &get("admission_parameters").bytes;
        let vals: Vec<f32> = params
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals, vec![0.7, 0.95, 0.0, 1.0, 0.0, 0.0]);

        assert_eq!(get("admission_top_k").bytes, 20i32.to_le_bytes());
        assert_eq!(get("admission_max_new_tokens").bytes, 4i64.to_le_bytes());
        assert_eq!(get("admission_count").bytes, 1i32.to_le_bytes());

        let toks: Vec<i64> = get("token_ids")
            .bytes
            .chunks(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(toks.len(), 44);
        assert_eq!(toks[0], 248045);
        assert_eq!(toks[43], 846);

        assert_eq!(
            get("page_tables").bytes,
            [0i32, 1i32]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
        );
    }

    /// The admission field is a signed `int32`; the package sentinel for "keep
    /// every token" is `-1` (`ignition/components/sampling.py:280`). Staging it
    /// exactly is what makes a default DSV41 request full-vocabulary instead of
    /// top-1.
    #[test]
    fn admission_top_k_stages_the_keep_all_sentinel() {
        let d = dir();
        for (requested, expected) in [(-1i32, -1i32), (0, 0), (7, 7), (i32::MIN, -1)] {
            let f = RequestFrame {
                sampling: Sampling {
                    top_k: requested,
                    ..Sampling::default()
                },
                ..RequestFrame::default()
            };
            let writes = f.writes(&d, 16);
            let top_k = writes
                .iter()
                .find(|w| w.buffer == "admission_top_k")
                .expect("admission_top_k is staged");
            assert_eq!(
                top_k.bytes,
                expected.to_le_bytes(),
                "top_k {requested} must stage {expected}"
            );
        }
        assert_eq!(admission_top_k(7), 7);
        assert_eq!(admission_top_k(-1), -1);
    }

    /// The seed is staged per lane by its own `SamplingSeed` input, so it must
    /// not split the shared six-float block's cohort. Every field in that block
    /// still must.
    #[test]
    fn same_distribution_ignores_only_the_seed() {
        let first = Sampling {
            seed: 7,
            ..Sampling::default()
        };
        let mut second = first.clone();
        second.seed = 402;
        assert!(
            first.same_distribution(&second),
            "a differing seed is not a staged difference in the shared block"
        );
        assert_ne!(first, second, "the derive still sees the seed");
        assert!(first.same_distribution(&first));
        let changes: &[fn(&mut Sampling)] = &[
            |s| s.temperature = 0.1,
            |s| s.top_p = 0.5,
            |s| s.min_p = 0.1,
            |s| s.repeat_penalty = 1.1,
            |s| s.presence_penalty = 0.5,
            |s| s.frequency_penalty = -0.5,
            |s| s.top_k = 1,
        ];
        for change in changes {
            let mut changed = first.clone();
            change(&mut changed);
            assert!(
                !changed.same_distribution(&first),
                "a staged sampling difference must break cohort equality"
            );
        }
    }

    #[test]
    fn buffer_names_all_exist_in_the_manifest() {
        let d = dir();
        let f = RequestFrame::default();
        for w in f.writes(&d, 16) {
            assert!(
                RequestFrame::address(&d, &w.buffer).is_some() || w.buffer.starts_with("cache."),
                "{} is not a declared scheduler buffer",
                w.buffer
            );
        }
    }

    #[test]
    fn every_write_fits_its_buffer() {
        let d = dir();
        let f = RequestFrame {
            tokens: HI_44.to_vec(),
            ..RequestFrame::default()
        };
        for w in f.writes(&d, 16) {
            let (cap, _) = RequestFrame::buffer(&d, &w.buffer).unwrap();
            assert!(
                w.bytes.len() as u64 <= cap,
                "{} writes {} B into {} B",
                w.buffer,
                w.bytes.len(),
                cap
            );
        }
    }
