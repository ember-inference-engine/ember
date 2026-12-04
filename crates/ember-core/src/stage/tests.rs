use super::*;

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
