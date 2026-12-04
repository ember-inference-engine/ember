use super::*;

const PACKED_ONE: &str = "packed-speculative1x8-drafts7-tokens8";
#[test]
fn every_reachable_rung_must_support_filtered_vocabulary_sampling() {
    use SpecSampler::{GatheredLogits, VocabularyFiltered, VocabularyUnfiltered};
    let narrow = "speculative1x1";
    let catalog = packed_device_catalog(&[PACKED_ONE, narrow]);
    for (packed, continuation, expected) in [
        (VocabularyFiltered, VocabularyFiltered, VocabularyFiltered),
        (
            VocabularyFiltered,
            VocabularyUnfiltered,
            VocabularyUnfiltered,
        ),
        (
            VocabularyUnfiltered,
            VocabularyFiltered,
            VocabularyUnfiltered,
        ),
        (VocabularyFiltered, GatheredLogits, VocabularyUnfiltered),
        (GatheredLogits, VocabularyFiltered, VocabularyUnfiltered),
        (GatheredLogits, GatheredLogits, GatheredLogits),
    ] {
        let sampler = catalog
            .classify_sampler(|name| match name {
                PACKED_ONE => Ok(packed),
                n if n == narrow => Ok(continuation),
                _ => panic!("unexpected rung {name}"),
            })
            .unwrap();
        assert_eq!(sampler, expected);
    }
    let error = catalog
        .classify_sampler(|name| {
            if name == narrow {
                anyhow::bail!("unreadable continuation");
            }
            Ok(VocabularyFiltered)
        })
        .unwrap_err();
    assert_eq!(error.to_string(), "unreadable continuation");
}
