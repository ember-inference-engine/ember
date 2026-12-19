//! Qualification vectors for a verifier that computes a target row at each
//! proposed prefix. No captured graph or device sampler is exercised here.

use ember_core::tool_parser::{DsmlMaskVocabulary, NativeParser, NativeToolFormat, ParserConfig};
use ember_core::Tokenizer;
use ember_ref::grammar::{masked_distribution, sample_seeded, MaskParams};

#[test]
fn target_support_changes_inside_a_single_draft_block() {
    let tokenizer = Tokenizer::from_json(
        br#"{"model":{"type":"BPE","vocab":{"END":0,"\"":1,"er":2,"mand":3}},
        "added_tokens":[{"id":0,"content":"END","special":true}]}"#,
    )
    .unwrap();
    let vocab = DsmlMaskVocabulary::new(&tokenizer);
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.reject_duplicate_parameters = true;
    let mut prefix = NativeParser::new(config);
    let logits = [8., 6., 3., 1.];
    let params = MaskParams {
        top_k: 2,
        ..Default::default()
    };
    let row = |prefix: &NativeParser| {
        let mut row = [u32::MAX];
        vocab.write_mask(prefix, &[], &[0], &mut row);
        row
    };
    let support = |prefix: &NativeParser| {
        masked_distribution(&logits, &row(prefix), 4, &params)
            .unwrap()
            .into_iter()
            .map(|(id, _)| id)
            .collect::<Vec<_>>()
    };
    // At admission the same seeds, logits and top-k draw the same token as
    // the ordinary sampler; no stop id has been removed from its support.
    for seed in 1..32 {
        assert_eq!(
            sample_seeded(&logits, &row(&prefix), 4, &params, seed),
            sample_seeded(&logits, &[u32::MAX], 4, &params, seed)
        );
    }
    prefix
        .feed("<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\"><｜DSML｜ parameter name=\"command\" string=\"true\">a</｜DSML｜ parameter><｜DSML｜ parameter name=\"com")
        .unwrap();
    assert_eq!(support(&prefix), vec![1, 2]); // closing a distinct `com` is legal
    prefix.feed_kind("mand", false).unwrap(); // hypothetical accepted draft 0
                                              // Draft 1 = quote: q may give it mass, but p=0. It cannot be accepted.
                                              // Both EOS and the quote lose to `er`, even under top-k truncation.
    assert_eq!(support(&prefix), vec![2, 3]);
    prefix.feed_kind("er", false).unwrap(); // valid correction -> `commander`
    assert_eq!(support(&prefix), vec![1, 2]);
    prefix
        .feed("\" string=\"true\">b</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>")
        .unwrap();
    assert_eq!(support(&prefix), vec![0, 1]); // bonus after the outer close
    assert_eq!(prefix.finish().unwrap().calls.len(), 1);
}
