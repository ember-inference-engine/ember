//! Prompt conformance for DeepSeek V4.1 Flash against the official runtime.
//!
//! The fixture in `fixtures/dsv41-prompt-golden/` is the output of
//! `NVIDIA/hyperflare-inference` at `18b16e17` (`helios/src/frontend/
//! deepseek.rs` plus the server lowering), run on CPU with the checkpoint's
//! V4.1 tokenizer. Every expected token id and every expected error text in
//! `expected.json` was produced by that code; the harness that produced them
//! is committed as `tools/dsv41-prompt-golden/`. Stable `972e28e4` is
//! byte-identical for the frontend, role-normalisation, stop and request
//! files, so the rows apply to both commits (only `model/contract.rs` differs,
//! in contract validation).
//!
//! `client-controls.json` declares where Ember deliberately diverges from the
//! `18b16e17` baseline to follow the model vendor's Chat Completions contract
//! (`thinking`) or later official `hyperflare-inference` protocol normalization
//! (`708be5b64e`: top-level `reasoning_effort` `none`/`minimal`/`medium`). The
//! `18b16e17` row stays in `expected.json` as provenance; the client row names
//! the equivalent golden case Ember reproduces, and the test fails if the
//! baseline ever catches up.
//!
//! The test drives the same functions the HTTP route uses: route admission,
//! the official stop validation, `apply_reasoning_controls`,
//! `request_messages_for_dsml`, `render_native_prompt`, image substitution and
//! `Tokenizer::encode_prompt`.
//!
//! Expected values, by the official code that fixes them:
//!
//! - content-part join and image placeholder: `frontend/deepseek.rs:29-79`;
//! - thinking default and `thinking_mode`: `frontend/deepseek.rs:155-190`;
//! - effort labels/score: `frontend/deepseek.rs:191-219`;
//! - required tool choice under thinking: `frontend/deepseek.rs:275-280`;
//! - special-token ids and plain-token encoding: `frontend/deepseek.rs:418-495`;
//! - system/developer merge: `server/inference.rs:225-260`;
//! - option assembly and literal completions: `server/request.rs:171-237`;
//! - stop limits and mutual exclusion: `server/stops.rs:14-90`.

use serde_json::Value;

fn fixture(name: &str) -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/dsv41-prompt-golden")
        .join(name)
}

fn load(name: &str) -> Value {
    let path = fixture(name);
    let bytes = std::fs::read(&path).unwrap_or_else(|error| {
        panic!("read {}: {error}", path.display());
    });
    serde_json::from_slice(&bytes)
        .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()))
}

/// The recorded chat/completions bodies, the expected ids and the official
/// refusals. Most rows are the NVIDIA runtime's output; a case named in
/// `client-controls.json` is a declared divergence and is compared to the
/// golden case named by `equals` instead (the model vendor's contract, not the
/// baseline). A text row also compares the rendered prompt byte for byte.
#[test]
fn dsv41_chat_prompts_match_the_recorded_token_ids() {
    let requests = load("requests.json");
    let expected = load("expected.json");
    let controls = load("client-controls.json");
    let controls = controls["controls"].as_object().expect("client controls");
    let cases = requests["cases"].as_array().expect("cases");
    let want = expected["cases"].as_object().expect("expected cases");
    assert_eq!(cases.len(), want.len(), "every case has one expected row");
    let front = crate::recipe_conformance::dsml_frontend();
    let tokenizer = crate::recipe_conformance::tokenizer();
    let mut failures = Vec::new();
    for case in cases {
        let id = case["id"].as_str().expect("case id");
        let body = &case["body"];
        let official = &want[id];
        // A declared client control is Ember's deliberate divergence from the
        // baseline; its recorded expectation is the equivalent golden row.
        let row = match controls.get(id) {
            Some(control) => {
                let equals = control["equals"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{id}: client control needs `equals`"));
                let equivalent = want.get(equals).unwrap_or_else(|| {
                    panic!("{id}: client control names missing case {equals:?}")
                });
                if official == equivalent {
                    failures.push(format!(
                        "{id}: expected.json now equals {equals}; the client-control row is \
                         stale and should be removed"
                    ));
                }
                equivalent
            }
            None => official,
        };
        let got = crate::recipe_conformance::ember_golden_prompt(&front, &tokenizer, body);
        match (got, row.get("error").and_then(Value::as_str)) {
            (Err(error), Some(official)) => {
                if !error.contains(official) {
                    failures.push(format!(
                        "{id}: Ember refused with {error:?}, official with {official:?}"
                    ));
                }
            }
            (Ok(_), Some(official)) => {
                failures.push(format!(
                    "{id}: official refused with {official:?}; Ember served it"
                ));
            }
            (Err(error), None) => failures.push(format!("{id}: Ember refused: {error}")),
            (Ok((text, ids)), None) => {
                let expected_ids: Vec<u32> = row["tokens"]
                    .as_array()
                    .expect("tokens")
                    .iter()
                    .map(|v| v.as_u64().expect("id") as u32)
                    .collect();
                if ids != expected_ids {
                    let first = ids
                        .iter()
                        .zip(&expected_ids)
                        .position(|(a, b)| a != b)
                        .unwrap_or(ids.len().min(expected_ids.len()));
                    failures.push(format!(
                        "{id}: token ids differ at {first}: ember {:?} expected {:?} \
                         (lengths {} vs {})",
                        ids.get(first..first.saturating_add(8)),
                        expected_ids.get(first..first.saturating_add(8)),
                        ids.len(),
                        expected_ids.len()
                    ));
                }
                if let Some(expected_text) = row.get("rendered").and_then(Value::as_str) {
                    if text != expected_text {
                        failures.push(format!(
                            "{id}: rendered prompt differs\nember:   {text:?}\nofficial:{expected_text:?}"
                        ));
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} DSV41 prompt rows differ from the recorded expectation:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

/// Every declared client control must name a live request case and a real
/// divergence: an orphan row would silently drop the expectation, and a
/// baseline that has caught up makes the declaration a lie.
#[test]
fn client_control_rows_are_live_and_diverge_from_the_baseline() {
    let requests = load("requests.json");
    let expected = load("expected.json");
    let controls = load("client-controls.json");
    let cases = requests["cases"].as_array().expect("cases");
    let want = expected["cases"].as_object().expect("expected cases");
    let live = |id: &str| cases.iter().any(|case| case["id"] == id);
    let controls = controls["controls"].as_object().expect("client controls");
    assert!(!controls.is_empty(), "the client-control set is not empty");
    for (id, control) in controls {
        assert!(live(id), "{id}: the control names a request case");
        let equals = control["equals"]
            .as_str()
            .unwrap_or_else(|| panic!("{id}: client control needs `equals`"));
        assert!(live(equals), "{id}: {equals} names a request case");
        assert!(
            want[equals].get("error").is_none(),
            "{equals}: the equivalent target row must render, not refuse"
        );
        assert_ne!(
            want[id.as_str()],
            want[equals],
            "{id}: the baseline row must differ from {equals}"
        );
    }
}

/// A literal completion is `frontend.encode(prompt, true)`; the DSV41
/// checkpoint tokenizer's ByteLevel post-processor adds no BOS. An empty
/// prompt uses `TokenizerSettings.bos_token` (`<｜begin▁of▁sentence｜>`, id 0).
#[test]
fn dsv41_literal_completions_match_the_official_token_ids() {
    let requests = load("requests.json");
    let expected = load("expected.json");
    let tokenizer = crate::recipe_conformance::tokenizer();
    let frontend = ember_core::FrontendSettings {
        prompt_encoder: Some(2),
        tokenizer: ember_core::contract::TokenizerSettings {
            bos_token: Some("<｜begin▁of▁sentence｜>".into()),
            ..ember_core::contract::TokenizerSettings::default()
        },
        ..ember_core::FrontendSettings::default()
    };
    for case in requests["completions"].as_array().expect("completions") {
        let id = case["id"].as_str().expect("id");
        let prompt = case["prompt"].as_str().expect("prompt");
        let want: Vec<u32> = expected["completions"][id]["tokens"]
            .as_array()
            .expect("tokens")
            .iter()
            .map(|v| v.as_u64().expect("id") as u32)
            .collect();
        let got = crate::serve::literal_completion_prompt(&tokenizer, &frontend, prompt)
            .unwrap_or_else(|error| panic!("{id}: {error}"));
        assert_eq!(got, want, "{id}");
    }
}

/// A fixed-seed generator for the pseudo-random cut choices. A failure prints
/// the case and cut, so the seed does not need to be re-derived.
struct Lcg(u64);

impl Lcg {
    fn pick(&mut self, modulus: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % modulus.max(1)
    }
}

fn push_special(text: &mut String, ranges: &mut Vec<std::ops::Range<usize>>, spelling: &str) {
    let start = text.len();
    text.push_str(spelling);
    ranges.push(start..text.len());
}

/// #454 identity: the suffix-reuse cache must return the ids and replay
/// boundary of a full `encode_prompt_split` for every `#412` golden render,
/// including a realistic next turn and pseudo-random cuts through it.
///
/// The next-turn row proves the shape the fleet actually sends: the previous
/// render is a byte prefix of the next turn's, so only the appended answer and
/// user turn are encoded. The random rows prove the invariant beyond that
/// shape: a cut is taken only at a prompt cut (a segment edge or a
/// pre-tokenizer piece boundary) where the two range tables agree, and the
/// resulting ids are the full encode's ids whatever follows.
#[test]
fn dsv41_suffix_token_reuse_is_identical_to_a_full_encode() {
    let requests = load("requests.json");
    let expected = load("expected.json");
    let front = crate::recipe_conformance::dsml_frontend();
    let tokenizer = crate::recipe_conformance::tokenizer();
    let mut failures = Vec::new();
    let mut rng = Lcg(0x4144_4d49_5446_4153);
    let mut rendered_cases = 0usize;
    let mut cuts = 0usize;
    for case in requests["cases"].as_array().expect("cases") {
        let id = case["id"].as_str().expect("case id");
        let Some(row) = expected["cases"].get(id) else {
            continue;
        };
        let refused = row.get("error").and_then(Value::as_str).is_some();
        if refused {
            continue;
        }
        let rendered = match crate::recipe_conformance::ember_rendered(&front, &case["body"]) {
            Ok(rendered) => rendered,
            Err(error) => {
                failures.push(format!("{id}: render: {error}"));
                continue;
            }
        };
        let text = rendered.text;
        let ranges = rendered.special_ranges;
        let boundary = rendered.replay_end.unwrap_or(text.len());
        let full = tokenizer
            .encode_prompt_with_edges(&text, &ranges)
            .expect("the golden render encodes");
        rendered_cases += 1;

        // The previous turn's render, resident.
        let mut cache = crate::prompt_token_cache::PromptTokenCache::new();
        let (cached, cached_at) = cache
            .encode(&tokenizer, text.clone(), ranges.clone(), boundary)
            .expect("a full encode is cached");
        if *cached != full.ids {
            failures.push(format!("{id}: the cache changed the first encode"));
            continue;
        }
        if cached_at
            != tokenizer
                .encode_prompt_split(&text, &ranges, boundary)
                .unwrap()
                .1
        {
            failures.push(format!("{id}: the cache changed the replay boundary"));
        }

        // The next turn: an answer, a user message, and the new header.
        let mut next = text.clone();
        let mut next_ranges = ranges.clone();
        push_special(&mut next, &mut next_ranges, "</think>");
        next.push_str("The answer is 4.\n");
        push_special(&mut next, &mut next_ranges, "<｜User｜>");
        next.push_str("Thanks, and the test?\n");
        push_special(&mut next, &mut next_ranges, "<｜Assistant｜>");
        let next_boundary = next.len();
        push_special(&mut next, &mut next_ranges, "<think>");
        let (reused, reused_at) = cache
            .encode(&tokenizer, next.clone(), next_ranges.clone(), next_boundary)
            .expect("the next turn encodes");
        let (want, want_at) = tokenizer
            .encode_prompt_split(&next, &next_ranges, next_boundary)
            .expect("the next turn's full encode");
        if *reused != want {
            failures.push(format!(
                "{id}: the next turn's ids differ from a full encode at {}",
                first_difference(&reused, &want)
            ));
        }
        if reused_at != want_at {
            failures.push(format!(
                "{id}: the next turn's boundary {reused_at} != {want_at}"
            ));
        }
        if cache.stats().reused_tokens == 0 {
            failures.push(format!("{id}: the next turn reused nothing"));
        }

        // Random cuts: a tail that disagrees with the original at the cut, so
        // the cache can only take the edge at or before it. A fresh cache per
        // row keeps the expected reuse exact.
        for _ in 0..12 {
            let (cut, _) = full.edges[rng.pick(full.edges.len())];
            let mut modified = text[..cut].to_string();
            let mut modified_ranges: Vec<std::ops::Range<usize>> = ranges
                .iter()
                .filter(|range| range.end <= cut)
                .cloned()
                .collect();
            // A different first byte guarantees the common prefix ends here.
            modified.push(if text.as_bytes().get(cut) == Some(&b'x') {
                'y'
            } else {
                'x'
            });
            modified.push_str(" a random split of the golden prompt\n");
            push_special(&mut modified, &mut modified_ranges, "<｜User｜>");
            modified.push_str("and a question\n");
            push_special(&mut modified, &mut modified_ranges, "<｜Assistant｜>");
            let modified_boundary = modified.len();
            push_special(&mut modified, &mut modified_ranges, "<think>");

            let mut row_cache = crate::prompt_token_cache::PromptTokenCache::new();
            row_cache
                .encode(&tokenizer, text.clone(), ranges.clone(), boundary)
                .expect("prime the row cache");
            let before = row_cache.stats().reused_tokens;
            let (got, got_at) = row_cache
                .encode(
                    &tokenizer,
                    modified.clone(),
                    modified_ranges.clone(),
                    modified_boundary,
                )
                .expect("the modified prompt encodes");
            let (want, want_at) = tokenizer
                .encode_prompt_split(&modified, &modified_ranges, modified_boundary)
                .expect("the modified prompt's full encode");
            if *got != want {
                failures.push(format!(
                    "{id} cut {cut}: ids differ from a full encode at {}",
                    first_difference(&got, &want)
                ));
            }
            if got_at != want_at {
                failures.push(format!("{id} cut {cut}: boundary {got_at} != {want_at}"));
            }
            let expected_cut = {
                let cuts = tokenizer
                    .prompt_cut_offsets(&modified, &modified_ranges, cut)
                    .expect("the modified prompt's cuts");
                full.edges
                    .iter()
                    .rev()
                    .find(|(byte, _)| *byte <= cut && cuts.binary_search(byte).is_ok())
                    .copied()
                    .expect("byte 0 is always an edge")
            };
            let reused = row_cache.stats().reused_tokens - before;
            if reused != expected_cut.1 as u64 {
                failures.push(format!(
                    "{id} cut {cut}: reused {reused} tokens, expected {} at byte {}",
                    expected_cut.1, expected_cut.0
                ));
            }
            cuts += 1;
        }
    }
    assert!(
        rendered_cases > 50,
        "the golden fixture must render its cases, got {rendered_cases}"
    );
    assert!(cuts > 500, "every case contributes cuts, got {cuts}");
    assert!(
        failures.is_empty(),
        "{} of {rendered_cases} golden renders differ under suffix reuse:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

fn first_difference(left: &[u32], right: &[u32]) -> usize {
    left.iter()
        .zip(right)
        .position(|(a, b)| a != b)
        .unwrap_or(left.len().min(right.len()))
}
