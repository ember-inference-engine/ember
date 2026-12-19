//! The client token-stop hold-back and its answer seam.
//!
//! Three checks: a corpus of recorded cases that pins every released chunk,
//! matched flag and logprob row; a digest over a larger deterministic grid;
//! and an independent oracle that re-derives the release rule from the
//! declared stop sequences rather than from the implementation.

use super::*;
use ember_core::logprobs::TokenLogprob;

const HOLDBACK_CORPUS: &str = include_str!("holdback_corpus.tsv");
const EXTEND_CORPUS: &str = include_str!("extend_corpus.tsv");

/// Recorded from the pre-rewrite tree (base `1ebee050`).
const HOLDBACK_GRID_DIGEST: u64 = 0x1652_fda1_575f_3aaa;
/// Recorded from the pre-rewrite tree (base `1ebee050`).
const EXTEND_GRID_DIGEST: u64 = 0xaf6e_d48e_321a_3704;

#[derive(Clone, Debug)]
struct Case {
    stops: Vec<Vec<u32>>,
    tokens: Vec<u32>,
    entries: Vec<bool>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Step {
    matched: bool,
    visible: Vec<(u32, bool)>,
}

fn token_entry(token: u32) -> TokenLogprob {
    TokenLogprob {
        token,
        logprob: -0.5,
        top: Vec::new(),
    }
}

fn row_bits(row: Option<TokenLogprob>, id: u32) -> bool {
    row.is_some_and(|row| row.token == id)
}

/// Run one case through the hold-back exactly as a token loop does: push each
/// token, keep every returned chunk, then flush. A released logprob row must
/// carry the id it was published with.
fn run_holdback(case: &Case) -> (Vec<Step>, Vec<(u32, bool)>) {
    let mut holdback = TokenHoldback::new(&case.stops);
    let mut steps = Vec::with_capacity(case.tokens.len());
    for (index, &token) in case.tokens.iter().enumerate() {
        let entry = case.entries[index].then(|| token_entry(token));
        let (visible, matched) = holdback.push(token, entry);
        steps.push(Step {
            matched,
            visible: visible
                .into_iter()
                .map(|(id, row)| (id, row_bits(row, id)))
                .collect(),
        });
    }
    let finish = holdback
        .finish()
        .into_iter()
        .map(|(id, row)| (id, row_bits(row, id)))
        .collect();
    (steps, finish)
}

fn encode_stops(stops: &[Vec<u32>]) -> String {
    stops
        .iter()
        .map(|sequence| {
            let ids: Vec<String> = sequence.iter().map(u32::to_string).collect();
            format!("{}:{}", sequence.len(), ids.join(","))
        })
        .collect::<Vec<_>>()
        .join(";")
}

fn decode_stops(field: &str) -> Vec<Vec<u32>> {
    if field.is_empty() {
        return Vec::new();
    }
    field
        .split(';')
        .map(|part| {
            let (length, ids) = part.split_once(':').expect("stop length");
            let length: usize = length.parse().expect("stop length number");
            let sequence: Vec<u32> = if ids.is_empty() {
                Vec::new()
            } else {
                ids.split(',')
                    .map(|id| id.parse().expect("stop id"))
                    .collect()
            };
            assert_eq!(sequence.len(), length, "declared stop length");
            sequence
        })
        .collect()
}

fn encode_ids(tokens: &[u32]) -> String {
    tokens
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn decode_ids(field: &str) -> Vec<u32> {
    if field.is_empty() {
        Vec::new()
    } else {
        field
            .split(',')
            .map(|id| id.parse().expect("token id"))
            .collect()
    }
}

fn encode_visible(visible: &[(u32, bool)]) -> String {
    if visible.is_empty() {
        "-".to_string()
    } else {
        visible
            .iter()
            .map(|(id, row)| format!("{id}:{}", u8::from(*row)))
            .collect::<Vec<_>>()
            .join(",")
    }
}

fn decode_visible(field: &str) -> Vec<(u32, bool)> {
    if field == "-" {
        return Vec::new();
    }
    field
        .split(',')
        .map(|item| {
            let (id, row) = item.split_once(':').expect("visible entry");
            (
                id.parse().expect("visible id"),
                match row {
                    "0" => false,
                    "1" => true,
                    other => panic!("entry bit {other}"),
                },
            )
        })
        .collect()
}

fn encode_steps(steps: &[Step]) -> String {
    steps
        .iter()
        .map(|step| {
            format!(
                "{}|{}",
                u8::from(step.matched),
                encode_visible(&step.visible)
            )
        })
        .collect::<Vec<_>>()
        .join(";")
}

fn decode_steps(field: &str) -> Vec<Step> {
    if field.is_empty() {
        return Vec::new();
    }
    field
        .split(';')
        .map(|step| {
            let (matched, visible) = step.split_once('|').expect("step");
            Step {
                matched: match matched {
                    "0" => false,
                    "1" => true,
                    other => panic!("matched bit {other}"),
                },
                visible: decode_visible(visible),
            }
        })
        .collect()
}

fn encode_record(case: &Case, steps: &[Step], finish: &[(u32, bool)]) -> String {
    [
        encode_stops(&case.stops),
        encode_ids(&case.tokens),
        case.entries
            .iter()
            .map(|bit| u8::from(*bit).to_string())
            .collect(),
        encode_steps(steps),
        encode_visible(finish),
    ]
    .join("\t")
}

/// Data lines of a corpus, with their 1-based file line number.
fn corpus_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.lines()
        .enumerate()
        .map(|(index, line)| (index + 1, line))
        .filter(|(_, line)| !line.is_empty() && !line.starts_with('#'))
}

fn recorded_cases(text: &str) -> Vec<(usize, Case, Vec<Step>, Vec<(u32, bool)>)> {
    corpus_lines(text)
        .map(|(line, text)| {
            let fields: Vec<&str> = text.split('\t').collect();
            assert_eq!(fields.len(), 5, "corpus line {line}");
            let tokens = decode_ids(fields[1]);
            let entries: Vec<bool> = fields[2]
                .chars()
                .map(|bit| match bit {
                    '0' => false,
                    '1' => true,
                    other => panic!("corpus line {line}: mask {other}"),
                })
                .collect();
            assert_eq!(entries.len(), tokens.len(), "corpus line {line}: mask");
            (
                line,
                Case {
                    stops: decode_stops(fields[0]),
                    tokens,
                    entries,
                },
                decode_steps(fields[3]),
                decode_visible(fields[4]),
            )
        })
        .collect()
}

fn fnv1a(bytes: &[u8], mut hash: u64) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// A deterministic pseudo-random stream for the grid.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }

    fn below(&mut self, bound: u32) -> u32 {
        self.next() % bound
    }
}

fn all_streams(alphabet: u32, max_len: usize) -> Vec<Vec<u32>> {
    let mut out = vec![Vec::new()];
    let mut level = vec![Vec::new()];
    for _ in 0..max_len {
        let mut next = Vec::new();
        for prefix in &level {
            for id in 1..=alphabet {
                let mut stream = prefix.clone();
                stream.push(id);
                next.push(stream);
            }
        }
        out.extend(next.iter().cloned());
        level = next;
    }
    out
}

/// Every stop-set shape that the wire admits, crossed with every short stream
/// over three ids and a few longer streams.
fn covering_cases() -> Vec<Case> {
    let stops: Vec<Vec<Vec<u32>>> = vec![
        vec![],
        vec![vec![]],
        vec![vec![1]],
        vec![vec![1, 2]],
        vec![vec![1, 2], vec![2, 3]],
        vec![vec![1, 2, 3], vec![1, 2]],
        vec![vec![7, 7]],
        vec![vec![1], vec![1]],
        vec![vec![1, 2], vec![1, 2, 3], vec![2, 3], vec![3]],
        vec![vec![1, 2, 3, 4], vec![4]],
        vec![vec![], vec![2]],
        vec![vec![9, 9, 9, 9], vec![9]],
    ];
    let mut streams = all_streams(3, 3);
    let mut lcg = Lcg(0x9e37_79b9_7f4a_7c15);
    for _ in 0..6 {
        let length = 4 + lcg.below(4) as usize;
        streams.push((0..length).map(|_| 1 + lcg.below(3)).collect::<Vec<u32>>());
    }
    let mut cases = Vec::new();
    for (set, sequences) in stops.into_iter().enumerate() {
        for (index, tokens) in streams.iter().enumerate() {
            cases.push(Case {
                stops: sequences.clone(),
                tokens: tokens.clone(),
                entries: (0..tokens.len())
                    .map(|position| (position + set + index) % 4 != 1)
                    .collect(),
            });
        }
    }
    cases
}

fn holdback_grid(count: usize) -> Vec<Case> {
    let mut lcg = Lcg(0x243f_6a88_85a3_08d3);
    (0..count)
        .map(|_| {
            let stop_count = lcg.below(6) as usize;
            let stops = (0..stop_count)
                .map(|_| {
                    let length = lcg.below(6) as usize;
                    (0..length).map(|_| lcg.below(7)).collect()
                })
                .collect();
            let length = lcg.below(25) as usize;
            let tokens = (0..length).map(|_| lcg.below(7)).collect::<Vec<u32>>();
            let entries = (0..length).map(|_| lcg.below(3) == 0).collect();
            Case {
                stops,
                tokens,
                entries,
            }
        })
        .collect()
}

fn holdback_digest(cases: &[Case]) -> u64 {
    let mut hash = FNV_OFFSET;
    for case in cases {
        let (steps, finish) = run_holdback(case);
        hash = fnv1a(encode_record(case, &steps, &finish).as_bytes(), hash);
        hash = fnv1a(b"\n", hash);
    }
    hash
}

#[test]
fn the_recorded_holdback_corpus_is_reproduced() {
    let recorded = recorded_cases(HOLDBACK_CORPUS);
    assert!(
        recorded.len() >= 400,
        "corpus lost cases: {}",
        recorded.len()
    );
    for (line, case, steps, finish) in recorded {
        assert_eq!(
            run_holdback(&case),
            (steps, finish),
            "corpus line {line}: stops {:?}, tokens {:?}",
            case.stops,
            case.tokens
        );
    }
}

#[test]
fn the_holdback_grid_matches_the_recorded_digest() {
    assert_eq!(holdback_grid(4_096).len(), 4_096);
    assert_eq!(holdback_digest(&holdback_grid(4_096)), HOLDBACK_GRID_DIGEST);
}

fn longest_stop_suffix(stops: &[Vec<u32>], pending: &[u32]) -> Option<usize> {
    stops
        .iter()
        .filter(|sequence| !sequence.is_empty() && pending.ends_with(sequence))
        .map(Vec::len)
        .max()
}

fn longest_held_suffix(stops: &[Vec<u32>], pending: &[u32]) -> usize {
    stops
        .iter()
        .flat_map(|sequence| {
            (1..sequence.len())
                .rev()
                .filter(|length| pending.ends_with(&sequence[..*length]))
                .take(1)
        })
        .max()
        .unwrap_or(0)
}

fn contains_stop(stops: &[Vec<u32>], tokens: &[u32]) -> bool {
    stops.iter().any(|sequence| {
        !sequence.is_empty() && tokens.windows(sequence.len()).any(|w| w == sequence)
    })
}

/// The rule itself: a token is published only once no stop can still end at
/// it, the waiting suffix is exactly the longest suffix that could still start
/// a stop, and a completed stop drops only its own ids. A real generation loop
/// stops pushing at the match, so the check does too.
#[test]
fn the_release_rule_holds_on_every_case() {
    for case in holdback_grid(512).into_iter().chain(covering_cases()) {
        let mut holdback = TokenHoldback::new(&case.stops);
        let mut pending: Vec<u32> = Vec::new();
        let mut released: Vec<u32> = Vec::new();
        let mut stopped = false;
        for (index, &token) in case.tokens.iter().enumerate() {
            let (visible, matched) = holdback.push(token, None);
            let visible: Vec<u32> = visible.into_iter().map(|(id, _)| id).collect();
            pending.push(token);
            let full = longest_stop_suffix(&case.stops, &pending);
            assert_eq!(
                matched,
                full.is_some(),
                "stops {:?}, pending {:?}",
                case.stops,
                pending
            );
            if let Some(length) = full {
                let keep = pending.len() - length;
                assert_eq!(visible, pending[..keep], "match releases the prefix");
                assert!(holdback.held.is_empty(), "a match drops its ids");
                assert!(holdback.entries.is_empty());
                assert_eq!(
                    released.len() + keep + length,
                    index + 1,
                    "published prefix and dropped stop cover every consumed token"
                );
                pending.clear();
                stopped = true;
                break;
            }
            let retain = longest_held_suffix(&case.stops, &pending);
            let keep = pending.len() - retain;
            assert_eq!(
                visible,
                pending[..keep],
                "only what cannot start a stop is released"
            );
            released.extend_from_slice(&pending[..keep]);
            pending.drain(..keep);
            assert_eq!(holdback.held, pending, "the waiting suffix is the longest");
            assert_eq!(holdback.entries.len(), pending.len());
            assert!(
                !contains_stop(&case.stops, &released),
                "released tokens contain a stop: {released:?} for {:?}",
                case.stops
            );
        }
        let finish: Vec<u32> = holdback.finish().into_iter().map(|(id, _)| id).collect();
        assert_eq!(finish, pending, "finish releases the unmatched suffix");
        if !stopped {
            released.extend(finish);
            assert_eq!(
                released, case.tokens,
                "every unmatched token becomes content"
            );
        }
    }
}

#[derive(Clone, Debug)]
struct ExtendCase {
    stops: Vec<Vec<u32>>,
    tokens: Vec<u32>,
    eos: Vec<u32>,
    ignore_eos: bool,
    min_tokens: usize,
    generated: usize,
}

#[derive(Debug, PartialEq, Eq)]
struct ExtendResult {
    ended: bool,
    sampled: usize,
    suppressed: usize,
    out: Vec<u32>,
    finish: Vec<u32>,
}

fn run_extend(case: &ExtendCase) -> ExtendResult {
    let mut holdback = TokenHoldback::new(&case.stops);
    let mut out = Vec::new();
    let (ended, sampled, suppressed) = extend_answer_with(
        &mut out,
        &case.tokens,
        &case.eos,
        &mut holdback,
        EosPolicy::new(case.ignore_eos, case.min_tokens),
        case.generated,
    );
    ExtendResult {
        ended,
        sampled,
        suppressed,
        out,
        finish: holdback.finish().into_iter().map(|(id, _)| id).collect(),
    }
}

fn encode_extend(case: &ExtendCase, result: &ExtendResult) -> String {
    [
        encode_stops(&case.stops),
        encode_ids(&case.tokens),
        encode_ids(&case.eos),
        format!(
            "{}:{}:{}",
            u8::from(case.ignore_eos),
            case.min_tokens,
            case.generated
        ),
        format!(
            "{},{},{}",
            u8::from(result.ended),
            result.sampled,
            result.suppressed
        ),
        encode_ids(&result.out),
        encode_ids(&result.finish),
    ]
    .join("\t")
}

fn recorded_extend_cases(text: &str) -> Vec<(usize, ExtendCase, ExtendResult)> {
    corpus_lines(text)
        .map(|(line, text)| {
            let fields: Vec<&str> = text.split('\t').collect();
            assert_eq!(fields.len(), 7, "extend corpus line {line}");
            let flags: Vec<&str> = fields[3].split(':').collect();
            assert_eq!(flags.len(), 3, "extend corpus line {line}: flags");
            let outcome: Vec<usize> = fields[4]
                .split(',')
                .map(|value| value.parse().expect("extend outcome"))
                .collect();
            assert_eq!(outcome.len(), 3, "extend corpus line {line}: outcome");
            (
                line,
                ExtendCase {
                    stops: decode_stops(fields[0]),
                    tokens: decode_ids(fields[1]),
                    eos: decode_ids(fields[2]),
                    ignore_eos: match flags[0] {
                        "0" => false,
                        "1" => true,
                        other => panic!("extend corpus line {line}: ignore {other}"),
                    },
                    min_tokens: flags[1].parse().expect("min_tokens"),
                    generated: flags[2].parse().expect("generated"),
                },
                ExtendResult {
                    ended: outcome[0] != 0,
                    sampled: outcome[1],
                    suppressed: outcome[2],
                    out: decode_ids(fields[5]),
                    finish: decode_ids(fields[6]),
                },
            )
        })
        .collect()
}

fn extend_grid(count: usize) -> Vec<ExtendCase> {
    let mut lcg = Lcg(0x1319_8a2e_0370_7344);
    (0..count)
        .map(|_| ExtendCase {
            stops: (0..lcg.below(4))
                .map(|_| (0..lcg.below(4)).map(|_| lcg.below(6)).collect())
                .collect(),
            tokens: (0..lcg.below(16)).map(|_| lcg.below(6)).collect(),
            eos: (0..lcg.below(2)).map(|_| lcg.below(6)).collect(),
            ignore_eos: lcg.below(2) == 0,
            min_tokens: lcg.below(4) as usize,
            generated: lcg.below(5) as usize,
        })
        .collect()
}

fn extend_digest(cases: &[ExtendCase]) -> u64 {
    let mut hash = FNV_OFFSET;
    for case in cases {
        hash = fnv1a(encode_extend(case, &run_extend(case)).as_bytes(), hash);
        hash = fnv1a(b"\n", hash);
    }
    hash
}

#[test]
fn the_recorded_extend_corpus_is_reproduced() {
    let recorded = recorded_extend_cases(EXTEND_CORPUS);
    assert!(recorded.len() >= 60, "extend corpus lost cases");
    for (line, case, expected) in recorded {
        assert_eq!(run_extend(&case), expected, "extend corpus line {line}");
    }
}

#[test]
fn the_extend_grid_matches_the_recorded_digest() {
    assert_eq!(extend_digest(&extend_grid(1_024)), EXTEND_GRID_DIGEST);
}

#[test]
fn empty_holdback_allocates_nothing_and_push_into_matches_push_across_grid() {
    let mut empty = TokenHoldback::new(&[]);
    assert!(!empty.enabled());
    assert_eq!(empty.held.capacity(), 0);
    assert_eq!(empty.entries.capacity(), 0);
    let mut out = Vec::new();
    assert!(!empty.push_into(42, None, &mut out, None));
    assert_eq!(out, vec![42]);
    assert_eq!(empty.finish_into(&mut out, None), 0);

    for case in holdback_grid(512).into_iter().chain(covering_cases()) {
        let mut hb_ref = TokenHoldback::new(&case.stops);
        let mut hb_direct = TokenHoldback::new(&case.stops);
        let mut ref_out = Vec::new();
        let mut ref_rows = Vec::new();
        let mut dir_out = Vec::new();
        let mut dir_rows = Vec::new();

        for (i, &token) in case.tokens.iter().enumerate() {
            let entry = (i % 3 != 0).then(|| TokenLogprob {
                token,
                logprob: -0.25,
                top: Vec::new(),
            });
            let (vis, hit_ref) = hb_ref.push(token, entry.clone());
            append_answer_tokens(&mut ref_out, Some(&mut ref_rows), vis);
            let hit_dir = hb_direct.push_into(token, entry, &mut dir_out, Some(&mut dir_rows));
            assert_eq!(hit_dir, hit_ref);
            assert_eq!(dir_out, ref_out);
            assert_eq!(dir_rows.len(), ref_rows.len());
            assert_eq!(hb_direct.held, hb_ref.held);
            assert_eq!(hb_direct.entries.len(), hb_ref.entries.len());
        }

        let rem = hb_ref.finish();
        let rem_len = rem.len();
        append_answer_tokens(&mut ref_out, Some(&mut ref_rows), rem);
        let released = hb_direct.finish_into(&mut dir_out, Some(&mut dir_rows));
        assert_eq!(released, rem_len);
        assert_eq!(dir_out, ref_out);
        assert_eq!(dir_rows.len(), ref_rows.len());
        assert!(hb_direct.held.is_empty());
        assert!(hb_direct.entries.is_empty());
    }
}
