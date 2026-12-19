//! #998 "carry the reply forward": how much of a turn's generated reply the
//! next turn's re-render reproduces, by first-divergence class.
//!
//! A next turn's prompt N is the previous prompt P plus the reply the model
//! generated for P — re-rendered by the template from the client's history —
//! plus the new messages. Decode already computed the reply's KV, but an
//! exact-key decode-end checkpoint (hyperflare's `retire`, #1032's terminal
//! row) only hits when the re-render's tokens equal the generated ones.
//!
//! The generated stream G is reconstructed with the production renderer
//! itself: the reply re-rendered with the two known recording-side
//! normalisations inverted is byte-identical to what the model emitted —
//! reasoning, `</think>`, the text before the calls separator, the DSML calls
//! block, EOS. The normalisations invert what the client did: Ember's
//! `NativeParser` keeps the model's `"\n\n"` before the DSML marker in
//! `content` while the encoder writes it again, and omp replaces
//! whitespace-only content with `"."` when tool calls exist (content `"."`
//! with calls means the model emitted no text, just the separator). The
//! recorded `completion_tokens` cross-checks the token count on unscrubbed
//! replies; the ids are the canonical BPE of the re-render.
//!
//! `cargo test -p ember-cli reply_divergence -- --ignored --nocapture` prints
//! the tables; `EMBER_DIVERGENCE_REPORT=<path>` also writes them there.

use super::*;
use crate::serve::agent_conformance::trace_serving_at_dsv41;
use serde_json::{json, Value};
use std::path::PathBuf;

/// The page size only names the fixture's pool; nothing is admitted here.
const PAGE: usize = 128;

/// The variable naming a file the printed report is also written to.
const REPORT_ENV: &str = "EMBER_DIVERGENCE_REPORT";

/// Replacements `build_traces.py`'s scrubber leaves in recorded strings; a
/// reply carrying one no longer byte-matches what the model emitted.
const SCRUB_MARKERS: [&str; 12] = [
    "<scratch",
    "<workspace",
    "<cell-work",
    "<home",
    "<host",
    "<secret",
    "<private-ip",
    "<private-key",
    "<tailnet",
    "<models",
    "<srv",
    "<redacted",
];

/// The segment G first differs from the re-render in, by index.
const CAUSES: [&str; 8] = [
    "inside reasoning",
    "at the </think> framing",
    "omp's \".\" placeholder",
    "content text",
    "separator before DSML (doubled \\n\\n)",
    "tool-call re-serialisation",
    "EOS / end-of-turn marker",
    "no difference",
];
const REASONING: usize = 0;
const THINK_FRAMING: usize = 1;
const DOT_PLACEHOLDER: usize = 2;
const CONTENT_TEXT: usize = 3;
const SEPARATOR: usize = 4;
const TOOL_CALLS: usize = 5;
const EOS_MARKER: usize = 6;
const EXACT: usize = 7;

/// `d` as a share of `|G|`: 0, (0,25%], (25,50%], (50,75%], (75,100%),
/// 100%-EOS, exact (incl. EOS).
const BUCKETS: [&str; 7] = [
    "0",
    "(0,25%]",
    "(25,50%]",
    "(50,75%]",
    "(75,100%)",
    "100%-EOS",
    "exact (incl. EOS)",
];

/// One recorded turn: the merged request body plus the usage the trace kept.
pub(super) struct TraceTurn {
    pub(super) body: Value,
    pub(super) completion_tokens: Option<u64>,
    pub(super) prompt_tokens: Option<u64>,
    pub(super) cached_tokens: Option<u64>,
    pub(super) finish_reason: String,
}

fn traces_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tools/agent-replay/traces")
}

/// The `real-*` trace ids, in `index.json` order.
fn real_trace_ids() -> Vec<String> {
    let path = traces_dir().join("index.json");
    let index: Value = serde_json::from_str(
        &std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path:?}: {error}")),
    )
    .unwrap_or_else(|error| panic!("parse {path:?}: {error}"));
    index["traces"]
        .as_array()
        .expect("index.json: traces")
        .iter()
        .filter_map(|entry| entry["id"].as_str())
        .filter(|id| id.starts_with("real-"))
        .map(str::to_owned)
        .collect()
}

/// One trace's turns merged the way `trace_bodies` merges them, keeping the
/// recorded usage the replay drops.
pub(super) fn read_turns(id: &str) -> Vec<TraceTurn> {
    let path = traces_dir().join(format!("{id}.json.gz"));
    let file = std::fs::File::open(&path).unwrap_or_else(|error| panic!("open: {error}"));
    let trace: Value = serde_json::from_reader(flate2::read::GzDecoder::new(file))
        .unwrap_or_else(|error| panic!("parse: {error}"));
    let shared = trace["request"].as_object().expect("request").clone();
    trace["turns"]
        .as_array()
        .expect("turns")
        .iter()
        .map(|turn| {
            let mut body = serde_json::Map::new();
            body.insert("model".into(), json!("deepseek-flash"));
            body.insert("messages".into(), turn["messages"].clone());
            body.insert("max_tokens".into(), turn["max_tokens"].clone());
            body.insert("stream".into(), json!(false));
            for (key, value) in &shared {
                body.insert(key.clone(), value.clone());
            }
            TraceTurn {
                body: Value::Object(body),
                completion_tokens: turn["recorded"]["completion_tokens"].as_u64(),
                prompt_tokens: turn["recorded"]["prompt_tokens"].as_u64(),
                cached_tokens: turn["recorded"]["cached_tokens"].as_u64(),
                finish_reason: turn["recorded"]["finish_reason"]
                    .as_str()
                    .unwrap_or("?")
                    .to_owned(),
            }
        })
        .collect()
}

/// The prompt ids of one recorded body, through the production gate.
pub(super) fn turn_ids(serving: &Serving, id: &str, turn: usize, body: &Value) -> Vec<u32> {
    let input = chat_input(
        serving,
        serving.tokenizer.as_ref(),
        body,
        "/v1/chat/completions",
    )
    .unwrap_or_else(|error| panic!("{id} turn {turn}: the recorded turn admits: {error:#}"));
    std::sync::Arc::unwrap_or_clone(input.ids)
}

fn common_prefix(left: &[u32], right: &[u32]) -> usize {
    left.iter().zip(right).take_while(|(a, b)| a == b).count()
}

fn first_difference(left: &[u32], right: &[u32]) -> Option<usize> {
    left.iter().zip(right).position(|(a, b)| a != b)
}

/// The reply `content` a recording-side normalisation would have kept.
/// `ParserDrop` strips the separator Ember's parser keeps in `content`
/// (hyperflare's parser drops it); `PlaceholderEmpty` also renders omp's
/// `"."` placeholder as empty (`requiresAssistantContentForToolCalls: false`).
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Normalisation {
    AsRecorded,
    ParserDrop,
    PlaceholderEmpty,
}

pub(super) fn normalised_content(content: &str, has_calls: bool, rule: Normalisation) -> String {
    if rule == Normalisation::AsRecorded {
        return content.to_owned();
    }
    if has_calls && content == "." {
        return if rule == Normalisation::PlaceholderEmpty {
            String::new()
        } else {
            ".".into()
        };
    }
    content.strip_suffix("\n\n").unwrap_or(content).to_owned()
}

/// A copy of `body` whose reply message at `at` carries `content`.
fn body_with_content(body: &Value, at: usize, content: &str) -> Value {
    let mut body = body.clone();
    body["messages"][at]["content"] = json!(content);
    body
}

/// The marker ids the reply's segments are framed with: `</think>`, the
/// message-end marker and `｜DSML｜`.
pub(super) fn markers(tokenizer: &ember_core::Tokenizer) -> (u32, u32, u32) {
    let find = |spelling: &str| {
        tokenizer
            .added_tokens()
            .iter()
            .find(|token| token.content == spelling)
            .unwrap_or_else(|| panic!("the tokenizer carries {spelling}"))
            .id
    };
    (
        find("</think>"),
        find(ember_core::dsml::BUILTIN_MESSAGE_END_MARKER),
        find("｜DSML｜"),
    )
}

fn classify(
    d: usize,
    g_len: usize,
    think_close_at: usize,
    content_end: usize,
    dsml_at: usize,
    placeholder: bool,
) -> usize {
    if d >= g_len {
        EXACT
    } else if d + 1 == g_len {
        EOS_MARKER
    } else if d < think_close_at {
        REASONING
    } else if d == think_close_at {
        THINK_FRAMING
    } else if placeholder && d < dsml_at {
        // G carries no content tokens: the re-render's "." (and the separator
        // it displaced) is where the streams part.
        DOT_PLACEHOLDER
    } else if d < content_end {
        CONTENT_TEXT
    } else if d < dsml_at {
        SEPARATOR
    } else {
        TOOL_CALLS
    }
}

/// The BUCKETS index of `d` as a share of `|G|`.
fn bucket(d: usize, g_len: usize) -> usize {
    if d >= g_len {
        6
    } else if d + 1 == g_len {
        5
    } else if d == 0 {
        0
    } else if d * 4 <= g_len {
        1
    } else if d * 2 <= g_len {
        2
    } else if d * 4 <= g_len * 3 {
        3
    } else {
        4
    }
}

/// One reply's divergence facts.
struct Reply {
    /// Tokens the model generated, EOS included.
    g_len: usize,
    /// LCP of G with the reply's re-render in the next prompt, as recorded
    /// and under the two normalisations.
    d: usize,
    d_a: usize,
    d_b: usize,
    /// Token index one past `</think>`, the deepest content-text cut and the
    /// first `｜DSML｜` marker's index.
    think_end: usize,
    content_end: usize,
    dsml_at: usize,
    /// `|N| - |P|`: the next turn's new tokens.
    new_tokens: usize,
    completion: Option<u64>,
    scrubbed: bool,
    /// The CAUSES index of the first difference.
    cause: usize,
}

/// Everything the scan found.
struct Scan {
    pairs: usize,
    /// Next turns whose new messages open with no assistant reply.
    no_reply: usize,
    /// (trace, turn, first differing token) where `N[..|P|] != P`.
    broken_prefixes: Vec<(String, usize, usize)>,
    replies: Vec<Reply>,
    count_matches: usize,
    /// (trace, turn, recorded, |G|-1) for unscrubbed count mismatches.
    count_mismatches: Vec<(String, usize, u64, usize)>,
}

fn scrubbed(reply: &Value) -> bool {
    let text = serde_json::to_string(reply).unwrap_or_default();
    SCRUB_MARKERS.iter().any(|marker| text.contains(marker))
}

/// Reconstruct every reply of `ids`' traces and measure its divergence.
fn scan(serving: &Serving, ids: &[String]) -> Scan {
    let (think_close, eos, dsml) = markers(serving.tokenizer.as_ref());
    let tokenizer = serving.tokenizer.as_ref();
    let mut scan = Scan {
        pairs: 0,
        no_reply: 0,
        broken_prefixes: Vec::new(),
        replies: Vec::new(),
        count_matches: 0,
        count_mismatches: Vec::new(),
    };
    for id in ids {
        let turns = read_turns(id);
        let prompts: Vec<Vec<u32>> = turns
            .iter()
            .enumerate()
            .map(|(turn, record)| turn_ids(serving, id, turn, &record.body))
            .collect();
        for i in 0..turns.len() - 1 {
            scan.pairs += 1;
            let prev = turns[i].body["messages"].as_array().expect("messages");
            let next = turns[i + 1].body["messages"].as_array().expect("messages");
            if next.len() <= prev.len() || next[prev.len()]["role"] != "assistant" {
                scan.no_reply += 1;
                continue;
            }
            let at = prev.len();
            assert!(
                next[..at] == prev[..],
                "{id} turn {i}: the next turn extends the history"
            );
            let reply = &next[at];
            let p = &prompts[i];
            let n = &prompts[i + 1];
            assert!(
                n.len() >= p.len(),
                "{id} turn {i}: the next prompt is shorter"
            );
            if let Some(diff) = first_difference(&n[..p.len()], p) {
                scan.broken_prefixes.push((id.clone(), i, diff));
                continue;
            }
            let content = reply["content"].as_str().unwrap_or("");
            let has_calls = reply["tool_calls"]
                .as_array()
                .is_some_and(|c| !c.is_empty());
            let placeholder = has_calls && content == ".";
            let rule = if placeholder {
                Normalisation::PlaceholderEmpty
            } else {
                Normalisation::ParserDrop
            };
            // G: the conversation truncated right after the reply, with the
            // normalised content. Its render is P's render, then the reply
            // the model emitted, then P's generation tail again.
            let mut truncated = turns[i + 1].body.clone();
            truncated["messages"] = json!(&next[..=at]);
            truncated["messages"][at]["content"] =
                json!(normalised_content(content, has_calls, rule));
            let g_full = turn_ids(serving, id, i + 1, &truncated);
            assert_eq!(
                &g_full[..p.len() - 2],
                &p[..p.len() - 2],
                "{id} turn {i}: keeps P"
            );
            assert_eq!(
                &g_full[g_full.len() - 2..],
                &p[p.len() - 2..],
                "{id} turn {i}: tail"
            );
            let g = &g_full[p.len()..g_full.len() - 2];
            assert_eq!(g.last(), Some(&eos), "{id} turn {i}: G ends in EOS");
            let think_close_at = g
                .iter()
                .position(|&token| token == think_close)
                .unwrap_or_else(|| panic!("{id} turn {i}: G closes its think block"));
            // The run between </think> and the DSML marker is the content
            // text, the model's "\n\n" separator and the marker's "<"; count
            // whole tokens that stay inside the content bytes. The
            // pre-tokenizer merges trailing punctuation into the separator
            // piece, so a straddling token ends the content.
            let content_bytes = normalised_content(content, has_calls, rule).len();
            let mut seen = 0usize;
            let mut content_end = think_close_at + 1;
            let mut dsml_at = g.len() - 1;
            for (offset, &token) in g[think_close_at + 1..].iter().enumerate() {
                if token == dsml {
                    dsml_at = think_close_at + 1 + offset;
                    break;
                }
                seen += tokenizer.token_bytes(token).map_or(0, |bytes| bytes.len());
                if seen <= content_bytes {
                    content_end = think_close_at + 2 + offset;
                }
            }
            let d = common_prefix(g, &n[p.len()..]);
            let variant = |rule| {
                turn_ids(
                    serving,
                    id,
                    i + 1,
                    &body_with_content(
                        &turns[i + 1].body,
                        at,
                        &normalised_content(content, has_calls, rule),
                    ),
                )
            };
            let n_a = variant(Normalisation::ParserDrop);
            let n_b = variant(Normalisation::PlaceholderEmpty);
            assert!(
                &n_a[..p.len()] == p.as_slice() && &n_b[..p.len()] == p.as_slice(),
                "{id} turn {i}: the normalised renders keep the prompt"
            );
            let record = Reply {
                g_len: g.len(),
                d,
                d_a: common_prefix(g, &n_a[p.len()..]),
                d_b: common_prefix(g, &n_b[p.len()..]),
                think_end: think_close_at + 1,
                content_end,
                dsml_at,
                new_tokens: n.len() - p.len(),
                completion: turns[i].completion_tokens,
                scrubbed: scrubbed(reply),
                cause: classify(
                    d,
                    g.len(),
                    think_close_at,
                    content_end,
                    dsml_at,
                    placeholder,
                ),
            };
            if !record.scrubbed {
                if record.completion == Some((record.g_len - 1) as u64) {
                    scan.count_matches += 1;
                } else if let Some(recorded) = record.completion {
                    scan.count_mismatches
                        .push((id.clone(), i, recorded, record.g_len - 1));
                }
            }
            scan.replies.push(record);
        }
    }
    scan
}

// ---------------------------------------------------------------------------
// The report.
// ---------------------------------------------------------------------------

fn s(value: impl std::fmt::Display) -> String {
    value.to_string()
}

fn row(out: &mut String, cells: &[String]) {
    let line = cells.join(" | ");
    println!("| {line} |");
    out.push_str(&format!("| {line} |\n"));
}

fn note(out: &mut String, text: &str) {
    println!("{text}");
    out.push_str(&format!("{text}\n"));
}

fn heading(out: &mut String, text: &str) {
    note(out, &format!("\n### {text}\n"));
}

/// The deepest cut point at or before `d`: a restore may only resume where
/// the tokens actually match.
fn deepest_cut(cuts: &[usize], d: usize) -> usize {
    cuts.iter()
        .copied()
        .filter(|&cut| cut <= d)
        .max()
        .unwrap_or(0)
}

/// Print (and collect) the whole report.
fn report(out: &mut String, scan: &Scan) {
    let replies = &scan.replies;
    let count = replies.len();
    let sum = |select: fn(&Reply) -> usize| replies.iter().map(select).sum::<usize>();
    let total_g = sum(|reply| reply.g_len);
    let total_new = sum(|reply| reply.new_tokens);
    let scrubbed = replies.iter().filter(|reply| reply.scrubbed).count();
    let missing = replies
        .iter()
        .filter(|reply| reply.completion.is_none())
        .count();
    let share =
        |tokens: usize, base: usize| format!("{:.1}%", 100.0 * tokens as f64 / base.max(1) as f64);
    let percent = |tokens: usize| format!("{:.1}%", 100.0 * tokens as f64 / total_g.max(1) as f64);
    let mean = |total: usize| format!("{:.0}", total as f64 / count.max(1) as f64);
    let upto_eos =
        |select: fn(&Reply) -> usize| replies.iter().filter(|r| select(r) + 1 >= r.g_len).count();
    let exact =
        |select: fn(&Reply) -> usize| replies.iter().filter(|r| select(r) >= r.g_len).count();

    heading(out, "Prompt prefix (N[..|P|] == P)");
    row(
        out,
        &["pairs", "with a reply", "prefix exact", "broken"].map(s),
    );
    row(
        out,
        &[
            s(scan.pairs),
            s(scan.pairs - scan.no_reply),
            s(scan.pairs - scan.no_reply - scan.broken_prefixes.len()),
            s(scan.broken_prefixes.len()),
        ],
    );
    for (trace, turn, at) in &scan.broken_prefixes {
        note(
            out,
            &format!("- {trace} turn {turn}: first difference at token {at}"),
        );
    }

    heading(out, "Reconstruction vs recorded completion_tokens");
    row(
        out,
        &[
            "replies",
            "count match",
            "scrubbed",
            "no usage",
            "mismatch (scrubbed)",
            "mismatch (other)",
        ]
        .map(s),
    );
    row(
        out,
        &[
            s(count),
            s(scan.count_matches),
            s(scrubbed),
            s(missing),
            s(count - missing - scan.count_matches - scan.count_mismatches.len()),
            s(scan.count_mismatches.len()),
        ],
    );
    note(
        out,
        &format!(
            "match rate: {}/{} unscrubbed replies ({:.1}%) re-render to the recorded token \
         count; the rule is reasoning + `</think>` + content + `\"\\n\\n\"` + the DSML \
         calls block + EOS, with omp's `\".\"` read back as no text and Ember's kept \
         separator dropped (EOS not counted).",
            scan.count_matches,
            count - scrubbed - missing,
            100.0 * scan.count_matches as f64 / (count - scrubbed - missing).max(1) as f64,
        ),
    );
    for (trace, turn, recorded, built) in scan.count_mismatches.iter().take(30) {
        note(
            out,
            &format!("- {trace} turn {turn}: recorded {recorded}, reconstructed {built}"),
        );
    }

    heading(out, "First difference by class");
    row(
        out,
        &["class", "replies", "of which scrubbed", "Σd tokens"].map(s),
    );
    for (index, label) in CAUSES.iter().enumerate() {
        let class: Vec<&Reply> = replies
            .iter()
            .filter(|reply| reply.cause == index)
            .collect();
        row(
            out,
            &[
                s(label),
                s(class.len()),
                s(class.iter().filter(|reply| reply.scrubbed).count()),
                s(class.iter().map(|reply| reply.d).sum::<usize>()),
            ],
        );
    }
    row(
        out,
        &[s("total"), s(count), s(scrubbed), s(sum(|reply| reply.d))],
    );

    heading(out, "First difference as a share of |G|");
    row(out, &["d / |G|", "replies", "Σd tokens"].map(s));
    for (index, label) in BUCKETS.iter().enumerate() {
        let class: Vec<&Reply> = replies
            .iter()
            .filter(|reply| bucket(reply.d, reply.g_len) == index)
            .collect();
        row(
            out,
            &[
                s(label),
                s(class.len()),
                s(class.iter().map(|reply| reply.d).sum::<usize>()),
            ],
        );
    }

    heading(out, "Reply-token shares");
    row(out, &["measure", "tokens", "% of new", "% of reply"].map(s));
    let mut shares = |label: &str, tokens: usize, reply_share: bool| {
        row(
            out,
            &[
                s(label),
                s(tokens),
                share(tokens, total_new),
                if reply_share {
                    share(tokens, total_g)
                } else {
                    s("")
                },
            ],
        );
    };
    shares("next-turn new tokens (|N|-|P|)", total_new, false);
    shares("reply tokens |G| (EOS incl.)", total_g, false);
    shares("reusable |G|-1 (EOS never fed)", total_g - count, false);
    shares("token-LCP restore Σd", sum(|reply| reply.d), true);
    shares("Σd, parser drops separator", sum(|reply| reply.d_a), true);
    shares(
        "Σd, parser + \".\" rendered empty",
        sum(|reply| reply.d_b),
        true,
    );
    note(out, "");
    note(
        out,
        &format!(
            "whole reply re-renders exact (incl. EOS): {}/{count}; exact up to EOS (a terminal \
         row would hit): {}/{count}; under the parser fix alone: {}/{count}; under parser \
         fix + empty placeholder: {}/{count}.",
            exact(|reply| reply.d),
            upto_eos(|reply| reply.d),
            upto_eos(|reply| reply.d_a),
            upto_eos(|reply| reply.d_b),
        ),
    );

    heading(out, "Cut points");
    row(
        out,
        &["position in G", "mean tokens", "mean % of |G|"].map(s),
    );
    for (label, total) in [
        ("end of </think>", sum(|reply| reply.think_end)),
        (
            "content end before separator",
            sum(|reply| reply.content_end),
        ),
        ("first ｜DSML｜ marker", sum(|reply| reply.dsml_at)),
        ("decode end (|G|-1)", total_g - count),
    ] {
        row(out, &[s(label), mean(total), percent(total)]);
    }
    note(out, "");
    row(
        out,
        &[
            "cut set \\ restore depth",
            "today",
            "parser fix",
            "parser + placeholder",
        ]
        .map(s),
    );
    let cut_sets: [(&str, fn(&Reply) -> Vec<usize>); 3] = [
        ("{</think>}", |reply: &Reply| vec![reply.think_end]),
        ("{</think>, decode end}", |reply: &Reply| {
            vec![reply.think_end, reply.g_len - 1]
        }),
        ("{</think>, content end, decode end}", |reply: &Reply| {
            vec![reply.think_end, reply.content_end, reply.g_len - 1]
        }),
    ];
    for (label, cuts) in cut_sets {
        let mut cells = vec![s(label)];
        for select in [
            |reply: &Reply| reply.d,
            |reply: &Reply| reply.d_a,
            |reply: &Reply| reply.d_b,
        ] {
            let kept: usize = replies
                .iter()
                .map(|reply| deepest_cut(&cuts(reply), select(reply)))
                .sum();
            cells.push(format!("{kept} ({})", percent(kept)));
        }
        row(out, &cells);
    }
}

/// What the history-inferred stream cannot see.
fn note_caveats(out: &mut String) {
    println!();
    for line in [
        "Caveats:",
        "- The generated stream is inferred from the history the client re-sends, not from a \
         raw token log: ids are the canonical BPE of the re-render, and a sampled stream can \
         spell the same bytes with different merges.",
        "- Tool-call arguments and reasoning are whatever the client kept: re-serialised \
         arguments or edited reasoning diverge inside G even when the token count matches.",
        "- Scrubbed strings change both the bytes and the token counts, so their divergence \
         classes are lower bounds.",
        "- Every recorded reply in the pool ends with tool calls; replies answered without \
         calls, and `finish_reason: length` truncations, do not occur here.",
    ] {
        println!("{line}");
        out.push_str(&format!("{line}\n"));
    }
}

/// The report behind the #998 numbers: every real trace's replies, their
/// reconstruction match rate, and where the re-render first diverges.
#[test]
#[ignore = "report: renders every real trace turn four times"]
fn reply_divergence_by_class() {
    let (serving, _pool) = trace_serving_at_dsv41(PAGE);
    let ids = real_trace_ids();
    assert_eq!(
        ids.len(),
        82,
        "the committed trace pool is 82 real-* sessions"
    );
    let scan = scan(&serving, &ids);
    let mut out = String::from("# reply divergence by class (#998)\n");
    report(&mut out, &scan);
    note_caveats(&mut out);
    if let Some(path) = std::env::var_os(REPORT_ENV).map(PathBuf::from) {
        std::fs::write(&path, out).unwrap_or_else(|error| panic!("write {path:?}: {error}"));
        println!("\nwritten to {}", path.display());
    }
}

/// The reconstruction invariants the report relies on, on three committed
/// traces: the generated stream re-rendered through the normalisations
/// re-derives the prompt and its generation tail exactly, and its token
/// count matches the recorded usage on unscrubbed replies.
#[test]
fn reconstructed_stream_repeats_the_prompt_and_the_recorded_count() {
    let (serving, _pool) = trace_serving_at_dsv41(PAGE);
    let scan = scan(
        &serving,
        &[
            "real-01".to_string(),
            "real-03".to_string(),
            "real-05".to_string(),
        ],
    );
    assert!(
        !scan.replies.is_empty() && scan.broken_prefixes.is_empty(),
        "the sample traces carry replies and exact prompt prefixes"
    );
    let checked = scan
        .replies
        .iter()
        .filter(|reply| !reply.scrubbed && reply.completion.is_some())
        .count();
    assert!(checked > 0, "the sample traces carry unscrubbed replies");
    assert!(
        scan.count_mismatches.is_empty(),
        "every unscrubbed reply re-renders to its recorded usage: {:?}",
        scan.count_mismatches
    );
    assert_eq!(
        scan.count_matches, checked,
        "the reconstructed token count equals the recorded usage"
    );
}

/// Per-class re-prefill over the 82 `real-*` traces: the as-served split
/// (the recorded `cached_tokens`, a 128-token page boundary) and the
/// `--reply-continue` model (a decode-end row at P + G − 1 when the turn
/// holds render evidence and does not end at a spent budget).
///
/// The class boundaries are the reply's re-render, the role template that
/// follows it and the new messages, measured with the production tokenizer.
/// The trace pool's replies are canonical BPE, so the `tool-call frames`
/// class is zero here; the #1049 divergence report measures the pre-normaliser
/// placeholder/separator classes on the recorded bytes. `skipped row` counts
/// a whole reply whose previous turn is ineligible; `snapshot boundary`
/// counts a cache hit inside the previous prompt.
#[test]
#[ignore = "report: renders every real trace turn four times"]
fn reprefill_by_class() {
    use super::exact_continue_ladder::{trace_inputs, trace_reply_streams};
    let (mut serving, _pool) = trace_serving_at_dsv41(PAGE);
    serving.exact_resume = true;
    serving.exact_continue = true;
    serving.mtp = true;
    serving.reply_continue = true;
    declare_restore_graph(&mut serving);
    super::exact_resume::declare_resume_graph(&mut serving);

    #[derive(Default, Clone, Copy)]
    struct Class {
        pairs: usize,
        reply: usize,
        template: usize,
        new: usize,
        skipped: usize,
        boundary: usize,
    }
    let mut served = Class::default();
    let mut forward = Class::default();
    let mut recorded_prefilled = 0usize;
    let mut recorded_prompt = 0usize;
    let mut skips = std::collections::BTreeMap::<&'static str, usize>::new();
    let mut reply_total = 0usize;
    let mut reply_med = Vec::new();
    let mut served_reply_med = Vec::new();
    let ids = real_trace_ids();
    for id in &ids {
        let turns = read_turns(id);
        let inputs = trace_inputs(&serving, id);
        let prompts: Vec<_> = inputs.iter().map(|input| input.ids.clone()).collect();
        let ends: Vec<bool> = inputs.iter().map(|input| input.exact_end_ok).collect();
        let eos: Vec<bool> = inputs
            .iter()
            .map(|input| input.eos.ignore_eos || input.eos.min_tokens > 0)
            .collect();
        let replies = trace_reply_streams(&serving, &[id.as_str()], &[inputs], false);
        for i in 0..turns.len() - 1 {
            let Some(g) = &replies[0][i] else { continue };
            let p = &prompts[i];
            let n = &prompts[i + 1];
            // The first token the new messages own: the render with the first
            // new message's content emptied shares P + the reply + the role
            // template.
            let prev = turns[i].body["messages"].as_array().expect("messages");
            let next = turns[i + 1].body["messages"].as_array().expect("messages");
            let mut base = turns[i + 1].body.clone();
            base["messages"] = json!(&next[..=prev.len()]);
            let mut first = next[prev.len() + 1].clone();
            first["content"] = json!("");
            first["tool_calls"] = json!([]);
            base["messages"].as_array_mut().unwrap().push(first);
            let empty = turn_ids(&serving, id, i + 1, &base);
            let new_start = common_prefix(&empty, n).min(n.len());
            let old_end = p.len() + g.len();
            if new_start < old_end {
                continue;
            }
            reply_total += g.len();
            reply_med.push(g.len());

            // As served: the recorded cached boundary, mapped to the
            // canonical prompt. It is page-aligned on the served prompt.
            let cached = turns[i + 1].cached_tokens.unwrap_or(0) as usize;
            let cached = cached.min(n.len());
            let prompt_tail = p.len().saturating_sub(cached);
            let reply_tail = if cached <= p.len() {
                g.len()
            } else {
                g.len().saturating_sub(cached - p.len())
            };
            let template = new_start.saturating_sub(cached.max(old_end));
            let new = n.len().saturating_sub(new_start);
            served.pairs += 1;
            served.reply += reply_tail;
            served_reply_med.push(reply_tail);
            served.template += template;
            served.new += new;
            served.boundary += prompt_tail;
            recorded_prefilled += turns[i + 1]
                .prompt_tokens
                .unwrap_or(0)
                .saturating_sub(turns[i + 1].cached_tokens.unwrap_or(0))
                as usize;
            recorded_prompt += turns[i + 1].prompt_tokens.unwrap_or(0) as usize;

            // Reply-forward model: the row holds P + G − 1 when eligible.
            let reason = if !ends[i] {
                "no_render_evidence"
            } else if eos[i] {
                "eos_policy"
            } else if turns[i].finish_reason == "length" {
                "not_a_terminal_stop"
            } else {
                ""
            };
            let eligible = reason.is_empty();
            if !eligible {
                *skips.entry(reason).or_insert(0) += 1;
            }
            // The role template starts after the whole reply; an eligible
            // row restores every reply token but the terminal (which is part
            // of the template class), and an ineligible turn re-prefills the
            // whole reply (`skipped row`).
            let reply_end = p.len() + g.len();
            let template = new_start.saturating_sub(reply_end);
            let new = n.len().saturating_sub(new_start);
            forward.pairs += 1;
            forward.reply += 0;
            forward.template += template;
            forward.new += new;
            forward.skipped += if eligible { 0 } else { g.len() };
        }
    }
    let med = |mut values: Vec<usize>| {
        values.sort_unstable();
        values[values.len() / 2]
    };
    let share = |part: usize, all: usize| 100.0 * part as f64 / all.max(1) as f64;
    println!("\n### Per-class re-prefill, as served and under --reply-continue\n");
    println!("| arm | pairs | reply | template+EOS | new message | skipped row | snapshot boundary | total |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for (label, c) in [("as served", served), ("reply-forward", forward)] {
        println!(
            "| {label} | {} | {} | {} | {} | {} | {} | {} |",
            c.pairs,
            c.reply,
            c.template,
            c.new,
            c.skipped,
            c.boundary,
            c.reply + c.template + c.new + c.skipped + c.boundary
        );
    }
    println!(
        "\nreply tokens in the pool: {reply_total} (median {} per pair); as-served reply tail \
         median {}; recorded prompt tokens {recorded_prompt}, recorded prefilled {recorded_prefilled}",
        med(reply_med.clone()),
        med(served_reply_med.clone()),
    );
    let total_as = served.reply + served.template + served.new + served.boundary;
    println!(
        "\nas-served shares: reply {:.1} %, template {:.1} %, new {:.1} %, boundary {:.1} %",
        share(served.reply, total_as),
        share(served.template, total_as),
        share(served.new, total_as),
        share(served.boundary, total_as),
    );
    let total_fw =
        forward.reply + forward.template + forward.new + forward.skipped + forward.boundary;
    println!(
        "reply-forward shares: reply {:.1} %, template {:.1} %, new {:.1} %, skipped {:.1} %",
        share(forward.reply, total_fw),
        share(forward.template, total_fw),
        share(forward.new, total_fw),
        share(forward.skipped, total_fw),
    );
    println!("\nskip reasons over the pool: {skips:?}");
}
