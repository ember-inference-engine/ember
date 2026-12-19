//! CPU-only companion to tools/tool-frame/p8_certificate_replay.py. No traffic is logged.
use anyhow::{ensure, Context, Result};
use ember_core::tool_parser::{
    DraftMaskRows, DsmlMaskVocabulary, NativeParser, NativeToolFormat, ParserConfig,
};
use ember_core::Tokenizer;
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::io::{self, BufRead, BufWriter, Write};
use std::os::unix::fs::OpenOptionsExt;

const WORDS: usize = 4040;
const VOCAB: usize = WORDS * 32;
const PIN: &str = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b";

#[derive(Deserialize)]
struct Frame {
    committed: Vec<u32>,
    drafts: Vec<u32>,
    emitted: Vec<u32>,
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Input {
    Recorded { named: bool, frames: Vec<Frame> },
    Projection { named: bool, text: String },
}

fn named_parser() -> NativeParser {
    let mut c = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    c.declared_tools = Some(vec!["bash".into()]);
    c.selected_tool = Some("bash".into());
    c.require_call = true;
    c.starts_in_tool_calls = true;
    c.reject_duplicate_parameters = true;
    NativeParser::new(c)
}

fn bit(row: &[u32], id: u32) -> bool {
    row[id as usize / 32] & (1 << (id % 32)) != 0
}

// Ties go to the first segment, then its leftmost match, even at segment end.
fn predict<'a>(history: &[u32], segments: &'a [Vec<u32>; 2], depth: usize) -> &'a [u32] {
    if history.is_empty() || depth == 0 {
        return &[];
    }
    let mut best = 0;
    let mut hint: &[u32] = &[];
    for segment in segments {
        for end in 1..=segment.len() {
            let n = history
                .iter()
                .rev()
                .zip(segment[..end].iter().rev())
                .take_while(|(a, b)| a == b)
                .count();
            if n > best {
                best = n;
                hint = &segment[end..(end + depth).min(segment.len())];
            }
        }
    }
    hint
}

// All IDs (including the suffix after a veto) must be valid first. Row zero
// is exact without a prediction. By induction a matched token takes the same
// parser transition as the prepared path. At a veto the scalar oracle stops
// advancing, so later rows are neutral. An allowed divergence has no proof.
fn hint_result(hint: &[u32], rows: &[u32], drafts: &[u32]) -> Option<(usize, bool)> {
    for (p, id) in drafts.iter().enumerate() {
        if !bit(&rows[p * WORDS..], *id) {
            return Some((p + 1, true));
        }
        if hint.get(p) != Some(id) {
            return None;
        }
    }
    Some((drafts.len() + 1, false))
}

// Called only after validating every ID, including IDs beyond a veto.
// The serialized ticket describes one immutable hinted prefix, not the
// mutable parser used to prepare the next ticket.
fn suffix_stop_rows(
    mode: u32,
    ids: &[u32],
    plain: &[u32],
    neutral_safe: &[u32],
    stops: &[u32],
) -> Option<usize> {
    // Outside a frame an invisible special (including an allowed EOS) does
    // not advance the parser. Ordinary pieces cannot supply added markers;
    // still inspect every ID after EOS. Inside a value retain the byte bound.
    if mode == 1 {
        return ids.iter().all(|&id| bit(neutral_safe, id)).then_some(0);
    }
    if mode == 0 {
        return None;
    }
    for (i, &id) in ids.iter().enumerate() {
        if stops.contains(&id) {
            return Some(i + 1);
        }
        if !bit(plain, id) {
            return None;
        }
    }
    Some(ids.len() + 1)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let bytes = std::fs::read(args.next().context("expected signed tokenizer path")?)?;
    ensure!(
        hex::encode(Sha256::digest(&bytes)) == PIN,
        "wrong signed tokenizer digest"
    );
    let tok = Tokenizer::from_json(&bytes)?;
    let segments = [
        tok.encode(
            "<｜DSML｜ invoke name=\"bash\">\n<｜DSML｜ parameter name=\"command\" string=\"true\">",
        )?,
        tok.encode("</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>")?,
    ];
    let history_bound = segments.iter().map(Vec::len).max().unwrap();
    let stops = args.map(|s| s.parse()).collect::<Result<Vec<u32>, _>>()?;
    ensure!(
        tok.id_bound() <= VOCAB
            && stops.contains(
                &tok.special_id("<｜end▁of▁sentence｜>")
                    .context("missing EOS")?
            )
            && stops.iter().all(|&id| tok.token(id).is_some()),
        "invalid run layout EOS set or width"
    );
    let vocab = DsmlMaskVocabulary::new(&tok);
    let certificates = vocab.draft_mask_index();
    // Private opt-in interchange: never persist proposed IDs by default.
    let guard_path = std::env::var_os("P8_PRIVATE_GUARD_STREAM");
    let splice_path = std::env::var_os("P8_PRIVATE_SPLICE_STREAM");
    let splice_enabled = splice_path.is_some();
    let mut neutral_safe = Vec::new();
    if splice_enabled {
        neutral_safe.resize(tok.id_bound().div_ceil(32), 0u32);
        for id in 0..tok.id_space() {
            if tok.token(id).is_some() && !tok.is_visible_added(id) {
                neutral_safe[id as usize / 32] |= 1 << (id % 32);
            }
        }
    }
    ensure!(
        guard_path.is_none() || !splice_enabled,
        "P8_PRIVATE_GUARD_STREAM and P8_PRIVATE_SPLICE_STREAM are mutually exclusive"
    );
    let mut stream = guard_path
        .or(splice_path)
        .map(|p| {
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(p)
        })
        .transpose()?
        .map(BufWriter::new);
    if let Some(out) = &mut stream {
        out.write_all(if splice_enabled { b"P8G3" } else { b"P8G2" })?;
        for n in [tok.id_bound(), VOCAB, stops.len()] {
            out.write_all(&u32::try_from(n)?.to_le_bytes())?;
        }
        let n = tok.id_bound().div_ceil(32);
        for bits in [certificates.valid_ids(), certificates.plain_ids()] {
            for i in 0..n {
                out.write_all(&bits.get(i).copied().unwrap_or(0).to_le_bytes())?;
            }
        }
        for word in &neutral_safe {
            out.write_all(&word.to_le_bytes())?;
        }
        for id in &stops {
            out.write_all(&id.to_le_bytes())?;
        }
    }
    let mut digest = Sha256::new();
    let stop_row = splice_enabled.then(|| {
        let mut row = vec![0; WORDS];
        DraftMaskRows::StopsOnly(1).materialize(&mut row, WORDS, &stops);
        row
    });
    let mut candidate = vec![0; WORDS * 8];
    let mut template = vec![0; WORDS * 8];
    let mut expected = vec![0; WORDS];
    let mut wire = vec![0; WORDS * 4];
    for line in io::stdin().lock().lines() {
        let (named, frames) = match serde_json::from_str(&line?)? {
            Input::Recorded { named, frames } => (named, frames),
            Input::Projection { named, text } => {
                let ids = tok.encode(&text)?;
                let frames = (1..ids.len())
                    .step_by(8)
                    .map(|i| {
                        let window = &ids[i..(i + 8).min(ids.len())];
                        Frame {
                            committed: ids[i.saturating_sub(8)..i].to_vec(),
                            drafts: window[..window.len() - 1].to_vec(),
                            emitted: window.to_vec(),
                        }
                    })
                    .collect();
                (named, frames)
            }
        };
        ensure!(!frames.is_empty(), "empty request");
        let mut live = named.then(named_parser);
        let mut tail = Vec::new();
        let mut history = std::collections::VecDeque::with_capacity(history_bound);
        let (mut hint_exact, mut hint_veto, mut hint_miss, mut overlap) = (0, 0, 0, 0);
        let mut hint_words = 0;
        let (mut splice_hits, mut splice_added_hits) = (0usize, 0usize);
        let mut states = Vec::with_capacity(frames.len());
        let mut row_count = 0;
        // Include admission in the reader-oracle digest, not the certificate denominator.
        if let Some(parser) = &live {
            expected.fill(u32::MAX);
            vocab.write_mask(parser, &[], &stops, &mut expected);
            ensure!(
                stops.iter().all(|&id| !bit(&expected, id)),
                "named admission permits stop"
            );
            for (dst, word) in wire.chunks_exact_mut(4).zip(&expected) {
                dst.copy_from_slice(&word.to_le_bytes());
            }
            digest.update(&wire);
        }
        for frame in frames {
            let Frame {
                committed,
                drafts,
                emitted,
            } = frame;
            ensure!(
                drafts.len() <= 7 && emitted.len() <= drafts.len() + 1,
                "invalid round extent"
            );
            ensure!(
                committed
                    .iter()
                    .all(|&id| (id as usize) < VOCAB && tok.token(id).is_some()),
                "out-of-vocabulary or unassigned id"
            );
            if let Some(parser) = &mut live {
                for id in committed {
                    if history.len() == history_bound {
                        history.pop_front();
                    }
                    history.push_back(id);
                    ensure!(
                        vocab.advance_token(parser, &mut tail, id).is_ok(),
                        "committed named parser failed"
                    );
                }
            }
            let depth = drafts.len();
            let hint = predict(history.make_contiguous(), &segments, depth);
            let hint_rows = &mut template[..(hint.len() + 1) * WORDS];
            if let Some(parser) = &live {
                vocab
                    .write_draft_masks(parser, &tail, &stops, hint, hint_rows, WORDS)
                    .map_err(|_| anyhow::anyhow!("hint preparation failed"))?;
                hint_words += hint_rows.len();
            }
            // Issue all tickets from the committed prefix and the prepared hint,
            // before inspecting any proposed ID. A broken transition has no successor.
            let root = live.as_ref().and_then(|parser| {
                certificates.certify_draft_masks(parser, &tail, &stops, depth, VOCAB)
            });
            let successors = live.as_ref().filter(|_| splice_enabled).map(|parser| {
                let mut suffixes = [0u32; 7];
                if !hint.is_empty() {
                    let mut trial = parser.clone();
                    let mut trial_tail = tail.clone();
                    for (p, &id) in hint.iter().enumerate() {
                        if !bit(&hint_rows[p * WORDS..], id)
                            || vocab
                                .advance_token(&mut trial, &mut trial_tail, id)
                                .is_err()
                        {
                            break;
                        }
                        suffixes[p] = certificates
                            .certify_draft_masks(&trial, &trial_tail, &stops, depth - p - 1, VOCAB)
                            .map_or(0, |t| if t.veto_stops() { 2 } else { 1 });
                    }
                }
                suffixes
            });
            ensure!(
                drafts
                    .iter()
                    .chain(&emitted)
                    .all(|&id| (id as usize) < VOCAB && tok.token(id).is_some()),
                "out-of-vocabulary or unassigned id"
            );
            let proof = live
                .as_ref()
                .and_then(|_| hint_result(hint, hint_rows, &drafts));
            let active = &mut candidate[..(depth + 1) * WORDS];
            let (status, mode, rows) = match root.as_ref() {
                None if !named => ("known_neutral", 0u32, Some(DraftMaskRows::AllOnes)),
                None => ("slow_state", 0, None),
                Some(ticket) => {
                    let mode = if ticket.veto_stops() { 2 } else { 1 };
                    match ticket.validate(&drafts, WORDS, active.len()) {
                        Some(rows) => ("certified", mode, Some(rows)),
                        None => ("slow_proposal", mode, None),
                    }
                }
            };
            let splice = successors.as_ref().and_then(|suffixes| {
                if let Some(n) = suffix_stop_rows(
                    mode,
                    &drafts,
                    certificates.plain_ids(),
                    &neutral_safe,
                    &stops,
                ) {
                    return Some((0, n));
                }
                for (p, &id) in hint.iter().enumerate() {
                    if drafts[p] != id || !bit(&hint_rows[p * WORDS..], id) {
                        break;
                    }
                    let j = p + 1;
                    if let Some(n) = suffix_stop_rows(
                        suffixes[p],
                        &drafts[j..],
                        certificates.plain_ids(),
                        &neutral_safe,
                        &stops,
                    ) {
                        return Some((j, n));
                    }
                }
                None
            });
            if let Some(rows) = rows {
                rows.materialize(active, WORDS, &stops);
            } else {
                // Exercise the actual host fallback on exactly the same frame.
                vocab
                    .write_draft_masks(
                        live.as_ref().unwrap(),
                        &tail,
                        &stops,
                        &drafts,
                        active,
                        WORDS,
                    )
                    .map_err(|_| anyhow::anyhow!("exact fallback failed"))?;
            }
            let mut trial = live.clone();
            let mut trial_tail = tail.clone();
            for (p, got) in active.chunks_exact(WORDS).enumerate() {
                expected.fill(u32::MAX);
                if let Some(parser) = &mut trial {
                    vocab.write_mask(parser, &trial_tail, &stops, &mut expected);
                    if let Some(&id) = drafts.get(p) {
                        if !bit(&expected, id)
                            || vocab.advance_token(parser, &mut trial_tail, id).is_err()
                        {
                            trial = None;
                        }
                    }
                }
                ensure!(got == expected, "mask mismatch at row {p} ({status})");
                if let Some((n, _)) = proof {
                    let matches = if p < n {
                        hint_rows[p * WORDS..(p + 1) * WORDS] == expected[..]
                    } else {
                        expected.iter().all(|&word| word == u32::MAX)
                    };
                    ensure!(matches, "hint mask mismatch at row {p}");
                }
                if let Some((j, n)) = splice {
                    let matches = if p < j {
                        hint_rows[p * WORDS..(p + 1) * WORDS] == expected[..]
                    } else if p - j < n {
                        stop_row.as_deref() == Some(expected.as_slice())
                    } else {
                        expected.iter().all(|&word| word == u32::MAX)
                    };
                    ensure!(matches, "splice mask mismatch at row {p}");
                }
                ensure!(
                    emitted.get(p).is_none_or(|&id| bit(got, id)),
                    "vetoed emission at row {p}"
                );
                for (dst, word) in wire.chunks_exact_mut(4).zip(got) {
                    dst.copy_from_slice(&word.to_le_bytes());
                }
                digest.update(&wire);
            }
            if let Some(out) = stream.as_mut().filter(|_| named) {
                let selector = match rows {
                    Some(DraftMaskRows::StopsOnly(n)) => n as u32,
                    Some(DraftMaskRows::AllOnes) => 0,
                    None => u32::MAX,
                    Some(DraftMaskRows::Written) => anyhow::bail!("non-template certificate"),
                };
                for n in [mode, depth as u32, selector].iter().chain(&drafts) {
                    out.write_all(&n.to_le_bytes())?;
                }
                for n in [hint.len() as u32, proof.map_or(u32::MAX, |(n, _)| n as u32)]
                    .iter()
                    .chain(hint)
                    .chain(hint_rows.iter())
                {
                    out.write_all(&n.to_le_bytes())?;
                }
                if let Some(suffixes) = &successors {
                    out.write_all(&mode.to_le_bytes())?;
                    for mode in &suffixes[..hint.len()] {
                        out.write_all(&mode.to_le_bytes())?;
                    }
                    let (j, n) = splice.map_or((u32::MAX, 0), |(j, n)| (j as u32, n as u32));
                    out.write_all(&j.to_le_bytes())?;
                    out.write_all(&n.to_le_bytes())?;
                    splice_hits += usize::from(splice.is_some());
                    splice_added_hits +=
                        usize::from(splice.is_some() && proof.is_none() && rows.is_none());
                }
            }
            if named {
                match proof {
                    Some((_, true)) => hint_veto += 1,
                    Some((_, false)) => hint_exact += 1,
                    None => hint_miss += 1,
                }
                overlap += usize::from(proof.is_some() && rows.is_some());
            }
            row_count += depth + 1;
            states.push(status);
        }
        let mut named_hint = json!({"exact":hint_exact, "by_veto":hint_veto, "miss":hint_miss,
                                    "prepared_words":hint_words, "compact_hit_overlap":overlap});
        if splice_enabled {
            named_hint["splice_hits"] = json!(splice_hits);
            named_hint["splice_added_hits"] = json!(splice_added_hits);
        }
        println!(
            "{}",
            json!({"states": states, "compared_words": row_count*WORDS,
            "named_hint": named_hint,
            "cumulative_plane_sha256": hex::encode(digest.clone().finalize())})
        );
    }
    if let Some(mut out) = stream {
        out.flush()?;
    }
    Ok(())
}
