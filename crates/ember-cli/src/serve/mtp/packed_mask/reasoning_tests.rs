//! The packed DSML mask lane against the served native projection on a
//! thinking-on stream. The projection starts its parser at the first marked
//! tool marker, before any reasoning close (`native_view`), so a call the
//! model opens inside the prompt-opened thinking block is published as a
//! call; the lane's grammar must be that call's grammar at the same prefix.
use super::*;
use crate::serve::native::{marked_pieces, native_view_full};
use crate::serve::render::IncrementalVisibleText;

/// The frozen checkpoint tokenizer: `</think>` is added token 128822 and
/// `｜DSML｜` added token 128825, both `special = false`, as the fleet
/// package carries them.
fn checkpoint_tokenizer() -> Arc<ember_core::Tokenizer> {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/deepseek-recipe/tokenizer.json.zst");
    let bytes =
        std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let json = zstd::stream::decode_all(&bytes[..]).expect("decompress the recipe tokenizer");
    Arc::new(ember_core::Tokenizer::from_json(&json).expect("parse the recipe tokenizer"))
}

/// The `auto` DSML config of a request declaring `tools`: the shape
/// `native_parser_config` builds, which never starts in reasoning.
fn auto_config(tools: &[&str]) -> ParserConfig {
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.declared_tools = Some(tools.iter().map(|tool| (*tool).to_owned()).collect());
    config.reject_duplicate_parameters = true;
    config
}

fn end_of_sentence(tokenizer: &ember_core::Tokenizer) -> u32 {
    tokenizer
        .special_id("<｜end▁of▁sentence｜>")
        .expect("the end-of-sentence token")
}

/// A thinking-on `auto` lane for one declared `bash` tool: the parser begins
/// in the prompt-opened reasoning block. Returns the lane and its stop ID.
fn thinking_lane(tokenizer: &ember_core::Tokenizer) -> (Box<MaskLane>, u32) {
    let config = auto_config(&["bash"]);
    let eos = end_of_sentence(tokenizer);
    let lane = MaskLane::new(&config, true, &[eos], &[]).expect("a DSML mask lane");
    (lane, eos)
}

fn allows(row: &[u32], id: u32) -> bool {
    row[id as usize / 32] & (1 << (id % 32)) != 0
}

/// The materialized verifier window at `parser`: row 0 is the committed
/// prefix and row `i + 1` follows draft `i`. The lane's stop set is the
/// end-of-sentence token.
fn verifier_window(
    vocab: &Vocabulary,
    tokenizer: &ember_core::Tokenizer,
    parser: &NativeParser,
    undecoded: &[u8],
    eos: u32,
    drafts: &[u32],
) -> Vec<u32> {
    let words = tokenizer.id_bound().div_ceil(32);
    let mut rows = vec![0; words * (drafts.len() + 1)];
    vocab
        .prepare_draft_masks(parser, undecoded, &[eos], drafts, &mut rows, words)
        .expect("a verifier window")
        .materialize(&mut rows, words, &[eos]);
    rows
}

/// The lowest `(row, token)` at which two windows over `words` words disagree.
fn first_difference(
    tokenizer: &ember_core::Tokenizer,
    lane: &[u32],
    projection: &[u32],
    words: usize,
) -> String {
    for (row, (lane_row, projection_row)) in lane
        .chunks_exact(words)
        .zip(projection.chunks_exact(words))
        .enumerate()
    {
        for (word, (lane_word, projection_word)) in lane_row.iter().zip(projection_row).enumerate()
        {
            if lane_word == projection_word {
                continue;
            }
            let bit = (lane_word ^ projection_word).trailing_zeros() as usize;
            let id = (word * 32 + bit) as u32;
            let text = tokenizer
                .token_bytes_slice(id)
                .map_or_else(String::new, |bytes| {
                    String::from_utf8_lossy(bytes).into_owned()
                });
            let side = |allowed: bool| if allowed { "allows" } else { "vetoes" };
            return format!(
                "(row {row}, token {id}, {text:?}): the lane {}, the projection {}",
                side(lane_word & (1 << bit) != 0),
                side(projection_word & (1 << bit) != 0),
            );
        }
    }
    String::from("the same bits")
}

/// The served native projection without stop strings or holdback: the parser
/// `stream_native_sse_into` owns, fed slice by slice as the prefix grows.
struct Projection {
    label: &'static str,
    parser: NativeParser,
    /// The served parser refused a prefix: the turn is already lost there.
    failed: bool,
    /// Visible bytes fed so far.
    fed: usize,
    close_split: Option<bool>,
}

impl Projection {
    fn new(config: &ParserConfig) -> Self {
        let mut config = config.clone();
        config.starts_in_reasoning = false;
        Self {
            label: "",
            parser: NativeParser::new_mask_only(config),
            failed: false,
            fed: 0,
            close_split: None,
        }
    }

    /// One publication whose visible `text`/`added` the caller decoded from
    /// `ids`. Bytes the boundary rule skips are never fed.
    fn catch_up(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        ids: &[u32],
        visible: &IncrementalVisibleText,
        config: &ParserConfig,
        reasoning_expected: bool,
    ) {
        let text = visible.text();
        let view = native_view_full(
            tokenizer,
            ids,
            text,
            Some(&visible.added[..]),
            &[],
            reasoning_expected,
            true,
            Some(config),
            Some(&mut self.close_split),
        )
        .expect("the native view of the prefix");
        let start = self.fed.max(view.parse_from);
        if start < text.len() {
            if self
                .parser
                .feed_coalesced_segments_into(
                    marked_pieces(&text[start..], start, &visible.added),
                    &mut Vec::new(),
                )
                .is_err()
            {
                // The served parser refuses this prefix: the projection cannot
                // publish further, so there is no grammar left to mirror.
                self.failed = true;
            }
            self.fed = text.len();
        }
    }
}

/// One corpus stream and the tools its request declared.
struct Stream {
    name: &'static str,
    text: &'static str,
    tools: &'static [&'static str],
}

const BASH: &[&str] = &["bash"];

/// A call the model opens inside the reasoning block; the reasoning close
/// lands inside its first argument, before a literal second call.
const LITERAL_EXAMPLE: &str = "Need a tool.\n<｜DSML｜ calls>\
    <｜DSML｜ invoke name=\"bash\">\
    <｜DSML｜ parameter name=\"command\" string=\"true\">run </think>\
    <｜DSML｜ invoke name=\"bash\">\
    <｜DSML｜ parameter name=\"command\">x</｜DSML｜ parameter>\
    <｜DSML｜ parameter name=\"com";

const CLOSE_FIRST: Stream = Stream {
    name: "c",
    text: "Let me think.\nUse the shell.</think>\n\n\
        <｜DSML｜ calls>\n\
        <｜DSML｜ invoke name=\"bash\">\n\
        <｜DSML｜ parameter name=\"command\" string=\"true\">ls</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n\
        </｜DSML｜ calls>",
    tools: BASH,
};

/// The corpus of `thinking_on_lane_rows_equal_the_projection_parse_at_every_prefix`.
const STREAMS: [Stream; 11] = [
    // No close at all: the call opens straight away.
    Stream {
        name: "a",
        text: "I need the shell.\n<｜DSML｜ calls>\
            <｜DSML｜ invoke name=\"bash\">\
            <｜DSML｜ parameter name=\"command\" string=\"true\">ls -la</｜DSML｜ parameter>\
            </｜DSML｜ invoke></｜DSML｜ calls>",
        tools: BASH,
    },
    // The close precedes the marker.
    CLOSE_FIRST,
    // A finished frame, then the boundary close, then prose and a second call.
    Stream {
        name: "d",
        text: "Reasoning first.<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\">\
            <｜DSML｜ parameter name=\"command\">ls</｜DSML｜ parameter>\
            </｜DSML｜ invoke></｜DSML｜ calls></think>\n\nNow again:\n\
            <｜DSML｜ calls><｜DSML｜ invoke name=\"bash\">\
            <｜DSML｜ parameter name=\"command\">pwd</｜DSML｜ parameter>\
            </｜DSML｜ invoke></｜DSML｜ calls>",
        tools: BASH,
    },
    // A finished invoke inside a still-open frame, then the boundary close,
    // then a second invoke in that frame.
    Stream {
        name: "e",
        text: "<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\">\
            <｜DSML｜ parameter name=\"command\">ls</｜DSML｜ parameter>\
            </｜DSML｜ invoke></think>\n<｜DSML｜ invoke name=\"bash\">\
            <｜DSML｜ parameter name=\"command\">pwd</｜DSML｜ parameter>\
            </｜DSML｜ invoke></｜DSML｜ calls>",
        tools: BASH,
    },
    // An opener in reasoning with no invoke, the close, prose naming a value
    // close, then a real call.
    Stream {
        name: "f",
        text: "<think>The format:\n<｜DSML｜ calls>\n</think>\n\
            The parameter tag closes with </｜DSML｜ parameter> then:\n\
            <｜DSML｜ calls><｜DSML｜ invoke name=\"declared_1\">\
            <｜DSML｜ parameter name=\"query\" string=\"true\">c</｜DSML｜ parameter>\
            </｜DSML｜ invoke></｜DSML｜ calls>",
        tools: &["declared_1"],
    },
    // Two calls; the close is inside the first argument.
    Stream {
        name: "g",
        text: "<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"declared_1\">\n\
            <｜DSML｜ parameter name=\"query\" string=\"true\">a</think>b</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            <｜DSML｜ invoke name=\"declared_2\">\n\
            <｜DSML｜ parameter name=\"query\" string=\"true\">c</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls>",
        tools: &["declared_1", "declared_2"],
    },
    // The second `<` is the marker.
    Stream {
        name: "h",
        text: "<<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\">\
            <｜DSML｜ parameter name=\"command\">x</｜DSML｜ parameter>\
            </｜DSML｜ invoke></｜DSML｜ calls>",
        tools: BASH,
    },
    // The close follows the marker at once.
    Stream {
        name: "i",
        text: "<｜DSML｜</think>\n\nhi there",
        tools: BASH,
    },
    // An unclosed example parameter tag, then the real close, then a call.
    Stream {
        name: "j",
        text: "<think>The format:\n<｜DSML｜ calls>\n\
            <｜DSML｜ parameter name=\"query\" string=\"true\">x</think>\n\
            <｜DSML｜ calls><｜DSML｜ invoke name=\"declared_1\">\
            <｜DSML｜ parameter name=\"query\" string=\"true\">c</｜DSML｜ parameter>\
            </｜DSML｜ invoke></｜DSML｜ calls>",
        tools: &["declared_1"],
    },
    // Plain prose, never closed.
    Stream {
        name: "k",
        text: "Just thinking about it, no tools.",
        tools: BASH,
    },
    // The close precedes the marker; a literal close sits inside the call's value.
    Stream {
        name: "l",
        text: "Plan.</think>\n<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\">\
            <｜DSML｜ parameter name=\"command\" string=\"true\">a</think>b</｜DSML｜ parameter>\
            </｜DSML｜ invoke></｜DSML｜ calls>",
        tools: BASH,
    },
];

/// Where a lane and the projection disagree over `stream`: `None` when the
/// verifier window of the next four real tokens is the same at every prefix
/// `ids[..k]`, else the first difference and how many prefixes differ.
fn divergence(
    tokenizer: &ember_core::Tokenizer,
    vocab: &Vocabulary,
    stream: &Stream,
    reasoning: bool,
) -> Option<String> {
    let config = auto_config(stream.tools);
    let eos = end_of_sentence(tokenizer);
    let ids = tokenizer.encode(stream.text).expect("the stream encodes");
    let mut lane = MaskLane::new(&config, reasoning, &[eos], &[]).expect("a DSML mask lane");
    let mut visible = IncrementalVisibleText::default();
    let mut projection = Projection::new(&config);
    projection.label = stream.name;
    let words = tokenizer.id_bound().div_ceil(32);
    let mut differing = 0usize;
    let mut first = None;
    for k in 0..=ids.len() {
        visible
            .ingest_native(tokenizer, &ids[..k], true)
            .expect("the prefix decodes");
        projection.catch_up(tokenizer, &ids[..k], &visible, &config, reasoning);
        lane.catch_up(vocab, tokenizer, (4, 9), &ids[..k])
            .expect("the lane follows its stream");
        if projection.failed {
            // The served parser refused the prefix: the projection publishes
            // nothing more, so the lane must hold no grammar of its own.
            if lane.is_active() {
                return Some(format!(
                    "stream {} ({:?}), k = {k}: the projection refused the prefix but the {} lane still constrains it",
                    stream.name,
                    stream.text,
                    if reasoning { "thinking-on" } else { "thinking-off" },
                ));
            }
            return first.map(|first| {
                format!(
                    "the {} lane differs from the projection at {differing} of {} prefixes; first: {first}",
                    if reasoning { "thinking-on" } else { "thinking-off" },
                    ids.len() + 1,
                )
            });
        }
        let drafts = &ids[k..(k + 4).min(ids.len())];
        let lane_rows = verifier_window(
            vocab,
            tokenizer,
            &lane.dsml().parser,
            &lane.dsml().undecoded,
            eos,
            drafts,
        );
        let projection_rows =
            verifier_window(vocab, tokenizer, &projection.parser, &[], eos, drafts);
        if lane_rows == projection_rows {
            continue;
        }
        differing += 1;
        if first.is_none() {
            first = Some(format!(
                "stream {} ({:?}), k = {k}, prefix {:?}: {}",
                stream.name,
                stream.text,
                visible.text(),
                first_difference(tokenizer, &lane_rows, &projection_rows, words),
            ));
        }
    }
    first.map(|first| {
        format!(
            "the {} lane differs from the projection at {differing} of {} prefixes; first: {first}",
            if reasoning {
                "thinking-on"
            } else {
                "thinking-off"
            },
            ids.len() + 1,
        )
    })
}

#[test]
fn a_call_opened_before_the_think_close_is_masked_from_its_opener() {
    let tokenizer = checkpoint_tokenizer();
    let vocab = DsmlMaskVocabulary::new(Arc::clone(&tokenizer));
    let (mut lane, eos) = thinking_lane(&tokenizer);
    let prefix = "I need the shell.\n<｜DSML｜ calls>\
        <｜DSML｜ invoke name=\"bash\">\
        <｜DSML｜ parameter name=\"command\" string=\"true\">pwd</｜DSML｜ parameter>\
        <｜DSML｜ parameter name=\"com";
    let ids = tokenizer.encode(prefix).expect("the prefix encodes");
    lane.catch_up(&vocab, &tokenizer, (4, 9), &ids)
        .expect("the lane follows its stream");
    assert!(
        lane.dsml().parser.dsml_frame_open(),
        "the projection publishes this call before any close exists"
    );
    let drafts = tokenizer.encode("mand").expect("the name tail encodes");
    let [quote]: [u32; 1] = tokenizer
        .encode("\"")
        .expect("a quote encodes")
        .try_into()
        .expect("one token");
    let [er]: [u32; 1] = tokenizer
        .encode("er")
        .expect("a key tail encodes")
        .try_into()
        .expect("one token");
    assert!(!drafts.is_empty() && !drafts.contains(&eos));
    let mut window = drafts.clone();
    window.push(quote);
    let words = tokenizer.id_bound().div_ceil(32);
    let mut rows = vec![0; words * (window.len() + 1)];
    let described = vocab
        .prepare_draft_masks(
            &lane.dsml().parser,
            &lane.dsml().undecoded,
            &[eos],
            &window,
            &mut rows,
            words,
        )
        .expect("a verifier window");
    described.materialize(&mut rows, words, &[eos]);
    let row = |position: usize| &rows[position * words..(position + 1) * words];
    assert!(!allows(row(0), eos), "a stop truncates the open call");
    let close_of_duplicate = drafts.len();
    assert!(
        !allows(row(close_of_duplicate), quote),
        "the quote that completes a second `command` is vetoed"
    );
    let mut other_key = drafts.clone();
    other_key.push(er);
    let mut rows = vec![0; words * (other_key.len() + 1)];
    vocab
        .prepare_draft_masks(
            &lane.dsml().parser,
            &lane.dsml().undecoded,
            &[eos],
            &other_key,
            &mut rows,
            words,
        )
        .expect("a verifier window")
        .materialize(&mut rows, words, &[eos]);
    assert!(
        allows(
            &rows[close_of_duplicate * words..(close_of_duplicate + 1) * words],
            er
        ),
        "`commander` is a different key"
    );
}

/// The reasoning close lands inside the first call's argument: the
/// projection keeps that call open and the literal call after the close is
/// value text, so nothing in it is a key the grammar could veto.
#[test]
fn a_literal_call_inside_an_argument_is_value_text_after_a_think_close() {
    let tokenizer = checkpoint_tokenizer();
    let vocab = DsmlMaskVocabulary::new(Arc::clone(&tokenizer));
    let (mut lane, eos) = thinking_lane(&tokenizer);
    let ids = tokenizer
        .encode(LITERAL_EXAMPLE)
        .expect("the prefix encodes");
    lane.catch_up(&vocab, &tokenizer, (4, 9), &ids)
        .expect("the lane follows its stream");
    assert!(
        lane.dsml().parser.dsml_frame_open(),
        "the close lands in the first call's value, so the projection is still in that call"
    );
    let drafts = tokenizer.encode("mand").expect("the name tail encodes");
    let [quote]: [u32; 1] = tokenizer
        .encode("\"")
        .expect("a quote encodes")
        .try_into()
        .expect("one token");
    let rows = verifier_window(
        &vocab,
        &tokenizer,
        &lane.dsml().parser,
        &lane.dsml().undecoded,
        eos,
        &drafts,
    );
    let words = tokenizer.id_bound().div_ceil(32);
    assert!(
        !allows(&rows[..words], eos),
        "a stop truncates the open call"
    );
    assert!(
        allows(&rows[drafts.len() * words..], quote),
        "the quote completes a second `command` of the literal example: value text, not a key"
    );
}

/// Every prefix of every corpus stream: the thinking-on lane's verifier
/// window is the projection's parse, bit for bit. The thinking-off lane
/// starts in `Mode::Start` like the projection's parser and must already agree.
#[test]
fn thinking_on_lane_rows_equal_the_projection_parse_at_every_prefix() {
    let tokenizer = checkpoint_tokenizer();
    let vocab = DsmlMaskVocabulary::new(Arc::clone(&tokenizer));
    let mut differences = Vec::new();
    for stream in STREAMS {
        for reasoning in [true, false] {
            if let Some(difference) = divergence(&tokenizer, &vocab, &stream, reasoning) {
                differences.push(difference);
            }
        }
    }
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}

/// A close that precedes every marker is the ordinary reasoning boundary:
/// the lane leaves reasoning there and skips nothing. The next close it
/// meets, inside a call's value, is value text.
#[test]
fn a_lane_that_left_reasoning_at_its_close_does_not_take_the_tool_first_close_rule() {
    let tokenizer = checkpoint_tokenizer();
    let vocab = DsmlMaskVocabulary::new(Arc::clone(&tokenizer));
    let difference = divergence(&tokenizer, &vocab, &CLOSE_FIRST, true);
    assert!(
        difference.is_none(),
        "a lane that left reasoning at its own close: {difference:?}"
    );

    let prefix = "Plan.</think>\n<｜DSML｜ calls>\
        <｜DSML｜ invoke name=\"bash\">\
        <｜DSML｜ parameter name=\"command\" string=\"true\">a</think>";
    let ids = tokenizer.encode(prefix).expect("the prefix encodes");
    let (mut lane, eos) = thinking_lane(&tokenizer);
    lane.catch_up(&vocab, &tokenizer, (4, 9), &ids)
        .expect("the lane follows its stream");
    let drafts = tokenizer.encode("b").expect("`b` encodes");
    let rows = verifier_window(
        &vocab,
        &tokenizer,
        &lane.dsml().parser,
        &lane.dsml().undecoded,
        eos,
        &drafts,
    );
    let words = tokenizer.id_bound().div_ceil(32);
    assert!(
        lane.dsml().parser.dsml_frame_open(),
        "the projection is inside the call: the literal close after the real one is value text"
    );
    assert!(
        !allows(&rows[..words], eos),
        "a stop truncates the open call"
    );
    assert!(
        allows(&rows[..words], drafts[0]),
        "the byte after the literal close is value text"
    );
}

#[test]
fn draft_independent_reasoning_and_limit_one_skip_draft_reads_and_match_full_masks() {
    let tokenizer = checkpoint_tokenizer();
    let vocab = DsmlMaskVocabulary::new(Arc::clone(&tokenizer));
    let words = tokenizer.id_bound().div_ceil(32);
    let layout = Layout {
        batch: 4,
        width: 8,
        depth: 7,
        words,
        mask_va: 0x10_0000,
        drafts_va: 0x20_0000,
    };

    // 1. Prompt-opened reasoning (`preamble = Some(lt=false)`): limit <= 2 is provably
    //    unconstrained, whereas limit >= 3 (can emit `<` + `｜DSML｜` + constrained) requires drafts.
    let (mut pre_lane, _) = thinking_lane(&tokenizer);
    let pre_ids = tokenizer.encode("Thinking step").unwrap();
    pre_lane
        .catch_up(&vocab, &tokenizer, (0, 1), &pre_ids)
        .unwrap();
    assert!(pre_lane.is_unconditionally_unconstrained(1));
    assert!(pre_lane.is_unconditionally_unconstrained(2));
    assert!(!pre_lane.is_unconditionally_unconstrained(3));
    assert!(!pre_lane.is_unconditionally_unconstrained(8));

    // Once trailing `<` is held in preamble, limit = 2 can emit `｜DSML｜` on draft 0.
    let lt_ids = tokenizer.encode("Thinking step <").unwrap();
    pre_lane
        .catch_up(&vocab, &tokenizer, (0, 1), &lt_ids)
        .unwrap();
    assert!(pre_lane.is_unconditionally_unconstrained(1));
    assert!(!pre_lane.is_unconditionally_unconstrained(2));

    // 2. Plain text after `</think>` with no open frame: limit == 1 is unconstrained,
    //    limit >= 2 requires drafts.
    let (mut prose_lane, _) = thinking_lane(&tokenizer);
    let prose_ids = tokenizer.encode("Plan.</think>\nHello").unwrap();
    prose_lane
        .catch_up(&vocab, &tokenizer, (1, 1), &prose_ids)
        .unwrap();
    assert!(prose_lane.is_unconditionally_unconstrained(1));
    assert!(!prose_lane.is_unconditionally_unconstrained(2));

    // 3. Inside an open DSML frame: never unconstrained, even at limit == 1.
    let (mut open_lane, _) = thinking_lane(&tokenizer);
    let open_ids = tokenizer
        .encode("Plan.</think>\n<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\">")
        .unwrap();
    open_lane
        .catch_up(&vocab, &tokenizer, (2, 1), &open_ids)
        .unwrap();
    assert!(!open_lane.is_unconditionally_unconstrained(1));
    assert!(!open_lane.is_unconditionally_unconstrained(4));

    // 4. Publishing a batch where every active lane is draft-independent (limit <= 2 in
    //    prompt-opened reasoning) must read 0 drafts from `packed_drafts` while neutralizing
    //    `Unknown -> AllOnes` identically to full publication.
    let mut masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let (mut lane_a, _) = thinking_lane(&tokenizer);
    let (mut lane_b, _) = thinking_lane(&tokenizer);
    let (mut lane_c, _) = thinking_lane(&tokenizer);
    let (mut lane_d, _) = thinking_lane(&tokenizer);
    let mut rows = [
        PublishRow {
            row: 0,
            limit: 2,
            identity: (0, 1),
            text: &pre_ids,
            lane: Some(&mut lane_a),
        },
        PublishRow {
            row: 1,
            limit: 2,
            identity: (1, 1),
            text: &pre_ids,
            lane: Some(&mut lane_b),
        },
        PublishRow {
            row: 2,
            limit: 2,
            identity: (2, 1),
            text: &pre_ids,
            lane: Some(&mut lane_c),
        },
        PublishRow {
            row: 3,
            limit: 1,
            identity: (3, 1),
            text: &prose_ids,
            lane: Some(&mut lane_d),
        },
    ];
    let mut uploaded_rows = 0usize;
    masks
        .publish_batch_with(
            &mut rows,
            |_, _, _| panic!("draft-independent batch must never read packed_drafts"),
            |_, _, words_slice| {
                assert!(words_slice.iter().all(|&w| w == u32::MAX));
                uploaded_rows += 1;
                Ok(())
            },
            || Ok(()),
        )
        .unwrap();
    assert_eq!(uploaded_rows, 4);
    // Repeat wave: already resident `AllOnes`, so 0 draft reads AND 0 mask uploads.
    let mut repeat_uploads = 0usize;
    masks
        .publish_batch_with(
            &mut rows,
            |_, _, _| panic!("draft-independent repeat must never read packed_drafts"),
            |_, _, _| {
                repeat_uploads += 1;
                Ok(())
            },
            || Ok(()),
        )
        .unwrap();
    assert_eq!(repeat_uploads, 0);
}

#[test]
fn is_unconditionally_unconstrained_matches_engine_prepare_draft_masks_differentially() {
    let tokenizer = checkpoint_tokenizer();
    let vocab = DsmlMaskVocabulary::new(Arc::clone(&tokenizer));
    let words = tokenizer.id_bound().div_ceil(32);
    let eos = end_of_sentence(&tokenizer);

    // Collect adversarial draft tokens from the frozen checkpoint vocabulary:
    // plain text, `<`, `</`, visible added `｜DSML｜`, visible added `</think>`,
    // DSML invoke opener fragments, EOS, and a partial UTF-8 byte token if present.
    let tok_lt = *tokenizer.encode("<").unwrap().last().unwrap();
    let tok_close_lt = *tokenizer.encode("</").unwrap().last().unwrap();
    let tok_dsml = tokenizer
        .encode("｜DSML｜")
        .unwrap()
        .into_iter()
        .find(|&id| {
            tokenizer.is_visible_added(id)
                && tokenizer.token_bytes_slice(id) == Some("｜DSML｜".as_bytes())
        })
        .expect("checkpoint tokenizer carries visible added ｜DSML｜");
    let tok_think_end = tokenizer
        .encode("</think>")
        .unwrap()
        .into_iter()
        .find(|&id| tokenizer.is_visible_added(id))
        .expect("checkpoint tokenizer carries visible added </think>");
    let tok_prose = tokenizer.encode("hello").unwrap()[0];
    let tok_invoke = *tokenizer
        .encode(" invoke name=\"bash\">")
        .unwrap()
        .first()
        .unwrap();
    let tok_calls = *tokenizer.encode(" calls>").unwrap().first().unwrap();
    let tok_partial_utf8 = (0..tokenizer.id_bound() as u32)
        .find(|&id| {
            !tokenizer.is_added(id)
                && tokenizer
                    .token_bytes_slice(id)
                    .is_some_and(|b| b.len() == 1 && (0xC2..=0xF4).contains(&b[0]))
        })
        .expect("checkpoint tokenizer carries single-byte UTF-8 lead tokens");

    // 1. Prompt-opened reasoning (`preamble = Some(lt = false)`).
    let (mut pre_clean, _) = thinking_lane(&tokenizer);
    pre_clean
        .catch_up(
            &vocab,
            &tokenizer,
            (0, 1),
            &tokenizer.encode("Thinking step").unwrap(),
        )
        .unwrap();
    assert!(pre_clean.dsml().preamble.as_ref().is_some_and(|p| !p.lt));
    assert!(pre_clean.dsml().undecoded.is_empty());

    // 2. Prompt-opened reasoning holding trailing `<` (`preamble = Some(lt = true)`).
    let (mut pre_lt, _) = thinking_lane(&tokenizer);
    pre_lt
        .catch_up(
            &vocab,
            &tokenizer,
            (1, 1),
            &tokenizer.encode("Thinking step <").unwrap(),
        )
        .unwrap();
    assert!(pre_lt.dsml().preamble.as_ref().is_some_and(|p| p.lt));

    // 3. Prompt-opened reasoning with non-empty incomplete UTF-8 tail (`undecoded`).
    let (mut pre_undecoded, _) = thinking_lane(&tokenizer);
    let mut partial_prefix = tokenizer.encode("Thinking ").unwrap();
    partial_prefix.push(tok_partial_utf8);
    pre_undecoded
        .catch_up(&vocab, &tokenizer, (2, 1), &partial_prefix)
        .unwrap();
    assert!(
        !pre_undecoded.dsml().undecoded.is_empty(),
        "expected incomplete UTF-8 byte token to populate undecoded tail"
    );

    // 4. Reasoning state with `preamble = None` (limits 1..=4 unconditionally unconstrained).
    let (mut reasoning_no_preamble, _) = thinking_lane(&tokenizer);
    reasoning_no_preamble
        .catch_up(
            &vocab,
            &tokenizer,
            (3, 1),
            &tokenizer.encode("Still reasoning").unwrap(),
        )
        .unwrap();
    reasoning_no_preamble.dsml_mut().preamble = None;
    assert!(reasoning_no_preamble.dsml().parser.in_reasoning());

    // 5. Plain text after `</think>` (not in reasoning, no open frame).
    let (mut prose_lane, _) = thinking_lane(&tokenizer);
    prose_lane
        .catch_up(
            &vocab,
            &tokenizer,
            (4, 1),
            &tokenizer.encode("Plan.</think>\nHello").unwrap(),
        )
        .unwrap();
    assert!(!prose_lane.dsml().parser.in_reasoning());
    assert!(!prose_lane.dsml().parser.dsml_frame_open());

    // 6. Inside an open DSML frame (never unconditionally unconstrained).
    let (mut open_lane, _) = thinking_lane(&tokenizer);
    open_lane
        .catch_up(
            &vocab,
            &tokenizer,
            (5, 1),
            &tokenizer
                .encode("Plan.</think>\n<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\">")
                .unwrap(),
        )
        .unwrap();
    assert!(open_lane.dsml().parser.dsml_frame_open());

    let draft_patterns: [[u32; 7]; 8] = [
        [tok_prose; 7],
        [
            tok_lt, tok_dsml, tok_calls, tok_lt, tok_dsml, tok_invoke, eos,
        ],
        [
            tok_dsml, tok_calls, tok_lt, tok_dsml, tok_invoke, tok_prose, eos,
        ],
        [
            tok_think_end,
            tok_lt,
            tok_dsml,
            tok_calls,
            tok_lt,
            tok_dsml,
            tok_invoke,
        ],
        [
            tok_think_end,
            tok_lt,
            tok_dsml,
            tok_invoke,
            tok_close_lt,
            tok_dsml,
            eos,
        ],
        [eos, tok_lt, tok_dsml, tok_calls, tok_invoke, tok_prose, eos],
        [
            tok_partial_utf8,
            tok_lt,
            tok_dsml,
            tok_calls,
            tok_invoke,
            eos,
            tok_prose,
        ],
        [
            tok_close_lt,
            tok_dsml,
            tok_invoke,
            tok_lt,
            tok_dsml,
            tok_calls,
            eos,
        ],
    ];

    let lanes: [(&str, &MaskLane); 6] = [
        ("preamble_clean", &pre_clean),
        ("preamble_lt", &pre_lt),
        ("preamble_undecoded", &pre_undecoded),
        ("reasoning_no_preamble", &reasoning_no_preamble),
        ("prose_after_think", &prose_lane),
        ("open_dsml_frame", &open_lane),
    ];

    let mut checked_unconstrained_cases = 0usize;
    let mut scratch = Vec::new();
    for (name, lane) in lanes {
        for limit in 1..=8usize {
            let pred = lane.is_unconditionally_unconstrained(limit);
            if !pred {
                continue;
            }
            for pattern in &draft_patterns {
                let drafts = &pattern[..limit - 1];
                let classified = vocab.classify_draft_masks(
                    &lane.dsml().parser,
                    &lane.dsml().undecoded,
                    &lane.stop_ids,
                    drafts,
                );
                assert_eq!(
                    classified,
                    Some(DraftMaskRows::AllOnes),
                    "lane={name} limit={limit} drafts={drafts:?}: predicate promised AllOnes but classify_draft_masks returned {classified:?}"
                );
                scratch.resize(limit * words, 0);
                scratch.fill(0);
                let prepared = vocab
                    .prepare_draft_masks(
                        &lane.dsml().parser,
                        &lane.dsml().undecoded,
                        &lane.stop_ids,
                        drafts,
                        &mut scratch,
                        words,
                    )
                    .expect("prepare_draft_masks must succeed");
                assert_eq!(
                    prepared,
                    DraftMaskRows::AllOnes,
                    "lane={name} limit={limit} drafts={drafts:?}: predicate promised AllOnes but prepare_draft_masks returned {prepared:?}"
                );
                prepared.materialize(&mut scratch, words, &lane.stop_ids);
                assert!(
                    scratch.iter().all(|&w| w == u32::MAX),
                    "lane={name} limit={limit} drafts={drafts:?}: materialized mask is not all-ones"
                );
                checked_unconstrained_cases += 1;
            }
        }
    }
    assert!(
        checked_unconstrained_cases >= 8 * 8,
        "expected broad differential coverage across unconstrained (state, limit, draft) points, got {checked_unconstrained_cases}"
    );

    // Tightness checks: verify boundary `false` states genuinely produce non-AllOnes
    // masks under adversarial drafts (confirming the predicate is not overly lax).
    assert!(!reasoning_no_preamble.is_unconditionally_unconstrained(5));
    let mut buf = vec![0u32; 5 * words];
    let boundary_drafts = [tok_think_end, tok_lt, tok_dsml, tok_calls];
    let boundary_res = vocab
        .prepare_draft_masks(
            &reasoning_no_preamble.dsml().parser,
            &reasoning_no_preamble.dsml().undecoded,
            &reasoning_no_preamble.stop_ids,
            &boundary_drafts,
            &mut buf,
            words,
        )
        .unwrap();
    assert_ne!(
        boundary_res,
        DraftMaskRows::AllOnes,
        "reasoning_no_preamble at limit=5 can cross </think> + <｜DSML｜ calls> and become constrained"
    );

    assert!(!prose_lane.is_unconditionally_unconstrained(2));
    let mut prose_buf = vec![0u32; 4 * words];
    let prose_res = vocab
        .prepare_draft_masks(
            &prose_lane.dsml().parser,
            &prose_lane.dsml().undecoded,
            &prose_lane.stop_ids,
            &[tok_lt, tok_dsml, tok_calls],
            &mut prose_buf,
            words,
        )
        .unwrap();
    assert_ne!(
        prose_res,
        DraftMaskRows::AllOnes,
        "prose lane entering <｜DSML｜ calls> must produce constrained masks"
    );

    assert!(!open_lane.is_unconditionally_unconstrained(1));
    let mut open_buf = vec![0u32; words];
    let open_res = vocab
        .prepare_draft_masks(
            &open_lane.dsml().parser,
            &open_lane.dsml().undecoded,
            &open_lane.stop_ids,
            &[],
            &mut open_buf,
            words,
        )
        .unwrap();
    assert_ne!(
        open_res,
        DraftMaskRows::AllOnes,
        "open DSML frame is constrained even at limit=1"
    );
}

#[test]
fn concrete_draft_sa_extension_differential_matches_full_16_position_dsml_masks() {
    let tokenizer = checkpoint_tokenizer();
    let vocab = DsmlMaskVocabulary::new(Arc::clone(&tokenizer));
    let words = tokenizer.id_bound().div_ceil(32);

    let tok_lt = tokenizer.encode("<").unwrap()[0];
    let tok_dsml = (0..tokenizer.id_bound() as u32)
        .find(|&id| {
            tokenizer.is_visible_added(id)
                && tokenizer.token_bytes_slice(id) == Some("｜DSML｜".as_bytes())
        })
        .expect("checkpoint tokenizer carries visible added DSML marker");
    let tok_think_end = (0..tokenizer.id_bound() as u32)
        .find(|&id| {
            tokenizer.is_visible_added(id)
                && tokenizer.token_bytes_slice(id) == Some("</think>".as_bytes())
        })
        .expect("checkpoint tokenizer carries visible added </think>");
    let tok_partial_utf8 = (0..tokenizer.id_bound() as u32)
        .find(|&id| {
            !tokenizer.is_added(id)
                && tokenizer
                    .token_bytes_slice(id)
                    .is_some_and(|b| b.len() == 1 && (0xC2..=0xF4).contains(&b[0]))
        })
        .expect("checkpoint tokenizer carries single-byte UTF-8 lead tokens");
    let plain_prop: Vec<u32> = tokenizer
        .encode("def solve(items): return")
        .unwrap()
        .into_iter()
        .filter(|&id| !tokenizer.is_visible_added(id))
        .take(5)
        .collect();
    assert_eq!(plain_prop.len(), 5);
    let plain_sa: Vec<u32> = tokenizer
        .encode(" sum(x * x for x in items if x > 0) # done ok")
        .unwrap()
        .into_iter()
        .filter(|&id| !tokenizer.is_visible_added(id))
        .take(10)
        .collect();
    assert_eq!(plain_sa.len(), 10);

    let eos = end_of_sentence(&tokenizer);
    let make_lane = |starts_in_reasoning: bool, prefix: &str, id: i64| -> MaskLane {
        let config = auto_config(&["bash"]);
        let mut lane =
            *MaskLane::new(&config, starts_in_reasoning, &[eos], &[]).expect("DSML lane");
        if !prefix.is_empty() {
            let ids = tokenizer.encode(prefix).unwrap();
            lane.catch_up(&vocab, &tokenizer, (id, 1), &ids).unwrap();
        }
        lane
    };

    // Unconstrained base states: must allow all 10 plain SA tokens (16 positions total).
    let pre_clean = make_lane(true, "Thinking through the patch", 0);
    let pre_lt = make_lane(true, "Thinking step <", 1);
    let mut pre_undecoded = make_lane(true, "Thinking ", 2);
    let mut partial_ids = tokenizer.encode("Thinking ").unwrap();
    partial_ids.push(tok_partial_utf8);
    pre_undecoded
        .catch_up(&vocab, &tokenizer, (2, 1), &partial_ids)
        .unwrap();
    let mut reasoning_no_preamble = make_lane(true, "Still reasoning", 3);
    reasoning_no_preamble.dsml_mut().preamble = None;
    let start_lane = make_lane(false, "", 4);
    let after_think_lane = make_lane(true, "Plan.</think>", 5);
    let prose_clean = make_lane(true, "Plan.</think>\nHello world", 6);
    let prose_lt = make_lane(true, "Plan.</think>\nHello <", 7);
    let prose_slash = make_lane(true, "Plan.</think>\nHello </", 8);
    let post_call_prose = make_lane(
        true,
        "Plan.</think>\n<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">ls</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>\nDone",
        9,
    );

    let unconstrained_states: [(&str, &MaskLane); 10] = [
        ("pre_clean", &pre_clean),
        ("pre_lt", &pre_lt),
        ("pre_undecoded", &pre_undecoded),
        ("reasoning_no_preamble", &reasoning_no_preamble),
        ("start_lane", &start_lane),
        ("after_think_lane", &after_think_lane),
        ("prose_clean", &prose_clean),
        ("prose_lt", &prose_lt),
        ("prose_slash", &prose_slash),
        ("post_call_prose", &post_call_prose),
    ];

    for (name, lane) in unconstrained_states {
        assert!(
            lane.sa_base_unconstrained(),
            "{name} must be sa_base_unconstrained"
        );
        // 1. Plain Phase-1 drafts + plain 10-token SA -> full 10-token extension,
        //    and all 16 target mask rows (`0..=15`) are bit-for-bit `u32::MAX`.
        let allowed = lane.allowed_sa_extension(&tokenizer, &plain_prop, &plain_sa);
        assert_eq!(allowed, 10, "{name} should allow all 10 plain SA tokens");
        let mut combined = plain_prop.clone();
        combined.extend_from_slice(&plain_sa[..allowed]);
        let mut rows = vec![0u32; (combined.len() + 1) * words];
        vocab
            .write_draft_masks(
                &lane.dsml().parser,
                &lane.dsml().undecoded,
                &lane.stop_ids,
                &combined,
                &mut rows,
                words,
            )
            .unwrap();
        assert!(
            rows.iter().all(|&w| w == u32::MAX),
            "{name}: every bit of all 16 rows must be u32::MAX"
        );
        // Also step MaskLane::advance directly across all 15 draft tokens (covering
        // preamble.lt & tool_first transitions) and confirm no DSML frame opens.
        let mut trial = lane.clone();
        for &tok in &combined {
            trial.advance(&vocab, &tokenizer, tok).unwrap();
            assert!(
                !trial.dsml().parser.dsml_frame_open(),
                "{name}: plain draft/SA token {tok} opened a DSML frame"
            );
        }

        // 2. Any visible-added token inside Phase-1 drafts disables SA (`0`).
        for added_tok in [tok_think_end, tok_dsml] {
            let mut drafts_with_added = plain_prop.clone();
            drafts_with_added[2] = added_tok;
            assert_eq!(
                lane.allowed_sa_extension(&tokenizer, &drafts_with_added, &plain_sa),
                0,
                "{name}: visible-added token {added_tok} in Phase-1 drafts must block SA"
            );
        }

        // 3. Visible-added token inside SA candidates truncates strictly before it,
        //    and all `0..=5 + cut` target rows remain bit-for-bit `u32::MAX`.
        for cut in [0usize, 4, 9] {
            let mut sa_with_added = plain_sa.clone();
            if cut > 0 {
                sa_with_added[cut - 1] = tok_lt;
            }
            sa_with_added[cut] = tok_dsml;
            let got = lane.allowed_sa_extension(&tokenizer, &plain_prop, &sa_with_added);
            assert_eq!(
                got, cut,
                "{name}: SA candidate with visible-added at {cut} must truncate to {cut}"
            );
            let mut trunc = plain_prop.clone();
            trunc.extend_from_slice(&sa_with_added[..got]);
            let mut trunc_rows = vec![0u32; (trunc.len() + 1) * words];
            vocab
                .write_draft_masks(
                    &lane.dsml().parser,
                    &lane.dsml().undecoded,
                    &lane.stop_ids,
                    &trunc,
                    &mut trunc_rows,
                    words,
                )
                .unwrap();
            assert!(
                trunc_rows.iter().all(|&w| w == u32::MAX),
                "{name}: truncated SA prefix (cut={cut}) must stay AllOnes"
            );
        }
    }

    // Constrained / open-frame states:
    // - `open_invoke` and `partial_marker` must fail closed (`sa_base_eligible == false`, `0`).
    // - `open_value` (`Mode::DsmlValue`) is NOT `sa_base_unconstrained` (AllOnes),
    //   but IS `sa_base_eligible` via `StopsOnly(16)` with full bit-exact parity!
    let open_calls = make_lane(true, "Plan.</think>\n<｜DSML｜ calls>", 10);
    let open_invoke = make_lane(
        true,
        "Plan.</think>\n<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\">",
        11,
    );
    let open_value = make_lane(
        true,
        "Plan.</think>\n<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">echo hi",
        12,
    );
    let partial_marker = make_lane(true, "Plan.</think>\n<｜DSML｜", 13);
    for (name, lane) in [
        ("open_invoke", &open_invoke),
        ("partial_marker", &partial_marker),
    ] {
        assert!(
            !lane.sa_base_unconstrained(),
            "{name} must not be sa_base_unconstrained"
        );
        assert!(
            !lane.sa_base_eligible(),
            "{name} must not be sa_base_eligible"
        );
        assert_eq!(
            lane.allowed_sa_extension(&tokenizer, &plain_prop, &plain_sa),
            0,
            "{name} must reject SA extension"
        );
    }
    assert!(!open_value.sa_base_unconstrained());
    assert!(open_value.sa_base_eligible());
    assert!(open_value.sa_value_stops_only_headroom().is_some());
    assert_eq!(
        open_value.allowed_sa_extension(&tokenizer, &plain_prop, &plain_sa),
        plain_sa.len(),
        "Mode::DsmlValue must allow full plain non-stop SA extension"
    );
    // Stop token or added DSML token in Phase-1 drafts blocks SA in Mode::DsmlValue;
    // in SA candidates it truncates strictly before the disallowed token.
    let mut stop_prop = plain_prop.clone();
    stop_prop[2] = eos;
    assert_eq!(
        open_value.allowed_sa_extension(&tokenizer, &stop_prop, &plain_sa),
        0
    );
    let mut marker_prop = plain_prop.clone();
    marker_prop[1] = tok_dsml;
    assert_eq!(
        open_value.allowed_sa_extension(&tokenizer, &marker_prop, &plain_sa),
        0
    );
    let mut partial_prop = plain_prop.clone();
    partial_prop[0] = tok_partial_utf8;
    assert_eq!(
        open_value.allowed_sa_extension(&tokenizer, &partial_prop, &plain_sa),
        0
    );
    let mut stop_sa = plain_sa.clone();
    stop_sa[3] = eos;
    assert_eq!(
        open_value.allowed_sa_extension(&tokenizer, &plain_prop, &stop_sa),
        3
    );
    let mut marker_sa = plain_sa.clone();
    marker_sa[4] = tok_dsml;
    assert_eq!(
        open_value.allowed_sa_extension(&tokenizer, &plain_prop, &marker_sa),
        4
    );
    let mut partial_sa = plain_sa.clone();
    partial_sa[2] = tok_partial_utf8;
    assert_eq!(
        open_value.allowed_sa_extension(&tokenizer, &plain_prop, &partial_sa),
        2
    );
    // Differential 16-row oracle check for `open_value` (`prop ++ sa`):
    let mut val_comb = plain_prop.clone();
    val_comb.extend_from_slice(&plain_sa);
    let mut val_oracle_rows = vec![0u32; 16 * words];
    vocab
        .write_draft_masks(
            &open_value.dsml().parser,
            &open_value.dsml().undecoded,
            &open_value.stop_ids,
            &val_comb,
            &mut val_oracle_rows,
            words,
        )
        .unwrap();
    let mut expected_stops16 = vec![0u32; 16 * words];
    ember_core::tool_parser::DraftMaskRows::StopsOnly(16).materialize(
        &mut expected_stops16,
        words,
        &open_value.stop_ids,
    );
    assert_eq!(
        val_oracle_rows, expected_stops16,
        "Mode::DsmlValue 16-row oracle must match StopsOnly(16) bit-for-bit"
    );

    // `open_calls` with `dsml_invokes == 0` under auto mode is still plain-prefix
    // unconstrained (`Mode::DsmlOuter` with `is_plain_dsml_tag_prefix == true`),
    // so verify its 16 rows match `allowed_sa_extension` differentially too.
    let open_calls_allowed = open_calls.allowed_sa_extension(&tokenizer, &plain_prop, &plain_sa);
    let mut open_calls_comb = plain_prop.clone();
    open_calls_comb.extend_from_slice(&plain_sa[..open_calls_allowed]);
    let mut open_calls_rows = vec![0u32; (open_calls_comb.len() + 1) * words];
    vocab
        .write_draft_masks(
            &open_calls.dsml().parser,
            &open_calls.dsml().undecoded,
            &open_calls.stop_ids,
            &open_calls_comb,
            &mut open_calls_rows,
            words,
        )
        .unwrap();
    assert!(open_calls_rows.iter().all(|&w| w == u32::MAX));

    // Pre-launch `may_allow_sa` vs `is_caught_up`: a caught-up open-invoke lane
    // returns false, whereas uncommitted tokens keep it optimistic; `open_value`
    // is already SA-eligible when caught up.
    assert!(open_invoke.is_caught_up(open_invoke.committed));
    assert!(!open_invoke.may_allow_sa(open_invoke.committed));
    assert!(open_invoke.may_allow_sa(open_invoke.committed + 1));
    assert!(open_value.may_allow_sa(open_value.committed));

    // Device-row full-width StopsOnly(16) promotion, steady 0-byte NoOp, stop
    // resize, and neutralization check on SA-16 layout (`width = 16, depth = 5`):
    let layout = Layout {
        batch: 1,
        width: 16,
        depth: 5,
        words,
        mask_va: 0x10_0000,
        drafts_va: 0x20_0000,
    };
    let mut masks = PackedMasks::new(layout, Arc::clone(&tokenizer)).unwrap();
    let mut device_plane = vec![0u32; 16 * words];
    let mut lane = make_lane(true, "", 20);
    let open_text = tokenizer
        .encode("Plan.</think>\n<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">echo")
        .unwrap();
    masks
        .publish_batch_with(
            &mut [PublishRow {
                row: 0,
                limit: 6,
                identity: (20, 1),
                text: &open_text,
                lane: Some(&mut lane),
            }],
            |_va, count, out| {
                out.extend_from_slice(&plain_prop[..count]);
                Ok(())
            },
            |byte_off, _va, slice| {
                let w = byte_off / 4;
                device_plane[w..w + slice.len()].copy_from_slice(slice);
                Ok(())
            },
            || Ok(()),
        )
        .unwrap();
    assert_eq!(
        device_plane, expected_stops16,
        "SA-16 Mode::DsmlValue publish(limit=6) must promote all 16 device rows to exact StopsOnly(16)"
    );

    // Second steady Mode::DsmlValue round must be a 0-byte NoOp while preserving StopsOnly(16).
    let open_text2 = tokenizer
        .encode("Plan.</think>\n<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">echo hello world")
        .unwrap();
    let mut steady_uploads = 0usize;
    masks
        .publish_batch_with(
            &mut [PublishRow {
                row: 0,
                limit: 6,
                identity: (20, 1),
                text: &open_text2,
                lane: Some(&mut lane),
            }],
            |_va, count, out| {
                out.extend_from_slice(&plain_prop[..count]);
                Ok(())
            },
            |_byte_off, _va, _slice| {
                steady_uploads += 1;
                Ok(())
            },
            || Ok(()),
        )
        .unwrap();
    assert_eq!(
        steady_uploads, 0,
        "steady Mode::DsmlValue round must upload 0 bytes (FastRowClass::NoOp)"
    );

    // Stop token at draft pos 1 (`StopsOnly(2)`): resizes rows 2..16 back to AllOnes,
    // and next plain round cleanly restores StopsOnly(16).
    let mut stop_at_1 = plain_prop.clone();
    stop_at_1[1] = eos;
    masks
        .publish_batch_with(
            &mut [PublishRow {
                row: 0,
                limit: 6,
                identity: (20, 1),
                text: &open_text2,
                lane: Some(&mut lane),
            }],
            |_va, count, out| {
                out.extend_from_slice(&stop_at_1[..count]);
                Ok(())
            },
            |byte_off, _va, slice| {
                let w = byte_off / 4;
                device_plane[w..w + slice.len()].copy_from_slice(slice);
                Ok(())
            },
            || Ok(()),
        )
        .unwrap();
    let mut expected_stops2 = vec![0u32; 16 * words];
    ember_core::tool_parser::DraftMaskRows::StopsOnly(2).materialize(
        &mut expected_stops2,
        words,
        &lane.stop_ids,
    );
    assert_eq!(device_plane, expected_stops2);

    masks
        .publish_batch_with(
            &mut [PublishRow {
                row: 0,
                limit: 6,
                identity: (20, 1),
                text: &open_text2,
                lane: Some(&mut lane),
            }],
            |_va, count, out| {
                out.extend_from_slice(&plain_prop[..count]);
                Ok(())
            },
            |byte_off, _va, slice| {
                let w = byte_off / 4;
                device_plane[w..w + slice.len()].copy_from_slice(slice);
                Ok(())
            },
            || Ok(()),
        )
        .unwrap();
    assert_eq!(device_plane, expected_stops16);

    let closed_text = tokenizer
        .encode("Plan.</think>\n<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">echo hello world</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>\nBack to prose")
        .unwrap();
    masks
        .publish_batch_with(
            &mut [PublishRow {
                row: 0,
                limit: 6,
                identity: (20, 1),
                text: &closed_text,
                lane: Some(&mut lane),
            }],
            |_va, count, out| {
                out.extend_from_slice(&plain_prop[..count]);
                Ok(())
            },
            |byte_off, _va, slice| {
                let w = byte_off / 4;
                device_plane[w..w + slice.len()].copy_from_slice(slice);
                Ok(())
            },
            || Ok(()),
        )
        .unwrap();
    assert!(
        lane.sa_base_unconstrained(),
        "lane after closing DSML calls must be sa_base_unconstrained"
    );
    assert!(
        device_plane.iter().all(|&w| w == u32::MAX),
        "closing DSML calls with plain Phase-1 drafts must neutralize all 16 device rows to u32::MAX"
    );

    // Parallel multi-lane batch (`batch = 6 >= PARALLEL_MASK_MIN_LANES`) on SA-16 layout:
    // exercises `classify_active_row` + `compute_active_mask_row` + `InlineStopResize`
    // and proves steady Mode::DsmlValue rows do not wake `MaskWorkerPool`.
    let par_layout = Layout {
        batch: 6,
        width: 16,
        depth: 5,
        words,
        mask_va: 0x30_0000,
        drafts_va: 0x40_0000,
    };
    let mut par_masks = PackedMasks::new(par_layout, Arc::clone(&tokenizer)).unwrap();
    let mut par_plane = vec![0u32; 6 * 16 * words];
    let mut par_lanes: Vec<MaskLane> = (0..6).map(|i| make_lane(true, "", 30 + i)).collect();
    let mut run_par = |plane: &mut [u32], drafts_by_row: &[&[u32]; 6], text: &[u32]| -> usize {
        let mut uploads = 0usize;
        let mut rows: Vec<PublishRow<'_>> = par_lanes
            .iter_mut()
            .enumerate()
            .map(|(i, l)| PublishRow {
                row: i,
                limit: 6,
                identity: (30 + i as i64, 1),
                text,
                lane: Some(l),
            })
            .collect();
        par_masks
            .publish_batch_with(
                &mut rows,
                |va, count, out| {
                    let row = ((va - par_layout.drafts_va) as usize) / (par_layout.depth * 4);
                    out.extend_from_slice(&drafts_by_row[row][..count]);
                    Ok(())
                },
                |byte_off, _va, slice| {
                    uploads += 1;
                    let w = byte_off / 4;
                    plane[w..w + slice.len()].copy_from_slice(slice);
                    Ok(())
                },
                || Ok(()),
            )
            .unwrap();
        uploads
    };
    // Warm all 6 lanes into StopsOnly(16).
    let plain6 = [plain_prop.as_slice(); 6];
    assert!(run_par(&mut par_plane, &plain6, &open_text) > 0);
    for r in 0..6 {
        assert_eq!(
            &par_plane[r * 16 * words..(r + 1) * 16 * words],
            expected_stops16.as_slice()
        );
    }
    // Steady second round -> 0 uploads, MaskWorkerPool never woken.
    assert_eq!(run_par(&mut par_plane, &plain6, &open_text2), 0);
    // Mixed inline resize (row 2 hits stop at pos 1) + 5 steady NoOps -> exact parity.
    let mixed6 = [
        plain_prop.as_slice(),
        plain_prop.as_slice(),
        stop_at_1.as_slice(),
        plain_prop.as_slice(),
        plain_prop.as_slice(),
        plain_prop.as_slice(),
    ];
    assert!(run_par(&mut par_plane, &mixed6, &open_text2) > 0);
    assert_eq!(
        &par_plane[2 * 16 * words..3 * 16 * words],
        expected_stops2.as_slice()
    );
    assert_eq!(&par_plane[0..16 * words], expected_stops16.as_slice());
    // Restore row 2 back to StopsOnly(16) via InlineStopResize.
    assert!(run_par(&mut par_plane, &plain6, &open_text2) > 0);
    assert_eq!(
        &par_plane[2 * 16 * words..3 * 16 * words],
        expected_stops16.as_slice()
    );
}
