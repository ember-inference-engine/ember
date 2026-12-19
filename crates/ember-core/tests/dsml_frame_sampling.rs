use ember_core::tokenizer::Tokenizer;
use ember_core::tool_parser::{DsmlMaskVocabulary, NativeParser, NativeToolFormat, ParserConfig};
use std::fs::File;
use std::hint::black_box;
use std::time::Instant;

fn parser() -> NativeParser {
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.declared_tools = Some(vec!["respond".into()]);
    config.reject_duplicate_parameters = true;
    NativeParser::new(config)
}

fn recipe_tokenizer() -> Tokenizer {
    let file = File::open(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/deepseek-recipe/tokenizer.json.zst"
    ))
    .unwrap();
    Tokenizer::from_json(&zstd::decode_all(file).unwrap()).unwrap()
}

#[test]
fn ordinary_bpe_text_leaves_every_choice_including_stop_unchanged() {
    // The spelling is exact, but an ordinary BPE piece is not an added DSML
    // control. A detector based only on decoded text would activate here.
    let pieces = [
        "The",
        " literal",
        " <",
        "｜DSML｜",
        " calls>",
        "<",
        "｜DSML｜",
        " invoke",
        " name=\"",
        "respond",
        "\">",
        " λ",
        "\n",
    ];
    let mut state = parser();
    let tok = recipe_tokenizer();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let stop = [tok.special_id("<｜end▁of▁sentence｜>").unwrap()];
    // Preserve the caller's exclusions as well as its allowed bits.
    let before = vec![0xf7ff_ffff; tok.id_bound().div_ceil(32)];
    let mut row = before.clone();
    for &piece in &pieces {
        assert!(!state.dsml_frame_open());
        vocab.write_mask(&state, &[], &stop, &mut row);
        assert_eq!(row, before);
        for candidate in pieces {
            assert!(
                state.dsml_allows_piece(candidate.as_bytes(), false),
                "{candidate:?}"
            );
        }
        state.feed_kind(piece, false).unwrap();
    }
    assert!(!state.dsml_frame_open());
    let output = state.finish().unwrap();
    assert_eq!(output.content.as_deref(), Some(pieces.concat().as_str()));
    assert!(output.calls.is_empty());
}

#[test]
fn plain_reasoning_windows_cannot_complete_an_added_close() {
    use ember_core::tool_parser::DraftMaskRows;

    let tok = Tokenizer::from_json(
        br#"{"model":{"type":"BPE","vocab":{"nk>":0,"x":1,"</think>":2,"z\u010a":3}},
            "added_tokens":[{"id":9,"content":"</think>","special":false},{"id":10,"content":"<eos>","special":true}]}"#,
    )
    .unwrap();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let mut config = parser().config().clone();
    config.starts_in_reasoning = true;
    for (held, added) in [("\r\n", false), ("\n</thi", true), ("", false)] {
        let mut fast = NativeParser::new_mask_only(config.clone());
        let mut serial = NativeParser::new(config.clone());
        let mut tail = Vec::new();
        fast.feed_kind(held, added).unwrap();
        serial.feed_kind(held, added).unwrap();
        let mut rows = [0; 4];
        for stop in [1, 10] {
            assert_eq!(
                vocab
                    .prepare_draft_masks(&fast, &[], &[stop], &[0, stop, 2], &mut rows, 1)
                    .unwrap(),
                DraftMaskRows::AllOnes
            );
            assert_eq!(rows, [0; 4]);
        }
        for id in [0, 3, 1, 2] {
            vocab.advance_token(&mut fast, &mut tail, id).unwrap();
            let piece = std::str::from_utf8(tok.token_bytes_slice(id).unwrap()).unwrap();
            serial.feed_kind(piece, false).unwrap();
            assert_eq!(fast.is_complete(), serial.is_complete());
        }
        let frame = "<｜DSML｜invoke name='respond'>";
        fast.feed(frame).unwrap();
        serial.feed(frame).unwrap();
        assert!(!fast.dsml_frame_open() && !serial.dsml_frame_open());
        assert!(vocab.drafts_unconstrained(&fast, &[9]));
        vocab.advance_token(&mut fast, &mut tail, 9).unwrap();
        serial.feed_kind("</think>", true).unwrap();
        fast.feed(frame).unwrap();
        serial.feed(frame).unwrap();
        assert!(fast.dsml_frame_open() && serial.dsml_frame_open());
    }
}

#[test]
fn reasoning_exit_window_stops_being_neutral_at_the_bare_invoke() {
    use ember_core::tool_parser::DraftMaskRows;

    let tok = Tokenizer::from_json(
        r#"{"model":{"type":"BPE","vocab":{"<":0,"invokeĠname='respond'>":1,"x":2}},
            "added_tokens":[{"id":3,"content":"ink>","special":false},
                            {"id":4,"content":"｜DSML｜","special":false}]}"#
            .as_bytes(),
    )
    .unwrap();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let mut config = parser().config().clone();
    config.starts_in_reasoning = true;
    let mut state = NativeParser::new_mask_only(config);
    state.feed_kind("</th", true).unwrap();
    let drafts = [3, 0, 4, 1];
    for n in 0..=drafts.len() {
        let mut trial = state.clone();
        let mut tail = Vec::new();
        let mut expected = [u32::MAX; 5];
        for pos in 0..=n {
            vocab.write_mask(&trial, &tail, &[2], &mut expected[pos..=pos]);
            if pos < n {
                vocab
                    .advance_token(&mut trial, &mut tail, drafts[pos])
                    .unwrap();
            }
        }
        let mut rows = [0; 5];
        let kind = vocab
            .prepare_draft_masks(&state, &[], &[2], &drafts[..n], &mut rows[..=n], 1)
            .unwrap();
        assert_eq!(kind == DraftMaskRows::AllOnes, n < 4);
        kind.materialize(&mut rows[..=n], 1, &[2]);
        assert_eq!(rows[..=n], expected[..=n]);
        assert_eq!(rows[n] & (1 << 2) != 0, n < 4);
    }
}

#[test]
fn package_token_mask_rejects_reopening_a_key_only_in_the_same_invoke() {
    const PREFIX: &str = "<｜DSML｜ calls><｜DSML｜ invoke name=\"respond\">\
        <｜DSML｜ parameter name=\"command\" string=\"true\">pwd</｜DSML｜ parameter>";
    let tok = recipe_tokenizer();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let stop = [tok.special_id("<｜end▁of▁sentence｜>").unwrap()];
    let mut row = vec![0; tok.id_bound().div_ceil(32)];
    let opener = tok
        .encode("<｜DSML｜ parameter name=\"command\" string=\"true\">")
        .unwrap();
    let feed = |state: &mut NativeParser, id| {
        let piece = std::str::from_utf8(tok.token_bytes_slice(id).unwrap()).unwrap();
        state.feed_kind(piece, tok.is_added(id)).unwrap();
    };
    let allowed = |row: &[u32], id: u32| row[id as usize / 32] & (1 << (id % 32)) != 0;
    for new_invoke in [false, true] {
        let mut state = parser();
        for id in tok.encode(PREFIX).unwrap() {
            feed(&mut state, id);
        }
        if new_invoke {
            for id in tok
                .encode("</｜DSML｜ invoke><｜DSML｜ invoke name=\"respond\">")
                .unwrap()
            {
                feed(&mut state, id);
            }
        }
        let mut rejected = false;
        for &id in &opener {
            row.fill(u32::MAX);
            vocab.write_mask(&state, &[], &stop, &mut row);
            assert!(!allowed(&row, stop[0]));
            if !allowed(&row, id) {
                rejected = true;
                break;
            }
            feed(&mut state, id);
        }
        assert_eq!(rejected, !new_invoke, "new_invoke={new_invoke}");
    }
}

#[test]
fn merged_header_and_split_utf8_tokens_have_the_same_veto_as_whole_names() {
    // Byte-level BPE spellings: Ġ is space, © is the raw byte A9. With a
    // pending C3 the latter completes é; without it the name is not é.
    let tok = Tokenizer::from_json(
        r#"{"model":{"type":"BPE","vocab":{"ĠparameterĠname='p'":0,"ĠparameterĠname='pp'":1,"©\"":2,"x\"":3}}}"#
            .as_bytes(),
    )
    .unwrap();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let mut state = parser();
    state.feed("<｜DSML｜ calls><｜DSML｜ invoke name='respond'><｜DSML｜ parameter name='é'>x</｜DSML｜ parameter><｜DSML｜ parameter name='p'>y</｜DSML｜ parameter><｜DSML｜").unwrap();
    let mut row = [u32::MAX];
    vocab.write_mask(&state, &[], &[], &mut row);
    assert_eq!(row[0] & 3, 2, "the entire sibling header fits in one piece");
    state.feed_kind(" parameter name=\"", false).unwrap();
    row.fill(u32::MAX);
    vocab.write_mask(&state, &[0xc3], &[], &mut row);
    assert_eq!(row[0] & 12, 8, "only the completion of é is a duplicate");
}

// ASCII byte-level BPE spellings; deliberately include merges the recipe's
// encoder would not choose. Sampling can choose every vocabulary ID.
fn pieces_vocab(pieces: &[&str]) -> Tokenizer {
    let vocab: serde_json::Map<_, _> = pieces
        .iter()
        .enumerate()
        .map(|(id, piece)| (piece.replace(' ', "Ġ"), serde_json::json!(id)))
        .collect();
    let json = serde_json::json!({"model": {"type": "BPE", "vocab": vocab}});
    Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).unwrap()
}

fn bit(row: &[u32], id: usize) -> bool {
    row[id / 32] & (1 << (id % 32)) != 0
}

#[test]
fn forced_invoke_masks_only_names_that_cannot_be_published() {
    let tok = pieces_vocab(&[
        "read",
        "rename",
        "run",
        "\"",
        "ad\">",
        "name='run'>",
        "invoke name='run'>",
        "invoke name='read'>",
        "re",
        "'rename'>",
        " bogus",
        "voke name=run",
        "voke name=read",
        "name=rename ",
    ]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    for (selected, required, rename, run) in [
        (Some("read"), true, false, false),
        (None, true, true, false),
        (None, false, true, true),
    ] {
        let mut config = parser().config().clone();
        config.starts_in_tool_calls = true;
        config.selected_tool = selected.map(str::to_owned);
        config.require_call = required;
        config.declared_tools = Some(vec!["read".into(), "rename".into()]);
        for (header, probes) in [
            ("<｜DSML｜", &[(6, run), (7, true)][..]),
            ("<｜DSML｜in", &[(11, run), (12, true)]),
            ("<｜DSML｜ invoke ", &[(5, run), (13, rename)]),
            ("<｜DSML｜ invoke note=ok ", &[(5, run), (13, rename)]),
            ("<｜DSML｜ invoke note='ok' ", &[(5, run), (13, rename)]),
            (
                "<｜DSML｜ invoke name=",
                &[(9, rename), (2, run), (10, run)],
            ),
            (
                "<｜DSML｜invoke name=\"",
                &[(0, true), (1, rename), (2, run)],
            ),
        ] {
            let mut state = NativeParser::new(config.clone());
            state.feed(header).unwrap();
            let mut row = [!(1u32 << 8)]; // an upstream veto on `re`
            vocab.write_mask(&state, &[], &[], &mut row);
            assert!(!bit(&row, 8));
            for &(id, allowed) in probes {
                assert_eq!(bit(&row, id), allowed, "{selected:?} {header} ID {id}");
                assert_eq!(
                    state.dsml_allows_piece(tok.token_bytes_slice(id as u32).unwrap(), false),
                    allowed,
                    "{selected:?} {header} scalar ID {id}"
                );
            }
        }
        let mut state = NativeParser::new(config);
        state.feed("<｜DSML｜ invoke name=\"").unwrap();
        let mut packed = [0; 3];
        vocab
            .write_draft_masks(&state, &[], &[], &[8, 3], &mut packed, 1)
            .unwrap();
        assert!(bit(&packed, 8) && bit(&packed[1..], 4), "read is reachable");
        assert_eq!(bit(&packed[1..], 3), !required, "early closing quote");
        if required {
            assert_eq!(packed[2], u32::MAX, "unreachable bonus must be neutral");
        }
    }
}

#[test]
fn bare_invoke_keeps_quote_state_from_an_earlier_attribute() {
    // Tag-end scanning counts quotes even inside bare values. Starting a
    // fresh scanner at `name` would prematurely end this name at its `>`.
    let mut config = parser().config().clone();
    config.starts_in_tool_calls = true;
    config.selected_tool = Some("x>y'".into());
    config.declared_tools = Some(vec!["x>y'".into()]);
    let mut state = NativeParser::new(config);
    state.feed("<｜DSML｜invoke other=a' na").unwrap();
    let suffix = "me=x>y' >";
    let tok = pieces_vocab(&[suffix, "me=x>z' >"]);
    let mut row = [u32::MAX];
    DsmlMaskVocabulary::new(&tok).write_mask(&state, &[], &[], &mut row);
    assert!(bit(&row, 0));
    assert!(!bit(&row, 1), "the first > is data in both names");
    assert!(!state.dsml_allows_piece(b"me=x>z' >", false));
    assert!(state.dsml_allows_piece(suffix.as_bytes(), false));
    state.feed_kind(suffix, false).unwrap();
    state.feed("</｜DSML｜invoke></｜DSML｜calls>").unwrap();
    assert_eq!(state.finish().unwrap().calls[0].name, "x>y'");
}

#[test]
fn packed_parameter_assignment_preserves_quote_state_from_a_bare_attribute() {
    let mut config = parser().config().clone();
    config.schemas = Some(std::sync::Arc::new(serde_json::Map::from_iter([(
        "respond".into(),
        serde_json::json!({"properties":{"x>y'":{}}, "additionalProperties":false}),
    )])));
    let tok = pieces_vocab(&["me", "=x>y'>", "=x>z'>"]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    let mut state = NativeParser::new(config);
    state
        .feed("<｜DSML｜calls><｜DSML｜invoke name='respond'><｜DSML｜parameter other=a' na")
        .unwrap();
    let mut rows = [0; 2];
    vocab
        .write_draft_masks(&state, &[], &[], &[0], &mut rows, 1)
        .unwrap();
    assert!(bit(&rows, 0));
    assert!(bit(&rows[1..], 1), "the first > is data, not the tag end");
    assert!(!bit(&rows[1..], 2), "the reachable key still matters");
    state.feed_kind("me", false).unwrap();
    assert!(state.dsml_allows_piece(b"=x>y'>", false));
    state.feed_kind("=x>y'>v", false).unwrap();
    state
        .feed("</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜calls>")
        .unwrap();
    let args: serde_json::Value =
        serde_json::from_str(&state.finish().unwrap().calls[0].arguments).unwrap();
    assert_eq!(args, serde_json::json!({"x>y'":"v"}));
}

#[test]
fn bare_invoke_successors_match_published_names() {
    // Byte-BPE Âł is NBSP. Publication trims it before a value and treats
    // it as a delimiter after a value, just like ASCII whitespace.
    let tok = pieces_vocab(&["Âłre", "ad", "er", "Âłnote=ok>", "x", ">"]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    for (selected, required) in [(Some("reader"), false), (None, true), (None, false)] {
        let forced = selected.is_some() || required;
        let mut config = parser().config().clone();
        config.starts_in_tool_calls = true;
        config.selected_tool = selected.map(str::to_owned);
        config.require_call = required;
        config.declared_tools = Some(vec!["read".into(), "reader".into()]);
        let mut state = NativeParser::new(config);
        state.feed("<｜DSML｜ invoke name=").unwrap();
        let mut rows = [0; 4];
        vocab
            .write_draft_masks(&state, &[], &[], &[0, 1, 2], &mut rows, 1)
            .unwrap();
        for (pos, probes) in [
            &[(0, true), (4, !forced)][..],
            &[(1, true), (2, !forced)],
            &[(2, true), (3, selected.is_none()), (5, selected.is_none())],
            &[(3, true), (4, !forced), (5, true)],
        ]
        .into_iter()
        .enumerate()
        {
            for &(id, allowed) in probes {
                assert_eq!(bit(&rows[pos..], id), allowed, "{selected:?} {pos}:{id}");
            }
        }

        // `readx` first diverges in target row 2. A rejected proposal has
        // no successor, even if the draft goes on to close the header.
        let mut rejected = [0; 5];
        vocab
            .write_draft_masks(&state, &[], &[], &[0, 1, 4, 5], &mut rejected, 1)
            .unwrap();
        assert_eq!(bit(&rejected[2..], 4), !forced);
        if forced {
            assert_eq!(rejected[3..], [u32::MAX; 2]);
        }

        for name in ["read", "reader", "readx"] {
            let mut publication = state.clone();
            let result = publication
                .feed(&format!(
                    "\u{a0}{name}\u{a0}note=ok></｜DSML｜ invoke></｜DSML｜ calls>"
                ))
                .and_then(|_| publication.finish());
            if (selected.is_some() && name != "reader") || (required && name == "readx") {
                assert!(result.is_err(), "{name} must not be published");
            } else {
                let output = result.unwrap();
                if name == "readx" {
                    assert!(output.calls.is_empty());
                    assert!(output.content.unwrap().contains("readx"));
                } else {
                    assert_eq!(output.calls.len(), 1);
                    assert_eq!(output.calls[0].name, name);
                }
            }
        }
    }
}

#[test]
fn only_parameters_recover_a_missing_header_end_from_a_close() {
    let tok = pieces_vocab(&["read", "<", "</", "read<", "read</", "=read</"]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    for (tool, less, slash) in [
        ("read", false, false),
        ("read<id", true, false),
        ("read</id", true, true),
    ] {
        let mut config = parser().config().clone();
        config.starts_in_tool_calls = true;
        config.selected_tool = Some(tool.into());
        config.declared_tools = Some(vec![tool.into()]);
        let mut state = NativeParser::new(config);
        state.feed("<｜DSML｜invoke name").unwrap();
        assert_eq!(state.dsml_allows_piece(b"=read</", false), slash);
        let mut row = [u32::MAX];
        vocab.write_mask(&state, &[], &[], &mut row);
        assert_eq!(bit(&row, 5), slash);
        state.feed_kind("=", false).unwrap();
        let mut rows = [0; 2];
        vocab
            .write_draft_masks(&state, &[], &[], &[0], &mut rows, 1)
            .unwrap();
        assert!(bit(&rows, 0));
        assert_eq!(bit(&rows, 3), less);
        assert_eq!(bit(&rows, 4), slash);
        assert_eq!(bit(&rows[1..], 1), less);
        assert_eq!(bit(&rows[1..], 2), slash);
        state.feed_kind("read<", false).unwrap();
        if less {
            let tail = tool.strip_prefix("read<").unwrap();
            assert!(state.dsml_allows_piece(tail.as_bytes(), false));
            assert!(!state.dsml_allows_piece(b"x", false));
            state.feed_kind(tail, false).unwrap();
            state.feed("></｜DSML｜invoke></｜DSML｜calls>").unwrap();
            assert_eq!(state.finish().unwrap().calls[0].name, tool);
        } else {
            assert!(state
                .feed("></｜DSML｜invoke></｜DSML｜calls>")
                .and_then(|_| state.finish())
                .is_err());
        }
    }
}

#[test]
fn bare_invoke_preserves_unusual_names_and_unconstrained_recovery() {
    // `<` is not a delimiter in a bare invoke name. A `>` inside paired
    // quotes embedded in a bare name is not the end of its opening tag.
    for name in ["read<id", "read'>'", "read=id"] {
        let mut config = parser().config().clone();
        config.starts_in_tool_calls = true;
        config.selected_tool = Some(name.into());
        config.declared_tools = Some(vec![name.into()]);
        let mut state = NativeParser::new(config);
        state.feed("<｜DSML｜ invoke name=re").unwrap();
        let suffix = format!("{}>", &name[2..]);
        let tok = pieces_vocab(&[&suffix]);
        let mut row = [u32::MAX];
        DsmlMaskVocabulary::new(&tok).write_mask(&state, &[], &[], &mut row);
        assert!(bit(&row, 0), "{name}");
        state.feed_kind(&suffix, false).unwrap();
        state.feed("</｜DSML｜ invoke></｜DSML｜ calls>").unwrap();
        assert_eq!(state.finish().unwrap().calls[0].name, name);
    }

    let tok = pieces_vocab(&["x", "y"]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    for (declared, typed) in [
        (None, ""),
        (Some(vec![]), ""),
        (Some(vec!["quoted only".into()]), ""),
        (Some(vec!["a\u{fffd}".into()]), "a"),
        (Some(vec!["read".into()]), "dead"),
    ] {
        let mut config = parser().config().clone();
        config.starts_in_tool_calls = true;
        config.require_call = true;
        config.declared_tools = declared;
        let mut state = NativeParser::new(config);
        state.feed("<｜DSML｜ invoke name=").unwrap();
        state.feed_kind(typed, false).unwrap();
        let mut row = [1]; // upstream has vetoed `y`
        vocab.write_mask(&state, &[], &[], &mut row);
        assert_eq!(row, [1], "{typed:?}: retain syntax-only recovery");
    }
}

#[test]
fn bare_invoke_after_nonparallel_call_can_still_be_discarded() {
    let mut config = parser().config().clone();
    config.allow_parallel = false;
    config.selected_tool = Some("read".into());
    config.declared_tools = Some(vec!["read".into(), "other".into()]);
    let mut state = NativeParser::new(config);
    state
        .feed("<｜DSML｜calls><｜DSML｜invoke name=read></｜DSML｜invoke><｜DSML｜invoke name=")
        .unwrap();
    let tok = pieces_vocab(&["other"]);
    let mut row = [u32::MAX];
    DsmlMaskVocabulary::new(&tok).write_mask(&state, &[], &[], &mut row);
    assert!(bit(&row, 0), "selection does not apply to discarded calls");
    state
        .feed("other></｜DSML｜invoke></｜DSML｜calls>discarded")
        .unwrap();
    let out = state.finish().unwrap();
    assert_eq!(out.calls.len(), 1);
    assert_eq!(out.calls[0].name, "read");
    assert!(out.content.is_none());
}

#[test]
fn duplicate_invoke_name_is_rejected_at_equals_in_recipe_draft() {
    let tok = recipe_tokenizer();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let stop = [tok.special_id("<｜end▁of▁sentence｜>").unwrap()];
    let mut state = parser();
    let mut tail = Vec::new();
    let prefix = "<｜DSML｜ calls><｜DSML｜ invoke name=\"respond\"></｜DSML｜ invoke>\
                  <｜DSML｜ invoke name=\"respond\"";
    for id in tok.encode(prefix).unwrap() {
        vocab.advance_token(&mut state, &mut tail, id).unwrap();
    }
    assert!(state.dsml_frame_open());

    // ` name` alone can still become ` names`. Its separate `=` proposal
    // gives the second attribute its irreversible identity, without a `>`.
    let mut drafts = tok.encode(" name").unwrap();
    let deciding = drafts.len();
    assert!(deciding > 0);
    let equals = tok.encode("=").unwrap();
    let &[equals] = equals.as_slice() else {
        panic!("expected a single recipe token for '='");
    };
    drafts.push(equals);
    let words = tok.id_bound().div_ceil(32);
    let mut packed = vec![0; (drafts.len() + 1) * words];
    vocab
        .write_draft_masks(&state, &tail, &stop, &drafts, &mut packed, words)
        .unwrap();
    let mut rows = packed.chunks_exact(words);
    for &id in &drafts[..deciding] {
        assert!(bit(rows.next().unwrap(), id as usize));
        vocab.advance_token(&mut state, &mut tail, id).unwrap();
    }
    let mut scalar = vec![u32::MAX; words];
    vocab.write_mask(&state, &tail, &stop, &mut scalar);
    assert!(!bit(&scalar, equals as usize));
    assert_eq!(rows.next().unwrap(), scalar.as_slice());
    assert!(rows.next().unwrap().iter().all(|&word| word == u32::MAX));
}

#[test]
fn duplicate_invoke_name_nonclosing_pieces_match_completed_native_headers() {
    let mut confirmed = parser();
    confirmed
        .feed("<｜DSML｜calls><｜DSML｜invoke name='respond'></｜DSML｜invoke><｜DSML｜invoke")
        .unwrap();
    assert!(confirmed.dsml_frame_open());
    for (attrs, fragment, completion, legal) in [
        (" name='respond'", " name=", "'other'>", false),
        (" name=respond", " name   =", "'respond'>", false),
        (" name='res", "pond' name =", "'other'>", false),
        (" name='respond'", " names =", "'other'>", true),
        (" name='respond' note='", " name =", "'>", true),
        ("", " name=", "'undeclared'>", true),
    ] {
        // Use every nonempty suffix as one ordinary token, including `=`
        // alone. Only the independent native parse ever sees the closing `>`.
        let pieces: Vec<_> = std::iter::once("x")
            .chain((0..fragment.len()).map(|at| &fragment[at..]))
            .collect();
        let tok = pieces_vocab(&pieces);
        let vocab = DsmlMaskVocabulary::new(&tok);
        for at in 0..fragment.len() {
            let mut state = confirmed.clone();
            state.feed_kind(attrs, false).unwrap();
            state.feed_kind(&fragment[..at], false).unwrap();
            let mut row = [!1u32]; // caller already ruled out `x`
            vocab.write_mask(&state, &[], &[], &mut row);
            assert!(!bit(&row, 0));
            assert_eq!(bit(&row, at + 1), legal, "{attrs:?} {fragment:?} at {at}");
            state.feed_kind(&fragment[at..], false).unwrap();
            assert_eq!(state.feed_kind(completion, false).is_ok(), legal);
        }
    }

    // The same A0 continuation before `=` finishes either whitespace after
    // `name` (C2 A0, NBSP) or another key character (C3 A0, à).
    let tok = pieces_vocab(&["ł="]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    confirmed.feed_kind(" name='respond' name", false).unwrap();
    for (lead, legal) in [(0xc2, false), (0xc3, true)] {
        let mut row = [u32::MAX];
        vocab.write_mask(&confirmed, &[lead], &[], &mut row);
        assert_eq!(bit(&row, 0), legal, "UTF-8 lead {lead:#x}");
    }

    // A first invoke under an unconfirmed outer may still be text. Even the
    // exact same second key and a stop ID must leave the caller's row alone.
    let tok = pieces_vocab(&[" name=", "x", "stop"]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    let mut provisional = parser();
    provisional
        .feed("<｜DSML｜calls><｜DSML｜invoke name='respond'")
        .unwrap();
    assert!(!provisional.dsml_frame_open());
    let before = [0b101];
    let mut row = before;
    vocab.write_mask(&provisional, &[], &[2], &mut row);
    assert_eq!(row, before);
}

#[test]
fn prompt_forced_partial_invoke_checks_attributes_in_the_keyword_token() {
    let tok = pieces_vocab(&["oke name='respond' name=", "oke name='respond' names="]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    let mut config = parser().config().clone();
    config.starts_in_tool_calls = true;
    let mut state = NativeParser::new(config);
    state.feed("<｜DSML｜inv").unwrap();
    let mut row = [u32::MAX];
    vocab.write_mask(&state, &[], &[], &mut row);
    assert_eq!(row[0] & 3, 2);
}

#[test]
fn sibling_header_mask_matches_native_acceptance_at_every_token_split() {
    const BEFORE: &str = "<｜DSML｜calls><｜DSML｜invoke name='respond'>\
        <｜DSML｜parameter name='command'>1</｜DSML｜parameter><｜DSML｜";
    // No split is after a deciding delimiter: the first piece must still
    // be legal. Closing the tag in the second piece also gives us an
    // independent oracle (feeding the strict native parser).
    for (head, good_end, bad_end) in [
        ("parameter name='command", "er'>", "'>"),
        (" parameter other=\"x>y\" name = command", "er >", " >"),
        ("parameter name='one' na", "mes='two'>", "me='two'>"),
        ("parameter string='true' ", "name='v'>", ">"),
        ("parameter name='", "v'>", "'>"),
        ("parameter name='v' ", "string='true'>", ":broken>"),
    ] {
        let splits: Vec<_> = (0..=head.len())
            .map(|at| {
                (
                    format!("{}{good_end}", &head[at..]),
                    format!("{}{bad_end}", &head[at..]),
                )
            })
            .collect();
        let pieces: Vec<_> = splits
            .iter()
            .flat_map(|(a, b)| [a.as_str(), b.as_str()])
            .collect();
        let tok = pieces_vocab(&pieces);
        let vocab = DsmlMaskVocabulary::new(&tok);
        for (at, _) in splits.iter().enumerate() {
            let mut state = parser();
            state.feed(BEFORE).unwrap();
            state.feed_kind(&head[..at], false).unwrap();
            let mut row = vec![u32::MAX; tok.id_bound().div_ceil(32)];
            vocab.write_mask(&state, &[], &[], &mut row);
            for (id, valid) in [(2 * at, true), (2 * at + 1, false)] {
                assert_eq!(
                    bit(&row, id),
                    valid,
                    "{head:?} split {at}, {:?}",
                    pieces[id]
                );
                assert_eq!(state.clone().feed_kind(pieces[id], false).is_ok(), valid);
            }
        }
    }
}

#[test]
fn literal_parameter_header_requires_a_schema_admitting_strings() {
    use serde_json::json;

    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.declared_tools = Some(vec!["glob".into()]);
    config.schemas = Some(std::sync::Arc::new(serde_json::Map::from_iter([(
        "glob".into(),
        json!({"type":"object", "properties":{
            "limit":{"type":"number"}, "hidden":{"type":"boolean"}, "path":{"type":"string"},
            "either":{"type":["string","integer"]}, "numeric":{"type":["integer","number"]},
            "codes":{"enum":[0,1]}, "mixed":{"enum":[0,"1"]}, "open":{},
            "unknown":{"type":["number","extension"]}, "ref":{"$ref":"#/$defs/key","type":"number"}
        }}),
    )])));
    const PREFIX: &str = "<｜DSML｜ calls><｜DSML｜ invoke name='glob'><｜DSML｜";
    for (key, literal) in [
        ("limit", false),
        ("hidden", false),
        ("path", true),
        ("either", true),
        ("numeric", false),
        ("codes", false),
        ("mixed", true),
        ("open", true),
        ("unknown", true),
        ("ref", true),
        ("extra", true),
    ] {
        for header in [
            format!(" parameter name='{key}' string='true'"),
            format!("parameter string=true name={key} "),
        ] {
            // From a partial keyword to a complete pair of attributes.
            let endings: Vec<_> = (0..=header.len())
                .flat_map(|at| {
                    let right = &header[at..];
                    [format!("{right}>1"), format!("{right} string=false>1")]
                })
                .collect();
            let pieces: Vec<_> = endings.iter().map(String::as_str).collect();
            let tok = pieces_vocab(&pieces);
            let vocab = DsmlMaskVocabulary::new(&tok);
            let mut row = vec![u32::MAX; tok.id_bound().div_ceil(32)];
            for at in 0..=header.len() {
                let (left, right) = header.split_at(at);
                let close = pieces[2 * at];
                let mut p = NativeParser::new_mask_only(config.clone());
                p.feed(PREFIX).unwrap();
                p.feed_kind(left, false).unwrap();
                row.fill(u32::MAX);
                vocab.write_mask(&p, &[], &[], &mut row);
                assert_eq!(bit(&row, 2 * at), literal, "{left:?} + {close:?}");
                assert!(bit(&row, 2 * at + 1), "last string=false repairs {left:?}");
                assert_eq!(p.dsml_allows_piece(close.as_bytes(), false), literal);
                assert!(
                    p.dsml_allows_piece(right.as_bytes(), false),
                    "still repairable"
                );
            }
        }
    }

    // This is a sampling veto, not a change to the permissive wire parser.
    for (flag, value) in [("true", json!("1")), ("false", json!(1))] {
        let mut p = NativeParser::new(config.clone());
        p.feed(&format!(
            "{PREFIX} parameter name='limit' string='{flag}'>1</｜DSML｜ parameter>\
             </｜DSML｜ invoke></｜DSML｜ calls>"
        ))
        .unwrap();
        let output = p.finish().unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&output.calls[0].arguments).unwrap(),
            json!({"limit":value})
        );
    }
}

#[test]
fn closed_schema_parameter_names_constrain_prefixes_before_the_quote() {
    let tok = pieces_vocab(&[
        "pattern",
        "path",
        "pat",
        "h\"",
        "tern\"",
        "pattern\"",
        "name='pattern'",
        "name='path'",
        " name=\"pattern",
        " name=\"pa",
        "parameter name='pattern'",
        "parameter name='path'",
        "x",
        "name=pattern>",
        "  'pattern'",
        " \"pa",
        "\"path\">",
    ]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    let properties = serde_json::json!({"path": {}, "i": {}});
    for (schema, closed) in [
        (
            serde_json::json!({"properties": properties, "additionalProperties": false}),
            true,
        ),
        (serde_json::json!({"properties": properties}), false),
        (
            serde_json::json!({"properties": properties, "additionalProperties": true}),
            false,
        ),
        (
            serde_json::json!({"properties": properties, "additionalProperties": false,
                           "patternProperties": {"^p": {}}}),
            false,
        ),
    ] {
        let mut config = ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        });
        config.declared_tools = Some(vec!["glob".into(), "other".into()]);
        config.schemas = Some(std::sync::Arc::new(serde_json::Map::from_iter([
            ("glob".into(), schema),
            ("other".into(), serde_json::json!({})),
        ])));
        for (tool, restrict) in [("glob", closed), ("other", false)] {
            for (header, probes) in [
                ("", &[(10, false), (11, true)][..]),
                ("parameter ", &[(6, false), (7, true), (13, false)]),
                ("parameter string='true'", &[(8, false), (9, true)]),
                ("parameter name= ", &[(14, false), (15, true), (16, true)]),
                ("parameter name='", &[(0, false), (1, true), (2, true)]),
                ("parameter name=\"pat", &[(3, true), (4, false)]),
            ] {
                let mut state = NativeParser::new(config.clone());
                state
                    .feed(&format!(
                        "<｜DSML｜ calls><｜DSML｜ invoke name='{tool}'><｜DSML｜{header}"
                    ))
                    .unwrap();
                let mut row = [!(1u32 << 12)];
                vocab.write_mask(&state, &[], &[], &mut row);
                assert!(!bit(&row, 12), "must not reset an upstream veto");
                for &(id, legal) in probes {
                    let expected = legal || !restrict;
                    assert_eq!(bit(&row, id), expected, "{tool} {header:?} token {id}");
                    assert_eq!(
                        state.dsml_allows_piece(tok.token_bytes_slice(id as u32).unwrap(), false),
                        expected
                    );
                }
            }
        }
    }
}

#[test]
fn closed_schema_unquoted_name_prefixes() {
    const PREFIX: &str = "<｜DSML｜ calls><｜DSML｜ invoke name='glob'><｜DSML｜";
    const CLOSE: &str = "</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.declared_tools = Some(vec!["glob".into()]);
    config.schemas = Some(std::sync::Arc::new(serde_json::Map::from_iter([(
        "glob".into(),
        serde_json::json!({"type":"object","properties":{"path":{"type":"string"},"i":{}},
                           "additionalProperties":false}),
    )])));
    for (name, legal) in [("path", true), ("pattern", false)] {
        for before_end in [
            format!(" parameter name={name}"),
            format!(" parameter name=  {name}"),
            format!(" parameter string='true' name ={name} "),
            format!(" parameter name={name} string=\"true\""),
        ] {
            // The publication parser really emits the unquoted key; it does
            // not rename unknown keys or convert the header into content.
            let mut publication = NativeParser::new(config.clone());
            publication
                .feed(&format!("{PREFIX}{before_end}>src{CLOSE}"))
                .unwrap();
            let call = &publication.finish().unwrap().calls[0];
            let args: serde_json::Value = serde_json::from_str(&call.arguments).unwrap();
            assert_eq!(args.as_object().unwrap().len(), 1);
            assert_eq!(args[name], "src");

            for at in 0..=before_end.len() {
                let mut state = NativeParser::new(config.clone());
                state.feed(PREFIX).unwrap();
                state.feed_kind(&before_end[..at], false).unwrap();
                let piece = format!("{}>src", &before_end[at..]);
                // After `patt` the supplied prefix is already dead. Do not
                // turn recovery into an empty sampling distribution.
                let allow = legal || before_end[..at].contains("patt");
                assert_eq!(state.dsml_allows_piece(piece.as_bytes(), false), allow);
                let tok = pieces_vocab(&[&piece]);
                let vocab = DsmlMaskVocabulary::new(&tok);
                let mut rows = [0; 2];
                vocab
                    .write_draft_masks(&state, &[], &[], &[0], &mut rows, 1)
                    .unwrap();
                assert_eq!(bit(&rows, 0), allow, "{before_end:?} split {at}");
                if !allow {
                    assert_eq!(rows[1], u32::MAX, "rejected draft has no successor");
                }
            }
        }
    }

    let mut state = NativeParser::new(config.clone());
    state.feed(PREFIX).unwrap();
    state.feed(" parameter name=").unwrap();
    let tok = pieces_vocab(&["pat", "tern", "h", "h</", "h>", "pattern", "i", "h<no"]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    let mut rows = [0; 3];
    vocab
        .write_draft_masks(&state, &[], &[], &[0, 1], &mut rows, 1)
        .unwrap();
    assert_eq!(rows[0] & 0xff, 0b0100_0001, "path prefix or exact i");
    assert_eq!(rows[1] & 0xff, 0b0001_1100, "finish path, not pattern");
    assert_eq!(rows[2], u32::MAX);
    state.feed_kind("pat", false).unwrap();
    assert!(state.dsml_allows_piece(b"h</", false));
    assert!(
        !state.dsml_allows_piece(b"h</", true),
        "added '<' is not control"
    );

    // With a missing opening `>`, the authentic close delimits the key:
    // `path</｜DSML｜ parameter` must not be tested as an unquoted name.
    let mut state = NativeParser::new(config);
    state.feed(PREFIX).unwrap();
    state.feed(" parameter name=path</｜DSML｜").unwrap();
    let tok = pieces_vocab(&[" parameter>"]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    let mut row = [u32::MAX];
    vocab.write_mask(&state, &[], &[], &mut row);
    assert!(state.dsml_allows_piece(b" parameter>", false));
    assert!(bit(&row, 0));
}

#[test]
fn name_assignment_prefix_uses_keys_reachable_with_that_delimiter() {
    let tok = pieces_vocab(&["=a", "='a", "=\"a", "=p", "='p", "=\"p", "=z", " =Âł'a"]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    let mut config = parser().config().clone();
    config.schemas = Some(std::sync::Arc::new(serde_json::Map::from_iter([(
        "respond".into(),
        serde_json::json!({"properties":{"a'b":{}, "p x":{}}, "additionalProperties":false}),
    )])));
    let mut state = NativeParser::new(config);
    state
        .feed("<｜DSML｜ calls><｜DSML｜ invoke name='respond'><｜DSML｜ parameter name")
        .unwrap();
    let mut row = [u32::MAX];
    vocab.write_mask(&state, &[], &[], &mut row);
    // The apostrophe excludes the first key only under single quotes.
    // Whitespace excludes the second key only in an unquoted value.
    for (id, allowed) in [true, false, true, false, true, true, false, false]
        .into_iter()
        .enumerate()
    {
        assert_eq!(bit(&row, id), allowed, "token {id}");
    }
}

#[test]
fn whitespace_before_bare_parameter_names_matches_publication_in_packed_rows() {
    // Âł is the byte-BPE spelling of U+00A0, a non-ASCII space.
    let tok = pieces_vocab(&[
        " path",
        " bogus",
        " pa",
        "th",
        "ttern",
        " ",
        "Âłpa",
        "Âłbogus",
        "Âł",
    ]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    for closed in [true, false] {
        let mut config = parser().config().clone();
        config.schemas = Some(std::sync::Arc::new(serde_json::Map::from_iter([(
            "respond".into(),
            serde_json::json!({"properties":{"path":{}}, "additionalProperties":!closed}),
        )])));
        let mut state = NativeParser::new(config);
        state
            .feed("<｜DSML｜ calls><｜DSML｜ invoke name='respond'><｜DSML｜ parameter name=")
            .unwrap();
        for (drafts, published_key, first_invalid) in [
            (&[0][..], "path", None),
            (&[1], "bogus", Some(0)),
            (&[2, 3], "path", None),
            (&[2, 4], "pattern", Some(1)),
            (&[5, 1], "bogus", Some(1)),
            (&[6, 3], "path", None),
            (&[7], "bogus", Some(0)),
            (&[8, 0], "path", None),
        ] {
            let mut rows = vec![0; drafts.len() + 1];
            vocab
                .write_draft_masks(&state, &[], &[], drafts, &mut rows, 1)
                .unwrap();
            let mut publication = state.clone();
            for (pos, &id) in drafts.iter().enumerate() {
                let bytes = tok.token_bytes_slice(id).unwrap();
                let allowed = !closed || first_invalid != Some(pos);
                assert_eq!(
                    bit(&rows[pos..], id as usize),
                    allowed,
                    "{drafts:?} at {pos}"
                );
                assert_eq!(publication.dsml_allows_piece(bytes, false), allowed);
                if !allowed {
                    assert_eq!(rows[pos + 1], u32::MAX, "unreachable bonus");
                }
                // Feed even vetoed tokens: the wire parser publishes the
                // trimmed name, independently of the sampling guard.
                publication
                    .feed_kind(std::str::from_utf8(bytes).unwrap(), false)
                    .unwrap();
            }
            publication
                .feed(">v</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>")
                .unwrap();
            let out = publication.finish().unwrap();
            let args: serde_json::Value = serde_json::from_str(&out.calls[0].arguments).unwrap();
            assert_eq!(args, serde_json::json!({(published_key): "v"}));
        }
    }
}

#[test]
fn packed_before_value_split_scalar_matches_joined_bare_name() {
    // Each ordinary continuation is sampled both from a committed byte tail
    // and after the draft itself supplied that tail.
    for (scalar, split, head, rest) in [
        ("é", 1, "Ã", "©"),
        ("€", 1, "â", "Ĥ¬"),
        ("€", 2, "âĤ", "¬"),
        ("😀", 1, "ð", "ŁĺĢ"),
        ("😀", 2, "ðŁ", "ĺĢ"),
        ("😀", 3, "ðŁĺ", "Ģ"),
    ] {
        let key = format!("{scalar}key");
        let full = format!("{rest}key>");
        let tok = pieces_vocab(&[head, rest, &full, "key>", "bogus"]);
        let vocab = DsmlMaskVocabulary::new(&tok);
        let tail = &scalar.as_bytes()[..split];
        assert_eq!(tok.token_bytes_slice(0).unwrap(), tail);
        assert_eq!(
            tok.token_bytes_slice(1).unwrap(),
            &scalar.as_bytes()[split..]
        );
        for (property, open, allowed) in [
            (key.as_str(), false, true),
            ("path", false, false),
            ("path", true, true),
        ] {
            let mut config = parser().config().clone();
            config.schemas = Some(std::sync::Arc::new(serde_json::Map::from_iter([(
                "respond".into(),
                serde_json::json!({"properties":{(property):{}}, "additionalProperties":open}),
            )])));
            let mut state = NativeParser::new(config);
            state
                .feed("<｜DSML｜ calls><｜DSML｜ invoke name='respond'><｜DSML｜ parameter name=")
                .unwrap();
            let mut rows = [0; 3];
            vocab
                .write_draft_masks(&state, &[], &[], &[0, 1], &mut rows, 1)
                .unwrap();
            assert!(bit(&rows, 0), "incomplete draft head {tail:x?}");
            let mut committed = [0; 2];
            vocab
                .write_draft_masks(&state, tail, &[], &[1], &mut committed, 1)
                .unwrap();
            assert_eq!(committed, rows[1..]);
            for (id, joined) in [(1, scalar.to_owned()), (2, format!("{key}>"))] {
                assert_eq!(state.dsml_allows_piece(joined.as_bytes(), false), allowed);
                assert_eq!(
                    bit(&committed, id),
                    allowed,
                    "{joined} vs {property}, open={open}"
                );
            }
            if allowed {
                assert!(bit(&rows[2..], 3), "reachable key suffix");
                if !open {
                    assert!(!bit(&rows[2..], 4), "bonus follows the scalar prefix");
                }
            } else {
                assert_eq!(rows[2], u32::MAX, "vetoed draft leaves bonus unreachable");
            }
        }
    }
}

#[test]
fn packed_before_value_split_space_rechecks_remainder_and_preserves_uncertain_bytes() {
    let tok = pieces_vocab(&["łpath", "łbogus", "ł'path'", "ł", "x", "łÃ"]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    let mut config = parser().config().clone();
    config.schemas = Some(std::sync::Arc::new(serde_json::Map::from_iter([(
        "respond".into(),
        serde_json::json!({"properties":{"path":{}}, "additionalProperties":false}),
    )])));
    let mut state = NativeParser::new(config);
    state
        .feed("<｜DSML｜ calls><｜DSML｜ invoke name='respond'><｜DSML｜ parameter name=")
        .unwrap();
    let mut rows = [0; 2];
    vocab
        .write_draft_masks(&state, &[0xc2], &[], &[1], &mut rows, 1)
        .unwrap();
    for (id, suffix) in ["path", "bogus", "'path'", ""].iter().enumerate() {
        let joined = format!("\u{a0}{suffix}");
        let allowed = state.dsml_allows_piece(joined.as_bytes(), false);
        assert_eq!(allowed, id != 1);
        assert_eq!(bit(&rows, id), allowed, "{joined:?}");
    }
    assert!(bit(&rows, 4), "malformed C2 78 stays conservative");
    assert!(bit(&rows, 5), "incomplete C2 A0 C3 stays conservative");
    assert_eq!(rows[1], u32::MAX);
}

#[test]
fn split_scalar_after_exact_bare_name_can_delimit_or_extend_it() {
    let tok = pieces_vocab(&["Â", "ł", "¡", "¡x>", "¡bad", "¢", "x"]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    let mut config = parser().config().clone();
    config.starts_in_tool_calls = true;
    config.require_call = true;
    config.declared_tools = Some(vec!["go".into(), "go¡x".into()]);
    let mut state = NativeParser::new(config);
    state.feed("<｜DSML｜invoke name=go").unwrap();
    let mut rows = [0; 3];
    vocab
        .write_draft_masks(&state, &[], &[], &[0, 5], &mut rows, 1)
        .unwrap();
    assert!(bit(&rows, 0), "C2 can start a delimiter or a longer name");
    let mut row = [u32::MAX];
    vocab.write_mask(&state, &[0xc2], &[], &mut row);
    assert_eq!(row[0], rows[1]);
    for (id, joined, expected) in [
        (1, "\u{a0}", true),
        (2, "¡", true),
        (3, "¡x>", true),
        (4, "¡bad", false),
        (5, "¢", false),
    ] {
        assert_eq!(state.dsml_allows_piece(joined.as_bytes(), false), expected);
        assert_eq!(bit(&row, id), expected, "{joined:?}");
    }
    assert!(bit(&row, 6), "malformed C2 78 stays conservative");
    assert_eq!(rows[2], u32::MAX, "no successor after a rejected draft");
}

#[test]
fn closed_schema_unquoted_utf8_and_literal_less_than() {
    let mut config = parser().config().clone();
    config.schemas = Some(std::sync::Arc::new(serde_json::Map::from_iter([(
        "respond".into(),
        serde_json::json!({"properties":{"café":{},"cat<path":{}}, "additionalProperties":false}),
    )])));
    let mut state = NativeParser::new(config);
    state
        .feed("<｜DSML｜ calls><｜DSML｜ invoke name='respond'><｜DSML｜ parameter name=ca")
        .unwrap();
    let tok = pieces_vocab(&["fÃ", "©>", "t<path>", "t<", "t", "x"]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    let mut rows = [0; 3];
    vocab
        .write_draft_masks(&state, &[], &[], &[0, 1], &mut rows, 1)
        .unwrap();
    assert_eq!(rows[0] & 0x3f, 0b011101);
    assert_eq!(rows[1] & 0x3f, 0b000010, "split U+00E9, then close");
    assert!(state.dsml_allows_piece(b"t<path>", false));
    state.feed_kind("t<path>v", false).unwrap();
    state
        .feed("</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>")
        .unwrap();
    let args: serde_json::Value =
        serde_json::from_str(&state.finish().unwrap().calls[0].arguments).unwrap();
    assert_eq!(args, serde_json::json!({"cat<path":"v"}));
}

#[test]
fn packed_closed_schema_preserves_split_utf8_and_stops_at_rejection() {
    let tok = pieces_vocab(&["Ã", "©", "x", "'", "©'"]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.schemas = Some(std::sync::Arc::new(serde_json::Map::from_iter([(
        "glob".into(),
        serde_json::json!({"properties": {"é": {}}, "additionalProperties": false}),
    )])));
    config.declared_tools = Some(vec!["glob".into()]);
    let mut state = NativeParser::new(config);
    state
        .feed("<｜DSML｜ calls><｜DSML｜ invoke name='glob'><｜DSML｜ parameter name='")
        .unwrap();
    let mut rows = [0; 3];
    vocab
        .write_draft_masks(&state, &[], &[], &[0, 2], &mut rows, 1)
        .unwrap();
    assert_eq!(rows[0], 1, "only C3 starts é");
    assert_eq!(
        rows[1],
        (1 << 1) | (1 << 4),
        "A9 may finish é with or without a quote"
    );
    assert_eq!(
        rows[2],
        u32::MAX,
        "rejected 'x' leaves the bonus unreachable"
    );
    state.feed_kind("é'>v</", false).unwrap();
    state
        .feed("｜DSML｜ parameter><｜DSML｜ parameter name='")
        .unwrap();
    let mut row = [u32::MAX];
    vocab.write_mask(&state, &[], &[], &mut row);
    assert!(
        bit(&row, 2),
        "all declared keys are used: retain syntax-only recovery"
    );
}

#[test]
fn closing_header_pieces_respect_prior_keys_and_preserve_existing_vetoes() {
    let pieces = [">", " name='used'>", " name='new'>", " other='x'>"];
    let tok = pieces_vocab(&pieces);
    let vocab = DsmlMaskVocabulary::new(&tok);
    let start = "<｜DSML｜calls><｜DSML｜invoke name='respond'>";
    let prior = "<｜DSML｜parameter name='used'>x</｜DSML｜parameter>";
    for (prior, attrs, expected) in [
        ("", " ", 0b0110),
        (prior, " ", 0b0100),
        (prior, " name='fresh' ", 0b1001),
    ] {
        let mut state = parser();
        state.feed(start).unwrap();
        state.feed(prior).unwrap();
        state.feed("<｜DSML｜parameter").unwrap();
        state.feed_kind(attrs, false).unwrap();
        for initial in [u32::MAX, 0b1010] {
            let mut row = [initial];
            vocab.write_mask(&state, &[], &[], &mut row);
            assert_eq!(row[0] & 15, initial & expected, "{prior:?} {attrs:?}");
        }
    }
}

#[test]
fn unfinished_keys_require_equals_before_the_actual_tag_close() {
    // A single sampled piece can span the close and payload: an `=` in the
    // payload cannot finish the key, while a quoted `>` cannot close the tag.
    let pieces = [">", ">x=y", "='ok'>", "='used'>", "='a>b'>"];
    let tok = pieces_vocab(&pieces);
    let vocab = DsmlMaskVocabulary::new(&tok);
    for (attrs, expected) in [(" name", 0b10100), (" name='fresh' key", 0b11100)] {
        let mut state = parser();
        state.feed("<｜DSML｜calls><｜DSML｜invoke name='respond'><｜DSML｜parameter name='used'>x</｜DSML｜parameter><｜DSML｜parameter").unwrap();
        state.feed_kind(attrs, false).unwrap();
        for initial in [u32::MAX, 0b10111] {
            let mut row = [initial];
            vocab.write_mask(&state, &[], &[], &mut row);
            assert_eq!(row[0] & 31, initial & expected, "{attrs:?}");
        }
    }
}

#[test]
fn confirmed_tag_gaps_allow_only_whitespace_and_provenance_correct_markers() {
    let tok = Tokenizer::from_json(br#"{"model":{"type":"BPE","vocab":{"x":0,"<":1,"</":2,"parameter":3,"invoke":4,"invoke>junk":5,"calls>junk":6,"bad":7}},"added_tokens":[{"id":8,"content":"MARK","special":false}]}"#).unwrap();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let invoke = "<｜DSML｜calls><｜DSML｜invoke name='respond'>";
    for (before, allowed) in [
        (invoke.to_owned(), vec![1, 2]),
        (format!("{invoke}<｜DSML｜"), vec![3]),
        (format!("{invoke}</｜DSML｜"), vec![4]),
        (format!("{invoke}</｜DSML｜invoke><｜DSML｜"), vec![4]),
        (format!("{invoke}</｜DSML｜invoke></｜DSML｜"), vec![6]),
        (
            "<｜DSML｜invoke name='respond'></｜DSML｜".to_owned(),
            vec![4, 5],
        ),
    ] {
        let mut state = parser();
        state.feed(&before).unwrap();
        let mut row = [u32::MAX];
        vocab.write_mask(&state, &[], &[], &mut row);
        for id in 0..9 {
            assert_eq!(bit(&row, id), allowed.contains(&id), "{before} id {id}");
        }
    }
    let tok = pieces_vocab(&[">", " name='bash'>", " name='bash' name='bash'>"]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    let mut state = parser();
    state
        .feed(&format!("{invoke}</｜DSML｜invoke><｜DSML｜invoke"))
        .unwrap();
    let mut row = [u32::MAX];
    vocab.write_mask(&state, &[], &[], &mut row);
    assert_eq!(row[0] & 7, 2, "split invoke header needs exactly one name");
    // Ordinary bytes which finish a multi-token nonbreaking space remain
    // legal. The same continuation with stray prose does not.
    let tok = pieces_vocab(&["Â", "ł", "łx", "ł<", "x"]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    let mut state = parser();
    state.feed(invoke).unwrap();
    let mut tail = Vec::new();
    vocab.advance_token(&mut state, &mut tail, 0).unwrap();
    assert_eq!(tail, [0xc2]);
    let mut row = [u32::MAX];
    vocab.write_mask(&state, &tail, &[], &mut row);
    assert_eq!(row[0] & 31, (1 << 1) | (1 << 3));
}

#[test]
fn merged_invoke_close_checks_the_body_in_scalar_and_conditional_rows() {
    const OUTER: &str = "<｜DSML｜calls><｜DSML｜invoke name='respond'></｜DSML｜invoke>";
    // Byte-BPE spellings: Ċ is newline, Â is C2, ł is A0, ï½ľ is ｜.
    let tok = pieces_vocab(&[
        ">", ">x", ">Ċ<", "> </", "> <x", "><ï½ľ", ">Â", ">Âł", ">Âłx", "ł", "łx", "'", "'>Ċ",
        "'>x",
    ]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    let known = [0, 2, 3, 6, 7];
    for (prefix, suffix, body_is_gap) in [
        (OUTER, "<｜DSML｜invoke name='respond'", true),
        (OUTER, "<｜DSML｜invoke name='other'", false),
        ("<｜DSML｜calls>", "<｜DSML｜invoke name='respond'", false),
        (
            "<｜DSML｜calls><｜DSML｜invoke name='respond'>",
            "<｜DSML｜parameter name='p'",
            false,
        ),
    ] {
        let mut state = parser();
        state.feed(prefix).unwrap();
        state.feed(suffix).unwrap();
        let mut row = [u32::MAX];
        vocab.write_mask(&state, &[], &[], &mut row);
        for id in 0..9 {
            assert_eq!(
                bit(&row, id),
                !body_is_gap || known.contains(&id),
                "{prefix}{suffix}, id={id}"
            );
        }
    }

    // Q supplies the final quote. At the *next* target position a token
    // that closes the header can leave either a bad body or a pending NBSP.
    let mut state = parser();
    state.feed(OUTER).unwrap();
    state.feed("<｜DSML｜invoke name='respond").unwrap();
    for candidate in [1, 6] {
        let mut rows = [0; 3];
        vocab
            .write_draft_masks(&state, &[], &[], &[11, candidate], &mut rows, 1)
            .unwrap();
        assert!(bit(&rows[..1], 11));
        assert!(bit(&rows[..1], 12), "quote, close, newline");
        assert!(!bit(&rows[..1], 13), "quote, close, stray text");
        for id in 0..9 {
            assert_eq!(bit(&rows[1..2], id), known.contains(&id), "id={id}");
        }
        if candidate == 1 {
            assert_eq!(rows[2], u32::MAX, "unreachable after rejected proposal");
        } else {
            assert!(bit(&rows[2..], 9), "A0 completes whitespace");
            assert!(!bit(&rows[2..], 10), "stray text after NBSP");
        }
    }
}

#[test]
fn pending_bytes_can_decide_whether_an_invoke_body_is_text() {
    let mut cfg = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    cfg.declared_tools = Some(vec!["ré".into()]);
    let mut state = NativeParser::new(cfg);
    state
        .feed("<｜DSML｜calls><｜DSML｜invoke name='ré'></｜DSML｜invoke><｜DSML｜invoke name='r")
        .unwrap();
    // A9 closes the pending C3 as é. A8 closes it as è (undeclared).
    let tok = pieces_vocab(&["©'>x", "¨'>x", "©'>Ċ"]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    for (tail, expected) in [(&[][..], 0b111), (&[0xc3][..], 0b110)] {
        let mut row = [u32::MAX];
        vocab.write_mask(&state, tail, &[], &mut row);
        assert_eq!(row[0] & 7, expected);
    }
}

#[test]
fn gap_intersection_preserves_prior_vetoes_and_clears_stride_padding() {
    // Both spaces and merged whitespace + '<' can start the next tag. IDs
    // span distant words; missing IDs and signed stride padding are not tokens.
    let tok = Tokenizer::from_json(
        r#"{"model":{"type":"BPE","vocab":{"x":0,"Ġ":33,"Ġ<":65,"</":3201}},
            "added_tokens":[{"id":4097,"content":"EOS","special":true}]}"#
            .as_bytes(),
    )
    .unwrap();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let state = prompt_forced_parser();
    let mut row = vec![u32::MAX; 135];
    row[1] &= !(1 << 1); // Earlier sampler constraint vetoed standalone space.
    vocab.write_mask(&state, &[], &[4097], &mut row);
    let mut expected = vec![0; row.len()];
    expected[2] = 1 << 1; // Only " <"; closing before the first invoke is illegal.
    assert_eq!(row, expected);
}

#[test]
fn ordinary_lookalike_after_value_close_does_not_commit_a_sibling() {
    let mut state = parser();
    state.feed("<｜DSML｜calls><｜DSML｜invoke name='respond'><｜DSML｜parameter name='x' string='true'>literal </｜DSML｜parameter>").unwrap();
    let literal = "<｜DSML｜parameter name='x'>";
    state.feed_kind(literal, false).unwrap();
    state
        .feed("</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜calls>")
        .unwrap();
    let call = &state.finish().unwrap().calls[0];
    let args: serde_json::Value = serde_json::from_str(&call.arguments).unwrap();
    assert_eq!(args["x"], format!("literal </｜DSML｜parameter>{literal}"));
}

fn check_packed_prefixes(tok: &Tokenizer, signed: bool) {
    let vocab = DsmlMaskVocabulary::new(tok);
    let words = 4040;
    assert!(tok.id_bound() <= words * 32);
    let eos = tok.special_id("<｜end▁of▁sentence｜>").unwrap();
    let other_stop = tok.encode("x").unwrap()[0];
    let prefix = "<｜DSML｜ calls><｜DSML｜ invoke name=\"respond\"><｜DSML｜ parameter name=\"command\" string=\"true\">X</｜DSML｜ parameter>";
    for (suffix, expected) in [
        ("<｜DSML｜ parameter name=\"i\" string=\"true\">xxxx", 1),
        ("<｜DSML｜ parameter name=\"command", 137),
        ("<｜DSML｜ parameter name=\"commander", 1),
        ("</｜DSML｜ invoke><｜DSML｜ invoke name=\"respond\"><｜DSML｜ parameter name=\"command", 1),
        ("</｜DSML｜ invoke></｜DSML｜ calls>", 0),
    ] {
        let text = format!("{prefix}{suffix}");
        let ids = tok.encode(&text).unwrap();
        let mut serial = parser();
        let mut tail = Vec::new();
        let mut rows = vec![0; 8 * words];
        let mut oracle = vec![u32::MAX; words];
        for proposals in ids.chunks(7) {
            let span = (proposals.len() + 1) * words;
            vocab.write_draft_masks(&serial, &tail, &[eos], proposals, &mut rows[..span], words).unwrap();
            for (position, got) in rows[..span].chunks_exact(words).enumerate() {
                oracle.fill(u32::MAX);
                vocab.write_mask(&serial, &tail, &[eos], &mut oracle);
                assert!(oracle == got, "target row {position} disagrees on {suffix}");
                if let Some(&id) = proposals.get(position) {
                    let piece = std::str::from_utf8(tok.token_bytes_slice(id).unwrap()).unwrap();
                    serial.feed_kind(piece, tok.is_added(id)).unwrap();
                }
            }
        }
        let denied: u32 = oracle.iter().map(|word| word.count_zeros()).sum();
        if suffix.ends_with('>') || suffix.ends_with("xxxx") {
            assert_eq!(denied, expected, "{suffix}");
        } else {
            // For an open name, the sparse packed index must agree with the
            // byte-level validator, including merged malformed tag ends.
            for id in 0..tok.id_space() {
                let Some(bytes) = tok.token_bytes_slice(id) else { continue };
                let allowed = id != eos && (tok.is_special(id)
                    || serial.dsml_allows_piece(bytes, tok.is_added(id)));
                assert_eq!(bit(&oracle, id as usize), allowed, "{suffix}, id={id}");
            }
        }
        if expected == 137 {
            if signed {
                // Preserve r3's exact duplicate/EOS witness independent of
                // additional malformed-header vetoes in the same row.
                let mut duplicate = vec![u32::MAX; words];
                for id in 0..tok.id_space() {
                    if id == eos || (!tok.is_special(id) && tok.token_bytes_slice(id)
                        .is_some_and(|b| b.starts_with(b"\""))) {
                        duplicate[id as usize / 32] &= !(1 << (id % 32));
                    }
                }
                assert_eq!(duplicate.iter().map(|w| w.count_zeros()).sum::<u32>(), 137);
                assert_eq!(duplicate.iter().filter(|&&w| w != u32::MAX).count(), 134);
                assert!(oracle.iter().zip(&duplicate).all(|(all, dup)| all & dup == *all));
            }
            let quote = tok.encode("\"").unwrap()[0];
            assert_eq!(oracle[quote as usize / 32] & (1 << (quote % 32)), 0);
            // Q can propose the illegal delimiter. Its suffix must not poison
            // the live parser or leave an invalid normalization for the lane.
            vocab.write_draft_masks(&serial, &tail, &[eos, other_stop], &[quote], &mut rows[..2*words], words).unwrap();
            assert_eq!(rows[other_stop as usize / 32] & (1 << (other_stop % 32)), 0);
            assert!(rows[words..2*words].iter().all(|&w| w == u32::MAX));
            for id in tok.encode("er").unwrap() {
                vocab.advance_token(&mut serial, &mut tail, id).unwrap();
            }
            vocab.write_draft_masks(&serial, &tail, &[eos], &[], &mut rows[..words], words).unwrap();
            assert_ne!(rows[quote as usize / 32] & (1 << (quote % 32)), 0);
        }
    }
}

#[test]
fn packed_draft_prefixes_match_serial_including_bonus_and_rejection() {
    check_packed_prefixes(&recipe_tokenizer(), false);
    if let Some(tok) = signed_packed_tokenizer() {
        check_packed_prefixes(&tok, true);
    }
}

fn signed_packed_tokenizer() -> Option<Tokenizer> {
    // The checked-in tokenizer prunes unused added tokens. With the actual
    // frontend asset, also require the exact ID and word counts from r3.
    let path = std::env::var_os("PACKED_GRAMMAR_TOKENIZER")?;
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(
        hex::encode(Sha256::digest(&bytes)),
        "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
    );
    Some(Tokenizer::from_json(&bytes).unwrap())
}

// Sparse IDs keep two stop words and a padding word in the comparisons. The
// byte-BPE spelling ï½ľ decodes to ｜; unlike ID 40 it carries no provenance.
fn value_vocab() -> Tokenizer {
    Tokenizer::from_json(
        r#"{
        "model":{"type":"BPE","vocab":{
            "word":0,"/":1,"</":2,"ï½ľDSMLï½ľ":3,"Ġparameter>":4,
            "Ã©":5,"Ã":6,"©":7,"Ā":8,"stop":9,"Ġinvoke>":10,"Ġcalls>":11
        }},
        "added_tokens":[{"id":40,"content":"｜DSML｜","special":false},
                        {"id":41,"content":"｜DSML｜｜DSML｜","special":false},
                        {"id":42,"content":"EOS","special":true}]
    }"#
        .as_bytes(),
    )
    .unwrap()
}

#[test]
fn unconfirmed_outer_certifies_plain_spelling_but_not_an_added_invoke() {
    use ember_core::tool_parser::DraftMaskRows;
    let tok = value_vocab();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let index = vocab.draft_mask_index();
    let mut state = parser();
    state.feed("<｜DSML｜ calls>").unwrap();
    state.feed_kind("<", false).unwrap();

    // Same marker bytes as ID 40 but spelled by ordinary BPE.
    let drafts = [3, 10, 0, 0, 0, 0, 0];
    let cert = index
        .certify_draft_masks(&state, &[], &[42], 7, 64)
        .unwrap();
    assert_eq!(cert.validate(&drafts, 2, 16), Some(DraftMaskRows::AllOnes));
    assert_eq!(cert.validate(&[40, 10, 0, 0, 0, 0, 0], 2, 16), None);
    let mut trial = state.clone();
    let mut tail = Vec::new();
    for pos in 0..=drafts.len() {
        let mut row = [u32::MAX; 2];
        vocab.write_mask(&trial, &tail, &[42], &mut row);
        assert_eq!(row, [u32::MAX; 2]);
        if let Some(&id) = drafts.get(pos) {
            vocab.advance_token(&mut trial, &mut tail, id).unwrap();
        }
    }

    vocab.advance_token(&mut state, &mut tail, 40).unwrap();
    assert!(index
        .certify_draft_masks(&state, &tail, &[42], 7, 64)
        .is_none());
    state.feed_kind(" invoke name='respond'>", false).unwrap();
    let mut row = [u32::MAX; 2];
    vocab.write_mask(&state, &tail, &[42], &mut row);
    assert!(!bit(&row, 42));
}

fn prompt_forced_parser() -> NativeParser {
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.declared_tools = Some(vec!["respond".into()]);
    config.starts_in_tool_calls = true;
    config.require_call = true;
    config.reject_duplicate_parameters = true;
    NativeParser::new(config)
}

#[test]
fn forced_initial_gap_packed_rows_track_exact_prefix_and_rejection() {
    let tok = Tokenizer::from_json(
        r#"{"model":{"type":"BPE","vocab":{
            "prose":0,"Ġ":1,"<":2,"/":3,"</":4,"ï½ľDSMLï½ľ":5,
            "ĠinvokeĠname='respond'>":6,"Ġparameter":7,"Ġcalls>":8,
            "stop":9,"Â":10,"ł<":11,"ł</":12,"Ġ</":13
        }},"added_tokens":[{"id":40,"content":"｜DSML｜","special":false},
                          {"id":42,"content":"EOS","special":true}]}"#
            .as_bytes(),
    )
    .unwrap();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let state = prompt_forced_parser();
    // The opening '<' is plain; the identically spelled marker IDs 5/40
    // differ solely by provenance. A close is illegal at the earliest byte
    // that distinguishes it, even when merged with preceding whitespace.
    let probes = [
        (&[][..], &[1, 2, 10][..]),
        (&[10][..], &[11][..]),
        (&[1, 2][..], &[40][..]),
        (&[2, 40][..], &[1, 6][..]), // space may begin the spaced ` invoke` spelling
        (&[2, 40, 6][..], &[1, 2, 4, 10, 13][..]),
    ];
    for (drafts, allowed) in probes {
        let mut plane = vec![0; 3 * (drafts.len() + 1)];
        vocab
            .write_draft_masks(&state, &[], &[9, 42], drafts, &mut plane, 3)
            .unwrap();
        let bonus = &plane[3 * drafts.len()..];
        for id in (0..=13).chain([40, 42]) {
            assert_eq!(bit(bonus, id), allowed.contains(&id), "{drafts:?} id={id}");
        }
        assert_eq!(
            compare_value_rows(&vocab, &state, &[], drafts),
            (drafts.len(), false)
        );
    }
    for (drafts, accepted) in [
        (&[0, 2, 40][..], 0),   // prose
        (&[4, 40, 8][..], 0),   // empty close
        (&[2, 3, 40][..], 1),   // split empty close
        (&[2, 5, 6][..], 1),    // ordinary lookalike
        (&[10, 12, 40][..], 1), // whitespace + close across UTF-8 pieces
        (&[2, 40, 7][..], 2),   // parameter rather than invoke
        (&[1, 42][..], 1),      // stop after leading whitespace
    ] {
        assert_eq!(
            compare_value_rows(&vocab, &state, &[], drafts),
            (accepted, true),
            "{drafts:?}"
        );
    }
}

#[test]
fn forced_single_call_vetoes_discarded_invoke_at_each_packed_position() {
    let tok = Tokenizer::from_json(
        r#"{"model":{"type":"BPE","vocab":{
            "Ġ":0,"<":1,"/":2,"calls>ok":3,"invokeĠname='respond'>":4,"stop":5
        }},"added_tokens":[{"id":6,"content":"｜DSML｜","special":false},
                          {"id":7,"content":"noop","special":true}]}"#
            .as_bytes(),
    )
    .unwrap();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let first = "<｜DSML｜calls><｜DSML｜invoke name='respond'></｜DSML｜invoke>";
    for (parallel, required, selected, allow_invoke) in [
        (false, true, false, false),
        (false, false, true, false),
        (true, true, false, true),
        (false, false, false, true),
    ] {
        let mut config = ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        });
        config.allow_parallel = parallel;
        config.require_call = required;
        config.selected_tool = selected.then(|| "respond".into());
        config.declared_tools = Some(vec!["respond".into()]);
        for pos in 0..8 {
            let mut state = NativeParser::new_mask_only(config.clone());
            state.feed(first).unwrap();
            let mut drafts = [0; 7];
            if pos == 0 {
                state.feed("<").unwrap();
            } else {
                drafts[pos - 1] = 1;
            }
            if pos < 7 {
                drafts[pos] = 6;
            }
            let mut plane = [0; 8];
            vocab
                .write_draft_masks(&state, &[], &[5], &drafts, &mut plane, 1)
                .unwrap();
            let row = plane[pos];
            assert_eq!(row & (1 << 6) != 0, allow_invoke, "target[{pos}]");
            assert_ne!(row & (1 << 2), 0, "outer close");
            assert_ne!(row & (1 << 7), 0, "invisible");
            assert_eq!(row & (1 << 5), 0, "stop inside frame");
            if !allow_invoke {
                assert!(plane[pos + 1..].iter().all(|&word| word == u32::MAX));
            }
        }
        if !allow_invoke {
            // The rejected branch enters Discard and drops even the prose
            // after the frame. The legal close preserves that same suffix.
            for (second, kept) in [("", true), ("<｜DSML｜invoke name='respond'>", false)] {
                let mut state = NativeParser::new(config.clone());
                state.feed(first).unwrap();
                state.feed(second).unwrap();
                state.feed("</｜DSML｜calls>ok").unwrap();
                let output = state.finish().unwrap();
                assert_eq!(output.calls.len(), 1);
                assert_eq!(
                    output.content.as_deref().unwrap_or(""),
                    if kept { "ok" } else { "" }
                );
            }
        }
    }
}

#[test]
fn forced_single_call_preserves_recovery_without_a_slash_piece() {
    let tok = Tokenizer::from_json(
        br#"{"model":{"type":"BPE","vocab":{"<":0,"</":1,"stop":2}},
            "added_tokens":[{"id":3,"content":"\uff5cDSML\uff5c","special":false}]}"#,
    )
    .unwrap();
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.allow_parallel = false;
    config.require_call = true;
    config.declared_tools = Some(vec!["respond".into()]);
    let mut state = NativeParser::new_mask_only(config);
    state
        .feed("<｜DSML｜calls><｜DSML｜invoke name='respond'></｜DSML｜invoke><")
        .unwrap();
    let mut row = [u32::MAX];
    DsmlMaskVocabulary::new(&tok).write_mask(&state, &[], &[2], &mut row);
    assert_ne!(row[0] & (1 << 3), 0, "only visible continuation");
    assert_eq!(row[0] & (1 << 2), 0, "stop still blocked inside frame");
}

#[test]
fn forced_initial_gap_recipe_call_can_close_and_later_frames_remain_unconfirmed() {
    let tok = recipe_tokenizer();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let stop = [tok.special_id("<｜end▁of▁sentence｜>").unwrap()];
    let mut row = vec![u32::MAX; tok.id_bound().div_ceil(32)];
    let opener = "<｜DSML｜ calls>";
    let call = " \n<｜DSML｜ invoke name=\"respond\"></｜DSML｜ invoke></｜DSML｜ calls>";
    for forced in [true, false] {
        let mut state = if forced {
            prompt_forced_parser()
        } else {
            parser()
        };
        let mut tail = Vec::new();
        let prefix = if forced {
            String::new()
        } else {
            opener.to_owned()
        };
        for id in tok.encode(&format!("{prefix}{call}{opener}")).unwrap() {
            row.fill(u32::MAX);
            vocab.write_mask(&state, &tail, &stop, &mut row);
            assert!(
                bit(&row, id as usize),
                "forced={forced}: {:?}",
                tok.token_bytes_slice(id)
            );
            vocab.advance_token(&mut state, &mut tail, id).unwrap();
        }
        // Neither a model-written outer opener after the prompt-forced call,
        // nor one after an ordinary call, is evidence of a second invocation.
        row.fill(u32::MAX);
        vocab.write_mask(&state, &tail, &stop, &mut row);
        assert!(row.iter().all(|&word| word == u32::MAX));
        for id in tok.encode("example text</｜DSML｜ calls>").unwrap() {
            vocab.advance_token(&mut state, &mut tail, id).unwrap();
        }
        let output = state.finish().unwrap();
        assert_eq!(output.calls.len(), 1);
        assert_eq!(output.calls[0].name, "respond");
        assert!(output.content.as_deref().unwrap().contains("example text"));
    }
}

fn value_prefix(seed: &str, raw_limit: usize, call_limit: Option<usize>) -> NativeParser {
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.reject_duplicate_parameters = true;
    config.max_arguments_bytes = raw_limit;
    config.max_call_bytes = call_limit;
    let mut state = NativeParser::new(config);
    state.feed("<｜DSML｜ calls><｜DSML｜ invoke name='respond'><｜DSML｜ parameter name='x' string='true'>").unwrap();
    state.feed_kind(seed, false).unwrap();
    state
}

fn finish_value(mut state: NativeParser, expected: &str) {
    state
        .feed("</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>")
        .unwrap();
    let output = state.finish().unwrap();
    assert_eq!(output.calls.len(), 1);
    let args: serde_json::Value = serde_json::from_str(&output.calls[0].arguments).unwrap();
    assert_eq!(args, serde_json::json!({ "x": expected }));
}

#[test]
fn preproposal_certificate_matches_scalar_at_every_stop_position() {
    let tok = value_vocab();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let index = vocab.draft_mask_index();
    // Include a terminal bit in the signed width's extra word. The ID
    // cannot itself be proposed with this sparse tokenizer.
    let stops = [9, 42, 64];
    // The opening string header initializes its output before any value bytes.
    let state = value_prefix("", 8192, Some(8192));
    for depth in 0..=7 {
        let ticket = index
            .certify_draft_masks(&state, &[], &stops, depth, 65)
            .unwrap();
        for stop_at in 0..=depth {
            let mut drafts = [0; 7];
            if stop_at < depth {
                drafts[stop_at] = 42;
                drafts[stop_at + 1..].fill(40);
            }
            let drafts = &drafts[..depth];
            let mut words = vec![0; 3 * (depth + 1)];
            ticket
                .validate(drafts, 3, words.len())
                .unwrap()
                .materialize(&mut words, 3, &stops);
            let mut trial = state.clone();
            let mut tail = Vec::new();
            let mut reachable = true;
            for (pos, actual) in words.chunks_exact(3).enumerate() {
                let mut expected = [u32::MAX; 3];
                if reachable {
                    vocab.write_mask(&trial, &tail, &stops, &mut expected);
                    if let Some(&id) = drafts.get(pos) {
                        reachable = bit(&expected, id as usize);
                        if reachable {
                            vocab.advance_token(&mut trial, &mut tail, id).unwrap();
                        }
                    }
                }
                assert_eq!(actual, expected, "depth {depth} stop {stop_at} pos {pos}");
            }
        }
    }
}

#[test]
fn preproposal_certificate_rejects_header_and_json_escape_budget() {
    let tok = value_vocab();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let index = vocab.draft_mask_index();
    let mut header = parser();
    header
        .feed("<｜DSML｜ calls><｜DSML｜ invoke name='")
        .unwrap();
    assert!(index
        .certify_draft_masks(&header, &[], &[42], 7, 65)
        .is_none());

    // Raw NULs fit but their JSON escapes can exhaust the call bound when
    // the nearly complete string fragment flushes.
    let state = value_prefix(&"a".repeat(60), 1024, Some(84));
    assert!(index
        .certify_draft_masks(&state, &[], &[42], 7, 65)
        .is_none());
}

#[test]
fn preproposal_certificate_validates_shape_class_and_unreachable_suffix() {
    use ember_core::tool_parser::DraftMaskRows::{AllOnes, StopsOnly};
    let tok = value_vocab();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let vocab = vocab.draft_mask_index();
    let state = value_prefix("seed", 8192, Some(8192));
    let stops = [9, 42];
    let ticket = vocab
        .certify_draft_masks(&state, &[], &stops, 3, 65)
        .unwrap();
    assert_eq!(ticket.validate(&[0, 5, 1], 3, 12), Some(StopsOnly(4)));
    assert_eq!(ticket.validate(&[0, 42, 40], 3, 12), Some(StopsOnly(2)));
    assert_eq!(ticket.validate(&[9, 6, 40], 3, 12), Some(StopsOnly(1)));
    for ids in [[40, 42, 1], [6, 42, 1], [42, 13, 1], [42, 65, 1]] {
        assert_eq!(ticket.validate(&ids, 3, 12), None);
    }
    assert_eq!(ticket.validate(&[0; 2], 3, 9), None);
    assert_eq!(ticket.validate(&[0; 3], 2, 8), None);
    assert_eq!(ticket.validate(&[0; 3], 3, 11), None);
    let neutral = parser();
    let ticket = vocab
        .certify_draft_masks(&neutral, &[], &stops, 3, 65)
        .unwrap();
    assert_eq!(ticket.validate(&[0; 3], 3, 12), Some(AllOnes));
    assert_eq!(ticket.validate(&[0, 9, 0], 3, 12), None);
    assert_eq!(ticket.validate(&[0, 40, 0], 3, 12), None);
}

#[test]
fn preproposal_certificate_cannot_shorten_synthetic_budget_at_a_stop() {
    let tok = value_vocab();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let vocab = vocab.draft_mask_index();
    let state = value_prefix("seed", 24, None);
    // Every plain ID is a stop except "word". Seven of those exceed the
    // raw bound. A synthetic trial must not end at its first (longest) ID.
    let stops = (1..tok.id_space()).collect::<Vec<_>>();
    assert!(vocab
        .certify_draft_masks(&state, &[], &stops, 7, 65)
        .is_none());
    let state = value_prefix("seed", 8192, Some(8192));
    assert!(vocab
        .certify_draft_masks(&state, &[0xc3], &[], 1, 65)
        .is_none());
    assert!(vocab
        .certify_draft_masks(&state, &[], &[65], 1, 65)
        .is_none());
    assert!(vocab.certify_draft_masks(&state, &[], &[], 8, 65).is_none());
    assert!(vocab.certify_draft_masks(&state, &[], &[], 1, 42).is_none());
}

// Return the number of proposals the real parser reached, and whether the
// bonus row is neutral. Only the actual side uses the packed implementation.
fn compare_value_rows(
    vocab: &DsmlMaskVocabulary<&Tokenizer>,
    committed: &NativeParser,
    tail: &[u8],
    drafts: &[u32],
) -> (usize, bool) {
    const STOPS: [u32; 2] = [9, 42];
    const WORDS: usize = 3;
    let mut actual = vec![0; (drafts.len() + 1) * WORDS];
    vocab
        .write_draft_masks(committed, tail, &STOPS, drafts, &mut actual, WORDS)
        .unwrap();
    let mut serial = committed.clone();
    let mut tail = tail.to_vec();
    let mut accepted = 0;
    let mut neutral = false;
    for (pos, got) in actual.chunks_exact(WORDS).enumerate() {
        let mut expected = [u32::MAX; WORDS];
        if accepted == pos {
            vocab.write_mask(&serial, &tail, &STOPS, &mut expected);
            if let Some(&id) = drafts.get(pos) {
                if bit(&expected, id as usize)
                    && vocab.advance_token(&mut serial, &mut tail, id).is_ok()
                {
                    accepted += 1;
                }
            }
        }
        assert_eq!(got, &expected, "target row {pos}");
        neutral = expected == [u32::MAX; WORDS];
    }
    (accepted, neutral)
}

#[test]
fn packed_value_rows_match_serial_through_stops_markers_and_utf8() {
    let tok = value_vocab();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let mut state = value_prefix("seed", 8192, Some(8192));
    let ordinary: Vec<_> = [0, 5, 1].into_iter().cycle().take(96).collect();
    for (drafts, expected) in [
        (&ordinary[..], (96, false)),
        (&[9, 0, 0][..], (0, true)),
        (&[0, 5, 42, 0][..], (2, true)),
        (&[2, 3, 4, 1, 6, 7][..], (6, false)), // ordinary close lookalike
        (&[2, 40, 4, 2, 40, 10, 2, 40, 11][..], (9, true)), // actual frame close
    ] {
        assert_eq!(compare_value_rows(&vocab, &state, &[], drafts), expected);
    }
    let mut tail = Vec::new();
    vocab.advance_token(&mut state, &mut tail, 6).unwrap();
    assert_eq!(tail, [0xc3]);
    assert_eq!(
        compare_value_rows(&vocab, &state, &tail, &[7, 0]),
        (2, false)
    );
    vocab.advance_token(&mut state, &mut tail, 7).unwrap();
    finish_value(state, "seedé");
}

#[test]
fn one_marker_in_a_value_window_cannot_also_confirm_its_close() {
    use ember_core::tool_parser::DraftMaskRows::StopsOnly;
    let tok = value_vocab();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let state = value_prefix("seed", 8192, Some(8192));
    for (drafts, rows, oracle) in [
        (&[0, 2, 40, 4][..], 5, (4, false)), // unconfirmed parameter close
        (&[2, 40, 4, 0, 2][..], 6, (5, false)), // close becomes literal
        (&[2, 40, 10, 0][..], 5, (4, false)), // lone invoke close is value text
        (&[2, 40, 4, 9, 2, 40][..], 4, (3, true)), // second marker unreachable
    ] {
        assert_eq!(
            vocab.classify_draft_masks(&state, &[], &[9, 42], drafts),
            Some(StopsOnly(rows))
        );
        assert_eq!(compare_value_rows(&vocab, &state, &[], drafts), oracle);
    }

    // The proof starts before a close, not in the middle of waiting for its
    // follower. Only the exact marker token is eligible, not an added piece
    // containing several marker spellings, or a decoder with a pending byte.
    let mut pending_close = state.clone();
    pending_close.feed("</｜DSML｜ parameter>").unwrap();
    let closing = [2, 40, 4];
    for (prefix, tail, drafts) in [
        (&pending_close, &[][..], &closing[..]),
        (&state, &[], &[2, 41, 4]),
        (&state, &[0xc3], &closing),
        (&value_prefix("seed", 20, None), &[], &closing),
        (&value_prefix("seed", 8192, Some(40)), &[], &closing),
    ] {
        assert_eq!(
            vocab.classify_draft_masks(prefix, tail, &[9, 42], drafts),
            None
        );
        compare_value_rows(&vocab, prefix, tail, drafts);
    }

    // An already discarded close changes the meaning of a lone invoke close.
    let mut discarded = state.clone();
    discarded.feed("</｜DSML｜ parameter>literal").unwrap();
    let invoke_close = [2, 40, 10];
    assert_eq!(
        vocab.classify_draft_masks(&discarded, &[], &[9, 42], &invoke_close),
        None
    );
    assert_eq!(
        compare_value_rows(&vocab, &discarded, &[], &invoke_close),
        (2, true)
    );
}

#[test]
fn tc019_target_vetoes_the_token_that_fails_the_parser() {
    check_tc019_target(&recipe_tokenizer(), "recipe");
    if let Some(tok) = signed_packed_tokenizer() {
        check_tc019_target(&tok, "signed");
    }
}

fn check_tc019_target(tok: &Tokenizer, source: &str) {
    let vocab = DsmlMaskVocabulary::new(tok);
    let words = 4040; // signed P8 row stride
    let mut state = value_prefix("a", 8192, None);
    state.feed("</｜DSML｜parameter>b").unwrap();
    // Keep the start of the outer close: in the signed vocabulary the
    // deciding token merges the invoke's `>` with the following `</`.
    let drafts = tok.encode("</｜DSML｜invoke></").unwrap();
    assert!((1..=7).contains(&drafts.len()));
    let stop = [tok.special_id("<｜end▁of▁sentence｜>").unwrap()];
    let mut packed = vec![0; (drafts.len() + 1) * words];
    vocab
        .write_draft_masks(&state, &[], &stop, &drafts, &mut packed, words)
        .unwrap();
    // Place the deciding token at the bonus position as well as in Q.
    let mut through_bonus = vec![0; drafts.len() * words];
    vocab
        .write_draft_masks(
            &state,
            &[],
            &stop,
            &drafts[..drafts.len() - 1],
            &mut through_bonus,
            words,
        )
        .unwrap();
    assert!(packed.starts_with(&through_bonus));
    let mut rows = packed.chunks_exact(words);
    let mut scalar = vec![0; words];
    for (i, &id) in drafts.iter().enumerate() {
        scalar.fill(u32::MAX);
        vocab.write_mask(&state, &[], &stop, &mut scalar);
        assert_eq!(rows.next().unwrap(), scalar.as_slice());
        let piece = std::str::from_utf8(tok.token_bytes_slice(id).unwrap()).unwrap();
        let accepted = state.feed_kind(piece, tok.is_added(id)).is_ok();
        assert_eq!(accepted, i + 1 < drafts.len(), "{piece:?}");
        assert_eq!(bit(&scalar, id as usize), accepted, "{piece:?}");
        if !accepted {
            eprintln!("TC-019 {source}: Q={drafts:?}, veto id={id} {piece:?} at target[{i}]");
        }
    }
    assert!(rows.next().unwrap().iter().all(|&word| word == u32::MAX));
}

#[test]
fn tc019_preserves_literal_nested_and_confirming_closes() {
    let tok = pieces_vocab(&["voke>", "voke> ", "vok", "voke?", "x"]);
    let vocab = DsmlMaskVocabulary::new(&tok);
    for (prefix, plain_marker, malformed) in [
        ("</｜DSML｜parameter>b", false, true),
        ("</｜DSML｜parameter>b", true, false),
        ("", false, false),
        ("</｜DSML｜parameter>b<｜DSML｜invoke>", false, false),
        ("</｜DSML｜parameter>b</｜DSML｜parameter>", false, false),
    ] {
        let mut state = value_prefix("a", 8192, None);
        state.feed(prefix).unwrap();
        state.feed_kind("</", false).unwrap();
        state.feed_kind("｜DSML｜", !plain_marker).unwrap();
        state.feed_kind(" in", false).unwrap();
        assert!(state.dsml_allows_piece(b"voke>", true));
        assert!(state.clone().feed_kind("voke>", true).is_ok());
        for tail in [&[][..], &[0xc3][..]] {
            let mut row = [!(1u32 << 4)];
            vocab.write_mask(&state, tail, &[], &mut row);
            for id in 0..4 {
                let accepted = vocab
                    .advance_token(&mut state.clone(), &mut tail.to_vec(), id)
                    .is_ok();
                assert_eq!(accepted, !malformed || !tail.is_empty() || id >= 2);
                assert_eq!(bit(&row, id as usize), accepted, "{prefix:?} {id}");
            }
            assert!(!bit(&row, 4));
        }
    }
}

#[test]
fn packed_value_rows_stop_after_real_parser_bound_failure() {
    let tok = value_vocab();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let state = value_prefix("seed", 24, None);
    assert_eq!(compare_value_rows(&vocab, &state, &[], &[0; 8]), (5, true));
    finish_value(state, "seed");

    // The pending string body is almost a 64-character fragment. Four NULs
    // publish it with six JSON bytes per NUL; raw bytes alone fit the bound.
    let seed = "a".repeat(60);
    let state = value_prefix(&seed, 1024, Some(84));
    let (accepted, neutral) = compare_value_rows(&vocab, &state, &[], &[8; 8]);
    assert!((1..8).contains(&accepted) && neutral, "accepted {accepted}");
    finish_value(state, &seed);
}

#[test]
fn plain_angle_brackets_in_value_and_text_use_fast_path_and_match_oracle() {
    use ember_core::tool_parser::DraftMaskRows;
    let tok = Tokenizer::from_json(
        r#"{
        "model":{"type":"BPE","vocab":{
            "Vec<u8>":0,"<":1,"</":2,"ï½ľDSMLï½ľ":3,"Ġparameter>":4,
            "div>":5,"ĠaĠ<Ġb":6,"stop":9,"Ġinvoke>":10,"Ġcalls>":11
        }},
        "added_tokens":[{"id":40,"content":"｜DSML｜","special":false},
                        {"id":42,"content":"EOS","special":true}]
    }"#
        .as_bytes(),
    )
    .unwrap();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let stops = [9u32, 42];
    let mut state = value_prefix("seed", 8192, Some(8192));

    // Plain tokens containing `<`, `</`, or plain-provenance `｜DSML｜` stay on
    // the O(1) `StopsOnly` fast path and match the serial oracle bit for bit.
    for (drafts, expected_rows, expected_oracle) in [
        (&[0, 6, 1, 5, 2, 5][..], 7, (6, false)),
        (&[2, 3, 4, 0][..], 5, (4, false)),
        (&[1, 5, 9, 0][..], 3, (2, true)),
        (&[2, 42, 0][..], 2, (1, true)),
    ] {
        assert_eq!(
            vocab.classify_draft_masks(&state, &[], &stops, drafts),
            Some(DraftMaskRows::StopsOnly(expected_rows)),
            "drafts={drafts:?}"
        );
        assert_eq!(
            compare_value_rows(&vocab, &state, &[], drafts),
            expected_oracle
        );
    }

    // Committed plain `<` and `</` held in `parser.buf` still use the fast path
    // even when a single authentic marker follows that plain prefix.
    for (held_id, held_text) in [(1u32, "<"), (2u32, "</")] {
        let mut held = state.clone();
        let mut tail = Vec::new();
        vocab.advance_token(&mut held, &mut tail, held_id).unwrap();
        assert!(tail.is_empty());
        assert_eq!(
            vocab.classify_draft_masks(&held, &[], &stops, &[5, 0, 6]),
            Some(DraftMaskRows::StopsOnly(4)),
            "held={held_text:?}"
        );
        assert_eq!(
            compare_value_rows(&vocab, &held, &[], &[5, 0, 6]),
            (3, false)
        );
        assert_eq!(
            vocab.classify_draft_masks(&held, &[], &stops, &[40, 4]),
            Some(DraftMaskRows::StopsOnly(3))
        );
        assert_eq!(compare_value_rows(&vocab, &held, &[], &[40, 4]), (2, false));
        // A second authentic marker can confirm the close.
        assert_eq!(
            vocab.classify_draft_masks(&held, &[], &stops, &[40, 4, 2, 40, 10, 2, 40, 11]),
            None,
            "added marker after held={held_text:?} must not use fast path"
        );
        let _ = compare_value_rows(&vocab, &held, &[], &[40, 4, 2, 40, 10, 2, 40, 11]);
    }

    // Tight `max_arguments_bytes` boundary with held plain `<` in `parser.buf`:
    // held byte must be counted against the raw bound so the fast path yields
    // to the exact oracle.
    let mut tight = value_prefix("seed", 8, None);
    let mut tail = Vec::new();
    vocab.advance_token(&mut tight, &mut tail, 1).unwrap(); // buf = "<" (plain)
    assert_eq!(vocab.classify_draft_masks(&tight, &[], &stops, &[5]), None);
    assert_eq!(compare_value_rows(&vocab, &tight, &[], &[5]), (0, true));

    // In `Mode::Text`, a held plain `<` or `</` stays unconstrained for plain
    // drafts and falls back when an added `｜DSML｜` appears in drafts.
    let mut text_state = parser();
    vocab.advance_token(&mut text_state, &mut tail, 1).unwrap();
    assert!(vocab.drafts_unconstrained(&text_state, &[5, 0, 6]));
    assert!(!vocab.drafts_unconstrained(&text_state, &[40, 4]));
    assert_eq!(
        vocab.classify_draft_masks(&text_state, &[], &stops, &[5, 0, 6]),
        Some(DraftMaskRows::AllOnes)
    );
    assert_eq!(
        compare_value_rows(&vocab, &text_state, &[], &[5, 0, 6]),
        (3, true)
    );

    // Advance original `state` cleanly to confirm no corruption.
    vocab.advance_token(&mut state, &mut tail, 0).unwrap();
    finish_value(state, "seedVec<u8>");
}

// Pinned package-token boundaries from the canonical three-parameter call;
// fixture decoding, including its allocation cost, stays outside both arms.
fn structured_pieces() -> Vec<String> {
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("../../../tools/tool-frame/cases.json")).unwrap();
    cases["measurements"].as_array().unwrap().last().unwrap()["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|token| String::from_utf8(hex::decode(token.as_str().unwrap()).unwrap()).unwrap())
        .collect()
}

fn timed_replay(
    pieces: &[String],
    guarded: bool,
    vocab: &DsmlMaskVocabulary<&Tokenizer>,
    stop: &[u32],
    row: &mut [u32],
) -> f64 {
    const REPLAYS: usize = 8;
    let start = Instant::now();
    for _ in 0..REPLAYS {
        let mut state = parser();
        for piece in pieces {
            if guarded {
                row.fill(u32::MAX);
                vocab.write_mask(&state, &[], stop, row);
                black_box(&*row);
            }
            black_box(state.feed_kind(piece, piece == "｜DSML｜").unwrap());
        }
        assert_eq!(state.finish().unwrap().calls.len(), 1);
    }
    start.elapsed().as_secs_f64() * 1e9 / (pieces.len() * REPLAYS) as f64
}

#[test]
#[ignore = "paired CPU timing; run with --release --ignored --nocapture"]
fn paired_frame_row_cost() {
    let pieces = structured_pieces();
    let tok = recipe_tokenizer();
    let vocab = DsmlMaskVocabulary::new(&tok);
    let stop = [tok.special_id("<｜end▁of▁sentence｜>").unwrap()];
    let mut row = vec![0; tok.id_bound().div_ceil(32)];
    println!(
        "recipe vocabulary: {} base entries, {} addressable IDs, {} words per row",
        tok.vocab_len(),
        tok.id_bound(),
        row.len()
    );
    let mut replay = |guarded| timed_replay(&pieces, guarded, &vocab, &stop, &mut row);
    // AB/BA pairs on identical inputs. Price row initialization and updates,
    // not one-time vocabulary preparation, a GPU transfer or a kernel.
    let _ = (replay(false), replay(true));
    let mut deltas = Vec::new();
    for pair in 0..15 {
        let first_guarded = pair % 2 != 0;
        let first = replay(first_guarded);
        let second = replay(!first_guarded);
        let (off, on) = if first_guarded {
            (second, first)
        } else {
            (first, second)
        };
        deltas.push(on - off);
        println!("pair {pair}: parser={off:.1} guarded={on:.1} ns/token");
    }
    deltas.sort_by(f64::total_cmp);
    println!(
        "median paired packed-row overhead: {:.1} ns/token",
        deltas[deltas.len() / 2]
    );
}
