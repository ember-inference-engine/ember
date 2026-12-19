//! The same edit is either a tool call or verbatim example text, depending only
//! on the request's declarations. Its quoted frame must not hide the next call.

use ember_core::tool_parser::{
    parse_native, NativeAnomaly, NativeEvent, NativeParser, NativeToolFormat, ParsedCall,
    ParsedOutput, ParserConfig,
};

// Consume these as a client would: delta boundaries are free to change, but a
// call's name must precede its arguments and its end must follow all of them.
fn check_events(events: Vec<NativeEvent>, expected: &ParsedOutput, case: &str) {
    let mut events = events.into_iter().peekable();
    let mut text = String::new();
    while let Some(NativeEvent::Content(delta)) = events.peek() {
        text.push_str(delta);
        events.next();
    }
    assert_eq!(text, expected.content.as_deref().unwrap_or(""), "{case}");
    for (index, call) in expected.calls.iter().enumerate() {
        assert_eq!(
            events.next(),
            Some(NativeEvent::ToolBegin {
                index,
                name: call.name.clone(),
            }),
            "{case}"
        );
        let mut arguments = String::new();
        while let Some(NativeEvent::ToolArguments { index: got, delta }) = events.peek() {
            assert_eq!(*got, index, "{case}");
            arguments.push_str(delta);
            events.next();
        }
        assert_eq!(arguments, call.arguments, "{case}");
        assert_eq!(
            events.next(),
            Some(NativeEvent::ToolEnd { index }),
            "{case}"
        );
    }
    assert_eq!(events.next(), None, "{case}");
}

#[test]
fn declaring_the_edit_moves_only_its_bytes_from_text_to_arguments() {
    const SEED: u32 = 0x4453_4d4c;
    for variant in 0..24u32 {
        // Moving the literals relative to escaped CRLF, quotes, backslashes
        // and multibyte scalars exercises more than a split in a fixed tag.
        let context = " \tlet path = \"C:\\\\資料\";\r\n".repeat((variant % 8) as usize);
        let patch = format!(
            "@@ parser fixture @@\r\n{context}+open = \"<｜DSML｜ calls>\"\r\n\
             +close = \"</｜DSML｜ parameter>\"\r\n"
        );
        let example = format!(
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"edit\">\n\
             <｜DSML｜ parameter name=\"patch\" string=\"true\">{patch}</｜DSML｜ parameter>\n\
             <｜DSML｜ parameter name=\"strip\" string=\"false\">1</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n"
        );
        let wire = format!(
            "{example}<｜DSML｜ invoke name=\"status\"></｜DSML｜ invoke></｜DSML｜ calls>"
        );
        for declared in [false, true] {
            let mut config = ParserConfig::new(NativeToolFormat::Dsml {
                tag_separator: " ".into(),
            });
            let mut tools = vec!["status".to_owned()];
            let mut calls = Vec::new();
            if declared {
                tools.push("edit".into());
                let quoted = serde_json::to_string(&patch).unwrap();
                calls.push(ParsedCall {
                    name: "edit".into(),
                    arguments: format!(r#"{{"patch": {quoted}, "strip": 1}}"#),
                });
            }
            config.declared_tools = Some(tools);
            calls.push(ParsedCall {
                name: "status".into(),
                arguments: "{}".into(),
            });
            let expected = ParsedOutput {
                content: (!declared).then(|| example.clone()),
                content_index: 0,
                reasoning: None,
                calls,
                anomaly: (!declared).then_some(NativeAnomaly::UndeclaredFrameAsText),
            };
            let mut state = SEED + variant;
            let case = format!("seed={state:#x}, edit declared={declared}");
            assert_eq!(
                parse_native(config.clone(), &wire),
                Ok(expected.clone()),
                "{case}"
            );

            let mut parser = NativeParser::new(config);
            let mut events = Vec::new();
            let mut rest = wire.as_str();
            while !rest.is_empty() {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let chars = if variant == 0 { 1 } else { 1 + (state >> 27) };
                let end = rest
                    .char_indices()
                    .nth(chars as usize)
                    .map_or(rest.len(), |(i, _)| i);
                let (chunk, tail) = rest.split_at(end);
                events.extend(
                    parser
                        .feed(chunk)
                        .unwrap_or_else(|e| panic!("{case}: {e:?}")),
                );
                rest = tail;
            }
            let (tail, out) = parser
                .finish_with_events()
                .unwrap_or_else(|e| panic!("{case}: {e:?}"));
            events.extend(tail);
            check_events(events, &expected, &case);
            assert_eq!(out, expected, "{case}");
        }
    }
}

#[test]
fn split_whitespace_after_a_dsml_opener_is_held_until_the_name_decides() {
    let opener = "<｜DSML｜ calls>";
    let spaces = ["\r", "\n\t", "\u{2003}"];
    let invoke = "<｜DSML｜ invoke name=\"lookup\"></｜DSML｜ invoke></｜DSML｜ calls>";
    for declared in [false, true] {
        let mut config = ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        });
        config.declared_tools = Some(declared.then(|| "lookup".into()).into_iter().collect());
        let mut parser = NativeParser::new(config);
        for piece in [opener].into_iter().chain(spaces) {
            assert!(parser.feed_coalesced(piece).unwrap().is_empty());
        }
        let mut events = parser.feed_coalesced(invoke).unwrap();
        let (tail, output) = parser.finish_with_events().unwrap();
        events.extend(tail);
        if declared {
            assert_eq!(output.content, None);
            assert_eq!(output.calls.len(), 1);
            assert_eq!(output.calls[0].name, "lookup");
            assert_eq!(output.calls[0].arguments, "{}");
        } else {
            let example = format!("{opener}{}{invoke}", spaces.concat());
            assert_eq!(output.content, Some(example));
            assert!(output.calls.is_empty());
        }
        check_events(events, &output, "split frame whitespace");
    }
}
