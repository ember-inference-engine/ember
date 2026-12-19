//! Round 2 of #1147: the structural frame rule and the string-argument rule.
//!
//! The fixtures are the builder's 22 failure bundles as content-free skeletons:
//! every marker, tag, attribute and close in order with the model's text
//! replaced by typed placeholders. Bundle numbers are the builder's own from
//! the 28 Nov replay. The six bundles that name an undeclared tool and the five
//! that only show prose are both text; the ten that fail at a parameter close
//! inside a declared call are a call whose string value holds the frame text.

use ember_core::tool_parser::{
    parse_native, NativeAnomaly, NativeEvent, NativeParser, NativeToolFormat, ParsedCall,
    ParsedOutput, ParserConfig,
};

fn dsml() -> NativeToolFormat {
    NativeToolFormat::Dsml {
        tag_separator: " ".to_owned(),
    }
}

fn config(declared: &[&str]) -> ParserConfig {
    let mut config = ParserConfig::new(dsml());
    config.declared_tools = Some(declared.iter().map(|name| (*name).to_owned()).collect());
    config.max_call_bytes = Some(ember_core::tool_parser::DSML_MAX_CALL_BYTES);
    config
}

/// The reference DSML top-level argument form, independent of the writer.
fn arguments(pairs: &[(&str, &str)]) -> String {
    let mut out = String::from("{");
    for (index, (key, value)) in pairs.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&serde_json::to_string(key).expect("key"));
        out.push_str(": ");
        out.push_str(&serde_json::to_string(value).expect("value"));
    }
    out.push('}');
    out
}

fn whole(text: &str, config: &ParserConfig) -> ParsedOutput {
    parse_native(config.clone(), text).unwrap_or_else(|error| panic!("{text:?}: {error:?}"))
}

fn parse_halves(config: &ParserConfig, text: &str) -> (Vec<NativeEvent>, ParsedOutput) {
    let mut parser = NativeParser::new(config.clone());
    let split = text.len() / 2;
    let mut split = split;
    while split < text.len() && !text.is_char_boundary(split) {
        split += 1;
    }
    let mut events = parser
        .feed(&text[..split])
        .unwrap_or_else(|error| panic!("first half: {error:?}"));
    events.extend(
        parser
            .feed(&text[split..])
            .unwrap_or_else(|error| panic!("second half: {error:?}")),
    );
    let (tail, output) = parser
        .finish_with_events()
        .unwrap_or_else(|error| panic!("finish: {error:?}"));
    events.extend(tail);
    (events, output)
}

/// Every UTF-8 split must produce the whole-text answer and event stream.
fn check_all_splits(config: &ParserConfig, text: &str, expected: &ParsedOutput) {
    let (baseline_events, baseline) = parse_halves(config, text);
    assert_eq!(&baseline, expected, "{text:?}: whole");
    for split in 1..text.len() {
        if !text.is_char_boundary(split) {
            continue;
        }
        let mut parser = NativeParser::new(config.clone());
        let mut events = parser
            .feed(&text[..split])
            .unwrap_or_else(|error| panic!("{split}: first: {error:?}"));
        events.extend(
            parser
                .feed(&text[split..])
                .unwrap_or_else(|error| panic!("{split}: second: {error:?}")),
        );
        let (tail, output) = parser
            .finish_with_events()
            .unwrap_or_else(|error| panic!("{split}: finish: {error:?}"));
        events.extend(tail);
        assert_eq!(&output, expected, "{split}: output");
        assert_eq!(&events, &baseline_events, "{split}: event stream");
    }
}

fn expected_text(text: &str, anomaly: Option<NativeAnomaly>) -> ParsedOutput {
    ParsedOutput {
        content: Some(text.to_owned()),
        content_index: 0,
        reasoning: None,
        calls: vec![],
        anomaly,
    }
}

fn expected_call(name: &str, arguments: String) -> ParsedOutput {
    ParsedOutput {
        content: None,
        content_index: 0,
        reasoning: None,
        calls: vec![ParsedCall {
            name: name.to_owned(),
            arguments,
        }],
        anomaly: None,
    }
}

fn inner_frame(tool: &str, value: &str) -> String {
    format!(
        "<｜DSML｜ calls>\n\
         <｜DSML｜ invoke name=\"{tool}\">\n\
         <｜DSML｜ parameter name=\"query\" string=\"true\">{value}</｜DSML｜ parameter>\n\
         </｜DSML｜ invoke>\n\
         </｜DSML｜ calls>"
    )
}

/// Compact shapes for the three failure classes: a prose frame, a bare
/// invoke, a close-only value and a complete frame inside a value. The
/// builder's own skeletons are read from `tool_frame_skeletons.txt`.
fn skeletons() -> Vec<(&'static str, String, ParsedOutput)> {
    let mut out = Vec::new();

    // 3 and 4: the opener is followed by prose and then a complete example
    // frame; both frames are text.
    for id in ["bundle-03", "bundle-04"] {
        let text = format!(
            "<｜DSML｜ calls>\n\
             The tool-call shape is:\n\
             {}\n\
             Use it for a lookup.</｜DSML｜ calls>",
            inner_frame("lookup", "café")
        );
        out.push((
            id,
            text.clone(),
            expected_text(&text, Some(NativeAnomaly::UnstructuredFrameAsText)),
        ));
    }

    // 13–15: prose only; no invoke at all.
    for (id, prose) in [
        ("bundle-13", "The format is a call block with an invoke."),
        ("bundle-14", "Each parameter carries a name and a value."),
        (
            "bundle-15",
            "I would call lookup with the query in the parameter.",
        ),
    ] {
        let text = format!("<｜DSML｜ calls>\n{prose}\n</｜DSML｜ calls>");
        out.push((
            id,
            text.clone(),
            expected_text(&text, Some(NativeAnomaly::UnstructuredFrameAsText)),
        ));
    }

    // 16–19, 21, 22: prose then an example invoke whose tool the request did
    // not declare. The example is text; the frame never began.
    for (id, tool) in [
        ("bundle-16", "NAME"),
        ("bundle-17", "{tool}"),
        ("bundle-18", "missing__lookup"),
        ("bundle-19", "search"),
        ("bundle-21", "tool_name"),
        ("bundle-22", "lookup_v2"),
    ] {
        let text = format!(
            "<｜DSML｜ calls>\n\
             The example shows an invoke:\n\
             {}\n\
             That is the shape.</｜DSML｜ calls>",
            inner_frame(tool, "example")
        );
        out.push((
            id,
            text.clone(),
            expected_text(&text, Some(NativeAnomaly::UnstructuredFrameAsText)),
        ));
    }

    // 20: a bare invoke with no name. It is not a call; the bytes are text.
    for (id, text) in [
        (
            "bundle-20",
            "<｜DSML｜ invoke>example body</｜DSML｜ invoke>".to_owned(),
        ),
        (
            "bundle-20-truncated",
            "<｜DSML｜ invoke name=\"lookup\"".to_owned(),
        ),
    ] {
        let anomaly = (id == "bundle-20").then_some(NativeAnomaly::UnstructuredFrameAsText);
        out.push((id, text.clone(), expected_text(&text, anomaly)));
    }

    // 1, 2, 5, 12: a declared call whose string value contains a closing
    // marker as text (a command or a file being written). The real close is
    // the one followed by the invoke close.
    for (id, value) in [
        ("bundle-01", "grep -n '</｜DSML｜ parameter>' file.txt"),
        (
            "bundle-02",
            "echo '</｜DSML｜ invoke>' > note.txt\nrm note.txt",
        ),
        (
            "bundle-05",
            "The closing tag is </｜DSML｜ parameter> and the call ends after it.",
        ),
        (
            "bundle-12",
            "printf '%s' '</｜DSML｜ parameter>' | tee out.txt",
        ),
    ] {
        let text = format!(
            "<｜DSML｜ calls>\n\
             <｜DSML｜ invoke name=\"write_file\">\n\
             <｜DSML｜ parameter name=\"path\" string=\"true\">/tmp/out.txt</｜DSML｜ parameter>\n\
             <｜DSML｜ parameter name=\"content\" string=\"true\">{value}</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n\
             </｜DSML｜ calls>"
        );
        let expected = expected_call(
            "write_file",
            arguments(&[("path", "/tmp/out.txt"), ("content", value)]),
        );
        out.push((id, text, expected));
    }

    // 6–11: a declared call whose string value holds a complete example frame.
    // The inner parameter close is content because its open is balanced; the
    // outer close is the one followed by the real invoke close.
    let inner_values = [
        (
            "bundle-06",
            inner_frame("lookup", "café"),
        ),
        (
            "bundle-07",
            format!("{}\nand one more:\n{}", inner_frame("lookup", "one"), inner_frame("compute", "two")),
        ),
        (
            "bundle-08",
            "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\"><｜DSML｜parameter name=\"query\" string=\"true\">legacy</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>".to_owned(),
        ),
        (
            "bundle-09",
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"a\" string=\"true\">x</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"b\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>".to_owned(),
        ),
        (
            "bundle-10",
            "Write this file:\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"content\" string=\"true\">nested</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>".to_owned(),
        ),
        (
            "bundle-11",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\"><｜DSML｜ parameter name=\"query\" string=\"true\"></｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".to_owned(),
        ),
    ];
    for (id, value) in inner_values {
        let text = format!(
            "<｜DSML｜ calls>\n\
             <｜DSML｜ invoke name=\"write_file\">\n\
             <｜DSML｜ parameter name=\"path\" string=\"true\">/tmp/example.txt</｜DSML｜ parameter>\n\
             <｜DSML｜ parameter name=\"content\" string=\"true\">{value}</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n\
             </｜DSML｜ calls>"
        );
        let expected = expected_call(
            "write_file",
            arguments(&[("path", "/tmp/example.txt"), ("content", &value)]),
        );
        out.push((id, text, expected));
    }

    assert_eq!(out.len(), 23, "22 bundles plus the extra bare-invoke shape");
    out
}

#[test]
fn representative_round2_shapes_have_the_expected_outcome() {
    let declared = ["lookup", "compute", "write_file"];
    for (id, text, expected) in skeletons() {
        let config = config(&declared);
        let output = whole(&text, &config);
        assert_eq!(output, expected, "{id}: outcome");
        if id.starts_with("bundle-0") || id == "bundle-20" {
            // The short command fixtures are cheap enough for every split.
            if text.len() < 400 {
                check_all_splits(&config, &text, &expected);
            } else {
                let (_, halves) = parse_halves(&config, &text);
                assert_eq!(halves, expected, "{id}: halves");
            }
        }
    }
}

#[test]
fn an_unbalanced_close_after_a_discarded_close_is_still_an_error() {
    // The frozen TC-019 shape: the first parameter close is the real end, and
    // "b" before the invoke close is the declared frame's grammar break.
    let text = "<｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\">\
                <｜DSML｜ parameter name=\"query\" string=\"true\">a\
                </｜DSML｜ parameter>b</｜DSML｜ invoke></｜DSML｜ calls>";
    let error = parse_native(config(&["lookup"]), text).expect_err("frozen TC-019");
    assert_eq!(error.stage, ember_core::tool_parser::NativeStage::Emit);
    assert_eq!(
        error.message,
        "tool argument frame is ambiguous or malformed"
    );
}

#[test]
fn a_string_value_with_an_unbalanced_inner_open_still_ends_as_an_error() {
    // The input this rule does not recover: an inner parameter open with no
    // close keeps the nesting above zero, so the real close is not the end.
    let text = "<｜DSML｜ calls><｜DSML｜ invoke name=\"write_file\">\
                <｜DSML｜ parameter name=\"content\" string=\"true\">\
                <｜DSML｜ parameter name=\"query\" string=\"true\">x\
                </｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
    let error = parse_native(config(&["write_file"]), text).expect_err("unbalanced inner open");
    assert_eq!(error.stage, ember_core::tool_parser::NativeStage::Finish);
    assert!(error.message.contains("incomplete"), "{}", error.message);
}

/// The builder's content-free skeletons, section by section. The serving
/// projection starts after the shared reasoning close (an example before it
/// is reasoning, not a call), exactly as `split_answer`/`native_view` do.
fn builder_skeletons() -> Vec<(u32, String)> {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/tool_frame_skeletons.txt");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let mut out: Vec<(u32, String)> = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("### ") {
            let id = rest
                .split_whitespace()
                .next()
                .and_then(|id| id.parse().ok())
                .expect("skeleton id");
            out.push((id, String::new()));
        } else if let Some((_, body)) = out.last_mut() {
            body.push_str(line);
            body.push('\n');
        }
    }
    out
}

fn declared_names(body: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut rest = body;
    while let Some(at) = rest.find("name=\"") {
        rest = &rest[at + "name=\"".len()..];
        let Some(end) = rest.find('"') else { break };
        let name = &rest[..end];
        if name.contains("declared") && !names.iter().any(|seen| seen == name) {
            names.push(name.to_owned());
        }
        rest = &rest[end..];
    }
    names
}

#[test]
fn the_builder_skeletons_match_the_model_intent() {
    let cases = [
        (1, 1),
        (2, 1),
        (3, 2),
        (4, 0),
        (5, 1),
        (6, 1),
        (7, 1),
        (8, 1),
        (9, 1),
        (10, 1),
        (11, 1),
        (12, 1),
        (13, 2),
        (14, 2),
        (15, 1),
        (16, 1),
        (17, 0),
        (18, 1),
        (19, 1),
        (20, 1),
        (21, 1),
        (22, 1),
        (23, 2),
        (24, 1),
        (25, 1),
    ];
    let skeletons = builder_skeletons();
    assert_eq!(skeletons.len(), 25, "25 skeletons");
    for (id, calls) in cases {
        let (_, body) = skeletons
            .iter()
            .find(|(skeleton, _)| *skeleton == id)
            .unwrap_or_else(|| panic!("skeleton {id}"));
        let projected = ember_core::reasoning::reasoning_close(body)
            .map(|close| &body[close.end()..])
            .unwrap_or(body)
            .trim_start_matches(['\n', '\r']);
        let mut config = config(&[]);
        config.declared_tools = Some(declared_names(body));
        let output = parse_native(config, projected)
            .unwrap_or_else(|error| panic!("skeleton {id}: {error:?}\n{projected}"));
        assert_eq!(output.calls.len(), calls, "skeleton {id}: {output:?}");
        if calls == 0 {
            assert!(
                output
                    .content
                    .as_deref()
                    .is_some_and(|text| !text.trim().is_empty()),
                "skeleton {id}: text: {output:?}"
            );
        } else {
            assert!(
                output
                    .calls
                    .iter()
                    .all(|call| call.name.contains("declared")),
                "skeleton {id}: declared names: {output:?}"
            );
        }
    }
}
