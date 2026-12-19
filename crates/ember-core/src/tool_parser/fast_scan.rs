//! Fast tag-prefix screening and SIMD/SWAR JSON string escaping for [`super::NativeParser`].
//!
//! Every helper here is pure and allocation-free (except the caller-owned `out`
//! buffer), delegating long-input scans to [`super::simd`]'s runtime-dispatched
//! Zen-3-safe AVX2 primitives with portable scalar/SWAR fallbacks. The screening
//! predicates are strictly conservative: they return `false` only when no marker
//! or non-empty marker prefix can occur anywhere in the chunk, keeping ordinary
//! `<` bytes in source code (`Vec<T>`, `a < b`, `<div>`, `</div>`) on the
//! zero-staging fast path.

use super::{simd, Mode, NativeToolFormat};

/// Byte-slice variant of [`has_dsml_tag_candidate`] for short suffix windows
/// where callers index raw bytes without aligning to a UTF-8 char boundary.
#[inline]
pub(super) fn has_dsml_tag_candidate_bytes(bytes: &[u8]) -> bool {
    simd::has_lt_followed_by_2(bytes, 0xEF, 0xEF)
}

/// Fast candidate check for any DSML frame/value/text tag or partial prefix.
/// Every marker in `DSML_VALUE_TAGS` and `DSML_TEXT_MARKERS` starts with `<｜`
/// (`[0x3C, 0xEF, ...]`) or `</｜` (`[0x3C, 0x2F, 0xEF, ...]`). Ordinary `<`
/// bytes in code (`Vec<T>`, `a < b`, `<div>`, `</div>`) return `false`.
#[inline]
pub(super) fn has_dsml_tag_candidate(s: &str) -> bool {
    simd::has_lt_followed_by_2(s.as_bytes(), 0xEF, 0xEF)
}

/// Fast candidate check for a single `</<third>...` close tag (`</parameter>`,
/// `</arg_value>`, `</think>`) or any non-empty prefix (`<`, `</`, `</<third>`).
#[inline]
pub(super) fn has_close_tag_candidate(s: &str, third: u8) -> bool {
    simd::has_lt_close_tag(s.as_bytes(), third)
}

/// Fast candidate check for any text-mode marker (`<think>` at `Mode::Start`,
/// `DSML_TEXT_MARKERS` for DSML, or `<tool_call>` / `</tool_call>` for Qwen/GLM).
#[inline]
pub(super) fn has_text_marker_candidate(mode: Mode, format: &NativeToolFormat, s: &str) -> bool {
    let bytes = s.as_bytes();
    if mode == Mode::Start && bytes[0] == b'<' && (bytes.len() == 1 || bytes[1] == b't') {
        return true;
    }
    match format {
        NativeToolFormat::Dsml { .. } => has_dsml_tag_candidate(s),
        NativeToolFormat::QwenCoder { .. } | NativeToolFormat::GlmArgumentTags => {
            simd::has_lt_followed_by_2(bytes, b't', b't')
        }
    }
}

/// Byte offset before any trailing ASCII `\n`/`\r` run.
#[inline]
pub(super) fn trim_trailing_newlines_len(bytes: &[u8]) -> usize {
    let mut end = bytes.len();
    while end > 0 && matches!(bytes[end - 1], b'\n' | b'\r') {
        end -= 1;
    }
    end
}

/// Exact per-byte SWAR mask marking every lane of little-endian word `w` that
/// requires JSON string escaping (`< 0x20`, `"` or `\`). Bit `8*k + 7` is set
/// at the lowest escaping lane `k` (zero iff no lane needs escaping).
#[inline(always)]
pub(super) fn word_json_escape_mask(w: u64) -> u64 {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    // `b < 0x20` iff `(b & 0xE0) == 0`; exact for all 256 byte values.
    let low_ctrl = w & 0xE0E0_E0E0_E0E0_E0E0;
    let has_ctrl = low_ctrl.wrapping_sub(LO) & !low_ctrl & HI;
    let q = w ^ (LO * u64::from(b'"'));
    let has_q = q.wrapping_sub(LO) & !q & HI;
    let bs = w ^ (LO * u64::from(b'\\'));
    let has_bs = bs.wrapping_sub(LO) & !bs & HI;
    has_ctrl | has_q | has_bs
}

#[inline(always)]
pub(super) fn json_char_len(ch: char) -> usize {
    let code = ch as u32;
    if code < 0x80 {
        1 + simd::json_byte_extra_len(code as u8)
    } else {
        ch.len_utf8()
    }
}

/// Single-pass ASCII validation + exact JSON-escaped byte length. Returns
/// `None` if `piece` contains any non-ASCII byte (`>= 0x80`).
#[inline]
pub(super) fn ascii_json_body_len(piece: &str) -> Option<usize> {
    let bytes = piece.as_bytes();
    Some(bytes.len() + simd::ascii_json_body_extra_len(bytes)?)
}

/// Exact byte length of `piece` when encoded as a JSON string body (without
/// outer quotes), matching `serde_json::to_string(piece).len() - 2`.
#[inline]
pub(super) fn json_string_body_len(piece: &str) -> usize {
    let bytes = piece.as_bytes();
    bytes.len() + simd::json_string_body_extra_len(bytes)
}

#[inline]
pub(super) fn push_escaped_byte(b: u8, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    match b {
        b'"' => out.push_str("\\\""),
        b'\\' => out.push_str("\\\\"),
        0x08 => out.push_str("\\b"),
        b'\t' => out.push_str("\\t"),
        b'\n' => out.push_str("\\n"),
        0x0c => out.push_str("\\f"),
        b'\r' => out.push_str("\\r"),
        _ => {
            let esc = [
                b'\\',
                b'u',
                b'0',
                b'0',
                HEX[(b >> 4) as usize],
                HEX[(b & 0x0f) as usize],
            ];
            out.push_str(std::str::from_utf8(&esc).expect("ASCII hex escape"));
        }
    }
}

/// Append `piece` as the escaped body of a JSON string directly into `out`,
/// byte-identical to `serde_json::to_string(piece)` stripped of its outer `"`s.
#[inline]
pub(super) fn push_escaped_json_string_body(piece: &str, out: &mut String) {
    simd::push_escaped_json_string_body(piece, out);
}

/// Append `value` in compact JSON directly into `out`, byte-identical to
/// `serde_json::to_string(value)` without intermediate heap allocations.
pub(super) fn push_compact_json_value(value: &serde_json::Value, out: &mut String) {
    use std::fmt::Write as _;
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => {
            let _ = write!(out, "{n}");
        }
        serde_json::Value::String(s) => {
            out.push('"');
            push_escaped_json_string_body(s, out);
            out.push('"');
        }
        serde_json::Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_compact_json_value(item, out);
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('"');
                push_escaped_json_string_body(k, out);
                out.push_str("\":");
                push_compact_json_value(v, out);
            }
            out.push('}');
        }
    }
}

/// Exact compact JSON byte length of `value`, matching
/// `serde_json::to_string(value).unwrap().len()` with zero heap allocations.
pub(super) fn compact_json_value_len(value: &serde_json::Value) -> usize {
    use std::fmt::{self, Write as _};
    struct LenWriter(usize);
    impl fmt::Write for LenWriter {
        #[inline]
        fn write_str(&mut self, s: &str) -> fmt::Result {
            self.0 += s.len();
            Ok(())
        }
    }
    match value {
        serde_json::Value::Null => 4,
        serde_json::Value::Bool(true) => 4,
        serde_json::Value::Bool(false) => 5,
        serde_json::Value::Number(n) => {
            let mut w = LenWriter(0);
            let _ = write!(w, "{n}");
            w.0
        }
        serde_json::Value::String(s) => 2 + json_string_body_len(s),
        serde_json::Value::Array(items) => {
            let mut total = 2 + items.len().saturating_sub(1);
            for item in items {
                total += compact_json_value_len(item);
            }
            total
        }
        serde_json::Value::Object(map) => {
            let mut total = 2 + map.len().saturating_sub(1);
            for (k, v) in map {
                total += 3 + json_string_body_len(k) + compact_json_value_len(v);
            }
            total
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool_parser::{
        parse_native, NativeEvent, NativeParser, NativeToolFormat, ParserConfig,
    };
    use serde_json::json;
    use std::sync::Arc;

    #[test]
    fn swar_word_json_escape_mask_matches_scalar_all_bytes_and_lanes() {
        let scalar_first = |bytes: [u8; 8]| -> Option<usize> {
            bytes
                .iter()
                .position(|&b| b < 0x20 || b == b'"' || b == b'\\')
        };
        // Exhaustively check every byte 0..=255 in every lane 0..8 against a
        // clean background, plus adjacent borrow edge patterns (0x00, 0x1F,
        // 0x20, 0x21, 0x22, 0x5C, 0x7F, 0x80, 0xFF).
        for lane in 0..8 {
            for b in 0u8..=255 {
                for bg in [b'a', 0x20, 0x7F, 0x80, 0xFF] {
                    let mut arr = [bg; 8];
                    arr[lane] = b;
                    let w = u64::from_le_bytes(arr);
                    let mask = word_json_escape_mask(w);
                    let got = (mask != 0).then(|| (mask.trailing_zeros() as usize) >> 3);
                    assert_eq!(
                        got,
                        scalar_first(arr),
                        "lane={lane} b={b:#04x} bg={bg:#04x}"
                    );
                }
            }
        }
        // Multiple escaping bytes in one word: lowest lane must win regardless
        // of higher-lane borrow patterns.
        let edge = [0x00u8, 0x1F, 0x20, 0x21, b'"', b'\\', 0x80, 0xFF];
        for &a in &edge {
            for &b in &edge {
                for &c in &edge {
                    let arr = [0x20, a, 0x80, b, c, 0x20, 0xFF, 0x7F];
                    let w = u64::from_le_bytes(arr);
                    let mask = word_json_escape_mask(w);
                    let got = (mask != 0).then(|| (mask.trailing_zeros() as usize) >> 3);
                    assert_eq!(got, scalar_first(arr), "arr={arr:?}");
                }
            }
        }
    }

    #[test]
    fn ascii_json_body_len_and_swar_escape_match_serde_json_across_boundaries() {
        let mut samples = vec![
            String::new(),
            "a".to_owned(),
            "01234567".to_owned(),
            "012345678".to_owned(),
            "fn f(x: &Vec<u32>) -> bool { x.len() < 8 }\n".to_owned(),
            "\"\\\x00\x07\x08\t\n\x0b\x0c\r\x1f !~".to_owned(),
            "prefix0123456789\"middle\\end\n\t\x01tail".to_owned(),
            "héllo \"wörld\" 🚀\n0123456789".to_owned(),
        ];
        // Every single byte 0..=127 positioned at every offset 0..=15.
        for offset in 0..16 {
            let mut s = "x".repeat(offset);
            for b in 0u8..=127 {
                s.push(b as char);
            }
            samples.push(s);
        }
        for s in &samples {
            let expected = serde_json::to_string(s).unwrap();
            let expected_body = &expected[1..expected.len() - 1];
            let mut got = String::new();
            push_escaped_json_string_body(s, &mut got);
            assert_eq!(got, expected_body, "escape mismatch for {s:?}");
            assert_eq!(
                json_string_body_len(s),
                expected_body.len(),
                "len mismatch for {s:?}"
            );
            if s.is_ascii() {
                assert_eq!(
                    ascii_json_body_len(s),
                    Some(expected_body.len()),
                    "ascii len mismatch for {s:?}"
                );
            } else {
                assert_eq!(ascii_json_body_len(s), None);
            }
        }
        for code in 0u32..=0x10FFFF {
            if let Some(ch) = char::from_u32(code) {
                if code < 0x100
                    || code == 0x7FF
                    || code == 0x800
                    || code == 0xFFFF
                    || code == 0x10000
                {
                    let mut buf = [0u8; 4];
                    let s = ch.encode_utf8(&mut buf);
                    assert_eq!(json_char_len(ch), json_string_body_len(s));
                }
            }
        }
    }

    #[test]
    fn fast_streaming_matches_whole_and_every_split_with_angle_brackets_and_newlines() {
        let code = "fn f(a: &Vec<u32>, b: &Option<Vec<i64>>) -> bool {\n\
                    \tif a.len() < 10 && b.is_some() { \"<div>hi</div>\\n\" }\n\
                    \t// UTF-8: café 🚀 </not_a_tag> <tag>\n\
                    }\n";
        let schema = json!({
            "write_file": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "content": { "type": "string" },
                    "flag": { "type": "boolean" }
                }
            }
        });
        let schemas = Arc::new(schema.as_object().unwrap().clone());

        let cases = [
            (
                NativeToolFormat::Dsml {
                    tag_separator: "｜".into(),
                },
                format!(
                    "<think>Check Vec<u32> and a < b.\nLine 2\n\n</think>\n\
                     Prose with Option<T> and </div>.\n\
                     <｜DSML｜function_calls>\n\
                     <｜DSML｜invoke name=\"write_file\">\n\
                     <｜DSML｜parameter name=\"path\" string=\"true\">src/lib.rs</｜DSML｜parameter>\n\
                     <｜DSML｜parameter name=\"content\" string=\"true\">{code}</｜DSML｜parameter>\n\
                     <｜DSML｜parameter name=\"flag\" string=\"false\">true</｜DSML｜parameter>\n\
                     </｜DSML｜invoke>\n\
                     </｜DSML｜function_calls>"
                ),
            ),
            (
                NativeToolFormat::QwenCoder {
                    wrapping_newlines: true,
                    terminal_markers: vec![],
                },
                format!(
                    "<think>Check Vec<u32> and a < b.\nLine 2\n\n</think>\n\
                     Prose with Option<T> and </div>.\n\
                     <tool_call>\n\
                     <function=write_file>\n\
                     <parameter=path>src/lib.rs</parameter>\n\
                     <parameter=content>\n{code}\n</parameter>\n\
                     <parameter=flag>true</parameter>\n\
                     </function>\n\
                     </tool_call>"
                ),
            ),
            (
                NativeToolFormat::GlmArgumentTags,
                format!(
                    "<think>Check Vec<u32> and a < b.\nLine 2\n\n</think>\n\
                     Prose with Option<T> and </div>.\n\
                     <tool_call>write_file\n\
                     <arg_key>path</arg_key><arg_value>src/lib.rs</arg_value>\n\
                     <arg_key>content</arg_key><arg_value>{code}</arg_value>\n\
                     <arg_key>flag</arg_key><arg_value>true</arg_value>\n\
                     </tool_call>"
                ),
            ),
        ];

        for (fmt, text) in cases {
            let mut cfg = ParserConfig::new(fmt);
            cfg.declared_tools = Some(vec!["write_file".into()]);
            cfg.schemas = Some(Arc::clone(&schemas));
            cfg.reject_duplicate_parameters = true;
            let cfg = Arc::new(cfg);

            let whole = parse_native(Arc::clone(&cfg), &text).unwrap();
            let mut ref_ev_parser = NativeParser::new(Arc::clone(&cfg));
            let ref_events = ref_ev_parser.feed(&text).unwrap();
            let (ref_tail, ref_out) = ref_ev_parser.finish_with_events().unwrap();
            assert_eq!(ref_out, whole);

            // Verify byte-exact ParsedOutput and joined events across chunk
            // widths 1, 2, 3, 4, 7, 19, 64 (covering every split of `<`, `</`,
            // `\n`, UTF-8 multi-byte chars, and 64-char fragment boundaries).
            for step in [1usize, 2, 3, 4, 7, 19, 64] {
                let mut chunks = Vec::new();
                let mut i = 0;
                while i < text.len() {
                    let mut end = (i + step).min(text.len());
                    while end < text.len() && !text.is_char_boundary(end) {
                        end += 1;
                    }
                    chunks.push(&text[i..end]);
                    i = end;
                }

                // 1. Per-char `feed` matches exact event stream AND output.
                let mut p_feed = NativeParser::new(Arc::clone(&cfg));
                let mut all_events = Vec::new();
                for &ch in &chunks {
                    all_events.extend(p_feed.feed(ch).unwrap());
                }
                let (tail, out) = p_feed.finish_with_events().unwrap();
                all_events.extend(tail);
                assert_eq!(out, whole, "feed output mismatch step={step}");
                let mut expected_events = ref_events.clone();
                expected_events.extend(ref_tail.clone());
                assert_eq!(
                    all_events, expected_events,
                    "feed events mismatch step={step}"
                );

                // 2. Coalesced + recycle_publication joins to identical channels.
                let mut p_coal = NativeParser::new(Arc::clone(&cfg));
                let mut evs = Vec::new();
                let mut coal_reasoning = String::new();
                let mut coal_content = String::new();
                let mut coal_args = String::new();
                for &ch in &chunks {
                    p_coal.feed_coalesced_into(ch, &mut evs).unwrap();
                    for ev in &evs {
                        match ev {
                            NativeEvent::Reasoning(s) => coal_reasoning.push_str(s),
                            NativeEvent::Content(s) => coal_content.push_str(s),
                            NativeEvent::ToolArguments { delta, .. } => coal_args.push_str(delta),
                            _ => {}
                        }
                    }
                    p_coal.recycle_publication(&mut evs);
                }
                let (tail, out_coal) = p_coal.finish_with_events().unwrap();
                for ev in &tail {
                    match ev {
                        NativeEvent::Reasoning(s) => coal_reasoning.push_str(s),
                        NativeEvent::Content(s) => coal_content.push_str(s),
                        NativeEvent::ToolArguments { delta, .. } => coal_args.push_str(delta),
                        _ => {}
                    }
                }
                assert_eq!(out_coal, whole, "coalesced output mismatch step={step}");
                assert_eq!(
                    coal_reasoning,
                    whole.reasoning.as_deref().unwrap_or(""),
                    "coalesced reasoning mismatch step={step}"
                );
                assert_eq!(
                    coal_content,
                    whole.content.as_deref().unwrap_or(""),
                    "coalesced content mismatch step={step}"
                );
                assert_eq!(
                    coal_args, whole.calls[0].arguments,
                    "coalesced args mismatch step={step}"
                );

                // 3. `mask_only` reaches identical completion without error.
                let mut p_mask = NativeParser::new_mask_only(Arc::clone(&cfg));
                for &ch in &chunks {
                    p_mask.feed(ch).unwrap();
                }
                assert!(p_mask.is_complete(), "mask_only incomplete step={step}");
            }
        }
    }

    #[test]
    fn push_compact_json_value_and_len_match_serde_json() {
        let cases = [
            json!(null),
            json!(true),
            json!(false),
            json!(0),
            json!(-1),
            json!(i64::MIN),
            json!(u64::MAX),
            json!(0.0),
            json!(-0.0),
            json!(123.456789),
            json!(1e20),
            json!(1e-7),
            json!(""),
            json!("plain ascii longer than sixteen bytes for swar"),
            json!("quote\"back\\ctrl\x00\x08\x0c\n\r\t\x1futf8—日本語"),
            json!([1, "two", true, null, {"a": [false, "x\ny"], "b\"": 42}]),
            json!({
                "field": "passed",
                "nested": {"arr": [0, -5, 1.5, "\u{0001}tail"]},
                "empty_obj": {},
                "empty_arr": []
            }),
        ];
        for value in &cases {
            let expected = serde_json::to_string(value).unwrap();
            let mut got = String::new();
            push_compact_json_value(value, &mut got);
            assert_eq!(got, expected, "compact JSON mismatch for {value:?}");
            assert_eq!(
                compact_json_value_len(value),
                expected.len(),
                "compact JSON len mismatch for {value:?}"
            );
        }
    }

    #[test]
    fn dsml_trailing_close_and_text_prefix_fast_paths_match_byte_by_byte() {
        let cfg = Arc::new(ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        }));
        let pieces: &[(&str, bool)] = &[
            ("Prose before call with Vec<u8> and a/b.\n\n<", false),
            ("｜DSML｜", true),
            (" calls>\n<", false),
            ("｜DSML｜", true),
            (" invoke name=\"edit\">\n<", false),
            ("｜DSML｜", true),
            (
                " parameter name=\"code\" string=\"true\">fn f<T>(x: T) -> bool { a < b && c </",
                false,
            ),
            ("｜DSML｜", true),
            (" parameter>\n<", false),
            ("｜DSML｜", true),
            (
                " parameter name=\"flag\" string=\"false\">{\"ok\": true, \"n\": 7}</",
                false,
            ),
            ("｜DSML｜", true),
            (" parameter>\n</", false),
            ("｜DSML｜", true),
            (" invoke>\n</", false),
            ("｜DSML｜", true),
            (" calls>Trailing prose with </", false),
            ("｜DSML｜", true),
            (" calls> tail<", false),
            ("end", false),
        ];
        let fast =
            crate::tool_parser::parse_native_pieces(Arc::clone(&cfg), pieces.iter().copied())
                .unwrap();
        let mut char_by_char = NativeParser::new(Arc::clone(&cfg));
        for &(s, added) in pieces {
            if added {
                char_by_char.feed_kind(s, true).unwrap();
            } else {
                for ch in s.chars() {
                    let mut buf = [0u8; 4];
                    char_by_char
                        .feed_kind(ch.encode_utf8(&mut buf), false)
                        .unwrap();
                }
            }
        }
        let slow = char_by_char.finish().unwrap();
        assert_eq!(fast, slow);
    }
}
