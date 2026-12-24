//! Read-only next-token queries. The accepted parser prefix owns the frame,
//! value nesting, and argument map; a hypothetical token owns none of them.

use super::*;

pub(super) mod closed_keys;

/// The token index uses the pending name prefix to visit only candidates
/// which could terminate one of this invoke's keys.
pub(super) enum RepeatHint<'a> {
    Inactive,
    /// Only a plain piece that supplies the rest of the opener *and* some
    /// attributes can decide a name or close this header.
    PartialOpener(&'a str),
    Header {
        previous: &'a Map<String, Value>,
        pending: Option<&'a str>,
    },
    /// First name complete. A second `name=` is contradictory even when
    /// its value differs. `typed` is the longest trailing prefix of `name`.
    AfterName {
        typed: usize,
    },
    RecoveringClose {
        indexed_prefix: Option<&'a str>,
    },
    Name {
        typed: &'a str,
        quote: Option<u8>,
        previous: &'a Map<String, Value>,
        pending: Option<&'a str>,
    },
}

/// Single-pass header analysis for a parameter header (`Mode::DsmlInvoke` or
/// `Mode::DsmlValue` with a held sibling opener), computing `ClosedKeys`,
/// `RepeatHint`, `HeaderProbe`, and the exact tag-scanner `quote` state in one
/// walk of `parser.buf` and one schema lookup.
pub(super) struct ParameterHeaderAnalysis<'a> {
    pub(super) closed_keys: Option<closed_keys::ClosedKeys<'a>>,
    pub(super) hint: RepeatHint<'a>,
    pub(super) prepared: Option<HeaderProbe<'a>>,
    pub(super) quote: u8,
    pub(super) properties: Option<&'a Map<String, Value>>,
}

#[inline]
fn inspect_schema_object(schema: &Value) -> (Option<&Map<String, Value>>, bool) {
    let Some(obj) = schema.as_object() else {
        return (None, false);
    };
    let mut properties = None;
    let mut addl_false = false;
    let mut has_pattern = false;
    let mut has_ref = false;
    for (k, v) in obj {
        match k.as_str() {
            "properties" => properties = v.as_object(),
            "additionalProperties" => addl_false = v == &Value::Bool(false),
            "patternProperties" => has_pattern = true,
            "$ref" => has_ref = true,
            _ => {}
        }
    }
    if has_ref {
        return (None, false);
    }
    (properties, addl_false && !has_pattern)
}

impl NativeParser {
    /// Analyze a parameter header in one pass (`sibling_header`, opener match,
    /// schema lookup, and attribute scan). Matches separate calls to
    /// `ClosedKeys::new`, `dsml_repeat_hint`, and `prepared_parameter_header`.
    pub(super) fn analyze_parameter_header(&self) -> ParameterHeaderAnalysis<'_> {
        let Some(offset) = self.sibling_header() else {
            return ParameterHeaderAnalysis {
                closed_keys: None,
                hint: RepeatHint::Inactive,
                prepared: None,
                quote: 0,
                properties: None,
            };
        };
        let held = &self.buf[offset..];
        let kinds = &self.kinds[offset..];
        let call = self.calls.last().expect("sibling in an invoke");
        let previous = &call.args;
        let pending = (self.mode == Mode::DsmlValue).then_some(self.key.as_str());

        let mut partial_fit = false;
        let mut matched_attrs: Option<(&str, usize)> = None;
        for &opener in DSML_PARAMETER_OPEN {
            if let Some(attrs) = held.strip_prefix(opener) {
                if marker_matches(kinds, 0, opener) {
                    matched_attrs = Some((attrs, opener.len()));
                    break;
                }
            } else if partial_marker_fits(kinds, held, 0, opener) {
                partial_fit = true;
            }
        }

        let Some((raw_attrs, opener_len)) = matched_attrs else {
            if !partial_fit {
                return ParameterHeaderAnalysis {
                    closed_keys: None,
                    hint: RepeatHint::Inactive,
                    prepared: None,
                    quote: 0,
                    properties: None,
                };
            }
            let closed_keys = self
                .config
                .schemas
                .as_ref()
                .and_then(|s| s.get(&call.name))
                .and_then(|schema| {
                    let (props, closed) = inspect_schema_object(schema);
                    closed.then_some(props).flatten()
                })
                .map(|properties| {
                    closed_keys::ClosedKeys::for_parameter_opener(
                        properties,
                        previous,
                        pending,
                        held.as_bytes(),
                    )
                });
            return ParameterHeaderAnalysis {
                closed_keys,
                hint: RepeatHint::PartialOpener(held),
                prepared: None,
                quote: 0,
                properties: None,
            };
        };

        let has_close_seq = raw_attrs.contains("</");
        if has_close_seq {
            if let Some(at) = recovering_close(raw_attrs, &kinds[opener_len..], None) {
                let indexed = HeaderProbe::new(raw_attrs, Some(previous), pending, None)
                    .is_some_and(|probe| {
                        AttrText(probe.tail, "")
                            .attribute(false)
                            .is_none_or(|attr| !attr.key.equals("name"))
                    });
                let mut quote = 0u8;
                for b in raw_attrs.bytes() {
                    tag_byte_closes(&mut quote, b);
                }
                return ParameterHeaderAnalysis {
                    closed_keys: closed_keys::ClosedKeys::new(self),
                    hint: RepeatHint::RecoveringClose {
                        indexed_prefix: indexed.then_some(&raw_attrs[at..]),
                    },
                    prepared: None,
                    quote,
                    properties: None,
                };
            }
        }

        let (properties, is_closed_schema) = self
            .config
            .schemas
            .as_ref()
            .and_then(|s| s.get(&call.name))
            .map_or((None, false), inspect_schema_object);

        let mut quote = 0u8;
        let mut has_tag_close = false;
        for b in raw_attrs.bytes() {
            if tag_byte_closes(&mut quote, b) {
                has_tag_close = true;
            }
        }
        let mut probe_ok = !has_tag_close && !has_close_seq;
        let mut probe_tail = raw_attrs;
        let mut probe_quoted: Option<QuotedValue<'_>> = None;
        let mut probe_name: Option<&str> = None;
        let mut probe_props = properties;
        let mut probe_literal = false;

        let mut hint: Option<RepeatHint<'_>> = None;
        let mut ck_done = false;
        let mut ck_header: Option<closed_keys::Header<'_>> = None;
        let mut ck_attrs_tail = raw_attrs;

        let mut cur = raw_attrs;
        while let Some(attr) = AttrText(cur, "").attribute(false) {
            if !ck_done && attr.key.equals("name") {
                ck_done = true;
                if attr.complete {
                    ck_header = None;
                } else if attr.quote.is_some() || !attr.value.is_empty() {
                    if !(attr.quote.is_none() && attr.value.0.contains('<')) {
                        ck_header = Some(closed_keys::Header::Name {
                            typed: attr.value.0,
                            quote: attr.quote,
                        });
                    }
                } else {
                    ck_header = Some(closed_keys::Header::BeforeValue);
                }
            }
            if hint.is_none() && attr.key.equals("name") {
                if attr.complete {
                    let tail = cur.trim_end();
                    let typed = (1..=4)
                        .rev()
                        .find(|&n| tail.ends_with(&"name"[..n]))
                        .unwrap_or(0);
                    hint = Some(RepeatHint::AfterName { typed });
                } else if attr.quote.is_some() || !attr.value.is_empty() {
                    hint = Some(RepeatHint::Name {
                        typed: attr.value.0,
                        quote: attr.quote,
                        previous,
                        pending,
                    });
                }
            }
            if !attr.complete {
                if probe_ok {
                    probe_quoted = attr.quote.map(|q| QuotedValue {
                        key: attr.key.0,
                        value: attr.value.0,
                        quote: q,
                    });
                }
                break;
            }
            if probe_ok {
                if attr.key.equals("name") {
                    let is_repeated = pending.is_some_and(|s| attr.value.equals(s))
                        || (!previous.is_empty() && previous.contains_key(attr.value.0));
                    if probe_name.is_some() || attr.value.is_empty() || is_repeated {
                        probe_ok = false;
                    } else {
                        probe_name = Some(attr.value.0);
                        if !excludes_literal(probe_props, attr.value) {
                            probe_props = None;
                        }
                    }
                } else if probe_props.is_some() && attr.key.equals("string") {
                    probe_literal = attr.value.equals("true");
                }
                probe_tail = attr.rest.0;
            }
            cur = attr.rest.0;
            if !ck_done {
                ck_attrs_tail = cur;
            }
        }

        let closed_keys = if is_closed_schema {
            if let Some(props) = properties {
                let header = if ck_done {
                    ck_header
                } else {
                    let skipped = raw_attrs.len() - ck_attrs_tail.len();
                    let mut attr_quote = 0u8;
                    if skipped != 0 {
                        for b in raw_attrs[..skipped].bytes() {
                            tag_byte_closes(&mut attr_quote, b);
                        }
                    }
                    Some(closed_keys::Header::Attributes {
                        tail: ck_attrs_tail,
                        quote: attr_quote,
                    })
                };
                header.map(|h| closed_keys::ClosedKeys::for_parameter(props, previous, pending, h))
            } else {
                None
            }
        } else {
            None
        };

        let hint = hint.unwrap_or(RepeatHint::Header { previous, pending });
        let prepared = probe_ok.then_some(HeaderProbe {
            tail: probe_tail,
            quoted: probe_quoted,
            name: probe_name,
            quote,
            previous: Some(previous),
            pending,
            properties: probe_props,
            literal: probe_literal,
        });

        ParameterHeaderAnalysis {
            closed_keys,
            hint,
            prepared,
            quote,
            properties,
        }
    }

    /// Whether a model stop ID would truncate a real DSML frame. Under auto,
    /// an outer opener alone may still be quoted prose: wait for the parser
    /// to recognize an invoke. A prompt-forced opener is already control.
    #[must_use]
    pub fn dsml_frame_open(&self) -> bool {
        match self.mode {
            Mode::DsmlInvoke | Mode::DsmlValue => true,
            Mode::DsmlOuter => {
                !self.frame_text
                    && (self.dsml_invokes != 0
                        || self.config.enforce_declared_tools
                        || (self.config.starts_in_tool_calls
                            && !self.frame_prefix.starts_with('<')))
            }
            _ => false,
        }
    }

    // A token has homogeneous provenance. No DSML tag can be wholly inside
    // one token: '<' and the tag keyword are plain, '｜DSML｜' is added.
    // A candidate can therefore settle a sibling name only once the accepted
    // prefix contains at least the marker through its added span.
    fn sibling_header(&self) -> Option<usize> {
        let offset = match self.mode {
            Mode::DsmlInvoke => 0,
            Mode::DsmlValue if self.dsml_value_param_depth == 0 => {
                // The parser holds a depth-zero close until its follower
                // proves it ends the value. The current key is not in args yet.
                if !self.buf.starts_with("</") {
                    return None;
                }
                let end = DSML_PARAMETER_CLOSE.iter().find_map(|tag| {
                    (self.buf.starts_with(*tag) && marker_matches(&self.kinds, 0, tag))
                        .then_some(tag.len())
                })?;
                end + leading_whitespace_len(&self.buf[end..])
            }
            _ => return None,
        };
        self.buf[offset..]
            .starts_with("<｜DSML｜")
            .then_some(offset)
    }

    #[cfg(test)]
    pub(super) fn dsml_repeat_hint(&self) -> RepeatHint<'_> {
        let Some(offset) = self.sibling_header() else {
            return RepeatHint::Inactive;
        };
        let held = &self.buf[offset..];
        let kinds = &self.kinds[offset..];
        let previous = &self.calls.last().expect("sibling in an invoke").args;
        let pending = (self.mode == Mode::DsmlValue).then_some(self.key.as_str());
        for &opener in DSML_PARAMETER_OPEN {
            let Some(attrs) = held.strip_prefix(opener) else {
                if partial_marker_fits(kinds, held, 0, opener) {
                    return RepeatHint::PartialOpener(held);
                }
                continue;
            };
            if !marker_matches(kinds, 0, opener) {
                continue;
            }
            if let Some(at) = recovering_close(attrs, &kinds[opener.len()..], None) {
                // Apart from recovery, the marker bytes are ordinary attribute
                // text. Check that no committed name already vetoes every
                // continuation and no unfinished name value can still become
                // empty or repeated at just a quote/whitespace. A new `name=`
                // must then be wholly in the piece: no prefix of either close
                // after its added marker ends in `n`, `na`, `nam` or `name`.
                let indexed =
                    HeaderProbe::new(attrs, Some(previous), pending, None).is_some_and(|probe| {
                        AttrText(probe.tail, "")
                            .attribute(false)
                            .is_none_or(|attr| !attr.key.equals("name"))
                    });
                return RepeatHint::RecoveringClose {
                    indexed_prefix: indexed.then_some(&attrs[at..]),
                };
            }
            let mut attrs = AttrText(attrs, "");
            while let Some(attr) = attrs.attribute(false) {
                if attr.key.equals("name") {
                    if attr.complete {
                        let tail = attrs.0.trim_end();
                        let typed = (1..=4)
                            .rev()
                            .find(|&n| tail.ends_with(&"name"[..n]))
                            .unwrap_or(0);
                        return RepeatHint::AfterName { typed };
                    }
                    if attr.quote.is_some() || !attr.value.is_empty() {
                        return RepeatHint::Name {
                            typed: attr.value.0,
                            quote: attr.quote,
                            previous,
                            pending,
                        };
                    }
                }
                if !attr.complete {
                    break;
                }
                attrs = attr.rest;
            }
            return RepeatHint::Header { previous, pending };
        }
        RepeatHint::Inactive
    }

    fn parameter_properties(&self) -> Option<&Map<String, Value>> {
        let schema = self
            .config
            .schemas
            .as_ref()?
            .get(&self.calls.last()?.name)?;
        if schema.get("$ref").is_some() {
            return None;
        }
        schema.get("properties")?.as_object()
    }

    /// Prepare the accepted part of an ordinary parameter header once per
    /// mask row, not once per candidate. A partial keyword or a possible
    /// recovered close still needs the candidate's bytes and provenance.
    #[cfg(test)]
    pub(super) fn prepared_parameter_header(&self) -> Option<HeaderProbe<'_>> {
        let offset = self.sibling_header()?;
        let held = &self.buf[offset..];
        let kinds = &self.kinds[offset..];
        let (opener, attrs) = DSML_PARAMETER_OPEN
            .iter()
            .find_map(|&tag| held.strip_prefix(tag).map(|attrs| (tag, attrs)))?;
        if !marker_matches(kinds, 0, opener) || attrs.contains("</") {
            return None;
        }
        HeaderProbe::new(
            attrs,
            Some(&self.calls.last()?.args),
            (self.mode == Mode::DsmlValue).then_some(self.key.as_str()),
            self.parameter_properties(),
        )
    }

    /// A single plain piece can finish a structural close only after the
    /// parser holds its entire added marker. A buffered *parameter* close
    /// awaiting its follower is distinct: an invoke close there is legal.
    pub(super) fn malformed_value_close_suffixes(&self) -> impl Iterator<Item = &[u8]> {
        let tags = if self.mode == Mode::DsmlValue
            && self.value_invoke_close_is_malformed()
            && self.buf.starts_with("</｜DSML｜")
        {
            DSML_INVOKE_CLOSE
        } else {
            &[]
        };
        tags.iter()
            .filter(|&&tag| partial_marker_fits(&self.kinds, &self.buf, 0, tag))
            .map(|&tag| &tag.as_bytes()[self.buf.len()..])
    }

    /// Check one token's bytes *before* accepting it. `added` is the same
    /// vocabulary provenance as in [`Self::feed_kind`]. Veto a committed
    /// empty/repeated key or a second `name=` in a parameter header, not a
    /// prefix of a longer key. The model stop IDs are a separate test
    /// ([`Self::dsml_frame_open`]); caller-imposed limits are not token IDs.
    /// If the decoder is holding an unfinished ordinary UTF-8 scalar, include
    /// its bytes before the candidate's ordinary bytes, as in committed decode.
    #[must_use]
    pub fn dsml_allows_piece(&self, piece: &[u8], added: bool) -> bool {
        if closed_keys::ClosedKeys::new(self).is_some_and(|keys| !keys.allows(piece, added)) {
            return false;
        }
        let Some(offset) = self.sibling_header() else {
            return added
                || !self
                    .malformed_value_close_suffixes()
                    .any(|s| piece.starts_with(s));
        };
        let held = &self.buf[offset..];
        let kinds = &self.kinds[offset..];
        for &opener in DSML_PARAMETER_OPEN {
            let (left, right) = if let Some(attrs) = held.strip_prefix(opener) {
                if !marker_matches(kinds, 0, opener) {
                    continue;
                }
                (attrs, piece)
            } else {
                // The rest of this marker is entirely plain (sibling_header
                // required the special span). Added bytes cannot finish it.
                if added || !partial_marker_fits(kinds, held, 0, opener) {
                    continue;
                }
                let Some(attrs) = piece.strip_prefix(&opener.as_bytes()[held.len()..]) else {
                    continue;
                };
                ("", attrs)
            };
            let right = String::from_utf8_lossy(right);
            let known = &self.calls.last().expect("sibling in an invoke").args;
            let repeated = |name: &str| {
                known.contains_key(name) || (self.mode == Mode::DsmlValue && name == self.key)
            };
            // step_dsml_invoke can recover a missing '>' from the parameter
            // close. In that spelling the close itself can delimit an
            // unquoted name. Do not ban '<': it may still be part of a name.
            if !added && !left.is_empty() && piece.contains(&b'>') {
                if let Some(at) = recovering_close(left, &kinds[opener.len()..], Some(piece)) {
                    return parse_open_prefix(&left[..at]).is_some_and(|(attrs, _)| {
                        attrs.name_count == 1
                            && attrs.name.as_deref().is_some_and(|n| {
                                if n.is_empty() || repeated(n) {
                                    return false;
                                }
                                attrs.string != Some(true)
                                    || !excludes_literal(
                                        self.parameter_properties(),
                                        AttrText(n, ""),
                                    )
                            })
                    });
                }
            }
            return named_header_allows(
                left,
                &right,
                self.parameter_properties(),
                |name| match name {
                    AttrText("", s) | AttrText(s, "") => repeated(s),
                    _ => {
                        (self.mode == Mode::DsmlValue && name.equals(&self.key))
                            || known.keys().any(|s| name.equals(s))
                    }
                },
            );
        }
        true
    }
}

/// With a split `name` key, only a complete first value can be empty or
/// repeat a previous parameter. Header-closing pieces are checked separately.
pub(super) fn finishes_split_name(typed: usize, piece: &str) -> bool {
    AttrText(&"name"[..typed], piece)
        .attribute(false)
        .is_some_and(|attr| attr.complete && attr.key.equals("name"))
}

/// Whether `piece` following an unquoted attribute prefix `left` (`""` or a
/// prefix of `"name"`) completes any non-empty `name=<val>` attribute before
/// an unquoted tag close. Only those tokens can trigger a duplicate-key veto.
pub(super) fn finishes_name_after(left: &str, piece: &[u8]) -> bool {
    let mut quote = 0u8;
    let end = piece.iter().position(|&b| tag_byte_closes(&mut quote, b));
    let right = String::from_utf8_lossy(&piece[..end.unwrap_or(piece.len())]);
    let mut attrs = AttrText(left, &right);
    let closed = end.is_some();
    while let Some(attr) = attrs.attribute(closed) {
        if attr.key.equals("name") && attr.complete && !attr.value.is_empty() {
            return true;
        }
        if !attr.complete {
            break;
        }
        attrs = attr.rest;
    }
    false
}

/// Without an argument map, the same attribute grammar governs invoke names.
pub(super) fn invoke_header_allows(left: &str, right: &[u8]) -> bool {
    named_header_allows(left, &String::from_utf8_lossy(right), None, |_| false)
}

/// A merged `> ... </` leaves no way to insert a required parameter.
/// Match the name across the cursor and this piece without joining them.
pub(super) fn invoke_needs_argument(left: &str, right: &[u8], config: &ParserConfig) -> bool {
    let Some(schemas) = &config.schemas else {
        return false;
    };
    let right = String::from_utf8_lossy(right);
    let mut attrs = AttrText(left, &right);
    while let Some(attr) = attrs.attribute(true) {
        if !attr.complete {
            break;
        }
        if attr.key.equals("name") {
            let declared = |s: &str| {
                config
                    .declared_tools
                    .as_ref()
                    .is_none_or(|ts| ts.iter().any(|t| t == s))
            };
            let schema = match attr.value {
                AttrText(s, "") | AttrText("", s) => schemas.get(s).filter(|_| declared(s)),
                split => schemas
                    .iter()
                    .find_map(|(s, v)| (split.equals(s) && declared(s)).then_some(v)),
            };
            return schema.is_some_and(|s| dsml_gap::missing_object_key(s, None, None));
        }
        attrs = attr.rest;
    }
    false
}

/// The nonclosing invoke veto is narrower than tag validation: a second
/// assignment is irreversible at `=`, regardless of either name's value.
pub(super) fn invoke_repeats_name(
    probe: Option<&HeaderProbe<'_>>,
    attrs: &str,
    piece: &[u8],
) -> bool {
    if let Some(probe) = probe {
        !probe.check::<true>(piece)
    } else {
        let right = String::from_utf8_lossy(piece);
        let source = AttrText(attrs, &right);
        let end = source.find(tag_end_predicate());
        let attrs = end.map_or(source, |i| source.split_at(i).0);
        !attributes_allow::<true>(attrs, None, None, false, None, end.is_some(), |_| false)
    }
}

fn named_header_allows(
    left: &str,
    right: &str,
    properties: Option<&Map<String, Value>>,
    repeated: impl Fn(AttrText<'_>) -> bool,
) -> bool {
    let source = AttrText(left, right);
    let end = source.find(tag_end_predicate());
    let attrs = end.map_or(source, |i| source.split_at(i).0);
    attributes_allow::<false>(
        attrs,
        None,
        None,
        false,
        properties,
        end.is_some(),
        repeated,
    )
}

/// `string=true` bypasses all value coercion. Only reject it when a direct,
/// understood property constraint proves that no JSON string can satisfy it.
fn excludes_literal(properties: Option<&Map<String, Value>>, name: AttrText<'_>) -> bool {
    let Some(properties) = properties else {
        return false;
    };
    let node = match name {
        AttrText(s, "") | AttrText("", s) => properties.get(s),
        _ => properties
            .iter()
            .find_map(|(k, v)| name.equals(k).then_some(v)),
    };
    let Some(obj) = node.and_then(Value::as_object) else {
        return false;
    };
    fn permits_string(kind: &str) -> Option<bool> {
        match kind {
            "string" => Some(true),
            "boolean" | "number" | "integer" | "null" | "array" | "object" => Some(false),
            _ => None,
        }
    }
    let mut type_val: Option<&Value> = None;
    let mut enum_val: Option<&Value> = None;
    for (k, v) in obj {
        match k.as_str() {
            "$ref" => return false,
            "type" => type_val = Some(v),
            "enum" => enum_val = Some(v),
            _ => {}
        }
    }
    let admits = match type_val {
        None => Some(true),
        Some(Value::String(kind)) => permits_string(kind),
        Some(Value::Array(kinds)) if !kinds.is_empty() => kinds
            .iter()
            .try_fold(false, |any, v| Some(permits_string(v.as_str()?)? || any)),
        _ => None,
    };
    match admits {
        None => false,
        Some(false) => true,
        Some(true) => enum_val
            .and_then(Value::as_array)
            .is_some_and(|choices| !choices.is_empty() && !choices.iter().any(Value::is_string)),
    }
}

pub(super) fn excludes_literal_name(properties: Option<&Map<String, Value>>, name: &str) -> bool {
    excludes_literal(properties, AttrText(name, ""))
}

fn attributes_allow<'a, const DUPLICATE_ONLY: bool>(
    mut attrs: AttrText<'a>,
    first: Option<Attr<'a>>,
    mut name: Option<AttrText<'a>>,
    mut literal: bool,
    properties: Option<&Map<String, Value>>,
    closed: bool,
    repeated: impl Fn(AttrText<'_>) -> bool,
) -> bool {
    // A prepared header drops `properties` as soon as its complete name
    // admits a literal. Don't repeat the schema lookup for each end group.
    let known_nonstring = name.is_some() && properties.is_some();
    let mut next = first.or_else(|| attrs.attribute(closed));
    while let Some(attr) = next {
        if attr.key.equals("name") {
            if name.is_some()
                || (!DUPLICATE_ONLY
                    && attr.complete
                    && (attr.value.is_empty() || repeated(attr.value)))
            {
                return false;
            }
            name = Some(attr.value);
        } else if !DUPLICATE_ONLY && properties.is_some() && attr.key.equals("string") {
            literal = attr.value.equals("true");
        }
        if !attr.complete {
            break;
        }
        attrs = attr.rest;
        next = attrs.attribute(closed);
    }
    DUPLICATE_ONLY
        || !closed
        || (attrs.trim_start().is_empty()
            && name
                .is_some_and(|n| !literal || !(known_nonstring || excludes_literal(properties, n))))
}

/// Per-mask-row cursor. Consume complete attributes and remember the start of
/// an unfinished quoted value. Quote state for finding `>` is independent of
/// attribute validity.
pub(super) struct HeaderProbe<'a> {
    tail: &'a str,
    quoted: Option<QuotedValue<'a>>,
    pub(super) name: Option<&'a str>,
    quote: u8,
    previous: Option<&'a Map<String, Value>>,
    pending: Option<&'a str>,
    properties: Option<&'a Map<String, Value>>,
    literal: bool,
}

/// The accepted value has no closing quote; only the new bytes can supply it.
struct QuotedValue<'a> {
    key: &'a str,
    value: &'a str,
    quote: u8,
}

impl<'a> QuotedValue<'a> {
    fn resume(&self, right: &'a str) -> Attr<'a> {
        let split = right.split_once(char::from(self.quote));
        Attr {
            key: AttrText(self.key, ""),
            value: AttrText(self.value, split.map_or(right, |(value, _)| value)),
            rest: AttrText("", split.map_or("", |(_, rest)| rest)),
            quote: Some(self.quote),
            complete: split.is_some(),
        }
    }
}

impl<'a> HeaderProbe<'a> {
    pub(super) fn invoke(attrs: &'a str) -> Option<Self> {
        Self::new(attrs, None, None, None)
    }

    fn new(
        attrs: &'a str,
        previous: Option<&'a Map<String, Value>>,
        pending: Option<&'a str>,
        properties: Option<&'a Map<String, Value>>,
    ) -> Option<Self> {
        let mut quote = 0;
        if attrs.bytes().any(|b| tag_byte_closes(&mut quote, b)) {
            return None;
        }
        let mut probe = Self {
            tail: attrs,
            quoted: None,
            name: None,
            quote,
            previous,
            pending,
            properties,
            literal: false,
        };
        while let Some(attr) = AttrText(probe.tail, "").attribute(false) {
            if !attr.complete {
                probe.quoted = attr.quote.map(|quote| QuotedValue {
                    key: attr.key.0,
                    value: attr.value.0,
                    quote,
                });
                break;
            }
            if attr.key.equals("name") {
                if probe.name.is_some() || attr.value.is_empty() || probe.repeated(attr.value) {
                    return None;
                }
                probe.name = Some(attr.value.0);
                if !excludes_literal(probe.properties, attr.value) {
                    probe.properties = None;
                }
            } else if probe.properties.is_some() && attr.key.equals("string") {
                probe.literal = attr.value.equals("true");
            }
            probe.tail = attr.rest.0;
        }
        Some(probe)
    }

    fn repeated(&self, name: AttrText<'_>) -> bool {
        self.pending.is_some_and(|s| name.equals(s))
            || self.previous.is_some_and(|keys| match name {
                AttrText("", s) | AttrText(s, "") => keys.contains_key(s),
                _ => keys.keys().any(|s| name.equals(s)),
            })
    }

    /// At an attribute boundary, trailing whitespace is immaterial. Once a
    /// name has been accepted every second name is illegal, regardless of
    /// the argument map. Before the first name, keys can matter.
    pub(super) fn boundary_named(&self) -> Option<bool> {
        (self.quote == 0
            && !(self.literal && self.properties.is_some())
            && self.tail.trim_start().is_empty()
            && (self.name.is_some()
                || (self.pending.is_none() && self.previous.is_none_or(|keys| keys.is_empty()))))
        .then_some(self.name.is_some())
    }

    /// With no assignment in the unfinished attribute, a new name's key
    /// must be wholly in the token or extend this exact prefix.
    pub(super) fn split_name_prefix(&self) -> Option<usize> {
        if self.quote != 0 || self.name.is_some() || self.tail.contains('=') {
            return None;
        }
        let key = self.tail.trim();
        Some(if "name".starts_with(key) {
            key.len()
        } else {
            0
        })
    }

    pub(super) fn schema_can_veto_literal(&self) -> bool {
        self.properties.is_some()
    }

    pub(super) fn has_prior_keys(&self) -> bool {
        self.pending.is_some() || self.previous.is_some_and(|keys| !keys.is_empty())
    }

    /// True when no `name` has been accepted, the tag scanner is outside quotes,
    /// no earlier `string="true"` flag can veto a later name, and `tail` holds at
    /// most whitespace. Context-independent `header_ends[0]` and `name_equals[0]`
    /// vetoes then match `HeaderProbe::invoke("")`.
    pub(super) fn before_name_boundary_common(&self) -> bool {
        self.quote == 0
            && self.name.is_none()
            && !(self.literal && self.properties.is_some())
            && self.tail.trim_start().is_empty()
    }

    /// True when no `name` has been accepted, the tag scanner is outside quotes,
    /// no earlier `string="true"` flag can veto a later name, and `tail` is
    /// optional leading whitespace followed immediately by a non-empty prefix of
    /// `"name"` with no trailing whitespace.
    pub(super) fn split_name_header_common(&self) -> Option<usize> {
        if self.quote != 0 || self.name.is_some() || (self.literal && self.properties.is_some()) {
            return None;
        }
        let key = self.tail.trim_start();
        (!key.is_empty() && "name".starts_with(key)).then_some(key.len())
    }

    /// True when no `name` has been accepted, the tag scanner is outside quotes,
    /// no earlier `string="true"` flag can veto a later name, and `tail` holds
    /// `name=` with only optional whitespace around `name` and after `=`.
    /// Context-independent `header_ends[0]`, `name_equals[0]`, and `empty_names`
    /// vetoes then match `HeaderProbe::invoke(" name=")`.
    pub(super) fn before_value_common(&self) -> bool {
        if self.quote != 0 || self.name.is_some() || (self.literal && self.properties.is_some()) {
            return false;
        }
        let s = self.tail.trim_start();
        let Some(rest) = s.strip_prefix("name") else {
            return false;
        };
        let rest = rest.trim_start();
        let Some(after_eq) = rest.strip_prefix('=') else {
            return false;
        };
        after_eq.trim_start().is_empty()
    }

    /// True when no `name` has been accepted, the tag scanner is outside quotes,
    /// no earlier `string="true"` flag can veto a later name, and `tail` holds
    /// an incomplete unquoted non-empty `name=<val>` attribute.
    /// Context-independent `header_ends[0]` and `name_equals[0]` vetoes then
    /// match `HeaderProbe::invoke(" name=_")`.
    pub(super) fn bare_name_common(&self) -> bool {
        if self.quote != 0
            || self.name.is_some()
            || self.quoted.is_some()
            || (self.literal && self.properties.is_some())
        {
            return false;
        }
        AttrText(self.tail, "")
            .attribute(false)
            .is_some_and(|attr| {
                !attr.complete
                    && attr.key.equals("name")
                    && attr.quote.is_none()
                    && !attr.value.is_empty()
            })
    }

    /// True when the header's unfinished attribute is a quoted `name` whose
    /// quote delimiter agrees with the tag-end scanner (`self.quote`), no
    /// prior `name` was accepted, and no earlier `string="true"` flag can
    /// veto the name once its quote closes.
    pub(super) fn exact_quoted_name_common(&self) -> bool {
        if self.name.is_some() || (self.literal && self.properties.is_some()) {
            return false;
        }
        self.quoted
            .as_ref()
            .is_some_and(|q| q.key == "name" && q.quote == self.quote)
    }

    /// True when a complete `name` has already been accepted, `properties`
    /// cannot veto `string="true"`, the tag scanner is outside quotes, and
    /// `tail` holds a non-empty partial attribute key that cannot complete
    /// `"name"` (e.g. `" string"`). Every header-end and duplicate-`name=`
    /// veto is then identical to `HeaderProbe::invoke(" name='_' _")`.
    pub(super) fn after_name_mid_key_common(&self) -> bool {
        if self.quote != 0
            || self.name.is_none()
            || self.properties.is_some()
            || self.tail.contains(['=', '\'', '"'])
        {
            return false;
        }
        let trimmed = self.tail.trim();
        !trimmed.is_empty() && !"name".starts_with(trimmed)
    }

    /// When a complete `name` has already been accepted, `properties` cannot
    /// veto `string="true"`, and the cursor sits inside a quoted non-`name`
    /// value (`string="...`), every header-end and duplicate-`name=` veto
    /// depends only on the quote delimiter (`0` for `'`, `1` for `"`).
    pub(super) fn after_name_quoted_common(&self) -> Option<usize> {
        if self.name.is_none() || self.properties.is_some() {
            return None;
        }
        let q = self.quoted.as_ref()?;
        if q.quote != self.quote || q.key == "name" {
            return None;
        }
        match self.quote {
            b'\'' => Some(0),
            b'"' => Some(1),
            _ => None,
        }
    }

    /// With no `=` in the unfinished attribute or in a token closing the
    /// header, no further attribute can parse. An invalid literal flag,
    /// a missing name or trailing attribute text still needs an assignment.
    pub(super) fn requires_equals_to_close(&self) -> bool {
        self.quote == 0
            && !self.tail.contains('=')
            && (self.name.is_none()
                || !self.tail.trim_start().is_empty()
                || (self.literal && self.properties.is_some()))
    }

    /// When the held header has not yet decided its name, a single candidate
    /// can finish it (even an unquoted value) and close the tag.
    pub(super) fn completes_call_name(
        &self,
        before_close: &[u8],
        tools: Option<&[String]>,
    ) -> bool {
        let right = String::from_utf8_lossy(before_close);
        let mut attrs = AttrText(self.tail, &right);
        while let Some(attr) = attrs.attribute(true) {
            if !attr.complete {
                break;
            }
            if attr.key.equals("name") {
                return !attr.value.is_empty()
                    && tools.is_none_or(|tools| tools.iter().any(|t| attr.value.equals(t)));
            }
            attrs = attr.rest;
        }
        false
    }

    pub(super) fn allows(&self, piece: &[u8]) -> bool {
        self.check::<false>(piece)
    }

    pub(super) fn allows_duplicate_only(&self, piece: &[u8]) -> bool {
        self.check::<true>(piece)
    }

    fn check<const DUPLICATE_ONLY: bool>(&self, piece: &[u8]) -> bool {
        // With both cursors inside the same non-name value, nothing before
        // its quote can end the tag or start another attribute. The sole
        // meaningful value is exactly ASCII `true`; lossy UTF-8 decoding
        // cannot turn any other byte sequence into those four bytes.
        if let Some(q) = &self.quoted {
            if q.quote == self.quote && q.key != "name" {
                let Some(i) = piece.iter().position(|&b| b == q.quote) else {
                    return true;
                };
                if piece.get(i + 1) == Some(&b'>') {
                    // No following attribute. Once a name is prepared,
                    // properties is retained only if it vetoes a literal.
                    if DUPLICATE_ONLY || self.name.is_none() {
                        return DUPLICATE_ONLY;
                    }
                    if self.properties.is_none() {
                        return true;
                    }
                    return if q.key == "string" {
                        "true"
                            .strip_prefix(q.value)
                            .is_none_or(|rest| rest.as_bytes() != &piece[..i])
                    } else {
                        !self.literal
                    };
                }
            }
        }
        let mut quote = self.quote;
        let end = piece.iter().position(|&b| tag_byte_closes(&mut quote, b));
        let right = String::from_utf8_lossy(&piece[..end.unwrap_or(piece.len())]);
        attributes_allow::<DUPLICATE_ONLY>(
            AttrText(self.tail, &right),
            self.quoted.as_ref().map(|q| q.resume(&right)),
            self.name.map(|s| AttrText(s, "")),
            self.literal,
            self.properties,
            end.is_some(),
            |name| self.repeated(name),
        )
    }
}

/// A held, provenance-checked close whose remaining bytes could be supplied
/// by a single plain token. Only relevant inside an unterminated opening tag.
fn recovering_close(attrs: &str, kinds: &[Provenance], piece: Option<&[u8]>) -> Option<usize> {
    let at = attrs.rfind("</")?;
    let prefix = &attrs[at..];
    if !prefix.starts_with("</｜DSML｜") {
        return None;
    }
    DSML_PARAMETER_CLOSE
        .iter()
        .any(|tag| {
            partial_marker_fits(kinds, attrs, at, tag)
                && piece.is_none_or(|p| p.starts_with(&tag.as_bytes()[prefix.len()..]))
        })
        .then_some(at)
}

/// Parse one attribute of a complete, contiguous tag. Both committed and
/// speculative parsing therefore use identical key/value/quoting rules.
pub(super) fn attribute(s: &str) -> Option<(&str, &str, &str)> {
    let attr = AttrText(s, "").attribute(true)?;
    attr.complete
        .then_some((attr.key.0, attr.value.0, attr.rest.0))
}

struct Attr<'a> {
    key: AttrText<'a>,
    value: AttrText<'a>,
    rest: AttrText<'a>,
    quote: Option<u8>,
    complete: bool,
}

/// Attribute input in at most two borrowed slices: accepted prefix and
/// prospective token. No concatenation or name allocation in the sampler.
#[derive(Clone, Copy)]
struct AttrText<'a>(&'a str, &'a str);

impl<'a> AttrText<'a> {
    fn is_empty(self) -> bool {
        self.0.is_empty() && self.1.is_empty()
    }

    fn equals(self, s: &str) -> bool {
        s.strip_prefix(self.0) == Some(self.1)
    }

    fn find(self, mut f: impl FnMut(char) -> bool) -> Option<usize> {
        self.0
            .find(&mut f)
            .or_else(|| self.1.find(f).map(|i| self.0.len() + i))
    }

    fn split_at(self, i: usize) -> (Self, Self) {
        if i <= self.0.len() {
            let (l, r) = self.0.split_at(i);
            (Self(l, ""), Self(r, self.1))
        } else {
            let (l, r) = self.1.split_at(i - self.0.len());
            (Self(self.0, l), Self("", r))
        }
    }

    fn trim_start(self) -> Self {
        match self.0.trim_start() {
            "" => Self("", self.1.trim_start()),
            l => Self(l, self.1),
        }
    }

    fn trim_end(self) -> Self {
        match self.1.trim_end() {
            "" => Self(self.0.trim_end(), ""),
            r => Self(self.0, r),
        }
    }

    /// One key and its (possibly partial) value.
    /// A quoted value is decided at its quote. An unquoted value also needs a
    /// delimiter: end of a token is not end of the opening tag.
    fn attribute(self, tag_closed: bool) -> Option<Attr<'a>> {
        let s = self.trim_start();
        let (key, after) = s.split_at(s.find(|c| c == '=')?);
        let key = key.trim_end();
        if key.is_empty() {
            return None;
        }
        let s = after.split_at(1).1.trim_start();
        let first =
            s.0.as_bytes()
                .first()
                .or_else(|| s.1.as_bytes().first())
                .copied();
        let quote = first.filter(|q| matches!(q, b'\'' | b'"'));
        let (value, rest, complete) = if let Some(q) = quote {
            let s = s.split_at(1).1;
            if let Some(i) = s.find(|c| c == char::from(q)) {
                let (value, end) = s.split_at(i);
                (value, end.split_at(1).1, true)
            } else {
                (s, Self("", ""), false)
            }
        } else if let Some(i) = s.find(char::is_whitespace) {
            let (value, rest) = s.split_at(i);
            (value, rest, true)
        } else {
            (s, Self("", ""), tag_closed)
        };
        Some(Attr {
            key,
            value,
            rest,
            quote,
            complete,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> ParserConfig {
        let mut cfg = ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        });
        cfg.declared_tools = Some(vec!["run".into()]);
        cfg
    }

    // The actual token provenance: exactly the DSML marker is added.
    fn commit(p: &mut NativeParser, s: &str) {
        for part in s.split_inclusive(DSML_TOKEN) {
            if let Some(plain) = part.strip_suffix(DSML_TOKEN) {
                p.feed_kind(plain, false).unwrap();
                p.feed_kind(DSML_TOKEN, true).unwrap();
            } else {
                p.feed_kind(part, false).unwrap();
            }
        }
    }

    const OPEN: &str = "<｜DSML｜ calls><｜DSML｜ invoke name='run'>";
    const FIRST: &str = "<｜DSML｜parameter name='command'>x</｜DSML｜parameter>";

    #[test]
    fn recovery_mask_checks_quoted_ends_and_plain_marker_completions() {
        let tok = crate::Tokenizer::from_json(
            r#"{"model":{"type":"BPE","vocab":{
                "parameter>":0,"Ġparameter>":1,"parameter>body":2,"'>":3,
                "'Ġname=":4,"Ġ":5,"ter>":6,"Ġname='command'":7
            }},"added_tokens":[{"id":8,"content":"parameter>added","special":false}]}"#
                .as_bytes(),
        )
        .unwrap();
        let vocab = super::super::DsmlMaskVocabulary::new(&tok);
        for attrs in [
            " name='fresh' string='true",
            " name='fresh' extra",
            " missing",
            " name=command",
            " name='command'",
        ] {
            for suffix in ["", " parame"] {
                let mut state = NativeParser::new(config());
                commit(&mut state, OPEN);
                commit(&mut state, FIRST);
                commit(&mut state, "<｜DSML｜parameter");
                commit(&mut state, attrs);
                commit(&mut state, "</｜DSML｜");
                commit(&mut state, suffix);
                for pending in [&[][..], &[0xc3][..]] {
                    for seed in [u32::MAX, 0xaaaa_aaaa] {
                        let mut row = [seed];
                        vocab.write_mask(&state, pending, &[], &mut row);
                        for id in 0..tok.id_space() {
                            let added = tok.is_added(id);
                            let prefix = if added && !pending.is_empty() {
                                "\u{fffd}".as_bytes()
                            } else {
                                pending
                            };
                            let piece = [prefix, tok.token_bytes_slice(id).unwrap()].concat();
                            let bit = 1 << id;
                            assert_eq!(
                                row[0] & bit != 0,
                                seed & bit != 0 && state.dsml_allows_piece(&piece, added),
                                "{attrs:?} {suffix:?} {pending:?} + {piece:?} added={added}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn nonclosing_sibling_names_match_the_piece_predicate() {
        // Include candidate merges that the package encoder need not choose.
        // Byte BPE: Ġ is space; Âł encodes a nonbreaking space.
        let tok = crate::Tokenizer::from_json(
            r#"{"model":{"type":"BPE","vocab":{
                "name='command'":0,"name=commandĠ":1,"name='command":2,
                "x='v'Ġname='command'":3,"='command'":4,"='command":5,"=''":6,
                "=commandĠ":7,"=command":8,"=command>":9,"Âł=commandÂł":10,
                "=freshĠname=":11,"me='command'":12,"ame=''":13,"e=commandĠ":14,
                "command'":15,"='fresh'":16
            }}}"#
                .as_bytes(),
        )
        .unwrap();
        let vocab = super::super::DsmlMaskVocabulary::new(&tok);
        let mut cfg = config();
        cfg.reject_duplicate_parameters = true;
        let mut base = NativeParser::new(cfg);
        commit(&mut base, OPEN);
        commit(&mut base, FIRST);
        commit(&mut base, "<｜DSML｜parameter");
        for attrs in [
            "",
            " n",
            " na",
            " nam",
            " name",
            " name ",
            " x='ok' na",
            " notname",
            " name=",
            " a=x' name",
        ] {
            let mut state = base.clone();
            state.feed_kind(attrs, false).unwrap();
            for seed in [u32::MAX, 0xaaa5_555a] {
                let mut row = [seed];
                vocab.write_mask(&state, &[], &[], &mut row);
                for id in 0..tok.id_space() {
                    let piece = tok.token_bytes_slice(id).unwrap();
                    let bit = 1 << id;
                    assert_eq!(
                        row[0] & bit != 0,
                        seed & bit != 0 && state.dsml_allows_piece(piece, false),
                        "{attrs:?} + {piece:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn stops_require_a_real_frame_not_a_marker_spelling() {
        let mut p = NativeParser::new(config());
        p.feed_kind(OPEN, false).unwrap();
        assert!(!p.dsml_frame_open());
        commit(&mut p, "<｜DSML｜calls>");
        assert!(!p.dsml_frame_open());
        commit(
            &mut p,
            "<｜DSML｜invoke name='example'><｜DSML｜parameter name='x'>",
        );
        assert!(!p.dsml_frame_open());
        commit(&mut p, "</｜DSML｜invoke><｜DSML｜invoke name='run'>");
        assert!(p.dsml_frame_open());
        commit(&mut p, FIRST);
        assert!(p.dsml_frame_open());
        commit(&mut p, "</｜DSML｜ invoke>");
        assert!(p.dsml_frame_open(), "outer frame still needs its close");
        commit(&mut p, "</｜DSML｜calls>");
        assert!(!p.dsml_frame_open());
        commit(&mut p, "<｜DSML｜invoke name='run'></｜DSML｜invoke>");
        assert!(!p.dsml_frame_open(), "bare invoke has no outer frame");

        let mut cfg = config();
        cfg.starts_in_tool_calls = true;
        let mut p = NativeParser::new(cfg);
        assert!(p.dsml_frame_open());
        commit(&mut p, " \n <｜DSML｜invoke name='r");
        assert!(p.dsml_frame_open());
        commit(
            &mut p,
            "un'></｜DSML｜invoke></｜DSML｜calls><｜DSML｜calls>",
        );
        assert!(
            !p.dsml_frame_open(),
            "new unconfirmed outer is not the prompt"
        );
    }

    #[test]
    fn only_the_deciding_piece_is_denied_at_every_split() {
        for (header, delimiter) in [
            (" parameter name='command", "'"),
            ("parameter extra=\"name='command'>\" name = \"command", "\""),
            (" parameter\u{2002}name\u{2003}=\tcommand", "\u{2002}"),
            ("parameter name=command", ">"),
        ] {
            for split in header.char_indices().map(|(i, _)| i).chain([header.len()]) {
                let mut p = NativeParser::new(config());
                commit(&mut p, OPEN);
                commit(&mut p, FIRST);
                commit(&mut p, "<｜DSML｜");
                let (prefix, suffix) = header.split_at(split);
                commit(&mut p, prefix);
                assert!(p.dsml_allows_piece(suffix.as_bytes(), false));
                let bad = format!("{suffix}{delimiter}more");
                assert!(
                    !p.dsml_allows_piece(bad.as_bytes(), false),
                    "{split} {bad:?}"
                );
                let legal = format!("{suffix}ment{delimiter}more");
                assert!(p.dsml_allows_piece(legal.as_bytes(), false));
                if prefix.is_empty() {
                    assert!(
                        p.dsml_allows_piece(bad.as_bytes(), true),
                        "added tag keyword"
                    );
                }
            }
        }
    }

    #[test]
    fn nested_value_and_next_invoke_do_not_share_sibling_names() {
        let mut p = NativeParser::new(config());
        commit(&mut p, OPEN);
        commit(&mut p, FIRST);
        commit(
            &mut p,
            "<｜DSML｜parameter name='file' string='true'>example <｜DSML｜",
        );
        assert!(p.dsml_allows_piece(b"parameter name='command'>", false));
        commit(
            &mut p,
            "parameter name='command'>x</｜DSML｜parameter></｜DSML｜parameter>",
        );
        commit(
            &mut p,
            "</｜DSML｜invoke><｜DSML｜invoke name='run'><｜DSML｜",
        );
        assert!(p.dsml_allows_piece(b"parameter name='command'>", false));
    }

    #[test]
    fn prepared_headers_match_single_piece_checks_at_every_split() {
        for header in [
            " name='next' string=\"true\"",
            " note=\"a > b\" name = command ",
            " name='next' name=",
            " attribute=un'usual name=x ",
            " name=\u{2002}é",
            " name='α>β' string='true'",
            " name='next' note='é >' name='dup'",
            " note=a'b name=\"left>right\"",
        ] {
            for split in header.char_indices().map(|(i, _)| i).chain([header.len()]) {
                let (left, right) = header.split_at(split);
                let mut p = NativeParser::new(config());
                commit(&mut p, OPEN);
                commit(&mut p, FIRST);
                commit(&mut p, "<｜DSML｜parameter");
                commit(&mut p, left);
                for tail in [
                    b"".as_slice(),
                    b"\">",
                    b">",
                    b" name=''>",
                    b"\xff >",
                    b"\xff' name='again'>",
                ] {
                    let piece = [right.as_bytes(), tail].concat();
                    if let Some(probe) = p.prepared_parameter_header() {
                        assert_eq!(
                            probe.allows(&piece),
                            p.dsml_allows_piece(&piece, false),
                            "{left:?} + {piece:?}"
                        );
                    }
                    if let Some(probe) = HeaderProbe::invoke(left) {
                        assert_eq!(
                            probe.allows(&piece),
                            invoke_header_allows(left, &piece),
                            "{left:?} + {piece:?}"
                        );
                        assert_eq!(
                            invoke_repeats_name(Some(&probe), left, &piece),
                            invoke_repeats_name(None, left, &piece),
                            "duplicate at {left:?} + {piece:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn quoted_non_name_value_resumes_at_its_own_quote() {
        let props = serde_json::json!({"n": {"type": "number"}});
        let properties = props.as_object();
        for left in [
            " name='n' string=\"tr",
            " name='n' string='true' string=\"",
            " name='n' string='true' note=\"",
            " note=\"",
            // The tag scanner's quote and attribute quote can disagree.
            " name=a'b note=\"",
        ] {
            let probe = HeaderProbe::new(left, None, None, properties).unwrap();
            for piece in [
                &b"ue\">"[..],
                b"false\">",
                b"\xff\">",
                b"> name='inside'",
                b"\">\xff name='body'",
                b"\xff\" name='next'>",
                b"ue\" string='false'>",
                b"\" name=",
                b"' >",
            ] {
                let right = String::from_utf8_lossy(piece);
                assert_eq!(
                    probe.allows(piece),
                    named_header_allows(left, &right, properties, |_| false),
                    "{left:?} + {piece:?}"
                );
                assert_eq!(
                    invoke_repeats_name(Some(&probe), left, piece),
                    invoke_repeats_name(None, left, piece),
                    "duplicate at {left:?} + {piece:?}"
                );
            }
        }
    }

    #[test]
    fn recovered_unquoted_name_and_non_utf8_piece() {
        let mut p = NativeParser::new(config());
        commit(&mut p, OPEN);
        commit(&mut p, FIRST);
        commit(&mut p, "<｜DSML｜parameter name=command</｜DSML｜");
        assert!(!p.dsml_allows_piece(b"parameter>", false));
        assert!(!p.dsml_allows_piece(b" parameter>", false));
        // An added piece cannot complete the recovery marker. Without a
        // space it extends the unquoted key; with one, `parameter` is a
        // dangling attribute in the opening tag and the parser refuses it.
        for (piece, valid) in [("parameter>", true), (" parameter>", false)] {
            assert_eq!(p.dsml_allows_piece(piece.as_bytes(), true), valid);
            assert_eq!(p.clone().feed_kind(piece, true).is_ok(), valid);
        }

        let mut p = NativeParser::new(config());
        commit(&mut p, OPEN);
        commit(
            &mut p,
            "<｜DSML｜parameter name='é'>x</｜DSML｜parameter><｜DSML｜parameter name='",
        );
        assert!(p.dsml_allows_piece(&[0xc3], false));
        assert!(!p.dsml_allows_piece(&[0xc3, 0xa9, b'\'', 0xff], false));
        assert!(p.dsml_allows_piece(&[0xff, b'\''], false));
    }

    #[test]
    fn analyze_parameter_header_matches_separate_queries() {
        let mut cfg = config();
        let mut schemas = serde_json::Map::new();
        schemas.insert(
            "run".into(),
            serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "command": {"type": "string"},
                    "dry_run": {"type": "boolean"},
                    "timeout": {"type": "integer"}
                }
            }),
        );
        cfg.schemas = Some(std::sync::Arc::new(schemas));
        cfg.reject_duplicate_parameters = true;

        let tails = [
            "",
            "<",
            "<｜DSML｜",
            "<｜DSML｜ par",
            "<｜DSML｜parameter",
            "<｜DSML｜parameter ",
            "<｜DSML｜parameter name",
            "<｜DSML｜parameter name=",
            "<｜DSML｜parameter name=dry",
            "<｜DSML｜parameter name=dry<",
            "<｜DSML｜parameter name=\"",
            "<｜DSML｜parameter name=\"dry_run",
            "<｜DSML｜parameter name=\"dry_run\" ",
            "<｜DSML｜parameter name=\"dry_run\" string",
            "<｜DSML｜parameter name=\"dry_run\" string=\"true",
            "<｜DSML｜parameter name=\"dry_run\" na",
            "<｜DSML｜parameter string=\"true\" name=\"dry_run",
            "<｜DSML｜parameter note=a'b name=\"dry_run",
            "<｜DSML｜parameter name=timeout</｜DSML｜",
            "<｜DSML｜parameter name='x' x='</'",
        ];
        let pieces: [&[u8]; 6] = [
            b">",
            b"\">",
            b"\" string=\"true\">",
            b"=\"dry_run\"",
            b" name=\"timeout\"",
            b"parameter>",
        ];

        for with_first in [false, true] {
            for in_value_sibling in [false, true] {
                for tail in tails {
                    let mut p = NativeParser::new(cfg.clone());
                    commit(&mut p, OPEN);
                    if with_first {
                        commit(&mut p, FIRST);
                    }
                    if in_value_sibling {
                        commit(
                            &mut p,
                            "<｜DSML｜parameter name=\"timeout\">10</｜DSML｜parameter>",
                        );
                    }
                    commit(&mut p, tail);

                    let analysis = p.analyze_parameter_header();
                    let sep_ck = closed_keys::ClosedKeys::new(&p);
                    let sep_hint = p.dsml_repeat_hint();
                    let sep_prep = p.prepared_parameter_header();
                    let mut sep_quote = 0u8;
                    for b in p.buf.bytes() {
                        tag_byte_closes(&mut sep_quote, b);
                    }

                    assert_eq!(
                        analysis.closed_keys.is_some(),
                        sep_ck.is_some(),
                        "closed_keys presence mismatch at {tail:?} (first={with_first}, sib={in_value_sibling})"
                    );
                    if let (Some(a_ck), Some(b_ck)) = (&analysis.closed_keys, &sep_ck) {
                        for &piece in &pieces {
                            for added in [false, true] {
                                assert_eq!(
                                    a_ck.allows(piece, added),
                                    b_ck.allows(piece, added),
                                    "closed_keys.allows mismatch at {tail:?} + {piece:?}"
                                );
                            }
                        }
                    }
                    assert_eq!(
                        std::mem::discriminant(&analysis.hint),
                        std::mem::discriminant(&sep_hint),
                        "hint variant mismatch at {tail:?}"
                    );
                    match (&analysis.hint, &sep_hint) {
                        (RepeatHint::PartialOpener(a), RepeatHint::PartialOpener(b)) => {
                            assert_eq!(a, b);
                        }
                        (
                            RepeatHint::AfterName { typed: a },
                            RepeatHint::AfterName { typed: b },
                        ) => {
                            assert_eq!(a, b);
                        }
                        (
                            RepeatHint::RecoveringClose { indexed_prefix: a },
                            RepeatHint::RecoveringClose { indexed_prefix: b },
                        ) => {
                            assert_eq!(a, b);
                        }
                        (
                            RepeatHint::Name {
                                typed: ta,
                                quote: qa,
                                ..
                            },
                            RepeatHint::Name {
                                typed: tb,
                                quote: qb,
                                ..
                            },
                        ) => {
                            assert_eq!((ta, qa), (tb, qb));
                        }
                        _ => {}
                    }
                    assert_eq!(
                        analysis.prepared.is_some(),
                        sep_prep.is_some(),
                        "prepared presence mismatch at {tail:?}"
                    );
                    if let (Some(a_p), Some(b_p)) = (&analysis.prepared, &sep_prep) {
                        assert_eq!(a_p.quote, b_p.quote);
                        assert_eq!(a_p.name, b_p.name);
                        assert_eq!(a_p.literal, b_p.literal);
                        assert_eq!(a_p.tail, b_p.tail);
                        assert_eq!(a_p.boundary_named(), b_p.boundary_named());
                        assert_eq!(a_p.split_name_prefix(), b_p.split_name_prefix());
                        assert_eq!(a_p.schema_can_veto_literal(), b_p.schema_can_veto_literal());
                        for &piece in &pieces {
                            assert_eq!(
                                a_p.allows(piece),
                                b_p.allows(piece),
                                "prepared.allows mismatch at {tail:?} + {piece:?}"
                            );
                        }
                    }
                    if !matches!(analysis.hint, RepeatHint::Inactive) {
                        assert_eq!(analysis.quote, sep_quote, "quote mismatch at {tail:?}");
                    }
                }
            }
        }
    }
}
