#!/usr/bin/env python3
"""The DSML tool-frame grammar, and a replay of frozen token sequences.

The grammar here is a recognizer, not the runtime mask: it says whether a
recorded completion is inside the frame language and, when it is not, which
sampled token first leaves it. `canonical` mode additionally records the byte
spans whose text is fixed by the format. Counting observed tokens that fall
entirely inside those spans gives the positions a mask could emit without a
model decision; the rest are schema-constrained (tool/parameter names and the
explicit `string` value) or free (argument values and inter-tag whitespace).

The language is the parser's, not a tidier subset:

* both the official spaced marker and the older unspaced one, for every tag;
* attributes in any order, with single or double quotes, unknown attributes
  ignored (`parse_attrs` in `crates/ember-core/src/tool_parser.rs`);
* one non-empty `name` on invoke and on parameter; a duplicate is refused;
* a missing `string` means JSON-if-it-parses, text otherwise; any `string`
  value except exactly `"true"` must be one JSON value when the text is
  JSON-shaped, otherwise it stays the parser's string; `string="true"` means
  raw text;
* whitespace between tags, prose before the first frame and after the last.

The point of the strict corner is the failure this ticket is about: an opening
tag whose attribute section carries `name="headline": {...}` instead of
`name="headline" string="false">...` fails at the colon. A mask over the tag
language makes the colon's token unavailable, so the first wrong token is the
one that has to be suppressed.

No tokenizer is loaded here. A case carries its token bytes, frozen by
`build_cases.py` with the package tokenizer, so a replay is deterministic and
needs only the standard library.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

MARK = "\N{FULLWIDTH VERTICAL LINE}DSML\N{FULLWIDTH VERTICAL LINE}"


def _open(word: str, space: bool = True) -> str:
    return "<%s%s%s>" % (MARK, " " if space else "", word)


def _close(word: str, space: bool = True) -> str:
    return "</%s%s%s>" % (MARK, " " if space else "", word)


def _open_prefix(word: str, space: bool = True) -> str:
    return "<%s%s%s" % (MARK, " " if space else "", word)


OUTER_OPEN = [
    _open("calls"),
    _open("calls", False),
    _open("tool_calls"),
    _open("tool_calls", False),
]
OUTER_CLOSE = [
    _close("calls"),
    _close("calls", False),
    _close("tool_calls"),
    _close("tool_calls", False),
]
INVOKE_OPEN = [_open_prefix("invoke"), _open_prefix("invoke", False)]
INVOKE_CLOSE = [_close("invoke"), _close("invoke", False)]
PARAMETER_OPEN = [_open_prefix("parameter"), _open_prefix("parameter", False)]
PARAMETER_CLOSE = [_close("parameter"), _close("parameter", False)]

WS = " \t\r\n"

# Attribute names the parser gives meaning to. Everything else is ignored.
NAME = "name"
STRING = "string"


class FrameError(Exception):
    """The first character that is outside the frame language."""

    def __init__(self, at: int, reason: str):
        super().__init__(reason)
        self.at = at
        self.reason = reason


def find_tag_end(text: str, start: int) -> int:
    """Index of the first `>` outside a quoted attribute value."""
    quote = None
    for index in range(start, len(text)):
        ch = text[index]
        if quote is not None:
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == ">":
            return index
    return -1


def parse_attrs(region: str, offset: int):
    """The parser's attribute scan: `name` and `string`, any other key ignored.

    Returns `(attrs, positions)` where positions maps a value to its character
    span in `text`; a malformed region raises at the character that made it
    malformed. A second `name` is a contradiction, raised at the second key.
    """
    attrs = {}
    positions = {}
    index = 0
    while True:
        while index < len(region) and region[index] in WS:
            index += 1
        if index == len(region):
            return attrs, positions
        eq = region.find("=", index)
        if eq < 0:
            raise FrameError(offset + index, "attribute key without '='")
        key_start = index
        key = region[index:eq].strip()
        if not key:
            raise FrameError(offset + key_start, "empty attribute key")
        value_start = eq + 1
        while value_start < len(region) and region[value_start] in WS:
            value_start += 1
        if value_start >= len(region):
            raise FrameError(offset + value_start, "attribute without a value")
        opener = region[value_start]
        if opener in ("'", '"'):
            end = region.find(opener, value_start + 1)
            if end < 0:
                raise FrameError(offset + value_start, "unclosed attribute quote")
            value = region[value_start + 1 : end]
            index = end + 1
        else:
            end = value_start
            while end < len(region) and region[end] not in WS:
                end += 1
            value = region[value_start:end]
            index = end
        if key == NAME and NAME in attrs:
            raise FrameError(offset + key_start, "duplicate name attribute")
        attrs[key] = value
        positions[key] = (offset + value_start + (1 if opener in ("'", '"') else 0),
                          offset + value_start + (1 if opener in ("'", '"') else 0) + len(value))
        # A malformed tail such as `name="x": {...}` fails on the next loop:
        # the first non-space character must start a `key=` pair.


def _skip_ws(text: str, index: int) -> int:
    while index < len(text) and text[index] in WS:
        index += 1
    return index


def _find_alias(text: str, start: int, aliases):
    best = None
    for alias in aliases:
        at = text.find(alias, start)
        if at >= 0 and (best is None or at < best[0]):
            best = (at, alias)
    return best


JSON_NUMBER = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$")


def _json_one(value: str):
    """Return `(ok, relative_error)` for exactly one JSON value."""
    stripped = value.strip()
    if not stripped:
        return False, 0
    lead = len(value) - len(value.lstrip())
    decoder = json.JSONDecoder()
    try:
        _, end = decoder.raw_decode(value, lead)
    except json.JSONDecodeError as error:
        return False, min(error.pos, len(value))
    tail = value[end:]
    if tail.strip():
        return False, end + (len(tail) - len(tail.lstrip()))
    return True, None


class Parser:
    def __init__(self, text: str, schema=None):
        self.text = text
        self.schema = schema or {}
        self.pos = 0
        self.fixed = []       # literal spans, character offsets
        self.constrained = [] # tool/parameter name spans

    def _span(self, start, end):
        if end > start:
            self.fixed.append((start, end))

    def _consume(self, index: int, alias: str):
        self._span(index, index + len(alias))
        self.pos = index + len(alias)

    def parse_frame(self):
        found = _find_alias(self.text, self.pos, OUTER_OPEN)
        if found is None or found[0] != self.pos:
            raise FrameError(self.pos, "expected an outer open tag")
        self._consume(self.pos, found[1])
        invokes = 0
        while True:
            self.pos = _skip_ws(self.text, self.pos)
            close = _find_alias(self.text, self.pos, OUTER_CLOSE)
            if close is not None and close[0] == self.pos:
                if invokes == 0:
                    raise FrameError(self.pos, "outer tag closed before any invoke")
                self._consume(self.pos, close[1])
                return
            opened = _find_alias(self.text, self.pos, INVOKE_OPEN)
            if opened is None or opened[0] != self.pos:
                raise FrameError(self.pos, "expected an invoke or the outer close")
            self.parse_invoke()
            invokes += 1

    def _tag(self, start: int, aliases):
        opened = _find_alias(self.text, start, aliases)
        if opened is None or opened[0] != start:
            raise FrameError(start, "expected a tag")
        end = find_tag_end(self.text, start + len(opened[1]))
        if end < 0:
            raise FrameError(len(self.text), "tag has no closing '>'")
        region_start = start + len(opened[1])
        region = self.text[region_start:end]
        attrs, positions = parse_attrs(region, region_start)
        self._consume(start, opened[1])
        # Punctuation and keys are fixed; a name and an explicit `string`
        # value are schema choices. Split the fixed span around both so a
        # value token is counted once, as constrained, not as fixed.
        fixed = [(start, end + 1)]
        choices = []
        if NAME in positions:
            choices.append(positions[NAME])
        if STRING in positions:
            choices.append(positions[STRING])
        for choice_start, choice_end in choices:
            kept = []
            for span_start, span_end in fixed:
                if span_end <= choice_start or span_start >= choice_end:
                    kept.append((span_start, span_end))
                    continue
                if span_start < choice_start:
                    kept.append((span_start, choice_start))
                if choice_end < span_end:
                    kept.append((choice_end, span_end))
            fixed = kept
            self.constrained.append((choice_start, choice_end))
        for span_start, span_end in fixed:
            self._span(span_start, span_end)
        self.pos = end + 1
        return attrs, positions

    def _name(self, attrs, positions):
        if NAME not in attrs:
            raise FrameError(self.pos, "missing name attribute")
        name = attrs[NAME]
        if not name:
            start, end = positions[NAME]
            raise FrameError(start, "empty name attribute")
        return name

    def parse_invoke(self):
        attrs, positions = self._tag(self.pos, INVOKE_OPEN)
        name = self._name(attrs, positions)
        declared = self.schema.get("tools")
        if declared is not None and name not in declared:
            start, end = positions[NAME]
            raise FrameError(start, "tool name is not declared")
        while True:
            self.pos = _skip_ws(self.text, self.pos)
            close = _find_alias(self.text, self.pos, INVOKE_CLOSE)
            if close is not None and close[0] == self.pos:
                self._consume(self.pos, close[1])
                return
            opened = _find_alias(self.text, self.pos, PARAMETER_OPEN)
            if opened is None or opened[0] != self.pos:
                raise FrameError(self.pos, "expected a parameter or the invoke close")
            self.parse_parameter(name)

    def parse_parameter(self, tool):
        attrs, positions = self._tag(self.pos, PARAMETER_OPEN)
        key = self._name(attrs, positions)
        declared = self.schema.get("tools", {}).get(tool)
        if declared is not None:
            if key not in declared:
                start, end = positions[NAME]
                raise FrameError(start, "parameter name is not declared")
            expected = declared[key].get("string")
            if expected is not None and STRING in attrs:
                if (attrs[STRING] == "true") != bool(expected):
                    start, end = positions[STRING]
                    raise FrameError(start, "string attribute contradicts the schema")
        close = _find_alias(self.text, self.pos, PARAMETER_CLOSE)
        if close is None:
            raise FrameError(len(self.text), "parameter has no closing tag")
        close_at, close_alias = close
        value = self.text[self.pos:close_at]
        if STRING in attrs and attrs[STRING] != "true":
            ok, error = _json_one(value)
            # A value that did not announce JSON is still the parser's string;
            # only JSON-shaped text that fails is a malformed argument.
            if not ok and _json_shaped(value):
                raise FrameError(self.pos + error, "argument value is not one JSON value")
        elif STRING not in attrs and _json_shaped(value):
            ok, error = _json_one(value)
            if not ok:
                raise FrameError(self.pos + error, "argument value is not one JSON value")
        self.pos = close_at
        self._consume(self.pos, close_alias)


def _json_shaped(value: str) -> bool:
    text = value.strip()
    if not text:
        return False
    return (text[0] in '{["'
            or text in ("true", "false", "null")
            or JSON_NUMBER.fullmatch(text) is not None)


def parse(text: str, schema=None, mode: str = "permissive"):
    """Return `(ok, error_at, reason, parser)` for a completion."""
    parser = Parser(text, schema)
    try:
        if mode == "canonical":
            parser.pos = _skip_ws(text, 0)
            parser.parse_frame()
            tail = _skip_ws(text, parser.pos)
            if tail != len(text):
                raise FrameError(tail, "trailing text after the frame")
        else:
            cursor = 0
            while True:
                opened = _find_alias(text, cursor, OUTER_OPEN)
                if opened is None:
                    parser.pos = len(text)
                    return True, None, "", parser
                parser.pos = opened[0]
                parser.parse_frame()
                cursor = parser.pos
    except FrameError as error:
        return False, error.at, error.reason, parser
    return True, None, "", parser


def byte_offset(text: str, character: int) -> int:
    return len(text[:character].encode("utf-8"))


def token_bounds(tokens):
    out = []
    at = 0
    for token in tokens:
        out.append((at, at + len(token)))
        at += len(token)
    return out


def first_bad_token(error_at: int, bounds):
    """The first sampled token whose bytes are not accepted.

    `error_at` is a byte offset. A failure at end of input has no token to
    blame (the cap, not the sample, ended the text), so it returns None.
    """
    for index, (start, end) in enumerate(bounds):
        if start <= error_at < end:
            return index
    for index, (start, end) in enumerate(bounds):
        if start >= error_at:
            return index
    return None


def _overlaps(span, token_span):
    return token_span[0] >= span[0] and token_span[1] <= span[1]


def analyze(text: str, tokens, schema=None, mode: str = "permissive"):
    ok, error_at, reason, parser = parse(text, schema=schema, mode=mode)
    bounds = token_bounds(tokens)
    bad = None if error_at is None else first_bad_token(byte_offset(text, error_at), bounds)
    fixed = [0] * len(tokens)
    constrained = [0] * len(tokens)
    if ok and mode == "canonical":
        fixed_spans = [(byte_offset(text, a), byte_offset(text, b)) for a, b in parser.fixed]
        choice_spans = [(byte_offset(text, a), byte_offset(text, b)) for a, b in parser.constrained]
        for index, token_span in enumerate(bounds):
            fixed[index] = int(any(_overlaps(span, token_span) for span in fixed_spans))
            constrained[index] = int(any(_overlaps(span, token_span) for span in choice_spans))
    return {
        "ok": ok,
        "error_byte": None if error_at is None else byte_offset(text, error_at),
        "reason": reason,
        "first_bad_token": bad,
        "total_tokens": len(tokens),
        "fixed_tokens": sum(fixed),
        "constrained_tokens": sum(constrained),
        "free_tokens": len(tokens) - sum(fixed) - sum(constrained),
    }


def render_frame(tool: str, params, newline: bool = True):
    """The canonical frame a mask is built for: spaced marker, fixed order."""
    gap = "\n" if newline else ""
    lines = [_open("calls")]
    lines.append('%s name="%s">' % (_open_prefix("invoke"), tool))
    for name, string, value in params:
        lines.append(
            '%s name="%s" string="%s">%s%s'
            % (_open_prefix("parameter"), name, "true" if string else "false", value, _close("parameter"))
        )
    lines.append(_close("invoke"))
    lines.append(_close("calls"))
    return gap.join(lines)


def load_cases(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def run_cases(document):
    """Replay every case; return `(failures, rows)`."""
    failures = []
    rows = []
    for case in document["cases"]:
        tokens = [bytes.fromhex(item) for item in case["tokens"]]
        schema = document.get("schemas", {}).get(case.get("schema"))
        result = analyze(case["text"], tokens, schema=schema, mode=case.get("mode", "permissive"))
        expect = case["expect"]
        if expect == "accept" and not result["ok"]:
            failures.append("%s: expected accept, rejected at token %s (%s)"
                            % (case["id"], result["first_bad_token"], result["reason"]))
        elif expect == "reject":
            wanted = case.get("expected_first_bad_token")
            if result["ok"]:
                failures.append("%s: expected reject, accepted" % case["id"])
            elif wanted is not None and result["first_bad_token"] != wanted:
                failures.append("%s: rejected at token %s, expected %s"
                                % (case["id"], result["first_bad_token"], wanted))
        rows.append({"id": case["id"], **result,
                     "expect": expect, "family": case.get("family"),
                     "bar": case.get("bar"), "source": case.get("source")})
    return failures, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", default="tools/tool-frame/cases.json")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    document = load_cases(args.cases)
    failures, rows = run_cases(document)
    if args.json:
        print(json.dumps({"schema": "tool-frame-replay/1", "rows": rows,
                          "failures": failures}, ensure_ascii=False, indent=2))
    else:
        for row in rows:
            print("%-28s %-6s %s%s" % (
                row["id"], "ok" if row["ok"] else "REJECT",
                ("token %s" % row["first_bad_token"]) if row["first_bad_token"] is not None else "eof",
                "" if row["ok"] else " (%s)" % row["reason"]))
        print("%d cases, %d failures" % (len(rows), len(failures)))
    for failure in failures:
        print("FAIL " + failure, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
