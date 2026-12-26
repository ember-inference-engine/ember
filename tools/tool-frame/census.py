#!/usr/bin/env python3
"""Reduce Ember request logs and failure bundles to a DSML mistake census.

Inputs are the opt-in `ember-request-log/1` or `/2` JSONL and the
`failure-*.json.gz` bundles beside it. The log has the denominator and the
request shape; a bundle has the raw visible completion and therefore the kind.
A `/2` bundle carries `source.request_id`, the same id as its log row, so its
kind is attributed to that row's build and day; a `/1` bundle has only a
`failure-<ms>` id and is attributed by its capture time, which the report
counts as unjoined:

* counts and shares come from the log;
* kind and preceding-feature counts come from bundles, with the log's shape
  facts for frame failures that had no bundle written.

A build label is supplied per input because the log does not record the engine
commit. Run once per build, for example:

    tool-frame-census.py --request-log e0b9f739=/srv/requests.jsonl \\
        --failure e0b9f739=/srv/capture

Exit codes: 0 clean, 2 malformed input or usage.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

LOG_SCHEMA = "ember-request-log/2"
LOG_SCHEMAS = (LOG_SCHEMA, "ember-request-log/1")
BUNDLE_SCHEMA = "ember-agent-replay/1"
CASES_SCHEMA = "tool-frame-census/1"

# The anomaly classes `serve/native.rs` writes; `native_tool_parse` is the
# fatal parse error rather than a passed-through anomaly.
FRAME = "native_tool_frame_malformed"
ARGUMENTS = "native_tool_malformed"
CAPPED = "native_tool_capped"
STOPPED_INCOMPLETE = "native_tool_stopped_incomplete"
UNDECLARED = "native_tool_undeclared"
PARSE = "native_tool_parse"
NATIVE = {FRAME, ARGUMENTS, CAPPED, STOPPED_INCOMPLETE, UNDECLARED, PARSE}

LONG_PROMPT_TOKENS = 16384

KINDS = [
    "wrong_attribute_syntax",
    "wrong_tool_name",
    "arguments_not_matching_schema",
    "trailing_second_document",
    "unclosed_tag",
    "truncated_at_limit",
    "truncated_arguments",
    "trailing_second_frame",
    "unclassified_frame",
    "other",
]

ATTRIBUTE_COLON = re.compile(r"""name\s*=\s*(?:"[^"]*"|'[^']*')\s*:""")
INVOKE_NAME = re.compile(r"invoke\s+name\s*=\s*[\"']([^\"']*)[\"']")
PARAM_OPEN = re.compile(
    r"parameter\s+name\s*=\s*[\"']([^\"']*)[\"'](?P<attrs>[^>]*)>", re.S)
TAG = re.compile(r"<[^>]*>")
OUTER_OPEN_RE = re.compile(r"<\uff5cDSML\uff5c\s*(?:tool_calls|calls)>")
OUTER_CLOSE_RE = re.compile(r"</\uff5cDSML\uff5c\s*(?:tool_calls|calls)>")
PARAMETER_CLOSE = re.compile(r"</\uff5cDSML\uff5c\s*parameter>")
JSON_NUMBER = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$")


class InputError(Exception):
    pass


def parse_label(value, kind):
    if "=" in value:
        label, path = value.split("=", 1)
        if not label:
            raise InputError("%s needs a label before '=': %s" % (kind, value))
        return label, Path(path)
    return "unknown", Path(value)


def read_log(label, path):
    if not path.is_file():
        raise InputError("request log is not a file: %s" % path)
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise InputError("%s:%d: not JSON: %s" % (path, number, error))
            if not isinstance(row, dict) or row.get("schema") not in LOG_SCHEMAS:
                raise InputError(
                    "%s:%d: schema is not one of %s"
                    % (path, number, ", ".join(LOG_SCHEMAS)))
            for key in ("ts_ms", "prompt_tokens", "tool_calls", "tool_calls_parsed"):
                if not isinstance(row.get(key), int):
                    raise InputError("%s:%d: %s is not an integer" % (path, number, key))
            declared = row.get("tools_declared")
            if declared is not None and (
                    not isinstance(declared, int) or isinstance(declared, bool)):
                raise InputError(
                    "%s:%d: tools_declared is not an integer" % (path, number))
            rows.append((label, row))
    return rows


def nested_parameters(tools):
    """Whether any declared function has an object/array property.

    The root parameter schema is always an object; only a property (or an
    array item) inside it counts.
    """
    def walk(node):
        if isinstance(node, dict):
            kind = node.get("type")
            if kind in ("object", "array"):
                return True
            if isinstance(kind, list) and any(item in ("object", "array") for item in kind):
                return True
            return any(walk(value) for value in node.values())
        if isinstance(node, list):
            return any(walk(value) for value in node)
        return False

    for tool in tools or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(function, dict):
            continue
        parameters = function.get("parameters")
        properties = parameters.get("properties") if isinstance(parameters, dict) else None
        if isinstance(properties, dict) and any(walk(value) for value in properties.values()):
            return True
    return False


def declared_tools(tools):
    names = set()
    for tool in tools or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            names.add(function["name"])
    return names


def tool_schemas(tools):
    schemas = {}
    for tool in tools or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            parameters = function.get("parameters")
            schemas[function["name"]] = parameters if isinstance(parameters, dict) else {}
    return schemas


def schema_mismatch(value, schema):
    """A small required/type check, not a JSON Schema implementation."""
    if not isinstance(schema, dict):
        return False
    if "required" in schema and isinstance(value, dict):
        for key in schema["required"]:
            if key not in value:
                return True
    properties = schema.get("properties")
    if isinstance(value, dict) and isinstance(properties, dict):
        for key, item in value.items():
            prop = properties.get(key)
            if not isinstance(prop, dict):
                continue
            kinds = prop.get("type")
            if isinstance(kinds, str):
                kinds = [kinds]
            if not isinstance(kinds, list):
                continue
            actual = ("null" if item is None else
                      "boolean" if isinstance(item, bool) else
                      "integer" if isinstance(item, int) else
                      "number" if isinstance(item, float) else
                      "object" if isinstance(item, dict) else
                      "array" if isinstance(item, list) else "string")
            if actual not in kinds and not (actual == "integer" and "number" in kinds):
                return True
    return False


def json_shaped(value):
    """Whether the parser would call this argument text JSON-shaped."""
    text = value.strip()
    if not text:
        return False
    return (text[0] in '{["'
            or text in ("true", "false", "null")
            or JSON_NUMBER.fullmatch(text) is not None)


def string_attribute(attrs):
    """The parser's last `string` value; any value but exactly "true" is JSON.

    Mirrors `parse_attrs` (tool_parser.rs:1543-1563): whitespace is optional
    around `=` and after a quoted value, values may be quoted or bare, and a
    repeated `string` attribute overwrites the earlier one.
    """
    value = None
    index = 0
    while True:
        while index < len(attrs) and attrs[index].isspace():
            index += 1
        if index == len(attrs):
            return value
        eq = attrs.find("=", index)
        if eq < 0:
            return value
        key = attrs[index:eq].strip()
        index = eq + 1
        while index < len(attrs) and attrs[index].isspace():
            index += 1
        if index == len(attrs):
            return value
        if attrs[index] in "\"'":
            quote = attrs[index]
            end = attrs.find(quote, index + 1)
            if end < 0:
                return value
            text = attrs[index + 1:end]
            index = end + 1
        else:
            end = index
            while end < len(attrs) and not attrs[end].isspace():
                end += 1
            text = attrs[index:end]
            index = end
        if key == "string":
            value = text


def classify(raw, error_class, tools):
    """Name the first way the raw completion departs from a legal frame."""
    if error_class in (CAPPED, STOPPED_INCOMPLETE):
        return "truncated_at_limit"
    if not raw:
        return "unclassified_frame"
    tags = TAG.findall(raw)
    if any(ATTRIBUTE_COLON.search(tag) for tag in tags):
        return "wrong_attribute_syntax"
    if error_class == UNDECLARED:
        return "wrong_tool_name"

    declared = declared_tools(tools)
    names = INVOKE_NAME.findall(raw)
    names = [name for name in names if any("invoke" in tag and name in tag for tag in tags)]
    if declared and any(name not in declared for name in names):
        return "wrong_tool_name"

    schemas = tool_schemas(tools)
    tool = names[0] if names else None
    for match in PARAM_OPEN.finditer(raw):
        name = match.group(1)
        attrs = match.group("attrs")
        declared_string = string_attribute(attrs)
        # parse_attrs has string_literal = attrs.string == Some(true): a
        # missing attribute means JSON-if-JSON-shaped, like an explicit false.
        if declared_string != "true":
            close = PARAMETER_CLOSE.search(raw, match.end())
            if close is None:
                return "unclosed_tag"
            value = raw[match.end():close.start()]
            # The parser keeps non-JSON text as a string; only a JSON-shaped
            # value that fails is a malformed argument.
            if json_shaped(value):
                try:
                    parsed = json.loads(value)
                except json.JSONDecodeError as error:
                    if error.pos >= len(value) - 1 or error.pos >= len(value):
                        return "truncated_arguments"
                    if "Extra data" in error.msg:
                        return "trailing_second_document"
                    return "arguments_not_matching_schema"
                properties = schemas.get(tool, {}).get("properties")
                if not isinstance(properties, dict):
                    properties = {}
                if schema_mismatch(parsed, properties.get(name, {})):
                    return "arguments_not_matching_schema"

    first_close = OUTER_CLOSE_RE.search(raw)
    if first_close is not None and OUTER_OPEN_RE.search(raw, first_close.end()):
        return "trailing_second_frame"
    if not raw.rstrip().endswith(">"):
        return "unclosed_tag"
    if not names:
        return "unclassified_frame"
    if not OUTER_CLOSE_RE.search(raw):
        return "unclosed_tag"
    return "arguments_not_matching_schema"


def read_bundles(label, directory):
    if not directory.is_dir():
        raise InputError("failure path is not a directory: %s" % directory)
    rows = []
    for path in sorted(directory.rglob("failure-*.json.gz")):
        try:
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                bundle = json.load(handle)
        except (OSError, json.JSONDecodeError) as error:
            raise InputError("%s: unreadable failure bundle: %s" % (path, error))
        if not isinstance(bundle, dict) or bundle.get("schema") != BUNDLE_SCHEMA:
            raise InputError("%s: schema is not %s" % (path, BUNDLE_SCHEMA))
        source = bundle.get("source") or {}
        if not isinstance(source, dict):
            raise InputError("%s: source is not an object" % path)
        raw = source.get("raw_completion")
        failure_class = source.get("failure_class")
        if not isinstance(raw, str) or not isinstance(failure_class, str):
            raise InputError("%s: source.raw_completion/failure_class missing" % path)
        request = bundle.get("request") or {}
        if not isinstance(request, dict):
            raise InputError("%s: request is not an object" % path)
        shape = bundle.get("request_shape") or {}
        if not isinstance(shape, dict):
            raise InputError("%s: request_shape is not an object" % path)
        declared = shape.get("tools_declared")
        if declared is not None and (
                not isinstance(declared, int) or isinstance(declared, bool)):
            raise InputError(
                "%s: request_shape.tools_declared is not an integer" % path)
        captured = bundle.get("id", "")
        if not isinstance(captured, str):
            raise InputError("%s: id is not a string" % path)
        request_id = source.get("request_id")
        if request_id is not None and not isinstance(request_id, str):
            raise InputError("%s: source.request_id is not a string" % path)
        match = re.match(r"failure-(\d+)$", captured)
        rows.append({
            "label": label,
            "path": str(path),
            "captured_ms": int(match.group(1)) if match else None,
            "failure_class": failure_class,
            "request_id": request_id,
            "raw": raw,
            "kind": classify(raw, failure_class, request.get("tools")),
            "tools_declared": declared or 0,
            "thinking": bool(shape.get("thinking") if "thinking" in shape else request.get("thinking")),
            "nested_parameters": nested_parameters(request.get("tools")),
        })
    return rows


def day_of(ms):
    if ms is None:
        return "unattributed"
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def is_tool_turn(row):
    return (row.get("tool_calls", 0) > 0 or row.get("tool_calls_parsed", 0) > 0
            or row.get("finish_reason") == "tool_calls"
            or row.get("error_class") in NATIVE)


def share(part, whole):
    return 0.0 if not whole else part / whole * 100.0


def reduce_census(logs, bundles):
    totals = defaultdict(lambda: {
        "turns": 0, "tool_turns": 0, "malformed_frame": 0, "malformed_arguments": 0,
        "capped": 0, "stopped_incomplete": 0, "undeclared": 0, "parse": 0,
    })
    days = defaultdict(lambda: defaultdict(lambda: {
        "turns": 0, "tool_turns": 0, "malformed_frame": 0, "malformed_arguments": 0,
    }))
    shape = Counter()
    shapes_by_frame = Counter()
    for label, row in logs:
        bucket = totals[label]
        day = day_of(row["ts_ms"])
        bucket["turns"] += 1
        days[label][day]["turns"] += 1
        if is_tool_turn(row):
            bucket["tool_turns"] += 1
            days[label][day]["tool_turns"] += 1
        error_class = row.get("error_class")
        if error_class == FRAME:
            bucket["malformed_frame"] += 1
            days[label][day]["malformed_frame"] += 1
            shapes_by_frame["turns"] += 1
            shapes_by_frame["thinking_on"] += int(bool(row.get("thinking")))
            shapes_by_frame["long_prompt"] += int(row.get("prompt_tokens", 0) >= LONG_PROMPT_TOKENS)
            shapes_by_frame["tools_declared_gt1"] += int(int(row.get("tools_declared") or 0) > 1)
        elif error_class == ARGUMENTS:
            bucket["malformed_arguments"] += 1
            days[label][day]["malformed_arguments"] += 1
        elif error_class == CAPPED:
            bucket["capped"] += 1
        elif error_class == STOPPED_INCOMPLETE:
            bucket["stopped_incomplete"] += 1
        elif error_class == UNDECLARED:
            bucket["undeclared"] += 1
        elif error_class == PARSE:
            bucket["parse"] += 1
        if error_class in NATIVE:
            shape[(str(row.get("tool_choice")), bool(row.get("thinking")))] += 1

    # A `/2` bundle names its request, so its kind is attributed to the log
    # row's day and build; a `/1` bundle is attributed by capture time.
    log_by_id = {}
    for label, row in logs:
        request_id = row.get("request_id")
        if isinstance(request_id, str) and request_id:
            log_by_id[(label, request_id)] = row
    kinds = Counter()
    kinds_by_build = defaultdict(Counter)
    bundle_days = defaultdict(lambda: defaultdict(Counter))
    features = Counter()
    feature_rows = 0
    joined_bundles = 0
    for bundle in bundles:
        joined = log_by_id.get((bundle["label"], bundle["request_id"])) \
            if bundle.get("request_id") else None
        joined_bundles += int(joined is not None)
        bundle_day = day_of(joined["ts_ms"]) if joined is not None \
            else day_of(bundle["captured_ms"])
        kinds[bundle["kind"]] += 1
        kinds_by_build[bundle["label"]][bundle["kind"]] += 1
        bundle_days[bundle["label"]][bundle_day][bundle["kind"]] += 1
        feature_rows += 1
        features["thinking_on"] += int(bundle["thinking"])
        features["nested_parameters"] += int(bundle["nested_parameters"])
        features["tools_declared_gt1"] += int(bundle["tools_declared"] > 1)

    return {
        "schema": CASES_SCHEMA,
        "long_prompt_threshold": LONG_PROMPT_TOKENS,
        "builds": sorted(totals),
        "totals": {label: dict(value) for label, value in sorted(totals.items())},
        "days": {label: {day: dict(value) for day, value in sorted(by_day.items())}
                 for label, by_day in sorted(days.items())},
        "kind_counts": {kind: kinds.get(kind, 0) for kind in KINDS},
        "bundle_days": {
            label: {
                day: {kind: counts.get(kind, 0) for kind in KINDS}
                for day, counts in sorted(by_day.items())
            }
            for label, by_day in sorted(bundle_days.items())
        },
        "kind_shares": [
            {
                "kind": kind,
                "count": kinds.get(kind, 0),
                "builds": [
                    {
                        "build": label,
                        "count": kinds_by_build[label].get(kind, 0),
                        "share_of_all_turns": (
                            share(kinds_by_build[label].get(kind, 0), totals[label]["turns"])
                            if totals[label]["turns"] else None),
                        "share_of_tool_turns": (
                            share(kinds_by_build[label].get(kind, 0), totals[label]["tool_turns"])
                            if totals[label]["tool_turns"] else None),
                    }
                    for label in sorted(kinds_by_build)
                    if kinds_by_build[label].get(kind, 0)
                ],
            }
            for kind in KINDS
        ],
        "classified_instances": sum(kinds.values()),
        "preceding": {
            "malformed_frame_turns": shapes_by_frame["turns"],
            "from_log": {
                "thinking_on": shapes_by_frame["thinking_on"],
                "long_prompt": shapes_by_frame["long_prompt"],
                "tools_declared_gt1": shapes_by_frame["tools_declared_gt1"],
            },
            "from_bundles": {
                "instances": feature_rows,
                "thinking_on": features["thinking_on"],
                "nested_parameters": features["nested_parameters"],
                "tools_declared_gt1": features["tools_declared_gt1"],
                "long_prompt": None,
            },
        },
        "native_tool_choice_thinking": [
            {"tool_choice": key[0], "thinking": key[1], "turns": count}
            for key, count in sorted(shape.items(), key=lambda item: (-item[1], item[0]))
        ],
        "bundle_join": {
            "bundles": len(bundles),
            "joined_by_request_id": joined_bundles,
        },
        "limits": [
            "the request log has no engine build id; the caller supplies the label",
            "a /1 bundle has no request id, so its kind is attributed by capture day",
            "the bundle has no prompt token count; the long-prompt share is log-only",
            "the bundle has no finish reason; capped is the native_tool_capped class",
        ],
    }


def render(document):
    lines = []
    for label, row in document["totals"].items():
        lines.append("%s: %d turns, %d tool-call turns" % (label, row["turns"], row["tool_turns"]))
        lines.append("  malformed frames %d (%.2f%% of turns, %.2f%% of tool turns)"
                     % (row["malformed_frame"],
                        share(row["malformed_frame"], row["turns"]),
                        share(row["malformed_frame"], row["tool_turns"])))
        lines.append("  malformed arguments %d (%.2f%% of turns), capped %d, "
                     "stopped incomplete %d, undeclared %d, parse %d"
                     % (row["malformed_arguments"],
                        share(row["malformed_arguments"], row["turns"]),
                        row["capped"], row["stopped_incomplete"], row["undeclared"], row["parse"]))
        for day, daily in document["days"].get(label, {}).items():
            lines.append("  %s: %d turns, %d tool, %d frame, %d arguments"
                         % (day, daily["turns"], daily["tool_turns"],
                            daily["malformed_frame"], daily["malformed_arguments"]))
    lines.append("kinds (failure bundles):")
    for item in document["kind_shares"]:
        if not item["count"]:
            continue
        parts = []
        for build in item["builds"]:
            rate = build["share_of_all_turns"]
            label = "n/a" if rate is None else "%.2f%%" % rate
            parts.append("%s %d (%s of all turns)"
                         % (build["build"], build["count"], label))
        lines.append("  %-30s %s" % (item["kind"], ", ".join(parts)))
    preceding = document["preceding"]
    lines.append("preceding features of %d frame failures in the log: thinking %d, "
                 "long prompt %d, >1 tool %d"
                 % (preceding["malformed_frame_turns"],
                    preceding["from_log"]["thinking_on"],
                    preceding["from_log"]["long_prompt"],
                    preceding["from_log"]["tools_declared_gt1"]))
    bundle = preceding["from_bundles"]
    lines.append("preceding features of %d bundles: thinking %d, nested parameters %d, "
                 ">1 tool %d; long prompt not recorded"
                 % (bundle["instances"], bundle["thinking_on"],
                    bundle["nested_parameters"], bundle["tools_declared_gt1"]))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--request-log", action="append", default=[],
                        metavar="[LABEL=]PATH",
                        help="ember-request-log/2 (or /1) JSONL")
    parser.add_argument("--failure", action="append", default=[],
                        metavar="[LABEL=]DIR", help="directory of failure-*.json.gz")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        logs = []
        for value in args.request_log:
            label, path = parse_label(value, "request log")
            logs.extend(read_log(label, path))
        bundles = []
        for value in args.failure:
            label, path = parse_label(value, "failure")
            bundles.extend(read_bundles(label, path))
        if not logs and not bundles:
            raise InputError("nothing to reduce: name --request-log and/or --failure")
        document = reduce_census(logs, bundles)
    except InputError as error:
        print("tool-frame-census: %s" % error, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(document, indent=2, sort_keys=True))
    else:
        print(render(document))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
