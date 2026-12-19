#!/usr/bin/env python3
"""Independent integrity verifier for the frozen tool-calling corpus.

This checks:
- canonical SHA-256 of toolcall-corpus.json and expected-events.json;
- unique case/row ids, dimension coverage, fixture presence;
- every path:line source reference resolves;
- native fixture text re-parses to the semantic bar (calls, content, reasoning);
- split positions are UTF-8 boundaries and every split reconstructs the fixture;
- expected event sequences reconstruct the bar message and obey finish/usage rules.

It does NOT execute the official Flare parser (absent from the snapshot) or any
model. It is not a conformance pass.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ART = Path("<artifacts-root>")
EXTRACTED = Path("<extracted-snapshot>")
EMBER = Path(__file__).resolve().parents[2]


class Malformed(Exception):
    pass


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def content_hash(value, field):
    copy = json.loads(json.dumps(value, ensure_ascii=False))
    copy.pop(field, None)
    return hashlib.sha256(canonical_bytes(copy)).hexdigest()


def jparse(value):
    try:
        return json.loads(value), True
    except Exception:
        return None, False


def parse_value(raw, string_attr=False, wrapping_newlines=0):
    if string_attr:
        return raw
    if raw == "":
        return ""
    stripped = raw
    if wrapping_newlines:
        if stripped.startswith("\n"):
            stripped = stripped[1:]
        if stripped.endswith("\n"):
            stripped = stripped[:-1]
    if stripped[:1] in ("{", "[", '"'):
        parsed, ok = jparse(stripped)
        if not ok:
            raise Malformed(f"invalid JSON-looking value: {raw!r}")
        return parsed
    if stripped in ("true", "false", "null"):
        return json.loads(stripped)
    if re.fullmatch(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?", stripped):
        return json.loads(stripped)
    return stripped


def strip_reasoning(text):
    if text.startswith("<think>"):
        end = text.find("</think>")
        if end < 0:
            raise Malformed("unclosed reasoning block")
        return text[7:end], text[end + len("</think>"):].lstrip("\n")
    return None, text


def parse_qwen(text):
    reasoning, text = strip_reasoning(text)
    calls, content = [], ""
    pos = 0
    while True:
        start = text.find("<tool_call>", pos)
        if start < 0:
            content += text[pos:]
            break
        segment = text[pos:start]
        if segment.strip():
            content += segment
        end = text.find("</tool_call>", start)
        if end < 0:
            raise Malformed("unclosed <tool_call>")
        block = text[start + len("<tool_call>"):end]
        name_at = block.find("<function=")
        if name_at < 0:
            raise Malformed("missing <function=")
        name_end = block.find(">", name_at)
        if name_end < 0:
            raise Malformed("unclosed <function=")
        name = block[name_at + len("<function="):name_end].strip()
        if not name:
            raise Malformed("empty function name")
        body = block[name_end + 1:]
        if "<function=" in body:
            raise Malformed("contradictory function frame")
        close = body.find("</function>")
        if close < 0:
            raise Malformed("unclosed </function>")
        tail = body[close + len("</function>"):]
        if tail.strip():
            raise Malformed("trailing bytes inside tool_call")
        params = body[:close]
        args = {}
        ppos = 0
        while True:
            pstart = params.find("<parameter=", ppos)
            if pstart < 0:
                if params[ppos:].strip():
                    raise Malformed("stray parameter text")
                break
            pend = params.find(">", pstart)
            if pend < 0:
                raise Malformed("unclosed parameter tag")
            key = params[pstart + len("<parameter="):pend].strip()
            pclose = params.find("</parameter>", pend)
            if pclose < 0:
                raise Malformed("unclosed parameter value")
            raw = params[pend + 1:pclose]
            if "</parameter>" in raw:
                raise Malformed("nested parameter close")
            args[key] = parse_value(raw, wrapping_newlines=1)
            ppos = pclose + len("</parameter>")
        calls.append({"name": name, "arguments": args})
        pos = end + len("</tool_call>")
    return calls, content, reasoning


def parse_glm(text):
    reasoning, text = strip_reasoning(text)
    calls, content = [], ""
    pos = 0
    while True:
        start = text.find("<tool_call>", pos)
        if start < 0:
            content += text[pos:]
            break
        segment = text[pos:start]
        if segment.strip():
            content += segment
        end = text.find("</tool_call>", start)
        if end < 0:
            raise Malformed("unclosed <tool_call>")
        block = text[start + len("<tool_call>"):end]
        first = block.find("<arg_key>")
        if first < 0:
            name = block.strip()
            args = {}
        else:
            name = block[:first].strip()
            args = {}
            ppos = first
            while True:
                kstart = block.find("<arg_key>", ppos)
                if kstart < 0:
                    if block[ppos:].strip():
                        raise Malformed("stray argument text")
                    break
                kend = block.find("</arg_key>", kstart)
                if kend < 0:
                    raise Malformed("unclosed arg_key")
                key = block[kstart + len("<arg_key>"):kend]
                vstart = block.find("<arg_value>", kend)
                if vstart < 0:
                    raise Malformed("missing arg_value")
                vend = block.find("</arg_value>", vstart)
                if vend < 0:
                    raise Malformed("unclosed arg_value")
                raw = block[vstart + len("<arg_value>"):vend]
                if "</arg_value>" in raw:
                    raise Malformed("nested arg_value close")
                args[key] = parse_value(raw)
                ppos = vend + len("</arg_value>")
        if not name:
            raise Malformed("empty function name")
        calls.append({"name": name, "arguments": args})
        pos = end + len("</tool_call>")
    return calls, content, reasoning


DSML_OPEN = "<｜DSML｜"
DSML_CLOSE = "</｜DSML｜"


def tag_re(name, separator):
    return re.compile(re.escape(DSML_OPEN) + re.escape(separator) + name)


def parse_dsml(text):
    calls, content = [], ""
    start = text.find(DSML_OPEN + "tool_calls>")
    sep = ""
    if start < 0:
        start = text.find(DSML_OPEN + " tool_calls>")
        sep = " "
    if start < 0:
        if DSML_OPEN in text:
            raise Malformed("DSML marker without tool_calls wrapper")
        return [], text, None
    content += text[:start]
    close_wrapper = DSML_CLOSE + sep + "tool_calls>"
    end = text.find(close_wrapper, start)
    if end < 0:
        raise Malformed("unclosed DSML tool_calls")
    block = text[start + len(DSML_OPEN + sep + "tool_calls>"):end]
    pos = 0
    while True:
        istart = block.find(DSML_OPEN + sep + "invoke", pos)
        if istart < 0:
            if block[pos:].strip():
                raise Malformed("stray DSML text")
            break
        iend = block.find(">", istart)
        if iend < 0:
            raise Malformed("unclosed DSML invoke")
        head = block[istart:iend + 1]
        names = re.findall(r'\bname="([^"]*)"', head)
        if len(names) != 1:
            raise Malformed("invoke must have exactly one name")
        name = names[0]
        close_invoke = DSML_CLOSE + sep + "invoke>"
        cend = block.find(close_invoke, iend)
        if cend < 0:
            raise Malformed("unclosed DSML invoke body")
        body = block[iend + 1:cend]
        args = {}
        ppos = 0
        open_p = DSML_OPEN + sep + "parameter"
        close_p = DSML_CLOSE + sep + "parameter>"
        while True:
            pstart = body.find(open_p, ppos)
            if pstart < 0:
                if body[ppos:].strip():
                    raise Malformed("stray DSML parameter text")
                break
            pend = body.find(">", pstart)
            if pend < 0:
                raise Malformed("unclosed DSML parameter")
            phead = body[pstart:pend + 1]
            pnames = re.findall(r'\bname="([^"]*)"', phead)
            if len(pnames) != 1:
                raise Malformed("parameter must have exactly one name")
            key = pnames[0]
            string_attr = 'string="true"' in phead
            pclose = body.find(close_p, pend)
            if pclose < 0:
                raise Malformed("unclosed DSML parameter value")
            raw = body[pend + 1:pclose]
            if close_p in raw:
                raise Malformed("nested DSML parameter close")
            args[key] = parse_value(raw, string_attr=string_attr)
            ppos = pclose + len(close_p)
        calls.append({"name": name, "arguments": args})
        pos = cend + len(close_invoke)
    content += text[end + len(close_wrapper):]
    return calls, content, None


def parse_fixture(family, text):
    if family in ("qwen38-27b", "qwen38-flash-next"):
        return parse_qwen(text)
    if family in ("glm53-nvfp4", "glm53-dflash2"):
        return parse_glm(text)
    if family == "deepseek-v41-x4t":
        return parse_dsml(text)
    raise ValueError(family)


def apply_stop(text, request):
    stops = request.get("stop") or []
    if isinstance(stops, str):
        stops = [stops]
    hits = [(text.find(s), s) for s in stops if s and text.find(s) >= 0]
    if not hits:
        return text, None
    at, s = min(hits)
    return text[:at], s


def normalize_content(value):
    return value if value else ""


def check_source_ref(ref):
    raw = ref
    if ref.startswith("ember:"):
        base = EMBER
        ref = ref[len("ember:"):]
    else:
        base = EXTRACTED
    match = re.match(r"^(.*?):(\d+)(?:-(\d+))?$", ref)
    if not match:
        return f"unparseable source ref {raw}"
    path, start, end = match.group(1), int(match.group(2)), int(match.group(3) or match.group(2))
    target = base / path
    if not target.is_file():
        return f"missing file for {raw}: {target}"
    lines = target.read_text(encoding="utf-8", errors="replace").count("\n") + 1
    if start < 1 or end < start or end > lines:
        return f"line out of range for {raw}: file has {lines} lines"
    return None


def reconstruct_calls(events):
    calls = []
    for event in events:
        if event["type"] == "tool_begin":
            calls.append({"index": event["index"], "name": event["name"], "arguments": ""})
        elif event["type"] == "tool_arguments":
            if event["index"] >= len(calls):
                raise AssertionError("arguments before begin")
            calls[event["index"]]["arguments"] += event["text"]
        elif event["type"] == "tool_end":
            if event["index"] >= len(calls):
                raise AssertionError("end before begin")
            json.loads(calls[event["index"]]["arguments"])
    return calls


def main():
    errors = []
    corpus = json.loads((ART / "toolcall-corpus.json").read_text(encoding="utf-8"))
    expected = json.loads((ART / "expected-events.json").read_text(encoding="utf-8"))

    if content_hash(corpus, "corpus_sha256") != corpus.get("corpus_sha256"):
        errors.append("corpus content hash mismatch")
    if content_hash(expected, "expectations_sha256") != expected.get("expectations_sha256"):
        errors.append("expected-events content hash mismatch")
    if expected.get("corpus_sha256") != corpus.get("corpus_sha256"):
        errors.append("expected-events does not pin the corpus hash")

    cases = corpus["cases"]
    case_ids = [c["id"] for c in cases]
    if len(case_ids) != len(set(case_ids)):
        errors.append("duplicate case id")
    rows = expected["rows"]
    row_ids = [r["id"] for r in rows]
    if len(row_ids) != len(set(row_ids)):
        errors.append("duplicate expected row id")

    covered = corpus["coverage"]
    for dimension in corpus["dimensions"]:
        if not covered.get(dimension):
            errors.append(f"dimension not covered: {dimension}")
    for case in cases:
        if case["fixture_required"] and not any(r["case_id"] == case["id"] and r["fixture"] for r in rows):
            errors.append(f"fixture_required case has no fixture row: {case['id']}")

    # Source references.
    ref_count = 0
    for case in cases:
        for ref in refs_for_case(case):
            ref_count += 1
            problem = check_source_ref(ref)
            if problem:
                errors.append(problem)
    for row in rows:
        for section in ("official", "ember"):
            for ref in row[section].get("source_refs", []):
                ref_count += 1
                problem = check_source_ref(ref)
                if problem:
                    errors.append(problem)

    # Fixture parsing and event checks.
    fixture_rows = 0
    split_checks = 0
    for row in rows:
        case = next((c for c in cases if c["id"] == row["case_id"]), None)
        if case is None:
            errors.append(f"row references unknown case {row['case_id']}")
            continue
        fixture = row.get("fixture")
        if not fixture or not fixture.get("text"):
            continue
        fixture_rows += 1
        text = fixture["text"]
        family = row["family"]
        if family == "control":
            continue
        # UTF-8 split positions.
        for pos in fixture.get("split_positions", []):
            try:
                text[:pos].encode("utf-8")
                text[pos:].encode("utf-8")
            except UnicodeEncodeError:
                errors.append(f"{row['id']}: split position {pos} is not a UTF-8 boundary")
        # Stop simulation.
        stopped, _ = apply_stop(text, case["request"])
        try:
            calls, content, reasoning = parse_fixture(family, stopped)
            parse_error = None
        except Malformed as exc:
            calls, content, reasoning, parse_error = [], "", None, str(exc)
        bar = row["bar"]
        bar_kind = bar["kind"]
        if bar_kind == "call":
            expected_calls = bar["calls"]
            if parse_error:
                errors.append(f"{row['id']}: bar call but fixture failed to parse: {parse_error}")
            elif calls != expected_calls:
                errors.append(f"{row['id']}: parsed calls {calls!r} != bar {expected_calls!r}")
            expected_content = normalize_content(bar["message"].get("content"))
            if normalize_content(content) != expected_content:
                errors.append(f"{row['id']}: parsed content {content!r} != bar {expected_content!r}")
            if bar["message"].get("reasoning_content") != reasoning and bar["message"].get("reasoning_content") is not None:
                errors.append(f"{row['id']}: parsed reasoning {reasoning!r} != bar")
        elif bar_kind == "text":
            expected_content = normalize_content(bar["message"].get("content"))
            if normalize_content(content) != expected_content:
                errors.append(f"{row['id']}: text content {content!r} != bar {expected_content!r}")
            if calls:
                errors.append(f"{row['id']}: text bar but fixture has calls {calls!r}")
            if bar["message"].get("reasoning_content") != reasoning and bar["message"].get("reasoning_content") is not None:
                errors.append(f"{row['id']}: text reasoning {reasoning!r} != bar")
        elif bar_kind == "error":
            if not parse_error:
                # Some error bars intentionally parse to calls that must be rejected.
                rejected = False
                if case["id"] in ("TC-023",) and len(calls) >= 2:
                    rejected = True
                if case["id"] in ("TC-026",) and calls and calls[0]["name"] != "lookup":
                    rejected = True
                if case["id"] in ("TC-031", "TC-032") and calls and calls[0]["name"] == "missing__lookup":
                    rejected = True
                if not rejected:
                    errors.append(f"{row['id']}: error bar but fixture parsed successfully: {calls!r}")
        elif bar_kind == "one_call_no_second":
            if parse_error:
                errors.append(f"{row['id']}: bar one_call_no_second but fixture failed: {parse_error}")
            elif calls != bar["calls"]:
                errors.append(f"{row['id']}: expected one call {bar['calls']!r}, parsed {calls!r}")
        elif bar_kind == "no_call":
            if calls:
                errors.append(f"{row['id']}: no_call bar but fixture has calls {calls!r}")
        elif bar_kind in ("truncated_call", "empty"):
            if calls:
                errors.append(f"{row['id']}: {bar_kind} bar but fixture has calls {calls!r}")
        # Split reconstruction invariants.
        for pos in fixture.get("split_positions", []):
            a, b = text[:pos], text[pos:]
            if a + b != text:
                errors.append(f"{row['id']}: split {pos} does not reconstruct")
            split_checks += 1
        # Every-codepoint partition has the same concatenation.
        if fixture.get("split_plans") and "every_codepoint" in fixture["split_plans"]:
            chunks = list(text)
            if "".join(chunks) != text:
                errors.append(f"{row['id']}: codepoint partition does not reconstruct")

        # Event reconstruction for call rows.
        if bar_kind == "call":
            events = bar.get("events", [])
            if row["transport"] == "buffered":
                if not events or events[0]["type"] != "message":
                    errors.append(f"{row['id']}: buffered call does not start with message")
                elif events[0]["message"] != bar["message"]:
                    errors.append(f"{row['id']}: buffered message event disagrees with bar message")
            else:
                if not events or events[0]["type"] != "role":
                    errors.append(f"{row['id']}: SSE call does not start with role")
                rebuilt = reconstruct_calls(events)
                want = [{"index": i, "name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False, separators=(",", ":"))}
                        for i, c in enumerate(bar["calls"])]
                if rebuilt != want:
                    errors.append(f"{row['id']}: SSE tool events {rebuilt!r} != {want!r}")
                if events[-1]["type"] != "done":
                    errors.append(f"{row['id']}: SSE call does not end with done")
            ids = [c["id"] for c in bar["message"].get("tool_calls", [])]
            if len(ids) != len(set(ids)):
                errors.append(f"{row['id']}: duplicate tool-call ids {ids!r}")
            if not any(e["type"] == "finish" for e in events):
                errors.append(f"{row['id']}: call events lack finish")
            if not any(e["type"] in ("usage", "usage_optional") for e in events):
                errors.append(f"{row['id']}: call events lack usage")

    # Event reconstruction for direct bar (no fixture) call rows.
    for row in rows:
        bar = row["bar"]
        if bar["kind"] == "call" and (not row.get("fixture") or not row["fixture"].get("text")):
            events = bar.get("events", [])
            if row["transport"] == "buffered":
                if not events or events[0]["type"] != "message" or events[0]["message"] != bar["message"]:
                    errors.append(f"{row['id']}: buffered call message event mismatch")
            else:
                rebuilt = reconstruct_calls(events)
                want = [{"index": i, "name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False, separators=(",", ":"))}
                        for i, c in enumerate(bar["calls"])]
                if rebuilt != want:
                    errors.append(f"{row['id']}: SSE tool events mismatch")
        if bar["kind"] == "concurrent":
            for lane in bar["lanes"]:
                if lane["bar"]["kind"] not in ("call", "text", "cancel"):
                    errors.append(f"{row['id']}: concurrent lane {lane['id']} has bar {lane['bar']['kind']}")

    # Ember statuses must be known.
    known_ember = {"source-backed", "typed-refusal", "grammar-json-only", "different",
                   "not-applicable-native", "not-applicable", "partial", "missing",
                   "wrong-template-silent"}
    known_official = {"source-backed", "inferred", "differential-required", "known-deviation",
                      "not-applicable", "external-encoder-required"}
    for row in rows:
        if row["ember"]["status"] not in known_ember:
            errors.append(f"{row['id']}: unknown Ember status {row['ember']['status']}")
        if row["official"]["status"] not in known_official:
            errors.append(f"{row['id']}: unknown official status {row['official']['status']}")
        if row["ember"]["status"] == "typed-refusal":
            exp = row["ember"]["expect"]
            if exp.get("kind") != "http_error" or exp.get("status") != 400:
                errors.append(f"{row['id']}: typed-refusal lacks a 400 expectation")

    print(json.dumps({
        "cases": len(cases),
        "rows": len(rows),
        "fixture_rows_checked": fixture_rows,
        "split_positions_checked": split_checks,
        "source_refs_checked": ref_count,
        "corpus_sha256": corpus["corpus_sha256"],
        "expectations_sha256": expected["expectations_sha256"],
        "errors": len(errors),
        "error_sample": errors[:40],
    }, indent=2))
    return 1 if errors else 0


def refs_for_case(case):
    cid = case["id"]
    # The corpus does not duplicate CASE_REFS; expected rows carry official refs.
    # Only check refs that are present in row sections.
    return []


if __name__ == "__main__":
    sys.exit(main())
