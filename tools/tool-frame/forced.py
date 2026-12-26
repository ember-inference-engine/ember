#!/usr/bin/env python3
"""What a tool call's fixed tokens are worth as certain speculative drafts.

The DSML frame grammar (``grammar.py``) says which tokens a canonical frame
fixes.  This reducer measures that on recorded completions, then prices the
certain tokens in speculative rounds:

* a census of every generated token as **fixed** by the frame grammar,
  **schema** (a tool or parameter name or the schema-decided `string` value,
  fixed once the model chose it), or **free** (reasoning, text, argument
  values, whitespace);
* a round model over the recorded token labels: as-served rounds against
  rounds where fixed tokens are accepted without a draft and fill the
  packed width (one target plus at most seven drafts, 8 tokens per lane on
  the signed graphs);
* the first token, which is forced when a reply starts with a frame opener.

Inputs are recorded assistant messages, not prompts: agent-cell event logs
(``--events``), Ember replay traces (``--traces``), or a live ``--capture-dir``
of ``ember-agent-replay/1`` requests (``--captures``).  The reducer prints
numbers only; no prompt, completion or tool argument is copied.

The package tokenizer is read from ``fixtures/deepseek-recipe/tokenizer.json.zst``
(the DSV41 package tokenizer) or ``--tokenizer``.  ``--bytes`` uses one token
per character and exists for the tests and for a structural run without the
optional ``tokenizers`` package; its counts are not package token counts.

Usage::

    python3 tools/tool-frame/forced.py --events /artifacts --json
    python3 tools/tool-frame/forced.py \
        --captures /var/lib/ember/capture --json
    python3 tools/tool-frame/forced.py \
        --traces tools/agent-replay/traces --json

Exit 0 for a report, 2 for usage or a malformed input record.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import glob
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
REPO = TOOLS.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import grammar  # noqa: E402

REPORT_SCHEMA = "forced-drafts-census/1"
TRACE_SCHEMA = "ember-agent-replay/1"
DEFAULT_TOKENIZER = REPO / "fixtures" / "deepseek-recipe" / "tokenizer.json.zst"

#: The signed graphs' packed width: one pending token plus at most seven
#: drafts per lane.  A forced run cannot add a ninth emitted token to a round.
PACKED_WIDTH = 8
DRAFT_WIDTH = PACKED_WIDTH - 1

#: Low acceptance curve: the planner survival curve used for the official
#: package in the c45205 block (docs/history/622-mtp-arm-policy.md,
#: 2026-11-19).  Values are cumulative survival after each draft position,
#: not conditional acceptance.  ``1 + sum`` is the measured 2.58 emitted
#: tokens per lane (one pending plus 1.58 accepted drafts); low is the
#: conservative end of the price.
LOW_CURVE = (0.756, 0.55, 0.274, 0.0, 0.0, 0.0, 0.0)
LOW_CURVE_SOURCE = (
    "planner curve c45205 (david/ember#603), 2026-11-19, "
    "docs/history/622-mtp-arm-policy.md; cumulative survival, "
    "expected 1 + sum = 2.58 tokens/lane"
)

#: High acceptance: the ticket's 73-77% draft acceptance on agent traffic,
#: resolved to a per-position curve with the same aggregate mean (accepted /
#: offered).  A constant per-draft probability is the simplest curve with that
#: mean; it is an assumption, not a measured profile.
HIGH_ALPHA = 0.77
HIGH_CURVE_SOURCE = (
    "agent traffic acceptance 73-77% (ticket david/ember#998, 2026-11-28); "
    "geometric per-position curve matched to the 77% aggregate"
)


def geometric_curve(alpha: float, drafts: int = DRAFT_WIDTH) -> tuple[float, ...]:
    """Cumulative survival from a constant per-draft acceptance with mean alpha."""
    target = alpha * drafts
    low, high = 0.0, 1.0
    for _ in range(80):
        p = (low + high) / 2.0
        mass = sum(p ** (index + 1) for index in range(drafts))
        if mass < target:
            low = p
        else:
            high = p
    p = (low + high) / 2.0
    return tuple(p ** (index + 1) for index in range(drafts))


HIGH_CURVE = geometric_curve(HIGH_ALPHA)


def acceptance(curve: tuple[float, ...], draft: int) -> float:
    """Conditional acceptance at ``draft`` from a cumulative survival curve."""
    if draft >= len(curve):
        return 0.0
    if draft == 0:
        return curve[0]
    previous = curve[draft - 1]
    return curve[draft] / previous if previous > 0.0 else 0.0


def curves() -> dict[str, dict[str, Any]]:
    return {
        "low": {
            "name": "planner-c45205",
            "values": list(LOW_CURVE),
            "source": LOW_CURVE_SOURCE,
        },
        "high": {
            "name": "agent-77",
            "values": list(HIGH_CURVE),
            "source": HIGH_CURVE_SOURCE,
        },
    }


# --------------------------------------------------------------------------- #
# Tokenizers


class ByteTokenizer:
    """One token per character; structural counts without the tokenizer package."""

    name = "bytes"

    def encode(self, text: str) -> list[tuple[int, int]]:
        out = []
        at = 0
        for character in text:
            end = at + len(character.encode("utf-8"))
            out.append((at, end))
            at = end
        return out


class PackageTokenizer:
    """The package tokenizer's character offsets for a string."""

    def __init__(self, path: Path):
        self.path = path
        try:
            from tokenizers import Tokenizer
        except ImportError as error:  # pragma: no cover - optional dependency
            raise InputError(
                "the package tokenizer needs the optional `tokenizers` package; "
                "pip install tokenizers, or pass --bytes for a structural run"
            ) from error
        raw = zstd_decompress(path.read_bytes())
        self.tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
        self.name = "package"
        self.vocab_size = self.tokenizer.get_vocab_size()
        self.sha256_compressed = hashlib.sha256(path.read_bytes()).hexdigest()

    def encode(self, text: str) -> list[tuple[int, int]]:
        return list(self.tokenizer.encode(text, add_special_tokens=False).offsets)


def zstd_decompress(data: bytes) -> bytes:
    lib = ctypes.CDLL(ctypes.util.find_library("zstd"))
    lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
    lib.ZSTD_decompress.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_uint
    source = ctypes.create_string_buffer(data, len(data))
    size = lib.ZSTD_getFrameContentSize(source, len(data))
    if size in ((1 << 64) - 1, (1 << 64) - 2):
        raise InputError("tokenizer zstd frame has no content size")
    out = ctypes.create_string_buffer(size)
    got = lib.ZSTD_decompress(out, size, source, len(data))
    if lib.ZSTD_isError(got):
        raise InputError("tokenizer zstd decompress failed")
    return out.raw[:got]


# --------------------------------------------------------------------------- #
# Errors


class InputError(Exception):
    pass


# --------------------------------------------------------------------------- #
# Frame reconstruction


def declared_schema(tools: Any) -> tuple[dict[str, dict[str, bool]], list[str]]:
    """``(tool -> param -> string?, tool order)`` from an OpenAI tool list."""
    declared: dict[str, dict[str, bool]] = {}
    order: list[str] = []
    if not isinstance(tools, list):
        return declared, order
    for entry in tools:
        if not isinstance(entry, dict):
            continue
        function = entry.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not name:
            continue
        params: dict[str, bool] = {}
        schema = function.get("parameters")
        properties = schema.get("properties") if isinstance(schema, dict) else None
        if isinstance(properties, dict):
            for param, spec in properties.items():
                if not isinstance(param, str):
                    continue
                is_string = isinstance(spec, dict) and spec.get("type") == "string"
                params[param] = is_string
        declared[name] = params
        order.append(name)
    return declared, order


def _json_value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def grammar_schema(declared: dict[str, dict[str, bool]]) -> dict:
    return {"tools": {tool: {param: {"string": value}
                             for param, value in params.items()}
                      for tool, params in declared.items()}}


def frame_text(calls: list[dict], declared: dict[str, dict[str, bool]] | None = None) -> str:
    """The canonical frame for one or more recorded calls."""
    lines = [grammar._open("calls")]
    for call in calls:
        name = call.get("name") or "tool"
        args = call.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except ValueError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        lines.append('%s name="%s">' % (grammar._open_prefix("invoke"), name))
        for key, value in args.items():
            if not isinstance(key, str):
                key = str(key)
            is_string = None
            if declared is not None:
                is_string = declared.get(name, {}).get(key)
            if is_string is None:
                is_string = isinstance(value, str)
            text = value if is_string and isinstance(value, str) else _json_value(value)
            lines.append(
                '%s name="%s" string="%s">%s%s'
                % (grammar._open_prefix("parameter"), key,
                   "true" if is_string else "false", text,
                   grammar._close("parameter")))
        lines.append(grammar._close("invoke"))
    lines.append(grammar._close("calls"))
    return "\n".join(lines)


def _overlaps(span: tuple[int, int], token: tuple[int, int]) -> bool:
    return token[0] >= span[0] and token[1] <= span[1]


class ReplyAnalysis:
    """One reply's token labels, segment counts and schema decision points."""

    def __init__(self) -> None:
        self.labels: list[int] = []
        self.tokens = 0
        self.fixed = 0
        self.schema = 0
        self.free = 0
        self.reasoning = 0
        self.content = 0
        self.frame = 0
        self.boundary = 0
        self.calls = 0
        self.frame_failures = 0
        self.first_forced = False
        self.tool_alternatives: list[int] = []
        self.param_alternatives: list[int] = []


def analyse_reply(
    segments: list[tuple[str, Any]],
    tokenizer: Any,
    declared: dict[str, dict[str, bool]] | None = None,
    observed: dict[str, set[str]] | None = None,
) -> ReplyAnalysis:
    """Label every token of one assistant reply.

    ``segments`` is ``("reasoning"|"content", text)`` or ``("calls", [call])``
    in generation order.  A calls segment becomes one canonical frame; a frame
    that does not parse is counted as a frame failure and its bytes stay free.
    """
    analysis = ReplyAnalysis()
    parts: list[str] = []
    segments_spans: list[tuple[str, int, int]] = []
    fixed_spans: list[tuple[int, int]] = []
    schema_spans: list[tuple[int, int]] = []
    offset = 0

    for kind, value in segments:
        if kind in ("reasoning", "content"):
            text = value if isinstance(value, str) else str(value or "")
            if not text:
                continue
            parts.append(text)
            end = offset + len(text.encode("utf-8"))
            segments_spans.append((kind, offset, end))
            offset = end
            continue
        calls = value
        if not isinstance(calls, list) or not calls:
            continue
        frame = frame_text(calls, declared)
        analysis.calls += len(calls)
        ok, _error, _reason, parser = grammar.parse(
            frame, schema=(grammar_schema(declared) if declared else None),
            mode="canonical")
        start = offset
        parts.append(frame)
        end = offset + len(frame.encode("utf-8"))
        segments_spans.append(("frame", start, end))
        if ok:
            for begin, finish in parser.fixed:
                fixed_spans.append((
                    start + grammar.byte_offset(frame, begin),
                    start + grammar.byte_offset(frame, finish)))
            for begin, finish in parser.constrained:
                schema_spans.append((
                    start + grammar.byte_offset(frame, begin),
                    start + grammar.byte_offset(frame, finish)))
            for call in calls:
                name = call.get("name") or "tool"
                args = call.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args or "{}")
                    except ValueError:
                        args = {}
                params = list(args) if isinstance(args, dict) else []
                if declared is not None:
                    analysis.tool_alternatives.append(max(1, len(declared)))
                    analysis.param_alternatives.append(
                        max(1, len(declared.get(name, {}))))
                elif observed is not None:
                    analysis.tool_alternatives.append(max(1, len(observed)))
                    analysis.param_alternatives.append(
                        max(1, len(observed.get(name, set()))))
                else:
                    analysis.tool_alternatives.append(1)
                    analysis.param_alternatives.append(max(1, len(params)))
        else:
            analysis.frame_failures += 1
        offset = end

    text = "".join(parts)
    if not text:
        return analysis
    offsets = tokenizer.encode(text)
    analysis.tokens = len(offsets)
    labels: list[int] = []
    for token in offsets:
        if any(_overlaps(span, token) for span in fixed_spans):
            labels.append(2)
            analysis.fixed += 1
        elif any(_overlaps(span, token) for span in schema_spans):
            labels.append(1)
            analysis.schema += 1
        else:
            labels.append(0)
            analysis.free += 1
        kind = None
        for segment_kind, begin, end in segments_spans:
            if token[0] >= begin and token[1] <= end:
                kind = segment_kind
                break
        if kind == "reasoning":
            analysis.reasoning += 1
        elif kind == "content":
            analysis.content += 1
        elif kind == "frame":
            analysis.frame += 1
        else:
            analysis.boundary += 1
    analysis.labels = labels
    analysis.first_forced = bool(labels) and labels[0] != 0
    return analysis


# --------------------------------------------------------------------------- #
# Recorded reply sources


def event_cell(path: Path) -> str:
    parts = path.stem.split("-")
    return "cell-" + parts[2] if len(parts) > 2 and parts[2] else path.stem


def event_files(paths: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(path.glob("events-*.jsonl")))
        elif path.is_file():
            files.append(path)
        else:
            raise InputError("%s: no such event file or directory" % path)
    return files


def iter_event_messages(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if '"message_end"' not in line or not line.strip():
                continue
            try:
                event = json.loads(line).get("event") or {}
            except (ValueError, AttributeError) as error:
                raise InputError("%s:%d: not JSON: %s" % (path, number, error))
            if event.get("type") != "message_end":
                continue
            message = event.get("message")
            if isinstance(message, dict) and message.get("role") == "assistant":
                yield message


def observed_event_maps(files: list[Path]) -> dict[str, dict[str, set[str]]]:
    """Cell -> tool -> parameter names, for the schema alternative counts."""
    maps: dict[str, dict[str, set[str]]] = {}
    for path in files:
        cell = event_cell(path)
        tools = maps.setdefault(cell, {})
        for message in iter_event_messages(path):
            for block in message.get("content") or []:
                if not isinstance(block, dict) or block.get("type") != "toolCall":
                    continue
                name = block.get("name")
                if not isinstance(name, str):
                    continue
                args = block.get("arguments")
                if not isinstance(args, dict):
                    args = {}
                tools.setdefault(name, set()).update(
                    key for key in args if isinstance(key, str))
    return maps


def event_segments(message: dict) -> list[tuple[str, Any]]:
    segments: list[tuple[str, Any]] = []
    blocks = message.get("content") or []
    index = 0
    while index < len(blocks):
        block = blocks[index]
        if not isinstance(block, dict):
            index += 1
            continue
        kind = block.get("type")
        if kind == "thinking":
            segments.append(("reasoning", block.get("thinking") or ""))
        elif kind == "text":
            segments.append(("content", block.get("text") or ""))
        elif kind == "toolCall":
            calls = []
            while index < len(blocks) and isinstance(blocks[index], dict) \
                    and blocks[index].get("type") == "toolCall":
                call = blocks[index]
                calls.append({
                    "name": call.get("name") or "tool",
                    "arguments": call.get("arguments") or {},
                })
                index += 1
            segments.append(("calls", calls))
            continue
        index += 1
    return segments


def iter_trace_replies(root: Path) -> Iterable[tuple[str, list[tuple[str, Any]], dict, list[str]]]:
    """Yield ``(group, segments, declared, declared_order)`` from replay traces."""
    files = sorted(root.glob("*.json.gz")) if root.is_dir() else [root]
    for path in files:
        if path.name in ("index.json",) or path.name.startswith("."):
            continue
        try:
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                trace = json.load(handle)
        except (OSError, ValueError, gzip.BadGzipFile) as error:
            raise InputError("%s: invalid trace: %s" % (path, error))
        if trace.get("schema") != TRACE_SCHEMA:
            raise InputError("%s: schema is not %s" % (path, TRACE_SCHEMA))
        source = trace.get("source") if isinstance(trace.get("source"), dict) else {}
        session = source.get("session")
        share = source.get("set")
        if isinstance(share, str) and share:
            group = share
        elif isinstance(session, str) and session:
            group = session.split("/", 1)[0] if "/" in session else "unprefixed"
        else:
            group = "unprefixed"
        request = trace.get("request") if isinstance(trace.get("request"), dict) else {}
        declared, order = declared_schema(request.get("tools"))
        turns = trace.get("turns")
        if not isinstance(turns, list):
            continue
        for index in range(len(turns) - 1):
            previous = turns[index].get("messages") if isinstance(turns[index], dict) else None
            following = turns[index + 1].get("messages") if isinstance(turns[index + 1], dict) else None
            if not isinstance(previous, list) or not isinstance(following, list):
                continue
            if following[: len(previous)] != previous:
                continue
            delta = following[len(previous):]
            reply = next((m for m in delta if isinstance(m, dict)
                          and m.get("role") == "assistant"), None)
            if reply is None:
                continue
            yield group, trace_segments(reply), declared, order


def trace_segments(reply: dict) -> list[tuple[str, Any]]:
    segments: list[tuple[str, Any]] = []
    reasoning = reply.get("reasoning_content") or reply.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        segments.append(("reasoning", reasoning))
    content = reply.get("content")
    if isinstance(content, str) and content:
        segments.append(("content", content))
    calls = reply.get("tool_calls")
    if isinstance(calls, list) and calls:
        normalised = []
        for call in calls:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict):
                continue
            normalised.append({
                "name": function.get("name") or "tool",
                "arguments": function.get("arguments") or {},
            })
        if normalised:
            segments.append(("calls", normalised))
    return segments


def capture_files(root: Path) -> list[Path]:
    if root.is_dir():
        return sorted(root.glob("capture-*.json.gz"))
    if root.is_file():
        return [root]
    raise InputError("%s: no such capture file or directory" % root)


def iter_capture_replies(root: Path) -> Iterable[tuple[str, list[tuple[str, Any]], dict, list[str]]]:
    """Replies from a live capture directory, by extending consecutive requests.

    A capture is one request.  Its reply is the assistant message the next
    request in the same session carries.  The last request of a thread has no
    later capture and contributes no reply, which is recorded in ``limits``.
    """
    sessions: dict[str, list[dict]] = defaultdict(list)
    for path in capture_files(root):
        try:
            value = json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))
        except (OSError, ValueError, gzip.BadGzipFile) as error:
            raise InputError("%s: invalid capture: %s" % (path, error))
        if value.get("schema") != TRACE_SCHEMA:
            raise InputError("%s: schema is not %s" % (path, TRACE_SCHEMA))
        source = value.get("source") if isinstance(value.get("source"), dict) else {}
        session = source.get("session")
        if not isinstance(session, str) or not session:
            continue
        turns = value.get("turns")
        if not isinstance(turns, list) or len(turns) != 1 or not isinstance(turns[0], dict):
            continue
        sessions[session].append({
            "ms": source.get("captured_at_ms") or 0,
            "messages": turns[0].get("messages"),
            "request": value.get("request") or {},
        })
    for session, items in sessions.items():
        items.sort(key=lambda item: (item["ms"], json.dumps(item["messages"], sort_keys=True)))
        group = session.split("/", 1)[0] if "/" in session else "unprefixed"
        declared, order = declared_schema(items[0]["request"].get("tools"))
        for previous, following in zip(items, items[1:]):
            first = previous["messages"]
            second = following["messages"]
            if not isinstance(first, list) or not isinstance(second, list):
                continue
            if second[: len(first)] != first:
                continue
            reply = next((m for m in second[len(first):]
                          if isinstance(m, dict) and m.get("role") == "assistant"), None)
            if reply is None:
                continue
            yield group, trace_segments(reply), declared, order


# --------------------------------------------------------------------------- #
# Rounds


def _baseline_table(maximum: int, curve: tuple[float, ...]) -> list[float]:
    table = [0.0] * (maximum + 1)
    for remaining in range(1, maximum + 1):
        probability = 1.0
        emitted = 1
        total = 1.0
        for draft in range(DRAFT_WIDTH):
            if emitted >= remaining:
                break
            accept = acceptance(curve, draft)
            total += probability * (1.0 - accept) * table[remaining - emitted]
            probability *= accept
            emitted += 1
            if probability == 0.0:
                break
        total += probability * table[max(0, remaining - emitted)]
        table[remaining] = total
    return table


_BASELINE_CACHE: dict[tuple[float, ...], list[float]] = {}


def baseline_rounds(count: int, curve: tuple[float, ...]) -> float:
    if count <= 0:
        return 0.0
    table = _BASELINE_CACHE.get(curve)
    if table is None or len(table) <= count:
        table = _baseline_table(max(count, 1024), curve)
        _BASELINE_CACHE[curve] = table
    return table[count]


def forced_rounds(labels: list[int], curve: tuple[float, ...]) -> float:
    """Expected rounds over a labelled token sequence.

    ``labels[i]`` is nonzero for a token the format fixes.  A round always
    emits one target, then up to seven drafts.  A forced position is accepted
    without a drafter draw but still occupies one of the eight packed slots;
    a rejection leaves the rejected position to the next round.
    """
    count = len(labels)
    if count == 0:
        return 0.0
    expected = [0.0] * (count + 1)
    for start in range(count - 1, -1, -1):
        total = 1.0
        probability = 1.0
        emitted = 1
        for draft in range(DRAFT_WIDTH):
            position = start + 1 + draft
            if position >= count:
                break
            if labels[position]:
                emitted += 1
                continue
            accept = acceptance(curve, draft)
            total += probability * (1.0 - accept) * expected[min(count, start + emitted)]
            probability *= accept
            emitted += 1
            if probability == 0.0:
                break
        total += probability * expected[min(count, start + emitted)]
        expected[start] = total
    return expected[0]


# --------------------------------------------------------------------------- #
# Reduction


def _new_subset() -> dict[str, int]:
    return {
        "turns": 0, "tokens": 0, "fixed_tokens": 0, "schema_tokens": 0,
        "free_tokens": 0, "reasoning_tokens": 0, "content_tokens": 0,
        "frame_tokens": 0,
    }


def _new_stats() -> dict[str, Any]:
    return {
        "turns": 0,
        "tokens": 0,
        "fixed_tokens": 0,
        "schema_tokens": 0,
        "free_tokens": 0,
        "reasoning_tokens": 0,
        "content_tokens": 0,
        "frame_tokens": 0,
        "boundary_tokens": 0,
        "call_turns": 0,
        "reasoning_call_turns": 0,
        "calls": 0,
        "frame_failures": 0,
        "first_forced_turns": 0,
        "empty_turns": 0,
        "tool_choices": 0,
        "parameter_choices": 0,
        "tool_alternatives_sum": 0,
        "parameter_alternatives_sum": 0,
        "tool_alternatives_max": 0,
        "parameter_alternatives_max": 0,
        "fixed_runs": 0,
        "fixed_run_tokens": 0,
        "forced_runs": 0,
        "forced_run_tokens": 0,
        "max_fixed_run": 0,
        "max_forced_run": 0,
        "subsets": {},
        "rounds": {},
    }


def _runs(labels: list[int], wanted: int) -> tuple[int, int, int]:
    runs = 0
    tokens = 0
    maximum = 0
    current = 0
    for label in labels:
        hit = label == wanted or (wanted == 1 and label == 2)
        if hit:
            if current == 0:
                runs += 1
            current += 1
            tokens += 1
            maximum = max(maximum, current)
        else:
            current = 0
    return runs, tokens, maximum


def reduce_replies(
    replies: Iterable[tuple[str, list[tuple[str, Any]], dict, list[str]]],
    tokenizer: Any,
    observed: dict[str, dict[str, set[str]]] | None = None,
    with_rounds: bool = True,
) -> dict[str, Any]:
    overall = _new_stats()
    groups: dict[str, dict[str, Any]] = {}
    curve_map = curves()
    low = tuple(curve_map["low"]["values"])
    high = tuple(curve_map["high"]["values"])

    for group, segments, declared, order in replies:
        stats = groups.setdefault(group, _new_stats())
        analysis = analyse_reply(
            segments, tokenizer,
            declared=(declared or None),
            observed=(observed.get(group) if observed else None),
        )
        if analysis.tokens == 0:
            overall["empty_turns"] += 1
            groups.setdefault(group, _new_stats())["empty_turns"] += 1
            continue
        labels = analysis.labels
        subset_name = (
            "reasoning_call" if analysis.reasoning and analysis.calls
            else "call_only" if analysis.calls
            else "text_only")
        for target in (stats, overall):
            target["turns"] += 1
            target["tokens"] += analysis.tokens
            target["fixed_tokens"] += analysis.fixed
            target["schema_tokens"] += analysis.schema
            target["free_tokens"] += analysis.free
            target["reasoning_tokens"] += analysis.reasoning
            target["content_tokens"] += analysis.content
            target["frame_tokens"] += analysis.frame
            target["boundary_tokens"] += analysis.boundary
            target["calls"] += analysis.calls
            target["frame_failures"] += analysis.frame_failures
            if analysis.calls:
                target["call_turns"] += 1
            if analysis.calls and analysis.reasoning:
                target["reasoning_call_turns"] += 1
            if analysis.first_forced:
                target["first_forced_turns"] += 1
            subset = target["subsets"].setdefault(subset_name, _new_subset())
            subset["turns"] += 1
            subset["tokens"] += analysis.tokens
            subset["fixed_tokens"] += analysis.fixed
            subset["schema_tokens"] += analysis.schema
            subset["free_tokens"] += analysis.free
            subset["reasoning_tokens"] += analysis.reasoning
            subset["content_tokens"] += analysis.content
            subset["frame_tokens"] += analysis.frame
            if analysis.tool_alternatives:
                target["tool_choices"] += len(analysis.tool_alternatives)
                target["parameter_choices"] += len(analysis.param_alternatives)
                target["tool_alternatives_sum"] += sum(analysis.tool_alternatives)
                target["parameter_alternatives_sum"] += sum(analysis.param_alternatives)
                target["tool_alternatives_max"] = max(
                    target["tool_alternatives_max"], max(analysis.tool_alternatives))
                target["parameter_alternatives_max"] = max(
                    target["parameter_alternatives_max"], max(analysis.param_alternatives))
            fixed_runs, fixed_tokens, fixed_max = _runs(labels, 2)
            forced_runs, forced_tokens, forced_max = _runs(labels, 1)
            target["fixed_runs"] += fixed_runs
            target["fixed_run_tokens"] += fixed_tokens
            target["forced_runs"] += forced_runs
            target["forced_run_tokens"] += forced_tokens
            target["max_fixed_run"] = max(target["max_fixed_run"], fixed_max)
            target["max_forced_run"] = max(target["max_forced_run"], forced_max)
            if with_rounds and labels:
                entries = target["rounds"].setdefault("low", {})
                entries["baseline"] = entries.get("baseline", 0.0) + baseline_rounds(len(labels), low)
                entries["forced_fixed"] = entries.get("forced_fixed", 0.0) + forced_rounds(
                    [1 if label == 2 else 0 for label in labels], low)
                entries["forced_all"] = entries.get("forced_all", 0.0) + forced_rounds(
                    [1 if label else 0 for label in labels], low)
                entries = target["rounds"].setdefault("high", {})
                entries["baseline"] = entries.get("baseline", 0.0) + baseline_rounds(len(labels), high)
                entries["forced_fixed"] = entries.get("forced_fixed", 0.0) + forced_rounds(
                    [1 if label == 2 else 0 for label in labels], high)
                entries["forced_all"] = entries.get("forced_all", 0.0) + forced_rounds(
                    [1 if label else 0 for label in labels], high)

    document = {
        "schema": REPORT_SCHEMA,
        "curves": curve_map,
        "packed_width": PACKED_WIDTH,
        "draft_width": DRAFT_WIDTH,
        "tokenizer": {
            "name": getattr(tokenizer, "name", "unknown"),
            "vocab_size": getattr(tokenizer, "vocab_size", None),
            "sha256_compressed": getattr(tokenizer, "sha256_compressed", None),
        },
        "overall": overall,
        "groups": groups,
    }
    return document


# --------------------------------------------------------------------------- #
# Report


def _percent(part: int | float, whole: int | float) -> float:
    return 100.0 * part / whole if whole else 0.0


def _shares(stats: dict[str, Any]) -> dict[str, float]:
    tokens = stats.get("tokens", 0)
    return {
        "fixed": _percent(stats.get("fixed_tokens", 0), tokens),
        "schema": _percent(stats.get("schema_tokens", 0), tokens),
        "forced": _percent(
            stats.get("fixed_tokens", 0) + stats.get("schema_tokens", 0), tokens),
        "free": _percent(stats.get("free_tokens", 0), tokens),
    }


def _round_table(stats: dict[str, Any]) -> dict[str, Any]:
    turns = stats.get("turns", 0)
    table: dict[str, Any] = {}
    for curve, entries in (stats.get("rounds") or {}).items():
        base = entries.get("baseline", 0.0)
        row: dict[str, Any] = {"baseline_rounds": base,
                               "baseline_rounds_per_turn": base / turns if turns else 0.0}
        for name in ("forced_fixed", "forced_all"):
            if name not in entries:
                continue
            value = entries[name]
            row[name + "_rounds"] = value
            row[name + "_rounds_per_turn"] = value / turns if turns else 0.0
            row[name + "_saving_percent"] = _percent(base - value, base)
        table[curve] = row
    return table


def render(document: dict[str, Any]) -> str:
    overall = document["overall"]
    shares = _shares(overall)
    lines = [
        "forced-drafts: %d turns, %d tokens" % (overall["turns"], overall["tokens"]),
        "  fixed   %10d  %6.2f%%" % (overall["fixed_tokens"], shares["fixed"]),
        "  schema  %10d  %6.2f%%" % (overall["schema_tokens"], shares["schema"]),
        "  forced  %10d  %6.2f%%  (fixed + schema)" % (
            overall["fixed_tokens"] + overall["schema_tokens"], shares["forced"]),
        "  free    %10d  %6.2f%%" % (overall["free_tokens"], shares["free"]),
        "  reasoning %8d  content %8d  frame %8d  boundary %8d" % (
            overall["reasoning_tokens"], overall["content_tokens"],
            overall["frame_tokens"], overall["boundary_tokens"]),
        "  calls %d in %d call turns; reasoning-then-call %d turns" % (
            overall["calls"], overall["call_turns"],
            overall["reasoning_call_turns"]),
        "  empty replies skipped: %d" % overall["empty_turns"],
        "  first token forced: %d turns (%.2f%%)" % (
            overall["first_forced_turns"],
            _percent(overall["first_forced_turns"], overall["turns"])),
        "  fixed runs %d (max %d); forced runs %d (max %d)" % (
            overall["fixed_runs"], overall["max_fixed_run"],
            overall["forced_runs"], overall["max_forced_run"]),
        "  schema choices: %d tool points, %d parameter points; "
        "alternatives mean %.1f / %.1f, max %d / %d" % (
            overall["tool_choices"], overall["parameter_choices"],
            (overall["tool_alternatives_sum"] / overall["tool_choices"]
             if overall["tool_choices"] else 0.0),
            (overall["parameter_alternatives_sum"] / overall["parameter_choices"]
             if overall["parameter_choices"] else 0.0),
            overall["tool_alternatives_max"], overall["parameter_alternatives_max"]),
    ]
    for name in ("reasoning_call", "call_only", "text_only"):
        subset = overall.get("subsets", {}).get(name)
        if not subset:
            continue
        share = _shares(subset)
        lines.append(
            "  %s: %d turns, %d tokens, fixed %.2f%%, forced %.2f%%" % (
                name, subset["turns"], subset["tokens"],
                share["fixed"], share["forced"]))
    for curve, row in _round_table(overall).items():
        source = document["curves"][curve]
        lines.append(
            "rounds %s (%s): baseline %.1f (%.2f/turn); forced-fixed %.1f "
            "(-%.1f%%); forced-all %.1f (-%.1f%%)" % (
                curve, source["name"], row["baseline_rounds"],
                row["baseline_rounds_per_turn"], row["forced_fixed_rounds"],
                row["forced_fixed_saving_percent"], row["forced_all_rounds"],
                row["forced_all_saving_percent"]))
    lines.append("by cell prefix:")
    lines.append("  %-28s %8s %12s %7s %7s" % ("cell", "turns", "tokens", "fixed%", "forced%"))
    for name, stats in sorted(document["groups"].items(),
                              key=lambda item: -item[1]["tokens"]):
        row = _shares(stats)
        lines.append("  %-28s %8d %12d %6.2f%% %6.2f%%" % (
            name[:28], stats["turns"], stats["tokens"], row["fixed"], row["forced"]))
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI


def _paths(values: list[str]) -> list[Path]:
    if not values:
        return []
    paths = []
    for value in values:
        # A directory may hold many files; expand the globs the shell did not.
        for item in glob.glob(value):
            paths.append(Path(item))
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--events", action="append", default=[],
                        help="agent-cell event JSONL file or directory")
    parser.add_argument("--traces", action="append", default=[],
                        help="ember-agent-replay trace file or directory")
    parser.add_argument("--captures", action="append", default=[],
                        help="live ember-agent-replay capture file or directory")
    parser.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER),
                        help="package tokenizer.json.zst")
    parser.add_argument("--bytes", action="store_true",
                        help="one token per character (structural; not package counts)")
    parser.add_argument("--no-rounds", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    event_paths = _paths(args.events)
    trace_paths = _paths(args.traces)
    capture_paths = _paths(args.captures)
    if not (event_paths or trace_paths or capture_paths):
        print("forced.py: no input; pass --events, --traces or --captures",
              file=sys.stderr)
        return 2
    if args.bytes:
        tokenizer: Any = ByteTokenizer()
    else:
        path = Path(args.tokenizer)
        if not path.is_file():
            print("forced.py: tokenizer is not a file: %s" % path, file=sys.stderr)
            return 2
        tokenizer = PackageTokenizer(path)

    replies: list[tuple[str, list[tuple[str, Any]], dict, list[str]]] = []
    inputs = {"event_files": 0, "trace_files": 0, "capture_files": 0}
    usage = {"output_tokens": 0, "reasoning_tokens": 0}
    try:
        files = event_files(event_paths)
        observed = observed_event_maps(files) if files else {}
        inputs["event_files"] = len(files)
        for path in files:
            for message in iter_event_messages(path):
                reported = message.get("usage")
                if isinstance(reported, dict):
                    usage["output_tokens"] += int(reported.get("output") or 0)
                    usage["reasoning_tokens"] += int(reported.get("reasoningTokens") or 0)
                replies.append((event_cell(path), event_segments(message), {}, []))
        for root in trace_paths:
            inputs["trace_files"] += 1
            replies.extend(iter_trace_replies(root))
        for root in capture_paths:
            inputs["capture_files"] += len(capture_files(root))
            replies.extend(iter_capture_replies(root))
    except InputError as error:
        print("forced.py: %s" % error, file=sys.stderr)
        return 2

    document = reduce_replies(
        replies, tokenizer,
        observed=observed if event_paths else None,
        with_rounds=not args.no_rounds)
    document["inputs"] = inputs
    document["usage"] = usage
    document["method"] = {
        "reply": "assistant message_end (events) or the assistant slot the "
                 "next trace/capture carries",
        "frame": "canonical DSML frame reconstructed from the recorded call; "
                 "tokens wholly inside a literal span are fixed, wholly inside "
                 "a tool/parameter name or string-value span are schema, the "
                 "rest free",
        "rounds": "packed width 8 per lane (one target + 7 drafts); forced "
                  "positions accepted without a draft; low/high cumulative "
                  "survival curves in `curves`",
    }
    if args.json:
        print(json.dumps(document, indent=2, sort_keys=True))
    else:
        print(render(document))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
