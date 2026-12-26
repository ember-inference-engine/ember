#!/usr/bin/env python3
"""Reduce Ember request logs to failed tool turns and what the session did next.

The question this answers is not "how many frames were malformed" (that is
``census.py``) but "did the turn end the agent's session". For every request
whose ``error_class`` is a native tool class, the reducer asks whether it was
the last request of its session tag:

* ended - the session has no later request. The report names its turn count and
  run time, which is how long the agent had been working before one failed
  turn stopped it (the 06:33Z arch run: one reply, then nothing).
* continued - the session's next request. The report gives the gap and whether
  the next prompt had the same token length as the failed one (a retry of the
  same turn rather than a longer conversation).

The reverse view covers the same failure that leaves no error class: a short
session (fewer than three requests) that ends with ``finish_reason: stop`` and
no tool call although the request declared tools, and whose assistant content
carried a frame opener. That marker test needs ``frame_markers`` from
``ember-request-log/2``; a ``/1`` row is reported as unrecorded rather than
counted as zero.

    python3 tools/tool-frame/sessions.py \\
        --request-log e0b9f739=/srv/ember/requests.jsonl

A session tag is ``<cell>/<session>`` (``docs/997`` §8); the cell prefix before
the slash groups the by-cell table. A row without a session cannot be placed in
a session and is counted as unattributed. Exit 0 for a report (even with
failures), 2 for usage or a malformed record.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

LOG_SCHEMAS = ("ember-request-log/2", "ember-request-log/1")
REPORT_SCHEMA = "tool-frame-sessions/1"

#: The request log's tool-frame classes. Every one is a failed tool turn: the
#: frame or the call in it was the model's mistake, whatever the status.
#: `tool_frame_undeclared_as_text` is the undeclared-frame change's name for
#: the same event; a `/2` log may carry either spelling.
NATIVE = (
    "native_tool_parse",
    "native_tool_incomplete",
    "native_tool_frame_malformed",
    "native_tool_undeclared",
    "native_tool_malformed",
    "native_tool_capped",
    "native_tool_stopped_incomplete",
    "tool_frame_undeclared_as_text",
)

SHORT_SESSION = 3


class InputError(Exception):
    pass


def parse_label(value):
    """``[LABEL=]PATH``: the log carries no build identity, so the caller does."""
    if "=" in value:
        label, path = value.split("=", 1)
        if not label:
            raise InputError("request log needs a label before '=': %s" % value)
        return label, Path(path)
    return "unknown", Path(value)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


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
            if not isinstance(row, dict):
                raise InputError("%s:%d: not a JSON object" % (path, number))
            if row.get("schema") not in LOG_SCHEMAS:
                raise InputError(
                    "%s:%d: schema is not one of %s"
                    % (path, number, ", ".join(LOG_SCHEMAS)))
            for key in ("ts_ms", "prompt_tokens", "tool_calls"):
                if not _is_int(row.get(key)):
                    raise InputError("%s:%d: %s is not an integer" % (path, number, key))
            for key in ("tools_declared", "frame_markers"):
                value = row.get(key)
                if value is not None and not _is_int(value):
                    raise InputError("%s:%d: %s is not an integer" % (path, number, key))
            if not isinstance(row.get("finish_reason"), str):
                raise InputError("%s:%d: finish_reason is not a string" % (path, number))
            error_class = row.get("error_class")
            if error_class is not None and not isinstance(error_class, str):
                raise InputError("%s:%d: error_class is not a string or null"
                                 % (path, number))
            bundle = row.get("failure_bundle")
            if bundle is not None and not isinstance(bundle, str):
                raise InputError("%s:%d: failure_bundle is not a string or null"
                                 % (path, number))
            rows.append((label, row))
    return rows


def day_of(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def cell_of(session):
    if session is None:
        return "unattributed"
    return session.split("/", 1)[0] if "/" in session else "unprefixed"


def is_failed(row):
    return row.get("error_class") in NATIVE


def median(values):
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def reduce_sessions(logs):
    """One line per failed tool turn, grouped by session tag, then aggregates."""
    sessions = defaultdict(list)
    unattributed = []
    tool_turns = 0
    failed_turns = 0
    for order, (label, row) in enumerate(logs):
        if row.get("tools_declared"):
            tool_turns += 1
        if is_failed(row):
            failed_turns += 1
        session = row.get("session")
        if not isinstance(session, str) or not session:
            if is_failed(row):
                unattributed.append((label, row))
            continue
        sessions[(label, row.get("host"), session)].append((order, row))

    ended_sessions = []
    continued = []
    by_day = defaultdict(Counter)
    by_cell = defaultdict(Counter)
    reverse = []
    reverse_unrecorded = 0
    for (label, _host, session), turns in sessions.items():
        turns.sort(key=lambda item: (item[1]["ts_ms"], item[0]))
        rows = [row for _, row in turns]
        cell = cell_of(session)
        for index, row in enumerate(rows):
            if not is_failed(row):
                continue
            day = day_of(row["ts_ms"])
            by_day[day]["failed_turns"] += 1
            by_cell[(label, cell)]["failed_turns"] += 1
            if index + 1 == len(rows):
                by_day[day]["ended"] += 1
                by_cell[(label, cell)]["ended"] += 1
                ended_sessions.append({
                    "label": label,
                    "cell": cell,
                    "session": session,
                    "request_id": row.get("request_id"),
                    "class": row.get("error_class"),
                    "turns": len(rows),
                    "duration_ms": row["ts_ms"] - rows[0]["ts_ms"],
                    "failure_bundle": row.get("failure_bundle"),
                    "frame_outcome": row.get("frame_outcome"),
                })
            else:
                following = rows[index + 1]
                gap = following["ts_ms"] - row["ts_ms"]
                same_prompt = following["prompt_tokens"] == row["prompt_tokens"]
                by_day[day]["continued"] += 1
                by_cell[(label, cell)]["continued"] += 1
                by_day[day]["retried_same_prompt"] += int(same_prompt)
                by_cell[(label, cell)]["retried_same_prompt"] += int(same_prompt)
                continued.append({
                    "label": label,
                    "cell": cell,
                    "session": session,
                    "request_id": row.get("request_id"),
                    "class": row.get("error_class"),
                    "gap_ms": gap,
                    "next_prompt_tokens": following["prompt_tokens"],
                    "prompt_delta": following["prompt_tokens"] - row["prompt_tokens"],
                    "retried_same_prompt": same_prompt,
                    "next_class": following.get("error_class"),
                    "next_bundle": following.get("failure_bundle"),
                })
        last = rows[-1]
        declares_tools = bool(last.get("tools_declared"))
        markers = last.get("frame_markers")
        if (
            len(rows) < SHORT_SESSION
            and last.get("error_class") is None
            and last.get("finish_reason") == "stop"
            and last.get("tool_calls", 0) == 0
            and declares_tools
        ):
            if markers is None:
                reverse_unrecorded += 1
            elif markers > 0:
                reverse.append({
                    "label": label,
                    "cell": cell,
                    "session": session,
                    "request_id": last.get("request_id"),
                    "turns": len(rows),
                    "frame_markers": markers,
                    "error_class": last.get("error_class"),
                })

    gaps = [entry["gap_ms"] for entry in continued]
    deltas = [entry["prompt_delta"] for entry in continued]
    retried = sum(1 for entry in continued if entry["retried_same_prompt"])
    return {
        "schema": REPORT_SCHEMA,
        "rows": len(logs),
        "schema2_rows": sum(1 for _, row in logs
                            if row.get("schema") == "ember-request-log/2"),
        "tool_turns": tool_turns,
        "failed_turns": failed_turns,
        "unattributed_failures": len(unattributed),
        "sessions_ended": len(ended_sessions),
        "sessions_continued": len(continued),
        "retried_same_prompt": retried,
        "continued_next_gap_ms_p50": median(gaps),
        "continued_prompt_delta_p50": median(deltas),
        "by_day": {
            day: dict(counts) for day, counts in sorted(by_day.items())
        },
        "by_cell": [
            {
                "label": label,
                "cell": cell,
                "failed_turns": counts["failed_turns"],
                "ended": counts["ended"],
                "continued": counts["continued"],
                "retried_same_prompt": counts["retried_same_prompt"],
            }
            for (label, cell), counts in sorted(by_cell.items())
        ],
        "ended_sessions": sorted(
            ended_sessions,
            key=lambda entry: (entry["label"], entry["session"], entry["request_id"] or ""),
        ),
        "continued": continued,
        "reverse": {
            "sessions": reverse,
            "sessions_total": len(reverse),
            "unrecorded": reverse_unrecorded,
        },
        "needs": {
            "reverse_view_frame_marker":
                "frame_markers (ember-request-log/2); a /1 row is unrecorded",
            "bundle_join":
                "failure_bundle on the log row and source.request_id in the "
                "bundle (ember-request-log/2 bundles)",
        },
    }


def _cell(value, digits=1):
    return "-" if value is None else ("%.*f" % (digits, value))


def render(document):
    lines = []
    lines.append(
        "request log: %d rows (%d schema 2), %d tool turns, %d failed tool turns"
        % (document["rows"], document["schema2_rows"],
           document["tool_turns"], document["failed_turns"]))
    lines.append(
        "sessions ended by one failed turn: %d; continued: %d "
        "(retry of the same prompt length: %d; next gap p50 %s ms)"
        % (document["sessions_ended"], document["sessions_continued"],
           document["retried_same_prompt"],
           _cell(document["continued_next_gap_ms_p50"], 0)))
    if document["unattributed_failures"]:
        lines.append(
            "failed turns with no session tag (unattributed): %d"
            % document["unattributed_failures"])
    lines.append("by day:")
    lines.append("  %-10s %7s %7s %9s %9s" % (
        "day", "failed", "ended", "continued", "retry"))
    for day, counts in document["by_day"].items():
        lines.append("  %-10s %7d %7d %9d %9d" % (
            day, counts.get("failed_turns", 0), counts.get("ended", 0),
            counts.get("continued", 0), counts.get("retried_same_prompt", 0)))
    lines.append("by cell prefix:")
    lines.append("  %-24s %7s %7s %9s" % ("cell", "failed", "ended", "continued"))
    for row in document["by_cell"]:
        lines.append("  %-24s %7d %7d %9d" % (
            ("%s/%s" % (row["label"], row["cell"]))[:24],
            row["failed_turns"], row["ended"], row["continued"]))
    if document["ended_sessions"]:
        lines.append("sessions that ended on a failed tool turn:")
        for entry in document["ended_sessions"]:
            lines.append(
                "  %-40s turns %-3d run %8d ms  %-30s bundle %s"
                % (entry["session"][:40], entry["turns"], entry["duration_ms"],
                   entry["class"], entry["failure_bundle"] or "-"))
    reverse = document["reverse"]
    lines.append(
        "reverse view (fewer than %d requests, stop, no call, tools declared, "
        "frame marker): %d sessions"
        % (SHORT_SESSION, reverse["sessions_total"]))
    for entry in reverse["sessions"]:
        lines.append("  %-40s turns %-2d markers %d"
                     % (entry["session"][:40], entry["turns"],
                        entry["frame_markers"]))
    if reverse["unrecorded"]:
        lines.append(
            "  unrecorded: %d sessions whose log row has no frame_markers "
            "(ember-request-log/1)" % reverse["unrecorded"])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--request-log", action="append", default=[],
                        metavar="[LABEL=]PATH",
                        help="ember-request-log/2 (or /1) JSONL")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        logs = []
        for value in args.request_log:
            label, path = parse_label(value)
            logs.extend(read_log(label, path))
        if not logs:
            raise InputError("nothing to reduce: name --request-log")
        document = reduce_sessions(logs)
    except InputError as error:
        print("tool-frame-sessions: %s" % error, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(document, indent=2, sort_keys=True))
    else:
        print(render(document))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
