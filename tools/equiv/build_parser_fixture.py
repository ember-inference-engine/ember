#!/usr/bin/env python3
"""Freeze the parser corpus the equivalence digest runs.

The 258-row corpus lives in `tools/toolcall-conformance/expected-events.json`
with its request bodies in `toolcall-corpus.json`; the builder's 25
content-free skeletons live in `crates/ember-core/tests/tool_frame_skeletons.txt`.
Those files are part of the corpus's own PRs, not of every commit the digest is
run against: an older base checked out by `tools/equiv/run.sh` may predate
`tools/tool-frame`.  The digest reads this frozen copy from
`tools/equiv/fixtures/` instead, and this generator proves the copy still
matches the sources.

`--check` exits 1 when the frozen copy is stale.  CI runs it before the digest
so the harness cannot silently drift from the corpus it claims to cover.

Usage:

    python3 tools/equiv/build_parser_fixture.py
    python3 tools/equiv/build_parser_fixture.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
EXPECTED = os.path.join(REPO, "tools", "toolcall-conformance", "expected-events.json")
CORPUS = os.path.join(REPO, "tools", "toolcall-conformance", "toolcall-corpus.json")
SKELETONS = os.path.join(REPO, "crates", "ember-core", "tests", "tool_frame_skeletons.txt")
SKELETONS_FIXTURE = os.path.join(HERE, "fixtures", "tool-frame-skeletons.txt")
OUT = os.path.join(HERE, "fixtures", "parser-corpus.json")


def skeleton_sections(path: str) -> list[dict]:
    sections: list[dict] = []
    current = None
    for line in open(path, encoding="utf-8"):
        if line.startswith("### "):
            if current is not None:
                sections.append(current)
            ident = line[4:].split()[0]
            current = {"id": int(ident), "text": ""}
        elif current is not None:
            current["text"] += line
    if current is not None:
        sections.append(current)
    return sections


def build() -> dict:
    expected = json.load(open(EXPECTED, encoding="utf-8"))
    corpus = json.load(open(CORPUS, encoding="utf-8"))
    cases = {case["id"]: case for case in corpus["cases"]}
    rows = []
    for row in expected["rows"]:
        case = cases[row["case_id"]]
        request = case.get("request") or {}
        tools = [
            tool.get("function", {}).get("name")
            for tool in (request.get("tools") or [])
            if isinstance(tool, dict)
        ]
        rows.append(
            {
                "id": row["id"],
                "family": row["family"],
                "text": (row.get("fixture") or {}).get("text", ""),
                "declared_tools": [name for name in tools if name],
                "selected_tool": request.get("tool_choice", {}).get("function", {}).get("name")
                if isinstance(request.get("tool_choice"), dict)
                else None,
                "require_call": request.get("tool_choice") == "required"
                or isinstance(request.get("tool_choice"), dict),
                "allow_parallel": request.get("parallel_tool_calls", True),
                "stop": [s for s in request.get("stop", []) if isinstance(s, str)],
            }
        )
    skeleton_source = SKELETONS if os.path.exists(SKELETONS) else SKELETONS_FIXTURE
    skeletons = skeleton_sections(skeleton_source)
    return {
        "provenance": (
            "Frozen copy for tools/equiv: the 258-row toolcall-conformance corpus "
            "plus the builder's 25 tool-frame skeletons. Facts only; no model text "
            "is generated here."
        ),
        "sources": {
            "expected_events_sha256": hashlib.sha256(open(EXPECTED, "rb").read()).hexdigest(),
            "toolcall_corpus_sha256": hashlib.sha256(open(CORPUS, "rb").read()).hexdigest(),
            "skeletons_sha256": hashlib.sha256(
                open(skeleton_source, "rb").read()
            ).hexdigest(),
        },
        "rows": rows,
        "skeletons": skeletons,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    document = build()
    encoded = json.dumps(document, indent=1, sort_keys=True).encode() + b"\n"
    if args.check:
        try:
            current = open(OUT, "rb").read()
        except FileNotFoundError:
            print(f"missing {OUT}", file=sys.stderr)
            return 1
        if current != encoded:
            print(
                f"{os.path.relpath(OUT, REPO)} is stale; "
                "run python3 tools/equiv/build_parser_fixture.py",
                file=sys.stderr,
            )
            return 1
        print(
            f"parser corpus frozen: {len(document['rows'])} rows, "
            f"{len(document['skeletons'])} skeletons"
        )
        return 0
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as handle:
        handle.write(encoded)
    print(
        f"wrote {os.path.relpath(OUT, REPO)}: {len(document['rows'])} rows, "
        f"{len(document['skeletons'])} skeletons, {len(encoded)} B"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
