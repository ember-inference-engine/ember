#!/usr/bin/env python3
"""coverage.py — measure the decision branches a digest fixture takes.

The digester writes one ledger per run (`EMBER_EQUIV_COVERAGE`, or
`run.sh --coverage FILE`): every branch id it reached, plus the case that
reached it. This tool turns those ledgers into the two numbers the fixture
claim needs:

* **coverage** — branch ids reached over branch ids the digester declares. The
  universe is read from `hit("...")` calls in `digest.rs` and
  `digest_parser.rs`, so a decision added without a marker cannot silently
  inflate the denominator, and a planted marker with no fixture fails.
* **minimality** — `--minimize` greedily selects the request cases whose hits
  cover the most of the required universe (boot and parser-corpus cases are
  always present). The fixture is the selected cases, not a file count.

`--exempt FILE` subtracts the branches a valid package cannot reach (a bare
manifest, an unauthenticated payload, a refused package asset), one id per line
with a reason; `--universe FILE` restricts the denominator to an explicit list.
The gate uses the exempt list, so a new marker is required unless it is named
there.

Usage:

    tools/equiv/coverage.py --report p2.json \
        --exempt tools/equiv/not-in-gate.tsv --check
    tools/equiv/coverage.py --report p2.json --minimize

Exit: 0 covered, 1 a required branch is missing, 2 usage or a malformed ledger.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = [HERE / "digest.rs", HERE / "digest_parser.rs"]
FORMAT = "ember-equiv-coverage/1"
STRING = re.compile(r'"((?:[^"\\]|\\.)*)"')


class LedgerError(Exception):
    pass


def branch_ids(source: str) -> set[str]:
    """Every string literal inside a `hit(...)` call, conditionals included."""
    ids: set[str] = set()
    at = 0
    while True:
        start = source.find("hit(", at)
        if start < 0:
            return ids
        index = start + len("hit(")
        depth = 1
        quote = False
        escaped = False
        while index < len(source) and depth > 0:
            char = source[index]
            if quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quote = False
            elif char == '"':
                quote = True
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
            index += 1
        for literal in STRING.findall(source[start:index]):
            if literal.startswith(("gate/", "boot.", "request.", "parser.", "requests.", "sample.")):
                ids.add(literal)
        at = index
    assert ids, "the digester declares no branch markers"


def universe(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    ids = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if line:
            ids.add(line)
    return ids


def load(paths: list[Path]) -> tuple[set[str], dict[str, set[str]]]:
    branches: set[str] = set()
    cases: dict[str, set[str]] = {}
    for path in paths:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise LedgerError(f"{path}: {error}") from error
        if document.get("format") != FORMAT:
            raise LedgerError(f"{path}: not a {FORMAT} ledger")
        for branch in document.get("branches") or []:
            if not isinstance(branch, str):
                raise LedgerError(f"{path}: a branch id is not a string")
            branches.add(branch)
        for case, hits in (document.get("cases") or {}).items():
            if not isinstance(hits, list):
                raise LedgerError(f"{path}: case {case!r} is not a list")
            cases.setdefault(case, set()).update(hits)
    if not branches:
        raise LedgerError("the ledgers name no branch")
    return branches, cases


def minimize(required: set[str], cases: dict[str, set[str]]) -> list[str]:
    """Greedy set cover over request cases; boot and parser rows are fixed."""
    fixed: set[str] = set()
    choices: dict[str, set[str]] = {}
    for case, hits in cases.items():
        if case == "boot" or case.startswith("parser:"):
            fixed |= hits & required
        else:
            choices[case] = hits & required
    chosen: list[str] = []
    pending = required - fixed
    while pending:
        best = max(
            choices,
            key=lambda case: (len(choices[case] & pending), case),
            default=None,
        )
        if best is None or not (choices[best] & pending):
            break
        chosen.append(best)
        pending -= choices[best]
    return sorted(chosen)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument("--source", type=Path, action="append")
    parser.add_argument("--universe", type=Path)
    parser.add_argument(
        "--exempt",
        type=Path,
        help="branch ids the gate fixture cannot take, one per line with a reason",
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--minimize", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    sources = args.source or SOURCES
    declared: set[str] = set()
    for source in sources:
        declared |= branch_ids(source.read_text(encoding="utf-8"))
    required = set(declared) if args.universe is None else universe(args.universe)
    exempt = universe(args.exempt) if args.exempt else set()
    unknown = (required | exempt) - declared
    if unknown:
        raise LedgerError(f"universe names {len(unknown)} undeclared branch(es): {sorted(unknown)}")
    required -= exempt
    if not required:
        raise LedgerError("the required branch set is empty")

    hit, cases = load(args.report)
    missing = required - hit
    selected = minimize(required, cases) if args.minimize else []
    summary = {
        "declared": len(declared),
        "required": len(required),
        "hit": len(required & hit),
        "coverage": round(100.0 * len(required & hit) / len(required), 1) if required else 100.0,
        "missing": sorted(missing),
        "minimal_cases": selected,
        "cases": sorted(cases),
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            f"BRANCH COVERAGE {summary['hit']}/{summary['required']} "
            f"({summary['coverage']:.1f}%); declared {summary['declared']}"
        )
        for name in sorted(missing):
            print(f"MISSING {name}")
        if selected:
            print("MINIMAL CASES " + " ".join(selected))
    if args.check and missing:
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except LedgerError as error:
        print(f"coverage.py: {error}", file=sys.stderr)
        sys.exit(2)
