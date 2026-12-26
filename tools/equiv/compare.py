#!/usr/bin/env python3
"""compare.py — compare two equivalence digests.

Usage:
    tools/equiv/compare.py A.jsonl B.jsonl [--json]

Exit codes: 0 IDENTICAL, 1 the first difference, 2 usage or a malformed digest.

The digest is JSON Lines; every line is one `(scope, request, stage)` row whose
`fields` object holds hashes. A `boot/rank` row is keyed by its `fields.rank`,
so a multi-rank digest is compared rank by rank. Comparison is exact on every
field. The first
difference is reported with the request, stage and field name, plus both values
(hashes, so nothing secret is printed). A line missing on either side is a
difference at field `line`. The files' own SHA-256 values must also match: when
the parsed rows are equal but the bytes differ (a blank line, a different
encoding), the file is a difference at `scope=file`, `stage=raw`, `field=sha256`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

class DigestError(Exception):
    pass


def load(path: Path) -> tuple[dict[tuple[str, str, str], dict], str, int]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    rows: dict[tuple[str, str, str], dict] = {}
    lines = 0
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        lines += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise DigestError(f"{path}:{number}: {error}") from error
        scope = row.get("scope")
        stage = row.get("stage")
        if not isinstance(scope, str) or not isinstance(stage, str):
            raise DigestError(f"{path}:{number}: a line needs string scope and stage")
        request = row.get("request")
        key = (scope, "" if request is None else str(request), stage)
        # A multi-rank package writes one boot/rank row per rank; key each by
        # its rank so every rank is compared instead of refusing the digest.
        if stage == "rank" and isinstance(row.get("fields"), dict) and "rank" in row["fields"]:
            key = (scope, key[1], f"rank#{row['fields']['rank']}")
        if key in rows:
            raise DigestError(
                f"{path}:{number}: duplicate row {key[0]}/{key[1]}/{key[2]}"
            )
        fields = row.get("fields")
        if not isinstance(fields, dict):
            raise DigestError(f"{path}:{number}: fields must be an object")
        rows[key] = fields
    if not rows:
        raise DigestError(f"{path}: empty digest")
    return rows, digest, lines


def all_differences(
    left: dict[tuple[str, str, str], dict],
    right: dict[tuple[str, str, str], dict],
) -> list[dict]:
    """Every differing row/field, ordered by scope, request, stage, field.

    The default verdict still reports the first; `--all` exists so a planted
    change to one input can name the stage it reaches even when an earlier
    stage (the package sha) differs too.
    """
    differences: list[dict] = []
    keys = sorted(set(left) | set(right), key=lambda key: (key[0], key[1], key[2]))
    for key in keys:
        if key not in left or key not in right:
            differences.append(
                {
                    "scope": key[0],
                    "request": key[1] or None,
                    "stage": key[2],
                    "field": "line",
                    "left": "missing" if key not in left else "present",
                    "right": "missing" if key not in right else "present",
                }
            )
            continue
        lfields, rfields = left[key], right[key]
        for name in sorted(set(lfields) | set(rfields)):
            if name not in lfields or name not in rfields:
                differences.append(
                    {
                        "scope": key[0],
                        "request": key[1] or None,
                        "stage": key[2],
                        "field": name,
                        "left": lfields.get(name, "<absent>"),
                        "right": rfields.get(name, "<absent>"),
                    }
                )
            elif lfields[name] != rfields[name]:
                differences.append(
                    {
                        "scope": key[0],
                        "request": key[1] or None,
                        "stage": key[2],
                        "field": name,
                        "left": lfields[name],
                        "right": rfields[name],
                    }
                )
    return differences


def first_difference(
    left: dict[tuple[str, str, str], dict],
    right: dict[tuple[str, str, str], dict],
) -> dict | None:
    differences = all_differences(left, right)
    return differences[0] if differences else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--json", action="store_true", help="print one JSON verdict")
    parser.add_argument(
        "--all",
        action="store_true",
        help="print every difference, not only the first",
    )
    args = parser.parse_args(argv)

    try:
        left, left_digest, left_lines = load(args.left)
        right, right_digest, right_lines = load(args.right)
    except (OSError, DigestError) as error:
        print(f"compare: {error}", file=sys.stderr)
        return 2

    differences = all_differences(left, right)
    if not differences and left_digest != right_digest:
        # The rows parsed equal but the files are not the same bytes. The
        # digest is the release claim, so a byte difference is never IDENTICAL.
        differences = [
            {
                "scope": "file",
                "request": None,
                "stage": "raw",
                "field": "sha256",
                "left": left_digest,
                "right": right_digest,
            }
        ]
    difference = differences[0] if differences else None
    verdict = {
        "verdict": "IDENTICAL" if difference is None else "DIFFER",
        "left": {"path": str(args.left), "sha256": left_digest, "lines": left_lines},
        "right": {"path": str(args.right), "sha256": right_digest, "lines": right_lines},
        "first_difference": difference,
    }
    if args.all:
        verdict["differences"] = differences
    if args.json:
        print(json.dumps(verdict, sort_keys=True))
    elif difference is None:
        print(
            f"IDENTICAL {left_digest} ({left_lines} lines) == "
            f"{right_digest} ({right_lines} lines)"
        )
    else:
        reported = differences if args.all else [difference]
        for item in reported:
            print(
                "DIFFER request={request} stage={stage} field={field}".format(
                    request=item["request"] or "-",
                    stage=item["stage"],
                    field=item["field"],
                )
            )
            if item["stage"] == "raw" and item["field"] == "sha256":
                print(f"  left  sha256: {item['left']}")
                print(f"  right sha256: {item['right']}")
            else:
                print(f"  left  ({left_digest}): {item['left']}")
                print(f"  right ({right_digest}): {item['right']}")
        if left_digest != right_digest and difference["field"] != "sha256":
            print(
                f"  digests differ: {left_digest[:16]}… != {right_digest[:16]}…",
                file=sys.stderr,
            )
    return 0 if difference is None else 1


if __name__ == "__main__":
    sys.exit(main())
