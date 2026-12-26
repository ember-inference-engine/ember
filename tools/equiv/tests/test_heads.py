#!/usr/bin/env python3
"""Unit tests for tools/equiv/heads.py (a fake runner, no Rust build)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEADS = HERE.parent / "heads.py"
COMPARE = HERE.parent / "compare.py"

FAKE = """#!/bin/sh
# usage: fake.sh REV --requests PATH --out FILE ...
rev=$1
shift
out=
while [ $# -gt 0 ]; do
    case $1 in
    --out) out=$2; shift 2 ;;
    *) shift ;;
    esac
done
printf '{"scope":"boot","stage":"package","fields":{"who":"%s"}}\\n' "$DIGESTS" >"$out"
printf 'DIGEST commit=%s lines=1 sha256=%s\\n' "$rev" \
    "$(sha256sum "$out" | cut -d' ' -f1)"
"""


class HeadsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.requests = self.root / "requests.json"
        self.requests.write_text("{}", encoding="utf-8")

    def runner(self, digest: str) -> Path:
        path = self.root / f"runner-{digest}.sh"
        path.write_text(FAKE.replace("$DIGESTS", digest), encoding="utf-8")
        path.chmod(0o755)
        return path

    def run_heads(self, runner: Path, heads: list[str]):
        return subprocess.run(
            [
                sys.executable,
                str(HEADS),
                "--base",
                "base",
                "--requests",
                str(self.requests),
                "--manifest",
                "fixtures/gb202-manifest.bin",
                "--runner",
                str(runner),
                "--compare",
                str(COMPARE),
                *heads,
            ],
            capture_output=True,
            text=True,
            cwd=HERE.parent.parent,
            env={**os.environ, "EMBER_EQUIV_SCRATCH": str(self.root)},
        )

    def test_all_identical_heads(self):
        proc = self.run_heads(self.runner("same"), ["h1", "h2", "h3"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("IDENTICAL h1", proc.stdout)
        self.assertIn("IDENTICAL h3", proc.stdout)
        self.assertIn("IDENTICAL 3 heads against base", proc.stdout)

    def test_stops_at_first_differing_head(self):
        same = self.runner("same")
        # One runner that writes a digest keyed by the rev: the base and h1
        # share a value, h2 does not.
        mixed = self.root / "mixed.sh"
        mixed.write_text(
            """#!/bin/sh
rev=$1
shift
out=
while [ $# -gt 0 ]; do
    case $1 in
    --out) out=$2; shift 2 ;;
    *) shift ;;
    esac
done
who=$(if [ "$rev" = h2 ]; then echo other; else echo same; fi)
printf '{"scope":"boot","stage":"package","fields":{"who":"%s"}}\\n' "$who" >"$out"
printf 'DIGEST commit=%s lines=1 sha256=%s\\n' "$rev" \
    "$(sha256sum "$out" | cut -d' ' -f1)"
""",
            encoding="utf-8",
        )
        mixed.chmod(0o755)
        proc = self.run_heads(mixed, ["h1", "h2", "h3"])
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("IDENTICAL h1", proc.stdout)
        self.assertIn("DIFFER h2", proc.stdout)
        self.assertIn("FIRST DIFFERING HEAD h2", proc.stdout)
        self.assertNotIn("h3", proc.stdout)

    def test_full_capture_default_has_no_sample_flag(self):
        proc = self.run_heads(self.runner("same"), ["h1"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("--sample", proc.stdout)


if __name__ == "__main__":
    unittest.main()
