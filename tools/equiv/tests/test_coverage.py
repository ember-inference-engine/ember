#!/usr/bin/env python3
"""Unit tests for tools/equiv/coverage.py."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
COVERAGE = HERE.parent / "coverage.py"


def load():
    spec = importlib.util.spec_from_file_location("equiv_coverage", COVERAGE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


coverage = load()


class CoverageTests(unittest.TestCase):
    def source(self, text: str) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "digest.rs"
        path.write_text(text, encoding="utf-8")
        return path

    def ledger(self, document: dict) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "ledger.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def test_branch_ids_reads_conditionals_and_ignores_other_strings(self):
        source = self.source(
            'fn f() { hit("boot.a"); hit(if x { "boot.b" } else { "boot.c" }); '
            'let _ = "not-a-branch"; }'
        )
        self.assertEqual(coverage.branch_ids(source.read_text()), {"boot.a", "boot.b", "boot.c"})

    def test_missing_required_branch_fails(self):
        source = self.source('hit("boot.a"); hit("boot.b");')
        ledger = self.ledger(
            {
                "format": coverage.FORMAT,
                "branches": ["boot.a"],
                "cases": {"boot": ["boot.a"]},
            }
        )
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = coverage.main(["--report", str(ledger), "--source", str(source), "--check"])
        self.assertEqual(code, 1)
        self.assertIn("MISSING boot.b", out.getvalue())

    def test_minimize_uses_the_case_that_covers_most(self):
        source = self.source('hit("boot.a"); hit("boot.b"); hit("boot.c");')
        ledger = self.ledger(
            {
                "format": coverage.FORMAT,
                "branches": ["boot.a", "boot.b", "boot.c"],
                "cases": {
                    "boot": ["boot.a"],
                    "one": ["boot.b"],
                    "two": ["boot.b", "boot.c"],
                },
            }
        )
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = coverage.main(
                ["--report", str(ledger), "--source", str(source), "--minimize", "--check"]
            )
        self.assertEqual(code, 0)
        self.assertIn("MINIMAL CASES two", out.getvalue())

    def test_universe_must_name_declared_branches(self):
        source = self.source('hit("boot.a");')
        ledger = self.ledger(
            {"format": coverage.FORMAT, "branches": ["boot.a"], "cases": {"boot": ["boot.a"]}}
        )
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        universe = Path(directory.name) / "gate-branches.txt"
        universe.write_text("boot.typo\n", encoding="utf-8")
        with self.assertRaises(coverage.LedgerError):
            coverage.main(
                [
                    "--report",
                    str(ledger),
                    "--source",
                    str(source),
                    "--universe",
                    str(universe),
                ]
            )


if __name__ == "__main__":
    unittest.main()
