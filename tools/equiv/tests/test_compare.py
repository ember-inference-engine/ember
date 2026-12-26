#!/usr/bin/env python3
"""Unit tests for tools/equiv/compare.py.

Run: python3 -m unittest discover -s tools/equiv/tests
"""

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
COMPARE = HERE.parent / "compare.py"


def load_compare():
    spec = importlib.util.spec_from_file_location("equiv_compare", COMPARE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = load_compare()


def line(scope: str, stage: str, fields: dict, request: str | None = None) -> str:
    row = {"scope": scope, "request": request, "stage": stage, "fields": fields}
    return json.dumps(row, sort_keys=True)


class CompareTests(unittest.TestCase):
    def run_compare(self, left: list[str], right: list[str]) -> tuple[int, str, str]:
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.jsonl"
            b = Path(tmp) / "b.jsonl"
            a.write_text("\n".join(left) + "\n")
            b.write_text("\n".join(right) + "\n")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = compare.main([str(a), str(b)])
            return code, out.getvalue(), err.getvalue()

    def test_identical(self):
        rows = [
            line("meta", "run", {"budget_cap": 8}),
            line("boot", "package", {"manifest_sha256": "aa"}),
            line("request", "render", {"tokens": 3}, "plain_user"),
        ]
        code, out, _ = self.run_compare(rows, rows)
        self.assertEqual(code, 0)
        self.assertIn("IDENTICAL", out)
        self.assertIn("3 lines", out)

    def test_different_bytes_with_equal_rows_is_a_difference(self):
        # The parsed rows are identical, but a blank line makes the files'
        # SHA-256 values differ.  The digest is the release claim, so this
        # must be DIFFER (the old comparer printed two hashes and exited 0).
        row = line("boot", "package", {"a": 1})
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.jsonl"
            b = Path(tmp) / "b.jsonl"
            a.write_text(row + "\n")
            b.write_text(row + "\n\n")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = compare.main([str(a), str(b)])
            self.assertEqual(code, 1)
            self.assertIn("DIFFER", out.getvalue())
            self.assertIn("field=sha256", out.getvalue())
            self.assertNotIn("IDENTICAL", out.getvalue())

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = compare.main([str(a), str(b), "--json"])
            self.assertEqual(code, 1)
            verdict = json.loads(out.getvalue())
            self.assertEqual(verdict["verdict"], "DIFFER")
            self.assertEqual(verdict["first_difference"]["field"], "sha256")
            self.assertNotEqual(verdict["left"]["sha256"], verdict["right"]["sha256"])

    def test_field_difference_names_request_stage_and_field(self):
        left = [line("request", "sampling", {"temperature_bits": 1}, "plain_user")]
        right = [line("request", "sampling", {"temperature_bits": 2}, "plain_user")]
        code, out, _ = self.run_compare(left, right)
        self.assertEqual(code, 1)
        self.assertIn("request=plain_user", out)
        self.assertIn("stage=sampling", out)
        self.assertIn("field=temperature_bits", out)
        self.assertIn("left  ", out)
        self.assertIn("right ", out)

    def test_extra_field_is_a_difference(self):
        left = [line("boot", "package", {"a": 1})]
        right = [line("boot", "package", {"a": 1, "b": 2})]
        code, out, _ = self.run_compare(left, right)
        self.assertEqual(code, 1)
        self.assertIn("field=b", out)
        self.assertIn("<absent>", out)

    def test_missing_line_is_a_difference(self):
        left = [line("boot", "package", {"a": 1})]
        right = [line("boot", "overlay", {"a": 1})]
        code, out, _ = self.run_compare(left, right)
        self.assertEqual(code, 1)
        self.assertIn("field=line", out)
        self.assertIn("missing", out)

    def test_duplicate_row_is_malformed(self):
        rows = [line("boot", "package", {"a": 1}), line("boot", "package", {"a": 1})]
        code, _, err = self.run_compare(rows, rows)
        self.assertEqual(code, 2)
        self.assertIn("duplicate row", err)

    def test_rank_rows_are_compared_per_rank(self):
        # A 4-rank package writes one boot/rank row per rank. These rows share
        # (scope, request, stage), which used to be refused as duplicates.
        rows = [
            line("boot", "rank", {"rank": 0, "count": 2, "plan": "aa"}),
            line("boot", "rank", {"rank": 1, "count": 2, "plan": "bb"}),
        ]
        code, out, err = self.run_compare(rows, rows)
        self.assertEqual(code, 0, err)
        self.assertIn("IDENTICAL", out)
        self.assertIn("2 lines", out)

    def test_rank_field_difference_names_the_rank(self):
        left = [
            line("boot", "rank", {"rank": 0, "count": 2, "plan": "aa"}),
            line("boot", "rank", {"rank": 1, "count": 2, "plan": "bb"}),
        ]
        right = [
            line("boot", "rank", {"rank": 0, "count": 2, "plan": "aa"}),
            line("boot", "rank", {"rank": 1, "count": 2, "plan": "cc"}),
        ]
        code, out, _ = self.run_compare(left, right)
        self.assertEqual(code, 1)
        self.assertIn("DIFFER", out)
        self.assertIn("stage=rank#1", out)
        self.assertIn("field=plan", out)

    def test_malformed_json_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.jsonl"
            b = Path(tmp) / "b.jsonl"
            a.write_text("{not json}\n")
            b.write_text("{}\n")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = compare.main([str(a), str(b)])
            self.assertEqual(code, 2)
            self.assertIn("a.jsonl:1", err.getvalue())

    def test_missing_file_is_usage_error(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = compare.main(["/nonexistent/a.jsonl", "/nonexistent/b.jsonl"])
        self.assertEqual(code, 2)

    def test_all_reports_every_stage(self):
        left = [
            line("boot", "package", {"a": 1}),
            line("request", "sampling", {"seed": 1}, "plain"),
        ]
        right = [
            line("boot", "package", {"a": 2}),
            line("request", "sampling", {"seed": 2}, "plain"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.jsonl"
            b = Path(tmp) / "b.jsonl"
            a.write_text("\n".join(left) + "\n")
            b.write_text("\n".join(right) + "\n")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = compare.main([str(a), str(b), "--all", "--json"])
            self.assertEqual(code, 1)
            verdict = json.loads(out.getvalue())
            self.assertEqual(verdict["verdict"], "DIFFER")
            stages = {item["stage"] for item in verdict["differences"]}
            self.assertEqual(stages, {"package", "sampling"})
            self.assertEqual(verdict["first_difference"]["stage"], "package")

    def test_rank_rows_are_unique_keys(self):
        # The real package's four ranks each carry a request id. Four rows with
        # the same stage and no request id used to be a duplicate-row error.
        rows = [
            line("boot", "rank", {"rank": rank}, f"rank{rank}")
            for rank in range(4)
        ]
        code, out, _ = self.run_compare(rows, rows)
        self.assertEqual(code, 0)
        self.assertIn("4 lines", out)

    def test_json_verdict(self):
        rows = [line("boot", "package", {"a": 1})]
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.jsonl"
            a.write_text("\n".join(rows) + "\n")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = compare.main([str(a), str(a), "--json"])
        self.assertEqual(code, 0)
        verdict = json.loads(out.getvalue())
        self.assertEqual(verdict["verdict"], "IDENTICAL")
        self.assertIsNone(verdict["first_difference"])
        self.assertEqual(verdict["left"]["lines"], 1)


if __name__ == "__main__":
    unittest.main()
