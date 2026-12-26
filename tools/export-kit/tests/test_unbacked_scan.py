"""Hermetic CPU unit tests for tools/export-kit/unbacked_scan.py."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent.parent
SCAN_PATH = KIT_DIR / "unbacked_scan.py"
FIXTURE = KIT_DIR / "tests" / "fixtures" / "unbacked_sample.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("export_kit_unbacked_scan", SCAN_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class UnbackedScanTests(unittest.TestCase):
    def test_fixture_hits_neg_store_and_branch_only(self):
        scan = _load_module().scan
        hits = scan(FIXTURE)
        self.assertEqual(
            [(kind, line, fn) for kind, line, fn, _ in hits],
            [("NEG", 2, "traced"), ("BR", 3, "traced")],
        )
        self.assertEqual(hits[0][3], "x.handle = -1")
        self.assertEqual(hits[1][3], "x.handle")
        flagged_lines = {line for _, line, _, _ in hits}
        self.assertNotIn(5, flagged_lines)   # x.handle >= 0 is statically decidable
        self.assertNotIn(11, flagged_lines)  # @custom_op body is opaque to tracing

    def test_main_requires_a_root(self):
        mod = _load_module()
        self.assertEqual(mod.main([]), 2)


if __name__ == "__main__":
    unittest.main()
