"""Hermetic CPU unit tests for tools/export-kit/classify.py."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent.parent
CLASSIFY_PATH = KIT_DIR / "classify.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("export_kit_classify", CLASSIFY_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ClassifyTests(unittest.TestCase):
    def setUp(self):
        self.classify = _load_module()

    def test_served_families(self):
        self.assertTrue(self.classify.served("packed-verify256x16-drafts5-tokens1536"))
        self.assertTrue(self.classify.served("narrow-packed-proposal32x6-drafts5"))
        self.assertTrue(self.classify.served("coexec_prefill64"))
        self.assertTrue(self.classify.served("cp4_speculative8x6"))
        self.assertFalse(self.classify.served("something-else"))

    def test_strict_spec_bounds(self):
        self.assertEqual(self.classify.strict("packed-verify256x16-drafts5-tokens1536"),
                         ("packed-verify", None))
        self.assertEqual(self.classify.strict("packed-verify256x16-drafts17-tokens1536"),
                         ("packed-verify", "verify bounds"))
        self.assertEqual(self.classify.strict("narrow-packed-proposal32x6-drafts5"),
                         ("narrow-packed-proposal", None))

    def test_cp_decode_and_strict(self):
        self.assertEqual(self.classify.cp_decode("cp4_speculative8x6"), "speculative8x6")
        self.assertIsNone(self.classify.cp_decode("cp4_prefill64"))
        self.assertEqual(self.classify.strict("coexec_prefill64"), ("coexec_prefill", None))
        self.assertEqual(self.classify.strict("cp3_decode8"),
                         ("cp3_decode", "cp degree not power of two >=2"))


if __name__ == "__main__":
    unittest.main()
