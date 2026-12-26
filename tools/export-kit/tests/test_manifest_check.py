"""Hermetic CPU unit tests for tools/export-kit/manifest_check.py."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_CHECK_PATH = KIT_DIR / "manifest_check.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("export_kit_manifest_check", MANIFEST_CHECK_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ManifestCheckTests(unittest.TestCase):
    def test_import_does_not_import_torch_or_kit_modules(self):
        code = (
            "import importlib.util, sys\n"
            f"path = {str(MANIFEST_CHECK_PATH)!r}\n"
            "spec = importlib.util.spec_from_file_location('manifest_check', path)\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(module)\n"
            "assert 'torch' not in sys.modules, 'torch imported at module import time'\n"
            "assert 'catalog_dryrun' not in sys.modules, 'catalog_dryrun imported at module import time'\n"
            "assert hasattr(module, 'check_refusals')\n"
            "assert hasattr(module, 'evaluate')\n"
            "assert module.KIT_DIR == __import__('pathlib').Path(path).resolve().parent\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_refusal_listing_and_exit_code(self):
        mc = _load_module()
        graphs = [
            {"name": "alpha", "kind": "decode"},
            {"name": "beta-long", "kind": "speculative"},
            {"name": "gamma", "kind": "speculative"},
        ]
        seen = []

        def validate(remaining):
            seen.append([g["name"] for g in remaining])
            if len(seen) == 1:
                return "no split pair for beta-long: bad width"
            if len(seen) == 2:
                return "no split pair for alpha and beta-long"
            return "manifest abi_version unsupported"

        dry = {"imports": {"hyperflare_recipes": "/recipes"}, "failures": []}
        summary, rc = mc.evaluate(graphs, dry, validate, "/validator", max_refusals=10)

        self.assertEqual(seen, [
            ["alpha", "beta-long", "gamma"],
            ["alpha", "gamma"],
            ["gamma"],
        ])
        self.assertEqual(summary["refusals"], [
            {"graph": "beta-long", "refusal": "no split pair for beta-long: bad width"},
            {"graph": "alpha", "refusal": "no split pair for alpha and beta-long"},
            {"graph": None, "refusal": "manifest abi_version unsupported"},
        ])
        self.assertEqual(summary["graphs_checked"], 3)
        self.assertEqual(summary["graphs_refused"], 2)
        self.assertEqual(summary["speculative_graphs"], 2)
        self.assertEqual(summary["catalog_wide_refusal"], "manifest abi_version unsupported")
        self.assertEqual(summary["recipes"], "/recipes")
        self.assertFalse(summary["ok"])
        self.assertEqual(rc, 1)

    def test_accepts_clean_catalog(self):
        mc = _load_module()
        graphs = [{"name": "g1", "kind": "speculative"}]
        seen = []

        def validate(remaining):
            seen.append([g["name"] for g in remaining])
            return None

        summary, rc = mc.evaluate(graphs, {"imports": {}, "failures": []}, validate, "/validator")
        self.assertEqual(seen, [["g1"]])
        self.assertEqual(summary["refusals"], [])
        self.assertIsNone(summary["catalog_wide_refusal"])
        self.assertTrue(summary["ok"])
        self.assertEqual(rc, 0)

    def test_catalog_wide_refusal_stops_loop(self):
        mc = _load_module()
        graphs = [{"name": "a", "kind": "decode"}, {"name": "b", "kind": "decode"}]
        calls = []

        def validate(remaining):
            calls.append(len(remaining))
            return "abi mismatch: no graph named"

        summary, rc = mc.evaluate(graphs, {}, validate, "/validator")
        self.assertEqual(calls, [2])
        self.assertEqual(summary["refusals"], [{"graph": None, "refusal": "abi mismatch: no graph named"}])
        self.assertEqual(summary["graphs_refused"], 0)
        self.assertEqual(summary["catalog_wide_refusal"], "abi mismatch: no graph named")
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
