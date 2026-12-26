"""Stdlib-only unit tests for tools/export-kit/forward_trace_check.py."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

EXPORT_KIT_DIR = Path(__file__).resolve().parents[1]
if str(EXPORT_KIT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPORT_KIT_DIR))

import forward_trace_check as ftc  # noqa: E402


class ForwardTraceCheckTests(unittest.TestCase):
    def test_partition_compile_units_plain_and_deduplicated_stages(self) -> None:
        stage_a = SimpleNamespace(
            key="decoder.prefill.s0",
            variant="shared",
            template_key=("decoder.prefill.s0", "shared", (), "sig0"),
            forward="fn_s0",
            example_args=("arg0",),
            isolate_outputs=False,
        )
        stage_b = SimpleNamespace(
            key="decoder.prefill.s1",
            variant="shared",
            template_key=("decoder.prefill.s1", "shared", (), "sig1"),
            forward="fn_s1",
            example_args=("arg1",),
            isolate_outputs=True,
        )

        class StagedFwd:
            def __init__(self, stages):
                self._stages = stages

            def compiled_stages(self):
                return self._stages

        forwards = {
            "decode_b1": "plain_decode",
            "prefill_p1": StagedFwd((stage_a, stage_b)),
            "prefill_p2": StagedFwd((stage_a,)),
            "ignored_kind": "not_compiled",
        }
        signatures = {
            "decode_b1": SimpleNamespace(kind="decode"),
            "prefill_p1": SimpleNamespace(kind="prefill"),
            "prefill_p2": SimpleNamespace(kind="prefill"),
            "ignored_kind": SimpleNamespace(kind="utility"),
        }

        units = ftc.partition_compile_units(
            forwards, signatures, ("prefill", "decode")
        )
        self.assertEqual(len(units), 3)
        self.assertEqual(units[0].unit_key, "decode_b1")
        self.assertEqual(units[0].kind, "forward")
        self.assertEqual(units[0].forward_names, ("decode_b1",))

        self.assertEqual(units[1].unit_key, "stage:decoder.prefill.s0.shared")
        self.assertEqual(units[1].kind, "stage")
        self.assertEqual(units[1].forward_names, ("prefill_p1", "prefill_p2"))
        self.assertFalse(units[1].isolate_outputs)

        self.assertEqual(units[2].unit_key, "stage:decoder.prefill.s1.shared")
        self.assertEqual(units[2].kind, "stage")
        self.assertEqual(units[2].forward_names, ("prefill_p1",))
        self.assertTrue(units[2].isolate_outputs)

    def test_select_units_matches_unit_key_and_owning_forward_names(self) -> None:
        units = [
            ftc.TraceUnit("decode_b1", "forward", ("decode_b1",), None),
            ftc.TraceUnit(
                "stage:s0.shared", "stage", ("prefill_64", "prefill_128"), None
            ),
            ftc.TraceUnit("verify_b4", "forward", ("verify_b4",), None),
        ]
        self.assertEqual(
            [u.unit_key for u in ftc.select_units(units, forward_regex="prefill_128")],
            ["stage:s0.shared"],
        )
        self.assertEqual(
            [u.unit_key for u in ftc.select_units(units, limit=2)],
            ["decode_b1", "stage:s0.shared"],
        )

    def test_render_markdown_summary_pass_and_fail(self) -> None:
        ok_md = ftc.render_markdown_summary(
            {
                "selected_units": 59,
                "plain_units": 55,
                "stage_units": 4,
                "traced_units": 59,
                "status": {"ok": 59},
                "distinct_failures": 0,
                "trace_seconds": 14.2,
            }
        )
        self.assertIn("CPU Dynamo Fullgraph Forward Trace Gate: PASS", ok_md)
        self.assertIn("`59` (`55` plain, `4` stage)", ok_md)

        fail_md = ftc.render_markdown_summary(
            {
                "selected_units": 59,
                "plain_units": 59,
                "stage_units": 0,
                "traced_units": 1,
                "status": {"error": 1},
                "distinct_failures": 1,
                "trace_seconds": 3.1,
                "fail_fast_stopped": True,
                "failures": [
                    {
                        "key": "Unsupported: torch.* op returned non-Tensor (storage_offset)",
                        "count": 1,
                        "units": ["prefill_64"],
                    }
                ],
            }
        )
        self.assertIn("CPU Dynamo Fullgraph Forward Trace Gate: FAIL", fail_md)
        self.assertIn("fail-fast-distinct limit reached", fail_md)
        self.assertIn("storage_offset", fail_md)

    def test_run_offcard_finalizers_skips_gpu_mhc_compiles_and_sets_state(self) -> None:
        ran: list[str] = []

        class PreparedSplitLaggedMhc:
            def __init__(self):
                self.experts = object()
                self.emit_mxfp8 = True
                self.emit_mxfp8_mma = True
                self._native_mxfp8_mma = False

            def _finalize(self):
                raise AssertionError("GPU CuTeDSL finalize must not run off-card")

        class PreparedFusedMhcAllReducePostYNorm:
            def __init__(self):
                self.experts = object()

            def _finalize(self):
                raise AssertionError("GPU allreduce mHC finalize must not run off-card")

        class FakeArena:
            def __init__(self):
                self.frozen = False
                self.finalized = False

            def finalize(self, group=None):
                self.finalized = True

            def freeze(self):
                self.frozen = True

        mhc = PreparedSplitLaggedMhc()
        ar_mhc = PreparedFusedMhcAllReducePostYNorm()
        arena = FakeArena()
        session = SimpleNamespace(
            _scratch_arena=arena,
            _finalizers=[mhc._finalize, ar_mhc._finalize, lambda: ran.append("plain")],
        )

        ftc._run_offcard_finalizers(session)
        self.assertTrue(arena.finalized)
        self.assertTrue(arena.frozen)
        self.assertIsNone(mhc.experts)
        self.assertTrue(mhc._native_mxfp8_mma)
        self.assertIsNone(ar_mhc.experts)
        self.assertEqual(ran, ["plain"])

    def test_cli_run_in_process_fail_fast_and_empty_selection(self) -> None:
        units = [
            ftc.TraceUnit("prefill_64", "forward", ("prefill_64",), None),
            ftc.TraceUnit("prefill_128", "forward", ("prefill_128",), None),
            ftc.TraceUnit("decode_b1", "forward", ("decode_b1",), None),
        ]
        payloads = {u.unit_key: b"stub" for u in units}
        meta = {
            "capability": [12, 0],
            "sm_count": 188,
            "product_name": "RTX PRO 6000",
            "max_smem_per_block": 101376,
            "max_smem_per_mp": 101376,
            "device_ordinal": 0,
            "device_count": 4,
            "world_size": 4,
            "compile_kinds": ["prefill", "decode"],
            "catalog_forwards": 3,
            "total_compile_units": 3,
            "plain_units": 3,
            "stage_units": 0,
        }

        def fake_trace(task):
            unit_key, kind, forward_names, _ = task
            if unit_key.startswith("prefill"):
                return {
                    "unit": unit_key,
                    "kind": kind,
                    "forwards": list(forward_names),
                    "status": "error",
                    "error_type": "Unsupported",
                    "error": "torch.* op returned non-Tensor (target: storage_offset)",
                    "seconds": 0.1,
                }
            return {
                "unit": unit_key,
                "kind": kind,
                "forwards": list(forward_names),
                "status": "ok",
                "graphs": 1,
                "fx_nodes": 12,
                "triton_hops": 1,
                "seconds": 0.05,
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv_file = root / "argv.json"
            argv_file.write_text('["export", "deepseek41"]', encoding="utf-8")

            # 1. Fail-fast after 1 distinct signature stops after prefill_64.
            out_fail = root / "out-fail"
            md_fail = root / "fail.md"
            with patch.object(ftc, "collect_forwards", return_value=(units, payloads, dict(meta))), patch.object(
                ftc, "_trace_one_payload", side_effect=fake_trace
            ):
                rc = ftc.main(
                    [
                        "--argv",
                        str(argv_file),
                        "--out",
                        str(out_fail),
                        "--in-process",
                        "--fail-fast-distinct",
                        "1",
                        "--markdown-summary",
                        str(md_fail),
                    ]
                )
            self.assertEqual(rc, 1)
            summary = json.loads((out_fail / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["fail_fast_stopped"])
            self.assertEqual(summary["traced_units"], 1)
            self.assertEqual(summary["distinct_failures"], 1)
            self.assertIn("FAIL", md_fail.read_text(encoding="utf-8"))

            # 2. Targeted passing unit exits 0.
            out_ok = root / "out-ok"
            with patch.object(ftc, "collect_forwards", return_value=(units, payloads, dict(meta))), patch.object(
                ftc, "_trace_one_payload", side_effect=fake_trace
            ):
                rc_ok = ftc.main(
                    [
                        "--argv",
                        str(argv_file),
                        "--out",
                        str(out_ok),
                        "--in-process",
                        "--forward",
                        "^decode_",
                    ]
                )
            self.assertEqual(rc_ok, 0)
            ok_summary = json.loads((out_ok / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(ok_summary["status"], {"ok": 1})

            # 3. Empty regex match fails closed by default (rc=1).
            out_empty = root / "out-empty"
            with patch.object(ftc, "collect_forwards", return_value=(units, payloads, dict(meta))):
                rc_empty = ftc.main(
                    [
                        "--argv",
                        str(argv_file),
                        "--out",
                        str(out_empty),
                        "--in-process",
                        "--forward",
                        "^nonexistent$",
                    ]
                )
            self.assertEqual(rc_empty, 1)
            empty_summary = json.loads((out_empty / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(empty_summary["distinct_failures"], 1)
            self.assertIn("EmptySelectionError", empty_summary["failures"][0]["key"])

    def test_trace_one_payload_records_graphs_and_catches_cuda_init(self) -> None:
        """Exercise _trace_one_payload end-to-end using lightweight torch/ignition stubs."""
        cuda_init_flag = [False]

        class FakeNode:
            def __init__(self, target):
                self.target = target

        class FakeGM:
            def __init__(self, targets):
                self.graph = SimpleNamespace(nodes=[FakeNode(t) for t in targets])

        @contextmanager
        def noop_ctx(*args, **kwargs):
            yield

        def fake_compile(fn, *, backend, fullgraph, dynamic):
            self.assertTrue(fullgraph)
            self.assertFalse(dynamic)

            def _runner(*args):
                fn(*args)
                compiled = backend(
                    FakeGM(["aten.view", "triton_kernel_wrapper_mutation"]), []
                )
                return compiled(*args)

            return _runner

        fake_torch = SimpleNamespace(
            device=lambda kind, idx=0: (kind, idx),
            cuda=SimpleNamespace(
                is_available=lambda: False,
                device_count=lambda: 0,
                current_device=lambda: 0,
                get_device_capability=lambda *a: (0, 0),
                get_device_name=lambda *a: "",
                get_device_properties=lambda *a: None,
                is_initialized=lambda: cuda_init_flag[0],
            ),
            _dynamo=SimpleNamespace(reset=lambda: None),
            compiler=SimpleNamespace(config=SimpleNamespace(patch=noop_ctx)),
            compile=fake_compile,
        )
        fake_runtime_patches = SimpleNamespace(apply=lambda: None)
        fake_fm = SimpleNamespace(loads=lambda payload: (lambda: "traced"))
        fake_device_binding = SimpleNamespace(bind_device=noop_ctx)
        fake_ignition = SimpleNamespace(
            runtime_patches=fake_runtime_patches,
            preparation=SimpleNamespace(
                forward_metadata=fake_fm,
                device_binding=fake_device_binding,
            ),
        )

        modules = {
            "torch": fake_torch,
            "ignition": fake_ignition,
            "ignition.runtime_patches": fake_runtime_patches,
            "ignition.preparation": fake_ignition.preparation,
            "ignition.preparation.forward_metadata": fake_fm,
            "ignition.preparation.device_binding": fake_device_binding,
        }
        ftc._init_trace_worker(
            {
                "capability": [12, 0],
                "sm_count": 188,
                "product_name": "RTX PRO 6000",
                "max_smem_per_block": 101376,
                "max_smem_per_mp": 101376,
                "device_ordinal": 0,
                "device_count": 4,
            }
        )
        with patch.dict(sys.modules, modules):
            row_ok = ftc._trace_one_payload(("prefill_64", "forward", ("prefill_64",), b"p"))
            self.assertEqual(row_ok["status"], "ok")
            self.assertEqual(row_ok["graphs"], 1)
            self.assertEqual(row_ok["fx_nodes"], 2)
            self.assertEqual(row_ok["triton_hops"], 1)

            # CUDA initialization during CPU tracing must fail closed.
            cuda_init_flag[0] = True
            row_cuda = ftc._trace_one_payload(("prefill_64", "forward", ("prefill_64",), b"p"))
            self.assertEqual(row_cuda["status"], "error")
            self.assertIn("initialized CUDA", row_cuda["error"])


if __name__ == "__main__":
    unittest.main()
