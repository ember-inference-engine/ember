"""Unit tests for tools/export-kit/p4_compile_check.py (CPU-only, no torch/GPU required)."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import sys
import tempfile
import types
import unittest
from unittest import mock

KIT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT_DIR))
import p4_compile_check as p4c  # noqa: E402


class _DummyJob:
    def __init__(self, factory: str, tag: str) -> None:
        self.factory = factory
        self.tag = tag


class _FakePool:
    def __init__(self, rows_by_job: dict[str, dict]) -> None:
        self._rows = rows_by_job
        self.terminated = False
        self.closed = False
        self.joined = False

    def imap_unordered(self, _fn, payloads, chunksize=1):
        del chunksize
        for payload in payloads:
            digest = hashlib.sha256(payload).hexdigest()[:16]
            yield dict(self._rows[digest])

    def terminate(self) -> None:
        self.terminated = True

    def close(self) -> None:
        self.closed = True

    def join(self) -> None:
        self.joined = True


class P4CompileCheckTests(unittest.TestCase):
    def test_error_key_groups_multiline_errors(self) -> None:
        row = {
            "factory": "b12x.gemm.blockscaled._preparation:compile_packed",
            "error_type": "DSLUserCodeError",
            "error": "\nerror[PHASE_REQUIRES_CONSTANT]: line1\nline2\nline3\nline4\n",
        }
        key = p4c._error_key(row)
        self.assertIn("compile_packed", key)
        self.assertIn("DSLUserCodeError", key)
        self.assertIn("line1 line2 line3", key)
        self.assertNotIn("line4", key)

    def test_seed_compile_cache_isolates_and_refuses_in_place_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = root / "seed"
            (seed / "b12x").mkdir(parents=True)
            (seed / "triton").mkdir(parents=True)
            (seed / "b12x" / "prog.cubin").write_bytes(b"abc")
            (seed / "triton" / "k.json").write_text("{}", encoding="utf-8")

            dst_b12x = root / "scratch" / "b12x"
            dst_triton = root / "scratch" / "triton"
            seeded = p4c.seed_compile_cache(seed, dst_b12x, dst_triton)
            self.assertIn("b12x", seeded)
            self.assertIn("triton", seeded)
            self.assertEqual((dst_b12x / "prog.cubin").read_bytes(), b"abc")
            self.assertEqual((dst_triton / "k.json").read_text(encoding="utf-8"), "{}")

            # Read-only seed mount (0555/0444) must produce writable scratch caches.
            ro_seed = root / "ro_seed"
            (ro_seed / "b12x" / "sub").mkdir(parents=True)
            (ro_seed / "b12x" / "sub" / "prog.cubin").write_bytes(b"ro")
            (ro_seed / "b12x" / "sub" / "prog.cubin").chmod(0o444)
            (ro_seed / "b12x" / "sub").chmod(0o555)
            (ro_seed / "b12x").chmod(0o555)
            ro_dst_b12x = root / "ro_scratch" / "b12x"
            ro_dst_triton = root / "ro_scratch" / "triton"
            try:
                p4c.seed_compile_cache(ro_seed, ro_dst_b12x, ro_dst_triton)
                (ro_dst_b12x / "sub" / "new.cubin").write_bytes(b"writable")
                self.assertEqual((ro_dst_b12x / "sub" / "new.cubin").read_bytes(), b"writable")
            finally:
                (ro_seed / "b12x").chmod(0o755)
                (ro_seed / "b12x" / "sub").chmod(0o755)
                (ro_seed / "b12x" / "sub" / "prog.cubin").chmod(0o644)

            with self.assertRaises(ValueError):
                p4c.seed_compile_cache(seed, seed / "b12x", dst_triton)
            with self.assertRaises(ValueError):
                p4c.seed_compile_cache(seed, dst_b12x, seed / "triton")
            with self.assertRaises(ValueError):
                p4c.seed_compile_cache(seed, seed / "nested" / "sub", dst_triton)
            with self.assertRaises(ValueError):
                p4c.seed_compile_cache(seed, dst_b12x, seed.parent)
            with self.assertRaises(FileNotFoundError):
                p4c.seed_compile_cache(root / "missing", dst_b12x, dst_triton)

    def test_resolve_pr_factory_filter_covers_fi397_and_fails_closed_on_core(self) -> None:
        filt, scope, files = p4c.resolve_pr_factory_filter(
            explicit_factory=None,
            repo="flashinfer",
            changed_files=["flashinfer/experimental/b12x/_lib/quant/mxfp8_rows.py"],
            git_diff=None,
            repo_root=Path("."),
            flashinfer_root=None,
        )
        self.assertEqual(scope, "targeted")
        self.assertEqual(files, ["flashinfer/experimental/b12x/_lib/quant/mxfp8_rows.py"])
        assert filt is not None
        for factory in (
            "b12x.moe.fused_moe._preparation:compile_fused_moe",
            "b12x.gemm.blockscaled._preparation:compile_packed",
            "b12x.gemm.blockscaled._epilogues:compile_swiglu_down",
            "b12x.quantization.mxfp8._preparation:compile_mxfp8_rows",
            "b12x.quantization.mxfp8._preparation:compile_mxfp8_rows_live",
        ):
            self.assertRegex(factory, filt)

        # Shared core preparation/ changes must fail closed to full sweep.
        filt_core, scope_core, _ = p4c.resolve_pr_factory_filter(
            explicit_factory=None,
            repo="flashinfer",
            changed_files=["flashinfer/experimental/b12x/preparation/session.py"],
            git_diff=None,
            repo_root=Path("."),
            flashinfer_root=None,
        )
        self.assertEqual(scope_core, "full")
        self.assertIsNone(filt_core)

        # Explicit --factory always overrides diff scoping.
        filt_exp, scope_exp, _ = p4c.resolve_pr_factory_filter(
            explicit_factory="compile_mhc",
            repo="flashinfer",
            changed_files=["flashinfer/experimental/b12x/preparation/session.py"],
            git_diff=None,
            repo_root=Path("."),
            flashinfer_root=None,
        )
        self.assertEqual(scope_exp, "explicit")
        self.assertEqual(filt_exp, "compile_mhc")

    def test_render_markdown_summary_and_write_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            summary = p4c.write_summary(
                out,
                {"p4_scope": "targeted", "factory_filter": "compile_mhc"},
                done=3,
                total=3,
                status=Counter({"ok": 2, "error": 1}),
                failed_by_factory_type=Counter({"compile_mhc | NameError": 1}),
                by_error={
                    "compile_mhc | NameError: rw0": {
                        "count": 1,
                        "origins": ["norm.mhc layer0 (fixed)"],
                        "example": {"error": "NameError: rw0"},
                    }
                },
                started=0.0,
                final=True,
            )
            self.assertTrue((out / "summary.json").is_file())
            md = p4c.render_markdown_summary(summary)
            self.assertIn("CPU P4 Compile Gate: FAIL", md)
            self.assertIn("compile_mhc", md)
            self.assertIn("NameError: rw0", md)

    def test_run_allow_empty_selection_skips_collect_on_docs_only_pr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv_file = root / "argv.json"
            argv_file.write_text('["export", "cfg.toml"]', encoding="utf-8")
            seed = root / "seed"
            (seed / "b12x").mkdir(parents=True)
            (seed / "b12x" / "warm.cubin").write_bytes(b"warm")
            md = root / "summary.md"
            rc = p4c.main(
                [
                    "--argv",
                    str(argv_file),
                    "--out",
                    str(root / "out"),
                    "--seed-compile-cache",
                    str(seed),
                    "--repo",
                    "flashinfer",
                    "--changed-files",
                    "README.md",
                    "--allow-empty-selection",
                    "--markdown-summary",
                    str(md),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertFalse((root / "out" / "compile-cache").exists())
            summary = json.loads((root / "out" / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["p4_scope"], "none")
            self.assertEqual(summary["selected_jobs"], 0)
            self.assertIn("PASS", md.read_text(encoding="utf-8"))

            # Without --allow-empty-selection, p4_scope="none" must fail closed (never silently run full).
            md_fail = root / "summary_fail.md"
            rc_fail = p4c.main(
                [
                    "--argv",
                    str(argv_file),
                    "--out",
                    str(root / "out_none_fail"),
                    "--repo",
                    "flashinfer",
                    "--changed-files",
                    "README.md",
                    "--markdown-summary",
                    str(md_fail),
                ]
            )
            self.assertEqual(rc_fail, 1)
            fail_summary = json.loads(
                (root / "out_none_fail" / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(fail_summary["distinct_failures"], 1)
            self.assertIn("EmptySelectionError", fail_summary["failures"][0]["key"])
            self.assertIn("FAIL", md_fail.read_text(encoding="utf-8"))

    def test_run_mocked_pool_pass_and_fail_fast_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv_file = root / "argv.json"
            argv_file.write_text('["export", "cfg.toml"]', encoding="utf-8")

            j1 = _DummyJob("b12x.norm.mhc._preparation:compile_mhc", "a")
            j2 = _DummyJob("b12x.norm.mhc._preparation:compile_mhc", "b")
            j3 = _DummyJob("b12x.gemm.blockscaled._preparation:compile_packed", "c")
            p1, p2, p3 = (pickle.dumps(j, protocol=5) for j in (j1, j2, j3))
            d1, d2, d3 = (hashlib.sha256(p).hexdigest()[:16] for p in (p1, p2, p3))

            detected = types.SimpleNamespace(
                uuid="GPU-TEST",
                identity=types.SimpleNamespace(product_name="RTX-TEST"),
                max_shared_memory_per_block=99,
                max_shared_memory_per_multiprocessor=99,
            )

            def fake_collect(_argv, **_kw):
                meta = {
                    "capability": [12, 0],
                    "sm_count": 188,
                    "detected": detected,
                    "counts": {"obligations_fixed": 3},
                    "unique_jobs_by_ordinal": {"0": 3},
                }
                return {
                    "by_ordinal": {0: {p1: j1, p2: j2, p3: j3}},
                    "origins": {p1: ["mhc0"], p2: ["mhc1"], p3: ["packed0"]},
                    "meta": meta,
                }, meta

            fake_compile_pool = types.ModuleType("b12x._lib.compile_pool")
            fake_compile_pool._initialize_worker = lambda *a, **k: None
            fake_compile_pool.worker_initializers = lambda: ()
            fake_b12x = types.ModuleType("b12x")
            fake_b12x_lib = types.ModuleType("b12x._lib")
            fake_b12x._lib = fake_b12x_lib
            fake_b12x_lib.compile_pool = fake_compile_pool

            fake_pool = _FakePool(
                {
                    d1: {
                        "job": d1,
                        "factory": j1.factory,
                        "status": "error",
                        "error_type": "DSLUserCodeError",
                        "error": "NameError: rw0",
                        "seconds": 0.1,
                    },
                    d2: {
                        "job": d2,
                        "factory": j2.factory,
                        "status": "ok",
                        "seconds": 0.1,
                    },
                    d3: {
                        "job": d3,
                        "factory": j3.factory,
                        "status": "ok",
                        "seconds": 0.1,
                    },
                }
            )
            fake_ctx = types.SimpleNamespace(
                Array=lambda *a, **k: None,
                Pool=lambda *a, **k: fake_pool,
            )

            with (
                mock.patch.dict(
                    sys.modules,
                    {
                        "b12x": fake_b12x,
                        "b12x._lib": fake_b12x_lib,
                        "b12x._lib.compile_pool": fake_compile_pool,
                    },
                ),
                mock.patch.object(p4c, "collect_jobs", side_effect=fake_collect),
                mock.patch.object(p4c.multiprocessing, "get_context", return_value=fake_ctx),
            ):
                md_path = root / "p4.md"
                rc = p4c.main(
                    [
                        "--argv",
                        str(argv_file),
                        "--out",
                        str(root / "out_fail"),
                        "--factory",
                        "compile_mhc",
                        "--fail-fast-distinct",
                        "1",
                        "--markdown-summary",
                        str(md_path),
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertTrue(fake_pool.terminated)
            summary = json.loads(
                (root / "out_fail" / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["selected_jobs"], 2)
            self.assertEqual(summary["distinct_failures"], 1)
            self.assertTrue(summary["fail_fast_stopped"])
            self.assertIn("FAIL", md_path.read_text(encoding="utf-8"))

            # Unmatched --factory regex must fail closed (exit 1), never green-pass 0 jobs.
            with (
                mock.patch.dict(
                    sys.modules,
                    {
                        "b12x": fake_b12x,
                        "b12x._lib": fake_b12x_lib,
                        "b12x._lib.compile_pool": fake_compile_pool,
                    },
                ),
                mock.patch.object(p4c, "collect_jobs", side_effect=fake_collect),
            ):
                empty_md = root / "empty.md"
                rc_empty = p4c.main(
                    [
                        "--argv",
                        str(argv_file),
                        "--out",
                        str(root / "out_empty"),
                        "--factory",
                        "nonexistent_factory_regex",
                        "--markdown-summary",
                        str(empty_md),
                    ]
                )
            self.assertEqual(rc_empty, 1)
            empty_summary = json.loads(
                (root / "out_empty" / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(empty_summary["distinct_failures"], 1)
            self.assertIn("EmptySelectionError", empty_summary["failures"][0]["key"])
            self.assertIn("FAIL", empty_md.read_text(encoding="utf-8"))

    def test_collect_finalize_jobs_covers_mhc_post_y_norm_sinkhorn_and_allreduce(self) -> None:
        class _FakeCompileJob:
            def __init__(self, factory: str, args: tuple, kwargs: tuple) -> None:
                self.factory = factory
                self.args = args
                self.kwargs = kwargs

            @classmethod
            def create(cls, factory: str, *args, **kwargs):
                return cls(factory, tuple(args), tuple(sorted(kwargs.items())))

        class PreparedSplitLaggedMhc:
            def __init__(self, tokens: int, *, emit_mxfp8: bool, emit_mxfp8_mma: bool, experts=None, live: bool = False) -> None:
                self.device = types.SimpleNamespace(index=0)
                self.tokens = tokens
                self.hidden = 4096
                self.pre_only = False
                self.norm_eps = 1e-6
                self.rms_eps = 1e-6
                self.hc_eps = 1e-5
                self.sinkhorn_iters = 20
                self.weights = types.SimpleNamespace(
                    norm=types.SimpleNamespace(dtype="bf16")
                )
                self.compile_post_y = True
                self.emit_mxfp8 = emit_mxfp8
                self.emit_mxfp8_mma = emit_mxfp8_mma
                self.experts = experts
                self.live_tokens_gating = live

            def _finalize(self) -> None:
                pass

        class PreparedFusedMhcAllReducePostYNorm:
            def __init__(self, tokens: int) -> None:
                self.device = types.SimpleNamespace(index=0)
                self.tokens = tokens
                self.hidden = 4096
                self.world_size = 4
                self.rank = 0
                self.norm_eps = 1e-6
                self.weights = types.SimpleNamespace(
                    norm=types.SimpleNamespace(dtype="bf16")
                )
                self.emit_mxfp8 = False
                self.has_addend = False
                self.release_dependents = True
                self.experts = None

            def _transport(self) -> str:
                return "oneshot"

            def _finalize(self) -> None:
                pass

        def _fake_compile_post_y(
            ordinal, hidden, pre_only, norm_eps, norm_dtype, *, emit_mxfp8_mma=False
        ):
            del ordinal, hidden, pre_only, norm_eps, norm_dtype, emit_mxfp8_mma

        def _fake_compile_ar(
            ordinal, hidden, world_size, rank, norm_eps, norm_dtype, *, transport="auto"
        ):
            del ordinal, hidden, world_size, rank, norm_eps, norm_dtype, transport

        fake_overlap = types.SimpleNamespace(
            _cluster_size_for_tokens=lambda t: 8 if t <= 8 else (4 if t <= 16 else 2),
            _fn_sinkhorn_bucket=lambda t: 8 if t <= 8 else 16,
            _compile_supports_emit_mxfp8_mma=lambda fn: True,
            _allreduce_cluster_size_for_tokens=lambda t: 4 if t <= 4 else 1,
        )
        fake_mhc = types.SimpleNamespace(
            compile_cluster_post_y_norm=_fake_compile_post_y,
            compile_cluster_allreduce_post_y_norm=_fake_compile_ar,
        )

        # cs=8 (tokens=4) with tunable experts expands emit_mxfp8 in (False, True) + mma.
        split_cs8 = PreparedSplitLaggedMhc(
            tokens=4,
            emit_mxfp8=False,
            emit_mxfp8_mma=True,
            experts=types.SimpleNamespace(integrated_routing=False),
            live=True,
        )
        # cs=4 (tokens=16) without experts.
        split_cs4 = PreparedSplitLaggedMhc(
            tokens=16,
            emit_mxfp8=False,
            emit_mxfp8_mma=False,
            experts=None,
            live=False,
        )
        fused_ar = PreparedFusedMhcAllReducePostYNorm(tokens=2)

        session = types.SimpleNamespace(
            _finalizers=[split_cs8._finalize, split_cs4._finalize, fused_ar._finalize],
            _scratch_arena=None,
        )
        cfg = types.SimpleNamespace(devices=[0, 1, 2, 3])
        detected = types.SimpleNamespace(ordinal=0)

        collected: list[tuple[int, _FakeCompileJob, str]] = []
        counts: Counter = Counter()
        p4c.collect_finalize_jobs(
            session,
            cfg,
            detected,
            peer_ranks={1, 2, 3},
            add=lambda o, job, origin: collected.append((o, job, origin)),
            counts=counts,
            compile_job_cls=_FakeCompileJob,
            mhc_overlap_mod=fake_overlap,
            mhc_mod=fake_mhc,
        )

        self.assertEqual(counts["finalize_callbacks"], 3)
        post_y_jobs = [
            j
            for _, j, _ in collected
            if j.factory == "b12x.norm.mhc._split_lagged:compile_cluster_post_y_norm"
        ]
        # 2 jobs for split_cs8 (mxfp8=False and mxfp8=True+mma=True) + 1 job for split_cs4.
        self.assertEqual(len(post_y_jobs), 3)
        post_y_kw = [dict(j.kwargs) for j in post_y_jobs]
        self.assertIn(
            {"cluster_size": 8, "emit_mxfp8": False, "has_live_tokens": True},
            post_y_kw,
        )
        self.assertIn(
            {
                "cluster_size": 8,
                "emit_mxfp8": True,
                "emit_mxfp8_mma": True,
                "has_live_tokens": True,
            },
            post_y_kw,
        )
        self.assertIn({"cluster_size": 4, "emit_mxfp8": False}, post_y_kw)

        sinkhorn_jobs = [
            j
            for _, j, _ in collected
            if j.factory == "b12x.norm.mhc._split_lagged:compile_readonly_fn_sinkhorn"
        ]
        self.assertEqual(len(sinkhorn_jobs), 2)

        ar_jobs = [
            (o, j)
            for o, j, _ in collected
            if j.factory
            == "b12x.norm.mhc._split_lagged:compile_cluster_allreduce_post_y_norm"
        ]
        # 4 ranks * 3 (dev_sel, bias) variants = 12 jobs across ordinals 0..3.
        self.assertEqual(len(ar_jobs), 12)
        self.assertEqual({o for o, _ in ar_jobs}, {0, 1, 2, 3})
        self.assertTrue(all(dict(j.kwargs)["transport"] == "oneshot" for _, j in ar_jobs))


if __name__ == "__main__":
    unittest.main()
