"""Hermetic CPU unit tests for `tools/export-kit/`."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

KIT_DIR = Path(__file__).resolve().parent.parent
PREFLIGHT_PATH = KIT_DIR / "preflight.py"
SUPERVISOR_PATH = KIT_DIR / "supervisor.py"
CATALOG_DRYRUN_PATH = KIT_DIR / "catalog_dryrun.py"
P5_FORECAST_PATH = KIT_DIR / "p5_cache_forecast.py"
DISK_FORECAST_PATH = KIT_DIR / "disk_forecast.py"
P4_COMPILE_CHECK_PATH = KIT_DIR / "p4_compile_check.py"
RUN_SH_PATH = KIT_DIR / "run.sh"
BUILD_VENV_PATH = KIT_DIR / "build_venv.sh"
PINS_ENV_PATH = KIT_DIR / "pins.env"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PF = _load("export_kit_preflight", PREFLIGHT_PATH)
SUP = _load("export_kit_supervisor", SUPERVISOR_PATH)
P5 = _load("export_kit_p5_forecast", P5_FORECAST_PATH)
DF = _load("export_kit_disk_forecast", DISK_FORECAST_PATH)
P4 = _load("export_kit_p4_compile_check", P4_COMPILE_CHECK_PATH)


def _clean_env(**extra: str) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k != "GPUS" and not k.startswith(("B12X_", "FLARE_", "FLASHINFER_"))
    }
    env.update(extra)
    return env


def _run_sh_env(**extra: str) -> dict[str, str]:
    """Build a hermetic environment for `run.sh` subprocess tests.

    Avoids inheriting CPU-cell markers (such as `GPUS=none`) or operator
    `run.sh` overrides from the caller shell.
    """
    keep = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "USER", "TZ", "SYSTEMROOT")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env.setdefault("GPUS", "0-3")
    base = os.path.join(tempfile.gettempdir(), "export-kit-test")
    env.setdefault("WS", base)
    env.setdefault("OFF", os.path.join(base, "official-text-v14"))
    env.setdefault("LOOP_DIR", os.path.join(base, "loop"))
    env.setdefault("HUB_CACHE", os.path.join(base, "hub-cache"))
    env.setdefault("OUT", os.path.join(base, "out"))
    env.update(extra)
    return env


class ExportKitTests(unittest.TestCase):
    def test_pins_env_matches_preflight_defaults(self):
        pins = PF.load_pins(PINS_ENV_PATH)
        for key in ("RUNTIME_SHA", "RUNTIME_TREE", "RECIPES_SHA", "RECIPES_TREE", "FLASHINFER_SHA", "FLASHINFER_TREE"):
            self.assertEqual(len(pins[key]), 40, key)
        self.assertNotEqual(pins["RUNTIME_SHA"], "c33eacbb28db3e67659ff3af9d48a3b52c2d94b4")
        self.assertEqual(PF.RUNTIME_SHA, pins["RUNTIME_SHA"])
        self.assertEqual(PF.RECIPES_SHA, pins["RECIPES_SHA"])
        self.assertEqual(PF.FI_SHA, pins["FLASHINFER_SHA"])

    def test_parse_gpu_count(self):
        self.assertEqual(PF.parse_gpu_count("0-3"), 4)
        self.assertEqual(PF.parse_gpu_count("0,1,2,3"), 4)
        self.assertEqual(PF.parse_gpu_count("0-1,4-5"), 4)
        self.assertEqual(PF.parse_gpu_count("2"), 1)
        self.assertEqual(PF.parse_gpu_count("0,0,1"), 2)
        self.assertIsNone(PF.parse_gpu_count(None))
        self.assertIsNone(PF.parse_gpu_count(""))
        self.assertIsNone(PF.parse_gpu_count("auto"))
        self.assertIsNone(PF.parse_gpu_count("3-0"))

    def test_dp_ep_rejects_bare_max_concurrency(self):
        for bad in (
            ["export", "deepseek-v4.1-flash", "--gpus", "0-3", "--dp-ep", "--max-concurrency", "64"],
            ["export", "deepseek-v4.1-flash", "--gpus", "0-3", "--dp-ep", "--max-concurrency=128"],
            [
                "export", "deepseek-v4.1-flash", "--gpus", "0-3", "--dp-ep",
                "--max-concurrency", "128", "--max-concurrency-per-rank", "128",
            ],
        ):
            with self.assertRaises(PF.Fail) as ctx:
                PF.summarize_concurrency(bad)
            self.assertIn("--max-concurrency-per-rank", str(ctx.exception))

    def test_obsolete_flags_and_allow_list_rejected(self):
        cases = [
            (["export", "m", "--split-speculative", "both"], "--speculative-schedule"),
            (["export", "m", "--packed-grammar"], "--packed-grammar-mask"),
            (["export", "m", "--dp-ep-narrow-lanes", "24"], "--dp-ep-narrow-max-fleet-concurrency"),
            (["export", "m", "--grammar-continuation"], "--packed-grammar-mask"),
            (["export", "m", "--graph-allow-list", "g1,g2"], "--graph-allow-list"),
            (["export", "m", "--no-weights"], "--no-weights"),
        ]
        for argv, expected in cases:
            with self.assertRaises(PF.Fail) as ctx:
                PF.check_argv_flags(argv)
            self.assertIn(expected, str(ctx.exception))
        PF.check_argv_flags(["export", "m", "--graph-allow-list", "g1"], allow_graph_allow_list=True)

    def test_per_rank_requires_dp_ep(self):
        with self.assertRaises(PF.Fail) as ctx:
            PF.summarize_concurrency(["export", "deepseek-v4.1-flash", "--gpus", "0-3", "--max-concurrency-per-rank", "64"])
        self.assertIn("requires --dp-ep", str(ctx.exception))

    def test_dp_ep_fleet_summary_and_tag(self):
        info = PF.summarize_concurrency([
            "export", "deepseek-v4.1-flash", "--gpus", "0-3", "--dp-ep",
            "--max-concurrency-per-rank", "128", "--dp-ep-narrow-max-fleet-concurrency", "32",
        ])
        self.assertEqual(info["mode"], "dp-ep")
        self.assertEqual(info["world_size"], 4)
        self.assertEqual(info["max_concurrency_per_rank"], 128)
        self.assertEqual(info["fleet_concurrency"], 512)
        self.assertEqual(info["fleet_tag"], "c512")
        self.assertEqual(info["dp_ep_narrow_max_fleet_concurrency"], 32)
        self.assertEqual(info["suggested_package_tag"], "dp4ep4-c512-n32")
        self.assertEqual(info["summary"], "128/rank · C512 fleet (DP4-EP4)")

    def test_dp_ep_resolved_default_fills_per_rank(self):
        info = PF.summarize_concurrency(
            ["export", "deepseek-v4.1-flash", "--gpus", "0-3", "--dp-ep"],
            resolved_argv=["export", "deepseek-v4.1-flash", "--dp-ep", "--max-concurrency-per-rank", "32"],
        )
        self.assertEqual(info["max_concurrency_per_rank"], 32)
        self.assertEqual(info["max_concurrency_source"], "resolved")
        self.assertEqual(info["fleet_concurrency"], 128)

    def test_tp_path_preserves_max_concurrency(self):
        info = PF.summarize_concurrency(["export", "deepseek-v4.1-flash", "--gpus", "0-3", "--max-concurrency", "32"])
        self.assertEqual(info["mode"], "tp")
        self.assertIsNone(info["max_concurrency_per_rank"])
        self.assertEqual(info["fleet_concurrency"], 32)
        self.assertEqual(info["summary"], "C32 (TP4)")

    def test_weight_reuse_matches_helios_target_and_draft_scopes(self):
        # C512 -> C1024 changes only deployment/combine flags: weights are reusable!
        c512_seed = {
            "preparation": {
                "reproduction_args": [
                    "ignition", "export", "m",
                    "--dp-ep", "--max-concurrency-per-rank", "128",
                    "--dp-ep-narrow-max-fleet-concurrency", "32",
                    "--speculative-schedule", "split",
                    "--speculative-token-capacity", "1024",
                    "--ep-expert-layout", "interleaved",
                    "--ep-hetero-recv-tokens", "8192",
                ]
            }
        }
        c1024_req = [
            "export", "m", "--dp-ep", "--max-concurrency-per-rank", "256",
            "--dp-ep-narrow-max-fleet-concurrency", "32",
            "--speculative-schedule", "split",
            "--speculative-token-capacity", "2048",
            "--ep-hetero-recv-tokens", "12288",
        ]
        pred, diff = PF.compare_weight_reuse(c512_seed, c1024_req)
        self.assertEqual(pred, "ok")
        self.assertEqual(diff, {})

        # Changing DRAFT_WEIGHT (--draft-head-quantization mxfp8) forces fresh payload.
        pred_mxfp8, diff_mxfp8 = PF.compare_weight_reuse(
            c512_seed, [*c1024_req, "--draft-head-quantization", "mxfp8"]
        )
        self.assertEqual(pred_mxfp8, "fresh-payload")
        self.assertIn("--draft-head-quantization", diff_mxfp8)

        # Target-only export (--no-mtp) can reuse target weights from a seed with draft.
        pred_nomtp, diff_nomtp = PF.compare_weight_reuse(c512_seed, [*c1024_req, "--no-mtp"])
        self.assertEqual(pred_nomtp, "ok")
        self.assertEqual(diff_nomtp, {})

        # Scoped manifest parameter comparison unwraps Python proto-style values vs Rust JSON.
        scoped_seed = {
            "preparation": {
                "parameters": [
                    {"key": "dp_ep", "scope": "deployment", "value": True},
                    {"key": "max_concurrency", "scope": "deployment", "value": 128},
                    {"key": "ep_expert_layout", "scope": "target_weight", "value": "interleaved"},
                    {"key": "online_mxfp8", "scope": "target_weight", "value": False},
                    {"key": "speculation.draft_head_quantization", "scope": "draft_weight", "value": "bf16"},
                ]
            }
        }
        req_params_c1024 = [
            {"key": "dp_ep", "scope": "deployment", "value": {"bool_value": True}},
            {"key": "max_concurrency", "scope": "deployment", "value": {"uint_value": 256}},
            {"key": "ep_expert_layout", "scope": "target_weight", "value": {"string_value": "interleaved"}},
            {"key": "online_mxfp8", "scope": "target_weight", "value": {"bool_value": False}},
            {"key": "speculation.draft_head_quantization", "scope": "draft_weight", "value": {"string_value": "bf16"}},
        ]
        pred_sc, diff_sc = PF.compare_weight_reuse(scoped_seed, c1024_req, requested_parameters=req_params_c1024)
        self.assertEqual(pred_sc, "ok")
        self.assertEqual(diff_sc, {})

        req_params_mxfp8 = [
            *req_params_c1024[:-1],
            {"key": "speculation.draft_head_quantization", "scope": "draft_weight", "value": {"string_value": "mxfp8"}},
        ]
        pred_sc2, diff_sc2 = PF.compare_weight_reuse(scoped_seed, c1024_req, requested_parameters=req_params_mxfp8)
        self.assertEqual(pred_sc2, "fresh-payload")
        self.assertIn("draft_weight:speculation.draft_head_quantization", diff_sc2)

        # Target-only request with no draft_weight params reuses a seed that has draft_weight params.
        req_params_target_only = req_params_c1024[:-1]
        pred_sc3, diff_sc3 = PF.compare_weight_reuse(scoped_seed, c1024_req, requested_parameters=req_params_target_only)
        self.assertEqual(pred_sc3, "ok")
        self.assertEqual(diff_sc3, {})

        # Protobuf enum-string and integer scopes from validate_export_argv() normalize
        # identically to Rust short scopes in core.json (both mixed and enum-vs-enum).
        self.assertEqual(PF._normalize_param_scope("PREPARATION_PARAMETER_SCOPE_DEPLOYMENT"), "deployment")
        self.assertEqual(PF._normalize_param_scope("PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT"), "target_weight")
        self.assertEqual(PF._normalize_param_scope("PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT"), "draft_weight")
        self.assertEqual(PF._normalize_param_scope("PREPARATION_PARAMETER_SCOPE_COMBINE"), "combine")
        self.assertEqual(PF._normalize_param_scope(1), "deployment")
        self.assertEqual(PF._normalize_param_scope(3), "target_weight")
        self.assertEqual(PF._normalize_param_scope(4), "draft_weight")
        self.assertIsNone(PF._normalize_param_scope(True))
        self.assertIsNone(PF._normalize_param_scope(""))
        self.assertIsNone(PF._normalize_param_scope("PreparationParameterScope.TARGET_WEIGHT"))
        self.assertIsNone(PF._normalize_param_scope("unknown_scope"))
        self.assertIsNone(PF._normalize_param_scope(99))
        self.assertIsNone(PF._normalize_param_scope(-1))
        self.assertIsNone(PF._normalize_param_scope(None))

        export1_seed_short = {
            "preparation": {
                "parameters": [
                    {"key": "dp_ep", "scope": "deployment", "value": True},
                    {"key": "ep_expert_layout", "scope": "target_weight", "value": "interleaved"},
                    {"key": "expert_scale_compression", "scope": "target_weight", "value": "csf"},
                    {"key": "speculation.has_draft", "scope": "draft_weight", "value": True},
                ]
            }
        }
        export2_req_enum = [
            {"key": "dp_ep", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"bool_value": True}},
            {"key": "ep_expert_layout", "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT", "value": {"string_value": "interleaved"}},
            {"key": "expert_scale_compression", "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT", "value": {"string_value": "csf"}},
            {"key": "speculation.has_draft", "scope": "PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT", "value": {"bool_value": True}},
            {"key": "interleaved_kv_pages", "scope": "PREPARATION_PARAMETER_SCOPE_COMBINE", "value": {"bool_value": True}},
            {"key": "wide_packed_prefill", "scope": "PREPARATION_PARAMETER_SCOPE_COMBINE", "value": {"bool_value": True}},
            {"key": "language_model_only", "scope": "PREPARATION_PARAMETER_SCOPE_COMBINE", "value": {"bool_value": True}},
        ]
        pred_e2, diff_e2 = PF.compare_weight_reuse(export1_seed_short, c1024_req, requested_parameters=export2_req_enum)
        self.assertEqual(pred_e2, "ok")
        self.assertEqual(diff_e2, {})

        # Enum-vs-enum MUST catch a draft_weight mismatch (no silent empty-slice false positive).
        export1_seed_enum = {"preparation": {"parameters": export2_req_enum[:4]}}
        export2_mxfp8_enum = [
            *export2_req_enum,
            {"key": "speculation.draft_head_quantization", "scope": "PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT", "value": {"string_value": "mxfp8"}},
        ]
        for seed_case in (export1_seed_short, export1_seed_enum):
            pred_mx, diff_mx = PF.compare_weight_reuse(seed_case, c1024_req, requested_parameters=export2_mxfp8_enum)
            self.assertEqual(pred_mx, "fresh-payload")
            self.assertIn("draft_weight:speculation.draft_head_quantization", diff_mx)

        # Malformed dp_ep (wrong scope, integer 0/1 instead of bool, or duplicate entry)
        # fails closed, matching helios/src/runtime_core/preparation.rs::dp_ep_flag.
        malformed_cases = [
            ("wrong_scope", [{"key": "dp_ep", "scope": "PREPARATION_PARAMETER_SCOPE_COMBINE", "value": {"bool_value": True}}, *export2_req_enum[1:]]),
            ("int_raw_1", [{"key": "dp_ep", "scope": "deployment", "value": 1}, *export2_req_enum[1:]]),
            ("int_raw_0", [{"key": "dp_ep", "scope": "deployment", "value": 0}, *export2_req_enum[1:]]),
            ("uint_wrapped_1", [{"key": "dp_ep", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"uint_value": 1}}, *export2_req_enum[1:]]),
            ("duplicate_dp_ep", [export2_req_enum[0], export2_req_enum[0], *export2_req_enum[1:]]),
        ]
        for label, malformed_req in malformed_cases:
            pred_bad_dp, diff_bad_dp = PF.compare_weight_reuse(export1_seed_short, c1024_req, requested_parameters=malformed_req)
            self.assertEqual(pred_bad_dp, "fresh-payload", label)
            self.assertEqual(diff_bad_dp["dp_ep"]["requested"], "malformed", label)
            # Symmetric check when the seed core.json carries an integer dp_ep (0/1).
            if label in ("int_raw_1", "int_raw_0"):
                bad_seed = {"preparation": {"parameters": malformed_req}}
                pred_seed_bad, diff_seed_bad = PF.compare_weight_reuse(bad_seed, c1024_req, requested_parameters=export2_req_enum)
                self.assertEqual(pred_seed_bad, "fresh-payload", f"seed:{label}")
                self.assertEqual(diff_seed_bad["dp_ep"]["seed"], "malformed", f"seed:{label}")

    def test_weight_reuse_captured_validate_export_argv_sample(self):
        # Verbatim non-deployment + dp_ep/concurrency entries captured from
        # `ignition.preparation.rebuild_manifest.validate_export_argv()` on
        # `up-hyperflare-inference@21b291be` + `up-hyperflare-recipes@ad11d63`
        # + `up-flashinfer-lil@d150cea8` (Export 2 vision-enabled C1024/N32/D5).
        captured_export2_vision_params = [
            {"key": "dp_ep", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"bool_value": True}},
            {"key": "ep_combine_codec", "scope": "PREPARATION_PARAMETER_SCOPE_COMBINE", "value": {"string_value": "mxfp8"}},
            {"key": "ep_dispatch_codec", "scope": "PREPARATION_PARAMETER_SCOPE_COMBINE", "value": {"string_value": "mxfp8"}},
            {"key": "ep_expert_layout", "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT", "value": {"string_value": "interleaved"}},
            {"key": "expert_scale_compression", "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT", "value": {"string_value": "csf"}},
            {"key": "image_concurrency", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"uint_value": 4}},
            {"key": "interleaved_kv_pages", "scope": "PREPARATION_PARAMETER_SCOPE_COMBINE", "value": {"bool_value": True}},
            {"key": "language_model_only", "scope": "PREPARATION_PARAMETER_SCOPE_COMBINE", "value": {"bool_value": False}},
            {"key": "max_concurrency", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"uint_value": 256}},
            {"key": "mla_compute_mode", "scope": "PREPARATION_PARAMETER_SCOPE_COMBINE", "value": {"string_value": "bf16"}},
            {"key": "packed_grammar_mask", "scope": "PREPARATION_PARAMETER_SCOPE_COMBINE", "value": {"bool_value": True}},
            {"key": "packed_prefill", "scope": "PREPARATION_PARAMETER_SCOPE_COMBINE", "value": {"bool_value": True}},
            {"key": "speculation.draft_tokens", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"uint_value": 5}},
            {"key": "speculation.has_draft", "scope": "PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT", "value": {"bool_value": True}},
            {"key": "speculation.token_capacity", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"uint_value": 1536}},
            {"key": "speculation.vocabulary_parallel_sampling", "scope": "PREPARATION_PARAMETER_SCOPE_COMBINE", "value": {"bool_value": False}},
            {"key": "speculative_schedule", "scope": "PREPARATION_PARAMETER_SCOPE_COMBINE", "value": {"string_value": "split"}},
            {"key": "wide_packed_prefill", "scope": "PREPARATION_PARAMETER_SCOPE_COMBINE", "value": {"bool_value": True}},
        ]
        # Equivalent Export 1 seed rendered by `flare inspect` (`preparation_json` short scopes + unwrapped values).
        captured_export1_seed = {
            "preparation": {
                "parameters": [
                    {"key": "dp_ep", "scope": "deployment", "value": True},
                    {"key": "ep_combine_codec", "scope": "combine", "value": "mxfp8"},
                    {"key": "ep_dispatch_codec", "scope": "combine", "value": "mxfp8"},
                    {"key": "ep_expert_layout", "scope": "target_weight", "value": "interleaved"},
                    {"key": "expert_scale_compression", "scope": "target_weight", "value": "csf"},
                    {"key": "image_concurrency", "scope": "deployment", "value": 4},
                    {"key": "language_model_only", "scope": "combine", "value": False},
                    {"key": "max_concurrency", "scope": "deployment", "value": 256},
                    {"key": "speculation.draft_tokens", "scope": "deployment", "value": 7},
                    {"key": "speculation.has_draft", "scope": "draft_weight", "value": True},
                    {"key": "speculation.token_capacity", "scope": "deployment", "value": 2048},
                    {"key": "speculative_schedule", "scope": "combine", "value": "split"},
                ]
            }
        }
        # Same Export 1 seed encoded with protobuf wire integers (`runtime_core.proto:100-116`).
        scope_to_wire_int = {"unspecified": 0, "deployment": 1, "combine": 2, "target_weight": 3, "draft_weight": 4}
        captured_export1_seed_int = {
            "preparation": {
                "parameters": [
                    {"key": p["key"], "scope": scope_to_wire_int[p["scope"]], "value": p["value"]}
                    for p in captured_export1_seed["preparation"]["parameters"]
                ]
            }
        }

        dummy_argv = ["export", "m", "--dp-ep", "--max-concurrency-per-rank", "256"]
        for seed in (captured_export1_seed, captured_export1_seed_int):
            pred, diff = PF.compare_weight_reuse(seed, dummy_argv, requested_parameters=captured_export2_vision_params)
            self.assertEqual(pred, "ok")
            self.assertEqual(diff, {})

        # Captured `--draft-head-quantization mxfp8` parameter adds DRAFT_WEIGHT entry and forces fresh-payload.
        captured_export2_mxfp8_params = [
            *captured_export2_vision_params,
            {
                "key": "speculation.draft_head_quantization",
                "scope": "PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT",
                "value": {"string_value": "mxfp8"},
            },
        ]
        for seed in (captured_export1_seed, captured_export1_seed_int):
            pred_mx, diff_mx = PF.compare_weight_reuse(seed, dummy_argv, requested_parameters=captured_export2_mxfp8_params)
            self.assertEqual(pred_mx, "fresh-payload")
            self.assertEqual(
                diff_mx,
                {"draft_weight:speculation.draft_head_quantization": {"seed": None, "requested": "mxfp8"}},
            )

    def test_weight_reuse_unrecognized_scope_fails_closed_even_without_dp_ep(self):
        # Unrecognized scope spellings or out-of-range wire ints must fail closed
        # (`fresh-payload`) even when `dp_ep` is absent on both sides so a future
        # protobuf formatting change cannot silently drop weight parameters.
        dummy_argv = ["export", "m", "--max-concurrency-per-rank", "256"]
        seed_unknown_spelling = {
            "preparation": {
                "parameters": [
                    {
                        "key": "expert_scale_compression",
                        "scope": "PreparationParameterScope.TARGET_WEIGHT",
                        "value": "csf",
                    },
                ]
            }
        }
        req_unknown_spelling = [
            {
                "key": "expert_scale_compression",
                "scope": "PreparationParameterScope.TARGET_WEIGHT",
                "value": {"string_value": "native"},
            },
        ]
        pred, diff = PF.compare_weight_reuse(
            seed_unknown_spelling, dummy_argv, requested_parameters=req_unknown_spelling
        )
        self.assertEqual(pred, "fresh-payload")
        self.assertIn("unrecognized_scope", diff)
        self.assertEqual(
            diff["unrecognized_scope"]["seed"],
            [{"key": "expert_scale_compression", "scope": "PreparationParameterScope.TARGET_WEIGHT"}],
        )
        self.assertEqual(
            diff["unrecognized_scope"]["requested"],
            [{"key": "expert_scale_compression", "scope": "PreparationParameterScope.TARGET_WEIGHT"}],
        )

        # Out-of-range wire int or missing scope on either side also fails closed.
        valid_seed = {
            "preparation": {
                "parameters": [
                    {"key": "expert_scale_compression", "scope": "target_weight", "value": "csf"},
                ]
            }
        }
        for bad_scope in (99, -1, None, True, "unknown"):
            req_bad = [
                {"key": "expert_scale_compression", "scope": bad_scope, "value": {"string_value": "csf"}},
            ]
            pred_b, diff_b = PF.compare_weight_reuse(
                valid_seed, dummy_argv, requested_parameters=req_bad
            )
            self.assertEqual(pred_b, "fresh-payload", f"bad_scope={bad_scope!r}")
            self.assertIn("unrecognized_scope", diff_b, f"bad_scope={bad_scope!r}")
            self.assertEqual(
                diff_b["unrecognized_scope"]["requested"],
                [{"key": "expert_scale_compression", "scope": bad_scope}],
                f"bad_scope={bad_scope!r}",
            )

        # Single-sided unrecognized scope (for example `--allow-missing-native-validator`
        # where `requested_parameters` is None or empty, or a legacy seed lacking `parameters`)
        # must also fail closed rather than falling through to argv comparison and predicting `ok`.
        seed_future_scope = {
            "preparation": {
                "reproduction_args": list(dummy_argv),
                "parameters": [
                    {
                        "key": "future_weight_knob",
                        "scope": "preparation_parameter_scope_future",
                        "value": "v2",
                    },
                ],
            }
        }
        for req_param in (None, []):
            pred_s, diff_s = PF.compare_weight_reuse(
                seed_future_scope, dummy_argv, requested_parameters=req_param
            )
            self.assertEqual(pred_s, "fresh-payload", f"req_param={req_param!r}")
            self.assertEqual(
                diff_s,
                {
                    "unrecognized_scope": {
                        "seed": [
                            {
                                "key": "future_weight_knob",
                                "scope": "preparation_parameter_scope_future",
                            }
                        ],
                        "requested": [],
                    }
                },
                f"req_param={req_param!r}",
            )

        legacy_seed_no_params = {"preparation": {"reproduction_args": list(dummy_argv)}}
        pred_r, diff_r = PF.compare_weight_reuse(
            legacy_seed_no_params,
            dummy_argv,
            requested_parameters=[
                {
                    "key": "future_weight_knob",
                    "scope": "preparation_parameter_scope_future",
                    "value": {"string_value": "v2"},
                }
            ],
        )
        self.assertEqual(pred_r, "fresh-payload")
        self.assertEqual(
            diff_r,
            {
                "unrecognized_scope": {
                    "seed": [],
                    "requested": [
                        {
                            "key": "future_weight_knob",
                            "scope": "preparation_parameter_scope_future",
                        }
                    ],
                }
            },
        )

        # Valid seed scopes with `requested_parameters=None` continue to use argv comparison cleanly.
        valid_seed_with_argv = {
            "preparation": {
                "reproduction_args": list(dummy_argv),
                "parameters": [
                    {"key": "expert_scale_compression", "scope": "target_weight", "value": "csf"},
                ],
            }
        }
        pred_ok, diff_ok = PF.compare_weight_reuse(
            valid_seed_with_argv, dummy_argv, requested_parameters=None
        )
        self.assertEqual((pred_ok, diff_ok), ("ok", {}))

    def test_run_sh_export2_env_knobs_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_venv = root / "venv"
            (fake_venv / "bin").mkdir(parents=True)
            os.symlink(sys.executable, fake_venv / "bin/python")

            # Invalid knobs (including GPUS=none, >7 or >MTP_DRAFT_TOKENS split drafts,
            # IMAGE_CONCURRENCY=0 / >per_rank / combined with LANGUAGE_MODEL_ONLY=1) fail before preflight.
            invalid_cases = [
                ("GPUS", {"GPUS": "none"}),
                ("SPLIT_SPECULATIVE_DRAFTS", {"SPLIT_SPECULATIVE_DRAFTS": "-1"}),
                ("SPLIT_SPECULATIVE_DRAFTS", {"SPLIT_SPECULATIVE_DRAFTS": "9"}),
                ("SPLIT_SPECULATIVE_DRAFTS", {"MTP_DRAFT_TOKENS": "5", "SPLIT_SPECULATIVE_DRAFTS": "6"}),
                ("SPLIT_SPECULATIVE_DRAFTS", {"SPECULATIVE_SCHEDULE": "fused", "SPLIT_SPECULATIVE_DRAFTS": "5"}),
                ("SA_EXTENSION_DEPTH", {"SA_EXTENSION_DEPTH": "-1"}),
                ("SA_EXTENSION_DEPTH", {"SA_EXTENSION_DEPTH": "x"}),
                ("SA_EXTENSION_DEPTH", {"SPECULATIVE_SCHEDULE": "fused", "SA_EXTENSION_DEPTH": "4"}),
                ("SA_EXTENSION_DEPTH", {"MTP_DRAFT_TOKENS": "0", "SA_EXTENSION_DEPTH": "4"}),
                ("SA_EXTENSION_DEPTH", {"MTP_DRAFT_TOKENS": "5", "SA_EXTENSION_DEPTH": "11"}),
                ("SA_EXTENSION_DEPTH", {"MTP_DRAFT_TOKENS": "7", "SA_EXTENSION_DEPTH": "10"}),
                ("IMAGE_CONCURRENCY", {"IMAGE_CONCURRENCY": "-1"}),
                ("IMAGE_CONCURRENCY", {"IMAGE_CONCURRENCY": "0"}),
                ("IMAGE_CONCURRENCY", {"MAX_CONCURRENCY_PER_RANK": "256", "IMAGE_CONCURRENCY": "257"}),
                ("IMAGE_CONCURRENCY", {"LANGUAGE_MODEL_ONLY": "1", "IMAGE_CONCURRENCY": "2"}),
                ("LANGUAGE_MODEL_ONLY", {"LANGUAGE_MODEL_ONLY": "true"}),
                ("LANGUAGE_MODEL_ONLY", {"LANGUAGE_MODEL_ONLY": "true", "IMAGE_CONCURRENCY": "2"}),
                ("LANGUAGE_MODEL_ONLY", {"LANGUAGE_MODEL_ONLY": "yes"}),
                ("LANGUAGE_MODEL_ONLY", {"LANGUAGE_MODEL_ONLY": "2"}),
            ]
            for expected_key, bad_env in invalid_cases:
                bad = subprocess.run(
                    ["bash", str(RUN_SH_PATH)],
                    capture_output=True,
                    text=True,
                    env=_run_sh_env(VENV=str(fake_venv), **bad_env),
                )
                self.assertEqual(bad.returncode, 2, f"{bad_env}: {bad.stderr}")
                self.assertIn(expected_key, bad.stderr, f"{bad_env}: {bad.stderr}")

            def _emit_argv(subdir: str, **extra_env: str) -> list[str]:
                out_dir = root / subdir / "out"
                run_dir = root / subdir / "run"
                cfg_toml = root / subdir / "flare.toml"
                subprocess.run(
                    ["bash", str(RUN_SH_PATH)],
                    capture_output=True,
                    text=True,
                    env=_run_sh_env(
                        DRY="1",
                        VENV=str(fake_venv),
                        OUT=str(out_dir),
                        RUN_DIR=str(run_dir),
                        CONFIG_TOML=str(cfg_toml),
                        RUNTIME_REPO=str(root / "missing-rt"),
                        RECIPES_REPO=str(root / "missing-rc"),
                        **extra_env,
                    ),
                )
                return json.loads((out_dir / "export-argv.json").read_text())

            # Default run omits all opt-in Export 2 flags even if the caller shell sets GPUS=none.
            default_argv = _emit_argv("default")
            for flag in ("--wide-packed-prefill", "--interleaved-kv-pages", "--language-model-only", "--split-speculative-drafts", "--image-concurrency", "--sa-extension-depth"):
                self.assertNotIn(flag, default_argv)

            # Canonical Export 2 flags verified against `validate_export_argv()` `reproduction_args`
            # (`up-hyperflare-inference@21b291be` + `up-hyperflare-recipes@ad11d63`).
            # Vision-enabled Export 2 with explicit IMAGE_CONCURRENCY and SPLIT_SPECULATIVE_DRAFTS:
            export2_vision_argv = _emit_argv(
                "export2-vision",
                MAX_CONCURRENCY_PER_RANK="256",
                MTP_DRAFT_TOKENS="5",
                SPECULATIVE_TOKEN_CAPACITY="1536",
                EP_HETERO_RECV_TOKENS="12288",
                WIDE_PACKED_PREFILL="1",
                INTERLEAVED_KV_PAGES="1",
                LANGUAGE_MODEL_ONLY="0",
                SPLIT_SPECULATIVE_DRAFTS="5",
                IMAGE_CONCURRENCY="2",
            )
            self.assertIn("--wide-packed-prefill", export2_vision_argv)
            self.assertIn("--interleaved-kv-pages", export2_vision_argv)
            self.assertNotIn("--language-model-only", export2_vision_argv)
            self.assertEqual(export2_vision_argv[export2_vision_argv.index("--split-speculative-drafts") + 1], "5")
            self.assertEqual(export2_vision_argv[export2_vision_argv.index("--image-concurrency") + 1], "2")
            self.assertEqual(export2_vision_argv[export2_vision_argv.index("--mtp-draft-tokens") + 1], "5")
            self.assertEqual(export2_vision_argv[export2_vision_argv.index("--speculative-token-capacity") + 1], "1536")

            # Text-only Export 2 (`LANGUAGE_MODEL_ONLY=1`, no `IMAGE_CONCURRENCY`):
            export2_lm_argv = _emit_argv(
                "export2-lm-only",
                MAX_CONCURRENCY_PER_RANK="256",
                MTP_DRAFT_TOKENS="5",
                SPECULATIVE_TOKEN_CAPACITY="1536",
                WIDE_PACKED_PREFILL="1",
                INTERLEAVED_KV_PAGES="1",
                LANGUAGE_MODEL_ONLY="1",
            )
            self.assertIn("--wide-packed-prefill", export2_lm_argv)
            self.assertIn("--interleaved-kv-pages", export2_lm_argv)
            self.assertIn("--language-model-only", export2_lm_argv)
            self.assertNotIn("--image-concurrency", export2_lm_argv)
            self.assertNotIn("--split-speculative-drafts", export2_lm_argv)

            # Row 3 SA-16: SA_EXTENSION_DEPTH emits --sa-extension-depth; default split
            # schedule + MTP_DRAFT_TOKENS=5 resolves split draft depth 5 (width 16).
            sa_argv = _emit_argv(
                "sa16",
                MAX_CONCURRENCY_PER_RANK="256",
                MTP_DRAFT_TOKENS="5",
                SA_EXTENSION_DEPTH="10",
            )
            self.assertEqual(sa_argv[sa_argv.index("--speculative-schedule") + 1], "split")
            self.assertEqual(sa_argv[sa_argv.index("--mtp-draft-tokens") + 1], "5")
            self.assertEqual(sa_argv[sa_argv.index("--sa-extension-depth") + 1], "10")
            self.assertNotIn("--split-speculative-drafts", sa_argv)

            sa_split_argv = _emit_argv(
                "sa16-split",
                MAX_CONCURRENCY_PER_RANK="256",
                MTP_DRAFT_TOKENS="5",
                SPLIT_SPECULATIVE_DRAFTS="5",
                SA_EXTENSION_DEPTH="10",
            )
            self.assertEqual(sa_split_argv[sa_split_argv.index("--split-speculative-drafts") + 1], "5")
            self.assertEqual(sa_split_argv[sa_split_argv.index("--sa-extension-depth") + 1], "10")

    def test_clean_env_gate(self):
        self.assertEqual(
            PF.check_clean_env({"PATH": "/usr/bin", "HF_HUB_OFFLINE": "1", "FLASHINFER_SHA": "a" * 40, "FLARE_BIN": "/bin/flare"}),
            {},
        )
        for key in ("B12X_SM120_CONSUMER_PDL", "FLARE_FORWARD_CACHE_SCOPE", "FLASHINFER_LOGLEVEL"):
            with self.assertRaises(PF.Fail):
                PF.check_clean_env({key: "1"})
        # Per-name allowlist: only the named knob passes; trace/debug names are refused even when named.
        self.assertEqual(
            PF.check_clean_env({"B12X_PREFILL_LIVE_TOKENS_GATING": "1"}, allow=("B12X_PREFILL_LIVE_TOKENS_GATING",)),
            {"B12X_PREFILL_LIVE_TOKENS_GATING": "1"},
        )
        with self.assertRaises(PF.Fail):
            PF.check_clean_env({"B12X_PREFILL_LIVE_TOKENS_GATING": "1", "B12X_SM120_CONSUMER_PDL": "1"},
                               allow=("B12X_PREFILL_LIVE_TOKENS_GATING",))
        for name in ("B12X_PREPARATION_TRACE_DIR", "FLASHINFER_LOGLEVEL", "B12X_DEBUG", "FLARE_DUMP_GRAPHS"):
            with self.assertRaises(PF.Fail):
                PF.check_clean_env({name: "1"}, allow=(name,))
        with self.assertRaises(PF.Fail):
            PF.check_clean_env({}, allow=("B12X_PREFILL_LIVE_TOKENS_GATING",))
        self.assertEqual(PF.check_clean_env({"B12X_EP_TOPOLOGY_X": "1"}, allow=("B12X_EP_TOPOLOGY_X",)),
                         {"B12X_EP_TOPOLOGY_X": "1"})

    def test_check_kernel_cache_json_and_sqlite(self):
        with tempfile.TemporaryDirectory() as tmp:
            kc = Path(tmp) / "kc"
            prep = kc / "b12x/preparation"
            prep.mkdir(parents=True)
            with self.assertRaises(PF.Fail):
                PF.check_kernel_cache(kc)
            j = prep / "abc.json"
            j.write_text("{}")
            info = PF.check_kernel_cache(kc)
            self.assertEqual(info["json_files"], ["abc.json"])
            db = prep / "abc.progress.sqlite3"
            db.write_bytes(b"sqlite")
            wal = prep / "abc.progress.sqlite3-wal"
            wal.write_bytes(b"wal")
            with self.assertRaises(PF.Fail):
                PF.check_kernel_cache(kc)
            (prep / "abc.progress.sqlite3-shm").write_bytes(b"shm")
            info2 = PF.check_kernel_cache(kc)
            self.assertEqual(info2["databases"][0]["wal_shm"], "present")

    def test_preflight_fresh_model_and_cold_tuning_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cc = root / "core"
            cc.mkdir()
            with self.assertRaises(PF.Fail):
                PF.check_core_cache(cc, "org/Model@abc")
            self.assertEqual(
                PF.check_core_cache(cc, "org/Model@abc", fresh_model=True),
                {"model": "org/Model", "ref": None, "fresh_model": True},
            )
            kc = root / "kc"
            (kc / "b12x/preparation").mkdir(parents=True)
            with self.assertRaises(PF.Fail):
                PF.check_kernel_cache(kc)
            cold = PF.check_kernel_cache(kc, allow_cold=True)
            self.assertTrue(cold["cold_tuning_store"])
            self.assertFalse(cold["has_forwards_dir"])
            (kc / "forwards").mkdir()
            self.assertTrue(PF.check_kernel_cache(kc, allow_cold=True)["has_forwards_dir"])

    def test_p4_compile_check_error_key_and_summary(self):
        from collections import Counter
        import time

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            row = {"factory": "f", "error_type": "ValueError", "error": "  boom\nsecond line\nthird\nfourth"}
            self.assertEqual(P4._error_key(row), "f | ValueError: boom second line third")
            by_error = {
                "f | ValueError: boom second line third": {
                    "count": 2, "origins": ["o"], "example": {"error": "boom"},
                },
            }
            summary = P4.write_summary(
                out, {"meta": 1}, 3, 4, Counter({"ok": 2, "error": 1}),
                Counter({"f | ValueError": 1}), by_error, time.monotonic() - 1, final=True,
            )
            self.assertTrue(summary["final"])
            self.assertEqual(summary["compiled_jobs"], 3)
            self.assertEqual(summary["selected_jobs"], 4)
            self.assertEqual(summary["failures"][0]["count"], 2)
            self.assertTrue((out / "summary.json").is_file())

    def test_check_toml_rejects_source_cache_and_bad_effort(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = root / "hub"
            kc_src = root / "kc-src"
            kc_copy = root / "kc-copy"
            core_src = root / "core-src"
            core_copy = root / "core-copy"
            run_dir = root / "run"
            toml = root / "export.toml"
            toml.write_text(
                f'[preparation]\nautotune_effort = "default"\n'
                f'[paths]\nhub_cache = "{hub}"\nkernel_cache = "{kc_copy}"\n'
                f'core_cache = "{core_copy}"\nexport_staging = "{run_dir}/staging"\n'
                f'prefix_cache = "{run_dir}/prefix"\n'
            )
            ok = PF.check_toml(
                toml,
                expected_hub_cache=hub,
                expected_kernel_cache=kc_copy,
                expected_core_cache=core_copy,
                kernel_cache_source=kc_src,
                core_cache_source=core_src,
                run_dir=run_dir,
            )
            self.assertEqual(ok["autotune_effort"], "default")
            with self.assertRaises(PF.Fail):
                PF.check_toml(toml, kernel_cache_source=kc_copy)
            toml.write_text(toml.read_text().replace('"default"', '"high"'))
            with self.assertRaises(PF.Fail):
                PF.check_toml(toml)

    def test_run_catalog_dryrun_surfaces_failure_and_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_venv = root / "venv"
            (fake_venv / "bin").mkdir(parents=True)
            os.symlink(sys.executable, fake_venv / "bin/python")
            fail_script = root / "fail_dryrun.py"
            fail_script.write_text(
                "import json, sys\n"
                "print(json.dumps({'ok': False, 'failures': [{'stage': '_prepare_speculation_catalogs', "
                "'error_type': 'ValueError', 'message': 'request_capacity <= 64'}]}))\n"
                "raise SystemExit(2)\n"
            )
            with self.assertRaises(PF.Fail) as ctx:
                PF.run_catalog_dryrun(fake_venv, ["export", "m"], script_path=fail_script)
            self.assertIn("request_capacity <= 64", str(ctx.exception))

            ok_script = root / "ok_dryrun.py"
            ok_script.write_text(
                "import json\n"
                "print(json.dumps({'ok': True, 'speculation_graphs': 124, 'failures': []}))\n"
            )
            res = PF.run_catalog_dryrun(fake_venv, ["export", "m"], script_path=ok_script)
            self.assertTrue(res["ok"])
            self.assertEqual(res["speculation_graphs"], 124)

    def test_supervisor_env_sanitization_and_stage_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefix = root / "prefix"
            prefix.mkdir()
            env, stripped, set_vars = SUP.build_launch_env(
                {
                    "PATH": "/usr/bin",
                    "CUDA_VISIBLE_DEVICES": "0,1",
                    "B12X_SM120_CONSUMER_PDL": "1",
                    "FLARE_FORWARD_CACHE_SCOPE": "scoped",
                    "FLASHINFER_LOGLEVEL": "3",
                },
                loop_prefix=prefix,
                xdg_cache_home=root / "xdg",
            )
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertEqual(
                stripped,
                ["B12X_SM120_CONSUMER_PDL", "CUDA_VISIBLE_DEVICES", "FLARE_FORWARD_CACHE_SCOPE", "FLASHINFER_LOGLEVEL"],
            )
            for key in stripped:
                self.assertNotIn(key, env)
            self.assertIn("CPLUS_INCLUDE_PATH", set_vars)
            self.assertNotIn("_PYTHON_SYSCONFIGDATA_NAME", set_vars)
            py_cfg = prefix / "python-config"
            py_cfg.mkdir()
            (py_cfg / "_loop_python312.py").write_text("build_time_vars = {}\n")
            env_pycfg, _, set_pycfg = SUP.build_launch_env(
                {"PYTHONPATH": "/existing/site"},
                loop_prefix=prefix,
                xdg_cache_home=root / "xdg",
            )
            self.assertEqual(set_pycfg["_PYTHON_SYSCONFIGDATA_NAME"], "_loop_python312")
            self.assertEqual(env_pycfg["PYTHONPATH"], f"{py_cfg}:/existing/site")
            env_pycfg2, _, _ = SUP.build_launch_env(
                {},
                loop_prefix=prefix,
                xdg_cache_home=root / "xdg",
            )
            self.assertEqual(env_pycfg2["PYTHONPATH"], str(py_cfg))
            parsed = SUP.parse_stage_line("[   OK   ] Construct graph catalog.   200/200 (191.2 s)")
            self.assertEqual(parsed, ("OK", "Construct graph catalog.", "200/200 (191.2 s)", "P4"))
            kept, kept_stripped, _ = SUP.build_launch_env(
                {"B12X_PREFILL_LIVE_TOKENS_GATING": "1", "B12X_SM120_CONSUMER_PDL": "1"},
                loop_prefix=prefix,
                xdg_cache_home=root / "xdg",
                keep_env=("B12X_PREFILL_LIVE_TOKENS_GATING",),
            )
            self.assertEqual(kept["B12X_PREFILL_LIVE_TOKENS_GATING"], "1")
            self.assertEqual(kept_stripped, ["B12X_SM120_CONSUMER_PDL"])

            # P5 cold-stop watchdog skips CPU `b12x planning` / `b12x waiting for ranks`
            # and matches all real b12x progress line formats (with rank/round or without candidates).
            plan_line = (
                "b12x planning moe.decode: 0/1807 ready, candidates 0/196 prepared, "
                "0 measured, 0 cached, 0 restored, 0 rejected, 0 compilations"
            )
            waiting_line = (
                "b12x waiting for ranks: 0/61856 ready, 0 measured, 0 cached, 0 restored, "
                "0 rejected, 0 compilations, 0:00"
            )
            cold_tune = (
                "b12x autotuning attention.dsa_indexer: 996/1837 ready, candidates 1/1 prepared, "
                "rank 0 batch 1, round 0/3, 5474 measured, 0 cached, 0 restored, 0 rejected, "
                "0 compilations, 3:43"
            )
            warm_live_line = (
                "14/3622 ready, 17 measured, 5 cached, 22 restored, 0 rejected, 156 compilations"
            )
            restored_tune = (
                "b12x tuning: 10/1807 ready, 5 measured, 0 cached, 1 restored, 0 rejected, 12 compilations"
            )
            for sample in (plan_line, waiting_line, cold_tune, warm_live_line, restored_tune):
                self.assertIsNotNone(SUP.P5_RE.search(sample), f"P5_RE missed: {sample}")
            self.assertTrue(SUP.is_p5_planning_line(plan_line))
            self.assertTrue(SUP.is_p5_planning_line(waiting_line))
            self.assertFalse(SUP.is_p5_planning_line(cold_tune))
            self.assertFalse(SUP.is_p5_planning_line(warm_live_line))
            self.assertFalse(
                SUP.p5_cold_stop_should_fire(
                    p5_tuning_start=None, now=1000.0, threshold_seconds=300, p5_last=plan_line
                )
            )
            self.assertFalse(
                SUP.p5_cold_stop_should_fire(
                    p5_tuning_start=400.0, now=1000.0, threshold_seconds=300, p5_last=plan_line
                )
            )
            self.assertFalse(
                SUP.p5_cold_stop_should_fire(
                    p5_tuning_start=400.0, now=699.0, threshold_seconds=300, p5_last=cold_tune
                )
            )
            self.assertTrue(
                SUP.p5_cold_stop_should_fire(
                    p5_tuning_start=400.0, now=700.0, threshold_seconds=300, p5_last=cold_tune
                )
            )
            self.assertFalse(
                SUP.p5_cold_stop_should_fire(
                    p5_tuning_start=400.0, now=700.0, threshold_seconds=300, p5_last=warm_live_line
                )
            )
            self.assertFalse(
                SUP.p5_cold_stop_should_fire(
                    p5_tuning_start=400.0, now=700.0, threshold_seconds=300, p5_last=restored_tune
                )
            )
            self.assertFalse(
                SUP.p5_cold_stop_should_fire(
                    p5_tuning_start=400.0, now=700.0, threshold_seconds=300, p5_last="b12x ready: 1807/1807"
                )
            )

    def test_supervisor_p5_cold_stop_skips_planning_then_stops_real_autotuning(self):
        """End-to-end supervisor.main check: planning > threshold never trips; cold autotuning trips."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            venv = root / "venv"
            (venv / "bin").mkdir(parents=True)
            (venv / "bin/python").symlink_to(sys.executable)
            (venv / "bin/ignition").write_text(
                "import signal, sys, time\n"
                "signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))\n"
                "print('[   OK   ] Construct graph catalog.   277/277 (46.0 s)', flush=True)\n"
                "for _ in range(5):\n"
                "    print('b12x planning moe.decode: 0/1807 ready, candidates 0/196 prepared, "
                "0 measured, 0 cached, 0 restored, 0 rejected, 0 compilations', flush=True)\n"
                "    time.sleep(0.3)\n"
                "for _ in range(15):\n"
                "    print('b12x autotuning attention.dsa_indexer: 996/1837 ready, candidates 1/1 prepared, "
                "rank 0 batch 1, round 0/3, 5474 measured, 0 cached, 0 restored, 0 rejected, "
                "0 compilations, 3:43', flush=True)\n"
                "    time.sleep(0.3)\n"
            )
            argv = root / "argv.json"
            argv.write_text(json.dumps(["export", "m"]))
            config = root / "flare.toml"
            config.write_text("")
            run_dir, receipts = root / "run", root / "receipts"
            orig = SUP.check_gpus, SUP.check_free_space
            SUP.check_gpus = lambda **_: []
            SUP.check_free_space = lambda *_: 999.0
            try:
                SUP.main([
                    "--argv", str(argv), "--config", str(config), "--venv", str(venv),
                    "--run-dir", str(run_dir), "--receipt-dir", str(receipts),
                    "--kernel-cache", str(root / "kc"), "--core-cache", str(root / "cc"),
                    "--loop-prefix", str(root),
                    "--free-space-path", str(root),
                    "--allow-no-p5-forecast", "--stall-seconds", "0",
                    "--p5-cold-stop-seconds", "1",
                ])
            finally:
                SUP.check_gpus, SUP.check_free_space = orig
            exit_json = json.loads((receipts / "exit.json").read_text())
            self.assertTrue(exit_json["p5_cold_stopped"])
            self.assertIn("b12x autotuning attention.dsa_indexer:", exit_json["last_p5"])
            cold_txt = (receipts / "p5-cold.txt").read_text()
            self.assertIn("post-planning cold", cold_txt)
            self.assertIn("b12x autotuning attention.dsa_indexer:", cold_txt)

    def test_supervisor_keeps_output_written_after_child_exit(self):
        # The export exits at once; a process that still holds its stdout (like a peer rank)
        # writes the failure after the main loop's 5 s select timed out. exit.json and
        # export.log must still carry it.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            venv = root / "venv"
            (venv / "bin").mkdir(parents=True)
            (venv / "bin/python").symlink_to(sys.executable)
            (venv / "bin/ignition").write_text(
                "import os, time\n"
                "print('b12x failed moe.decode: 436/2806 ready', flush=True)\n"
                "if os.fork() == 0:\n"
                "    time.sleep(6)\n"
                "    os.write(1, b'RuntimeError: peer rank 3 failed\\n')\n"
                "    os._exit(0)\n"
                "os._exit(1)\n"
            )
            argv = root / "argv.json"
            argv.write_text(json.dumps(["debug-serve", "m"]))
            config = root / "flare.toml"
            config.write_text("")
            run_dir, receipts = root / "run", root / "receipts"
            orig = SUP.check_gpus, SUP.check_free_space
            SUP.check_gpus = lambda **_: []
            SUP.check_free_space = lambda *_: 999.0
            try:
                rc = SUP.main([
                    "--argv", str(argv), "--config", str(config), "--venv", str(venv),
                    "--run-dir", str(run_dir), "--receipt-dir", str(receipts),
                    "--kernel-cache", str(root / "kc"), "--loop-prefix", str(root),
                    "--free-space-path", str(root),
                    "--allow-no-p5-forecast", "--stall-seconds", "0",
                ])
            finally:
                SUP.check_gpus, SUP.check_free_space = orig
            self.assertEqual(rc, 1)
            exit_json = json.loads((receipts / "exit.json").read_text())
            self.assertIn("RuntimeError: peer rank 3 failed", exit_json["last_lines"])
            self.assertIn(b"RuntimeError: peer rank 3 failed", (run_dir / "export.log").read_bytes())

    def test_cli_refuses_bare_flag_and_fleet_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_argv = Path(tmp) / "bad.json"
            bad_argv.write_text(json.dumps(["export", "m", "--gpus", "0-3", "--dp-ep", "--max-concurrency", "64"]))
            res = subprocess.run(
                [sys.executable, str(PREFLIGHT_PATH), "--argv", str(bad_argv), "--venv", tmp],
                capture_output=True, text=True, env=_clean_env(),
            )
            self.assertEqual(res.returncode, 2)
            payload = json.loads(res.stdout)
            self.assertFalse(payload["ok"])
            self.assertIn("--max-concurrency-per-rank", payload["failed"])

            c256_argv = Path(tmp) / "c256.json"
            c256_argv.write_text(json.dumps(["export", "m", "--gpus", "0-3", "--dp-ep", "--max-concurrency-per-rank", "64"]))
            res2 = subprocess.run(
                [
                    sys.executable, str(PREFLIGHT_PATH),
                    "--argv", str(c256_argv), "--venv", tmp,
                    "--expected-fleet-concurrency", "512",
                ],
                capture_output=True, text=True, env=_clean_env(),
            )
            self.assertEqual(res2.returncode, 2)
            payload2 = json.loads(res2.stdout)
            self.assertFalse(payload2["ok"])
            self.assertIn("64/rank · C256 fleet", payload2["failed"])
            self.assertIn("expected C512", payload2["failed"])

    def test_scripts_syntax_and_legacy_env_refusal(self):
        for script in (RUN_SH_PATH, BUILD_VENV_PATH, KIT_DIR / "watch_export.sh"):
            syn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(syn.returncode, 0, f"{script}: {syn.stderr}")
        for py_file in (PREFLIGHT_PATH, SUPERVISOR_PATH, CATALOG_DRYRUN_PATH, P5_FORECAST_PATH,
                        DISK_FORECAST_PATH, P4_COMPILE_CHECK_PATH):
            comp = subprocess.run([sys.executable, "-m", "py_compile", str(py_file)], capture_output=True, text=True)
            self.assertEqual(comp.returncode, 0, f"{py_file}: {comp.stderr}")
        for old_env, value, expected in (
            ("MAX_CONCURRENCY", "32", "MAX_CONCURRENCY_PER_RANK"),
            ("NARROW_LANES", "32", "NARROW_MAX_FLEET_CONCURRENCY"),
            ("ALLOW_TUNING_ENV", "1", "TUNING_ENV_ALLOW"),
            ("EP_SHADOW_EXPERTS", "4", "REUSE_WEIGHTS=0"),
            ("EP_SHADOW_LAYER_EXPERTS", "k4", "REUSE_WEIGHTS=0"),
        ):
            res = subprocess.run(["bash", str(RUN_SH_PATH)], capture_output=True, text=True, env=_run_sh_env(**{old_env: value}))
            self.assertEqual(res.returncode, 2)
            self.assertIn(expected, res.stderr)

    def test_disk_forecast_fresh_shadow_reuse_and_debug_serve(self):
        with tempfile.TemporaryDirectory() as tmp:
            cc = Path(tmp) / "core"
            key = "org_2FModel"
            entry = cc / "models" / key / "e1"
            (entry / "weights").mkdir(parents=True)
            (entry / "deployments").mkdir()
            (cc / "refs").mkdir()
            (cc / "refs" / key).write_text("e1")
            gib = 1 << 30
            with (entry / "weights" / "w.safetensors").open("wb") as fh:
                fh.truncate(3 * gib)
            os.link(entry / "weights" / "w.safetensors", entry / "weights" / "w2.safetensors")  # counted once
            with (entry / "deployments" / "d.bin").open("wb") as fh:
                fh.truncate(gib)
            common = dict(core_cache_source=cc, model="org/Model@abc", world=4, free_path=Path(tmp), reserve_gib=200)
            fresh = DF.forecast(mode="export", reuse_weights=False, shadow_experts=4, **common)
            self.assertEqual(fresh["parts_gib"], {"fresh_weights": 3.0, "shadow_experts": 12.0, "deployments": 1.0,
                                                  "kernel_cache_growth": 10.0})
            self.assertEqual(fresh["peak_gib"], 26.0)
            self.assertEqual(fresh["min_free_gib"], 226)
            elastic_k4 = DF.forecast(
                mode="export", reuse_weights=False, shadow_experts=14, shadow_layer_experts="k4", **common
            )
            self.assertEqual(elastic_k4["parts_gib"]["shadow_experts"], 12.0)
            self.assertEqual(elastic_k4["peak_gib"], 26.0)
            elastic_vec = DF.forecast(
                mode="export", reuse_weights=False, shadow_experts=14, shadow_layer_experts="2,0,4,2", **common
            )
            self.assertEqual(elastic_vec["parts_gib"]["shadow_experts"], 6.0)
            for bad_spec in ("bad", "2,,4", ",4"):
                with self.assertRaises(SystemExit):
                    DF.forecast(
                        mode="export", reuse_weights=False, shadow_experts=14, shadow_layer_experts=bad_spec, **common
                    )
            reuse = DF.forecast(mode="export", reuse_weights=True, shadow_experts=0, **common)
            self.assertEqual(reuse["peak_gib"], 11.0)
            serve = DF.forecast(mode="debug-serve", reuse_weights=False, shadow_experts=4, **common)
            self.assertEqual(serve["peak_gib"], 10.0)
            with self.assertRaises(SystemExit):
                DF.forecast(mode="export", reuse_weights=False, shadow_experts=0,
                            **{**common, "core_cache_source": Path(tmp) / "missing"})

    def test_disk_forecast_min_free_override_and_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            cc = Path(tmp) / "core"
            key = "org_2FModel"
            entry = cc / "models" / key / "e1"
            (entry / "weights").mkdir(parents=True)
            (entry / "deployments").mkdir()
            (cc / "refs").mkdir()
            (cc / "refs" / key).write_text("e1")
            gib = 1 << 30
            with (entry / "weights" / "w.safetensors").open("wb") as fh:
                fh.truncate(int(1.5 * gib))
            common = dict(core_cache_source=cc, model="org/Model@abc", world=4, free_path=Path(tmp), reserve_gib=200)

            default_fc = DF.forecast(mode="export", reuse_weights=False, shadow_experts=0, **common)
            self.assertEqual(default_fc["peak_gib"], 11.5)
            self.assertEqual(default_fc["min_free_gib"], 212)
            self.assertNotIn("forecast_min_free_gib", default_fc)

            # Fractional peak 11.5 GiB must refuse MIN_FREE_GIB=11 (no integer truncation bypass).
            with self.assertRaises(SystemExit) as ctx:
                DF.forecast(mode="export", reuse_weights=False, shadow_experts=0, min_free_gib=11, **common)
            self.assertIn("below predicted peak 11.5 GiB", str(ctx.exception))

            # Slightly-above-integer peak (11.04 GiB, rounds to 11.0) must show 3-decimal peak on refusal.
            with (entry / "weights" / "w.safetensors").open("wb") as fh:
                fh.truncate(int(1.04 * gib))
            with self.assertRaises(SystemExit) as ctx:
                DF.forecast(mode="export", reuse_weights=False, shadow_experts=0, min_free_gib=11, **common)
            self.assertIn("below predicted peak 11.040 GiB", str(ctx.exception))

            with (entry / "weights" / "w.safetensors").open("wb") as fh:
                fh.truncate(int(1.5 * gib))
            st = os.statvfs(tmp)
            free_gib = st.f_bavail * st.f_frsize / float(gib)
            too_high = int(free_gib) + 500
            tight = DF.forecast(mode="export", reuse_weights=False, shadow_experts=0, min_free_gib=too_high, **common)
            self.assertEqual(tight["min_free_gib"], too_high)
            self.assertEqual(tight["forecast_min_free_gib"], 212)
            self.assertFalse(tight["fits"])

            if free_gib >= 12.0:
                fits_override = DF.forecast(mode="export", reuse_weights=False, shadow_experts=0, min_free_gib=12, **common)
                self.assertEqual(fits_override["min_free_gib"], 12)
                self.assertEqual(fits_override["forecast_min_free_gib"], 212)
                self.assertTrue(fits_override["fits"])

            for bad_min in (-1, True, False):
                with self.assertRaises(SystemExit):
                    DF.forecast(mode="export", reuse_weights=False, shadow_experts=0, min_free_gib=bad_min, **common)
            for bad_res in (-1.0, float("nan"), float("inf"), True):
                with self.assertRaises(SystemExit):
                    DF.forecast(
                        mode="export", reuse_weights=False, shadow_experts=0,
                        **{**common, "reserve_gib": bad_res},
                    )

    def test_supervisor_debug_serve_listen_smoke_and_stop(self):
        fake_ignition = (
            "import http.server, json, os, signal, sys, threading\n"
            "status = int(os.environ.get('FAKE_CHAT_STATUS', '200'))\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "    def log_message(self, *a):\n"
            "        pass\n"
            "    def _send(self, code, payload):\n"
            "        body = json.dumps(payload).encode()\n"
            "        self.send_response(code)\n"
            "        self.send_header('Content-Length', str(len(body)))\n"
            "        self.end_headers()\n"
            "        self.wfile.write(body)\n"
            "    def do_GET(self):\n"
            "        self._send(200, {'data': [{'id': 'fake-model'}]})\n"
            "    def do_POST(self):\n"
            "        self.rfile.read(int(self.headers['Content-Length']))\n"
            "        self._send(status, {'choices': [{'message': {'content': '42'}, 'finish_reason': 'stop'}]})\n"
            "srv = http.server.HTTPServer(('127.0.0.1', 0), H)\n"
            "signal.signal(signal.SIGTERM, lambda *a: (print('Stopped; every rank drained', flush=True), os._exit(0)))\n"
            "print(f'Listening on 127.0.0.1:{srv.server_address[1]}', flush=True)\n"
            "srv.serve_forever()\n"
        )
        from unittest import mock

        for chat_status, want_rc in ((200, 0), (500, 1)):
            with self.subTest(chat_status=chat_status), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                venv_bin = root / "venv" / "bin"
                venv_bin.mkdir(parents=True)
                (venv_bin / "python").symlink_to(sys.executable)
                (venv_bin / "ignition").write_text(fake_ignition)
                kc = root / "kc"
                kc.mkdir()
                toml = root / "dserve.toml"
                toml.write_text(f'[paths]\nkernel_cache = "{kc}"\n')
                argv = root / "debug-serve-argv.json"
                argv.write_text(json.dumps(["debug-serve", "m", "--port", "0"]))
                out = root / "out"
                with mock.patch.object(SUP, "check_gpus", return_value=[]), \
                        mock.patch.dict(os.environ, {"FAKE_CHAT_STATUS": str(chat_status)}):
                    rc = SUP.main([
                        "--argv", str(argv), "--config", str(toml), "--venv", str(root / "venv"),
                        "--run-dir", str(root / "run"), "--receipt-dir", str(out), "--kernel-cache", str(kc),
                        "--allow-no-p5-forecast", "--min-free-gib", "0", "--debug-serve-smoke",
                        "--loop-prefix", str(root / "no-prefix"), "--free-space-path", str(root),
                    ])
                self.assertEqual(rc, want_rc)
                result = json.loads((out / "exit.json").read_text())["debug_serve"]
                self.assertTrue(result["stopped_by_supervisor"])
                self.assertEqual(result["ok"], want_rc == 0)
                smoke = json.loads((out / "smoke.json").read_text())
                self.assertEqual(smoke.get("content") == "42", want_rc == 0)
                port = int(result["listening"].rsplit(":", 1)[1])
                import socket
                with socket.socket() as s:
                    self.assertNotEqual(s.connect_ex(("127.0.0.1", port)), 0, "listener outlived the supervisor")

    def test_p5_forecast_readonly_cache_view_and_diagnostics(self):
        import hashlib
        import sqlite3

        def _canon_digest(obj) -> str:
            raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            return hashlib.sha256(raw).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            kc = Path(tmp) / "kc"
            prep = kc / "b12x/preparation"
            prep.mkdir(parents=True)

            own_ident = {
                "schema_version": 23,
                "tuning_cache_version": 1,
                "measurement": "stream_gated_events_v3",
                "namespace": {"workload_schema": "deepseek41"},
                "compute_capability": [12, 0],
                "sm_count": 188,
            }
            donor_ident = {
                **own_ident,
                "namespace": {"workload_schema": "deepseek41", "checkpoint": "old-ckpt-1"},
            }
            unb_ident = {
                **own_ident,
                "namespace": {"workload_schema": "deepseek41", "checkpoint": "old-ckpt-2"},
            }
            stem = _canon_digest(own_ident)
            donor_stem = _canon_digest(donor_ident)
            unbackfilled_stem = _canon_digest(unb_ident)

            (prep / f"{stem}.json").write_text(
                json.dumps({
                    "identity": own_ident,
                    "records": {"k_own": {"assignment": {"x": 1}, "config": {"x": 1}, "coverage": {}}},
                })
            )
            (prep / f"{donor_stem}.json").write_text(
                json.dumps({
                    "identity": donor_ident,
                    "records": {"k_donor": {"assignment": {"x": 2}, "config": {"x": 2}, "coverage": {}}},
                })
            )
            (prep / f"{unbackfilled_stem}.json").write_text(
                json.dumps({"identity": unb_ident, "records": {}})
            )

            # Build WAL-mode donor SQLite DB with exact b12x production schema.
            donor_db = prep / f"{donor_stem}.progress.sqlite3"
            conn = sqlite3.connect(str(donor_db))
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("CREATE TABLE discoveries_v1 (key TEXT PRIMARY KEY, payload TEXT)")
            conn.execute("CREATE TABLE races_v1 (key TEXT PRIMARY KEY, payload TEXT)")
            conn.execute("CREATE TABLE ledger_v1 (id INTEGER PRIMARY KEY, payload TEXT)")
            conn.execute(
                "CREATE TABLE restore_v1 (identity TEXT, config TEXT, programs TEXT, latency_us REAL, ledger_id INTEGER)"
            )
            conn.execute("CREATE TABLE artifacts_v1 (program TEXT PRIMARY KEY, digest TEXT)")
            conn.execute("INSERT INTO discoveries_v1 VALUES ('dkey1', '{\"identity\": \"id1\", \"programs\": []}')")
            conn.execute("INSERT INTO ledger_v1 VALUES (1, '{}')")
            conn.execute("INSERT INTO restore_v1 VALUES ('rid1', 'ck1', 'triton:p1', 12.5, 3)")
            conn.execute("INSERT INTO artifacts_v1 VALUES ('p1', 'sha256_p1')")
            conn.commit()
            conn.close()

            # Build an unbackfilled donor DB (ledger_v1 populated, restore_v1 empty).
            unb_db = prep / f"{unbackfilled_stem}.progress.sqlite3"
            conn2 = sqlite3.connect(str(unb_db))
            conn2.execute("CREATE TABLE ledger_v1 (id INTEGER PRIMARY KEY, payload TEXT)")
            conn2.execute(
                "CREATE TABLE restore_v1 (identity TEXT, config TEXT, programs TEXT, latency_us REAL, ledger_id INTEGER)"
            )
            conn2.execute("INSERT INTO ledger_v1 VALUES (1, '{}')")
            conn2.commit()
            conn2.close()

            before_files = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in prep.iterdir())
            cc, sm = P5.detect_cache_silicon(kc)
            self.assertEqual((cc, sm), ((12, 0), 188))

            view = P5.ReadOnlyCacheView(
                kc,
                namespace={"workload_schema": "deepseek41", "checkpoint": "new-ckpt"},
                capability=(12, 0),
                sm_count=188,
                cache_policy="cold",
                tuning_cache_version=1,
            )
            try:
                self.assertEqual(view.get_selection("k_own")["assignment"], {"x": 1})
                self.assertEqual(view.get_selection("k_donor")["assignment"], {"x": 2})
                self.assertEqual(view.load_discovery("dkey1")["identity"], "id1")
                restored = view.restore_candidates("rid1")
                self.assertEqual(list(restored.keys()), ["ck1"])
                self.assertEqual(restored["ck1"][0][0], "triton:p1")
                self.assertEqual(restored["ck1"][0][1], 12.5)
                self.assertEqual(view.artifact_digests(("p1",)), {"p1": "sha256_p1"})
                unb_names = [entry["database"] for entry in view.unbackfilled_donors]
                self.assertIn(unb_db.name, unb_names)
                self.assertNotIn(donor_db.name, unb_names)
            finally:
                view.close()
            after_files = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in prep.iterdir())
            self.assertEqual(before_files, after_files)

    def test_run_p5_cache_forecast_and_gate_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_venv = root / "venv"
            (fake_venv / "bin").mkdir(parents=True)
            os.symlink(sys.executable, fake_venv / "bin/python")
            out_json = root / "p5-forecast.json"

            ok_script = root / "ok_p5.py"
            ok_script.write_text(
                "import json\n"
                "print(json.dumps({'ok': True, 'obligations': {'tunable': 100, 'cached': 90, 'restored_full': 5, "
                "'restored_partial': 2, 'remeasure_cold': 3, 'zero_measurement': 95, 'will_measure': 5, 'reuse_pct': 95.0}, "
                "'candidates': {'total_tunable': 1000, 'cached': 900, 'restored': 50, 'digest_pending': 0, 'remeasure': 50}, "
                "'remeasure_obligations': [{'name': 'ob0'}]}))\n"
            )
            res = PF.run_p5_cache_forecast(
                fake_venv,
                ["export", "m"],
                script_path=ok_script,
                forecast_out=out_json,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["obligations"]["will_measure"], 5)
            self.assertEqual(res["remeasure_obligations_count"], 1)
            self.assertTrue(out_json.is_file())

            fail_script = root / "fail_p5.py"
            fail_script.write_text(
                "import json\n"
                "print(json.dumps({'ok': False, 'gate_failures': ['will_measure=500 > max_remeasure_obligations=50']}))\n"
                "raise SystemExit(2)\n"
            )
            with self.assertRaises(PF.Fail) as ctx:
                PF.run_p5_cache_forecast(
                    fake_venv,
                    ["debug-serve", "m"],
                    max_remeasure_obligations=50,
                    script_path=fail_script,
                )
            self.assertIn("will_measure=500", str(ctx.exception))

    def test_debug_serve_preflight_and_supervisor_p5_enforcement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kc = root / "kc"
            kc.mkdir()
            toml = root / "dserve.toml"
            toml.write_text(f'[preparation]\nautotune_effort = "default"\n[paths]\nkernel_cache = "{kc}"\n')
            info = PF.check_toml(toml, command_kind="debug-serve")
            self.assertEqual(info["kernel_cache"], str(kc.resolve()))
            self.assertIsNone(info["core_cache"])

            # debug-serve argv still rejects bare --max-concurrency under --dp-ep.
            bad_ds = root / "bad_ds.json"
            bad_ds.write_text(json.dumps(["debug-serve", "m", "--gpus", "0-3", "--dp-ep", "--max-concurrency", "256"]))
            res = subprocess.run(
                [sys.executable, str(PREFLIGHT_PATH), "--argv", str(bad_ds), "--venv", tmp],
                capture_output=True, text=True, env=_clean_env(),
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("--max-concurrency-per-rank", json.loads(res.stdout)["failed"])

            # supervisor refuses to take GPUs if preflight.json lacks a completed P5 forecast.
            good_ds = root / "good_ds.json"
            good_ds.write_text(json.dumps(["debug-serve", "m", "--gpus", "0-3", "--dp-ep", "--max-concurrency-per-rank", "256"]))
            pf_no_p5 = root / "preflight.json"
            pf_no_p5.write_text(json.dumps({"ok": True, "gates": {"clean_env": True}, "detail": {}}))
            sup_res = subprocess.run(
                [
                    sys.executable, str(SUPERVISOR_PATH),
                    "--argv", str(good_ds),
                    "--config", str(toml),
                    "--venv", tmp,
                    "--run-dir", str(root / "run"),
                    "--receipt-dir", str(root / "out"),
                    "--kernel-cache", str(kc),
                    "--preflight-json", str(pf_no_p5),
                ],
                capture_output=True, text=True, env=_clean_env(),
            )
            self.assertNotEqual(sup_res.returncode, 0)
            self.assertIn("lacks a completed P5 cache forecast", sup_res.stderr)

    def test_collective_rank_query_and_job_rewrite(self):
        orig_query = {
            "operation": "all_reduce",
            "world_size": 4,
            "rank": 0,
            "alternatives": {
                "pull": {
                    "surface": "OneshotAllReduce.all_reduce",
                    "world_size": 4,
                    "rank": 0,
                    "topology": "pcie",
                    "call": {"device_index": 2, "threads": 128},
                    "setup": {"device_index": 2, "slots": 2},
                },
                "twoshot": {
                    "surface": "PCIeTwoShotBF16.all_reduce",
                    "world_size": 4,
                    "rank": 0,
                    "topology": "pcie",
                    "call": {"threads": 256},
                    "setup": {},
                },
            },
            "inplace": False,
        }
        rewritten = P5._rewrite_collective_query_for_rank(orig_query, rank=3, device_index=5)
        self.assertEqual(orig_query["rank"], 0)
        self.assertEqual(orig_query["alternatives"]["pull"]["call"]["device_index"], 2)
        self.assertEqual(rewritten["rank"], 3)
        self.assertEqual(rewritten["alternatives"]["pull"]["rank"], 3)
        self.assertEqual(rewritten["alternatives"]["pull"]["call"]["device_index"], 5)
        self.assertEqual(rewritten["alternatives"]["pull"]["setup"]["device_index"], 5)
        self.assertEqual(rewritten["alternatives"]["twoshot"]["rank"], 3)
        self.assertNotIn("device_index", rewritten["alternatives"]["twoshot"]["call"])

        # Stub b12x._lib.compile_pool.CompileJob to test job rewriting hermetically.
        from types import ModuleType
        from unittest.mock import patch

        class FakeCompileJob:
            DEVICE_ORDINAL = object()

            def __init__(self, factory, args, kwargs):
                self.factory = factory
                self.args = tuple(args)
                self.kwargs = tuple(sorted(kwargs.items()))

            @classmethod
            def create(cls, factory, *args, **kwargs):
                return cls(factory, args, kwargs)

        fake_mod = ModuleType("b12x._lib.compile_pool")
        fake_mod.CompileJob = FakeCompileJob
        with patch.dict(sys.modules, {"b12x._lib.compile_pool": fake_mod}):
            j_oneshot = FakeCompileJob.create(
                "b12x.comm.pcie._oneshot_preparation:compile_oneshot_surface",
                {"rank": 0, "call": {"device_index": 0}, "setup": {"device_index": 0}},
                FakeCompileJob.DEVICE_ORDINAL,
            )
            j_oneshot_r2 = P5._rewrite_collective_job_for_rank(j_oneshot, rank=2, device_index=4)
            self.assertEqual(j_oneshot_r2.args[0]["rank"], 2)
            self.assertEqual(j_oneshot_r2.args[0]["call"]["device_index"], 4)
            self.assertEqual(j_oneshot_r2.args[0]["setup"]["device_index"], 4)
            self.assertIs(j_oneshot_r2.args[1], FakeCompileJob.DEVICE_ORDINAL)

            j_gather = FakeCompileJob.create(
                "b12x.comm.pcie._runtime_gather_cute:compile_selected_gather",
                4, 0, 32320, 256, 8, 0, "recursive_pix_last",
            )
            j_gather_r3 = P5._rewrite_collective_job_for_rank(j_gather, rank=3, device_index=5)
            self.assertEqual(j_gather_r3.args, (4, 3, 32320, 256, 8, 0, "recursive_pix_last"))

    def test_snapshot_and_safetensors_vision_meta_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            hub = Path(tmp) / "hub"
            rev = "1bae0e1088993b9b82de08f59de5be5a34e42170"
            snap = hub / "models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots" / rev
            snap.mkdir(parents=True)
            (snap / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
            (snap / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "vision.patch_embed.proj.weight": "vision.safetensors",
                            "vision.patch_embed.proj.bias": "vision.safetensors",
                            "aligner.w1.bias": "vision.safetensors",
                            "model.layers.0.weight": "text.safetensors",
                        }
                    }
                )
            )
            header = json.dumps(
                {
                    "__metadata__": {"format": "pt"},
                    "vision.patch_embed.proj.weight": {"dtype": "BF16", "shape": [1024, 588], "data_offsets": [0, 0]},
                    "vision.patch_embed.proj.bias": {"dtype": "BF16", "shape": [1024], "data_offsets": [0, 0]},
                    "aligner.w1.bias": {"dtype": "F32", "shape": [5120], "data_offsets": [0, 0]},
                    "other.tensor": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 0]},
                }
            ).encode("utf-8")
            # Write ONLY the 8-byte length prefix + JSON header (zero tensor bytes).
            (snap / "vision.safetensors").write_bytes(len(header).to_bytes(8, "little") + header)

            resolved = P5._resolve_snapshot_dir(
                f"deepseek-ai/DeepSeek-V4.1-Flash-1017@{rev}", hub
            )
            self.assertEqual(resolved, snap)
            meta = P5._read_safetensors_vision_meta(resolved)
            self.assertEqual(
                meta,
                {
                    "vision.patch_embed.proj.weight": ((1024, 588), "bfloat16"),
                    "vision.patch_embed.proj.bias": ((1024,), "bfloat16"),
                    "aligner.w1.bias": ((5120,), "float32"),
                },
            )

    def test_reuse_probe_resolves_development_publisher_and_offline_env_toolchain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_dir = root / "off"
            cfg_dir.mkdir()
            cfg = cfg_dir / "flare.toml"
            core = cfg_dir / "unified-core"
            hub = root / "hub"
            core.mkdir()
            hub.mkdir()
            cfg.write_text(f'[paths]\nhub_cache = "{hub}"\ncore_cache = "{core}"\n')
            pub = cfg_dir / "development-publisher.json"
            pub.write_text(json.dumps([{"name": "dev", "namespace": "dev", "public_key": "deadbeef"}]))

            self.assertEqual(PF._resolve_publisher_json(None, config_path=cfg, core_cache=core), pub)
            self.assertEqual(PF._resolve_publisher_json(None, config_path=None, core_cache=core), pub)

            # Build a fake venv + stub ignition/flare_heliopause modules to verify check_reuse_probe
            # forwards development_publisher from the real config directory instead of /tmp.
            fake_venv = root / "venv"
            (fake_venv / "bin").mkdir(parents=True)
            os.symlink(sys.executable, fake_venv / "bin/python")
            stubs = root / "stubs"
            (stubs / "ignition/cli").mkdir(parents=True)
            (stubs / "ignition/__init__.py").write_text("")
            (stubs / "ignition/cli/__init__.py").write_text("")
            (stubs / "ignition/cli/config.py").write_text(
                "from pathlib import Path\n"
                "class Configuration:\n"
                "    def __init__(self, path): self.path = Path(path)\n"
                "    @classmethod\n"
                "    def load(cls, path): return cls(path)\n"
            )
            (stubs / "ignition/cli/publishing.py").write_text(
                "import json\n"
                "from pathlib import Path\n"
                "def _public_profiles(args, cfg):\n"
                "    dev = getattr(args, 'development_publisher', None) or (cfg.path.parent / 'development-publisher.json')\n"
                "    p = Path(dev)\n"
                "    if not p.is_file(): raise ValueError('core signer is not a configured publisher')\n"
                "    return json.loads(p.read_text())\n"
            )
            (stubs / "flare_heliopause.py").write_text(
                "import json\n"
                "class _Src:\n"
                "    def metadata(self): return b'x' * 12345\n"
                "def export_reuse_weights(core_cache, model_id, profiles_json):\n"
                "    profs = json.loads(profiles_json)\n"
                "    assert profs and profs[0]['namespace'] == 'dev'\n"
                "    return _Src()\n"
            )
            nbytes = PF.check_reuse_probe(
                fake_venv, core, hub, "deepseek-ai/DeepSeek-V4.1-Flash-1017@abc",
                config_path=cfg, pythonpath=str(stubs),
            )
            self.assertEqual(nbytes, 12345)

            # Also verify _offline_cpu_env preserves CUDA_HOME/TRITON_LIBDEVICE_PATH while hiding GPUs.
            from unittest.mock import patch

            with patch.dict(
                os.environ,
                {
                    "CUDA_HOME": "/usr/local/cuda",
                    "TRITON_LIBDEVICE_PATH": "/usr/local/cuda/nvvm/libdevice/libdevice.10.bc",
                    "B12X_FORCE_TEST": "1",
                },
                clear=False,
            ):
                env = PF._offline_cpu_env()
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
                self.assertEqual(env["HF_HUB_OFFLINE"], "1")
                self.assertEqual(env["CUDA_HOME"], "/usr/local/cuda")
                self.assertEqual(env["TRITON_LIBDEVICE_PATH"], "/usr/local/cuda/nvvm/libdevice/libdevice.10.bc")
                self.assertNotIn("B12X_FORCE_TEST", env)

    def test_p5_make_pool_honors_interleaved_kv_pages_and_legacy_fallback(self):
        from dataclasses import dataclass
        from types import ModuleType, SimpleNamespace
        from unittest.mock import patch

        class FakeTensor:
            def __init__(self, shape, dtype, device, *, strides=None, storage=None, offset=0, data=None):
                self.shape = tuple(shape)
                self.dtype = dtype
                self.device = device
                if strides is None:
                    if len(self.shape) == 2:
                        strides = (self.shape[1], 1)
                    elif len(self.shape) == 1:
                        strides = (1,)
                    else:
                        strides = ()
                self._strides = tuple(strides)
                self._storage = self if storage is None else storage
                self._offset = offset
                self._data = data

            def stride(self):
                return self._strides

            def __getitem__(self, idx):
                row_idx, col_slice = idx
                assert row_idx == slice(None) and isinstance(col_slice, slice)
                start = 0 if col_slice.start is None else col_slice.start
                stop = self.shape[1] if col_slice.stop is None else col_slice.stop
                return FakeTensor(
                    (self.shape[0], stop - start),
                    self.dtype,
                    self.device,
                    strides=self._strides,
                    storage=self._storage,
                    offset=self._offset + start,
                )

        fake_torch = SimpleNamespace(
            uint8="uint8",
            int64="int64",
            empty=lambda shape, dtype, device: FakeTensor(shape, dtype, device),
            tensor=lambda values, dtype, device: FakeTensor((len(values),), dtype, device, data=tuple(values)),
        )

        @dataclass(frozen=True)
        class FakePlane:
            name: str
            offset: int
            nbytes: int

        @dataclass(frozen=True)
        class FakePool:
            backing: object
            layout: object
            memory_capacity: object
            pages: dict
            reserved_backing: object
            config: object
            kv_slab: object = None
            page_planes: tuple = ()

        layout_calls = []

        def fake_continuation_layout(mcfg, *, dspark=False, dfly2=False, interleaved_kv_pages=False):
            layout_calls.append((dspark, dfly2, interleaved_kv_pages))
            return SimpleNamespace(row_bytes=3043840, interleaved=interleaved_kv_pages)

        fake_planes = (
            FakePlane("layer2.latent_page", 0, 18432),
            FakePlane("layer2.index_page", 18432, 4352),
            FakePlane("layer20.latent_page", 68608, 36864),
            FakePlane("layer20.index_page", 105472, 8704),
        )
        fake_slab_bytes = 113920

        pool_mod = ModuleType("hyperflare_recipes.recipes.deepseek41.pool")
        pool_mod.ContinuationPool = FakePool
        pool_mod.continuation_layout = fake_continuation_layout
        pool_mod.page_specs = lambda mcfg: [(p.name, (p.nbytes,)) for p in fake_planes]
        pool_mod.interleaved_page_layout = lambda mcfg: (fake_planes, fake_slab_bytes)

        fake_modules = {
            "hyperflare_recipes": ModuleType("hyperflare_recipes"),
            "hyperflare_recipes.recipes": ModuleType("hyperflare_recipes.recipes"),
            "hyperflare_recipes.recipes.deepseek41": ModuleType("hyperflare_recipes.recipes.deepseek41"),
            "hyperflare_recipes.recipes.deepseek41.pool": pool_mod,
        }
        with patch.dict(sys.modules, fake_modules):
            # Interleaved mode (including pages=1): single [pages, 113920] slab and strided views.
            ipool = P5._make_pool(
                fake_torch, object(), 16, 1, "cuda:0", 16, dspark=True, interleaved_kv_pages=True
            )
            self.assertIsNotNone(ipool.kv_slab)
            self.assertEqual(ipool.kv_slab.shape, (1, fake_slab_bytes))
            self.assertEqual(ipool.page_planes, fake_planes)
            self.assertEqual(ipool.memory_capacity._data, (16, 1))
            self.assertEqual(layout_calls[-1], (True, False, True))
            for plane in fake_planes:
                view = ipool.pages[plane.name]
                self.assertEqual(view.shape, (1, plane.nbytes))
                self.assertEqual(view.stride(), (fake_slab_bytes, 1))
                self.assertIs(view._storage, ipool.kv_slab)
                self.assertEqual(view._offset, plane.offset)

            # Split mode (default): contiguous per-plane buffers, no kv_slab, and legacy continuation_layout compat.
            legacy_calls = []
            pool_mod.continuation_layout = lambda mcfg, *, dspark=False: (
                legacy_calls.append(dspark) or SimpleNamespace(row_bytes=3043840)
            )
            spool = P5._make_pool(fake_torch, object(), 16, 544, "cuda:0", 16, dspark=True)
            self.assertIsNone(spool.kv_slab)
            self.assertEqual(spool.page_planes, ())
            self.assertEqual(spool.memory_capacity._data, (16, 544))
            self.assertEqual(legacy_calls, [True])
            for plane in fake_planes:
                buf = spool.pages[plane.name]
                self.assertEqual(buf.shape, (544, plane.nbytes))
                self.assertEqual(buf.stride(), (plane.nbytes, 1))

            # Strict bool guard matches ContinuationPool.allocate.
            with self.assertRaises(TypeError):
                P5._make_pool(fake_torch, object(), 16, 1, "cuda:0", 16, interleaved_kv_pages=1)

    def test_run_sh_debug_serve_and_combined_flag_argv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_venv = root / "venv"
            (fake_venv / "bin").mkdir(parents=True)
            os.symlink(sys.executable, fake_venv / "bin/python")

            def _emit(subdir: str, **extra_env: str) -> list[str]:
                out_dir = root / subdir / "out"
                subprocess.run(
                    ["bash", str(RUN_SH_PATH)],
                    capture_output=True,
                    text=True,
                    env=_run_sh_env(
                        DRY="1",
                        VENV=str(fake_venv),
                        DEBUG_VENV=str(fake_venv),
                        OUT=str(out_dir),
                        RUN_DIR=str(root / subdir / "run"),
                        CONFIG_TOML=str(root / subdir / "flare.toml"),
                        RUNTIME_REPO=str(root / "missing-rt"),
                        RECIPES_REPO=str(root / "missing-rc"),
                        **extra_env,
                    ),
                )
                return json.loads((out_dir / f"{extra_env.get('MODE_FILE', 'export')}-argv.json").read_text())

            ds_argv = _emit("debug-serve", DEBUG_SERVE="1", MODE_FILE="debug-serve", DEBUG_SERVE_PORT="18470")
            self.assertEqual(ds_argv[0], "debug-serve")
            self.assertEqual(ds_argv[ds_argv.index("--host") + 1], "127.0.0.1")
            self.assertEqual(ds_argv[ds_argv.index("--port") + 1], "18470")
            self.assertNotIn("--reuse-weights", ds_argv)

            knobs_argv = _emit(
                "knobs",
                PREFILL_EP_DISPATCH_CODEC="mxfp4",
                PREFILL_EP_COMBINE_CODEC="mxfp8",
                PREFILL_DMA_CODEC="bf16",
                FULL_4K_PACKED_PREFILL="1",
                PREFILL_W4A4_MX="1",
                PREFILL_W4A4_MX_P1_ONLY="1",
                DP_EP_PREFILL_TBO="1",
                DP_EP_VERIFY_TBO="1",
                DP_EP_COEXEC_PREFILL="1",
                REUSE_WEIGHTS="0",
                EP_SHADOW_EXPERTS="14",
                EP_SHADOW_LAYER_EXPERTS="k4",
                EP_SHADOW_PROFILE="prof",
            )
            self.assertEqual(knobs_argv[knobs_argv.index("--prefill-ep-dispatch-codec") + 1], "mxfp4")
            self.assertEqual(knobs_argv[knobs_argv.index("--prefill-ep-combine-codec") + 1], "mxfp8")
            self.assertEqual(knobs_argv[knobs_argv.index("--prefill-dma-codec") + 1], "bf16")
            for flag in ("--full-4k-packed-prefill", "--prefill-w4a4-mx", "--prefill-w4a4-mx-p1-only",
                         "--dp-ep-prefill-tbo", "--dp-ep-verify-tbo", "--dp-ep-coexec-prefill"):
                self.assertIn(flag, knobs_argv)
            self.assertNotIn("--reuse-weights", knobs_argv)
            self.assertEqual(knobs_argv[knobs_argv.index("--ep-shadow-experts") + 1], "14")
            self.assertEqual(knobs_argv[knobs_argv.index("--ep-shadow-layer-experts") + 1], "k4")
            self.assertEqual(knobs_argv[knobs_argv.index("--ep-shadow-profile") + 1], "prof")

            # Verify p5_cache_forecast defines set_ directly on _MetaAsCuda (PyTorch 2.14 validates
            # _FakeStorage in C++ before TorchFunctionMode.__torch_function__ runs) and preserves
            # underlying storage + offset + stride + _FakeStorage._ptr.
            p5_src = P5_FORECAST_PATH.read_text()
            self.assertIn("def set_(self, source=None, storage_offset=0, size=None, stride=None):", p5_src)
            self.assertIn("new_t.set_(storage, offset, size, stride)", p5_src)
            self.assertIn("wrapped._base_ptr = source._ptr", p5_src)
            self.assertIn("return args[0].set_(*args[1:], **(kwargs or {}))", p5_src)

    def test_run_sh_cp_sharded_kv_decode_knob_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_venv = root / "venv"
            (fake_venv / "bin").mkdir(parents=True)
            os.symlink(sys.executable, fake_venv / "bin/python")

            invalid_cases = [
                ("DP_EP_CP_PREFILL", {"DP_EP_CP_PREFILL": "true"}),
                ("DP_EP_CP_PREFILL", {"DP_EP_CP_PREFILL": "1", "GPUS": "0"}),
                ("DP_EP_CP_SHARDED_KV_DECODE", {"DP_EP_CP_SHARDED_KV_DECODE": "yes"}),
                (
                    "NARROW_MAX_FLEET_CONCURRENCY",
                    {
                        "DP_EP_CP_SHARDED_KV_DECODE": "1",
                        "NARROW_MAX_FLEET_CONCURRENCY": "0",
                    },
                ),
                (
                    "WORLD_SIZE",
                    {
                        "DP_EP_CP_SHARDED_KV_DECODE": "1",
                        "GPUS": "0-2",
                    },
                ),
            ]
            for expected_key, bad_env in invalid_cases:
                bad = subprocess.run(
                    ["bash", str(RUN_SH_PATH)],
                    capture_output=True,
                    text=True,
                    env=_run_sh_env(VENV=str(fake_venv), **bad_env),
                )
                self.assertEqual(bad.returncode, 2, f"{bad_env}: {bad.stderr}")
                self.assertIn(expected_key, bad.stderr, f"{bad_env}: {bad.stderr}")

            def _emit_argv(subdir: str, **extra_env: str) -> list[str]:
                out_dir = root / subdir / "out"
                run_dir = root / subdir / "run"
                cfg_toml = root / subdir / "flare.toml"
                subprocess.run(
                    ["bash", str(RUN_SH_PATH)],
                    capture_output=True,
                    text=True,
                    env=_run_sh_env(
                        DRY="1",
                        VENV=str(fake_venv),
                        OUT=str(out_dir),
                        RUN_DIR=str(run_dir),
                        CONFIG_TOML=str(cfg_toml),
                        RUNTIME_REPO=str(root / "missing-rt"),
                        RECIPES_REPO=str(root / "missing-rc"),
                        **extra_env,
                    ),
                )
                return json.loads((out_dir / "export-argv.json").read_text())

            default_argv = _emit_argv("default")
            self.assertNotIn("--dp-ep-cp-prefill", default_argv)
            self.assertNotIn("--dp-ep-cp-sharded-kv-decode", default_argv)

            standalone_argv = _emit_argv("standalone", DP_EP_CP_SHARDED_KV_DECODE="1")
            self.assertNotIn("--dp-ep-cp-prefill", standalone_argv)
            self.assertIn("--dp-ep-cp-sharded-kv-decode", standalone_argv)

            row8_argv = _emit_argv(
                "row8",
                DP_EP_CP_PREFILL="1",
                DP_EP_CP_SHARDED_KV_DECODE="1",
            )
            self.assertIn("--dp-ep-cp-prefill", row8_argv)
            self.assertIn("--dp-ep-cp-sharded-kv-decode", row8_argv)

    def test_run_sh_disk_fit_gate_refuses_dry_and_live_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_kit = root / "kit"
            fake_kit.mkdir()
            for name in ("run.sh", "pins.env", "disk_forecast.py"):
                os.symlink(KIT_DIR / name, fake_kit / name)
            (fake_kit / "preflight.py").write_text("print('{\"ok\": true}')\n")
            sup_marker = root / "supervisor-ran"
            (fake_kit / "supervisor.py").write_text(
                f"from pathlib import Path\nPath({str(sup_marker)!r}).write_text('ran')\n"
            )

            fake_venv = root / "venv"
            (fake_venv / "bin").mkdir(parents=True)
            os.symlink(sys.executable, fake_venv / "bin/python")

            core_src = root / "core-src"
            key = "org_2FModel"
            entry = core_src / "models" / key / "e1"
            (entry / "weights").mkdir(parents=True)
            (entry / "deployments").mkdir()
            (core_src / "refs").mkdir()
            (core_src / "refs" / key).write_text("e1")
            gib = 1 << 30
            with (entry / "weights" / "w.safetensors").open("wb") as fh:
                fh.truncate(int(1.5 * gib))

            kc_copy = root / "kc-copy"
            (kc_copy / "b12x" / "preparation").mkdir(parents=True)
            core_copy = root / "core-copy"
            core_copy.mkdir()

            st = os.statvfs(tmp)
            free_gib = st.f_bavail * st.f_frsize / float(gib)
            unreachable_gib = str(int(free_gib) + 500)

            def _run(subdir: str, **extra_env: str) -> tuple[subprocess.CompletedProcess[str], Path]:
                out_dir = root / subdir / "out"
                res = subprocess.run(
                    ["bash", str(fake_kit / "run.sh")],
                    capture_output=True,
                    text=True,
                    env=_run_sh_env(
                        WS=str(root),
                        OFF=str(root / "off"),
                        LOOP_DIR=str(root / "loop"),
                        HUB_CACHE=str(root / "hub"),
                        OUT=str(out_dir),
                        RUN_DIR=str(root / subdir / "run"),
                        CONFIG_TOML=str(root / subdir / "flare.toml"),
                        VENV=str(fake_venv),
                        CORE_CACHE_SRC=str(core_src),
                        CORE_CACHE=str(core_copy),
                        KERNEL_CACHE=str(kc_copy),
                        EXPORT_MODEL="org/Model@abc",
                        REUSE_WEIGHTS="0",
                        **extra_env,
                    ),
                )
                return res, out_dir

            # Invalid disk-gate env knobs fail fast before preflight.
            for expected_key, bad_env in (
                ("MIN_FREE_GIB", {"MIN_FREE_GIB": "-5"}),
                ("MIN_FREE_GIB", {"MIN_FREE_GIB": "12.5"}),
                ("MIN_FREE_GIB", {"MIN_FREE_GIB": "abc"}),
                ("ALLOW_LOW_DISK_DRY", {"ALLOW_LOW_DISK_DRY": "true"}),
                ("ALLOW_LOW_DISK_DRY", {"ALLOW_LOW_DISK_DRY": "2"}),
            ):
                bad, _ = _run(f"bad-{expected_key}-{next(iter(bad_env.values()))}", DRY="1", **bad_env)
                self.assertEqual(bad.returncode, 2, f"{bad_env}: {bad.stderr}")
                self.assertIn(expected_key, bad.stderr, f"{bad_env}: {bad.stderr}")

            # DRY=1 refuses with exit 2 when disk forecast has fits=false (#2641 c153948).
            dry_refused, out_refused = _run("dry-refused", DRY="1", DISK_RESERVE_GIB=unreachable_gib)
            self.assertEqual(dry_refused.returncode, 2, dry_refused.stdout + dry_refused.stderr)
            self.assertIn("fits=false", dry_refused.stdout)
            self.assertIn("REFUSED: disk forecast does not fit", dry_refused.stderr)
            fc_refused = json.loads((out_refused / "disk-forecast.json").read_text())
            self.assertFalse(fc_refused["fits"])
            self.assertFalse(sup_marker.exists())

            # DRY=1 + ALLOW_LOW_DISK_DRY=1 warns to stderr and exits 0 for diagnostic inspection.
            dry_warn, out_warn = _run(
                "dry-warn", DRY="1", ALLOW_LOW_DISK_DRY="1", DISK_RESERVE_GIB=unreachable_gib
            )
            self.assertEqual(dry_warn.returncode, 0, dry_warn.stdout + dry_warn.stderr)
            self.assertIn("fits=false", dry_warn.stdout)
            self.assertIn("DRY: stop before card checks", dry_warn.stdout)
            self.assertIn("WARNING: disk forecast does not fit", dry_warn.stderr)
            self.assertFalse(json.loads((out_warn / "disk-forecast.json").read_text())["fits"])
            self.assertFalse(sup_marker.exists())

            # ALLOW_LOW_DISK_DRY=1 never bypasses live EXPORT_GO=1 runs and never invokes supervisor.py.
            live_refused, _ = _run(
                "live-refused", DRY="0", EXPORT_GO="1", ALLOW_LOW_DISK_DRY="1",
                DISK_RESERVE_GIB=unreachable_gib,
            )
            self.assertEqual(live_refused.returncode, 2, live_refused.stdout + live_refused.stderr)
            self.assertIn("REFUSED: disk forecast does not fit", live_refused.stderr)
            self.assertFalse(sup_marker.exists())

            # Explicit MIN_FREE_GIB=11 below fractional peak 11.5 GiB is refused cleanly with no truncated JSON.
            below_peak, out_below = _run("below-peak", DRY="1", MIN_FREE_GIB="11")
            self.assertEqual(below_peak.returncode, 2, below_peak.stdout + below_peak.stderr)
            self.assertIn("below predicted peak 11.5 GiB", below_peak.stderr)
            self.assertFalse((out_below / "disk-forecast.json").exists())

            # Explicit MIN_FREE_GIB above available space refuses with explicit override detail.
            explicit_refused, out_explicit = _run(
                "explicit-refused", DRY="1", DISK_RESERVE_GIB="0", MIN_FREE_GIB=unreachable_gib
            )
            self.assertEqual(explicit_refused.returncode, 2, explicit_refused.stdout + explicit_refused.stderr)
            self.assertIn(f"explicit MIN_FREE_GIB={unreachable_gib} GiB", explicit_refused.stderr)
            fc_explicit = json.loads((out_explicit / "disk-forecast.json").read_text())
            self.assertEqual(fc_explicit["min_free_gib"], int(unreachable_gib))
            self.assertEqual(fc_explicit["forecast_min_free_gib"], 12)
            self.assertFalse(fc_explicit["fits"])

            # DRY=1 succeeds with exit 0 when disk forecast fits.
            if free_gib >= 12.0:
                dry_ok, out_ok = _run("dry-ok", DRY="1", MIN_FREE_GIB="12")
                self.assertEqual(dry_ok.returncode, 0, dry_ok.stdout + dry_ok.stderr)
                self.assertIn("fits=true", dry_ok.stdout)
                self.assertIn("DRY: stop before card checks", dry_ok.stdout)
                fc_ok = json.loads((out_ok / "disk-forecast.json").read_text())
                self.assertTrue(fc_ok["fits"])
                self.assertEqual(fc_ok["min_free_gib"], 12)
                self.assertEqual(fc_ok["forecast_min_free_gib"], 212)


if __name__ == "__main__":
    unittest.main()
