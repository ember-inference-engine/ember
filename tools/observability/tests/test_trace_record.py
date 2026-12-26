"""Unit tests for tools/observability/ember_trace_record.py."""

from __future__ import annotations

import gzip
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ember_live  # noqa: E402
import ember_trace_record as rec  # noqa: E402


SAMPLE_T0 = """\
ember_requests_total{status="200"} 100
ember_errors_total{kind="timeout"} 0
ember_http_timeouts_total 0
ember_queue_rejections_total 0
ember_prompt_tokens_total 1000000
ember_cached_tokens_total 950000
ember_prefill_tokens_total 50000
ember_decode_tokens_total 10000
ember_active_requests 128
ember_admission_queue_depth 4
ember_live_decode_tokens_per_second 3200.0
ember_live_prefill_tokens_per_second 18000.0
ember_shadow_hit_tokens_total 1000
ember_shadow_remote_routed_tokens_total 5000
ember_shadow_eliminated_remote_sends_total 500
ember_shadow_baseline_remote_sends_total 5000
ember_shadow_refresh_epochs_total 10
ember_shadow_swaps_applied_total 200
ember_shadow_swap_p2p_bytes_total 1073741824
ember_shadow_remote_deflected_bps 2000
ember_shadow_wire_sends_eliminated_bps 1000
ember_vmm_tier_vram_used_pages 60000
ember_vmm_tier_vram_capacity_pages 80500
ember_vmm_tier_host_used_pages 40000
ember_vmm_tier_host_capacity_pages 272000
ember_vmm_tier_demoted_pages_total 5000
ember_vmm_tier_promoted_pages_total 1000
ember_vmm_tier_migration_failures_total 0
ember_host_tier_parks_total 0
ember_host_tier_parked_bytes_total 0
ember_host_tier_headroom_declines_total 0
ember_time_to_first_token_seconds_bucket{le="0.05"} 40
ember_time_to_first_token_seconds_bucket{le="0.2"} 90
ember_time_to_first_token_seconds_bucket{le="1.0"} 100
ember_time_to_first_token_seconds_bucket{le="+Inf"} 100
"""

SAMPLE_T1 = """\
ember_requests_total{status="200"} 1100
ember_errors_total{kind="timeout"} 0
ember_http_timeouts_total 0
ember_queue_rejections_total 0
ember_prompt_tokens_total 11000000
ember_cached_tokens_total 10850000
ember_prefill_tokens_total 150000
ember_decode_tokens_total 310000
ember_active_requests 512
ember_admission_queue_depth 32
ember_live_decode_tokens_per_second 6400.0
ember_live_prefill_tokens_per_second 42000.0
ember_shadow_hit_tokens_total 31000
ember_shadow_remote_routed_tokens_total 155000
ember_shadow_eliminated_remote_sends_total 16500
ember_shadow_baseline_remote_sends_total 155000
ember_shadow_refresh_epochs_total 110
ember_shadow_swaps_applied_total 2200
ember_shadow_swap_p2p_bytes_total 22548578304
ember_shadow_remote_deflected_bps 2000
ember_shadow_wire_sends_eliminated_bps 1065
ember_vmm_tier_vram_used_pages 79000
ember_vmm_tier_vram_capacity_pages 80500
ember_vmm_tier_host_used_pages 180000
ember_vmm_tier_host_capacity_pages 272000
ember_vmm_tier_demoted_pages_total 85000
ember_vmm_tier_promoted_pages_total 21000
ember_vmm_tier_migration_failures_total 0
ember_host_tier_parks_total 0
ember_host_tier_parked_bytes_total 0
ember_host_tier_headroom_declines_total 0
ember_time_to_first_token_seconds_bucket{le="0.05"} 540
ember_time_to_first_token_seconds_bucket{le="0.2"} 1040
ember_time_to_first_token_seconds_bucket{le="1.0"} 1100
ember_time_to_first_token_seconds_bucket{le="+Inf"} 1100
"""


class TraceRecordTests(unittest.TestCase):
    def test_summarize_exact_deltas_and_quantiles(self) -> None:
        collector = ember_live.MetricsCollector("http://127.0.0.1:18367", interval_s=10.0)
        r0 = rec._extract_compact_snapshot(
            1700000000.0,
            SAMPLE_T0,
            {"status": "ok", "state": "serving"},
            collector,
            gpus=[{"index": 0, "power_w": 310.0, "temp_c": 52.0, "gpu_util_pct": 98.0, "mem_util_pct": 85.0, "mem_used_mib": 90000.0, "sm_mhz": 2600.0}],
        )
        r1 = rec._extract_compact_snapshot(
            1700000100.0,
            SAMPLE_T1,
            {"status": "ok", "state": "serving"},
            collector,
            gpus=[{"index": 0, "power_w": 324.0, "temp_c": 61.0, "gpu_util_pct": 100.0, "mem_util_pct": 91.0, "mem_used_mib": 91500.0, "sm_mhz": 2580.0}],
        )
        summary = rec.summarize_records([r0, r1], label="v040-aider")
        self.assertEqual(summary["wall_seconds"], 100.0)
        self.assertEqual(summary["requests"]["total"], 1000)
        self.assertEqual(summary["requests"]["errors"], 0)
        self.assertEqual(summary["requests"]["active_peak"], 512.0)
        self.assertAlmostEqual(summary["tokens"]["cache_hit_pct"], 99.0, places=2)
        self.assertAlmostEqual(summary["tokens"]["avg_decode_tps"], 3000.0, places=2)
        self.assertAlmostEqual(summary["tokens"]["live_decode_tps"]["max"], 6400.0, places=1)
        self.assertAlmostEqual(summary["shadow_eplb"]["remote_deflected_pct"], 20.0, places=2)
        self.assertAlmostEqual(summary["shadow_eplb"]["wire_sends_eliminated_pct"], 10.67, places=2)
        self.assertEqual(summary["shadow_eplb"]["refresh_epochs"], 100)
        self.assertEqual(summary["shadow_eplb"]["swaps_applied"], 2000)
        self.assertEqual(summary["kv_and_vmm"]["vmm_demoted_pages"], 80000)
        self.assertEqual(summary["kv_and_vmm"]["vmm_promoted_pages"], 20000)
        self.assertEqual(summary["kv_and_vmm"]["vmm_migration_failures"], 0)
        self.assertEqual(summary["kv_and_vmm"]["host_tier_parks"], 0)
        self.assertIsNotNone(summary["latency_seconds"]["ttft"]["p50"])
        self.assertAlmostEqual(summary["latency_seconds"]["ttft"]["p50"], 0.05, places=3)
        self.assertEqual(summary["hardware"]["gpu_power_w"]["max"], 324.0)

        md = rec.render_markdown(summary)
        self.assertIn("99.00%", md)
        self.assertIn("20.00%", md)

    def test_raw_scrape_dir_and_jsonl_gz_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "raw"
            d.mkdir()
            (d / "metrics-20261224T060500.prom").write_text(SAMPLE_T0, encoding="utf-8")
            (d / "metrics-20261224T060640.prom").write_text(SAMPLE_T1, encoding="utf-8")
            records = rec.load_raw_scrape_dir(d)
            self.assertEqual(len(records), 2)
            s = rec.summarize_records(records, label="raw-dir")
            self.assertEqual(s["wall_seconds"], 100.0)
            self.assertEqual(s["requests"]["total"], 1000)

            gz_path = Path(tmp) / "trace.jsonl.gz"
            with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
                for r in records:
                    fh.write(json.dumps(r) + "\n")
            reloaded = rec._iter_jsonl_records(gz_path)
            self.assertEqual(len(reloaded), 2)
            csv_path = Path(tmp) / "trace.csv"
            rec.write_timeseries_csv(rec._stream_jsonl_records(gz_path), csv_path)
            csv_lines = csv_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(csv_lines), 3)
            # cache_hit_pct column must be populated from point.cached_share_pct
            self.assertNotEqual(csv_lines[1].split(",")[6], "")

            # Streaming summarization from .jsonl.gz matches list summarization exactly,
            # and out-of-order JSONL files fall back to chronological sorting cleanly.
            s_stream = rec.summarize_jsonl_file(gz_path, label="raw-dir")
            self.assertEqual(s_stream, s)
            ooo_path = Path(tmp) / "ooo.jsonl"
            ooo_path.write_text("\n".join(json.dumps(r) for r in reversed(records)) + "\n", encoding="utf-8")
            self.assertEqual(rec.summarize_jsonl_file(ooo_path, label="raw-dir"), s)

    def test_bounded_series_stats_reservoir_over_cap(self) -> None:
        # Repro from #2708 review: 8,192 zeros followed by 1,808 ones must yield
        # p50=0.0, p95=1.0, avg=0.181, max=1.0 (uniform reservoir sampling).
        st = rec._BoundedSeriesStats(cap=8192)
        for _ in range(8192):
            st.add(0.0)
        for _ in range(1808):
            st.add(1.0)
        out = st.finalize()
        self.assertAlmostEqual(out["avg"], 0.181, places=3)
        self.assertEqual(out["p50"], 0.0)
        self.assertEqual(out["p95"], 1.0)
        self.assertEqual(out["max"], 1.0)

    def test_sample_nvidia_smi_parses_limits_clocks_and_nvml_vf_offsets(self) -> None:
        from unittest import mock

        class FakeNvml:
            def __init__(self, gpc: int, mem: int) -> None:
                self.gpc = gpc
                self.mem = mem
                self.inited = False
                self.lookups: list[object] = []

            def nvmlInit(self) -> None:
                self.inited = True

            def nvmlDeviceGetHandleByUUID(self, uuid: bytes) -> str:
                self.lookups.append(uuid)
                return f"handle:{uuid.decode('utf-8')}"

            def nvmlDeviceGetGpcClkVfOffset_v2(self, _handle: str) -> int:
                return self.gpc

            def nvmlDeviceGetMemClkVfOffset(self, _handle: str) -> int:
                return self.mem

        fake_out = (
            "0, GPU-aaaa-0, 310.5, 325.00, 60, 94, 88, 92000, 3037, 16365, 3330, 17001\n"
            "1, GPU-bbbb-1, 324.0, [N/A], 58, 93, 86, 91500, 2557, 16365, [N/A], 17001\n"
        )
        nvml = FakeNvml(250, 6000)
        with mock.patch.object(rec.subprocess, "check_output", return_value=fake_out):
            rows = rec._sample_nvidia_smi("0,1", nvml_module=nvml)

        self.assertIsNotNone(rows)
        assert rows is not None
        self.assertTrue(nvml.inited)
        self.assertEqual(nvml.lookups, [b"GPU-aaaa-0", b"GPU-bbbb-1"])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["uuid"], "GPU-aaaa-0")
        self.assertEqual(rows[0]["power_limit_w"], 325.0)
        self.assertEqual(rows[0]["sm_mhz"], 3037.0)
        self.assertEqual(rows[0]["mem_mhz"], 16365.0)
        self.assertEqual(rows[0]["max_sm_mhz"], 3330.0)
        self.assertEqual(rows[0]["max_mem_mhz"], 17001.0)
        self.assertEqual(rows[0]["gpc_clock_offset_mhz"], 250)
        self.assertEqual(rows[0]["mem_clock_offset_mhz"], 6000)
        # `[N/A]` optional fields must be omitted without dropping the GPU row.
        self.assertNotIn("power_limit_w", rows[1])
        self.assertNotIn("max_sm_mhz", rows[1])
        self.assertEqual(rows[1]["gpc_clock_offset_mhz"], 250)
        self.assertEqual(rows[1]["mem_clock_offset_mhz"], 6000)

        # Broken NVML binding must never break nvidia-smi sampling.
        class BrokenNvml:
            def nvmlInit(self) -> None:
                raise RuntimeError("driver busy")

        with mock.patch.object(rec.subprocess, "check_output", return_value=fake_out):
            rows_no_nvml = rec._sample_nvidia_smi(nvml_module=BrokenNvml())
        assert rows_no_nvml is not None
        self.assertEqual(len(rows_no_nvml), 2)
        self.assertNotIn("gpc_clock_offset_mhz", rows_no_nvml[0])
        self.assertNotIn("mem_clock_offset_mhz", rows_no_nvml[0])

    def test_summarize_and_markdown_surface_gpu_limits_clocks_and_oc_status(self) -> None:
        collector = ember_live.MetricsCollector("http://127.0.0.1:18367", interval_s=10.0)
        r0 = rec._extract_compact_snapshot(
            1700000000.0,
            SAMPLE_T0,
            {"status": "ok"},
            collector,
            gpus=[
                {
                    "index": 0,
                    "power_w": 310.0,
                    "power_limit_w": 325.0,
                    "temp_c": 60.0,
                    "gpu_util_pct": 94.0,
                    "mem_util_pct": 85.0,
                    "mem_used_mib": 90000.0,
                    "sm_mhz": 2910.0,
                    "mem_mhz": 16365.0,
                    "max_sm_mhz": 3330.0,
                    "max_mem_mhz": 17001.0,
                    "gpc_clock_offset_mhz": 250,
                    "mem_clock_offset_mhz": 6000,
                }
            ],
        )
        r1 = rec._extract_compact_snapshot(
            1700000100.0,
            SAMPLE_T1,
            {"status": "ok"},
            collector,
            gpus=[
                {
                    "index": 0,
                    "power_w": 466.0,
                    "power_limit_w": 525.0,
                    "temp_c": 71.0,
                    "gpu_util_pct": 99.0,
                    "mem_util_pct": 91.0,
                    "mem_used_mib": 91500.0,
                    "sm_mhz": 3022.0,
                    "mem_mhz": 16365.0,
                    "max_sm_mhz": 3330.0,
                    "max_mem_mhz": 17001.0,
                    "gpc_clock_offset_mhz": 250,
                    "mem_clock_offset_mhz": 6000,
                }
            ],
        )
        oc_summary = rec.summarize_records([r0, r1], label="stress-oc")
        hw = oc_summary["hardware"]
        self.assertEqual(hw["gpu_power_limit_w"], [325.0, 525.0])
        self.assertEqual(hw["gpu_sm_mhz"]["max"], 3022.0)
        self.assertEqual(hw["gpu_mem_mhz"]["max"], 16365.0)
        self.assertEqual(hw["gpu_max_sm_mhz"], 3330.0)
        self.assertEqual(hw["gpu_max_mem_mhz"], 17001.0)
        self.assertEqual(hw["gpu_gpc_clock_offset_mhz"], [250])
        self.assertEqual(hw["gpu_mem_clock_offset_mhz"], [6000])
        self.assertIs(hw["gpu_clocks_overclocked"], True)
        oc_md = rec.render_markdown(oc_summary)
        self.assertIn("325 / 525 W", oc_md)
        self.assertIn("3,022 / 16,365 MHz (max 3,330 / 17,001)", oc_md)
        self.assertIn("+250 / +6000 MHz (OC)", oc_md)

        # Stock clocks (0 / 0 offsets) explicitly render as `(stock)`.
        r0_stock = json.loads(json.dumps(r0))
        r1_stock = json.loads(json.dumps(r1))
        for rec_item in (r0_stock, r1_stock):
            rec_item["gpus"][0]["gpc_clock_offset_mhz"] = 0
            rec_item["gpus"][0]["mem_clock_offset_mhz"] = 0
            rec_item["gpus"][0]["power_limit_w"] = 600.0
        stock_summary = rec.summarize_records([r0_stock, r1_stock], label="stock")
        self.assertIs(stock_summary["hardware"]["gpu_clocks_overclocked"], False)
        stock_md = rec.render_markdown(stock_summary)
        self.assertIn("600 W", stock_md)
        self.assertIn("0 / 0 MHz (stock)", stock_md)

        # Partial offset read (only GPC=0 read, Mem unreadable) must not claim stock (`None`).
        r0_partial = json.loads(json.dumps(r0_stock))
        r1_partial = json.loads(json.dumps(r1_stock))
        for rec_item in (r0_partial, r1_partial):
            rec_item["gpus"][0].pop("mem_clock_offset_mhz", None)
        partial_summary = rec.summarize_records([r0_partial, r1_partial], label="partial")
        self.assertIsNone(partial_summary["hardware"]["gpu_clocks_overclocked"])
        self.assertIn("0 / n/a MHz (VF partial)", rec.render_markdown(partial_summary))

        # No offsets readable (but power limits/clocks present) renders `VF off n/a`.
        r0_no_off = json.loads(json.dumps(r0_partial))
        r1_no_off = json.loads(json.dumps(r1_partial))
        for rec_item in (r0_no_off, r1_no_off):
            rec_item["gpus"][0].pop("gpc_clock_offset_mhz", None)
        no_off_summary = rec.summarize_records([r0_no_off, r1_no_off], label="no-off")
        self.assertIsNone(no_off_summary["hardware"]["gpu_clocks_overclocked"])
        self.assertIn("VF off n/a", rec.render_markdown(no_off_summary))

        # Heterogeneous split partial across GPUs (GPU 0 GPC=0 only, GPU 1 Mem=0 only)
        # must NOT claim stock (`None`) even though both global sets contain 0.
        gpu_gpc_only = dict(r0_stock["gpus"][0])
        gpu_gpc_only.pop("mem_clock_offset_mhz", None)
        gpu_mem_only = dict(r0_stock["gpus"][0], index=1)
        gpu_mem_only.pop("gpc_clock_offset_mhz", None)
        r0_split = json.loads(json.dumps(r0_stock))
        r1_split = json.loads(json.dumps(r1_stock))
        r0_split["gpus"] = [gpu_gpc_only, gpu_mem_only]
        r1_split["gpus"] = [gpu_gpc_only, gpu_mem_only]
        split_summary = rec.summarize_records([r0_split, r1_split], label="split-partial")
        self.assertEqual(split_summary["hardware"]["gpu_gpc_clock_offset_mhz"], [0])
        self.assertEqual(split_summary["hardware"]["gpu_mem_clock_offset_mhz"], [0])
        self.assertIsNone(split_summary["hardware"]["gpu_clocks_overclocked"])
        self.assertIn("0 / 0 MHz (VF partial)", rec.render_markdown(split_summary))

        # Partially unreadable fleet (GPU 0 is 0/0, GPU 1 has unreadable offsets) -> `None`.
        gpu_unreadable = dict(r0_stock["gpus"][0], index=1)
        gpu_unreadable.pop("gpc_clock_offset_mhz", None)
        gpu_unreadable.pop("mem_clock_offset_mhz", None)
        r0_half = json.loads(json.dumps(r0_stock))
        r1_half = json.loads(json.dumps(r1_stock))
        r0_half["gpus"] = [dict(r0_stock["gpus"][0]), gpu_unreadable]
        r1_half["gpus"] = [dict(r1_stock["gpus"][0]), gpu_unreadable]
        half_summary = rec.summarize_records([r0_half, r1_half], label="half-unreadable")
        self.assertIsNone(half_summary["hardware"]["gpu_clocks_overclocked"])
        self.assertIn("0 / 0 MHz (VF partial)", rec.render_markdown(half_summary))

        # Mixed OC + stock GPUs (e.g. 4x PRO 6000 OC + 2x 5090 stock) -> True (`(OC)`).
        r0_mixed = json.loads(json.dumps(r0))
        r1_mixed = json.loads(json.dumps(r1))
        r0_mixed["gpus"] = [dict(r0["gpus"][0]), dict(r0_stock["gpus"][0], index=1)]
        r1_mixed["gpus"] = [dict(r1["gpus"][0]), dict(r1_stock["gpus"][0], index=1)]
        mixed_summary = rec.summarize_records([r0_mixed, r1_mixed], label="mixed-oc")
        self.assertIs(mixed_summary["hardware"]["gpu_clocks_overclocked"], True)
        self.assertIn("0,+250 / 0,+6000 MHz (OC)", rec.render_markdown(mixed_summary))

        # Trace with ONLY max clocks still surfaces the GPU Limits & Clocks row.
        r0_max_only = json.loads(json.dumps(r0))
        r1_max_only = json.loads(json.dumps(r1))
        for rec_item in (r0_max_only, r1_max_only):
            for k in ("power_limit_w", "mem_mhz", "gpc_clock_offset_mhz", "mem_clock_offset_mhz"):
                rec_item["gpus"][0].pop(k, None)
        max_only_summary = rec.summarize_records([r0_max_only, r1_max_only], label="max-only")
        max_only_md = rec.render_markdown(max_only_summary)
        self.assertIn("GPU Limits & Clocks", max_only_md)
        self.assertIn("(max 3,330 / 17,001)", max_only_md)

        # Legacy trace without limits/mem_mhz/offsets remains backward-compatible.
        r0_legacy = json.loads(json.dumps(r0))
        r1_legacy = json.loads(json.dumps(r1))
        for rec_item in (r0_legacy, r1_legacy):
            for k in ("power_limit_w", "mem_mhz", "max_sm_mhz", "max_mem_mhz", "gpc_clock_offset_mhz", "mem_clock_offset_mhz"):
                rec_item["gpus"][0].pop(k, None)
        legacy_summary = rec.summarize_records([r0_legacy, r1_legacy], label="legacy")
        self.assertIsNone(legacy_summary["hardware"]["gpu_clocks_overclocked"])
        self.assertEqual(legacy_summary["hardware"]["gpu_power_limit_w"], [])
        self.assertNotIn("GPU Limits & Clocks", rec.render_markdown(legacy_summary))

        # Side-by-side compare flags matching vs mismatched power limits & VF offsets.
        cmp_match = rec.render_compare(stock_summary, stock_summary)
        self.assertIn("| GPU Power Limit | `600 W` | `600 W` | **match** |", cmp_match)
        self.assertIn("| GPU VF Offsets | `0 / 0 MHz (stock)` | `0 / 0 MHz (stock)` | **match** |", cmp_match)

        cmp_mismatch = rec.render_compare(stock_summary, oc_summary)
        self.assertIn("| GPU Power Limit | `600 W` | `325 / 525 W` | **MISMATCH** |", cmp_mismatch)
        self.assertIn("| GPU VF Offsets | `0 / 0 MHz (stock)` | `+250 / +6000 MHz (OC)` | **MISMATCH** |", cmp_mismatch)

        cmp_partial = rec.render_compare(stock_summary, split_summary)
        self.assertIn("| GPU VF Offsets | `0 / 0 MHz (stock)` | `0 / 0 MHz (VF partial)` | **n/a** |", cmp_partial)

        cmp_legacy = rec.render_compare(legacy_summary, legacy_summary)
        self.assertNotIn("GPU Power Limit", cmp_legacy)
        self.assertNotIn("GPU VF Offsets", cmp_legacy)

    def test_native_prometheus_gpu_telemetry_fallback_in_snapshot_raw_dir_and_csv(self) -> None:
        gpu_suffix = "\n".join(
            [
                'ember_gpu_info{rank="0",gpu="0",name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition"} 1',
                'ember_gpu_info{rank="1",gpu="1",name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition"} 1',
                'ember_gpu_power_watts{rank="0",gpu="0"} 324.5',
                'ember_gpu_power_watts{rank="1",gpu="1"} 315.5',
                'ember_gpu_power_limit_watts{rank="0",gpu="0"} 325.0',
                'ember_gpu_power_limit_watts{rank="1",gpu="1"} 325.0',
                'ember_gpu_temperature_celsius{rank="0",gpu="0"} 61',
                'ember_gpu_temperature_celsius{rank="1",gpu="1"} 65',
                'ember_gpu_utilization_percent{rank="0",gpu="0"} 99',
                'ember_gpu_utilization_percent{rank="1",gpu="1"} 95',
                'ember_gpu_memory_utilization_percent{rank="0",gpu="0"} 84',
                'ember_gpu_memory_utilization_percent{rank="1",gpu="1"} 80',
                f'ember_gpu_memory_used_bytes{{rank="0",gpu="0"}} {84 * 1024**3}',
                f'ember_gpu_memory_used_bytes{{rank="1",gpu="1"}} {83 * 1024**3}',
                'ember_gpu_sm_clock_mhz{rank="0",gpu="0"} 2730',
                'ember_gpu_sm_clock_mhz{rank="1",gpu="1"} 2700',
                'ember_gpu_sm_max_clock_mhz{rank="0",gpu="0"} 3330',
                'ember_gpu_sm_max_clock_mhz{rank="1",gpu="1"} 3330',
                'ember_gpu_mem_clock_mhz{rank="0",gpu="0"} 16365',
                'ember_gpu_mem_clock_mhz{rank="1",gpu="1"} 16365',
                'ember_gpu_mem_max_clock_mhz{rank="0",gpu="0"} 17001',
                'ember_gpu_mem_max_clock_mhz{rank="1",gpu="1"} 17001',
                'ember_gpu_gpc_clock_vf_offset_mhz{rank="0",gpu="0"} 250',
                'ember_gpu_gpc_clock_vf_offset_mhz{rank="1",gpu="1"} 250',
                'ember_gpu_mem_clock_vf_offset_mhz{rank="0",gpu="0"} 6000',
                'ember_gpu_mem_clock_vf_offset_mhz{rank="1",gpu="1"} 6000',
            ]
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "metrics-000.prom").write_text(SAMPLE_T0 + "\n" + gpu_suffix + "\n", encoding="utf-8")
            (root / "metrics-001.prom").write_text(SAMPLE_T1 + "\n" + gpu_suffix + "\n", encoding="utf-8")
            os.utime(root / "metrics-000.prom", (1700000000.0, 1700000000.0))
            os.utime(root / "metrics-001.prom", (1700000100.0, 1700000100.0))

            records = rec.load_raw_scrape_dir(root)
            self.assertEqual(len(records), 2)
            self.assertEqual(len(records[0]["gpus"]), 2)
            self.assertEqual(records[0]["gpus"][0]["name"], "NVIDIA RTX PRO 6000 Blackwell Workstation Edition")
            self.assertEqual(records[0]["gpus"][0]["gpc_clock_offset_mhz"], 250)
            self.assertEqual(records[0]["gpus"][0]["mem_clock_offset_mhz"], 6000)

            summary = rec.summarize_records(records, label="prom-native")
            hw = summary["hardware"]
            self.assertAlmostEqual(hw["gpu_power_w"]["avg"], 320.0, places=1)
            self.assertEqual(hw["gpu_power_limit_w"], [325.0])
            self.assertEqual(hw["gpu_temp_c"]["max"], 65.0)
            self.assertEqual(hw["gpu_sm_mhz"]["max"], 2730.0)
            self.assertEqual(hw["gpu_mem_mhz"]["max"], 16365.0)
            self.assertEqual(hw["gpu_max_sm_mhz"], 3330.0)
            self.assertEqual(hw["gpu_max_mem_mhz"], 17001.0)
            self.assertIs(hw["gpu_clocks_overclocked"], True)
            md = rec.render_markdown(summary)
            self.assertIn("325 W", md)
            self.assertIn("2,730 / 16,365 MHz (max 3,330 / 17,001)", md)
            self.assertIn("+250 / +6000 MHz (OC)", md)

            csv_path = root / "out.csv"
            rec.write_timeseries_csv(records, csv_path)
            csv_lines = csv_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(csv_lines), 3)
            self.assertIn(",320.0,65.0", csv_lines[1])

            # Explicit `gpus` (from --nvidia-smi) takes precedence over /metrics fallback.
            collector = ember_live.MetricsCollector("http://127.0.0.1:0", interval_s=1.0)
            override_rec = rec._extract_compact_snapshot(
                1700000200.0,
                SAMPLE_T1 + "\n" + gpu_suffix,
                None,
                collector,
                gpus=[{"index": 7.0, "power_w": 500.0, "temp_c": 72.0, "gpu_util_pct": 100.0}],
            )
            self.assertEqual(len(override_rec["gpus"]), 1)
            self.assertEqual(override_rec["gpus"][0]["index"], 7.0)

            # Partial /metrics GPU card (negative GPC offset only, no power/temp/util) must
            # not raise KeyError during summarize or CSV export.
            partial_prom = (
                SAMPLE_T0
                + '\nember_gpu_gpc_clock_vf_offset_mhz{rank="0",gpu="0"} -50\n'
                + 'ember_gpu_mem_clock_vf_offset_mhz{rank="0",gpu="0"} 0\n'
            )
            r_part = rec._extract_compact_snapshot(1700000300.0, partial_prom, None, collector)
            part_summary = rec.summarize_records([r_part], label="partial-prom")
            self.assertIs(part_summary["hardware"]["gpu_clocks_overclocked"], True)
            self.assertIsNone(part_summary["hardware"]["gpu_power_w"]["avg"])
            self.assertIsNone(part_summary["hardware"]["gpu_temp_c"]["max"])
            self.assertIn("-50 / 0 MHz (OC)", rec.render_markdown(part_summary))
            part_csv = root / "partial.csv"
            rec.write_timeseries_csv([r_part], part_csv)
            self.assertTrue(part_csv.read_text(encoding="utf-8").splitlines()[1].endswith(",,"))


if __name__ == "__main__":
    unittest.main()
