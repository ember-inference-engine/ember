"""Unit tests for tools/observability/ember_trace_record.py."""

from __future__ import annotations

import gzip
import json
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


if __name__ == "__main__":
    unittest.main()
