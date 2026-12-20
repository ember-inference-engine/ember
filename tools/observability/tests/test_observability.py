#!/usr/bin/env python3
"""Unit and integration tests for tools/observability/."""

from __future__ import annotations

import http.server
import json
import os
import pathlib
import re
import socketserver
import sys
import threading
import unittest
import urllib.request

OBS_DIR = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = OBS_DIR.parents[1]
sys.path.insert(0, str(OBS_DIR))

import ember_live  # noqa: E402


SAMPLE_METRICS_T0 = """\
# HELP ember_live_decode_tokens_per_second Live decode throughput
# TYPE ember_live_decode_tokens_per_second gauge
ember_live_decode_tokens_per_second 4200.5
ember_live_prefill_tokens_per_second 18500.0
ember_decode_tokens_total 100000
ember_prefill_tokens_total 500000
ember_prompt_tokens_total 600000
ember_cached_tokens_total 480000
ember_active_requests 16
ember_active_decode_lanes 16
ember_admission_queue_depth 2
ember_queued_prefill_lanes 1
ember_requests_total 500
ember_errors_total 0
ember_queue_rejections_total 0
ember_http_timeouts_total 0
ember_connections_active{limit="unbounded"} 18
ember_dual_mode_narrow_active 0
ember_dual_mode_transitions_total{direction="narrow_to_wide"} 4
ember_dual_mode_transitions_total{direction="wide_to_narrow"} 3
ember_dual_mode_steps_total{mode="narrow",phase="decode"} 100
ember_dual_mode_steps_total{mode="wide",phase="decode"} 900
ember_dual_mode_steps_total{mode="wide",phase="hetero"} 200
ember_dual_mode_widen_by_reason_total{reason="lane_count"} 4
ember_phase_steps_total{phase="decode"} 1000
ember_phase_steps_total{phase="prefill"} 50
ember_phase_steps_total{phase="hetero"} 200
ember_planner_tokens_per_spec_launch{lanes="1"} 4.20
ember_planner_tokens_per_spec_launch{lanes="4"} 2.70
ember_planner_tokens_per_packed_row{lanes="1"} 0.90
ember_planner_tokens_per_packed_row{lanes="4"} 0.74
ember_sa_tail_draft_tokens_total 1000
ember_sa_tail_accepted_tokens_total 450
ember_sa_tail_triggered_lanes_total 200
ember_sa_tail_h2d_bytes_total 1048576
ember_shadow_mode 1
ember_shadow_populated_slots 320
ember_shadow_total_slots 320
ember_shadow_hit_tokens_total 1000
ember_shadow_remote_routed_tokens_total 10000
ember_shadow_baseline_remote_sends_total 8000
ember_shadow_eliminated_remote_sends_total 720
ember_shadow_oracle_topk_remote_deflected_bps 1450
ember_shadow_oracle_uniform_k1_bps 1800
ember_shadow_oracle_uniform_k2_bps 3120
ember_shadow_oracle_uniform_k4_bps 4800
ember_shadow_oracle_uniform_k8_bps 6700
ember_shadow_oracle_uniform_k16_bps 8400
ember_shadow_oracle_elastic_k1_bps 2400
ember_shadow_oracle_elastic_k2_bps 3950
ember_shadow_oracle_elastic_k4_bps 5600
ember_shadow_oracle_elastic_k8_bps 7350
ember_shadow_refresh_epochs_total 6
ember_shadow_swaps_applied_total 192
ember_shadow_swap_p2p_bytes_total 3397387776
ember_kv_pool_used_pages 2500
ember_kv_pool_capacity_pages 10000
ember_kv_pool_free_pages 7500
ember_kv_pool_watermark_pages 4000
ember_prefix_hits_total 400
ember_prefix_misses_total 100
ember_prefix_refused_restores_total 2
ember_prefix_refused_snapshots_total 8
ember_prefix_refusals_total{reason="media_unsupported"} 1
ember_wide_peer_hydration_hits_total 87
ember_wide_peer_hydration_attempts_total 540
ember_wide_peer_hydration_recompute_avoided_tokens_total 3200000
ember_wide_peer_hydration_bytes_total 536870912
ember_wide_peer_hydration_declines_by_reason_total{reason="no_candidate"} 416
ember_wide_rebalance_migrations_total 68
ember_wide_rebalance_aborts_total 0
ember_wide_rebalance_p2p_bytes_total 1073741824
ember_wide_rebalance_dedup_saved_p2p_bytes_total 3135326126
ember_wide_rebalance_migrations_by_reason_total{reason="bucket_drop"} 50
ember_vmm_tier_demoted_pages_total 400
ember_vmm_tier_promoted_pages_total 120
ember_vmm_tier_demoted_pcie_bytes_total 209715200
ember_vmm_tier_promoted_pcie_bytes_total 62914560
ember_vmm_tier_gddr7_d2d_bytes_total 104857600
ember_vmm_tier_async_migrations_total 15
ember_vmm_tier_displaced_leases_retired_total 14
ember_vmm_tier_migration_failures_total 0
ember_vmm_tier_vram_capacity_pages 261764
ember_vmm_tier_vram_used_pages 130882
ember_vmm_tier_host_capacity_pages 630000
ember_vmm_tier_host_used_pages 157500
ember_snapshot_overflow_rows{kind="exact"} 12
ember_snapshot_overflow_rows{kind="reply"} 4
ember_snapshot_overflow_host_rows 6
ember_snapshot_overflow_host_rows_capacity 256
ember_engram_resident_fraction 0.995
ember_engram_resident_locked_bytes 217969590272
ember_engram_gather_major_faults_total 0
ember_step_collective_wait_share 0.085
ember_time_to_first_token_seconds_bucket{le="0.005"} 40
ember_time_to_first_token_seconds_bucket{le="0.010"} 80
ember_time_to_first_token_seconds_bucket{le="0.050"} 95
ember_time_to_first_token_seconds_bucket{le="+Inf"} 100
ember_inter_token_seconds_bucket{le="0.010"} 500
ember_inter_token_seconds_bucket{le="0.020"} 950
ember_inter_token_seconds_bucket{le="0.050"} 1000
ember_inter_token_seconds_bucket{le="+Inf"} 1000
ember_step_device_seconds_bucket{le="0.010"} 60
ember_step_device_seconds_bucket{le="0.025"} 95
ember_step_device_seconds_bucket{le="+Inf"} 100
ember_step_stall_us_bucket{le="100"} 80
ember_step_stall_us_bucket{le="500"} 98
ember_step_stall_us_bucket{le="+Inf"} 100
ember_engram_gather_seconds_bucket{le="0.001"} 95
ember_engram_gather_seconds_bucket{le="0.005"} 100
ember_engram_gather_seconds_bucket{le="+Inf"} 100
"""

SAMPLE_METRICS_T1 = """\
ember_live_decode_tokens_per_second 5100.0
ember_live_prefill_tokens_per_second 22000.0
ember_decode_tokens_total 125500
ember_prefill_tokens_total 610000
ember_prompt_tokens_total 650000
ember_cached_tokens_total 525000
ember_active_requests 2
ember_active_decode_lanes 2
ember_admission_queue_depth 0
ember_requests_total 510
ember_errors_total 0
ember_queue_rejections_total 0
ember_dual_mode_narrow_active 1
ember_dual_mode_transitions_total{direction="narrow_to_wide"} 4
ember_dual_mode_transitions_total{direction="wide_to_narrow"} 4
ember_dual_mode_steps_total{mode="narrow",phase="decode"} 150
ember_dual_mode_steps_total{mode="wide",phase="decode"} 900
ember_phase_steps_total{phase="decode"} 1050
ember_sa_tail_draft_tokens_total 1200
ember_sa_tail_accepted_tokens_total 570
ember_shadow_mode 2
ember_shadow_populated_slots 320
ember_shadow_total_slots 320
ember_shadow_hit_tokens_total 1600
ember_shadow_remote_routed_tokens_total 14000
ember_shadow_baseline_remote_sends_total 10000
ember_shadow_eliminated_remote_sends_total 1020
ember_shadow_oracle_topk_remote_deflected_bps 1600
ember_shadow_refresh_epochs_total 7
ember_shadow_swaps_applied_total 224
ember_shadow_swap_p2p_bytes_total 3963619072
ember_kv_pool_used_pages 3000
ember_kv_pool_capacity_pages 10000
ember_kv_pool_free_pages 7000
ember_kv_pool_watermark_pages 4000
ember_time_to_first_token_seconds_bucket{le="0.005"} 50
ember_time_to_first_token_seconds_bucket{le="0.010"} 100
ember_time_to_first_token_seconds_bucket{le="0.050"} 115
ember_time_to_first_token_seconds_bucket{le="+Inf"} 120
"""


class TestObservability(unittest.TestCase):
    def test_find_window_ref_scans_from_newest_sample(self) -> None:
        class CountingSamples:
            def __init__(self, samples: list[ember_live.SamplePoint]) -> None:
                self._samples = samples
                self.visits = 0

            def __len__(self) -> int:
                return len(self._samples)

            def __getitem__(self, index: int) -> ember_live.SamplePoint:
                return self._samples[index]

            def __iter__(self):
                for sample in self._samples:
                    self.visits += 1
                    yield sample

            def __reversed__(self):
                for sample in reversed(self._samples):
                    self.visits += 1
                    yield sample

        c = ember_live.MetricsCollector("http://127.0.0.1:0")
        samples = [
            ember_live.SamplePoint(ts=float(i), parsed={}, histograms={}, point={})
            for i in range(1, 1801)
        ]
        counting = CountingSamples(samples)
        c._samples = counting  # type: ignore[assignment]
        ref = c._find_window_ref(1800.0, 60.0)
        self.assertEqual(ref.ts, 1740.0)
        self.assertLessEqual(counting.visits, 70)
        fallback = c._find_window_ref(10.0, 60.0)
        self.assertEqual(fallback.ts, 1.0)

    def test_prometheus_parser_drops_non_finite_values(self) -> None:
        text = """\
metric_pos_inf +Inf
metric_neg_inf -Inf
metric_inf Inf
metric_nan NaN
metric_finite 1.5
"""
        parsed = ember_live.parse_prometheus_text(text)
        self.assertNotIn("metric_pos_inf", parsed)
        self.assertNotIn("metric_neg_inf", parsed)
        self.assertNotIn("metric_inf", parsed)
        self.assertNotIn("metric_nan", parsed)
        self.assertEqual(parsed["metric_finite"][0][1], 1.5)

    def test_planner_launch_ratios_exclude_dense_launches(self) -> None:
        mixed = """\
ember_planner_launch_shapes_total{lanes="4",shape="dense"} 10
ember_planner_launch_tokens_total{lanes="4",shape="dense"} 100
ember_planner_launch_shapes_total{lanes="4",shape="b4w8p32"} 20
ember_planner_launch_tokens_total{lanes="4",shape="b4w8p32"} 60
ember_planner_launch_packed_rows_total{lanes="4",shape="b4w8p32"} 640
ember_planner_tokens_per_spec_launch{lanes="4"} 99.0
ember_planner_tokens_per_packed_row{lanes="4"} 99.0
"""
        c = ember_live.MetricsCollector("http://127.0.0.1:0", interval_s=1.0)
        p = c.ingest(1000.0, mixed)
        # 60 speculative tokens / 20 speculative launches, not 160 / 30 across all shapes.
        self.assertAlmostEqual(p["tok_per_spec"], 3.0, places=2)
        # 60 speculative tokens / 640 signed packed rows, not 160 / 640 including dense.
        self.assertAlmostEqual(p["tok_per_row"], 0.094, places=3)

        dense_only = """\
ember_planner_launch_shapes_total{lanes="4",shape="dense"} 10
ember_planner_launch_tokens_total{lanes="4",shape="dense"} 100
"""
        p_dense = c.ingest(1001.0, dense_only)
        self.assertEqual(p_dense["tok_per_spec"], 0.0)
        self.assertEqual(p_dense["tok_per_row"], 0.0)

    def test_poll_once_keeps_health_json_on_503(self) -> None:
        class DrainingMockEmber(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/metrics":
                    body = SAMPLE_METRICS_T0.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4")
                elif self.path == "/health":
                    body = json.dumps(
                        {
                            "status": "draining",
                            "state": "draining",
                            "retry_after_s": 5,
                            "active_requests": 1,
                        }
                    ).encode()
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "5")
                else:
                    body = b"not found"
                    self.send_response(404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        mock_srv = socketserver.TCPServer(("127.0.0.1", 0), DrainingMockEmber)
        mock_port = mock_srv.server_address[1]
        mock_thread = threading.Thread(target=mock_srv.serve_forever, daemon=True)
        mock_thread.start()
        collector = ember_live.MetricsCollector(f"http://127.0.0.1:{mock_port}", interval_s=0.5)
        try:
            self.assertTrue(collector.poll_once())
            snap = collector.snapshot()
            self.assertTrue(snap["connected"])
            self.assertEqual(
                snap["health"],
                {
                    "status": "draining",
                    "state": "draining",
                    "retry_after_s": 5,
                    "active_requests": 1,
                },
            )
        finally:
            mock_srv.shutdown()
            mock_srv.server_close()

    def test_prometheus_label_boundaries_and_filtered_totals(self) -> None:
        token = "one\u2028ember_requests_total 99\u2029two\rthree\u0085four"
        parsed = ember_live.parse_prometheus_text(
            f'ember_token_requests_total{{token="{token}"}} 3\r\n'
            'ember_token_requests_total{ token = "a,}b",\tzone = "west", } 4\n'
            'ember_token_requests_total{token="wrong",zone} 8\n'
            'ember_token_requests_total{token="wrong",token="alias"} 16\n'
            'ember_token_requests_total{token="unterminated} 32\n'
            'ember_requests_total 7\n'
        )
        self.assertEqual(ember_live.sum_metric(parsed, "ember_requests_total"), 7.0)
        name = "ember_token_requests_total"
        self.assertEqual(ember_live.sum_metric(parsed, name, {"token": token}), 3.0)
        self.assertEqual(ember_live.sum_metric(parsed, name, {"token": "a,}b", "zone": "west"}), 4.0)
        self.assertEqual(ember_live.sum_metric(parsed, name), 7.0)

    def test_prometheus_parser_and_quantiles(self) -> None:
        parsed = ember_live.parse_prometheus_text(SAMPLE_METRICS_T0)
        self.assertEqual(ember_live.sum_metric(parsed, "ember_active_requests"), 16.0)
        self.assertEqual(
            ember_live.sum_metric(parsed, "ember_dual_mode_transitions_total", {"direction": "narrow_to_wide"}),
            4.0,
        )
        self.assertEqual(ember_live.sum_metric(parsed, "ember_snapshot_overflow_rows"), 16.0)
        buckets = ember_live.extract_histogram(parsed, "ember_time_to_first_token_seconds")
        p50 = ember_live.histogram_quantile(0.50, buckets)
        self.assertIsNotNone(p50)
        # 50th of 100 falls 10/40 of the way from 0.005 to 0.010 -> 0.00625 s
        self.assertAlmostEqual(p50, 0.00625, places=6)

    def test_collector_rolling_rates_and_counter_reset(self) -> None:
        c = ember_live.MetricsCollector("http://127.0.0.1:0", interval_s=1.0, quantile_window_s=60.0)
        p0 = c.ingest(1000.0, SAMPLE_METRICS_T0, {"status": "serving"}, scrape_ms=1.2)
        self.assertIs(p0["narrow_active"], False)
        # Phase counters also exist on boots without DualModeWorldState.
        plain = ember_live.MetricsCollector("http://127.0.0.1:0")
        plain.ingest(1000.0, 'ember_phase_steps_total{phase="decode"} 2\n', None, scrape_ms=1.0)
        self.assertIsNone(plain.snapshot()["latest"]["narrow_active"])
        self.assertEqual(p0["shadow_mode"], "auto")
        # Multi-lane planner ratio gauges must average (not sum): (4.20 + 2.70)/2 = 3.45
        self.assertAlmostEqual(p0["tok_per_spec"], 3.45, places=2)
        self.assertAlmostEqual(p0["tok_per_row"], 0.82, places=3)
        self.assertEqual(p0["shadow_epochs"], 6)
        self.assertEqual(p0["shadow_swaps"], 192)
        self.assertAlmostEqual(p0["shadow_hit_pct"], 10.0, places=2)
        self.assertAlmostEqual(p0["shadow_oracle_u1_pct"], 18.0, places=2)
        self.assertAlmostEqual(p0["shadow_oracle_u2_pct"], 31.2, places=2)
        self.assertAlmostEqual(p0["shadow_oracle_u4_pct"], 48.0, places=2)
        self.assertAlmostEqual(p0["shadow_oracle_u8_pct"], 67.0, places=2)
        self.assertAlmostEqual(p0["shadow_oracle_u16_pct"], 84.0, places=2)
        self.assertAlmostEqual(p0["shadow_oracle_e1_pct"], 24.0, places=2)
        self.assertAlmostEqual(p0["shadow_oracle_e2_pct"], 39.5, places=2)
        self.assertAlmostEqual(p0["shadow_oracle_e4_pct"], 56.0, places=2)
        self.assertAlmostEqual(p0["shadow_oracle_e8_pct"], 73.5, places=2)
        self.assertAlmostEqual(p0["sa_accept_pct"], 45.0, places=2)
        self.assertAlmostEqual(p0["kv_used_pct"], 25.0, places=2)
        self.assertEqual(p0["overflow_vram_rows"], 10)
        self.assertEqual(p0["overflow_host_rows"], 6)
        # Moving resident rows between tiers does not change the total.
        tiers = ember_live.MetricsCollector("http://127.0.0.1:0")
        for ts, host in enumerate((0, 6, 16, 0)):
            with self.subTest(host=host):
                text = (
                    'ember_snapshot_overflow_rows{kind="exact"} 12\n'
                    'ember_snapshot_overflow_rows{kind="reply"} 4\n'
                    f"ember_snapshot_overflow_host_rows {host}\n"
                )
                point = tiers.ingest(float(ts), text, None, scrape_ms=1.0)
                self.assertEqual(point["overflow_host_rows"], host)
                self.assertEqual(point["overflow_vram_rows"], 16 - host)
        partial = tiers.ingest(10.0, "ember_snapshot_overflow_host_rows 6\n", None, scrape_ms=1.0)
        self.assertEqual(partial["overflow_vram_rows"], 0)
        self.assertEqual(partial["overflow_host_rows"], 6)
        self.assertEqual(p0["prefix_refused_restores"], 2)
        self.assertEqual(p0["prefix_refused_snapshots"], 8)
        self.assertEqual(p0["vmm_demoted_pages"], 400)
        self.assertEqual(p0["vmm_async_migrations"], 15)
        self.assertEqual(p0["vmm_displaced_retired"], 14)
        self.assertEqual(p0["engram_res_pct"], 99.5)
        self.assertEqual(p0["engram_locked_gb"], 203.0)
        self.assertEqual(p0["engram_major_faults"], 0)

        # A warm pass can measure zero even without gather delivery.
        warm = ember_live.MetricsCollector("http://127.0.0.1:0").ingest(
            1000.0,
            "ember_engram_resident_fraction 0\nember_engram_resident_locked_bytes 0\n",
            None,
            scrape_ms=1.0,
        )
        self.assertEqual(warm["engram_res_pct"], 0.0)
        self.assertEqual(warm["engram_locked_gb"], 0.0)
        self.assertIsNone(warm["engram_major_faults"])

        self.assertEqual(p0["vmm_vram_cap_pages"], 261764)
        self.assertEqual(p0["vmm_vram_used_pages"], 130882)
        self.assertAlmostEqual(p0["vmm_vram_used_pct"], 50.0, places=2)
        self.assertEqual(p0["vmm_host_cap_pages"], 630000)
        self.assertEqual(p0["vmm_host_used_pages"], 157500)
        self.assertAlmostEqual(p0["vmm_host_used_pct"], 25.0, places=2)

        p1 = c.ingest(1005.0, SAMPLE_METRICS_T1, {"status": "serving"}, scrape_ms=1.1)
        self.assertIs(p1["narrow_active"], True)
        self.assertEqual(p1["shadow_mode"], "probe")
        # Verify all 4 shadow mode codes (0=off, 1=auto, 2=probe, 3=static)
        for code, expected in ((0, "off"), (1, "auto"), (2, "probe"), (3, "static")):
            self.assertEqual(ember_live.SHADOW_MODE_LABELS[code], expected)
        # Verify dashboard UI avoids innerHTML sinks for untrusted metric labels
        self.assertNotIn(".innerHTML", ember_live.DASHBOARD_HTML)
        # Rolling delta SA: +120 / +200 = 60.0%
        self.assertAlmostEqual(p1["sa_accept_pct"], 60.0, places=2)
        # Rolling delta Shadow hit: +600 / +4000 = 15.0%
        self.assertAlmostEqual(p1["shadow_hit_pct"], 15.0, places=2)
        # Rolling delta Shadow elim: +300 / +2000 = 15.0%
        self.assertAlmostEqual(p1["shadow_elim_pct"], 15.0, places=2)
        # Optional hindsight oracle curves and VMM tier gauges stay None when omitted from scrape
        self.assertIsNone(p1["shadow_oracle_u1_pct"])
        self.assertIsNone(p1["shadow_oracle_e8_pct"])
        self.assertIsNone(p1["engram_res_pct"])
        self.assertIsNone(p1["engram_locked_gb"])
        self.assertIsNone(p1["engram_major_faults"])
        self.assertIsNone(p1["vmm_vram_cap_pages"])
        self.assertIsNone(p1["vmm_host_cap_pages"])
        self.assertIsNone(p1["vmm_host_used_pct"])
        self.assertEqual(p1["overflow_vram_rows"], 0)
        self.assertEqual(p1["overflow_host_rows"], 0)
        self.assertEqual(p1["prefix_refused_restores"], 0)
        self.assertEqual(p1["prefix_refused_snapshots"], 0)
        # Narrow step rate over 5s: +50 / 5 = 10.0 steps/s
        self.assertAlmostEqual(p1["narrow_steps_s"], 10.0, places=2)

        # A binary swap starts a new measurement window but keeps the chart.
        p2 = c.ingest(
            1010.0,
            "ember_requests_total 2\nember_decode_tokens_total 200\n"
            "ember_sa_tail_draft_tokens_total 200\nember_sa_tail_accepted_tokens_total 50\n",
        )
        self.assertEqual(p2["decode_tps"], 0.0)
        self.assertEqual(p2["req_rate"], 0.0)
        self.assertEqual(p2["sa_accept_pct"], 25.0)

        # The new totals catch up to the old baseline inside the 60 s window.
        p3 = c.ingest(
            1015.0,
            "ember_requests_total 502\nember_decode_tokens_total 700\n"
            "ember_sa_tail_draft_tokens_total 1200\nember_sa_tail_accepted_tokens_total 450\n",
        )
        self.assertEqual(p3["req_rate"], 100.0)
        self.assertEqual(p3["decode_tps"], 100.0)
        self.assertEqual(p3["sa_accept_pct"], 40.0)
        self.assertEqual(p3["sa_accept_cum_pct"], 37.5)
        self.assertEqual(c.raw_metrics()["metrics"]["ember_requests_total"], 502)
        self.assertEqual(c.snapshot(window_s=float("inf"))["series"], [p0, p1, p2, p3])

    def test_live_http_proxy_end_to_end(self) -> None:
        class MockEmber(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/metrics":
                    body = SAMPLE_METRICS_T0.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4")
                elif self.path == "/health":
                    body = json.dumps({"status": "serving", "shadow_eplb": "auto"}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                else:
                    body = b"not found"
                    self.send_response(404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        mock_srv = socketserver.TCPServer(("127.0.0.1", 0), MockEmber)
        mock_port = mock_srv.server_address[1]
        mock_thread = threading.Thread(target=mock_srv.serve_forever, daemon=True)
        mock_thread.start()

        collector = ember_live.MetricsCollector(f"http://127.0.0.1:{mock_port}", interval_s=0.5)
        self.assertTrue(collector.poll_once())

        ui_srv = ember_live.ThreadedHTTPServer(("127.0.0.1", 0), ember_live.make_handler(collector))
        ui_port = ui_srv.server_address[1]
        ui_thread = threading.Thread(target=ui_srv.serve_forever, daemon=True)
        ui_thread.start()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(f"http://127.0.0.1:{ui_port}/", timeout=5) as r:
                self.assertEqual(r.status, 200)
                html = r.read().decode()
                self.assertIn("Ember Mission Control", html)

            with opener.open(f"http://127.0.0.1:{ui_port}/api/snapshot?window=300", timeout=5) as r:
                self.assertEqual(r.status, 200)
                snap = json.loads(r.read().decode())
                self.assertTrue(snap["connected"])
                self.assertEqual(snap["latest"]["shadow_epochs"], 6)
                self.assertEqual(snap["latest"]["p2p_hydr_hits"], 87)
                self.assertEqual(snap["latest"]["prefix_refused_restores"], 2)
                self.assertEqual(snap["latest"]["vmm_host_cap_pages"], 630000)
                self.assertEqual(snap["breakdowns"]["p2p_hydration_declines"]["no_candidate"], 416.0)
                self.assertEqual(snap["breakdowns"]["prefix_refusals"]["media_unsupported"], 1.0)

            with opener.open(f"http://127.0.0.1:{ui_port}/api/raw", timeout=5) as r:
                self.assertEqual(r.status, 200)
                raw = json.loads(r.read().decode())
                self.assertGreater(raw["count"], 40)

            with opener.open(f"http://127.0.0.1:{ui_port}/api/health", timeout=5) as r:
                self.assertEqual(r.status, 200)
                health = json.loads(r.read().decode())
                self.assertTrue(health["ok"])
        finally:
            ui_srv.shutdown()
            ui_srv.server_close()
            mock_srv.shutdown()
            mock_srv.server_close()

    def test_prefix_hit_pct_uses_the_rolling_window(self) -> None:
        c = ember_live.MetricsCollector(
            "http://127.0.0.1:0", interval_s=1.0, quantile_window_s=60.0
        )
        p0 = c.ingest(
            1000.0,
            "ember_prefix_hits_total 400\nember_prefix_misses_total 100\n",
        )
        self.assertAlmostEqual(p0["prefix_hit_pct"], 80.0, places=2)
        p1 = c.ingest(
            1005.0,
            "ember_prefix_hits_total 450\nember_prefix_misses_total 120\n",
        )
        # Window deltas: +50 hits / (+50 + +20) misses = 71.43%, not the
        # cumulative 450 / 570 = 78.95%.
        self.assertAlmostEqual(p1["prefix_hit_pct"], 71.43, places=2)
        # A counter reset inside the window falls back to the new cumulative values.
        p2 = c.ingest(
            1010.0,
            "ember_prefix_hits_total 10\nember_prefix_misses_total 5\n",
        )
        self.assertAlmostEqual(p2["prefix_hit_pct"], 66.67, places=2)

    def test_grafana_dashboard_and_configs_valid(self) -> None:
        dash_path = OBS_DIR / "grafana" / "dashboards" / "ember-swarm.json"
        dash = json.loads(dash_path.read_text(encoding="utf-8"))
        self.assertEqual(dash["uid"], "ember-swarm-command")
        self.assertGreaterEqual(len(dash["panels"]), 20)

        # Unique panel IDs, non-overlapping gridPos, and valid datasource UID
        seen_ids: set[int] = set()
        referenced_ember_metrics: set[str] = set()
        rects: list[tuple[int, int, int, int, int]] = []
        for panel in dash["panels"]:
            pid = panel["id"]
            self.assertNotIn(pid, seen_ids, f"duplicate panel id {pid}")
            seen_ids.add(pid)
            gp = panel["gridPos"]
            x0, y0, x1, y1 = gp["x"], gp["y"], gp["x"] + gp["w"], gp["y"] + gp["h"]
            self.assertLessEqual(x1, 24, f"panel {pid} exceeds 24-col grid")
            for other_id, ox0, oy0, ox1, oy1 in rects:
                overlaps = x0 < ox1 and ox0 < x1 and y0 < oy1 and oy0 < y1
                self.assertFalse(overlaps, f"panel {pid} overlaps panel {other_id}")
            rects.append((pid, x0, y0, x1, y1))
            for tgt in panel.get("targets", []):
                self.assertEqual(tgt["datasource"]["uid"], "ember-prometheus")
                for m in re.findall(r"\bember_[a-z0-9_]+\b", tgt["expr"]):
                    referenced_ember_metrics.add(m)

        # Verify every ember_* metric referenced in Grafana PromQL and ember_live.py
        # exists in crates/ember-cli/src.
        codebase_metrics: set[str] = set()
        src_root = REPO_ROOT / "crates" / "ember-cli" / "src"
        for rs_path in src_root.rglob("*.rs"):
            txt = rs_path.read_text(encoding="utf-8", errors="ignore")
            for m in re.findall(r"\bember_[a-z0-9_]+\b", txt):
                codebase_metrics.add(m)
            # Histogram metrics emit `_bucket`, `_sum`, `_count` suffixes.
            for m in re.findall(r'"(ember_[a-z0-9_]+)"', txt):
                codebase_metrics.add(f"{m}_bucket")
                codebase_metrics.add(f"{m}_sum")
                codebase_metrics.add(f"{m}_count")

        missing = sorted(referenced_ember_metrics - codebase_metrics)
        self.assertEqual(missing, [], f"Grafana PromQL references unknown Ember metrics: {missing}")

        live_txt = (OBS_DIR / "ember_live.py").read_text(encoding="utf-8")
        live_metrics = {
            m for m in re.findall(r'"(ember_[a-z0-9_]+)"', live_txt) if m != "ember_live"
        }
        missing_live = sorted(live_metrics - codebase_metrics)
        self.assertEqual(missing_live, [], f"ember_live.py references unknown Ember metrics: {missing_live}")

        # Verify compose & prometheus template files exist and wire the right placeholder
        compose_txt = (OBS_DIR / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("ember-swarm.json", compose_txt)
        self.assertIn("EMBER_TARGET", compose_txt)
        prom_tmpl = (OBS_DIR / "prometheus" / "prometheus.yml.tmpl").read_text(encoding="utf-8")
        self.assertIn("__EMBER_TARGET__", prom_tmpl)
        self.assertIn("metrics_path: /metrics", prom_tmpl)


if __name__ == "__main__":
    unittest.main()
