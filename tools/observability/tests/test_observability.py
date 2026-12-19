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
ember_snapshot_overflow_host_rows 30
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
        self.assertFalse(p0["narrow_active"])
        self.assertEqual(p0["shadow_mode"], "auto")
        # Multi-lane planner ratio gauges must average (not sum): (4.20 + 2.70)/2 = 3.45
        self.assertAlmostEqual(p0["tok_per_spec"], 3.45, places=2)
        # Fallback per-lane ratio from gauge: (4.20/1 + 2.70/4)/2 = 2.44
        self.assertAlmostEqual(p0["tok_per_lane_step"], 2.44, places=2)
        # Per-lane decode throughput: 4200.5 / 16 = 262.5 tok/s/lane
        self.assertAlmostEqual(p0["decode_tps_per_lane"], 262.5, places=1)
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
        self.assertEqual(p0["overflow_vram_rows"], 16)
        self.assertEqual(p0["prefix_refused_restores"], 2)
        self.assertEqual(p0["prefix_refused_snapshots"], 8)
        self.assertEqual(p0["vmm_demoted_pages"], 400)
        self.assertEqual(p0["vmm_async_migrations"], 15)
        self.assertEqual(p0["vmm_displaced_retired"], 14)
        self.assertEqual(p0["vmm_vram_cap_pages"], 261764)
        self.assertEqual(p0["vmm_vram_used_pages"], 130882)
        self.assertEqual(p0["vmm_vram_free_pages"], 130882)
        self.assertAlmostEqual(p0["vmm_vram_used_pct"], 50.0, places=2)
        self.assertEqual(p0["vmm_host_cap_pages"], 630000)
        self.assertEqual(p0["vmm_host_used_pages"], 157500)
        self.assertEqual(p0["vmm_host_free_pages"], 472500)
        self.assertAlmostEqual(p0["vmm_host_used_pct"], 25.0, places=2)
        self.assertTrue(p0["vmm_active"])
        self.assertEqual(p0["kv_vram_cap_pages"], 261764)
        self.assertEqual(p0["kv_vram_used_pages"], 130882)
        self.assertEqual(p0["kv_total_cap_pages"], 891764)
        self.assertEqual(p0["kv_total_used_pages"], 288382)

        p1 = c.ingest(1005.0, SAMPLE_METRICS_T1, {"status": "serving"}, scrape_ms=1.1)
        self.assertTrue(p1["narrow_active"])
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
        self.assertIsNone(p1["vmm_vram_cap_pages"])
        self.assertIsNone(p1["vmm_host_cap_pages"])
        self.assertIsNone(p1["vmm_host_used_pct"])
        self.assertFalse(p1["vmm_active"])
        self.assertEqual(p1["kv_vram_cap_pages"], 10000)
        self.assertEqual(p1["kv_vram_used_pages"], 3000)
        self.assertEqual(p1["kv_vram_free_pages"], 7000)
        self.assertEqual(p1["kv_total_cap_pages"], 10000)
        self.assertEqual(p1["prefix_refused_restores"], 0)
        self.assertEqual(p1["prefix_refused_snapshots"], 0)
        # Narrow step rate over 5s: +50 / 5 = 10.0 steps/s
        self.assertAlmostEqual(p1["narrow_steps_s"], 10.0, places=2)

        # Counter reset (e.g. Ember binary swap): delta must stay non-negative
        reset_text = "ember_decode_tokens_total 200\nember_live_decode_tokens_per_second 0\n"
        p2 = c.ingest(1010.0, reset_text, None, scrape_ms=0.9)
        self.assertGreaterEqual(p2["decode_tps"], 0.0)
        self.assertIsNone(p2["decode_tps_per_lane"])

        # Weighted planner launch counters: 32 lanes * 10 launches = 320 lane-steps,
        # 832 tokens -> 83.2 tok/launch (batch) and 2.60 tok/lane/step (per lane).
        c2 = ember_live.MetricsCollector("http://127.0.0.1:0", interval_s=1.0)
        planner_text = (
            'ember_live_decode_tokens_per_second 3200.0\n'
            'ember_active_decode_lanes 64\n'
            'ember_planner_launch_shapes_total{lanes="32",shape="b32w6p192"} 10\n'
            'ember_planner_launch_tokens_total{lanes="32",shape="b32w6p192"} 832\n'
        )
        p_plan = c2.ingest(2000.0, planner_text, {"status": "serving"}, scrape_ms=1.0)
        self.assertAlmostEqual(p_plan["tok_per_spec"], 83.2, places=2)
        self.assertAlmostEqual(p_plan["tok_per_lane_step"], 2.60, places=2)
        self.assertAlmostEqual(p_plan["decode_tps_per_lane"], 50.0, places=1)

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

        collector = ember_live.MetricsCollector(
            f"http://127.0.0.1:{mock_port}",
            interval_s=0.5,
            page_tokens=128,
            page_bytes=122880,
        )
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
                self.assertIn("kKvSub", html)
                self.assertIn("kKvHostSub", html)
                self.assertIn("kKvHostBar", html)

            with opener.open(f"http://127.0.0.1:{ui_port}/api/snapshot?window=300", timeout=5) as r:
                self.assertEqual(r.status, 200)
                snap = json.loads(r.read().decode())
                self.assertTrue(snap["connected"])
                self.assertEqual(snap["kv_page_tokens"], 128)
                self.assertEqual(snap["kv_page_bytes"], 122880)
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
