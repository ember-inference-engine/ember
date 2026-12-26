#!/usr/bin/env python3
"""Zero-dependency live browser Mission Control dashboard for Ember.

Polls an Ember server's native Prometheus `/metrics` and `/health` endpoints,
computes live rates, rolling histogram quantiles (p50/p95/p99), and derived
KPIs across Dual-Mode Narrow/Wide, MTP+SA-16 speculation, dynamic Shadow EPLB,
KV cache, Cross-Rank BAR1 P2P hydration, Two-Tier Host-NUMA VMM, and Engram,
and serves a self-contained dark-mode WebUI on localhost (no Docker, no npm,
no CORS setup required).

Usage:
    python3 tools/observability/ember_live.py --target http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import http.server
import json
import math
import re
import socketserver
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

# Matches Prometheus exposition sample lines:
#   metric_name{k1="v1",k2="v2"} 123.45 [timestamp]
#   metric_name 123.45 [timestamp]
_SAMPLE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?Inf|NaN)(?:\s+\d+)?$"
)
_LABEL_RE = re.compile(r'[ \t]*([a-zA-Z_][a-zA-Z0-9_]*)[ \t]*=[ \t]*"((?:\\.|[^"\\])*)"[ \t]*(?:,|$)')

SHADOW_MODE_LABELS = {
    0: "off",
    1: "auto",
    2: "probe",
    3: "static",
}


def _unescape_label(raw: str) -> str:
    return (
        raw.replace(r"\\", "\\")
        .replace(r"\"", '"')
        .replace(r"\n", "\n")
    )


def parse_prometheus_text(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    """Parse Prometheus text exposition format into {metric_name: [(labels, value)]}."""
    series: dict[str, list[tuple[dict[str, str], float]]] = {}
    # Only LF terminates a sample. Other Unicode line breaks and CR can be
    # ordinary characters in a quoted label, not new exposition lines.
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _SAMPLE_RE.match(line)
        if not m:
            continue
        name, label_str, val_str = m.groups()
        try:
            val = float(val_str)
        except ValueError:
            continue
        # Non-finite samples (NaN, ±Inf) cannot be emitted as strict JSON by
        # the dashboard API, so drop them alongside unparseable values.
        if not math.isfinite(val):
            continue
        labels: dict[str, str] = {}
        if label_str:
            label_str = label_str.rstrip(" \t")
            pos = 0
            while pos < len(label_str):
                lm = _LABEL_RE.match(label_str, pos)
                if lm is None or lm.group(1) in labels:
                    break
                labels[lm.group(1)] = _unescape_label(lm.group(2))
                pos = lm.end()
            if pos != len(label_str):
                continue  # Never attribute a partially parsed sample to another series.
        series.setdefault(name, []).append((labels, val))
    return series


def sum_metric(
    parsed: dict[str, list[tuple[dict[str, str], float]]],
    name: str,
    label_filter: dict[str, str] | None = None,
) -> float | None:
    """Return the sum of samples for `name` matching `label_filter`, or None if absent."""
    samples = parsed.get(name)
    if not samples:
        return None
    total = 0.0
    matched = False
    for labels, val in samples:
        if label_filter and any(labels.get(k) != v for k, v in label_filter.items()):
            continue
        total += val
        matched = True
    return total if matched else None


def avg_metric(
    parsed: dict[str, list[tuple[dict[str, str], float]]],
    name: str,
    label_filter: dict[str, str] | None = None,
) -> float | None:
    """Return the arithmetic mean of samples for `name` matching `label_filter`, or None if absent."""
    samples = parsed.get(name)
    if not samples:
        return None
    total = 0.0
    count = 0
    for labels, val in samples:
        if label_filter and any(labels.get(k) != v for k, v in label_filter.items()):
            continue
        total += val
        count += 1
    return (total / count) if count > 0 else None


def breakdown_by_label(
    parsed: dict[str, list[tuple[dict[str, str], float]]],
    name: str,
    label_key: str,
) -> dict[str, float]:
    """Aggregate samples for `name` keyed by `label_key`."""
    out: dict[str, float] = {}
    for labels, val in parsed.get(name, ()):
        key = labels.get(label_key, "unknown")
        out[key] = out.get(key, 0.0) + val
    return out


def extract_histogram(
    parsed: dict[str, list[tuple[dict[str, str], float]]],
    base_name: str,
) -> list[tuple[float, float]]:
    """Extract sorted cumulative histogram buckets [(upper_bound, count)] for `base_name`."""
    buckets_map: dict[float, float] = {}
    for labels, val in parsed.get(f"{base_name}_bucket", ()):
        le_raw = labels.get("le")
        if le_raw is None:
            continue
        try:
            bound = math.inf if le_raw == "+Inf" else float(le_raw)
        except ValueError:
            continue
        buckets_map[bound] = buckets_map.get(bound, 0.0) + val
    return sorted(buckets_map.items(), key=lambda kv: kv[0])


def histogram_quantile(
    q: float,
    curr_buckets: list[tuple[float, float]],
    prev_buckets: list[tuple[float, float]] | None = None,
) -> float | None:
    """Prometheus-compatible linear-interpolated histogram quantile.

    When `prev_buckets` is provided and every bucket is monotonic (no counter
    reset), computes the quantile over the rolling delta `(curr - prev)`. Falls
    back to cumulative `curr_buckets` if the delta window has zero observations
    or a counter reset occurred.
    """
    if not curr_buckets:
        return None

    use_delta = False
    delta_buckets: list[tuple[float, float]] = []
    if prev_buckets and len(prev_buckets) == len(curr_buckets):
        ok = True
        for (b_c, v_c), (b_p, v_p) in zip(curr_buckets, prev_buckets):
            if b_c != b_p or v_c < v_p:
                ok = False
                break
            delta_buckets.append((b_c, v_c - v_p))
        if ok and delta_buckets and delta_buckets[-1][1] > 0.0:
            use_delta = True

    buckets = delta_buckets if use_delta else curr_buckets
    total = buckets[-1][1]
    if total <= 0.0:
        return None
    rank = q * total
    prev_bound = 0.0
    prev_count = 0.0
    for bound, count in buckets:
        if count >= rank:
            if math.isinf(bound):
                return prev_bound if prev_bound > 0.0 else None
            bucket_span = count - prev_count
            if bucket_span <= 0.0:
                return bound
            frac = (rank - prev_count) / bucket_span
            return prev_bound + (bound - prev_bound) * max(0.0, min(1.0, frac))
        prev_bound = bound
        prev_count = count
    return None


def safe_delta(curr: float | None, prev: float | None) -> float:
    """Non-negative counter delta (resets cleanly to `curr` if counter restarted)."""
    if curr is None:
        return 0.0
    if prev is None:
        return 0.0
    if curr >= prev:
        return curr - prev
    return curr


def safe_ratio_pct(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0.0:
        return None
    return max(0.0, min(100.0, 100.0 * num / den))


@dataclasses.dataclass
class SamplePoint:
    ts: float
    parsed: dict[str, list[tuple[dict[str, str], float]]]
    histograms: dict[str, list[tuple[float, float]]]
    point: dict[str, Any]


HISTOGRAM_METRICS = (
    "ember_time_to_first_token_seconds",
    "ember_inter_token_seconds",
    "ember_step_device_seconds",
    "ember_step_stall_us",
    "ember_engram_gather_seconds",
    "ember_decode_lanes",
)


class MetricsCollector:
    """Background poller and rolling ring buffer for an Ember target."""

    def __init__(
        self,
        target: str,
        interval_s: float = 1.0,
        max_samples: int = 3600,
        quantile_window_s: float = 60.0,
        api_key: str | None = None,
        timeout_s: float = 3.0,
        page_tokens: int | None = None,
        page_bytes: int | None = None,
        archive_hours: float = 24.0,
        archive_interval_s: float = 30.0,
        display_target: str | None = None,
        hide_target: bool | None = None,
    ) -> None:
        self.target = target.rstrip("/")
        self.display_target = display_target.strip() if (display_target and display_target.strip()) else None
        self.hide_target = (self.display_target is None) if hide_target is None else bool(hide_target)
        self.interval_s = max(0.25, interval_s)
        self.max_samples = max(60, max_samples)
        self.quantile_window_s = max(5.0, quantile_window_s)
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.page_tokens = page_tokens if (page_tokens and page_tokens > 0) else None
        self._detected_page_tokens: int | None = None
        self._models_probed: bool = False
        self.page_bytes = page_bytes if (page_bytes and page_bytes > 0) else None
        self.archive_hours = max(0.0, float(archive_hours))
        self.archive_interval_s = max(1.0, float(archive_interval_s))
        self._archive_maxlen = (
            max(1, int(math.ceil((self.archive_hours * 3600.0) / self.archive_interval_s)))
            if self.archive_hours > 0.0
            else 0
        )

        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: collections.deque[SamplePoint] = collections.deque(maxlen=self.max_samples)
        self._archive: collections.deque[dict[str, Any]] = collections.deque(maxlen=self._archive_maxlen)
        self._epoch_start_ts = -math.inf
        self._latest_health: dict[str, Any] | None = None
        self._latest_raw: dict[str, Any] = {}
        self._latest_breakdowns: dict[str, Any] = {}
        self._latest_gpus: list[dict[str, Any]] = []
        self._connected: bool = False
        self._last_error: str | None = None
        self._last_ok_ts: float | None = None
        self._scrape_ms: float = 0.0
        self._scrape_count: int = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run_loop, name="ember-live-poller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _fetch(self, path: str) -> tuple[int, str]:
        url = f"{self.target}{path}"
        headers = {"Accept": "text/plain, application/json;q=0.9"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, headers=headers)
        with self._opener.open(req, timeout=self.timeout_s) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")

    @staticmethod
    def _infer_page_tokens_from_models(models_obj: dict[str, Any] | None) -> int | None:
        if not isinstance(models_obj, dict):
            return None
        data = models_obj.get("data")
        if not isinstance(data, list) or not data:
            return None
        fallback_heuristic: int | None = None
        for entry in data:
            if not isinstance(entry, dict):
                continue
            flare = entry.get("flare")
            if isinstance(flare, dict):
                for key in ("kv_page_tokens", "page_tokens"):
                    val = flare.get(key)
                    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                        return val
            model_id = str(entry.get("id") or "").lower()
            if fallback_heuristic is None and "deepseek-v4.1" in model_id:
                fallback_heuristic = 128
        return fallback_heuristic

    def _probe_models_page_tokens(self) -> tuple[bool, int | None]:
        try:
            _, models_text = self._fetch("/v1/models")
            return True, self._infer_page_tokens_from_models(json.loads(models_text))
        except urllib.error.HTTPError as exc:
            code = getattr(exc, "code", 0)
            try:
                exc.close()
            except Exception:
                pass
            if 400 <= code < 500 and code != 429:
                return True, None
            return False, None
        except Exception:
            return False, None

    def poll_once(self) -> bool:
        t0 = time.monotonic()
        now = time.time()
        try:
            _, metrics_text = self._fetch("/metrics")
            health_obj: dict[str, Any] | None = None
            try:
                try:
                    _, health_text = self._fetch("/health")
                except urllib.error.HTTPError as exc:
                    health_text = exc.read().decode("utf-8", errors="replace")
                    exc.close()
                health_obj = json.loads(health_text)
            except Exception:
                health_obj = None
            should_probe_models = False
            with self._lock:
                if self.page_tokens is None and self._detected_page_tokens is None and not self._models_probed:
                    should_probe_models = True
            if should_probe_models:
                ok, detected = self._probe_models_page_tokens()
                with self._lock:
                    if ok:
                        self._models_probed = True
                    if detected is not None:
                        self._detected_page_tokens = detected
            scrape_ms = (time.monotonic() - t0) * 1000.0
            self.ingest(now, metrics_text, health_obj, scrape_ms)
            return True
        except Exception as exc:
            with self._lock:
                self._connected = False
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._scrape_ms = (time.monotonic() - t0) * 1000.0
            return False

    def ingest(
        self,
        ts: float,
        metrics_text: str,
        health_obj: dict[str, Any] | None = None,
        scrape_ms: float = 0.0,
    ) -> dict[str, Any]:
        """Parse one `/metrics` scrape, derive rates/quantiles, and append to ring buffer."""
        parsed = parse_prometheus_text(metrics_text)
        histos = {name: extract_histogram(parsed, name) for name in HISTOGRAM_METRICS}

        with self._lock:
            prev = self._samples[-1] if self._samples else None
            # A new process can surpass the old window's totals before that
            # window expires. Detect a restart against the adjacent scrape.
            restarted = False
            if prev is not None:
                for name in ("ember_requests_total", "ember_decode_tokens_total", "ember_prefill_tokens_total"):
                    current = sum_metric(parsed, name)
                    previous = sum_metric(prev.parsed, name)
                    if current is not None and previous is not None and current < previous:
                        restarted = True
                        break
            if restarted:
                short_ref = win_ref = None
                self._models_probed = False
                self._detected_page_tokens = None
            else:
                win_ref = self._find_window_ref(ts, self.quantile_window_s)
                short_ref = self._find_window_ref(ts, max(self.interval_s * 3.0, 5.0))

            gpus = self._extract_gpus(parsed)
            point = self._build_point(ts, parsed, histos, short_ref, win_ref, gpus)
            breakdowns = self._build_breakdowns(parsed)
            raw_flat = self._build_raw_table(parsed)

            if restarted:
                self._epoch_start_ts = ts
            self._samples.append(SamplePoint(ts=ts, parsed=parsed, histograms=histos, point=point))
            # Release raw parsed/histogram maps once a sample is strictly older
            # than both rolling window references so multi-hour retention stays
            # memory-bounded while preserving full-resolution chart points.
            prune_before = None
            if win_ref is not None and short_ref is not None:
                prune_before = min(win_ref.ts, short_ref.ts)
            elif win_ref is not None:
                prune_before = win_ref.ts
            if prune_before is not None and len(self._samples) > 2:
                for s in reversed(self._samples):
                    if s.ts >= prune_before:
                        continue
                    if not s.parsed and not s.histograms:
                        break
                    s.parsed = {}
                    s.histograms = {}
            if self._archive_maxlen > 0 and (
                not self._archive or (ts - float(self._archive[-1]["ts"])) >= self.archive_interval_s
            ):
                self._archive.append(point)
            self._latest_health = health_obj
            self._latest_breakdowns = breakdowns
            self._latest_gpus = gpus
            self._latest_raw = raw_flat
            self._connected = True
            self._last_error = None
            self._last_ok_ts = ts
            self._scrape_ms = round(scrape_ms, 2)
            self._scrape_count += 1
            return point

    def _find_window_ref(self, now: float, window_s: float) -> SamplePoint | None:
        if not self._samples:
            return None
        target_ts = max(now - window_s, self._epoch_start_ts)
        # Samples are appended in timestamp order; walk from the newest sample
        # so the common case touches only the window tail instead of scanning
        # the whole retained history.
        for s in reversed(self._samples):
            if s.ts <= target_ts:
                return s
        return self._samples[0]

    def _rate(
        self,
        parsed: dict[str, list[tuple[dict[str, str], float]]],
        ref: SamplePoint | None,
        dt: float,
        name: str,
        label_filter: dict[str, str] | None = None,
    ) -> float:
        if ref is None or dt <= 0.0:
            return 0.0
        curr = sum_metric(parsed, name, label_filter)
        prev = sum_metric(ref.parsed, name, label_filter)
        return safe_delta(curr, prev) / dt

    @staticmethod
    def _extract_gpus(
        parsed: dict[str, list[tuple[dict[str, str], float]]],
    ) -> list[dict[str, Any]]:
        """Extract sorted per-GPU NVML hardware readings from `ember_gpu_*` gauges."""
        cards: dict[tuple[str, str], dict[str, Any]] = {}

        def _entry(labels: dict[str, str]) -> dict[str, Any]:
            rank_s = labels.get("rank", "0")
            gpu_s = labels.get("gpu", rank_s)
            key = (rank_s, gpu_s)
            row = cards.get(key)
            if row is None:
                try:
                    rank_val: int | str = int(rank_s)
                except ValueError:
                    rank_val = rank_s
                try:
                    gpu_val: int | str = int(gpu_s)
                except ValueError:
                    gpu_val = gpu_s
                row = {"rank": rank_val, "gpu": gpu_val}
                cards[key] = row
            return row

        for labels, _ in parsed.get("ember_gpu_info", ()):
            row = _entry(labels)
            if labels.get("name"):
                row["name"] = labels["name"]

        numeric_fields = (
            ("ember_gpu_power_watts", "power_w", 2, 1.0),
            ("ember_gpu_power_limit_watts", "power_limit_w", 1, 1.0),
            ("ember_gpu_temperature_celsius", "temp_c", 0, 1.0),
            ("ember_gpu_utilization_percent", "gpu_util_pct", 0, 1.0),
            ("ember_gpu_memory_utilization_percent", "mem_util_pct", 0, 1.0),
            ("ember_gpu_memory_used_bytes", "mem_used_gib", 2, 1.0 / (1024.0**3)),
            ("ember_gpu_memory_total_bytes", "mem_total_gib", 2, 1.0 / (1024.0**3)),
            ("ember_gpu_sm_clock_mhz", "sm_mhz", 0, 1.0),
            ("ember_gpu_sm_max_clock_mhz", "sm_max_mhz", 0, 1.0),
            ("ember_gpu_mem_clock_mhz", "mem_mhz", 0, 1.0),
            ("ember_gpu_mem_max_clock_mhz", "mem_max_mhz", 0, 1.0),
            ("ember_gpu_gpc_clock_vf_offset_mhz", "gpc_vf_offset_mhz", 0, 1.0),
            ("ember_gpu_mem_clock_vf_offset_mhz", "mem_vf_offset_mhz", 0, 1.0),
        )
        for metric_name, field, digits, scale in numeric_fields:
            for labels, val in parsed.get(metric_name, ()):
                row = _entry(labels)
                scaled = val * scale
                row[field] = int(round(scaled)) if digits == 0 else round(scaled, digits)

        def _sort_key(item: dict[str, Any]) -> tuple[int, int | str, int, int | str]:
            r = item["rank"]
            g = item["gpu"]
            return (
                0 if isinstance(r, int) else 1,
                r,
                0 if isinstance(g, int) else 1,
                g,
            )

        return sorted(cards.values(), key=_sort_key)

    def _build_point(
        self,
        ts: float,
        parsed: dict[str, list[tuple[dict[str, str], float]]],
        histos: dict[str, list[tuple[float, float]]],
        short_ref: SamplePoint | None,
        win_ref: SamplePoint | None,
        gpus: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        dt_short = (ts - short_ref.ts) if short_ref is not None else 0.0
        dt_win = (ts - win_ref.ts) if win_ref is not None else 0.0

        # Throughput: prefer native live gauge when present & > 0, else rolling counter rate
        dec_rate = self._rate(parsed, short_ref, dt_short, "ember_decode_tokens_total")
        if dec_rate == 0.0:
            dec_rate = self._rate(parsed, short_ref, dt_short, "ember_completion_tokens_total")
        live_dec = sum_metric(parsed, "ember_live_decode_tokens_per_second")
        decode_tps = live_dec if (live_dec is not None and live_dec > 0.0) else dec_rate

        pref_rate = self._rate(parsed, short_ref, dt_short, "ember_prefill_tokens_total")
        live_pref = sum_metric(parsed, "ember_live_prefill_tokens_per_second")
        prefill_tps = live_pref if (live_pref is not None and live_pref > 0.0) else pref_rate

        # Concurrency & health
        active_reqs = sum_metric(parsed, "ember_active_requests") or 0.0
        queue_depth = sum_metric(parsed, "ember_admission_queue_depth") or 0.0
        active_lanes = sum_metric(parsed, "ember_active_decode_lanes") or 0.0
        queued_prefill = sum_metric(parsed, "ember_queued_prefill_lanes") or 0.0
        req_rate = self._rate(parsed, win_ref, dt_win, "ember_requests_total")
        requests_total = sum_metric(parsed, "ember_requests_total") or 0.0
        errors_total = sum_metric(parsed, "ember_errors_total") or 0.0
        queue_rejects = sum_metric(parsed, "ember_queue_rejections_total") or 0.0
        http_timeouts = sum_metric(parsed, "ember_http_timeouts_total") or 0.0
        conn_active = sum_metric(parsed, "ember_connections_active") or 0.0

        # Dual-Mode Narrow vs Wide
        # A non-dual-mode boot omits the gauge; only an explicit zero means Wide.
        narrow_gauge = sum_metric(parsed, "ember_dual_mode_narrow_active")
        narrow_active = narrow_gauge > 0.5 if narrow_gauge is not None else None
        n2w = sum_metric(parsed, "ember_dual_mode_transitions_total", {"direction": "narrow_to_wide"}) or 0.0
        w2n = sum_metric(parsed, "ember_dual_mode_transitions_total", {"direction": "wide_to_narrow"}) or 0.0
        narrow_steps_s = self._rate(parsed, short_ref, dt_short, "ember_dual_mode_steps_total", {"mode": "narrow"})
        wide_steps_s = self._rate(parsed, short_ref, dt_short, "ember_dual_mode_steps_total", {"mode": "wide"})
        decode_steps_s = self._rate(parsed, short_ref, dt_short, "ember_phase_steps_total", {"phase": "decode"})
        prefill_steps_s = self._rate(parsed, short_ref, dt_short, "ember_phase_steps_total", {"phase": "prefill"})
        hetero_steps_s = self._rate(parsed, short_ref, dt_short, "ember_phase_steps_total", {"phase": "hetero"})

        # Rolling histogram quantiles
        def q_ms(name: str, q: float, scale: float = 1000.0) -> float | None:
            ref_h = win_ref.histograms.get(name) if win_ref is not None else None
            v = histogram_quantile(q, histos.get(name, []), ref_h)
            return round(v * scale, 3) if v is not None else None

        ttft_p50 = q_ms("ember_time_to_first_token_seconds", 0.50)
        ttft_p95 = q_ms("ember_time_to_first_token_seconds", 0.95)
        ttft_p99 = q_ms("ember_time_to_first_token_seconds", 0.99)
        itl_p50 = q_ms("ember_inter_token_seconds", 0.50)
        itl_p95 = q_ms("ember_inter_token_seconds", 0.95)
        itl_p99 = q_ms("ember_inter_token_seconds", 0.99)
        step_dev_p50 = q_ms("ember_step_device_seconds", 0.50)
        step_dev_p95 = q_ms("ember_step_device_seconds", 0.95)
        stall_p50_us = q_ms("ember_step_stall_us", 0.50, scale=1.0)
        stall_p95_us = q_ms("ember_step_stall_us", 0.95, scale=1.0)
        engram_gather_p95 = q_ms("ember_engram_gather_seconds", 0.95)
        coll_wait_share = (sum_metric(parsed, "ember_step_collective_wait_share") or 0.0) * 100.0

        # Speculation: MTP-5 + SA-16
        # `ember_planner_launch_tokens_total` / `ember_planner_launch_shapes_total`
        # and `ember_planner_tokens_per_spec_launch` count batch-total tokens per
        # launch across all `lanes` in that launch. Counters are also split by `shape`,
        # and dense launches have no speculative tokens or packed rows, so exclude
        # `shape="dense"` from both sides of the speculative ratios. Compute both:
        # - `tok_per_lane_step`: true per-lane accepted tokens per step (rolling window
        #   preferred, falling back to cumulative) by weighting launches by `lanes`,
        # - `tok_per_spec`: batch-total tokens per launch across all active lanes in the batch.
        def _planner_launch_totals(
            p: dict[str, list[tuple[dict[str, str], float]]],
        ) -> tuple[float, float, float, float, bool, bool, bool]:
            toks = 0.0
            launches = 0.0
            lane_steps = 0.0
            rows = 0.0
            saw_toks = False
            saw_launches = False
            saw_rows = False
            for labels, val in p.get("ember_planner_launch_tokens_total", ()):
                if labels.get("shape") != "dense":
                    toks += val
                    saw_toks = True
            for labels, val in p.get("ember_planner_launch_shapes_total", ()):
                if labels.get("shape") != "dense":
                    launches += val
                    saw_launches = True
                    try:
                        n_lanes = int(labels.get("lanes", "0"))
                    except ValueError:
                        n_lanes = 0
                    if n_lanes > 0:
                        lane_steps += n_lanes * val
            for labels, val in p.get("ember_planner_launch_packed_rows_total", ()):
                if labels.get("shape") != "dense":
                    rows += val
                    saw_rows = True
            return toks, launches, lane_steps, rows, saw_toks, saw_launches, saw_rows

        (
            launch_toks,
            launch_shapes,
            launch_lane_steps,
            launch_rows,
            saw_spec_tokens,
            saw_spec_launches,
            saw_spec_rows,
        ) = _planner_launch_totals(parsed)
        ref_toks, ref_shapes, ref_lane_steps, _, _, _, _ = (
            _planner_launch_totals(win_ref.parsed)
            if win_ref
            else (0.0, 0.0, 0.0, 0.0, False, False, False)
        )
        win_toks = safe_delta(launch_toks, ref_toks) if win_ref else 0.0
        win_shapes = safe_delta(launch_shapes, ref_shapes) if win_ref else 0.0
        win_lane_steps = safe_delta(launch_lane_steps, ref_lane_steps) if win_ref else 0.0

        if saw_spec_tokens and win_shapes > 0.0:
            tok_per_spec = win_toks / win_shapes
        elif saw_spec_tokens and saw_spec_launches and launch_shapes > 0.0:
            tok_per_spec = launch_toks / launch_shapes
        else:
            tok_per_spec = avg_metric(parsed, "ember_planner_tokens_per_spec_launch") or 0.0

        if saw_spec_tokens and win_lane_steps > 0.0:
            tok_per_lane_step = win_toks / win_lane_steps
        elif saw_spec_tokens and launch_lane_steps > 0.0:
            tok_per_lane_step = launch_toks / launch_lane_steps
        else:
            gauge_per_lane: list[float] = []
            for labels, val in parsed.get("ember_planner_tokens_per_spec_launch", ()):
                try:
                    n_lanes = int(labels.get("lanes", "0"))
                except ValueError:
                    n_lanes = 0
                if n_lanes > 0:
                    gauge_per_lane.append(val / n_lanes)
            tok_per_lane_step = (
                (sum(gauge_per_lane) / len(gauge_per_lane)) if gauge_per_lane else 0.0
            )

        tok_per_row = (
            (launch_toks / launch_rows)
            if (saw_spec_tokens and saw_spec_rows and launch_rows > 0.0)
            else (avg_metric(parsed, "ember_planner_tokens_per_packed_row") or 0.0)
        )
        decode_tps_per_lane = (decode_tps / active_lanes) if active_lanes > 0.0 else None
        sa_acc_total = sum_metric(parsed, "ember_sa_tail_accepted_tokens_total") or 0.0
        sa_draft_total = sum_metric(parsed, "ember_sa_tail_draft_tokens_total") or 0.0
        sa_acc_win = safe_delta(
            sa_acc_total,
            sum_metric(win_ref.parsed, "ember_sa_tail_accepted_tokens_total") if win_ref else None,
        )
        sa_draft_win = safe_delta(
            sa_draft_total,
            sum_metric(win_ref.parsed, "ember_sa_tail_draft_tokens_total") if win_ref else None,
        )
        sa_accept_pct = (
            safe_ratio_pct(sa_acc_win, sa_draft_win)
            if sa_draft_win > 0.0
            else safe_ratio_pct(sa_acc_total, sa_draft_total)
        )
        sa_accept_cum_pct = safe_ratio_pct(sa_acc_total, sa_draft_total)
        sa_trig_s = self._rate(parsed, short_ref, dt_short, "ember_sa_tail_triggered_lanes_total")
        sa_h2d_kbs = self._rate(parsed, short_ref, dt_short, "ember_sa_tail_h2d_bytes_total") / 1024.0

        # Dynamic Shadow EPLB (#2519 + #2537)
        shadow_mode_num = int(round(sum_metric(parsed, "ember_shadow_mode") or 0.0))
        shadow_mode = SHADOW_MODE_LABELS.get(shadow_mode_num, str(shadow_mode_num))
        shadow_pop = sum_metric(parsed, "ember_shadow_populated_slots") or 0.0
        shadow_tot = sum_metric(parsed, "ember_shadow_total_slots") or 0.0
        shadow_hits_tot = sum_metric(parsed, "ember_shadow_hit_tokens_total") or 0.0
        shadow_rem_tot = sum_metric(parsed, "ember_shadow_remote_routed_tokens_total") or 0.0
        shadow_hits_win = safe_delta(
            shadow_hits_tot,
            sum_metric(win_ref.parsed, "ember_shadow_hit_tokens_total") if win_ref else None,
        )
        shadow_rem_win = safe_delta(
            shadow_rem_tot,
            sum_metric(win_ref.parsed, "ember_shadow_remote_routed_tokens_total") if win_ref else None,
        )
        shadow_hit_pct = (
            safe_ratio_pct(shadow_hits_win, shadow_rem_win)
            if shadow_rem_win > 0.0
            else safe_ratio_pct(shadow_hits_tot, shadow_rem_tot)
        )
        shadow_base_sends = sum_metric(parsed, "ember_shadow_baseline_remote_sends_total") or 0.0
        shadow_elim_sends = sum_metric(parsed, "ember_shadow_eliminated_remote_sends_total") or 0.0
        shadow_elim_win = safe_delta(
            shadow_elim_sends,
            sum_metric(win_ref.parsed, "ember_shadow_eliminated_remote_sends_total") if win_ref else None,
        )
        shadow_base_win = safe_delta(
            shadow_base_sends,
            sum_metric(win_ref.parsed, "ember_shadow_baseline_remote_sends_total") if win_ref else None,
        )
        shadow_elim_pct = (
            safe_ratio_pct(shadow_elim_win, shadow_base_win)
            if shadow_base_win > 0.0
            else safe_ratio_pct(shadow_elim_sends, shadow_base_sends)
        )
        def _bps_pct(metric_name: str) -> float | None:
            raw = sum_metric(parsed, metric_name)
            return round(raw / 100.0, 2) if raw is not None else None

        shadow_oracle_pct = _bps_pct("ember_shadow_oracle_topk_remote_deflected_bps")
        shadow_oracle_u1_pct = _bps_pct("ember_shadow_oracle_uniform_k1_bps")
        shadow_oracle_u2_pct = _bps_pct("ember_shadow_oracle_uniform_k2_bps")
        shadow_oracle_u4_pct = _bps_pct("ember_shadow_oracle_uniform_k4_bps")
        shadow_oracle_u8_pct = _bps_pct("ember_shadow_oracle_uniform_k8_bps")
        shadow_oracle_u16_pct = _bps_pct("ember_shadow_oracle_uniform_k16_bps")
        shadow_oracle_e1_pct = _bps_pct("ember_shadow_oracle_elastic_k1_bps")
        shadow_oracle_e2_pct = _bps_pct("ember_shadow_oracle_elastic_k2_bps")
        shadow_oracle_e4_pct = _bps_pct("ember_shadow_oracle_elastic_k4_bps")
        shadow_oracle_e8_pct = _bps_pct("ember_shadow_oracle_elastic_k8_bps")
        shadow_epochs = sum_metric(parsed, "ember_shadow_refresh_epochs_total") or 0.0
        shadow_swaps = sum_metric(parsed, "ember_shadow_swaps_applied_total") or 0.0
        shadow_p2p_mb = (sum_metric(parsed, "ember_shadow_swap_p2p_bytes_total") or 0.0) / (1024.0 * 1024.0)

        # KV Pool, Prefix Cache, Cross-Rank BAR1 P2P & Live Rebalance
        kv_used = sum_metric(parsed, "ember_kv_pool_used_pages") or 0.0
        kv_cap = sum_metric(parsed, "ember_kv_pool_capacity_pages") or 0.0
        kv_free = sum_metric(parsed, "ember_kv_pool_free_pages") or 0.0
        kv_water = sum_metric(parsed, "ember_kv_pool_watermark_pages") or 0.0
        kv_used_pct = safe_ratio_pct(kv_used, kv_cap)

        prompt_tot = sum_metric(parsed, "ember_prompt_tokens_total") or 0.0
        cached_tot = sum_metric(parsed, "ember_cached_tokens_total") or 0.0
        prompt_win = safe_delta(
            prompt_tot,
            sum_metric(win_ref.parsed, "ember_prompt_tokens_total") if win_ref else None,
        )
        cached_win = safe_delta(
            cached_tot,
            sum_metric(win_ref.parsed, "ember_cached_tokens_total") if win_ref else None,
        )
        cached_share_pct = (
            safe_ratio_pct(cached_win, prompt_win)
            if prompt_win > 0.0
            else safe_ratio_pct(cached_tot, prompt_tot)
        )
        pref_hits = sum_metric(parsed, "ember_prefix_hits_total") or 0.0
        pref_miss = sum_metric(parsed, "ember_prefix_misses_total") or 0.0
        pref_hits_win = safe_delta(
            pref_hits,
            sum_metric(win_ref.parsed, "ember_prefix_hits_total") if win_ref else None,
        )
        pref_miss_win = safe_delta(
            pref_miss,
            sum_metric(win_ref.parsed, "ember_prefix_misses_total") if win_ref else None,
        )
        prefix_hit_pct = (
            safe_ratio_pct(pref_hits_win, pref_hits_win + pref_miss_win)
            if (pref_hits_win + pref_miss_win) > 0.0
            else safe_ratio_pct(pref_hits, pref_hits + pref_miss)
        )
        prefix_refused_restores = sum_metric(parsed, "ember_prefix_refused_restores_total") or 0.0
        prefix_refused_snapshots = sum_metric(parsed, "ember_prefix_refused_snapshots_total") or 0.0
        # Area-02 keep-alive / prefix-guard / continuation / quarantine /
        # host-cache telemetry (#2656/#2657/#2658/#2662).
        # Process-shared series (keep-alive, boot quarantine, host caches) use
        # max when repeated samples exist; replicated continuation anchors use
        # authority rank 0 (matching world_proxy::metrics::Scope::Rank0 and
        # GET /v1/continuations); disjoint rank-owned series (prefix-guard
        # rejects, committed continuation delta tokens saved) sum across ranks.
        def area02_max(name: str) -> float:
            samples = parsed.get(name)
            return max((val for _, val in samples), default=0.0) if samples else 0.0

        def area02_rank0_or_first(name: str) -> float:
            samples = parsed.get(name)
            if not samples:
                return 0.0
            for labels, val in samples:
                if labels.get("rank") == "0":
                    return val
            return samples[0][1]

        keep_alive_reused = area02_max("ember_keep_alive_reused_total")
        keep_alive_closed = area02_max("ember_keep_alive_connections_closed_total")
        prefix_guard_rejects = sum_metric(parsed, "ember_prefix_guard_rejects_total") or 0.0
        anchors_active = area02_rank0_or_first("ember_anchors_active")
        continuation_delta_saved = (
            sum_metric(parsed, "ember_continuations_delta_tokens_saved_total") or 0.0
        )
        quarantined_graphs = area02_max("ember_quarantined_unmapped_graphs_total")
        prompt_token_cache_mb = area02_max("ember_prompt_token_cache_bytes") / (1024.0 * 1024.0)
        prompt_token_cache_limit_mb = (
            area02_max("ember_prompt_token_cache_limit_bytes") / (1024.0 * 1024.0)
        )
        raw_prefix_cache_mb = area02_max("ember_raw_prefix_cache_bytes") / (1024.0 * 1024.0)
        raw_prefix_cache_limit_mb = (
            area02_max("ember_raw_prefix_cache_limit_bytes") / (1024.0 * 1024.0)
        )

        p2p_hydr_hits = sum_metric(parsed, "ember_wide_peer_hydration_hits_total") or 0.0
        p2p_hydr_attempts = sum_metric(parsed, "ember_wide_peer_hydration_attempts_total") or 0.0
        p2p_recomp_saved = sum_metric(parsed, "ember_wide_peer_hydration_recompute_avoided_tokens_total") or 0.0
        p2p_hydr_mb = (sum_metric(parsed, "ember_wide_peer_hydration_bytes_total") or 0.0) / (1024.0 * 1024.0)
        rebal_migs = sum_metric(parsed, "ember_wide_rebalance_migrations_total") or 0.0
        rebal_aborts = sum_metric(parsed, "ember_wide_rebalance_aborts_total") or 0.0
        rebal_p2p_mb = (sum_metric(parsed, "ember_wide_rebalance_p2p_bytes_total") or 0.0) / (1024.0 * 1024.0)
        rebal_dedup_mb = (sum_metric(parsed, "ember_wide_rebalance_dedup_saved_p2p_bytes_total") or 0.0) / (1024.0 * 1024.0)

        # Two-Tier Host-NUMA VMM (#2533 / #2591 / #2592) & Snapshot Overflow
        vmm_demoted_pages = sum_metric(parsed, "ember_vmm_tier_demoted_pages_total") or 0.0
        vmm_promoted_pages = sum_metric(parsed, "ember_vmm_tier_promoted_pages_total") or 0.0
        vmm_demoted_mb = (sum_metric(parsed, "ember_vmm_tier_demoted_pcie_bytes_total") or 0.0) / (1024.0 * 1024.0)
        vmm_promoted_mb = (sum_metric(parsed, "ember_vmm_tier_promoted_pcie_bytes_total") or 0.0) / (1024.0 * 1024.0)
        vmm_d2d_mb = (sum_metric(parsed, "ember_vmm_tier_gddr7_d2d_bytes_total") or 0.0) / (1024.0 * 1024.0)
        vmm_async_migrations = sum_metric(parsed, "ember_vmm_tier_async_migrations_total") or 0.0
        vmm_displaced_retired = sum_metric(parsed, "ember_vmm_tier_displaced_leases_retired_total") or 0.0
        vmm_failures = sum_metric(parsed, "ember_vmm_tier_migration_failures_total") or 0.0
        vmm_vram_cap = sum_metric(parsed, "ember_vmm_tier_vram_capacity_pages")
        vmm_vram_used = sum_metric(parsed, "ember_vmm_tier_vram_used_pages")
        vmm_vram_used_pct = safe_ratio_pct(vmm_vram_used, vmm_vram_cap)
        vmm_host_cap = sum_metric(parsed, "ember_vmm_tier_host_capacity_pages")
        vmm_host_used = sum_metric(parsed, "ember_vmm_tier_host_used_pages")
        vmm_host_used_pct = safe_ratio_pct(vmm_host_used, vmm_host_cap)
        vmm_active = vmm_host_cap is not None and vmm_host_cap > 0.0
        vmm_vram_free = (
            max(0.0, vmm_vram_cap - (vmm_vram_used or 0.0)) if vmm_vram_cap is not None else None
        )
        vmm_host_free = (
            max(0.0, vmm_host_cap - (vmm_host_used or 0.0)) if vmm_host_cap is not None else None
        )
        kv_vram_cap = vmm_vram_cap if (vmm_active and vmm_vram_cap is not None) else kv_cap
        kv_vram_used = vmm_vram_used if (vmm_active and vmm_vram_used is not None) else kv_used
        kv_vram_free = vmm_vram_free if (vmm_active and vmm_vram_free is not None) else kv_free
        kv_vram_used_pct = safe_ratio_pct(kv_vram_used, kv_vram_cap)
        # On multi-rank DP-EP worlds, world_proxy/metrics.rs merges both
        # ember_kv_pool_{capacity,used}_pages and all four
        # ember_vmm_tier_{vram,host}_{capacity,used}_pages with Scope::Sum,
        # so the combined numerator and denominator stay in fleet-wide Sum scope
        # (only ember_kv_pool_watermark_pages is Scope::Max -> peak/rank).
        kv_total_cap = (
            max(kv_cap, (vmm_vram_cap or 0.0) + (vmm_host_cap or 0.0)) if vmm_active else kv_cap
        )
        kv_total_used = (
            (vmm_vram_used + (vmm_host_used or 0.0))
            if (vmm_active and vmm_vram_used is not None)
            else kv_used
        )
        kv_total_used_pct = safe_ratio_pct(kv_total_used, kv_total_cap)
        # The exact/reply counts span both tiers; host rows are a subset.
        overflow_rows = sum_metric(parsed, "ember_snapshot_overflow_rows") or 0.0
        overflow_host_rows = sum_metric(parsed, "ember_snapshot_overflow_host_rows") or 0.0
        overflow_vram_rows = max(0.0, overflow_rows - overflow_host_rows)
        overflow_host_cap = sum_metric(parsed, "ember_snapshot_overflow_host_rows_capacity") or 0.0

        # Residency and gather delivery are independently optional.
        engram_res_frac = sum_metric(parsed, "ember_engram_resident_fraction")
        engram_locked_bytes = sum_metric(parsed, "ember_engram_resident_locked_bytes")
        engram_major_faults = sum_metric(parsed, "ember_engram_gather_major_faults_total")

        # Live per-GPU NVML hardware telemetry (optional; absent when server has no NVML).
        gpu_rows = gpus if gpus is not None else self._extract_gpus(parsed)
        gpu_count = len(gpu_rows)

        def _gpu_vals(key: str) -> list[float]:
            return [float(r[key]) for r in gpu_rows if r.get(key) is not None]

        gpu_powers = _gpu_vals("power_w")
        gpu_limits = _gpu_vals("power_limit_w")
        gpu_temps = _gpu_vals("temp_c")
        gpu_utils = _gpu_vals("gpu_util_pct")
        gpu_mem_utils = _gpu_vals("mem_util_pct")
        gpu_mem_useds = _gpu_vals("mem_used_gib")
        gpu_mem_totals = _gpu_vals("mem_total_gib")
        gpu_sms = _gpu_vals("sm_mhz")
        gpu_sm_maxs = _gpu_vals("sm_max_mhz")
        gpu_mems = _gpu_vals("mem_mhz")
        gpu_mem_maxs = _gpu_vals("mem_max_mhz")
        gpu_gpc_vfs = _gpu_vals("gpc_vf_offset_mhz")
        gpu_mem_vfs = _gpu_vals("mem_vf_offset_mhz")

        gpu_power_w = round(sum(gpu_powers), 1) if gpu_powers else None
        gpu_power_limit_w = round(sum(gpu_limits), 1) if gpu_limits else None
        gpu_tok_per_watt = (
            round(decode_tps / gpu_power_w, 2)
            if (gpu_power_w is not None and gpu_power_w > 0.0)
            else None
        )

        return {
            "ts": round(ts, 2),
            "decode_tps": round(decode_tps, 1),
            "decode_tps_per_lane": round(decode_tps_per_lane, 1) if decode_tps_per_lane is not None else None,
            "prefill_tps": round(prefill_tps, 1),
            "active_requests": round(active_reqs, 1),
            "queue_depth": round(queue_depth, 1),
            "active_lanes": round(active_lanes, 1),
            "queued_prefill": round(queued_prefill, 1),
            "req_rate": round(req_rate, 3),
            "requests_total": int(round(requests_total)),
            "errors_total": int(round(errors_total)),
            "queue_rejects": int(round(queue_rejects)),
            "http_timeouts": int(round(http_timeouts)),
            "connections_active": int(round(conn_active)),
            "narrow_active": narrow_active,
            "n2w_transitions": int(round(n2w)),
            "w2n_transitions": int(round(w2n)),
            "narrow_steps_s": round(narrow_steps_s, 2),
            "wide_steps_s": round(wide_steps_s, 2),
            "decode_steps_s": round(decode_steps_s, 2),
            "prefill_steps_s": round(prefill_steps_s, 2),
            "hetero_steps_s": round(hetero_steps_s, 2),
            "ttft_p50_ms": ttft_p50,
            "ttft_p95_ms": ttft_p95,
            "ttft_p99_ms": ttft_p99,
            "itl_p50_ms": itl_p50,
            "itl_p95_ms": itl_p95,
            "itl_p99_ms": itl_p99,
            "step_dev_p50_ms": step_dev_p50,
            "step_dev_p95_ms": step_dev_p95,
            "stall_p50_us": stall_p50_us,
            "stall_p95_us": stall_p95_us,
            "coll_wait_share_pct": round(coll_wait_share, 2),
            "tok_per_spec": round(tok_per_spec, 2),
            "tok_per_lane_step": round(tok_per_lane_step, 2),
            "tok_per_row": round(tok_per_row, 3),
            "sa_accept_pct": round(sa_accept_pct, 2) if sa_accept_pct is not None else None,
            "sa_accept_cum_pct": round(sa_accept_cum_pct, 2) if sa_accept_cum_pct is not None else None,
            "sa_draft_total": int(round(sa_draft_total)),
            "sa_acc_total": int(round(sa_acc_total)),
            "sa_trig_s": round(sa_trig_s, 2),
            "sa_h2d_kbs": round(sa_h2d_kbs, 1),
            "shadow_mode": shadow_mode,
            "shadow_pop_slots": int(round(shadow_pop)),
            "shadow_tot_slots": int(round(shadow_tot)),
            "shadow_hit_pct": round(shadow_hit_pct, 2) if shadow_hit_pct is not None else None,
            "shadow_elim_pct": round(shadow_elim_pct, 2) if shadow_elim_pct is not None else None,
            "shadow_oracle_pct": shadow_oracle_pct,
            "shadow_oracle_u1_pct": shadow_oracle_u1_pct,
            "shadow_oracle_u2_pct": shadow_oracle_u2_pct,
            "shadow_oracle_u4_pct": shadow_oracle_u4_pct,
            "shadow_oracle_u8_pct": shadow_oracle_u8_pct,
            "shadow_oracle_u16_pct": shadow_oracle_u16_pct,
            "shadow_oracle_e1_pct": shadow_oracle_e1_pct,
            "shadow_oracle_e2_pct": shadow_oracle_e2_pct,
            "shadow_oracle_e4_pct": shadow_oracle_e4_pct,
            "shadow_oracle_e8_pct": shadow_oracle_e8_pct,
            "shadow_epochs": int(round(shadow_epochs)),
            "shadow_swaps": int(round(shadow_swaps)),
            "shadow_p2p_mb": round(shadow_p2p_mb, 1),
            "kv_used_pages": int(round(kv_used)),
            "kv_cap_pages": int(round(kv_cap)),
            "kv_free_pages": int(round(kv_free)),
            "kv_water_pages": int(round(kv_water)),
            "kv_used_pct": round(kv_used_pct, 2) if kv_used_pct is not None else None,
            "cached_share_pct": round(cached_share_pct, 2) if cached_share_pct is not None else None,
            "prefix_hit_pct": round(prefix_hit_pct, 2) if prefix_hit_pct is not None else None,
            "prefix_refused_restores": int(round(prefix_refused_restores)),
            "prefix_refused_snapshots": int(round(prefix_refused_snapshots)),
            "keep_alive_reused": int(round(keep_alive_reused)),
            "keep_alive_closed": int(round(keep_alive_closed)),
            "prefix_guard_rejects": int(round(prefix_guard_rejects)),
            "anchors_active": int(round(anchors_active)),
            "continuation_delta_saved": int(round(continuation_delta_saved)),
            "quarantined_graphs": int(round(quarantined_graphs)),
            "prompt_token_cache_mb": round(prompt_token_cache_mb, 1),
            "prompt_token_cache_limit_mb": round(prompt_token_cache_limit_mb, 1),
            "raw_prefix_cache_mb": round(raw_prefix_cache_mb, 1),
            "raw_prefix_cache_limit_mb": round(raw_prefix_cache_limit_mb, 1),
            "p2p_hydr_hits": int(round(p2p_hydr_hits)),
            "p2p_hydr_attempts": int(round(p2p_hydr_attempts)),
            "p2p_recomp_saved_m": round(p2p_recomp_saved / 1e6, 3),
            "p2p_hydr_mb": round(p2p_hydr_mb, 1),
            "rebal_migs": int(round(rebal_migs)),
            "rebal_aborts": int(round(rebal_aborts)),
            "rebal_p2p_mb": round(rebal_p2p_mb, 1),
            "rebal_dedup_mb": round(rebal_dedup_mb, 1),
            "vmm_demoted_pages": int(round(vmm_demoted_pages)),
            "vmm_promoted_pages": int(round(vmm_promoted_pages)),
            "vmm_demoted_mb": round(vmm_demoted_mb, 1),
            "vmm_promoted_mb": round(vmm_promoted_mb, 1),
            "vmm_d2d_mb": round(vmm_d2d_mb, 1),
            "vmm_async_migrations": int(round(vmm_async_migrations)),
            "vmm_displaced_retired": int(round(vmm_displaced_retired)),
            "vmm_failures": int(round(vmm_failures)),
            "vmm_vram_cap_pages": int(round(vmm_vram_cap)) if vmm_vram_cap is not None else None,
            "vmm_vram_used_pages": int(round(vmm_vram_used)) if vmm_vram_used is not None else None,
            "vmm_vram_free_pages": int(round(vmm_vram_free)) if vmm_vram_free is not None else None,
            "vmm_vram_used_pct": round(vmm_vram_used_pct, 2) if vmm_vram_used_pct is not None else None,
            "vmm_host_cap_pages": int(round(vmm_host_cap)) if vmm_host_cap is not None else None,
            "vmm_host_used_pages": int(round(vmm_host_used)) if vmm_host_used is not None else None,
            "vmm_host_free_pages": int(round(vmm_host_free)) if vmm_host_free is not None else None,
            "vmm_host_used_pct": round(vmm_host_used_pct, 2) if vmm_host_used_pct is not None else None,
            "vmm_active": vmm_active,
            "kv_vram_cap_pages": int(round(kv_vram_cap)),
            "kv_vram_used_pages": int(round(kv_vram_used)),
            "kv_vram_free_pages": int(round(kv_vram_free)),
            "kv_vram_used_pct": round(kv_vram_used_pct, 2) if kv_vram_used_pct is not None else None,
            "kv_total_cap_pages": int(round(kv_total_cap)),
            "kv_total_used_pages": int(round(kv_total_used)),
            "kv_total_used_pct": round(kv_total_used_pct, 2) if kv_total_used_pct is not None else None,
            "overflow_vram_rows": int(round(overflow_vram_rows)),
            "overflow_host_rows": int(round(overflow_host_rows)),
            "overflow_host_cap": int(round(overflow_host_cap)),
            "engram_res_pct": round(engram_res_frac * 100, 2) if engram_res_frac is not None else None,
            "engram_locked_gb": round(engram_locked_bytes / 1024**3, 2) if engram_locked_bytes is not None else None,
            "engram_gather_p95_ms": engram_gather_p95,
            "engram_major_faults": round(engram_major_faults) if engram_major_faults is not None else None,
            "gpu_count": gpu_count,
            "gpu_power_w": gpu_power_w,
            "gpu_power_limit_w": gpu_power_limit_w,
            "gpu_tok_per_watt": gpu_tok_per_watt,
            "gpu_temp_avg_c": round(sum(gpu_temps) / len(gpu_temps), 1) if gpu_temps else None,
            "gpu_temp_max_c": int(round(max(gpu_temps))) if gpu_temps else None,
            "gpu_util_avg_pct": round(sum(gpu_utils) / len(gpu_utils), 1) if gpu_utils else None,
            "gpu_mem_util_avg_pct": (
                round(sum(gpu_mem_utils) / len(gpu_mem_utils), 1) if gpu_mem_utils else None
            ),
            "gpu_mem_used_gib": round(sum(gpu_mem_useds), 1) if gpu_mem_useds else None,
            "gpu_mem_total_gib": round(sum(gpu_mem_totals), 1) if gpu_mem_totals else None,
            "gpu_sm_mhz_avg": int(round(sum(gpu_sms) / len(gpu_sms))) if gpu_sms else None,
            "gpu_sm_max_mhz": int(round(max(gpu_sm_maxs))) if gpu_sm_maxs else None,
            "gpu_mem_mhz_avg": int(round(sum(gpu_mems) / len(gpu_mems))) if gpu_mems else None,
            "gpu_mem_max_mhz": int(round(max(gpu_mem_maxs))) if gpu_mem_maxs else None,
            "gpu_gpc_vf_min_mhz": int(round(min(gpu_gpc_vfs))) if gpu_gpc_vfs else None,
            "gpu_gpc_vf_max_mhz": int(round(max(gpu_gpc_vfs))) if gpu_gpc_vfs else None,
            "gpu_mem_vf_min_mhz": int(round(min(gpu_mem_vfs))) if gpu_mem_vfs else None,
            "gpu_mem_vf_max_mhz": int(round(max(gpu_mem_vfs))) if gpu_mem_vfs else None,
        }

    def _build_breakdowns(
        self, parsed: dict[str, list[tuple[dict[str, str], float]]]
    ) -> dict[str, dict[str, float]]:
        return {
            "widen_reasons": breakdown_by_label(parsed, "ember_dual_mode_widen_by_reason_total", "reason"),
            "p2p_hydration_declines": breakdown_by_label(
                parsed, "ember_wide_peer_hydration_declines_by_reason_total", "reason"
            ),
            "rebalance_reasons": breakdown_by_label(
                parsed, "ember_wide_rebalance_migrations_by_reason_total", "reason"
            ),
            "prefix_refusals": breakdown_by_label(parsed, "ember_prefix_refusals_total", "reason"),
        }

    def _build_raw_table(
        self, parsed: dict[str, list[tuple[dict[str, str], float]]]
    ) -> dict[str, float]:
        out: dict[str, float] = {}
        for name in sorted(parsed):
            if name.endswith("_bucket"):
                continue
            for labels, val in parsed[name]:
                if labels:
                    lbl = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
                    out[f"{name}{{{lbl}}}"] = val
                else:
                    out[name] = val
        return out

    @staticmethod
    def _build_window_summary(raw_series: list[dict[str, Any]]) -> dict[str, Any]:
        if not raw_series:
            return {}
        n = len(raw_series)
        span_s = max(0.0, float(raw_series[-1]["ts"]) - float(raw_series[0]["ts"])) if n >= 2 else 0.0

        def _avg_max(key: str) -> tuple[float | None, float | None]:
            pts = [
                (float(p["ts"]), float(p[key]))
                for p in raw_series
                if p.get(key) is not None and p.get("ts") is not None
            ]
            if not pts:
                return None, None
            max_v = max(v for _, v in pts)
            if len(pts) == 1:
                return round(pts[0][1], 1), round(max_v, 1)
            # Time-weighted trapezoidal mean so mixed 30s archive + 1s live
            # points weight every minute equally instead of skewing to the tail.
            area = 0.0
            total_dt = 0.0
            for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
                dt = max(0.0, t1 - t0)
                if dt > 0.0:
                    area += 0.5 * (v0 + v1) * dt
                    total_dt += dt
            if total_dt > 0.0:
                return round(area / total_dt, 1), round(max_v, 1)
            return round(sum(v for _, v in pts) / len(pts), 1), round(max_v, 1)

        def _delta(key: str) -> int:
            total = 0.0
            prev: float | None = None
            for p in raw_series:
                v = p.get(key)
                if v is None:
                    continue
                fv = float(v)
                if prev is not None:
                    total += safe_delta(fv, prev)
                prev = fv
            return int(round(total))

        dec_avg, dec_max = _avg_max("decode_tps")
        pre_avg, pre_max = _avg_max("prefill_tps")
        act_avg, act_max = _avg_max("active_requests")
        cache_avg, _ = _avg_max("cached_share_pct")
        pwr_avg, pwr_max = _avg_max("gpu_power_w")
        tpw_avg, _ = _avg_max("gpu_tok_per_watt")
        return {
            "span_s": round(span_s, 1),
            "points": n,
            "decode_tps_avg": dec_avg,
            "decode_tps_max": dec_max,
            "prefill_tps_avg": pre_avg,
            "prefill_tps_max": pre_max,
            "active_requests_avg": act_avg,
            "active_requests_max": act_max,
            "cached_share_avg_pct": cache_avg,
            "gpu_power_w_avg": pwr_avg,
            "gpu_power_w_max": pwr_max,
            "gpu_tok_per_watt_avg": tpw_avg,
            "requests_delta": _delta("requests_total"),
            "errors_delta": _delta("errors_total"),
            "shadow_swaps_delta": _delta("shadow_swaps"),
            "vmm_demoted_delta": _delta("vmm_demoted_pages"),
            "vmm_promoted_delta": _delta("vmm_promoted_pages"),
        }

    def snapshot(
        self,
        window_s: float = 300.0,
        max_points: int = 720,
        now: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if now is None:
                if self._samples and self._samples[-1].ts < 1_000_000_000.0:
                    now = self._samples[-1].ts
                else:
                    now = time.time()
            cutoff = now - max(10.0, window_s)
            oldest_sample_ts = self._samples[0].ts if self._samples else math.inf
            raw_series: list[dict[str, Any]] = []
            if self._archive and cutoff < oldest_sample_ts:
                raw_series.extend(
                    pt for pt in self._archive if cutoff <= float(pt["ts"]) < oldest_sample_ts
                )
            raw_series.extend(s.point for s in self._samples if s.ts >= cutoff)
            if not raw_series and self._samples:
                raw_series = [self._samples[-1].point]
            window_summary = self._build_window_summary(raw_series)
            if max_points == 1 and len(raw_series) > 1:
                series = [raw_series[-1]]
            elif max_points > 1 and len(raw_series) > max_points:
                t_start = float(raw_series[0]["ts"])
                t_end = float(raw_series[-1]["ts"])
                span = t_end - t_start
                if span > 0.0:
                    series = [raw_series[0]]
                    idx = 0
                    last_picked = 0
                    n_raw = len(raw_series)
                    for i in range(1, max_points - 1):
                        target_ts = t_start + (span * i) / float(max_points - 1)
                        while idx + 1 < n_raw - 1 and float(raw_series[idx + 1]["ts"]) <= target_ts:
                            idx += 1
                        cand = idx
                        if idx + 1 < n_raw - 1 and abs(float(raw_series[idx + 1]["ts"]) - target_ts) < abs(
                            float(raw_series[idx]["ts"]) - target_ts
                        ):
                            cand = idx + 1
                        if cand > last_picked:
                            series.append(raw_series[cand])
                            last_picked = cand
                    series.append(raw_series[-1])
                else:
                    n = len(raw_series)
                    step = (n - 1) / float(max_points - 1)
                    series = [raw_series[int(round(i * step))] for i in range(max_points)]
                    series[0] = raw_series[0]
                    series[-1] = raw_series[-1]
            else:
                series = raw_series
            earliest_ts = min(
                (float(self._archive[0]["ts"]) if self._archive else math.inf),
                (self._samples[0].ts if self._samples else math.inf),
            )
            latest_ts = self._samples[-1].ts if self._samples else earliest_ts
            history_span_s = max(0.0, latest_ts - earliest_ts) if math.isfinite(earliest_ts) else 0.0
            latest = self._samples[-1].point if self._samples else None
            return {
                "target": self._public_target(),
                "hide_target": self.hide_target,
                "connected": self._connected,
                "last_error": self._public_error(),
                "last_ok_ts": self._last_ok_ts,
                "scrape_ms": self._scrape_ms,
                "scrape_count": self._scrape_count,
                "samples_buffered": len(self._samples),
                "archive_points": len(self._archive),
                "history_span_s": round(history_span_s, 1),
                "health": self._latest_health,
                "kv_page_tokens": self.page_tokens if self.page_tokens is not None else self._detected_page_tokens,
                "kv_page_bytes": self.page_bytes,
                "latest": latest,
                "gpus": self._latest_gpus,
                "window_summary": window_summary,
                "breakdowns": self._latest_breakdowns,
                "series": series,
            }

    def _public_target(self) -> str:
        if self.display_target:
            return self.display_target
        if self.hide_target:
            return "hidden"
        return self.target

    def _public_error(self) -> str | None:
        err = self._last_error
        if not err or (not self.hide_target and self.display_target is None):
            return err
        replacement = self.display_target or "target"
        parsed = urllib.parse.urlsplit(self.target)
        redacted = err
        for needle in (self.target, parsed.netloc, parsed.hostname):
            if needle:
                redacted = redacted.replace(needle, replacement)
        return redacted

    def raw_metrics(self) -> dict[str, Any]:
        with self._lock:
            return {
                "target": self._public_target(),
                "connected": self._connected,
                "count": len(self._latest_raw),
                "metrics": self._latest_raw,
            }

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            self.poll_once()
            elapsed = time.monotonic() - t0
            wait = max(0.05, self.interval_s - elapsed)
            self._stop.wait(wait)


# Exact vector path traced from docs/assets/ember-social.png (514.3x111.5) and
# Retina header crop of the original Ember spacecraft artwork (zero external files).
_WORDMARK_VIEWBOX = "0 0 514.3 111.5"
_WORDMARK_SVG_PATH = (
    "M54.8 34.6L65.3 33.7L89.3 33.8L98.3 34.5L107.3 37.5L111.3 41.1L113.3 44.6L114.2 49.6L113.5 55.6L"
    "109.7 64.6L102.3 78.0L28.3 78.0L27.3 79.6L27.1 84.6L28.7 87.6L32.3 89.8L36.3 90.7L95.3 91.0L96.1"
    " 91.6L95.7 92.6L86.5 110.6L85.3 111.4L24.3 111.4L13.3 110.1L6.3 106.9L3.0 103.6L1.0 99.6L0.1 91."
    "6L2.8 79.6L9.0 67.6L18.9 54.6L29.3 45.3L41.3 38.5ZM78.3 47.6L63.3 47.8L56.3 49.3L48.3 53.4L39.9 "
    "60.6L40.3 61.5L43.3 61.6L89.3 61.3L92.4 54.6L91.3 50.6L87.3 48.1ZM130.9 34.6L132.3 33.8L152.3 33"
    ".9L153.7 34.6L153.3 36.9L156.3 35.4L162.3 34.0L181.3 34.0L188.3 36.2L191.3 39.8L192.3 40.0L199.3"
    " 35.5L208.3 33.9L227.3 34.1L232.3 35.5L235.3 37.4L237.3 39.7L238.9 43.6L239.2 47.6L238.4 52.6L21"
    "1.9 110.6L210.3 111.2L199.3 111.3L190.3 111.3L188.8 110.6L213.7 56.6L213.9 52.6L213.0 50.6L210.3"
    " 49.1L205.3 48.7L200.3 49.4L196.3 51.2L189.9 57.6L163.3 111.2L141.3 111.1L141.8 108.6L167.3 55.6"
    "L167.4 52.6L166.3 50.5L164.3 49.3L160.3 48.7L154.3 49.2L150.6 50.6L146.3 53.6L142.9 57.6L115.3 1"
    "10.8L114.3 111.3L93.3 111.3L92.6 110.6L92.9 109.6ZM271.2 0.6L272.3 0.0L292.3 0.0L293.3 0.6L277.3"
    " 33.7L314.3 34.3L323.3 37.5L328.4 42.6L330.7 48.6L330.5 58.6L327.5 68.6L323.6 77.6L316.6 89.6L30"
    "8.3 99.2L300.3 105.0L291.3 109.0L283.3 110.9L277.3 111.3L218.3 111.2L217.6 110.6L217.9 109.6L233"
    ".9 75.6ZM270.3 48.5L267.9 51.6L249.3 90.7L274.3 90.9L283.3 89.0L288.3 86.8L294.3 82.3L298.3 77.6"
    "L302.6 70.6L305.4 62.6L305.6 57.6L304.6 53.6L301.3 50.3L293.3 48.7ZM381.1 33.6L415.3 34.2L423.3 "
    "36.4L429.0 40.6L431.4 44.6L432.2 48.6L431.6 55.6L428.6 63.6L421.4 77.6L350.3 78.0L349.0 79.6L349"
    ".0 84.6L352.3 88.8L359.3 90.7L414.3 91.0L414.7 91.6L405.1 110.6L404.3 111.4L347.3 111.3L336.3 10"
    "9.9L331.3 107.9L327.3 104.3L324.9 100.6L323.6 94.6L323.9 88.6L328.1 74.6L338.1 56.6L346.3 47.1L3"
    "55.3 40.3L368.3 35.2ZM385.3 47.5L378.3 48.2L372.3 50.2L364.3 55.5L359.4 60.6L360.3 61.5L407.3 61"
    ".4L410.4 54.6L409.9 51.6L408.3 49.3L402.3 47.7ZM449.0 34.6L450.3 33.8L472.3 34.1L469.3 42.8L478."
    "3 37.4L484.3 35.2L491.3 34.0L513.3 33.6L514.3 34.6L512.4 38.6L504.3 54.2L478.3 54.4L473.3 55.2L4"
    "67.3 57.3L461.4 61.6L454.9 70.6L435.7 109.6L434.3 111.3L411.3 111.0Z"
)
_SHIP_PNG_B64 = (
    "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"
    "3MtMAcm+EZLuq/7rSCDG4zK13GdmO3Fquo0FMlN7fmRDC9vvJnBuH1pGIG0g8NYQkCtZYG4joB9Y30K+uBnHp5qJsZdTNOLoeAOO"
    "jhFrj5Rj3+Bi7OovweYV+ZjtyMPE8gysrU3FyNJ4tOQGYLA8Fr0l0egrjUZXUSTa80PQmOX3uirF41VlksevSxLcfl4S7/p7eZzz"
    "q9JYp5dFiX5oZLLa2RFYnB5KnjkEhQl+bPVXRgRJ7SBmG6Qt4jwtEefNsLE5XUt+ifMwu+RnZ7A52t28NdLdzEdqqE5/Nt7c+vIc"
    "mOe/LT9//ntCjhxXgSNnqMyZb6vJ42To8eRaLUS8+zJlwa/JOkIstVTFoVADfN4eiAIHPfKKhex6qZOp2q1Dq0pJbg9j12gDhhvy"
    "sbIqE23EwHX5MVhGzFOVE4nqnHDUZAWjLsMDhRGWiHA1QbSfA9Jo0BanBqOJJPdoexlmhuqwZ7wVh6e7CWANmOljdnxVYUN3BWb6"
    "q3CQZPFRhmknmnCcOcdrtgcHp7pxetsgjk4za77L2T3PB9fTBLN2OQGYPO+GNpycJclNvplZWjq0oYNkdivrh08S4E+RXz5HDH9p"
    "9wDObukkKV6NDW25GKxKQHth0K9Lkly+SQ80f5rqY7In1t1wS5BM/6zMSuOGrVT9Byd7nT+kFmrfmpoofyw2UjhhbKRw3MBQ4YGh"
    "sdJTsbHSx0aGStd1tEQbNdWFw1qaomkdbaWjWtqK+zU0RJMUazU1RRNqKvxlntYGYwTeX9PC3JEUJEOcnz1ifGzJK0vZpBf5ZES5"
    "myHCRfxrnIf4TJTMYGOQvW5RkL2etamWourcSJ5r/9WEcvPeV5CbN4/ArEpgdtHgcSIN5bmVxkLeCIF6r40i73qguuBZtrHii1Z7"
    "9ZdTvjo4lmmDr/pi8a/LK9EcaoVwF3M4m+u/cDIQXBitjMfqpkKsWJL+ZsklJRjZMd4s42RFumNRnBtKoh2wPNODwJ+KWQIxU0m1"
    "b2w5u/3xOHPI3rZ+nNk+jBNb+tl6cqbsdD/5273kaXcMLsW+UWJT+vowMepp5iSS7QPs+WMMYB+d28TWY98/PY1HZ2fYdWMmm82s"
    "IT88sQG3SZpf3MocytCJc1v62P3Nl0imH1m3DFu68tFZEv46O9zup1A3o3+52Wh/Z2Oh+S+xqfpNLT3lq/om6v8ykGj+IrHR+c7d"
    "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"
)

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Ember Mission Control</title>
<style>
  :root {
    --void: #070709;
    --dial: #0d0d0f;
    --dial-well: #09090b;
    --dial-elev: #131315;
    --hairline: rgba(232, 224, 208, 0.085);
    --bezel-edge: linear-gradient(135deg, rgba(235, 227, 211, 0.30) 0%, rgba(155, 148, 134, 0.14) 48%, rgba(235, 227, 211, 0.07) 100%);
    --ivory: #efe8d8;
    --platinum: #bfb8a8;
    --muted: #7b756a;
    --ember: #eb5e28;
    --ember-bright: #ff864c;
    --jade: #4ca372;
    --jade-deep: #245439;
    --chalcedony: #b794c7;
    --chalcedony-deep: #6b4f7a;
    --gold: #cfa35a;
    --crimson: #df5353;
    --oct-lg: polygon(10px 0, calc(100% - 10px) 0, 100% 10px, 100% calc(100% - 10px), calc(100% - 10px) 100%, 10px 100%, 0 calc(100% - 10px), 0 10px);
    --oct-lg-in: polygon(9.5px 0, calc(100% - 9.5px) 0, 100% 9.5px, 100% calc(100% - 9.5px), calc(100% - 9.5px) 100%, 9.5px 100%, 0 calc(100% - 9.5px), 0 9.5px);
    --oct-sm: polygon(7px 0, calc(100% - 7px) 0, 100% 7px, 100% calc(100% - 7px), calc(100% - 7px) 100%, 7px 100%, 0 calc(100% - 7px), 0 7px);
    --oct-sm-in: polygon(6.5px 0, calc(100% - 6.5px) 0, 100% 6.5px, 100% calc(100% - 6.5px), calc(100% - 6.5px) 100%, 6.5px 100%, 0 calc(100% - 6.5px), 0 6.5px);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background:
      radial-gradient(ellipse 960px 320px at 50% -60px, rgba(235, 227, 211, 0.032), transparent 72%),
      var(--void);
    color: var(--ivory);
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13px;
    line-height: 1.4;
    -webkit-font-smoothing: antialiased;
    min-height: 100vh;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px 16px;
    padding: 9px 22px;
    background: rgba(10, 10, 12, 0.92);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--hairline);
    position: sticky;
    top: 0;
    z-index: 20;
  }
  header::after {
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    bottom: -1px;
    height: 1px;
    background: linear-gradient(90deg, transparent 0%, rgba(235, 94, 40, 0.48) 14%, rgba(232, 224, 208, 0.14) 48%, rgba(76, 163, 114, 0.28) 78%, transparent 100%);
    pointer-events: none;
  }
  .brand { display: flex; align-items: center; gap: 11px; flex-wrap: wrap; }
  .craft-badge { display: inline-flex; align-items: center; gap: 10px; }
  .wordmark-svg { height: 15px; width: auto; display: block; flex-shrink: 0; }
  .craft-img {
    height: 22px;
    width: auto;
    display: block;
    flex-shrink: 0;
    user-select: none;
    pointer-events: none;
  }
  .flame {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--ember-bright);
    box-shadow: 0 0 7px var(--ember);
    flex-shrink: 0;
    transition: background 0.25s, box-shadow 0.25s;
  }
  .flame.down {
    background: var(--crimson);
    box-shadow: 0 0 6px rgba(223, 83, 83, 0.6);
  }
  .brand h1 {
    margin: 0;
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-size: 15px;
    font-weight: 600;
    line-height: 1;
  }
  .wordmark {
    font-size: 18px;
    font-weight: 700;
    font-style: italic;
    letter-spacing: -0.025em;
    color: var(--ivory);
  }
  .brand-sep {
    width: 1px;
    height: 11px;
    background: var(--hairline);
    display: inline-block;
    align-self: center;
  }
  .brand-sub {
    font-size: 9.5px;
    font-weight: 500;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--muted);
  }
  .target-pill {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    color: var(--platinum);
    background: transparent;
    border: 1px solid var(--hairline);
    padding: 2px 8px;
    border-radius: 2px;
  }
  .mode-pill {
    font-weight: 600;
    font-size: 9.5px;
    letter-spacing: 0.14em;
    padding: 3px 9px;
    border-radius: 2px;
    text-transform: uppercase;
    border: 1px solid var(--hairline);
    color: var(--muted);
  }
  .mode-narrow {
    color: var(--ivory);
    border-color: rgba(239, 232, 216, 0.34);
    background: rgba(239, 232, 216, 0.05);
  }
  .mode-wide {
    color: var(--ember-bright);
    border-color: rgba(235, 94, 40, 0.45);
    background: rgba(235, 94, 40, 0.08);
  }
  .gpu-pill {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10.5px;
    font-weight: 500;
    padding: 2px 8px;
    border-radius: 2px;
    color: var(--platinum);
    border: 1px solid var(--hairline);
  }
  .gpu-pill-oc {
    color: var(--gold);
    border-color: rgba(207, 163, 90, 0.36);
    background: rgba(207, 163, 90, 0.06);
  }
  .gpu-pill-stock {
    color: var(--jade);
    border-color: rgba(76, 163, 114, 0.36);
    background: rgba(76, 163, 114, 0.06);
  }
  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .win-track {
    display: inline-flex;
    align-items: center;
    gap: 1px;
    padding: 2px;
    background: var(--dial-well);
    border: 1px solid var(--hairline);
    border-radius: 2px;
  }
  .btn {
    background: transparent;
    color: var(--muted);
    border: 1px solid var(--hairline);
    padding: 3px 9px;
    border-radius: 2px;
    cursor: pointer;
    font-size: 11px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    letter-spacing: 0.02em;
    transition: color 0.15s, border-color 0.15s, background 0.15s;
  }
  .win-track .btn {
    border-color: transparent;
    padding: 2px 7px;
  }
  .btn:hover { color: var(--ivory); border-color: rgba(239, 232, 216, 0.28); }
  .win-track .btn:hover { border-color: transparent; background: rgba(239, 232, 216, 0.04); }
  .btn.active {
    color: var(--ivory);
    border-color: rgba(235, 94, 40, 0.55);
    background: rgba(235, 94, 40, 0.12);
  }
  main { padding: 14px 22px 36px; max-width: 1740px; margin: 0 auto; }
  .banner {
    display: none;
    margin-bottom: 12px;
    padding: 8px 13px;
    border-radius: 2px;
    background: rgba(223, 83, 83, 0.08);
    border: 1px solid rgba(223, 83, 83, 0.35);
    color: #f0baba;
    font-size: 12px;
  }
  .banner.show { display: block; }

  /* Top Deck: Octagonal Genta-Tribute Telemetry Chronometer + Integrated 5x2 Monobloc */
  .top-deck {
    display: grid;
    grid-template-columns: 286px minmax(0, 1fr);
    gap: 14px;
    align-items: stretch;
    margin-bottom: 14px;
  }
  @media (max-width: 1220px) {
    .top-deck { grid-template-columns: 1fr; }
  }
  .chrono-wrap {
    display: flex;
    align-items: center;
    justify-content: center;
    min-width: 0;
  }
  .ro-svg {
    width: 284px;
    height: 284px;
    max-width: 100%;
    display: block;
    filter: drop-shadow(0 10px 26px rgba(0, 0, 0, 0.55));
  }
  .ro-screw {
    fill: #171614;
    stroke: rgba(235, 227, 211, 0.28);
    stroke-width: 0.6;
  }
  .ro-slot {
    stroke: rgba(7, 7, 9, 0.92);
    stroke-width: 0.85;
    stroke-linecap: round;
  }
  .ro-baton {
    stroke: #efe8d8;
    stroke-width: 1.75;
    stroke-linecap: butt;
  }
  .ro-tick-maj {
    stroke: rgba(239, 232, 216, 0.55);
    stroke-width: 1.0;
  }
  .ro-tick {
    stroke: rgba(239, 232, 216, 0.24);
    stroke-width: 0.65;
  }
  .ro-stick-maj {
    stroke: rgba(239, 232, 216, 0.5);
    stroke-width: 0.85;
  }
  .ro-stick {
    stroke: rgba(239, 232, 216, 0.2);
    stroke-width: 0.55;
  }
  .ro-num {
    fill: #8d867a;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 7.5px;
    text-anchor: middle;
    letter-spacing: 0.02em;
  }
  .ro-sublbl {
    fill: #7b756a;
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 5.8px;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-anchor: middle;
  }
  .ro-subval {
    fill: #efe8d8;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 7.2px;
    font-weight: 500;
    text-anchor: middle;
  }
  .ro-hand {
    transform-box: view-box;
    transition: transform 0.65s cubic-bezier(0.22, 1, 0.36, 1);
  }
  .ro-hand-main { transform-origin: 150px 150px; }
  .ro-hand-pwr { transform-origin: 92px 152px; }
  .ro-hand-cache { transform-origin: 208px 152px; }
  .ro-hand-kv { transform-origin: 150px 210px; }

  /* Integrated Octagonal Monobloc KPI Bridge (1px octagonal chamfered bezel, zero orphan tiles) */
  .hero-shell {
    padding: 1px;
    background: var(--bezel-edge);
    clip-path: var(--oct-lg);
    height: 100%;
  }
  .hero-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 1px;
    background: var(--hairline);
    clip-path: var(--oct-lg-in);
    height: 100%;
  }
  @media (max-width: 1080px) {
    .hero-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  .kpi {
    background: linear-gradient(180deg, #101012 0%, #0c0c0e 100%);
    padding: 11px 15px 10px;
    min-width: 0;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .kpi-head {
    display: flex;
    align-items: center;
    gap: 7px;
  }
  /* Slim applied horological baton index beside each label */
  .baton {
    width: 11px;
    height: 1.5px;
    flex-shrink: 0;
    background: var(--platinum);
    opacity: 0.7;
  }
  .baton-ember { background: var(--ember-bright); opacity: 1; }
  .baton-gold { background: var(--gold); opacity: 0.95; }
  .baton-jade { background: var(--jade); opacity: 0.95; }
  .baton-chalcedony { background: var(--chalcedony); opacity: 0.95; }
  .kpi .label {
    font-size: 9.5px;
    font-weight: 500;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.13em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .kpi .val {
    font-size: 21px;
    font-weight: 500;
    margin-top: 5px;
    line-height: 1.15;
    color: var(--ivory);
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.015em;
    overflow-wrap: anywhere;
  }
  .kpi .val-note {
    font-size: 11px;
    font-weight: 500;
    color: var(--jade);
    margin-top: 2px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-variant-numeric: tabular-nums;
  }
  .kpi .sub {
    font-size: 10.5px;
    color: var(--muted);
    margin-top: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  /* Slim full-width GPU crown strip inside the monobloc when NVML metrics are active */
  .kpi-crown {
    grid-column: 1 / -1;
    flex-direction: row;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px 18px;
    padding: 8px 15px;
    background: linear-gradient(90deg, #111113 0%, #0d0d0f 100%);
  }
  .kpi-crown .val { font-size: 15px; margin-top: 0; }
  .kpi-crown .val-note { margin-top: 0; }
  .kpi-crown .sub { margin-top: 0; }

  /* Slim 1px octagonal-chamfered instrument bezels */
  .charts-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 14px;
  }
  @media (max-width: 1320px) {
    .charts-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  @media (max-width: 820px) {
    .charts-grid { grid-template-columns: 1fr; }
  }
  .card {
    padding: 1px;
    background: var(--bezel-edge);
    clip-path: var(--oct-sm);
    min-width: 0;
  }
  .card-in {
    background: linear-gradient(180deg, #111113 0%, #0c0c0e 100%);
    clip-path: var(--oct-sm-in);
    padding: 11px 13px 12px;
    height: 100%;
    display: flex;
    flex-direction: column;
  }
  .card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 6px;
    min-height: 18px;
  }
  .card-head h2 {
    margin: 0;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--ivory);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .unit-tag {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10px;
    color: var(--muted);
    flex-shrink: 0;
  }
  .legend {
    display: flex;
    flex-wrap: nowrap;
    overflow: hidden;
    gap: 10px;
    margin-bottom: 8px;
    padding-bottom: 7px;
    border-bottom: 1px solid var(--hairline);
    font-size: 10px;
    color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .legend span { display: inline-flex; align-items: center; gap: 5px; white-space: nowrap; }
  .swatch { width: 9px; height: 1.5px; display: inline-block; }

  /* Recessed Petite Tapisserie dial well */
  canvas.chart {
    width: 100%;
    height: 170px;
    display: block;
    background-color: var(--dial-well);
    background-image:
      linear-gradient(rgba(235, 227, 211, 0.022) 1px, transparent 1px),
      linear-gradient(90deg, rgba(235, 227, 211, 0.022) 1px, transparent 1px);
    background-size: 7px 7px;
    border: 1px solid var(--hairline);
    cursor: crosshair;
  }
  .detail-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 14px;
  }
  @media (max-width: 1360px) {
    .detail-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  @media (max-width: 760px) {
    .detail-grid { grid-template-columns: 1fr; }
  }
  .detail-card-head {
    margin-bottom: 6px;
    padding-bottom: 7px;
    border-bottom: 1px solid var(--hairline);
  }
  .kv-table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
  .kv-table tr { border-bottom: 1px solid rgba(232, 224, 208, 0.045); }
  .kv-table tr:hover { background: rgba(232, 224, 208, 0.022); }
  .kv-table tr:last-child { border-bottom: none; }
  .kv-table td { padding: 4.5px 2px; font-size: 11.5px; }
  .kv-table td:last-child {
    text-align: right;
    color: var(--ivory);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
  }
  .bar-wrap {
    height: 3px;
    background: rgba(232, 224, 208, 0.07);
    overflow: hidden;
    margin-top: 6px;
  }
  .bar-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--jade-deep), var(--jade));
    transition: width 0.25s;
  }
  .bar-fill-host {
    height: 100%;
    background: linear-gradient(90deg, var(--chalcedony-deep), var(--chalcedony));
    transition: width 0.25s;
  }
  .explorer { margin-top: 12px; }
  .explorer input {
    width: 100%;
    max-width: 440px;
    padding: 6px 10px;
    border-radius: 2px;
    border: 1px solid var(--hairline);
    background: var(--dial-well);
    color: var(--ivory);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.5px;
  }
  .explorer input:focus { outline: none; border-color: rgba(235, 94, 40, 0.55); }
  .raw-list {
    margin-top: 8px;
    max-height: 300px;
    overflow: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    background: var(--dial-well);
    border: 1px solid var(--hairline);
    padding: 8px;
  }
  .raw-row {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    padding: 3px 4px;
    border-bottom: 1px solid rgba(232, 224, 208, 0.045);
  }
  .raw-row:hover { background: rgba(235, 94, 40, 0.06); }
  .c-ember { color: var(--ember-bright); }
  .c-gold { color: var(--gold); }
  .c-jade { color: var(--jade); }
  .c-chalcedony { color: var(--chalcedony); }
  .c-titanium { color: var(--platinum); }
  .c-ivory { color: var(--ivory); }
  .c-red { color: var(--crimson); }
  .c-muted { color: var(--muted); }
  .c-cyan { color: var(--ember-bright); }
  .c-amber { color: var(--gold); }
  .c-green { color: var(--jade); }
  .c-purple { color: var(--chalcedony); }
  .c-blue { color: var(--platinum); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="craft-badge">
      <div id="statusDot" class="flame down" title="Server link status"></div>
      <h1 aria-label="Ember Mission Control">
        <svg class="wordmark-svg" width="69" height="15" viewBox="__WM_VIEWBOX__" fill="none" role="img" aria-label="ember">
          <path id="ro-wordmark-path" fill-rule="evenodd" fill="#efe8d8" d="__WM_PATH__" />
        </svg>
        <img class="craft-img" src="data:image/png;base64,__SHIP_B64__" alt="" />
        <span class="brand-sep"></span><span class="brand-sub">Mission Control</span>
      </h1>
    </div>
    <span id="targetPill" class="target-pill" style="display:none;"></span>
    <span id="modePill" class="mode-pill">—</span>
    <span id="gpuPill" class="gpu-pill" style="display:none;"></span>
  </div>
  <div class="controls">
    <span id="metaInfo" class="c-muted" style="font-size:10.5px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;"></span>
    <div class="win-track" role="group" aria-label="Time window">
      <button class="btn" data-win="60">1m</button>
      <button class="btn active" data-win="300">5m</button>
      <button class="btn" data-win="900">15m</button>
      <button class="btn" data-win="1800">30m</button>
      <button class="btn" data-win="3600">1h</button>
      <button class="btn" data-win="10800">3h</button>
      <button class="btn" data-win="21600">6h</button>
      <button class="btn" data-win="43200">12h</button>
      <button class="btn" data-win="86400">24h</button>
    </div>
    <button id="pauseBtn" class="btn">Pause</button>
    <button id="rawToggleBtn" class="btn">Raw Metrics</button>
  </div>
</header>

<main>
  <div id="errBanner" class="banner"></div>

  <div class="top-deck">
    <aside class="chrono-wrap" aria-label="Ember Telemetry Chronometer">
      <svg id="roChrono" class="ro-svg" viewBox="0 0 300 300" fill="none">
        <defs>
          <linearGradient id="ro-bezel-stroke" x1="30" y1="24" x2="270" y2="276" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stop-color="#efe8d8" stop-opacity="0.46" />
            <stop offset="45%" stop-color="#9e9686" stop-opacity="0.22" />
            <stop offset="100%" stop-color="#efe8d8" stop-opacity="0.10" />
          </linearGradient>
          <linearGradient id="ro-bezel-fill" x1="28" y1="22" x2="272" y2="278" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stop-color="#181715" />
            <stop offset="50%" stop-color="#111113" />
            <stop offset="100%" stop-color="#0b0b0d" />
          </linearGradient>
          <radialGradient id="ro-dial-shade" cx="50%" cy="42%" r="58%">
            <stop offset="0%" stop-color="#121215" />
            <stop offset="100%" stop-color="#070709" />
          </radialGradient>
          <pattern id="ro-tapisserie" width="6" height="6" patternUnits="userSpaceOnUse">
            <rect width="6" height="6" fill="transparent" />
            <rect x="0.6" y="0.6" width="4.4" height="4.4" fill="rgba(239,232,216,0.026)" />
            <path d="M0.6 5.0 L0.6 0.6 L5.0 0.6" stroke="rgba(239,232,216,0.05)" stroke-width="0.45" />
            <path d="M5.0 0.6 L5.0 5.0 L0.6 5.0" stroke="rgba(0,0,0,0.34)" stroke-width="0.45" />
          </pattern>
          <clipPath id="ro-dial-clip">
            <circle cx="150" cy="150" r="114.5" />
          </clipPath>
        </defs>

        <!-- Octagonal bezel (Genta tribute): octagonal outer profile, perfect circular inner opening -->
        <polygon points="283.0,205.1 205.1,283.0 94.9,283.0 17.0,205.1 17.0,94.9 94.9,17.0 205.1,17.0 283.0,94.9" fill="url(#ro-bezel-fill)" stroke="url(#ro-bezel-stroke)" stroke-width="1.15" />
        <circle cx="150" cy="150" r="117.6" fill="#070709" stroke="rgba(239,232,216,0.22)" stroke-width="0.9" />

        <!-- 8 flush tangentially aligned hexagonal bezel screws (centered at r=131) -->
        <polygon points="275.0,201.8 271.6,204.4 267.6,202.7 267.1,198.5 270.5,195.9 274.4,197.5" class="ro-screw" /><line x1="272.0" y1="197.7" x2="270.0" y2="202.5" class="ro-slot" />
        <polygon points="201.8,275.0 197.5,274.4 195.9,270.5 198.5,267.1 202.7,267.6 204.4,271.6" class="ro-screw" /><line x1="202.5" y1="270.0" x2="197.7" y2="272.0" class="ro-slot" />
        <polygon points="98.2,275.0 95.6,271.6 97.3,267.6 101.5,267.1 104.1,270.5 102.5,274.4" class="ro-screw" /><line x1="102.3" y1="272.0" x2="97.5" y2="270.0" class="ro-slot" />
        <polygon points="25.0,201.8 25.6,197.5 29.5,195.9 32.9,198.5 32.4,202.7 28.4,204.4" class="ro-screw" /><line x1="30.0" y1="202.5" x2="28.0" y2="197.7" class="ro-slot" />
        <polygon points="25.0,98.2 28.4,95.6 32.4,97.3 32.9,101.5 29.5,104.1 25.6,102.5" class="ro-screw" /><line x1="28.0" y1="102.3" x2="30.0" y2="97.5" class="ro-slot" />
        <polygon points="98.2,25.0 102.5,25.6 104.1,29.5 101.5,32.9 97.3,32.4 95.6,28.4" class="ro-screw" /><line x1="97.5" y1="30.0" x2="102.3" y2="28.0" class="ro-slot" />
        <polygon points="201.8,25.0 204.4,28.4 202.7,32.4 198.5,32.9 195.9,29.5 197.5,25.6" class="ro-screw" /><line x1="197.7" y1="28.0" x2="202.5" y2="30.0" class="ro-slot" />
        <polygon points="275.0,98.2 274.4,102.5 270.5,104.1 267.1,101.5 267.6,97.3 271.6,95.6" class="ro-screw" /><line x1="270.0" y1="97.5" x2="272.0" y2="102.3" class="ro-slot" />

        <!-- Recessed Petite Tapisserie dial -->
        <circle cx="150" cy="150" r="114.5" fill="url(#ro-dial-shade)" stroke="rgba(239,232,216,0.12)" stroke-width="0.7" />
        <circle cx="150" cy="150" r="114.0" fill="url(#ro-tapisserie)" clip-path="url(#ro-dial-clip)" />

        <!-- Outer velocity chapter ring (0 -> 16k tok/s across 240 deg) -->
        <path d="M 53.4 205.8 A 111.5 111.5 0 1 1 246.6 205.8" stroke="rgba(239,232,216,0.14)" stroke-width="0.6" />
        <line x1="59.5" y1="202.2" x2="50.8" y2="207.2" class="ro-baton" />
        <text x="67.3" y="200.8" class="ro-num">0</text>
        <line x1="47.9" y1="192.3" x2="44.2" y2="193.8" class="ro-tick" />
        <line x1="43.3" y1="178.6" x2="39.4" y2="179.6" class="ro-tick" />
        <line x1="40.4" y1="164.4" x2="36.5" y2="164.9" class="ro-tick" />
        <line x1="42.5" y1="150.0" x2="35.5" y2="150.0" class="ro-tick-maj" />
        <line x1="40.4" y1="135.6" x2="36.5" y2="135.1" class="ro-tick" />
        <line x1="43.3" y1="121.4" x2="39.4" y2="120.4" class="ro-tick" />
        <line x1="47.9" y1="107.7" x2="44.2" y2="106.2" class="ro-tick" />
        <line x1="59.5" y1="97.8" x2="50.8" y2="92.8" class="ro-baton" />
        <text x="67.3" y="105.2" class="ro-num">4k</text>
        <line x1="62.3" y1="82.7" x2="59.2" y2="80.3" class="ro-tick" />
        <line x1="71.9" y1="71.9" x2="69.0" y2="69.0" class="ro-tick" />
        <line x1="82.7" y1="62.3" x2="80.3" y2="59.2" class="ro-tick" />
        <line x1="96.3" y1="56.9" x2="92.8" y2="50.8" class="ro-tick-maj" />
        <line x1="107.7" y1="47.9" x2="106.2" y2="44.2" class="ro-tick" />
        <line x1="121.4" y1="43.3" x2="120.4" y2="39.4" class="ro-tick" />
        <line x1="135.6" y1="40.4" x2="135.1" y2="36.5" class="ro-tick" />
        <line x1="150.0" y1="45.5" x2="150.0" y2="35.5" class="ro-baton" />
        <text x="150.0" y="57.5" class="ro-num">8k</text>
        <line x1="164.4" y1="40.4" x2="164.9" y2="36.5" class="ro-tick" />
        <line x1="178.6" y1="43.3" x2="179.6" y2="39.4" class="ro-tick" />
        <line x1="192.3" y1="47.9" x2="193.8" y2="44.2" class="ro-tick" />
        <line x1="203.8" y1="56.9" x2="207.2" y2="50.8" class="ro-tick-maj" />
        <line x1="217.3" y1="62.3" x2="219.7" y2="59.2" class="ro-tick" />
        <line x1="228.1" y1="71.9" x2="231.0" y2="69.0" class="ro-tick" />
        <line x1="237.7" y1="82.7" x2="240.8" y2="80.3" class="ro-tick" />
        <line x1="240.5" y1="97.8" x2="249.2" y2="92.8" class="ro-baton" />
        <text x="232.7" y="105.2" class="ro-num">12k</text>
        <line x1="252.1" y1="107.7" x2="255.8" y2="106.2" class="ro-tick" />
        <line x1="256.7" y1="121.4" x2="260.6" y2="120.4" class="ro-tick" />
        <line x1="259.6" y1="135.6" x2="263.5" y2="135.1" class="ro-tick" />
        <line x1="257.5" y1="150.0" x2="264.5" y2="150.0" class="ro-tick-maj" />
        <line x1="259.6" y1="164.4" x2="263.5" y2="164.9" class="ro-tick" />
        <line x1="256.7" y1="178.6" x2="260.6" y2="179.6" class="ro-tick" />
        <line x1="252.1" y1="192.3" x2="255.8" y2="193.8" class="ro-tick" />
        <line x1="240.5" y1="202.2" x2="249.2" y2="207.2" class="ro-baton" />
        <text x="232.7" y="200.8" class="ro-num">16k</text>

        <!-- 12 o'clock applied wordmark & Dual-Mode escapement aperture -->
        <svg x="125" y="68.5" width="50" height="10.8" viewBox="__WM_VIEWBOX__" overflow="visible">
          <path fill-rule="evenodd" fill="#efe8d8" d="__WM_PATH__" />
        </svg>
        <rect x="119" y="84" width="62" height="13.5" rx="1" fill="#070709" stroke="rgba(239,232,216,0.22)" stroke-width="0.65" />
        <text id="roModeVal" x="150" y="93.2" fill="#7b756a" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="6.8" font-weight="600" letter-spacing="0.12em" text-anchor="middle">STANDBY</text>

        <!-- 9 o'clock Azurage Subdial: GPU Power Envelope (or Decode/Prefill Balance) -->
        <g>
          <circle cx="92" cy="152" r="28" fill="#070709" stroke="rgba(239,232,216,0.18)" stroke-width="0.65" />
          <circle cx="92" cy="152" r="22" stroke="rgba(239,232,216,0.045)" stroke-width="0.5" />
          <circle cx="92" cy="152" r="16" stroke="rgba(239,232,216,0.045)" stroke-width="0.5" />
          <path d="M 117.4 154.7 A 25.5 25.5 0 0 1 114.1 164.8" stroke="rgba(235,94,40,0.65)" stroke-width="1.3" />
          <line x1="72.3" y1="163.4" x2="69.1" y2="165.2" class="ro-stick-maj" />
          <line x1="67.5" y1="152.0" x2="65.5" y2="152.0" class="ro-stick" />
          <line x1="72.3" y1="140.6" x2="69.1" y2="138.8" class="ro-stick-maj" />
          <line x1="79.8" y1="130.8" x2="78.8" y2="129.1" class="ro-stick" />
          <line x1="92.0" y1="129.2" x2="92.0" y2="125.5" class="ro-stick-maj" />
          <line x1="104.2" y1="130.8" x2="105.2" y2="129.1" class="ro-stick" />
          <line x1="111.7" y1="140.6" x2="114.9" y2="138.8" class="ro-stick-maj" />
          <line x1="116.5" y1="152.0" x2="118.5" y2="152.0" class="ro-stick" />
          <line x1="111.7" y1="163.4" x2="114.9" y2="165.2" class="ro-stick-maj" />
          <text id="roPwrLbl" x="92" y="140.5" class="ro-sublbl">PWR</text>
          <text id="roPwrVal" x="92" y="170.5" class="ro-subval">—</text>
          <g id="roPwrHand" class="ro-hand ro-hand-pwr" style="transform:rotate(-120deg)">
            <line x1="92" y1="156" x2="92" y2="130.5" stroke="#cfa35a" stroke-width="1.25" stroke-linecap="round" />
          </g>
          <circle cx="92" cy="152" r="2.2" fill="#cfa35a" stroke="#070709" stroke-width="0.6" />
        </g>

        <!-- 3 o'clock Azurage Subdial: Prefix Cache Warmth (0 -> 100%) -->
        <g>
          <circle cx="208" cy="152" r="28" fill="#070709" stroke="rgba(239,232,216,0.18)" stroke-width="0.65" />
          <circle cx="208" cy="152" r="22" stroke="rgba(239,232,216,0.045)" stroke-width="0.5" />
          <circle cx="208" cy="152" r="16" stroke="rgba(239,232,216,0.045)" stroke-width="0.5" />
          <path d="M 233.4 154.7 A 25.5 25.5 0 0 1 230.1 164.8" stroke="rgba(76,163,114,0.75)" stroke-width="1.3" />
          <line x1="188.3" y1="163.4" x2="185.1" y2="165.2" class="ro-stick-maj" />
          <line x1="183.5" y1="152.0" x2="181.5" y2="152.0" class="ro-stick" />
          <line x1="188.3" y1="140.6" x2="185.1" y2="138.8" class="ro-stick-maj" />
          <line x1="195.8" y1="130.8" x2="194.8" y2="129.1" class="ro-stick" />
          <line x1="208.0" y1="129.2" x2="208.0" y2="125.5" class="ro-stick-maj" />
          <line x1="220.2" y1="130.8" x2="221.2" y2="129.1" class="ro-stick" />
          <line x1="227.7" y1="140.6" x2="230.9" y2="138.8" class="ro-stick-maj" />
          <line x1="232.5" y1="152.0" x2="234.5" y2="152.0" class="ro-stick" />
          <line x1="227.7" y1="163.4" x2="230.9" y2="165.2" class="ro-stick-maj" />
          <text x="208" y="140.5" class="ro-sublbl">CACHE</text>
          <text id="roCacheVal" x="208" y="170.5" class="ro-subval">—</text>
          <g id="roCacheHand" class="ro-hand ro-hand-cache" style="transform:rotate(-120deg)">
            <line x1="208" y1="156" x2="208" y2="130.5" stroke="#4ca372" stroke-width="1.25" stroke-linecap="round" />
          </g>
          <circle cx="208" cy="152" r="2.2" fill="#4ca372" stroke="#070709" stroke-width="0.6" />
        </g>

        <!-- 6 o'clock Coaxial Dual-Time Subdial: VRAM (Jade) + Host-NUMA VMM (Chalcedony) -->
        <g>
          <circle cx="150" cy="210" r="29" fill="#070709" stroke="rgba(239,232,216,0.18)" stroke-width="0.65" />
          <circle cx="150" cy="210" r="23" stroke="rgba(239,232,216,0.045)" stroke-width="0.5" />
          <circle cx="150" cy="210" r="17" stroke="rgba(239,232,216,0.045)" stroke-width="0.5" />
          <line x1="129.4" y1="221.9" x2="126.2" y2="223.8" class="ro-stick-maj" />
          <line x1="124.5" y1="210.0" x2="122.5" y2="210.0" class="ro-stick" />
          <line x1="129.4" y1="198.1" x2="126.2" y2="196.2" class="ro-stick-maj" />
          <line x1="137.2" y1="187.9" x2="136.2" y2="186.2" class="ro-stick" />
          <line x1="150.0" y1="186.2" x2="150.0" y2="182.5" class="ro-stick-maj" />
          <line x1="162.8" y1="187.9" x2="163.8" y2="186.2" class="ro-stick" />
          <line x1="170.6" y1="198.1" x2="173.8" y2="196.2" class="ro-stick-maj" />
          <line x1="175.5" y1="210.0" x2="177.5" y2="210.0" class="ro-stick" />
          <line x1="170.6" y1="221.9" x2="173.8" y2="223.8" class="ro-stick-maj" />
          <text x="150" y="198.5" class="ro-sublbl">KV TIERS</text>
          <text id="roKvVal" x="150" y="229.5" class="ro-subval">—</text>
          <g id="roKvVramHand" class="ro-hand ro-hand-kv" style="transform:rotate(-120deg)">
            <line x1="150" y1="214" x2="150" y2="187.5" stroke="#4ca372" stroke-width="1.3" stroke-linecap="round" />
          </g>
          <g id="roKvHostHand" class="ro-hand ro-hand-kv" style="transform:rotate(-120deg);opacity:0.25">
            <line x1="150" y1="213.5" x2="150" y2="193.5" stroke="#b794c7" stroke-width="1.25" stroke-linecap="round" />
          </g>
          <circle cx="150" cy="210" r="2.3" fill="#efe8d8" stroke="#070709" stroke-width="0.6" />
        </g>

        <!-- 4:30 Sunken Date-Style Aperture: Active Lanes -->
        <g>
          <rect x="184" y="187" width="34" height="14.5" rx="1" fill="#060608" stroke="rgba(239,232,216,0.24)" stroke-width="0.65" />
          <text id="roLanesVal" x="201" y="196.8" fill="#efe8d8" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="8.2" font-weight="600" text-anchor="middle">0</text>
          <text x="201" y="208.5" class="ro-sublbl" style="font-size:5px">LANES</text>
        </g>

        <!-- Central live velocity readout beneath pinion -->
        <text id="roDecodeVal" x="150" y="166.5" fill="#efe8d8" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="9.5" font-weight="500" text-anchor="middle">—</text>
        <text x="150" y="173.5" class="ro-sublbl" style="font-size:4.8px">TOK / S</text>

        <!-- Split-seconds rattrapante ghost hand (window peak decode_tps) -->
        <g id="roPeakHand" class="ro-hand ro-hand-main" style="transform:rotate(-120deg);opacity:0">
          <line x1="150" y1="168" x2="150" y2="52" stroke="rgba(207,163,90,0.52)" stroke-width="0.85" stroke-dasharray="2 2" />
          <polygon points="150,48 148.4,53 151.6,53" fill="rgba(207,163,90,0.72)" />
        </g>

        <!-- Primary slim baton velocity sweep hand -->
        <g id="roMainHand" class="ro-hand ro-hand-main" style="transform:rotate(-120deg)">
          <polygon points="148.5,164 151.5,164 151.0,62 150,47 149.0,62" fill="#efe8d8" />
          <line x1="150" y1="74" x2="150" y2="49" stroke="#ff864c" stroke-width="1.15" stroke-linecap="round" />
        </g>

        <!-- Brushed-titanium central cap pinion -->
        <circle cx="150" cy="150" r="5.2" fill="#181715" stroke="#efe8d8" stroke-width="0.9" />
        <circle cx="150" cy="150" r="2.0" fill="#ff864c" />
      </svg>
    </aside>

    <div class="hero-shell">
      <section class="hero-grid">
      <div class="kpi"><div class="kpi-head"><i class="baton baton-ember"></i><div class="label">Decode Throughput</div></div><div id="kDecode" class="val c-ember">—</div><div id="kDecodeSub" class="sub">tok/s (fleet)</div></div>
      <div class="kpi"><div class="kpi-head"><i class="baton baton-ember"></i><div class="label">Decode / Lane</div></div><div id="kDecodeLane" class="val">—</div><div id="kDecodeLaneSub" class="sub">tok/s per lane</div></div>
      <div class="kpi"><div class="kpi-head"><i class="baton baton-gold"></i><div class="label">Prefill Throughput</div></div><div id="kPrefill" class="val">—</div><div id="kPrefillSub" class="sub">tok/s</div></div>
      <div class="kpi"><div class="kpi-head"><i class="baton"></i><div class="label">Active / Queue</div></div><div id="kConc" class="val">—</div><div id="kConcSub" class="sub">lanes —</div></div>
      <div class="kpi"><div class="kpi-head"><i class="baton baton-jade"></i><div class="label">TTFT p50 / p95</div></div><div id="kTtft" class="val">—</div><div id="kTtftSub" class="sub">p99 —</div></div>
      <div class="kpi"><div class="kpi-head"><i class="baton"></i><div class="label">ITL p50 / p95</div></div><div id="kItl" class="val">—</div><div id="kItlSub" class="sub">p99 —</div></div>
      <div class="kpi"><div class="kpi-head"><i class="baton baton-chalcedony"></i><div class="label">MTP + SA-16</div></div><div id="kSpec" class="val">—</div><div id="kSpecSub" class="sub">SA acc —</div></div>
      <div class="kpi"><div class="kpi-head"><i class="baton baton-gold"></i><div class="label">Shadow EPLB</div></div><div id="kShadow" class="val">—</div><div id="kShadowSub" class="sub">mode —</div></div>
      <div class="kpi">
        <div class="kpi-head"><i class="baton baton-jade"></i><div class="label">KV Cache (VRAM + Host)</div></div>
        <div id="kKv" class="val">—</div>
        <div id="kKvTok" class="val-note" style="display:none;"></div>
        <div class="bar-wrap"><div id="kKvBar" class="bar-fill" style="width:0%"></div></div>
        <div id="kKvSub" class="sub">VRAM —</div>
        <div id="kKvHostBarWrap" class="bar-wrap" style="display:none;margin-top:3px;"><div id="kKvHostBar" class="bar-fill-host" style="width:0%"></div></div>
        <div id="kKvHostSub" class="sub">Host offload —</div>
      </div>
      <div class="kpi"><div class="kpi-head"><i class="baton baton-jade"></i><div class="label">Errors / Rejects</div></div><div id="kErr" class="val c-jade">—</div><div id="kErrSub" class="sub">requests —</div></div>
      <div id="kpiGpu" class="kpi kpi-crown" style="display:none;">
        <div class="kpi-head"><i class="baton baton-gold"></i><div class="label">GPU Power &amp; Clocks</div></div>
        <div id="kGpuPower" class="val c-gold">—</div>
        <div id="kGpuEff" class="val-note" style="display:none;"></div>
        <div id="kGpuSub" class="sub">NVML —</div>
      </div>
      </section>
    </div>
  </div>

  <section class="charts-grid">
    <div class="card"><div class="card-in">
      <div class="card-head"><h2>Fleet Throughput</h2><span class="unit-tag">tok/s</span></div>
      <div class="legend">
        <span><i class="swatch" style="background:#ff864c"></i>Decode</span>
        <span><i class="swatch" style="background:#cfa35a"></i>Prefill</span>
      </div>
      <canvas id="cThroughput" class="chart"></canvas>
    </div></div>

    <div class="card"><div class="card-in">
      <div class="card-head"><h2>Concurrency &amp; Queue</h2><span class="unit-tag">lanes</span></div>
      <div class="legend">
        <span><i class="swatch" style="background:#efe8d8"></i>Active Req</span>
        <span><i class="swatch" style="background:#b794c7"></i>Decode Lanes</span>
        <span><i class="swatch" style="background:#eb5e28"></i>Queue</span>
      </div>
      <canvas id="cConc" class="chart"></canvas>
    </div></div>

    <div class="card"><div class="card-in">
      <div class="card-head"><h2>Rolling Latency</h2><span class="unit-tag">ms</span></div>
      <div class="legend">
        <span><i class="swatch" style="background:#4ca372"></i>TTFT p50</span>
        <span><i class="swatch" style="background:#cfa35a"></i>TTFT p95</span>
        <span><i class="swatch" style="background:#bfb8a8"></i>ITL p50</span>
        <span><i class="swatch" style="background:#b794c7"></i>ITL p95</span>
      </div>
      <canvas id="cLatency" class="chart"></canvas>
    </div></div>

    <div class="card"><div class="card-in">
      <div class="card-head"><h2>Speculation &amp; Shadow EPLB</h2><span class="unit-tag">%</span></div>
      <div class="legend">
        <span><i class="swatch" style="background:#b794c7"></i>SA-16 Acc</span>
        <span><i class="swatch" style="background:#cfa35a"></i>Shadow Hit</span>
        <span><i class="swatch" style="background:#4ca372"></i>Shadow Elim</span>
        <span><i class="swatch" style="background:#ff864c"></i>Cached</span>
      </div>
      <canvas id="cSpecShadow" class="chart"></canvas>
    </div></div>

    <div class="card"><div class="card-in">
      <div class="card-head"><h2>Dual-Mode Step Mix</h2><span class="unit-tag">steps/s</span></div>
      <div class="legend">
        <span><i class="swatch" style="background:#efe8d8"></i>Narrow TP</span>
        <span><i class="swatch" style="background:#ff864c"></i>Wide DP</span>
        <span><i class="swatch" style="background:#b794c7"></i>Hetero</span>
      </div>
      <canvas id="cDualMode" class="chart"></canvas>
    </div></div>

    <div class="card"><div class="card-in">
      <div class="card-head"><h2>KV Pool &amp; Step Device</h2><span class="unit-tag">% · ms</span></div>
      <div class="legend">
        <span><i class="swatch" style="background:#4ca372"></i>KV Used</span>
        <span><i class="swatch" style="background:#b794c7"></i>VMM Host</span>
        <span><i class="swatch" style="background:#ff864c"></i>Step p95</span>
        <span><i class="swatch" style="background:#cfa35a"></i>Coll Wait</span>
      </div>
      <canvas id="cKvStep" class="chart"></canvas>
    </div></div>
  </section>

  <section class="detail-grid">
    <div class="card"><div class="card-in">
      <div class="card-head detail-card-head"><h2>Dynamic Shadow EPLB</h2></div>
      <table class="kv-table" id="tShadow"></table>
    </div></div>
    <div class="card"><div class="card-in">
      <div class="card-head detail-card-head"><h2>Dual-Mode &amp; Rebalance</h2></div>
      <table class="kv-table" id="tDual"></table>
    </div></div>
    <div class="card"><div class="card-in">
      <div class="card-head detail-card-head"><h2>KV, P2P &amp; Host-NUMA VMM</h2></div>
      <table class="kv-table" id="tKv"></table>
    </div></div>
    <div class="card"><div class="card-in">
      <div class="card-head detail-card-head"><h2>MTP-5, SA-16 &amp; Engram</h2></div>
      <table class="kv-table" id="tSpec"></table>
    </div></div>
    <div id="gpuCard" class="card" style="display:none;grid-column:1 / -1;"><div class="card-in">
      <div class="card-head detail-card-head"><h2>GPU Hardware, Power &amp; Clocks (NVML)</h2></div>
      <table class="kv-table" id="tGpu"></table>
    </div></div>
  </section>

  <section id="rawPanel" class="card explorer" style="display:none;"><div class="card-in">
    <div class="card-head detail-card-head">
      <h2>Raw Prometheus Metric Explorer</h2>
      <span id="rawCount" class="unit-tag"></span>
    </div>
    <input id="rawFilter" type="text" placeholder="Filter metrics (e.g. shadow, vmm, sa_tail, p2p, kv_pool)…" />
    <div id="rawList" class="raw-list"></div>
  </div></section>
</main>

<script>
let windowSec = 300;
let paused = false;
let rawOpen = false;
let lastRaw = {};
const chartState = {};
const hoverX = {};

const fmtNum = (v, d=1) => (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d});
const fmtInt = (v) => (v === null || v === undefined) ? "—" : Math.round(v).toLocaleString();
const fmtPct = (v) => (v === null || v === undefined) ? "—" : `${Number(v).toFixed(1)}%`;
const fmtCurve = (vals) => vals.every(v => v === null || v === undefined) ? "—" : `${vals.map(v => (v === null || v === undefined) ? "—" : Number(v).toFixed(1)).join(" / ")}%`;
const fmtWin = (sec) => sec >= 3600 ? `${Math.round(sec / 3600)}h` : (sec >= 60 ? `${Math.round(sec / 60)}m` : `${Math.round(sec)}s`);
const fmtSpan = (sec) => {
  if (!sec || sec < 1) return "0s";
  if (sec >= 3600) return `${(sec / 3600).toFixed(1)}h`;
  if (sec >= 60) return `${Math.round(sec / 60)}m`;
  return `${Math.round(sec)}s`;
};

function setRows(id, rows) {
  const el = document.getElementById(id);
  el.replaceChildren();
  for (const [k, v] of rows) {
    const tr = document.createElement("tr");
    const tdK = document.createElement("td");
    tdK.className = "c-muted";
    tdK.textContent = String(k);
    const tdV = document.createElement("td");
    tdV.textContent = String(v);
    tr.appendChild(tdK);
    tr.appendChild(tdV);
    el.appendChild(tr);
  }
}

function hexToRgba(hex, alpha) {
  const h = hex.replace("#", "");
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

function fmtTickTime(ts, span) {
  const dt = new Date(ts * 1000);
  const pad2 = (n) => String(n).padStart(2, "0");
  if (span >= 43200) return `${pad2(dt.getMonth() + 1)}/${pad2(dt.getDate())} ${pad2(dt.getHours())}:${pad2(dt.getMinutes())}`;
  if (span >= 7200) return `${pad2(dt.getHours())}:${pad2(dt.getMinutes())}`;
  return dt.toTimeString().slice(0, 8);
}

function drawChart(canvasId, series, specs, opts = {}) {
  chartState[canvasId] = { series, specs, opts };
  const canvas = document.getElementById(canvasId);
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 440;
  const h = canvas.clientHeight || 174;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const padL = 48, padR = 14, padT = 12, padB = 22;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  if (!series || series.length < 2) {
    ctx.fillStyle = "#8b8374";
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillText("Waiting for samples…", padL + 8, padT + ph / 2);
    return;
  }

  let maxVal = opts.minMax || 1.0;
  for (const sp of specs) {
    for (const pt of series) {
      const v = pt[sp.key];
      if (v !== null && v !== undefined && Number.isFinite(v) && v > maxVal) maxVal = v;
    }
  }
  if (opts.fixedMax) maxVal = Math.max(opts.fixedMax, maxVal);
  else maxVal = maxVal * 1.12;

  // Warm titanium dial gridlines
  ctx.strokeStyle = "rgba(232,222,200,0.075)";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#8b8374";
  ctx.font = "10px ui-monospace, monospace";
  const ticks = 4;
  for (let i = 0; i <= ticks; i++) {
    const y = padT + (ph * i) / ticks;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + pw, y);
    ctx.stroke();
    const labelVal = maxVal * (1 - i / ticks);
    const lbl = labelVal >= 1000 ? `${(labelVal/1000).toFixed(1)}k` : (labelVal >= 10 ? labelVal.toFixed(0) : labelVal.toFixed(1));
    ctx.fillText(lbl, 6, y + 3);
  }

  // Time axis labels
  const t0 = series[0].ts;
  const t1 = series[series.length - 1].ts;
  const span = Math.max(1, t1 - t0);
  for (let i = 0; i <= 3; i++) {
    const ts = t0 + (span * i) / 3;
    const x = padL + (pw * i) / 3;
    const s = fmtTickTime(ts, span);
    const maxW = s.length * 6.2;
    ctx.fillText(s, Math.min(w - maxW - 4, Math.max(padL, x - maxW / 2)), h - 6);
  }

  // Subtle area fill under primary series (first spec)
  if (specs.length > 0 && specs[0].fill !== false) {
    const sp0 = specs[0];
    const grad = ctx.createLinearGradient(0, padT, 0, padT + ph);
    grad.addColorStop(0, hexToRgba(sp0.color, 0.17));
    grad.addColorStop(1, hexToRgba(sp0.color, 0.0));
    ctx.fillStyle = grad;
    let segStart = null;
    let lastX = null;
    const closeFill = () => {
      if (segStart !== null && lastX !== null) {
        ctx.lineTo(lastX, padT + ph);
        ctx.lineTo(segStart, padT + ph);
        ctx.closePath();
        ctx.fill();
      }
      segStart = null;
      lastX = null;
    };
    for (const pt of series) {
      const v = pt[sp0.key];
      if (v === null || v === undefined || !Number.isFinite(v)) {
        closeFill();
        continue;
      }
      const x = padL + ((pt.ts - t0) / span) * pw;
      const y = padT + ph - (Math.max(0, v) / maxVal) * ph;
      if (segStart === null) {
        ctx.beginPath();
        ctx.moveTo(x, y);
        segStart = x;
      } else {
        ctx.lineTo(x, y);
      }
      lastX = x;
    }
    closeFill();
  }

  // Instrument curves + live terminal pip
  for (let idx = 0; idx < specs.length; idx++) {
    const sp = specs[idx];
    ctx.save();
    ctx.strokeStyle = sp.color;
    ctx.lineWidth = sp.width || (idx === 0 ? 2.0 : 1.6);
    if (idx === 0) {
      ctx.shadowColor = hexToRgba(sp.color, 0.35);
      ctx.shadowBlur = 5;
    }
    ctx.beginPath();
    let started = false;
    let tipX = null, tipY = null;
    for (const pt of series) {
      const v = pt[sp.key];
      if (v === null || v === undefined || !Number.isFinite(v)) {
        started = false;
        continue;
      }
      const x = padL + ((pt.ts - t0) / span) * pw;
      const y = padT + ph - (Math.max(0, v) / maxVal) * ph;
      if (!started) { ctx.moveTo(x, y); started = true; }
      else ctx.lineTo(x, y);
      tipX = x;
      tipY = y;
    }
    ctx.stroke();
    if (tipX !== null && tipY !== null) {
      ctx.shadowBlur = 6;
      ctx.fillStyle = sp.color;
      ctx.beginPath();
      ctx.arc(tipX, tipY, idx === 0 ? 2.6 : 2.0, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  // Interactive hover hairline & horological HUD readout
  const hx = hoverX[canvasId];
  if (hx !== undefined && hx >= padL && hx <= padL + pw) {
    const targetTs = t0 + ((hx - padL) / pw) * span;
    let best = series[0];
    let bestDist = Math.abs(series[0].ts - targetTs);
    for (let i = 1; i < series.length; i++) {
      const d = Math.abs(series[i].ts - targetTs);
      if (d < bestDist) { best = series[i]; bestDist = d; }
    }
    const sx = padL + ((best.ts - t0) / span) * pw;
    ctx.save();
    ctx.strokeStyle = "rgba(232,222,200,0.35)";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(sx, padT);
    ctx.lineTo(sx, padT + ph);
    ctx.stroke();
    ctx.setLineDash([]);

    const lines = [fmtTickTime(best.ts, span)];
    for (const sp of specs) {
      const v = best[sp.key];
      if (v !== null && v !== undefined && Number.isFinite(v)) {
        const sy = padT + ph - (Math.max(0, v) / maxVal) * ph;
        ctx.fillStyle = sp.color;
        ctx.beginPath();
        ctx.arc(sx, sy, 3.2, 0, Math.PI * 2);
        ctx.fill();
        const fv = Math.abs(v) >= 100 ? fmtNum(v, 0) : fmtNum(v, 1);
        lines.push(`${sp.label || sp.key}: ${fv}`);
      }
    }
    ctx.font = "10px ui-monospace, monospace";
    const boxW = Math.max(...lines.map(l => ctx.measureText(l).width)) + 16;
    const boxH = lines.length * 14 + 10;
    const bx = (sx + 10 + boxW <= padL + pw) ? sx + 10 : Math.max(padL + 2, sx - boxW - 10);
    const by = padT + 4;
    ctx.fillStyle = "rgba(18, 17, 15, 0.94)";
    ctx.strokeStyle = "rgba(232, 222, 200, 0.28)";
    ctx.lineWidth = 1;
    ctx.fillRect(bx, by, boxW, boxH);
    ctx.strokeRect(bx, by, boxW, boxH);
    ctx.fillStyle = "#e8dec8";
    ctx.fillText(lines[0], bx + 8, by + 14);
    let rowIdx = 1;
    for (const sp of specs) {
      const v = best[sp.key];
      if (v !== null && v !== undefined && Number.isFinite(v)) {
        ctx.fillStyle = sp.color;
        ctx.fillText(lines[rowIdx], bx + 8, by + 14 + rowIdx * 14);
        rowIdx++;
      }
    }
    ctx.restore();
  }
}

function renderRaw() {
  const q = document.getElementById("rawFilter").value.trim().toLowerCase();
  const entries = Object.entries(lastRaw).filter(([k]) => !q || k.toLowerCase().includes(q));
  document.getElementById("rawCount").textContent = `${entries.length} / ${Object.keys(lastRaw).length} series`;
  const list = document.getElementById("rawList");
  list.replaceChildren();
  for (const [k, v] of entries.slice(0, 400)) {
    const row = document.createElement("div");
    row.className = "raw-row";
    const spanK = document.createElement("span");
    spanK.textContent = String(k);
    const spanV = document.createElement("span");
    spanV.className = "c-cyan";
    spanV.textContent = String(v);
    row.appendChild(spanK);
    row.appendChild(spanV);
    list.appendChild(row);
  }
}

async function refresh(force = false) {
  if (paused && !force) return;
  try {
    const r = await fetch(`/api/snapshot?window=${windowSec}`);
    const d = await r.json();
    const dot = document.getElementById("statusDot");
    dot.classList.toggle("down", !d.connected);
    const tp = document.getElementById("targetPill");
    if (d.hide_target) {
      tp.style.display = "none";
    } else {
      tp.style.display = "";
      tp.textContent = d.target;
    }
    const spanTxt = d.history_span_s ? ` · ${fmtSpan(d.history_span_s)} buf` : "";
    document.getElementById("metaInfo").textContent = `scrape ${fmtNum(d.scrape_ms, 1)} ms · ${d.samples_buffered} pts${spanTxt}`;

    const banner = document.getElementById("errBanner");
    if (!d.connected && d.last_error) {
      banner.textContent = d.hide_target
        ? `Target unreachable: ${d.last_error}`
        : `Target unreachable (${d.target}): ${d.last_error}`;
      banner.classList.add("show");
    } else {
      banner.classList.remove("show");
    }

    const L = d.latest;
    if (!L) return;
    const W = d.window_summary || {};
    const winLbl = fmtWin(windowSec);

    const mp = document.getElementById("modePill");
    const mode = L.narrow_active == null ? "Dual-mode unavailable" :
      L.narrow_active ? "Narrow TP" : "Wide DP";
    mp.textContent = mode;
    mp.className = L.narrow_active == null ? "mode-pill" :
      L.narrow_active ? "mode-pill mode-narrow" : "mode-pill mode-wide";

    document.getElementById("kDecode").textContent = fmtNum(L.decode_tps, 0);
    document.getElementById("kDecodeSub").textContent = (W.points >= 2 && W.decode_tps_avg !== null && W.decode_tps_avg !== undefined)
      ? `${fmtNum(L.decode_steps_s, 1)} dec/s · ${winLbl} avg ${fmtNum(W.decode_tps_avg, 0)}`
      : `${fmtNum(L.decode_steps_s, 1)} dec steps/s · fleet`;
    document.getElementById("kDecodeLane").textContent = L.decode_tps_per_lane !== null && L.decode_tps_per_lane !== undefined
      ? `${fmtNum(L.decode_tps_per_lane, 1)} tok/s`
      : "—";
    document.getElementById("kDecodeLaneSub").textContent = L.active_lanes > 0
      ? `across ${fmtInt(L.active_lanes)} active lanes`
      : "idle (0 active lanes)";
    document.getElementById("kPrefill").textContent = fmtNum(L.prefill_tps, 0);
    document.getElementById("kPrefillSub").textContent = (W.points >= 2 && W.prefill_tps_avg !== null && W.prefill_tps_avg !== undefined)
      ? `cached ${fmtPct(L.cached_share_pct)} · ${winLbl} avg ${fmtNum(W.prefill_tps_avg, 0)}`
      : `cached ${fmtPct(L.cached_share_pct)}`;
    document.getElementById("kConc").textContent = `${fmtInt(L.active_requests)} / ${fmtInt(L.queue_depth)}`;
    document.getElementById("kConcSub").textContent = `lanes ${fmtInt(L.active_lanes)} · ${fmtNum(L.req_rate, 2)} req/s`;
    document.getElementById("kTtft").textContent = `${fmtNum(L.ttft_p50_ms, 1)} / ${fmtNum(L.ttft_p95_ms, 1)} ms`;
    document.getElementById("kTtftSub").textContent = `p99 ${fmtNum(L.ttft_p99_ms, 1)} ms`;
    document.getElementById("kItl").textContent = `${fmtNum(L.itl_p50_ms, 1)} / ${fmtNum(L.itl_p95_ms, 1)} ms`;
    document.getElementById("kItlSub").textContent = `p99 ${fmtNum(L.itl_p99_ms, 1)} ms`;
    document.getElementById("kSpec").textContent = `${fmtNum(L.tok_per_lane_step, 2)} tok/lane/step`;
    document.getElementById("kSpecSub").textContent = `${fmtNum(L.tok_per_spec, 1)} tok/launch · SA ${fmtPct(L.sa_accept_pct)}`;
    document.getElementById("kShadow").textContent = fmtPct(L.shadow_hit_pct);
    document.getElementById("kShadowSub").textContent = `${L.shadow_mode} · ${L.shadow_swaps} swaps · ${L.shadow_epochs} ep`;
    const pageTok = d.kv_page_tokens || null;
    const pageBytes = d.kv_page_bytes || null;
    const fmtPagesCap = (used, cap) => {
      if (cap === null || cap === undefined) return "—";
      const base = `${fmtInt(used)} / ${fmtInt(cap)} pg`;
      const extras = [];
      if (pageBytes) {
        const uG = (used * pageBytes) / (1024 ** 3);
        const cG = (cap * pageBytes) / (1024 ** 3);
        extras.push(`${fmtNum(uG, 1)}/${fmtNum(cG, 1)} GiB`);
      }
      if (pageTok) {
        const uM = (used * pageTok) / 1e6;
        const cM = (cap * pageTok) / 1e6;
        extras.push(`${fmtNum(uM, 2)}/${fmtNum(cM, 2)}M tok`);
      }
      return extras.length ? `${base} (${extras.join(" · ")})` : base;
    };
    const fmtSinglePages = (pages) => {
      if (pages === null || pages === undefined) return "—";
      const extras = [];
      if (pageBytes) extras.push(`${fmtNum((pages * pageBytes) / (1024 ** 3), 1)} GiB`);
      if (pageTok) extras.push(`${fmtNum((pages * pageTok) / 1e6, 2)}M tok`);
      return extras.length ? `${fmtInt(pages)} pg (${extras.join(" · ")})` : `${fmtInt(pages)} pg`;
    };
    const vramPct = L.kv_vram_used_pct !== null && L.kv_vram_used_pct !== undefined ? L.kv_vram_used_pct : L.kv_used_pct;
    const totalPct = L.vmm_active
      ? (L.kv_total_used_pct !== null && L.kv_total_used_pct !== undefined ? L.kv_total_used_pct : L.kv_used_pct)
      : vramPct;
    document.getElementById("kKv").textContent = fmtPct(totalPct);
    const kvTokEl = document.getElementById("kKvTok");
    if (pageTok && L.kv_total_cap_pages) {
      kvTokEl.style.display = "block";
      kvTokEl.textContent = `${fmtNum((L.kv_total_used_pages * pageTok) / 1e6, 1)} / ${fmtNum((L.kv_total_cap_pages * pageTok) / 1e6, 1)}M tok`;
    } else {
      kvTokEl.style.display = "none";
      kvTokEl.textContent = "";
    }
    document.getElementById("kKvBar").style.width = `${Math.min(100, vramPct || 0)}%`;
    document.getElementById("kKvSub").textContent = `VRAM ${fmtPct(vramPct)} · ${fmtPagesCap(L.kv_vram_used_pages, L.kv_vram_cap_pages)}`;
    const hostBarWrap = document.getElementById("kKvHostBarWrap");
    const hostSub = document.getElementById("kKvHostSub");
    if (L.vmm_active) {
      hostBarWrap.style.display = "block";
      document.getElementById("kKvHostBar").style.width = `${Math.min(100, L.vmm_host_used_pct || 0)}%`;
      hostSub.textContent = `Host ${fmtPct(L.vmm_host_used_pct)} · ${fmtPagesCap(L.vmm_host_used_pages, L.vmm_host_cap_pages)}`;
    } else {
      hostBarWrap.style.display = "none";
      hostSub.textContent = "Host offload: off (0 pg configured)";
    }
    const errEl = document.getElementById("kErr");
    errEl.textContent = `${fmtInt(L.errors_total)} / ${fmtInt(L.queue_rejects)}`;
    errEl.className = (L.errors_total > 0 || L.queue_rejects > 0) ? "val c-red" : "val c-jade";
    document.getElementById("kErrSub").textContent = L.prefix_refused_restores > 0
      ? `${fmtInt(L.requests_total)} reqs · ${fmtInt(L.http_timeouts)} to · ${fmtInt(L.prefix_refused_restores)} ref-rst`
      : `${fmtInt(L.requests_total)} reqs · ${fmtInt(L.http_timeouts)} timeouts`;

    // Update Telemetry Chronometer hands & apertures
    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    const toDeg = (frac) => -120 + clamp(frac, 0, 1.025) * 240;
    const setHand = (id, deg) => {
      const el = document.getElementById(id);
      if (el) el.style.transform = `rotate(${deg.toFixed(1)}deg)`;
    };
    const decLive = (L.decode_tps !== null && L.decode_tps !== undefined) ? L.decode_tps : 0;
    setHand("roMainHand", toDeg(decLive / 16000));
    document.getElementById("roDecodeVal").textContent = decLive > 0 ? fmtNum(decLive, 0) : "—";
    const decPeak = (W.points >= 2 && W.decode_tps_max !== null && W.decode_tps_max !== undefined)
      ? Math.max(W.decode_tps_max, decLive)
      : decLive;
    const peakEl = document.getElementById("roPeakHand");
    if (peakEl) {
      peakEl.style.opacity = decPeak > 50 ? "1" : "0";
      setHand("roPeakHand", toDeg(decPeak / 16000));
    }
    const roMode = document.getElementById("roModeVal");
    if (L.narrow_active === true) {
      roMode.textContent = "NARROW TP";
      roMode.setAttribute("fill", "#efe8d8");
    } else if (L.narrow_active === false) {
      roMode.textContent = "WIDE DP";
      roMode.setAttribute("fill", "#ff864c");
    } else {
      roMode.textContent = "STANDBY";
      roMode.setAttribute("fill", "#7b756a");
    }
    document.getElementById("roLanesVal").textContent = fmtInt(L.active_lanes || 0);

    // 9 o'clock subdial: GPU Board Power % of cap (fallback: Decode share of total tok/s)
    if (L.gpu_power_w !== null && L.gpu_power_w !== undefined && L.gpu_power_limit_w > 0) {
      document.getElementById("roPwrLbl").textContent = "PWR";
      setHand("roPwrHand", toDeg(L.gpu_power_w / L.gpu_power_limit_w));
      document.getElementById("roPwrVal").textContent = `${fmtNum(L.gpu_power_w, 0)}W`;
    } else {
      const totTps = decLive + (L.prefill_tps || 0);
      const decShare = totTps > 0 ? (decLive / totTps) : 0;
      document.getElementById("roPwrLbl").textContent = "DEC %";
      setHand("roPwrHand", toDeg(decShare));
      document.getElementById("roPwrVal").textContent = totTps > 0 ? `${(decShare * 100).toFixed(0)}%` : "—";
    }

    // 3 o'clock subdial: Prefix Cache Warmth (cached_share_pct -> fallback prefix_hit_pct)
    const cachePct = (L.cached_share_pct !== null && L.cached_share_pct !== undefined)
      ? L.cached_share_pct
      : L.prefix_hit_pct;
    setHand("roCacheHand", toDeg((cachePct || 0) / 100));
    document.getElementById("roCacheVal").textContent = (cachePct !== null && cachePct !== undefined)
      ? `${Number(cachePct).toFixed(1)}%`
      : "—";

    // 6 o'clock coaxial subdial: VRAM (jade) + Host-NUMA VMM (chalcedony)
    setHand("roKvVramHand", toDeg((vramPct || 0) / 100));
    const hostHandEl = document.getElementById("roKvHostHand");
    if (L.vmm_active && L.vmm_host_used_pct !== null && L.vmm_host_used_pct !== undefined) {
      hostHandEl.style.opacity = "1";
      setHand("roKvHostHand", toDeg(L.vmm_host_used_pct / 100));
    } else {
      hostHandEl.style.opacity = "0.22";
      setHand("roKvHostHand", -120);
    }
    if (pageTok && L.kv_total_used_pages !== null && L.kv_total_used_pages !== undefined) {
      document.getElementById("roKvVal").textContent = `${fmtNum((L.kv_total_used_pages * pageTok) / 1e6, 1)}M`;
    } else {
      document.getElementById("roKvVal").textContent = fmtPct(totalPct);
    }

    const S = d.series;
    drawChart("cThroughput", S, [
      { key: "decode_tps", label: "Decode", color: "#ff864c" },
      { key: "prefill_tps", label: "Prefill", color: "#cfa35a" },
    ], { minMax: 100 });
    drawChart("cConc", S, [
      { key: "active_requests", label: "Active", color: "#efe8d8" },
      { key: "active_lanes", label: "Lanes", color: "#b794c7" },
      { key: "queue_depth", label: "Queue", color: "#eb5e28" },
    ], { minMax: 4 });
    drawChart("cLatency", S, [
      { key: "ttft_p50_ms", label: "TTFT p50", color: "#4ca372" },
      { key: "ttft_p95_ms", label: "TTFT p95", color: "#cfa35a" },
      { key: "itl_p50_ms", label: "ITL p50", color: "#bfb8a8" },
      { key: "itl_p95_ms", label: "ITL p95", color: "#b794c7" },
    ], { minMax: 20 });
    drawChart("cSpecShadow", S, [
      { key: "sa_accept_pct", label: "SA-16 %", color: "#b794c7" },
      { key: "shadow_hit_pct", label: "Shadow Hit %", color: "#cfa35a" },
      { key: "shadow_elim_pct", label: "Shadow Elim %", color: "#4ca372" },
      { key: "cached_share_pct", label: "Cached %", color: "#ff864c" },
    ], { fixedMax: 100 });
    drawChart("cDualMode", S, [
      { key: "narrow_steps_s", label: "Narrow TP", color: "#efe8d8" },
      { key: "wide_steps_s", label: "Wide DP", color: "#ff864c" },
      { key: "hetero_steps_s", label: "Hetero", color: "#b794c7" },
    ], { minMax: 5 });
    drawChart("cKvStep", S, [
      { key: "kv_used_pct", label: "KV Used %", color: "#4ca372" },
      { key: "vmm_host_used_pct", label: "VMM Host %", color: "#b794c7" },
      { key: "step_dev_p95_ms", label: "Step p95 ms", color: "#ff864c" },
      { key: "coll_wait_share_pct", label: "Coll Wait %", color: "#cfa35a" },
    ], { minMax: 100 });

    setRows("tShadow", [
      ["Mode / Slots", `${L.shadow_mode} · ${L.shadow_pop_slots} / ${L.shadow_tot_slots}`],
      ["Live Shadow Hit %", fmtPct(L.shadow_hit_pct)],
      ["Remote Sends Eliminated", fmtPct(L.shadow_elim_pct)],
      ["Oracle Top-K Deflected", fmtPct(L.shadow_oracle_pct)],
      ["Oracle Uniform (K=1/2/4/8/16)", fmtCurve([L.shadow_oracle_u1_pct, L.shadow_oracle_u2_pct, L.shadow_oracle_u4_pct, L.shadow_oracle_u8_pct, L.shadow_oracle_u16_pct])],
      ["Oracle Elastic (Kavg=1/2/4/8)", fmtCurve([L.shadow_oracle_e1_pct, L.shadow_oracle_e2_pct, L.shadow_oracle_e4_pct, L.shadow_oracle_e8_pct])],
      ["Refresh Epochs", fmtInt(L.shadow_epochs)],
      ["Swaps Applied", (W.points >= 2 && W.shadow_swaps_delta > 0) ? `${fmtInt(L.shadow_swaps)} (+${fmtInt(W.shadow_swaps_delta)} / ${winLbl})` : fmtInt(L.shadow_swaps)],
      ["P2P Swap Traffic", `${fmtNum(L.shadow_p2p_mb, 1)} MB`],
    ]);

    const b = d.breakdowns || {};
    const fmtMap = (m) => {
      const es = Object.entries(m || {}).filter(([,v]) => v > 0);
      return es.length ? es.map(([k,v]) => `${k}:${Math.round(v)}`).join(", ") : "none";
    };
    setRows("tDual", [
      ["Current Mode", mode],
      ["Transitions (N→W / W→N)", `${fmtInt(L.n2w_transitions)} / ${fmtInt(L.w2n_transitions)}`],
      ["Widen Reasons", fmtMap(b.widen_reasons)],
      ["Rebalance Migrations / Aborts", `${fmtInt(L.rebal_migs)} / ${fmtInt(L.rebal_aborts)}`],
      ["Rebalance P2P / Dedup Saved", `${fmtNum(L.rebal_p2p_mb, 1)} / ${fmtNum(L.rebal_dedup_mb, 1)} MB`],
      ["Rebalance Reasons", fmtMap(b.rebalance_reasons)],
    ]);

    const dpWorld = (d.health && d.health.parallelism && d.health.parallelism.dp_world_size) || 1;
    const peakLabel = (dpWorld > 1 || (L.kv_water_pages > 0 && L.kv_water_pages < L.kv_vram_used_pages)) ? "peak/rank" : "peak";
    const kvTotalStr = L.vmm_active
      ? `${fmtPagesCap(L.kv_total_used_pages, L.kv_total_cap_pages)} (${fmtPct(L.kv_total_used_pct)})`
      : `${fmtPagesCap(L.kv_used_pages, L.kv_cap_pages)} (${fmtPct(L.kv_used_pct)}) · VRAM only`;
    const vramPoolStr = `${fmtPagesCap(L.kv_vram_used_pages, L.kv_vram_cap_pages)} (${fmtPct(vramPct)}) · free ${fmtInt(L.kv_vram_free_pages)} · ${peakLabel} ${fmtInt(L.kv_water_pages)}`;
    const hostTierStr = L.vmm_active
      ? `${fmtPagesCap(L.vmm_host_used_pages, L.vmm_host_cap_pages)} (${fmtPct(L.vmm_host_used_pct)}) · free ${fmtInt(L.vmm_host_free_pages)} pg`
      : "Off — 0 pg configured (EMBER_KV_HOST_VMM_GIB=0)";
    setRows("tKv", [
      ["Total KV Cache (VRAM + Host)", kvTotalStr],
      ["VRAM KV Tier (used / cap)", vramPoolStr],
      ["Host-RAM KV Offload (VMM)", hostTierStr],
      ["Host-RAM Spilled / Promoted", `${fmtInt(L.vmm_demoted_pages)} / ${fmtInt(L.vmm_promoted_pages)} pg (${fmtNum(L.vmm_demoted_mb, 1)} / ${fmtNum(L.vmm_promoted_mb, 1)} MB PCIe)`],
      ["VMM D2D / Async / Ret / Fail", `${fmtNum(L.vmm_d2d_mb, 1)} MB · ${fmtInt(L.vmm_async_migrations)} async · ${fmtInt(L.vmm_displaced_retired)} ret · ${fmtInt(L.vmm_failures)} fail`],
      ["Prefix Cache Hit %", fmtPct(L.prefix_hit_pct)],
      ["Prefix Refused Restores / Snaps", `${fmtInt(L.prefix_refused_restores)} / ${fmtInt(L.prefix_refused_snapshots)}`],
      ["Prefix Refusals (by reason)", fmtMap(b.prefix_refusals)],
      ["Keep-Alive Reused / Closed", `${fmtInt(L.keep_alive_reused)} / ${fmtInt(L.keep_alive_closed)}`],
      ["Prefix Guard 409 Rejects", fmtInt(L.prefix_guard_rejects)],
      ["Continuation Anchors / Delta Saved", `${fmtInt(L.anchors_active)} / ${fmtInt(L.continuation_delta_saved)} tok`],
      ["Quarantined Unmapped Graphs", fmtInt(L.quarantined_graphs)],
      ["Host Prompt / Raw Prefix Cache", `${fmtNum(L.prompt_token_cache_mb, 1)} / ${fmtNum(L.prompt_token_cache_limit_mb, 0)} MB · ${fmtNum(L.raw_prefix_cache_mb, 1)} / ${fmtNum(L.raw_prefix_cache_limit_mb, 0)} MB`],
      ["BAR1 P2P Hydration Hits / Att", `${fmtInt(L.p2p_hydr_hits)} / ${fmtInt(L.p2p_hydr_attempts)} (${fmtNum(L.p2p_hydr_mb, 1)} MB)`],
      ["P2P Recompute Avoided", `${fmtNum(L.p2p_recomp_saved_m, 2)} M tokens`],
      ["P2P Hydration Declines", fmtMap(b.p2p_hydration_declines)],
      ["Overflow Rows (VRAM / Host)", `${fmtInt(L.overflow_vram_rows)} / ${fmtInt(L.overflow_host_rows)} (cap ${fmtInt(L.overflow_host_cap)})`],
    ]);

    setRows("tSpec", [
      ["Decode / Lane (live)", L.decode_tps_per_lane !== null && L.decode_tps_per_lane !== undefined ? `${fmtNum(L.decode_tps_per_lane, 1)} tok/s/lane (${fmtNum(L.decode_tps, 0)} / ${fmtInt(L.active_lanes)} lanes)` : "—"],
      ["Window Avg Dec / Pre (pk)", (W.points >= 2 && W.decode_tps_avg !== null && W.decode_tps_avg !== undefined) ? `${winLbl}: ${fmtNum(W.decode_tps_avg, 0)} / ${fmtNum(W.prefill_tps_avg, 0)} tok/s (pk ${fmtNum(W.decode_tps_max, 0)})` : "—"],
      ["Tokens / Lane / Step (MTP+SA)", `${fmtNum(L.tok_per_lane_step, 2)} tok/lane/step`],
      ["Tokens / Batch Launch (all lanes)", `${fmtNum(L.tok_per_spec, 2)} tok/launch`],
      ["Tokens / Packed Row", fmtNum(L.tok_per_row, 3)],
      ["SA-16 Accepted / Draft", `${fmtInt(L.sa_acc_total)} / ${fmtInt(L.sa_draft_total)} (${fmtPct(L.sa_accept_cum_pct)})`],
      ["SA-16 Triggered / H2D", `${fmtNum(L.sa_trig_s, 1)}/s · ${fmtNum(L.sa_h2d_kbs, 1)} KB/s`],
      ["Step Device p50 / p95", `${fmtNum(L.step_dev_p50_ms, 2)} / ${fmtNum(L.step_dev_p95_ms, 2)} ms`],
      ["Host Stall p50 / p95", `${fmtNum(L.stall_p50_us, 0)} / ${fmtNum(L.stall_p95_us, 0)} µs`],
      ["Collective Wait Share", fmtPct(L.coll_wait_share_pct)],
      ["Engram Resident / Locked", `${fmtPct(L.engram_res_pct)} · ${fmtNum(L.engram_locked_gb, 1)} GB (p95 ${fmtNum(L.engram_gather_p95_ms, 2)} ms, ${fmtInt(L.engram_major_faults)} faults)`],
    ]);

    const fmtSigned = (v) => (v === null || v === undefined) ? "—" : (v > 0 ? `+${Math.round(v)}` : `${Math.round(v)}`);
    const fmtVfRange = (lo, hi) => {
      if (lo === null || lo === undefined || hi === null || hi === undefined) return "—";
      return lo === hi ? fmtSigned(lo) : `${fmtSigned(lo)}..${fmtSigned(hi)}`;
    };
    const gpus = d.gpus || [];
    const gpuPill = document.getElementById("gpuPill");
    const kpiGpu = document.getElementById("kpiGpu");
    const gpuCard = document.getElementById("gpuCard");
    if (L.gpu_count > 0) {
      const hasVf = L.gpu_gpc_vf_min_mhz !== null || L.gpu_mem_vf_min_mhz !== null;
      const vfNonZero = (
        (L.gpu_gpc_vf_min_mhz !== null && L.gpu_gpc_vf_min_mhz !== 0) ||
        (L.gpu_gpc_vf_max_mhz !== null && L.gpu_gpc_vf_max_mhz !== 0) ||
        (L.gpu_mem_vf_min_mhz !== null && L.gpu_mem_vf_min_mhz !== 0) ||
        (L.gpu_mem_vf_max_mhz !== null && L.gpu_mem_vf_max_mhz !== 0)
      );
      const vfLabel = hasVf
        ? (vfNonZero
            ? `VF ${fmtVfRange(L.gpu_gpc_vf_min_mhz, L.gpu_gpc_vf_max_mhz)}/${fmtVfRange(L.gpu_mem_vf_min_mhz, L.gpu_mem_vf_max_mhz)} MHz`
            : "Stock VF (0/0)")
        : null;
      const capPerCard = (L.gpu_power_limit_w && L.gpu_count) ? Math.round(L.gpu_power_limit_w / L.gpu_count) : null;
      const pillParts = [capPerCard ? `${L.gpu_count}× ${capPerCard}W` : `${L.gpu_count} GPUs`];
      if (vfLabel) pillParts.push(vfLabel);
      gpuPill.style.display = "";
      gpuPill.textContent = pillParts.join(" · ");
      gpuPill.className = hasVf ? (vfNonZero ? "gpu-pill gpu-pill-oc" : "gpu-pill gpu-pill-stock") : "gpu-pill";

      kpiGpu.style.display = "";
      document.getElementById("kGpuPower").textContent = L.gpu_power_limit_w
        ? `${fmtNum(L.gpu_power_w, 0)} / ${fmtNum(L.gpu_power_limit_w, 0)} W`
        : `${fmtNum(L.gpu_power_w, 0)} W`;
      const effEl = document.getElementById("kGpuEff");
      if (L.gpu_tok_per_watt !== null && L.gpu_tok_per_watt !== undefined && L.decode_tps > 0) {
        effEl.style.display = "block";
        effEl.textContent = `${fmtNum(L.gpu_tok_per_watt, 2)} tok/s/W`;
      } else {
        effEl.style.display = "none";
        effEl.textContent = "";
      }
      const subParts = [];
      if (L.gpu_temp_max_c !== null) subParts.push(`${L.gpu_temp_max_c} °C max`);
      if (L.gpu_sm_mhz_avg !== null) subParts.push(`SM ${fmtInt(L.gpu_sm_mhz_avg)} MHz`);
      if (vfLabel) subParts.push(vfLabel);
      document.getElementById("kGpuSub").textContent = subParts.join(" · ") || `${L.gpu_count} GPUs`;

      gpuCard.style.display = "";
      const modelNames = [...new Set(gpus.map(g => g.name).filter(Boolean))];
      const modelSummary = modelNames.length === 1
        ? `${L.gpu_count}× ${modelNames[0]}`
        : (modelNames.length > 1 ? modelNames.join(" / ") : `${L.gpu_count} GPUs`);
      const pwrPct = (L.gpu_power_w && L.gpu_power_limit_w) ? (100 * L.gpu_power_w / L.gpu_power_limit_w) : null;
      const pwrStr = L.gpu_power_limit_w
        ? `${fmtNum(L.gpu_power_w, 1)} / ${fmtNum(L.gpu_power_limit_w, 0)} W (${fmtPct(pwrPct)})${L.gpu_tok_per_watt !== null ? ` · ${fmtNum(L.gpu_tok_per_watt, 2)} tok/s/W` : ""}`
        : `${fmtNum(L.gpu_power_w, 1)} W`;
      const gpuRows = [
        ["Model / Fleet", modelSummary],
        ["Fleet Power / Cap", pwrStr],
        ["Window Power (avg / pk)", (W.points >= 2 && W.gpu_power_w_avg !== null && W.gpu_power_w_avg !== undefined)
          ? `${winLbl}: ${fmtNum(W.gpu_power_w_avg, 1)} W avg · ${fmtNum(W.gpu_power_w_max, 1)} W pk${W.gpu_tok_per_watt_avg !== null ? ` (${fmtNum(W.gpu_tok_per_watt_avg, 2)} tok/s/W)` : ""}`
          : "—"],
        ["VF Clock Offsets (Core / Mem)", hasVf
          ? `${fmtVfRange(L.gpu_gpc_vf_min_mhz, L.gpu_gpc_vf_max_mhz)} / ${fmtVfRange(L.gpu_mem_vf_min_mhz, L.gpu_mem_vf_max_mhz)} MHz (${vfNonZero ? "offset active" : "stock"})`
          : "unavailable"],
        ["SM Clock (avg / max)", L.gpu_sm_mhz_avg !== null ? `${fmtInt(L.gpu_sm_mhz_avg)} / ${fmtInt(L.gpu_sm_max_mhz)} MHz` : "—"],
        ["Mem Clock (avg / max)", L.gpu_mem_mhz_avg !== null ? `${fmtInt(L.gpu_mem_mhz_avg)} / ${fmtInt(L.gpu_mem_max_mhz)} MHz` : "—"],
        ["Temp / Util (GPU / Mem)", `${fmtNum(L.gpu_temp_avg_c, 0)} °C avg (${fmtInt(L.gpu_temp_max_c)} °C max) · ${fmtPct(L.gpu_util_avg_pct)} / ${fmtPct(L.gpu_mem_util_avg_pct)}`],
        ["VRAM Used / Total", (L.gpu_mem_used_gib !== null && L.gpu_mem_total_gib !== null)
          ? `${fmtNum(L.gpu_mem_used_gib, 1)} / ${fmtNum(L.gpu_mem_total_gib, 1)} GiB (${fmtPct(100 * L.gpu_mem_used_gib / L.gpu_mem_total_gib)})`
          : "—"],
      ];
      for (const g of gpus) {
        const parts = [];
        if (g.power_w !== undefined) {
          parts.push(g.power_limit_w !== undefined ? `${fmtNum(g.power_w, 0)}/${fmtNum(g.power_limit_w, 0)}W` : `${fmtNum(g.power_w, 0)}W`);
        }
        if (g.temp_c !== undefined) parts.push(`${g.temp_c}°C`);
        if (g.gpu_util_pct !== undefined) parts.push(`${g.gpu_util_pct}%`);
        if (g.sm_mhz !== undefined) parts.push(`SM ${fmtInt(g.sm_mhz)}`);
        if (g.gpc_vf_offset_mhz !== undefined || g.mem_vf_offset_mhz !== undefined) {
          parts.push(`VF ${fmtSigned(g.gpc_vf_offset_mhz)}/${fmtSigned(g.mem_vf_offset_mhz)}`);
        }
        if (g.mem_used_gib !== undefined && g.mem_total_gib !== undefined) {
          parts.push(`${fmtNum(g.mem_used_gib, 1)}/${fmtNum(g.mem_total_gib, 1)} GiB`);
        }
        gpuRows.push([`Rank ${g.rank} (GPU ${g.gpu})`, parts.join(" · ") || "—"]);
      }
      setRows("tGpu", gpuRows);
    } else {
      gpuPill.style.display = "none";
      kpiGpu.style.display = "none";
      gpuCard.style.display = "none";
    }

    if (rawOpen) {
      const rr = await fetch("/api/raw");
      const rd = await rr.json();
      lastRaw = rd.metrics || {};
      renderRaw();
    }
  } catch (e) {
    const banner = document.getElementById("errBanner");
    banner.textContent = `Dashboard poll error: ${e}`;
    banner.classList.add("show");
  }
}

document.querySelectorAll(".btn[data-win]").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".btn[data-win]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    windowSec = Number(btn.dataset.win);
    refresh(true);
  });
});

document.getElementById("pauseBtn").addEventListener("click", (e) => {
  paused = !paused;
  e.target.textContent = paused ? "Resume" : "Pause";
  e.target.classList.toggle("active", paused);
});

document.getElementById("rawToggleBtn").addEventListener("click", (e) => {
  rawOpen = !rawOpen;
  document.getElementById("rawPanel").style.display = rawOpen ? "block" : "none";
  e.target.classList.toggle("active", rawOpen);
  if (rawOpen) refresh(true);
});

document.getElementById("rawFilter").addEventListener("input", renderRaw);

document.querySelectorAll("canvas.chart").forEach(canvas => {
  canvas.addEventListener("mousemove", (e) => {
    const rect = canvas.getBoundingClientRect();
    hoverX[canvas.id] = e.clientX - rect.left;
    const st = chartState[canvas.id];
    if (st) drawChart(canvas.id, st.series, st.specs, st.opts);
  });
  canvas.addEventListener("mouseleave", () => {
    delete hoverX[canvas.id];
    const st = chartState[canvas.id];
    if (st) drawChart(canvas.id, st.series, st.specs, st.opts);
  });
});

window.addEventListener("resize", () => {
  for (const [id, st] of Object.entries(chartState)) {
    drawChart(id, st.series, st.specs, st.opts);
  }
});

refresh();
setInterval(refresh, 1000);
</script>
</body>
</html>
"""
DASHBOARD_HTML = (
    DASHBOARD_HTML.replace("__WM_VIEWBOX__", _WORDMARK_VIEWBOX)
    .replace("__WM_PATH__", _WORDMARK_SVG_PATH)
    .replace("__SHIP_B64__", _SHIP_PNG_B64)
)


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(collector: MetricsCollector) -> type[http.server.BaseHTTPRequestHandler]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, content_type: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed_url = urllib.parse.urlparse(self.path)
            if parsed_url.path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", DASHBOARD_HTML.encode("utf-8"))
                return
            if parsed_url.path == "/api/snapshot":
                qs = urllib.parse.parse_qs(parsed_url.query)
                try:
                    win = float(qs.get("window", ["300"])[0])
                except ValueError:
                    win = 300.0
                payload = json.dumps(collector.snapshot(window_s=win)).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", payload)
                return
            if parsed_url.path == "/api/raw":
                payload = json.dumps(collector.raw_metrics()).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", payload)
                return
            if parsed_url.path == "/api/health":
                snap = collector.snapshot(window_s=10.0)
                status = 200 if snap["connected"] else 503
                body = json.dumps({
                    "ok": snap["connected"],
                    "target": snap["target"],
                    "last_error": snap["last_error"],
                    "scrape_ms": snap["scrape_ms"],
                }).encode("utf-8")
                self._send(status, "application/json; charset=utf-8", body)
                return
            self._send(404, "text/plain; charset=utf-8", b"Not Found\n")

    return Handler


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Serve a zero-dependency live Mission Control WebUI for an Ember instance."
    )
    p.add_argument(
        "--target",
        default="http://127.0.0.1:8080",
        help="Ember base URL exposing /metrics and /health (e.g. http://127.0.0.1:8080).",
    )
    p.add_argument("--bind", default="127.0.0.1", help="Local bind address (default: 127.0.0.1).")
    p.add_argument("--port", type=int, default=8099, help="Local HTTP port (default: 8099).")
    p.add_argument("--interval", type=float, default=1.0, help="Scrape interval in seconds (default: 1.0).")
    p.add_argument("--history", type=int, default=3600, help="Max full-res buffered samples (default: 3600 = 1h at 1s).")
    p.add_argument(
        "--archive-hours",
        type=float,
        default=24.0,
        help="Long-horizon downsampled history window in hours for 1h–24h views (default: 24.0; 0 disables).",
    )
    p.add_argument(
        "--archive-interval",
        type=float,
        default=30.0,
        help="Sampling stride in seconds for long-horizon archive points (default: 30.0).",
    )
    p.add_argument(
        "--quantile-window",
        type=float,
        default=60.0,
        help="Rolling window in seconds for TTFT/ITL/step quantiles and rates (default: 60).",
    )
    p.add_argument("--api-key", default=None, help="Optional Bearer token if Ember runs with --api-key.")
    p.add_argument(
        "--display-target",
        default=None,
        help="Optional display label shown in the Mission Control header instead of --target (e.g. for public captures).",
    )
    p.add_argument(
        "--show-target",
        action="store_true",
        help="Show the raw --target URL pill in the Mission Control header (hidden by default so screenshots never leak internal IPs).",
    )
    p.add_argument(
        "--hide-target",
        action="store_true",
        help="Force-hide the target pill in the Mission Control header (default when neither --show-target nor --display-target is set).",
    )
    p.add_argument(
        "--page-tokens",
        type=int,
        default=None,
        help="Optional tokens per KV page (e.g. 128) to display KV capacities in M tokens alongside pages.",
    )
    p.add_argument(
        "--page-bytes",
        type=int,
        default=None,
        help="Optional bytes per KV page to display KV capacities in GiB alongside pages.",
    )
    return p


def resolve_hide_target(args: argparse.Namespace) -> bool | None:
    if args.hide_target:
        return True
    if args.show_target:
        return False
    return None


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    collector = MetricsCollector(
        target=args.target,
        interval_s=args.interval,
        max_samples=args.history,
        quantile_window_s=args.quantile_window,
        api_key=args.api_key,
        page_tokens=args.page_tokens,
        page_bytes=args.page_bytes,
        archive_hours=args.archive_hours,
        archive_interval_s=args.archive_interval,
        display_target=args.display_target,
        hide_target=resolve_hide_target(args),
    )
    collector.poll_once()
    collector.start()
    server = ThreadedHTTPServer((args.bind, args.port), make_handler(collector))
    print(f"Ember Mission Control listening on http://{args.bind}:{args.port} -> {args.target}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Ember Mission Control.")
    finally:
        server.shutdown()
        server.server_close()
        collector.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
