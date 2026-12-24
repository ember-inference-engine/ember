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
        hide_target: bool = False,
    ) -> None:
        self.target = target.rstrip("/")
        self.display_target = display_target.strip() if (display_target and display_target.strip()) else None
        self.hide_target = bool(hide_target)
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

            point = self._build_point(ts, parsed, histos, short_ref, win_ref)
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

    def _build_point(
        self,
        ts: float,
        parsed: dict[str, list[tuple[dict[str, str], float]]],
        histos: dict[str, list[tuple[float, float]]],
        short_ref: SamplePoint | None,
        win_ref: SamplePoint | None,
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
                "last_error": self._last_error,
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


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Ember Mission Control</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #121722;
    --panel-alt: #161d2b;
    --border: #232d42;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --cyan: #22d3ee;
    --amber: #f59e0b;
    --green: #10b981;
    --purple: #a78bfa;
    --pink: #f472b6;
    --red: #ef4444;
    --blue: #60a5fa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13px;
    line-height: 1.4;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 18px;
    background: #0e131d;
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 20;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand h1 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: 0.02em; }
  .flame {
    width: 10px; height: 10px; border-radius: 50%;
    background: var(--green); box-shadow: 0 0 10px var(--green);
  }
  .flame.down { background: var(--red); box-shadow: 0 0 10px var(--red); }
  .target-pill {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px; color: var(--muted);
    background: var(--panel); border: 1px solid var(--border);
    padding: 3px 8px; border-radius: 999px;
  }
  .mode-pill {
    font-weight: 700; font-size: 11px; letter-spacing: 0.06em;
    padding: 4px 10px; border-radius: 999px; text-transform: uppercase;
    border: 1px solid var(--border);
  }
  .mode-narrow { background: rgba(34,211,238,0.14); color: var(--cyan); border-color: rgba(34,211,238,0.45); }
  .mode-wide   { background: rgba(245,158,11,0.14); color: var(--amber); border-color: rgba(245,158,11,0.45); }
  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .btn {
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    padding: 5px 10px; border-radius: 6px; cursor: pointer; font-size: 12px;
  }
  .btn:hover { border-color: var(--cyan); }
  .btn.active { background: rgba(34,211,238,0.16); border-color: var(--cyan); color: var(--cyan); }
  main { padding: 14px 18px 36px; max-width: 1700px; margin: 0 auto; }
  .banner {
    display: none; margin-bottom: 12px; padding: 10px 14px; border-radius: 8px;
    background: rgba(239,68,68,0.12); border: 1px solid rgba(239,68,68,0.4); color: #fecaca;
  }
  .banner.show { display: block; }
  .hero-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
    margin-bottom: 14px;
  }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 11px 13px; min-width: 0; overflow: hidden;
  }
  .kpi .label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi .val { font-size: 21px; font-weight: 700; margin-top: 3px; line-height: 1.2; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
  .kpi .val-note { font-size: 12px; font-weight: 600; color: var(--cyan); margin-top: 2px; font-variant-numeric: tabular-nums; }
  .kpi .sub { font-size: 11px; color: var(--muted); margin-top: 2px; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
  .charts-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 12px;
    margin-bottom: 14px;
  }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px;
  }
  .card-head {
    display: flex; justify-content: space-between; align-items: baseline; gap: 8px;
    margin-bottom: 8px;
  }
  .card-head h2 { margin: 0; font-size: 13px; font-weight: 600; color: var(--text); }
  .legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 11px; color: var(--muted); }
  .legend span { display: inline-flex; align-items: center; gap: 5px; }
  .swatch { width: 9px; height: 9px; border-radius: 2px; display: inline-block; }
  canvas.chart { width: 100%; height: 170px; display: block; }
  .detail-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 12px;
    margin-bottom: 14px;
  }
  .kv-table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
  .kv-table tr { border-bottom: 1px solid rgba(35,45,66,0.55); }
  .kv-table tr:last-child { border-bottom: none; }
  .kv-table td { padding: 5px 4px; }
  .kv-table td:last-child { text-align: right; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .bar-wrap { height: 7px; background: #1e293b; border-radius: 999px; overflow: hidden; margin-top: 6px; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, var(--cyan), var(--blue)); transition: width 0.25s; }
  .bar-fill-host { height: 100%; background: linear-gradient(90deg, var(--purple), var(--cyan)); transition: width 0.25s; }
  .explorer { margin-top: 14px; }
  .explorer input {
    width: 100%; max-width: 420px; padding: 7px 10px; border-radius: 6px;
    border: 1px solid var(--border); background: #0d121c; color: var(--text);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
  }
  .raw-list {
    margin-top: 8px; max-height: 300px; overflow: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px;
    background: #0d121c; border: 1px solid var(--border); border-radius: 8px; padding: 8px;
  }
  .raw-row { display: flex; justify-content: space-between; gap: 12px; padding: 2px 4px; border-bottom: 1px solid rgba(35,45,66,0.35); }
  .raw-row:hover { background: rgba(34,211,238,0.06); }
  .c-cyan { color: var(--cyan); }
  .c-amber { color: var(--amber); }
  .c-green { color: var(--green); }
  .c-purple { color: var(--purple); }
  .c-red { color: var(--red); }
  .c-muted { color: var(--muted); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div id="statusDot" class="flame down"></div>
    <h1>Ember Mission Control</h1>
    <span id="targetPill" class="target-pill">connecting…</span>
    <span id="modePill" class="mode-pill">—</span>
  </div>
  <div class="controls">
    <span id="metaInfo" class="c-muted" style="font-size:11px;"></span>
    <button class="btn" data-win="60">1m</button>
    <button class="btn active" data-win="300">5m</button>
    <button class="btn" data-win="900">15m</button>
    <button class="btn" data-win="1800">30m</button>
    <button class="btn" data-win="3600">1h</button>
    <button class="btn" data-win="10800">3h</button>
    <button class="btn" data-win="21600">6h</button>
    <button class="btn" data-win="43200">12h</button>
    <button class="btn" data-win="86400">24h</button>
    <button id="pauseBtn" class="btn">Pause</button>
    <button id="rawToggleBtn" class="btn">Raw Metrics</button>
  </div>
</header>

<main>
  <div id="errBanner" class="banner"></div>

  <section class="hero-grid">
    <div class="kpi"><div class="label">Decode Throughput</div><div id="kDecode" class="val c-cyan">—</div><div id="kDecodeSub" class="sub">tok/s (fleet)</div></div>
    <div class="kpi"><div class="label">Decode / Lane</div><div id="kDecodeLane" class="val c-cyan">—</div><div id="kDecodeLaneSub" class="sub">tok/s per lane</div></div>
    <div class="kpi"><div class="label">Prefill Throughput</div><div id="kPrefill" class="val c-amber">—</div><div id="kPrefillSub" class="sub">tok/s</div></div>
    <div class="kpi"><div class="label">Active / Queue</div><div id="kConc" class="val">—</div><div id="kConcSub" class="sub">lanes —</div></div>
    <div class="kpi"><div class="label">TTFT p50 / p95</div><div id="kTtft" class="val c-green">—</div><div id="kTtftSub" class="sub">p99 —</div></div>
    <div class="kpi"><div class="label">ITL p50 / p95</div><div id="kItl" class="val c-blue">—</div><div id="kItlSub" class="sub">p99 —</div></div>
    <div class="kpi"><div class="label">MTP + SA-16</div><div id="kSpec" class="val c-purple">—</div><div id="kSpecSub" class="sub">SA acc —</div></div>
    <div class="kpi"><div class="label">Shadow EPLB</div><div id="kShadow" class="val c-amber">—</div><div id="kShadowSub" class="sub">mode —</div></div>
    <div class="kpi">
      <div class="label">KV Cache (VRAM + Host)</div>
      <div id="kKv" class="val">—</div>
      <div id="kKvTok" class="val-note" style="display:none;"></div>
      <div class="bar-wrap"><div id="kKvBar" class="bar-fill" style="width:0%"></div></div>
      <div id="kKvSub" class="sub">VRAM —</div>
      <div id="kKvHostBarWrap" class="bar-wrap" style="display:none;margin-top:4px;"><div id="kKvHostBar" class="bar-fill-host" style="width:0%"></div></div>
      <div id="kKvHostSub" class="sub">Host offload —</div>
    </div>
    <div class="kpi"><div class="label">Errors / Rejects</div><div id="kErr" class="val c-green">—</div><div id="kErrSub" class="sub">requests —</div></div>
  </section>

  <section class="charts-grid">
    <div class="card">
      <div class="card-head">
        <h2>Fleet Throughput (tok/s)</h2>
        <div class="legend">
          <span><i class="swatch" style="background:#22d3ee"></i>Decode tok/s</span>
          <span><i class="swatch" style="background:#f59e0b"></i>Prefill tok/s</span>
        </div>
      </div>
      <canvas id="cThroughput" class="chart"></canvas>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>Concurrency &amp; Dual-Mode Activity</h2>
        <div class="legend">
          <span><i class="swatch" style="background:#60a5fa"></i>Active Req</span>
          <span><i class="swatch" style="background:#a78bfa"></i>Decode Lanes</span>
          <span><i class="swatch" style="background:#f472b6"></i>Queue Depth</span>
        </div>
      </div>
      <canvas id="cConc" class="chart"></canvas>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>Rolling Latency — TTFT &amp; ITL (ms)</h2>
        <div class="legend">
          <span><i class="swatch" style="background:#10b981"></i>TTFT p50</span>
          <span><i class="swatch" style="background:#f59e0b"></i>TTFT p95</span>
          <span><i class="swatch" style="background:#22d3ee"></i>ITL p50</span>
          <span><i class="swatch" style="background:#f472b6"></i>ITL p95</span>
        </div>
      </div>
      <canvas id="cLatency" class="chart"></canvas>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>Speculation &amp; Shadow EPLB (%)</h2>
        <div class="legend">
          <span><i class="swatch" style="background:#a78bfa"></i>SA-16 Accept %</span>
          <span><i class="swatch" style="background:#f59e0b"></i>Shadow Hit %</span>
          <span><i class="swatch" style="background:#10b981"></i>Shadow Elim %</span>
          <span><i class="swatch" style="background:#22d3ee"></i>Cached Prompt %</span>
        </div>
      </div>
      <canvas id="cSpecShadow" class="chart"></canvas>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>Dual-Mode Step Mix (steps/s)</h2>
        <div class="legend">
          <span><i class="swatch" style="background:#22d3ee"></i>Narrow TP</span>
          <span><i class="swatch" style="background:#f59e0b"></i>Wide DP</span>
          <span><i class="swatch" style="background:#a78bfa"></i>Hetero Co-exec</span>
        </div>
      </div>
      <canvas id="cDualMode" class="chart"></canvas>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>KV Pool Utilization (%) &amp; Step Device Time (ms)</h2>
        <div class="legend">
          <span><i class="swatch" style="background:#60a5fa"></i>KV Used %</span>
          <span><i class="swatch" style="background:#22d3ee"></i>VMM Host %</span>
          <span><i class="swatch" style="background:#f472b6"></i>Step Dev p95 (ms)</span>
          <span><i class="swatch" style="background:#10b981"></i>Coll Wait %</span>
        </div>
      </div>
      <canvas id="cKvStep" class="chart"></canvas>
    </div>
  </section>

  <section class="detail-grid">
    <div class="card">
      <div class="card-head"><h2>Dynamic Shadow EPLB</h2></div>
      <table class="kv-table" id="tShadow"></table>
    </div>
    <div class="card">
      <div class="card-head"><h2>Dual-Mode &amp; Live Rebalance</h2></div>
      <table class="kv-table" id="tDual"></table>
    </div>
    <div class="card">
      <div class="card-head"><h2>KV, BAR1 P2P Hydration &amp; Host-NUMA VMM</h2></div>
      <table class="kv-table" id="tKv"></table>
    </div>
    <div class="card">
      <div class="card-head"><h2>MTP-5, SA-16, Pipeline &amp; Engram</h2></div>
      <table class="kv-table" id="tSpec"></table>
    </div>
  </section>

  <section id="rawPanel" class="card explorer" style="display:none;">
    <div class="card-head">
      <h2>Raw Prometheus Metric Explorer</h2>
      <span id="rawCount" class="c-muted"></span>
    </div>
    <input id="rawFilter" type="text" placeholder="Filter metrics (e.g. shadow, vmm, sa_tail, p2p, kv_pool)…" />
    <div id="rawList" class="raw-list"></div>
  </section>
</main>

<script>
let windowSec = 300;
let paused = false;
let rawOpen = false;
let lastRaw = {};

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

function drawChart(canvasId, series, specs, opts = {}) {
  const canvas = document.getElementById(canvasId);
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 440;
  const h = canvas.clientHeight || 170;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const padL = 48, padR = 12, padT = 10, padB = 22;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  if (!series || series.length < 2) {
    ctx.fillStyle = "#64748b";
    ctx.font = "12px ui-monospace, monospace";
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

  // Grid lines
  ctx.strokeStyle = "rgba(51,65,85,0.45)";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#8b9bb4";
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
    ctx.fillText(lbl, 4, y + 3);
  }

  // Time axis labels
  const t0 = series[0].ts;
  const t1 = series[series.length - 1].ts;
  const span = Math.max(1, t1 - t0);
  for (let i = 0; i <= 3; i++) {
    const ts = t0 + (span * i) / 3;
    const x = padL + (pw * i) / 3;
    const dt = new Date(ts * 1000);
    const pad2 = (n) => String(n).padStart(2, "0");
    let s;
    if (span >= 43200) {
      s = `${pad2(dt.getMonth() + 1)}/${pad2(dt.getDate())} ${pad2(dt.getHours())}:${pad2(dt.getMinutes())}`;
    } else if (span >= 7200) {
      s = `${pad2(dt.getHours())}:${pad2(dt.getMinutes())}`;
    } else {
      s = dt.toTimeString().slice(0, 8);
    }
    const maxW = s.length * 6.2;
    ctx.fillText(s, Math.min(w - maxW - 4, Math.max(padL, x - maxW / 2)), h - 5);
  }

  // Lines
  for (const sp of specs) {
    ctx.strokeStyle = sp.color;
    ctx.lineWidth = sp.width || 1.8;
    ctx.beginPath();
    let started = false;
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
    }
    ctx.stroke();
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
    document.getElementById("metaInfo").textContent = `scrape ${d.scrape_ms} ms · ${d.samples_buffered} pts${spanTxt}`;

    const banner = document.getElementById("errBanner");
    if (!d.connected && d.last_error) {
      banner.textContent = `Target unreachable (${d.target}): ${d.last_error}`;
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
    errEl.className = (L.errors_total > 0 || L.queue_rejects > 0) ? "val c-red" : "val c-green";
    document.getElementById("kErrSub").textContent = L.prefix_refused_restores > 0
      ? `${fmtInt(L.requests_total)} reqs · ${fmtInt(L.http_timeouts)} to · ${fmtInt(L.prefix_refused_restores)} ref-rst`
      : `${fmtInt(L.requests_total)} reqs · ${fmtInt(L.http_timeouts)} timeouts`;

    const S = d.series;
    drawChart("cThroughput", S, [
      { key: "decode_tps", color: "#22d3ee" },
      { key: "prefill_tps", color: "#f59e0b" },
    ], { minMax: 100 });
    drawChart("cConc", S, [
      { key: "active_requests", color: "#60a5fa" },
      { key: "active_lanes", color: "#a78bfa" },
      { key: "queue_depth", color: "#f472b6" },
    ], { minMax: 4 });
    drawChart("cLatency", S, [
      { key: "ttft_p50_ms", color: "#10b981" },
      { key: "ttft_p95_ms", color: "#f59e0b" },
      { key: "itl_p50_ms", color: "#22d3ee" },
      { key: "itl_p95_ms", color: "#f472b6" },
    ], { minMax: 20 });
    drawChart("cSpecShadow", S, [
      { key: "sa_accept_pct", color: "#a78bfa" },
      { key: "shadow_hit_pct", color: "#f59e0b" },
      { key: "shadow_elim_pct", color: "#10b981" },
      { key: "cached_share_pct", color: "#22d3ee" },
    ], { fixedMax: 100 });
    drawChart("cDualMode", S, [
      { key: "narrow_steps_s", color: "#22d3ee" },
      { key: "wide_steps_s", color: "#f59e0b" },
      { key: "hetero_steps_s", color: "#a78bfa" },
    ], { minMax: 5 });
    drawChart("cKvStep", S, [
      { key: "kv_used_pct", color: "#60a5fa" },
      { key: "vmm_host_used_pct", color: "#22d3ee" },
      { key: "step_dev_p95_ms", color: "#f472b6" },
      { key: "coll_wait_share_pct", color: "#10b981" },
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

refresh();
setInterval(refresh, 1000);
</script>
</body>
</html>
"""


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
        "--hide-target",
        action="store_true",
        help="Hide the target URL pill in the Mission Control header.",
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
        hide_target=args.hide_target,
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
