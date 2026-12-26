#!/usr/bin/env python3
"""Record and summarize high-resolution Ember serving telemetry traces.

Zero-dependency (Python 3.10+ stdlib) companion to `ember_live.py` that lets
any benchmark harness, operator, or agent cell capture a full run's Prometheus
`/metrics`, `/health`, optional `nvidia-smi` GPU telemetry, and optional host
`/proc/meminfo` snapshots to gzipped NDJSON (`trace.jsonl.gz`), then produce a
reproducible Markdown + JSON + CSV summary receipt (exact start-to-end counter
deltas, whole-run histogram quantiles, Shadow EPLB, Host-NUMA VMM, L3 HostTier,
Dual-Mode, Speculation, Engram, and GPU power/thermal envelopes).

Subcommands:
  record     Poll a live Ember server at fixed intervals into `<out>.jsonl.gz`
             (plus automatic `<out>.summary.md`, `.summary.json`, `.csv` on exit).
  summarize  Summarize an existing `.jsonl`/`.jsonl.gz` trace OR a directory of
             raw `/metrics` scrape files (e.g. `metrics-*.prom` / `metrics-*.txt`).
  compare    Render a side-by-side Markdown diff of two `summary.json` receipts.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

# Import ember_live's battle-tested Prometheus & histogram parsers cleanly.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ember_live  # noqa: E402

HISTO_NAMES = (
    "ember_time_to_first_token_seconds",
    "ember_inter_token_seconds",
    "ember_step_device_seconds",
    "ember_engram_gather_seconds",
)

COUNTER_NAMES = (
    "ember_requests_total",
    "ember_errors_total",
    "ember_http_timeouts_total",
    "ember_queue_rejections_total",
    "ember_prompt_tokens_total",
    "ember_cached_tokens_total",
    "ember_prefill_tokens_total",
    "ember_decode_tokens_total",
    "ember_completion_tokens_total",
    "ember_prefix_hits_total",
    "ember_prefix_misses_total",
    "ember_prefix_refusals_total",
    "ember_prefix_guard_rejects_total",
    "ember_continuations_delta_tokens_saved_total",
    "ember_continuations_evictions_total",
    "ember_continuations_budget_rejects_total",
    "ember_keep_alive_reused_total",
    "ember_keep_alive_connections_closed_total",
    "ember_dual_mode_steps_total",
    "ember_dual_mode_transitions_total",
    "ember_planner_launch_tokens_total",
    "ember_planner_launch_packed_rows_total",
    "ember_sa_tail_accepted_tokens_total",
    "ember_sa_tail_draft_tokens_total",
    "ember_sa_tail_triggered_lanes_total",
    "ember_shadow_hit_tokens_total",
    "ember_shadow_remote_routed_tokens_total",
    "ember_shadow_native_local_tokens_total",
    "ember_shadow_routed_tokens_total",
    "ember_shadow_eliminated_remote_sends_total",
    "ember_shadow_baseline_remote_sends_total",
    "ember_shadow_actual_remote_sends_total",
    "ember_shadow_refresh_epochs_total",
    "ember_shadow_refresh_elapsed_seconds_total",
    "ember_shadow_swaps_applied_total",
    "ember_shadow_swap_p2p_bytes_total",
    "ember_vmm_tier_demoted_pages_total",
    "ember_vmm_tier_promoted_pages_total",
    "ember_vmm_tier_demoted_pcie_bytes_total",
    "ember_vmm_tier_promoted_pcie_bytes_total",
    "ember_vmm_tier_gddr7_d2d_bytes_total",
    "ember_vmm_tier_async_migrations_total",
    "ember_vmm_tier_migration_failures_total",
    "ember_host_tier_parks_total",
    "ember_host_tier_parked_bytes_total",
    "ember_host_tier_restores_total",
    "ember_host_tier_restored_bytes_total",
    "ember_host_tier_evictions_total",
    "ember_host_tier_headroom_declines_total",
    "ember_host_tier_headroom_trims_total",
    "ember_wide_peer_hydration_attempts_total",
    "ember_wide_peer_hydration_hits_total",
    "ember_wide_peer_hydration_bytes_total",
    "ember_wide_peer_hydration_recompute_avoided_tokens_total",
    "ember_wide_rebalance_migrations_total",
    "ember_wide_rebalance_aborts_total",
    "ember_wide_rebalance_p2p_bytes_total",
    "ember_wide_rebalance_dedup_saved_p2p_bytes_total",
    "ember_engram_gather_major_faults_total",
)

GAUGE_NAMES = (
    "ember_active_requests",
    "ember_active_decode_lanes",
    "ember_decode_lanes",
    "ember_admission_queue_depth",
    "ember_queued_prefill_lanes",
    "ember_connections_active",
    "ember_live_decode_tokens_per_second",
    "ember_live_prefill_tokens_per_second",
    "ember_dual_mode_narrow_active",
    "ember_planner_tokens_per_spec_launch",
    "ember_planner_tokens_per_packed_row",
    "ember_step_collective_wait_share",
    "ember_step_stall_us",
    "ember_kv_pool_used_pages",
    "ember_kv_pool_capacity_pages",
    "ember_vmm_tier_vram_used_pages",
    "ember_vmm_tier_vram_capacity_pages",
    "ember_vmm_tier_host_used_pages",
    "ember_vmm_tier_host_capacity_pages",
    "ember_host_tier_bytes",
    "ember_host_tier_bound_bytes",
    "ember_host_tier_records",
    "ember_snapshot_overflow_rows",
    "ember_snapshot_overflow_host_rows",
    "ember_anchors_active",
    "ember_continuations_stored_count",
    "ember_continuations_stored_bytes",
    "ember_shadow_populated_slots",
    "ember_shadow_total_slots",
    "ember_shadow_remote_deflected_bps",
    "ember_shadow_wire_sends_eliminated_bps",
    "ember_shadow_oracle_elastic_k4_bps",
    "ember_shadow_oracle_topk_remote_deflected_bps",
    "ember_shadow_swap_p2p_mib_per_second",
    "ember_engram_resident_fraction",
    "ember_engram_resident_locked_bytes",
)


def _http_get(url: str, timeout: float, api_key: str | None = None) -> tuple[str, float]:
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers)
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    return body, (time.monotonic() - t0) * 1000.0


_NVML_UNSET = object()
_NVML_CACHED_MODULE: Any = _NVML_UNSET


def _opt_float(text: str) -> float | None:
    tok = text.strip()
    if not tok or tok.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]"}:
        return None
    try:
        val = float(tok)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _nvml_module() -> Any:
    global _NVML_CACHED_MODULE
    if _NVML_CACHED_MODULE is not _NVML_UNSET:
        return _NVML_CACHED_MODULE
    for name in ("pynvml", "nvml"):
        try:
            mod = __import__(name)
            mod.nvmlInit()
            _NVML_CACHED_MODULE = mod
            return mod
        except Exception:
            continue
    _NVML_CACHED_MODULE = None
    return None


def _nvml_handle(module: Any, row: dict[str, Any]) -> Any:
    uuid = row.get("uuid")
    if uuid:
        for arg in (str(uuid).encode("utf-8"), str(uuid)):
            try:
                return module.nvmlDeviceGetHandleByUUID(arg)
            except Exception:
                continue
    return module.nvmlDeviceGetHandleByIndex(int(row["index"]))


def _nvml_int(module: Any, names: tuple[str, ...], handle: Any) -> int | None:
    for name in names:
        fn = getattr(module, name, None)
        if fn is None:
            continue
        try:
            return int(fn(handle))
        except Exception:
            continue
    return None


def _attach_nvml_vf_offsets(rows: list[dict[str, Any]], nvml_module: Any | None = None) -> None:
    if not rows:
        return
    if nvml_module is not None:
        mod = nvml_module
        try:
            mod.nvmlInit()
        except Exception:
            return
    else:
        mod = _nvml_module()
        if mod is None:
            return
    for row in rows:
        try:
            handle = _nvml_handle(mod, row)
        except Exception:
            continue
        gpc = _nvml_int(mod, ("nvmlDeviceGetGpcClkVfOffset", "nvmlDeviceGetGpcClkVfOffset_v2"), handle)
        mem = _nvml_int(mod, ("nvmlDeviceGetMemClkVfOffset", "nvmlDeviceGetMemClkVfOffset_v2"), handle)
        if gpc is not None:
            row["gpc_clock_offset_mhz"] = gpc
        if mem is not None:
            row["mem_clock_offset_mhz"] = mem


def _sample_nvidia_smi(
    gpu_indices: str | None = None,
    *,
    nvml_module: Any | None = None,
) -> list[dict[str, Any]] | None:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,power.draw,power.limit,temperature.gpu,utilization.gpu,"
        "utilization.memory,memory.used,clocks.current.sm,clocks.current.memory,"
        "clocks.max.sm,clocks.max.memory",
        "--format=csv,noheader,nounits",
    ]
    if gpu_indices:
        cmd.extend(["-i", gpu_indices])
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=3.0)
    except Exception:
        return None
    rows: list[dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 12:
            try:
                row: dict[str, Any] = {
                    "index": float(parts[0]),
                    "power_w": float(parts[2]),
                    "temp_c": float(parts[4]),
                    "gpu_util_pct": float(parts[5]),
                    "mem_util_pct": float(parts[6]),
                    "mem_used_mib": float(parts[7]),
                    "sm_mhz": float(parts[8]),
                }
            except ValueError:
                continue
            if parts[1] and parts[1].upper() not in {"N/A", "[N/A]", "[NOT SUPPORTED]"}:
                row["uuid"] = parts[1]
            for key, raw in (
                ("power_limit_w", parts[3]),
                ("mem_mhz", parts[9]),
                ("max_sm_mhz", parts[10]),
                ("max_mem_mhz", parts[11]),
            ):
                val = _opt_float(raw)
                if val is not None:
                    row[key] = val
            rows.append(row)
        elif len(parts) >= 7:
            try:
                rows.append(
                    {
                        "index": float(parts[0]),
                        "power_w": float(parts[1]),
                        "temp_c": float(parts[2]),
                        "gpu_util_pct": float(parts[3]),
                        "mem_util_pct": float(parts[4]),
                        "mem_used_mib": float(parts[5]),
                        "sm_mhz": float(parts[6]),
                    }
                )
            except ValueError:
                continue
    if not rows:
        return None
    _attach_nvml_vf_offsets(rows, nvml_module=nvml_module)
    return rows


def _sample_meminfo() -> dict[str, int] | None:
    path = Path("/proc/meminfo")
    if not path.exists():
        return None
    wanted = {"MemTotal", "MemFree", "MemAvailable", "Buffers", "Cached", "SwapTotal", "SwapFree"}
    out: dict[str, int] = {}
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            key, _, rest = line.partition(":")
            if key in wanted:
                tok = rest.strip().split()[0]
                out[key] = int(tok) * 1024
    except Exception:
        return None
    return out or None


def _gpus_from_prometheus(
    parsed: dict[str, list[tuple[dict[str, str], float]]],
) -> list[dict[str, Any]]:
    """Convert native `/metrics` `ember_gpu_*` gauges into trace GPU rows."""
    extracted = ember_live.MetricsCollector._extract_gpus(parsed)
    rows: list[dict[str, Any]] = []
    for card in extracted:
        gpu_id = card.get("gpu")
        row: dict[str, Any] = {
            "index": float(gpu_id) if isinstance(gpu_id, (int, float)) else gpu_id,
        }
        if card.get("rank") is not None:
            row["rank"] = card["rank"]
        if card.get("name"):
            row["name"] = card["name"]
        for src_key, dst_key, scale in (
            ("power_w", "power_w", 1.0),
            ("power_limit_w", "power_limit_w", 1.0),
            ("temp_c", "temp_c", 1.0),
            ("gpu_util_pct", "gpu_util_pct", 1.0),
            ("mem_util_pct", "mem_util_pct", 1.0),
            ("mem_used_gib", "mem_used_mib", 1024.0),
            ("mem_total_gib", "mem_total_mib", 1024.0),
            ("sm_mhz", "sm_mhz", 1.0),
            ("mem_mhz", "mem_mhz", 1.0),
            ("sm_max_mhz", "max_sm_mhz", 1.0),
            ("mem_max_mhz", "max_mem_mhz", 1.0),
        ):
            val = card.get(src_key)
            if val is not None:
                scaled = float(val) * scale
                row[dst_key] = round(scaled, 2) if scale != 1.0 else scaled
        for src_key, dst_key in (
            ("gpc_vf_offset_mhz", "gpc_clock_offset_mhz"),
            ("mem_vf_offset_mhz", "mem_clock_offset_mhz"),
        ):
            val = card.get(src_key)
            if val is not None:
                row[dst_key] = int(val)
        rows.append(row)
    return rows


def _extract_compact_snapshot(
    ts: float,
    metrics_text: str,
    health_obj: dict[str, Any] | None,
    collector: ember_live.MetricsCollector,
    scrape_ms: float = 0.0,
    gpus: list[dict[str, Any]] | None = None,
    meminfo: dict[str, int] | None = None,
) -> dict[str, Any]:
    parsed = ember_live.parse_prometheus_text(metrics_text)
    point = collector.ingest(ts, metrics_text, health_obj=health_obj, scrape_ms=scrape_ms)

    counters: dict[str, float] = {}
    for name in COUNTER_NAMES:
        val = ember_live.sum_metric(parsed, name)
        if val is not None:
            counters[name] = val

    gauges: dict[str, float] = {}
    for name in GAUGE_NAMES:
        val = ember_live.sum_metric(parsed, name)
        if val is not None:
            gauges[name] = val

    # Labelled breakdowns that matter for whole-run attribution.
    labelled = {
        "dual_mode_steps": ember_live.breakdown_by_label(parsed, "ember_dual_mode_steps_total", "mode"),
        "dual_mode_transitions": ember_live.breakdown_by_label(
            parsed, "ember_dual_mode_transitions_total", "direction"
        ),
        "errors_by_kind": ember_live.breakdown_by_label(parsed, "ember_errors_total", "kind"),
        "requests_by_status": ember_live.breakdown_by_label(parsed, "ember_requests_total", "status"),
    }

    histos: dict[str, list[list[float]]] = {}
    for hname in HISTO_NAMES:
        h = ember_live.extract_histogram(parsed, hname)
        if h:
            histos[hname] = [[float(le), float(cnt)] for le, cnt in h]

    record: dict[str, Any] = {
        "ts": round(ts, 3),
        "iso": dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scrape_ms": round(scrape_ms, 2),
        "point": point,
        "counters": counters,
        "gauges": gauges,
        "labelled": labelled,
        "histograms": histos,
    }
    if health_obj is not None:
        record["health_status"] = health_obj.get("status")
        record["health_state"] = health_obj.get("state")
    resolved_gpus = gpus if gpus else _gpus_from_prometheus(parsed)
    if resolved_gpus:
        record["gpus"] = resolved_gpus
    if meminfo:
        record["meminfo"] = meminfo
    return record


def _open_jsonl_writer(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        return gzip.open(path, "wt", encoding="utf-8", compresslevel=5)
    return path.open("w", encoding="utf-8")


def _stream_jsonl_records(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _iter_jsonl_records(path: Path) -> list[dict[str, Any]]:
    return list(_stream_jsonl_records(path))


_TS_RE = re.compile(r"(\d{10}(?:\.\d+)?|\d{8}[T_-]\d{6})")


def _guess_ts_from_path(p: Path, fallback_idx: int) -> float:
    m = _TS_RE.search(p.name)
    if m:
        raw = m.group(1)
        if raw.isdigit() and len(raw) == 10:
            return float(raw)
        if "." in raw:
            return float(raw)
        digits = re.sub(r"\D", "", raw)
        if len(digits) == 14:
            try:
                d = dt.datetime.strptime(digits, "%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)
                return d.timestamp()
            except ValueError:
                pass
    try:
        return p.stat().st_mtime
    except OSError:
        return float(fallback_idx * 10)


def load_raw_scrape_dir(directory: Path) -> list[dict[str, Any]]:
    """Ingest a directory of raw Prometheus `/metrics` scrape files."""
    candidates = sorted(
        [
            p
            for p in directory.iterdir()
            if p.is_file()
            and (
                p.suffix in (".prom", ".txt", ".metrics")
                or p.name.startswith("metrics")
            )
            and not p.name.endswith((".json", ".md", ".csv", ".gz"))
        ],
        key=lambda p: (_guess_ts_from_path(p, 0), p.name),
    )
    collector = ember_live.MetricsCollector("offline://dir", interval_s=10.0, max_samples=max(len(candidates) + 4, 64))
    records: list[dict[str, Any]] = []
    for idx, fp in enumerate(candidates):
        ts = _guess_ts_from_path(fp, idx)
        text = fp.read_text(encoding="utf-8", errors="replace")
        if "ember_" not in text:
            continue
        records.append(_extract_compact_snapshot(ts, text, None, collector))
    return records


def _series_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"avg": None, "p50": None, "p95": None, "max": None}
    s = sorted(values)
    n = len(s)
    return {
        "avg": round(sum(s) / n, 3),
        "p50": round(s[int(0.50 * (n - 1))], 3),
        "p95": round(s[int(0.95 * (n - 1))], 3),
        "max": round(s[-1], 3),
    }


def _pct(num: float, den: float) -> float:
    val = ember_live.safe_ratio_pct(num, den)
    return 0.0 if val is None else round(val, 2)


class _BoundedSeriesStats:
    """Exact running avg/max plus deterministic Algorithm-R bounded quantile reservoir."""

    def __init__(self, cap: int = 8192) -> None:
        self._cap = max(64, cap)
        self._count = 0
        self._total = 0.0
        self._max: float | None = None
        self._sample: list[float] = []
        self._rng = random.Random(0x5EED1234)

    def add(self, val: float) -> None:
        self._count += 1
        self._total += val
        self._max = val if self._max is None else max(self._max, val)
        if len(self._sample) < self._cap:
            self._sample.append(val)
        else:
            # Deterministic Algorithm R keeps memory strictly bounded while
            # giving every sample in the stream uniform inclusion probability.
            idx = self._rng.randrange(self._count)
            if idx < self._cap:
                self._sample[idx] = val

    def finalize(self) -> dict[str, float | None]:
        if self._count == 0:
            return {"avg": None, "p50": None, "p95": None, "max": None}
        s = sorted(self._sample)
        n = len(s)
        return {
            "avg": round(self._total / self._count, 3),
            "p50": round(s[int(0.50 * (n - 1))], 3),
            "p95": round(s[int(0.95 * (n - 1))], 3),
            "max": round(self._max, 3) if self._max is not None else None,
        }


class StreamingSummaryAccumulator:
    """Bounded-memory single-pass accumulator for long-running trace recordings."""

    _LABELLED_GROUPS = (
        "requests_by_status",
        "errors_by_kind",
        "dual_mode_steps",
        "dual_mode_transitions",
    )

    def __init__(self) -> None:
        self.count = 0
        self.first_ts: float | None = None
        self.last_ts: float | None = None
        self.first_iso: str | None = None
        self.last_iso: str | None = None
        self.out_of_order = False
        self._counter_prev: dict[str, float] = {}
        self._counter_delta: dict[str, float] = {}
        self._labelled_prev: dict[str, dict[str, float]] = {g: {} for g in self._LABELLED_GROUPS}
        self._labelled_delta: dict[str, dict[str, float]] = {g: {} for g in self._LABELLED_GROUPS}
        self._histo_first: dict[str, list[tuple[float, float]]] = {}
        self._histo_last: dict[str, list[tuple[float, float]]] = {}
        self._last_gauges: dict[str, float] = {}

        self._dec_tps = _BoundedSeriesStats()
        self._pre_tps = _BoundedSeriesStats()
        self._stall_us = _BoundedSeriesStats()
        self._gpu_power_w = _BoundedSeriesStats()
        self._gpu_temp_c = _BoundedSeriesStats()
        self._gpu_util = _BoundedSeriesStats()
        self._gpu_sm_mhz = _BoundedSeriesStats()
        self._gpu_mem_mhz = _BoundedSeriesStats()
        self._gpu_power_limits_w: set[float] = set()
        self._gpu_max_sm_mhz: float | None = None
        self._gpu_max_mem_mhz: float | None = None
        self._gpu_gpc_offsets_mhz: set[int] = set()
        self._gpu_mem_offsets_mhz: set[int] = set()
        self._gpu_samples_seen: int = 0
        self._gpu_samples_both_offsets_zero: int = 0
        self._gpu_any_nonzero_offset: bool = False
        self._active_peak: float | None = None
        self._queue_peak: float | None = None
        self._vram_peak: float | None = None
        self._host_peak: float | None = None
        self._mem_avail_min_gib: float | None = None

    def add(self, rec: dict[str, Any]) -> None:
        self.count += 1
        ts = float(rec["ts"])
        if self.first_ts is None:
            self.first_ts = ts
            self.first_iso = rec.get("iso")
        elif self.last_ts is not None and ts < self.last_ts:
            self.out_of_order = True
        self.last_ts = ts
        self.last_iso = rec.get("iso")

        counters = rec.get("counters") or {}
        for key, val in counters.items():
            if val is None:
                continue
            fv = float(val)
            prev = self._counter_prev.get(key)
            if prev is not None:
                self._counter_delta[key] = self._counter_delta.get(key, 0.0) + ember_live.safe_delta(fv, prev)
            self._counter_prev[key] = fv

        labelled = rec.get("labelled") or {}
        for group in self._LABELLED_GROUPS:
            gmap = labelled.get(group) or {}
            prev_map = self._labelled_prev[group]
            delta_map = self._labelled_delta[group]
            for k, val in gmap.items():
                if val is None:
                    continue
                fv = float(val)
                prev = prev_map.get(k)
                if prev is not None:
                    delta_map[k] = delta_map.get(k, 0.0) + ember_live.safe_delta(fv, prev)
                else:
                    delta_map.setdefault(k, 0.0)
                prev_map[k] = fv

        histos = rec.get("histograms") or {}
        for hname in HISTO_NAMES:
            h = histos.get(hname)
            if h:
                tuples = [(float(b[0]), float(b[1])) for b in h]
                if hname not in self._histo_first:
                    self._histo_first[hname] = tuples
                self._histo_last[hname] = tuples

        pt = rec.get("point") or {}
        g = rec.get("gauges") or {}
        self._last_gauges = dict(g)
        if pt.get("decode_tps") is not None:
            self._dec_tps.add(float(pt["decode_tps"]))
        if pt.get("prefill_tps") is not None:
            self._pre_tps.add(float(pt["prefill_tps"]))
        if g.get("ember_active_requests") is not None:
            v = float(g["ember_active_requests"])
            self._active_peak = v if self._active_peak is None else max(self._active_peak, v)
        if g.get("ember_admission_queue_depth") is not None:
            v = float(g["ember_admission_queue_depth"])
            self._queue_peak = v if self._queue_peak is None else max(self._queue_peak, v)
        vram_val = g.get("ember_vmm_tier_vram_used_pages")
        if vram_val is None:
            vram_val = g.get("ember_kv_pool_used_pages")
        if vram_val is not None:
            v = float(vram_val)
            self._vram_peak = v if self._vram_peak is None else max(self._vram_peak, v)
        if g.get("ember_vmm_tier_host_used_pages") is not None:
            v = float(g["ember_vmm_tier_host_used_pages"])
            self._host_peak = v if self._host_peak is None else max(self._host_peak, v)
        if g.get("ember_step_stall_us") is not None:
            self._stall_us.add(float(g["ember_step_stall_us"]))
        for gpu in rec.get("gpus") or []:
            self._gpu_samples_seen += 1
            if gpu.get("power_w") is not None:
                self._gpu_power_w.add(float(gpu["power_w"]))
            if gpu.get("temp_c") is not None:
                self._gpu_temp_c.add(float(gpu["temp_c"]))
            if gpu.get("gpu_util_pct") is not None:
                self._gpu_util.add(float(gpu["gpu_util_pct"]))
            if gpu.get("sm_mhz") is not None:
                self._gpu_sm_mhz.add(float(gpu["sm_mhz"]))
            if gpu.get("mem_mhz") is not None:
                self._gpu_mem_mhz.add(float(gpu["mem_mhz"]))
            if gpu.get("power_limit_w") is not None:
                self._gpu_power_limits_w.add(round(float(gpu["power_limit_w"]), 1))
            if gpu.get("max_sm_mhz") is not None:
                v = float(gpu["max_sm_mhz"])
                self._gpu_max_sm_mhz = v if self._gpu_max_sm_mhz is None else max(self._gpu_max_sm_mhz, v)
            if gpu.get("max_mem_mhz") is not None:
                v = float(gpu["max_mem_mhz"])
                self._gpu_max_mem_mhz = v if self._gpu_max_mem_mhz is None else max(self._gpu_max_mem_mhz, v)
            gpc_raw = gpu.get("gpc_clock_offset_mhz")
            mem_raw = gpu.get("mem_clock_offset_mhz")
            gpc_val = int(gpc_raw) if gpc_raw is not None else None
            mem_val = int(mem_raw) if mem_raw is not None else None
            if gpc_val is not None:
                self._gpu_gpc_offsets_mhz.add(gpc_val)
                if gpc_val != 0:
                    self._gpu_any_nonzero_offset = True
            if mem_val is not None:
                self._gpu_mem_offsets_mhz.add(mem_val)
                if mem_val != 0:
                    self._gpu_any_nonzero_offset = True
            if gpc_val == 0 and mem_val == 0:
                self._gpu_samples_both_offsets_zero += 1
        mi = rec.get("meminfo") or {}
        if mi.get("MemAvailable"):
            avail_gib = mi["MemAvailable"] / (1024**3)
            self._mem_avail_min_gib = (
                avail_gib if self._mem_avail_min_gib is None else min(self._mem_avail_min_gib, avail_gib)
            )

    def _cd(self, key: str) -> float:
        return self._counter_delta.get(key, 0.0)

    def _ld(self, group: str) -> dict[str, float]:
        return {k: round(v, 3) for k, v in sorted(self._labelled_delta[group].items())}

    def _hq(self, hname: str) -> dict[str, float | None]:
        first = self._histo_first.get(hname)
        last = self._histo_last.get(hname)
        if not first or not last:
            return {"p50": None, "p95": None, "p99": None, "count": 0}
        first_map = dict(first)
        if last[-1][1] < first[-1][1]:
            delta = last
        else:
            delta = [(le, max(0.0, cnt - first_map.get(le, 0.0))) for le, cnt in last]
        count = delta[-1][1] if delta else 0.0
        if count <= 0.0:
            return {"p50": None, "p95": None, "p99": None, "count": 0}
        return {
            "p50": ember_live.histogram_quantile(0.50, last, first),
            "p95": ember_live.histogram_quantile(0.95, last, first),
            "p99": ember_live.histogram_quantile(0.99, last, first),
            "count": int(round(count)),
        }

    def finalize(self, label: str = "run") -> dict[str, Any]:
        if self.count == 0 or self.first_ts is None or self.last_ts is None:
            raise ValueError("No valid telemetry samples found.")
        wall_s = max(self.last_ts - self.first_ts, 0.0)
        reqs = self._cd("ember_requests_total")
        errs = self._cd("ember_errors_total")
        timeouts = self._cd("ember_http_timeouts_total")
        q_rej = self._cd("ember_queue_rejections_total")
        prompt_toks = self._cd("ember_prompt_tokens_total")
        cached_toks = self._cd("ember_cached_tokens_total")
        prefill_toks = self._cd("ember_prefill_tokens_total")
        decode_toks = self._cd("ember_decode_tokens_total")
        cont_saved = self._cd("ember_continuations_delta_tokens_saved_total")

        sh_hits = self._cd("ember_shadow_hit_tokens_total")
        sh_remote = self._cd("ember_shadow_remote_routed_tokens_total")
        sh_elim = self._cd("ember_shadow_eliminated_remote_sends_total")
        sh_base = self._cd("ember_shadow_baseline_remote_sends_total")
        sh_epochs = self._cd("ember_shadow_refresh_epochs_total")
        sh_swaps = self._cd("ember_shadow_swaps_applied_total")
        sh_p2p_bytes = self._cd("ember_shadow_swap_p2p_bytes_total")

        vmm_demoted = self._cd("ember_vmm_tier_demoted_pages_total")
        vmm_promoted = self._cd("ember_vmm_tier_promoted_pages_total")
        vmm_fails = self._cd("ember_vmm_tier_migration_failures_total")
        ht_parks = self._cd("ember_host_tier_parks_total")
        ht_parked_bytes = self._cd("ember_host_tier_parked_bytes_total")
        ht_declines = self._cd("ember_host_tier_headroom_declines_total")

        sa_acc = self._cd("ember_sa_tail_accepted_tokens_total")
        sa_draft = self._cd("ember_sa_tail_draft_tokens_total")
        spec_tokens = self._cd("ember_planner_launch_tokens_total")
        spec_rows = self._cd("ember_planner_launch_packed_rows_total")

        last_g = self._last_gauges
        return {
            "label": label,
            "start_iso": self.first_iso,
            "end_iso": self.last_iso,
            "wall_seconds": round(wall_s, 2),
            "samples": self.count,
            "requests": {
                "total": int(round(reqs)),
                "errors": int(round(errs)),
                "timeouts": int(round(timeouts)),
                "queue_rejections": int(round(q_rej)),
                "by_status": self._ld("requests_by_status"),
                "errors_by_kind": self._ld("errors_by_kind"),
                "active_peak": self._active_peak,
                "queue_peak": self._queue_peak,
                "req_per_min": round(reqs / (wall_s / 60.0), 2) if wall_s > 0 else None,
            },
            "tokens": {
                "prompt_total": int(round(prompt_toks)),
                "cached_total": int(round(cached_toks)),
                "cache_hit_pct": _pct(cached_toks, prompt_toks),
                "prefill_total": int(round(prefill_toks)),
                "decode_total": int(round(decode_toks)),
                "continuations_delta_saved": int(round(cont_saved)),
                "avg_decode_tps": round(decode_toks / wall_s, 2) if wall_s > 0 else None,
                "avg_prefill_tps": round(prefill_toks / wall_s, 2) if wall_s > 0 else None,
                "live_decode_tps": self._dec_tps.finalize(),
                "live_prefill_tps": self._pre_tps.finalize(),
            },
            "latency_seconds": {
                "ttft": self._hq("ember_time_to_first_token_seconds"),
                "itl": self._hq("ember_inter_token_seconds"),
                "step_device": self._hq("ember_step_device_seconds"),
                "engram_gather": self._hq("ember_engram_gather_seconds"),
                "step_stall_us": self._stall_us.finalize(),
            },
            "speculation": {
                "sa_accepted_tokens": int(round(sa_acc)),
                "sa_draft_tokens": int(round(sa_draft)),
                "sa_accept_pct": _pct(sa_acc, sa_draft),
                "tokens_per_packed_row": round(spec_tokens / spec_rows, 3) if spec_rows > 0 else None,
            },
            "shadow_eplb": {
                "remote_deflected_pct": _pct(sh_hits, sh_remote),
                "wire_sends_eliminated_pct": _pct(sh_elim, sh_base),
                "refresh_epochs": int(round(sh_epochs)),
                "swaps_applied": int(round(sh_swaps)),
                "swap_p2p_gib": round(sh_p2p_bytes / (1024**3), 3),
                "oracle_k4_bps_last": last_g.get("ember_shadow_oracle_elastic_k4_bps"),
                "populated_slots": last_g.get("ember_shadow_populated_slots"),
                "total_slots": last_g.get("ember_shadow_total_slots"),
            },
            "kv_and_vmm": {
                "vram_used_pages_peak": int(round(self._vram_peak)) if self._vram_peak is not None else None,
                "vram_capacity_pages": last_g.get("ember_vmm_tier_vram_capacity_pages")
                or last_g.get("ember_kv_pool_capacity_pages"),
                "host_vmm_used_pages_peak": int(round(self._host_peak)) if self._host_peak is not None else None,
                "host_vmm_capacity_pages": last_g.get("ember_vmm_tier_host_capacity_pages"),
                "vmm_demoted_pages": int(round(vmm_demoted)),
                "vmm_promoted_pages": int(round(vmm_promoted)),
                "vmm_migration_failures": int(round(vmm_fails)),
                "host_tier_parks": int(round(ht_parks)),
                "host_tier_parked_bytes": int(round(ht_parked_bytes)),
                "host_tier_headroom_declines": int(round(ht_declines)),
            },
            "dual_mode": {
                "steps_by_mode": self._ld("dual_mode_steps"),
                "transitions": self._ld("dual_mode_transitions"),
            },
            "hardware": {
                "gpu_power_w": self._gpu_power_w.finalize(),
                "gpu_power_limit_w": sorted(self._gpu_power_limits_w),
                "gpu_temp_c": self._gpu_temp_c.finalize(),
                "gpu_util_pct": self._gpu_util.finalize(),
                "gpu_sm_mhz": self._gpu_sm_mhz.finalize(),
                "gpu_mem_mhz": self._gpu_mem_mhz.finalize(),
                "gpu_max_sm_mhz": self._gpu_max_sm_mhz,
                "gpu_max_mem_mhz": self._gpu_max_mem_mhz,
                "gpu_gpc_clock_offset_mhz": sorted(self._gpu_gpc_offsets_mhz),
                "gpu_mem_clock_offset_mhz": sorted(self._gpu_mem_offsets_mhz),
                "gpu_clocks_overclocked": (
                    True
                    if self._gpu_any_nonzero_offset
                    else (
                        False
                        if self._gpu_samples_seen > 0
                        and self._gpu_samples_both_offsets_zero == self._gpu_samples_seen
                        else None
                    )
                ),
                "host_mem_avail_gib_min": round(self._mem_avail_min_gib, 2)
                if self._mem_avail_min_gib is not None
                else None,
            },
        }


def summarize_records(records: Iterable[dict[str, Any]], label: str = "run") -> dict[str, Any]:
    if isinstance(records, list):
        ordered: Iterable[dict[str, Any]] = sorted(records, key=lambda r: float(r["ts"]))
    else:
        ordered = records
    acc = StreamingSummaryAccumulator()
    for rec in ordered:
        acc.add(rec)
    return acc.finalize(label=label)


def summarize_jsonl_file(path: Path, label: str = "run") -> dict[str, Any]:
    """Stream-summarize a .jsonl[.gz] file; falls back to sorted pass only if out-of-order."""
    acc = StreamingSummaryAccumulator()
    for rec in _stream_jsonl_records(path):
        acc.add(rec)
    if acc.out_of_order:
        return summarize_records(_iter_jsonl_records(path), label=label)
    return acc.finalize(label=label)


def _fmt_opt(val: Any, suffix: str = "", digits: int = 2) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, int):
        return f"{val:,}{suffix}"
    if isinstance(val, float):
        return f"{val:,.{digits}f}{suffix}"
    return f"{val}{suffix}"


def _fmt_signed_offsets(vals: list[int]) -> str:
    if not vals:
        return "n/a"
    return ",".join(f"+{v}" if v > 0 else str(v) for v in vals)


def _fmt_power_limits(vals: list[float]) -> str:
    if not vals:
        return "n/a"
    parts = [f"{int(v)}" if float(v).is_integer() else f"{v:.1f}" for v in vals]
    return " / ".join(parts) + " W"


def _fmt_vf_offset_status(hw: dict[str, Any]) -> str:
    gpc_off = hw.get("gpu_gpc_clock_offset_mhz") or []
    mem_off = hw.get("gpu_mem_clock_offset_mhz") or []
    oc = hw.get("gpu_clocks_overclocked")
    if oc is True:
        return f"{_fmt_signed_offsets(gpc_off)} / {_fmt_signed_offsets(mem_off)} MHz (OC)"
    if oc is False:
        return f"{_fmt_signed_offsets(gpc_off)} / {_fmt_signed_offsets(mem_off)} MHz (stock)"
    if gpc_off or mem_off:
        return f"{_fmt_signed_offsets(gpc_off)} / {_fmt_signed_offsets(mem_off)} MHz (VF partial)"
    return "VF off n/a"


def _render_gpu_clock_truth_row(hw: dict[str, Any]) -> str | None:
    limits = hw.get("gpu_power_limit_w") or []
    sm_max = (hw.get("gpu_sm_mhz") or {}).get("max")
    mem_max = (hw.get("gpu_mem_mhz") or {}).get("max")
    max_sm = hw.get("gpu_max_sm_mhz")
    max_mem = hw.get("gpu_max_mem_mhz")
    gpc_off = hw.get("gpu_gpc_clock_offset_mhz") or []
    mem_off = hw.get("gpu_mem_clock_offset_mhz") or []
    oc = hw.get("gpu_clocks_overclocked")
    if (
        not limits
        and mem_max is None
        and max_sm is None
        and max_mem is None
        and not gpc_off
        and not mem_off
    ):
        return None
    clocks = f"{_fmt_opt(sm_max, '', 0)} / {_fmt_opt(mem_max, '', 0)} MHz"
    if max_sm is not None or max_mem is not None:
        clocks += f" (max {_fmt_opt(max_sm, '', 0)} / {_fmt_opt(max_mem, '', 0)})"
    vf_text = _fmt_vf_offset_status(hw)
    vf = f"**`{vf_text}`**" if oc is True else f"`{vf_text}`"
    return f"| **GPU Limits & Clocks (`limit` / `SM` / `Mem` / `VF off`)** | `{_fmt_power_limits(limits)}` · `{clocks}` · {vf} |"


def render_markdown(s: dict[str, Any]) -> str:
    req = s["requests"]
    tok = s["tokens"]
    lat = s["latency_seconds"]
    sh = s["shadow_eplb"]
    kv = s["kv_and_vmm"]
    hw = s["hardware"]

    ttft_p50 = None if lat["ttft"]["p50"] is None else lat["ttft"]["p50"] * 1000.0
    ttft_p95 = None if lat["ttft"]["p95"] is None else lat["ttft"]["p95"] * 1000.0
    itl_p50 = None if lat["itl"]["p50"] is None else lat["itl"]["p50"] * 1000.0
    itl_p95 = None if lat["itl"]["p95"] is None else lat["itl"]["p95"] * 1000.0

    lines = [
        f"# Ember Telemetry Trace Summary — `{s['label']}`",
        "",
        f"- **Window:** `{s['start_iso']}` → `{s['end_iso']}` (`{s['wall_seconds']:.1f} s` = `{s['wall_seconds']/60.0:.1f} min`, `{s['samples']}` samples)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| **Requests (`errors` / `timeouts` / `q_rej`)** | `{req['total']:,}` (`{req['errors']}` / `{req['timeouts']}` / `{req['queue_rejections']}`) |",
        f"| **Peak Active Requests / Queue Depth** | `{_fmt_opt(req['active_peak'], digits=0)}` / `{_fmt_opt(req['queue_peak'], digits=0)}` |",
        f"| **Prompt Tokens / Cached (`Cache Hit %`)** | `{tok['prompt_total']:,}` / `{tok['cached_total']:,}` (**`{tok['cache_hit_pct']:.2f}%`**) |",
        f"| **Decode Tokens (Avg / Peak Live tok/s)** | `{tok['decode_total']:,}` (**`{_fmt_opt(tok['avg_decode_tps'])}`** / **`{_fmt_opt(tok['live_decode_tps']['max'])}`** tok/s) |",
        f"| **Prefill Tokens (Avg / Peak Live tok/s)** | `{tok['prefill_total']:,}` (`{_fmt_opt(tok['avg_prefill_tps'])}` / `{_fmt_opt(tok['live_prefill_tps']['max'])}` tok/s) |",
        f"| **Whole-Run TTFT (`p50` / `p95`)** | `{_fmt_opt(ttft_p50, ' ms', 1)}` / `{_fmt_opt(ttft_p95, ' ms', 1)}` |",
        f"| **Whole-Run ITL (`p50` / `p95`)** | `{_fmt_opt(itl_p50, ' ms', 2)}` / `{_fmt_opt(itl_p95, ' ms', 2)}` |",
        f"| **Live Shadow EPLB (`deflected` / `wire elim`)** | **`{sh['remote_deflected_pct']:.2f}%`** / **`{sh['wire_sends_eliminated_pct']:.2f}%`** (`{sh['refresh_epochs']}` epochs, `{sh['swaps_applied']:,}` swaps, `{sh['swap_p2p_gib']:.2f} GiB`) |",
        f"| **Two-Tier KV (`VRAM peak` / `Host VMM peak`)** | `{_fmt_opt(kv['vram_used_pages_peak'], ' pg')}` / `{_fmt_opt(kv['host_vmm_used_pages_peak'], ' pg')}` |",
        f"| **VMM Migrations (`demoted` / `promoted` / `fails`)** | `{kv['vmm_demoted_pages']:,}` / `{kv['vmm_promoted_pages']:,}` / **`{kv['vmm_migration_failures']}`** |",
        f"| **L3 HostTier (`parks` / `bytes` / `headroom declines`)** | `{kv['host_tier_parks']:,}` / `{kv['host_tier_parked_bytes']:,} B` / `{kv['host_tier_headroom_declines']:,}` |",
        f"| **GPU Power (`avg` / `max` W) & Temp (`max` °C)** | `{_fmt_opt(hw['gpu_power_w']['avg'], ' W', 1)}` / `{_fmt_opt(hw['gpu_power_w']['max'], ' W', 1)}` · `{_fmt_opt(hw['gpu_temp_c']['max'], ' °C', 1)}` |",
    ]
    clock_row = _render_gpu_clock_truth_row(hw)
    if clock_row is not None:
        lines.append(clock_row)
    lines.append("")
    return "\n".join(lines)


def write_timeseries_csv(records: Iterable[dict[str, Any]], csv_path: Path) -> None:
    cols = [
        "ts",
        "iso",
        "active_requests",
        "queue_depth",
        "decode_tps",
        "prefill_tps",
        "cache_hit_pct",
        "ttft_p50_ms",
        "ttft_p95_ms",
        "vram_kv_pages",
        "host_vmm_pages",
        "shadow_deflected_bps",
        "shadow_wire_elim_bps",
        "gpu_power_avg_w",
        "gpu_temp_max_c",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for rec in records:
            pt = rec.get("point") or {}
            g = rec.get("gauges") or {}
            gpus = rec.get("gpus") or []
            p_vals = [float(x["power_w"]) for x in gpus if x.get("power_w") is not None]
            t_vals = [float(x["temp_c"]) for x in gpus if x.get("temp_c") is not None]
            p_avg = round(sum(p_vals) / len(p_vals), 1) if p_vals else ""
            t_max = round(max(t_vals), 1) if t_vals else ""
            cache_pct = pt.get("cached_share_pct")
            if cache_pct is None:
                cache_pct = pt.get("cached_prompt_pct", "")
            w.writerow(
                [
                    rec["ts"],
                    rec.get("iso", ""),
                    g.get("ember_active_requests", ""),
                    g.get("ember_admission_queue_depth", ""),
                    pt.get("decode_tps", ""),
                    pt.get("prefill_tps", ""),
                    cache_pct,
                    pt.get("ttft_p50_ms", ""),
                    pt.get("ttft_p95_ms", ""),
                    g.get("ember_vmm_tier_vram_used_pages", g.get("ember_kv_pool_used_pages", "")),
                    g.get("ember_vmm_tier_host_used_pages", ""),
                    g.get("ember_shadow_remote_deflected_bps", ""),
                    g.get("ember_shadow_wire_sends_eliminated_bps", ""),
                    p_avg,
                    t_max,
                ]
            )


def cmd_record(args: argparse.Namespace) -> int:
    target = args.target.rstrip("/")
    out_path = Path(args.out)
    # Keep only enough history inside MetricsCollector to cover its 60s rolling
    # quantile window; archive is disabled so long recordings stay flat in RAM.
    ring_cap = max(60, int(math.ceil(120.0 / max(args.interval, 0.25))))
    collector = ember_live.MetricsCollector(
        target,
        interval_s=args.interval,
        max_samples=ring_cap,
        archive_hours=0.0,
    )
    stop_flag = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    t0 = time.monotonic()
    acc = StreamingSummaryAccumulator()
    with _open_jsonl_writer(out_path) as fh:
        while not stop_flag:
            tick_start = time.monotonic()
            if args.duration and (tick_start - t0) >= args.duration:
                break
            now = time.time()
            try:
                metrics_text, scrape_ms = _http_get(f"{target}/metrics", args.timeout, args.api_key)
                health_obj = None
                try:
                    h_txt, _ = _http_get(f"{target}/health", args.timeout, args.api_key)
                    health_obj = json.loads(h_txt)
                except Exception:
                    pass
                gpus = _sample_nvidia_smi(args.gpus) if args.nvidia_smi else None
                meminfo = _sample_meminfo() if args.meminfo else None
                rec = _extract_compact_snapshot(
                    now, metrics_text, health_obj, collector, scrape_ms=scrape_ms, gpus=gpus, meminfo=meminfo
                )
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                fh.flush()
                acc.add(rec)
                if not args.quiet:
                    pt = rec["point"]
                    act = rec["gauges"].get("ember_active_requests", 0)
                    print(
                        f"[{rec['iso']}] n={acc.count} active={act:.0f} "
                        f"dec={pt.get('decode_tps', 0):.1f} tok/s pre={pt.get('prefill_tps', 0):.1f} tok/s "
                        f"scrape={scrape_ms:.1f}ms",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[warn] scrape failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

            sleep_s = args.interval - (time.monotonic() - tick_start)
            if sleep_s > 0 and not stop_flag:
                time.sleep(sleep_s)

    if acc.count > 0:
        stem = out_path.name
        for suf in (".jsonl.gz", ".jsonl", ".gz"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
                break
        base = out_path.parent / stem
        summary = acc.finalize(label=args.label or stem)
        base.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        md = render_markdown(summary)
        base.with_suffix(".summary.md").write_text(md, encoding="utf-8")
        write_timeseries_csv(_stream_jsonl_records(out_path), base.with_suffix(".csv"))
        if not args.quiet:
            print("\n" + md, flush=True)
    return 0


def cmd_summarize(args: argparse.Namespace) -> int:
    src = Path(args.input)
    if src.is_dir():
        records = load_raw_scrape_dir(src)
        summary = summarize_records(records, label=args.label or src.stem)
        csv_iter: Iterable[dict[str, Any]] = records
    else:
        summary = summarize_jsonl_file(src, label=args.label or src.stem)
        csv_iter = _stream_jsonl_records(src)
    md = render_markdown(summary)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")
    if args.out_csv:
        write_timeseries_csv(csv_iter, Path(args.out_csv))
    print(md)
    return 0


def render_compare(a: dict[str, Any], b: dict[str, Any]) -> str:
    def _row(name: str, va: float | None, vb: float | None, unit: str = "", higher_better: bool = True) -> str:
        delta = "n/a"
        if va is not None and vb is not None and va != 0:
            pct = (vb - va) / abs(va) * 100.0
            sign = "+" if pct >= 0 else ""
            delta = f"{sign}{pct:.1f}%"
        return f"| {name} | {_fmt_opt(va, unit)} | {_fmt_opt(vb, unit)} | **{delta}** |"

    rows = [
        f"# Ember Trace Comparison: `{a['label']}` vs `{b['label']}`",
        "",
        f"| Metric | `{a['label']}` | `{b['label']}` | Δ |",
        "|---|---:|---:|---:|",
        _row("Wall Time", a["wall_seconds"], b["wall_seconds"], " s", False),
        _row("Requests", a["requests"]["total"], b["requests"]["total"]),
        _row("Errors", a["requests"]["errors"], b["requests"]["errors"], "", False),
        _row("Cache Hit %", a["tokens"]["cache_hit_pct"], b["tokens"]["cache_hit_pct"], "%"),
        _row("Avg Decode tok/s", a["tokens"]["avg_decode_tps"], b["tokens"]["avg_decode_tps"], " tok/s"),
        _row("Peak Live Decode tok/s", a["tokens"]["live_decode_tps"]["max"], b["tokens"]["live_decode_tps"]["max"], " tok/s"),
        _row("Shadow Deflected %", a["shadow_eplb"]["remote_deflected_pct"], b["shadow_eplb"]["remote_deflected_pct"], "%"),
        _row("Shadow Wire Eliminated %", a["shadow_eplb"]["wire_sends_eliminated_pct"], b["shadow_eplb"]["wire_sends_eliminated_pct"], "%"),
        _row("VMM Migration Failures", a["kv_and_vmm"]["vmm_migration_failures"], b["kv_and_vmm"]["vmm_migration_failures"], "", False),
    ]
    hwa = a.get("hardware") or {}
    hwb = b.get("hardware") or {}
    lim_a = hwa.get("gpu_power_limit_w") or []
    lim_b = hwb.get("gpu_power_limit_w") or []
    if lim_a or lim_b:
        lim_delta = "n/a" if (not lim_a or not lim_b) else ("match" if lim_a == lim_b else "MISMATCH")
        rows.append(
            f"| GPU Power Limit | `{_fmt_power_limits(lim_a)}` | `{_fmt_power_limits(lim_b)}` | **{lim_delta}** |"
        )
    has_vf_a = bool(
        hwa.get("gpu_gpc_clock_offset_mhz")
        or hwa.get("gpu_mem_clock_offset_mhz")
        or hwa.get("gpu_clocks_overclocked") is not None
    )
    has_vf_b = bool(
        hwb.get("gpu_gpc_clock_offset_mhz")
        or hwb.get("gpu_mem_clock_offset_mhz")
        or hwb.get("gpu_clocks_overclocked") is not None
    )
    if has_vf_a or has_vf_b:
        vf_key_a = (
            hwa.get("gpu_clocks_overclocked"),
            hwa.get("gpu_gpc_clock_offset_mhz") or [],
            hwa.get("gpu_mem_clock_offset_mhz") or [],
        )
        vf_key_b = (
            hwb.get("gpu_clocks_overclocked"),
            hwb.get("gpu_gpc_clock_offset_mhz") or [],
            hwb.get("gpu_mem_clock_offset_mhz") or [],
        )
        if not has_vf_a or not has_vf_b or vf_key_a[0] is None or vf_key_b[0] is None:
            vf_delta = "n/a"
        else:
            vf_delta = "match" if vf_key_a == vf_key_b else "MISMATCH"
        rows.append(
            f"| GPU VF Offsets | `{_fmt_vf_offset_status(hwa)}` | `{_fmt_vf_offset_status(hwb)}` | **{vf_delta}** |"
        )
    return "\n".join(rows)


def cmd_compare(args: argparse.Namespace) -> int:
    a = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    b = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    print(render_compare(a, b))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Record and summarize Ember /metrics telemetry traces.")
    sub = p.add_subparsers(dest="cmd", required=True)

    rec = sub.add_parser("record", help="Record live /metrics + /health (+ optional nvidia-smi) to NDJSON.")
    rec.add_argument("--target", required=True, help="Ember base URL, e.g. http://127.0.0.1:18367")
    rec.add_argument("--out", required=True, help="Output .jsonl or .jsonl.gz file")
    rec.add_argument("--interval", type=float, default=2.0, help="Scrape interval seconds (default 2.0)")
    rec.add_argument("--duration", type=float, default=0.0, help="Optional max seconds (0 = until SIGINT)")
    rec.add_argument("--timeout", type=float, default=3.0, help="HTTP scrape timeout seconds")
    rec.add_argument("--api-key", default=None, help="Optional Bearer token")
    rec.add_argument("--label", default=None, help="Human-readable label for summary receipt")
    rec.add_argument("--nvidia-smi", action="store_true", help="Also capture GPU power/temp/util/clocks")
    rec.add_argument("--gpus", default=None, help="Optional nvidia-smi -i GPU list (e.g. 0,1,2,3)")
    rec.add_argument("--meminfo", action="store_true", help="Also capture /proc/meminfo")
    rec.add_argument("--quiet", action="store_true", help="Suppress per-tick stdout lines")
    rec.set_defaults(func=cmd_record)

    sm = sub.add_parser("summarize", help="Summarize a .jsonl/.jsonl.gz trace or raw scrape directory.")
    sm.add_argument("input", help="Path to trace .jsonl[.gz] OR directory of raw /metrics scrape files")
    sm.add_argument("--label", default=None, help="Label for output report")
    sm.add_argument("--out-json", default=None, help="Write JSON summary to path")
    sm.add_argument("--out-md", default=None, help="Write Markdown summary to path")
    sm.add_argument("--out-csv", default=None, help="Write per-tick CSV timeseries to path")
    sm.set_defaults(func=cmd_summarize)

    cmp_p = sub.add_parser("compare", help="Compare two summary.json files side by side.")
    cmp_p.add_argument("baseline", help="Baseline summary.json")
    cmp_p.add_argument("candidate", help="Candidate summary.json")
    cmp_p.set_defaults(func=cmd_compare)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
