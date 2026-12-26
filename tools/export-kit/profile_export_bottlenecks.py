#!/usr/bin/env python3
"""Export Bottleneck Forensics & Amdahl Profiler (Strictly Read-Only).

Ingests passive artifacts from an `ignition export` run (log file, read-only
`kernel_cache` SQLite DBs, optional baseline `kernel_cache` DB, passive
`nvidia-smi` / host-IO CSV sidecars, and baseline vs candidate
`ember contract --json` / `ember inspect --json` snapshots) and emits a ranked
Amdahl bottleneck report in JSON + Markdown for optimizing export wall clock
from 3.5-8 hours down to < 30 minutes.

Strictly read-only on all input files and SQLite databases (never creates WAL
or SHM sidecars inside a live or completed kernel cache).
Zero third-party dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import contextlib
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sqlite3
import statistics
import sys
import tempfile
from typing import Any, Iterator
from urllib.parse import quote


_ISO_TS_RE = re.compile(
    r"(?P<ts>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?)"
)
_HMS_TS_RE = re.compile(r"\[?(?P<hms>\d{2}:\d{2}:\d{2})\]?")
# Strictly anchor phase banners (P1..P9) so NVIDIA GPU P-states ("P2 / 17,001 MHz",
# "P8"), PCIe messages, or stack traces mid-line never create bogus phase transitions.
_PHASE_RE = re.compile(
    r"(?:^|(?:Z|[+-]\d{2}:\d{2}|\d{2}:\d{2}:\d{2})\]?\s+|===+\s+|\[\s*)"
    r"(?:(?:phase|stage)\s+)?"
    r"(?P<phase>P[1-9])"
    r"(?=\s*(?:[:\-\u2014=]|load|prepare|export|compile|capture|pack|sign|verify|"
    r"gate|preflight|comm\.|moe|mla|start|done|complete|finished|\d[\d,]*/\d[\d,]*\s+ready))",
    re.IGNORECASE,
)
_HEX64_RE = re.compile(r"^[0-9a-f]{32,128}$")
_P5_PROGRESS_RE = re.compile(
    r"(?P<ready>\d[\d,]*)/(?P<total>\d[\d,]*)\s+ready.*?"
    r"(?P<measured>\d[\d,]*)\s+measured.*?"
    r"(?P<cached>\d[\d,]*)\s+cached.*?"
    r"(?P<restored>\d[\d,]*)\s+restored",
    re.IGNORECASE,
)
_COMPILES_RE = re.compile(r"(?P<compiles>\d[\d,]*)\s+compilations?", re.IGNORECASE)
_FAMILY_HINT_RE = re.compile(
    r"\b(comm\.pcie|comm\.nccl|b12x\.[a-z0-9_]+|gemm\.[a-z0-9_]+|moe\.[a-z0-9_]+|"
    r"attention\.[a-z0-9_]+|mla\.[a-z0-9_]+|dsa\.[a-z0-9_]+|dspark\.[a-z0-9_]+|"
    r"engram\.[a-z0-9_]+)\b",
    re.IGNORECASE,
)


def _to_int(raw: str) -> int:
    return int(raw.replace(",", ""))


def _parse_timestamp_s(line: str, day_anchor_s: float = 0.0) -> float | None:
    m_iso = _ISO_TS_RE.search(line)
    if m_iso:
        raw = m_iso.group("ts").replace(" ", "T")
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            pass
    m_hms = _HMS_TS_RE.search(line)
    if m_hms:
        h, m, s = (int(x) for x in m_hms.group("hms").split(":"))
        return day_anchor_s + h * 3600 + m * 60 + s
    return None


def classify_kernel_family(identity: str) -> str:
    """Bucket a b12x/ignition obligation or program identity into a coarse kernel family."""
    low = identity.lower()
    for prefix, bucket in (
        ("comm.pcie", "comm.pcie"),
        ("pcie", "comm.pcie"),
        ("allreduce", "comm.pcie"),
        ("all_to_all", "comm.pcie"),
        ("alltoall", "comm.pcie"),
        ("a2a", "comm.pcie"),
        ("moe", "moe"),
        ("routed_expert", "moe"),
        ("w4a8", "moe"),
        ("w4a4", "moe"),
        ("dsa", "dsa_indexer"),
        ("indexer", "dsa_indexer"),
        ("mla", "mla_attention"),
        ("flashmla", "mla_attention"),
        ("attention", "mla_attention"),
        ("dspark", "dspark"),
        ("draft", "dspark"),
        ("gemv", "bf16_gemv"),
        ("bf16_projection", "bf16_gemv"),
        ("mxfp8", "mxfp8_gemm"),
        ("gemm", "gemm_other"),
        ("engram", "engram"),
        ("norm", "pointwise_norm"),
        ("rope", "pointwise_norm"),
        ("sample", "sampling"),
    ):
        if prefix in low:
            return bucket
    if _HEX64_RE.match(low.strip()):
        return "unclassified_digest"
    head = low.split(".", 1)[0].split(":", 1)[0].strip()
    return head[:24] if head else "unknown"


def _extract_ledger_family_and_timing(payload_raw: Any) -> tuple[str | None, float, float, float, int]:
    """Parse real b12x `ledger_v1.payload` JSON (`component_id`, `kind`, `request`,
    `seconds`, `phase_seconds` {prepare, measure}, `candidates`)."""
    if not payload_raw:
        return (None, 0.0, 0.0, 0.0, 0)
    try:
        doc = json.loads(payload_raw) if isinstance(payload_raw, (str, bytes)) else payload_raw
    except (ValueError, TypeError):
        return (None, 0.0, 0.0, 0.0, 0)
    if not isinstance(doc, dict):
        return (None, 0.0, 0.0, 0.0, 0)

    label_parts = []
    for key in ("component_id", "kind", "family", "op", "name"):
        val = doc.get(key)
        if isinstance(val, str) and val.strip():
            label_parts.append(val.strip())
    req = doc.get("request")
    if isinstance(req, dict):
        for key in ("component_id", "kind", "op", "family", "name"):
            val = req.get(key)
            if isinstance(val, str) and val.strip():
                label_parts.append(val.strip())
    elif isinstance(req, str) and req.strip():
        label_parts.append(req.strip())

    family = classify_kernel_family(" ".join(label_parts)) if label_parts else None
    total_s = float(doc.get("seconds") or 0.0)
    phase_s = doc.get("phase_seconds")
    prepare_s = 0.0
    measure_s = 0.0
    if isinstance(phase_s, dict):
        prepare_s = float(phase_s.get("prepare") or phase_s.get("compile") or 0.0)
        measure_s = float(phase_s.get("measure") or 0.0)
    cands = doc.get("candidates")
    cand_count = len(cands) if isinstance(cands, list) else (int(cands) if isinstance(cands, int) else 0)
    return (family, max(0.0, total_s), max(0.0, prepare_s), max(0.0, measure_s), max(0, cand_count))


def parse_export_log(log_path: Path) -> dict[str, Any]:
    """Extract phase wall durations and P5 progress velocity from an export log."""
    phase_first_ts: dict[str, float] = {}
    phase_last_ts: dict[str, float] = {}
    p5_samples: list[dict[str, Any]] = []
    family_mentions: Counter[str] = Counter()

    day_offset = 0.0
    prev_ts: float | None = None
    first_ts: float | None = None
    last_ts: float | None = None

    with log_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            ts = _parse_timestamp_s(line, day_anchor_s=day_offset)
            if ts is not None:
                if prev_ts is not None and ts < prev_ts - 3600.0:
                    # Midnight rollover for HH:MM:SS-only logs.
                    day_offset += 86400.0
                    ts += 86400.0
                prev_ts = ts
                if first_ts is None:
                    first_ts = ts
                last_ts = ts

            m_phase = _PHASE_RE.search(line)
            if m_phase and ts is not None:
                ph = m_phase.group("phase").upper()
                if ph not in phase_first_ts:
                    phase_first_ts[ph] = ts
                phase_last_ts[ph] = ts

            m_fam = _FAMILY_HINT_RE.search(line)
            if m_fam:
                family_mentions[classify_kernel_family(m_fam.group(1))] += 1

            m_p5 = _P5_PROGRESS_RE.search(line)
            if m_p5:
                m_comp = _COMPILES_RE.search(line)
                p5_samples.append(
                    {
                        "ts": ts,
                        "ready": _to_int(m_p5.group("ready")),
                        "total": _to_int(m_p5.group("total")),
                        "measured": _to_int(m_p5.group("measured")),
                        "cached": _to_int(m_p5.group("cached")),
                        "restored": _to_int(m_p5.group("restored")),
                        "compilations": _to_int(m_comp.group("compiles")) if m_comp else None,
                    }
                )

    ordered_phases = sorted(phase_first_ts.items(), key=lambda kv: kv[1])
    phase_durations_s: dict[str, float] = {}
    for idx, (ph, start_ts) in enumerate(ordered_phases):
        if idx + 1 < len(ordered_phases):
            end_ts = max(ordered_phases[idx + 1][1], phase_last_ts.get(ph, start_ts))
        else:
            end_ts = max(phase_last_ts.get(ph, start_ts), last_ts or start_ts)
        phase_durations_s[ph] = round(max(0.0, end_ts - start_ts), 2)

    p5_velocity: dict[str, Any] = {}
    if len(p5_samples) >= 2 and p5_samples[0]["ts"] is not None and p5_samples[-1]["ts"] is not None:
        dt_min = max((p5_samples[-1]["ts"] - p5_samples[0]["ts"]) / 60.0, 1e-6)
        d_ready = p5_samples[-1]["ready"] - p5_samples[0]["ready"]
        d_meas = p5_samples[-1]["measured"] - p5_samples[0]["measured"]
        p5_velocity = {
            "samples": len(p5_samples),
            "window_min": round(dt_min, 2),
            "delta_ready": d_ready,
            "delta_measured": d_meas,
            "obligations_per_min": round(d_ready / dt_min, 2),
            "measured_cands_per_min": round(d_meas / dt_min, 2),
            "final_sample": p5_samples[-1],
        }
    elif p5_samples:
        p5_velocity = {"samples": 1, "final_sample": p5_samples[-1]}

    total_wall_s = round(max(0.0, (last_ts or 0.0) - (first_ts or 0.0)), 2) if first_ts is not None else 0.0
    return {
        "log_path": str(log_path),
        "total_wall_s": total_wall_s,
        "phase_durations_s": phase_durations_s,
        "p5_velocity": p5_velocity,
        "family_log_mentions": dict(family_mentions.most_common(15)),
    }


@contextlib.contextmanager
def _open_sqlite_readonly(db_path: Path) -> Iterator[tuple[sqlite3.Connection, bool]]:
    """Open a RaceCache SQLite DB strictly read-only on the source directory.

    If a non-empty `-wal` sidecar exists alongside `db_path`, copies `(db, -wal,
    -shm)` into a temporary snapshot directory and opens with `mode=ro` (without
    `immutable=1`) so uncheckpointed WAL rows are read accurately with zero
    writes or locks against the live export directory. Otherwise opens in place
    with URL-encoded `file:<path>?mode=ro&immutable=1`.
    """
    resolved = db_path.resolve()
    wal_path = Path(f"{resolved}-wal")
    shm_path = Path(f"{resolved}-shm")
    has_live_wal = wal_path.exists() and wal_path.stat().st_size > 0

    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    try:
        if has_live_wal:
            tmp_dir = tempfile.TemporaryDirectory(prefix="ember-kc-ro-")
            snap_db = Path(tmp_dir.name) / resolved.name
            shutil.copy2(resolved, snap_db)
            shutil.copy2(wal_path, Path(f"{snap_db}-wal"))
            if shm_path.exists():
                shutil.copy2(shm_path, Path(f"{snap_db}-shm"))
            uri = f"file:{quote(str(snap_db), safe='/:')}?mode=ro"
        else:
            uri = f"file:{quote(str(resolved), safe='/:')}?mode=ro&immutable=1"
        conn = sqlite3.connect(uri, uri=True)
        try:
            yield conn, has_live_wal
        finally:
            conn.close()
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


def analyze_kernel_cache_db(db_path: Path) -> dict[str, Any]:
    """Strictly read-only forensics of a b12x RaceCache SQLite database."""
    with _open_sqlite_readonly(db_path) as (conn, used_wal_snapshot):
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        counts: dict[str, int] = {}
        for tbl in ("ledger_v1", "restore_v1", "discoveries_v1", "races_v1", "artifacts_v1"):
            if tbl in tables:
                counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])

        by_family: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "identities": set(),
                "candidates": 0,
                "sum_latency_us": 0.0,
                "max_latency_us": 0.0,
                "ledger_obligations": 0,
                "ledger_seconds": 0.0,
                "prepare_seconds": 0.0,
                "measure_seconds": 0.0,
            }
        )
        identities_by_family: Counter[str] = Counter()
        artifacts_map: dict[str, str] = {}
        ledger_family_by_id: dict[int, str] = {}

        # Real b12x RaceCache stores human-readable component_id/kind/request and
        # measured prepare/measure wall seconds in `ledger_v1.payload` JSON.
        if "ledger_v1" in tables:
            lcols = {
                row[1] for row in conn.execute("PRAGMA table_info(ledger_v1)").fetchall()
            }
            if {"id", "payload"}.issubset(lcols):
                for lid, payload in conn.execute("SELECT id, payload FROM ledger_v1").fetchall():
                    fam, total_s, prep_s, meas_s, _cand_n = _extract_ledger_family_and_timing(payload)
                    if fam:
                        ledger_family_by_id[int(lid)] = fam
                        entry = by_family[fam]
                        entry["ledger_obligations"] += 1
                        entry["ledger_seconds"] += total_s
                        entry["prepare_seconds"] += prep_s
                        entry["measure_seconds"] += meas_s

        if "restore_v1" in tables:
            cols = {
                row[1] for row in conn.execute("PRAGMA table_info(restore_v1)").fetchall()
            }
            if "identity" in cols:
                lat_col = "latency_us" if "latency_us" in cols else "0.0"
                lid_col = "ledger_id" if "ledger_id" in cols else "NULL"
                for identity, lat, lid in conn.execute(
                    f"SELECT identity, {lat_col}, {lid_col} FROM restore_v1"
                ).fetchall():
                    ident_s = str(identity or "")
                    fam = ledger_family_by_id.get(int(lid)) if lid is not None else None
                    if fam is None:
                        fam = classify_kernel_family(ident_s)
                    entry = by_family[fam]
                    entry["identities"].add(ident_s)
                    entry["candidates"] += 1
                    lat_f = float(lat) if lat is not None else 0.0
                    if lat_f > 0.0:
                        entry["sum_latency_us"] += lat_f
                        if lat_f > entry["max_latency_us"]:
                            entry["max_latency_us"] = lat_f

        if "artifacts_v1" in tables:
            cols = {
                row[1] for row in conn.execute("PRAGMA table_info(artifacts_v1)").fetchall()
            }
            if {"program", "digest"}.issubset(cols):
                for prog, dig in conn.execute("SELECT program, digest FROM artifacts_v1").fetchall():
                    artifacts_map[str(prog)] = str(dig)

        family_summary: list[dict[str, Any]] = []
        for fam, entry in by_family.items():
            n_ident = len(entry["identities"])
            n_cands = entry["candidates"]
            n_obs = n_ident if n_ident > 0 else entry["ledger_obligations"]
            identities_by_family[fam] = n_ident
            family_summary.append(
                {
                    "family": fam,
                    "obligations": n_obs,
                    "candidates": n_cands,
                    "avg_cands_per_obligation": round(n_cands / max(1, n_obs), 2),
                    "sum_latency_us": round(entry["sum_latency_us"], 1),
                    "max_latency_us": round(entry["max_latency_us"], 1),
                    "ledger_seconds": round(entry["ledger_seconds"], 2),
                    "prepare_seconds": round(entry["prepare_seconds"], 2),
                    "measure_seconds": round(entry["measure_seconds"], 2),
                }
            )
        family_summary.sort(
            key=lambda r: (-r["ledger_seconds"], -r["candidates"], -r["obligations"], r["family"])
        )

        return {
            "db_path": str(db_path),
            "used_wal_snapshot": used_wal_snapshot,
            "tables": sorted(tables),
            "row_counts": counts,
            "total_unique_identities": sum(identities_by_family.values()),
            "total_restore_candidates": sum(r["candidates"] for r in family_summary),
            "families": family_summary,
            "_artifacts": artifacts_map,
        }


def diff_kernel_caches(base_report: dict[str, Any], cand_report: dict[str, Any]) -> dict[str, Any]:
    """Compare baseline vs candidate RaceCache DBs to attribute cache-miss storms by family."""
    base_art: dict[str, str] = base_report.get("_artifacts") or {}
    cand_art: dict[str, str] = cand_report.get("_artifacts") or {}

    new_programs: Counter[str] = Counter()
    changed_digests: Counter[str] = Counter()
    unchanged_programs = 0

    for prog, dig in cand_art.items():
        fam = classify_kernel_family(prog)
        if prog not in base_art:
            new_programs[fam] += 1
        elif base_art[prog] != dig:
            changed_digests[fam] += 1
        else:
            unchanged_programs += 1

    base_fam_cands = {r["family"]: r["candidates"] for r in base_report.get("families") or []}
    cand_fam_cands = {r["family"]: r["candidates"] for r in cand_report.get("families") or []}
    added_cands_by_family = {}
    for fam in sorted(set(base_fam_cands) | set(cand_fam_cands)):
        delta = cand_fam_cands.get(fam, 0) - base_fam_cands.get(fam, 0)
        if delta != 0:
            added_cands_by_family[fam] = delta

    return {
        "unchanged_artifacts": unchanged_programs,
        "new_artifacts_total": sum(new_programs.values()),
        "changed_digest_artifacts_total": sum(changed_digests.values()),
        "new_artifacts_by_family": dict(new_programs.most_common(12)),
        "changed_digests_by_family": dict(changed_digests.most_common(12)),
        "delta_candidates_by_family": added_cands_by_family,
    }


def parse_nvidia_smi_csv(csv_path: Path) -> dict[str, Any]:
    """Parse passive `nvidia-smi --format=csv` telemetry to measure GPU idle bubbles."""
    sm_vals: list[float] = []
    mem_vals: list[float] = []
    power_vals: list[float] = []
    temp_vals: list[float] = []
    idle_samples = 0

    def _num(raw: str) -> float | None:
        m = re.search(r"-?\d+(?:\.\d+)?", raw or "")
        return float(m.group(0)) if m else None

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            sm = None
            for k, v in norm.items():
                if "utilization.gpu" in k or k in ("sm_util", "gpu_util"):
                    sm = _num(v)
                elif "utilization.memory" in k or k == "mem_util":
                    val = _num(v)
                    if val is not None:
                        mem_vals.append(val)
                elif "power.draw" in k or k == "power_w":
                    val = _num(v)
                    if val is not None:
                        power_vals.append(val)
                elif "temperature.gpu" in k or k == "temp_c":
                    val = _num(v)
                    if val is not None:
                        temp_vals.append(val)
            if sm is not None:
                sm_vals.append(sm)
                if sm < 10.0:
                    idle_samples += 1

    return {
        "csv_path": str(csv_path),
        "samples": len(sm_vals),
        "gpu_sm_util_mean_pct": round(statistics.fmean(sm_vals), 2) if sm_vals else 0.0,
        "gpu_sm_util_median_pct": round(statistics.median(sm_vals), 2) if sm_vals else 0.0,
        "gpu_idle_under_10pct_fraction": round(idle_samples / max(1, len(sm_vals)), 4),
        "mem_util_mean_pct": round(statistics.fmean(mem_vals), 2) if mem_vals else 0.0,
        "power_mean_w": round(statistics.fmean(power_vals), 2) if power_vals else 0.0,
        "temp_max_c": round(max(temp_vals), 1) if temp_vals else 0.0,
    }


def diff_ember_contracts(base_json: dict[str, Any], cand_json: dict[str, Any]) -> dict[str, Any]:
    """Diff two `ember inspect --json` / `ember contract --json` files to catch ABI drift."""

    def _extract_graphs(doc: dict[str, Any]) -> set[str]:
        out: set[str] = set()
        for key in ("graphs", "narrow_catalog", "wide_catalog", "execution_graphs"):
            val = doc.get(key)
            if isinstance(val, list):
                for item in val:
                    if isinstance(item, str):
                        out.add(item)
                    elif isinstance(item, dict) and isinstance(item.get("name"), str):
                        out.add(item["name"])
            elif isinstance(val, dict):
                out.update(str(k) for k in val.keys())
        directory = doc.get("directory")
        if isinstance(directory, dict) and isinstance(directory.get("graphs"), list):
            for item in directory["graphs"]:
                if isinstance(item, str):
                    out.add(item)
                elif isinstance(item, dict) and isinstance(item.get("name"), str):
                    out.add(item["name"])
        return out

    base_graphs = _extract_graphs(base_json)
    cand_graphs = _extract_graphs(cand_json)
    added_graphs = sorted(cand_graphs - base_graphs)
    removed_graphs = sorted(base_graphs - cand_graphs)

    changed_scalar_fields: list[dict[str, Any]] = []
    def _walk(prefix: str, a: Any, b: Any) -> None:
        if type(a) is not type(b):
            changed_scalar_fields.append({"path": prefix, "baseline": a, "candidate": b})
            return
        if isinstance(a, dict):
            for k in sorted(set(a.keys()) | set(b.keys())):
                if k in ("graphs", "narrow_catalog", "wide_catalog", "execution_graphs"):
                    continue
                sub = f"{prefix}.{k}" if prefix else str(k)
                if k not in a:
                    changed_scalar_fields.append({"path": sub, "baseline": None, "candidate": b[k]})
                elif k not in b:
                    changed_scalar_fields.append({"path": sub, "baseline": a[k], "candidate": None})
                else:
                    _walk(sub, a[k], b[k])
        elif isinstance(a, list):
            if a != b:
                changed_scalar_fields.append({"path": prefix, "baseline": a, "candidate": b})
        elif a != b:
            changed_scalar_fields.append({"path": prefix, "baseline": a, "candidate": b})

    _walk("", base_json, cand_json)
    abi_breaking = bool(removed_graphs) or any(
        any(
            tok in ch["path"].lower()
            for tok in (
                "abi",
                "packed_tool_mask",
                "codec",
                "layout",
                "page_bytes",
                "version",
                "shapes",
                "dtypes",
                "ranks",
                "shadow_slots",
                "input_names",
            )
        )
        for ch in changed_scalar_fields
    )
    return {
        "baseline_graph_count": len(base_graphs),
        "candidate_graph_count": len(cand_graphs),
        "added_graphs": added_graphs,
        "removed_graphs": removed_graphs,
        "changed_fields": changed_scalar_fields[:50],
        "abi_review_required": abi_breaking,
    }


def build_amdahl_recommendations(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Rank concrete export optimizations from measured telemetry."""
    recs: list[dict[str, Any]] = []
    log = report.get("log_analysis") or {}
    phases = log.get("phase_durations_s") or {}
    p5_s = float(phases.get("P5", 0.0))
    p6_plus_s = sum(float(phases.get(f"P{i}", 0.0)) for i in range(6, 10))
    cache = report.get("kernel_cache") or {}
    families = cache.get("families") or []
    gpu = report.get("gpu_telemetry") or {}

    # 1. Check dominant candidate-count kernel family (e.g. comm.pcie 14,927 candidates).
    if families:
        top = families[0]
        total_cands = max(1, int(cache.get("total_restore_candidates", 0)))
        share = top["candidates"] / total_cands
        if share >= 0.25:
            est_save_min = round((p5_s * share * 0.85) / 60.0, 1) if p5_s > 0 else round(top["candidates"] / 207.0 * 0.85, 1)
            recs.append(
                {
                    "rank_score": est_save_min,
                    "target": f"P5 {top['family']} autotune grid pruning + winner-prior transfer",
                    "evidence": (
                        f"{top['family']} accounts for {top['candidates']:,}/{total_cands:,} "
                        f"({share * 100:.1f}%) tuned candidates across {top['obligations']} obligations "
                        f"({top['avg_cands_per_obligation']} cands/obligation)"
                    ),
                    "estimated_minutes_saved": est_save_min,
                }
            )

    # 2. Check P6-P9 immutable weight/Engram shard reuse opportunity (#1278 + #1421 + weight_reuse).
    if p6_plus_s >= 600.0:
        est_save_min = round((p6_plus_s * 0.80) / 60.0, 1)
        recs.append(
            {
                "rank_score": est_save_min,
                "target": (
                    "P6 immutable weight/Engram reuse "
                    "(#1278 + #1421 PreparedWeightCatalog + Recipe.rebuild + weight_reuse)"
                ),
                "evidence": f"P6-P9 consumed {p6_plus_s / 60.0:.1f} min re-packing unchanged weights & Engram",
                "estimated_minutes_saved": est_save_min,
            }
        )

    # 3. Check GPU idle bubble during P5 (dual-NUMA host CPU compile unlock + comm.pcie pruning).
    # Note: our fork already compiles across all 4 RTX PRO 6000s, and upstream #1390
    # rejects heterogeneous RTX 5090s (170 vs 188 SMs), so the host-CPU unlock is dual-NUMA EPYC.
    idle_frac = float(gpu.get("gpu_idle_under_10pct_fraction", 0.0))
    if idle_frac >= 0.35 and p5_s > 0:
        est_save_min = round((p5_s * idle_frac * 0.60) / 60.0, 1)
        recs.append(
            {
                "rank_score": est_save_min,
                "target": "Dual-NUMA host CPU compile unlock + P5 comm.pcie candidate pruning",
                "evidence": f"GPUs spent {idle_frac * 100:.1f}% of samples under 10% SM utilization (mean {gpu.get('gpu_sm_util_mean_pct', 0)}%)",
                "estimated_minutes_saved": est_save_min,
            }
        )

    # 4. Cache-miss attribution across baseline vs candidate.
    cdiff = report.get("kernel_cache_diff") or {}
    changed_dig = int(cdiff.get("changed_digest_artifacts_total", 0))
    if changed_dig >= 50:
        top_fam = next(iter((cdiff.get("changed_digests_by_family") or {}).items()), ("unknown", 0))
        recs.append(
            {
                "rank_score": min(45.0, changed_dig * 0.05),
                "target": f"Fine-grained cache-key isolation for {top_fam[0]}",
                "evidence": f"{changed_dig:,} artifact digests changed vs baseline ({top_fam[0]}: {top_fam[1]:,})",
                "estimated_minutes_saved": round(changed_dig * 0.03, 1),
            }
        )

    recs.sort(key=lambda r: -r["rank_score"])
    return recs


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# Export Bottleneck Forensics Report", ""]
    log = report.get("log_analysis")
    if log:
        lines.append(f"- **Total logged wall time:** `{log['total_wall_s'] / 60.0:.1f} min` (`{log['total_wall_s']} s`)")
        if log.get("phase_durations_s"):
            parts = ", ".join(f"`{k}`={v/60.0:.1f}m" for k, v in log["phase_durations_s"].items())
            lines.append(f"- **Phase breakdown:** {parts}")
        vel = log.get("p5_velocity") or {}
        if "measured_cands_per_min" in vel:
            lines.append(
                f"- **P5 throughput:** `{vel['measured_cands_per_min']} cands/min` "
                f"(`{vel['obligations_per_min']} obligations/min` over `{vel['window_min']} min`)"
            )
    gpu = report.get("gpu_telemetry")
    if gpu:
        lines.append(
            f"- **GPU telemetry:** mean SM `{gpu['gpu_sm_util_mean_pct']}%`, "
            f"idle (<10% SM) `{gpu['gpu_idle_under_10pct_fraction'] * 100:.1f}%`, "
            f"mean power `{gpu['power_mean_w']} W`, max temp `{gpu['temp_max_c']} C`"
        )
    recs = report.get("recommendations") or []
    if recs:
        lines.extend(["", "## Ranked Export Amdahl Savings", ""])
        for idx, rec in enumerate(recs, 1):
            lines.append(
                f"{idx}. **{rec['target']}** (~`{rec['estimated_minutes_saved']} min` est. saved) — {rec['evidence']}"
            )
    abi = report.get("contract_diff")
    if abi:
        lines.extend(
            [
                "",
                "## Pre-Export Ember ABI Diff",
                f"- Graphs: `{abi['baseline_graph_count']} -> {abi['candidate_graph_count']}` "
                f"(+{len(abi['added_graphs'])} / -{len(abi['removed_graphs'])}); "
                f"ABI review required: `{abi['abi_review_required']}`",
            ]
        )
    return "\n".join(lines) + "\n"


def run_profile(
    *,
    log_path: Path | None = None,
    cache_db: Path | None = None,
    baseline_cache_db: Path | None = None,
    nvidia_smi_csv: Path | None = None,
    baseline_contract: Path | None = None,
    candidate_contract: Path | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {"schema": "ember.export_kit.bottleneck_profile.v1"}
    if log_path is not None:
        report["log_analysis"] = parse_export_log(log_path)

    cand_cache_raw = None
    if cache_db is not None:
        cand_cache_raw = analyze_kernel_cache_db(cache_db)
        report["kernel_cache"] = {k: v for k, v in cand_cache_raw.items() if not k.startswith("_")}

    if baseline_cache_db is not None and cand_cache_raw is not None:
        base_cache_raw = analyze_kernel_cache_db(baseline_cache_db)
        report["kernel_cache_diff"] = diff_kernel_caches(base_cache_raw, cand_cache_raw)

    if nvidia_smi_csv is not None:
        report["gpu_telemetry"] = parse_nvidia_smi_csv(nvidia_smi_csv)

    if baseline_contract is not None and candidate_contract is not None:
        base_doc = json.loads(baseline_contract.read_text(encoding="utf-8"))
        cand_doc = json.loads(candidate_contract.read_text(encoding="utf-8"))
        report["contract_diff"] = diff_ember_contracts(base_doc, cand_doc)

    report["recommendations"] = build_amdahl_recommendations(report)
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", type=Path, default=None, help="Export stdout/stderr log file")
    p.add_argument("--cache-db", type=Path, default=None, help="Candidate RaceCache SQLite DB (read-only)")
    p.add_argument("--baseline-cache-db", type=Path, default=None, help="Baseline RaceCache SQLite DB (read-only)")
    p.add_argument("--nvidia-smi-csv", type=Path, default=None, help="Passive nvidia-smi CSV sidecar")
    p.add_argument("--baseline-contract", type=Path, default=None, help="Baseline ember contract/inspect JSON")
    p.add_argument("--candidate-contract", type=Path, default=None, help="Candidate ember contract/inspect JSON")
    p.add_argument("--json-out", type=Path, default=None, help="Write JSON report to path")
    p.add_argument("--md-out", type=Path, default=None, help="Write Markdown report to path")
    ns = p.parse_args(argv)

    report = run_profile(
        log_path=ns.log,
        cache_db=ns.cache_db,
        baseline_cache_db=ns.baseline_cache_db,
        nvidia_smi_csv=ns.nvidia_smi_csv,
        baseline_contract=ns.baseline_contract,
        candidate_contract=ns.candidate_contract,
    )
    rendered_json = json.dumps(report, indent=2)
    if ns.json_out is not None:
        ns.json_out.write_text(rendered_json + "\n", encoding="utf-8")
    if ns.md_out is not None:
        ns.md_out.write_text(render_markdown(report), encoding="utf-8")
    print(rendered_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
