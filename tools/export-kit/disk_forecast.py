#!/usr/bin/env python3
"""Predict the peak disk an export (or debug-serve) writes under the core/kernel caches, before launch.

Fresh weights (no `--reuse-weights`) rewrite the whole weight set: the seed entry's `weights/` bytes (the
1711Z C1024 1214 entry: 499 GiB, written in P7). `--ep-shadow-experts K` adds K routed-expert rows per layer
on every rank (~0.75 GiB per K per rank; 2.8-3.0 GiB/rank at K=4 per #2479 c134377 / c134394).
Every export writes a new `deployments/` tree (seed entry's size) and grows the kernel cache. debug-serve
writes no core, only kernel-cache growth.

Usage: python3 tools/export-kit/disk_forecast.py --core-cache-source <dir> --model <repo[@rev]> \
           --free-path <dir> [--mode export|debug-serve] [--reuse-weights 0|1]
           [--shadow-experts K] [--shadow-layer-experts PRESET|CSV] [--world N] [--reserve-gib G]
           [--min-free-gib G]

Prints one JSON object. Exit codes: 0 forecast produced; 2 missing seed entry for a fresh-weight
export or a usage error.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import stat
from pathlib import Path

GIB = float(1 << 30)
SHADOW_GIB_PER_EXPERT_PER_RANK = 0.75
KERNEL_CACHE_GROWTH_GIB = 10.0
# Canonical DeepSeek V4.1 elastic shadow presets (hyperflare_recipes.recipes.deepseek41.shadow_presets).
ELASTIC_SHADOW_PRESET_AVG_K: dict[str, float] = {
    "k2": 2.0,
    "k4": 4.0,
    "k6": 6.0,
    "k8": 8.0,
}


def effective_shadow_experts(shadow_experts: int, shadow_layer_experts: str = "") -> float:
    """Return effective average routed shadow experts per layer for disk sizing."""
    spec = shadow_layer_experts.strip()
    if not spec:
        return float(shadow_experts)
    preset = spec.lower()
    if preset in ELASTIC_SHADOW_PRESET_AVG_K:
        return ELASTIC_SHADOW_PRESET_AVG_K[preset]
    parts = [p.strip() for p in spec.split(",")]
    if parts and all(p.isdigit() for p in parts):
        return sum(int(p) for p in parts) / float(len(parts))
    raise SystemExit(
        f"disk forecast: invalid --shadow-layer-experts {shadow_layer_experts!r}; "
        f"expected one of {sorted(ELASTIC_SHADOW_PRESET_AVG_K)} or comma-separated non-negative ints"
    )


def tree_bytes(root: Path) -> int:
    """Apparent bytes of regular files under `root`, each inode counted once."""
    seen: set[tuple[int, int]] = set()
    total = 0
    for base, _, files in os.walk(root):
        for name in files:
            st = os.lstat(os.path.join(base, name))
            key = (st.st_dev, st.st_ino)
            if key in seen or not stat.S_ISREG(st.st_mode):
                continue
            seen.add(key)
            total += st.st_size
    return total


def forecast(*, core_cache_source: Path, model: str, mode: str, reuse_weights: bool, shadow_experts: int,
             world: int, free_path: Path, reserve_gib: float, shadow_layer_experts: str = "",
             min_free_gib: int | None = None) -> dict:
    if isinstance(reserve_gib, bool) or not math.isfinite(reserve_gib) or reserve_gib < 0:
        raise SystemExit(f"disk forecast: --reserve-gib must be a finite non-negative number (got {reserve_gib!r})")
    key = model.split("@", 1)[0].replace("/", "_2F")
    ref_file = core_cache_source / "refs" / key
    seed = core_cache_source / "models" / key / ref_file.read_text().strip() if ref_file.is_file() else None
    weights_gib = deployments_gib = 0.0
    if seed is not None and seed.is_dir():
        weights_gib = tree_bytes(seed / "weights") / GIB
        deployments_gib = tree_bytes(seed / "deployments") / GIB
    elif mode == "export" and not reuse_weights:
        raise SystemExit(f"disk forecast: no seed entry for {key} under {core_cache_source}; cannot size fresh weights")
    avg_shadow_k = effective_shadow_experts(shadow_experts, shadow_layer_experts)
    shadow_gib = SHADOW_GIB_PER_EXPERT_PER_RANK * avg_shadow_k * world
    if mode == "debug-serve":
        parts = {"kernel_cache_growth": KERNEL_CACHE_GROWTH_GIB}
    else:
        parts = {
            "fresh_weights": 0.0 if reuse_weights else weights_gib,
            "shadow_experts": 0.0 if reuse_weights else shadow_gib,
            "deployments": deployments_gib,
            "kernel_cache_growth": KERNEL_CACHE_GROWTH_GIB,
        }
    peak = sum(parts.values())
    st = os.statvfs(free_path)
    free_gib = st.f_bavail * st.f_frsize / GIB
    forecast_min_free = math.ceil(peak + reserve_gib)
    if min_free_gib is not None:
        if isinstance(min_free_gib, bool) or not isinstance(min_free_gib, int) or min_free_gib < 0:
            raise SystemExit(f"disk forecast: --min-free-gib must be a non-negative integer (got {min_free_gib!r})")
        if float(min_free_gib) < peak:
            peak_str = f"{peak:.1f}" if round(peak, 1) > min_free_gib else f"{peak:.3f}" if round(peak, 3) > min_free_gib else f"{peak:.10g}"
            raise SystemExit(
                f"disk forecast: --min-free-gib {min_free_gib} is below predicted peak "
                f"{peak_str} GiB (minimum {math.ceil(peak)} GiB)"
            )
        effective_min_free = min_free_gib
    else:
        effective_min_free = forecast_min_free
    result = {
        "mode": mode,
        "seed_entry": str(seed) if seed is not None else None,
        "seed_weights_gib": round(weights_gib, 1),
        "seed_deployments_gib": round(deployments_gib, 1),
        "parts_gib": {k: round(v, 1) for k, v in parts.items()},
        "peak_gib": round(peak, 1),
        "reserve_gib": reserve_gib,
        "min_free_gib": effective_min_free,
        "free_gib": round(free_gib, 1),
        "free_path": str(free_path),
        "fits": free_gib >= effective_min_free,
    }
    if min_free_gib is not None:
        result["forecast_min_free_gib"] = forecast_min_free
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--core-cache-source", required=True, type=Path)
    p.add_argument("--model", required=True, help="EXPORT_MODEL (repo id[@revision])")
    p.add_argument("--mode", choices=("export", "debug-serve"), default="export")
    p.add_argument("--reuse-weights", type=int, choices=(0, 1), default=1)
    p.add_argument("--shadow-experts", type=int, default=0)
    p.add_argument("--shadow-layer-experts", default="", help="Elastic shadow preset (k2/k4/k6/k8) or comma-separated per-layer counts")
    p.add_argument("--world", type=int, default=4)
    p.add_argument("--free-path", required=True, type=Path, help="path whose filesystem is measured with statvfs")
    p.add_argument("--reserve-gib", type=float, default=200.0)
    p.add_argument("--min-free-gib", type=int, default=None, help="explicit free-space floor in GiB (must be >= predicted peak)")
    args = p.parse_args(argv)
    print(json.dumps(forecast(
        core_cache_source=args.core_cache_source, model=args.model, mode=args.mode,
        reuse_weights=bool(args.reuse_weights), shadow_experts=args.shadow_experts, world=args.world,
        free_path=args.free_path, reserve_gib=args.reserve_gib,
        shadow_layer_experts=args.shadow_layer_experts,
        min_free_gib=args.min_free_gib,
    )))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
