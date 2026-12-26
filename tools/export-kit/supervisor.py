#!/usr/bin/env python3
"""Supervised launcher for fork-main `ignition export` and `ignition debug-serve` runs.

Generalizes the builder workspace supervisor into `tools/export-kit/`:
- Enforces the CPU preflight (including off-card graph-catalog dry-run and
  read-only P5 cache forecast) via `preflight.py` before taking any cards.
- Verifies GPU topology, power limit, and idle state before touching any card.
- Builds a clean child environment with `HF_HUB_OFFLINE=1` and strips
  `CUDA_VISIBLE_DEVICES` plus any `B12X_*`, `FLARE_*`, and `FLASHINFER_*`
  overrides not named with `--keep-env`, so exports run with recipe defaults
  recorded verbatim in `launch.json`.
- For `debug-serve`: on `Listening on ADDR`, optionally sends one non-streaming
  chat request (`--debug-serve-smoke`), holds for `--debug-serve-hold-seconds`,
  then stops the whole process group; no listener outlives the supervisor.
- Streams stdout/stderr to `<run-dir>/export.log`, appends P5 tuning ticks to
  `p5.jsonl`, records phase boundaries to `events.jsonl`, prints concise
  `PHASE ...` lines (including P5 + 300 s cache-warmth status), samples free disk
  every 60 s (`disk.jsonl`, `PHASE DISK_LOW` under `--disk-low-gib`), kills the full
  process group on combined log + filesystem inactivity exceeding `--stall-seconds`,
  and writes `exit.json`.

Usage: python3 tools/export-kit/supervisor.py --argv <argv.json> --config <toml> --venv <venv>
       --run-dir <dir> --receipt-dir <dir> --kernel-cache <dir> [options]

Exit codes: 0 successful run (or debug-serve that listened, passed its smoke, and was stopped by the
supervisor); child exit code otherwise; 2 on argparse usage errors; REFUSED checks raise SystemExit(1).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import sys
import threading
import urllib.request
import time

STRIP_ENV_PREFIXES = ("B12X_", "FLARE_", "FLASHINFER_")
STRIP_ENV_EXACT = ("CUDA_VISIBLE_DEVICES",)

P5_RE = re.compile(
    r"(?P<ready>\d+)/(?P<total>\d+) ready, (?:.*?, )?"
    r"(?P<measured>\d+) measured, (?P<cached>\d+) cached, "
    r"(?P<restored>\d+) restored, (?P<rejected>\d+) rejected, (?P<compilations>\d+) compilations"
)
LISTEN_RE = re.compile(r"^Listening on (\S+)")
COMPILE_RE = re.compile(r"^b12x compiling ([a-z0-9_.]+):")
STAGE_RE = re.compile(r"^\[\s*(OK|FAILED)\s*\]\s*(.*?)\s{2,}(.*)$")
DRAIN_SECONDS = 60.0
PHASE_END = {
    "Construct graph catalog": "P4",
    "Prepare and tune kernels": "P5",
    "Compile model forwards": "P6",
    "Export native core": "P7",
}


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def build_launch_env(
    base_env: dict[str, str],
    *,
    loop_prefix: Path,
    xdg_cache_home: Path,
    keep_env: tuple[str, ...] = (),
) -> tuple[dict[str, str], list[str], dict[str, str]]:
    """Return `(child_env, stripped_keys, set_keys)`; only `keep_env` names survive the tuning-prefix strip."""
    env = dict(base_env)
    stripped: list[str] = []
    for key in list(env):
        if key in STRIP_ENV_EXACT or (key.startswith(STRIP_ENV_PREFIXES) and key not in keep_env):
            env.pop(key, None)
            stripped.append(key)
    stripped.sort()

    set_vars = {
        "HF_HUB_OFFLINE": "1",
        "XDG_CACHE_HOME": str(xdg_cache_home),
    }
    if loop_prefix.is_dir():
        py_inc = loop_prefix / "usr/include/python3.12"
        arch_inc = loop_prefix / "usr/include/x86_64-linux-gnu"
        usr_inc = loop_prefix / "usr/include"
        arch_lib = loop_prefix / "usr/lib/x86_64-linux-gnu"
        pkg_cfg = arch_lib / "pkgconfig"
        set_vars.update({
            "CPLUS_INCLUDE_PATH": str(py_inc),
            "CPATH": f"{py_inc}:{arch_inc}:{usr_inc}",
            "LIBRARY_PATH": str(arch_lib),
            "LD_LIBRARY_PATH": str(arch_lib),
            "PKG_CONFIG_PATH": str(pkg_cfg),
        })
        py_cfg = loop_prefix / "python-config"
        if (py_cfg / "_loop_python312.py").is_file():
            existing_pp = env.get("PYTHONPATH", "")
            set_vars["_PYTHON_SYSCONFIGDATA_NAME"] = "_loop_python312"
            set_vars["PYTHONPATH"] = f"{py_cfg}:{existing_pp}" if existing_pp else str(py_cfg)
    env.update(set_vars)
    return env, stripped, set_vars


def parse_stage_line(line: str) -> tuple[str, str, str, str | None] | None:
    """Parse `[ OK ] <name>  <detail>` / `[FAILED]` exporter lines."""
    match = STAGE_RE.match(line)
    if not match:
        return None
    status = match.group(1)
    name = match.group(2).strip()
    detail = match.group(3).strip()
    return status, name, detail, PHASE_END.get(name.rstrip("."))


def is_p5_planning_line(line: str) -> bool:
    """True while P5 is still in pre-tuning `b12x planning` or `b12x waiting for ranks`."""
    return "b12x planning" in line or "b12x waiting for ranks" in line


def p5_cold_stop_should_fire(
    *,
    p5_tuning_start: float | None,
    now: float,
    threshold_seconds: int,
    p5_last: str | None,
) -> bool:
    """Return True iff P5 has spent >= threshold_seconds in post-planning tuning with 0 cached and 0 restored."""
    if (
        threshold_seconds <= 0
        or p5_tuning_start is None
        or now - p5_tuning_start < threshold_seconds
        or p5_last is None
        or "b12x ready" in p5_last
        or is_p5_planning_line(p5_last)
    ):
        return False
    m_p5 = P5_RE.search(p5_last)
    return bool(m_p5 and int(m_p5.group("cached")) == 0 and int(m_p5.group("restored")) == 0)


def check_gpus(*, expected_count: int, power_limit_w: float | None, max_idle_mib: int = 2) -> list[dict]:
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,power.limit,power.draw,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()
    parsed = []
    for row in rows:
        index, limit, draw, util, memory = [x.strip() for x in row.split(",")]
        parsed.append({
            "index": int(index),
            "power_limit_w": float(limit),
            "power_draw_w": float(draw),
            "utilization_percent": int(util),
            "memory_used_mib": int(memory),
        })
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    if len(parsed) != expected_count:
        raise RuntimeError(f"GPU count preflight failed: found {len(parsed)}, expected {expected_count} ({parsed})")
    if power_limit_w is not None and any(abs(x["power_limit_w"] - power_limit_w) > 0.05 for x in parsed):
        raise RuntimeError(f"GPU power limit preflight failed: expected {power_limit_w} W ({parsed})")
    if apps or any(x["memory_used_mib"] > max_idle_mib or x["utilization_percent"] for x in parsed):
        raise RuntimeError(f"GPU idle preflight failed: gpus={parsed}, apps={apps!r}")
    return parsed


def free_space_gib(path: Path) -> float:
    st = os.statvfs(path)
    return round((st.f_bavail * st.f_frsize) / float(1 << 30), 2)


def check_free_space(path: Path, min_free_gib: int) -> float:
    free_gib = free_space_gib(path)
    if free_gib < min_free_gib:
        raise RuntimeError(f"free space under {path} is {free_gib:.1f} GiB (< {min_free_gib} GiB floor)")
    return free_gib


def debug_serve_smoke(address: str, timeout: float = 600.0) -> dict:
    """One non-streaming chat request against a debug-serve listener; never raises."""
    base = "http://" + address.removeprefix("http://").rstrip("/")
    result: dict = {"address": base}
    t0 = time.monotonic()
    # Loopback only: an inherited http(s)_proxy must not route the request away from the listener.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(base + "/v1/models", timeout=60) as resp:
            models = json.loads(resp.read())
        model_id = models["data"][0]["id"]
        result["model"] = model_id
        body = json.dumps({
            "model": model_id,
            "messages": [{"role": "user", "content": "What is 17 + 25? Answer with the number only."}],
            "max_tokens": 64,
            "temperature": 0,
            "stream": False,
        }).encode()
        req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=timeout) as resp:
            result["status"] = resp.status
            reply = json.loads(resp.read())
        choice = reply["choices"][0]
        result["content"] = (choice.get("message") or {}).get("content")
        result["finish_reason"] = choice.get("finish_reason")
        result["usage"] = reply.get("usage")
        result["ok"] = resp.status == 200 and bool(result["content"])
    except Exception as exc:  # noqa: BLE001 - recorded in the receipt, the run is stopped either way
        result["ok"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["seconds"] = round(time.monotonic() - t0, 2)
    return result


def _activity_signature(roots: tuple[Path, ...]) -> tuple[int, int]:
    count = 0
    newest = 0
    for root in roots:
        if not root.exists():
            continue
        for base, _, files in os.walk(root):
            for name in files:
                try:
                    st = os.stat(os.path.join(base, name))
                except OSError:
                    continue
                count += 1
                if st.st_mtime_ns > newest:
                    newest = st.st_mtime_ns
    return count, newest


def _write_json(paths: tuple[Path, ...], payload: dict) -> None:
    text = json.dumps(payload, indent=2) + "\n"
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


class _KillGroupOnError:
    """If the supervisor itself raises mid-run, SIGKILL the child's process group: no listener outlives it."""

    pid: int | None = None

    def __enter__(self) -> "_KillGroupOnError":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None and self.pid is not None:
            try:
                os.killpg(self.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        return False


def main(cli_argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--argv", required=True, type=Path, help="JSON file containing the ignition export or debug-serve argv")
    parser.add_argument("--config", required=True, type=Path, help="TOML preparation config passed to ignition")
    parser.add_argument("--venv", required=True, type=Path, help="pinned export venv directory")
    parser.add_argument("--run-dir", required=True, type=Path, help="unique directory for this run")
    parser.add_argument("--receipt-dir", required=True, type=Path, help="receipt directory for launch/events/exit JSON")
    parser.add_argument("--kernel-cache", required=True, type=Path)
    parser.add_argument("--core-cache", type=Path, default=None, help="copied core cache (required for export; optional for debug-serve)")
    parser.add_argument("--kernel-cache-source", type=Path, default=None)
    parser.add_argument("--core-cache-source", type=Path, default=None)
    parser.add_argument("--cwd", type=Path, default=None, help="working directory for the ignition child process")
    parser.add_argument("--loop-prefix", type=Path,
                        default=Path(os.environ["WS"]) / "loop/prefix" if os.environ.get("WS") else None)
    parser.add_argument("--xdg-cache-home", type=Path, default=None)
    parser.add_argument("--preflight-json", type=Path, default=None, help="optional saved preflight.json to attach")
    parser.add_argument("--allow-no-p5-forecast", action="store_true",
                        help="allow launching even when --preflight-json lacks a completed P5 cache forecast")
    parser.add_argument("--expected-gpus", type=int, default=4)
    parser.add_argument("--power-limit-w", type=float, default=240.0)
    parser.add_argument("--skip-power-check", action="store_true")
    parser.add_argument("--min-free-gib", type=int, default=300)
    parser.add_argument("--free-space-path", type=Path,
                        default=Path(os.environ["WS"]) if os.environ.get("WS") else None)
    parser.add_argument("--stall-seconds", type=int, default=1800)
    parser.add_argument("--p5-cold-stop-seconds", type=int, default=0,
                        help="if > 0, SIGTERM export when P5 still shows 0 cached and 0 restored after N seconds")
    parser.add_argument("--disk-low-gib", type=int, default=50,
                        help="print PHASE DISK_LOW once when free space under --free-space-path drops below N GiB")
    parser.add_argument("--keep-env", action="append", default=[], metavar="NAME",
                        help="keep this one caller B12X_*/FLARE_*/FLASHINFER_* env var (repeatable; preflight vets names)")
    parser.add_argument("--debug-serve-smoke", action="store_true",
                        help="debug-serve: send one non-streaming chat request once listening")
    parser.add_argument("--debug-serve-hold-seconds", type=int, default=0,
                        help="debug-serve: keep the listener up N seconds after listening (and the smoke), then stop it")
    parser.add_argument("--preflight-only", action="store_true", help="check GPUs and disk, print status, and exit")
    parser.add_argument("--echo-log", action="store_true", help="mirror export stdout lines to supervisor stdout")
    args = parser.parse_args(cli_argv)

    def say(line: str) -> None:
        print(line, flush=True)

    def emit_event(kind: str, **fields) -> None:
        args.receipt_dir.mkdir(parents=True, exist_ok=True)
        with (args.receipt_dir / "events.jsonl").open("a") as fh:
            fh.write(json.dumps({"utc": utc_now(), "kind": kind, **fields}) + "\n")

    if args.kernel_cache_source and args.kernel_cache.resolve() == args.kernel_cache_source.resolve():
        raise SystemExit("REFUSED: --kernel-cache resolves to --kernel-cache-source")
    if args.core_cache_source and args.core_cache and args.core_cache.resolve() == args.core_cache_source.resolve():
        raise SystemExit("REFUSED: --core-cache resolves to --core-cache-source")

    export_argv = json.loads(args.argv.read_text())
    if not export_argv or export_argv[0] not in ("export", "debug-serve"):
        raise SystemExit("REFUSED: --argv must hold a JSON list starting with 'export' or 'debug-serve'")
    if export_argv[0] == "export" and args.core_cache is None:
        raise SystemExit("REFUSED: --core-cache is required for 'export'")

    preflight_data = json.loads(args.preflight_json.read_text()) if (args.preflight_json and args.preflight_json.is_file()) else None
    p5_forecast_summary = None
    if isinstance(preflight_data, dict):
        if not preflight_data.get("ok"):
            raise SystemExit("REFUSED: attached --preflight-json did not pass (ok != true)")
        fc = (preflight_data.get("detail") or {}).get("p5_cache_forecast")
        if isinstance(fc, dict) and fc.get("ok") and not fc.get("skipped"):
            p5_forecast_summary = {
                "obligations": fc.get("obligations"),
                "candidates": fc.get("candidates"),
                "modeled_p5": fc.get("modeled_p5"),
                "unbackfilled_donors": (fc.get("diagnostics") or {}).get("unbackfilled_donors"),
            }
        elif not args.allow_no_p5_forecast and not args.preflight_only:
            raise SystemExit(
                "REFUSED: --preflight-json lacks a completed P5 cache forecast "
                "(re-run preflight.py with --kernel-cache, or pass --allow-no-p5-forecast)"
            )

    if args.free_space_path is None:
        raise SystemExit("REFUSED: --free-space-path (or WS) is required")
    free_gib = check_free_space(args.free_space_path, args.min_free_gib)
    gpus = check_gpus(
        expected_count=args.expected_gpus,
        power_limit_w=None if args.skip_power_check else args.power_limit_w,
    )
    if args.preflight_only:
        say("GPU_PREFLIGHT_OK " + json.dumps({"free_gib": free_gib, "gpus": gpus}, sort_keys=True))
        return 0

    args.run_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.run_dir / "export.log"
    if log_path.exists():
        raise SystemExit(f"REFUSED: {log_path} already exists; use a fresh --run-dir")
    args.receipt_dir.mkdir(parents=True, exist_ok=True)

    cwd = args.cwd or args.config.resolve().parent
    xdg_cache = args.xdg_cache_home or (cwd / "xdg-cache")
    if args.loop_prefix is None:
        raise SystemExit("REFUSED: --loop-prefix (or WS) is required")
    child_env, stripped, set_vars = build_launch_env(
        dict(os.environ),
        loop_prefix=args.loop_prefix,
        xdg_cache_home=xdg_cache,
        keep_env=tuple(args.keep_env),
    )
    command = [str(args.venv / "bin/python"), str(args.venv / "bin/ignition"), *export_argv]
    launch = {
        "schema": "export-kit-launch/2",
        "created_at": utc_now(),
        "run": str(args.run_dir),
        "command": command,
        "config": str(args.config),
        "kernel_cache": str(args.kernel_cache),
        "kernel_cache_source": str(args.kernel_cache_source) if args.kernel_cache_source else None,
        "core_cache": str(args.core_cache) if args.core_cache else None,
        "core_cache_source": str(args.core_cache_source) if args.core_cache_source else None,
        "reuse_weights": "--reuse-weights" in export_argv,
        "free_gib": free_gib,
        "gpu_preflight": gpus,
        "env_set": set_vars,
        "env_stripped": stripped,
        "env_b12x_flare": {k: v for k, v in child_env.items() if k.startswith(STRIP_ENV_PREFIXES)},
        "preflight_ok": preflight_data.get("ok") if isinstance(preflight_data, dict) else None,
        "p5_cache_forecast": p5_forecast_summary,
    }
    launch_targets = (args.run_dir / "launch.json", args.receipt_dir / "launch.json")
    _write_json(launch_targets, launch)
    if p5_forecast_summary and isinstance(p5_forecast_summary.get("obligations"), dict):
        ob = p5_forecast_summary["obligations"]
        say(
            f"PHASE preflight_p5 tunable={ob.get('tunable')} cached={ob.get('cached')} "
            f"restored_full={ob.get('restored_full')} restored_partial={ob.get('restored_partial')} "
            f"remeasure_cold={ob.get('remeasure_cold')} will_measure={ob.get('will_measure')} "
            f"reuse_pct={ob.get('reuse_pct')}%"
        )

    start = time.monotonic()
    last_log = last_file = last_scan = start
    recent: list[str] = []
    compile_ops: dict[str, int] = {}
    buf = b""
    p5_start: float | None = None
    p5_tuning_start: float | None = None
    p5_first: str | None = None
    p5_last: str | None = None
    p5_300_done = False
    p5_cold_stopped = False
    stalled = False
    is_debug_serve = export_argv[0] == "debug-serve"
    listen_addr: str | None = None
    listen_at: float | None = None
    smoke: dict = {}
    smoke_thread: threading.Thread | None = None
    served_stop = False
    last_disk = start
    disk_low_done = False
    watch_roots = tuple(
        p for p in (args.kernel_cache, args.run_dir, args.core_cache / "staging" if args.core_cache else None)
        if p is not None
    )

    with log_path.open("ab", buffering=0) as log, _KillGroupOnError() as child_guard:
        proc = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            bufsize=0,
        )
        assert proc.stdout is not None
        child_guard.pid = proc.pid
        launch["pid"] = proc.pid
        launch["started_at"] = utc_now()
        _write_json(launch_targets, launch)
        emit_event("start", pid=proc.pid, run=str(args.run_dir))
        say(f"PHASE start pid={proc.pid} run={args.run_dir}")

        last_sig = _activity_signature(watch_roots)
        os.set_blocking(proc.stdout.fileno(), False)
        sel = selectors.DefaultSelector()
        sel.register(proc.stdout, selectors.EVENT_READ)

        def handle_line(raw: bytes) -> None:
            nonlocal last_log, p5_start, p5_tuning_start, p5_first, p5_last, listen_addr, listen_at, smoke_thread
            last_log = time.monotonic()
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if args.echo_log:
                say("  " + line)
            recent.append(line)
            del recent[:-60]
            if P5_RE.search(line) or "b12x ready" in line:
                p5_last = line
                if p5_first is None:
                    p5_first = line
                if (
                    p5_start is not None
                    and p5_tuning_start is None
                    and "b12x ready" not in line
                    and not is_p5_planning_line(line)
                ):
                    p5_tuning_start = last_log
                with (args.run_dir / "p5.jsonl").open("a") as fh:
                    fh.write(json.dumps({"utc": utc_now(), "t": round(last_log - start, 1), "line": line}) + "\n")
            cm = COMPILE_RE.match(line)
            if cm:
                op = cm.group(1)
                compile_ops[op] = compile_ops.get(op, 0) + 1
            parsed_stage = parse_stage_line(line)
            if parsed_stage is not None:
                status, name, detail, label = parsed_stage
                elapsed = round(time.monotonic() - start)
                emit_event("stage", status=status, name=name, detail=detail, elapsed_s=elapsed, compile_ops=dict(compile_ops))
                if status == "FAILED":
                    say(f"PHASE FAILED stage={name!r} detail={detail!r} t={elapsed}")
                elif label:
                    say(
                        f"PHASE {label} done stage={name!r} detail={detail!r} t={elapsed} "
                        f"compile_ops={json.dumps(compile_ops)} last_p5={p5_last!r}"
                    )
                    if label == "P4":
                        p5_start = time.monotonic()
                        say(f"PHASE P5 start t={elapsed}")
            if "Exported cache entry:" in line:
                say(f"PHASE entry {line.strip()}")
            lm = LISTEN_RE.match(line)
            if lm and is_debug_serve and listen_addr is None:
                listen_addr, listen_at = lm.group(1), time.monotonic()
                elapsed = round(listen_at - start)
                emit_event("listening", address=listen_addr, elapsed_s=elapsed)
                say(f"PHASE LISTENING address={listen_addr} t={elapsed} last_p5={p5_last!r}")
                if args.debug_serve_smoke:
                    smoke_thread = threading.Thread(
                        target=lambda: smoke.update(debug_serve_smoke(listen_addr)), daemon=True)
                    smoke_thread.start()

        def terminate_group() -> None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

        def pump(timeout: float) -> bool:
            """Log what the pipe holds within `timeout`; True when bytes were read."""
            nonlocal buf
            got = False
            for key, _ in sel.select(timeout=timeout):
                try:
                    data = os.read(key.fd, 65536)
                except BlockingIOError:
                    continue
                if data:
                    got = True
                    log.write(data)
                    buf += data
                    while b"\n" in buf:
                        raw, buf = buf.split(b"\n", 1)
                        handle_line(raw)
                else:
                    sel.unregister(proc.stdout)
            return got

        while True:
            ready = pump(5)
            now = time.monotonic()
            if p5_start is not None and not p5_300_done and now - p5_start >= 300:
                p5_300_done = True
                say(f"PHASE P5+300s first={p5_first!r} last={p5_last!r} compile_ops={json.dumps(compile_ops)}")
                emit_event("p5_300s", first=p5_first, last=p5_last, compile_ops=dict(compile_ops))
            if (
                not p5_cold_stopped
                and proc.poll() is None
                and p5_cold_stop_should_fire(
                    p5_tuning_start=p5_tuning_start,
                    now=now,
                    threshold_seconds=args.p5_cold_stop_seconds,
                    p5_last=p5_last,
                )
            ):
                p5_cold_stopped = True
                msg = f"{utc_now()} P5 +{args.p5_cold_stop_seconds}s post-planning cold ({p5_last}); stopping\n"
                (args.receipt_dir / "p5-cold.txt").write_text(msg)
                emit_event("p5_cold_stop", seconds=args.p5_cold_stop_seconds, last_p5=p5_last)
                say(f"PHASE P5_COLD_STOP {p5_last}")
                terminate_group()
                break
            if now - last_disk >= 60:
                last_disk = now
                free_now = free_space_gib(args.free_space_path)
                with (args.run_dir / "disk.jsonl").open("a") as fh:
                    fh.write(json.dumps({"utc": utc_now(), "t": round(now - start), "free_gib": free_now}) + "\n")
                if free_now < args.disk_low_gib and not disk_low_done:
                    disk_low_done = True
                    emit_event("disk_low", free_gib=free_now, threshold_gib=args.disk_low_gib)
                    say(f"PHASE DISK_LOW free={free_now}GiB < {args.disk_low_gib}GiB under {args.free_space_path}")
            if listen_at is not None and not served_stop and (smoke_thread is None or not smoke_thread.is_alive()):
                if now - listen_at >= args.debug_serve_hold_seconds:
                    served_stop = True
                    if args.debug_serve_smoke:
                        _write_json((args.run_dir / "smoke.json", args.receipt_dir / "smoke.json"), smoke)
                        say(f"PHASE SMOKE ok={smoke.get('ok')} s={smoke.get('seconds')} "
                            f"content={smoke.get('content')!r} error={smoke.get('error')!r}")
                    emit_event("debug_serve_stop", held_s=round(now - listen_at))
                    say(f"PHASE DEBUG_SERVE_STOP held={round(now - listen_at)}s")
                    terminate_group()
                    break
            if now - last_scan >= 30:
                sig = _activity_signature(watch_roots)
                if sig != last_sig:
                    last_file, last_sig = now, sig
                last_scan = now
            if args.stall_seconds > 0 and now - max(last_log, last_file) >= args.stall_seconds and proc.poll() is None:
                stalled = True
                terminate_group()
                emit_event("stall", seconds=args.stall_seconds, last_lines=recent[-20:])
                say(f"PHASE STALL killed after {args.stall_seconds}s without log or file activity")
                break
            if proc.poll() is not None and not ready:
                break
        # The export can exit between select() and poll() with its last traceback, `flare:` line or
        # faulthandler dump (its own or a peer rank's) still unread in the pipe: read it to EOF.
        # Bounded, since a straggler holding the pipe open is killed with the group below.
        drain_deadline = time.monotonic() + DRAIN_SECONDS
        while sel.get_map() and time.monotonic() < drain_deadline:
            pump(1)
        if buf:
            handle_line(buf)
        rc = proc.wait()
        sel.close()
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    result = {
        "schema": "export-kit-exit/2",
        "run": str(args.run_dir),
        "pid": proc.pid,
        "returncode": rc,
        "stalled": stalled,
        "p5_cold_stopped": p5_cold_stopped,
        "started_at": launch["started_at"],
        "ended_at": utc_now(),
        "wall_seconds": round(time.monotonic() - start, 2),
        "compile_ops": compile_ops,
        "last_p5": p5_last,
        "last_lines": recent,
    }
    if is_debug_serve:
        # The supervisor's own SIGTERM ends a healthy debug-serve: success = listened, smoke (if asked) passed, stopped by us.
        ok = served_stop and (smoke.get("ok") is True or not args.debug_serve_smoke)
        result["debug_serve"] = {"listening": listen_addr, "stopped_by_supervisor": served_stop,
                                 "smoke": smoke or None, "ok": ok}
        rc = 0 if ok else (rc or 1)
    _write_json((args.run_dir / "exit.json", args.receipt_dir / "exit.json"), result)
    emit_event("exit", returncode=rc, stalled=stalled, p5_cold_stopped=p5_cold_stopped)
    say(f"PHASE EXIT rc={rc} wall={result['wall_seconds']:.0f}s")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
