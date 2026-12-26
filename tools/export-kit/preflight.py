#!/usr/bin/env python3
"""CPU-only pre-dispatch gate for fork-main DeepSeek V4.1 `ignition export` and `debug-serve`.

Nothing here opens a GPU or reads checkpoint tensor data.  Before any card is
taken, it checks:

1. Flag currency and concurrency naming (rejects legacy flags such as
   `--split-speculative`, `--packed-grammar`, `--dp-ep-narrow-lanes`,
   `--grammar-continuation`, bare `--max-concurrency` under `--dp-ep`, and
   unrequested `--graph-allow-list` / `--no-weights`).
2. Clean runtime environment (no stray `B12X_*`, `FLARE_*`, or `FLASHINFER_*`
   overrides except names passed one by one with `--allow-env NAME`; trace/debug/
   dump/profile/log names are refused even when named).
3. Source checkout pins (commit + tree SHAs for runtime, recipes, and optional
   FlashInfer mirror/snapshot, clean tracked status unless `--allow-dirty`, and
   a venv whose `ignition`, `hyperflare_recipes`, `b12x`, and `flashinfer`
   imports resolve to those exact pinned trees/commits).
4. For `export`, argv resolution and native `PreparationManifest` validation via
   `ignition.preparation.rebuild_manifest.validate_export_argv` (plus byte and
   entry count bounds parsed from `helios/src/runtime_core/preparation.rs`).
5. Off-card meta-as-CUDA graph-catalog construction (`catalog_dryrun.py`) from
   the pinned venv, catching P4 constructor failures (such as request-capacity
   guards) before GPUs are taken.  Skip only with `--skip-catalog-dryrun`.
6. Off-card P5 tuning cache forecast (`p5_cache_forecast.py`) from the pinned
   venv, computing exact cached / restored / re-measured P5 obligation and
   candidate counts against the given kernel cache (strictly read-only) before
   any `ignition export` or `ignition debug-serve` touches the cards.  Runs
   automatically whenever a kernel cache (or `--compare-baseline`) is supplied;
   skip only with `--skip-p5-forecast`.
7. Optional TOML config checks (`autotune_effort = "default"`, offline
   `hub_cache`, copied `kernel_cache` / `core_cache` distinct from sources, and
   run-scoped `export_staging` / `prefix_cache`), warm cache completeness,
   native `export_reuse_weights` probe, optional seed-core weight-reuse
   comparison (matching `helios::runtime_core::compatible_for_weight_reuse`),
   and optional selector / forward-root provenance checks.

Defaults are loaded from `tools/export-kit/pins.env`.  A predicted fresh
payload is advisory unless `--require-reuse` is given.

Usage: python3 tools/export-kit/preflight.py --argv <argv.json> --venv <venv> [--runtime DIR --recipes DIR] [options]

Exit codes: 0 all enabled hard gates passed; 2 a gate failed or usage/config error
(prints JSON {"ok": false, "failed": ...} on stdout).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

KIT_DIR = Path(__file__).resolve().parent
PINS_ENV_PATH = KIT_DIR / "pins.env"
CATALOG_DRYRUN_PATH = KIT_DIR / "catalog_dryrun.py"
P5_FORECAST_PATH = KIT_DIR / "p5_cache_forecast.py"


def load_pins(path: Path = PINS_ENV_PATH) -> dict[str, str]:
    pins: dict[str, str] = {}
    if not path.is_file():
        return pins
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        pins[key.strip()] = value.strip().strip('"').strip("'")
    return pins


_PINS = load_pins()
RUNTIME_SHA = _PINS.get("RUNTIME_SHA", "")
RUNTIME_TREE = _PINS.get("RUNTIME_TREE", "")
RECIPES_SHA = _PINS.get("RECIPES_SHA", "")
RECIPES_TREE = _PINS.get("RECIPES_TREE", "")
FI_SHA = _PINS.get("FLASHINFER_SHA", "")
FI_TREE = _PINS.get("FLASHINFER_TREE", "")
DEFAULT_MODEL = _PINS.get(
    "EXPORT_MODEL",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170",
)

# Current fork-main weight-reuse keys, matching
# `helios::runtime_core::compatible_for_weight_reuse` (`dp_ep` mode +
# `TARGET_WEIGHT` + `DRAFT_WEIGHT` parameters; deployment/combine flags such as
# `--max-concurrency-per-rank`, `--speculative-token-capacity`, or
# `--ep-hetero-recv-tokens` do NOT invalidate `--reuse-weights`).
WEIGHT_KEYS = (
    "--dp-ep",
    "--ep-expert-layout",
    "--expert-scale-compression",
    "--online-mxfp8",
    "--online-mxfp8-scope",
    "--no-speculation",
    "--draft-head-quantization",
    "--draft-body-quantization",
    "--markov-head-quantization",
)
LEGACY_KEY_ALIASES = {
    "--no-mtp": "--no-speculation",
}
OBSOLETE_FLAGS = {
    "--split-speculative": "use --speculative-schedule split|fused|both",
    "--packed-grammar": "use --packed-grammar-mask",
    "--dp-ep-narrow-lanes": "use --dp-ep-narrow-max-fleet-concurrency N",
    "--grammar-continuation": "removed on current fork main; use --packed-grammar-mask",
}
DP_EP_CONCURRENCY_ERROR = (
    "--max-concurrency is ambiguous with --dp-ep because each DP rank owns independent "
    "request slots and KV cache; pass --max-concurrency-per-rank N instead "
    "(fleet slots = N * world_size; e.g., on 4 GPUs use 64 for 256 fleet slots "
    "or 128 for 512 fleet slots)"
)
DISALLOWED_ENV_PREFIXES = ("B12X_", "FLARE_", "FLASHINFER_")
KIT_ENV_ALLOWLIST = frozenset({"FLASHINFER_REPO", "FLASHINFER_SHA", "FLASHINFER_TREE", "FLARE_BIN"})
# Names that may never be allowlisted: trace/debug output in the export env broke export7s P5 (4 Dec).
DEBUG_ENV_RE = re.compile(r"(^|_)(TRACE|DEBUG|DUMP|PROFILE|PROFILER|LOG|LOGLEVEL|LOG_LEVEL)(_|$)")
HOST_ONLY = {
    "--config",
    "--compile-workers",
    "--verbose",
    "--reuse-weights",
    "--gpus",
    "--no-weights",
}
MANIFEST_LIMITS = {
    "max_arg_bytes": 4 << 20,
    "max_total_arg_bytes": 16 << 20,
    "max_args": 4096,
    "max_list_values": 65536,
}


class Fail(Exception):
    pass


def run(argv: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, env=env)


def _offline_cpu_env(*, pythonpath: str | None = None) -> dict[str, str]:
    env = {
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(Path.home()),
    }
    # Preserve CUDA toolkit / libdevice locator paths (pure filesystem metadata) so
    # off-card `discovery_key` matches live `discoveries_v1` rows on GPU hosts.
    for key in ("CUDA_HOME", "CUDA_PATH", "TRITON_LIBDEVICE_PATH"):
        val = os.environ.get(key)
        if val:
            env[key] = val
    if pythonpath:
        env["PYTHONPATH"] = pythonpath
    return env


def _clean_flag_check_env(env: dict[str, str]) -> dict[str, str]:
    return {
        k: v
        for k, v in sorted(env.items())
        if k.startswith(DISALLOWED_ENV_PREFIXES) and k not in KIT_ENV_ALLOWLIST
    }


def check_clean_env(env: dict[str, str] | None = None, allow: tuple[str, ...] = ()) -> dict[str, str]:
    """Fail on `B12X_*`, `FLARE_*`, or `FLASHINFER_*` overrides not named in `allow`; return the allowed ones set."""
    for name in allow:
        if not name.startswith(DISALLOWED_ENV_PREFIXES):
            raise Fail(f"--allow-env {name}: only B12X_*/FLARE_*/FLASHINFER_* names need allowing")
        if DEBUG_ENV_RE.search(name):
            raise Fail(f"--allow-env {name}: trace/debug/dump/profile/log env vars are never allowed in an export")
    current = dict(os.environ if env is None else env)
    found = {k: v for k, v in _clean_flag_check_env(current).items() if k not in allow}
    if found:
        keys = ", ".join(f"{k}={v!r}" for k, v in found.items())
        raise Fail(f"disallowed runtime tuning override env var(s) set: {keys} (unset, or allow each by name with --allow-env)")
    missing = [name for name in allow if name not in current]
    if missing:
        raise Fail(f"--allow-env names not set in the environment: {', '.join(missing)}")
    return {name: current[name] for name in sorted(allow)}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _flag_present(argv: list[str], flag: str) -> bool:
    prefix = flag + "="
    return any(item == flag or item.startswith(prefix) for item in argv)


def check_argv_flags(argv: list[str], *, allow_graph_allow_list: bool = False, allow_no_weights: bool = False) -> None:
    """Reject stale legacy flag spellings and unrequested catalog truncation."""
    for old_flag, hint in OBSOLETE_FLAGS.items():
        if _flag_present(argv, old_flag):
            raise Fail(f"obsolete export flag {old_flag}: {hint}")
    if not allow_graph_allow_list and _flag_present(argv, "--graph-allow-list"):
        raise Fail("--graph-allow-list must not be passed for full fork-main exports (pass --allow-graph-allow-list to permit)")
    if not allow_no_weights and _flag_present(argv, "--no-weights"):
        raise Fail("--no-weights must not be passed (pass --allow-no-weights to permit)")


def check_selector(selector: Path, argv: list[str], expected_graphs: int, expected_sha: str | None) -> dict:
    """Verify an explicit `--graph-allow-list` selector matches its digest and count."""
    text = selector.read_text().strip()
    names = [name for name in text.split(",") if name]
    got = sha256_file(selector)
    if expected_sha and got != expected_sha:
        raise Fail(f"selector sha256 {got} != pinned {expected_sha}")
    if expected_graphs > 0 and len(names) != expected_graphs:
        raise Fail(f"selector has {len(names)} names, expected {expected_graphs}")
    requested = argv_map(argv).get("--graph-allow-list")
    if requested != text:
        raise Fail("argv --graph-allow-list does not equal the pinned selector")
    return {"count": len(names), "sha256": got}


def check_kernel_cache(kernel_cache: Path, key: str | None = None, *, allow_cold: bool = False) -> dict:
    """Verify warm b12x preparation artifacts (`.json` and/or `.progress.sqlite3`).

    allow_cold (c139673): an empty preparation dir is a deliberate cold tuning store; record it instead of failing.
    """
    db_dir = kernel_cache / "b12x/preparation"
    if not db_dir.is_dir():
        raise Fail(f"missing {db_dir}")
    jsons = sorted(p for p in db_dir.glob("*.json") if p.stat().st_size > 0)
    dbs = sorted(db_dir.glob("*.progress.sqlite3"))
    if key:
        jsons = [p for p in jsons if p.stem == key or p.name == key]
        dbs = [db for db in dbs if db.name == f"{key}.progress.sqlite3"]
    if not jsons and not dbs:
        if not allow_cold:
            raise Fail(f"no non-empty b12x preparation JSON or .progress.sqlite3 files found under {db_dir}")
        return {
            "preparation_dir": str(db_dir),
            "cold_tuning_store": True,
            "has_forwards_dir": (kernel_cache / "forwards").is_dir(),
        }
    db_info = []
    for db in dbs:
        if db.stat().st_size == 0:
            raise Fail(f"preparation database {db.name} is empty")
        wal = db.with_name(db.name + "-wal")
        shm = db.with_name(db.name + "-shm")
        if wal.exists() != shm.exists():
            raise Fail(
                f"incomplete WAL set: wal={wal.name} exists={wal.exists()}, "
                f"shm={shm.name} exists={shm.exists()}"
            )
        db_info.append({
            "database": db.name,
            "bytes": db.stat().st_size,
            "wal_shm": "present" if wal.exists() else "checkpointed",
        })
    return {
        "preparation_dir": str(db_dir),
        "json_files": [p.name for p in jsons],
        "databases": db_info,
        "has_forwards_dir": (kernel_cache / "forwards").is_dir(),
    }


def check_core_cache(core_cache: Path, model_spec: str, *, fresh_model: bool = False) -> dict:
    """Confirm the copied core cache holds the active model ref and carrier file.

    fresh_model (1214 patch, #408): the first export of a model without --reuse-weights converts its weights, so the
    copied core cache has no ref for it yet; record that instead of failing.
    """
    model_id = model_spec.split("@", 1)[0]
    key = model_id.replace("/", "_2F")
    ref_file = core_cache / "refs" / key
    if not ref_file.is_file():
        if fresh_model:
            return {"model": model_id, "ref": None, "fresh_model": True}
        raise Fail(f"missing core cache ref file {ref_file}")
    ref = ref_file.read_text().strip()
    version_dir = core_cache / "models" / key / ref
    carrier = version_dir / "model.safetensors"
    if not ref or not carrier.is_file():
        raise Fail(f"incomplete core cache version: missing {carrier}")
    return {"model": model_id, "ref": ref, "version_dir": str(version_dir)}


def _kernel_cache_from_argv_toml(argv: list[str]) -> Path | None:
    raw = argv_map(argv).get("--config")
    if not raw:
        return None
    toml_path = Path(raw)
    if not toml_path.is_file():
        return None
    try:
        import tomllib
        data = tomllib.loads(toml_path.read_text())
        kc = (data.get("paths") or {}).get("kernel_cache")
        return Path(kc).resolve() if isinstance(kc, str) and kc else None
    except Exception:
        return None


def check_toml(
    toml_path: Path,
    *,
    expected_hub_cache: Path | None = None,
    expected_kernel_cache: Path | None = None,
    expected_core_cache: Path | None = None,
    kernel_cache_source: Path | None = None,
    core_cache_source: Path | None = None,
    run_dir: Path | None = None,
    command_kind: str = "export",
) -> dict:
    """Validate the export/debug-serve TOML uses default autotune effort and isolated cache copies."""
    import tomllib

    if not toml_path.is_file():
        raise Fail(f"missing config TOML {toml_path}")
    data = tomllib.loads(toml_path.read_text())
    effort = (data.get("preparation") or {}).get("autotune_effort")
    if effort != "default":
        raise Fail(f"TOML preparation.autotune_effort must be 'default' (got {effort!r})")
    paths = data.get("paths") or {}

    def req_path(name: str, *, required: bool = True) -> Path | None:
        raw = paths.get(name)
        if not raw or not isinstance(raw, str):
            if required:
                raise Fail(f"TOML paths.{name} is missing")
            return None
        return Path(raw).resolve()

    is_export = command_kind == "export"
    hub = req_path("hub_cache", required=is_export)
    kc = req_path("kernel_cache", required=True)
    core = req_path("core_cache", required=is_export)
    staging = req_path("export_staging", required=is_export)
    prefix = req_path("prefix_cache", required=is_export)
    if expected_hub_cache is not None and hub != expected_hub_cache.resolve():
        raise Fail(f"TOML paths.hub_cache is {hub}, expected {expected_hub_cache.resolve()}")
    if expected_kernel_cache is not None and kc != expected_kernel_cache.resolve():
        raise Fail(f"TOML paths.kernel_cache is {kc}, expected {expected_kernel_cache.resolve()}")
    if expected_core_cache is not None and core != expected_core_cache.resolve():
        raise Fail(f"TOML paths.core_cache is {core}, expected {expected_core_cache.resolve()}")
    if kernel_cache_source is not None and kc is not None and kc == kernel_cache_source.resolve():
        raise Fail(f"TOML paths.kernel_cache points directly at source cache {kc}")
    if core_cache_source is not None and core is not None and core == core_cache_source.resolve():
        raise Fail(f"TOML paths.core_cache points directly at source cache {core}")
    if run_dir is not None and staging is not None and prefix is not None:
        root = run_dir.resolve()
        if staging.parent != root or prefix.parent != root:
            raise Fail(f"TOML export_staging ({staging}) and prefix_cache ({prefix}) must live directly under {root}")
    return {
        "autotune_effort": effort,
        "hub_cache": str(hub) if hub is not None else None,
        "kernel_cache": str(kc) if kc is not None else None,
        "core_cache": str(core) if core is not None else None,
        "export_staging": str(staging) if staging is not None else None,
        "prefix_cache": str(prefix) if prefix is not None else None,
    }


def check_forwards(forwards: Path, manifest: Path | None, expected_count: int) -> dict:
    """Verify an optional forward root contains no donor files and matches its manifest."""
    if not forwards.is_dir():
        raise Fail(f"missing forward root {forwards}")
    for entry in forwards.rglob("*"):
        if "donor" in entry.name.lower():
            raise Fail(f"forward root carries a donor artifact: {entry}")
    bins = sorted(forwards.glob("*.bin"))
    if expected_count > 0 and len(bins) != expected_count:
        raise Fail(f"forward root has {len(bins)} .bin files, expected {expected_count}")
    if manifest is None:
        raise Fail("no --forward-manifest provided for --forwards check")
    wanted = {}
    for line in manifest.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        digest, _, name = line.partition("  ")
        wanted[Path(name).name] = digest
    got = {path.name: sha256_file(path) for path in bins}
    if got != wanted:
        missing = sorted(set(wanted) - set(got))
        extra = sorted(set(got) - set(wanted))
        mismatched = sorted(name for name in set(got) & set(wanted) if got[name] != wanted[name])
        raise Fail(
            f"forward manifest mismatch: missing={missing[:4]} extra={extra[:4]} "
            f"mismatched={mismatched[:4]}"
        )
    return {"count": len(bins), "manifest": str(manifest)}


def git_check_pin(repo: Path, sha: str, tree: str, *, allow_dirty: bool = False, check_head: bool = False) -> dict:
    if not sha or not tree:
        raise Fail(f"missing pinned commit/tree SHA for {repo}")
    resolved = run(["git", "-C", str(repo), "rev-parse", f"{sha}^{{commit}}"])
    if resolved.returncode != 0:
        raise Fail(f"cannot resolve commit {sha} in {repo}: {resolved.stderr.strip()}")
    commit = resolved.stdout.strip()
    got_tree = run(["git", "-C", str(repo), "rev-parse", f"{commit}^{{tree}}"])
    if got_tree.returncode != 0:
        raise Fail(f"cannot resolve tree for {commit} in {repo}: {got_tree.stderr.strip()}")
    tree_sha = got_tree.stdout.strip()
    if tree_sha != tree:
        raise Fail(f"{repo} tree {tree_sha} != pinned {tree}")
    head_sha = None
    if check_head:
        head = run(["git", "-C", str(repo), "rev-parse", "HEAD"])
        if head.returncode != 0:
            raise Fail(f"cannot resolve HEAD in {repo}: {head.stderr.strip()}")
        head_sha = head.stdout.strip()
        if head_sha != commit:
            raise Fail(f"{repo} HEAD {head_sha} != pinned {commit}")
    dirty = run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"])
    if dirty.returncode == 0 and dirty.stdout.strip() and not allow_dirty:
        raise Fail(f"{repo} has uncommitted tracked changes (pass --allow-dirty to override)")
    return {"path": str(repo), "commit": commit, "tree": tree_sha, "head": head_sha}


def argv_map(argv: list[str]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    index = 0
    while index < len(argv):
        item = argv[index]
        if item.startswith("--"):
            if "=" in item:
                key, value = item.split("=", 1)
                out[key] = value
            elif index + 1 < len(argv) and not argv[index + 1].startswith("--"):
                out[item] = argv[index + 1]
                index += 1
            else:
                out[item] = None
        index += 1
    return out


def limits_from_source(runtime: Path) -> dict[str, int]:
    source = runtime / "helios/src/runtime_core/preparation.rs"
    if not source.is_file():
        return dict(MANIFEST_LIMITS)
    text = source.read_text()

    def value(name: str, default: int) -> int:
        match = re.search(rf"const {name}: usize = ([0-9_]+)(?: << ([0-9]+))?;", text)
        if not match:
            return default
        number = int(match.group(1).replace("_", ""))
        return number << int(match.group(2)) if match.group(2) else number

    return {
        "max_arg_bytes": value("MAX_REPRODUCTION_ARG_BYTES", MANIFEST_LIMITS["max_arg_bytes"]),
        "max_total_arg_bytes": value("MAX_REPRODUCTION_ARGS_BYTES", MANIFEST_LIMITS["max_total_arg_bytes"]),
        "max_args": value("MAX_REPRODUCTION_ARGS", MANIFEST_LIMITS["max_args"]),
        "max_list_values": value("MAX_LIST_VALUES", MANIFEST_LIMITS["max_list_values"]),
    }


def validate_manifest(venv: Path, argv: list[str], recipe_module: str, *, pythonpath: str | None = None) -> dict:
    """Resolve the export argv to its canonical manifest on CPU and validate it natively."""
    python = venv / "bin/python"
    script = (
        "import importlib, json, sys\n"
        "from ignition.preparation.rebuild_manifest import validate_export_argv\n"
        "recipe = importlib.import_module(sys.argv[2])\n"
        "argv = json.load(open(sys.argv[1]))\n"
        "m = validate_export_argv(argv, recipes=(recipe.RECIPE,), gpus=None,\n"
        "  free_gib=95, capability=(12, 0), prog='ignition')\n"
        "a = m['reproduction_args']\n"
        "print(json.dumps({'ok': True, 'reproduction_args': a, 'count': len(a),\n"
        "  'max': max(map(len, a)) if a else 0, 'total': sum(map(len, a)),\n"
        "  'parameters': len(m.get('parameters') or []),\n"
        "  'parameter_entries': m.get('parameters') or []}))\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        argv_file = Path(tmp) / "argv.json"
        argv_file.write_text(json.dumps(argv))
        done = run([str(python), "-c", script, str(argv_file), recipe_module], env=_offline_cpu_env(pythonpath=pythonpath))
    if done.returncode != 0:
        raise Fail("manifest validation failed: " + (done.stderr or done.stdout).strip()[-1000:])
    lines = [line for line in done.stdout.splitlines() if line.strip().startswith("{")]
    if not lines:
        raise Fail("manifest validation printed no JSON")
    resolved = json.loads(lines[-1])
    args = resolved.pop("reproduction_args")
    allow = argv_map(args).get("--graph-allow-list") or ""
    resolved["graph_allow_list_count"] = len([x for x in allow.split(",") if x])
    resolved["reproduction_args_count"] = resolved.pop("count")
    resolved["max_reproduction_arg_bytes"] = resolved.pop("max")
    resolved["total_reproduction_args_bytes"] = resolved.pop("total")
    resolved["argv"] = args
    return resolved


def _resolve_publisher_json(
    publisher_json: Path | None,
    *,
    config_path: Path | None = None,
    core_cache: Path | None = None,
) -> Path | None:
    candidates: list[Path] = []
    if publisher_json is not None:
        candidates.append(publisher_json)
    if config_path is not None:
        candidates.append(config_path.parent / "development-publisher.json")
    if core_cache is not None:
        candidates.append(core_cache.parent / "development-publisher.json")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def check_reuse_probe(
    venv: Path,
    core_cache: Path,
    hub_cache: Path,
    model_spec: str,
    *,
    config_path: Path | None = None,
    publisher_json: Path | None = None,
    pythonpath: str | None = None,
) -> int:
    """Invoke `flare_heliopause.export_reuse_weights` off-card to verify the seed core loads."""
    model_id = model_spec.split("@", 1)[0]
    pub_path = _resolve_publisher_json(publisher_json, config_path=config_path, core_cache=core_cache)
    code = (
        "import json, sys\n"
        "from types import SimpleNamespace\n"
        "from ignition.cli.config import Configuration\n"
        "from ignition.cli.publishing import _public_profiles\n"
        "import flare_heliopause\n"
        "cfg = Configuration.load(sys.argv[1])\n"
        "dev_pub = sys.argv[4] or None\n"
        "ns = SimpleNamespace(publisher_keys=[], development_publisher=dev_pub)\n"
        "profiles = json.dumps(_public_profiles(ns, cfg))\n"
        "src = flare_heliopause.export_reuse_weights(sys.argv[2], sys.argv[3], profiles)\n"
        "print(len(src.metadata()))\n"
    )
    if config_path is not None and config_path.is_file():
        done = run(
            [str(venv / "bin/python"), "-c", code, str(config_path), str(core_cache), model_id, str(pub_path or "")],
            env=_offline_cpu_env(pythonpath=pythonpath),
        )
    else:
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "reuse-probe.toml"
            probe.write_text(f'[paths]\nhub_cache = "{hub_cache}"\ncore_cache = "{core_cache}"\n')
            done = run(
                [str(venv / "bin/python"), "-c", code, str(probe), str(core_cache), model_id, str(pub_path or "")],
                env=_offline_cpu_env(pythonpath=pythonpath),
            )
    out = done.stdout.strip().splitlines()
    if done.returncode != 0 or not out or not out[-1].isdigit():
        raise Fail("reuse weights probe failed: " + (done.stderr or done.stdout).strip()[-1000:])
    return int(out[-1])


def run_catalog_dryrun(
    venv: Path,
    argv: list[str],
    *,
    model_config: Path | None = None,
    allow_missing_config: bool = False,
    capability: str = "12.0",
    pythonpath: str | None = None,
    script_path: Path = CATALOG_DRYRUN_PATH,
) -> dict:
    """Run the off-card meta-as-CUDA graph-catalog constructor dry-run inside `venv`."""
    python = venv / "bin/python"
    with tempfile.TemporaryDirectory() as tmp:
        argv_file = Path(tmp) / "argv.json"
        argv_file.write_text(json.dumps(argv))
        cmd = [str(python), str(script_path), "--argv", str(argv_file), "--capability", capability]
        if model_config is not None:
            cmd.extend(("--model-config", str(model_config)))
        if allow_missing_config:
            cmd.append("--allow-missing-config")
        done = run(cmd, env=_offline_cpu_env(pythonpath=pythonpath))
    lines = [line for line in done.stdout.splitlines() if line.strip().startswith("{")]
    if not lines:
        raise Fail(
            f"catalog dry-run exited {done.returncode} with no JSON output: "
            + (done.stderr or done.stdout).strip()[-1000:]
        )
    payload = json.loads(lines[-1])
    if done.returncode != 0 or not payload.get("ok"):
        first = (payload.get("failures") or [{}])[0]
        summary = f"{first.get('stage', 'unknown')}: {first.get('error_type', 'Error')}: {first.get('message', '')}"
        raise Fail(f"catalog dry-run failed ({summary})")
    return payload


def run_p5_cache_forecast(
    venv: Path,
    argv: list[str],
    *,
    kernel_cache: Path | None = None,
    hub_cache: Path | None = None,
    compare_baseline: Path | None = None,
    model_config: Path | None = None,
    allow_missing_config: bool = False,
    capability: str | None = None,
    sm_count: int | None = None,
    workers: int | None = None,
    max_remeasure_obligations: int | None = None,
    min_reuse_pct: float | None = None,
    pythonpath: str | None = None,
    script_path: Path = P5_FORECAST_PATH,
    forecast_out: Path | None = None,
) -> dict:
    """Run the off-card read-only P5 tuning cache forecast inside `venv`."""
    python = venv / "bin/python"
    with tempfile.TemporaryDirectory() as tmp:
        argv_file = Path(tmp) / "argv.json"
        argv_file.write_text(json.dumps(argv))
        cmd = [str(python), str(script_path), "--argv", str(argv_file)]
        if kernel_cache is not None:
            cmd.extend(("--kernel-cache", str(kernel_cache)))
        if hub_cache is not None:
            cmd.extend(("--hub-cache", str(hub_cache)))
        if compare_baseline is not None:
            cmd.extend(("--compare-baseline", str(compare_baseline)))
        if model_config is not None:
            cmd.extend(("--model-config", str(model_config)))
        if allow_missing_config:
            cmd.append("--allow-missing-config")
        if capability is not None:
            cmd.extend(("--capability", capability))
        if sm_count is not None:
            cmd.extend(("--sm-count", str(sm_count)))
        if workers is not None:
            cmd.extend(("--workers", str(workers)))
        if max_remeasure_obligations is not None:
            cmd.extend(("--max-remeasure-obligations", str(max_remeasure_obligations)))
        if min_reuse_pct is not None:
            cmd.extend(("--min-reuse-pct", str(min_reuse_pct)))
        done = run(cmd, env=_offline_cpu_env(pythonpath=pythonpath))
    lines = [line for line in done.stdout.splitlines() if line.strip().startswith("{")]
    if not lines:
        raise Fail(
            f"p5 cache forecast exited {done.returncode} with no JSON output: "
            + (done.stderr or done.stdout).strip()[-1000:]
        )
    payload = json.loads(lines[-1])
    if forecast_out is not None:
        forecast_out.parent.mkdir(parents=True, exist_ok=True)
        forecast_out.write_text(json.dumps(payload, indent=1) + "\n")
    if done.returncode != 0 or not payload.get("ok"):
        gate_failures = payload.get("gate_failures")
        if gate_failures:
            raise Fail("p5 cache forecast gate failed: " + "; ".join(str(x) for x in gate_failures))
        msg = payload.get("message") or (done.stderr or done.stdout).strip()[-500:]
        err_type = payload.get("error_type", "Error")
        raise Fail(f"p5 cache forecast failed ({err_type}: {msg})")
    # Return concise summary for preflight.json while preserving full report in forecast_out.
    summary = {k: v for k, v in payload.items() if k != "remeasure_obligations"}
    rem = payload.get("remeasure_obligations") or []
    summary["remeasure_obligations_count"] = len(rem)
    summary["remeasure_obligations_sample"] = rem[:25]
    if forecast_out is not None:
        summary["full_report"] = str(forecast_out)
    return summary


def inspect_core(flare: Path, core: Path) -> dict:
    done = run([str(flare), "models", "inspect", str(core), "--memory-map", "--json", "--unverified"])
    if done.returncode != 0:
        raise Fail(f"cannot inspect seed core {core}: {done.stderr.strip()[-500:]}")
    return json.loads(done.stdout)


def parse_gpu_count(spec: str | None) -> int | None:
    """Count distinct GPU ordinals in a `--gpus` spec such as `0-3` or `0,1,2,3`."""
    if not spec:
        return None
    ordinals: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            return None
        if "-" in token:
            lo_s, _, hi_s = token.partition("-")
            if "-" in hi_s or not (lo_s.isdigit() and hi_s.isdigit()):
                return None
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                return None
            ordinals.update(range(lo, hi + 1))
        elif token.isdigit():
            ordinals.add(int(token))
        else:
            return None
    return len(ordinals) if ordinals else None


def _parse_positive_int_flag(args: dict[str, str | None], flag: str) -> int:
    raw = args.get(flag)
    if raw is None or not raw.isdigit() or int(raw) < 1:
        raise Fail(f"{flag} must be a positive integer (got {raw!r})")
    return int(raw)


def summarize_concurrency(argv: list[str], *, resolved_argv: list[str] | None = None) -> dict:
    """Enforce DP-EP per-rank concurrency flag naming and compute fleet slot width."""
    args = argv_map(argv)
    dp_ep = _flag_present(argv, "--dp-ep")
    has_bare = _flag_present(argv, "--max-concurrency")
    has_per_rank = _flag_present(argv, "--max-concurrency-per-rank")
    if has_per_rank and not dp_ep:
        raise Fail("--max-concurrency-per-rank requires --dp-ep")
    if dp_ep and has_bare:
        raise Fail(DP_EP_CONCURRENCY_ERROR)

    world_size = parse_gpu_count(args.get("--gpus"))
    narrow_raw = args.get("--dp-ep-narrow-max-fleet-concurrency")
    narrow_max = int(narrow_raw) if narrow_raw and narrow_raw.isdigit() else None
    resolved_map = argv_map(resolved_argv) if resolved_argv is not None else {}

    if dp_ep:
        if has_per_rank:
            per_rank: int | None = _parse_positive_int_flag(args, "--max-concurrency-per-rank")
            source = "flag"
        else:
            raw_resolved = resolved_map.get("--max-concurrency-per-rank") or resolved_map.get("--max-concurrency")
            if raw_resolved and raw_resolved.isdigit() and int(raw_resolved) >= 1:
                per_rank = int(raw_resolved)
                source = "resolved"
            else:
                per_rank = None
                source = "default"
        fleet = per_rank * world_size if per_rank is not None and world_size is not None else None
        fleet_tag = f"c{fleet}" if fleet is not None else None
        if per_rank is not None and fleet is not None:
            summary = f"{per_rank}/rank · C{fleet} fleet (DP{world_size}-EP{world_size})"
        elif per_rank is not None:
            summary = f"{per_rank}/rank (DP-EP; GPU count unspecified)"
        elif world_size is not None:
            summary = f"default/rank (DP{world_size}-EP{world_size}; pass --max-concurrency-per-rank)"
        else:
            summary = "default/rank (DP-EP; pass --max-concurrency-per-rank)"
        suggested_tag = None
        if world_size is not None and fleet is not None:
            suggested_tag = f"dp{world_size}ep{world_size}-c{fleet}"
            if narrow_max:
                suggested_tag += f"-n{narrow_max}"
        return {
            "mode": "dp-ep",
            "world_size": world_size,
            "max_concurrency_per_rank": per_rank,
            "max_concurrency_source": source,
            "fleet_concurrency": fleet,
            "fleet_tag": fleet_tag,
            "dp_ep_narrow_max_fleet_concurrency": narrow_max,
            "suggested_package_tag": suggested_tag,
            "summary": summary,
        }

    if has_bare:
        fleet = _parse_positive_int_flag(args, "--max-concurrency")
        source = "flag"
    else:
        raw_resolved = resolved_map.get("--max-concurrency")
        if raw_resolved and raw_resolved.isdigit() and int(raw_resolved) >= 1:
            fleet = int(raw_resolved)
            source = "resolved"
        else:
            fleet = None
            source = "default"
    fleet_tag = f"c{fleet}" if fleet is not None else None
    if fleet is not None and world_size is not None:
        summary = f"C{fleet} (TP{world_size})"
    elif fleet is not None:
        summary = f"C{fleet}"
    else:
        summary = "default"
    return {
        "mode": "tp",
        "world_size": world_size,
        "max_concurrency_per_rank": None,
        "max_concurrency_source": source,
        "fleet_concurrency": fleet,
        "fleet_tag": fleet_tag,
        "dp_ep_narrow_max_fleet_concurrency": None,
        "suggested_package_tag": None,
        "summary": summary,
    }


def _weight_signature(argv: list[str]) -> dict[str, str | None]:
    args = argv_map(argv)
    present_bool_flags = {"--dp-ep", "--online-mxfp8", "--no-speculation"}
    sig: dict[str, str | None] = {}
    for key in WEIGHT_KEYS:
        if key in present_bool_flags:
            sig[key] = "true" if key in args else None
        else:
            sig[key] = args.get(key)
    for legacy, canonical in LEGACY_KEY_ALIASES.items():
        if sig.get(canonical) is None and legacy in args:
            sig[canonical] = "true" if canonical in present_bool_flags else args.get(legacy)
    # Normalize defaults so omitting an explicit default flag matches writing it verbatim.
    if sig["--dp-ep"] == "true" and sig["--ep-expert-layout"] is None:
        sig["--ep-expert-layout"] = "interleaved"
    if sig["--online-mxfp8"] is None:
        sig["--online-mxfp8-scope"] = None
    elif sig["--online-mxfp8-scope"] is None:
        sig["--online-mxfp8-scope"] = "all"
    return sig


def _unwrap_manifest_value(value: object) -> object:
    if isinstance(value, dict) and len(value) == 1:
        k, v = next(iter(value.items()))
        if k in ("bool_value", "int_value", "uint_value", "float_value", "string_value"):
            return v
        if k == "list_value" and isinstance(v, dict):
            return [_unwrap_manifest_value(item) for item in (v.get("values") or [])]
    return value


# Exact `PreparationParameterScope` enum numbering from
# `helios/proto/runtime_core.proto` (`UNSPECIFIED=0`, `DEPLOYMENT=1`,
# `COMBINE=2`, `TARGET_WEIGHT=3`, `DRAFT_WEIGHT=4`), matching the short
# strings rendered by `helios/src/runtime_core/preparation.rs::preparation_json`.
_PARAM_SCOPE_BY_INT: dict[int, str] = {
    0: "unspecified",
    1: "deployment",
    2: "combine",
    3: "target_weight",
    4: "draft_weight",
}
_VALID_PARAM_SCOPES: frozenset[str] = frozenset(_PARAM_SCOPE_BY_INT.values())


def _normalize_param_scope(scope: object) -> str | None:
    if isinstance(scope, bool):
        return None
    if isinstance(scope, int):
        return _PARAM_SCOPE_BY_INT.get(scope)
    if not isinstance(scope, str):
        return None
    normalized = scope.strip().lower()
    if normalized.startswith("preparation_parameter_scope_"):
        normalized = normalized[len("preparation_parameter_scope_"):]
    return normalized if normalized in _VALID_PARAM_SCOPES else None


def _scope_param_slices(
    entries: list[dict],
) -> tuple[bool | str, dict[str, object], dict[str, object], list[dict[str, object]]]:
    # Mirror `helios/src/runtime_core/preparation.rs::dp_ep_flag` and
    # `find_deployment_parameter`: `dp_ep` must appear at most once with
    # `DEPLOYMENT` scope and a JSON boolean (`preparation_value_json` always
    # renders `BoolValue` as `true`/`false`, never `0`/`1`); non-bool, wrong
    # scope, or duplicate entries fail closed as `"malformed"`. Any entry whose
    # `scope` is unrecognized (for example a future enum spelling such as
    # `PreparationParameterScope.TARGET_WEIGHT` or an unknown wire integer) is
    # recorded in `unknown_scopes` so `compare_weight_reuse` fails closed
    # instead of silently dropping weight-affecting parameters.
    dp_ep: bool | str = False
    dp_ep_seen = False
    target: dict[str, object] = {}
    draft: dict[str, object] = {}
    unknown_scopes: list[dict[str, object]] = []
    for item in entries:
        key = item.get("key")
        raw_scope = item.get("scope")
        scope = _normalize_param_scope(raw_scope)
        val = _unwrap_manifest_value(item.get("value"))
        if scope is None:
            unknown_scopes.append({"key": key, "scope": raw_scope})
            if key == "dp_ep":
                dp_ep = "malformed"
                dp_ep_seen = True
            continue
        if key == "dp_ep":
            if dp_ep_seen or scope != "deployment" or not isinstance(val, bool):
                dp_ep = "malformed"
            else:
                dp_ep = val
            dp_ep_seen = True
        elif scope == "target_weight" and isinstance(key, str):
            target[key] = val
        elif scope == "draft_weight" and isinstance(key, str):
            draft[key] = val
    return dp_ep, target, draft, unknown_scopes


def compare_weight_reuse(
    seed_core: dict,
    requested_argv: list[str],
    *,
    requested_parameters: list[dict] | None = None,
) -> tuple[str, dict[str, dict[str, object]]]:
    """Predict `--reuse-weights` compatibility matching `helios::runtime_core::compatible_for_weight_reuse`.

    When both seed `core.json` and the resolved request carry scoped `parameters`,
    compares `dp_ep`, `target_weight`, and `draft_weight` slices directly (allowing
    a target-only request with empty `draft_weight` to reuse a seed that also has
    draft weights).  If either side carries scoped `parameters` with an unrecognized
    scope, fails closed as `fresh-payload` even when the other side is omitted (for
    example `--allow-missing-native-validator`).  Falls back to normalized
    `WEIGHT_KEYS` argv flags otherwise.
    """
    seed_prep = seed_core.get("preparation") or {}
    seed_params = seed_prep.get("parameters")
    has_seed_params = isinstance(seed_params, list) and bool(seed_params)
    has_req_params = isinstance(requested_parameters, list) and bool(requested_parameters)
    if has_seed_params and has_req_params:
        s_dp, s_target, s_draft, s_unknown = _scope_param_slices(seed_params)
        r_dp, r_target, r_draft, r_unknown = _scope_param_slices(requested_parameters)
        differing: dict[str, dict[str, object]] = {}
        if s_unknown or r_unknown:
            differing["unrecognized_scope"] = {
                "seed": s_unknown,
                "requested": r_unknown,
            }
        if s_dp == "malformed" or r_dp == "malformed" or s_dp != r_dp:
            differing["dp_ep"] = {"seed": s_dp, "requested": r_dp}
        for key in sorted(set(s_target) | set(r_target)):
            if s_target.get(key) != r_target.get(key):
                differing[f"target_weight:{key}"] = {
                    "seed": s_target.get(key),
                    "requested": r_target.get(key),
                }
        if r_draft:
            for key in sorted(set(s_draft) | set(r_draft)):
                if s_draft.get(key) != r_draft.get(key):
                    differing[f"draft_weight:{key}"] = {
                        "seed": s_draft.get(key),
                        "requested": r_draft.get(key),
                    }
        return ("fresh-payload" if differing else "ok"), differing

    s_unknown = _scope_param_slices(seed_params)[3] if has_seed_params else []
    r_unknown = _scope_param_slices(requested_parameters)[3] if has_req_params else []
    if s_unknown or r_unknown:
        return "fresh-payload", {
            "unrecognized_scope": {
                "seed": s_unknown,
                "requested": r_unknown,
            }
        }

    requested = requested_signature(requested_argv)
    seed = seed_signature(seed_core)
    differing = {}
    for key in WEIGHT_KEYS:
        if key == "--no-speculation" and requested[key] == "true" and seed[key] is None:
            # Target-only export can reuse target weights from a seed that also has a draft.
            continue
        if seed[key] != requested[key]:
            differing[key] = {"seed": seed[key], "requested": requested[key]}
    return ("fresh-payload" if differing else "ok"), differing


def seed_signature(core_json: dict) -> dict[str, str | None]:
    prep = core_json.get("preparation") or {}
    return _weight_signature(list(prep.get("reproduction_args") or []))


def requested_signature(argv: list[str]) -> dict[str, str | None]:
    return _weight_signature(argv)


def _path_under(file_path: str, root: Path) -> bool:
    return str(Path(file_path).resolve()).startswith(str(root.resolve()) + os.sep)


def main(cli_argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--argv", required=True, type=Path,
                        help="JSON file holding the ignition argv (starting with 'export' or 'debug-serve')")
    parser.add_argument("--runtime", type=Path,
                        default=Path(os.environ["RUNTIME_REPO"]) if os.environ.get("RUNTIME_REPO") else None,
                        help="git checkout used for the runtime pin check (or RUNTIME_REPO)")
    parser.add_argument("--runtime-src", type=Path, default=None,
                        help="detached source snapshot the venv imports (default: --runtime)")
    parser.add_argument("--runtime-sha", default=os.environ.get("RUNTIME_SHA", RUNTIME_SHA))
    parser.add_argument("--runtime-tree", default=os.environ.get("RUNTIME_TREE", RUNTIME_TREE))
    parser.add_argument("--recipes", type=Path,
                        default=Path(os.environ["RECIPES_REPO"]) if os.environ.get("RECIPES_REPO") else None,
                        help="git checkout used for the recipes pin check (or RECIPES_REPO)")
    parser.add_argument("--recipes-src", type=Path, default=None,
                        help="detached source snapshot the venv imports (default: --recipes)")
    parser.add_argument("--recipes-sha", default=os.environ.get("RECIPES_SHA", RECIPES_SHA))
    parser.add_argument("--recipes-tree", default=os.environ.get("RECIPES_TREE", RECIPES_TREE))
    parser.add_argument("--flashinfer", type=Path, default=None,
                        help="optional git checkout used for the FlashInfer pin/tree check")
    parser.add_argument("--fi-sha", default=os.environ.get("FLASHINFER_SHA", FI_SHA))
    parser.add_argument("--fi-tree", default=os.environ.get("FLASHINFER_TREE", FI_TREE))
    parser.add_argument("--venv", type=Path, required=True)
    parser.add_argument("--pythonpath", default=None,
                        help="optional PYTHONPATH forwarded to off-card probes (for dry-running scratch worktrees)")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="allow uncommitted tracked edits in the checked git repos")
    parser.add_argument("--allow-env", action="append", default=[], metavar="NAME",
                        help="allow this one B12X_*/FLARE_*/FLASHINFER_* env var (repeatable; trace/debug names refused)")
    parser.add_argument("--allow-graph-allow-list", action="store_true",
                        help="permit --graph-allow-list in the export argv")
    parser.add_argument("--allow-no-weights", action="store_true",
                        help="permit --no-weights in the export argv")
    parser.add_argument("--allow-missing-native-validator", action="store_true",
                        help="skip flare_heliopause native manifest validation on CPU hosts without the compiled extension")
    parser.add_argument("--allow-missing-config", action="store_true",
                        help="ignore a missing --config TOML during the off-card catalog dry-run")
    parser.add_argument("--allow-cold-tuning-store", action="store_true",
                        help="accept a --kernel-cache whose b12x/preparation dir is empty (P5 selects everything fresh)")
    parser.add_argument("--skip-catalog-dryrun", action="store_true",
                        help="skip the off-card meta-as-CUDA graph-catalog dry-run")
    parser.add_argument("--skip-p5-forecast", action="store_true",
                        help="skip the off-card read-only P5 tuning cache forecast")
    parser.add_argument("--require-p5-forecast", action="store_true",
                        help="run p5_cache_forecast.py even when no --kernel-cache is supplied")
    parser.add_argument("--compare-baseline", type=Path, default=None,
                        help="optional synthetic baseline JSON forwarded to p5_cache_forecast.py")
    parser.add_argument("--p5-forecast-out", type=Path, default=None,
                        help="optional path to write the full p5_cache_forecast.py JSON report")
    parser.add_argument("--sm-count", type=int, default=None,
                        help="optional target SM count forwarded to p5_cache_forecast.py")
    parser.add_argument("--p5-workers", type=int, default=None,
                        help="optional CompilePool worker count forwarded to p5_cache_forecast.py")
    parser.add_argument("--max-remeasure-obligations", type=int, default=None,
                        help="fail (exit 2) when P5 forecast predicts more than N re-measured obligations")
    parser.add_argument("--min-reuse-pct", type=float, default=None,
                        help="fail (exit 2) when P5 zero-measurement reuse %% is below PCT")
    parser.add_argument("--model-config", type=Path, default=None,
                        help="optional checkpoint config.json forwarded to catalog_dryrun.py and p5_cache_forecast.py")
    parser.add_argument("--capability", default="12.0",
                        help="synthetic compute capability major.minor for off-card dry-runs (default: 12.0)")
    parser.add_argument("--config", type=Path, default=None, help="export TOML to validate")
    parser.add_argument("--hub-cache", type=Path, default=None, help="expected TOML hub_cache path")
    parser.add_argument("--run-dir", type=Path, default=None, help="expected parent of export_staging and prefix_cache")
    parser.add_argument("--kernel-cache", type=Path, default=None)
    parser.add_argument("--kernel-cache-source", type=Path, default=None,
                        help="source kernel cache that --kernel-cache / TOML must not point at")
    parser.add_argument("--preparation-key", default=None,
                        help="optional b12x preparation filename stem when filtering multiple entries")
    parser.add_argument("--core-cache", type=Path, default=None)
    parser.add_argument("--core-cache-source", type=Path, default=None,
                        help="source core cache that --core-cache / TOML must not point at")
    parser.add_argument("--publisher-json", type=Path, default=None,
                        help="optional development-publisher.json forwarded to the reuse-weights probe")
    parser.add_argument("--flare", type=Path, default=None,
                        help="optional native flare binary used to inspect --seed-core")
    parser.add_argument("--seed-core", type=Path, default=None,
                        help="optional seed core version dir for weight-signature comparison")
    parser.add_argument("--reuse-weights", action="store_true",
                        help="run reuse-weights probe (when --core-cache is given) and optional seed signature diff")
    parser.add_argument("--selector", type=Path, default=None,
                        help="optional graph allow-list selector file")
    parser.add_argument("--expected-graphs", type=int, default=0)
    parser.add_argument("--selector-sha256", default=None)
    parser.add_argument("--forwards", type=Path, default=None)
    parser.add_argument("--forward-manifest", type=Path, default=None,
                        help="sha256sum lines of forward .bin files when --forwards is checked")
    parser.add_argument("--forward-count", type=int, default=0)
    parser.add_argument("--recipe", default="hyperflare_recipes.recipes.deepseek41.recipe")
    parser.add_argument("--expected-torch", default=None,
                        help="optional exact torch.__version__ requirement (e.g. 2.14.1+cu132)")
    parser.add_argument("--expected-fleet-concurrency", type=int, default=None,
                        help="fail (exit 2) unless computed fleet concurrency equals N (e.g. 512 for 128/rank on 4 GPUs)")
    parser.add_argument("--require-reuse", action="store_true",
                        help="fail (exit 2) when the seed signature predicts a fresh payload")
    args = parser.parse_args(cli_argv)
    gates: dict[str, bool] = {}
    detail: dict = {}
    try:
        argv = json.loads(args.argv.read_text())
        if not argv or argv[0] not in ("export", "debug-serve"):
            raise Fail("argv file must hold a list starting with 'export' or 'debug-serve'")
        command_kind = argv[0]
        detail["command"] = command_kind
        model_spec = argv[1] if len(argv) > 1 and not argv[1].startswith("--") else DEFAULT_MODEL
        if args.expected_fleet_concurrency is not None and args.expected_fleet_concurrency < 1:
            raise Fail("--expected-fleet-concurrency must be a positive integer")
        detail["tuning_env"] = check_clean_env(allow=tuple(args.allow_env))
        gates["clean_env"] = True
        check_argv_flags(
            argv,
            allow_graph_allow_list=args.allow_graph_allow_list or args.selector is not None,
            allow_no_weights=args.allow_no_weights,
        )
        gates["current_flags"] = True
        concurrency = summarize_concurrency(argv)
        detail["concurrency"] = concurrency
        if (
            args.expected_fleet_concurrency is not None
            and concurrency["fleet_concurrency"] is not None
            and concurrency["fleet_concurrency"] != args.expected_fleet_concurrency
        ):
            raise Fail(
                f"fleet concurrency mismatch: got {concurrency['summary']}, "
                f"expected C{args.expected_fleet_concurrency}"
            )
        gates["dp_ep_concurrency_flag"] = True
        if args.runtime is None:
            raise Fail("--runtime (or RUNTIME_REPO) is required: git checkout of the runtime pin")
        if args.recipes is None:
            raise Fail("--recipes (or RECIPES_REPO) is required: git checkout of the recipes pin")

        pins_detail = {
            "runtime": git_check_pin(args.runtime, args.runtime_sha, args.runtime_tree, allow_dirty=args.allow_dirty),
            "recipes": git_check_pin(args.recipes, args.recipes_sha, args.recipes_tree, allow_dirty=args.allow_dirty),
        }
        runtime_src = args.runtime_src or args.runtime
        recipes_src = args.recipes_src or args.recipes
        if args.runtime_src is not None and args.runtime_src.resolve() != args.runtime.resolve():
            pins_detail["runtime_src"] = git_check_pin(
                args.runtime_src, args.runtime_sha, args.runtime_tree, allow_dirty=args.allow_dirty, check_head=True
            )
        if args.recipes_src is not None and args.recipes_src.resolve() != args.recipes.resolve():
            pins_detail["recipes_src"] = git_check_pin(
                args.recipes_src, args.recipes_sha, args.recipes_tree, allow_dirty=args.allow_dirty, check_head=True
            )
        if args.flashinfer is not None:
            pins_detail["flashinfer"] = git_check_pin(
                args.flashinfer, args.fi_sha, args.fi_tree, allow_dirty=args.allow_dirty
            )
            gates["flashinfer_tree"] = True
        detail["pins"] = pins_detail
        gates["runtime_tree"] = True
        gates["recipes_tree"] = True

        python = args.venv / "bin/python"
        probe_code = (
            "import importlib, importlib.metadata as md, json\n"
            "import b12x, flashinfer, hyperflare_recipes, ignition, torch\n"
            "fi_commit = None\n"
            "try:\n"
            "    from flashinfer import _build_meta\n"
            "    fi_commit = getattr(_build_meta, '__git_commit__', None)\n"
            "except ImportError:\n"
            "    pass\n"
            "if fi_commit is None:\n"
            "    fi_commit = getattr(flashinfer, '__git_commit__', None)\n"
            "hp_file = None\n"
            "validator = False\n"
            "try:\n"
            "    hp = importlib.import_module('flare_heliopause')\n"
            "    hp_file = getattr(hp, '__file__', None)\n"
            "    validator = hasattr(hp, 'export_validate_preparation_manifest')\n"
            "except ImportError:\n"
            "    pass\n"
            "versions = {}\n"
            "for pkg in ('torch', 'triton', 'transformers', 'nvidia-cutlass-dsl',\n"
            "            'apache-tvm-ffi', 'cuda-python', 'cuda-bindings',\n"
            "            'flashinfer-python', 'flare-heliopause'):\n"
            "    try:\n"
            "        versions[pkg] = md.version(pkg)\n"
            "    except md.PackageNotFoundError:\n"
            "        versions[pkg] = None\n"
            "print(json.dumps({'ignition': ignition.__file__,\n"
            "  'recipes': hyperflare_recipes.__file__,\n"
            "  'flashinfer': flashinfer.__file__,\n"
            "  'b12x': b12x.__file__,\n"
            "  'flare_heliopause': hp_file,\n"
            "  'fi_commit': fi_commit,\n"
            "  'torch': torch.__version__,\n"
            "  'versions': versions,\n"
            "  'validator': validator}))\n"
        )
        probe = run([str(python), "-c", probe_code], env=_offline_cpu_env(pythonpath=args.pythonpath))
        if probe.returncode != 0:
            raise Fail("venv import probe failed: " + (probe.stderr or probe.stdout).strip()[-800:])
        probe_lines = [line for line in probe.stdout.splitlines() if line.strip().startswith("{")]
        if not probe_lines:
            raise Fail("venv import probe printed no JSON")
        imports = json.loads(probe_lines[-1])
        detail["imports"] = imports
        gates["ignition_in_runtime"] = _path_under(imports["ignition"], runtime_src)
        gates["recipes_in_src"] = _path_under(imports["recipes"], recipes_src)
        if args.fi_sha:
            if imports["fi_commit"] not in (None, "", "unknown"):
                gates["flashinfer_pin"] = imports["fi_commit"] == args.fi_sha
            elif args.flashinfer is not None:
                git_check_pin(args.flashinfer, args.fi_sha, args.fi_tree, allow_dirty=args.allow_dirty, check_head=True)
                gates["flashinfer_pin"] = (
                    _path_under(imports["flashinfer"], args.flashinfer)
                    and _path_under(imports["b12x"], args.flashinfer)
                )
            else:
                gates["flashinfer_pin"] = False
        if args.expected_torch:
            gates["torch_version"] = imports["torch"] == args.expected_torch

        effective_argv = list(argv)
        requested_parameters: list[dict] | None = None
        if command_kind == "debug-serve":
            detail["manifest"] = {"skipped": True, "reason": "debug-serve does not emit an export manifest"}
        elif imports["validator"]:
            gates["native_validator"] = True
            limits = limits_from_source(runtime_src)
            validation = validate_manifest(args.venv, argv, args.recipe, pythonpath=args.pythonpath)
            effective_argv = validation["argv"]
            requested_parameters = validation.pop("parameter_entries", None)
            concurrency = summarize_concurrency(argv, resolved_argv=effective_argv)
            detail["concurrency"] = concurrency
            if (
                args.expected_fleet_concurrency is not None
                and concurrency["fleet_concurrency"] != args.expected_fleet_concurrency
            ):
                raise Fail(
                    f"fleet concurrency mismatch: got {concurrency['summary']}, "
                    f"expected C{args.expected_fleet_concurrency}"
                )
            detail["manifest"] = validation
            detail["limits"] = limits
            gates["manifest_ok"] = bool(validation.get("ok"))
            gates["arg_count"] = validation.get("reproduction_args_count", 0) <= limits["max_args"]
            gates["arg_bytes"] = validation.get("max_reproduction_arg_bytes", 0) <= limits["max_arg_bytes"]
            gates["arg_total_bytes"] = validation.get("total_reproduction_args_bytes", 0) <= limits["max_total_arg_bytes"]
            gates["list_values"] = validation.get("graph_allow_list_count", 0) <= limits["max_list_values"]
        elif args.allow_missing_native_validator:
            detail["manifest"] = {"skipped": True, "reason": "flare_heliopause extension not installed"}
        else:
            raise Fail(
                "venv lacks flare_heliopause.export_validate_preparation_manifest "
                "(rebuild via tools/export-kit/build_venv.sh, or pass --allow-missing-native-validator off-host)"
            )

        if not args.skip_catalog_dryrun:
            dry = run_catalog_dryrun(
                args.venv,
                argv,
                model_config=args.model_config,
                allow_missing_config=args.allow_missing_config,
                capability=args.capability,
                pythonpath=args.pythonpath,
            )
            detail["catalog_dryrun"] = dry
            gates["catalog_dryrun"] = True

        if args.config is not None:
            detail["config"] = check_toml(
                args.config,
                expected_hub_cache=args.hub_cache,
                expected_kernel_cache=args.kernel_cache,
                expected_core_cache=args.core_cache,
                kernel_cache_source=args.kernel_cache_source,
                core_cache_source=args.core_cache_source,
                run_dir=args.run_dir,
                command_kind=command_kind,
            )
            gates["config_toml"] = True
        if args.selector is not None:
            detail["selector"] = check_selector(args.selector, effective_argv, args.expected_graphs, args.selector_sha256)
            gates["selector"] = True
        if args.kernel_cache is not None:
            if args.kernel_cache_source and args.kernel_cache.resolve() == args.kernel_cache_source.resolve():
                raise Fail(f"--kernel-cache points directly at source cache {args.kernel_cache}")
            detail["kernel_cache"] = check_kernel_cache(args.kernel_cache, args.preparation_key,
                                                        allow_cold=args.allow_cold_tuning_store)
            gates["kernel_cache"] = True
        if args.core_cache is not None:
            if args.core_cache_source and args.core_cache.resolve() == args.core_cache_source.resolve():
                raise Fail(f"--core-cache points directly at source cache {args.core_cache}")
            detail["core_cache"] = check_core_cache(args.core_cache, model_spec, fresh_model=not args.reuse_weights)
            gates["core_cache"] = True
        if args.forwards is not None:
            detail["forwards"] = check_forwards(args.forwards, args.forward_manifest, args.forward_count)
            gates["forwards"] = True

        # Off-card read-only P5 tuning cache forecast (enforced whenever a kernel cache
        # or comparison baseline is supplied, for both `export` and `debug-serve`).
        effective_kc: Path | None = args.kernel_cache
        if effective_kc is None and isinstance(detail.get("config"), dict):
            raw_kc = detail["config"].get("kernel_cache")
            if raw_kc:
                effective_kc = Path(raw_kc)
        if effective_kc is None:
            effective_kc = _kernel_cache_from_argv_toml(argv)
        if not args.skip_p5_forecast and (
            effective_kc is not None or args.compare_baseline is not None or args.require_p5_forecast
        ):
            p5_report = run_p5_cache_forecast(
                args.venv,
                argv,
                kernel_cache=effective_kc,
                hub_cache=args.hub_cache,
                compare_baseline=args.compare_baseline,
                model_config=args.model_config,
                allow_missing_config=args.allow_missing_config,
                capability=args.capability if effective_kc is None else None,
                sm_count=args.sm_count,
                workers=args.p5_workers,
                max_remeasure_obligations=args.max_remeasure_obligations,
                min_reuse_pct=args.min_reuse_pct,
                pythonpath=args.pythonpath,
                forecast_out=args.p5_forecast_out,
            )
            detail["p5_cache_forecast"] = p5_report
            gates["p5_cache_forecast"] = True
        elif args.skip_p5_forecast:
            detail["p5_cache_forecast"] = {"skipped": True, "reason": "--skip-p5-forecast"}

        if command_kind == "debug-serve":
            detail["reuse"] = {"prediction": "skipped", "reason": "debug-serve does not reuse export weights"}
        elif args.reuse_weights:
            reuse_detail: dict = {"prediction": "unchecked"}
            if args.core_cache is not None and imports["validator"]:
                if args.hub_cache is not None:
                    hub_cache = args.hub_cache
                elif os.environ.get("HUB_CACHE"):
                    hub_cache = Path(os.environ["HUB_CACHE"])
                else:
                    raise Fail("--reuse-weights needs --hub-cache or HUB_CACHE")
                reuse_detail["probe_metadata_bytes"] = check_reuse_probe(
                    args.venv,
                    args.core_cache,
                    hub_cache,
                    model_spec,
                    config_path=args.config,
                    publisher_json=args.publisher_json,
                    pythonpath=args.pythonpath,
                )
                gates["reuse_probe"] = True
            if args.seed_core is not None and args.flare is not None:
                core = inspect_core(args.flare, args.seed_core)
                prediction, differing = compare_weight_reuse(
                    core,
                    effective_argv,
                    requested_parameters=requested_parameters,
                )
                reuse_detail.update({
                    "seed": str(args.seed_core),
                    "seed_source_identity": (core.get("preparation") or {}).get("source_identity"),
                    "differing_weight_keys": differing,
                    "prediction": prediction,
                })
                weights = []
                largest = []
                for rank in core.get("ranks") or []:
                    allocations = rank.get("allocations") or []
                    for alloc in allocations:
                        if alloc.get("name") == "device-311":
                            weights.append({
                                "rank": rank.get("rank"),
                                "nbytes": alloc.get("nbytes"),
                                "address": alloc.get("address"),
                            })
                    if allocations:
                        top = max(allocations, key=lambda a: a.get("nbytes") or 0)
                        largest.append({"rank": rank.get("rank"), "name": top.get("name"), "nbytes": top.get("nbytes")})
                detail["device_311"] = weights
                detail["largest_allocation"] = largest
            elif args.require_reuse:
                raise Fail("--require-reuse needs --seed-core and --flare to compare seed weight signature")
            detail["reuse"] = reuse_detail
        else:
            detail["reuse"] = {"prediction": "skipped", "reason": "fresh payload requested (no --reuse-weights)"}
    except Fail as exc:
        print(json.dumps({"ok": False, "failed": str(exc)}, indent=1))
        return 2
    except (OSError, ValueError, KeyError) as exc:
        print(json.dumps({"ok": False, "failed": f"{type(exc).__name__}: {exc}"}, indent=1))
        return 2
    ok = all(gates.values())
    print(json.dumps({"ok": ok, "gates": gates, "detail": detail}, indent=1))
    if not ok or (args.require_reuse and detail["reuse"]["prediction"] != "ok"):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
