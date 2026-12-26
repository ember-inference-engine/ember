#!/usr/bin/env python3
"""Off-card P4 compile sweep: compile every b12x program P4 would compile, collecting all failures.

Drives the same off-card catalog declaration as `p5_cache_forecast.py` (meta-as-CUDA, no device
opened), configures every coalesced obligation exactly as `b12x.preparation.session` does, and
gathers the compile jobs P4 builds for it: the selected config of fixed/override/default
obligations and every candidate of tunable ones, plus the per-rank rewrite of collective
(`comm.pcie`) jobs for peer ranks. Unique jobs are compiled in spawned offline compiler workers
(`b12x._lib.compile_pool._initialize_worker`: CUDA hidden, target described by arguments), one
job per task, so one failure never stops the sweep. Each job's outcome is appended to
`<out>/jobs.jsonl`; `<out>/summary.json` groups failures by factory and error.

Programs whose source and arguments already compiled hit the compile disk cache
(`B12X_COMPILE_CACHE_DIR`, keyed by source fingerprint + arguments); point it at a scratch copy of
the kernel cache's `b12x/` (or pass `--seed-compile-cache <dir>` to copy/reflink into an isolated
scratch directory) so hits are skipped like in P4 and nothing is written into the export's caches.

Per-PR fork CI extensions (opt-in, 100% backwards-compatible with the builder CLI):
  - `--seed-compile-cache <dir>`: seed an isolated per-PR compile cache from a read-only warm tree
  - `--changed-files` / `--git-diff` + `--repo {flashinfer,recipes}`: diff-scoped factory selection
    via `tools/premerge-gate/diff_gate.py` (fails closed to full sweep on shared/core files)
  - `--markdown-summary <path>`: write a Forgejo/GitHub step-summary Markdown report
  - `--fail-fast-distinct <N>`: stop once N distinct failure signatures have been recorded

This covers P4 obligation and post-tune finalize compilation; P5 measurement is not exercised.
For off-card CPU TorchDynamo fullgraph verification of "Compile model forwards", run
`tools/export-kit/forward_trace_check.py` (invoked automatically as Stage 4 by
`tools/premerge-gate/run-fork-ci.sh --repo recipes`).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import inspect
from itertools import zip_longest
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import re
import shutil
import stat
import subprocess
import sys
import time
import traceback

KIT_DIR = Path(__file__).resolve().parent
PREMERGE_GATE_DIR = KIT_DIR.parent / "premerge-gate"


def _compile_one(payload: bytes) -> dict:
    """Run one compile job in an initialized offline compiler worker; never raises."""
    import torch
    from b12x._lib.compile_plan import _planning_artifacts, serialized_compilations
    from b12x._lib.program_cache import evict_unretained

    job = pickle.loads(payload)
    started = time.monotonic()
    out = {"job": hashlib.sha256(payload).hexdigest()[:16], "factory": job.factory}
    try:
        with serialized_compilations():
            result = job.invoke()
            if any(True for _ in _planning_artifacts(result)):
                raise RuntimeError(
                    f"compile factory returned an unresolved planning stub: {job.factory}"
                )
        if torch.cuda.is_initialized():
            raise RuntimeError("compiler worker initialized CUDA while compiling artifacts")
        del result
        evict_unretained(())
        out["status"] = "ok"
    except BaseException as error:  # noqa: BLE001 - every failure is a result here
        out["status"] = "error"
        out["error_type"] = type(error).__name__
        out["error"] = str(error)[:4000]
        out["traceback_tail"] = traceback.format_exc()[-3000:]
        out["args"] = repr(job.args)[:600]
        out["kwargs"] = repr(job.kwargs)[:600]
    out["seconds"] = round(time.monotonic() - started, 3)
    return out


def _error_key(row: dict) -> str:
    first = (row.get("error") or "").strip().splitlines()
    text = " ".join(line.strip() for line in first[:3])
    return f"{row['factory']} | {row.get('error_type')}: {text[:400]}"


def _make_tree_user_writable(root: Path) -> None:
    """Ensure copied scratch caches from read-only seed mounts accept worker writes."""
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        try:
            mode = dp.stat().st_mode
            if not (mode & stat.S_IWUSR):
                os.chmod(dp, mode | stat.S_IWUSR | stat.S_IXUSR)
        except OSError:
            pass
        for name in filenames:
            fp = dp / name
            if fp.is_symlink():
                continue
            try:
                mode = fp.stat().st_mode
                if not (mode & stat.S_IWUSR):
                    os.chmod(fp, mode | stat.S_IWUSR)
            except OSError:
                pass
        for dname in dirnames:
            sub = dp / dname
            if sub.is_symlink():
                continue
            try:
                mode = sub.stat().st_mode
                if not (mode & stat.S_IWUSR):
                    os.chmod(sub, mode | stat.S_IWUSR | stat.S_IXUSR)
            except OSError:
                pass


def _copy_tree_reflink_or_copy(src: Path, dst: Path) -> None:
    """Populate `dst` from `src`, preferring CoW reflink and ensuring writable scratch."""
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    cp_bin = shutil.which("cp")
    copied = False
    if cp_bin:
        proc = subprocess.run(
            [cp_bin, "-a", "--reflink=auto", str(src), str(dst)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            copied = True
        elif dst.exists():
            _make_tree_user_writable(dst)
            shutil.rmtree(dst, ignore_errors=True)
    if not copied:
        shutil.copytree(src, dst)
    _make_tree_user_writable(dst)


def _paths_overlap(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def seed_compile_cache(
    seed_root: Path,
    compile_cache_dir: Path,
    triton_cache_dir: Path,
) -> dict[str, str]:
    """Seed isolated `compile_cache_dir` / `triton_cache_dir` from a read-only warm seed root.

    Refuses if any target resolves inside or overlaps `--seed-compile-cache`
    so the shared warm cache is never mutated by a PR run.
    """
    seed_resolved = seed_root.resolve()
    if not seed_resolved.is_dir():
        raise FileNotFoundError(f"seed compile cache directory does not exist: {seed_root}")

    seed_b12x = seed_resolved / "b12x"
    seed_triton = seed_resolved / "triton"
    dst_b12x = compile_cache_dir.resolve()
    dst_triton = triton_cache_dir.resolve()

    if _paths_overlap(dst_b12x, seed_resolved) or _paths_overlap(dst_triton, seed_resolved):
        raise ValueError(
            "REFUSED: compile/triton cache target overlaps --seed-compile-cache; "
            "use an isolated scratch directory"
        )

    seeded: dict[str, str] = {}
    if seed_b12x.is_dir() and not compile_cache_dir.exists():
        _copy_tree_reflink_or_copy(seed_b12x, compile_cache_dir)
        seeded["b12x"] = str(seed_b12x)
    else:
        compile_cache_dir.mkdir(parents=True, exist_ok=True)

    if seed_triton.is_dir() and not triton_cache_dir.exists():
        _copy_tree_reflink_or_copy(seed_triton, triton_cache_dir)
        seeded["triton"] = str(seed_triton)
    else:
        triton_cache_dir.mkdir(parents=True, exist_ok=True)
    return seeded


def resolve_pr_factory_filter(
    *,
    explicit_factory: str | None,
    repo: str | None,
    changed_files: list[str],
    git_diff: str | None,
    repo_root: Path,
    flashinfer_root: Path | None,
) -> tuple[str | None, str, list[str]]:
    """Resolve `(factory_regex, p4_scope, resolved_files)` for a P4 sweep.

    - Explicit `--factory` always wins (`p4_scope="explicit"`).
    - When `--repo` is supplied with `--changed-files` or `--git-diff`, consults
      `tools/premerge-gate/diff_gate.py` so PRs compile only affected factories
      and fail closed to `"full"` on shared/core/unmapped files.
    - Otherwise returns `(None, "full", [])` (full sweep).
    """
    if explicit_factory:
        return explicit_factory, "explicit", list(changed_files)
    if not repo and not changed_files and not git_diff:
        return None, "full", []
    if not repo:
        raise ValueError("--repo is required when using --changed-files or --git-diff")

    if str(PREMERGE_GATE_DIR) not in sys.path:
        sys.path.insert(0, str(PREMERGE_GATE_DIR))
    import diff_gate

    files = list(changed_files)
    if git_diff:
        files.extend(diff_gate._git_diff_files(repo_root, git_diff))

    fi_root = flashinfer_root
    if fi_root is None and repo == "flashinfer":
        if (repo_root / "flashinfer" / "experimental" / "b12x").is_dir():
            fi_root = repo_root

    plan = diff_gate.plan_gate(repo, files, flashinfer_root=fi_root)
    return plan.p4_factory_filter, plan.p4_scope, plan.changed_files


def render_markdown_summary(summary: dict) -> str:
    """Render a concise Forgejo/GitHub Actions Markdown summary for `summary.json`."""
    status = summary.get("status") or {}
    ok = int(status.get("ok", 0))
    errors = int(status.get("error", 0))
    selected = int(summary.get("selected_jobs", 0))
    compiled = int(summary.get("compiled_jobs", 0))
    distinct = int(summary.get("distinct_failures", 0))
    seconds = summary.get("compile_seconds", 0.0)
    scope = summary.get("p4_scope", "full")
    verdict = "PASS" if errors == 0 else "FAIL"

    lines = [
        f"## CPU P4 Compile Gate: {verdict}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Scope | `{scope}` |",
        f"| Selected jobs | `{selected}` |",
        f"| Compiled jobs | `{compiled}` (`{ok}` ok, `{errors}` error) |",
        f"| Distinct failure signatures | `{distinct}` |",
        f"| Compile wall time | `{seconds}s` |",
    ]
    if summary.get("factory_filter"):
        filt = str(summary["factory_filter"])
        if len(filt) > 160:
            filt = filt[:157] + "..."
        lines.append(f"| Factory filter | `{filt}` |")
    if summary.get("fail_fast_stopped"):
        lines.append("| Early stop | `fail-fast-distinct` threshold reached |")

    failures = summary.get("failures") or []
    if failures:
        lines.extend(
            [
                "",
                "### Distinct P4 Compile Failures",
                "",
                "| Count | Factory & Error | Sample Origins |",
                "|---:|---|---|",
            ]
        )
        for item in failures[:20]:
            key = str(item.get("key", "")).replace("|", "\\|").replace("\n", " ")
            if len(key) > 220:
                key = key[:217] + "..."
            origins = ", ".join(str(o) for o in (item.get("origins") or [])[:3]).replace(
                "|", "\\|"
            )
            lines.append(f"| {item.get('count', 0)} | `{key}` | {origins} |")
    lines.append("")
    return "\n".join(lines)


def collect_finalize_jobs(
    session,
    cfg,
    detected,
    peer_ranks: set[int] | None,
    *,
    add,
    counts: Counter,
    compile_job_cls=None,
    mhc_overlap_mod=None,
    mhc_mod=None,
) -> None:
    """Collect offline CompileJobs for post-tune `session._finalizers` kernel compiles.

    Some recipe components (notably `PreparedSplitLaggedMhc` and
    `PreparedFusedMhcAllReducePostYNorm` in `hyperflare_recipes.components.mhc_overlap`)
    defer b12x compilation until `session.tune()` runs registered finalizers after P5,
    outside `session._recorded_requests` / P4 obligations (Refs #2479, c139997/c139998).
    Walking `session._finalizers` here ensures CPU P4 sweeps instantiate and compile
    every reachable finalize-time kernel variant (including both `emit_mxfp8` states when
    an un-tuned expert plan may select prequantized MXFP8 in P5).
    """
    callbacks: list[object] = []
    callbacks.extend(getattr(session, "_finalizers", ()) or ())
    scratch_arena = getattr(session, "_scratch_arena", None)
    if scratch_arena is not None:
        callbacks.extend(getattr(scratch_arena, "_finalizers", ()) or ())
    if not callbacks:
        return

    seen_owners: set[int] = set()
    devices = getattr(cfg, "devices", ()) or ()

    def _compile_job_type():
        nonlocal compile_job_cls
        if compile_job_cls is None:
            from b12x._lib.compile_pool import CompileJob

            compile_job_cls = CompileJob
        return compile_job_cls

    def _mhc_overlap_module():
        nonlocal mhc_overlap_mod
        if mhc_overlap_mod is None:
            import hyperflare_recipes.components.mhc_overlap as mod

            mhc_overlap_mod = mod
        return mhc_overlap_mod

    def _mhc_module():
        nonlocal mhc_mod
        if mhc_mod is None:
            import b12x.norm.mhc as mod

            mhc_mod = mod
        return mhc_mod

    def _owner_ordinal(owner) -> int:
        dev = getattr(owner, "device", None)
        idx = getattr(dev, "index", None)
        return int(detected.ordinal) if idx is None else int(idx)

    def _emit_mxfp8_states(owner) -> list[bool]:
        base = bool(getattr(owner, "emit_mxfp8", False))
        experts = getattr(owner, "experts", None)
        if experts is not None and not getattr(experts, "integrated_routing", False):
            return sorted({base, True})
        return [base]

    for cb in callbacks:
        owner = getattr(cb, "__self__", None)
        if owner is None:
            continue
        owner_id = id(owner)
        if owner_id in seen_owners:
            continue
        cls_name = type(owner).__name__
        if cls_name == "PreparedSplitLaggedMhc":
            seen_owners.add(owner_id)
            counts["finalize_callbacks"] += 1
            cj = _compile_job_type()
            overlap = _mhc_overlap_module()
            mhc = _mhc_module()
            ordinal = _owner_ordinal(owner)
            tokens = int(owner.tokens)
            hidden = int(owner.hidden)
            norm_dtype = owner.weights.norm.dtype
            live_gating = bool(getattr(owner, "live_tokens_gating", False))
            compile_post_y_fn = getattr(mhc, "compile_cluster_post_y_norm", None)
            supports_mma = bool(
                compile_post_y_fn is not None
                and overlap._compile_supports_emit_mxfp8_mma(compile_post_y_fn)
            )
            if bool(getattr(owner, "compile_post_y", True)):
                cluster_size = int(overlap._cluster_size_for_tokens(tokens))
                for emit_mxfp8 in _emit_mxfp8_states(owner):
                    kwargs: dict[str, object] = {
                        "cluster_size": cluster_size,
                        "emit_mxfp8": emit_mxfp8,
                    }
                    if (
                        emit_mxfp8
                        and bool(getattr(owner, "emit_mxfp8_mma", False))
                        and supports_mma
                    ):
                        kwargs["emit_mxfp8_mma"] = True
                    if live_gating:
                        kwargs["has_live_tokens"] = True
                    job = cj.create(
                        "b12x.norm.mhc._split_lagged:compile_cluster_post_y_norm",
                        ordinal,
                        hidden,
                        bool(owner.pre_only),
                        float(owner.norm_eps),
                        norm_dtype,
                        **kwargs,
                    )
                    add(
                        ordinal,
                        job,
                        f"finalize PreparedSplitLaggedMhc tokens={tokens} cs={cluster_size} mxfp8={int(emit_mxfp8)}",
                    )
                    counts["finalize_job_refs"] += 1

            bucket = overlap._fn_sinkhorn_bucket(tokens)
            fn_kwargs: dict[str, object] = {}
            if bucket is not None:
                fn_kwargs["max_tokens"] = int(bucket)
            if live_gating:
                fn_kwargs["has_live_tokens"] = True
            fn_job = cj.create(
                "b12x.norm.mhc._split_lagged:compile_readonly_fn_sinkhorn",
                ordinal,
                hidden,
                float(owner.rms_eps),
                float(owner.hc_eps),
                int(owner.sinkhorn_iters),
                **fn_kwargs,
            )
            add(
                ordinal,
                fn_job,
                f"finalize PreparedSplitLaggedMhc fn_sinkhorn tokens={tokens} bucket={bucket}",
            )
            counts["finalize_job_refs"] += 1

        elif cls_name == "PreparedFusedMhcAllReducePostYNorm":
            seen_owners.add(owner_id)
            counts["finalize_callbacks"] += 1
            cj = _compile_job_type()
            overlap = _mhc_overlap_module()
            mhc = _mhc_module()
            base_ordinal = _owner_ordinal(owner)
            tokens = int(owner.tokens)
            hidden = int(owner.hidden)
            world_size = int(owner.world_size)
            base_rank = int(owner.rank)
            norm_dtype = owner.weights.norm.dtype
            ar_cluster_size = int(overlap._allreduce_cluster_size_for_tokens(tokens))
            extra_kwargs: dict[str, object] = {}
            compile_ar_fn = getattr(mhc, "compile_cluster_allreduce_post_y_norm", None)
            if compile_ar_fn is not None:
                try:
                    params = inspect.signature(compile_ar_fn).parameters
                except (TypeError, ValueError):
                    params = ()
                if "transport" in params:
                    extra_kwargs["transport"] = owner._transport()
            ranks_to_emit = [base_rank]
            for r in range(world_size):
                if r == base_rank or (peer_ranks is not None and r not in peer_ranks):
                    continue
                ranks_to_emit.append(r)
            for r in ranks_to_emit:
                rank_ordinal = (
                    base_ordinal
                    if r == base_rank
                    else (int(devices[r]) if 0 <= r < len(devices) else int(r))
                )
                for emit_mxfp8 in _emit_mxfp8_states(owner):
                    for dev_sel, bias in ((False, 0), (True, 0), (True, 1)):
                        job = cj.create(
                            "b12x.norm.mhc._split_lagged:compile_cluster_allreduce_post_y_norm",
                            rank_ordinal,
                            hidden,
                            world_size,
                            r,
                            float(owner.norm_eps),
                            norm_dtype,
                            cluster_size=ar_cluster_size,
                            emit_mxfp8=emit_mxfp8,
                            has_addend=bool(owner.has_addend),
                            device_slot_selection=dev_sel,
                            slot_bias=int(bias) & 1 if dev_sel else 0,
                            release_dependents=bool(owner.release_dependents),
                            **extra_kwargs,
                        )
                        add(
                            rank_ordinal,
                            job,
                            f"finalize PreparedFusedMhcAllReducePostYNorm tokens={tokens} cs={ar_cluster_size} rank={r} mxfp8={int(emit_mxfp8)}",
                        )
                        counts["finalize_job_refs"] += 1


def collect_jobs(
    argv: list[str],
    *,
    kernel_cache: Path | None,
    ranks: str,
    include_finalizers: bool = True,
) -> tuple[dict, dict]:
    """Return ({ordinal: {payload: job}}, {payload: [origin, ...]}) for every P4 compile job."""
    if str(KIT_DIR) not in sys.path:
        sys.path.insert(0, str(KIT_DIR))
    import p5_cache_forecast as f5
    from b12x.preparation._efficiency import AutotuneEffort
    from b12x.preparation.session import _Obligation, _declaration_key, _expand_requests

    if kernel_cache is None:
        kernel_cache = f5._kernel_cache_from_toml(f5._extract_config_path(argv))
    det_cc, det_sm = f5.detect_cache_silicon(kernel_cache)
    capability = det_cc or (12, 0)
    sm_count = det_sm or f5.DEFAULT_SM_COUNT
    session, cfg, _command, detected = f5.collect_p5_session(
        argv, capability=capability, sm_count=sm_count
    )
    expanded, _ = _expand_requests(tuple(session._recorded_requests.values()))
    groups = f5._fast_coalesce_requests(expanded)

    by_ordinal: dict[int, dict[bytes, object]] = defaultdict(dict)
    origins: dict[bytes, list[str]] = defaultdict(list)
    counts = Counter()
    enum_cache: dict = {}
    peer_ranks = None if ranks == "all" else {int(r) for r in ranks.split(",") if r}

    def add(ordinal: int, job, origin: str) -> None:
        payload = pickle.dumps(job, protocol=5)
        by_ordinal[ordinal].setdefault(payload, job)
        if len(origins[payload]) < 4:
            origins[payload].append(origin)
        counts["job_refs"] += 1

    for group in groups:
        req = next((item for item in group if item.benchmark_call is not None), group[0])
        plan = req.plan
        conf = plan.contract.configure(
            plan.query, device=detected.identity, override=plan.override, search=True
        )
        if conf.pinned is not None:
            configs, kind = [conf.pinned], "override"
        elif conf.space is not None and conf.space.autotune_effort is AutotuneEffort.OFF:
            configs, kind = [conf.default], "default"
        else:
            dk = _declaration_key(plan)
            if dk not in enum_cache:
                ob = _Obligation(req, conf, requests=(req,))
                it = plan.contract.iterate(conf)
                while not it.done:
                    try:
                        cand = it.step()
                    except StopIteration:
                        break
                    if cand is not None:
                        ob.candidates.append(cand)
                enum_cache[dk] = [config for _assignment, config in ob.candidates]
            configs = enum_cache[dk]
            kind = "fixed" if len(configs) <= 1 else "tunable"
        counts[f"obligations_{kind}"] += 1
        counts["configs"] += len(configs)
        component = getattr(plan, "component_id", "?")
        for config in configs:
            jobs = tuple(plan._compile_jobs(config, detected))
            origin = f"{component} {req.name} ({kind})"
            for job in jobs:
                add(detected.ordinal, job, origin)
            if req.collective is None:
                continue
            for r in req.collective.ranks:
                if r == 0 or (peer_ranks is not None and r not in peer_ranks):
                    continue
                ordinal = int(cfg.devices[r]) if 0 <= r < len(cfg.devices) else int(r)
                for job in jobs:
                    add(
                        ordinal,
                        f5._rewrite_collective_job_for_rank(job, r, ordinal),
                        f"{origin} rank {r}",
                    )
    if include_finalizers:
        collect_finalize_jobs(
            session,
            cfg,
            detected,
            peer_ranks,
            add=add,
            counts=counts,
        )
    meta = {
        "capability": list(capability),
        "sm_count": sm_count,
        "detected": detected,
        "counts": dict(counts),
        "unique_jobs_by_ordinal": {str(o): len(j) for o, j in sorted(by_ordinal.items())},
    }
    return {"by_ordinal": by_ordinal, "origins": origins, "meta": meta}, meta


def write_summary(
    out: Path,
    meta: dict,
    done: int,
    total: int,
    status: Counter,
    failed_by_factory_type: Counter,
    by_error: dict[str, dict],
    started: float,
    final: bool = False,
    *,
    fail_fast_stopped: bool = False,
) -> dict:
    summary = {
        **meta,
        "final": final,
        "selected_jobs": total,
        "compiled_jobs": done,
        "status": dict(status),
        "failed_jobs_by_factory_and_type": dict(failed_by_factory_type.most_common()),
        "distinct_failures": len(by_error),
        "compile_seconds": round(time.monotonic() - started, 1),
        "failures": [
            {
                "key": k,
                "count": v["count"],
                "origins": v["origins"],
                "error": v["example"].get("error"),
                "traceback_tail": v["example"].get("traceback_tail"),
                "args": v["example"].get("args"),
                "kwargs": v["example"].get("kwargs"),
            }
            for k, v in sorted(by_error.items(), key=lambda kv: -kv[1]["count"])
        ],
    }
    if fail_fast_stopped:
        summary["fail_fast_stopped"] = True
    tmp = out / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    tmp.replace(out / "summary.json")
    return summary


def _select_payloads(
    by_ordinal: dict[int, dict[bytes, object]],
    *,
    factory_regex: str | None,
    limit: int,
) -> dict[int, list[bytes]]:
    factory_re = re.compile(factory_regex) if factory_regex else None
    selected: dict[int, list[bytes]] = {}
    for ordinal, jobs in sorted(by_ordinal.items()):
        # Round-robin across factories so every factory compiles early and distinct failures surface fast.
        lanes: dict[str, list[bytes]] = defaultdict(list)
        for payload, job in jobs.items():
            if factory_re is None or factory_re.search(job.factory):
                lanes[job.factory].append(payload)
        ordered = [p for batch in zip_longest(*lanes.values()) for p in batch if p is not None]
        selected[ordinal] = ordered[:limit] if limit else ordered
    return selected


def run(args: argparse.Namespace) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    for item in args.env:
        key, _, value = item.partition("=")
        os.environ[key] = value

    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    factory_regex, p4_scope, resolved_files = resolve_pr_factory_filter(
        explicit_factory=args.factory,
        repo=args.repo,
        changed_files=list(args.changed_files or []),
        git_diff=args.git_diff,
        repo_root=args.repo_root,
        flashinfer_root=args.flashinfer_root,
    )

    if p4_scope == "none":
        if args.allow_empty_selection:
            summary = {
                "final": True,
                "p4_scope": "none",
                "factory_filter": None,
                "changed_files": resolved_files,
                "selected_jobs": 0,
                "compiled_jobs": 0,
                "status": {"ok": 0},
                "failed_jobs_by_factory_and_type": {},
                "distinct_failures": 0,
                "compile_seconds": 0.0,
                "failures": [],
            }
            (out / "summary.json").write_text(
                json.dumps(summary, indent=1) + "\n", encoding="utf-8"
            )
            if args.markdown_summary:
                args.markdown_summary.parent.mkdir(parents=True, exist_ok=True)
                args.markdown_summary.write_text(
                    render_markdown_summary(summary), encoding="utf-8"
                )
            print("P4C skipped (p4_scope=none, no on-path kernel/recipe changes)", flush=True)
            return 0
        err_msg = (
            "diff-scoped selection resolved p4_scope=none (0 on-path P4 factories); "
            "pass --allow-empty-selection to skip docs/test-only diffs cleanly"
        )
        key = f"p4_compile_check | EmptySelectionError: {err_msg}"
        summary = write_summary(
            out,
            {
                "p4_scope": "none",
                "factory_filter": None,
                "changed_files": resolved_files,
            },
            done=0,
            total=0,
            status=Counter({"error": 1}),
            failed_by_factory_type=Counter({"p4_compile_check | EmptySelectionError": 1}),
            by_error={
                key: {"count": 1, "origins": [], "example": {"error": err_msg}}
            },
            started=time.monotonic(),
            final=True,
        )
        if args.markdown_summary:
            args.markdown_summary.parent.mkdir(parents=True, exist_ok=True)
            args.markdown_summary.write_text(
                render_markdown_summary(summary), encoding="utf-8"
            )
        print(f"P4C FAIL {key}", flush=True)
        return 1

    compile_cache_dir = args.compile_cache_dir
    triton_cache_dir = args.triton_cache_dir
    seeded_from: dict[str, str] = {}
    if args.seed_compile_cache is not None:
        if compile_cache_dir is None:
            compile_cache_dir = out / "compile-cache" / "b12x"
        if triton_cache_dir is None:
            triton_cache_dir = out / "compile-cache" / "triton"
        seeded_from = seed_compile_cache(
            args.seed_compile_cache,
            compile_cache_dir,
            triton_cache_dir,
        )

    if compile_cache_dir is not None:
        os.environ["B12X_COMPILE_CACHE_DIR"] = str(compile_cache_dir)
    if triton_cache_dir is not None:
        os.environ["TRITON_CACHE_DIR"] = str(triton_cache_dir)

    t0 = time.monotonic()
    argv = json.loads(args.argv.read_text(encoding="utf-8"))
    collected, meta = collect_jobs(
        argv,
        kernel_cache=args.kernel_cache,
        ranks=args.ranks,
        include_finalizers=not args.no_finalize_compiles,
    )
    detected = meta.pop("detected")
    meta["collect_seconds"] = round(time.monotonic() - t0, 1)
    meta["p4_scope"] = p4_scope
    if factory_regex is not None:
        meta["factory_filter"] = factory_regex
    if resolved_files:
        meta["changed_files"] = resolved_files
    if seeded_from:
        meta["seeded_compile_cache"] = seeded_from
    meta["env"] = {
        k: os.environ.get(k)
        for k in (
            "B12X_COMPILE_CACHE_DIR",
            "TRITON_CACHE_DIR",
            *[e.split("=", 1)[0] for e in args.env],
        )
    }
    print("P4C collected " + json.dumps(meta), flush=True)
    if args.count_only:
        (out / "summary.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        return 0

    from b12x._lib.compile_pool import _initialize_worker, worker_initializers

    origins = collected["origins"]
    collected_total = sum(len(jobs) for jobs in collected["by_ordinal"].values())
    selected = _select_payloads(
        collected["by_ordinal"],
        factory_regex=factory_regex,
        limit=args.limit,
    )
    by_digest = {hashlib.sha256(p).hexdigest()[:16]: p for ps in selected.values() for p in ps}
    total = sum(len(ps) for ps in selected.values())
    if total == 0 and (factory_regex is not None or p4_scope != "none") and not args.allow_empty_selection:
        err_msg = (
            f"factory filter {factory_regex!r} (p4_scope={p4_scope}) matched 0/"
            f"{collected_total} collected jobs"
        )
        key = f"p4_compile_check | EmptySelectionError: {err_msg}"
        summary = write_summary(
            out,
            meta,
            done=0,
            total=0,
            status=Counter({"error": 1}),
            failed_by_factory_type=Counter({"p4_compile_check | EmptySelectionError": 1}),
            by_error={
                key: {
                    "count": 1,
                    "origins": [],
                    "example": {"error": err_msg},
                }
            },
            started=time.monotonic(),
            final=True,
        )
        if args.markdown_summary:
            args.markdown_summary.parent.mkdir(parents=True, exist_ok=True)
            args.markdown_summary.write_text(render_markdown_summary(summary), encoding="utf-8")
        print(f"P4C FAIL {key}", flush=True)
        return 1

    print(f"P4C compiling {total} jobs with {args.workers} workers", flush=True)
    done = errors = 0
    status: Counter = Counter()
    failed_by_factory_type: Counter = Counter()
    by_error: dict[str, dict] = {}
    started = time.monotonic()
    last_report = started
    fail_fast_stopped = False
    fail_fast_limit = max(0, int(args.fail_fast_distinct or 0))
    context = multiprocessing.get_context("spawn")
    with (out / "jobs.jsonl").open("w", encoding="utf-8") as log:
        for ordinal, payloads in selected.items():
            if not payloads or fail_fast_stopped:
                continue
            activity = context.Array("q", (0, 0))
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            pool = context.Pool(
                processes=args.workers,
                initializer=_initialize_worker,
                initargs=(
                    ordinal,
                    tuple(meta["capability"]),
                    detected.uuid,
                    detected.identity.product_name,
                    meta["sm_count"],
                    detected.max_shared_memory_per_block,
                    detected.max_shared_memory_per_multiprocessor,
                    activity,
                    worker_initializers(),
                ),
                maxtasksperchild=args.max_tasks_per_child or None,
            )
            terminated = False
            try:
                for row in pool.imap_unordered(_compile_one, payloads, chunksize=1):
                    done += 1
                    status[row["status"]] += 1
                    row["ordinal"] = ordinal
                    if row["status"] != "ok":
                        errors += 1
                        failed_by_factory_type[f"{row['factory']} | {row['error_type']}"] += 1
                        payload_origin = origins.get(by_digest.get(row["job"], b""), [])
                        row["origins"] = payload_origin
                        key = _error_key(row)
                        entry = by_error.setdefault(
                            key, {"count": 0, "example": row, "origins": []}
                        )
                        entry["count"] += 1
                        for o in payload_origin:
                            if len(entry["origins"]) < 12 and o not in entry["origins"]:
                                entry["origins"].append(o)
                        print(f"P4C FAIL {key[:300]}", flush=True)
                        if fail_fast_limit and len(by_error) >= fail_fast_limit:
                            fail_fast_stopped = True
                            log.write(json.dumps(row) + "\n")
                            log.flush()
                            pool.terminate()
                            terminated = True
                            break
                    log.write(json.dumps(row) + "\n")
                    now = time.monotonic()
                    if now - last_report >= args.report_seconds:
                        last_report = now
                        log.flush()
                        print(
                            f"P4C progress {done}/{total} ok={status['ok']} errors={errors} "
                            f"distinct={len(by_error)} {now - started:.0f}s",
                            flush=True,
                        )
                        write_summary(
                            out,
                            meta,
                            done,
                            total,
                            status,
                            failed_by_factory_type,
                            by_error,
                            started,
                        )
            finally:
                if not terminated:
                    pool.close()
                pool.join()
    summary = write_summary(
        out,
        meta,
        done,
        total,
        status,
        failed_by_factory_type,
        by_error,
        started,
        final=True,
        fail_fast_stopped=fail_fast_stopped,
    )
    if args.markdown_summary:
        args.markdown_summary.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_summary.write_text(render_markdown_summary(summary), encoding="utf-8")
    print(
        f"P4C done {done}/{total} ok={status['ok']} errors={errors} distinct={len(by_error)} "
        f"{summary['compile_seconds']}s",
        flush=True,
    )
    for failure in summary["failures"]:
        print(f"P4C distinct x{failure['count']} {failure['key'][:400]}", flush=True)
    return 0 if errors == 0 else 1


def main(cli_argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--argv", required=True, type=Path, help="JSON file holding the ignition export argv"
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="output directory (jobs.jsonl, summary.json)"
    )
    parser.add_argument(
        "--kernel-cache",
        type=Path,
        default=None,
        help="kernel cache, read-only, for silicon detection",
    )
    parser.add_argument(
        "--compile-cache-dir",
        type=Path,
        default=None,
        help="B12X_COMPILE_CACHE_DIR (scratch copy)",
    )
    parser.add_argument(
        "--triton-cache-dir",
        type=Path,
        default=None,
        help="TRITON_CACHE_DIR (scratch copy)",
    )
    parser.add_argument(
        "--seed-compile-cache",
        type=Path,
        default=None,
        help="read-only warm cache root containing b12x/ and triton/ to reflink/copy into scratch",
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        help="NAME=VALUE b12x setting of the export (repeatable)",
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument(
        "--ranks", default="all", help="peer ranks for collective rewrites: all or e.g. 1,2,3"
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="compile at most N jobs per ordinal (smoke test)"
    )
    parser.add_argument("--max-tasks-per-child", type=int, default=0)
    parser.add_argument("--report-seconds", type=float, default=60.0)
    parser.add_argument(
        "--factory", default=None, help="compile only jobs whose factory matches this regex"
    )
    parser.add_argument(
        "--repo",
        choices=("flashinfer", "recipes"),
        default=None,
        help="repository kind for diff-scoped factory resolution",
    )
    parser.add_argument(
        "--changed-files",
        nargs="*",
        default=None,
        help="changed repository-relative file paths for diff-scoped factory selection",
    )
    parser.add_argument(
        "--git-diff",
        default=None,
        help="git diff range (e.g. origin/main..HEAD) for diff-scoped factory selection",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="git checkout root for --git-diff",
    )
    parser.add_argument(
        "--flashinfer-root",
        type=Path,
        default=None,
        help="flashinfer checkout root for static AST transitive factory resolution",
    )
    parser.add_argument(
        "--allow-empty-selection",
        action="store_true",
        help="exit 0 without collecting jobs when diff-scoped p4_scope is 'none'",
    )
    parser.add_argument(
        "--fail-fast-distinct",
        type=int,
        default=0,
        help="stop early after recording N distinct failure signatures (0 = run all jobs)",
    )
    parser.add_argument(
        "--markdown-summary",
        type=Path,
        default=None,
        help="optional path to write a Forgejo/GitHub Markdown step summary",
    )
    parser.add_argument(
        "--count-only", action="store_true", help="collect and count jobs, compile nothing"
    )
    parser.add_argument(
        "--no-finalize-compiles",
        action="store_true",
        help="skip post-tune session._finalizers compile jobs (obligations only)",
    )
    return run(parser.parse_args(cli_argv))


if __name__ == "__main__":
    raise SystemExit(main())
