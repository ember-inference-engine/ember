#!/usr/bin/env python3
"""heads.py — one command for the builder: a list of PR heads, one verdict.

The gate answers "did this move-only PR change a host-side byte?"; a stack of
held split PRs needs the same answer for every head without a person running
`run.sh` twice by hand. This walks the heads in order, compares each digest
against one base digest, and stops at the first head that differs:

    tools/equiv/heads.py --package "$GB202/package" \
        --publisher "$GB202/package/publisher.json" \
        --requests "$FLEET" head1 head2 head3

    IDENTICAL head1
    IDENTICAL head2
    DIFFER head3 request=capture-... stage=engram field=catalog
    FIRST DIFFERING HEAD head3

The request corpus is the full capture directory by default: `--sample` exists
only for a first answer in minutes. The base digest is taken once and reused;
`--base-digest` keeps it on the builder between runs. Hashes only; no prompt or
completion is printed.

Exit: 0 every head identical, 1 the first differing head, 2 a digest failed or
usage.

Heads must resolve in the checkout, e.g. after

    git fetch upstream '+refs/pull/*/head:refs/remotes/pr/*'
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DIGEST = re.compile(r"^DIGEST commit=(\S+) lines=(\d+) sha256=([0-9a-f]{64})")


def run_digest(runner: Path, rev: str, out: Path, args, worktree: Path | None = None) -> str:
    command = [str(runner), rev, "--requests", str(args.requests), "--out", str(out)]
    for flag, value in (
        ("--package", args.package),
        ("--manifest", args.manifest),
        ("--publisher", args.publisher),
        ("--overlay", args.overlay),
        ("--threads", args.threads),
        ("--sample", args.sample),
        ("--seed", args.seed),
        ("--budget", args.budget),
    ):
        if value is not None:
            command += [flag, str(value)]
    if worktree is not None:
        command += ["--worktree", str(worktree)]
    proc = subprocess.run(command, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"heads.py: digest failed for {rev} (exit {proc.returncode})")
    match = None
    for line in proc.stdout.splitlines():
        match = DIGEST.match(line)
        if match:
            break
    if match is None:
        raise SystemExit(f"heads.py: no DIGEST line for {rev}")
    commit, lines, sha = match.groups()
    print(f"HEAD {rev} commit={commit} lines={lines} sha256={sha}", flush=True)
    return sha


def compare(compare_py: Path, base: Path, head: Path) -> tuple[int, dict | None]:
    proc = subprocess.run(
        [sys.executable, str(compare_py), str(base), str(head), "--json"],
        capture_output=True,
        text=True,
    )
    if proc.returncode not in (0, 1):
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"heads.py: compare failed (exit {proc.returncode})")
    try:
        verdict = json.loads(proc.stdout)
    except json.JSONDecodeError as error:
        raise SystemExit(f"heads.py: compare printed no JSON: {error}") from error
    return proc.returncode, verdict


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heads", nargs="*", help="commit-ish of each PR head")
    parser.add_argument("--heads-file", type=Path, help="one head per line")
    parser.add_argument("--base", default=None, help="base commit-ish (default upstream/main)")
    parser.add_argument("--base-digest", type=Path, help="reuse this base digest if present")
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--package", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--publisher", type=Path)
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--sample", type=int, help="only for a first answer; default is every capture")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--runner", type=Path, default=HERE / "run.sh")
    parser.add_argument("--compare", type=Path, default=HERE / "compare.py")
    parser.add_argument("--keep", action="store_true", help="keep the work directory")
    args = parser.parse_args(argv)

    heads = list(args.heads)
    if args.heads_file:
        for line in args.heads_file.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                heads.append(line)
    if not heads:
        parser.error("give at least one head or --heads-file")
    if not args.package and not args.manifest:
        parser.error("--package or --manifest is required")
    if not args.requests.exists():
        parser.error(f"requests not found: {args.requests}")

    base = args.base
    if base is None:
        for candidate in ("upstream/main", "main"):
            probe = subprocess.run(
                ["git", "-C", str(REPO), "rev-parse", "--verify", "--quiet", candidate],
                capture_output=True,
                text=True,
            )
            if probe.returncode == 0:
                base = candidate
                break
    if base is None:
        parser.error("no base: pass --base REV")

    scratch = Path(os.environ.get("EMBER_EQUIV_SCRATCH", "/cache/scratch/work"))
    scratch.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="equiv-heads-", dir=scratch))
    try:
        if args.base_digest and args.base_digest.exists():
            base_digest = args.base_digest
            print(f"BASE reuse {base_digest}", flush=True)
        else:
            base_digest = args.base_digest or (work / "base.jsonl")
            base_digest.parent.mkdir(parents=True, exist_ok=True)
            run_digest(args.runner, base, base_digest, args)
        for index, head in enumerate(heads):
            digest = work / f"head-{index}.jsonl"
            run_digest(args.runner, head, digest, args)
            code, verdict = compare(args.compare, base_digest, digest)
            if code == 0:
                print(f"IDENTICAL {head}", flush=True)
                continue
            first = (verdict or {}).get("first_difference") or {}
            print(
                "DIFFER {head} request={request} stage={stage} field={field}".format(
                    head=head,
                    request=first.get("request") or "-",
                    stage=first.get("stage") or "-",
                    field=first.get("field") or "-",
                ),
                flush=True,
            )
            print(f"FIRST DIFFERING HEAD {head}", flush=True)
            return 1
        print(f"IDENTICAL {len(heads)} heads against {base}", flush=True)
        return 0
    finally:
        if args.keep:
            print(f"WORK {work}", flush=True)
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit as error:
        if isinstance(error.code, str):
            print(error.code, file=sys.stderr)
            sys.exit(2)
        raise
