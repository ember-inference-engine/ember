#!/usr/bin/env python3
"""Prove the equivalence harness can fail, stage by stage.

Two layers:

* every stage present in a digest is planted with a changed field and the
  comparer must report that stage (a harness that cannot name its own stages is
  not a gate);
* the inputs the real package used to hide are planted for real: the fixture
  package's tokenizer, template, Engram catalog, rank count and speculative
  declaration, the request's sampling block, and the 258-row parser corpus.
  Each run is a fresh digest through `tools/equiv/run.sh`, so it exercises the
  same path the base/head comparison does.

Usage:

    tools/equiv/selftest.py --digest /tmp/fixture.jsonl
    tools/equiv/selftest.py --digest /tmp/fixture.jsonl \
        --runner tools/equiv/run.sh \
        --package tools/equiv/fixtures/payload2-catalog-4rank.safetensors \
        --publisher fixtures/publisher-abi5-fixture.json \
        --requests tools/equiv/fixtures/requests.json --sample 2

Exit 0 only when every planted change was reported at the expected stage.
"""

from __future__ import annotations

import argparse
import binascii
import json
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
WORKTREE: Path | None = None


def read_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"{path}: empty digest")
    return rows


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def compare(compare_py: Path, left: Path, right: Path) -> dict:
    proc = subprocess.run(
        [sys.executable, str(compare_py), str(left), str(right), "--all", "--json"],
        capture_output=True,
        text=True,
    )
    try:
        verdict = json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise SystemExit(
            f"compare.py did not print JSON (exit {proc.returncode}): "
            f"{proc.stdout}{proc.stderr}"
        )
    if proc.returncode not in (0, 1):
        raise SystemExit(f"compare.py failed ({proc.returncode}): {proc.stderr}")
    return verdict


def stages_in(verdict: dict) -> set[str]:
    """Stage families, without the comparer's per-rank `#N` suffix."""
    return {
        difference["stage"].split("#", 1)[0]
        for difference in verdict.get("differences", [])
        if isinstance(difference, dict) and difference.get("stage")
    }


def stage_self_test(digest: Path, compare_py: Path, temp: Path) -> int:
    rows = read_rows(digest)
    seen: dict[str, dict] = {}
    for row in rows:
        key = (row["scope"], row["stage"])
        seen.setdefault(f"{key[0]}/{key[1]}", row)
    failures = 0
    for name, row in sorted(seen.items()):
        mutated = [dict(entry) for entry in rows]
        for entry in mutated:
            if entry["scope"] == row["scope"] and entry["stage"] == row["stage"]:
                fields = dict(entry.get("fields") or {})
                fields["__planted_stage__"] = name
                entry["fields"] = fields
                break
        left = temp / "left.jsonl"
        right = temp / f"planted-{name.replace('/', '-')}.jsonl"
        write_rows(left, rows)
        write_rows(right, mutated)
        verdict = compare(compare_py, left, right)
        reported = stages_in(verdict)
        if verdict.get("verdict") != "DIFFER" or row["stage"] not in reported:
            print(
                f"SELFTEST FAIL {name}: expected stage {row['stage']!r}, "
                f"reported {sorted(reported)} ({verdict.get('verdict')})",
                file=sys.stderr,
            )
            failures += 1
        else:
            print(f"selftest stage {name}: reported")
    print(f"selftest: {len(seen)} stages, {failures} failure(s)")
    return failures


def png_256(path: Path, rgb: tuple[int, int, int]) -> None:
    """A 256x256 solid PNG, enough for the processor to produce patches."""
    width = height = 256
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", binascii.crc32(kind + data) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def run_digest(
    runner: Path,
    package: Path | None,
    manifest: Path | None,
    publisher: Path | None,
    requests: Path,
    out: Path,
    sample: int | None,
    seed: int,
    extra_env: dict | None,
) -> None:
    command = [str(runner), "-", "--requests", str(requests), "--out", str(out)]
    if package is not None:
        command += ["--package", str(package)]
    if manifest is not None:
        command += ["--manifest", str(manifest)]
    if publisher is not None:
        command += ["--publisher", str(publisher)]
    if sample:
        command += ["--sample", str(sample), "--seed", str(seed)]
    if WORKTREE is not None:
        command += ["--worktree", str(WORKTREE)]
    env = dict(os.environ)
    env.setdefault("EMBER_EQUIV_SCRATCH", "/cache/scratch/work")
    env.setdefault("CARGO_TARGET_DIR", "/cache/scratch/work/target")
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(
            f"digest failed ({proc.returncode}): {' '.join(command)}\n"
            f"{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}"
        )
    if not out.is_file():
        raise SystemExit(f"digest wrote no {out}")


def input_self_test(args, temp: Path) -> int:
    compare_py = HERE / "compare.py"
    failures = 0
    expected = {
        "tokenizer": "frontend",
        "template": "template",
        "engram": "engram",
        "ranks3": "rank",
        "spec": "spec_catalog",
    }
    planted_dir = args.package.parent / "planted"
    for name, stage in expected.items():
        variant = planted_dir / f"{name}.safetensors"
        if not variant.is_file():
            print(f"SELFTEST SKIP {name}: {variant} is missing", file=sys.stderr)
            continue
        out = temp / f"{name}.jsonl"
        run_digest(
            args.runner,
            variant,
            None,
            args.publisher,
            args.requests,
            out,
            args.sample,
            args.seed,
            None,
        )
        verdict = compare(compare_py, args.digest, out)
        reported = stages_in(verdict)
        if verdict.get("verdict") != "DIFFER" or stage not in reported:
            print(
                f"SELFTEST FAIL planted {name}: expected stage {stage!r}, "
                f"reported {sorted(reported)}",
                file=sys.stderr,
            )
            failures += 1
        else:
            print(f"selftest input {name}: reported at {stage}")

    # The request's own sampling block is not the package's defaults.
    requests = json.loads(Path(args.requests).read_text(encoding="utf-8"))
    cases = requests.get("cases") or requests.get("requests") or []
    if cases:
        body = cases[0].setdefault("body", {})
        body["seed"] = 999_999
        mutated_requests = temp / "requests-sampling.json"
        mutated_requests.write_text(json.dumps(requests), encoding="utf-8")
        out = temp / "sampling.jsonl"
        run_digest(
            args.runner,
            args.package,
            None,
            args.publisher,
            mutated_requests,
            out,
            args.sample,
            args.seed,
            None,
        )
        verdict = compare(compare_py, args.digest, out)
        if "sampling" not in stages_in(verdict):
            print("SELFTEST FAIL request sampling: no sampling stage", file=sys.stderr)
            failures += 1
        else:
            print("selftest input sampling: reported at sampling")

    # The parser corpus is a frozen copy; a changed row must name its stage.
    corpus_path = HERE / "fixtures" / "parser-corpus.json"
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    native = {"qwen38-27b", "qwen38-flash-next", "glm53-nvfp4", "deepseek-v41-x4t"}
    target = next(
        row for row in corpus["rows"] if row.get("family") in native
    )
    target["text"] = (target.get("text") or "") + " x"
    mutated_corpus = temp / "parser-corpus.json"
    mutated_corpus.write_text(json.dumps(corpus), encoding="utf-8")
    out = temp / "parser.jsonl"
    run_digest(
        args.runner,
        args.package,
        None,
        args.publisher,
        args.requests,
        out,
        args.sample,
        args.seed,
        {"EMBER_EQUIV_PARSER_CORPUS": str(mutated_corpus)},
    )
    verdict = compare(compare_py, args.digest, out)
    if "parser_corpus" not in stages_in(verdict):
        print("SELFTEST FAIL parser corpus: no parser_corpus stage", file=sys.stderr)
        failures += 1
    else:
        print("selftest input parser corpus: reported at parser_corpus")

    # Image preprocessing runs on the gb202 manifest fixture, whose signed
    # contract carries the vision graphs. A payload-2 fixture without a vision
    # tower would only prove the refusal path.
    if args.manifest:
        image_requests = json.loads(Path(args.requests).read_text(encoding="utf-8"))
        for case in image_requests.get("cases") or []:
            if "image_path" in case.get("body", {}):
                picture = temp / "planted-256.png"
                png_256(picture, (0, 0, 255))
                case["body"]["image_path"] = str(picture)
        mutated_requests = temp / "requests-vision.json"
        mutated_requests.write_text(json.dumps(image_requests), encoding="utf-8")
        manifest_base = temp / "manifest-base.jsonl"
        run_digest(
            args.runner,
            None,
            args.manifest,
            None,
            args.requests,
            manifest_base,
            None,
            args.seed,
            None,
        )
        out = temp / "vision.jsonl"
        run_digest(
            args.runner,
            None,
            args.manifest,
            None,
            mutated_requests,
            out,
            None,
            args.seed,
            None,
        )
        verdict = compare(compare_py, manifest_base, out)
        if "vision" not in stages_in(verdict):
            print(
                "SELFTEST FAIL image preprocessing: no vision stage",
                file=sys.stderr,
            )
            failures += 1
        else:
            print("selftest input image: reported at vision")

    print(f"selftest inputs: {failures} failure(s)")
    return failures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--digest", type=Path, required=True)
    parser.add_argument("--stages-only", action="store_true")
    parser.add_argument("--runner", type=Path, default=HERE / "run.sh")
    parser.add_argument("--package", type=Path)
    parser.add_argument("--publisher", type=Path)
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--sample", type=int)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--worktree",
        type=Path,
        help="reuse one throwaway worktree across variants (default: one in the temp dir)",
    )
    args = parser.parse_args(argv)
    compare_py = HERE / "compare.py"
    failures = 0
    global WORKTREE
    with tempfile.TemporaryDirectory(prefix="equiv-selftest-") as directory:
        temp = Path(directory)
        WORKTREE = args.worktree or (temp / "worktree")
        failures += stage_self_test(args.digest, compare_py, temp)
        if not args.stages_only:
            if not (args.runner and args.package and args.requests):
                print(
                    "selftest: --runner/--package/--requests are needed for the "
                    "input variants",
                    file=sys.stderr,
                )
                return 2
            failures += input_self_test(args, temp)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
