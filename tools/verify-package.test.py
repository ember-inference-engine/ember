#!/usr/bin/env python3
"""CPU tests for `tools/verify-package` (level 1).

The tool shells out to `ember`; these tests replace the binary with a small
script that prints canned JSON, so every diff and policy branch is exercised
without a package, a GPU or a cargo build. `EMBER_BIN=<path>` additionally runs
the real binary against `fixtures/packages/abi5-ple-spec-tp2.safetensors` (payload-2,
two ranks, two graph contracts) and the prepared v2 fixture, including a warm
`ember seal` receipt with an LD_PRELOAD read counter that proves level 1 did
not re-read the stored weights.

Run: python3 tools/verify-package.test.py
Exit 0 when every case passes, 1 on a failure, 2 when the tool is missing.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TOOL = REPO / "tools" / "verify-package"
FIXTURES = REPO / "fixtures" / "packages"
PUBLISHER = FIXTURES / "publisher-abi5-fixture.json"

CASES = []


def case(function):
    CASES.append(function)
    return function


def hex64(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def contract_row(name: str) -> dict:
    """A signed execution row whose capacities follow the width in its name."""
    row = {
        "name": name,
        "kind": "decode",
        "sampling_mode": "general",
        "batch_capacity": 1,
        "token_capacity": 1,
        "packed_token_capacity": 0,
        "prefill_capacity": 0,
        "draft_tokens": None,
        "confidence_width": 0,
        "tuned_bindings": [],
    }
    spec = re.fullmatch(r"speculative(\d+)x(\d+)(?:p(\d+))?", name)
    if spec:
        batch, width = int(spec.group(1)), int(spec.group(2))
        row.update(
            kind="speculative",
            batch_capacity=batch,
            token_capacity=width,
            packed_token_capacity=(
                int(spec.group(3)) if spec.group(3) is not None else batch * width
            ),
            draft_tokens=width - 1,
        )
        return row
    prefill = re.fullmatch(r"prefill(\d+)", name)
    if prefill:
        width = int(prefill.group(1))
        row.update(
            kind="prefill",
            token_capacity=width,
            packed_token_capacity=width,
        )
        return row
    dense = re.fullmatch(r"(decode|init|restore|resume|snapshot)(\d+)", name)
    if dense:
        row.update(kind=dense.group(1), batch_capacity=int(dense.group(2)))
    return row


def inspect_doc(
    *,
    package_id: str = "a" * 64,
    version: int = 2,
    abi: int = 5,
    contract: int = 3,
    graph_names: tuple[str, ...] = ("decode1", "prefill64"),
    content_id: str | None = None,
    fingerprint: str = "b" * 64,
    directory_graphs: int | None = None,
    contract_error: str | None = None,
    model_id: str = "fixture/model",
    max_sequence_tokens: int = 4096,
    frontend: dict | None = None,
    frontend_settings: dict | None = None,
) -> dict:
    document = {
        "version": version,
        "package_id": package_id,
        "package_id_short": package_id[:8],
        "content_id": content_id,
        "content_version": 1 if content_id else None,
        "content_algorithm": "sha256" if content_id else None,
        "content_sections": ["plan", "graphs"] if content_id else None,
        "content_recomputed_id": content_id,
        "content_verified": bool(content_id),
        "key_fingerprint": fingerprint,
        "groups": [],
        "namespace": "fixture",
        "source": "fixture",
        "blobs": None,
        "sampling": None,
        "tokens": None,
        "base_model": None,
        "engram": None,
        "payload2_engram": None,
        "directory": {
            "graphs": len(graph_names) if directory_graphs is None else directory_graphs
        },
    }
    if frontend is not None:
        document["frontend"] = frontend
    if frontend_settings is not None:
        document["frontend_settings"] = frontend_settings
    if version == 2:
        document["execution"] = {
            "execution_abi": abi,
            "abi_version": abi,
            "prepared_contract_version": contract,
            "tuning_graph_count": 0,
            "model_id": model_id,
            "max_sequence_tokens": max_sequence_tokens,
            "max_active": 4,
            "tuning_graphs": [],
            "referenced_tuning_bindings": [],
            "contract_graph_count_parsed": None if contract_error else len(graph_names),
            "contract_version_parsed": None if contract_error else contract,
            "contract_graph_names": [] if contract_error else list(graph_names),
            "contract_error": contract_error,
            "graphs": [contract_row(name) for name in graph_names],
        }
    return document


def graph_row(name: str, *, plain: str | None = None, signature: str | None = None) -> dict:
    return {
        "name": name,
        "kind": 5,
        "file": f"resource-{name}",
        "non_edge_records": 10,
        "edge_records": 4,
        "kernel_ids": [0],
        "kernel_count": 1,
        "signature_sha256": signature or hex64(f"signature:{name}"),
        "plain_bytes": 128,
        "plain_sha256": plain or hex64(f"bytes:{name}"),
    }


def graphs_doc(*, ranks: int = 1, rows: list[dict] | None = None, names=("decode1", "prefill64")) -> dict:
    rows = rows if rows is not None else [graph_row(name) for name in names]
    return {
        "package": "fixture",
        "package_id": "a" * 64,
        "version": 2,
        "ranks": ranks,
        "namespace": "fixture",
        "authenticated": True,
        "rank_views": [
            {
                "rank": rank,
                "catalog_count": 1,
                "catalog": [{"index": 0, "module": "m", "function": "f", "kinds": [8, 8]}],
                "graph_count": len(rows),
                "graphs": [dict(row) for row in rows],
            }
            for rank in range(ranks)
        ],
    }


def dsv41_frontend(*, vision: bool) -> dict:
    """The `ModelContract.frontend` half `ember inspect --json` prints for
    DeepSeek V4.1, from `ignition/recipes/deepseek41/contract.py:16-26,50` at
    pin `94c45add`: `VISION_FRONTEND` and the text-only `FRONTEND` that
    `--language-model-only` selects."""
    return {
        "tools": {"kind": 3, "wrapping_newlines": 0, "tag_separator": " "},
        "reasoning": {
            "kind": 1,
            "open": "<think>",
            "close": "</think>",
            "wrapping_newlines": 0,
            "terminal_markers": [],
        },
        "rejected_tokens": [] if vision else [129264],
        "message_end_markers": ["<｜User｜>", "<｜end▁of▁sentence｜>"],
        "prefix_boundary": {
            "roles": ["system"],
            "append_role": None,
            "continue_final_message": False,
            "minimum_messages": 1,
            "required_start": "",
            "required_end": "",
            "required_marker": "",
        },
        "image_preparation": 7 if vision else None,
        "image_layout": 7 if vision else None,
        "image_layout_name": "DeepseekRowMajor" if vision else None,
        "position_dimensions": 0,
        "image_token": 129281 if vision else None,
        "image_span": (
            {
                "start_token": 129280,
                "end_token": 129283,
                "max_tokens": 1024,
                "interior_tokens": [129282],
                "unscoped_tokens": [],
            }
            if vision
            else None
        ),
        "image_patch": None,
        "image_pool": None,
        "image_soft_tokens": None,
        "boi_token": None,
        "eoi_token": None,
        "assistant_marker": "<｜Assistant｜>",
    }


def dsv41_frontend_settings(*, vision: bool) -> dict:
    """The `ModelIndex.frontend` half (`frontend_settings` in inspect JSON)."""
    return {
        "prompt_encoder": 2,
        "template_encoding": None,
        "tokenizer": {
            "bos_token": "<｜begin▁of▁sentence｜>",
            "eos_token": "<｜end▁of▁sentence｜>",
            "unk_token": None,
            "sep_token": None,
            "pad_token": None,
            "cls_token": None,
            "mask_token": None,
            "additional_special_tokens": ["<｜User｜>", "<｜Assistant｜>"],
        },
        "eos_token_ids": [1],
        "image_placeholder_token": 129264 if vision else None,
        "image": (
            {
                "profile": "deepseek_row_major",
                "min_pixels": 0,
                "max_pixels": 0,
                "position_side": 0,
                "image_token_id": None,
                "video_token_id": None,
                "deepseek_row_major": {
                    "min_pixels": 295936,
                    "max_tokens": 1024,
                    "max_width_height_ratio": None,
                },
            }
            if vision
            else None
        ),
    }


FAKE_EMBER = """#!/bin/sh
# Canned `inspect`/`graphs` for tools/verify-package.test.py.
sub="$1"
pkg="$2"
base=$(basename "$pkg")
printf '%s\\n' "$@" > "$FAKE_DIR/$base.$sub.argv"
file="$FAKE_DIR/$base.$sub.json"
if [ ! -f "$file" ]; then
  echo "fake ember: no $file" >&2
  exit 1
fi
cat "$file"
exit 0
"""

# A read(2)/pread(2)/readv(2) counter, so the payload-2 test can prove a warm
# receipt did not re-read the stored weights. `READCOUNT_LOG` receives
# `<bytes>\t<path>` per call; the test sum filters by package path. Same method
# the review used to measure 314 MB on a 300 MB v2 package.
READCOUNT_C = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <limits.h>
#include <sys/types.h>
#include <sys/uio.h>

static ssize_t (*real_read)(int, void *, size_t);
static ssize_t (*real_pread)(int, void *, size_t, off_t);
static ssize_t (*real_pread64)(int, void *, size_t, off_t);
static ssize_t (*real_readv)(int, const struct iovec *, int);

static void account(int fd, ssize_t n) {
    char link[64], path[PATH_MAX];
    const char *log;
    FILE *f;
    ssize_t len;
    if (n <= 0) return;
    log = getenv("READCOUNT_LOG");
    if (!log) return;
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    len = readlink(link, path, sizeof path - 1);
    if (len <= 0) return;
    path[len] = 0;
    f = fopen(log, "a");
    if (!f) return;
    fprintf(f, "%llu\t%s\n", (unsigned long long)n, path);
    fclose(f);
}

#define ENSURE(name) do { if (!real_##name) real_##name = dlsym(RTLD_NEXT, #name); } while (0)

ssize_t read(int fd, void *buf, size_t count) {
    ssize_t n;
    ENSURE(read);
    n = real_read(fd, buf, count);
    account(fd, n);
    return n;
}

ssize_t pread(int fd, void *buf, size_t count, off_t off) {
    ssize_t n;
    (void)real_pread64;
    ENSURE(pread);
    n = real_pread(fd, buf, count, off);
    account(fd, n);
    return n;
}

ssize_t pread64(int fd, void *buf, size_t count, off_t off) {
    ssize_t n;
    ENSURE(pread64);
    n = real_pread64(fd, buf, count, off);
    account(fd, n);
    return n;
}

ssize_t readv(int fd, const struct iovec *iov, int iovcnt) {
    ssize_t n, i, sum = 0;
    ENSURE(readv);
    n = real_readv(fd, iov, iovcnt);
    if (n > 0) {
        for (i = 0; i < iovcnt; i++) {
            if (iov[i].iov_len >= (size_t)(n - sum)) { sum = n; break; }
            sum += (ssize_t)iov[i].iov_len;
        }
        account(fd, sum);
    }
    return n;
}
"""

# Runs `inspect` under the counter; every other verb is the real binary.
READCOUNT_WRAPPER = """#!/bin/sh
if [ "$1" = "inspect" ]; then
  LD_PRELOAD="$VP_READCOUNT_LIB"
  READCOUNT_LOG="$VP_READCOUNT_LOG"
  export LD_PRELOAD READCOUNT_LOG
fi
exec "$VP_REAL_EMBER" "$@"
"""


class Harness:
    def __init__(self, root: Path):
        self.root = root
        self.fake = root / "fake-ember"
        self.fake.write_text(FAKE_EMBER)
        self.fake.chmod(0o755)
        self.report = root / "report.json"
        self.env = dict(os.environ, FAKE_DIR=str(root))

    def package(self, name: str, payload: bytes = b"package") -> Path:
        path = self.root / name
        path.write_bytes(payload)
        return path

    def emit(self, package: Path, command: str, document: dict) -> None:
        (self.root / f"{package.name}.{command}.json").write_text(json.dumps(document))

    def argv(self, package: Path, command: str) -> list[str]:
        path = self.root / f"{package.name}.{command}.argv"
        return path.read_text().splitlines() if path.is_file() else []

    def run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                sys.executable,
                str(TOOL),
                "--ember",
                str(self.fake),
                "--publisher",
                str(PUBLISHER),
                "--report",
                str(self.report),
                *args,
            ],
            capture_output=True,
            text=True,
            env=self.env,
            cwd=self.root,
        )

    def verdict(self, *args: str) -> tuple[subprocess.CompletedProcess, dict]:
        proc = self.run(*args)
        report = json.loads(self.report.read_text()) if self.report.is_file() else {}
        return proc, report


def statuses(report: dict) -> dict[str, str]:
    return {check["id"]: check["status"] for check in report.get("checks", [])}


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


@case
def identical_packages_pass() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        package = harness.package("same.safetensors")
        harness.emit(package, "inspect", inspect_doc())
        harness.emit(package, "graphs", graphs_doc())
        proc, report = harness.verdict(
            "--candidate", str(package), "--base", str(package)
        )
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}")
        expect(report["verdict"] == "PASS", report)
        expect(statuses(report)["L1.graphs.changed"] == "PASS", report)
        expect(report["summary"]["identical"] == 2, report["summary"])
        expect(proc.stdout.rstrip().endswith("PASS"), proc.stdout)
    return "identical candidate/base PASS, 2 graphs identical"


@case
def a_changed_graph_fails_and_is_listed() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        base = harness.package("base.safetensors")
        candidate = harness.package("cand.safetensors")
        harness.emit(base, "inspect", inspect_doc())
        harness.emit(base, "graphs", graphs_doc())
        harness.emit(candidate, "inspect", inspect_doc())
        rows = [graph_row("decode1"), graph_row("prefill64", plain="f" * 64)]
        harness.emit(candidate, "graphs", graphs_doc(rows=rows))
        proc, report = harness.verdict(
            "--candidate", str(candidate), "--base", str(base)
        )
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(report["verdict"] == "FAIL", report)
        changed = report["diff"]["ranks"][0]["changed"]
        expect([entry["name"] for entry in changed] == ["prefill64"], changed)
        expect("plain_sha256" in changed[0]["fields"], changed)
        expect("prefill64" in proc.stdout, proc.stdout)
    return "a changed plaintext digest FAILs and names the graph"


@case
def an_allowed_graph_change_passes() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        base = harness.package("base.safetensors")
        candidate = harness.package("cand.safetensors")
        harness.emit(base, "inspect", inspect_doc())
        harness.emit(base, "graphs", graphs_doc())
        harness.emit(candidate, "inspect", inspect_doc())
        rows = [graph_row("decode1"), graph_row("prefill64", plain="f" * 64)]
        harness.emit(candidate, "graphs", graphs_doc(rows=rows))
        proc, report = harness.verdict(
            "--candidate",
            str(candidate),
            "--base",
            str(base),
            "--allow-changed",
            "prefill*",
        )
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}")
        expect(report["verdict"] == "PASS", report)
        expect(report["diff"]["ranks"][0]["changed"][0]["allowed"] is True, report)
    return "--allow-changed <glob> accepts the listed change"


@case
def a_removed_graph_fails_unless_allowed() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        base = harness.package("base.safetensors")
        candidate = harness.package("cand.safetensors")
        harness.emit(base, "inspect", inspect_doc())
        harness.emit(base, "graphs", graphs_doc())
        harness.emit(
            candidate,
            "inspect",
            inspect_doc(graph_names=("decode1",)),
        )
        harness.emit(candidate, "graphs", graphs_doc(names=("decode1",)))
        proc, report = harness.verdict(
            "--candidate", str(candidate), "--base", str(base)
        )
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        removed = report["diff"]["ranks"][0]["removed"]
        expect(removed == [{"name": "prefill64", "allowed": False}], removed)
        expect(statuses(report)["L1.graphs.changed"] == "FAIL", report)

        proc, report = harness.verdict(
            "--candidate",
            str(candidate),
            "--base",
            str(base),
            "--allow-removed",
            "prefill64",
        )
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.graphs.changed"] == "PASS", report)
    return "a dropped graph FAILs; --allow-removed accepts it"


@case
def an_added_graph_is_listed_not_failed() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        base = harness.package("base.safetensors")
        candidate = harness.package("cand.safetensors")
        harness.emit(base, "inspect", inspect_doc())
        harness.emit(base, "graphs", graphs_doc())
        harness.emit(
            candidate,
            "inspect",
            inspect_doc(graph_names=("decode1", "decode8", "prefill64")),
        )
        rows = [graph_row(name) for name in ("decode1", "decode8", "prefill64")]
        harness.emit(candidate, "graphs", graphs_doc(rows=rows))
        proc, report = harness.verdict(
            "--candidate", str(candidate), "--base", str(base)
        )
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}")
        expect(report["diff"]["ranks"][0]["added"] == ["decode8"], report["diff"])
        expect(report["summary"]["added"] == 1, report["summary"])
        expect(statuses(report).get("L1.graphs.added") == "PASS", report)
    return "a new graph is listed and does not fail the run"


@case
def package_wide_changes_need_the_package_allow_list() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        base = harness.package("base.safetensors")
        candidate = harness.package("cand.safetensors")
        harness.emit(base, "inspect", inspect_doc(abi=5, contract=3))
        harness.emit(base, "graphs", graphs_doc())
        harness.emit(candidate, "inspect", inspect_doc(abi=6, contract=3))
        harness.emit(candidate, "graphs", graphs_doc())

        proc, report = harness.verdict(
            "--candidate", str(candidate), "--base", str(base)
        )
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.package-diff"] == "FAIL", report)
        expect("abi" in report["diff"]["package"], report["diff"]["package"])

        proc, report = harness.verdict(
            "--candidate",
            str(candidate),
            "--base",
            str(base),
            "--allow-package-change",
            "abi",
        )
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.package-diff"] == "PASS", report)
    return "an ABI change FAILs; --allow-package-change abi accepts it"


@case
def the_text_only_export_passes_the_frontend_gate() -> str:
    """The live package vs the v5b text-only package (`--language-model-only`).

    The frontends differ exactly as the export recipe says: the image block
    (3/4/10 + the image settings) is gone and `rejected_tokens` gained the
    image placeholder. Everything the chat path reads is equal, so this is a
    PASS — and the report names the vision-only difference instead of hiding
    it.
    """
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        base = harness.package("live.safetensors")
        candidate = harness.package("text.safetensors")
        harness.emit(
            base,
            "inspect",
            inspect_doc(
                frontend=dsv41_frontend(vision=True),
                frontend_settings=dsv41_frontend_settings(vision=True),
            ),
        )
        harness.emit(base, "graphs", graphs_doc())
        harness.emit(
            candidate,
            "inspect",
            inspect_doc(
                frontend=dsv41_frontend(vision=False),
                frontend_settings=dsv41_frontend_settings(vision=False),
            ),
        )
        harness.emit(candidate, "graphs", graphs_doc())

        proc, report = harness.verdict(
            "--candidate", str(candidate), "--base", str(base)
        )
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.frontend-diff"] == "PASS", report)
        frontend = report["diff"]["frontend"]
        expect(frontend["chat"] == {}, frontend["chat"])
        expect(frontend["settings_chat"] == {}, frontend["settings_chat"])
        expect(
            frontend["guard"]["rejected_tokens"]["allowed"] is True,
            frontend["guard"],
        )
        expect(
            set(frontend["vision"])
            == {"image_preparation", "image_layout", "image_layout_name", "image_token", "image_span"},
            frontend["vision"],
        )
        expect(
            set(frontend["settings_vision"]) == {"image", "image_placeholder_token"},
            frontend["settings_vision"],
        )
        expect(report["summary"]["frontend_chat_changes"] == 0, report["summary"])
        expect(report["summary"]["frontend_vision_changes"] == 8, report["summary"])
        detail = next(
            check["detail"]
            for check in report["checks"]
            if check["id"] == "L1.frontend-diff"
        )
        expect("vision-only" in detail, detail)
    return "a text-only export passes; the image block and the input guard are named"


@case
def a_non_vision_frontend_change_is_an_unwaivable_stop() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        base = harness.package("base.safetensors")
        candidate = harness.package("cand.safetensors")
        base_frontend = dsv41_frontend(vision=True)
        changed = dict(base_frontend)
        changed["assistant_marker"] = "<|assistant|>"
        changed_settings = dsv41_frontend_settings(vision=True)
        changed_settings["eos_token_ids"] = [1, 2]
        harness.emit(
            base,
            "inspect",
            inspect_doc(
                frontend=base_frontend,
                frontend_settings=dsv41_frontend_settings(vision=True),
            ),
        )
        harness.emit(base, "graphs", graphs_doc())
        harness.emit(
            candidate,
            "inspect",
            inspect_doc(frontend=changed, frontend_settings=changed_settings),
        )
        harness.emit(candidate, "graphs", graphs_doc())

        proc, report = harness.verdict(
            "--candidate", str(candidate), "--base", str(base)
        )
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.frontend-diff"] == "FAIL", report)
        expect("assistant_marker" in report["diff"]["frontend"]["chat"], report["diff"])
        expect(
            "eos_token_ids" in report["diff"]["frontend"]["settings_chat"],
            report["diff"],
        )
        detail = next(
            check["detail"]
            for check in report["checks"]
            if check["id"] == "L1.frontend-diff"
        )
        expect("STOP" in detail and "assistant_marker" in detail, detail)

        # The allowance list cannot waive a chat field: it is not a known
        # package change, so naming it is a usage error (exit 2), never a pass.
        proc, _ = harness.verdict(
            "--candidate",
            str(candidate),
            "--base",
            str(base),
            "--allow-package-change",
            "frontend.assistant_marker",
        )
        expect(proc.returncode == 2, f"exit {proc.returncode}: {proc.stderr}")
        expect("frontend.assistant_marker" in proc.stderr, proc.stderr)
    return "a changed assistant marker / stop id FAILs and no allowance names it"


@case
def the_input_guard_is_only_allowed_with_the_vision_flip() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        base = harness.package("base.safetensors")
        candidate = harness.package("cand.safetensors")
        vision = dsv41_frontend(vision=True)
        # No vision flip, yet a rejected token appears: a prompt the package
        # now refuses is a behaviour change, so this is a STOP.
        changed = dict(vision)
        changed["rejected_tokens"] = [129264]
        harness.emit(
            base,
            "inspect",
            inspect_doc(
                frontend=vision,
                frontend_settings=dsv41_frontend_settings(vision=True),
            ),
        )
        harness.emit(base, "graphs", graphs_doc())
        harness.emit(
            candidate,
            "inspect",
            inspect_doc(
                frontend=changed,
                frontend_settings=dsv41_frontend_settings(vision=True),
            ),
        )
        harness.emit(candidate, "graphs", graphs_doc())

        proc, report = harness.verdict(
            "--candidate", str(candidate), "--base", str(base)
        )
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.frontend-diff"] == "FAIL", report)
        expect(
            report["diff"]["frontend"]["guard"]["rejected_tokens"]["allowed"] is False,
            report["diff"]["frontend"]["guard"],
        )
    return "a rejected-token change without the vision flip FAILs"


@case
def a_different_placeholder_does_not_explain_the_vision_flip() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        base = harness.package("base.safetensors")
        candidate = harness.package("cand.safetensors")
        text = dsv41_frontend(vision=False)
        text["rejected_tokens"] = [129264, 42]
        harness.emit(
            base,
            "inspect",
            inspect_doc(
                frontend=dsv41_frontend(vision=True),
                frontend_settings=dsv41_frontend_settings(vision=True),
            ),
        )
        harness.emit(base, "graphs", graphs_doc())
        harness.emit(
            candidate,
            "inspect",
            inspect_doc(
                frontend=text,
                frontend_settings=dsv41_frontend_settings(vision=False),
            ),
        )
        harness.emit(candidate, "graphs", graphs_doc())

        proc, report = harness.verdict(
            "--candidate", str(candidate), "--base", str(base)
        )
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(
            report["diff"]["frontend"]["guard"]["rejected_tokens"]["allowed"] is False,
            report["diff"]["frontend"]["guard"],
        )
        expect(statuses(report)["L1.frontend-diff"] == "FAIL", report)
    return "only the declared image placeholder may ride the vision flip"


@case
def a_payload2_document_without_the_settings_half_fails() -> str:
    """The settings half is signed package-body data on payload 2.

    `ember inspect` must print it through the engine's own accessor. A
    version-2 document that omits `frontend_settings` is an inspect
    regression, not a legacy package, so the gate refuses to pass an
    uncompared half.
    """
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        base = harness.package("base.safetensors")
        candidate = harness.package("cand.safetensors")
        document = inspect_doc(frontend=dsv41_frontend(vision=False))
        harness.emit(base, "inspect", document)
        harness.emit(base, "graphs", graphs_doc())
        harness.emit(candidate, "inspect", document)
        harness.emit(candidate, "graphs", graphs_doc())

        proc, report = harness.verdict(
            "--candidate", str(candidate), "--base", str(base)
        )
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.frontend-diff"] == "FAIL", report)
        expect(report["diff"]["frontend"]["settings_missing"] is True, report["diff"])
        detail = next(
            check["detail"]
            for check in report["checks"]
            if check["id"] == "L1.frontend-diff"
        )
        expect("frontend.settings" in detail, detail)
    return "a payload-2 document with no settings half is a STOP"


@case
def an_unsupported_abi_pair_fails() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        package = harness.package("bad.safetensors")
        harness.emit(package, "inspect", inspect_doc(abi=6, contract=2))
        harness.emit(package, "graphs", graphs_doc())
        proc, report = harness.verdict("--candidate", str(package))
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.abi"] == "FAIL", report)
        expect("REJECTED" in json.dumps(report), report)
    return "ABI 6 + contract 2 FAILs the ABI gate"


@case
def a_contract_that_does_not_parse_fails() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        package = harness.package("bad.safetensors")
        harness.emit(
            package,
            "inspect",
            inspect_doc(contract_error="does not parse as a graph contract run"),
        )
        harness.emit(package, "graphs", graphs_doc())
        proc, report = harness.verdict("--candidate", str(package))
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.contract"] == "FAIL", report)
    return "an unparseable contract FAILs"


@case
def a_contract_declaration_change_fails() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        base = harness.package("base.safetensors")
        candidate = harness.package("cand.safetensors")
        harness.emit(base, "inspect", inspect_doc())
        harness.emit(base, "graphs", graphs_doc())
        changed = inspect_doc()
        changed["execution"]["graphs"][0]["sampling_mode"] = "custom"
        harness.emit(candidate, "inspect", changed)
        harness.emit(candidate, "graphs", graphs_doc())
        proc, report = harness.verdict(
            "--candidate", str(candidate), "--base", str(base)
        )
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.contract-diff"] == "FAIL", report)
        entry = report["diff"]["contract"]["changed"][0]
        expect(entry["name"] == "decode1" and "sampling_mode" in entry["fields"], entry)

        proc, report = harness.verdict(
            "--candidate",
            str(candidate),
            "--base",
            str(base),
            "--allow-changed",
            "decode1",
        )
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}")
    return "an execution declaration change FAILs and is attributable"


@case
def an_incoherent_catalogue_fails() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        package = harness.package("bad.safetensors")
        harness.emit(package, "inspect", inspect_doc())
        rows = [graph_row("decode1"), graph_row("decode1")]
        harness.emit(package, "graphs", graphs_doc(rows=rows))
        proc, report = harness.verdict("--candidate", str(package))
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.graphs.rows"] == "FAIL", report)
        expect("duplicate graph" in json.dumps(report), report)
    return "a duplicate catalogue row FAILs"


@case
def a_serving_graph_missing_from_the_catalogue_fails() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        package = harness.package("bad.safetensors")
        harness.emit(package, "inspect", inspect_doc())
        harness.emit(package, "graphs", graphs_doc(names=("decode1",)))
        proc, report = harness.verdict("--candidate", str(package))
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.graphs.contract"] == "FAIL", report)
    return "a contract graph absent from every catalogue FAILs"


@case
def an_ember_failure_is_a_fail_not_a_traceback() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        package = harness.package("bad.safetensors")
        # Only inspect is emitted; graphs exits 1 through the fake's own error.
        harness.emit(package, "inspect", inspect_doc())
        proc, report = harness.verdict("--candidate", str(package))
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect("Traceback" not in proc.stderr, proc.stderr)
        expect(statuses(report)["L1.graphs"] == "FAIL", report)
    return "a failing ember command becomes L1.graphs FAIL, not a crash"


@case
def level_two_refuses_with_the_design_pointer() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        package = harness.package("pkg.safetensors")
        harness.emit(package, "inspect", inspect_doc())
        harness.emit(package, "graphs", graphs_doc())
        proc = harness.run("--candidate", str(package), "--level", "2")
        expect(proc.returncode == 2, f"exit {proc.returncode}: {proc.stderr}")
        expect("not implemented" in proc.stderr, proc.stderr)
    return "--level 2 exits 2 with the design pointer"


@case
def a_missing_publisher_is_a_usage_error() -> str:
    proc = subprocess.run(
        [sys.executable, str(TOOL), "--candidate", "x.safetensors"],
        capture_output=True,
        text=True,
    )
    expect(proc.returncode == 2, f"exit {proc.returncode}: {proc.stderr}")
    expect("--publisher" in proc.stderr, proc.stderr)
    return "a missing --publisher is a usage error"


@case
def a_signed_content_id_is_compared_without_hashing_bytes() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        package = harness.package("signed.safetensors")
        content = hex64("content")
        harness.emit(package, "inspect", inspect_doc(content_id=content))
        harness.emit(package, "graphs", graphs_doc())
        proc, report = harness.verdict(
            "--candidate", str(package), "--base", str(package)
        )
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}")
        digest = report["candidate"]["digest"]
        expect(digest["basis"] == "content-id", digest)
        expect(digest["value"] == content, digest)
        expect(digest["hashed"] == [], digest)
        expect("seconds" not in digest, digest)
        expect(digest["inspect_seconds"] >= 0.0, digest)
        expect(digest["admission"] == "unknown", digest)
        expect("no package file hashed by this tool" in proc.stdout, proc.stdout)
        expect(
            hashlib.sha256(package.read_bytes()).hexdigest()[:16] not in proc.stdout,
            proc.stdout,
        )

        proc, report = harness.verdict(
            "--candidate", str(package), "--base", str(package), "--full-sha"
        )
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}")
        digest = report["candidate"]["digest"]
        expect(digest["basis"] == "file-bytes", digest)
        expect(digest["value"] == hashlib.sha256(package.read_bytes()).hexdigest(), digest)
        expect(digest["hashed"] == [str(package)], digest)
        expect(digest["hash_seconds"] >= 0.0, digest)
        expect("seconds" not in digest, digest)
        expect("whole file hashed: --full-sha" in proc.stdout, proc.stdout)
    return "a signed content id is compared without reading package bytes; --full-sha hashes and says so"


@case
def a_legacy_package_hashes_its_file_and_names_it() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        package = harness.package("legacy.safetensors")
        harness.emit(package, "inspect", inspect_doc())
        harness.emit(package, "graphs", graphs_doc())
        proc, report = harness.verdict("--candidate", str(package))
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}")
        digest = report["candidate"]["digest"]
        expect(digest["basis"] == "file-bytes", digest)
        expect(digest["reason"] == "no signed content id", digest)
        expect(digest["hashed"] == [str(package)], digest)
        expect(digest["hash_seconds"] >= 0.0, digest)
        expect(digest["inspect_seconds"] >= 0.0, digest)
        expect("whole file hashed: no signed content id" in proc.stdout, proc.stdout)
    return "a package without a signed content id hashes its file and names it"


@case
def changing_one_content_id_byte_fails() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        base = harness.package("base.safetensors")
        candidate = harness.package("cand.safetensors")
        old_content = "a" * 64
        new_content = "a" * 63 + "b"
        harness.emit(base, "inspect", inspect_doc(content_id=old_content))
        harness.emit(base, "graphs", graphs_doc())
        harness.emit(candidate, "inspect", inspect_doc(content_id=new_content))
        harness.emit(candidate, "graphs", graphs_doc())

        proc, report = harness.verdict(
            "--candidate", str(candidate), "--base", str(base)
        )
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.package-diff"] == "FAIL", report)
        change = report["diff"]["package"]["content-id"]
        expect(change["base"][0] == old_content, change)
        expect(change["candidate"][0] == new_content, change)
        detail = next(
            check["detail"]
            for check in report["checks"]
            if check["id"] == "L1.package-diff"
        )
        expect("content-id" in detail, detail)
        expect("content id value" not in detail, detail)

        proc, report = harness.verdict(
            "--candidate",
            str(candidate),
            "--base",
            str(base),
            "--allow-package-change",
            "content-id",
        )
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}")
        detail = next(
            check["detail"]
            for check in report["checks"]
            if check["id"] == "L1.package-diff"
        )
        expect("allowed: content-id" in detail, detail)
        expect("content id value" not in detail, detail)
    return "one changed content-id byte FAILs; --allow-package-change content-id accepts it"


@case
def a_one_byte_package_change_fails_without_a_signed_id() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        base = harness.package("base.safetensors", b"package")
        candidate = harness.package("cand.safetensors", b"packagf")
        harness.emit(base, "inspect", inspect_doc())
        harness.emit(base, "graphs", graphs_doc())
        harness.emit(candidate, "inspect", inspect_doc())
        harness.emit(candidate, "graphs", graphs_doc())

        proc, report = harness.verdict(
            "--candidate", str(candidate), "--base", str(base)
        )
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.package-diff"] == "FAIL", report)
        expect("content-sha256" in report["diff"]["package"], report["diff"])

        proc, report = harness.verdict(
            "--candidate",
            str(candidate),
            "--base",
            str(base),
            "--allow-package-change",
            "content-sha256",
        )
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}")
    return "a one-byte change FAILs when the package has no signed content id"


@case
def a_width_rung_served_by_a_wider_bucket_fails() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        base = harness.package("base.safetensors")
        candidate = harness.package("cand.safetensors")
        names = ("decode1", "decode14", "prefill64")
        harness.emit(base, "inspect", inspect_doc())
        harness.emit(base, "graphs", graphs_doc())
        bucket = inspect_doc(graph_names=names)
        for row in bucket["execution"]["graphs"]:
            if row["name"] == "decode14":
                row["batch_capacity"] = 16
                row["packed_token_capacity"] = 16
        harness.emit(candidate, "inspect", bucket)
        harness.emit(
            candidate, "graphs", graphs_doc(rows=[graph_row(name) for name in names])
        )
        proc, report = harness.verdict(
            "--candidate", str(candidate), "--base", str(base)
        )
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.graphs.widths"] == "FAIL", report)
        detail = next(
            check["detail"]
            for check in report["checks"]
            if check["id"] == "L1.graphs.widths"
        )
        expect("decode14" in detail, detail)
        expect("batch_capacity 16" in detail, detail)
        expect("packed_token_capacity 16" in detail, detail)

        exact = inspect_doc(graph_names=names)
        for row in exact["execution"]["graphs"]:
            if row["name"] == "decode14":
                row["packed_token_capacity"] = 14
        harness.emit(candidate, "inspect", exact)
        proc, report = harness.verdict(
            "--candidate", str(candidate), "--base", str(base)
        )
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.graphs.widths"] == "PASS", report)
    return "a decode14 rung served by a 16 bucket FAILs; the exact 14 rung PASSes"


@case
def a_prefill_rung_served_by_a_wider_bucket_fails() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        candidate = harness.package("pkg.safetensors")
        document = inspect_doc(graph_names=("prefill14",))
        row = document["execution"]["graphs"][0]
        row["token_capacity"] = 16
        row["packed_token_capacity"] = 16
        harness.emit(candidate, "inspect", document)
        harness.emit(candidate, "graphs", graphs_doc(rows=[graph_row("prefill14")]))
        proc, report = harness.verdict("--candidate", str(candidate))
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.graphs.widths"] == "FAIL", report)
        expect("prefill14" in proc.stdout, proc.stdout)
    return "a prefill14 rung declared as a 16-token bucket FAILs"


@case
def inspect_gets_the_same_authentication_flags_as_graphs() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        package = harness.package("pkg.safetensors")
        harness.emit(package, "inspect", inspect_doc(content_id=hex64("content")))
        harness.emit(package, "graphs", graphs_doc())
        receipt = Path(tmp) / "receipts.json"
        proc, report = harness.verdict(
            "--candidate",
            str(package),
            "--receipt-cache",
            str(receipt),
            "--paranoid",
        )
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}")
        inspect = harness.argv(package, "inspect")
        graphs = harness.argv(package, "graphs")
        for label, argv in (("inspect", inspect), ("graphs", graphs)):
            expect("--publisher" in argv, (label, argv))
            expect(str(PUBLISHER) in argv, (label, argv))
            expect("--receipt-cache" in argv, (label, argv))
            expect(str(receipt) in argv, (label, argv))
            expect("--paranoid" in argv, (label, argv))
        expect(report["candidate"]["digest"]["admission"] == "disabled", report)
    return "inspect is authenticated with the same publisher/receipt/paranoid flags as graphs"


@case
def a_failed_inspect_makes_the_package_diff_not_applicable() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        base = harness.package("base.safetensors")
        candidate = harness.package("cand.safetensors")
        harness.emit(base, "inspect", inspect_doc())
        harness.emit(base, "graphs", graphs_doc())
        # Candidate graphs parse but inspect fails: the graph diff is real, the
        # package/contract diffs have no document to compare.
        harness.emit(candidate, "graphs", graphs_doc())
        proc, report = harness.verdict(
            "--candidate", str(candidate), "--base", str(base)
        )
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.inspect"] == "FAIL", report)
        expect(statuses(report)["L1.package-diff"] == "N/A", report)
        expect(statuses(report)["L1.contract-diff"] == "N/A", report)
        expect(statuses(report)["L1.graphs.changed"] == "PASS", report)
        expect(report["diff"]["package"] is None, report["diff"])
        expect(report["diff"]["contract"] is None, report["diff"])
        expect("unallowed package change" not in proc.stdout, proc.stdout)
        expect("removed" not in json.dumps(report["diff"]["contract"]), report["diff"])
    return "a failed inspect makes the package/contract diffs N/A, not a fabricated change list"


@case
def a_failed_graphs_command_makes_the_graph_diff_not_applicable() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        base = harness.package("base.safetensors")
        candidate = harness.package("cand.safetensors")
        harness.emit(base, "inspect", inspect_doc())
        harness.emit(base, "graphs", graphs_doc())
        harness.emit(candidate, "inspect", inspect_doc())
        proc, report = harness.verdict(
            "--candidate", str(candidate), "--base", str(base)
        )
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.graphs"] == "FAIL", report)
        expect(statuses(report)["L1.graphs.changed"] == "N/A", report)
        expect(report["diff"]["ranks"] is None, report["diff"])
        detail = next(
            check["detail"]
            for check in report["checks"]
            if check["id"] == "L1.graphs.changed"
        )
        expect("candidate graphs did not parse" in detail, detail)
        expect("graphs:" not in proc.stdout, proc.stdout)
    return "a failed graphs command makes the byte diff N/A instead of 0 identical/0 removed"


@case
def an_unknown_package_allow_field_is_a_usage_error() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        package = harness.package("pkg.safetensors")
        harness.emit(package, "inspect", inspect_doc())
        harness.emit(package, "graphs", graphs_doc())
        proc = harness.run(
            "--candidate",
            str(package),
            "--allow-package-change",
            "contentid",
        )
        expect(proc.returncode == 2, f"exit {proc.returncode}: {proc.stderr}")
        expect("unknown --allow-package-change field(s): contentid" in proc.stderr, proc.stderr)
        expect("content-sha256" in proc.stderr, proc.stderr)
    return "a typo in --allow-package-change exits 2 and names the known fields"


@case
def a_dropped_rank_reports_its_graphs_as_removed() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        base = harness.package("base.safetensors")
        candidate = harness.package("cand.safetensors")
        names = ("decode1", "prefill64")
        harness.emit(base, "inspect", inspect_doc(graph_names=names))
        harness.emit(base, "graphs", graphs_doc(ranks=2, names=names))
        harness.emit(candidate, "inspect", inspect_doc(graph_names=names))
        harness.emit(candidate, "graphs", graphs_doc(ranks=1, names=names))
        proc, report = harness.verdict(
            "--candidate",
            str(candidate),
            "--base",
            str(base),
            "--allow-package-change",
            "ranks",
        )
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.package-diff"] == "PASS", report)
        expect(statuses(report)["L1.graphs.changed"] == "FAIL", report)
        expect(report["summary"]["removed"] == 2, report["summary"])
        removed = {
            entry["name"]
            for rank in report["diff"]["ranks"]
            if rank["rank"] == 1
            for entry in rank["removed"]
        }
        expect(removed == set(names), report["diff"])

        proc, report = harness.verdict(
            "--candidate",
            str(candidate),
            "--base",
            str(base),
            "--allow-package-change",
            "ranks",
            "--allow-removed",
            "*",
        )
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.graphs.changed"] == "PASS", report)
    return "a dropped rank reports its graphs as removed, not zero"


@case
def a_dense_width_row_may_declare_a_draft_count() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Harness(Path(tmp))
        package = harness.package("pkg.safetensors")
        names = ("decode14", "prefill14")
        document = inspect_doc(graph_names=names)
        for row in document["execution"]["graphs"]:
            # The runtime only binds name<->descriptor for speculative rows;
            # a future MTP-decode row may declare these without a false FAIL.
            row["draft_tokens"] = 7
            row["confidence_width"] = 8
        harness.emit(package, "inspect", document)
        harness.emit(
            package, "graphs", graphs_doc(rows=[graph_row(name) for name in names])
        )
        proc, report = harness.verdict("--candidate", str(package))
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.graphs.widths"] == "PASS", report)

        document["execution"]["graphs"][0]["batch_capacity"] = 16
        harness.emit(package, "inspect", document)
        proc, report = harness.verdict("--candidate", str(package))
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}")
        expect(statuses(report)["L1.graphs.widths"] == "FAIL", report)
        expect("batch_capacity 16" in json.dumps(report), report)
    return "dense/prefill width rows are not required to declare draft/confidence; capacity names still bind"


@case
def the_real_package_with_one_flipped_byte_fails() -> str:
    ember = os.environ.get("EMBER_BIN")
    if not ember or not Path(ember).is_file():
        return "SKIP (set EMBER_BIN to run the real-binary byte-change negative)"
    source = FIXTURES / "abi5-ple-spec-tp2-prepared.safetensors"
    with tempfile.TemporaryDirectory() as tmp:
        candidate = Path(tmp) / "flipped.safetensors"
        payload = bytearray(source.read_bytes())
        payload[-1] ^= 0xFF
        candidate.write_bytes(payload)
        report_path = Path(tmp) / "report.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(TOOL),
                "--candidate",
                str(candidate),
                "--publisher",
                str(PUBLISHER),
                "--ember",
                ember,
                "--report",
                str(report_path),
            ],
            capture_output=True,
            text=True,
        )
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}\n{proc.stdout}")
        report = json.loads(report_path.read_text())
        expect(report["verdict"] == "FAIL", report)
        expect(statuses(report)["L1.inspect"] == "FAIL", report)
        # With --publisher the admitted package refuses the flipped stored byte
        # at its signed payload digest before the content id is even compared;
        # without it the same byte is a content-id mismatch. Either is the one
        # cause, and neither is a fabricated package/contract diff.
        detail = next(
            check["detail"] for check in report["checks"] if check["id"] == "L1.inspect"
        )
        expect(
            "content_id mismatch" in detail or "payload" in detail,
            detail,
        )
        digest = report["candidate"]["digest"]
        expect(digest["basis"] == "unavailable", digest)
        expect(digest["hashed"] == [], digest)
    return "one flipped byte of a real package FAILs without re-hashing it"


@case
def the_real_prepared_fixture_compares_signed_identity() -> str:
    ember = os.environ.get("EMBER_BIN")
    if not ember or not Path(ember).is_file():
        return "SKIP (set EMBER_BIN to run the real-binary content-id smoke)"
    package = FIXTURES / "abi5-ple-spec-tp2-prepared.safetensors"
    with tempfile.TemporaryDirectory() as tmp:
        report_path = Path(tmp) / "report.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(TOOL),
                "--candidate",
                str(package),
                "--base",
                str(package),
                "--publisher",
                str(PUBLISHER),
                "--ember",
                ember,
                "--report",
                str(report_path),
            ],
            capture_output=True,
            text=True,
        )
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}\n{proc.stdout}")
        report = json.loads(report_path.read_text())
        expect(report["verdict"] == "PASS", report)
        expect(report["summary"]["identical"] == 4, report["summary"])
        digest = report["candidate"]["digest"]
        expect(digest["basis"] == "content-id", digest)
        expect(digest["hashed"] == [], digest)
        expect(digest["verified"] is True, digest)
        expect(digest["admission"] == "cold", digest)
        expect("cold admission re-read the stored bytes" in proc.stdout, proc.stdout)
    return "the real content-id fixture compares the signed identity, not file bytes"


def package_bytes_read(log: Path, package: Path) -> int:
    """Sum the counter's reads whose descriptor resolved to the package path."""
    if not log.is_file():
        return 0
    target = str(package)
    total = 0
    for line in log.read_text().splitlines():
        count, _, path = line.partition("\t")
        if path == target and count.isdigit():
            total += int(count)
    return total


@case
def the_real_payload2_fixture_decides_from_a_warm_receipt() -> str:
    ember = os.environ.get("EMBER_BIN")
    if not ember or not Path(ember).is_file():
        return "SKIP (set EMBER_BIN to run the payload-2 warm-receipt test)"
    package = FIXTURES / "abi5-ple-spec-tp2-prepared.safetensors"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        receipts = root / "receipts.json"
        seal = subprocess.run(
            [
                ember,
                "seal",
                str(package),
                "--publisher",
                str(PUBLISHER),
                "--receipt-cache",
                str(receipts),
            ],
            capture_output=True,
            text=True,
        )
        expect(seal.returncode == 0, f"seal exit {seal.returncode}: {seal.stderr}")

        report_path = root / "report.json"
        argv = [
            sys.executable,
            str(TOOL),
            "--candidate",
            str(package),
            "--base",
            str(package),
            "--publisher",
            str(PUBLISHER),
            "--receipt-cache",
            str(receipts),
            "--ember",
            ember,
            "--report",
            str(report_path),
        ]
        proc = subprocess.run(argv, capture_output=True, text=True)
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}\n{proc.stdout}")
        report = json.loads(report_path.read_text())
        expect(report["verdict"] == "PASS", report)
        expect(report["summary"]["identical"] == 4, report["summary"])
        inspect = report["candidate"]["inspect"]
        expect(inspect["content_version"] == 2, inspect)
        expect(inspect["content_verified"] is True, inspect)
        digest = report["candidate"]["digest"]
        expect(digest["basis"] == "content-id", digest)
        expect(digest["admission"] in ("warm", "sealed"), digest)
        expect(digest["hashed"] == [], digest)
        expect(digest["verified"] is True, digest)
        expect("seconds" not in digest, digest)
        expect("warm receipt" in proc.stdout or "sealed receipt" in proc.stdout, proc.stdout)

        cc = shutil.which("cc")
        lib = root / "readcount.so"
        compiled = False
        if cc:
            source = root / "readcount.c"
            source.write_text(READCOUNT_C)
            build = subprocess.run(
                [cc, "-shared", "-fPIC", "-O2", "-o", str(lib), str(source), "-ldl"],
                capture_output=True,
                text=True,
            )
            compiled = build.returncode == 0
        if not compiled:
            return (
                "payload-2 warm receipt is authenticated and verified; "
                "byte-count SKIP (no cc for the read counter)"
            )

        wrapper = root / "ember-count"
        wrapper.write_text(READCOUNT_WRAPPER)
        wrapper.chmod(0o755)
        log = root / "inspect-reads.log"
        env = dict(
            os.environ,
            VP_REAL_EMBER=ember,
            VP_READCOUNT_LIB=str(lib),
            VP_READCOUNT_LOG=str(log),
        )
        argv[argv.index("--ember") + 1] = str(wrapper)
        proc = subprocess.run(argv, capture_output=True, text=True, env=env)
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}\n{proc.stdout}")
        report = json.loads(report_path.read_text())
        expect(report["verdict"] == "PASS", report)
        tool_read = package_bytes_read(log, package)
        size = package.stat().st_size
        expect(tool_read > 0, "the counter saw no inspect reads")
        expect(
            tool_read < size // 2,
            f"level 1's inspect read {tool_read} B of a {size} B payload-2 package",
        )

        # Control: without a publisher inspect takes the recompute branch and
        # streams the v2 storage section. The counter must see that, or the
        # warm-receipt bound above proves nothing.
        control_log = root / "control-reads.log"
        control = subprocess.run(
            [ember, "inspect", str(package), "--json"],
            capture_output=True,
            text=True,
            env=dict(os.environ, LD_PRELOAD=str(lib), READCOUNT_LOG=str(control_log)),
        )
        expect(control.returncode == 0, f"control exit {control.returncode}: {control.stderr}")
        control_read = package_bytes_read(control_log, package)
        expect(control_read > size // 2, f"control read only {control_read} B of {size} B")
        expect(control_read > tool_read, (control_read, tool_read))
    return (
        "a payload-2 v2 fixture passes from a warm receipt; inspect reads under "
        "half the file versus the recompute control"
    )


@case
def the_real_content_id_value_change_fails() -> str:
    ember = os.environ.get("EMBER_BIN")
    if not ember or not Path(ember).is_file():
        return "SKIP (set EMBER_BIN to run the real-binary content-id negative)"
    base = FIXTURES / "abi5-ple-spec-tp2-prepared.safetensors"
    candidate = FIXTURES / "abi5-ple-spec-tp2-content-id-v2.safetensors"
    with tempfile.TemporaryDirectory() as tmp:
        report_path = Path(tmp) / "report.json"
        argv = [
            sys.executable,
            str(TOOL),
            "--candidate",
            str(candidate),
            "--base",
            str(base),
            "--publisher",
            str(PUBLISHER),
            "--ember",
            ember,
            "--report",
            str(report_path),
        ]
        proc = subprocess.run(argv, capture_output=True, text=True)
        expect(proc.returncode == 1, f"exit {proc.returncode}: {proc.stderr}\n{proc.stdout}")
        report = json.loads(report_path.read_text())
        expect(report["verdict"] == "FAIL", report)
        expect("content-id" in report["diff"]["package"], report["diff"])
        expect(report["summary"]["identical"] == 4, report["summary"])

        argv += ["--allow-package-change", "content-id"]
        proc = subprocess.run(argv, capture_output=True, text=True)
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}\n{proc.stdout}")
        report = json.loads(report_path.read_text())
        expect(report["verdict"] == "PASS", report)
    return "the real v2 content id FAILs against the prepared package and is attributable"


@case
def the_real_binary_passes_the_two_rank_fixture() -> str:
    ember = os.environ.get("EMBER_BIN")
    if not ember or not Path(ember).is_file():
        return "SKIP (set EMBER_BIN to run the real-binary smoke)"
    package = FIXTURES / "abi5-ple-spec-tp2.safetensors"
    with tempfile.TemporaryDirectory() as tmp:
        report_path = Path(tmp) / "report.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(TOOL),
                "--candidate",
                str(package),
                "--base",
                str(package),
                "--publisher",
                str(PUBLISHER),
                "--ember",
                ember,
                "--report",
                str(report_path),
            ],
            capture_output=True,
            text=True,
        )
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}\n{proc.stdout}")
        report = json.loads(report_path.read_text())
        expect(report["verdict"] == "PASS", report)
        expect(report["summary"]["identical"] == 4, report["summary"])
    return "the real binary digs 2 ranks x 2 graphs and PASSes"


@case
def the_real_payload2_document_feeds_the_frontend_gate() -> str:
    """A real `ember inspect` document, not a canned one, drives the diff.

    The fixture is a real signed payload-2 container: its settings live in the
    package body's field 6, which the tail scan cannot see. The test proves the
    tool receives both halves and actually compares the settings keys.
    """
    ember = os.environ.get("EMBER_BIN")
    if not ember or not Path(ember).is_file():
        return "SKIP (set EMBER_BIN to run the real payload-2 frontend test)"
    package = FIXTURES / "abi5-ple-spec-tp2.safetensors"
    proc = subprocess.run(
        [ember, "inspect", str(package), "--json"],
        capture_output=True,
        text=True,
    )
    expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}")
    document = json.loads(proc.stdout)
    expect(isinstance(document.get("frontend"), dict), document.keys())
    settings = document.get("frontend_settings")
    expect(isinstance(settings, dict), document.keys())
    expect(settings.get("eos_token_ids") == [2], settings)

    tool = runpy.run_path(str(TOOL), run_name="verify_package")
    frontend_changes = tool["frontend_changes"]
    frontend_failures = tool["frontend_failures"]
    pair = {"inspect": document, "version": 2}
    same = frontend_changes(pair, pair)
    expect(same["comparable"] is True, same)
    expect(same["settings_comparable"] is True, same)
    expect(frontend_failures(same) == [], same)

    # Change the real stop id, not a key the fixture leaves at its default, so
    # the test proves the engine-used settings are compared.
    other = json.loads(proc.stdout)
    other["frontend_settings"]["eos_token_ids"] = [3]
    diff = frontend_changes({"inspect": other, "version": 2}, pair)
    expect(diff["settings_chat"].get("eos_token_ids") == [[2], [3]], diff)
    expect(frontend_failures(diff) == ["eos_token_ids"], diff)

    # End to end: the same real package on both sides PASSes through the
    # settings comparison, not the "not comparable" fallback.
    with tempfile.TemporaryDirectory() as tmp:
        report_path = Path(tmp) / "report.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(TOOL),
                "--candidate",
                str(package),
                "--base",
                str(package),
                "--publisher",
                str(PUBLISHER),
                "--ember",
                ember,
                "--report",
                str(report_path),
            ],
            capture_output=True,
            text=True,
        )
        expect(proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr}\n{proc.stdout}")
        report = json.loads(report_path.read_text())
        expect(statuses(report)["L1.frontend-diff"] == "PASS", report)
        detail = next(
            check["detail"]
            for check in report["checks"]
            if check["id"] == "L1.frontend-diff"
        )
        expect(detail == "frontend declaration matches", detail)
        expect(report["summary"]["frontend_chat_changes"] == 0, report["summary"])
        expect(report["summary"]["frontend_vision_changes"] == 0, report["summary"])
    return "the real payload-2 document carries both halves and compares the settings"


def main() -> int:
    if not TOOL.is_file():
        print(f"tool not found: {TOOL}", file=sys.stderr)
        return 2
    failed = 0
    for function in CASES:
        name = function.__name__.replace("_", " ")
        try:
            detail = function()
        except AssertionError as error:
            failed += 1
            print(f"FAIL  {name}: {error}")
        except Exception as error:  # noqa: BLE001 - report every test crash
            failed += 1
            print(f"ERROR {name}: {type(error).__name__}: {error}")
        else:
            print(f"PASS  {name}: {detail}")
    print(
        f"\n{len(CASES) - failed}/{len(CASES)} passed"
        if not failed
        else f"\n{len(CASES) - failed}/{len(CASES)} passed, {failed} failed"
    )
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
