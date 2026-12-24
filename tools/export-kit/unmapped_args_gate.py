#!/usr/bin/env python3
"""Mandatory post-pack CPU gate: fail closed if any graph references an unmapped reservation VA.

Reads a payload-format-2 Flare package (`model.safetensors` + its referenced per-rank
`graphs.safetensors` payloads) purely on CPU (`CUDA_VISIBLE_DEVICES=""`, stdlib + libzstd)
without touching GPUs or multi-GB weight payloads.

For every deployment, every signed rank (supporting both inline `SignedRank.body` and
zstd-compressed `SignedRank.external_body` `flare.body.<sha256>` tensors), and every
captured graph in `flare.manifest`:
  - Builds the rank's declared VA reservation intervals and mapped allocation intervals
    matching Ember's `build_audit_intervals` (merging rank `r` with rank `0` of the same
    deployment, and rounding runtime `Sizing` extents `unit_bytes * maximum` up to
    `allocation.alignment` to match `payload2::validate::allocation_extent`).
  - Decompresses the graph blob and audits kernel node arguments:
      1. Every 8-byte scalar argument (`len == 8`), matching Ember's `audit_own_arguments`.
      2. Under `--struct-mode cublas` (default), also all complete 8-byte-aligned words inside
         any `> 8 B` parameter struct (including non-multiple-of-8 structs such as 60-byte
         `cublasSplitKParams`) of `nvjet_*` / `cublasLt` / `cublas` kernels, catching
         struct-embedded split-K workspace pointers without triggering false positives on
         uninitialized 4-byte C++ tail/interior padding in CuTe/ATen kernel param structs.
         Use `--struct-mode none` for 8-byte scalars only, or `--struct-mode all` for full
         diagnostic struct scanning.
  - Any 64-bit value falling inside a declared reservation that is NOT covered by any declared
    allocation is reported as an unmapped reservation reference and fails the gate (`rc = 1`).

usage: unmapped_args_gate.py <package-dir-or-model.safetensors> [--json-out <path>]
       [--rank <r>]... [--struct-mode {cublas,none,all}] [--max-findings-per-graph <n>]
exit: 0 clean (zero unmapped args across all ranks/graphs), 1 unmapped args found, 2 error/usage
"""
from __future__ import annotations

import argparse
import bisect
import ctypes
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
MEMORY_KIND = {0: "device", 1: "mapped_host", 2: "peer"}
STRUCT_MODES = ("cublas", "none", "all")


def _is_cublas_struct_symbol(sym: str) -> bool:
    return sym.startswith("nvjet_") or "cublasLt" in sym or "cublas" in sym


class _ZstdDecompressor:
    """Decompress zstd frames via python `zstandard`, `libzstd.so*`, or `zstd` CLI."""

    def __init__(self) -> None:
        self._mode: str | None = None
        self._zstd_mod: Any = None
        self._lib: Any = None
        try:
            import zstandard  # type: ignore[import-not-found]

            self._zstd_mod = zstandard.ZstdDecompressor()
            self._mode = "zstandard"
            return
        except Exception:  # noqa: BLE001
            pass

        for soname in ("libzstd.so.1", "libzstd.so", "libzstd.dylib"):
            try:
                lib = ctypes.CDLL(soname)
                lib.ZSTD_decompress.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                ]
                lib.ZSTD_decompress.restype = ctypes.c_size_t
                lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
                lib.ZSTD_isError.restype = ctypes.c_uint
                lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
                lib.ZSTD_getErrorName.restype = ctypes.c_char_p
                self._lib = lib
                self._mode = "ctypes"
                return
            except OSError:
                continue

        self._mode = "cli"

    def decompress(self, data: bytes, expected_size: int, *, require_zstd: bool = False) -> bytes:
        if not data.startswith(ZSTD_MAGIC):
            if require_zstd:
                raise RuntimeError("expected zstd-compressed payload frame")
            return data
        if self._mode == "zstandard":
            out = self._zstd_mod.decompress(data, max_output_size=max(expected_size, 1))
            if expected_size and len(out) != expected_size:
                raise RuntimeError(
                    f"zstd decoded {len(out)} B, manifest declared {expected_size} B"
                )
            return out
        if self._mode == "ctypes":
            if expected_size <= 0:
                raise RuntimeError("zstd ctypes decode requires positive decoded_nbytes")
            buf = ctypes.create_string_buffer(expected_size)
            rc = self._lib.ZSTD_decompress(buf, expected_size, data, len(data))
            if self._lib.ZSTD_isError(rc):
                err = self._lib.ZSTD_getErrorName(rc)
                msg = err.decode("utf-8", "replace") if err else f"code {rc}"
                raise RuntimeError(f"libzstd decompress failed: {msg}")
            if rc != expected_size:
                raise RuntimeError(
                    f"libzstd decoded {rc} B, manifest declared {expected_size} B"
                )
            return buf.raw
        proc = subprocess.run(
            ["zstd", "-dc"],
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"zstd CLI failed: {proc.stderr.decode('utf-8', 'replace').strip()}"
            )
        if expected_size and len(proc.stdout) != expected_size:
            raise RuntimeError(
                f"zstd CLI decoded {len(proc.stdout)} B, manifest declared {expected_size} B"
            )
        return proc.stdout


def _read_varint(buf: bytes | memoryview, pos: int) -> tuple[int, int]:
    b = buf[pos]
    if b < 0x80:
        return b, pos + 1
    val = b & 0x7F
    pos += 1
    shift = 7
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if b < 0x80:
            return val, pos
        shift += 7
        if shift > 63:
            raise ValueError("protobuf varint overflow")
    raise ValueError("truncated protobuf varint")


def _parse_pb_fields(buf: bytes | memoryview) -> dict[int, list[Any]]:
    """Decode one protobuf message into `{field_number: [values...]}`."""
    pos = 0
    n = len(buf)
    out: dict[int, list[Any]] = {}
    while pos < n:
        key, pos = _read_varint(buf, pos)
        fnum = key >> 3
        wtype = key & 7
        if wtype == 0:
            val, pos = _read_varint(buf, pos)
        elif wtype == 1:
            if pos + 8 > n:
                raise ValueError("truncated fixed64")
            val = struct.unpack_from("<Q", buf, pos)[0]
            pos += 8
        elif wtype == 2:
            ln, pos = _read_varint(buf, pos)
            if pos + ln > n:
                raise ValueError("truncated length-delimited field")
            val = bytes(buf[pos : pos + ln])
            pos += ln
        elif wtype == 5:
            if pos + 4 > n:
                raise ValueError("truncated fixed32")
            val = struct.unpack_from("<I", buf, pos)[0]
            pos += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wtype}")
        out.setdefault(fnum, []).append(val)
    return out


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        hlen = struct.unpack("<Q", raw_len)[0]
        raw_hdr = fh.read(hlen)
        if len(raw_hdr) != hlen:
            raise ValueError(f"{path}: truncated safetensors header")
        return json.loads(raw_hdr.decode("utf-8")), 8 + hlen


def _read_safetensors_tensor(
    path: Path,
    tensor_name: str,
    *,
    header_cache: dict[Path, tuple[dict[str, Any], int]] | None = None,
) -> bytes:
    if header_cache is not None and path in header_cache:
        hdr, data_base = header_cache[path]
    else:
        hdr, data_base = _read_safetensors_header(path)
        if header_cache is not None:
            header_cache[path] = (hdr, data_base)
    entry = hdr.get(tensor_name)
    if entry is None:
        raise KeyError(f"{path}: missing tensor {tensor_name!r}")
    start, end = entry["data_offsets"]
    with path.open("rb") as fh:
        fh.seek(data_base + start)
        data = fh.read(end - start)
    if len(data) != end - start:
        raise ValueError(f"{path}: short read on tensor {tensor_name!r}")
    return data


def _resolve_signed_rank_body(
    sr: dict[int, list[Any]],
    model_file: Path,
    zstd: _ZstdDecompressor,
    header_cache: dict[Path, tuple[dict[str, Any], int]],
) -> bytes:
    """Resolve `SignedRank` inline `body` (field 3) or `external_body` (field 5)."""
    inline_vals = [b for b in sr.get(3, ()) if b]
    ext_vals = sr.get(5, ())
    if len(inline_vals) > 1 or len(ext_vals) > 1:
        raise ValueError("duplicate SignedRank body field")
    if inline_vals and ext_vals:
        raise ValueError("both inline and external SignedRank bodies present")
    if inline_vals:
        return inline_vals[0]
    if not ext_vals:
        raise ValueError("SignedRank has neither inline body nor external_body")

    ext = _parse_pb_fields(ext_vals[0])
    digest = ext.get(1, [b""])[0]
    stored = int(ext.get(2, [0])[0])
    decoded = int(ext.get(3, [0])[0])
    if len(digest) != 32:
        raise ValueError(f"external_body sha256 must be 32 bytes, got {len(digest)}")
    if stored <= 0 or decoded <= 0:
        raise ValueError(f"invalid external_body lengths stored={stored} decoded={decoded}")
    tensor_name = f"flare.body.{digest.hex()}"
    frame = _read_safetensors_tensor(model_file, tensor_name, header_cache=header_cache)
    if len(frame) != stored:
        raise ValueError(f"{tensor_name}: stored length {len(frame)} != declared {stored}")
    if hashlib.sha256(frame).digest() != digest:
        raise ValueError(f"{tensor_name}: compressed SHA-256 mismatch")
    return zstd.decompress(frame, decoded, require_zstd=True)


def _validate_rel_path(pkg_dir: Path, rel: str) -> Path:
    if not rel:
        return pkg_dir / "model.safetensors"
    if rel.startswith("/") or "\\" in rel or "\x00" in rel:
        raise ValueError(f"invalid payload location path: {rel!r}")
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"invalid payload location component in {rel!r}")
    resolved = (pkg_dir / rel).resolve()
    root = pkg_dir.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"payload location escapes package root: {rel!r}")
    return resolved


def _merge_intervals(intervals: list[tuple[int, int]]) -> tuple[list[int], list[int]]:
    """Merge half-open `[start, end)` intervals and return parallel `(starts, ends)` lists."""
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return [], []
    starts: list[int] = [valid[0][0]]
    ends: list[int] = [valid[0][1]]
    for s, e in valid[1:]:
        if s <= ends[-1]:
            if e > ends[-1]:
                ends[-1] = e
        else:
            starts.append(s)
            ends.append(e)
    return starts, ends


def _nearest_allocs(
    va: int, sorted_allocs: list[tuple[int, int, str, str]]
) -> dict[str, Any]:
    starts = [a[0] for a in sorted_allocs]
    idx = bisect.bisect_right(starts, va)
    out: dict[str, Any] = {}
    if idx > 0:
        s, e, name, mem = sorted_allocs[idx - 1]
        out["prev"] = {
            "name": name,
            "memory": mem,
            "start": f"0x{s:x}",
            "end": f"0x{e:x}",
            "gap_bytes": va - e,
        }
    if idx < len(sorted_allocs):
        s, e, name, mem = sorted_allocs[idx]
        out["next"] = {
            "name": name,
            "memory": mem,
            "start": f"0x{s:x}",
            "end": f"0x{e:x}",
            "gap_bytes": s - va,
        }
    return out


def _scan_graph_blob(
    blob: bytes,
    *,
    funcs: list[tuple[str, str]],
    cublas_cat_flags: list[bool],
    res_starts: list[int],
    res_ends: list[int],
    map_starts: list[int],
    map_ends: list[int],
    struct_mode: str,
    max_findings: int,
) -> dict[str, Any]:
    """Fast-path protobuf scanner over one decrypted/decompressed graph blob."""
    min_res = res_starts[0] if res_starts else 0
    max_res = res_ends[-1] if res_ends else 0
    has_res = bool(res_starts)
    scan_all_structs = struct_mode == "all"
    scan_cublas_structs = struct_mode == "cublas"

    blob_len = len(blob)
    pos = 0
    rec_idx = 0
    node_ord = 0
    scalar_args_checked = 0
    struct_words_checked = 0
    unmapped_scalar = 0
    unmapped_struct = 0
    va_counts: Counter[str] = Counter()
    sym_counts: Counter[str] = Counter()
    findings: list[dict[str, Any]] = []

    unpack_from = struct.unpack_from
    bisect_right = bisect.bisect_right
    read_varint = _read_varint
    n_funcs = len(funcs)

    while pos + 4 <= blob_len:
        rec_len = unpack_from("<I", blob, pos)[0]
        rec_start = pos + 4
        rec_end = rec_start + rec_len
        if rec_len == 0 or rec_end > blob_len:
            raise ValueError(f"corrupt graph record length {rec_len} at byte {pos}")
        pos = rec_end

        # Node records carry field 1 length-delimited (`0x0a`) with no field 2.
        if blob[rec_start] == 0x0A:
            b1 = blob[rec_start + 1]
            if b1 < 0x80:
                nm_len = b1
                p = rec_start + 2
            else:
                nm_len, p = read_varint(blob, rec_start + 1)
            nm_end = p + nm_len
            if nm_end > rec_end:
                raise ValueError(f"truncated NodeMsg in record {rec_idx}")
            is_node = True
            if nm_end < rec_end:
                tail = nm_end
                while tail < rec_end:
                    k, tail = read_varint(blob, tail)
                    fn, wt = k >> 3, k & 7
                    if fn == 2:
                        is_node = False
                        break
                    if wt == 0:
                        _, tail = read_varint(blob, tail)
                    elif wt == 1:
                        tail += 8
                    elif wt == 2:
                        l2, tail = read_varint(blob, tail)
                        tail += l2
                    elif wt == 5:
                        tail += 4
                    else:
                        raise ValueError(f"unsupported wire type {wt} in record {rec_idx}")

            if is_node:
                cat_idx = 0
                arg_idx = 0
                q = p
                struct_enabled_for_node = scan_all_structs
                while q < nm_end:
                    tb = blob[q]
                    if tb == 0x2A:  # field 5 wire 2: Arg wrapper `{ 1: bytes }`
                        b2 = blob[q + 1]
                        if b2 < 0x80:
                            aw_len = b2
                            q += 2
                        else:
                            aw_len, q = read_varint(blob, q + 1)
                        aw_end = q + aw_len
                        # Fast path: single field 1 bytes (`0x0a <len> <payload>`)
                        if q < aw_end and blob[q] == 0x0A:
                            ab2 = blob[q + 1]
                            if ab2 < 0x80:
                                arg_len = ab2
                                arg_start = q + 2
                            else:
                                arg_len, arg_start = read_varint(blob, q + 1)
                        else:
                            arg_start = q
                            arg_len = 0
                            aq = q
                            while aq < aw_end:
                                ak, aq = read_varint(blob, aq)
                                af, awt = ak >> 3, ak & 7
                                if af == 1 and awt == 2:
                                    arg_len, aq = read_varint(blob, aq)
                                    arg_start = aq
                                    aq += arg_len
                                elif awt == 0:
                                    _, aq = read_varint(blob, aq)
                                elif awt == 1:
                                    aq += 8
                                elif awt == 2:
                                    sl, aq = read_varint(blob, aq)
                                    aq += sl
                                elif awt == 5:
                                    aq += 4
                                else:
                                    raise ValueError(f"unsupported arg wire type {awt}")
                        q = aw_end

                        if arg_len == 8:
                            scalar_args_checked += 1
                            if has_res:
                                val = unpack_from("<Q", blob, arg_start)[0]
                                if min_res <= val < max_res:
                                    ri = bisect_right(res_starts, val) - 1
                                    if ri >= 0 and val < res_ends[ri]:
                                        mi = bisect_right(map_starts, val) - 1
                                        if not (mi >= 0 and val < map_ends[mi]):
                                            unmapped_scalar += 1
                                            va_hex = f"0x{val:x}"
                                            va_counts[va_hex] += 1
                                            mod, sym = (
                                                funcs[cat_idx]
                                                if cat_idx < n_funcs
                                                else ("?", "?")
                                            )
                                            sym_counts[sym] += 1
                                            if len(findings) < max_findings:
                                                findings.append(
                                                    {
                                                        "kind": "scalar_8b",
                                                        "record": rec_idx,
                                                        "node": node_ord,
                                                        "arg": arg_idx,
                                                        "offset": 0,
                                                        "arg_len": 8,
                                                        "va": va_hex,
                                                        "catalog": cat_idx,
                                                        "module": mod,
                                                        "symbol": sym,
                                                    }
                                                )
                        elif struct_enabled_for_node and arg_len > 8:
                            # Scan all complete 8-byte-aligned words, including structs whose
                            # total size is not a multiple of 8 (e.g. 60-byte cublasSplitKParams).
                            complete_bytes = arg_len & ~7
                            struct_words_checked += complete_bytes >> 3
                            if has_res:
                                for bo in range(0, complete_bytes, 8):
                                    val = unpack_from("<Q", blob, arg_start + bo)[0]
                                    if min_res <= val < max_res:
                                        ri = bisect_right(res_starts, val) - 1
                                        if ri >= 0 and val < res_ends[ri]:
                                            mi = bisect_right(map_starts, val) - 1
                                            if not (mi >= 0 and val < map_ends[mi]):
                                                unmapped_struct += 1
                                                va_hex = f"0x{val:x}"
                                                va_counts[va_hex] += 1
                                                mod, sym = (
                                                    funcs[cat_idx]
                                                    if cat_idx < n_funcs
                                                    else ("?", "?")
                                                )
                                                sym_counts[sym] += 1
                                                if len(findings) < max_findings:
                                                    findings.append(
                                                        {
                                                            "kind": "struct_word",
                                                            "record": rec_idx,
                                                            "node": node_ord,
                                                            "arg": arg_idx,
                                                            "offset": bo,
                                                            "arg_len": arg_len,
                                                            "va": va_hex,
                                                            "catalog": cat_idx,
                                                            "module": mod,
                                                            "symbol": sym,
                                                        }
                                                    )
                        arg_idx += 1
                    elif tb == 0x08:  # field 1 wire 0: catalog index
                        b2 = blob[q + 1]
                        if b2 < 0x80:
                            cat_idx = b2
                            q += 2
                        else:
                            cat_idx, q = read_varint(blob, q + 1)
                        if scan_cublas_structs:
                            struct_enabled_for_node = (
                                cat_idx < n_funcs and cublas_cat_flags[cat_idx]
                            )
                    else:
                        if tb < 0x80:
                            key = tb
                            q += 1
                        else:
                            key, q = read_varint(blob, q)
                        wtype = key & 7
                        if wtype == 0:
                            _, q = read_varint(blob, q)
                        elif wtype == 1:
                            q += 8
                        elif wtype == 2:
                            l2, q = read_varint(blob, q)
                            q += l2
                        elif wtype == 5:
                            q += 4
                        else:
                            raise ValueError(f"unsupported NodeMsg wire type {wtype}")
                node_ord += 1
        rec_idx += 1

    if pos != blob_len:
        raise ValueError(f"trailing {blob_len - pos} bytes at end of graph blob")

    return {
        "nodes": node_ord,
        "records": rec_idx,
        "scalar_args_checked": scalar_args_checked,
        "struct_words_checked": struct_words_checked,
        "unmapped_scalar": unmapped_scalar,
        "unmapped_struct": unmapped_struct,
        "unmapped_total": unmapped_scalar + unmapped_struct,
        "unmapped_vas": dict(va_counts),
        "unmapped_symbols": dict(sym_counts),
        "findings": findings,
    }


def _parse_locations(raw: bytes) -> dict[bytes, tuple[str, str]]:
    fields = _parse_pb_fields(raw)
    locs: dict[bytes, tuple[str, str]] = {}
    for entry in fields.get(2, ()):
        lf = _parse_pb_fields(entry)
        pid = lf.get(1, [b""])[0]
        rel = lf.get(2, [b""])[0].decode("utf-8")
        tensor = lf.get(3, [b""])[0].decode("utf-8")
        if len(pid) != 32:
            raise ValueError(f"location payload_id must be 32 bytes, got {len(pid)}")
        locs[pid] = (rel, tensor)
    return locs


def _parse_rank_layout(
    rb: dict[int, list[Any]],
) -> tuple[list[tuple[int, int]], list[tuple[int, int, str, str]]]:
    """Parse reservations and mapped allocations (including alignment-rounded Sizing extents)."""
    reservations: list[tuple[int, int]] = []
    for res_raw in rb.get(4, ()):
        rf = _parse_pb_fields(res_raw)
        base = int(rf.get(1, [0])[0])
        size = int(rf.get(2, [0])[0])
        if size > 0:
            reservations.append((base, base + size))

    allocs_detail: list[tuple[int, int, str, str]] = []
    for alloc_raw in rb.get(5, ()):
        af = _parse_pb_fields(alloc_raw)
        name = af.get(1, [b""])[0].decode("utf-8", "replace")
        nbytes = int(af.get(2, [0])[0])
        alignment = int(af.get(3, [0])[0])
        va = int(af.get(4, [0])[0])
        mem = MEMORY_KIND.get(int(af.get(5, [0])[0]), "unknown")
        extent = nbytes
        if 6 in af:
            sf = _parse_pb_fields(af[6][0])
            unit = int(sf.get(2, [0])[0])
            maximum = int(sf.get(3, [0])[0])
            sized = unit * maximum
            if alignment > 1 and sized > 0:
                sized = ((sized + alignment - 1) // alignment) * alignment
            extent = max(extent, sized)
        if va > 0 and extent > 0:
            allocs_detail.append((va, va + extent, name, mem))
    allocs_detail.sort()
    return reservations, allocs_detail


def audit_package(
    pkg_path: Path,
    *,
    ranks_filter: set[int] | None = None,
    struct_mode: str = "cublas",
    max_findings_per_graph: int = 16,
) -> dict[str, Any]:
    """Audit all ranks and graphs of a payload-format-2 package for unmapped reservation VAs."""
    if struct_mode not in STRUCT_MODES:
        raise ValueError(f"unsupported struct_mode {struct_mode!r}; expected one of {STRUCT_MODES}")

    t0 = time.monotonic()
    if pkg_path.is_file():
        model_file = pkg_path
        pkg_dir = pkg_path.parent
    else:
        pkg_dir = pkg_path
        model_file = pkg_dir / "model.safetensors"
    if not model_file.is_file():
        raise FileNotFoundError(f"missing package carrier {model_file}")

    header_cache: dict[Path, tuple[dict[str, Any], int]] = {}
    manifest_raw = _read_safetensors_tensor(model_file, "flare.manifest", header_cache=header_cache)
    locations_raw = _read_safetensors_tensor(model_file, "flare.locations", header_cache=header_cache)
    locations = _parse_locations(locations_raw)
    envelope = _parse_pb_fields(manifest_raw)

    signed_ranks = envelope.get(7, ())
    if not signed_ranks:
        raise ValueError(f"{model_file}: flare.manifest contains no signed ranks")

    zstd = _ZstdDecompressor()
    payload_cache: dict[tuple[str, str], bytes] = {}

    def load_payload(pid: bytes) -> bytes:
        if pid not in locations:
            raise KeyError(f"payload id {pid.hex()} missing from flare.locations")
        key = locations[pid]
        if key not in payload_cache:
            rel, tensor = key
            fpath = _validate_rel_path(pkg_dir, rel)
            payload_cache[key] = _read_safetensors_tensor(fpath, tensor, header_cache=header_cache)
        return payload_cache[key]

    # Pass 1: resolve all signed ranks (inline or external_body) and parse their layouts so
    # each rank's audit merges rank 0's reservations/allocations for the same deployment
    # (matching Ember's `build_audit_intervals` in `crates/ember-core/src/rank/graph.rs`).
    parsed_ranks: list[
        tuple[int, int, dict[int, list[Any]], list[tuple[int, int]], list[tuple[int, int, str, str]]]
    ] = []
    rank0_by_deployment: dict[
        int, tuple[list[tuple[int, int]], list[tuple[int, int, str, str]]]
    ] = {}
    for sr_bytes in signed_ranks:
        sr = _parse_pb_fields(sr_bytes)
        deployment = int(sr.get(1, [0])[0])
        rank_id = int(sr.get(2, [0])[0])
        body_raw = _resolve_signed_rank_body(sr, model_file, zstd, header_cache)
        rb = _parse_pb_fields(body_raw)
        reservations, allocs_detail = _parse_rank_layout(rb)
        if rank_id == 0:
            rank0_by_deployment[deployment] = (reservations, allocs_detail)
        parsed_ranks.append((deployment, rank_id, rb, reservations, allocs_detail))

    ranks_report: list[dict[str, Any]] = []
    total_graphs = 0
    total_bad_graphs = 0
    total_unmapped_scalar = 0
    total_unmapped_struct = 0

    for deployment, rank_id, rb, reservations, allocs_detail in parsed_ranks:
        if ranks_filter is not None and rank_id not in ranks_filter:
            continue

        merged_reservations = list(reservations)
        merged_allocs = list(allocs_detail)
        if rank_id != 0 and deployment in rank0_by_deployment:
            r0_res, r0_allocs = rank0_by_deployment[deployment]
            merged_reservations.extend(r0_res)
            merged_allocs.extend(r0_allocs)
            merged_allocs.sort()

        res_starts, res_ends = _merge_intervals(merged_reservations)
        map_starts, map_ends = _merge_intervals([(s, e) for s, e, _, _ in merged_allocs])

        resources: list[tuple[int, int, bytes, int, int, int]] = []
        for res_raw in rb.get(8, ()):
            rf = _parse_pb_fields(res_raw)
            rid = int(rf.get(1, [0])[0])
            kind = int(rf.get(2, [0])[0])
            sl = _parse_pb_fields(rf[3][0])
            pid = sl[1][0]
            off = int(sl.get(2, [0])[0])
            nb = int(sl.get(3, [0])[0])
            dec = int(rf.get(4, [0])[0])
            resources.append((rid, kind, pid, off, nb, dec))

        funcs: list[tuple[str, str]] = []
        cublas_cat_flags: list[bool] = []
        for fn_raw in rb.get(10, ()):
            ff = _parse_pb_fields(fn_raw)
            mod = ff.get(1, [b""])[0].decode("utf-8", "replace")
            sym = ff.get(2, [b""])[0].decode("utf-8", "replace")
            funcs.append((mod, sym))
            cublas_cat_flags.append(_is_cublas_struct_symbol(sym))

        bad_graphs: list[dict[str, Any]] = []
        rank_graphs = rb.get(11, ())
        rank_unmapped_scalar = 0
        rank_unmapped_struct = 0

        for g_raw in rank_graphs:
            gf = _parse_pb_fields(g_raw)
            gname = gf.get(1, [b""])[0].decode("utf-8", "replace")
            ridx = int(gf.get(3, [0])[0])
            if not (0 <= ridx < len(resources)):
                raise IndexError(
                    f"rank {rank_id} graph {gname!r} resource index {ridx} out of range ({len(resources)})"
                )
            rid, kind, pid, off, nb, dec = resources[ridx]
            if kind != 2:
                raise ValueError(
                    f"rank {rank_id} graph {gname!r} resource {rid} has kind {kind}, expected 2 (graph)"
                )
            payload = load_payload(pid)
            comp = payload[off : off + nb]
            if len(comp) != nb:
                raise ValueError(
                    f"rank {rank_id} graph {gname!r} slice {off}+{nb} out of bounds ({len(payload)})"
                )
            blob = zstd.decompress(comp, dec)
            res = _scan_graph_blob(
                blob,
                funcs=funcs,
                cublas_cat_flags=cublas_cat_flags,
                res_starts=res_starts,
                res_ends=res_ends,
                map_starts=map_starts,
                map_ends=map_ends,
                struct_mode=struct_mode,
                max_findings=max_findings_per_graph,
            )
            total_graphs += 1
            if res["unmapped_total"] > 0:
                total_bad_graphs += 1
                rank_unmapped_scalar += res["unmapped_scalar"]
                rank_unmapped_struct += res["unmapped_struct"]
                va_neighbors = {
                    va_hex: _nearest_allocs(int(va_hex, 16), merged_allocs)
                    for va_hex in res["unmapped_vas"]
                }
                bad_graphs.append(
                    {
                        "graph": gname,
                        "resource_index": ridx,
                        "resource_id": rid,
                        "unmapped_scalar": res["unmapped_scalar"],
                        "unmapped_struct": res["unmapped_struct"],
                        "unmapped_total": res["unmapped_total"],
                        "unmapped_vas": res["unmapped_vas"],
                        "va_neighbors": va_neighbors,
                        "unmapped_symbols": res["unmapped_symbols"],
                        "sample_findings": res["findings"],
                    }
                )

        total_unmapped_scalar += rank_unmapped_scalar
        total_unmapped_struct += rank_unmapped_struct
        ranks_report.append(
            {
                "deployment": deployment,
                "rank": rank_id,
                "reservations": len(reservations),
                "allocations": len(allocs_detail),
                "graphs_scanned": len(rank_graphs),
                "bad_graphs_count": len(bad_graphs),
                "unmapped_scalar": rank_unmapped_scalar,
                "unmapped_struct": rank_unmapped_struct,
                "unmapped_total": rank_unmapped_scalar + rank_unmapped_struct,
                "bad_graphs": bad_graphs,
            }
        )

    elapsed = round(time.monotonic() - t0, 3)
    ok = (total_unmapped_scalar + total_unmapped_struct) == 0 and total_graphs > 0
    return {
        "ok": ok,
        "package": str(pkg_dir),
        "struct_mode": struct_mode,
        "ranks_scanned": len(ranks_report),
        "graphs_scanned": total_graphs,
        "bad_graphs": total_bad_graphs,
        "unmapped_scalar": total_unmapped_scalar,
        "unmapped_struct": total_unmapped_struct,
        "unmapped_total": total_unmapped_scalar + total_unmapped_struct,
        "elapsed_seconds": elapsed,
        "ranks": ranks_report,
    }


def main(argv: list[str] | None = None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser(
        description="Fail-closed CPU pack gate: verify zero unmapped reservation args across all ranks and graphs."
    )
    parser.add_argument(
        "package",
        type=Path,
        help="Exported package directory or path to model.safetensors",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        help="Write full JSON audit report to this path",
    )
    parser.add_argument(
        "--rank",
        type=int,
        action="append",
        help="Restrict scan to specific rank(s); default scans all ranks",
    )
    parser.add_argument(
        "--struct-mode",
        choices=STRUCT_MODES,
        default="cublas",
        help="How to scan >8B struct args: 'cublas' (default: nvjet_*/cublasLt structs + all 8B scalars), "
        "'none' (8B scalars only), or 'all' (diagnostic: all >8B structs; may hit C++ struct padding)",
    )
    parser.add_argument(
        "--max-findings-per-graph",
        type=int,
        default=16,
        help="Cap sample findings recorded per failing graph (default: 16)",
    )
    args = parser.parse_args(argv)

    try:
        report = audit_package(
            args.package,
            ranks_filter=set(args.rank) if args.rank else None,
            struct_mode=args.struct_mode,
            max_findings_per_graph=max(0, args.max_findings_per_graph),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"unmapped_args_gate: ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")

    summary = {k: v for k, v in report.items() if k != "ranks"}
    print(json.dumps(summary))
    if not report["ok"]:
        for rr in report["ranks"]:
            for bg in rr["bad_graphs"]:
                vas = ", ".join(f"{va}({cnt}x)" for va, cnt in bg["unmapped_vas"].items())
                print(
                    f"REFUSED rank={rr['rank']} graph={bg['graph']}: "
                    f"unmapped_scalar={bg['unmapped_scalar']} "
                    f"unmapped_struct={bg['unmapped_struct']} vas=[{vas}]",
                    file=sys.stderr,
                )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
