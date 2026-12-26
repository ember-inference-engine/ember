"""Hermetic CPU unit tests for tools/export-kit/unmapped_args_gate.py."""
from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent.parent
GATE_PATH = KIT_DIR / "unmapped_args_gate.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("export_kit_unmapped_args_gate", GATE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_varint(field: int, val: int) -> bytes:
    return _varint((field << 3) | 0) + _varint(val)


def _pb_bytes(field: int, payload: bytes) -> bytes:
    return _varint((field << 3) | 2) + _varint(len(payload)) + payload


def _write_safetensors(path: Path, tensors: dict[str, bytes]) -> None:
    header: dict[str, object] = {"__metadata__": {"format": "flare"}}
    body = bytearray()
    for name, data in tensors.items():
        start = len(body)
        body.extend(data)
        header[name] = {"dtype": "U8", "shape": [len(data)], "data_offsets": [start, len(body)]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body))


def _encode_node_record(cat_idx: int, args: list[bytes]) -> bytes:
    nm = _pb_varint(1, cat_idx)
    for arg in args:
        nm += _pb_bytes(5, _pb_bytes(1, arg))
    rec = _pb_bytes(1, nm)
    return struct.pack("<I", len(rec)) + rec


def _encode_edge_record(src: int, dst: int) -> bytes:
    rec = _pb_varint(1, src) + _pb_varint(2, dst) + _pb_bytes(3, b"\x00" * 8)
    return struct.pack("<I", len(rec)) + rec


def _try_zstd_compress(data: bytes) -> bytes | None:
    for soname in ("libzstd.so.1", "libzstd.so", "libzstd.dylib"):
        try:
            lib = ctypes.CDLL(soname)
            lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
            lib.ZSTD_compressBound.restype = ctypes.c_size_t
            lib.ZSTD_compress.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
            ]
            lib.ZSTD_compress.restype = ctypes.c_size_t
            lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
            lib.ZSTD_isError.restype = ctypes.c_uint
            bound = lib.ZSTD_compressBound(len(data))
            dst = ctypes.create_string_buffer(bound)
            rc = lib.ZSTD_compress(dst, bound, data, len(data), 1)
            if not lib.ZSTD_isError(rc):
                return dst.raw[:rc]
        except OSError:
            continue
    return None


def _build_synthetic_package(
    root: Path,
    ranks: list[dict],
    *,
    location_override: str | None = None,
    compress: bool = False,
    external_rank_bodies: bool = False,
    corrupt_external_sha: bool = False,
) -> Path:
    """Write a minimal payload-format-2 package (`model.safetensors` + per-rank `graphs.safetensors`)."""
    locs_pb = _pb_varint(1, 2)
    env_pb = b""
    primary_tensors: dict[str, bytes] = {}

    for rspec in ranks:
        rank_id = rspec["rank"]
        pid = bytes([rank_id + 1]) * 32
        rel = location_override if location_override is not None else f"deployments/test/rank-{rank_id}/graphs.safetensors"
        locs_pb += _pb_bytes(
            2,
            _pb_bytes(1, pid) + _pb_bytes(2, rel.encode("utf-8")) + _pb_bytes(3, b"flare.payload"),
        )

        gpayload = bytearray()
        rb = _pb_varint(1, rank_id)
        for base, size in rspec["reservations"]:
            rb += _pb_bytes(4, _pb_varint(1, base) + _pb_varint(2, size))
        for alloc in rspec["allocations"]:
            ab = (
                _pb_bytes(1, alloc["name"].encode("utf-8"))
                + _pb_varint(2, alloc["nbytes"])
                + _pb_varint(3, alloc.get("alignment", 4096))
                + _pb_varint(4, alloc["va"])
                + _pb_varint(5, alloc.get("memory", 0))
            )
            if "sizing" in alloc:
                cap, unit, mx = alloc["sizing"]
                ab += _pb_bytes(6, _pb_varint(1, cap) + _pb_varint(2, unit) + _pb_varint(3, mx))
            rb += _pb_bytes(5, ab)

        for mod, sym in rspec["functions"]:
            rb += _pb_bytes(10, _pb_bytes(1, mod.encode("utf-8")) + _pb_bytes(2, sym.encode("utf-8")))

        for idx, (gname, blob) in enumerate(rspec["graphs"]):
            stored = blob
            if compress:
                comp = _try_zstd_compress(blob)
                if comp is not None:
                    stored = comp
            off = len(gpayload)
            gpayload.extend(stored)
            sl = _pb_bytes(1, pid) + _pb_varint(2, off) + _pb_varint(3, len(stored))
            rb += _pb_bytes(
                8,
                _pb_varint(1, idx + 1)
                + _pb_varint(2, 2)
                + _pb_bytes(3, sl)
                + _pb_varint(4, len(blob)),
            )
            rb += _pb_bytes(11, _pb_bytes(1, gname.encode("utf-8")) + _pb_varint(2, 9) + _pb_varint(3, idx))

        if location_override is None:
            _write_safetensors(root / rel, {"flare.payload": bytes(gpayload)})

        if external_rank_bodies:
            frame = _try_zstd_compress(rb)
            assert frame is not None, "external_rank_bodies test requires libzstd"
            digest = hashlib.sha256(frame).digest()
            tensor_name = f"flare.body.{digest.hex()}"
            primary_tensors[tensor_name] = (frame[:-1] + bytes([frame[-1] ^ 0xFF])) if corrupt_external_sha else frame
            ext_pb = _pb_bytes(1, digest) + _pb_varint(2, len(frame)) + _pb_varint(3, len(rb))
            env_pb += _pb_bytes(
                7,
                _pb_varint(1, 0) + _pb_varint(2, rank_id) + _pb_bytes(5, ext_pb),
            )
        else:
            env_pb += _pb_bytes(
                7,
                _pb_varint(1, 0) + _pb_varint(2, rank_id) + _pb_bytes(3, rb),
            )

    primary_tensors["flare.manifest"] = env_pb
    primary_tensors["flare.locations"] = locs_pb
    _write_safetensors(root / "model.safetensors", primary_tensors)
    return root


class UnmappedArgsGateTests(unittest.TestCase):
    def test_clean_package_passes_including_dynamic_sizing_and_peer_allocs(self):
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "pkg-clean"
            blob = (
                _encode_node_record(
                    0,
                    [
                        struct.pack("<Q", 0x802_0000_1000),  # static device alloc
                        struct.pack("<Q", 0x803_0000_0080),  # peer alloc
                        struct.pack("<Q", 0x898_1000_0000),  # dynamic sizing extent (unit*max)
                        struct.pack("<Q", 42),               # non-reservation scalar
                    ],
                )
                + _encode_edge_record(0, 1)
            )
            _build_synthetic_package(
                pkg,
                [
                    {
                        "rank": 0,
                        "reservations": [
                            (0x800_0000_0000, 0x3_0000_0000),
                            (0x803_0000_0000, 0x0_4000_0000),
                            (0x897_C000_0000, 0x2_8000_0000),
                        ],
                        "allocations": [
                            {"name": "device-0", "va": 0x802_0000_0000, "nbytes": 0x0200_0000, "memory": 0},
                            {"name": "peer-0", "va": 0x803_0000_0000, "nbytes": 0x0100_0000, "memory": 2},
                            {
                                "name": "kv-0",
                                "va": 0x897_C000_0000,
                                "nbytes": 0x0010_0000,
                                "memory": 0,
                                "sizing": (1, 0x0010_0000, 0x1000),
                            },
                        ],
                        "functions": [("module-0", "some_kernel")],
                        "graphs": [("decode1", blob)],
                    }
                ],
                compress=True,
            )
            out_json = Path(tmp) / "report.json"
            rc = mod.main([str(pkg), "--json-out", str(out_json)])
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text())
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["graphs_scanned"], 1)
            self.assertEqual(rep["unmapped_total"], 0)

    def test_catches_unmapped_scalar_and_cublas_struct_and_ignores_cute_tail_padding(self):
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "pkg-bad"
            unmapped_va = 0x802_67E0_0000
            # Node 0: nvjet_ splitK producer with unmapped 32 MiB workspace inside 640B struct at +0x188
            nvjet_arg = bytearray(640)
            struct.pack_into("<Q", nvjet_arg, 0x188, unmapped_va)
            # Node 1: cublasLt::splitKreduce_kernel with 8B scalar unmapped args at arg[1] and arg[3]
            # Node 2: CuTe kernel with 24B struct whose tail padding holds 0x0802 next to int32 5120
            cute_arg = struct.pack("<QIIII", 0x802_63A0_0000, 1024, 5120, 5120, 0x0802)
            blob = (
                _encode_node_record(0, [bytes(nvjet_arg)])
                + _encode_node_record(
                    1,
                    [
                        b"\x00" * 60,
                        struct.pack("<Q", unmapped_va),
                        struct.pack("<Q", 0x802_63A0_0000),
                        struct.pack("<Q", unmapped_va),
                    ],
                )
                + _encode_node_record(2, [cute_arg])
            )
            _build_synthetic_package(
                pkg,
                [
                    {
                        "rank": 0,
                        "reservations": [(0x800_0000_0000, 0x2_C000_0000)],
                        "allocations": [
                            {"name": "device-289", "va": 0x802_63A0_0000, "nbytes": 0x0200_0000},
                            {"name": "device-294", "va": 0x802_69E0_0000, "nbytes": 0x0200_0000},
                        ],
                        "functions": [
                            ("module-108", "nvjet_sm120_tss_mma_128x112x64_splitK_TNNN"),
                            ("module-46", "_ZN8cublasLt19splitKreduce_kernelILi32EEv"),
                            ("module-47", "kernel_cutlass_kernel_b12x_MXFP8RowsQuantLaunch"),
                        ],
                        "graphs": [("packed-verify256x16-drafts5-tokens1536", blob)],
                    }
                ],
                compress=True,
            )

            # Default mode ('cublas'): catches 2 scalars + 1 nvjet struct, ignores CuTe tail padding
            rep_cublas = mod.audit_package(pkg, struct_mode="cublas")
            self.assertFalse(rep_cublas["ok"])
            self.assertEqual(rep_cublas["unmapped_scalar"], 2)
            self.assertEqual(rep_cublas["unmapped_struct"], 1)
            bg = rep_cublas["ranks"][0]["bad_graphs"][0]
            self.assertEqual(bg["unmapped_vas"], {f"0x{unmapped_va:x}": 3})
            self.assertEqual(bg["va_neighbors"][f"0x{unmapped_va:x}"]["prev"]["name"], "device-289")
            self.assertEqual(bg["va_neighbors"][f"0x{unmapped_va:x}"]["next"]["name"], "device-294")
            self.assertEqual(mod.main([str(pkg)]), 1)

            # 'none' mode: scalars only
            rep_none = mod.audit_package(pkg, struct_mode="none")
            self.assertEqual(rep_none["unmapped_scalar"], 2)
            self.assertEqual(rep_none["unmapped_struct"], 0)

            # 'all' mode: also sees the CuTe tail padding word 0x80200001400
            rep_all = mod.audit_package(pkg, struct_mode="all")
            self.assertEqual(rep_all["unmapped_scalar"], 2)
            self.assertEqual(rep_all["unmapped_struct"], 2)

    def test_cute_padding_only_passes_default_cublas_mode(self):
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "pkg-cute-pad"
            cute_arg = struct.pack("<QIIII", 0x802_63A0_0000, 1024, 5120, 5120, 0x0802)
            blob = _encode_node_record(0, [cute_arg])
            _build_synthetic_package(
                pkg,
                [
                    {
                        "rank": 0,
                        "reservations": [(0x800_0000_0000, 0x2_C000_0000)],
                        "allocations": [
                            {"name": "device-289", "va": 0x802_63A0_0000, "nbytes": 0x0200_0000},
                        ],
                        "functions": [("module-47", "kernel_cutlass_kernel_b12x_MXFP8RowsQuantLaunch")],
                        "graphs": [("prefill2048", blob)],
                    }
                ],
            )
            self.assertEqual(mod.main([str(pkg)]), 0)
            self.assertEqual(mod.main([str(pkg), "--struct-mode", "all"]), 1)

    def test_refuses_path_traversal_location(self):
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "pkg-traversal"
            _build_synthetic_package(
                pkg,
                [
                    {
                        "rank": 0,
                        "reservations": [(0x800_0000_0000, 0x1_0000_0000)],
                        "allocations": [],
                        "functions": [("module-0", "k")],
                        "graphs": [("g", _encode_node_record(0, []))],
                    }
                ],
                location_override="../escape.safetensors",
            )
            self.assertEqual(mod.main([str(pkg)]), 2)

    def test_empty_graph_catalog_fails_closed(self):
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "pkg-empty"
            _build_synthetic_package(
                pkg,
                [
                    {
                        "rank": 0,
                        "reservations": [(0x800_0000_0000, 0x1_0000_0000)],
                        "allocations": [],
                        "functions": [],
                        "graphs": [],
                    }
                ],
            )
            self.assertEqual(mod.main([str(pkg)]), 1)

    def test_run_sh_and_post_export_check_wire_unmapped_args_gate(self):
        import os
        import subprocess

        run_sh = (KIT_DIR / "run.sh").read_text()
        gate_pos = run_sh.find("unmapped_args_gate.py")
        path_pos = run_sh.find('echo "$PACKAGE" > "$OUT/package.path"')
        self.assertGreater(gate_pos, 0)
        self.assertLess(gate_pos, path_pos)

        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "pkg-bad"
            unmapped_va = 0x802_67E0_0000
            blob = _encode_node_record(0, [struct.pack("<Q", unmapped_va)])
            _build_synthetic_package(
                pkg,
                [
                    {
                        "rank": 0,
                        "reservations": [(0x800_0000_0000, 0x2_C000_0000)],
                        "allocations": [],
                        "functions": [("module-0", "splitk_kernel")],
                        "graphs": [("bad_graph", blob)],
                    }
                ],
            )
            out_file = Path(tmp) / "pr-export.out"
            out_file.write_text("ok\n")
            env = {
                **os.environ,
                "WORK": str(Path(tmp) / "work"),
                "PKG": str(pkg),
                "EMBER_CHECK": "/bin/true",
                "EMBERS": "dummy=/bin/true",
            }
            proc = subprocess.run(
                ["bash", str(KIT_DIR / "post-export-check.sh"), "-", "vtest", str(out_file)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertIn("PEC FAILED unmapped-args gate", proc.stderr)
            self.assertTrue((Path(tmp) / "work" / "unmapped-args-vtest.json").is_file())

    def test_external_rank_body_resolves_and_verifies_sha256(self):
        mod = _load_module()
        if _try_zstd_compress(b"hello") is None:
            self.skipTest("libzstd unavailable for synthetic external_body frame")
        with tempfile.TemporaryDirectory() as tmp:
            pkg_ok = Path(tmp) / "pkg-ext-ok"
            blob = _encode_node_record(0, [struct.pack("<Q", 0x802_0000_1000)])
            ranks = [
                {
                    "rank": 0,
                    "reservations": [(0x800_0000_0000, 0x3_0000_0000)],
                    "allocations": [
                        {"name": "device-0", "va": 0x802_0000_0000, "nbytes": 0x0200_0000},
                    ],
                    "functions": [("module-0", "k0")],
                    "graphs": [("decode1", blob)],
                }
            ]
            _build_synthetic_package(pkg_ok, ranks, external_rank_bodies=True)
            self.assertEqual(mod.main([str(pkg_ok)]), 0)

            pkg_bad_sha = Path(tmp) / "pkg-ext-bad-sha"
            _build_synthetic_package(
                pkg_bad_sha, ranks, external_rank_bodies=True, corrupt_external_sha=True
            )
            self.assertEqual(mod.main([str(pkg_bad_sha)]), 2)

        # Also validate the repo's committed 4-rank external-body fixture if present.
        repo_fixture = KIT_DIR.parent.parent / "fixtures" / "spill-symbol-647" / "core"
        if (repo_fixture / "model.safetensors").is_file():
            rep = mod.audit_package(repo_fixture)
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["ranks_scanned"], 4)
            self.assertEqual(rep["graphs_scanned"], 4)

    def test_sizing_alignment_tail_is_mapped(self):
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "pkg-align-tail"
            # unit * maximum = 1000 * 3 = 3000; alignment = 2 MiB -> extent rounds up to 2 MiB.
            # Pointer at +4096 lies inside the alignment tail [3000, 2 MiB) that Ember maps.
            blob = _encode_node_record(0, [struct.pack("<Q", 0x897_C000_1000)])
            _build_synthetic_package(
                pkg,
                [
                    {
                        "rank": 0,
                        "reservations": [(0x897_C000_0000, 0x1_0000_0000)],
                        "allocations": [
                            {
                                "name": "kv-0",
                                "va": 0x897_C000_0000,
                                "nbytes": 0,
                                "alignment": 2 * 1024 * 1024,
                                "sizing": (0, 1000, 3),
                            }
                        ],
                        "functions": [("module-0", "kv_kernel")],
                        "graphs": [("decode1", blob)],
                    }
                ],
            )
            self.assertEqual(mod.main([str(pkg)]), 0)

    def test_merges_rank0_reservations_and_allocations_into_nonzero_ranks(self):
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "pkg-r0-merge"
            # Rank 1 references BOTH a mapped rank-0 address (must pass) and an unmapped
            # address inside rank 0's reservation (must be caught even with --rank 1).
            blob_r0 = _encode_node_record(0, [struct.pack("<Q", 0x802_0000_0100)])
            blob_r1 = _encode_node_record(
                0,
                [
                    struct.pack("<Q", 0x802_0000_0200),  # inside rank 0's mapped device-0
                    struct.pack("<Q", 0x802_67E0_0000),  # unmapped gap in rank 0's reservation
                ],
            )
            _build_synthetic_package(
                pkg,
                [
                    {
                        "rank": 0,
                        "reservations": [(0x800_0000_0000, 0x3_0000_0000)],
                        "allocations": [
                            {"name": "device-0", "va": 0x802_0000_0000, "nbytes": 0x0200_0000},
                        ],
                        "functions": [("module-0", "k0")],
                        "graphs": [("g0", blob_r0)],
                    },
                    {
                        "rank": 1,
                        "reservations": [(0x900_0000_0000, 0x3_0000_0000)],
                        "allocations": [
                            {"name": "device-0", "va": 0x902_0000_0000, "nbytes": 0x0200_0000},
                        ],
                        "functions": [("module-0", "k0")],
                        "graphs": [("g1", blob_r1)],
                    },
                ],
            )
            rep = mod.audit_package(pkg, ranks_filter={1})
            self.assertFalse(rep["ok"])
            self.assertEqual(rep["ranks_scanned"], 1)
            self.assertEqual(rep["unmapped_scalar"], 1)
            self.assertEqual(
                rep["ranks"][0]["bad_graphs"][0]["unmapped_vas"],
                {"0x80267e00000": 1},
            )

    def test_scans_non_multiple_of_8_cublas_struct_arg(self):
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "pkg-60b-cublas"
            unmapped_va = 0x802_67E0_0000
            # 60-byte cublasSplitKParams struct (not a multiple of 8) with unmapped VA at +48.
            params_60 = bytearray(60)
            struct.pack_into("<Q", params_60, 48, unmapped_va)
            blob = _encode_node_record(0, [bytes(params_60)])
            _build_synthetic_package(
                pkg,
                [
                    {
                        "rank": 0,
                        "reservations": [(0x800_0000_0000, 0x3_0000_0000)],
                        "allocations": [
                            {"name": "device-0", "va": 0x802_0000_0000, "nbytes": 0x0200_0000},
                        ],
                        "functions": [("module-46", "_ZN8cublasLt19splitKreduce_kernelILi32EEv")],
                        "graphs": [("g_60b", blob)],
                    }
                ],
            )
            rep = mod.audit_package(pkg, struct_mode="cublas")
            self.assertFalse(rep["ok"])
            self.assertEqual(rep["unmapped_struct"], 1)
            self.assertEqual(rep["ranks"][0]["bad_graphs"][0]["sample_findings"][0]["offset"], 48)
            self.assertEqual(rep["ranks"][0]["bad_graphs"][0]["sample_findings"][0]["arg_len"], 60)


if __name__ == "__main__":
    unittest.main()
