#!/usr/bin/env python3
"""Off-card P5 tuning obligation & kernel-cache restore/re-measure forecaster.

Runs entirely without opening a CUDA device or reading checkpoint weight files
(`CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`).  Before any `ignition export`
or `ignition debug-serve` touches the GPUs, this tool:

1. Drives the real DeepSeek V4.1 `bootstrap.prepare_rank` catalog declaration
   path on meta-as-CUDA tensors up to `RecordedPreparationSession.tune(...)`,
   collecting the exact set of `b12x` `PreparationRequest`s.
2. Expands, coalesces, and configures every obligation identically to
   `b12x.preparation.session`, separating fixed/override/default obligations
   from multi-candidate tunable obligations (both local and collective).
3. Performs strictly read-only inspection of `--kernel-cache` (never creating
   locks, WAL/SHM sidecars, or modifying any file inside the cache directory),
   resolving candidate program sets via `discoveries_v1` first and falling back
   to `b12x._lib.compile_pool.CompilePool.describe` (offline CPU workers) on
   discovery misses.
4. Evaluates every tunable obligation in topological order against:
   - `SelectionCache` (`<digest>.json` + compatible sibling donors) -> `cached`
   - `RaceCache` (`races_v1`, `restore_v1`, `artifacts_v1` in own + donor DBs)
     -> `restored_full`, `restored_partial`, or `remeasure` (cold)
   - Detects unbackfilled donor progress DBs (`ledger_v1 > 0` with
     `restore_v1 == 0`) as an explicit diagnostic warning.
5. Also supports `--export-baseline` / `--compare-baseline` so CPU-only hosts
   without a live GPU kernel cache can diff any target export or `debug-serve`
   argv (and even FlashInfer/recipe revisions) against a baseline export.

Prints a single JSON report on stdout (plus a concise human summary on stderr).

Usage: python3 tools/export-kit/p5_cache_forecast.py --argv <argv.json> [--kernel-cache DIR] [options]

Exit codes: 0 forecast ok and budget gates pass; 2 an explicit failure or gate
(`--max-remeasure-*` / `--min-reuse-pct`) was violated.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import sqlite3
import sys
import tempfile
import time
import warnings

warnings.filterwarnings("ignore", message=r".*is deprecated.*", category=Warning)
import traceback
from types import SimpleNamespace
from unittest.mock import patch
import weakref

# Default DeepSeek-V4.1-Flash-1017 architecture fields (matching rev 1bae0e108899).
DEFAULT_MODEL_DICT: dict = {
    "model_type": "deepseek_v41",
    "architectures": ["DeepseekV41ForCausalLM"],
    "image_token_id": 129264,
    "vision_config": {
        "num_hidden_layers": 32,
        "hidden_size": 1024,
        "num_attention_heads": 16,
        "intermediate_size": 2816,
        "patch_size": 14,
        "rope_theta": 10000,
        "downsample_ratio": 3,
        "max_image_tokens": 1024,
        "min_pixels": 295936,
        "max_wh_ratio": None,
    },
    "quantization_config": {
        "quant_method": "mxfp4_csf",
        "format_version": 1,
        "weight_scale_encoding": "csf",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    },
    "text_config": {
        "hidden_size": 5120,
        "num_hidden_layers": 40,
        "num_attention_heads": 64,
        "num_key_value_heads": 1,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 1280,
        "o_lora_rank": 1024,
        "o_groups": 8,
        "vocab_size": 129280,
        "moe_intermediate_size": 2304,
        "n_routed_experts": 384,
        "n_shared_experts": 1,
        "num_experts_per_tok": 6,
        "scoring_func": "sqrtsoftplus",
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-20,
        "hc_eps": 1e-6,
        "hc_sinkhorn_iters": 20,
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
        "compress_rope_theta": 160000.0,
        "rope_theta": 10000.0,
        "rope_scaling": {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 65536,
            "type": "yarn",
        },
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 512,
        "candidate_topk_blocks": 2048,
        "candidate_block_size": 8,
        "hc_mult": 4,
        "sliding_window": 128,
        "engram_max_ngram_size": 4,
        "engram_n_heads": 8,
        "engram_head_dim": 256,
        "engram_layer_ids": [1, 15],
        "engram_vocab_size": 129280,
        "engram_compressed_vocab_size": 101189,
        "engram_num_embeddings": [1551888, 1551888],
        "compress_ratios": [0] * 2 + [2] * 18 + [1] * 20 + [0] * 3,
        "kv_source_layer_ids": [2, 8, 14, 20],
        "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
        "candidate_source_layer_id": 20,
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 7,
        "dspark_noise_token_id": 128799,
        "dspark_target_layer_ids": [37, 38, 39],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
        "max_position_embeddings": 1048576,
    },
}

DEFAULT_SM_COUNT = 188
DEFAULT_MAX_SMEM_PER_BLOCK = 101376
DEFAULT_MAX_SMEM_PER_MP = 102400
DEFAULT_PRODUCT_NAME = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
SUPPORTED_COMMANDS = ("export", "debug-serve")


def _extract_config_path(argv: list[str]) -> Path | None:
    for idx, item in enumerate(argv):
        if item == "--config" and idx + 1 < len(argv):
            return Path(argv[idx + 1])
        if item.startswith("--config="):
            return Path(item.split("=", 1)[1])
    return None


def _strip_missing_config(argv: list[str]) -> list[str]:
    out: list[str] = []
    idx = 0
    while idx < len(argv):
        item = argv[idx]
        if item == "--config" and idx + 1 < len(argv):
            if Path(argv[idx + 1]).is_file():
                out.extend((item, argv[idx + 1]))
            idx += 2
            continue
        if item.startswith("--config="):
            path = item.split("=", 1)[1]
            if Path(path).is_file():
                out.append(item)
            idx += 1
            continue
        out.append(item)
        idx += 1
    return out


def _toml_path_field(toml_path: Path | None, field: str) -> Path | None:
    if toml_path is None or not toml_path.is_file():
        return None
    import tomllib

    try:
        data = tomllib.loads(toml_path.read_text())
    except (OSError, ValueError):
        return None
    raw = (data.get("paths") or {}).get(field)
    return Path(raw) if isinstance(raw, str) and raw else None


def _kernel_cache_from_toml(toml_path: Path | None) -> Path | None:
    return _toml_path_field(toml_path, "kernel_cache")


def _hub_cache_from_toml(toml_path: Path | None) -> Path | None:
    return _toml_path_field(toml_path, "hub_cache")


def _resolve_snapshot_dir(model_spec: str | None, hub_cache: Path | None) -> Path | None:
    """Resolve an offline HF hub snapshot directory without downloading or reading tensors."""
    if not model_spec:
        return None
    raw = model_spec.strip()
    direct = Path(raw)
    if direct.is_dir() and (direct / "config.json").is_file():
        return direct
    if hub_cache is None or not hub_cache.is_dir():
        return None
    repo, _, rev = raw.partition("@")
    if "/" not in repo:
        return None
    model_dir = hub_cache / f"models--{repo.replace('/', '--')}"
    snapshots_dir = model_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return None
    if rev:
        cand = snapshots_dir / rev
        if cand.is_dir():
            return cand
    ref_main = model_dir / "refs/main"
    if ref_main.is_file():
        try:
            ref_rev = ref_main.read_text().strip()
        except OSError:
            ref_rev = ""
        if ref_rev and (snapshots_dir / ref_rev).is_dir():
            return snapshots_dir / ref_rev
    entries = sorted(p for p in snapshots_dir.iterdir() if p.is_dir() and (p / "config.json").is_file())
    return entries[-1] if len(entries) == 1 else None


_SAFETENSORS_DTYPE_NAMES: dict[str, str] = {
    "BF16": "bfloat16",
    "F16": "float16",
    "F32": "float32",
    "F64": "float64",
    "I8": "int8",
    "U8": "uint8",
    "I16": "int16",
    "I32": "int32",
    "I64": "int64",
    "BOOL": "bool",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E5M2": "float8_e5m2",
}


def _read_safetensors_vision_meta(
    snapshot_dir: Path | None,
    prefixes: tuple[str, ...] = ("vision.", "aligner.", "image_"),
) -> dict[str, tuple[tuple[int, ...], str]] | None:
    """Read ONLY safetensors JSON header metadata for vision/aligner/image tensors (zero tensor bytes)."""
    if snapshot_dir is None or not snapshot_dir.is_dir():
        return None
    index_path = snapshot_dir / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            weight_map = json.loads(index_path.read_text()).get("weight_map") or {}
        except (OSError, ValueError):
            return None
        shards = sorted({shard for key, shard in weight_map.items() if key.startswith(prefixes)})
    elif (snapshot_dir / "model.safetensors").is_file():
        shards = ["model.safetensors"]
    else:
        return None
    if not shards:
        return None
    meta: dict[str, tuple[tuple[int, ...], str]] = {}
    for shard in shards:
        shard_path = snapshot_dir / shard
        if not shard_path.is_file():
            return None
        try:
            with shard_path.open("rb") as fh:
                raw_len = fh.read(8)
                if len(raw_len) != 8:
                    return None
                header_len = int.from_bytes(raw_len, "little")
                if header_len <= 0 or header_len > (64 << 20):
                    return None
                header = json.loads(fh.read(header_len).decode("utf-8"))
        except (OSError, ValueError, UnicodeDecodeError):
            return None
        for name, entry in header.items():
            if name == "__metadata__" or not name.startswith(prefixes) or not isinstance(entry, dict):
                continue
            dtype_key = entry.get("dtype")
            shape = entry.get("shape")
            torch_dtype = _SAFETENSORS_DTYPE_NAMES.get(dtype_key) if isinstance(dtype_key, str) else None
            if torch_dtype is not None and isinstance(shape, list) and all(isinstance(d, int) for d in shape):
                meta[name] = (tuple(shape), torch_dtype)
    return meta or None


def _rewrite_collective_query_for_rank(encoded_query: dict, rank: int, device_index: int) -> dict:
    """Rewrite a rank-0 encoded `comm.pcie` CollectiveQuery dict for peer `rank` / `device_index`."""
    out = dict(encoded_query)
    if isinstance(out.get("rank"), int):
        out["rank"] = int(rank)
    alts = out.get("alternatives")
    if isinstance(alts, dict):
        new_alts = {}
        for name, payload in alts.items():
            if not isinstance(payload, dict):
                new_alts[name] = payload
                continue
            native = dict(payload)
            if isinstance(native.get("rank"), int):
                native["rank"] = int(rank)
            for section in ("call", "setup"):
                sec = native.get(section)
                if isinstance(sec, dict) and isinstance(sec.get("device_index"), int):
                    sec_copy = dict(sec)
                    sec_copy["device_index"] = int(device_index)
                    native[section] = sec_copy
            new_alts[name] = native
        out["alternatives"] = new_alts
    return out


def _rewrite_collective_job_for_rank(job, rank: int, device_index: int):
    """Rewrite a rank-0 `comm.pcie` CompileJob for peer `rank` / `device_index`, keeping DEVICE_ORDINAL."""
    from b12x._lib.compile_pool import CompileJob

    def _rw(val):
        if val is CompileJob.DEVICE_ORDINAL:
            return val
        if isinstance(val, dict):
            rewritten = {}
            for k, v in val.items():
                if k == "rank" and isinstance(v, int):
                    rewritten[k] = int(rank)
                elif k == "device_index" and isinstance(v, int):
                    rewritten[k] = int(device_index)
                else:
                    rewritten[k] = _rw(v)
            return rewritten
        if hasattr(val, "to_dict") and callable(val.to_dict):
            try:
                return type(val)(_rw(val.to_dict()))
            except Exception:
                return _rw(val.to_dict())
        if isinstance(val, list):
            return [_rw(item) for item in val]
        if isinstance(val, tuple):
            return tuple(_rw(item) for item in val)
        return val

    if job.factory.endswith(":compile_selected_gather") and len(job.args) >= 2:
        new_args = (job.args[0], int(rank), *job.args[2:])
        new_kwargs = {k: _rw(v) for k, v in job.kwargs}
        return CompileJob.create(job.factory, *new_args, **new_kwargs)
    new_args = tuple(_rw(arg) for arg in job.args)
    new_kwargs = {k: _rw(v) for k, v in job.kwargs}
    return CompileJob.create(job.factory, *new_args, **new_kwargs)


def detect_cache_silicon(kernel_cache: Path | None) -> tuple[tuple[int, int] | None, int | None]:
    """Read `(compute_capability, sm_count)` from the newest b12x selection JSON if present."""
    if kernel_cache is None:
        return None, None
    prep_dir = kernel_cache / "b12x/preparation"
    if not prep_dir.is_dir():
        return None, None
    candidates = sorted(
        (p for p in prep_dir.glob("*.json") if p.is_file() and p.stat().st_size > 0),
        key=lambda p: p.stat().st_mtime_ns,
        reverse=True,
    )
    for path in candidates:
        try:
            payload = json.loads(path.read_text())
            ident = payload.get("identity") or {}
            cc = ident.get("compute_capability")
            sm = ident.get("sm_count")
            if (
                isinstance(cc, list)
                and len(cc) == 2
                and all(isinstance(v, int) for v in cc)
                and isinstance(sm, int)
                and sm > 0
            ):
                return (cc[0], cc[1]), sm
        except (OSError, ValueError, TypeError):
            continue
    return None, None


def _make_meta_cuda_types(torch, TorchFunctionMode):
    fake_ptr_map: dict[int, int] = {}
    fake_ptr_refs: list = []
    next_ptr = [0x10_0000_0000]

    def alloc_ptr(nbytes: int) -> int:
        ptr = next_ptr[0]
        next_ptr[0] += max(256, ((nbytes + 255) // 256) * 256)
        return ptr

    class _FakeStorage:
        def __init__(self, real_storage, ptr: int):
            self._s = real_storage
            self._ptr = ptr

        def data_ptr(self) -> int:
            return self._ptr

        def nbytes(self) -> int:
            return self._s.nbytes()

        def size(self) -> int:
            return self._s.size()

        def __getitem__(self, key):
            offset = key.start if isinstance(key, slice) and key.start else 0
            return _FakeStorage(self._s, self._ptr + offset)

        def __getattr__(self, name):
            return getattr(self._s, name)

    def _fast_unwrap(x, state):
        t = type(x)
        if t is _MetaAsCuda:
            state[0] = True
            state[1] = x._dev.index or 0
            return x._elem
        if t is _FakeStorage:
            return x._s
        if t is tuple:
            changed = False
            out = []
            for item in x:
                nv = _fast_unwrap(item, state)
                if nv is not item:
                    changed = True
                out.append(nv)
            return tuple(out) if changed else x
        if t is list:
            changed = False
            out = []
            for item in x:
                nv = _fast_unwrap(item, state)
                if nv is not item:
                    changed = True
                out.append(nv)
            return out if changed else x
        if t is dict:
            changed = False
            out = {}
            for k, v in x.items():
                nv = _fast_unwrap(v, state)
                if nv is not v:
                    changed = True
                out[k] = nv
            return out if changed else x
        return x

    def _fast_wrap(x, dev_idx: int):
        t = type(x)
        if t is torch.Tensor:
            return _MetaAsCuda(x, dev_idx) if x.device.type == "meta" else x
        if t is tuple:
            return tuple(_fast_wrap(item, dev_idx) for item in x)
        if t is list:
            return [_fast_wrap(item, dev_idx) for item in x]
        if t is dict:
            return {k: _fast_wrap(v, dev_idx) for k, v in x.items()}
        if isinstance(x, torch.Tensor) and t is not _MetaAsCuda and x.device.type == "meta":
            return _MetaAsCuda(x, dev_idx)
        return x

    class _MetaAsCuda(torch.Tensor):
        @staticmethod
        def __new__(cls, elem, dev_index: int = 0):
            r = torch.Tensor._make_wrapper_subclass(
                cls,
                elem.shape,
                strides=elem.stride(),
                storage_offset=elem.storage_offset(),
                dtype=elem.dtype,
                layout=elem.layout,
                device=torch.device("meta"),
                requires_grad=False,
            )
            r._elem = elem
            r._dev = torch.device("cuda", dev_index)
            st = elem.untyped_storage()
            sid = st._cdata
            if sid not in fake_ptr_map:
                fake_ptr_map[sid] = alloc_ptr(st.nbytes())
                fake_ptr_refs.append(weakref.finalize(st, fake_ptr_map.pop, sid, None))
            r._base_ptr = fake_ptr_map[sid]
            return r

        @property
        def device(self):
            return self._dev

        @property
        def is_cuda(self):
            return True

        def data_ptr(self):
            return self._base_ptr + self._elem.storage_offset() * self._elem.element_size()

        def untyped_storage(self):
            return _FakeStorage(self._elem.untyped_storage(), self._base_ptr)

        def storage(self):
            return self.untyped_storage()

        def is_contiguous(self, memory_format=torch.contiguous_format):
            return self._elem.is_contiguous(memory_format=memory_format)

        def __setitem__(self, idx, val):
            return None

        def set_(self, source=None, storage_offset=0, size=None, stride=None):
            if source is None:
                return self
            storage = source._s if type(source) is _FakeStorage else source
            dev_idx = self._dev.index or 0
            if size is not None:
                offset = int(storage_offset)
                if isinstance(storage, torch.UntypedStorage):
                    new_t = torch.empty(0, dtype=self.dtype, device="meta")
                    if stride is not None:
                        new_t.set_(storage, offset, size, stride)
                    else:
                        new_t.set_(storage, offset, size)
                else:
                    new_t = torch.empty(size, dtype=self.dtype, device="meta")
                wrapped = _MetaAsCuda(new_t, dev_idx)
                if type(source) is _FakeStorage:
                    wrapped._base_ptr = source._ptr
                return wrapped
            if type(source) is _MetaAsCuda:
                return _MetaAsCuda(source._elem, dev_idx)
            if isinstance(storage, torch.UntypedStorage):
                new_t = torch.empty(0, dtype=self.dtype, device="meta")
                new_t.set_(storage)
                wrapped = _MetaAsCuda(new_t, dev_idx)
                if type(source) is _FakeStorage:
                    wrapped._base_ptr = source._ptr
                return wrapped
            return self

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            if func is torch.ops.aten._local_scalar_dense.default:
                return 0
            state = [False, 0]
            if kwargs:
                if "device" in kwargs and kwargs["device"] is not None:
                    d = torch.device(kwargs["device"])
                    if d.type == "cuda":
                        kwargs = dict(kwargs)
                        state[1] = 0 if d.index is None else d.index
                        kwargs["device"] = torch.device("meta")
                u_kwargs = _fast_unwrap(kwargs, state)
            else:
                u_kwargs = {}
            u_args = _fast_unwrap(args, state)
            out = func(*u_args, **u_kwargs)
            return _fast_wrap(out, state[1])

    class _CudaFuncToMeta(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.device.__get__:
                return args[0].device
            if func is torch.Tensor.is_cuda.__get__:
                return args[0].is_cuda
            if args and type(args[0]) is _MetaAsCuda:
                if func is torch.Tensor.data_ptr:
                    return args[0].data_ptr()
                if func is torch.Tensor.item:
                    return 0
                if func is torch.Tensor.untyped_storage:
                    return args[0].untyped_storage()
                if func is torch.Tensor.set_:
                    return args[0].set_(*args[1:], **(kwargs or {}))
                if func is torch.Tensor.cpu:
                    return torch.zeros(args[0].shape, dtype=args[0].dtype, device="cpu")
            if func is torch.from_dlpack:
                return args[0]
            state = [False, 0]
            if kwargs and "device" in kwargs and kwargs["device"] is not None:
                d = torch.device(kwargs["device"])
                if d.type == "cuda":
                    kwargs = dict(kwargs)
                    state[0] = True
                    state[1] = 0 if d.index is None else d.index
                    kwargs["device"] = torch.device("meta")
            if func is torch.Tensor.cuda and args and isinstance(args[0], torch.Tensor):
                target = args[1] if len(args) >= 2 else (kwargs.get("device") if kwargs else None)
                if target is not None:
                    d = torch.device(target) if not isinstance(target, int) else torch.device("cuda", target)
                    state[1] = 0 if d.index is None else d.index
                elem = _fast_unwrap(args[0], state)
                return _MetaAsCuda(elem.to(device=torch.device("meta")), state[1])
            if func is torch.Tensor.to and args and isinstance(args[0], torch.Tensor):
                if len(args) >= 2 and isinstance(args[1], (torch.device, str)):
                    d = torch.device(args[1])
                    if d.type == "cuda":
                        state[0] = True
                        state[1] = 0 if d.index is None else d.index
                        args = (args[0], torch.device("meta"), *args[2:])
                    elif d.type == "cpu":
                        return torch.zeros(args[0].shape, dtype=args[0].dtype, device="cpu")
            u_args = _fast_unwrap(args, state)
            u_kwargs = _fast_unwrap(kwargs, state) if kwargs else {}
            out = func(*u_args, **u_kwargs)
            if state[0]:
                return _fast_wrap(out, state[1])
            return out

    return _MetaAsCuda, _CudaFuncToMeta, fake_ptr_refs, alloc_ptr


class _FakeIpc:
    """In-memory CudaRTLibrary replacement for off-card collective runtime setup."""

    def __init__(self, alloc_ptr):
        self._alloc_ptr = alloc_ptr
        self._next_id = 1

    def cudaSetDevice(self, device_index: int) -> None:
        pass

    def cudaMalloc(self, nbytes: int) -> int:
        return self._alloc_ptr(max(256, int(nbytes)))

    def cudaFree(self, ptr: int) -> None:
        pass

    def cudaMemset(self, ptr: int, value: int, nbytes: int) -> None:
        pass

    def cudaMemcpyAsync(self, dst: int, src: int, nbytes: int, kind: int, stream: int) -> None:
        pass

    def cudaIpcGetMemHandleBytes(self, ptr: int) -> bytes:
        handle = self._next_id.to_bytes(64, "little")
        self._next_id += 1
        return handle

    def cudaIpcOpenMemHandleBytes(self, handle: bytes) -> int:
        return self._alloc_ptr(1 << 20)

    def cudaIpcCloseMemHandle(self, ptr: int) -> None:
        pass

    def for_group(self, group):
        return self


class _FakeScratchPool:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def release_backing(self):
        pass

    def materialize(self):
        pass


class _FakeCoreStorage:
    def __init__(self, torch, device, ipc):
        self._torch = torch
        self.device = device
        self.peer_storage = ipc
        self.dynamic_regions = []

    @contextmanager
    def transient(self, allow_pinned: bool = False):
        yield

    def scratch_pool(self):
        return _FakeScratchPool()

    def host_allocate(self, name: str, shape, dtype):
        return SimpleNamespace(
            device_view=self._torch.zeros(shape, dtype=dtype, device=self.device),
            host_view=self._torch.zeros(shape, dtype=dtype, device="cpu"),
        )


def _make_mxfp8_linear(torch, out_features: int, in_features: int, device, *, k_alignment: int = 128):
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization.mxfp8 import MXFP8Rows, dense_rows_storage_shapes, dense_scale_view_from_storage

    padded_k = ((in_features + k_alignment - 1) // k_alignment) * k_alignment
    if padded_k % 128 == 0:
        val_shape, sr_shape, mma_shape = dense_rows_storage_shapes(out_features, padded_k)
        values = torch.empty(val_shape, dtype=torch.float8_e4m3fn, device=device)
        scale_rows = torch.empty(sr_shape, dtype=torch.float8_e8m0fnu, device=device)
        raw_mma = torch.empty(mma_shape, dtype=torch.uint8, device=device)
        scale_mma = dense_scale_view_from_storage(raw_mma, out_features, padded_k)
    else:
        m_tiles = (out_features + 127) // 128
        k_tiles = (padded_k // 32 + 3) // 4
        values = torch.empty((out_features, padded_k), dtype=torch.float8_e4m3fn, device=device)
        scale_rows = torch.empty((1, out_features, padded_k // 32), dtype=torch.float8_e8m0fnu, device=device)
        raw_mma = torch.empty((1, m_tiles, k_tiles, 32, 4, 4), dtype=torch.uint8, device=device)
        scale_mma = raw_mma.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    return MXFP8LinearWeight(
        weight=MXFP8Rows(values=values, scale_rows=scale_rows, scale_mma=scale_mma),
        in_features=in_features,
        padded_in_features=padded_k,
        out_features=out_features,
    )


def _make_wo_weights(torch, groups: int, group_width: int, rank: int, hidden: int, device):
    from b12x.gemm import wo_projection
    from b12x.quantization.mxfp8 import MXFP8Rows, dense_rows_storage_shapes, dense_scale_view_from_storage

    a_m_tiles = (rank + 127) // 128
    a_k_tiles = (group_width // 32 + 3) // 4
    a_val = torch.empty((groups, rank, group_width), dtype=torch.float8_e4m3fn, device=device)
    a_sr = torch.empty((groups, rank, group_width // 32), dtype=torch.float8_e8m0fnu, device=device)
    a_raw = torch.empty((groups, a_m_tiles, a_k_tiles, 32, 4, 4), dtype=torch.uint8, device=device)
    a_mma = a_raw.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)

    b_k = groups * rank
    b_val_shape, b_sr_shape, b_mma_shape = dense_rows_storage_shapes(hidden, b_k)
    b_val = torch.empty(b_val_shape, dtype=torch.float8_e4m3fn, device=device)
    b_sr = torch.empty(b_sr_shape, dtype=torch.float8_e8m0fnu, device=device)
    b_raw = torch.empty(b_mma_shape, dtype=torch.uint8, device=device)
    b_mma = dense_scale_view_from_storage(b_raw, hidden, b_k)

    return wo_projection.Weights(
        wo_a=MXFP8Rows(values=a_val, scale_rows=a_sr, scale_mma=a_mma),
        wo_b=MXFP8Rows(values=b_val, scale_rows=b_sr, scale_mma=b_mma),
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        sfb_k_replicated=True,
    )


def _make_csf_experts(torch, count: int, hidden: int, local: int, device, *, swiglu_limit=10.0):
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe._impl import (
        B12XFP4ExpertWeights,
        PreparedWeightLayout,
        _PreparedW4A8Weights,
        _PreparedWeightRepresentation,
    )
    try:
        from b12x.moe.fused_moe._impl import _uses_w4a8_n64_repack
    except ImportError:
        def _uses_w4a8_n64_repack(n: int, activation: str | None = None) -> bool:
            n = int(n)
            if n % 128 == 64:
                return True
            return n >= 1024 and n % 128 == 0 and (activation is None or activation == "silu")
    from b12x._lib.quant.csf_blocks import (
        BlockStorageLayout,
        CsfBlockPayload,
        Nvfp4CompactBlockPlane,
    )
    from b12x._lib.quant.nvfp4_csf import Nvfp4CsfDecoder

    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=swiglu_limit
        ),
        geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden, intermediate_size=local),
    )
    impl_plan = replace(plan._impl, csf_inline_scales=True)
    plan = replace(plan, _impl=impl_plan)

    n64_repack = bool(_uses_w4a8_n64_repack(local, "silu"))
    w1_fp4 = torch.empty((count, 2 * local, hidden // 2), dtype=torch.uint8, device=device)
    w2_fp4 = torch.empty((count, hidden, local // 2), dtype=torch.uint8, device=device)
    unit = torch.ones((count,), dtype=torch.float32, device=device)
    dest = 3 if n64_repack else 2

    def make_plane(rows: int, cols: int, sections: int):
        sec_rows = rows // sections
        layout = BlockStorageLayout(sec_rows, cols, count * sections, "mxfp4", group_records=True)
        storage = torch.empty((layout.records + 256,), dtype=torch.uint8, device=device)
        payload = CsfBlockPayload(
            storage=storage,
            rows=sec_rows,
            columns=cols,
            num_experts=count * sections,
            quantization="mxfp4",
            native_codes=True,
            group_record_bytes=3,
            destination=dest,
            sections=sections,
        )
        return Nvfp4CompactBlockPlane(payload, layout=0)

    p13 = make_plane(2 * local, hidden // 32, 2)
    p2 = make_plane(hidden, local // 32, 1)
    w1_sfb = torch.empty((count, p13.rows, p13.columns), dtype=torch.uint8, device=device)
    w2_sfb = torch.empty((count, p2.rows, p2.columns), dtype=torch.uint8, device=device)
    decoder = Nvfp4CsfDecoder(
        first=p13,
        second=p2,
        programs=(None, None),
        routing_programs=(None, None),
        active=torch.empty((count,), dtype=torch.int32, device=device),
    )
    native = _PreparedW4A8Weights(
        w13_rp=w1_fp4,
        w13_sfb=w1_sfb,
        w2_rp=w2_fp4,
        w2_sfb=w2_sfb,
        num_experts=count,
        hidden_size=hidden,
        intermediate_size=local,
        params_dtype=torch.bfloat16,
        source_format="fp4_e8m0_k32",
        w13_layout="w13",
        n64_repack=n64_repack,
    )
    impl = B12XFP4ExpertWeights(
        plan=impl_plan,
        a1_gscale=unit,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_sfb,
        w1_alphas=unit,
        a2_gscale=unit,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_sfb,
        w2_alphas=unit,
        representation=_PreparedWeightRepresentation(
            quant_mode="w4a8_mx",
            layout=PreparedWeightLayout.QMMA_REPACKED,
            value=native,
        ),
        immutable_input_scales=True,
        nvfp4_csf=decoder,
        a4_prefill_scales=False,
    )
    return moe.PreparedExperts(plan=plan, _impl=impl)


def _build_synthetic_weights(
    torch,
    mcfg,
    shard,
    device,
    *,
    dp_ep: bool,
    dp_ep_narrow: bool,
    dspark: bool,
    confidence: bool,
    draft_head_quantization=None,
    markov_head_quantization=None,
    vocabulary_parallel_sampling: bool = False,
    vision_meta: dict[str, tuple[tuple[int, ...], str]] | None = None,
):
    from hyperflare_recipes.components.dense_epilogues import should_pack_unpadded_k64
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.deepseek41.weights import (
        DSparkWeights,
        ExpertWeights,
        LayerWeights,
        ModelWeights,
        NarrowDraftRepacks,
        NarrowLayerRepacks,
        NarrowWeights,
    )

    text = mcfg.text
    hidden = text["hidden_size"]
    vocab = text["vocab_size"]
    inter = text["moe_intermediate_size"]
    q_lora = text["q_lora_rank"]
    kv_dim = text["head_dim"]
    o_lora = text["o_lora_rank"]
    head_dim = text["head_dim"]
    use_dp_ep = dp_ep and shard.world_size > 1

    def make_layer(layer_idx: int, *, draft: bool = False):
        first, last = (0, 8) if use_dp_ep else shard.padded_partition(8)
        n_g = last - first
        heads_out = n_g * 8 * head_dim
        attn = {
            "qkv_a": _make_mxfp8_linear(torch, q_lora + kv_dim, hidden, device),
            "q_b": _make_mxfp8_linear(torch, heads_out, q_lora, device),
            "output": _make_wo_weights(torch, n_g, 8 * head_dim, o_lora, hidden, device),
            "q_norm": torch.empty((q_lora,), dtype=torch.bfloat16, device=device),
            "kv_norm": torch.empty((head_dim,), dtype=torch.bfloat16, device=device),
            "sink": torch.empty((n_g * 8,), dtype=torch.float32, device=device),  # checkpoint attn_sink is F32
        }
        if not draft and layer_idx in text["kv_source_layer_ids"]:
            ratio = text["compress_ratios"][layer_idx]
            comp = {
                "values": torch.empty((kv_dim, hidden), dtype=torch.bfloat16, device=device),
                "norm": torch.empty((head_dim,), dtype=torch.float32, device=device),
            }
            if ratio == 2:
                comp["gates"] = torch.empty((kv_dim, hidden), dtype=torch.bfloat16, device=device)
            attn["compressor"] = comp
            attn["index_k"] = torch.empty((text["index_head_dim"], kv_dim), dtype=torch.bfloat16, device=device)
            attn["index_norm"] = torch.empty((text["index_head_dim"],), dtype=torch.bfloat16, device=device)
        if not draft and layer_idx in text["index_source_layer_ids"]:
            attn["index_q"] = _make_mxfp8_linear(torch, text["index_n_heads"] * text["index_head_dim"], q_lora, device)
            attn["index_weights"] = torch.empty((text["index_n_heads"], hidden), dtype=torch.bfloat16, device=device)

        total_experts = mcfg.draft.experts if draft else text["n_routed_experts"]
        if use_dp_ep:
            local_inter = inter
            local_experts = total_experts // shard.world_size
        else:
            f0, f1 = shard.partition(inter, alignment=32)
            local_inter = f1 - f0
            local_experts = total_experts
        experts = _make_csf_experts(
            torch, local_experts, hidden, local_inter, device, swiglu_limit=text["swiglu_limit"]
        )
        k_align = 64 if should_pack_unpadded_k64(local_inter, device) else 128
        shared = MLPWeights(
            gate_up=_make_mxfp8_linear(torch, 2 * local_inter, hidden, device),
            down=_make_mxfp8_linear(torch, hidden, local_inter, device, k_alignment=k_align),
        )
        routed = ExpertWeights(
            router=torch.empty((total_experts, hidden), dtype=torch.bfloat16, device=device),
            correction=torch.empty((total_experts,), dtype=torch.float32, device=device),
            experts=experts,
            shared=shared,
            vision_correction=(
                torch.empty((total_experts,), dtype=torch.float32, device=device)
                if mcfg.vision is not None
                else None
            ),
        )
        hc = text["hc_mult"]
        residual = {
            "hc_attn_fn": torch.empty((24, hc * hidden), dtype=torch.float32, device=device),
            "hc_attn_base": torch.empty((24,), dtype=torch.float32, device=device),
            "hc_attn_scale": torch.empty((3,), dtype=torch.float32, device=device),
            "hc_ffn_fn": torch.empty((24, hc * hidden), dtype=torch.float32, device=device),
            "hc_ffn_base": torch.empty((24,), dtype=torch.float32, device=device),
            "hc_ffn_scale": torch.empty((3,), dtype=torch.float32, device=device),
            "attn_norm.weight": torch.empty((hidden,), dtype=torch.bfloat16, device=device),
            "ffn_norm.weight": torch.empty((hidden,), dtype=torch.bfloat16, device=device),
        }
        engram = None
        if not draft and layer_idx in text["engram_layer_ids"]:
            engram_cols = 24 * 256 if (shard.world_size == 1 or use_dp_ep) else (24 // shard.world_size) * 256
            engram = {
                "projection": _make_mxfp8_linear(torch, 25600, engram_cols, device),
                "weight": torch.empty((hidden,), dtype=torch.float32, device=device),
            }
        return LayerWeights(attn, routed, residual, engram)

    def make_narrow_repack(layer_idx: int, *, draft: bool = False):
        first, last = shard.padded_partition(8)
        n_g = last - first
        f0, f1 = shard.partition(inter, alignment=32)
        tp_inter = f1 - f0
        k_align = 64 if should_pack_unpadded_k64(tp_inter, device) else 128
        narrow_shared = MLPWeights(
            gate_up=_make_mxfp8_linear(torch, 2 * tp_inter, hidden, device),
            down=_make_mxfp8_linear(torch, hidden, tp_inter, device, k_alignment=k_align),
        )
        engram_proj = None
        if not draft and layer_idx in text["engram_layer_ids"]:
            engram_proj = _make_mxfp8_linear(torch, 25600, (24 // shard.world_size) * 256, device)
        return NarrowLayerRepacks(
            output=_make_wo_weights(torch, n_g, 8 * head_dim, o_lora, hidden, device),
            shared=narrow_shared,
            engram_projection=engram_proj,
            q_b=None,
        )

    embedding = torch.empty((vocab, hidden), dtype=torch.bfloat16, device=device)
    norm = torch.empty((hidden,), dtype=torch.bfloat16, device=device)
    if dp_ep and shard.world_size > 1:
        head = torch.empty((vocab, hidden), dtype=torch.bfloat16, device=device)
    else:
        r0, r1 = shard.padded_partition(vocab, alignment=64)
        head = torch.empty((r1 - r0, hidden), dtype=torch.bfloat16, device=device)

    layers = tuple(make_layer(i, draft=False) for i in range(mcfg.layers))
    draft = None
    if dspark:
        d_layers = tuple(make_layer(i, draft=True) for i in range(mcfg.draft.layers))
        m_rank = text["dspark_markov_rank"]
        r0, r1 = shard.padded_partition(vocab, alignment=64)
        markov_rows = (r1 - r0) if vocabulary_parallel_sampling else vocab
        d_head = _make_mxfp8_linear(torch, vocab, hidden, device) if draft_head_quantization == "mxfp8" else None
        draft = DSparkWeights(
            layers=d_layers,
            main_projection=_make_mxfp8_linear(torch, hidden, 3 * hidden, device),
            context_kv=_make_mxfp8_linear(torch, mcfg.draft.layers * kv_dim, hidden, device),
            main_norm=torch.empty((hidden,), dtype=torch.bfloat16, device=device),
            norm=torch.empty((hidden,), dtype=torch.bfloat16, device=device),
            markov_embedding=torch.empty((vocab, m_rank), dtype=torch.bfloat16, device=device),
            markov_head=torch.empty((markov_rows, m_rank), dtype=torch.bfloat16, device=device),
            confidence_head=(
                torch.empty((1, hidden + m_rank), dtype=torch.bfloat16, device=device) if confidence else None
            ),
            draft_head=d_head,
        )
    narrow = None
    if dp_ep_narrow:
        n_layers = tuple(make_narrow_repack(i, draft=False) for i in range(mcfg.layers))
        n_draft = None
        if dspark:
            r0, r1 = shard.padded_partition(vocab, alignment=64)
            nd_head = _make_mxfp8_linear(torch, r1 - r0, hidden, device) if draft_head_quantization == "mxfp8" else None
            n_draft = NarrowDraftRepacks(
                layers=tuple(make_narrow_repack(i, draft=True) for i in range(mcfg.draft.layers)),
                main_projection=None,
                markov_head=None,
                draft_head=nd_head,
            )
        narrow = NarrowWeights(layers=n_layers, draft=n_draft, head=None)

    vision = None
    if mcfg.vision is not None:
        if vision_meta:
            vision = {
                name: torch.empty(shape, dtype=getattr(torch, dtype_name), device=device)
                for name, (shape, dtype_name) in vision_meta.items()
            }
        else:
            vision = {
                "vision.patch_embed.proj.weight": torch.empty((1024, 588), dtype=torch.bfloat16, device=device),
                "vision.patch_embed.proj.bias": torch.empty((1024,), dtype=torch.bfloat16, device=device),
                "vision.norm.weight": torch.empty((1024,), dtype=torch.bfloat16, device=device),
                "aligner.w1.weight": torch.empty((hidden, 9216), dtype=torch.bfloat16, device=device),
                "aligner.w1.bias": torch.empty((hidden,), dtype=torch.bfloat16, device=device),
                "aligner.w2.weight": torch.empty((hidden, hidden), dtype=torch.bfloat16, device=device),
                "aligner.w2.bias": torch.empty((hidden,), dtype=torch.bfloat16, device=device),
                "image_start": torch.empty((hidden,), dtype=torch.bfloat16, device=device),
                "image_newline": torch.empty((hidden,), dtype=torch.bfloat16, device=device),
                "image_end": torch.empty((hidden,), dtype=torch.bfloat16, device=device),
            }
            for vi in range(32):
                p = f"vision.blocks.{vi}"
                vision[f"{p}.norm1.weight"] = torch.empty((1024,), dtype=torch.bfloat16, device=device)
                vision[f"{p}.attn.wqkv.weight"] = torch.empty((3072, 1024), dtype=torch.bfloat16, device=device)
                vision[f"{p}.attn.wqkv.bias"] = torch.empty((3072,), dtype=torch.bfloat16, device=device)
                vision[f"{p}.attn.wo.weight"] = torch.empty((1024, 1024), dtype=torch.bfloat16, device=device)
                vision[f"{p}.attn.wo.bias"] = torch.empty((1024,), dtype=torch.bfloat16, device=device)
                vision[f"{p}.norm2.weight"] = torch.empty((1024,), dtype=torch.bfloat16, device=device)
                vision[f"{p}.mlp.w1.weight"] = torch.empty((2 * 2816, 1024), dtype=torch.bfloat16, device=device)
                vision[f"{p}.mlp.w2.weight"] = torch.empty((1024, 2816), dtype=torch.bfloat16, device=device)

    return ModelWeights(
        config=mcfg,
        shard=shard,
        embedding=embedding,
        norm=norm,
        head=head,
        layers=layers,
        draft=draft,
        allocated_bytes=80 << 30,
        vision=vision,
        replicated_attention=None,
        steering=None,
        narrow=narrow,
    )


def _build_synthetic_tables(torch, mcfg, tokens: int, device, sequence, frame, host_allocator, shard):
    from b12x.sequence import engram
    from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition
    from hyperflare_recipes.recipes.deepseek41.engram import (
        Tables,
        _supports_advisory_prefetch,
        _supports_compact_heads,
    )
    from ignition.components.engram import EngramInputs
    from ignition.components.readiness import ReadinessTimings

    text = mcfg.text
    geometry = engram.build_geometry(
        layer_ids=tuple(text["engram_layer_ids"]),
        base_table_size=text["engram_vocab_size"],
        compressed_vocab_size=text["engram_compressed_vocab_size"],
    )
    compact_heads = _supports_compact_heads() and shard.world_size > 1 and 24 % shard.world_size == 0
    staged_heads = 24 // shard.world_size if compact_heads else 24
    advisory_prefetch = _supports_advisory_prefetch()
    sources, inputs, mailboxes, prefetch_mailboxes, row_mapping = {}, {}, {}, {}, {}
    timings = ReadinessTimings.allocate(frame, len(geometry.layer_ids))
    for index, layer in enumerate(geometry.layer_ids):
        sources[layer] = ()
        if compact_heads:
            inputs[layer] = EngramInputs.allocate(tokens, device, timings=timings, interval=index, heads=staged_heads)
        else:
            inputs[layer] = EngramInputs.allocate(tokens, device, timings=timings, interval=index)
        mailboxes[layer] = host_allocator(f"engram_{layer}_requests", (tokens * staged_heads + 1,), torch.int64)
        if advisory_prefetch:
            prefetch_mailboxes[layer] = host_allocator(
                f"engram_{layer}_prefetch", (tokens * staged_heads + 2,), torch.int64
            )
        row_mapping[layer] = None
    rank_heads = EmbeddingHeadPartition.rank_heads(24, shard.rank, shard.world_size)
    columns = torch.tensor(
        [head * 256 + column for head in rank_heads for column in range(256)],
        dtype=torch.int64,
        device=device,
    )
    comp_v = text["engram_compressed_vocab_size"]
    return Tables(
        geometry=geometry,
        token_map=tuple(i % comp_v for i in range(129280)),
        sources=sources,
        inputs=inputs,
        mailboxes=mailboxes,
        sequence=sequence,
        shard=shard,
        row_mapping=row_mapping,
        columns=columns,
        readiness_runtime=None,
        prefetch_mailboxes=prefetch_mailboxes,
        lcm_shards=None,
    )


def _make_pool(
    torch,
    mcfg,
    rows,
    pages,
    device,
    backed_slots,
    *,
    dspark=True,
    dfly2=False,
    interleaved_kv_pages=False,
):
    from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool, continuation_layout, page_specs

    if type(interleaved_kv_pages) is not bool:
        raise TypeError("interleaved_kv_pages must be a boolean")
    layout_kwargs = {"dspark": dspark}
    if dfly2:
        layout_kwargs["dfly2"] = True
    if interleaved_kv_pages:
        layout_kwargs["interleaved_kv_pages"] = True
    layout = continuation_layout(mcfg, **layout_kwargs)
    backing = torch.empty((backed_slots, layout.row_bytes), dtype=torch.uint8, device=device)
    mem_cap = torch.tensor((backed_slots, pages), dtype=torch.int64, device=device)
    if interleaved_kv_pages:
        from hyperflare_recipes.recipes.deepseek41.pool import interleaved_page_layout

        planes, slab_bytes = interleaved_page_layout(mcfg)
        kv_slab = torch.empty((pages, slab_bytes), dtype=torch.uint8, device=device)
        page_dict = {
            plane.name: kv_slab[:, plane.offset : plane.offset + plane.nbytes]
            for plane in planes
        }
        return ContinuationPool(
            backing=backing,
            layout=layout,
            memory_capacity=mem_cap,
            pages=page_dict,
            reserved_backing=backing,
            config=mcfg,
            kv_slab=kv_slab,
            page_planes=planes,
        )
    page_dict = {
        name: torch.empty((pages, *shape), dtype=torch.uint8, device=device)
        for name, shape in page_specs(mcfg)
    }
    return ContinuationPool(
        backing=backing,
        layout=layout,
        memory_capacity=mem_cap,
        pages=page_dict,
        reserved_backing=backing,
        config=mcfg,
    )


class _CollectedSession(Exception):
    def __init__(self, session):
        self.session = session


def _raise_collected(self, *a, **kw):
    raise _CollectedSession(self)


def collect_p5_session(
    argv: list[str],
    *,
    model_dict: dict | None = None,
    hub_cache: Path | None = None,
    allow_missing_config: bool = False,
    default_gpus: int = 4,
    capability: tuple[int, int] = (12, 0),
    sm_count: int = DEFAULT_SM_COUNT,
    max_smem_per_block: int = DEFAULT_MAX_SMEM_PER_BLOCK,
    max_smem_per_mp: int = DEFAULT_MAX_SMEM_PER_MP,
    product_name: str = DEFAULT_PRODUCT_NAME,
):
    """Drive `bootstrap.prepare_rank` off-card up to `session.tune(...)` and return `(session, cfg, command)`."""
    import torch
    from torch.overrides import TorchFunctionMode
    from triton.backends.compiler import GPUTarget

    from b12x.preparation.device import DetectedDevice
    from b12x.preparation.types import DeviceIdentity
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as bs
    from hyperflare_recipes.recipes.deepseek41.config import ModelConfig
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
    from ignition import planning
    from ignition.cli import parse_args
    from ignition.cli.config import Configuration
    from ignition.parameters import ParameterContext, explicit_flags_from_args
    from ignition.registry import active_prog, active_recipes

    effective_argv = _strip_missing_config(argv) if allow_missing_config else list(argv)
    with active_recipes((RECIPE,)), active_prog("ignition"):
        ns = parse_args(effective_argv, recipes=(RECIPE,), prog="ignition")
    if ns.command not in SUPPORTED_COMMANDS:
        raise ValueError(
            f"P5 cache forecast supports {SUPPORTED_COMMANDS} argvs (got {ns.command!r})"
        )
    configuration = Configuration.load(ns.config) if getattr(ns, "config", None) else None
    devices = (
        tuple(planning.parse_gpus(ns.gpus))
        if getattr(ns, "gpus", None)
        else tuple(range(default_gpus))
    )
    world_size = len(devices)
    checkpoint = RECIPE.checkpoints[0]
    raw_model = (getattr(ns, "model", None) or "").split("@", 1)[0]
    for candidate in RECIPE.checkpoints:
        names = (
            getattr(candidate, "alias", None),
            getattr(candidate, "repository", None),
            getattr(candidate, "repo", None),
            getattr(candidate, "repo_id", None),
            getattr(candidate, "name", None),
        )
        if raw_model in names:
            checkpoint = candidate
            break
    context = ParameterContext(
        recipe=RECIPE,
        checkpoint=checkpoint,
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        explicit_flags=explicit_flags_from_args(ns),
        command=ns.command,
        world_size=world_size,
    )
    resolved = RECIPE.parameters.resolve(ns, configuration, checkpoint.alias, context)
    resolved.validate(replace(context, root=resolved))
    cfg = bs.PreparationConfig(parameters=resolved, devices=devices)
    base_ordinal = int(devices[0]) if devices else 0
    device_count = max(world_size, (max(devices) + 1) if devices else world_size)
    eff_hub_cache = hub_cache or _hub_cache_from_toml(_extract_config_path(effective_argv))
    snapshot_dir = _resolve_snapshot_dir(getattr(ns, "model", None), eff_hub_cache)
    resolved_model_dict = model_dict
    if resolved_model_dict is None and snapshot_dir is not None and (snapshot_dir / "config.json").is_file():
        try:
            resolved_model_dict = json.loads((snapshot_dir / "config.json").read_text())
        except (OSError, ValueError):
            resolved_model_dict = None
    vision_meta = _read_safetensors_vision_meta(snapshot_dir)
    mcfg = ModelConfig.from_dict(resolved_model_dict or DEFAULT_MODEL_DICT)

    # Best-effort toolchain init (sets TRITON_LIBDEVICE_PATH on CUDA-toolkit hosts so
    # discovery_key matches live discoveries_v1 rows without falling back to CompilePool).
    try:
        from ignition.preparation.tuning import _prepare_compiler_toolchain

        _prepare_compiler_toolchain()
    except Exception:
        pass

    _, _CudaFuncToMeta, _refs, alloc_ptr = _make_meta_cuda_types(torch, TorchFunctionMode)
    ipc = _FakeIpc(alloc_ptr)
    arch = capability[0] * 10 + capability[1]
    fake_props = SimpleNamespace(
        name=product_name,
        major=capability[0],
        minor=capability[1],
        multi_processor_count=sm_count,
        total_memory=97887 << 20,
        L2_cache_size=128 << 20,
        shared_memory_per_block=49152,
        shared_memory_per_block_optin=max_smem_per_block,
        shared_memory_per_multiprocessor=max_smem_per_mp,
        is_integrated=False,
        uuid="GPU-00000000-0000-0000-0000-000000000000",
    )
    detected = DetectedDevice(
        ordinal=base_ordinal,
        identity=DeviceIdentity(
            vendor="nvidia",
            compute_capability=capability,
            sm_count=sm_count,
            product_name=product_name,
        ),
        uuid=fake_props.uuid,
        max_shared_memory_per_block=max_smem_per_block,
        max_shared_memory_per_multiprocessor=max_smem_per_mp,
    )

    class _StubGrid:
        def __getitem__(self, grid):
            return lambda *a, **kw: None

    class _StubCompiled:
        n_regs = 0
        n_spills = 0

        def __getitem__(self, grid):
            return lambda *a, **kw: None

    class _FakeEvent:
        _next = 0x2000

        def __init__(self, *a, **kw):
            _FakeEvent._next += 0x10
            self.cuda_event = _FakeEvent._next
            self.handle = self.cuda_event

        def record(self, stream=None):
            pass

        def wait(self, stream=None):
            pass

        def synchronize(self):
            pass

        def query(self):
            return True

        def elapsed_time(self, end):
            return 0.0

    class _FakeStream:
        _next = 0x1000

        def __init__(self, *a, **kw):
            _FakeStream._next += 0x10
            self.cuda_stream = _FakeStream._next
            self.device = kw.get("device", a[0] if a else None)

        def wait_stream(self, other):
            pass

        def wait_event(self, ev):
            pass

        def record_event(self, ev=None):
            return _FakeEvent()

        def synchronize(self):
            pass

    class _FakeCoordinator:
        spans_hosts = False

        def __init__(self, ws: int):
            self.world_size = ws
            self.rank = 0
            self.ranks = tuple(range(ws))

        def barrier(self, *a, **kw):
            pass

        def same_on_every_rank(self, val):
            return True

        def register_group(self, ranks, group):
            pass

    class _FakeSubgroup:
        """dist.new_group stand-in (CP prefill subgroups smaller than the world, bootstrap._cp_kv_gather_runtimes)."""

        def __init__(self, ranks):
            self.ranks = list(ranks)

    def fake_group_ranks(group=None):
        return list(group.ranks) if isinstance(group, _FakeSubgroup) else list(range(world_size))

    def fake_broadcast_gather_object(obj, group):
        return [obj] * len(fake_group_ranks(group))

    def fake_all_gather_object(out_list, obj, group=None):
        for idx in range(len(out_list)):
            out_list[idx] = obj

    with tempfile.TemporaryDirectory() as tmpdir, _CudaFuncToMeta(), ExitStack() as es:
        meta_dir = Path(tmpdir)
        (meta_dir / "config.json").write_text(json.dumps(resolved_model_dict or DEFAULT_MODEL_DICT))
        fake_manifest = SimpleNamespace(
            snapshot=meta_dir,
            metadata_path=meta_dir,
            shards=[SimpleNamespace(header_sha256="0" * 64)],
            tensors={},
        )

        es.enter_context(patch("torch.cuda._lazy_init", lambda: None))
        es.enter_context(patch("torch.cuda.set_device", lambda d: None))
        es.enter_context(patch("torch.cuda.synchronize", lambda d=None: None))
        es.enter_context(patch("torch.cuda.device", lambda d: nullcontext()))
        es.enter_context(patch("torch.cuda.stream", lambda s: nullcontext()))
        es.enter_context(patch("torch.cuda.Stream", _FakeStream))
        es.enter_context(patch("torch.cuda.Event", _FakeEvent))
        es.enter_context(patch("torch.cuda.current_stream", lambda d=None: _FakeStream(d)))
        es.enter_context(patch("torch.cuda.is_available", return_value=True))
        es.enter_context(patch("torch.cuda.device_count", return_value=device_count))
        es.enter_context(patch("torch.cuda.current_device", return_value=base_ordinal))
        es.enter_context(patch("torch.cuda.get_device_capability", return_value=capability))
        es.enter_context(patch("torch.cuda.get_device_name", return_value=product_name))
        es.enter_context(patch("torch.cuda.get_device_properties", return_value=fake_props))
        es.enter_context(patch("torch.cuda.is_current_stream_capturing", return_value=False))
        es.enter_context(patch("torch.cuda.mem_get_info", return_value=(16 << 30, 96 << 30)))
        es.enter_context(patch("torch.cuda.memory_allocated", return_value=0))
        es.enter_context(patch("torch.cuda.memory_reserved", return_value=0))
        es.enter_context(patch("torch.distributed.is_initialized", return_value=True))
        es.enter_context(patch("torch.distributed.get_rank", return_value=0))
        es.enter_context(patch("torch.distributed.get_world_size", side_effect=lambda group=None: len(fake_group_ranks(group))))
        es.enter_context(patch("torch.distributed.get_process_group_ranks", side_effect=fake_group_ranks))
        es.enter_context(patch("torch.distributed.new_group", side_effect=lambda ranks=None, **kw: _FakeSubgroup(
            range(world_size) if ranks is None else ranks)))
        es.enter_context(patch("torch.distributed.get_backend", return_value="gloo"))
        es.enter_context(patch("torch.distributed.all_gather_object", side_effect=fake_all_gather_object))
        es.enter_context(patch("torch.distributed.broadcast_object_list", lambda *a, **kw: None))
        es.enter_context(patch("torch.distributed.barrier", lambda *a, **kw: None))
        es.enter_context(
            patch("b12x.comm.pcie.pcie_oneshot._broadcast_gather_object", side_effect=fake_broadcast_gather_object)
        )
        es.enter_context(
            patch("b12x.comm.pcie.pcie_allreduce._broadcast_gather_object", side_effect=fake_broadcast_gather_object)
        )
        es.enter_context(
            patch("b12x.comm.pcie.pcie_dma._create_high_priority_stream", side_effect=lambda dev: _FakeStream(dev))
        )
        es.enter_context(patch("b12x.comm.pcie.pcie_ep_a2a.PCIeEpAllToAll.prime", lambda self, *a, **kw: None))
        # flashinfer >= 50248efa: PCIeEpAllToAll creates/records/waits/destroys its sync events through the CUDA
        # driver API (cuda.cuEventCreate ...), which fails off-card (CUDA_ERROR_NOT_INITIALIZED); stub them like
        # torch.cuda.Event above.
        try:
            _a2a = __import__("b12x.comm.pcie.pcie_ep_a2a", fromlist=["*"])
        except ImportError:
            _a2a = None
        if _a2a is not None and hasattr(_a2a, "_create_cuda_event"):
            es.enter_context(patch.object(_a2a, "_create_cuda_event", lambda: object()))
            for _name in ("_record_cuda_event", "_wait_cuda_event", "_destroy_cuda_event"):
                if hasattr(_a2a, _name):
                    es.enter_context(patch.object(_a2a, _name, lambda *a, **kw: None))
        for pcie_mod in (
            "b12x.comm.pcie.pcie_dma",
            "b12x.comm.pcie.pcie_ep_a2a",
            "b12x.comm.pcie.dcp_all_to_all",
            "b12x.comm.pcie.pcie_dcp_a2a",
        ):
            try:
                m = __import__(pcie_mod, fromlist=["*"])
            except ImportError:
                continue
            if hasattr(m, "_broadcast_gather_object"):
                es.enter_context(
                    patch.object(m, "_broadcast_gather_object", side_effect=fake_broadcast_gather_object)
                )
        es.enter_context(patch("b12x.preparation.device.detect_device", return_value=detected))
        es.enter_context(patch("b12x.preparation.session.detect_device", return_value=detected))
        es.enter_context(patch("triton.runtime.jit.KernelInterface.__getitem__", lambda self, grid: (lambda *a, **kw: None)))
        es.enter_context(patch("triton.runtime.jit.JITFunction.__getitem__", lambda self, grid: (lambda *a, **kw: None)))
        es.enter_context(patch("triton.runtime.autotuner.Autotuner.__getitem__", lambda self, grid: (lambda *a, **kw: None)))
        es.enter_context(patch("torch.library.wrap_triton", lambda fn: _StubGrid()))
        es.enter_context(patch("triton.runtime.jit.JITFunction.warmup", lambda self, *a, **kw: _StubCompiled()))
        es.enter_context(
            patch(
                "triton.runtime.driver.driver._active",
                SimpleNamespace(
                    get_current_target=lambda: GPUTarget("cuda", arch, 32),
                    get_current_device=lambda: base_ordinal,
                    get_current_stream=lambda d: 0,
                ),
            )
        )
        es.enter_context(patch("ignition.preparation.tuning._prepare_compiler_toolchain", lambda: None))
        es.enter_context(
            patch("ignition.preparation.scratch.ScratchArena.auxiliary_stream", property(lambda self: _FakeStream(self.device)))
        )
        es.enter_context(patch("ignition.preparation.persistent.persistent_copy", side_effect=lambda t, **kw: t))
        es.enter_context(
            patch(
                "ignition.preparation.persistent.persistent_empty",
                side_effect=lambda shape, dtype=None, device=None, **kw: torch.empty(shape, dtype=dtype, device=device),
            )
        )
        es.enter_context(
            patch(
                "ignition.preparation.persistent.persistent_zeros",
                side_effect=lambda shape, dtype=None, device=None, **kw: torch.zeros(shape, dtype=dtype, device=device),
            )
        )
        es.enter_context(patch("ignition.preparation.persistent.allocated_tensor_bytes", return_value=0))
        es.enter_context(patch("ignition.components.sampling.persistent_copy", side_effect=lambda t: t))
        es.enter_context(patch("ignition.components.sampling.filter_probabilities_out", lambda *a, **kw: None))
        es.enter_context(patch("ignition.components.sampling.sample_probabilities_out", lambda *a, **kw: None))
        es.enter_context(patch("ignition.components.flashinfer_sampling.filter_probabilities_out", lambda *a, **kw: None))
        es.enter_context(patch("ignition.components.flashinfer_sampling.sample_probabilities_out", lambda *a, **kw: None))
        es.enter_context(
            patch(
                "flashinfer.sampling.get_sampling_module",
                lambda: SimpleNamespace(
                    top_k_mask_logits=lambda *a, **kw: None,
                    softmax=lambda *a, **kw: None,
                    top_p_renorm_probs=lambda *a, **kw: None,
                    chain_speculative_sampling=lambda *a, **kw: None,
                ),
            )
        )
        es.enter_context(patch("hyperflare_recipes.components.speculation.PreparedSpeculativeDistributions.__call__", lambda self: None))
        es.enter_context(patch("hyperflare_recipes.components.speculation.PreparedStochasticVerification.__call__", lambda self: None))
        es.enter_context(patch("hyperflare_recipes.components.speculation.PreparedSpeculativeCommit.__call__", lambda self: None))
        es.enter_context(patch("hyperflare_recipes.components.speculation.PreparedSpeculativeCommit._run_logprobs", lambda *a, **kw: None))
        es.enter_context(patch("hyperflare_recipes.components.draft_sampling.PreparedDraftDistribution.__call__", lambda self: None))
        es.enter_context(patch("hyperflare_recipes.components.paged_resume.prepare_sampling_broadcast", lambda *a, **kw: None))
        es.enter_context(patch("hyperflare_recipes.components.parallel_draft.prepare_sampling_broadcasts", lambda *a, **kw: None))
        es.enter_context(
            patch(
                "hyperflare_recipes.recipes.deepseek41.weights._zero_offset_view",
                side_effect=lambda t: torch.empty(t.shape, dtype=t.dtype, device=t.device),
            )
        )
        es.enter_context(patch("hyperflare_recipes.recipes.deepseek41.bootstrap.inspect_indexed_checkpoint", return_value=fake_manifest))
        es.enter_context(
            patch("hyperflare_recipes.recipes.deepseek41.bootstrap.CollectivePreparation", lambda g: _FakeCoordinator(world_size))
        )
        es.enter_context(patch("hyperflare_recipes.recipes.deepseek41.bootstrap.virtual_device_memory", return_value=96 << 30))
        es.enter_context(patch("hyperflare_recipes.recipes.deepseek41.bootstrap.record_numeric_tensor", lambda *a, **kw: None))
        es.enter_context(patch("hyperflare_recipes.recipes.deepseek41.bootstrap.release_unused", lambda: None))
        es.enter_context(
            patch(
                "hyperflare_recipes.recipes.deepseek41.bootstrap.ModelWeights.load",
                side_effect=lambda manifest, device, **kw: _build_synthetic_weights(
                    torch,
                    mcfg,
                    kw["shard"],
                    device,
                    dp_ep=kw.get("dp_ep", False),
                    dp_ep_narrow=kw.get("dp_ep_narrow", False),
                    dspark=kw.get("dspark", False),
                    confidence=kw.get("confidence", False),
                    draft_head_quantization=kw.get("draft_head_quantization"),
                    markov_head_quantization=kw.get("markov_head_quantization"),
                    vocabulary_parallel_sampling=kw.get("vocabulary_parallel_sampling", False),
                    vision_meta=vision_meta,
                ),
            )
        )
        es.enter_context(
            patch(
                "hyperflare_recipes.recipes.deepseek41.bootstrap.Tables.prepare",
                side_effect=lambda manifest, config, **kw: _build_synthetic_tables(
                    torch, mcfg, kw["tokens"], kw["device"], kw["sequence"], kw["frame"], kw["host_allocator"], kw["shard"]
                ),
            )
        )
        es.enter_context(
            patch(
                "hyperflare_recipes.recipes.deepseek41.bootstrap.ContinuationPool.allocate",
                side_effect=lambda config, rows, pages, device, **kw: _make_pool(
                    torch,
                    mcfg,
                    rows,
                    pages,
                    device,
                    kw.get("backed_slots", rows),
                    dspark=kw.get("dspark", True),
                    dfly2=kw.get("dfly2", False),
                    interleaved_kv_pages=kw.get("interleaved_kv_pages", False),
                ),
            )
        )
        es.enter_context(patch("ignition.preparation.tuning.RecordedPreparationSession.tune", new=_raise_collected))

        dev = torch.device("cuda", base_ordinal)
        core_storage = _FakeCoreStorage(torch, dev, ipc)
        try:
            bs.prepare_rank(
                meta_dir,
                cfg,
                rank=0,
                group=object() if world_size > 1 else None,
                progress=None,
                core_storage=core_storage,
            )
        except _CollectedSession as exc:
            return exc.session, cfg, ns.command, detected
        raise RuntimeError("prepare_rank finished without invoking session.tune()")


class ReadOnlyCacheView:
    """Strictly read-only reader over `b12x/preparation` selection JSONs & progress SQLite DBs.

    Never creates lock files, never mutates SQLite WAL/SHM files, and never
    backfills or modifies donor databases.  When a SQLite DB has a live `-wal`
    file alongside it, copies the `(db, -wal, -shm)` triplet into a private
    temporary directory before opening so the source cache remains untouched.
    """

    def __init__(
        self,
        kernel_cache: Path | None,
        *,
        namespace: dict,
        capability: tuple[int, int],
        sm_count: int,
        cache_policy: str = "cold",
        tuning_cache_version: int = 1,
        synthetic_baseline: dict | None = None,
    ):
        try:
            from b12x.preparation._cache import _json, digest
        except ImportError:
            def _json(value):
                return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)

            def digest(value):
                return hashlib.sha256(_json(value).encode()).hexdigest()

        self._temp_dir: tempfile.TemporaryDirectory | None = None
        self._connections: list[sqlite3.Connection] = []
        self.own_json_path: Path | None = None
        self.own_progress_path: Path | None = None
        self.donor_json_paths: list[Path] = []
        self.donor_progress_paths: list[Path] = []
        self.own_records: dict[str, dict] = {}
        self.donor_records: dict[str, dict] = {}
        self.records: dict[str, dict] = {}
        self.unbackfilled_donors: list[dict] = []
        self._own_conn: sqlite3.Connection | None = None
        self._donor_conns: list[sqlite3.Connection] = []
        self._synthetic_restore: dict[str, dict[str, list[tuple[str, float, int]]]] = {}
        self._synthetic_discoveries: dict[str, dict] = {}

        file_ns = dict(namespace)
        self._shared_checkpoint = False
        if "checkpoint" in file_ns and "workload_schema" in file_ns:
            file_ns.pop("checkpoint")
            self._shared_checkpoint = True
        self.identity = {
            "schema_version": 23,
            "tuning_cache_version": int(tuning_cache_version),
            "measurement": (
                "stream_gated_events_v3" if cache_policy == "cold" else "stream_gated_events_v3_warm"
            ),
            "namespace": file_ns,
            "compute_capability": [int(capability[0]), int(capability[1])],
            "sm_count": int(sm_count),
        }
        self.cache_stem = digest(json.loads(_json(self.identity)))

        if synthetic_baseline is not None:
            self.own_records = dict(synthetic_baseline.get("selection_records") or {})
            self.records = dict(self.own_records)
            for rid, cfg_map in (synthetic_baseline.get("restore_table") or {}).items():
                self._synthetic_restore[rid] = {
                    cid: [tuple(entry) for entry in rows]
                    for cid, rows in cfg_map.items()
                }
            self._synthetic_discoveries = dict(synthetic_baseline.get("discoveries") or {})
            return

        if kernel_cache is None:
            return
        prep_dir = Path(kernel_cache) / "b12x/preparation"
        if not prep_dir.is_dir():
            return

        self.own_json_path = prep_dir / f"{self.cache_stem}.json"
        self.own_progress_path = self.own_json_path.with_suffix(".progress.sqlite3")
        if self.own_json_path.is_file():
            try:
                payload = json.loads(self.own_json_path.read_text())
                if (
                    isinstance(payload, dict)
                    and set(payload) == {"identity", "records"}
                    and payload["identity"] == self.identity
                    and isinstance(payload["records"], dict)
                ):
                    self.own_records = payload["records"]
            except (OSError, ValueError):
                pass

        if self._shared_checkpoint:
            expected_ns = {k: v for k, v in file_ns.items() if k != "checkpoint"}
            matched = []
            for candidate in prep_dir.glob("*.json"):
                if candidate == self.own_json_path or not candidate.is_file():
                    continue
                stem = candidate.stem
                if len(stem) != 64 or any(c not in "0123456789abcdef" for c in stem):
                    continue
                try:
                    mtime = candidate.stat().st_mtime_ns
                    payload = json.loads(candidate.read_text())
                except (OSError, ValueError):
                    continue
                if not isinstance(payload, dict) or set(payload) != {"identity", "records"}:
                    continue
                sib_id = payload["identity"]
                sib_records = payload["records"]
                if not isinstance(sib_id, dict) or not isinstance(sib_records, dict):
                    continue
                if any(
                    sib_id.get(field) != self.identity.get(field)
                    for field in (
                        "schema_version",
                        "tuning_cache_version",
                        "measurement",
                        "compute_capability",
                        "sm_count",
                    )
                ):
                    continue
                sib_ns = sib_id.get("namespace")
                if not isinstance(sib_ns, dict) or "checkpoint" not in sib_ns:
                    continue
                if {k: v for k, v in sib_ns.items() if k != "checkpoint"} != expected_ns:
                    continue
                matched.append((mtime, stem, candidate, sib_records))
            matched.sort(key=lambda item: (item[0], item[1]))
            for _, _, candidate, sib_records in matched:
                self.donor_json_paths.append(candidate)
                for key, record in sib_records.items():
                    if key not in self.own_records:
                        self.donor_records[key] = record
            for _, _, candidate, _ in reversed(matched):
                prog = candidate.with_suffix(".progress.sqlite3")
                if prog.is_file() and prog != self.own_progress_path:
                    self.donor_progress_paths.append(prog)

        self.records = {**self.donor_records, **self.own_records}

        if self.own_progress_path.is_file():
            self._own_conn = self._open_ro(self.own_progress_path)
        for donor_path in self.donor_progress_paths:
            conn = self._open_ro(donor_path)
            if conn is not None:
                self._donor_conns.append(conn)
                self._check_unbackfilled(donor_path, conn)

    def _open_ro(self, path: Path) -> sqlite3.Connection | None:
        wal = path.with_name(path.name + "-wal")
        shm = path.with_name(path.name + "-shm")
        target = path
        if wal.is_file():
            # Copy WAL triplet into a private temp dir so opening never touches source cache.
            if self._temp_dir is None:
                self._temp_dir = tempfile.TemporaryDirectory(prefix="p5-forecast-ro-")
            dst = Path(self._temp_dir.name) / f"{len(self._connections)}_{path.name}"
            shutil.copy2(path, dst)
            shutil.copy2(wal, dst.with_name(dst.name + "-wal"))
            if shm.is_file():
                shutil.copy2(shm, dst.with_name(dst.name + "-shm"))
            target = dst
        try:
            uri = target.as_uri() + ("?mode=ro" if wal.is_file() else "?mode=ro&immutable=1")
            conn = sqlite3.connect(uri, uri=True, timeout=5, isolation_level=None)
            self._connections.append(conn)
            return conn
        except sqlite3.Error:
            return None

    def _check_unbackfilled(self, path: Path, conn: sqlite3.Connection) -> None:
        try:
            ledger_cnt = conn.execute("SELECT COUNT(*) FROM ledger_v1").fetchone()[0]
        except sqlite3.Error:
            return
        try:
            restore_cnt = conn.execute("SELECT COUNT(*) FROM restore_v1").fetchone()[0]
        except sqlite3.Error:
            restore_cnt = 0
        if ledger_cnt > 0 and restore_cnt == 0:
            self.unbackfilled_donors.append(
                {"database": path.name, "ledger_rows": int(ledger_cnt), "restore_rows": int(restore_cnt)}
            )

    def close(self) -> None:
        for conn in self._connections:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        self._connections.clear()
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def get_selection(self, key: str) -> dict | None:
        return self.records.get(key)

    def load_discovery(self, key: str | None) -> dict | None:
        if key is None:
            return None
        if key in self._synthetic_discoveries:
            return self._synthetic_discoveries[key]
        for conn in ([self._own_conn] if self._own_conn is not None else []) + self._donor_conns:
            try:
                row = conn.execute("SELECT payload FROM discoveries_v1 WHERE key = ?", (key,)).fetchone()
                if row is not None:
                    return json.loads(row[0])
            except (sqlite3.Error, ValueError):
                continue
        return None

    def load_race_checkpoint(self, checkpoint_key: str) -> dict[int, float] | None:
        if self._own_conn is None:
            return None
        try:
            row = self._own_conn.execute(
                "SELECT payload FROM races_v1 WHERE key = ?", (checkpoint_key,)
            ).fetchone()
            if row is not None:
                payload = json.loads(row[0])
                return {int(k): float(v) for k, v in payload.get("measurements", ())}
        except (sqlite3.Error, ValueError):
            pass
        return None

    def restore_candidates(self, identity: str) -> dict[str, list[tuple[str, float | None, int]]]:
        if identity in self._synthetic_restore:
            return self._synthetic_restore[identity]
        result: dict[str, list[tuple[str, float | None, int]]] = {}
        seen: set[tuple[str, str]] = set()
        if self._own_conn is not None:
            try:
                for config, programs, latency, ledger_id in self._own_conn.execute(
                    "SELECT config, programs, latency_us, ledger_id FROM restore_v1 WHERE identity = ?",
                    (identity,),
                ):
                    result.setdefault(config, []).append((programs, latency, int(ledger_id)))
                    seen.add((config, programs))
            except sqlite3.Error:
                pass
        ceiling = 0
        for conn in self._donor_conns:
            try:
                rows = conn.execute(
                    "SELECT config, programs, latency_us, ledger_id FROM restore_v1 WHERE identity = ?",
                    (identity,),
                ).fetchall()
            except sqlite3.Error:
                continue
            if not rows:
                continue
            ids = [int(row[3]) for row in rows]
            floor = ceiling - (max(ids) + 1)
            ceiling = floor + min(ids)
            for config, programs, latency, ledger_id in rows:
                if (config, programs) in seen:
                    continue
                seen.add((config, programs))
                result.setdefault(config, []).append((programs, latency, floor + int(ledger_id)))
        return result

    def artifact_digests(self, programs) -> dict[str, str]:
        programs = list(programs)
        if not programs:
            return {}
        result: dict[str, str] = {}
        conns = ([self._own_conn] if self._own_conn is not None else []) + self._donor_conns
        missing = programs
        for conn in conns:
            if not missing:
                break
            found = {}
            for start in range(0, len(missing), 500):
                chunk = missing[start : start + 500]
                try:
                    found.update(
                        conn.execute(
                            "SELECT program, digest FROM artifacts_v1 WHERE program IN ("
                            + ",".join("?" * len(chunk))
                            + ")",
                            chunk,
                        ).fetchall()
                    )
                except sqlite3.Error:
                    break
            if found:
                result.update(found)
                missing = [p for p in missing if p not in result]
        return result


def _fast_coalesce_requests(requests):
    """Exact equivalent of `b12x.preparation.session._coalesce_requests`, memoizing `_declaration_key`."""
    from b12x.preparation.session import _declaration_key

    groups, keys, ranks_by_plan, decl_memo = {}, {}, {}, {}
    for request in requests:
        ranks = None if request.collective is None else request.collective.ranks
        plan = request.plan
        if plan in ranks_by_plan and ranks_by_plan[plan] != ranks:
            raise ValueError("requests for the same Plan must agree on collective ranks")
        ranks_by_plan[plan] = ranks
        pid = id(plan)
        dk = decl_memo.get(pid)
        if dk is None:
            dk = _declaration_key(plan)
            decl_memo[pid] = dk
        key = (
            dk,
            tuple(dict.fromkeys(keys[name] for name in request.dependencies)),
            ranks,
        )
        keys[request.name] = key
        groups.setdefault(key, []).append(request)
    return tuple(tuple(group) for group in groups.values())


def _program_identity_entries(catalog, payloads, programs_map) -> tuple[bytes, ...]:
    from b12x.preparation._cache import _json

    entries = []
    for assignment, config in catalog:
        payload = payloads[config]
        programs = programs_map[payload]
        entries.append(
            _json(
                (
                    assignment.to_dict(),
                    payload.to_dict(),
                    sorted((p.dialect, p.key) for p in programs),
                )
            ).encode()
        )
    return tuple(entries)


def _program_identity_from_catalog(catalog, payloads, programs_map, members=None) -> str:
    entries = _program_identity_entries(catalog, payloads, programs_map)
    checksum = hashlib.sha256()
    indices = range(len(entries)) if members is None else members
    for idx in indices:
        checksum.update(entries[idx])
    return checksum.hexdigest()


def forecast_p5_cache(
    argv: list[str],
    *,
    kernel_cache: Path | None = None,
    hub_cache: Path | None = None,
    compare_baseline: dict | None = None,
    export_baseline_path: Path | None = None,
    model_dict: dict | None = None,
    allow_missing_config: bool = False,
    default_gpus: int = 4,
    capability: tuple[int, int] | None = None,
    sm_count: int | None = None,
    workers: int | None = None,
    dump_obligations: tuple[str, ...] = (),
) -> dict:
    """Collect all P5 obligations off-card and report exact cached/restored/re-measure counts."""
    from b12x._lib.compile_pool import CompilePool
    from b12x.preparation._cache import digest
    from b12x.preparation._collective import (
        COLLECTIVE_MEASUREMENT,
        _CollectiveCalibration,
        _hardware,
        calibration_order,
        tuning_bucket,
    )
    from b12x.preparation._discovery import discovery_key, discovery_record, restore_discovery
    from b12x.preparation._efficiency import AutotuneEffort
    from b12x.preparation._ledger import measurement_protocol
    from b12x.preparation._restore import (
        config_identity,
        match_latency,
        program_digests,
        program_list,
        restore_identity,
    )
    from b12x.preparation.session import _Obligation, _declaration_key, _expand_requests
    from b12x.preparation.types import FrozenMapping, Selection

    t0 = time.perf_counter()
    if kernel_cache is None and compare_baseline is None:
        kernel_cache = _kernel_cache_from_toml(_extract_config_path(argv))

    det_cc, det_sm = detect_cache_silicon(kernel_cache)
    eff_cc = capability or det_cc or (12, 0)
    eff_sm = sm_count or det_sm or DEFAULT_SM_COUNT

    session, cfg, command, detected = collect_p5_session(
        argv,
        model_dict=model_dict,
        hub_cache=hub_cache,
        allow_missing_config=allow_missing_config,
        default_gpus=default_gpus,
        capability=eff_cc,
        sm_count=eff_sm,
    )
    t_collect = time.perf_counter()

    reqs = tuple(session._recorded_requests.values())
    expanded, _ = _expand_requests(reqs)
    groups = _fast_coalesce_requests(expanded)
    t_coalesce = time.perf_counter()

    raw_version = int(os.environ.get("B12X_TUNING_CACHE_VERSION", "1"))
    cache = ReadOnlyCacheView(
        kernel_cache,
        namespace=session.namespace.to_dict(),
        capability=eff_cc,
        sm_count=eff_sm,
        cache_policy=session.cache_policy,
        tuning_cache_version=raw_version,
        synthetic_baseline=compare_baseline,
    )

    try:
        # Step 1: Configure every obligation and enumerate candidate spaces.
        obligations: list[_Obligation] = []
        enum_cache: dict = {}
        fixed_count = 0
        override_count = 0
        default_count = 0
        tunable_obligations: list[_Obligation] = []
        selections: dict[str, tuple[Selection, object]] = {}

        for g in groups:
            req = next((item for item in g if item.benchmark_call is not None), g[0])
            req_tuple = (req, *(item for item in g if item is not req))
            plan = req.plan
            conf = plan.contract.configure(
                plan.query,
                device=detected.identity,
                override=plan.override,
                search=True,
            )
            ob = _Obligation(req, conf, requests=req_tuple)
            obligations.append(ob)
            if conf.pinned is not None:
                override_count += 1
                ob.selection = Selection(plan.component_id, conf.encoded_query, conf.pinned, "override", None)
            elif conf.space is not None and conf.space.autotune_effort is AutotuneEffort.OFF:
                default_count += 1
                ob.selection = Selection(plan.component_id, conf.encoded_query, conf.default, "default", None)
            else:
                dk = _declaration_key(plan)
                enumerated = enum_cache.get(dk)
                if enumerated is not None:
                    cands, payloads = enumerated
                    ob.candidates.extend(cands)
                    ob.payloads.update(payloads)
                else:
                    it = plan.contract.iterate(conf)
                    while not it.done:
                        try:
                            c = it.step()
                        except StopIteration:
                            break
                        if c is not None:
                            ob.candidates.append(c)
                    ob.payloads.update(it.payloads)
                    enum_cache[dk] = (tuple(ob.candidates), dict(it.payloads))
                ob.catalog = tuple(ob.candidates)
                ob.admitted = tuple(range(len(ob.catalog)))
                coordinate_admission = req.collective is not None and len(ob.catalog) > 1
                if len(ob.candidates) <= 1 and not coordinate_admission:
                    fixed_count += 1
                    assignment, config = ob.candidates[0]
                    ob.selection = Selection(
                        plan.component_id, conf.encoded_query, config, "fixed", assignment
                    )
                else:
                    tunable_obligations.append(ob)

            if ob.selection is not None:
                for item in ob.requests:
                    selections[item.name] = (ob.selection, plan.contract)

        t_configure = time.perf_counter()

        # Step 2: Program discovery for every tunable obligation.
        # Hit `discoveries_v1` first (microseconds), batching all misses into one offline CompilePool!
        described_by_decl: dict = {}
        discovery_hits = 0
        discovery_misses = 0
        pending_discovery: list[tuple[_Obligation, list, str | None]] = []

        for ob in tunable_obligations:
            plan = ob.request.plan
            dk = _declaration_key(plan)
            if dk in described_by_decl:
                ob.candidate_program_identity, ob.compiled, ob.programs, saved_jobs = described_by_decl[dk]
                ob.jobs.update(saved_jobs)
                continue
            candidates_meta = []
            for assignment, config in ob.catalog:
                payload = ob.payloads.get(config)
                if payload is None:
                    payload = plan.contract.config_payload(config)
                    ob.payloads[config] = payload
                jobs = tuple(plan._compile_jobs(config, detected))
                ob.jobs[payload] = jobs
                candidates_meta.append((assignment, payload, jobs))
            dkey = discovery_key(candidates_meta, detected)
            rec = cache.load_discovery(dkey)
            if rec is not None:
                discovery_hits += 1
                ob.candidate_program_identity, ob.compiled, ob.programs = restore_discovery(
                    candidates_meta, rec
                )
                described_by_decl[dk] = (ob.candidate_program_identity, ob.compiled, ob.programs, dict(ob.jobs))
            else:
                discovery_misses += 1
                pending_discovery.append((ob, candidates_meta, dkey))

        # Batch-describe all discovery misses in one offline CompilePool.
        pool_jobs_described = 0
        exported_discoveries: dict[str, dict] = {}
        n_workers = workers or min(8, max(1, os.cpu_count() or 4))
        if pending_discovery:
            pool = CompilePool(
                workers=n_workers,
                device_ordinal=detected.ordinal,
                compute_capability=eff_cc,
                device_uuid=detected.uuid,
                product_name=detected.identity.product_name,
                sm_count=eff_sm,
                max_shared_memory_per_block=detected.max_shared_memory_per_block,
                max_shared_memory_per_multiprocessor=detected.max_shared_memory_per_multiprocessor,
            )
            try:
                submitted = []
                for ob, candidates_meta, dkey in pending_discovery:
                    dk = _declaration_key(ob.request.plan)
                    if dk in described_by_decl:
                        submitted.append((ob, candidates_meta, dkey, None, None))
                        continue
                    jobs = []
                    spans = []
                    for _, payload, cjobs in candidates_meta:
                        spans.append((payload, len(cjobs)))
                        jobs.extend(cjobs)
                    pool_jobs_described += len(jobs)
                    keys = pool.describe(jobs) if jobs else ()
                    submitted.append((ob, candidates_meta, dkey, keys, spans))
                for ob, candidates_meta, dkey, keys, spans in submitted:
                    dk = _declaration_key(ob.request.plan)
                    if dk in described_by_decl:
                        ob.candidate_program_identity, ob.compiled, ob.programs, saved_jobs = described_by_decl[dk]
                        ob.jobs.update(saved_jobs)
                        continue
                    if keys:
                        while (descs := pool.descriptions(keys)) is None:
                            time.sleep(0.01)
                    else:
                        descs = ()
                    offset = 0
                    for payload, cnt in spans:
                        compiled = descs[offset : offset + cnt]
                        offset += cnt
                        ob.compiled[payload] = compiled
                        ob.programs[payload] = frozenset(p for item in compiled for p in item.programs)
                    ob.candidate_program_identity = _program_identity_from_catalog(
                        ob.catalog, ob.payloads, ob.programs
                    )
                    described_by_decl[dk] = (ob.candidate_program_identity, ob.compiled, ob.programs, dict(ob.jobs))
                    if dkey is not None and export_baseline_path is not None:
                        exported_discoveries[dkey] = discovery_record(
                            candidates_meta, ob.compiled, ob.candidate_program_identity
                        )
            finally:
                pool.close()

        # Step 2b: Collective obligations (`comm.pcie`) include per-rank member choice keys
        # whose query and compiled ProgramKeys vary by rank/device_index.  Resolve peer
        # ranks (`r != 0`) via `discoveries_v1` first, batching only unique miss jobs per rank.
        peer_prog_identity: dict[tuple[int, int], str] = {}
        pending_peer_by_rank: dict[int, list[tuple[_Obligation, list, str | None]]] = {}
        peer_unique_jobs: dict[int, list] = {}
        peer_unique_seen: dict[int, set[bytes]] = {}

        for ob in tunable_obligations:
            req_coll = ob.request.collective
            if req_coll is None:
                continue
            for r in req_coll.ranks:
                if r == 0:
                    peer_prog_identity[(id(ob), 0)] = ob.candidate_program_identity
                    continue
                dev_ord_r = int(cfg.devices[r]) if 0 <= r < len(cfg.devices) else int(r)
                detected_r = replace(detected, ordinal=dev_ord_r)
                candidates_meta_r = []
                for assignment, config in ob.catalog:
                    payload = ob.payloads[config]
                    cjobs_r = tuple(
                        _rewrite_collective_job_for_rank(j, r, dev_ord_r)
                        for j in ob.jobs.get(payload, ())
                    )
                    candidates_meta_r.append((assignment, payload, cjobs_r))
                dkey_r = discovery_key(candidates_meta_r, detected_r)
                rec_r = cache.load_discovery(dkey_r)
                if rec_r is not None:
                    discovery_hits += 1
                    pid_r, _, _ = restore_discovery(candidates_meta_r, rec_r)
                    peer_prog_identity[(id(ob), r)] = pid_r
                else:
                    discovery_misses += 1
                    pending_peer_by_rank.setdefault(r, []).append((ob, candidates_meta_r, dkey_r))
                    seen_set = peer_unique_seen.setdefault(r, set())
                    u_list = peer_unique_jobs.setdefault(r, [])
                    for _, _, cjobs_r in candidates_meta_r:
                        for j in cjobs_r:
                            jkey = pickle.dumps(j, protocol=5)
                            if jkey not in seen_set:
                                seen_set.add(jkey)
                                u_list.append(j)

        for r, peer_items in sorted(pending_peer_by_rank.items()):
            dev_ord_r = int(cfg.devices[r]) if 0 <= r < len(cfg.devices) else int(r)
            u_jobs = peer_unique_jobs.get(r, [])
            job_desc_map: dict[bytes, object] = {}
            if u_jobs:
                pool_r = CompilePool(
                    workers=min(4, n_workers),
                    device_ordinal=dev_ord_r,
                    compute_capability=eff_cc,
                    device_uuid=detected.uuid,
                    product_name=detected.identity.product_name,
                    sm_count=eff_sm,
                    max_shared_memory_per_block=detected.max_shared_memory_per_block,
                    max_shared_memory_per_multiprocessor=detected.max_shared_memory_per_multiprocessor,
                )
                try:
                    pool_jobs_described += len(u_jobs)
                    keys_r = pool_r.describe(u_jobs)
                    while (descs_r := pool_r.descriptions(keys_r)) is None:
                        time.sleep(0.01)
                    for jkey, desc in zip(keys_r, descs_r, strict=True):
                        job_desc_map[jkey] = desc
                finally:
                    pool_r.close()
            for ob, candidates_meta_r, dkey_r in peer_items:
                compiled_r = {}
                programs_r = {}
                for _, payload, cjobs_r in candidates_meta_r:
                    comp = tuple(job_desc_map[pickle.dumps(j, protocol=5)] for j in cjobs_r)
                    compiled_r[payload] = comp
                    programs_r[payload] = frozenset(p for item in comp for p in item.programs)
                pid_r = _program_identity_from_catalog(ob.catalog, ob.payloads, programs_r)
                peer_prog_identity[(id(ob), r)] = pid_r
                if dkey_r is not None and export_baseline_path is not None:
                    exported_discoveries[dkey_r] = discovery_record(candidates_meta_r, compiled_r, pid_r)

        t_discover = time.perf_counter()

        # Step 3: Evaluate local & collective obligations against ReadOnlyCacheView.
        # Assign collective calibration order identically to `_collective.py`.
        ordered_obligations = list(calibration_order(obligations))
        protocol = measurement_protocol(session)
        hardware = _hardware(detected)
        world_size = len(cfg.devices)

        def dep_selections(request):
            deps = []
            for name in request.dependencies:
                if name not in selections:
                    return None
                sel, contract = selections[name]
                deps.append(
                    {
                        "component": sel.component_id,
                        "query": sel.query.to_dict(),
                        "config": contract.config_payload(sel.config).to_dict(),
                        "semantic_version": contract.semantic_version,
                    }
                )
            return deps

        def local_choice_key(
            ob,
            *,
            members=None,
            query_override: dict | None = None,
            candidate_programs_override: str | None = None,
        ):
            req = ob.request
            conf = ob.configuration
            deps = dep_selections(req)
            if candidate_programs_override is not None:
                cand_prog = candidate_programs_override
            elif members is not None:
                if ob.identity_entries is None:
                    ob.identity_entries = _program_identity_entries(ob.catalog, ob.payloads, ob.programs)
                checksum = hashlib.sha256()
                for idx in members:
                    checksum.update(ob.identity_entries[idx])
                cand_prog = checksum.hexdigest()
            else:
                cand_prog = ob.candidate_program_identity
            if deps is None or cand_prog is None:
                return None, None
            contract = req.plan.contract
            ident = {
                "component": contract.component_id,
                "query_schema": contract.query_schema_version,
                "config_schema": contract.config_schema_version,
                "semantic_version": contract.semantic_version,
                "candidate_contract_version": contract.candidate_contract_version,
                "candidate_contract_fingerprint": contract.source_fingerprint,
                "query": conf.encoded_query.to_dict() if query_override is None else query_override,
                "invocation": req.plan.invocation.to_dict(),
                "pin": (
                    None
                    if conf.pinned is None
                    else contract.config_payload(conf.pinned).to_dict()
                ),
                "dependencies": deps,
                "candidate_programs": cand_prog,
                "measurement": {
                    "rounds": session.rounds,
                    "samples": session.samples,
                },
            }
            return digest(ident), deps

        artifact_memo: dict[str, str | None] = {}

        def digest_of(prog_key: str) -> str | None:
            if prog_key not in artifact_memo:
                found = cache.artifact_digests((prog_key,))
                artifact_memo[prog_key] = found.get(prog_key)
            return artifact_memo[prog_key]

        status_counts = Counter()
        cand_counts = Counter()
        comp_breakdown: dict[str, dict[str, int]] = {}
        remeasure_details: list[dict] = []
        baseline_selections: dict[str, dict] = {}
        baseline_restore: dict[str, dict[str, list]] = {}

        def bump_comp(cid: str, field: str, delta: int = 1) -> None:
            row = comp_breakdown.setdefault(
                cid,
                {
                    "tunable": 0,
                    "cached": 0,
                    "restored_full": 0,
                    "restored_partial": 0,
                    "remeasure": 0,
                    "total_candidates": 0,
                    "cached_candidates": 0,
                    "restored_candidates": 0,
                    "digest_pending_candidates": 0,
                    "remeasure_candidates": 0,
                },
            )
            row[field] += delta

        for ob in ordered_obligations:
            if ob.selection is not None:
                continue
            plan = ob.request.plan
            contract = plan.contract
            cid = plan.component_id
            n_cands = len(ob.catalog)
            bump_comp(cid, "tunable", 1)
            bump_comp(cid, "total_candidates", n_cands)

            lkey, deps = local_choice_key(ob)
            is_coll = ob.request.collective is not None
            record = None
            hit_kind = None
            key_used = lkey
            miss_reason = "selection_miss"

            if not is_coll:
                grid = None
                grid_choices = None
                ob.key = lkey
                ob.dependency_selections = deps
                ob.restore_identity = restore_identity(
                    kind="local",
                    component_id=cid,
                    query_schema_version=contract.query_schema_version,
                    config_schema_version=contract.config_schema_version,
                    semantic_version=contract.semantic_version,
                    query=ob.configuration.encoded_query.to_dict(),
                    invocation=plan.invocation.to_dict(),
                    pin=(
                        None
                        if ob.configuration.pinned is None
                        else contract.config_payload(ob.configuration.pinned).to_dict()
                    ),
                    dependencies=deps,
                    protocol=protocol,
                    members=None,
                )
                if lkey is not None:
                    record = cache.get_selection(lkey)
                    if record is not None:
                        hit_kind = "exact"
                if record is None and len(ob.catalog) > 1:
                    # Match `b12x.preparation.session._fitting_record`: probe tighter
                    # scratch-limit candidate subsets (widest first) so choices cached
                    # under a live GPU scratch cap (e.g. `engram.projection` split_k=16)
                    # resolve identically to runtime P5.
                    try:
                        scratch = tuple(
                            session._candidate_requirement(
                                ob.memory_requests, cfg_cand, every_binding=True
                            ).scratch_nbytes
                            for _, cfg_cand in ob.catalog
                        )
                    except Exception:
                        scratch = None
                    if scratch is not None and len(set(scratch)) > 1:
                        for bound in sorted(set(scratch), reverse=True):
                            members = tuple(
                                idx for idx, nbytes in enumerate(scratch) if nbytes <= bound
                            )
                            if members == ob.admitted:
                                continue
                            alt_key, _ = local_choice_key(ob, members=members)
                            if alt_key is None:
                                continue
                            alt_rec = cache.get_selection(alt_key)
                            if alt_rec is not None:
                                record = alt_rec
                                hit_kind = "fitting_scratch_bound"
                                key_used = alt_key
                                break
            else:
                req_coll = ob.request.collective
                ranks = tuple(req_coll.ranks)
                bucket = tuning_bucket(ob)
                grid = ob.collective_calibration or (_CollectiveCalibration("full") if bucket is not None else None)
                grid_choices = None
                ob.dependency_selections = deps
                restore_members = {
                    "measurement": COLLECTIVE_MEASUREMENT,
                    "ranks": list(ranks),
                    "devices": [detected.uuid] * len(ranks),
                }
                ob.restore_identity = restore_identity(
                    kind="collective",
                    component_id=cid,
                    query_schema_version=contract.query_schema_version,
                    config_schema_version=contract.config_schema_version,
                    semantic_version=contract.semantic_version,
                    query=ob.configuration.encoded_query.to_dict(),
                    invocation=plan.invocation.to_dict(),
                    pin=(
                        None
                        if ob.configuration.pinned is None
                        else contract.config_payload(ob.configuration.pinned).to_dict()
                    ),
                    dependencies=deps,
                    protocol=protocol,
                    members=restore_members,
                )
                base_query_dict = ob.configuration.encoded_query.to_dict()
                member_entries = []
                for r in ranks:
                    if r == 0:
                        lkey_r = lkey
                    else:
                        dev_ord_r = int(cfg.devices[r]) if 0 <= r < len(cfg.devices) else int(r)
                        q_r = _rewrite_collective_query_for_rank(base_query_dict, r, dev_ord_r)
                        pid_r = peer_prog_identity.get((id(ob), r), ob.candidate_program_identity)
                        lkey_r, _ = local_choice_key(
                            ob,
                            query_override=q_r,
                            candidate_programs_override=pid_r,
                        )
                    member_entries.append((hardware, lkey_r))
                base_identity = {
                    "measurement": COLLECTIVE_MEASUREMENT,
                    "repetitions": {"reduction_token_target": 100, "default": 1},
                    "rounds": session.rounds,
                    "samples": session.samples,
                    "members": tuple(member_entries),
                    "ranks": ranks,
                    "cache_policy": session.cache_policy,
                }
                full_key = shape_key = completed_key = None
                parent_ready = True
                if bucket is not None:
                    bucket_payload = {
                        "identity": bucket.identity.to_dict(),
                        "size_bytes": bucket.size_bytes,
                        "parameters": bucket.identity["parameters"],
                        "limit": bucket.limit,
                        "grid": {
                            "upper_bytes": bucket.grid.upper_bytes,
                            "band": bucket.grid.band,
                        },
                    }
                    base_identity["collective_bucket"] = (2, bucket_payload)
                    base_identity["bucket_calibration"] = None
                    full_key = digest({**base_identity, "collective_grid": (1, "full", ())})
                    shape_key = digest({**base_identity, "collective_grid": (2, "shape")})
                    grid_parents = []
                    for parent in grid.parents:
                        bchoices = (parent.coverage or {}).get("bucket_choices")
                        if parent.key is None or not bchoices:
                            parent_ready = False
                            break
                        grid_parents.append(
                            (parent.key, tuple(dict(c) for c in bchoices))
                        )
                    if parent_ready:
                        completed_key = digest(
                            {**base_identity, "collective_grid": (1, grid.role, tuple(grid_parents))}
                        )
                        if grid.role == "refined":
                            grid_choices = {
                                FrozenMapping(choice)
                                for _, choices in grid_parents
                                for choice in choices
                            }
                        elif grid.role == "reused" and grid_parents:
                            grid_choices = (FrozenMapping(grid_parents[0][1][0]),)
                    else:
                        miss_reason = "collective_parent_miss"
                else:
                    completed_key = digest(base_identity)

                probe_order = []
                if completed_key is not None:
                    probe_order.append(("exact", completed_key))
                if bucket is not None:
                    if grid.role != "full" and full_key is not None:
                        probe_order.append(("full_dominates", full_key))
                    if grid.role == "full" and shape_key is not None:
                        probe_order.append(("shape_alias", shape_key))
                for kind_name, pkey in probe_order:
                    cand_rec = cache.get_selection(pkey)
                    if cand_rec is not None:
                        record = cand_rec
                        hit_kind = kind_name
                        key_used = pkey
                        break
                ob.key = completed_key or full_key

            # Export synthetic baseline snapshot if requested (assumes every obligation completes & records all candidates).
            if export_baseline_path is not None:
                default_cfg = ob.configuration.default
                default_assignment = ob.catalog[0][0]
                for a, c in ob.catalog:
                    if c == default_cfg:
                        default_assignment = a
                        break
                save_cov = {"measured_count": n_cands}
                if is_coll and tuning_bucket(ob) is not None:
                    save_cov["bucket_choices"] = [default_assignment.to_dict()]
                syn_rec = {
                    "assignment": default_assignment.to_dict(),
                    "config": contract.config_payload(default_cfg).to_dict(),
                    "coverage": save_cov,
                    "programs": [],
                }
                if not is_coll and lkey is not None:
                    baseline_selections[lkey] = syn_rec
                elif is_coll:
                    for k in (ob.key, completed_key, full_key, shape_key):
                        if k is not None:
                            baseline_selections[k] = syn_rec
                if ob.restore_identity is not None:
                    rtab = baseline_restore.setdefault(ob.restore_identity, {})
                    for idx, (_, cfg_cand) in enumerate(ob.catalog):
                        pl = ob.payloads[cfg_cand]
                        plist = program_list(
                            [(p.dialect, p.key) for p in ob.programs.get(pl, ())]
                        )
                        if plist is not None:
                            rtab.setdefault(config_identity(pl.to_dict()), []).append(
                                [plist, float(100.0 + idx), idx + 1]
                            )

            if record is not None:
                assignment = FrozenMapping(record["assignment"])
                try:
                    config = contract._lower(ob.configuration.query, ob.configuration.device, assignment)
                except Exception:
                    config = ob.configuration.default
                ob.selection = Selection(cid, ob.configuration.encoded_query, config, "cached", assignment)
                ob.coverage = dict(record.get("coverage") or {})
                status_counts["cached"] += 1
                cand_counts["cached"] += n_cands
                bump_comp(cid, "cached", 1)
                bump_comp(cid, "cached_candidates", n_cands)
            else:
                # Collective `reused` grid members reuse their parent calibration
                # winner with `measured_count=0` (zero GPU timing!).
                if is_coll and grid is not None and grid.role == "reused":
                    n_restored = 0
                    n_grid_pruned = n_cands
                    n_digest_pending = 0
                    n_remeasure = 0
                    ob_status = "restored_full"
                    miss_reason = "collective_grid_reused"
                else:
                    # Miss in SelectionCache -> check races_v1 checkpoint + restore_v1!
                    # For collective `refined` members, only the parent shortlist is raced.
                    active_indices = list(range(len(ob.catalog)))
                    if is_coll and grid is not None and grid.role == "refined" and grid_choices:
                        shortlist = [
                            idx
                            for idx, (assign, _) in enumerate(ob.catalog)
                            if assign in grid_choices
                        ]
                        if shortlist:
                            active_indices = shortlist
                    active_set = set(active_indices)
                    n_grid_pruned = n_cands - len(active_indices)
                    restored_idx: set[int] = set()
                    digest_pending_idx: set[int] = set()

                    # Check partial race checkpoint on rank 0 shard.
                    if not is_coll and ob.key is not None:
                        ckpt_key = digest(
                            {
                                "race": ob.key,
                                "shard_index": 0,
                                "shard_count": world_size,
                                "rounds": session.rounds,
                                "samples": session.samples,
                            }
                        )
                        ckpt = cache.load_race_checkpoint(ckpt_key)
                        if ckpt:
                            restored_idx.update(k for k in ckpt.keys() if k in active_set)

                    table = (
                        cache.restore_candidates(ob.restore_identity)
                        if ob.restore_identity is not None
                        else {}
                    )
                    if table:
                        pd_memo: dict[str, tuple | None] = {}

                        def prog_digest(plist_str):
                            if plist_str not in pd_memo:
                                pd_memo[plist_str] = program_digests(plist_str, digest_of)
                            return pd_memo[plist_str]

                        for idx in active_indices:
                            if idx in restored_idx:
                                continue
                            _, cfg_cand = ob.catalog[idx]
                            pl = ob.payloads[cfg_cand]
                            rows = table.get(config_identity(pl.to_dict()))
                            if not rows:
                                continue
                            progs = ob.programs.get(pl, frozenset())
                            plist = program_list([(p.dialect, p.key) for p in progs])
                            if plist is None:
                                continue
                            lat = match_latency(rows, plist, prog_digest)
                            if lat is not None:
                                restored_idx.add(idx)
                            elif (
                                any(r_lat is not None for _, r_lat, _ in rows)
                                and any(p.dialect == "cute" for p in progs)
                            ):
                                digest_pending_idx.add(idx)

                    n_restored = len(restored_idx)
                    n_digest_pending = len(digest_pending_idx)
                    n_remeasure = len(active_indices) - len(restored_idx) - n_digest_pending

                    if n_remeasure == 0 and n_digest_pending == 0 and len(active_indices) > 0:
                        ob_status = "restored_full"
                    elif n_restored > 0 or n_digest_pending > 0:
                        ob_status = "restored_partial"
                    else:
                        ob_status = "remeasure"

                status_counts[ob_status] += 1
                cand_counts["restored"] += n_restored
                cand_counts["grid_pruned"] += n_grid_pruned
                cand_counts["digest_pending"] += n_digest_pending
                cand_counts["remeasure"] += n_remeasure
                bump_comp(cid, ob_status, 1)
                bump_comp(cid, "restored_candidates", n_restored)
                bump_comp(cid, "digest_pending_candidates", n_digest_pending)
                bump_comp(cid, "remeasure_candidates", n_remeasure)

                # Pick default selection so dependent obligations still evaluate cleanly.
                default_cfg = ob.configuration.default
                default_assignment = ob.catalog[0][0]
                for a, c in ob.catalog:
                    if c == default_cfg:
                        default_assignment = a
                        break
                ob.selection = Selection(cid, ob.configuration.encoded_query, default_cfg, "forecast_miss", default_assignment)
                if is_coll and tuning_bucket(ob) is not None and export_baseline_path is not None:
                    ob.coverage = {"bucket_choices": [default_assignment.to_dict()]}

                remeasure_details.append(
                    {
                        "name": ob.request.name,
                        "component": cid,
                        "collective": is_coll,
                        "status": ob_status,
                        "reason": (
                            "restore_hit"
                            if ob_status == "restored_full"
                            else "restore_partial"
                            if ob_status == "restored_partial"
                            else miss_reason
                        ),
                        "candidates": n_cands,
                        "restored_candidates": n_restored,
                        "digest_pending_candidates": n_digest_pending,
                        "remeasure_candidates": n_remeasure,
                        "query": ob.configuration.encoded_query.to_dict(),
                    }
                )

            for item in ob.requests:
                selections[item.name] = (ob.selection, contract)

        if export_baseline_path is not None:
            export_baseline_path.parent.mkdir(parents=True, exist_ok=True)
            export_baseline_path.write_text(
                json.dumps(
                    {
                        "argv": argv,
                        "capability": list(eff_cc),
                        "sm_count": eff_sm,
                        "cache_stem": cache.cache_stem,
                        "selection_records": baseline_selections,
                        "restore_table": baseline_restore,
                        "discoveries": exported_discoveries,
                    }
                )
            )

        t_eval = time.perf_counter()

        total_tunable = len(tunable_obligations)
        cached_ob = status_counts["cached"]
        restored_full_ob = status_counts["restored_full"]
        restored_partial_ob = status_counts["restored_partial"]
        remeasure_ob = status_counts["remeasure"]
        # Obligations requiring at least one GPU measurement (assuming digest_pending may or may not resolve):
        obligations_needing_measurement = restored_partial_ob + remeasure_ob
        obligations_zero_measurement = cached_ob + restored_full_ob
        reuse_pct = (100.0 * obligations_zero_measurement / total_tunable) if total_tunable else 100.0

        total_tunable_cands = (
            cand_counts["cached"]
            + cand_counts["restored"]
            + cand_counts["grid_pruned"]
            + cand_counts["digest_pending"]
            + cand_counts["remeasure"]
        )
        cand_reuse_pct = (
            100.0 * (cand_counts["cached"] + cand_counts["restored"] + cand_counts["grid_pruned"]) / total_tunable_cands
            if total_tunable_cands
            else 100.0
        )

        # Calibrated [MODELED] P5 wall-time estimate on 4x RTX PRO 6000:
        # Export 1f measured baseline: 1,232 cached + 15 measured (~500 cands) took 310.8s (157s b12x + 154s overhead/compile).
        # Local races are sharded across world_size ranks; collective races run across all ranks.
        local_remeas_cands = sum(
            d["remeasure_candidates"] + d["digest_pending_candidates"]
            for d in remeasure_details
            if not d["collective"]
        )
        coll_remeas_cands = sum(
            d["remeasure_candidates"] + d["digest_pending_candidates"]
            for d in remeasure_details
            if d["collective"]
        )
        est_p5_seconds = round(
            180.0
            + (local_remeas_cands / max(1, world_size)) * 0.45
            + coll_remeas_cands * 0.25,
            1,
        )

        dumped_obligations = {}
        for ob in obligations:
            names = sorted(item.name for item in ob.requests)
            matched = [name for name in dump_obligations if name in names]
            if not matched:
                continue
            plan = ob.request.plan
            candidates_out = []
            for idx, (assignment, cfg_cand) in enumerate(ob.catalog or ()):
                pl = ob.payloads.get(cfg_cand)
                if pl is None:
                    pl = plan.contract.config_payload(cfg_cand)
                progs = ob.programs.get(pl, frozenset())
                plist = program_list([(p.dialect, p.key) for p in progs])
                candidates_out.append({
                    "index": idx,
                    "assignment": dict(assignment) if assignment is not None else None,
                    "config": pl.to_dict(),
                    "programs": json.loads(plist) if plist is not None else [],
                })
            entry = {
                "requests": names,
                "component": plan.component_id,
                "key": getattr(ob, "key", None),
                "selection": None if ob.selection is None else ob.selection.source,
                "query": plan.query.to_dict() if hasattr(plan.query, "to_dict") else plan.query,
                "candidates": candidates_out,
            }
            for name in matched:
                dumped_obligations[name] = entry

        return {
            "ok": True,
            "command": command,
            "mode": "dp-ep" if cfg.dp_ep else "tp",
            "world_size": world_size,
            "slots_per_rank": cfg.request_capacity,
            "fleet_concurrency": cfg.request_capacity * world_size if cfg.dp_ep else cfg.request_capacity,
            "silicon": {
                "compute_capability": list(eff_cc),
                "sm_count": eff_sm,
                "source": (
                    "cli"
                    if capability is not None or sm_count is not None
                    else "kernel_cache"
                    if det_cc is not None
                    else "default_gb202"
                ),
            },
            "kernel_cache": {
                "path": str(kernel_cache) if kernel_cache is not None else None,
                "compare_baseline": compare_baseline is not None,
                "cache_stem": cache.cache_stem,
                "own_json_exists": bool(cache.own_json_path and cache.own_json_path.is_file()),
                "own_records": len(cache.own_records),
                "donor_json_count": len(cache.donor_json_paths),
                "donor_records": len(cache.donor_records),
                "own_progress_exists": bool(cache.own_progress_path and cache.own_progress_path.is_file()),
                "donor_progress_count": len(cache.donor_progress_paths),
            },
            "obligations": {
                "raw_requests": len(reqs),
                "expanded_requests": len(expanded),
                "total": len(obligations),
                "fixed_single_candidate": fixed_count,
                "pinned_override": override_count,
                "default_off": default_count,
                "tunable": total_tunable,
                "cached": cached_ob,
                "restored_full": restored_full_ob,
                "restored_partial": restored_partial_ob,
                "remeasure_cold": remeasure_ob,
                "zero_measurement": obligations_zero_measurement,
                "will_measure": obligations_needing_measurement,
                "reuse_pct": round(reuse_pct, 2),
            },
            "candidates": {
                "total_tunable": total_tunable_cands,
                "cached": cand_counts["cached"],
                "restored": cand_counts["restored"],
                "grid_pruned": cand_counts["grid_pruned"],
                "digest_pending": cand_counts["digest_pending"],
                "remeasure": cand_counts["remeasure"],
                "local_remeasure_plus_pending": local_remeas_cands,
                "collective_remeasure_plus_pending": coll_remeas_cands,
                "reuse_pct": round(cand_reuse_pct, 2),
            },
            "discovery": {
                "cache_hits": discovery_hits,
                "cache_misses": discovery_misses,
                "pool_jobs_described": pool_jobs_described,
            },
            "modeled_p5": {
                "note": "heuristic estimate on 4x RTX PRO 6000 (180s base + sharded local/collective candidate cost)",
                "estimated_p5_seconds": est_p5_seconds,
                "estimated_p5_card_hours": round(est_p5_seconds * world_size / 3600.0, 3),
            },
            "by_component": dict(
                sorted(
                    comp_breakdown.items(),
                    key=lambda kv: -(kv[1]["remeasure_candidates"] + kv[1]["digest_pending_candidates"]),
                )
            ),
            "diagnostics": {
                "unbackfilled_donors": cache.unbackfilled_donors,
            },
            "remeasure_obligations": remeasure_details,
            "dumped_obligations": dumped_obligations,
            "timings_seconds": {
                "collect": round(t_collect - t0, 2),
                "coalesce": round(t_coalesce - t_collect, 2),
                "configure": round(t_configure - t_coalesce, 2),
                "discover": round(t_discover - t_configure, 2),
                "evaluate": round(t_eval - t_discover, 2),
                "total": round(t_eval - t0, 2),
            },
        }
    finally:
        cache.close()


def format_human_summary(report: dict) -> str:
    ob = report["obligations"]
    ca = report["candidates"]
    kc = report["kernel_cache"]
    mp = report["modeled_p5"]
    lines = [
        f"P5 Cache Forecast ({report['command']} · {report['mode']} · {report['slots_per_rank']}/rank · C{report['fleet_concurrency']}):",
        f"  Silicon: SM{report['silicon']['compute_capability'][0]}{report['silicon']['compute_capability'][1]} "
        f"({report['silicon']['sm_count']} SMs, source={report['silicon']['source']})",
        f"  Cache:   stem={kc['cache_stem'][:16]}… own_records={kc['own_records']} "
        f"donor_files={kc['donor_json_count']} donor_records={kc['donor_records']}",
        f"  Obligations ({ob['total']} total; {ob['tunable']} tunable, {ob['fixed_single_candidate']} single-cand):",
        f"    cached (0 GPU meas):       {ob['cached']:5d}",
        f"    restored full (0 GPU):     {ob['restored_full']:5d}",
        f"    restored partial:          {ob['restored_partial']:5d}",
        f"    re-measure (cold):         {ob['remeasure_cold']:5d}",
        f"    => zero-meas={ob['zero_measurement']}/{ob['tunable']} ({ob['reuse_pct']:.1f}%), "
        f"will_measure={ob['will_measure']}/{ob['tunable']}",
        f"  Candidates ({ca['total_tunable']} tunable): "
        f"cached={ca['cached']} restored={ca['restored']} "
        f"digest_pending={ca['digest_pending']} remeasure={ca['remeasure']} ({ca['reuse_pct']:.1f}% reused)",
        f"  Modeled P5: ~{mp['estimated_p5_seconds']:.0f}s ({mp['estimated_p5_card_hours']:.2f} card-hours)",
    ]
    unback = report.get("diagnostics", {}).get("unbackfilled_donors") or []
    if unback:
        lines.append(f"  WARNING: {len(unback)} unbackfilled donor DB(s) (ledger_v1 > 0, restore_v1 == 0): {unback}")
    hot = [
        (cid, row)
        for cid, row in report.get("by_component", {}).items()
        if row["remeasure"] > 0 or row["restored_partial"] > 0 or row["restored_full"] > 0
    ]
    if hot:
        lines.append("  Non-cached components:")
        for cid, row in hot:
            lines.append(
                f"    {cid:38s} cached={row['cached']:3d} rest_full={row['restored_full']:3d} "
                f"rest_part={row['restored_partial']:3d} cold={row['remeasure']:3d} "
                f"(cands: rest={row['restored_candidates']} pend={row['digest_pending_candidates']} "
                f"remeas={row['remeasure_candidates']})"
            )
    return "\n".join(lines)


def main(cli_argv: list[str] | None = None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--argv", required=True, type=Path, help="JSON file holding the ignition export or debug-serve argv")
    parser.add_argument("--kernel-cache", type=Path, default=None, help="kernel_cache directory to inspect read-only")
    parser.add_argument("--hub-cache", type=Path, default=None, help="optional offline HF hub_cache to resolve checkpoint config/vision metadata")
    parser.add_argument("--model-config", type=Path, default=None, help="optional checkpoint config.json override")
    parser.add_argument(
        "--allow-missing-config",
        action="store_true",
        help="drop --config from argv if the referenced TOML does not exist on this host",
    )
    parser.add_argument("--default-gpus", type=int, default=4, help="fallback GPU count when argv omits --gpus")
    parser.add_argument("--capability", default=None, help="override compute capability major.minor (e.g. 12.0)")
    parser.add_argument("--sm-count", type=int, default=None, help="override SM count (default: auto from cache or 188)")
    parser.add_argument("--workers", type=int, default=None, help="offline CompilePool worker count for discovery misses")
    parser.add_argument("--export-baseline", type=Path, default=None, help="write synthetic baseline snapshot JSON for offline diffs")
    parser.add_argument("--compare-baseline", type=Path, default=None, help="evaluate against a baseline snapshot JSON instead of a live cache dir")
    parser.add_argument("--max-remeasure-obligations", type=int, default=None, help="fail (exit 2) if will_measure exceeds N")
    parser.add_argument("--min-reuse-pct", type=float, default=None, help="fail (exit 2) if obligation reuse_pct is below PCT")
    parser.add_argument("--summary-only", action="store_true", help="omit per-obligation remeasure_obligations list from JSON output")
    parser.add_argument(
        "--dump-obligation",
        action="append",
        default=[],
        metavar="REQUEST",
        help="add the full candidate catalog (index, assignment, config, sorted programs) of the obligation "
        "serving REQUEST to dumped_obligations; repeatable",
    )
    args = parser.parse_args(cli_argv)

    capability = None
    if args.capability is not None:
        major_s, _, minor_s = args.capability.partition(".")
        capability = (int(major_s), int(minor_s or "0"))

    try:
        target_argv = json.loads(args.argv.read_text())
        model_dict = json.loads(args.model_config.read_text()) if args.model_config is not None else None
        baseline = json.loads(args.compare_baseline.read_text()) if args.compare_baseline is not None else None
        report = forecast_p5_cache(
            target_argv,
            kernel_cache=args.kernel_cache,
            hub_cache=args.hub_cache,
            compare_baseline=baseline,
            export_baseline_path=args.export_baseline,
            model_dict=model_dict,
            allow_missing_config=args.allow_missing_config,
            default_gpus=args.default_gpus,
            capability=capability,
            sm_count=args.sm_count,
            workers=args.workers,
            dump_obligations=tuple(args.dump_obligation),
        )
        gate_failures: list[str] = []
        if (
            args.max_remeasure_obligations is not None
            and report["obligations"]["will_measure"] > args.max_remeasure_obligations
        ):
            gate_failures.append(
                f"will_measure={report['obligations']['will_measure']} exceeds "
                f"--max-remeasure-obligations={args.max_remeasure_obligations}"
            )
        if (
            args.min_reuse_pct is not None
            and report["obligations"]["reuse_pct"] < args.min_reuse_pct
        ):
            gate_failures.append(
                f"reuse_pct={report['obligations']['reuse_pct']}% below --min-reuse-pct={args.min_reuse_pct}%"
            )
        if gate_failures:
            report["ok"] = False
            report["gate_failures"] = gate_failures
        print(format_human_summary(report), file=sys.stderr)
        if args.summary_only:
            report = {k: v for k, v in report.items() if k != "remeasure_obligations"}
        print(json.dumps(report))
        return 0 if report["ok"] else 2
    except Exception as exc:
        err_payload = {
            "ok": False,
            "error_type": type(exc).__name__,
            "message": str(exc),
            "traceback_tail": traceback.format_exc()[-1600:],
        }
        print(json.dumps(err_payload))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
