#!/usr/bin/env python3
"""Off-card CPU Dynamo fullgraph forward-trace sweep ("Compile model forwards" pre-merge gate).

Exercises the exact TorchDynamo fullgraph frontend (`torch.compile(..., fullgraph=True,
dynamic=False)`) that `ignition.preparation.aot` runs during `Compile model forwards`,
entirely on CPU (`CUDA_VISIBLE_DEVICES=""`, zero GPU context, zero Inductor codegen,
zero kernel launches).

How it works:
  1. Drives `bootstrap.prepare_rank` off-card using `p5_cache_forecast.py`'s meta-as-CUDA
     harness (`_MetaAsCuda` tensors, synthetic weights/tables/pool, mocked CUDA queries).
  2. Stubs `session.tune(...)` to install default/pinned lightweight `PreparedState`
     records on declared `b12x` plans and finalize non-GPU arena/component bindings
     without compiling GPU binaries, then intercepts `capture_forwards(forwards, signatures)`
     to recover the exact serving forward catalog and `compile_kinds`.
  3. Partitions `forwards` into plain forwards and deduplicated `CompiledStage` templates
     (mirroring `ignition.preparation.aot.ForwardCache._collect_stage_templates`), and
     serializes each unit through `ignition.preparation.forward_metadata` (`_MetaAsCuda`
     tensors are converted to `FakeTensor`s preserving exact shape, stride, `storage_offset`,
     dtype, device, and storage sharing; process-local CUDA/IPC objects become `_Unavailable`).
  4. Traces every unit in isolated offline worker processes under `torch.compile(...,
     backend=_noop_backend, fullgraph=True, dynamic=False)` with `ignition`'s exact
     `unbacked_sources` patch. `_noop_backend` records the traced FX graph and `wrap_triton`
     hops and returns a no-op callable so no kernel executes and CUDA is never initialized.

Catches `torch._dynamo.exc.Unsupported` (such as `Tensor.storage_offset()` in
`PreparedAttention.commit`, c140030), missing `register_fake` stubs, `_Unavailable`
process-local runtime reads, and graph breaks before spending GPU hours.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
import io
import json
import multiprocessing
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

KIT_DIR = Path(__file__).resolve().parent

AOT_UNBACKED_SOURCES = r".*\.(?:[A-Za-z0-9_]*handle|launch_order|(?:plans|quantizers)\[\d+\])$"
DEFAULT_COMPILE_KINDS = (
    "prefill",
    "terminal_prefill",
    "scored_prefill",
    "decode",
    "resume",
    "speculative",
    "vision",
)


@dataclass(frozen=True)
class TraceUnit:
    """One plain forward or deduplicated stage template scheduled for Dynamo tracing."""

    unit_key: str
    kind: str  # "forward" or "stage"
    forward_names: tuple[str, ...]
    target: object
    example_args: tuple | None = None
    isolate_outputs: bool = False


class _CollectedForwards(Exception):
    def __init__(self, session, forwards, signatures, compile_kinds):
        self.session = session
        self.forwards = forwards
        self.signatures = signatures
        self.compile_kinds = compile_kinds


def _execute_forward(forward):
    return forward()


def _execute_stage(forward, args):
    return forward(*args)


def partition_compile_units(
    forwards: dict[str, object],
    signatures: dict[str, object],
    compile_kinds: tuple[str, ...] = DEFAULT_COMPILE_KINDS,
    *,
    stages_getter=None,
) -> list[TraceUnit]:
    """Partition compiled forwards into plain forwards and deduplicated stage templates.

    Mirrors `capture_forwards` (`signatures[name].kind in compile_kinds`) and
    `ForwardCache._collect_stage_templates` (`forward.compiled_stages()`).
    """
    kind_set = set(compile_kinds)
    eligible = {
        name: fn
        for name, fn in forwards.items()
        if name in signatures and getattr(signatures[name], "kind", None) in kind_set
    }
    if stages_getter is None:

        def stages_getter(forward):
            stages_fn = getattr(forward, "compiled_stages", None)
            if not callable(stages_fn):
                return None
            stages = stages_fn()
            return tuple(stages) if stages else None

    plain_units: list[TraceUnit] = []
    stage_groups: dict[object, list[tuple[str, object]]] = {}
    stage_order: list[object] = []

    for name, fn in eligible.items():
        stages = stages_getter(fn)
        if not stages:
            plain_units.append(
                TraceUnit(
                    unit_key=name,
                    kind="forward",
                    forward_names=(name,),
                    target=fn,
                )
            )
            continue
        for stage in stages:
            tkey = getattr(stage, "template_key", getattr(stage, "key", str(stage)))
            if tkey not in stage_groups:
                stage_groups[tkey] = []
                stage_order.append(tkey)
            stage_groups[tkey].append((name, stage))

    stage_units: list[TraceUnit] = []
    for tkey in stage_order:
        entries = stage_groups[tkey]
        rep_stage = entries[0][1]
        stage_key = str(getattr(rep_stage, "key", tkey))
        variant = getattr(rep_stage, "variant", "shared")
        unit_key = f"stage:{stage_key}.{variant}"
        stage_units.append(
            TraceUnit(
                unit_key=unit_key,
                kind="stage",
                forward_names=tuple(dict.fromkeys(name for name, _ in entries)),
                target=rep_stage.forward,
                example_args=getattr(rep_stage, "example_args", None),
                isolate_outputs=bool(getattr(rep_stage, "isolate_outputs", False)),
            )
        )
    return plain_units + stage_units


def select_units(
    units: list[TraceUnit],
    *,
    forward_regex: str | None = None,
    limit: int = 0,
) -> list[TraceUnit]:
    """Filter trace units by regex (matching unit_key or any owning forward name) and limit."""
    pattern = re.compile(forward_regex) if forward_regex else None
    out: list[TraceUnit] = []
    for unit in units:
        if pattern is None or pattern.search(unit.unit_key) or any(
            pattern.search(name) for name in unit.forward_names
        ):
            out.append(unit)
    return out[:limit] if limit and limit > 0 else out


def _error_key(row: dict) -> str:
    first = (row.get("error") or "").strip().splitlines()
    text = " ".join(line.strip() for line in first[:3])
    return f"{row.get('error_type')}: {text[:400]}"


def _install_stub_prepared_plans(session, detected) -> None:
    """Bind default/pinned lightweight `PreparedState` payloads onto declared plans."""
    from b12x.preparation.types import Selection, _Prepared

    recorded = getattr(session, "_recorded_requests", None) or {}
    for req in recorded.values():
        plan = getattr(req, "plan", None)
        if plan is None or getattr(plan, "prepared", None) is not None:
            continue
        try:
            conf = plan.contract.configure(
                plan.query,
                device=detected.identity,
                override=plan.override,
                search=False,
            )
            config = conf.default if conf.pinned is None else conf.pinned
            selection = Selection(config=config, source="default")
            scratch = None
            try:
                scratch = plan.memory_requirements().scratch
            except Exception:
                scratch = ()
            prepared = _Prepared(
                state=None,
                selection=selection,
                programs=frozenset(),
                retained=None,
                owners=(),
                closers=(),
                device=detected,
                scratch=scratch,
            )
            plan._install(prepared)
        except Exception:
            # Best-effort: plans whose `memory_requirements` rely on optional GPU state
            # still carry valid handles and declarations for FakeTensor tracing.
            continue


def _run_offcard_finalizers(session) -> None:
    """Finalize non-GPU arena/component bindings without compiling CUDA/CuTe binaries."""
    arena = getattr(session, "_scratch_arena", None)
    if arena is not None:
        try:
            if not getattr(arena, "frozen", False):
                arena.finalize(group=None)
                arena.freeze()
        except Exception:
            try:
                arena.frozen = True
                if hasattr(arena, "_finalizers"):
                    arena._finalizers.clear()
            except Exception:
                pass

    for callback in list(getattr(session, "_finalizers", ()) or ()):
        owner = getattr(callback, "__self__", None)
        owner_cls = type(owner).__name__ if owner is not None else ""
        if owner_cls in (
            "PreparedSplitLaggedMhc",
            "PreparedFusedMhcAllReducePostYNorm",
        ):
            # Mirror the state attributes read by forward tracing without invoking
            # CuTeDSL compilation or loading GPU modules.
            if hasattr(owner, "experts"):
                owner.experts = None
            if owner_cls == "PreparedSplitLaggedMhc":
                owner._native_mxfp8_mma = bool(
                    getattr(owner, "emit_mxfp8", False)
                    and getattr(owner, "emit_mxfp8_mma", False)
                )
            continue
        try:
            callback()
        except Exception:
            # Finalizers that touch real CUDA runtime handles are non-essential for
            # FakeTensor tracing; forward tracing will still fail loudly if a real
            # tracing dependency is missing.
            continue


def serialize_meta_payload(
    obj: object,
    *,
    meta_cuda_cls: type,
    unavailable_types: tuple[type, ...] = (),
) -> bytes:
    """Serialize a forward or `_StageCompilePayload` with `_MetaAsCuda` -> `FakeTensor` specs.

    Reuses `ignition.preparation.forward_metadata._ForwardPickler` so every storage
    aliasing relationship, non-zero `storage_offset`, stride, `PreparedSlot`, and
    `_Unavailable` guard matches `Compile model forwards` workers.
    """
    import torch
    from ignition.preparation import forward_metadata as fm

    class _MetaForwardPickler(fm._ForwardPickler):
        def reducer_override(self, value):
            if unavailable_types and isinstance(value, unavailable_types):
                return fm._Unavailable, (f"{type(value).__module__}.{type(value).__qualname__}",)
            if type(value) is meta_cuda_cls:
                elem = value._elem
                storage = elem.untyped_storage()
                owner = self.storages.setdefault(
                    storage._cdata, fm._Storage(storage.nbytes())
                )
                args = (
                    owner,
                    tuple(elem.shape),
                    elem.stride(),
                    elem.storage_offset(),
                    elem.dtype,
                    value._dev,
                    elem.requires_grad,
                    torch.Tensor,
                )
                user_attrs = {
                    k: v
                    for k, v in fm._tensor_user_attributes(value).items()
                    if k not in ("_elem", "_dev", "_base_ptr")
                }
                if user_attrs:
                    return fm._tensor, args, user_attrs, None, None, fm._set_state
                return fm._tensor, args
            return super().reducer_override(value)

    buf = io.BytesIO()
    _MetaForwardPickler(buf).dump(obj)
    return buf.getvalue()


def collect_forwards(
    argv: list[str],
    *,
    kernel_cache: Path | None = None,
    allow_missing_config: bool = False,
    default_gpus: int = 4,
    capability: tuple[int, int] | None = None,
    sm_count: int | None = None,
    max_smem_per_block: int | None = None,
    max_smem_per_mp: int | None = None,
    product_name: str | None = None,
) -> tuple[list[TraceUnit], dict[str, bytes], dict]:
    """Build the serving forward catalog off-card and return serialized FakeTensor payloads."""
    if str(KIT_DIR) not in sys.path:
        sys.path.insert(0, str(KIT_DIR))
    import p5_cache_forecast as f5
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
    from ignition.preparation.aot import _StageCompilePayload
    from ignition.registry import active_prog, active_recipes

    if kernel_cache is None:
        kernel_cache = f5._kernel_cache_from_toml(f5._extract_config_path(argv))
    det_cc, det_sm = f5.detect_cache_silicon(kernel_cache)
    eff_capability = capability or det_cc or (12, 0)
    eff_sm_count = sm_count or det_sm or f5.DEFAULT_SM_COUNT
    eff_max_smem_block = max_smem_per_block or f5.DEFAULT_MAX_SMEM_PER_BLOCK
    eff_max_smem_mp = max_smem_per_mp or f5.DEFAULT_MAX_SMEM_PER_MP
    eff_product = product_name or f5.DEFAULT_PRODUCT_NAME

    effective_argv = f5._strip_missing_config(argv) if allow_missing_config else list(argv)
    with active_recipes((RECIPE,)), active_prog("ignition"):
        ns = parse_args(effective_argv, recipes=(RECIPE,), prog="ignition")
    if ns.command not in f5.SUPPORTED_COMMANDS:
        raise ValueError(
            f"forward_trace_check supports {f5.SUPPORTED_COMMANDS} argvs (got {ns.command!r})"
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
    eff_hub_cache = f5._hub_cache_from_toml(f5._extract_config_path(effective_argv))
    snapshot_dir = f5._resolve_snapshot_dir(getattr(ns, "model", None), eff_hub_cache)
    resolved_model_dict = None
    if snapshot_dir is not None and (snapshot_dir / "config.json").is_file():
        try:
            resolved_model_dict = json.loads((snapshot_dir / "config.json").read_text())
        except (OSError, ValueError):
            resolved_model_dict = None
    vision_meta = f5._read_safetensors_vision_meta(snapshot_dir)
    mcfg = ModelConfig.from_dict(resolved_model_dict or f5.DEFAULT_MODEL_DICT)

    _MetaAsCuda, _CudaFuncToMeta, _refs, alloc_ptr = f5._make_meta_cuda_types(
        torch, TorchFunctionMode
    )
    ipc = f5._FakeIpc(alloc_ptr)
    arch = eff_capability[0] * 10 + eff_capability[1]
    fake_props = SimpleNamespace(
        name=eff_product,
        major=eff_capability[0],
        minor=eff_capability[1],
        multi_processor_count=eff_sm_count,
        total_memory=97887 << 20,
        L2_cache_size=128 << 20,
        shared_memory_per_block=49152,
        shared_memory_per_block_optin=eff_max_smem_block,
        shared_memory_per_multiprocessor=eff_max_smem_mp,
        is_integrated=False,
        uuid="GPU-00000000-0000-0000-0000-000000000000",
    )
    detected = DetectedDevice(
        ordinal=base_ordinal,
        identity=DeviceIdentity(
            vendor="nvidia",
            compute_capability=eff_capability,
            sm_count=eff_sm_count,
            product_name=eff_product,
        ),
        uuid=fake_props.uuid,
        max_shared_memory_per_block=eff_max_smem_block,
        max_shared_memory_per_multiprocessor=eff_max_smem_mp,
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

    def fake_all_gather_object(out_list, obj, group=None):
        for idx in range(len(out_list)):
            out_list[idx] = obj

    def _stub_tune(self, *a, **kw):
        _install_stub_prepared_plans(self, detected)
        _run_offcard_finalizers(self)
        self._tune_status = "ready"
        return {}

    def _intercept_capture_forwards(functions, signatures, **kw):
        kinds = tuple(kw.get("compile_kinds", DEFAULT_COMPILE_KINDS))
        raise _CollectedForwards(kw.get("session"), functions, signatures, kinds)

    collected: _CollectedForwards | None = None
    with tempfile.TemporaryDirectory() as tmpdir, _CudaFuncToMeta(), ExitStack() as es:
        meta_dir = Path(tmpdir)
        (meta_dir / "config.json").write_text(
            json.dumps(resolved_model_dict or f5.DEFAULT_MODEL_DICT)
        )
        fake_manifest = SimpleNamespace(
            snapshot=meta_dir,
            metadata_path=meta_dir,
            shards=[SimpleNamespace(header_sha256="0" * 64)],
            tensors={},
        )

        es.enter_context(patch("torch.cuda._lazy_init", lambda: None))
        es.enter_context(patch("torch.cuda.set_device", lambda d: None))
        es.enter_context(patch("torch.cuda.synchronize", lambda d=None: None))
        es.enter_context(patch("torch.cuda.empty_cache", lambda: None))
        es.enter_context(patch("torch.cuda.device", lambda d: nullcontext()))
        es.enter_context(patch("torch.cuda.stream", lambda s: nullcontext()))
        es.enter_context(patch("torch.cuda.Stream", _FakeStream))
        es.enter_context(patch("torch.cuda.Event", _FakeEvent))
        es.enter_context(patch("torch.cuda.current_stream", lambda d=None: _FakeStream(d)))
        es.enter_context(patch("torch.cuda.is_available", return_value=True))
        es.enter_context(patch("torch.cuda.device_count", return_value=device_count))
        es.enter_context(patch("torch.cuda.current_device", return_value=base_ordinal))
        es.enter_context(patch("torch.cuda.get_device_capability", return_value=eff_capability))
        es.enter_context(patch("torch.cuda.get_device_name", return_value=eff_product))
        es.enter_context(patch("torch.cuda.get_device_properties", return_value=fake_props))
        es.enter_context(patch("torch.cuda.is_current_stream_capturing", return_value=False))
        es.enter_context(patch("torch.cuda.mem_get_info", return_value=(16 << 30, 96 << 30)))
        es.enter_context(patch("torch.cuda.memory_allocated", return_value=0))
        es.enter_context(patch("torch.cuda.memory_reserved", return_value=0))
        es.enter_context(patch("torch.distributed.is_initialized", return_value=True))
        es.enter_context(patch("torch.distributed.get_rank", return_value=0))
        es.enter_context(patch("torch.distributed.get_world_size", return_value=world_size))
        es.enter_context(
            patch("torch.distributed.get_process_group_ranks", return_value=list(range(world_size)))
        )
        es.enter_context(patch("torch.distributed.get_backend", return_value="gloo"))
        es.enter_context(
            patch("torch.distributed.all_gather_object", side_effect=fake_all_gather_object)
        )
        es.enter_context(patch("torch.distributed.broadcast_object_list", lambda *a, **kw: None))
        es.enter_context(patch("torch.distributed.barrier", lambda *a, **kw: None))
        es.enter_context(
            patch(
                "b12x.comm.pcie.pcie_oneshot._broadcast_gather_object",
                side_effect=lambda obj, group: [obj] * world_size,
            )
        )
        es.enter_context(
            patch(
                "b12x.comm.pcie.pcie_allreduce._broadcast_gather_object",
                side_effect=lambda obj, group: [obj] * world_size,
            )
        )
        es.enter_context(
            patch(
                "b12x.comm.pcie.pcie_dma._create_high_priority_stream",
                side_effect=lambda dev: _FakeStream(dev),
            )
        )
        es.enter_context(
            patch("b12x.comm.pcie.pcie_ep_a2a.PCIeEpAllToAll.prime", lambda self, *a, **kw: None)
        )
        for pcie_mod in (
            "b12x.comm.pcie.pcie_dma",
            "b12x.comm.pcie.pcie_ep_a2a",
            "b12x.comm.pcie.dcp_all_to_all",
            "b12x.comm.pcie.pcie_dcp_a2a",
        ):
            try:
                mod = __import__(pcie_mod, fromlist=["*"])
            except ImportError:
                continue
            if hasattr(mod, "_broadcast_gather_object"):
                es.enter_context(
                    patch.object(
                        mod,
                        "_broadcast_gather_object",
                        side_effect=lambda obj, group: [obj] * world_size,
                    )
                )
        es.enter_context(patch("b12x.preparation.device.detect_device", return_value=detected))
        es.enter_context(patch("b12x.preparation.session.detect_device", return_value=detected))
        es.enter_context(
            patch(
                "triton.runtime.jit.KernelInterface.__getitem__",
                lambda self, grid: (lambda *a, **kw: None),
            )
        )
        es.enter_context(
            patch(
                "triton.runtime.jit.JITFunction.__getitem__",
                lambda self, grid: (lambda *a, **kw: None),
            )
        )
        es.enter_context(
            patch(
                "triton.runtime.autotuner.Autotuner.__getitem__",
                lambda self, grid: (lambda *a, **kw: None),
            )
        )
        es.enter_context(patch("torch.library.wrap_triton", lambda fn: _StubGrid()))
        es.enter_context(
            patch("triton.runtime.jit.JITFunction.warmup", lambda self, *a, **kw: _StubCompiled())
        )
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
            patch(
                "ignition.preparation.scratch.ScratchArena.auxiliary_stream",
                property(lambda self: _FakeStream(self.device)),
            )
        )
        es.enter_context(
            patch("ignition.preparation.scratch.ScratchArena.release_preparation", lambda self: None)
        )
        es.enter_context(
            patch("ignition.preparation.persistent.persistent_copy", side_effect=lambda t, **kw: t)
        )
        es.enter_context(
            patch(
                "ignition.preparation.persistent.persistent_empty",
                side_effect=lambda shape, dtype=None, device=None, **kw: torch.empty(
                    shape, dtype=dtype, device=device
                ),
            )
        )
        es.enter_context(
            patch(
                "ignition.preparation.persistent.persistent_zeros",
                side_effect=lambda shape, dtype=None, device=None, **kw: torch.zeros(
                    shape, dtype=dtype, device=device
                ),
            )
        )
        es.enter_context(
            patch("ignition.preparation.persistent.allocated_tensor_bytes", return_value=0)
        )
        es.enter_context(
            patch("ignition.components.sampling.persistent_copy", side_effect=lambda t: t)
        )
        es.enter_context(
            patch("ignition.components.sampling.filter_probabilities_out", lambda *a, **kw: None)
        )
        es.enter_context(
            patch("ignition.components.sampling.sample_probabilities_out", lambda *a, **kw: None)
        )
        es.enter_context(
            patch(
                "ignition.components.flashinfer_sampling.filter_probabilities_out",
                lambda *a, **kw: None,
            )
        )
        es.enter_context(
            patch(
                "ignition.components.flashinfer_sampling.sample_probabilities_out",
                lambda *a, **kw: None,
            )
        )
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
        es.enter_context(
            patch(
                "hyperflare_recipes.components.speculation.PreparedSpeculativeDistributions.__call__",
                lambda self: None,
            )
        )
        es.enter_context(
            patch(
                "hyperflare_recipes.components.speculation.PreparedStochasticVerification.__call__",
                lambda self: None,
            )
        )
        es.enter_context(
            patch(
                "hyperflare_recipes.components.speculation.PreparedSpeculativeCommit.__call__",
                lambda self: None,
            )
        )
        es.enter_context(
            patch(
                "hyperflare_recipes.components.speculation.PreparedSpeculativeCommit._run_logprobs",
                lambda *a, **kw: None,
            )
        )
        es.enter_context(
            patch(
                "hyperflare_recipes.components.draft_sampling.PreparedDraftDistribution.__call__",
                lambda self: None,
            )
        )
        es.enter_context(
            patch(
                "hyperflare_recipes.components.paged_resume.prepare_sampling_broadcast",
                lambda *a, **kw: None,
            )
        )
        es.enter_context(
            patch(
                "hyperflare_recipes.components.parallel_draft.prepare_sampling_broadcasts",
                lambda *a, **kw: None,
            )
        )
        es.enter_context(
            patch(
                "hyperflare_recipes.recipes.deepseek41.weights._zero_offset_view",
                side_effect=lambda t: torch.empty(t.shape, dtype=t.dtype, device=t.device),
            )
        )
        es.enter_context(
            patch(
                "hyperflare_recipes.recipes.deepseek41.bootstrap.inspect_indexed_checkpoint",
                return_value=fake_manifest,
            )
        )
        es.enter_context(
            patch(
                "hyperflare_recipes.recipes.deepseek41.bootstrap.CollectivePreparation",
                lambda g: _FakeCoordinator(world_size),
            )
        )
        es.enter_context(
            patch(
                "hyperflare_recipes.recipes.deepseek41.bootstrap.virtual_device_memory",
                return_value=96 << 30,
            )
        )
        es.enter_context(
            patch(
                "hyperflare_recipes.recipes.deepseek41.bootstrap.record_numeric_tensor",
                lambda *a, **kw: None,
            )
        )
        es.enter_context(
            patch("hyperflare_recipes.recipes.deepseek41.bootstrap.release_unused", lambda: None)
        )
        es.enter_context(
            patch(
                "hyperflare_recipes.recipes.deepseek41.bootstrap.ModelWeights.load",
                side_effect=lambda manifest, device, **kw: f5._build_synthetic_weights(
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
                side_effect=lambda manifest, config, **kw: f5._build_synthetic_tables(
                    torch,
                    mcfg,
                    kw["tokens"],
                    kw["device"],
                    kw["sequence"],
                    kw["frame"],
                    kw["host_allocator"],
                    kw["shard"],
                ),
            )
        )
        es.enter_context(
            patch(
                "hyperflare_recipes.recipes.deepseek41.bootstrap.ContinuationPool.allocate",
                side_effect=lambda config, rows, pages, device, **kw: f5._make_pool(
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
        es.enter_context(
            patch("ignition.preparation.tuning.RecordedPreparationSession.tune", new=_stub_tune)
        )
        es.enter_context(
            patch(
                "hyperflare_recipes.recipes.deepseek41.bootstrap.capture_forwards",
                side_effect=_intercept_capture_forwards,
            )
        )

        dev = torch.device("cuda", base_ordinal)
        core_storage = f5._FakeCoreStorage(torch, dev, ipc)
        core_storage.graph_pool = SimpleNamespace(id=0)
        try:
            bs.prepare_rank(
                meta_dir,
                cfg,
                rank=0,
                group=object() if world_size > 1 else None,
                progress=None,
                core_storage=core_storage,
            )
        except _CollectedForwards as exc:
            collected = exc

    if collected is None:
        raise RuntimeError("prepare_rank finished without invoking capture_forwards()")

    units = partition_compile_units(
        collected.forwards,
        collected.signatures,
        collected.compile_kinds,
    )
    unavailable_types = (
        _FakeStream,
        _FakeEvent,
        _FakeCoordinator,
        f5._FakeIpc,
        f5._FakeCoreStorage,
    )
    payloads: dict[str, bytes] = {}
    for unit in units:
        if unit.kind == "stage":
            obj = _StageCompilePayload(
                unit.target,
                unit.example_args,
                isolate_outputs=unit.isolate_outputs,
            )
        else:
            obj = unit.target
        payloads[unit.unit_key] = serialize_meta_payload(
            obj,
            meta_cuda_cls=_MetaAsCuda,
            unavailable_types=unavailable_types,
        )

    meta = {
        "capability": list(eff_capability),
        "sm_count": eff_sm_count,
        "product_name": eff_product,
        "max_smem_per_block": eff_max_smem_block,
        "max_smem_per_mp": eff_max_smem_mp,
        "device_ordinal": base_ordinal,
        "device_count": device_count,
        "world_size": world_size,
        "compile_kinds": list(collected.compile_kinds),
        "catalog_forwards": len(collected.forwards),
        "total_compile_units": len(units),
        "plain_units": sum(1 for u in units if u.kind == "forward"),
        "stage_units": sum(1 for u in units if u.kind == "stage"),
    }
    return units, payloads, meta


_WORKER_CONFIG: dict = {}


def _init_trace_worker(config: dict) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _WORKER_CONFIG.clear()
    _WORKER_CONFIG.update(config)


def _trace_one_payload(task: tuple[str, str, tuple[str, ...], bytes]) -> dict:
    """Trace one serialized forward/stage under TorchDynamo fullgraph on CPU; never raises."""
    unit_key, kind, forward_names, payload = task
    started = time.monotonic()
    out: dict = {
        "unit": unit_key,
        "kind": kind,
        "forwards": list(forward_names[:8]),
    }
    try:
        import torch
        from ignition import runtime_patches
        from ignition.preparation import forward_metadata as fm
        from ignition.preparation.device_binding import bind_device

        cfg = _WORKER_CONFIG
        capability = tuple(cfg["capability"])
        sm_count = int(cfg["sm_count"])
        product_name = str(cfg["product_name"])
        max_smem_block = int(cfg["max_smem_per_block"])
        max_smem_mp = int(cfg["max_smem_per_mp"])
        ordinal = int(cfg["device_ordinal"])
        device_count = int(cfg["device_count"])
        fake_props = SimpleNamespace(
            name=product_name,
            major=capability[0],
            minor=capability[1],
            multi_processor_count=sm_count,
            total_memory=97887 << 20,
            L2_cache_size=128 << 20,
            shared_memory_per_block=49152,
            shared_memory_per_block_optin=max_smem_block,
            shared_memory_per_multiprocessor=max_smem_mp,
            is_integrated=False,
            uuid="GPU-00000000-0000-0000-0000-000000000000",
        )

        runtime_patches.apply()
        torch._dynamo.reset()

        graphs_seen = 0
        nodes_seen = 0
        triton_hops = 0

        def _noop_backend(gm, example_inputs):
            nonlocal graphs_seen, nodes_seen, triton_hops
            graphs_seen += 1
            for node in gm.graph.nodes:
                nodes_seen += 1
                if "triton_kernel_wrapper" in str(node.target):
                    triton_hops += 1
            return lambda *args, **kwargs: None

        with ExitStack() as es:
            es.enter_context(patch("torch.cuda.is_available", return_value=True))
            es.enter_context(patch("torch.cuda.device_count", return_value=device_count))
            es.enter_context(patch("torch.cuda.current_device", return_value=ordinal))
            es.enter_context(patch("torch.cuda.get_device_capability", return_value=capability))
            es.enter_context(patch("torch.cuda.get_device_name", return_value=product_name))
            es.enter_context(patch("torch.cuda.get_device_properties", return_value=fake_props))
            es.enter_context(bind_device(torch.device("cuda", ordinal)))
            loaded = fm.loads(payload)
            es.enter_context(torch.compiler.config.patch(unbacked_sources=AOT_UNBACKED_SOURCES))
            if kind == "stage":
                compiled = torch.compile(
                    _execute_stage,
                    backend=_noop_backend,
                    fullgraph=True,
                    dynamic=False,
                )
                compiled(loaded.forward, loaded.example_args)
            else:
                compiled = torch.compile(
                    _execute_forward,
                    backend=_noop_backend,
                    fullgraph=True,
                    dynamic=False,
                )
                compiled(loaded)

        if torch.cuda.is_initialized():
            raise RuntimeError("forward trace worker initialized CUDA while tracing on CPU")
        out["status"] = "ok"
        out["graphs"] = graphs_seen
        out["fx_nodes"] = nodes_seen
        out["triton_hops"] = triton_hops
    except BaseException as error:  # noqa: BLE001 - every failure is a result here
        out["status"] = "error"
        out["error_type"] = type(error).__name__
        out["error"] = str(error)[:4000]
        out["traceback_tail"] = traceback.format_exc()[-3000:]
    out["seconds"] = round(time.monotonic() - started, 3)
    return out


def render_markdown_summary(summary: dict) -> str:
    """Render a concise Forgejo/GitHub Actions Markdown summary for forward tracing."""
    status = summary.get("status") or {}
    ok = int(status.get("ok", 0))
    errors = int(status.get("error", 0))
    selected = int(summary.get("selected_units", 0))
    traced = int(summary.get("traced_units", 0))
    distinct = int(summary.get("distinct_failures", 0))
    seconds = summary.get("trace_seconds", 0.0)
    verdict = "PASS" if errors == 0 else "FAIL"

    lines = [
        f"## CPU Dynamo Fullgraph Forward Trace Gate: {verdict}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Selected units | `{selected}` (`{summary.get('plain_units', 0)}` plain, `{summary.get('stage_units', 0)}` stage) |",
        f"| Traced units | `{traced}` (`{ok}` ok, `{errors}` error) |",
        f"| Distinct failure signatures | `{distinct}` |",
        f"| Trace wall time | `{seconds}s` |",
    ]
    if summary.get("forward_filter"):
        lines.append(f"| Forward filter | `{summary['forward_filter']}` |")
    if summary.get("fail_fast_stopped"):
        lines.append("| Early stop | `fail-fast-distinct limit reached` |")
    if summary.get("failures"):
        lines.extend(
            [
                "",
                "### Distinct Failures",
                "",
                "| Count | Sample Units | Signature |",
                "|---:|---|---|",
            ]
        )
        for failure in summary["failures"][:20]:
            key = str(failure.get("key", "")).replace("|", "\\|").replace("\n", " ")[:240]
            sample = ", ".join(str(u) for u in (failure.get("units") or [])[:4])
            lines.append(f"| {failure.get('count', 0)} | `{sample}` | `{key}` |")
    lines.append("")
    return "\n".join(lines)


def write_summary(
    out: Path,
    meta: dict,
    done: int,
    total: int,
    status: Counter,
    by_error: dict[str, dict],
    started: float,
    final: bool = False,
    *,
    fail_fast_stopped: bool = False,
) -> dict:
    summary = {
        **meta,
        "final": final,
        "selected_units": total,
        "traced_units": done,
        "status": dict(status),
        "distinct_failures": len(by_error),
        "trace_seconds": round(time.monotonic() - started, 1),
        "failures": [
            {
                "key": k,
                "count": v["count"],
                "units": v["units"],
                "error": v["example"].get("error"),
                "traceback_tail": v["example"].get("traceback_tail"),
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


def run(args: argparse.Namespace) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    for item in args.env:
        key, _, value = item.partition("=")
        os.environ[key] = value

    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    argv = json.loads(args.argv.read_text(encoding="utf-8"))
    units, payloads, meta = collect_forwards(
        argv,
        kernel_cache=args.kernel_cache,
        allow_missing_config=args.allow_missing_config,
    )
    meta["collect_seconds"] = round(time.monotonic() - t0, 1)
    if args.forward:
        meta["forward_filter"] = args.forward
    print("FTC collected " + json.dumps(meta), flush=True)

    selected = select_units(units, forward_regex=args.forward, limit=args.limit)
    if args.count_only:
        meta["selected_units"] = len(selected)
        (out / "summary.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        return 0

    total = len(selected)
    if total == 0 and not args.allow_empty_selection:
        err_msg = f"forward filter {args.forward!r} matched 0/{len(units)} collected compile units"
        key = f"EmptySelectionError: {err_msg}"
        summary = write_summary(
            out,
            meta,
            done=0,
            total=0,
            status=Counter({"error": 1}),
            by_error={key: {"count": 1, "units": [], "example": {"error": err_msg}}},
            started=time.monotonic(),
            final=True,
        )
        if args.markdown_summary:
            args.markdown_summary.parent.mkdir(parents=True, exist_ok=True)
            args.markdown_summary.write_text(render_markdown_summary(summary), encoding="utf-8")
        print(f"FTC FAIL {key}", flush=True)
        return 1

    tasks = [
        (u.unit_key, u.kind, u.forward_names, payloads[u.unit_key])
        for u in selected
    ]
    print(f"FTC tracing {total} units with {1 if args.in_process else args.workers} workers", flush=True)
    done = errors = 0
    status: Counter = Counter()
    by_error: dict[str, dict] = {}
    started = time.monotonic()
    fail_fast_stopped = False
    fail_fast_limit = max(0, int(args.fail_fast_distinct or 0))

    worker_cfg = {
        "capability": meta["capability"],
        "sm_count": meta["sm_count"],
        "product_name": meta["product_name"],
        "max_smem_per_block": meta["max_smem_per_block"],
        "max_smem_per_mp": meta["max_smem_per_mp"],
        "device_ordinal": meta["device_ordinal"],
        "device_count": meta["device_count"],
    }

    def _record(row: dict, log_fh) -> bool:
        nonlocal done, errors, fail_fast_stopped
        done += 1
        status[row["status"]] += 1
        if row["status"] != "ok":
            errors += 1
            key = _error_key(row)
            entry = by_error.setdefault(key, {"count": 0, "example": row, "units": []})
            entry["count"] += 1
            if len(entry["units"]) < 12 and row["unit"] not in entry["units"]:
                entry["units"].append(row["unit"])
            print(f"FTC FAIL {row['unit']}: {key[:300]}", flush=True)
            if fail_fast_limit and len(by_error) >= fail_fast_limit:
                fail_fast_stopped = True
        log_fh.write(json.dumps(row) + "\n")
        log_fh.flush()
        return fail_fast_stopped

    with (out / "forwards.jsonl").open("w", encoding="utf-8") as log_fh:
        if args.in_process or args.workers <= 1:
            _init_trace_worker(worker_cfg)
            for task in tasks:
                if _record(_trace_one_payload(task), log_fh):
                    break
        else:
            ctx = multiprocessing.get_context("spawn")
            pool = ctx.Pool(
                processes=args.workers,
                initializer=_init_trace_worker,
                initargs=(worker_cfg,),
                maxtasksperchild=args.max_tasks_per_child or None,
            )
            terminated = False
            try:
                for row in pool.imap_unordered(_trace_one_payload, tasks, chunksize=1):
                    if _record(row, log_fh):
                        pool.terminate()
                        terminated = True
                        break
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
        by_error,
        started,
        final=True,
        fail_fast_stopped=fail_fast_stopped,
    )
    if args.markdown_summary:
        args.markdown_summary.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_summary.write_text(render_markdown_summary(summary), encoding="utf-8")
    print(
        f"FTC done {done}/{total} ok={status['ok']} errors={errors} "
        f"distinct={len(by_error)} {summary['trace_seconds']}s",
        flush=True,
    )
    for failure in summary["failures"]:
        print(f"FTC distinct x{failure['count']} {failure['key'][:400]}", flush=True)
    return 0 if errors == 0 else 1


def main(cli_argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--argv", required=True, type=Path, help="JSON file holding the ignition export argv"
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="output directory (forwards.jsonl, summary.json)"
    )
    parser.add_argument(
        "--kernel-cache",
        type=Path,
        default=None,
        help="kernel cache, read-only, for silicon detection",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, max(1, os.cpu_count() or 1)),
        help="spawned offline Dynamo trace workers (default: min(8, cpu_count))",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="trace sequentially in-process instead of spawning workers",
    )
    parser.add_argument(
        "--max-tasks-per-child",
        type=int,
        default=4,
        help="recycle worker after N traced forwards (0 disables)",
    )
    parser.add_argument(
        "--forward",
        default=None,
        help="regex filter on compile unit key or forward name",
    )
    parser.add_argument("--limit", type=int, default=0, help="trace at most N units")
    parser.add_argument("--count-only", action="store_true", help="collect and count units only")
    parser.add_argument(
        "--fail-fast-distinct",
        type=int,
        default=0,
        help="stop early after recording N distinct failure signatures (0 disables)",
    )
    parser.add_argument(
        "--allow-empty-selection",
        action="store_true",
        help="exit 0 if --forward matches 0 units",
    )
    parser.add_argument(
        "--allow-missing-config",
        action="store_true",
        help="strip missing --config path from argv JSON",
    )
    parser.add_argument(
        "--markdown-summary",
        type=Path,
        default=None,
        help="write a Markdown summary report for Forgejo/GitHub step summaries",
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        help="NAME=VALUE to set in the environment (repeatable)",
    )
    return run(parser.parse_args(cli_argv))


if __name__ == "__main__":
    raise SystemExit(main())
