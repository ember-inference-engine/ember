#!/usr/bin/env python3
"""Off-card meta-as-CUDA graph-catalog constructor dry-run for DeepSeek V4.1 exports.

Runs entirely without opening a CUDA device or reading checkpoint weights.  CUDA
tensors requested during Python catalog construction are backed by PyTorch `meta`
tensors wrapped with a lightweight subclass reporting `device="cuda:<idx>"` and
unique synthetic storage pointers (released via `weakref.finalize` so address
reuse cannot trigger false aliasing assertions).

Scope:
- Exercises real CLI parsing, `DeepSeek41Parameters.resolve`/`validate`,
  `PreparationConfig`, `bootstrap._prepare_speculation_catalogs` (wide and
  narrow width-1, proposal, packed/split-verify rounds including
  `PreparedCausalPrefixAllocation`, `PreparedParallelDraftRound`,
  `PreparedSpeculativeDistributions`, `PreparedStochasticVerification`,
  `PreparedVocabularySoftmax`, `PreparedSpeculativeCommit`,
  `PreparedSplitProposalRound`, `PreparedSplitVerifyRound`,
  `PreparedDraftDistribution`, and `PreparedMarkov`), plus `PreparedBatch`,
  `PreparedMaintenance`, `PreparedResume`, `PreparedRingCommit`,
  `PreparedProbabilityNormalization`, and compact full-vocab
  `PreparedVocabularyParallelLogprobs`.
- Stubs `PreparedDecoder`, `PreparedDraft`, `PreparedContext`, collectives,
  Triton kernel launches/warmup, and FlashInfer sampling JIT modules.  It
  catches Python/contract P4 construction failures (such as capacity guards)
  before GPUs are allocated; it does NOT prove CUDA compilation, CUDA graph
  capture, VRAM fit, or numerical output.

Usage: python3 tools/export-kit/catalog_dryrun.py --argv <argv.json> [--model-config <config.json>] [--capability MAJ.MIN]

Exit codes: 0 zero constructor failures; 2 one or more failures or a setup error (JSON payload on stdout).
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import replace
import inspect
import json
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import patch
import weakref

# Default DeepSeek-V4.1-Flash-1017 architecture fields (matching rev 1bae0e108899).
DEFAULT_MODEL_DICT: dict = {
    "model_type": "deepseek_v41",
    "architectures": ["DeepseekV41ForCausalLM"],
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
        "compress_ratios": [0] * 2 + [2] * 18 + [1] * 20 + [0] * 3,
        "kv_source_layer_ids": [2, 8, 14, 20],
        "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
        "candidate_source_layer_id": 20,
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 5,
        "dspark_noise_token_id": 128799,
        "dspark_target_layer_ids": [37, 38, 39],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
    },
}

STUBBED_COMPONENTS = [
    "PreparedDecoder",
    "PreparedDraft",
    "PreparedContext",
    "collectives",
    "Triton JIT/warmup",
    "FlashInfer sampling JIT",
]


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


def _make_meta_cuda_types(torch, TorchFunctionMode, tree_map):
    fake_ptr_map: dict[int, int] = {}
    fake_ptr_refs: list = []
    next_ptr = [0x10_0000_0000]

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
                fake_ptr_map[sid] = next_ptr[0]
                next_ptr[0] += max(256, ((st.nbytes() + 255) // 256) * 256)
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
            return self._elem.untyped_storage()

        def is_contiguous(self, memory_format=torch.contiguous_format):
            return self._elem.is_contiguous(memory_format=memory_format)

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            kwargs = dict(kwargs or {})
            dev_idx = 0
            if "device" in kwargs and kwargs["device"] is not None:
                d = torch.device(kwargs["device"])
                if d.type == "cuda":
                    dev_idx = 0 if d.index is None else d.index
                    kwargs["device"] = torch.device("meta")

            def unwrap(x):
                nonlocal dev_idx
                if isinstance(x, _MetaAsCuda):
                    dev_idx = x._dev.index or 0
                    return x._elem
                return x

            if func is torch.ops.aten._local_scalar_dense.default:
                return 0
            out = func(*tree_map(unwrap, args), **tree_map(unwrap, kwargs))
            return tree_map(
                lambda x: _MetaAsCuda(x, dev_idx) if isinstance(x, torch.Tensor) and x.device.type == "meta" else x,
                out,
            )

    class _CudaFuncToMeta(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = dict(kwargs or {})
            to_cuda = False
            dev_idx = 0
            if "device" in kwargs and kwargs["device"] is not None:
                d = torch.device(kwargs["device"])
                if d.type == "cuda":
                    dev_idx = 0 if d.index is None else d.index
                    kwargs["device"] = torch.device("meta")
                    to_cuda = True

            def mark(x):
                nonlocal to_cuda, dev_idx
                if isinstance(x, _MetaAsCuda):
                    to_cuda = True
                    dev_idx = x._dev.index or 0
                    return x._elem
                return x

            if func is torch.Tensor.device.__get__:
                return args[0].device
            if func is torch.Tensor.is_cuda.__get__:
                return args[0].is_cuda
            if func is torch.Tensor.data_ptr and isinstance(args[0], _MetaAsCuda):
                return args[0].data_ptr()
            if func is torch.Tensor.item and isinstance(args[0], _MetaAsCuda):
                return 0
            if func is torch.Tensor.untyped_storage and isinstance(args[0], _MetaAsCuda):
                return args[0]._elem.untyped_storage()
            if func is torch.Tensor.cuda and args and isinstance(args[0], torch.Tensor):
                target = args[1] if len(args) >= 2 else kwargs.get("device")
                if target is not None:
                    d = torch.device(target) if not isinstance(target, int) else torch.device("cuda", target)
                    dev_idx = 0 if d.index is None else d.index
                elem = mark(args[0])
                return _MetaAsCuda(elem.to(device=torch.device("meta")), dev_idx)
            if func is torch.Tensor.to and args and isinstance(args[0], torch.Tensor):
                new_args = list(args)
                if len(new_args) >= 2 and isinstance(new_args[1], (torch.device, str)):
                    d = torch.device(new_args[1])
                    if d.type == "cuda":
                        dev_idx = 0 if d.index is None else d.index
                        new_args[1] = torch.device("meta")
                        to_cuda = True
                args = tuple(new_args)
            out = func(*tree_map(mark, args), **tree_map(mark, kwargs))
            if to_cuda:
                return tree_map(
                    lambda x: _MetaAsCuda(x, dev_idx) if isinstance(x, torch.Tensor) and x.device.type == "meta" else x,
                    out,
                )
            return out

    return _MetaAsCuda, _CudaFuncToMeta, fake_ptr_refs


def _resolve_config(argv: list[str], *, allow_missing_config: bool, default_gpus: int):
    from ignition import planning
    from ignition.cli import parse_args
    from ignition.cli.config import Configuration
    from ignition.parameters import ParameterContext, explicit_flags_from_args
    from ignition.registry import active_prog, active_recipes
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as bs
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    effective_argv = _strip_missing_config(argv) if allow_missing_config else list(argv)
    with active_recipes((RECIPE,)), active_prog("ignition"):
        ns = parse_args(effective_argv, recipes=(RECIPE,), prog="ignition")
    if ns.command not in ("export", "debug-serve"):
        raise ValueError(f"catalog dry-run requires an 'export' or 'debug-serve' argv (got {ns.command!r})")
    configuration = Configuration.load(ns.config) if getattr(ns, "config", None) else None
    devices = tuple(planning.parse_gpus(ns.gpus)) if getattr(ns, "gpus", None) else tuple(range(default_gpus))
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
        world_size=len(devices),
    )
    resolved = RECIPE.parameters.resolve(ns, configuration, checkpoint.alias, context)
    resolved.validate(replace(context, root=resolved))
    return bs.PreparationConfig(parameters=resolved, devices=devices), len(devices)


def run_dryrun(
    argv: list[str],
    *,
    model_dict: dict | None = None,
    allow_missing_config: bool = False,
    default_gpus: int = 4,
    capability: tuple[int, int] = (12, 0),
) -> dict:
    import b12x
    import hyperflare_recipes
    import ignition
    import torch
    from torch.overrides import TorchFunctionMode
    from torch.utils._pytree import tree_map
    from triton.backends.compiler import GPUTarget

    from hyperflare_recipes.components.causal_prefix import PreparedCausalPrefixAllocation
    from hyperflare_recipes.components.dspark import DSparkForwards, SpeculativePreparation
    from hyperflare_recipes.components.paged_batch import Metadata, PreparedBatch
    from hyperflare_recipes.components.paged_resume import PreparedResume
    from hyperflare_recipes.components.probability_normalization import PreparedProbabilityNormalization
    from hyperflare_recipes.components.ring_commit import PreparedRingCommit
    from hyperflare_recipes.components import speculation as spec_mod
    from hyperflare_recipes.components.vocabulary_logprobs import PreparedVocabularyParallelLogprobs
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as bs
    from hyperflare_recipes.recipes.deepseek41.config import ModelConfig
    from hyperflare_recipes.recipes.deepseek41.decoder import DraftScratch, Scratch
    from hyperflare_recipes.recipes.deepseek41.pool import continuation_layout, page_specs
    from ignition.components.completion import VECTOR_TOKENS_FIELD
    from ignition.preparation.examples import declaration_tensor
    from ignition.preparation.execution import GraphSignature

    cfg, world_size = _resolve_config(
        argv, allow_missing_config=allow_missing_config, default_gpus=default_gpus
    )
    mcfg = ModelConfig.from_dict(model_dict or DEFAULT_MODEL_DICT)
    text_cfg = (model_dict or DEFAULT_MODEL_DICT).get("text_config", {})
    hidden = int(text_cfg.get("hidden_size", 5120))
    vocab = int(text_cfg.get("vocab_size", 129280))
    markov_rank = int(text_cfg.get("dspark_markov_rank", 256))
    draft_layers = int(text_cfg.get("num_nextn_predict_layers", 3))
    num_layers = int(text_cfg.get("num_hidden_layers", 40))
    window = int(text_cfg.get("sliding_window", 128))
    layout = continuation_layout(mcfg, dspark=cfg.dspark and not cfg.is_dfly2)
    snapshots = layout.snapshot_capacity(cfg.snapshot_budget_bytes)
    slots = cfg.request_capacity
    blocks = cfg.context // bs.PAGE_TOKENS
    backed = 1 + 2 * slots

    _, _CudaFuncToMeta, _refs = _make_meta_cuda_types(torch, TorchFunctionMode, tree_map)

    class _NoopSession:
        def __init__(self):
            self.finalizers = []
            self.declarations = 0

        def register_finalizer(self, fn, **kw):
            self.finalizers.append(fn)

        def declare(self, reqs):
            self.declarations += len(reqs)

        def prepare(self, reqs, **kw):
            self.declarations += len(reqs)

        def add_finalizer(self, fn, **kw):
            self.finalizers.append(fn)

        def add_cleanup(self, fn):
            pass

    class _StubDecoder:
        supports_local_compact_logits = True

        def __init__(self, weights, tables, scratch, metadata, pool, *, mode, compact_logits=False, **kw):
            self.scratch = scratch
            self.metadata = metadata
            self.mode = mode
            self.compact_logits = compact_logits
            head_rows = metadata.token_ids.numel() if compact_logits else metadata.sample_indices.numel()
            if scratch.local_logits.shape[0] < head_rows:
                raise ValueError(
                    f"_StubDecoder scratch.local_logits has {scratch.local_logits.shape[0]} rows, need >= {head_rows}"
                )
            self.local_logits = scratch.local_logits[:head_rows]
            self.auxiliary = torch.zeros(
                (metadata.token_ids.numel(), len(weights.config.draft.target_layers) * hidden),
                dtype=torch.bfloat16,
                device=metadata.positions.device,
            )
            self.auxiliary_shape = tuple(self.auxiliary.shape)
            self.auxiliary_dtype = self.auxiliary.dtype

        def release_outputs(self):
            pass

        def release_examples(self):
            pass

    class _StubDraft:
        def __init__(self, *a, **kw):
            self.output_hidden = next((x.hidden for x in (*a, *kw.values()) if hasattr(x, "hidden")), None)
            rows = self.output_hidden.shape[0] if self.output_hidden is not None else 1
            head_vocab = a[0].draft.head.shape[0]
            self.logit_shape = (rows, head_vocab)
            self.local_logit_shape = (rows, head_vocab)
            self.logit_dtype = torch.float32
            self.local_logit_dtype = torch.float32
            self.head_hidden_shape = (rows, hidden)
            self.head_hidden_dtype = torch.bfloat16
            self.has_confidence = True
            self.confidence_shape = (rows,)
            self.confidence_dtype = torch.float32
            self.backbone = SimpleNamespace()
            self.markov = None

        def release_outputs(self):
            pass

    class _StubContext:
        def __init__(self, weights, auxiliary, metadata, pool, **kw):
            self.tokens = auxiliary.shape[0]
            self.metadata = metadata

        def functional(self):
            return self

    class _StubAllReduce:
        def __init__(self, src, dst, *, runtime=None, **kw):
            self.single = runtime is None
            self.src = src
            self.dst = dst

        def functional(self, session=None):
            return self

        def __call__(self, x):
            return x

    class _StubGrid:
        def __getitem__(self, grid):
            return lambda *a, **kw: None

    class _StubCompiled:
        n_regs = 0
        n_spills = 0

        def __getitem__(self, grid):
            return lambda *a, **kw: None

    class _StubLinearPlan:
        handle = 1

        def request(self, **kw):
            return SimpleNamespace(**kw)

    failures: list[dict] = []
    graphs_added: list[tuple] = []
    counts = {
        "prefill_batches_checked": 0,
        "maintenance_checked": 0,
        "resume_checked": 0,
        "ring_commit_checked": 0,
        "causal_prefix_checked": 0,
        "prob_norm_checked": 0,
        "compact_logprobs_checked": 0,
        "cp_sharded_kv_decode_batches_checked": 0,
    }

    def record_failure(stage: str, exc: Exception) -> None:
        failures.append({
            "stage": stage,
            "after_spec_graphs": len(graphs_added),
            "error_type": type(exc).__name__,
            "message": str(exc),
            "traceback_tail": traceback.format_exc()[-1600:],
        })

    arch = capability[0] * 10 + capability[1]
    with _CudaFuncToMeta(), ExitStack() as es:
        dev = torch.device("cuda", 0)
        es.enter_context(patch("torch.cuda._lazy_init", lambda: None))
        es.enter_context(patch("triton.runtime.jit.KernelInterface.__getitem__", lambda self, grid: (lambda *a, **kw: None)))
        es.enter_context(patch("triton.runtime.jit.JITFunction.__getitem__", lambda self, grid: (lambda *a, **kw: None)))
        es.enter_context(patch("triton.runtime.autotuner.Autotuner.__getitem__", lambda self, grid: (lambda *a, **kw: None)))
        es.enter_context(patch("torch.library.wrap_triton", lambda fn: _StubGrid()))
        es.enter_context(patch("torch.cuda.is_available", return_value=True))
        es.enter_context(patch("torch.cuda.device_count", return_value=world_size))
        es.enter_context(patch("torch.cuda.current_device", return_value=0))
        es.enter_context(patch("torch.cuda.get_device_capability", return_value=capability))
        es.enter_context(
            patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(L2_cache_size=96 << 20, multi_processor_count=170))
        )
        es.enter_context(patch("torch.cuda.is_current_stream_capturing", return_value=False))
        es.enter_context(patch("torch.cuda.mem_get_info", return_value=(16 << 30, 96 << 30)))
        es.enter_context(patch("torch.cuda.memory_allocated", return_value=0))
        es.enter_context(patch("torch.cuda.memory_reserved", return_value=0))
        es.enter_context(patch("torch.distributed.get_rank", return_value=0))
        es.enter_context(patch("torch.distributed.get_world_size", return_value=world_size))
        es.enter_context(patch("torch.distributed.get_process_group_ranks", return_value=list(range(world_size))))
        es.enter_context(patch("ignition.components.sampling.persistent_copy", side_effect=lambda t: t.to(dev)))
        es.enter_context(patch("ignition.preparation.tuning._prepare_compiler_toolchain", lambda: None))
        es.enter_context(patch("ignition.preparation.tuning.declare", side_effect=lambda s, reqs: None))
        es.enter_context(patch("ignition.preparation.tuning.register_finalizer", side_effect=lambda s, fn, **kw: None))
        es.enter_context(patch("hyperflare_recipes.components.speculation.PreparedSpeculativeDistributions.__call__", lambda self: None))
        es.enter_context(patch("hyperflare_recipes.components.speculation.PreparedStochasticVerification.__call__", lambda self: None))
        es.enter_context(patch("hyperflare_recipes.components.speculation.PreparedSpeculativeCommit.__call__", lambda self: None))
        es.enter_context(patch("hyperflare_recipes.components.draft_sampling.PreparedDraftDistribution.__call__", lambda self: None))
        es.enter_context(patch("hyperflare_recipes.components.packed_speculation.PreparedAllReduce", _StubAllReduce))
        es.enter_context(patch("hyperflare_recipes.components.parallel_draft.PreparedAllReduce", _StubAllReduce))
        es.enter_context(patch("hyperflare_recipes.components.paged_resume.PreparedAllReduce", _StubAllReduce))
        es.enter_context(
            patch(
                "triton.runtime.driver.driver._active",
                SimpleNamespace(
                    get_current_target=lambda: GPUTarget("cuda", arch, 32),
                    get_current_device=lambda: 0,
                    get_current_stream=lambda d: 0,
                ),
            )
        )
        es.enter_context(patch("triton.runtime.jit.JITFunction.warmup", lambda self, *a, **kw: _StubCompiled()))
        es.enter_context(patch("ignition.components.sampling.filter_probabilities_out", lambda *a, **kw: None))
        es.enter_context(patch("ignition.components.sampling.sample_probabilities_out", lambda *a, **kw: None))
        es.enter_context(patch("ignition.components.flashinfer_sampling.filter_probabilities_out", lambda *a, **kw: None))
        es.enter_context(patch("ignition.components.flashinfer_sampling.sample_probabilities_out", lambda *a, **kw: None))
        es.enter_context(patch("hyperflare_recipes.components.paged_resume.prepare_sampling_broadcast", lambda *a, **kw: None))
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
        es.enter_context(patch("hyperflare_recipes.components.parallel_draft.prepare_sampling_broadcasts", lambda *a, **kw: None))
        es.enter_context(
            patch(
                "hyperflare_recipes.components.packed_speculation.PreparedBroadcast",
                lambda tensors, **kw: SimpleNamespace(functional=lambda **k: (lambda *a: a)),
            )
        )
        for mod_name in (
            "hyperflare_recipes.components.vocabulary_logprobs",
            "hyperflare_recipes.components.vocabulary_sampling",
        ):
            es.enter_context(
                patch(
                    f"{mod_name}.PreparedAllGather",
                    lambda *a, **kw: SimpleNamespace(
                        single=False,
                        output=a[1],
                        functional=lambda **k: SimpleNamespace(output=a[1]),
                        prepare=lambda: None,
                    ),
                )
            )
        for mod_path in (
            "hyperflare_recipes.components.vocabulary",
            "hyperflare_recipes.components.paged_resume",
            "hyperflare_recipes.components.parallel_draft",
        ):
            mod = __import__(mod_path, fromlist=["*"])
            if hasattr(mod, "PreparedVocabularyProjection"):
                es.enter_context(
                    patch.object(
                        mod,
                        "PreparedVocabularyProjection",
                        lambda *a, **kw: SimpleNamespace(
                            output=a[2],
                            functional=lambda **k: None,
                            prepare=lambda: None,
                            release_logits=lambda: None,
                        ),
                    )
                )
        es.enter_context(patch.object(spec_mod.PreparedSpeculativeCommit, "_run_logprobs", lambda *a, **kw: None))

        requests = bs.DeviceRequestState.allocate(dev, vocab_size=vocab, capacity=slots)
        inputs = bs.BatchInputs.allocate(cfg.prefill_chunk_size, blocks, dev, capacity=slots)
        admission = bs.AdmissionBuffers.allocate(dev, vocab_size=vocab, capacity=slots)
        commands = bs.StateCommands.allocate(dev, capacity=slots)
        completion = bs.CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + cfg.completion_token_capacity), device=dev)
        frame = torch.zeros(1, dtype=torch.int32, device=dev)
        sequence = torch.zeros(1, dtype=torch.int64, device=dev)
        pool_regions = {
            "consumed_tokens": torch.empty((backed, 1), dtype=torch.int64, device=dev),
            "last_hidden": torch.empty((backed, hidden), dtype=torch.bfloat16, device=dev),
            "engram_history": torch.empty((backed, 3), dtype=torch.int64, device=dev),
        }
        partial_pages = tuple((pname, torch.empty((16, *pshape), dtype=torch.uint8, device=dev)) for pname, pshape in page_specs(mcfg))
        pool = SimpleNamespace(
            backing=torch.empty((backed, layout.row_bytes), dtype=torch.uint8, device=dev),
            memory_capacity=torch.full((1,), backed, dtype=torch.int64, device=dev),
            last_hidden=pool_regions["last_hidden"],
            layout=layout,
            region=lambda name: pool_regions.setdefault(name, torch.empty((backed, 1), dtype=torch.int64, device=dev)),
            partial_pages=lambda: partial_pages,
            window_regions=lambda: (),
            draft_regions=lambda: (),
            page_table_width=blocks,
            page_bytes=bs.page_bytes(mcfg),
            row_bytes=layout.row_bytes,
            slots=backed,
            capacity=backed,
        )
        wide_vocab_div = 1 if cfg.dp_ep or not cfg.vocabulary_parallel_sampling else world_size
        draft_w = SimpleNamespace(
            head=torch.empty((vocab // wide_vocab_div, hidden), dtype=torch.bfloat16, device=dev),
            markov_embedding=torch.empty((vocab, markov_rank), dtype=torch.bfloat16, device=dev),
            markov_head=torch.empty((vocab // wide_vocab_div, markov_rank), dtype=torch.bfloat16, device=dev),
            confidence_head=torch.empty((1, hidden + markov_rank), dtype=torch.bfloat16, device=dev),
            confidence_norm=torch.empty((hidden,), dtype=torch.bfloat16, device=dev),
            layers=[SimpleNamespace()] * draft_layers,
        )
        shard = SimpleNamespace(rank=0, world_size=world_size)
        weights = SimpleNamespace(
            config=mcfg,
            shard=shard,
            embedding=torch.empty((vocab, hidden), dtype=torch.bfloat16, device=dev),
            head=torch.empty((vocab // wide_vocab_div, hidden), dtype=torch.bfloat16, device=dev),
            draft=draft_w,
        )
        narrow_weights = SimpleNamespace(
            config=mcfg,
            shard=shard,
            embedding=torch.empty((vocab, hidden), dtype=torch.bfloat16, device=dev),
            head=torch.empty((vocab // world_size, hidden), dtype=torch.bfloat16, device=dev),
            draft=SimpleNamespace(
                **{
                    **draft_w.__dict__,
                    "head": torch.empty((vocab // world_size, hidden), dtype=torch.bfloat16, device=dev),
                    "markov_head": torch.empty((vocab // world_size, markov_rank), dtype=torch.bfloat16, device=dev),
                }
            ),
        )
        tables = SimpleNamespace(sources=())
        session = _NoopSession()
        coordinator = SimpleNamespace(spans_hosts=False)
        stub_rt = SimpleNamespace(
            world_size=world_size,
            rank=0,
            exchange_group=None,
            group=None,
            max_rows=max(cfg.decode_tokens, 1024),
            columns=vocab // world_size,
            algorithm="twoshot",
            plan=lambda *a, **kw: _StubLinearPlan(),
        )
        scratch_examples: dict = {}
        metadata_examples: dict = {}
        exported_widths = getattr(cfg, "exported_speculative_widths", cfg.speculative_widths)
        max_exported_width = max(exported_widths)
        verification_samples = slots * max_exported_width
        narrow_samples = 0
        if cfg.dp_ep_narrow_enabled:
            narrow_sizing = getattr(cfg, "narrow_sizing", None)
            narrow_samples = (
                narrow_sizing.verification_samples
                if narrow_sizing is not None
                else cfg.narrow_max_batch * max_exported_width
            )
        decoder_storage = Scratch.allocate(
            cfg.decode_tokens,
            verification_samples,
            wide_vocab_div,
            dev,
            local_logits_rows=min(verification_samples, cfg.decode_tokens),
            full_logits_rows=0,
            examples=scratch_examples,
        )
        decoder_storage = replace(
            decoder_storage,
            logits=torch.zeros((verification_samples, vocab), dtype=Scratch.logits_dtype, device=dev),
        )
        declaration_tensor(metadata_examples, "metadata.page_table", (slots, blocks), torch.int32, dev)
        declaration_tensor(
            metadata_examples,
            "metadata.token_page_table",
            (
                max(
                    cfg.prefill_chunk_size,
                    cfg.decode_tokens,
                    verification_samples,
                    cfg.narrow_decode_tokens if cfg.dp_ep_narrow_enabled else 0,
                    narrow_samples,
                ),
                blocks,
            ),
            torch.int32,
            dev,
        )
        forwards = DSparkForwards(
            _StubDecoder,
            DraftScratch,
            _StubContext,
            _StubDraft,
            lambda *a, **kw: bs.PreparedMarkov(*a, examples=scratch_examples, **kw),
        )
        wide_rt = None if cfg.dp_ep else stub_rt
        wide_spec = SpeculativePreparation(
            weights,
            tables,
            pool,
            requests,
            inputs,
            decoder_storage,
            draft_tokens=cfg.draft_tokens,
            completion=completion,
            frame=frame,
            sequence=sequence,
            session=session,
            workspace=SimpleNamespace(overlap=True),
            runtime=wide_rt,
            vocabulary_runtime=wide_rt,
            markov_runtime=None,
            coordinator=coordinator,
            result_runtime=wide_rt,
            block_proposal_broadcast=True,
            vocabulary_parallel_sampling=cfg.vocabulary_parallel_sampling,
            sampling_runtime=stub_rt if cfg.vocabulary_parallel_sampling else None,
            logprob_runtime=stub_rt if cfg.vocabulary_parallel_sampling else None,
            forwards=forwards,
            block_size=None,
            logit_offset=0,
            metadata_examples=metadata_examples,
        )
        narrow_spec = None
        if cfg.dp_ep_narrow_enabled:
            narrow_storage = Scratch.allocate(
                cfg.narrow_decode_tokens,
                narrow_samples,
                world_size,
                dev,
                examples=scratch_examples,
            )
            narrow_spec = SpeculativePreparation(
                narrow_weights,
                tables,
                pool,
                requests,
                inputs,
                narrow_storage,
                draft_tokens=cfg.draft_tokens,
                completion=completion,
                frame=frame,
                sequence=sequence,
                session=session,
                workspace=SimpleNamespace(overlap=True),
                runtime=stub_rt,
                vocabulary_runtime=stub_rt,
                markov_runtime=None,
                coordinator=coordinator,
                result_runtime=stub_rt,
                block_proposal_broadcast=True,
                vocabulary_parallel_sampling=cfg.narrow_vocabulary_parallel_sampling,
                sampling_runtime=stub_rt,
                logprob_runtime=stub_rt,
                forwards=forwards,
                block_size=None,
                logit_offset=0,
                rng=wide_spec.rng,
                generation=wide_spec.generation,
                offset=wide_spec.offset,
                metadata_examples=metadata_examples,
                max_batch=cfg.narrow_max_batch,
            )

        dcp_spec = None
        dcp_rank_index = None
        cp_sharded_enabled = bool(getattr(cfg, "dp_ep_cp_sharded_kv_decode", False))
        cp_sharded_caps = tuple(getattr(cfg, "cp_sharded_kv_decode_capacities", ())) if cp_sharded_enabled else ()
        if cp_sharded_enabled and cp_sharded_caps and narrow_spec is not None:
            dcp_rank_index = torch.tensor([0], dtype=torch.int64, device=dev)
            spec_init_params = inspect.signature(SpeculativePreparation.__init__).parameters
            dcp_extra_kwargs: dict = {}
            if "sharded_kv_world" in spec_init_params:
                dcp_extra_kwargs["sharded_kv_world"] = world_size
            if "sharded_kv_rank" in spec_init_params:
                dcp_extra_kwargs["sharded_kv_rank"] = dcp_rank_index
            dcp_spec = SpeculativePreparation(
                narrow_weights,
                tables,
                pool,
                requests,
                inputs,
                narrow_storage,
                draft_tokens=cfg.draft_tokens,
                completion=completion,
                frame=frame,
                sequence=sequence,
                session=session,
                workspace=SimpleNamespace(overlap=True),
                runtime=stub_rt,
                vocabulary_runtime=stub_rt,
                markov_runtime=None,
                coordinator=coordinator,
                result_runtime=stub_rt,
                block_proposal_broadcast=True,
                vocabulary_parallel_sampling=cfg.narrow_vocabulary_parallel_sampling,
                sampling_runtime=stub_rt,
                logprob_runtime=stub_rt,
                forwards=forwards,
                block_size=None,
                logit_offset=0,
                rng=wide_spec.rng,
                generation=wide_spec.generation,
                offset=wide_spec.offset,
                metadata_examples=metadata_examples,
                max_batch=max(cp_sharded_caps),
                **dcp_extra_kwargs,
            )

        buffers: dict = {}

        def host_alloc(name, shape, dtype):
            return SimpleNamespace(
                device_view=torch.zeros(shape, dtype=dtype, device=dev),
                host_view=torch.zeros(shape, dtype=dtype, device="cpu"),
            )

        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0, draft_tokens=None, confidence_width=None):
            GraphSignature(
                kind,
                rows,
                tokens,
                tuple(fields),
                speculation_enabled=enabled,
                packed_token_capacity=packed_tokens,
                draft_tokens=draft_tokens,
            )
            graphs_added.append((name, kind, rows, tokens, packed_tokens))

        if hasattr(spec_mod, "PreparedSpeculativeStateCommit"):
            es.enter_context(patch("hyperflare_recipes.components.speculation.PreparedSpeculativeStateCommit", spec_mod.PreparedSpeculativeCommit))

        try:
            prep_kwargs: dict = {
                "add": add,
                "buffers": buffers,
                "requests": requests,
                "forward_inputs": ("request_slot_ids", "request_generations", "live_rows", "request_state_rows", "page_tables"),
                "host_allocate": host_alloc,
                "device": dev,
                "shared_buffers": bs._SharedSplitBuffers(),
                "split_pool": nullcontext(),
            }
            if dcp_spec is not None and "dcp_speculation" in inspect.signature(bs._prepare_speculation_catalogs).parameters:
                prep_kwargs["dcp_speculation"] = dcp_spec
                prep_kwargs["dcp_name_prefix"] = f"cp{world_size}_"
            bs._prepare_speculation_catalogs(
                cfg,
                wide_spec,
                narrow_spec,
                **prep_kwargs,
            )
        except Exception as exc:
            record_failure("_prepare_speculation_catalogs", exc)

        if cp_sharded_enabled and cp_sharded_caps:
            batch_init_params = inspect.signature(PreparedBatch.__init__).parameters
            sharded_batch_kwargs: dict = {}
            if "sharded_world" in batch_init_params:
                sharded_batch_kwargs["sharded_world"] = world_size
            if "shard_rank" in batch_init_params and dcp_rank_index is not None:
                sharded_batch_kwargs["shard_rank"] = dcp_rank_index
            for cap in cp_sharded_caps:
                name = f"cp{world_size}_decode{cap}"
                try:
                    m = Metadata.allocate(cap, cap, blocks, dev, examples=metadata_examples)
                    PreparedBatch(inputs, requests, m, mode="decode", shard=shard, pool=pool, **sharded_batch_kwargs)
                    counts["cp_sharded_kv_decode_batches_checked"] += 1
                except Exception as exc:
                    record_failure(name, exc)

        prefill_specs = [
            *[(f"prefill{c}", c, 1) for c in cfg.prefill_capacities],
            *[(f"packed_prefill{b}x{t}", t, b) for b, _mq, t in cfg.packed_prefill_shapes],
        ]
        if cfg.dp_ep_narrow_enabled:
            prefill_specs.extend([
                *[(f"narrow-prefill{c}", c, 1) for c in cfg.narrow_prefill_capacities],
                *[(f"narrow-packed_prefill{b}x{t}", t, b) for b, _mq, t in cfg.narrow_packed_prefill_shapes],
            ])
        for name, tok, rows in prefill_specs:
            try:
                m = Metadata.allocate(tok, rows, blocks, dev, examples=metadata_examples)
                PreparedBatch(inputs, requests, m, mode="prefill", shard=shard, pool=pool)
                counts["prefill_batches_checked"] += 1
            except Exception as exc:
                record_failure(name, exc)

        for b in cfg.batch_capacities:
            for mode in ("init", "restore", "snapshot"):
                name = f"{mode}{b}"
                try:
                    bs.PreparedMaintenance(
                        mode,
                        requests,
                        pool,
                        commands,
                        inputs,
                        completion,
                        frame,
                        sequence,
                        runtime=None,
                        coordinator=coordinator,
                        session=session,
                        name=name,
                        capacity=b,
                        admission_buffers=admission,
                        draft_state=cfg.draft_tokens > 0,
                    )
                    counts["maintenance_checked"] += 1
                except Exception as exc:
                    record_failure(name, exc)

        resume_groups = [("", cfg.batch_capacities, not cfg.dp_ep)]
        if cfg.dp_ep_narrow_enabled:
            resume_groups.append(("narrow-", cfg.narrow_batch_capacities, True))
        for prefix, cap_list, gather_flag in resume_groups:
            for b in cap_list:
                name = f"{prefix}resume{b}"
                try:
                    PreparedResume(
                        narrow_weights if (gather_flag and cfg.dp_ep) else weights,
                        requests,
                        pool,
                        inputs,
                        completion,
                        frame,
                        sequence,
                        rows=b,
                        runtime=object() if gather_flag else None,
                        vocabulary_runtime=object() if gather_flag else None,
                        coordinator=coordinator,
                        session=session,
                        name=name,
                        logits_dtype=torch.float32,
                        workspace=SimpleNamespace(overlap=True),
                        gather=gather_flag,
                        examples=scratch_examples,
                    )
                    counts["resume_checked"] += 1
                except Exception as exc:
                    record_failure(name, exc)

        max_w = max_exported_width
        try:
            rec = 528
            backing = torch.empty((backed, num_layers * window * rec), dtype=torch.uint8, device=dev)
            offsets = tuple(i * window * rec for i in range(num_layers))
            for compact_staging in (False, True):
                PreparedRingCommit(
                    backing,
                    offsets,
                    torch.zeros((slots,), dtype=torch.int64, device=dev),
                    torch.zeros((slots,), dtype=torch.int64, device=dev),
                    token_capacity=max_w,
                    window_tokens=window,
                    record_bytes=rec,
                    compact_staging=compact_staging,
                )
                counts["ring_commit_checked"] += 1
        except Exception as exc:
            record_failure("PreparedRingCommit", exc)

        if cfg.draft_tokens > 0:
            shape_groups = [(slots, cfg.packed_speculative_shapes)]
            if cfg.dp_ep_narrow_enabled:
                # Narrow speculation shares the rank's `DeviceRequestState` (capacity = `slots`).
                shape_groups.append((slots, cfg.narrow_packed_speculative_shapes))
            cpa_errors = 0
            for rc, shapes in shape_groups:
                for b, tok in shapes:
                    try:
                        PreparedCausalPrefixAllocation(
                            torch.empty((b, cfg.draft_tokens), dtype=torch.float32, device=dev),
                            torch.empty((b,), dtype=torch.int64, device=dev),
                            torch.empty((b,), dtype=torch.bool, device=dev),
                            torch.empty((b,), dtype=torch.bool, device=dev),
                            torch.empty((b,), dtype=torch.int32, device=dev),
                            torch.empty((b,), dtype=torch.int32, device=dev),
                            torch.empty((b,), dtype=torch.bool, device=dev),
                            token_capacity=tok,
                            request_capacity=rc,
                        )
                        counts["causal_prefix_checked"] += 1
                    except Exception as exc:
                        cpa_errors += 1
                        if cpa_errors <= 2:
                            record_failure(f"PreparedCausalPrefixAllocation(rc={rc},b={b},tok={tok})", exc)

        uniq_m = {t for _, t in cfg.packed_speculative_shapes}
        if cfg.dp_ep_narrow_enabled:
            uniq_m |= {t for _, t in cfg.narrow_packed_speculative_shapes}
        if cfg.draft_tokens > 0:
            uniq_m |= {b * cfg.draft_tokens for b in cfg.batch_capacities}
        for m_rows in sorted(uniq_m):
            try:
                PreparedProbabilityNormalization(
                    torch.empty((m_rows, 1, vocab), dtype=torch.float32, device=dev),
                    torch.empty((m_rows, 1), dtype=torch.bool, device=dev),
                )
                counts["prob_norm_checked"] += 1
            except Exception as exc:
                record_failure(f"PreparedProbabilityNormalization({m_rows})", exc)

        if cfg.dp_ep and cfg.draft_tokens > 0 and not cfg.vocabulary_parallel_sampling:
            for b, tok in cfg.packed_speculative_shapes:
                w = min(cfg.draft_tokens, tok - 1) + 1
                if tok < b * w:
                    try:
                        PreparedVocabularyParallelLogprobs(
                            torch.empty((tok, vocab), dtype=torch.float32, device=dev),
                            completion,
                            inputs.row_slot_ids[:b],
                            inputs.row_generations[:b],
                            inputs.live_rows,
                            frame,
                            vocabulary=vocab,
                            offset=0,
                            runtime=None,
                            session=session,
                            coordinator=coordinator,
                            name=f"lp_{b}_{tok}",
                            sample_indices=torch.empty((b * w,), dtype=torch.int64, device=dev),
                            batch=b,
                            width=w,
                        )
                        counts["compact_logprobs_checked"] += 1
                    except Exception as exc:
                        record_failure(f"PreparedVocabularyParallelLogprobs(b={b},w={w},tok={tok})", exc)
                        break

    return {
        "ok": len(failures) == 0,
        "mode": "dp-ep" if cfg.dp_ep else "tp",
        "world_size": world_size,
        "slots": slots,
        "fleet_concurrency": slots * world_size if cfg.dp_ep else slots,
        "narrow_max": cfg.narrow_max_batch if cfg.dp_ep_narrow_enabled else 0,
        "decode_tokens": cfg.decode_tokens,
        "continuation_row_bytes": layout.row_bytes,
        "snapshots": snapshots,
        "wide_packed_count": len(cfg.packed_speculative_shapes),
        "narrow_packed_count": len(cfg.narrow_packed_speculative_shapes) if cfg.dp_ep_narrow_enabled else 0,
        "cp_sharded_kv_decode_graphs": sum(1 for name, *_ in graphs_added if name.startswith(f"cp{world_size}_")) if cp_sharded_enabled else 0,
        "speculation_graphs": len(graphs_added),
        **counts,
        "imports": {
            "hyperflare_recipes": str(Path(hyperflare_recipes.__file__).resolve()),
            "ignition": str(Path(ignition.__file__).resolve()),
            "b12x": str(Path(b12x.__file__).resolve()),
        },
        "stubbed_components": list(STUBBED_COMPONENTS),
        "failures": failures,
    }


def main(cli_argv: list[str] | None = None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--argv", required=True, type=Path, help="JSON file holding the ignition export argv")
    parser.add_argument("--model-config", type=Path, default=None, help="optional checkpoint config.json override")
    parser.add_argument(
        "--allow-missing-config",
        action="store_true",
        help="drop --config from argv if the referenced TOML does not exist on this host",
    )
    parser.add_argument("--default-gpus", type=int, default=4, help="fallback GPU count when argv omits --gpus")
    parser.add_argument("--capability", default="12.0", help="synthetic compute capability major.minor (default: 12.0)")
    args = parser.parse_args(cli_argv)
    major_s, _, minor_s = args.capability.partition(".")
    capability = (int(major_s), int(minor_s or "0"))
    try:
        export_argv = json.loads(args.argv.read_text())
        model_dict = json.loads(args.model_config.read_text()) if args.model_config is not None else None
        result = run_dryrun(
            export_argv,
            model_dict=model_dict,
            allow_missing_config=args.allow_missing_config,
            default_gpus=args.default_gpus,
            capability=capability,
        )
    except Exception as exc:
        result = {
            "ok": False,
            "stubbed_components": list(STUBBED_COMPONENTS),
            "failures": [{
                "stage": "setup",
                "after_spec_graphs": 0,
                "error_type": type(exc).__name__,
                "message": str(exc),
                "traceback_tail": traceback.format_exc()[-1600:],
            }],
        }
    print(json.dumps(result))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
