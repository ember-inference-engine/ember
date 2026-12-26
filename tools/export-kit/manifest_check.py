#!/usr/bin/env python3
"""Off-card helios manifest validation of the speculation catalog (CPU only, no CUDA device).

Runs the kit's catalog_dryrun constructor, records every GraphSignature the recipes register
(name, kind, B, W, P, D, confidence width, inputs) plus the declared shared buffers, assembles an
execution manifest the way ignition `PreparedExecution._manifest` does (synthetic nonzero addresses
and handles), and validates it with the runtime's own `ExecutionManifest::validate` through
`flare_heliopause.validate_prepared_contract` from the venv under test.

The validator stops at the first refusal, so refusals naming a graph drop that graph and
revalidate until the manifest passes or a catalog-wide refusal remains: the output lists every
refusal, not the first.  #2479 c140189

usage: <venv>/bin/python manifest_check.py --argv <argv.json> [--kit <kit dir>] [--out <json>]
       [--max-refusals <n>]
exit: 0 accepted, 1 refusals, 3 dry-run recorded no graphs
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
REQUIRED_BUFFERS = {
    "frame_index": ("int32", [1]),
    "submission_sequence": ("int64", [1]),
}
SIZES = {"int32": 4, "int64": 8, "float32": 4, "bfloat16": 2, "float16": 2, "uint8": 1, "int8": 1, "bool": 1}


def _frame_named(name):
    frame = sys._getframe(2)
    while frame is not None:
        if frame.f_code.co_name == name:
            return frame
        frame = frame.f_back
    return None


def record_signatures(execution):
    """Patch execution.GraphSignature to record every graph the catalog dry-run registers."""
    recorded: list[dict] = []
    captured: dict = {}
    base = execution.GraphSignature

    class RecordingSignature(base):
        def __post_init__(self):
            super().__post_init__()
            add = _frame_named("add")
            if add is None or "name" not in add.f_locals:
                return
            loc = add.f_locals
            recorded.append({
                "name": loc["name"], "kind": self.kind, "batch_capacity": self.batch_capacity,
                "token_capacity": self.token_capacity, "inputs": list(self.inputs),
                "sampling_mode": self.sampling_mode, "speculation_enabled": self.speculation_enabled,
                "prefill_capacity": self.prefill_capacity, "packed_token_capacity": self.packed_token_capacity,
                "draft_tokens": self.draft_tokens,
                "confidence_width": loc.get("confidence_width") or 0,
            })
            run = _frame_named("run_dryrun")
            if run is not None and "buffers" in run.f_locals:
                captured["buffers"] = run.f_locals["buffers"]

    execution.GraphSignature = RecordingSignature
    return recorded, captured


def check_refusals(graphs, validate, max_refusals=1000):
    """Validate graphs, drop the graph each refusal names, and revalidate.

    validate(graphs) returns None when the manifest is accepted, else the refusal text.
    Returns the refusal records in order.  A refusal that names no graph is catalog-wide
    (graph None) and ends the loop.
    """
    remaining = list(graphs)
    refusals = []
    while len(refusals) < max_refusals:
        text = validate(remaining)
        if text is None:
            break
        names = [g["name"] for g in remaining if text.endswith(g["name"]) or f" {g['name']}" in text
                 or f"{g['name']}:" in text]
        victim = max(names, key=len) if names else None
        refusals.append({"graph": victim, "refusal": text})
        if victim is None:
            break
        remaining = [g for g in remaining if g["name"] != victim]
    return refusals


def evaluate(recorded, dry, validate, runtime_validator, max_refusals=1000):
    """Return the manifest-check summary dict and its exit status for a validate callable."""
    refusals = check_refusals(recorded, validate, max_refusals)
    catalog_wide = [r for r in refusals if r["graph"] is None]
    summary = {
        "ok": not refusals,
        "runtime_validator": runtime_validator,
        "recipes": dry.get("imports", {}).get("hyperflare_recipes"),
        "graphs_checked": len(recorded),
        "graphs_refused": sum(r["graph"] is not None for r in refusals),
        "catalog_wide_refusal": catalog_wide[0]["refusal"] if catalog_wide else None,
        "speculative_graphs": sum(g["kind"] == "speculative" for g in recorded),
        "refusals": refusals,
        "dryrun_failures": dry.get("failures"),
    }
    return summary, (0 if summary["ok"] else 1)


def build_manifest(graphs, completion_tokens, slots, request_capacity, dtypes):
    """Assemble the execution manifest the way ignition PreparedExecution._manifest does."""
    specs = {**REQUIRED_BUFFERS,
             "completion_records": ("int64", [2, request_capacity, 16 + completion_tokens]), **dtypes}
    for sig in graphs:  # inputs declared by a graph but not allocated by the dry-run: int32[request_capacity]
        for name in sig["inputs"]:
            specs.setdefault(name, ("int32", [request_capacity]))
    descriptors, offsets, address, cursor = [], {}, 1 << 20, 0
    reserved = ("frame_index", "submission_sequence")
    input_names = set(reserved).union(*(sig["inputs"] for sig in graphs))
    for name, (dtype, shape) in specs.items():
        nbytes = SIZES[dtype]
        strides = []
        for extent in reversed(shape):
            strides.insert(0, nbytes // SIZES[dtype])
            nbytes *= extent
        descriptors.append({"name": name, "address": address, "nbytes": nbytes, "dtype": dtype,
                            "shape": shape, "strides": strides})
        address = (address + nbytes + 4095) // 4096 * 4096
        if name in input_names:
            cursor = (cursor + 7) // 8 * 8
            offsets[name] = (cursor, nbytes)
            cursor += nbytes
    out = []
    for handle, sig in enumerate(graphs, start=1):
        inputs = (*reserved, *sig["inputs"])
        graph = {"name": sig["name"], "kind": sig["kind"], "handle": handle,
                 "sampling_mode": sig["sampling_mode"], "batch_capacity": sig["batch_capacity"],
                 "token_capacity": sig["token_capacity"], "prefill_capacity": sig["prefill_capacity"],
                 "confidence_width": sig["confidence_width"], "estimated_duration_ns": 0,
                 "input_bindings": [{"buffer_name": f, "host_offset": offsets[f][0], "nbytes": offsets[f][1]}
                                    for f in inputs],
                 "tuned_bindings": []}
        if sig["speculation_enabled"] is not None:
            graph["speculation_enabled"] = sig["speculation_enabled"]
        if sig["packed_token_capacity"]:
            graph["packed_token_capacity"] = sig["packed_token_capacity"]
        if sig["draft_tokens"] is not None:
            graph.update(draft_tokens=sig["draft_tokens"], verify_tokens=sig["token_capacity"], draft_source=1)
        out.append(graph)
    return {"abi_version": 6, "completion_token_capacity": completion_tokens, "context": 1, "device": 0,
            "max_active": slots, "input_frame_bytes": (cursor + 7) // 8 * 8, "buffers": descriptors,
            "graphs": out, "tuning_graphs": [], "persistent_workers": [], "async_transfers": []}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Off-card helios manifest validation of the speculation catalog.")
    parser.add_argument("--kit", type=Path, default=KIT_DIR,
                        help="kit directory containing catalog_dryrun.py (default: this script's directory)")
    parser.add_argument("--argv", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-refusals", type=int, default=1000)
    args = parser.parse_args(argv)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    sys.path.insert(0, str(args.kit))
    import catalog_dryrun  # noqa: E402
    import ignition.preparation.execution as execution  # noqa: E402

    recorded, captured = record_signatures(execution)
    cfg_argv = json.loads(args.argv.read_text())
    dry = catalog_dryrun.run_dryrun(cfg_argv, allow_missing_config=True)
    if not recorded:
        print(json.dumps({"ok": False, "stage": "dryrun", "dryrun_failures": dry.get("failures")}))
        return 3

    import flare_heliopause  # noqa: E402
    import torch  # noqa: E402

    def _tensor(value):
        for attr in ("device_view", "tensor"):
            if hasattr(value, attr):
                value = getattr(value, attr)
        return value if isinstance(value, torch.Tensor) else None

    slots = int(dry["slots"])
    completion_tokens = int(dry["decode_tokens"])
    request_capacity = 1 << (slots - 1).bit_length()
    dtypes = {}
    for name, value in captured.get("buffers", {}).items():
        tensor = _tensor(value)
        if tensor is not None:
            dtypes[name] = (str(tensor.dtype).removeprefix("torch."), list(tensor.shape))

    def validate(graphs):
        """None when the runtime accepts the manifest, else the refusal text."""
        manifest = build_manifest(graphs, completion_tokens, slots, request_capacity, dtypes)
        try:
            flare_heliopause.validate_prepared_contract(manifest, "{")
        except ValueError as error:
            text = str(error)
            # The manifest validated; only the deliberately unparsable contract was refused.
            return None if "EOF while parsing" in text else text
        return "contract unexpectedly parsed"

    summary, rc = evaluate(recorded, dry, validate, flare_heliopause.__file__, args.max_refusals)
    if args.out:
        args.out.write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "refusals"}))
    for r in summary["refusals"]:
        print(f"REFUSED {r['graph']}: {r['refusal']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
