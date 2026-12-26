#!/usr/bin/env python3
"""Build the signed payload-format-2 fixture the equivalence harness runs on.

The real package the fleet serves is a four-rank payload-2 export with a
token-mapped Engram catalog and its own tokenizer/template assets.  The
harness's first fixtures exercised none of that: a bare signed manifest, one
rank, a mailbox Engram table, a fixture tokenizer and no template.  This
builder turns the producer package `fixtures/abi5-ple-spec.safetensors` into a
small package with the same *shape*:

* four signed ranks (world 4), each with its own rank index and resource ids;
* the Engram table rewritten from the GPU-mailbox form (hash method 2) to the
  host-hashed catalog form (method 1): a 256-entry token map over a 32-entry
  compressed vocabulary, 24 heads at orders 2/3/4, primes and offsets that fit
  the existing 48-row FP8 planes;
* the PLE staging buffers resized for four packed tokens x 24 staged heads;
* a byte-level BPE tokenizer that encodes every byte (the base asset is a
  28-byte placeholder that `Tokenizer::from_json` refuses);
* the Qwen 3.8 chat template as the `chat_template` asset, with the package's
  frontend declaring `prompt_encoder = JINJA` and the model contract declaring
  the matching assistant marker, so the digest renders the real template bytes;
* a serving contract that declares the package's `speculative1x4` graph as the
  MTP ladder (widths, fixed width, proposal source, token capacity).

Everything is re-signed with the published test-only seed `[7; 32]`.  No
content-id declaration is signed: v1 refuses more than one rank by design, and
this fixture needs four.  The package is not a model and must not be served.

`--mutate` plants one deliberate change for the self-test:

    tokenizer    one byte inside the tokenizer vocabulary
    template     one byte inside the rendered chat template
    engram       one token-map entry (a different live row id)
    ranks3       three signed ranks instead of four
    spec         the serving contract's speculative width
    none         the unmodified fixture

Usage:

    python3 tools/equiv/build_fixture.py                 # the fixture
    python3 tools/equiv/build_fixture.py --all           # every planted variant
    python3 tools/equiv/build_fixture.py --mutate engram --out /tmp/engram.safetensors
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "tools", "abi5-content-id"))
sys.path.insert(0, os.path.join(REPO, "tools", "m21"))
sys.path.insert(0, os.path.join(REPO, "tools", "abi5-tp2"))

import abi5  # noqa: E402
import pb  # noqa: E402
from build_fixtures import Package  # noqa: E402

BASE = os.path.join(REPO, "fixtures", "abi5-ple-spec.safetensors")
OUT = os.path.join(REPO, "tools", "equiv", "fixtures", "payload2-catalog-4rank.safetensors")
OUTPUTS = {
    "none": OUT,
    "tokenizer": os.path.join(
        REPO, "tools", "equiv", "fixtures", "planted", "tokenizer.safetensors"
    ),
    "template": os.path.join(
        REPO, "tools", "equiv", "fixtures", "planted", "template.safetensors"
    ),
    "engram": os.path.join(
        REPO, "tools", "equiv", "fixtures", "planted", "engram.safetensors"
    ),
    "ranks3": os.path.join(
        REPO, "tools", "equiv", "fixtures", "planted", "ranks3.safetensors"
    ),
    "spec": os.path.join(
        REPO, "tools", "equiv", "fixtures", "planted", "spec.safetensors"
    ),
}

TEMPLATE = os.path.join(REPO, "crates", "ember-core", "tests", "chat_templates", "qwen38.jinja")
ASSISTANT_MARKER = b"<|im_start|>assistant\n"

WORLD = 4
PACKED_TOKENS = 4
CANONICAL_HEADS = 24
COMPRESSED_VOCAB = 32
TOKEN_MAP_ENTRIES = 259  # three special ids + every byte-level id
ENGINE_OFFSET = 3


def packed(values) -> bytes:
    return b"".join(pb.encvar(v) for v in values)


def byte_tokenizer() -> bytes:
    """A complete byte-level BPE tokenizer with one token per byte."""
    # GPT-2's bytes-to-unicode table, exactly as the tokenizer's `byte_tables`
    # builds it.  Every byte is a vocabulary entry, so any rendered prompt
    # round-trips through `Tokenizer::encode_prompt`.
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for byte in range(256):
        if byte not in bs:
            bs.append(byte)
            cs.append(256 + n)
            n += 1
    spell = {byte: chr(code) for byte, code in zip(bs, cs)}

    vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2}
    for byte in range(256):
        vocab[spell[byte]] = ENGINE_OFFSET + byte
    document = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<pad>", "special": True},
            {"id": 1, "content": "<eos>", "special": True},
            {"id": 2, "content": "<bos>", "special": True},
        ],
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "pre_tokenizer": None,
        "normalizer": None,
        "decoder": None,
    }
    return json.dumps(document, separators=(",", ":"), sort_keys=True).encode()


def rebuild_locations(pkg) -> None:
    """Re-encode `flare.locations` from the package's payload-id -> tensor map."""
    entries = [
        [
            2,
            2,
            pb.encode([[1, 2, payload_id], [3, 2, name.encode()]]),
        ]
        for payload_id, name in sorted(pkg.locations.items())
    ]
    pkg.tensors["flare.locations"] = pb.encode(
        [[1, 0, 2], *entries, [3, 2, b"sm120-tp1"]]
    )


def drop_blob(pkg, name: str) -> None:
    """Remove one asset, its payload descriptor, location and tensor."""
    assets = []
    payload_ids = []
    for entry in pb.getall(pkg.pkg, 9):
        fields = pb.decode(entry[2])
        if pb.getb(fields, 1) == name.encode():
            use = pb.decode(pb.getb(fields, 2))
            payload_ids.append(pb.getb(pb.decode(pb.getb(use, 1)), 1))
            continue
        assets.append(entry)
    pkg.pkg[:] = [field for field in pkg.pkg if field[0] != 9] + assets
    for payload_id in payload_ids:
        pkg.pkg[:] = [
            field
            for field in pkg.pkg
            if not (
                field[0] == 8
                and pb.getb(pb.decode(field[2]), 1) == payload_id
            )
        ]
        pkg.locations.pop(payload_id, None)
    pkg.tensors.pop(name, None)


def add_blob(pkg, name: str, data: bytes, role: int = 6) -> None:
    """Add one authenticated asset through the payload-2 wire shape."""
    payload_id = hashlib.sha256(data).digest()
    pkg.tensors[name] = data
    pkg.locations[payload_id] = name
    pkg.pkg.append([8, 2, pb.encode([[1, 2, payload_id], [2, 0, len(data)]])])
    use = pb.encode(
        [
            [1, 2, pb.encode([[1, 2, payload_id], [2, 0, 0], [3, 0, len(data)]])],
            [2, 0, role],
        ]
    )
    pkg.pkg.append(
        [
            9,
            2,
            pb.encode(
                [[1, 2, name.encode()], [2, 2, use], [3, 2, payload_id]]
            ),
        ]
    )


def set_blob(pkg, name: str, data: bytes, role: int = 6) -> None:
    drop_blob(pkg, name)
    add_blob(pkg, name, data, role)


def set_buffer(execution, name: str, nbytes: int, dtype: str, shape, strides) -> None:
    for entry in pb.getall(execution, 4):
        fields = pb.decode(entry[2])
        if pb.getb(fields, 1) != name.encode():
            continue
        pb.setv(fields, 2, nbytes)
        pb.setb(fields, 3, dtype.encode())
        pb.setb(fields, 4, packed(shape))
        pb.setb(fields, 5, packed(strides))
        entry[2] = pb.encode(fields)
        return
    raise SystemExit(f"rank execution has no buffer {name}")


def widen_ranks(pkg) -> None:
    """Copy rank 0 into ranks 1..3 with distinct rank and resource ids."""
    base = pkg.ranks[0]
    for rank in range(1, WORLD):
        body = copy.deepcopy(base["body"])
        pb.setv(body, 1, rank)
        for entry in pb.getall(body, 8):
            resource = pb.decode(entry[2])
            pb.setv(resource, 1, pb.getv(resource, 1) + 1000 * rank)
            entry[2] = pb.encode(resource)
        signed = copy.deepcopy(base["signed"])
        pb.setv(signed, 2, rank)
        pb.setb(signed, 3, pb.encode(body))
        pkg.ranks.append(
            {
                "signed": signed,
                "body": body,
                "deployment": base["deployment"],
                "rank": rank,
            }
        )


def patch_catalog(
    dep, ranks, *, token_map_shift: int = 0, width: int = WORLD, packed_tokens: int | None = None
) -> None:
    """Rewrite the mailbox Engram table into a host-hashed catalog table."""
    if packed_tokens is None:
        packed_tokens = PACKED_TOKENS
    engram = pb.m(dep, 7)
    if engram is None:
        raise SystemExit("base package declares no Engram table")
    # A token map over every byte-level id.  Raw ids outside the map are DEAD,
    # so map every id the fixture tokenizer can emit to a live compressed id.
    token_map = [
        (token + token_map_shift) % COMPRESSED_VOCAB
        for token in range(TOKEN_MAP_ENTRIES)
    ]
    pb.setb(engram, 1, packed(token_map))
    pb.setv(engram, 2, 2)
    pb.setv(engram, 3, COMPRESSED_VOCAB)
    table_entry = pb.getall(engram, 4)[0]
    table = pb.decode(table_entry[2])
    orders = [2] * 8 + [3] * 8 + [4] * 8
    pb.setmsg(
        table,
        7,
        [
            [1, 0, 1],  # XOR_MODULO: a host-hashed token-mapped catalog
            [2, 2, packed(orders)],
            [3, 2, packed([1, 3, 5, 7])],
            [4, 2, packed([2] * CANONICAL_HEADS)],
            [5, 2, packed(range(CANONICAL_HEADS))],
        ],
    )
    table_entry[2] = pb.encode(table)
    pb.setmsg(dep, 7, engram)

    # The graph buffers stage packed_tokens x CANONICAL_HEADS rows. Every
    # other signed fact (48 rows, 256-wide FP8 weights, 8-byte scales) stays.
    for rank in ranks:
        execution = pb.m(rank["body"], 14)
        set_buffer(
            execution,
            "ple_weights",
            packed_tokens * CANONICAL_HEADS * 256,
            "uint8",
            [packed_tokens * CANONICAL_HEADS, 256],
            [256, 1],
        )
        set_buffer(
            execution,
            "ple_scales",
            packed_tokens * CANONICAL_HEADS * 8,
            "uint8",
            [packed_tokens * CANONICAL_HEADS, 8],
            [8, 1],
        )
        set_buffer(
            execution,
            "ple_hashes",
            packed_tokens * CANONICAL_HEADS * 8,
            "int64",
            [packed_tokens, CANONICAL_HEADS],
            [CANONICAL_HEADS, 1],
        )
        set_buffer(
            execution,
            "ple_requests",
            (packed_tokens * CANONICAL_HEADS + 1) * 8,
            "int64",
            [packed_tokens * CANONICAL_HEADS + 1],
            [1],
        )
        pb.setmsg(rank["body"], 14, execution)


def declare_speculation(dep) -> None:
    """Declare the fixture's `speculative1x4` graph as the MTP ladder."""
    serving = pb.m(dep, 4)
    pb.setb(serving, 11, packed([1, 4]))
    pb.setv(serving, 12, 4)
    pb.setb(serving, 14, b"mtp")
    pb.setv(serving, 24, PACKED_TOKENS)
    pb.setmsg(dep, 4, serving)


def add_graph(pkg, dep, name: str, contract_kind: int, exec_kind: str) -> None:
    """Clone decode1's signed shape under another name and operation.

    The fixture is a shape carrier, not a model: the cloned graph reads the
    same state/page buffers and lets the harness plan a dense prefill, a
    restore and a snapshot ladder against a package that declares them. The
    real package's graphs are the better test; this fixture only makes the
    stages reachable in CI.
    """
    serving = pb.m(dep, 4)
    model = pb.decode(pb.getb(serving, 3))
    source = next(
        entry
        for entry in pb.getall(model, 6)
        if pb.getb(pb.decode(entry[2]), 1) == b"decode1"
    )
    clone = copy.deepcopy(source)
    fields = pb.decode(clone[2])
    pb.setb(fields, 1, name.encode())
    pb.setv(fields, 8, contract_kind)
    clone[2] = pb.encode(fields)
    model.append(clone)
    pb.setb(serving, 3, pb.encode(model))
    pb.setmsg(dep, 4, serving)

    for rank in pkg.ranks:
        execution = pb.m(rank["body"], 14)
        source = next(
            entry
            for entry in pb.getall(execution, 5)
            if pb.getb(pb.decode(entry[2]), 1) == b"decode1"
        )
        clone = copy.deepcopy(source)
        fields = pb.decode(clone[2])
        pb.setb(fields, 1, name.encode())
        pb.setb(fields, 2, exec_kind.encode())
        clone[2] = pb.encode(fields)
        execution.append(clone)
        pb.setmsg(rank["body"], 14, execution)


def patch_frontend(pkg, dep) -> None:
    """Declare Jinja and the Qwen assistant marker, then add both assets."""
    frontend = pb.m(pkg.pkg, 6)
    if frontend is None:
        frontend = []
    pb.setv(frontend, 5, 0)  # prompt_encoder = JINJA
    pb.setmsg(pkg.pkg, 6, frontend)

    serving = pb.m(dep, 4)
    model = pb.decode(pb.getb(serving, 3))
    # The byte tokenizer's id space is the catalog's token-map width; a
    # model contract that declares fewer ids refuses the speculative catalog.
    pb.setv(model, 2, TOKEN_MAP_ENTRIES)
    contract = pb.m(model, 7)
    if contract is None:
        contract = []
    pb.setb(contract, 7, ASSISTANT_MARKER)
    pb.setmsg(model, 7, contract)
    pb.setb(serving, 3, pb.encode(model))
    pb.setmsg(dep, 4, serving)

    with open(TEMPLATE, "rb") as handle:
        template = handle.read()
    set_blob(pkg, "chat_template", template)


def build(mutate: str, out: str) -> bytes:
    pkg = Package(BASE)
    dep = pkg.deployment(0)

    # Four signed ranks and the width fields `validate_rank_set` checks.
    if mutate == "ranks3":
        world = 3
        base = pkg.ranks[0]
        for rank in range(1, world):
            body = copy.deepcopy(base["body"])
            pb.setv(body, 1, rank)
            for entry in pb.getall(body, 8):
                resource = pb.decode(entry[2])
                pb.setv(resource, 1, pb.getv(resource, 1) + 1000 * rank)
                entry[2] = pb.encode(resource)
            signed = copy.deepcopy(base["signed"])
            pb.setv(signed, 2, rank)
            pb.setb(signed, 3, pb.encode(body))
            pkg.ranks.append(
                {
                    "signed": signed,
                    "body": body,
                    "deployment": base["deployment"],
                    "rank": rank,
                }
            )
    else:
        world = WORLD
        widen_ranks(pkg)

    pb.setv(dep, 3, world)
    cluster = pb.m(dep, 5)
    if cluster is not None:
        pb.setv(cluster, 1, world)
        pb.setmsg(dep, 5, cluster)
    publisher = pb.m(pkg.pkg, 5)
    if publisher is not None:
        pb.setv(publisher, 6, world)
        pb.setmsg(pkg.pkg, 5, publisher)

    patch_frontend(pkg, dep)
    patch_catalog(
        dep,
        pkg.ranks,
        token_map_shift=1 if mutate == "engram" else 0,
    )
    set_blob(pkg, "tokenizer", byte_tokenizer())
    declare_speculation(dep)
    add_graph(pkg, dep, "prefill64", 4, "prefill")
    add_graph(pkg, dep, "restore1", 2, "restore")
    add_graph(pkg, dep, "snapshot1", 3, "snapshot")
    if mutate == "spec":
        serving = pb.m(dep, 4)
        pb.setb(serving, 11, packed([3]))
        pb.setv(serving, 12, 3)
        pb.setmsg(dep, 4, serving)
    if mutate == "template":
        current = pkg.tensors["chat_template"]
        set_blob(pkg, "chat_template", current + b"\n")
    if mutate == "tokenizer":
        text = byte_tokenizer()
        # Change one vocabulary spelling without breaking the JSON: the
        # tokenizer still parses, but its authenticated bytes and one lookup
        # key differ.
        set_blob(pkg, "tokenizer", text.replace(b'"<pad>"', b'"<pax>"', 1))

    rebuild_locations(pkg)
    pkg.tensors = {
        name: data
        for name, data in sorted(pkg.tensors.items())
        if not name.startswith("align.")
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pkg.save(out, abi5.key_der())
    data = open(out, "rb").read()
    print(
        "fixture",
        os.path.relpath(out, REPO),
        "world",
        world,
        "bytes",
        len(data),
        "sha256",
        hashlib.sha256(data).hexdigest(),
    )
    return data


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mutate", choices=sorted(OUTPUTS), default="none")
    parser.add_argument("--out", default=None)
    parser.add_argument("--all", action="store_true", help="build every planted variant")
    args = parser.parse_args(argv)
    if args.all:
        for mutate, out in OUTPUTS.items():
            build(mutate, out)
        return 0
    out = args.out or OUTPUTS[args.mutate]
    build(args.mutate, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
