#!/usr/bin/env python3
"""Test-sign the #998 C_rank=32 descriptor census on the equiv four-rank carrier.

Usage: python3 tools/equiv/build_dpep_catalog.py /path/to/model.safetensors
This is a descriptor fixture, not an export. No production graph bytes, timings,
weights or model-specific upload bindings are represented here.
"""
import argparse
from pathlib import Path

import build_fixture as f
from build_fixture import pb


def catalog():
    # c96520/c96546/c97124; recipes 4c2cb9e5e321, runtime 307e6951.
    prefill = (("prefill", 4), ("terminal_prefill", 14))
    for t in (128, 256, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096):
        for kind, op in prefill:
            if op == 4 or t != 128:
                yield f"{kind}{t}", kind, op, 1, t, 0, None
    for t, batches in ((512, (4,)), (1024, (4, 8)), (2048, (4, 8, 16)), (4096, (4, 8, 16, 32))):
        for b in batches:
            for (kind, op), prefix in zip(prefill, ("packed_prefill", "terminal_packed_prefill")):
                yield f"{prefix}{b}x{t}", kind, op, b, t, t, None
    for b, budgets in ((1, (2, 4, 8)), (2, (3, 7, 16)), (4, (5, 13, 32)),
                       (6, (7, 18, 29, 48)), (8, (9, 24, 64)), (12, (13, 21, 35, 58, 96)),
                       (16, (17, 28, 47, 78, 128)), (24, (25, 57, 128)), (32, (33, 65, 128))):
        yield f"speculative{b}x1", "speculative", 8, b, 1, b, 0
        for kind, op in (("init", 1), ("restore", 2), ("snapshot", 3), ("resume", 6)):
            yield f"{kind}{b}", kind, op, b, 1, 0, None
        for p in budgets:
            d = min(7, p - 1)
            yield f"packed-speculative{b}x8-drafts{d}-tokens{p}", "speculative", 8, b, 8, p, d
    for t in (576, 1152, 2304, 4608, 9216):
        yield f"vision{t}", "vision", 7, 1, t, 0, None


def templates(container, number):
    rows = {pb.getb(pb.decode(raw), 1): raw for _, _, raw in pb.getall(container, number)}
    pb.delall(container, number)
    return rows


def append(container, field, msg):
    container.append([field, 2, pb.encode(msg)])


def build(path):
    pkg = f.Package(f.OUT)
    dep = pkg.deployment()
    prep = [[1, 0, 1]]
    for key, arm, value in ((b"tensor_parallel", 3, 4), (b"dp_ep", 1, 1), (b"max_concurrency", 3, 32)):
        append(prep, 8, [[1, 2, key], [2, 0, 1], [3, 2, pb.encode([[arm, 0, value]])]])
    pb.setmsg(dep, 10, prep)
    serving = pb.m(dep, 4)
    state_rows = 1 + 32 * 8 + pb.getv(serving, 8)
    for field, value in ((5, 4096), (7, state_rows), (16, 32), (24, 128)):
        pb.setv(serving, field, value)
    pb.setb(serving, 11, f.packed([1, 8]))
    pb.delall(serving, 12)  # width-one continuation and width-eight complete rounds
    model = pb.m(serving, 3)
    # DSV41 vision contract at C32 (docs/history/349-dsv41-vision.md §1.2).
    patches = [t for _, _, op, _, t, _, _ in catalog() if op == 7]
    pb.setmsg(model, 4, [[1, 0, 4096], [2, 0, 4], [3, 0, 9],
                         [4, 2, f.packed(patches)], [5, 0, 4]])
    semantic = templates(model, 6)
    for name, _, op, _, _, _, drafts in catalog():
        row = pb.decode(semantic[b"speculative1x4" if drafts is not None else b"decode1"])
        pb.setb(row, 1, name.encode())
        pb.setv(row, 8, op)
        if drafts is not None:
            pb.setv(row, 4, 8 if drafts else 1)
            # ABI-6 eight forward inputs; continuation uses query_lengths, the
            # draft-bearing packed program uses the immutable prefix ceiling.
            for entry in pb.getall(row, 2):
                inp = pb.decode(entry[2])
                source = pb.getv(inp, 2)
                if source >= 31 or pb.getb(inp, 1) == b"draft_page_tables":
                    row.remove(entry)
                elif drafts and source == 5:
                    pb.setb(inp, 1, b"speculative_prefix_limits")
                    pb.setv(inp, 2, 40)
                    entry[2] = pb.encode(inp)
        append(model, 6, row)
    pb.setmsg(serving, 3, model)
    pb.setmsg(dep, 4, serving)
    f.patch_catalog(dep, pkg.ranks, packed_tokens=4096)
    for rank in pkg.ranks:
        body = rank["body"]
        ex = pb.m(body, 14)
        for field, value in ((1, 6), (2, 32), (7, 8)):
            pb.setv(ex, field, value)
        phys = templates(ex, 5)
        graphs = templates(body, 11)
        for name, kind, _, b, t, p, drafts in catalog():
            key = b"speculative1x4" if drafts is not None else b"decode1"
            row = pb.decode(phys[key])
            pb.setb(row, 1, name.encode())
            pb.setb(row, 2, kind.encode())
            pb.setv(row, 4, b)
            pb.setv(row, 5, t)
            if kind != "vision":
                pb.setv(row, 10, 1)
            if p:
                pb.setv(row, 13, p)
            if drafts is not None:
                for field, value in ((7, drafts), (8, t), (14, drafts)):
                    pb.setv(row, field, value)
            append(ex, 5, row)
            graph = pb.decode(graphs[key])
            pb.setb(graph, 1, name.encode())
            append(body, 11, graph)
        f.set_buffer(ex, "completion_records", 2*32*24*8, "int64", [2, 32, 24], [32*24, 24, 1])
        f.set_buffer(ex, "completion_speculative_survival", 2*32*7*4, "float32", [2, 32, 7], [32*7, 7, 1])
        f.set_buffer(ex, "request_pending_token", 32*8, "int64", [32], [1])
        f.set_buffer(ex, "request_state_rows", 32*8*8, "int64", [32, 8], [8, 1])
        f.set_buffer(ex, "state_pool", state_rows*64, "int8", [state_rows*64], [1])
        for name, base_name in (("proposal_confidence", "completion_speculative_survival"),
                                ("speculative_prefix_limits", "query_lengths")):
            buf = next(pb.decode(raw) for _, _, raw in pb.getall(ex, 4)
                       if pb.getb(pb.decode(raw), 1) == base_name.encode())
            pb.setb(buf, 1, name.encode())
            append(ex, 4, buf)
        f.set_buffer(ex, "speculative_prefix_limits", 32*4, "int32", [32], [1])
        # Put the enlarged Engram and completion scratch after the fixture's
        # static initializers. No corresponding weight or scratch file is needed.
        next_offset = 65536
        for entry in pb.getall(ex, 4):
            buf = pb.decode(entry[2])
            ref = pb.m(buf, 6)
            if ref and pb.getb(ref, 1) == b'device-0':
                pb.setv(ref, 2, next_offset)
                next_offset += (pb.getv(buf, 2) + 255) // 256 * 256
                pb.setmsg(buf, 6, ref)
                entry[2] = pb.encode(buf)
        base = (1 + rank['rank']) << 28
        spans = {4096: (base, 32 << 20), 131072: (base + (32 << 20), 1 << 20),
                 196608: (base + (33 << 20), (state_rows*64 + 4095) // 4096 * 4096)}
        for field, addr_field in ((4, 1), (5, 4)):
            for entry in pb.getall(body, field):
                rec = pb.decode(entry[2])
                addr, size = spans[pb.getv(rec, addr_field)]
                pb.setv(rec, addr_field, addr)
                sizing = pb.m(rec, 6) if field == 5 else None
                if sizing:
                    pb.setv(sizing, 3, state_rows)
                    pb.setmsg(rec, 6, sizing)
                else:
                    pb.setv(rec, 2, size)
                entry[2] = pb.encode(rec)
        pb.setmsg(body, 14, ex)
    pkg.save(str(path), f.abi5.key_der())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    build(parser.parse_args().out)
