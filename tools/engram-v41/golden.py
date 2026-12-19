#!/usr/bin/env python3
"""Emit golden hash vectors for the Rust engram tests.

Runs `reference.py` (Ember's own implementation of the checkpoint's
`NgramHashState.forward` rule) over the synthetic geometry the Rust tests
build,
and prints a Rust array literal. The geometry mirrors the DSV41 shape at 1/100k
scale: two layers (1, 14), 3 n-gram blocks x 8 heads = 24 columns, primes
ascending from 101, never reused; multipliers are arbitrary odd constants
(a real package signs its NumPy-derived ones — the runtime uses the signed
values and must not regenerate them).
"""

from __future__ import annotations

import json

import reference

LAYERS = [1, 14]
PRIME_BASE = 101
HEADS = 8
BLOCKS = 3  # 2-, 3-, 4-gram
TOKEN_MAP_LEN = 64
PAD_TOKEN_ID = 2

MULTIPLIERS = [0x0003_0000_0000_0001, 0x0001_2345_6789_abcd, 0x0000_00ff_fffe_0001, 0x0000_5555_5555_5555]
# layer 14 hashes differently, like the reference's per-layer RNG
MULTIPLIERS_14 = [0x0000_0c0c_0c0c_0c0d, 0x0000_aaaa_aaaa_aaab, 0x0000_00de_adbe_ef01, 0x0000_0fff_ffff_ffff]

TOKEN_MAP = [(index * 37 + 11) % 53 for index in range(TOKEN_MAP_LEN)]


def main() -> None:
    primes = reference.layout_primes(PRIME_BASE, BLOCKS, HEADS, len(LAYERS))
    doc = {
        "layers": LAYERS,
        "prime_base": PRIME_BASE,
        "heads": HEADS,
        "blocks": BLOCKS,
        "token_map": TOKEN_MAP,
        "pad_token_id": PAD_TOKEN_ID,
        "compressed_vocabulary": 53,
        "pad_compressed": TOKEN_MAP[PAD_TOKEN_ID],
        "multipliers": {str(layer): MULTIPLIERS if layer == 1 else MULTIPLIERS_14 for layer in LAYERS},
        "primes": {str(layer): [p for block in primes[i] for p in block] for i, layer in enumerate(LAYERS)},
        "cases": [],
    }
    cases = [
        # (name, ids, dead mask) — ids are raw tokenizer ids into TOKEN_MAP
        ("short", [5, 5, 5], None),
        ("start-padding", [40, 41, 42, 43], None),
        ("dead-current", [7, 8, 9, 10], [False, False, False, True]),
        ("dead-lookback", [7, 8, 9, 10, 11, 12], [False, False, True, False, False, False]),
        ("dead-run", [1, 2, 3, 4, 5, 6, 7], [False, True, True, True, False, False, False]),
        ("eos-no-reset", [50, 2, 51, 52, 53 % TOKEN_MAP_LEN, 54 % TOKEN_MAP_LEN, 55 % TOKEN_MAP_LEN], None),
        ("duplicates", [21, 21, 21, 21, 21], None),
        ("wrap-mixed", [0, 63, 31, 32, 63, 0, 5, 5, 17], None),
    ]
    for name, ids, dead in cases:
        per_layer = {}
        for index, layer in enumerate(LAYERS):
            rows = reference.forward(
                TOKEN_MAP,
                PAD_TOKEN_ID,
                ids,
                dead,
                MULTIPLIERS if layer == 1 else MULTIPLIERS_14,
                primes[index],
            )
            per_layer[str(layer)] = rows
        doc["cases"].append({"name": name, "ids": ids, "dead": dead, "rows": per_layer})
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
