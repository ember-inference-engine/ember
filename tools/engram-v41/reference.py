#!/usr/bin/env python3
"""Ember's own implementation of the DSV41 Engram n-gram hash.

The rule is the checkpoint's (`inference/engram.py::NgramHashState.forward` in
the DeepSeek-V4.1-Flash-1017 release), written here from its statement and
proved by regenerating the recorded rows in `golden.json` byte for byte:

* `token_map` / `pad_token_id` / primes / offsets are signed package data. The
  multiplier table and the primes are used as given; this code never derives
  them from a seed (`np.random.default_rng(...)` is not part of the runtime
  contract, and a different table would select different trained rows).
* DEAD is `-1`. A look-back window stops at the sequence start and at any DEAD
  token; `blocked` is sticky across shifts, so an n-gram never spans a DEAD
  token. There is no EOS or segment reset.
* For each position and shift the window value is `pad` when blocked, else the
  compressed token at `position - shift`; products multiply by the signed
  multiplier, the XOR fold runs over the 2-gram, 3-gram, ... products, and each
  block's column ids are `rolling % prime + offset` over the flat prime list.
* The offset list is the exclusive prefix sum of the flat primes, so column
  `c` sits at `sum(primes[:c])`.

`golden.py` is Ember's test-vector emitter; `golden.json` is the recorded
output. The runtime contract is that the Rust hash and this oracle agree on
every recorded position and column.
"""

from __future__ import annotations

DEAD = -1


def offsets_from_primes(primes: list[int]) -> list[int]:
    """Exclusive prefix sums over the flat per-layer prime list."""
    offsets: list[int] = []
    total = 0
    for prime in primes:
        offsets.append(total)
        total += prime
    return offsets


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    divisor = 3
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 2
    return True


def find_next_prime(start: int, seen: set[int]) -> int:
    """Smallest prime above `start` not in `seen`; adds it to `seen`."""
    candidate = start + 1
    while candidate in seen or not _is_prime(candidate):
        candidate += 1
    seen.add(candidate)
    return candidate


def layout_primes(
    vocab_base: int, n_ngram_blocks: int, heads: int, layers: int
) -> list[list[list[int]]]:
    """Ascending, never-reused primes across the whole model, per layer/block."""
    seen: set[int] = set()
    layout: list[list[list[int]]] = []
    for _ in range(layers):
        blocks: list[list[int]] = []
        for _ in range(n_ngram_blocks):
            block: list[int] = []
            current = vocab_base - 1
            for _ in range(heads):
                current = find_next_prime(current, seen)
                block.append(current)
            blocks.append(block)
        layout.append(blocks)
    return layout


def _window(
    compressed: list[int], pad: int, position: int, max_ngram: int
) -> list[int]:
    """The look-back window, with `pad` wherever a DEAD token blocks it."""
    window: list[int] = []
    blocked = False
    for shift in range(max_ngram):
        if position >= shift:
            source = compressed[position - shift]
            blocked = blocked or source == DEAD
        else:
            blocked = True
            source = pad
        window.append(pad if blocked else source)
    return window


def forward(
    token_map: list[int],
    pad_token_id: int,
    input_ids: list[int],
    dead: list[bool] | None,
    multipliers: list[int],
    primes: list[list[list[int]]],
) -> list[list[int]]:
    """Row ids for one sequence, `[position][column]`, column = block*heads+head.

    `primes` is `[n-gram block][head]` for ONE layer. Positions before the
    sequence start hash with `pad`, never DEAD.
    """
    max_ngram = len(multipliers)
    pad = token_map[pad_token_id]
    compressed = [
        DEAD if dead is not None and dead[position] else token_map[token]
        for position, token in enumerate(input_ids)
    ]
    offsets = offsets_from_primes([prime for block in primes for prime in block])

    rows: list[list[int]] = []
    for position in range(len(input_ids)):
        window = _window(compressed, pad, position, max_ngram)
        rolling = window[0] * multipliers[0]
        row: list[int] = []
        for block in range(1, max_ngram):
            rolling ^= window[block] * multipliers[block]
            row.extend(rolling % prime for prime in primes[block - 1])
        rows.append([value + offset for value, offset in zip(row, offsets)])
    return rows


if __name__ == "__main__":
    # Shape check against the checkpoint's declared geometry
    # (`config.json`: engram_layer_ids [1, 14], engram_vocab_size 16_000_000,
    #  engram_max_ngram_size 4, engram_n_heads 8, engram_pad_id 2,
    #  engram_compressed_vocab_size 99_092,
    #  engram_num_embeddings [384_006_168, 384_016_682]).
    primes = layout_primes(16_000_000, 3, 8, 2)
    for layer, blocks in enumerate(primes):
        flat = [prime for block in blocks for prime in block]
        print(
            f"layer {layer}: first prime {flat[0]}, last {flat[-1]}, "
            f"implied rows {offsets_from_primes(flat)[-1] + flat[-1]}"
        )
