#!/usr/bin/env python3
"""Generate CPython `repr(float)` goldens for Ember's `tojson` formatter.

This script is a development/provenance tool. It is never invoked by the Rust
test suite or by a request: the checked-in `.tsv.gz` is the golden input.

Usage:
    python3 fixtures/float-goldens/generate.py [OUTPUT.tsv.gz]

The file has one `tag<TAB>bits<TAB>repr` line per value:

* 15,028 `broad` values: finite, non-zero f64s from random 64-bit patterns;
* 105,530 `targeted` values: exact quarter-grid values (`n / 4 * 2^k`, including
  negative values and subnormals) where CPython/Rust shortest-digit tie
  breaking is most visible;
* `extra` rows for the earlier 1e+300 / 1e-07 / 1e+20 cases, the exact review
  f64 `0x43119a71d3277dad`, and notation-threshold controls.

`repr(x)` is CPython's shortest round-trip spelling and is byte-identical to
`json.dumps(x, allow_nan=True)` for finite values. Python runs only here, at
generation time.
"""
from __future__ import annotations

import gzip
import math
import random
import struct
import sys
from pathlib import Path

BROAD = 15_028
TARGETED = 105_530
SEED = 1_963_2029
EXTRA_FLOATS = [
    1e300,
    1e-7,
    1e20,
    1.0,
    0.0,
    -0.0,
    1e16,
    1e15,
    1e-4,
    1e-5,
    1e-6,
    1.5e-5,
    math.pi,
    0.1,
    1.2345678901234567,
    1.234e16,
    1234567890123456.0,
    9007199254740992.0,
    5e-324,
    1.7976931348623157e308,
    2.2250738585072014e-308,
]
EXTRA_BITS = [
    0x43119A71D3277DAD,  # 1238722067160939.25 -> CPython ...39.2
]


def bits_of(value: float) -> int:
    return struct.unpack(">Q", struct.pack(">d", value))[0]


def value_of(bits: int) -> float:
    return struct.unpack(">d", struct.pack(">Q", bits))[0]


def finite_nonzero(bits: int) -> bool:
    value = value_of(bits)
    return math.isfinite(value) and value != 0.0


def main() -> int:
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name(
        "python-float-goldens.tsv.gz"
    )
    rng = random.Random(SEED)

    broad: set[int] = set()
    while len(broad) < BROAD:
        candidate = rng.getrandbits(64)
        if finite_nonzero(candidate):
            broad.add(candidate)

    # Exact quarter-grid values: n / 4 * 2^k with an exact integer n below
    # 2^53. The sign makes the tie-breaking suite symmetric. k <= 0 keeps the
    # fractional part a quarter while still reaching subnormals.
    targeted: set[int] = set()
    while len(targeted) < TARGETED:
        n = rng.randrange(1, 1 << 53)
        k = rng.randrange(-1024, 1)
        try:
            value = math.ldexp(float(n), k - 2)
        except OverflowError:
            continue
        if rng.getrandbits(1):
            value = -value
        if math.isfinite(value) and value != 0.0:
            targeted.add(bits_of(value))

    rows: list[tuple[str, int, float]] = []
    rows.extend(("broad", bits, value_of(bits)) for bits in sorted(broad))
    rows.extend(("targeted", bits, value_of(bits)) for bits in sorted(targeted))
    seen = broad | targeted
    for value in EXTRA_FLOATS:
        bits = bits_of(value)
        rows.append(("extra", bits, value))
        seen.add(bits)
    for bits in EXTRA_BITS:
        if bits not in seen:
            rows.append(("extra", bits, value_of(bits)))
            seen.add(bits)

    payload = "".join(f"{tag}\t{bits:016x}\t{value!r}\n" for tag, bits, value in rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(filename="", mode="wb", fileobj=output.open("wb"), mtime=0) as gz:
        gz.write(payload.encode("utf-8"))

    counts = {"broad": 0, "targeted": 0, "extra": 0}
    for tag, _, _ in rows:
        counts[tag] += 1
    print(f"wrote {output} ({output.stat().st_size} bytes)")
    print(counts)
    return 0 if counts["broad"] == BROAD and counts["targeted"] == TARGETED else 1


if __name__ == "__main__":
    raise SystemExit(main())
