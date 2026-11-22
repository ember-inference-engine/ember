# CPython float-repr goldens

`python-float-goldens.tsv.gz` is the CPython oracle for
`chat_jinja::python_float_repr` (the float spelling used by Jinja's `tojson`
and Python's `json.dumps`). The Rust renderer reads this file in a test; it
never invokes Python at request time.

| file | sha256 |
|---|---|
| `python-float-goldens.tsv.gz` | `cdd0f4c9866865e4709f183ad4f742cc1d2581a9c6f97c254e44ec6758058226` |
| `generate.py` | `44f434dce365a1ee730f3e459fcf2ca6bf55d0bbfafa5c92ffa5490bf048b0c1` |

Each line is `tag<TAB>f64-bits<TAB>CPython-repr`:

| tag | rows | values |
|---|---:|---|
| `broad` | 15,028 | finite, non-zero f64s from random 64-bit patterns |
| `targeted` | 105,530 | exact quarter-grid values (`n / 4 * 2^k`) including negatives and subnormals, where shortest-digit tie breaking differs |
| `extra` | 22 | the exact binary value `0x43119a71d3277dad`, `1238722067160939.25`, the earlier `1e+300`/`1e-07`/`1e+20`, notation thresholds, integral floats, `-0.0`, max/min normal and `5e-324` |

The regression is
`chat_jinja::tests::python_float_broad_and_targeted_goldens_have_zero_mismatches`.
It requires exactly 15,028 broad rows, exactly 105,530 targeted rows, and zero
observed/expected differences.

Regenerate (development only, with CPython 3.x):

```sh
python3 fixtures/float-goldens/generate.py
```

The gzip header has a zero mtime, so the checked-in hash is reproducible from
the script and the seed it records.
