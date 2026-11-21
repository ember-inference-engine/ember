# `fixtures/repro` — the committed recipe and its pinned inputs

`recipe.json` is a signed `flare.repro.recipe.v1` document: every input below
is pinned by relative path, SHA-256 and byte count; the plan flag set, kernel
stamp, publisher namespace and seed reference are in the same signed body. The
Ed25519 signature covers the compact, key-sorted JSON body without the
`signature` key.

| file | role | provenance |
|---|---|---|
| `checkpoint.bin` | 4,096-byte deterministic storage input | generated for this fixture (not a model) |
| `config.json` | model/config pin | generated for this fixture |
| `graph-decode1.bin` | one decode graph | copy of `../graph-28-decode1.bin` |
| `rmsnorm_kernel.cubin` | one CUDA cubin (1,141,032 B) | extracted from a published package, module `rmsnorm_kernel`, sha256 `82bf3344…` |
| `tokenizer.json` | minimal tokenizer asset | generated for this fixture |
| `chat_template.jinja` | minimal chat asset | generated for this fixture |
| `publisher.json` | public publisher profile (no private key) | derived from the recipe's seed reference |

The private seed is **not** in git. Supply it through `--seed-file` or a
`--seed-store` directory whose `<seed_ref>.hex` or `<seed_ref>.bin` entry holds
it.

Rebuild and check:

```sh
cargo build --release -p ember-cli --bin ember
target/release/ember recipe verify \
    fixtures/repro/recipe.json --publisher fixtures/repro/publisher.json
target/release/ember pack fixtures/repro/recipe.json \
    --seed-store <seed-dir> --publisher fixtures/repro/publisher.json \
    --out /tmp/m11-pkg.safetensors --repro-check
```

The package is a format-valid signed v4 assembly, not a servable model: there is
no catalog/kernel launch table and the checkpoint is a fixture, not weights.
The reproducibility claim is about the recipe→bytes pipeline.
