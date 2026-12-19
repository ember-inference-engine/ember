# `fixtures/repro` — the committed recipe and its pinned inputs

`recipe.json` is the signed artifact for the M11 cross-cell rebuild. It is a
`flare.repro.recipe.v1` document: every input below is pinned by relative path,
SHA-256 and byte count; the plan flag set, kernel stamp, publisher namespace and
seed reference are in the same signed body. The Ed25519 signature covers the
compact, key-sorted JSON body without the `signature` key.

| file | role | provenance |
|---|---|---|
| `checkpoint.bin` | 4,096-byte deterministic storage input | generated for this fixture (not a model) |
| `config.json` | model/config pin | generated for this fixture |
| `graph-decode1.bin` | one real decode graph | copy of `../graph-28-decode1.bin` |
| `rmsnorm_kernel.cubin` | one real CUDA cubin (1,141,032 B) | extracted from `/models/flarepack-latest/qwen3-0.6b`, module `rmsnorm_kernel`, sha256 `82bf3344…` |
| `tokenizer.json` | minimal tokenizer asset | generated for this fixture |
| `chat_template.jinja` | minimal chat asset | generated for this fixture |
| `publisher.json` | public publisher profile (no private key) | derived from the seed reference `m11-dev` |

The private seed is **not** in git. Provision it by name:

```sh
install -d -m 700 /artifacts/m11/seeds
# 64 hex characters, or 32 raw bytes in <name>.bin
test -s /artifacts/m11/seeds/m11-dev.hex
```

Rebuild and check:

```sh
CARGO_TARGET_DIR=/cache/cargo-target-m11 cargo build --release -p ember-cli --bin ember
/cache/cargo-target-m11/release/ember recipe verify \
    fixtures/repro/recipe.json --publisher fixtures/repro/publisher.json
/cache/cargo-target-m11/release/ember pack fixtures/repro/recipe.json \
    --seed-store /artifacts/m11/seeds --publisher fixtures/repro/publisher.json \
    --out /tmp/m11-pkg.safetensors --repro-check --cell <cell-name> \
    --source-commit "$(git rev-parse HEAD)"
```

The receipt records the actual build commit in `source_commit`; the recipe's own pin is recorded separately as `recipe_pinned_source_commit`.

The package is a format-valid signed v4 assembly, not a servable model: there is
no catalog/kernel launch table and the checkpoint is a fixture, not weights.
The reproducibility claim is about the recipe→bytes pipeline; the two historical
model packages are audited in `docs/history/reproducible-packages-2026-10-29.md`.
