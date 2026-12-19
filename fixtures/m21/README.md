# M21 conformance seeds

Small, synthetic, deterministic packages used by `tools/m21/`. They contain no
model weights. The fixtures carry only public publisher profiles. The harness
scripts contain deterministic test-only Ed25519 seeds that are public by
construction: they are published in `tools/m21/sem.py` and
`tools/m21/format4_seed.py`, are not secrets, and are not used by any real
publisher. Both publisher profiles are `development: true` with namespace
`local-development`, and no private signing material for a real publisher is
committed.

| file | format | bytes | sha256 |
|---|---|---:|---|
| `payload2-abi5.safetensors` | payload format 2, ABI 5 / prepared contract 3 | 24,594 | `96b7ab419ecfe1df6e35c560427f806faecf1afea35df654a5f06e602f1e1f2f` |
| `payload2-publisher.json` | public `local-development` publisher profile for the ABI5 seed | 457 | `c5034c08735e357a7c1eccf9a94fa52d1b130d2f7ab5c16c7fcf8c62943f6e4b` |
| `format4-abi4.safetensors` | format 4, ABI 3 / four signed sections | 594 | `38f31afe0f8e0ca1ffd2d50c70f1b8ecc6e22f610dd2754be12790c02e834330` |
| `format4-publisher.json` | public `local-development` publisher profile for the format-4 seed | 351 | `a8690329503f144cc0c4301b6e64f235db4347821e4ae7fb47a52b6c2626dea8` |

The ABI5 seed is one deployment / one rank with a fixed allocation, a
runtime-sized state pool, a runtime-sized KV plane, three disjoint initializers,
a cubin resource (`id 7`), a graph resource (`id 8`), two module globals, a
declared graph, execution buffers, EOS ids, and a `tokenizer` frontend asset.
It deliberately carries no startup tuning graph so `ember load` can reach the
CUDA-feature boundary on a CPU-only build. The ABI4 seed is a signed four-section
manifest with one directory record and no allocations; it proves the legacy
carrier still parses, verifies and plans.

Provenance:

- Flare schema/reference: `NVIDIA/spark-local-inference` @
  `90b5c6d3de9bd5220d2c71d9fef512ad80c38fa9`.
- The ABI5 seed was emitted by a small generator built against that source's
  `flare_helios::package::{container, protection, schema}` types, using the
  same 4096-byte container alignment and `flare-package-signature-v5` domain.
  Its signed publisher block was then re-signed as a `local-development` test
  profile (`development = true`, namespace and official source
  `local-development`) with the public test seed, so the reference verifier
  accepts the same profile the fixture publishes.
- The ABI4 seed is emitted by `tools/m21/format4_seed.py` (signed with
  `flare-package-signature-v4`).
- Ember base: original M21 branch point
  `340ec44369753e17311a70740481224801650c03`; the fix-9 evidence was taken on
  `35c95af5bd7e28065b8aacd7cb2d25e61f4432f0`, and the current rebase target is
  upstream/main `6676baf234c0d544748336f20716995155d66d0f`.

The publisher key fingerprints are:

- ABI5: `d7e1e084be213b01e506852af8198b9980b43e03749c67d82dcd0903f4001c77`
- ABI4: `168c59a54a0d5b6c6286758f1577df67037dc54bedfd40096a9102cc3d3e3eaa`
