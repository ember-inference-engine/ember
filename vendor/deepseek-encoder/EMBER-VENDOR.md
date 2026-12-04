# Vendored DeepSeek V4.1 encoder

This directory vendors the official DeepSeek-V4.1 prompt-encoder reference
from the `DeepSeek-V4.1-Flash-1017` checkpoint release (`encoding/` in the
release; see `LICENSE` in this directory, MIT). `encoding.py` and the test
vectors are byte-identical to the release. `LICENSE` and `README.md` use LF
line endings; their text is unchanged.

- `encoding.py` — the standalone reference encoder (`encode_messages` and
  friends). Pinned by sha256
  `13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2`,
  the same pin `ember_core::dsml::ENCODING_REFERENCE_SHA256` carries.
- `README.md` — the release's own documentation of the format.
- `tests/test_input_{1..5}.json` / `tests/test_output_{1..5}.txt` — the
  official test vectors. `crates/ember-core`'s `dsml` tests render each input
  and byte-compare against its output.

Ember's Rust port is `crates/ember-core/src/dsml.rs`.
`fixtures/deepseek/encoder/deepseek_encoder.json` is an example
`deepseek-encoder/2` package asset: it names this encoder and its reference pin.
