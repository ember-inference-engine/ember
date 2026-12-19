# Vendored DeepSeek V4.1 encoder

This directory vendors the official DeepSeek-V4.1 prompt-encoder reference
from the `DeepSeek-V4.1-Flash-1017` checkpoint release (`encoding/` in the
release; see `LICENSE` in this directory, MIT). `encoding.py` and the test
vectors are byte-identical to the release; `LICENSE` and `README.md` carry
only a CRLF-to-LF line-ending normalization so the repo's whitespace gate
passes - their text is unchanged.

- `encoding.py` — the standalone reference encoder (`encode_messages` and
  friends). Pinned by sha256
  `13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2`,
  the same pin `ember_core::dsml::ENCODING_REFERENCE_SHA256` carries.
- `README.md` — the release's own documentation of the format.
- `tests/test_input_{1..5}.json` / `tests/test_output_{1..5}.txt` — the
  official test vectors. `crates/ember-core`'s `dsml` tests render each input
  and byte-compare against its output.

Ember's Rust port is `crates/ember-core/src/dsml.rs`; the golden corpus the
CI compares against lives in `crates/ember-core/tests/chat_goldens/dsv41/`
and is regenerated from this reference by `tools/chat-goldens/generate.py`.

`fixtures/deepseek-encoder/deepseek_encoder.json` is the asset document a
package carries (`deepseek-encoder/2`): it names this encoder and its
reference pin, and is what an `ember-repro` recipe pins under
`assets.deepseek_encoder`.

No GPU or real-package claim is made against these bytes: the real DSV41
package's own encoder asset (if it ships one) must be probed before the
vendored encoder is claimed equivalent to what the publisher serves.
