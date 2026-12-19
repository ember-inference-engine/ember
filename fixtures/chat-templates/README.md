# Canonical Gemma 4 chat-template fixtures

These are verbatim copies of the Google Gemma 4 `chat_template.jinja` files.
They are test fixtures, not model weights; no checkpoint data is stored here.
The chat-frontend selector pins the SHA-256 of each file. A template that only
looks like a Gemma 4 template is not accepted as canonical.

| file | source | bytes | sha256 |
|---|---|---:|---|
| `gemma4-canonical-e2b.jinja` | `/models/google/gemma-4-E2B-it/chat_template.jinja` (checkpoint) | 18,569 | `0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5` |
| `gemma4-canonical-e2b-annotated.jinja` | upstream annotated E2B asset `chat_template.google-e2b-e4b.jinja`, used by the shipped producer/control packages | 18,593 | `da76abd7d9f6d3fb5e095998c3a7d02b13d3ea0305a29270577c9086e622c153` |
| `gemma4-canonical-12b-26b.jinja` | `/models/google/gemma-4-12B-it/chat_template.jinja`; the `/models/google/gemma-4-26B-A4B-it/chat_template.jinja` file is byte-identical | 18,683 | `ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4` |

The E2B checkpoint file and the annotated E2B asset differ only by two
`{%- mark -%}` annotations, but they have different digests and are therefore
listed separately. The E2B, 12B and 26B checkpoint dialects are covered by the
three files above.
