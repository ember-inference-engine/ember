# deepseek-recipe conformance fixtures

Frozen output of the official DeepSeek production encoder/decoder,
[`deepseek-ai/deepseek-recipe`](https://github.com/deepseek-ai/deepseek-recipe),
commit `935817c66f5d6e64838f419692545f06787e485f` (2026-10-20), used as the
oracle for `docs/history/301-recipe-conformance.md`.

The recipe project is MIT-licensed; the licence text is in `LICENSE`. The
bundled V4.1 tokenizer is a modified copy of
`deepseek-ai/DeepSeek-V4-Flash-Vision-Exp/tokenizer.json` at revision
`6821d6ad3681a4b137b066b76094fa82ebd0a380`, MIT, `Copyright (c) 2023 DeepSeek`;
its notice is in `TOKENIZER-LICENSE`. The tokenizer's only local change in the
recipe repository is id 129264: `<｜image｜>` special=true. The original
tokenizer's SHA-256 is
`81f64d1248a68ce3663e07ab3ee48b851e5df0e32d27cb98e4c9a268151e8d99`.

Files:

| file | contents |
| --- | --- |
| `corpus.json` | 75 accepted Chat Completions requests covering plain turns, system prompts, multi-turn history, assistant reasoning, tool declarations, every `tool_choice`, tool calls and results, literal marker text, unicode, reasoning effort, and output controls. |
| `streams.json` | 18 synthetic model-output token streams, each described as plain and added-vocabulary segments. |
| `encoding.json.zst` | For every corpus case: the recipe-rendered prompt, its control-token byte ranges, and the exact token ids produced by `DeepseekV41Encoding::encode` with the bundled tokenizer. |
| `stream-events.json.zst` | For every stream: the token ids and one recipe `StreamProcessor` event projection. The test applies all four chunkings (`whole`, `one`, `7`, `12345`); the projection is chunking-independent. |
| `tokenizer.json.zst` | The recipe V4.1 tokenizer used to produce both fixtures, with `added_tokens` truncated to the ids the fixtures use, plus `<｜image｜>` id 129264 (the DSV41 serving-prompt image placeholder). Base vocabulary and merge ranks are intact. |
| `SHA256SUMS` | SHA-256 of every committed fixture file, checked by `tools/recipe-fixtures/verify.sh`. |

The event projection is the concatenation of content deltas, the concatenation
of reasoning deltas, each tool name with its concatenated argument fragments,
and the finish reason. A stream whose segments are all plain spells markers with
ordinary tokens; those must stay literal text.

## Regenerate

`tools/recipe-fixtures/` is the committed generator. It builds the recipe
crates at the pinned commit (Cargo.lock pins the whole graph), reads
`corpus.json` and `streams.json`, and writes the compressed fixtures and
`SHA256SUMS`:

```sh
tools/recipe-fixtures/generate.sh          # clones the pinned recipe commit
tools/recipe-fixtures/verify.sh            # sha256sum -c the committed bytes
```

No recipe source is vendored in Ember; `encoding.py` at
`vendor/deepseek-encoder/` is the older checkpoint reference, not this oracle.

## Size budget

The fixture directory stays under 1.5 MiB. Derived JSON is stored
zstd-compressed (`-19`) and the source inputs are minified. The tokenizer is
6.4 MiB / 267,359 lines uncompressed; zstd plus the unused-added-token prune
brings it to about 1.4 MiB in one binary line. Only 496 base token ids and nine
added-token ids are exercised by the fixtures; a pruned BPE map is deliberately
not used because dropping merge ranks would change decisions on text the
fixtures do not cover.
