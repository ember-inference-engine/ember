# Frozen tool-calling conformance runner

This directory vendors the frozen artifacts from
`/artifacts/five-model-goal/toolcalling/` so the CPU runner is reproducible from
the repository alone:

| file | sha256 |
|---|---|
| `toolcall-corpus.json` | `49b3ecb64571e00be47461da6d447513eec7859f2d3a438195307e3777d2b3e4` |
| `expected-events.json` | `318b1782f297f44018389485608471163edc784a8e984a64e7fa21cc914bd105` |

`SHA256SUMS` covers the vendored files; `SHA256SUMS.artifact` is the original
manifest, which also names the two input archives and the research documents.
The archives are not vendored (they are inputs, not runtime fixtures).

Run:

```sh
tools/toolcall-conformance/run.sh [REPORT_JSON]
```

The Rust test is `ember-cli`'s `toolcall_conformance::frozen_corpus_conformance`.
It checks the file hashes, the 258 rows, all native parser fixtures at every
recorded split, the request-admission outcomes, family selection from the
shipped Qwen/GLM templates, the DeepSeek external-encoder refusal and the
generated 8 MiB boundary. The report has one row per frozen artifact row and
states every remaining `differential-required` / `external-encoder-required`
row explicitly.

**Claim boundary:** CPU parser/template/admission conformance only. No served
model, no official-runtime differential, no GPU and no speed claim.
