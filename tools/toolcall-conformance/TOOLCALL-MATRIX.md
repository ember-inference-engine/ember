# Tool-calling conformance matrix — five model families

**Status: frozen research bar, not a conformance pass.** This cell ran on CPU only. No model weights were loaded, no GPU was touched, no official Flare parser binary or grammar-capable package was booted, and no PR was opened. A row is never marked pass here; “flawless” requires real served output at the exact package/model head.

- Date: 2026-10-31
- Ember main: `35c95af5bd7e28065b8aacd7cb2d25e61f4432f0`
- Upstream snapshot: `3444332267d36cfb76c403b0d545272e03b88777`
- Model metadata input: `57f55ee7e4fc7a5d8994f207e9824ed13fee1861f81817e771d825874de74c2b`
- Upstream input: `962cc2136ab63f047fcb6f0818ce1124691bb920c9c8e06bb4268db7419ab542`
- Corpus: `toolcall-corpus.json`, schema `five-model-toolcall-corpus/1`, version `1.0.0`
- Expectations: `expected-events.json`, schema `five-model-toolcall-expected-events/1`
- Gap map: `PARSER-GAPS.md`
- Verifier: `verify-toolcall-corpus.py`
- Hash manifest: `SHA256SUMS`

## 1. The bar in one table

| requirement | frozen bar | corpus coverage |
|---|---|---|
| no tools / neutral `tools: []` | plain text path; empty declaration is not an error | TC-001..005 |
| one call | exactly one declared function, `content:null`, `finish_reason:"tool_calls"` | TC-010..019, TC-060..069 |
| parallel calls | multiple calls with contiguous indices and unique IDs; `parallel_tool_calls:false` fails before a second call is emitted | TC-020..023 |
| repeated / duplicate names | repeated call name is legal; duplicate tool *declarations* are a typed 400 | TC-021, TC-024 |
| arguments | JSON object; empty, nested, typed, escaped, unicode; 8 MiB per-call bound; no silent coercion | TC-010..019 |
| buffered + SSE | both reconstruct the same message; all UTF-8/codepoint splits are invariant | TC-050..056 |
| malformed frames | typed failure/no-call, never a fabricated successful call | TC-030..040 |
| unknown / wrong recipient | unknown name rejected unless the runtime explicitly documents auto-unknown; an undeclared recipient-header frame is not a call | TC-031, TC-032, TC-036, TC-090 |
| refusal, not text fallback | required-tool failure, incomplete frame, invalid JSON, and parse failure are failures; never a successful call or a silent prose answer | TC-025, TC-030..040, TC-061..063, TC-068 |
| stop / EOS / max_tokens | `stop` on a complete call preserves it; a stop inside a call is an error; `length` on cap; `tool_calls` on EOS-with-call; no fabricated call on truncation | TC-060..069 |
| usage | prompt + raw committed generated tokens; total is the sum; cached is a subset; no usage on failure | TC-067, TC-069 |
| grammar / response_format / logprobs | supported combinations compose; invalid combinations are typed 400s | TC-070..073 |
| concurrency | per-lane parser/grammar state; no cross-lane call, finish, or usage; cancellation and lane reuse isolated | TC-080..084 |
| ATEM / recipient header | only where the recipe declares it; **none of these five recipes does** | TC-090 |
| official differential | rows requiring the complete official runtime are marked `differential-required` or `inferred`, never assumed | TC-019, 031, 033..036, 070, 080..084 |

Expected-row status counts at the frozen corpus (258 rows):

| column | status | rows |
|---|---|---:|
| official | `source-backed` | 180 |
| official | `inferred` | 24 |
| official | `differential-required` | 41 |
| official | `known-deviation` | 4 |
| official | `external-encoder-required` | 2 |
| official | `not-applicable` | 7 |
| Ember | `wrong-template-silent` | 88 |
| Ember | `different` | 58 |
| Ember | `typed-refusal` | 48 |
| Ember | `grammar-json-only` | 18 |
| Ember | `not-applicable-native` | 18 |
| Ember | `source-backed` | 10 |
| Ember | `partial` | 10 |
| Ember | `not-applicable` | 6 |
| Ember | `missing` | 2 |

`known-deviation` is not a pass: TC-031 records the official auto-unknown behavior that the bar rejects. `wrong-template-silent` is the largest Ember bucket because GLM and DeepSeek are misclassified as ImStart; it is a silent failure, not a typed refusal.

## 2. Family mapping

### 2.1 Declared parser/template, source-backed

| family | checkpoint | declared tool parser | template | reasoning markers | ATEM | serving role |
|---|---|---|---|---|---|---|
| DeepSeek V4.1 X4T | `DeepSeek-V4.1-Flash-X4T` | `DSML`, `tag_separator=" "` (`ignition/recipes/deepseek41/contract.py:16-18`) | **none shipped**; README points to external `encoding.py` / `deepseek-recipe` (`DeepSeek-V4.1-Flash-X4T/README.md:160-162`) | external encoder; literal thinking delimiters absent from snapshot | no | target |
| GLM 5.3 NVFP4 | `GLM-5.3-Flash-NVFP4` | `GLM_ARGUMENT_TAGS` (`ignition/recipes/glm53/contract.py:15-19`) | `chat_template.jinja`; sha256 `0c4099f3…` matches the recipe patch `source_sha256` | `<think>…</think>`; generation prompt opens `<|assistant|><think>` (`GLM-5.3-Flash-NVFP4/chat_template.jinja:141-153,259-260`) | no | target |
| GLM 5.3 DFlash2 MXFP8 | `GLM-5.3-Flash-DFlash2-MXFP8` | inherited from paired target; no parser of its own | **none**; draft-only (`GLM-5.3-Flash-DFlash2-MXFP8/README.md:21-25`) | inherits target | no | draft only |
| Qwen3.8 27B NVFP4 QAD | `Qwen3.8-27B-NVFP4-QAD` | `QWEN_CODER`, `wrapping_newlines=1`, terminal `<tool_call>` (`ignition/recipes/qwen38_dense/contract.py:12-15`) | `chat_template.jinja`; sha256 `c3cf9e34…` matches patch `source_sha256` | `<think>…</think>`; generation prompt opens `<|im_start|>assistant\n<think>\n` (`Qwen3.8-27B-NVFP4-QAD/chat_template.jinja:163-169`) | no | target |
| Qwen3.8 Flash-Next mixed | `Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD` | `QWEN_CODER`, same (`ignition/recipes/qwen38/contract.py:13-18`) | metadata template is byte-identical to the 27B template (same sha256, 8,952 bytes) | same as 27B | no | target |

### 2.2 Native tool literals

These are the exact fixture literals used by the snapshot tests; parser internals are absent, so this is declaration/test evidence, not a full grammar.

- **QwenCoder** (`helios/src/server/protocol/tests.rs:412-422`):
  - `wrapping_newlines=1`: `<tool_call><function=lookup><parameter=query>\ncafé\n</parameter></function></tool_call>`
  - `wrapping_newlines=0`: `<tool_call><function=lookup><parameter=query>café</parameter></function></tool_call>`
  - Recipe config: `wrapping_newlines=1`, `terminal_markers=["<tool_call>"]`.
- **GlmArgumentTags** (`helios/src/server/protocol/tests.rs:424-428`):
  - `<tool_call>lookup<arg_key>query</arg_key><arg_value>café</arg_value></tool_call>`
  - The shipped GLM template emits exactly this shape (`GLM-5.3-Flash-NVFP4/chat_template.jinja:49-50,157-163`).
- **Dsml** (`helios/src/server/protocol/tests.rs:430-440`):
  - no separator: `<｜DSML｜tool_calls><｜DSML｜invoke name="lookup"><｜DSML｜parameter name="query" string="true">café</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>`
  - single-space separator: `<｜DSML｜ calls><｜DSML｜ invoke name="lookup"><｜DSML｜ parameter name="query" string="true">café</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>`
  - DeepSeek recipe declares `tag_separator=" "`; the parser test accepts both spellings.
- **Xtml** (`helios/src/server/protocol/tests.rs:442-453`) is a control only; no target recipe declares it.

### 2.3 Reasoning grammar

| family | generation prompt / close | evidence |
|---|---|---|
| Qwen3.8 27B / Flash-Next | opens `<think>`; assistant template preserves `<think>reasoning</think>` before content | `Qwen3.8-27B-NVFP4-QAD/chat_template.jinja:110-120,163-169` |
| GLM 5.3 | opens `<think>`; template writes `<think>reasoning</think>` and closes it before content | `GLM-5.3-Flash-NVFP4/chat_template.jinja:141-153,259-260` |
| DeepSeek V4.1 | no Jinja template; `deepseek-recipe` handles thinking/tool calls; literal delimiters are not in the snapshot | `DeepSeek-V4.1-Flash-X4T/README.md:160-162` |
| GLM DFlash2 | no reasoning channel; draft proposes tokens | `GLM-5.3-Flash-DFlash2-MXFP8/README.md:21-25` |

## 3. Corpus structure and determinism

`toolcall-corpus.json` contains 65 model-agnostic cases. A case has a request, a semantic oracle, dimensions, and a phase. Family-native fixture bytes and expected events are in `expected-events.json`; the corpus itself does not embed one family's syntax.

- Canonical hash rule: SHA-256 over UTF-8 canonical JSON (`sort_keys=True`, separators `,` `:`, no trailing newline) of the object **without** its own hash field.
- `corpus_sha256`: `49ca7e740a586bde07ae10de49587f65f2b0339bd4f9239fdafe4bc1bf3eafb3` (regenerate after any edit; the generator is deterministic).
- `expectations_sha256`: `1da2e3cadf04b8264682b943279c64d876eb71c3c8ef427dea66a3e638c87e89`.
- Expectations pin the corpus hash, so a changed corpus cannot silently keep old expectations.
- Case order is ascending by ID; rows are case order then family order.
- No clock, RNG, model, or tokenizer is used to build fixtures. Fixture text is generated from the declared native syntax.
- The only date is `frozen_at: 2026-10-31`.

### 3.1 Split plans

| plan | meaning | status |
|---|---|---|
| `every_codepoint` | split at every Unicode scalar boundary | verifier checks reconstruction; all 178 fixture rows |
| `marker_boundaries` | byte offsets around `<tool_call>`, `</tool_call>`, `<function=`, `<parameter=`, `<arg_key>`, `<arg_value>`, DSML markers, `<think>` | 5,091 selected positions checked |
| `synthetic_token_chunks` | marker/whitespace segmentation, not tokenizer-derived | fixture-integrity only |
| `token_boundaries` | encode fixture and split at token IDs | **BLOCKED**: `tokenizer.json` is absent from `model-metadata.tar.gz`; requires a later package boot |
| `byte_boundaries` | marker-boundary byte offsets; positions inside a multibyte scalar are excluded | checked for UTF-8 validity |

The ticket asks for “splits at every token”. The metadata input contains `tokenizer_config.json` but not `tokenizer.json`, so this cell cannot derive real token boundaries without inventing them. `expected-events.json` marks `token_split_required` on TC-052 and records the missing prerequisite rather than fabricating a tokenization.

## 4. Expected event model

`expected-events.json` uses a protocol-neutral event list per family and case. The oracle is Flare's shared output pipeline; the parser crate itself is absent from the snapshot, so rows are marked `source-backed`, `inferred`, `differential-required`, `known-deviation`, `external-encoder-required`, or `not-applicable`.

| event | meaning |
|---|---|
| `message` | final buffered assistant message: role, content, optional `reasoning_content`, optional `tool_calls` |
| `role` | first Chat SSE role delta |
| `content_delta` / `reasoning_delta` | text deltas |
| `tool_begin` | `ToolBegin(index,name,id)`; indices contiguous from 0; ID generated if absent |
| `tool_arguments` | append-only fragment; concatenation must equal the call arguments string |
| `tool_end` | arguments must parse as a JSON object |
| `finish` | `stop`, `length`, or `tool_calls` (Chat); Anthropic maps to `end_turn`/`max_tokens`/`tool_use`/`stop_sequence` |
| `usage` / `usage_optional` | buffered usage; SSE usage only with `stream_options.include_usage` |
| `done` | SSE `[DONE]` |
| `error` | typed failure with no success terminal and no usage |
| `no_tool_call` | negative outcome: content or error, never a call |

Usage invariants are identical in every row:

- `prompt_tokens` equals the admitted/rendered prompt token count.
- `completion_tokens` equals the raw committed generated token count, including structural/tool-call tokens. **EOS inclusion differs**: Flare counts the committed generated count supplied by the runtime (including the EOS/stop token); Ember computes `out.len()` over non-stop output. A conformance row must state which convention it checks.
- `total_tokens == prompt_tokens + completion_tokens`.
- `prompt_tokens_details.cached_tokens == cached prefix token count` and `<= prompt_tokens`.
- Buffered replies have usage once; Chat SSE only with `include_usage`; failures/cancellations have no usage or success terminal.
- Anthropic maps `input_tokens = prompt - cached`, `output_tokens = completion`, `cache_read_input_tokens = cached`, `cache_creation_input_tokens = 0`; Responses maps `input_tokens = prompt`, `output_tokens = completion`, `input_tokens_details.cached_tokens = cached` (`helios/src/server/protocol/encode.rs:599-625`).

## 5. Per-family expected sequences (representative)

Full per-case rows are in `expected-events.json` (258 rows). These examples show the shape; every fixture is in the JSON.

### 5.1 One call, empty arguments — TC-010

| family | fixture | expected buffered message | finish |
|---|---|---|---|
| DeepSeek | `<｜DSML｜tool_calls><｜DSML｜invoke name="lookup"></｜DSML｜invoke></｜DSML｜tool_calls>` | `{"role":"assistant","content":null,"tool_calls":[{"id":"<generated>","type":"function","function":{"name":"lookup","arguments":"{}"}}]}` | `tool_calls` |
| GLM | `<tool_call>lookup</tool_call>` | same semantic message | `tool_calls` |
| Qwen 27B | `<tool_call>\n<function=lookup>\n</function>\n</tool_call>` | same semantic message | `tool_calls` |
| Qwen Flash-Next | same as Qwen 27B | same semantic message | `tool_calls` |

For SSE, the same row is `role`, one `tool_begin`/`tool_arguments`/`tool_end` triple at index 0, `finish`, optional `usage`, `done`. Argument fragmentation is append-only; the official parser emits fragments, Ember emits one complete terminal delta.

### 5.2 Parallel calls — TC-020

Fixture: two native call blocks. Expected `tool_calls` array indices 0 and 1, names `lookup` then `compute`, both argument strings JSON objects; `finish_reason:"tool_calls"`. `parallel_tool_calls:false` (TC-023) must fail on the second call before it is appended; no success terminal. Official evidence: `helios/src/server/protocol/encode.rs:480-481`, `helios/src/server/protocol/tests.rs:643-681`.

### 5.3 Malformed / truncated — TC-030, TC-033

- Open frame with no close: `ToolBegin` may have been emitted, but `finish` errors with `incomplete emitted tool call` (`helios/src/server/output.rs:128-131,791-849`). No successful `tool_calls`.
- Completed frame with invalid/truncated JSON: `ToolEnd` rejects non-object or invalid JSON (`helios/src/server/output.rs:107-126`). Qwen's string fallback for non-JSON values (`café`) creates a real risk that a truncated object is silently coerced; the parser source is absent, so TC-033 is `differential-required`. The bar is refusal.

### 5.4 Stop / EOS / max_tokens — TC-060..069

| termination | bar |
|---|---|
| EOS after a complete call | `finish_reason:"tool_calls"`; call preserved |
| EOS mid-call | error `incomplete emitted tool call`; no success terminal |
| user stop after a complete call | `finish_reason:"stop"`; call preserved; Messages reports the matched stop sequence |
| user stop inside call arguments | error; a partial emitted call cannot be retracted (`helios/src/server/output.rs:882-896`) |
| `max_tokens` after a complete call | `finish_reason:"length"`; call preserved (official maps `OutputLimit` to length even with a call) |
| `max_tokens` mid-call | `finish_reason:"length"`; no fabricated call; content may be empty or the exact partial text, never a call |
| zero budget | `finish_reason:"length"`, empty content, no call |

Ember differs at TC-064: a parsed call forces `tool_calls` over `length` (`crates/ember-cli/src/serve.rs:9017-9044`). The corpus records that as `different`, not as a pass.

### 5.5 Usage truthfulness — TC-067, TC-069

A real row must include a token trace: prompt token IDs, generated token IDs, structural/EOS IDs, and the published usage object. Without that trace, the row is `wire-model-boot`, not pass. The corpus encodes invariants only; it does not invent counts.

## 6. Official vs Ember — summary

Detailed rows and refs are in `PARSER-GAPS.md`. The table is the one-screen version.

| dimension | official Flare | Ember main 35c95af | status |
|---|---|---|---|
| native per-family parser | DSML / GLM_ARGUMENT_TAGS / QWEN_CODER selected by recipe | only a JSON-Schema `{name,arguments}` grammar; no native parser | missing/different |
| GLM/DeepSeek template | recipe-declared markers | `TemplateStyle::of` maps unknown/missing templates to `ImStart`; GLM/DeepSeek are silently prompted with Qwen markers | different (silent) |
| Qwen template | QWEN_CODER native block | ImStart renderer + system preamble + JSON grammar | different |
| `tools: []` | neutral; no tools inserted | 400 `tools must declare at least one function` | typed refusal |
| `tool_choice:"auto"` | auto may answer text or call; auto accepts unknown output names | narrowed to exactly one declared call; unknown impossible | different |
| parallel calls | default on; false fails on second | one call only; `parallel_tool_calls:true` 400 | typed refusal/missing |
| argument streaming | incremental `ToolArguments` deltas | one terminal complete delta | different |
| argument shape | must be a JSON object at `ToolEnd` | grammar permits any JSON value with `parameters:{}` | different |
| 8 MiB argument bound | enforced per call | no generated-argument bound | missing |
| tool history | rendered through native templates | 400 `tool history is not supported` | typed refusal |
| tool routes | chat, messages, responses | chat completions only | partial/typed refusal |
| `response_format` + tools | composed upstream; exact envelope not in snapshot | 400 | typed refusal/differential |
| `stop` + tools | allowed; partial-call rules | 400 | typed refusal |
| `logprobs` + tools | allowed; tool data excluded from content attribution | 400 | typed refusal |
| `thinking` + tools | allowed on the relevant surface; Chat top-level `thinking` is not a decoded Chat control | 400 | typed refusal/differential |
| required zero calls | finish error | grammar makes zero unreachable; a non-tool package is not the same path | different |
| usage EOS | runtime-generated count includes committed EOS/stop | `out.len()` excludes the stop token | different |
| capability gate | frontend declaration + package | signed `Facts.f12` + trio + consumer + `--contract` + `!mtp` | extra gate |
| ATEM/recipient | only Muse-Spark test; no target recipe | no recipient path | not applicable |
| GLM DFlash2 pairing | README pairs draft with GLM; snapshot wires DFlash2 only for Qwen dense; GLM uses MTP | no GLM DFlash2 wiring | missing |

## 7. Execution separation: what ran, what did not

### 7.1 Executed in this cell (CPU, no model)

`verify-toolcall-corpus.py` checks:

- canonical SHA-256 of both JSON artifacts;
- 65 unique cases / 258 unique rows;
- all 55 dimensions covered;
- 1,408 source references resolve to files and line ranges;
- 178 fixture texts re-parse from their declared native markers to the semantic bar;
- 5,091 selected UTF-8 split positions reconstruct the fixture;
- every buffered/SSE expected sequence reconstructs its call and finish/usage rules;
- every Ember `typed-refusal` row carries a 400 expectation.

Verifier output at the frozen corpus: **0 errors**. This is corpus integrity, not runtime conformance.

### 7.2 Source-backed but not booted

- Ember request-admission decisions are derived from `grammar_serve.rs` and its unit tests; no package with `Facts.f12` was booted.
- Ember's template classification is source-derived: `chat.rs:126-160` maps GLM/DeepSeek to `ImStart`; `serve.rs:6786-6795` supplies the package template or default. No real GLM/DeepSeek package was run through it.
- Ember's terminal tool SSE shape is backed by a loopback tail test (`serve.rs:21567-21613`), not a full `chat_input → chat_reply` server loopback.

### 7.3 Not run — requires a later model boot

- Real served output for any of the five families, including token IDs and actual tool frames.
- Real tokenizer-derived split positions (no `tokenizer.json` in the metadata input).
- Official Flare parser behavior where its parser/contract crate is absent from the snapshot.
- GPU mask application, bit order, mixed live grammar/plain lanes, speculative draft acceptance with a tool lane.
- Usage counts, logprob values, and exact rendered prompt token counts.
- Official differential rows marked `differential-required` or `known-deviation`.

No row in this file or in `expected-events.json` is a “PASS”. The only claims are source facts and corpus-integrity checks.

## 8. Official-runtime differential program (later)

For each target, boot the official runtime with the checkpoint's own recipe/package and replay the corpus. Required rows:

1. Buffered and SSE for TC-010, TC-013, TC-020, TC-030, TC-033, TC-062, TC-064, TC-065.
2. One native frame per family in both raw-token and text-piece paths; selected byte splits around every declared marker.
3. TF-031 auto-unknown behavior; TF-032 required-unknown; TF-034 extra close; TF-035 contradictory names.
4. TC-070..077 combinations, including typed refusal vs composition.
5. TC-080..084 mixed/cancelled/reused lanes and the GLM DFlash2 pairing.
6. Record: request body hash, rendered prompt or token IDs, SSE frames, finish reason, usage, parser event trace, runtime/package identity.

A differential row is scored only when its expected row is `source-backed` or when a reviewer records the observed behavior and updates the row with a new corpus version. `known-deviation` rows (auto-unknown) are already a bar failure even if the official runtime accepts them.

## 9. Artifact hashes

Run `sha256sum -c SHA256SUMS` in the artifact directory. The manifest covers:

- `toolcall-corpus.json`
- `expected-events.json`
- `TOOLCALL-MATRIX.md`
- `PARSER-GAPS.md`
- `verify-toolcall-corpus.py`
- the two input archives

The corpus and expectations additionally carry canonical content hashes inside the JSON, so a byte-level edit that preserves formatting is still detected by the verifier.

## 10. Limits and non-claims

- No GPU, no model-weight download/copy, no model boot, no PR/merge.
- No claim that Ember or Flare is conformant; no claim that any family has “zero known failures”.
- No claim about parser grammar beyond declarations and tests; `crate::output::chatml/tagged`, `crate::model::contract`, and `ignition.preparation.contract` are absent from the snapshot.
- No claim that ATEM applies to these families; only the ignored Muse-Spark recipient test uses it.
- No claim that DeepSeek’s missing Jinja template is recoverable from the metadata input; the external encoder is not shipped.
- No claim that the GLM DFlash2 draft is wired to the GLM target in this snapshot; the snapshot’s DFlash2 wiring is for Qwen3.8-27B dense, and GLM uses MTP.

## Appendix A — case index

| case | category | exec | dimensions |
|---|---|---|---|
| TC-001 | no-tools | wire-model-boot | no_tools, buffered |
| TC-002 | no-tools | wire-model-boot | no_tools, sse, stream-split |
| TC-003 | neutral-tools | request-admission | neutral_empty_tools, buffered |
| TC-004 | neutral-tools | request-admission | neutral_empty_tools, buffered |
| TC-005 | neutral-tools | wire-model-boot | tool_choice_none, buffered |
| TC-006 | reasoning | wire-model-boot | reasoning, buffered |
| TC-007 | reasoning | wire-model-boot | reasoning, one_call, buffered |
| TC-010 | one-call | wire-model-boot | one_call, empty_arguments, buffered |
| TC-011 | one-call | wire-model-boot | one_call, unicode_arguments, buffered |
| TC-012 | one-call | wire-model-boot | one_call, unicode_arguments, escapes, buffered |
| TC-013 | one-call | wire-model-boot | one_call, nested_arguments, buffered |
| TC-014 | one-call | wire-model-boot | one_call, empty_arguments, buffered |
| TC-015 | one-call | wire-model-boot | one_call, typed_arguments, buffered |
| TC-016 | one-call | wire-model-boot | one_call, prose_before, prose_after, buffered |
| TC-017 | one-call | generated-fixture | one_call, argument_bound, generated_fixture |
| TC-019 | one-call | fixture-integrity | one_call, literal_markers_in_arguments, buffered |
| TC-020 | parallel | wire-model-boot | parallel_calls, buffered |
| TC-021 | parallel | wire-model-boot | parallel_calls, repeated_names, buffered |
| TC-022 | parallel | wire-model-boot | parallel_calls, buffered |
| TC-023 | parallel | fixture-integrity | parallel_calls, parallel_disabled, buffered |
| TC-024 | request-controls | request-admission | duplicate_names, typed_refusal |
| TC-025 | request-controls | wire-model-boot | required_zero_calls, refusal_not_text, buffered |
| TC-026 | request-controls | fixture-integrity | named_mismatch, refusal_not_text, buffered |
| TC-030 | malformed | fixture-integrity | malformed_frame, truncated_frame, refusal_not_text |
| TC-031 | malformed | fixture-integrity | unknown_name, auto_unknown, refusal_not_text |
| TC-032 | malformed | fixture-integrity | unknown_name, required_zero_calls, refusal_not_text |
| TC-033 | malformed | fixture-integrity | truncated_arguments, malformed_frame, refusal_not_text |
| TC-034 | malformed | fixture-integrity | duplicate_frames, malformed_frame, refusal_not_text |
| TC-035 | malformed | fixture-integrity | contradictory_frames, malformed_frame, refusal_not_text |
| TC-036 | malformed | fixture-integrity | wrong_recipient, unknown_frame, refusal_not_text |
| TC-037 | malformed | wire-model-boot | prose_only, required_zero_calls, refusal_not_text |
| TC-038 | malformed | wire-model-boot | prose_only, buffered |
| TC-039 | malformed | fixture-integrity | truncated_frame, eos, refusal_not_text |
| TC-040 | malformed | fixture-integrity | invalid_json_arguments, malformed_frame, refusal_not_text |
| TC-050 | streaming | fixture-integrity | sse, stream_split, one_call |
| TC-051 | streaming | fixture-integrity | sse, stream_split, marker_boundaries |
| TC-052 | streaming | fixture-integrity | sse, stream_split, token_chunks |
| TC-053 | streaming | fixture-integrity | sse, buffered, stream_equality |
| TC-054 | streaming | wire-model-boot | sse, cancellation, partial_call |
| TC-055 | streaming | fixture-integrity | sse, stream_split, utf8 |
| TC-056 | streaming | fixture-integrity | sse, stream_split, prose_after |
| TC-060 | stop-eos-limit | wire-model-boot | eos, one_call, finish_reason |
| TC-061 | stop-eos-limit | fixture-integrity | eos, truncated_frame, finish_reason, refusal_not_text |
| TC-062 | stop-eos-limit | fixture-integrity | stop_strings, one_call, finish_reason |
| TC-063 | stop-eos-limit | fixture-integrity | stop_strings, truncated_frame, finish_reason, refusal_not_text |
| TC-064 | stop-eos-limit | wire-model-boot | max_tokens, one_call, finish_reason |
| TC-065 | stop-eos-limit | wire-model-boot | max_tokens, truncated_frame, finish_reason |
| TC-066 | stop-eos-limit | wire-model-boot | max_tokens, finish_reason |
| TC-067 | stop-eos-limit | wire-model-boot | usage, one_call |
| TC-068 | stop-eos-limit | wire-model-boot | required_zero_calls, eos, refusal_not_text |
| TC-069 | stop-eos-limit | wire-model-boot | usage, one_call, token_markup |
| TC-070 | combination | wire-model-boot | response_format, tools_grammar, typed_refusal |
| TC-071 | combination | wire-model-boot | logprobs, tools_grammar, typed_refusal |
| TC-072 | combination | wire-model-boot | stop_strings, tools_grammar |
| TC-073 | combination | wire-model-boot | reasoning, tools_grammar, typed_refusal |
| TC-074 | combination | request-admission | parallel_calls, typed_refusal |
| TC-075 | combination | request-admission | template_family, typed_refusal |
| TC-076 | combination | request-admission | protocol_surface, typed_refusal |
| TC-077 | combination | request-admission | tool_history, typed_refusal |
| TC-080 | concurrency | wire-model-boot | concurrency, lane_isolation, mixed_wave |
| TC-081 | concurrency | wire-model-boot | concurrency, lane_isolation, tools_grammar |
| TC-082 | concurrency | wire-model-boot | concurrency, cancellation, lane_isolation |
| TC-083 | concurrency | wire-model-boot | concurrency, lane_reuse, lane_isolation |
| TC-084 | draft | wire-model-boot | draft_pairing, lane_isolation, one_call |
| TC-090 | control | none | atem_recipient, control_not_applicable |
