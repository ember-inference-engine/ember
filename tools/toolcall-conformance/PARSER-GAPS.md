# Parser and template gap map — five model families

**Status: source-backed gap map, not a conformance verdict.** No model was booted. The official parser/contract source is absent from the frozen snapshot, so “official” rows are declarations and server tests, not a runtime measurement. The bar is in `TOOLCALL-MATRIX.md`; the data is in `toolcall-corpus.json` and `expected-events.json`.

- Ember pin: `35c95af5bd7e28065b8aacd7cb2d25e61f4432f0`
- Upstream pin: `3444332267d36cfb76c403b0d545272e03b88777`
- Ember refs are relative to the repository root; upstream refs are relative to the extracted snapshot.

## 0. Executive gap summary

Ember main 35c95af is **not a native tool-frame parser**. It validates an OpenAI `tools`/`tool_choice` request, compiles the selected function parameters into one JSON-Schema grammar of the form `{"name": <declared name>, "arguments": <parameters>}`, inserts a system preamble, and parses exactly one `{name,arguments}` object at finish. It has no code path that recognizes Qwen `<tool_call>`, GLM `<arg_key>/<arg_value>`, DeepSeek `<｜DSML｜…>`, or an ATEM/recipient header.

Three findings dominate:

1. **GLM and DeepSeek are silently misclassified as ImStart, not refused.** `ChatFormat` has only `ImStart`, `Gemma`, `Mistral`, `Gemma4` (`crates/ember-core/src/chat.rs:97-112`). `TemplateStyle::of` maps everything not containing `<start_of_turn>`, `<|turn>`, or `[INST]` to `ImStart` (`crates/ember-core/src/chat.rs:150-158`). GLM's `<|assistant|>/<|user|>` template and DeepSeek's absent template therefore pass the tool-template gate, and `render` writes Qwen `<|im_start|>` markers (`crates/ember-core/src/chat.rs:209-307`; gate at `crates/ember-cli/src/serve.rs:10143-10152`). That is a silent wrong-prompt path, not a typed refusal, on any package whose grammar claim passes `detect`. The same misclassification affects plain chat, not just tools.
2. **Native family parsing is missing for all four serving families.** The only tool output is the JSON grammar; no DSML/GLM/QWEN_CODER parser exists. When tools are not grammar-constrained, a model that emits its native tool syntax is treated as content, not a call; if the JSON grammar completes but does not parse, Ember bails with a server-contract error (`crates/ember-cli/src/serve.rs:9032-9037`) rather than recovering the native call.
3. **The surface is narrower than the official one.** Ember is one-call-only (`crates/ember-cli/src/grammar_serve.rs:510-573`), refuses `parallel_tool_calls:true` (`:420-425`), tool history (`:488-505`), `response_format`+tools (`:426-433`), `stop`+tools (`:434-439`), `logprobs`+tools (`:440-451`), `thinking:true`+tools (`:453-457`), tools on messages/responses (`:476-486`), and `tools: []` (`:367-370`). Some are deliberate typed refusals; some are bar failures. The matrix distinguishes them.

The frozen bar expects the opposite where the official runtime supports it: native frame parsing, parallel calls, tool history, stop/logprobs/format composition, and a neutral empty `tools` array. No Ember row is a pass.

## 1. Family-by-family mapping

### 1.1 DeepSeek V4.1 Flash X4T

| aspect | official declaration | Ember main | gap |
|---|---|---|---|
| parser | `DSML`, `tag_separator=" "` (`ignition/recipes/deepseek41/contract.py:16-18`) | no DSML parser; JSON grammar only | missing |
| native frame | `<｜DSML｜tool_calls><｜DSML｜invoke name="lookup"><｜DSML｜parameter name="query" string="true">…</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>`; both separator spellings tested (`helios/src/server/protocol/tests.rs:430-440`) | never recognized | missing |
| template | **none shipped**; README points to `encoding.py`/`deepseek-recipe` (`DeepSeek-V4.1-Flash-X4T/README.md:160-162`) | `read_blob("chat_template")` fails → `TemplateStyle::default()` → `ImStart` (`crates/ember-cli/src/serve.rs:6786-6795`; `chat.rs:114-123`) | silent wrong markers |
| assistant / end markers | `<｜Assistant｜>`; `<｜User｜>`, `<｜end▁of▁sentence｜>` (`deepseek41/contract.py:16-18`) | not represented | missing |
| reasoning | external encoder; thinking mode and effort 1–100 (`README.md:57,109,160-162`) | ImStart reasoning preamble; no DeepSeek delimiters | wrong/unknown |
| EOS | `1` (`DeepSeek-V4.1-Flash-X4T/metadata/config.json:9`) | package EOS set from contract; no DeepSeek-specific claim | needs differential |
| ATEM | not declared | no recipient path | not applicable |

The corpus marks DeepSeek reasoning rows `external-encoder-required`; no literal DeepSeek thinking delimiter is invented.

### 1.2 GLM 5.3 Flash NVFP4

| aspect | official declaration | Ember main | gap |
|---|---|---|---|
| parser | `GLM_ARGUMENT_TAGS` (`ignition/recipes/glm53/contract.py:15-19`) | no GLM parser; JSON grammar only | missing |
| native frame | `<tool_call>lookup<arg_key>query</arg_key><arg_value>café</arg_value></tool_call>` (`helios/src/server/protocol/tests.rs:424-428`; template `GLM-5.3-Flash-NVFP4/chat_template.jinja:49-50,157-163`) | never recognized | missing |
| template | shipped; sha256 `0c4099f3…` matches the recipe patch source | `TemplateStyle::of` returns `ImStart` because no Gemma/Mistral marker is present (`chat.rs:150-158`) | silent wrong markers |
| reasoning | `<think>…</think>`; generation prompt `<|assistant|><think>` (`template:141-153,259-260`) | ImStart preamble; no `<|assistant|>` | wrong |
| EOS | `[154820, 154827, 154829]` (`GLM-5.3-Flash-NVFP4/generation_config.json:48-52`) | package stop set; no family-specific claim | needs differential |
| ATEM | not declared | no recipient path | not applicable |

Non-string GLM arguments are inferred, not proven: the template serializes non-strings with `tojson` (`template:163`), but the parser implementation is absent. The corpus therefore marks nested/typed GLM rows `inferred` and requires a differential.

### 1.3 GLM 5.3 DFlash2 MXFP8 draft

| aspect | evidence | consequence |
|---|---|---|
| role | draft-only, not a standalone language model (`GLM-5.3-Flash-DFlash2-MXFP8/README.md:21-25`) | never serves a request; never owns a tool parser |
| architecture | `DFlash2DraftModel`, 5 layers, `num_target_layers: 45`, target layers `[5,14,24,33,42]` (`config.json:2-4,15-21,48`) | geometry matches the 45-layer GLM target, not Qwen 64/48 |
| parser | none; inherits target | expected events are the target's; draft emits no public content/tool events |
| snapshot wiring | DFlash2 code exists only in `ignition/recipes/qwen38_dense/dflash.py:4,37-50` and `draft_config.py:12-44`; that draft is `incoai/Qwen3.8-27B-DFlash2` with target layers `[5,19,33,47,61]` | **no GLM DFlash2 pairing exists in the snapshot** |
| GLM recipe | `glm53/recipe.py:59,80-83` uses the MTP layer; `ignition/recipes/glm53/mtp.py:6` is “Learned GLM draft layer” | GLM serving uses MTP, not this DFlash2 artifact |

The corpus row TC-084 therefore has two expectations: the GLM target's public tool call must be identical with and without the draft (differential-required), and the draft itself is `draft_only` with no public events. A GLM DFlash2 boot would need new wiring and a new differential; this snapshot does not provide it.

### 1.4 Qwen3.8 27B NVFP4 QAD

| aspect | official declaration | Ember main | gap |
|---|---|---|---|
| parser | `QWEN_CODER`, `wrapping_newlines=1`, terminal `["<tool_call>"]` (`ignition/recipes/qwen38_dense/contract.py:12-15`) | no Qwen parser; JSON grammar only | missing |
| native frame | `<tool_call>\n<function=lookup>\n<parameter=query>\nvalue\n</parameter>\n</function>\n</tool_call>` (`helios/src/server/protocol/tests.rs:412-422`; template `Qwen3.8-27B-NVFP4-QAD/chat_template.jinja:57-75,110-146`) | never recognized | missing |
| template | shipped; sha256 `c3cf9e34…` matches the recipe patch source | `TemplateStyle::of` returns `ImStart` (correct family), but `render` is a text-only reimplementation, not the template; it rejects tool calls (`crates/ember-core/src/chat.rs:1-12`) | prompt semantics differ |
| reasoning | `<think>…</think>`; generation prompt `<|im_start|>assistant\n<think>\n` (`template:163-169`) | tool-constrained turn forces thinking off; no reasoning-then-call sequence (`crates/ember-cli/src/serve.rs:10304-10311`) | different |
| tool grammar | native block; upstream parser streams argument fragments | JSON wrapper, one terminal delta, one call | different |
| nested args | upstream test parses `data>{"a":[1,true,null]}</parameter>` into an object (`helios/src/server/output.rs:500-551`) | grammar accepts nested object per `parameters` schema; shape is JSON, not native | semantically close, format different |
| EOS | `[248046, 248044]` (`Qwen3.8-27B-NVFP4-QAD/generation_config.json:4-7`) | package stop set | needs differential |
| ATEM | not declared | no recipient path | not applicable |

This is the closest family: Ember's `ImStart` classification is correct, and its JSON grammar can produce a semantically equivalent call. It is still not official parser/template parity: the prompt is a system preamble, not the Qwen `<tools>` block; tool syntax is JSON, not `<tool_call>`; one call only; no incremental argument deltas.

### 1.5 Qwen3.8 Flash-Next mixed NVFP4/MXFP8 CSF QAD

The metadata template is byte-identical to Qwen3.8-27B (`8952` bytes, sha256 `c3cf9e34…`; `Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD/metadata/chat_template.jinja`). The recipe is `ignition/recipes/qwen38/contract.py:13-18` with the same `QWEN_CODER`, `wrapping_newlines=1`, terminal `<tool_call>`. The Ember gap is identical to §1.4: correct `ImStart` classification, wrong prompt block, no native parser, one call, terminal-only streaming. Architecture/quantization (48 layers, `qwen4_exp`, NVFP4/MXFP8/CSF) does not change the tool grammar; do not infer a separate parser from the MoE name.

## 2. Cross-cutting Ember gaps with exact refs

### 2.1 Template classification

- `ChatFormat` has no GLM or DeepSeek variant (`crates/ember-core/src/chat.rs:97-112`).
- `TemplateStyle::of` maps unrecognized text to `ImStart` (`chat.rs:126-160`); missing template defaults to `ImStart` (`serve.rs:6786-6795`).
- The tool gate only rejects non-`ImStart` (`serve.rs:10143-10152`). It therefore cannot reject GLM/DeepSeek.
- Consequence: GLM/DeepSeek tool requests are accepted and prompted with Qwen `<|im_start|>` markers. Plain chat is also mis-rendered. This is the highest-impact silent failure; it is not a “typed refusal”.
- The docs’ claim that non-ImStart templates are refused (`docs/history/93-grammar-acceptance.md:321-325`) is true only for the three detected non-ImStart formats; it does not cover GLM/DeepSeek.

### 2.2 Native parser absence

- No DSML/GLM/QWEN_CODER literal appears in Ember parser code; a repo-wide search finds only docs.
- The only tool output grammar is `{name, arguments}` (`grammar_serve.rs:510-573`), parsed by `parse_tool_call` (`grammar_serve.rs:601-615`).
- Tool arguments are accepted as any JSON value at the grammar level when `parameters` is `{}`; the test accepts `[1,2]` (`grammar_serve.rs:1497-1502`). Upstream requires a JSON **object** at `ToolEnd` (`helios/src/server/output.rs:107-126,597-619`). This is a shape gap even on Ember’s own JSON path.
- `content:null` and one call are hard-coded (`grammar_serve.rs:619-631`); IDs are `call-ember-<nanos>` with no cross-response uniqueness check (`serve.rs:7649-7656`).

### 2.3 Request-surface refusals

| control | Ember behavior | source |
|---|---|---|
| `tools: []` | 400 `tools must declare at least one function` | `grammar_serve.rs:367-370` |
| `tool_choice` without `tools` | 400 even for `"none"` | `grammar_serve.rs:357-361` |
| duplicate declarations | 400 | `grammar_serve.rs:378-388` |
| `parallel_tool_calls:true` | 400 | `grammar_serve.rs:420-425` |
| `disable_parallel_tool_use` | rejected as unknown `tool_choice` key | `grammar_serve.rs:303-309` |
| `response_format` + tools (even `text`) | 400 | `grammar_serve.rs:426-433` |
| non-empty `stop` + tools | 400 | `grammar_serve.rs:332-341,434-439` |
| `logprobs`/`top_logprobs` + tools | 400 | `grammar_serve.rs:440-451` |
| `thinking:true` + tools | 400 | `grammar_serve.rs:453-457` |
| tool history | 400 | `grammar_serve.rs:488-505` |
| tools on messages/responses/completions/Ollama | 400 | `grammar_serve.rs:476-486`; `protocols.rs:2404-2427,2614-2619,318-320,2107-2118` |
| required zero calls | grammar makes zero unreachable; not the official finish error | `grammar_serve.rs:510-573`; contrast `helios/src/server/protocol/encode.rs:535-541` |

Some are deliberate and typed; the matrix still records them as bar failures where the official runtime supports the combination.

### 2.4 Argument and response bounds

- Upstream enforces an 8 MiB per-call concatenated-argument bound (`helios/src/server/output.rs:84-86,1053-1055`). Ember has no generated-argument bound; only `max_tokens` (`serve.rs:12371-12373`).
- Upstream rejects non-object `arguments` at `ToolEnd` (`output.rs:107-126`); Ember's parse accepts any JSON value (`grammar_serve.rs:601-615`; test `:1497-1502`).
- Ember's tool ID is `call-ember-<nanos>` (`serve.rs:7649-7656`); upstream requires nonempty, unique IDs (`output.rs:65-75`).
- Ember `stop` has no count/length bound (`serve.rs:7342-7351` read, `serve.rs:9319-9324` type check); upstream allows at most 4 nonempty strings / 4096 UTF-8 bytes (`helios/src/server/stops.rs:63-74`).

### 2.5 Finish reason and usage

- Ember base finish is `stop` if the lane stopped by id/string, else `length` (`serve.rs:9017-9021`). A parsed tool call overrides to `tool_calls` (`serve.rs:9039-9044`).
- Upstream maps `OutputLimit` to `length` even when a complete call exists (`helios/src/server/protocol/encode.rs:543-549`). TC-064 captures the difference.
- Ember usage uses `prompt_tokens=ids.len()`, `completion_tokens=out.len()`, `total=sum` (`serve.rs:9097-9102`). `out` excludes the terminal stop/EOS token; upstream’s `generated` is the raw committed count supplied by the runtime and includes the stop token (`helios/src/server/protocol/encode.rs:518-525,599-625`; `helios/src/server/metrics.rs:72-74`; `helios/src/server/protocol/tests.rs:1216-1239`). A usage row must state the convention.
- Ember streamed usage is the same object in a final chunk only with `stream_options.include_usage` (`serve.rs:17185-17196`); official Chat SSE usage is opt-in with a `choices:[]` chunk (`encode.rs:566-572`).

### 2.6 Streaming and cancellation

- Ember suppresses all content deltas for a tool lane (`serve.rs:11485-11489`) and emits one terminal `tool_calls` delta with complete arguments (`serve.rs:17109-17196`; test `:21567-21613`). Official emits append-only argument fragments (`helios/src/server/output.rs:552-595`; test `:565-587`).
- A truncated Ember tool stream releases partial text as a role+content chunk with `finish_reason:"length"` and no `tool_calls` (`serve.rs:21624-21655`); official drops an unconfirmed opener on `OutputLimit` and returns no call (`output.rs:845-848`). Both avoid fabricating a call; bytes differ.
- Ember cancellation is a client-gone path with no reply (`serve.rs:11618-11629`; tests `:27369-27394`). Official cancellation marks the request cancelled and publishes no later output (`helios/src/server/runtime/phase_tests.rs:3018-3110`).
- A streaming tool parse failure cannot return the documented 500: once SSE has started, `fail_for` closes instead of writing an error (`serve.rs:4146-4157,4200-4227`; docs `93:334-337`). The buffered path can return 500 (`serve.rs:9032-9037`).

### 2.7 Concurrency / lane isolation

- Per-lane grammar masks are staged per compact row; unconstrained lanes get `u32::MAX` (`serve.rs:12200-12211`; `grammar_serve.rs:714-719`).
- Admission masks/flags are per lane (`serve.rs:3356-3395,11958-11999`); offsets are row*words*4 and lane*4 (`grammar_serve.rs:720-786`).
- Slot reuse takes the lowest free slot (`serve.rs:6210-6213`); a terminal lane does not finish siblings (`serve.rs:25049-25066`).
- **Not proven:** a live mixed grammar/plain batch, device mask application, bit order, mixed lanes. `docs/history/93-grammar-acceptance.md` rates C4 `PARTIAL-CPU` (`docs/history/93-grammar-acceptance.md:398`).
- **Source discrepancy:** the single path advances the grammar lane over the EOS token (`serve.rs:3644-3655`), the batch path advances only `l.out[before..]`, excluding EOS (`serve.rs:12361-12369`). No test covers this. It could make a batch lane fail to record grammar completion at EOS.

## 3. Official baseline deviations and unknowns

These are cases where the frozen bar and the snapshot’s apparent official behavior differ, or where the parser source is absent. They are the first differential rows.

| case | bar | official snapshot evidence | status |
|---|---|---|---|
| TC-031 auto + unknown name | reject undeclared call | auto returns `missing__lookup` as a call; Chat `tool_calls`, Messages `tool_use`, Responses `completed` (`protocol/tests.rs:405-567`) | **known deviation** |
| TC-033/040 truncated JSON | reject | Qwen string fallback for `café` makes silent coercion plausible; parser source absent | differential-required |
| TC-034 extra close | one call, no second | no test; parser may emit leftover content or error | differential-required |
| TC-035 contradictory names | reject | no test; parser may take the first name and treat the rest as arguments | differential-required |
| TC-019 literal close marker in arg | reject, never a different call | no test; raw frame is ambiguous | differential-required |
| TC-016 prose after call | preserve content and call | before-call content tested; after-call content not | inferred |
| TC-036 undeclared recipient/ATEM frame | not a call | no target recipe declares ATEM; only ignored Muse-Spark test | inferred / not-applicable |
| TC-070 response_format + tools | compose if supported | request.rs appends a schema instruction allowing tool calls before JSON (`request.rs:166`); envelope not in snapshot | differential-required |
| TC-071 logprobs + tools | compose if supported | logprobs are computed pre-grammar (`docs/logprobs-design.md:11-14`); tool data excluded from content attribution (`:139-142`) | source-backed but values unmeasured |
| TC-072 stop + tools | allowed; partial-call rules | stop strings not a grammar constraint for native tools (`stops.rs:63-85`) | source-backed |
| TC-073 thinking + tools | depends on surface | Chat top-level `thinking` is not decoded; Messages reads it (`decode.rs:482-504`) | differential-required |
| TC-080..083 mixed/cancel/reuse | lane isolation | per-lane encoders; runtime cancellation tests | differential-required |
| TC-084 GLM + DFlash2 | target call identical with draft | no GLM DFlash2 wiring; snapshot DFlash2 is Qwen dense | missing |
| TC-017 8 MiB boundary | exact bound accepted, +1 rejected | source bound at `output.rs:84-86`; no test | source-only |

Other unknowns:

1. Parser grammar internals (`crate::output::chatml/tagged`, `crate::model::contract`) are absent from the snapshot; exact whitespace, attribute, quoting, and recovery behavior cannot be claimed.
2. `ignition.preparation.contract` is absent; omitted `tag_separator`, `wrapping_newlines`, and `terminal_markers` defaults are unknown.
3. GLM non-string argument parsing is inferred from template `tojson`; DSML `string="true"` gives stronger evidence for strings.
4. DeepSeek thinking delimiters and `encoding.py` behavior are not shipped.
5. ATEM/recipient-header is only an ignored Muse-Spark test (`request/recipient_tests.rs:19-20,92-94,178-180,217-219`); no target recipe declares it.
6. The 8 MiB bound and no-second-call behavior have source evidence but limited test coverage.
7. `tokenizer.json` is absent from the metadata input, so real token split positions are a later boot row.

## 4. Executable checks vs later model boot

### 4.1 Executable now

`verify-toolcall-corpus.py` (CPU, no model) checks:

- canonical hashes of both JSON artifacts;
- 65 cases, 258 rows, all 55 dimensions;
- 1,408 source references;
- 178 fixture texts re-parsed from native markers against the semantic bar;
- 5,091 selected UTF-8 split positions;
- expected event reconstruction and typed-refusal expectations.

The verifier is not a runtime. It cannot prove that an official parser emits the events; it proves the corpus is internally consistent with its declared grammar literals and the source-backed bar.

Ember request-admission rows are source-backed by unit tests such as:

- `grammar_serve::tests::a_tool_request_needs_a_nonempty_well_formed_declaration`
- `grammar_serve::tests::tools_are_one_grammar_and_one_call`
- `grammar_serve::tests::tool_history_is_refused_rather_than_dropped`
- `grammar_serve::tests::tools_are_routed_to_chat_completions_only`
- `grammar_serve::tests::a_tool_call_is_one_object_of_exactly_a_declared_name_and_arguments`

No package with a `Facts.f12` grammar claim was booted; these are source/unit facts, not served evidence.

### 4.2 Requires a later model boot

- Real native frames for all four serving families; token IDs and real tokenizer splits.
- Official parser behavior for every `differential-required` row.
- Ember mixed grammar/plain batch, device mask application, EOS-vs-grammar batch completion.
- Usage counts, logprob values, rendered prompt token counts.
- GLM + DFlash2 pairing, if it is to be claimed.
- Any “zero known failures” statement.

## 5. Differential row register (later official runtime)

Replay these rows with the official runtime and record raw frames; do not score them before that.

| row | family scope | why it is differential |
|---|---|---|
| TC-016 | all | after-call prose preservation not directly tested |
| TC-019 | all | literal close marker inside a value is ambiguous |
| TC-031 | all | auto returns undeclared name; known bar deviation |
| TC-033, TC-040 | all | truncated/invalid JSON coercion vs rejection |
| TC-034 | all | extra close frame behavior |
| TC-035 | all | contradictory function names |
| TC-036 | all | undeclared recipient/frame marker |
| TC-052 | all | real tokenizer split positions |
| TC-056 | all | split after close plus prose |
| TC-070 | all | response_format + tools envelope |
| TC-071 | all | logprobs attribution on tool tokens |
| TC-073 | all | thinking control surface |
| TC-080, TC-081, TC-083 | all | mixed lanes / lane reuse |
| TC-082 | all | cancellation with a sibling |
| TC-084 | GLM target + draft | DFlash2 pairing not wired |
| TC-017 | all | 8 MiB boundary generated fixture |

Every row above has a `bar`, an `official` status, and an `ember` status in `expected-events.json`. No row is pass.

## 6. What would close the Ember gaps (implementation sequence, not a claim)

1. **Classify templates by their real text or refuse unknown ones.** Add GLM/DeepSeek marker families (or a generic “native template required” path); never map an unknown tool-bearing template to `ImStart`. This removes the silent wrong-prompt path.
2. **Add per-family native output parsers.** Dispatch by recipe/frontend declaration; emit the same `ToolBegin/ToolArguments/ToolEnd` events as Flare; keep the JSON grammar only as an optional constrained mode. Preserve append-only argument fragments.
3. **Widen the call surface deliberately.** Parallel calls, tool history, tools on messages/responses, stop/logprobs/format composition, or keep each refusal and document it as a capability gap. The bar table is the checklist.
4. **Enforce response validity.** Arguments must be a JSON object; 8 MiB per-call bound; unique nonempty IDs; no-success-terminal on failure; exact finish/usage conventions.
5. **Prove lane behavior.** Add a live mixed grammar/plain batch and device mask test; reconcile EOS handling between single and batch paths.
6. **Freeze real fixtures.** Add `tokenizer.json` to the package boot, generate token-level splits, and record SSES/token traces. Then run the official differential register above.

Until those land and a served run produces raw receipts, the correct statement is: the corpus is frozen, the source map is complete to the snapshot, and the conformance bar is unmet.
