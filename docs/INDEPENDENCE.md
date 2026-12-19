# INDEPENDENCE — what remains in NOTICE, entry by entry

`Refs #998`. The running ledger after the study `c52353` and the independence
changes that followed it: `#1065`, `#1071`, `#1075`, `#1079`, `#1081`, `#1086`,
`#1094`, `#1096`, `#1098`, `#1099`, `#1103`, `#1104`, the five 27 Nov
changes recorded in §11 (`docs/history/remaining-independence-998.md`), and
the 28 Nov format-fact split (`docs/history/format-facts-998.md`).

The study counted a line as derived when a concrete upstream counterpart exists
at `NVIDIA/hyperflare-inference` `18b16e17`, the package's publisher sources,
b12x `6627d342` or the DeepSeek V4.1 checkpoint release. That count is an upper
bound: it includes Ember additions that live inside the same rule family and
format constants that any reader must state the same way. This ledger splits
the bound into three kinds, so NOTICE can say exactly what each remaining line
is:

* **(a) a format or protocol rule** — a field number, enum, hash constant,
  template or tag grammar that any implementation must state identically. It
  stays, in one table per format, with its source and licence beside it; the
  logic around it is Ember's.
* **(b) logic Ember can re-derive** — an algorithm written from what it must
  compute. It is the rewrite queue below, largest first.
* **(c) arithmetic that must match a package or kernel bit for bit** —
  quantisation, sampling, row layouts, the checkpoint's n-gram hash. A rewrite
  is possible only where the contract states the arithmetic; each entry below
  says what proves it.

The base for every line count is `git ls-files` plus `wc -l` at `a11fff9c`
(upstream/main, 27 Nov 13:50Z). Counts are inclusive physical line spans, the
study's convention; a region's count includes its own doc comments and blank
lines. The per-file totals are the study's post-PR numbers, which each merged
change recomputed at its head:

| before this ledger | files | derived lines |
|---|---:|---:|
| study base `fcf91765` | 14 | 8,677 |
| after `#1104` and `#1098` (this head) | 8 | 4,124 |

`4,124` is `3,958` in the six hyperflare files + `70` in `op.rs` + `96` in
`engram/`. `#1098` removed the planner family (317 + 61 + 16 + 44 = 438) and
the crowded implementation (197 physical lines) from the inventory; they were
not in that eight. After the format-6 and manifest rewrites below, both files
leave the inventory and the ledger has six entries. The five 27 Nov changes
then remove every remaining (b) family: six entries become five, and the
declared total falls from `2,701` to `1,860` (a `1,487`, b `0`, c `373`);
`payload2/parse.rs` also leaves the inventory. The DeepSeek entry's
`tools/engram-v41/reference.py` is Ember's own since the same day, proved by
regenerating `golden.json`, so it adds no derived line.

The 28 Nov change moves every remaining line into five modules named by
`Facts:` lines in NOTICE, one per format: `vision/facts.rs`,
`tool_parser/facts.rs`, `payload2/facts.rs`, `op/facts.rs` and
`engram/facts.rs`. Their physical total is `1,712` (a `1,580`, b `0`, c
`132`). It is lower than `1,860` because the `241` kernel-exact
completion-geometry lines are now a derivation from the signed capacity, the
lane count and the 16-word header (see §6), so they are Ember's own rule and
no longer a derived line. NOTICE records the physical total as
`Derived-Lines`, and `tools/check-notice.py` refuses a marker outside a
`Facts:` module and a total that differs from the modules.

## 0. The verdict table

Every remaining NOTICE source entry. `a`/`b`/`c` are the split of its derived
lines; the source column names the reference the study matched, not a claim
that every line is copied.

`lines` is the module's physical line count (the `Derived-Lines` basis);
`a`/`b`/`c` classify those lines. A file in the row is the fact module NOTICE
declares, not the larger logic module that consumes it.

| entry | fact module | lines | derived | a | b | c | source |
|---|---|---:|---:|---:|---:|---:|---|
| hyperflare | `vision/facts.rs` | 383 | 383 | 347 | 0 | 36 | helios `frontend/images/deepseek_row_major.rs`, Qwen/Gemma/SigLIP processors |
| hyperflare | `tool_parser/facts.rs` | 574 | 574 | 574 | 0 | 0 | helios `output/chatml.rs`, `output/argument_tags.rs`, `output/dsml.rs`, `output/tagged.rs` |
| hyperflare | `payload2/facts.rs` | 583 | 583 | 583 | 0 | 0 | helios `runtime_package/format.rs`, `package/schema.rs`, `execution/manifest.rs` |
| b12x | `ember-ir/src/op/facts.rs` | 52 | 52 | 52 | 0 | 0 | b12x `flashinfer/experimental/b12x/_api.py` `_OPS` |
| DeepSeek checkpoint | `engram/facts.rs` | 120 | 120 | 24 | 0 | 96 | checkpoint `inference/engram.py` `NgramHashState.forward` |
| | **total** | | **1,712** | **1,580** | **0** | **132** | |

The 24 (a) lines in `engram/facts.rs` are its source note; the 96 arithmetic
lines are (c). The `payload2` row's 241 completion lines are not here: §6
derives that geometry from the signed package, so it is Ember's own rule and
lives in `validate.rs`, not in a fact module.

### Every other NOTICE entry and its disposition

The table above is the derived *source* the ratchet counts. Every remaining
NOTICE entry is listed here with why it is outside (a)/(b)/(c): a licensed
vendor or port, package data, a template, or Ember's own artifact. None of
them carries derived source code that this campaign can rewrite, and none is
claimed as Apache-2.0 by Ember's grant.

| NOTICE entry | files (declared lines) | derives from | disposition |
|---|---|---|---|
| minijinja 2.24.0 | `vendor/minijinja/**` (48 third-party files) | the minijinja crate | licensed vendor (Apache-2.0); a fork with recorded operator bounds, not package-derived |
| DeepSeek V4.1 Flash prompt encoder | `vendor/deepseek-encoder/**` (13 files) | `encoding.py` | licensed vendor (MIT), byte-identical |
| deepseek-recipe conformance fixtures | `fixtures/deepseek-recipe/**` (7 files) | frozen DeepSeek recipe output | package data, MIT, pinned by SHA256SUMS |
| Ember's port of the prompt encoder | `dsml.rs` + 17 goldens + encoder fixtures | `encoding.py` | licensed MIT port with official vectors; not an unattributed derivation, so not in the ratchet |
| hyperflare vision | `vision/facts.rs` 383 | helios image processors | **(a) 347 + (c) 36** |
| hyperflare tool parser | `tool_parser/facts.rs` 528 | helios output parsers | **(a) 528** |
| hyperflare payload-2 | `payload2/facts.rs` 583 | helios format/schema/manifest | **(a) 583**; the 241-line completion geometry is derived, §6 |
| b12x operation registry | `ember-ir/src/op/facts.rs` 52 | b12x `_api.py` `_OPS` | **(a) 52** |
| b12x algorithms cited | `stage.rs` 0 | candidate 0004 and request layouts | cited-only: the module names them in comments and copies no line |
| DeepSeek Engram n-gram hash | `engram/facts.rs` 120 | checkpoint `inference/engram.py` | **(a) 24 + (c) 96**; the `tools/engram-v41/reference.py` oracle is Ember's own, proved by regenerating `golden.json` |
| DeepSeek Engram recorded vectors | `tools/engram-v41/golden.json` 2,649 | generated from the checkpoint's rule | recorded data, not source: no (a)/(b)/(c) |
| Upstream Flare contract excerpt and probe | proto excerpt + `flare-probe.patch` | helios proto and stage-dump | package data with terms stated; no source to rewrite |
| b12x reference audio fixtures | 9 WAVs | b12x audio-ref artifacts | package data (Apache-2.0 recorded for the source); no source |
| Copied Ember acceptance audio | 4 WAVs | Ember acceptance artifacts | Ember-authored copies; not third-party |
| Copied Ember vision fixtures | 11 PNGs | Ember receipt fixtures | Ember-authored copies; not third-party |
| Upstream package test vectors | 41 `abi5-*`, `abi4-contract2`, gemma manifest, 13 `tp2-mutants`, `format6-p9-f8.bin` | flare-helios publisher | package data; no licence accompanies it, stated as such |
| Publisher runtime captures | 4 `gb202-*`, 19 `frame-request*`, `frame-protocol-nomtp.log` | publisher runtime | package data; terms not stated |
| Publisher graphs and key profile | 2 decrypted graphs + `publisher.json` | published package | package data; terms not stated |
| Publisher package extracts | 3 `flarepack-*` bins | published package | package data; terms not stated |
| Repro recipe fixture | `fixtures/repro/**` (8 files) | a signed `flare.repro.recipe.v1` | package data; terms not stated |
| Compatibility, prompt and toolcall fixtures | 54 `api-compat`, 3 prompt goldens, 5 toolcall files | NVIDIA wire shapes and frozen corpora | package data; terms not stated |
| Gemma, Qwen and GLM templates | `fixtures/chat-templates/**`, `tests/chat_templates/**`, 14 goldens | provider templates | template data; provider terms not stated and not Apache-2.0 |
| Benchmark harness patches | 2 `harness.diff` | `llm_decode_bench.py` | package data; no licence accompanies it |
| GSM8K | 64-item split + receipts | `openai/grade-school-math` | data, MIT; the permission notice applies |
| Synthetic and Ember fixtures | `m21/**`, corpus JSON/TSV, `quad64.png`, staging records | Ember | Ember-authored; not third-party |
| Licence texts | `LICENSE` + Apache/MIT/PyTorch/Pillow texts | — | the terms themselves |

For the (c) entries the proof is against the package on recorded tensors, not
a reference prose: `vision/facts.rs` against the six recorded image fixtures
and three digest sets (`catmull_rom_matches_the_measured_taps`, the Pillow
family digests); `engram/facts.rs` against the golden rows `golden.rs` records
for the checkpoint's rule. A derivation of our own is impossible there: the
staged byte layout and the trained hash constants are package data, and a
different arithmetic would select different bytes or different trained rows.
The completion geometry is the exception: it follows from the signed
`completion_token_capacity`, `concurrency.next_power_of_two()` and the 16-word
header, so §6 derives it and it is not counted. The Python oracle is the other
exception: it has no kernel to match, was re-derived from the hash statement,
and is pinned by regenerating `golden.json` byte for byte.

### Entries outside the 4,124 campaign

The study counted the hyperflare-derived files. The rest of NOTICE is not part
of this ratchet:

* **DeepSeek prompt encoder** — `crates/ember-core/src/dsml.rs` and its 17
  goldens port `encoding.py` under the MIT licence stated in NOTICE, with the
  official vectors; the vendored encoder is byte-identical. It is a licensed
  port, not an unattributed one, and is not in this campaign.
* **b12x `stage.rs`** — 0 copied lines; it cites candidate 0004 and the
  upstream request layouts in comments only.
* **Data, fixtures and templates** — the WAVs, PNGs, package slices, chat
  templates, GSM8K split, compatibility corpus and benchmark patches carry no
  derived source code. Their entries state their own terms; none is in this
  ledger.
* **`op.rs` and `engram/`** are in the table above because they are derived
  source; both are declared as one format-fact table and one checkpoint hash.
  `tools/engram-v41/reference.py` is Ember's own oracle for that hash, proved
  by regenerating `golden.json`, so it adds no derived line; `golden.py` and
  `gen_golden_rs.py` are Ember's emitters and `golden.json` (2,649 lines) is
  recorded data, not source.

Consequences for the ratchet:

* **Derived logic (b) is 0 lines.** Every family the study counted as
  re-derivable has been rewritten from its requirement and proved on recorded
  inputs: format-6, derivation, manifest, stored bytes, tuning, the tool-parser
  value/stream helpers, the location and Engram staging rules, and the
  graph-shape classifier. The rewrite queue in §10 is empty.
* **1,580 format facts + 132 kernel-exact lines = 1,712** stay in NOTICE,
  under the 2,000-line ratchet. Each is a `Facts:` module row below with its
  source and licence, so the declared total is justified by kind (a) or (c);
  both the primary and the alternative arm of the ticket's acceptance are met.
  The `241` completion lines are derived, so they are Ember's own rule and are
  not declared.
* No derived logic remains outside the five format fact modules — the second
  ratchet sentence. `tools/check-notice.py` enforces both the module set and
  the count.

`stage.rs` and `op/facts.rs` are cited-only/data-only entries: `stage.rs`
carries no copied line (it cites b12x candidate 0004 and the upstream request
layouts in comments), and `op/facts.rs` is a name table. The DeepSeek `encoding.py` port
(`dsml.rs`, 17 prompt goldens) and its vendored encoder are MIT and outside
this ledger's derived count; they are not in the five.

## 1. `vision/facts.rs` — 383 lines, all (a)/(c)

`#1065` replaced the 192 resampler lines with Ember's own separable resampler
(`docs/history/1070-vision-resampler.md`). What the study counted next is the image
geometry and the three staging layouts; the 28 Nov change moves them into
`vision/facts.rs`, whose 383 physical lines are the study's 336 plus its
source/licence header and re-export surface. No (b) remains: the arithmetic is
the publisher's staged bytes, and the constants are the model families' facts.

| region (the move) | lines | what it states | verdict | proof |
|---|---:|---|---|---|
| Qwen constants and `preprocess` | 122 | patch 16, merge 2×2, 48-side table, 1536-float duplicate-plane layout, 2×2 group order, bilinear neighbourhood | (a) | `row_major_staging_is_byte_identical_to_the_official_reference`, `a_64x64_image_becomes_256_patches_at_min_pixels` |
| `smart_resize` | 16 | aspect-preserving, round to 32, min/max clamp | (a) rule + (c) round-then-scale | `an_image_inside_the_bounds_keeps_its_size` |
| row-major constants, cost, geometry | 74 | patch 14, 3×3 merge, 588 floats, `rows*(cols+1)+2`, min-pixel lift, 9,216-patch bound | (a) + (c) | `row_major_staging…`, `row_major_downscales…` |
| `preprocess_row_major` | 100 | stretch-vs-pad, padded `tokens*9`, channel-major 588 floats, 3×3 merge | (a) | staging digest, `stage_contract` tests |
| types/consts | 24 | `VisionInputs`, `ImagePositions`, layout enums | (a) | compiled by the tests above |

The 192 resampler lines the study counted before `#1065` (Catmull-Rom 63,
Pillow 129) are Ember's own since that change and are not in the 336; the six
image fixtures and three digests still prove the replacement. The 36 (c) lines
are the round-then-scale arithmetic in `smart_resize` and the row-major taps;
the other 300 (a) lines grew to 347 in the module's physical 383 because its
header states the source, licence and proof for each group.

**Source and licence:** helios `frontend/images/deepseek_row_major.rs` and the
Qwen/SigLIP processors at `18b16e17`, Apache-2.0 (Copyright (c) 2026 NVIDIA
CORPORATION & AFFILIATES and Flare contributors), stated at the top of
`vision/facts.rs`; the PyTorch and Pillow terms are reproduced under NOTICE
"Licence texts". The separable resampler and `VisionInputs`/`ImagePositions`
are Ember's own since `#1065` and stay in `vision.rs`.

**Can it be derived differently?** The resampler already is. The staging
layouts cannot: they are the publisher's buffers, pinned byte for byte by the
recorded fixtures. `smart_resize`'s only freedom is the tie rule at a boundary,
which the committed image cases pin.

## 2. `tool_parser/facts.rs` — 528 lines, all (a)

`#1071` replaced the JSON-Schema coercion (187 lines) with `SchemaTypes` and
`ParameterSchema`. What remains is the three tool-call grammars and the
incremental scanner around them. The 27 Nov rewrite removed the value/stream
plumbing: the probe kind, the one-newline wrapping, the 64-char string
fragments, the per-format value conversion and the DSML arguments
serialization are Ember's own. The 28 Nov change moves the grammars, marker
tables and argument bounds into `tool_parser/facts.rs`; its 528 physical lines
are the study's 500 plus the source/licence header and the `impl` boundaries.

| region | lines | what it states | verdict | proof |
|---|---:|---|---|---|
| Qwen ChatML state machine | 135 | `<tool_call>`, `<function=>`, `<parameter=>`, `</…>` transitions | (a) | `corpus_fixtures_match_at_every_split` |
| GLM `arg_key`/`arg_value` | 127 | bare name, `<arg_key>`, `<arg_value>` | (a) | same corpus |
| DSML frame/invoke/value | 132 | invoke, parameter, `name`/`string` attributes, both spellings | (a) | `dsml_official_spaced_literal_parses_one_call` |
| DSML spelling tables | 38 | four outer closes, two invoke and two parameter spellings | (a) | spelling matrix at every split |
| grammars' value/stream helpers | 221 → 0 | held prefixes, one-newline wrapping, per-format serialization, 64-char fragments | (b), rewritten | `corpus_fixtures_match_at_every_split`, `random_frame_fuzz…`, `large_argument_values_stream_before_the_parameter_close` |
| call-bound and reasoning helpers | 68 | 8 MiB argument bound, 1 MiB DSML call bound, reasoning state | (a): the bounds are format; the helpers are Ember's own and all 68 are counted here | `the_call_bound_counts…`, `starts_in_reasoning…` |

**Source and licence:** helios `output/chatml.rs`, `output/argument_tags.rs`,
`output/dsml.rs`, `output/tagged.rs` at `18b16e17`, and the Apache-2.0
deepseek-recipe parser the DSML frame follows. The frozen corpus is
`tools/toolcall-conformance/` (258 rows, pinned by its `SHA256SUMS`) and
`crates/ember-core/tests/chat_goldens/dsv41/`.

**Done.** The tag grammar and its spelling tables stay as format facts. The
corpus pins every character boundary — the only splits a `&str` can express —
so the rewrite reproduces the same events at every split, not only the final
call; `random_frame_fuzz_matches_whole_and_chunked_parsers` covers the random
frames.

## 3. `manifest.rs` — leaves the inventory, 0 lines

`#1075` replaced the hand-probed decoder with the schema tables and a validator;
the study's 911 fell to 394. This change rewrites the two rule families that
were still (b) and moves the file's remaining statements to format facts.

| region | lines | what it states | verdict | proof |
|---|---:|---|---|---|
| wire tables (`mod schema`) | 188 | 34 message tables, field numbers and shapes | (a) fact | `manifest_wire_golden.json`, `a_declared_scalar_with_a_length_delimited_wire_is_refused` |
| sampling | 130 → 0 | default table, range-contains-default, control domains, wire decode | (b) rules, own; decode is (a) | `sampling_decodes_the_signed_top_k…`, `a_declared_temperature_range…`, `sampling_controls_accept_only_a_usable_domain` |
| allocation classification | 30 → 0 | present offset → Device; absent + `kv-` → Kv; absent other → Other | (b), rewritten | `backing_keeps_the_absent_offset_distinct_from_zero`, `manifest_wire_golden.json`, `docs/142` |
| CUDA cache/limit names | 46 | `CUfunc_cache` 0..=3, `CUlimit` id 0..=6 and their printed names | (a) fact | `gb202_context_matches_the_pinned_package` |

**Source and licence:** helios `runtime_package/protobuf.rs`,
`server/request.rs`, `model.rs` at `18b16e17`, Apache-2.0. The schema tables and
CUDA names are the format/driver facts; the sampling rules and the backing
classification are now Ember's. `manifest.rs` no longer carries the hyperflare
header and is not in the hyperflare inventory.

**Corpus:** `fixtures/gb202-manifest.bin` (the context and asset digests), the
synthetic kitchen sink in `manifest_wire.rs`, and the new control/backing tests
in `manifest.rs`. The decode view is still pinned by
`crates/ember-core/tests/manifest_wire_golden.json`.

## 4. `format6.rs` — leaves the inventory, 0 lines

`#1079` replaced the envelope, catalog and stored-data reader (390 lines) with
`format6/wire.rs` and Ember's own reader. This change rewrote the remaining
four families; the format's field numbers and fixed values moved to
`format6/wire.rs` as facts with their source, and `format6.rs` is Ember's own.

| region | lines | what it states | verdict | proof |
|---|---:|---|---|---|
| hash/signature/ABI | 82 → 0 | group commitment `SHA-256(body)`; ABI 4, contract 2, no speculative graph; verify order; the numbers now live in `format6/wire.rs` | (a) facts, own code | `fixture_parses_and_verifies`, `a_tampered_group_hash_is_rejected_at_parse` |
| membership | 199 → 0 | stored-data overlaps; resource classification 2/3/4; contained stored files; asset↔catalog digests; global span walk; unreferenced rows; payload end | (b), rewritten | `an_unclassified_resource_is_rejected_by_membership`, `catalog_rows_are_bounded…`, `stored_data_ranges_fit…` |
| native views | 139 → 0 | `ModelIndex` → `Facts`/`Directory`/`Asset`/contracts, `extra`, grammar carrier; now one field table plus two helpers | (b), rewritten | `native_views_match_the_fixture`, `format6_wire_golden.json` |
| stored bytes | 145 → 0 | per-4 MiB chunk digests, one plaintext digest, zstd single frame and window; now a chunk iterator and a 64 KiB read loop | (b), rewritten | `a_flipped_weights_byte…`, `an_oversized_decoded_frame…` |

**Source and licence:** helios `runtime_package/protection.rs` at `18b16e17`,
Apache-2.0. `CHUNK = 4 MiB`, `MAX_CHUNKS = 2^20`, `VERSION = 6`, ABI 4,
contract 2 and graph kind 8 are now constants in `format6/wire.rs`; the walks,
views and reads are Ember's.

**Oracle:** `crates/ember-core/tests/format6_rules_golden.json` records 13
fixture/length cases of the full rule view from the pre-rewrite reader: verify
kinds or error, assets, facts, directory, serving/model contract projections,
every resource read on an intact and a flipped payload, stored-data and
`verify_resources`. `the_rules_match_the_recorded_reader` fails on any
differing field or message. The reader now also refuses a short read by name
instead of slicing past it; no valid package reaches that branch.
The one real v6 body, `fixtures/format6-p9-f8.bin`, is a frontend asset and
stays under its data entry.

## 5. `payload2/parse.rs` — leaves the inventory, 0 lines

`#1081` replaced 770 wire lines with `payload2/schema.rs` (48 tables). The
27 Nov change rewrote the two remaining logic families and moved the two
format facts into the payload-2 register.

| region | lines | what it states | verdict | proof |
|---|---:|---|---|---|
| `validate_location_file` | 27 → 0 | a location path is a plain file name under the declared directory | (b), rewritten | `schema_census`, location fixtures |
| `engram_encoding_geometry` | 11 → register | FP8 256/32/256+8; NVFP4 160/16/80+10 | (a), moved to `payload2/schema.rs` | `engram_v41`, compact-Engram tests |
| `packed_tokens` | 17 → register | `packed_token_capacity`, else rectangular or mixed `batch*T + (batch-1)` | (a), moved to `payload2/schema.rs` | admission/graph-shape tests |
| `engram_staging` | 106 → 0 | full vs compact width from signed shards and offsets; every refusal | (b), rewritten | `compact_staging_acceptance_matrix_is_fail_closed`, TP2 fixtures |

**Source and licence:** helios `runtime_package/engram.rs` and
`runtime_package/format.rs` at `18b16e17`, Apache-2.0. The encoding ids and
the packed-token rule now carry that source above them in
`payload2/schema.rs`; the location rule and the compact-staging proof are
Ember's.

**Done.** The location rule is one component predicate with the path, component
and byte bounds named as constants. The staging decision is
`engram_staging` + `compact_staging`: canonical width stages every head,
otherwise the table must be head-partitioned, the world must divide the
canonical heads, the declared width must equal `canonical / world`, the
request mailbox must exist, and the selected shard span must own exactly that
many columns. Corpus: the 41 `abi5-*` fixtures, `tp2-mutants/` and
`fixtures/m21/payload2-abi5.safetensors`, pinned by
`fixtures/independence-corpus.sha256` and the compact-staging matrix.

## 6. `payload2/facts.rs` — 583 lines, all (a); completion geometry derived

`#1086` replaced the rank schema and Engram catalog/binding walk (1,466 lines)
with `payload2/validation.rs`. The 27 Nov changes rewrote every remaining (b)
family — stored bytes, tuning and the graph-shape classifier. The 28 Nov change
moves the format gates into `payload2/facts.rs`, whose 583 physical lines are
all (a): the publisher, Engram head partitions and staged widths, graph flags,
prepared catalogs, served kinds and the execution-shape gate.

| family | study lines | verdict | where |
|---|---:|---|---|
| publisher | 56 | (a) | `payload2/facts.rs` |
| Engram helpers | 213 | (a) | `payload2/facts.rs` |
| derivation | 464 | (b), rewritten | `validate.rs` |
| stored bytes | 288 | (b), rewritten | `validate.rs` |
| graph shape | 339 | (a) 139 fact, (b) 114 rewritten, (c) 86 derived | `payload2/facts.rs` + `validate.rs` |
| prepared catalog | 190 | (a) | `payload2/facts.rs` |
| tuning | 231 | (a) 19, (b) 57 rewritten, (c) 155 derived | `validate.rs` |
| **remaining** | **1,781** | **583 physical (a); 241 (c) derived, not counted** | |

The graph-shape row is 139 (a) operation/name gates, 114 (b) classifier and
speculative-name agreement, and 86 (c) completion geometry; the rewrite removes
the 114. The tuning row is 19 (a) row-width gates, 57 (b) producer/output/status
rules, and 155 (c) completion arithmetic. Both (c) shares are the same
completion family (86 + 155 = 241), and the study's 617 (a) lines compact to
the module's 583 physical lines.

**Completion geometry (241 → derived, 0 counted).** `validate_completion_geometry`
does not match a kernel. It reads the signed `completion_token_capacity` `T`,
the 16-word header, `concurrency.next_power_of_two()` lanes and the survival
`T - 1` rule, and derives the tables. a60e3d87 declares capacity 8 and
concurrency 32, so the derived geometry is `completion_records` i64
`[2, 32, 24]` and `completion_speculative_survival` f32 `[2, 32, 7]`; the
builder inspection (david/ember#998, comment 59409) confirms both.
`the_official_package_completion_geometry_is_derived_from_its_declaration`
pins them and refuses `[2, 32, 25]`;
`a_completion_table_wider_than_eight_tokens_is_accepted` and
`abi6_shallow_capacity_sizes_the_optional_completion_frames` prove the general
rule. The 16/24/8 word widths stay as constants in `payload2/facts.rs`.

**Source and licence:** helios `runtime_package/format.rs`,
`package/schema.rs`, `execution/manifest.rs` at `18b16e17`, Apache-2.0, stated
at the top of `payload2/facts.rs`. The families above cite the contract rule
they implement; no "upstream" marker is left without a named rule.

**Done — derivation (464 → 0).** The order is a breadth-first topological sort
with a depth of at most eight; the expansion is one fill builder and one
two-axis copy builder; the application is one run writer that reads a signed
payload or an earlier derived output. `derive_tests` in `validate.rs` pins a
one-axis and a two-axis tile, every malformed branch (empty set, zero/oversized
fill, extent and run-count overflow, the run limit with prior runs, three axes,
mismatched strides, empty axis, gap, no exact cover), the producer-first
order, a duplicate target, a cycle and a depth of ten.
`crates/ember-core/tests/derivation_independence.rs` opens the recorded
`-valid` and `-wrong-output` packages and pins the exact outcomes.
`-base` is not a positive control: it is refused earlier by an unrelated graph
sampling gate.

**Done — stored bytes (288 → 0).** `stored_plan` walks the materialization
plan once and separates two claims: whole payloads keyed by
`(descriptor id, signed length)`, and executable resources. The payload pass
gives each of up to `pass_workers` readers one contiguous slice of the ordered
jobs, reads each payload through the package digest memo, and returns the
lowest-index refusal; the resource pass prefixes a container error below the
resource with that resource's id and the owning rank; the asset pass streams
one independently signed digest. `write_step` dispatches slice, resource and
asset writes through three helpers and refuses a length that disagrees with the
signed layout.
`a_parallel_payload_pass_refuses_a_tampered_payload_by_name`,
`a_parallel_payload_pass_hashes_each_payload_once`,
`a_v21_full_pass_reuses_the_already_hashed_whole_payload`,
`the_temporary_image_is_bounded_to_the_rank_that_reads` and the 185 `payload2::`
tests pin the ordering, one-hash rule, refusal names and image bounds.

**Done — tuning (231 → 0).** `validate_tuning` reads the scheduler's buffer,
graph, producer and status catalogs once, then applies the signed rules: unique
nonempty names, a producer named in the executable catalog with persistent
outputs, a unique `int32[1]` status that is not an output, one producer per
output, no alias with host inputs or reserved transport, a tuned binding that
names its exact producer once, no protected buffer aliasing contract request
state, and semantic/physical binding maps equal for every graph. The contract
side is the same protected set and the same map equality.

**Done — graph shape (b part 114 → 0).** `UnservedVerdict` is the one
classifier behind both catalogs and the boot line: copy-only speculative round,
unsupported speculative spelling, proposal/verification operation, unknown
kind, name outside a served family, or unsupported operation. A contract-3
ABI 5/6 speculative row is checked by `validate_speculative_agreement` against
the name's parsed `SpecGraph` (batch, width, drafts, verify, packed, enabled,
MTP source), then the device-prefix confidence width. The completion geometry is
derived, and `the_official_package_completion_geometry_is_derived_from_its_declaration`
now pins a60e3d87's `[2, 32, 24]`/`[2, 32, 7]`.

## 7. `ember-ir/src/op/facts.rs` — 51 lines, all (a)

The b12x `_OPS` vocabulary: 36 names in one `OPS` table. The publisher is the
author of b12x and the catalog signatures line up with that list; a reader must
print the same qualified names. The 28 Nov change moves the table out of
`op.rs`, whose `GLUE_OPS` (9 Ember names) stays Ember's own, so the module's 52
physical lines are the table plus its source note.

**Source and licence:** `flashinfer/experimental/b12x/_api.py` `_OPS`,
lukealonso/b12x `6627d342`, Apache-2.0, stated at the top of
`op/facts.rs`. The b12x entry in NOTICE carries the licence.

**Action (a):** one table `OPS` of `(group, name)`, with `qualname` and
`kindle_ops` derived from it, and a test pinning the 36 rows plus the 9 glue
names. This removes the duplicate list and makes the register the one place a
name changes.

## 8. `engram/facts.rs` — 120 lines: 96 (c) + 24 (a) source note

The checkpoint's n-gram hash (`inference/engram.py::NgramHashState.forward`):
per position and shift, a sticky DEAD mask, the compressed pad id,
`tokens[i-s] * multipliers[s]`, XOR fold, `offset + rolling % prime` per
column. The runtime multipliers, primes and offsets are signed per table;
`golden.rs` carries synthetic test constants and the row ids Ember's reference
computes from them.

**Source and licence:** DeepSeek-V4.1-Flash-1017 checkpoint release; the
`encoding/` directory is MIT, but no licence for `inference/engram.py` is
stated in this repository. NOTICE says exactly that and claims nothing else.

**Proof against the package:** `hash_matches_the_reference_golden_vectors`
compares every position and column against rows produced by
`tools/engram-v41/reference.py` from the synthetic two-layer test geometry, and
`ple_independence` pins the recorded 44-token prompt's 704 row ids. The
arithmetic cannot be derived differently and still select the checkpoint's
trained rows: multipliers, primes and offsets are package data, and the XOR/
modulo order is the training-time rule. The arithmetic stays (c) at 96 Rust lines; the module adds a 24-line source
note, so its physical total is 120. `tools/engram-v41/reference.py` is Ember's
own implementation of the same rule,
rewritten from that statement; it adds no derived line and is proved by
regenerating the recorded rows:

```sh
python3 tools/engram-v41/golden.py > /tmp/engram.json
diff -u tools/engram-v41/golden.json /tmp/engram.json   # empty
```

## 9. Format facts — where each one lives

The ticket asks that (a) constants move into one place per format with the
source and licence beside each. Five modules are declared by NOTICE `Facts:`
lines; the payload-2 and format-6 schema registers stay in their Ember-authored
files because they are the wire tables those readers are built from.

| format | register | what it holds | source | licence |
|---|---|---|---|---|
| payload 2 | `payload2/facts.rs` | publisher, Engram partitions/staged widths, graph flags, prepared catalogs, served kinds, execution shape, completion row widths | `runtime_package/format.rs`, `package/schema.rs`, `execution/manifest.rs` `18b16e17` | Apache-2.0 |
| payload-2 schema | `payload2/schema.rs` | 48 tables for locations, rank, Engram, derivations, prepared weights, contracts; the Engram encoding geometry and the packed-token rule | `runtime_package/format.rs` `18b16e17`; `docs/01-format.md`; the tables in `payload2/schema.rs` | Apache-2.0 |
| format 4 manifest | `manifest.rs` `mod schema` | 34 message tables, field numbers and shapes; Ember-authored file, facts only | `runtime_package/protobuf.rs` `18b16e17`; the published proto | Apache-2.0 |
| format 6 envelope | `format6/wire.rs` | 8 tables: envelope, groups, catalogs, stored data, spans; plus version 6, ABI 4, contract 2, graph kind 8, 4 MiB chunk, 2^20 chunks, window 23 | `runtime_package/protection.rs` `18b16e17` | Apache-2.0 |
| chat grammars | `tool_parser/facts.rs` | Qwen ChatML, GLM argument tags, DSML invokes/parameters and both spellings, marker tables, 8 MiB/1 MiB bounds | `output/chatml.rs`, `output/argument_tags.rs`, `output/dsml.rs`, `output/tagged.rs`; deepseek-recipe `output_parser.rs` | Apache-2.0 |
| image layouts | `vision/facts.rs` | Qwen patch/merge/position tables, smart resize, preprocess; DeepSeek row-major 14/3/588; SigLIP and Gemma-4 buckets | `frontend/images/*` `18b16e17`; the processor's own buffers | Apache-2.0; Pillow/PyTorch texts in NOTICE |
| operations | `ember-ir/src/op/facts.rs` | 36 b12x names | b12x `_api.py` `6627d342` | Apache-2.0 |
| Engram hash | `engram/facts.rs` | DEAD/DEAD_ROW, the n-gram hash arithmetic, and the source note | the rule `inference/engram.py::NgramHashState.forward` | terms not stated |

`manifest.rs` `mod schema`, `format6/wire.rs` and `payload2/schema.rs` are
Ember-authored files whose tables are still format facts: they state what the
wire or the model writes, and a reader that changes them stops reading the
package. `payload2/parse.rs`'s two geometry facts sit in `payload2/schema.rs`
beside the tables for the same format. The five `Facts:` modules are the
third-party declarations: `tools/check-notice.py` requires each to start
`//! Format facts`, forbids the port markers anywhere else, and pins the
physical total at `Derived-Lines`.

## 10. The rewrite queue and its counts

One PR per entry, largest first, each with a recorded corpus and digest. The
running count is updated here when a PR lands.

| order | entry | (b) lines to remove | corpus / oracle | state |
|---:|---|---:|---|---|
| 1 | `format6.rs` membership | 199 | 13-case rules golden + `format6_wire_golden.json` | done |
| 1b | `format6.rs` native views + stored bytes | 284 | same matrix, resource reads | done |
| 2 | `payload2/validate.rs` derivation | 464 | derivation fixtures + new mutation matrix | done |
| 3 | `payload2/validate.rs` stored bytes | 288 | 41 `abi5-*`, `tp2-mutants`, synthetic `Opts`; `independence-corpus.sha256` | done |
| 4 | `payload2/validate.rs` tuning | 231 = 19 a + 57 b + 155 c; b 57 → 0 | synthetic `Opts{tuning}`, `abi5_contract3_without_tuning` | done |
| 5 | `tool_parser.rs` value/stream helpers | 221 | 258-row frozen corpus at every split; `toolcall-conformance/SHA256SUMS` | done |
| 6 | `manifest.rs` sampling + classification | 160 | `gb202-manifest.bin`, kitchen-sink golden, range matrix | done |
| 7 | `payload2/parse.rs` location + staging | 133 (+28 facts moved) | `abi5-*`, `tp2-mutants`, `m21`; `independence-corpus.sha256` | done |
| 8 | `payload2/validate.rs` graph-shape b part | 114 (same PR as tuning; 171 total b drop) | admission matrix, `docs/199` geometry | done |

The (c) entries (`vision` 36 and `engram` 96) and the (a) entries are not in
the queue; the completion geometry (241) left it by derivation. Each remaining
(c) one states its proof above.
The per-family line counts in this queue are the study's regional allocations;
they overlap at family boundaries (a check can belong to two families). The
per-file `(a)+(b)+(c)` row is the authoritative count: the stored-byte rewrite
takes `validate.rs` from 459 declared (b) lines to 171; the tuning and
graph-shape PR removes the last 171 (tuning 57 + graph shape 114) and leaves
the 174 (a + c) completion-geometry lines, so that rewrite changes which rules
are Ember's but cannot lower the file row again.

## 11. Running count

| head | files | declared derived lines | (a) facts | (b) logic | (c) exact | note |
|---|---:|---:|---:|---:|---:|---|
| `a11fff9c` | 8 | 4,124 | 1,831 | 1,920 | 373 | study split |
| #1108 | 8 | 3,925 | 1,831 | 1,721 | 373 | format6 membership (199) |
| #1109 | 7 | 3,559 | 1,749 | 1,437 | 373 | format6 views/stored/ABI (366) |
| #1110 | 7 | 3,095 | 1,749 | 973 | 373 | derivation (464) |
| #1111 | 6 | 2,701 | 1,515 | 813 | 373 | manifest (394) |
| 27 Nov, stored bytes | 6 | 2,413 | 1,515 | 525 | 373 | validate stored-byte family (288) |
| 27 Nov, tuning | 6 | 2,242 | 1,515 | 354 | 373 | tuning 57 + graph shape 114 (171 b drop); 174 a/c remains |
| 27 Nov, tool parser | 6 | 2,021 | 1,515 | 133 | 373 | value/stream helpers (221) |
| 27 Nov, parse | 5 | 1,860 | 1,487 | 0 | 373 | location/staging (133) + 28 facts moved to `schema.rs`; parse leaves |
| 27 Nov, graph shape | 5 | 1,860 | 1,487 | 0 | 373 | classifier and speculative-name agreement; no file-row change |
| 28 Nov, format facts | 5 | 1,666 | 1,534 | 0 | 132 | five `Facts:` modules; 241 completion lines derived, physical total recorded |
| 28 Nov, round-2 frames | 5 | 1,712 | 1,580 | 0 | 132 | DSML frame/value state machines moved out of `tool_parser/facts.rs`; only the format constants remain |

Append one row per landed PR. A PR states the same before/after in its body.
The five 27 Nov rows are the stack `docs/history/remaining-independence-998.md`
describes: stored bytes and tuning in `#1114`, the tool parser in `#1115`,
parse in `#1116`; the graph-shape classifier landed with `#1114` and the
ledger row with `#1116`. Each PR body names the row it lands. The oracle
`tools/engram-v41/reference.py` is Ember's own, so these are the whole
inventory: 1,712 lines, under 2,000.
