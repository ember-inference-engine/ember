# tools/tool-frame — DSML frame census and replay

The ticket is david/ember#998: the fleet's own traffic produced malformed native
tool calls, and the fix is a token mask at generation time. This directory is
the CPU evidence for that decision.

- `census.py` reduces `ember-request-log/2` (or `/1`) JSONL and
  `failure-*.json.gz` bundles to per-day, per-build counts, nine named
  malformed kinds plus the `other` bucket, and the preceding request features.
- `sessions.py` reduces the same log to *which failed tool turns ended an
  agent's session*: ended vs continued by day and cell prefix, the gap and
  prompt-length retry of a continued turn, and the reverse view of a short
  session that stopped on frame text with no error class.
- `forced.py` tokenizes recorded assistant replies and labels every token
  **fixed** by the frame grammar, **schema** (a tool or parameter name), or
  **free**, per cell and for reasoning-then-call turns. It then prices those
  labels in speculative rounds at a packed width of 8 per lane.
- `grammar.py` is the DSML frame recognizer and the token replay. `canonical`
  mode records which byte spans the format fixes; the observed tokens inside
  those spans are the positions a mask could emit without sampling.
- `cases.json` is frozen: 258 corpus rows, 13 malformed cases (12 frames and
  one arguments case; 12 pinned to a token, one pinned to end of input), and
  three canonical frames for the
  forced-position table. Token bytes come from the package tokenizer, so replay needs only the
  standard library.
- `build_cases.py` regenerates `cases.json`. It needs `zstd` (through the system
  library) and the optional `tokenizers` package; nothing else does.
- `docs/tool-frame-constraint.md` is the design note, including where a mask
  can and cannot go under speculation.

## Census

```sh
python3 tools/tool-frame/census.py \
    --request-log e0b9f739=/srv/ember/requests.jsonl \
    --failure e0b9f739=/srv/ember/dogfood-failures
```

The label before `=` is the build identity. The log has no engine commit, so
the caller supplies it; a bare path is labelled `unknown`. `--json` prints the
same document the tables are rendered from. Exit 2 means a malformed record or
no input, never a partial census.

Kinds, in the order the classifier tests them:

| kind | evidence |
|---|---|
| `truncated_at_limit` | `native_tool_capped`, or a JSON value cut at the cap |
| `wrong_attribute_syntax` | `name="..."` followed by `:` instead of the next attribute, the c60143 failure |
| `wrong_tool_name` | an invoke name outside the declared set, or `native_tool_undeclared` |
| `truncated_arguments` | JSON that ends before one value is complete |
| `trailing_second_document` | a second JSON value in a parameter that is not `string="true"` (including no `string` attribute) |
| `arguments_not_matching_schema` | one JSON value that fails the required/type check |
| `unclosed_tag` | end of completion inside a tag or with no outer close |
| `trailing_second_frame` | another complete frame after the outer close |
| `unclassified_frame` | a frame failure the classifier cannot name |

A `/2` bundle carries `source.request_id` and `source.session`, and its log row
names the file in `failure_bundle`, so kind counts are joined to the row's day
and build by id. A `/1` bundle has only `failure-<ms>`, so it is attributed by
capture day and the report counts it as unjoined. One limit stays: a bundle has
no prompt token count, so the long-prompt feature is log-only.

## Sessions

```sh
python3 tools/tool-frame/sessions.py \
    --request-log e0b9f739=/srv/ember/requests.jsonl
```

A failed tool turn is a request whose `error_class` is any `native_tool_*`
class, or `tool_frame_undeclared_as_text` (the undeclared-frame change's name
for the same event; a `/2` log may carry either spelling). The reducer groups
rows by the session tag (`<cell>/<session>`) and
orders each session by `ts_ms`; the last row's failed turn *ended* the session,
any other one *continued*. For a continued turn it prints the gap to the next
request and whether that request retried the same prompt length
(`prompt_tokens` equal) rather than a grown conversation. An ended session
lists its turn count and run time, the class and the `failure_bundle` name.

The reverse view is the failure with no error class: a session of fewer than
three requests whose last turn is `finish_reason: stop`, `tool_calls: 0`,
`tools_declared > 0`, and `frame_markers > 0`. `frame_markers` is
`ember-request-log/2`; a `/1` row is counted as `unrecorded`, never as zero.
`--json` prints `tool-frame-sessions/1`; exit 2 is a malformed record or no
input. A failed turn with no session tag is counted as unattributed.

## Replay

```sh
python3 tools/tool-frame/test_grammar.py
python3 tools/tool-frame/test_census.py
python3 tools/tool-frame/test_sessions.py
python3 tools/tool-frame/grammar.py --cases tools/tool-frame/cases.json
```

The grammar is the parser's language, not a tidier subset: either marker
spelling, attributes in any order, single or double quotes, optional `string`,
prose before and after the frame. Any `string` value except exactly `"true"`
marks a JSON value: JSON-shaped text must be exactly one JSON value, while
non-JSON text stays the parser's string. A missing `string` is
JSON-if-it-parses and text otherwise, as `NativeParser::dsml_value` does.

The replay asserts:

- all 258 corpus rows are accounted for;
- the 21 well-formed DSML call fixtures are accepted;
- the 15 other DSML fixtures are reported, not claimed (they are semantic
  errors such as an undeclared name or two calls with `parallel_tool_calls:
  false`, and several are syntactically legal);
- 222 Qwen/GLM/control rows are out of this grammar's language and are skipped;
- 13 malformed cases reject, 12 at a pinned token and the unclosed-outer case
  at end of input (no token to blame twice);
- the token bytes reproduce every case text exactly.

Provenance is in each case `source`. The builder quoted one complete malformed
frame in c60143 and described the other twelve; the 13 raw bundles were not
attached to that comment. `recorded-c60143-frame` and
`recorded-c60143-arguments` pin the quoted text; the other eleven are
mechanical variants of a well-formed `respond` frame, one per failure mode.
When the bundles are available, `census.py --failure` classifies them and the
same grammar rejects them; the pinned fixture is the CPU stand-in, not a
substitute for the real corpus.

## Canonical forced positions

The `measurements` entries are built by `grammar.render_frame`: official spaced
marker, one `respond` schema, fixed attribute order, newline between tags.
"Fixed" means the token's bytes are entirely inside a literal span (tags,
quotes, attribute keys, closing tags). "Constrained" means the token is a tool
or parameter name, or the explicit `string="true|false"` value. "Free" is an
argument value or inter-tag whitespace. The numbers are asserted
by `test_grammar.py` and used in the design note.

## Forced drafts

```sh
python3 tools/tool-frame/forced.py --events /artifacts --json
python3 tools/tool-frame/forced.py --captures /var/lib/ember/capture --json
python3 tools/tool-frame/forced.py --traces tools/agent-replay/traces --json
```

The reducer reads assistant replies only: `message_end` events, the assistant
slot the next replay trace or capture carries, or a live capture's next
request. It reconstructs the canonical DSML frame from the recorded structured
call (`grammar.render_frame` shape: official marker, compact JSON values, a
newline between tags), parses it with `grammar.py`, and labels each package
token by whether its bytes lie wholly inside a fixed literal span, wholly
inside a tool/parameter name span or the schema-decided `string` value
(schema), or anywhere else (free). A token
that straddles a boundary stays free; the canonical reconstruction cannot
recover the model's own whitespace or attribute order, so fixed counts are the
stable quantity and free counts are approximate.

`--bytes` replaces the package tokenizer with one token per character for a
structural run; its counts are not package token counts. Without `--json` the
report prints shares, run lengths, schema alternatives, rounds and per-cell
rows. Exit 2 is a malformed input record or no input.

The round model is deliberately simple:

- one round emits one target plus at most seven drafts, 8 tokens per lane;
- a free draft is accepted with the cumulative survival curve's conditional
  probability at that position; the first rejection ends the round and its
  position starts the next;
- a fixed or schema token is accepted without a drafter draw but still occupies
  one of the 8 slots. It cannot add a ninth token to a round.

`curves()` carries both assumptions and their sources. The low curve is the
planner survival curve from the c45205 block (`1 + sum = 2.58` tokens/lane);
the high curve is the ticket's 73–77 % agent-traffic acceptance resolved to a
constant per-position probability at 77 %. `test_forced.py` pins the token
labelling arithmetic, the survival conversion and the round transitions.

## Native P8 mask producer: real-03 CPU replay

```sh
cargo run --release -p ember-core --example real03_p8_masks -- \
  fixtures/deepseek-recipe/tokenizer.json.zst tools/agent-replay/traces/real-03.json.gz
```

This reconstructs seven DSML frames (11 calls) from the recorded arguments,
not from logged proposal IDs. It uses the next seven encoded tokens as accepted
drafts plus a bonus. The checked-in recipe tokenizer has the base vocabulary
and merge ranks but a pruned added-token set; pass the signed `tokenizer.json`
instead to compare that asset separately. The example prints its asset hash.

On the recipe fixture, 245 windows produced 1,942 rows. When a header needs
an `=` to close legally, 37 of its 43 unquoted closing-piece groups need no
individual parser probe. This applied to 65 rows, saving 2,405 probes per pass.
Baseline `70c6f9923` and the indexed producer had identical SHA-256 over **every
little-endian mask word**, including padding and bonus rows:
`6e97b0a2964ada7b3d039736b819dc4812d5a797d1248478443b32e32ee91a56`.

Pinned release CPU `mask_us` for the entire pass (two ABBA blocks):
baseline 1392/1389/1402/1410, indexed 1266/1230/1249/1255. Median
1397 → 1252 µs (−10.4%, **0.59 µs per window**). These clocks exclude
tokenizer/index setup, helper transport and the GPU; they are not serving
throughput or a run6 timing.

## Can P8 skip the host mask decision?

Replay the [candidate's measured B rounds](/david/ember/issues/998#issuecomment-96044)
with the signed [P8 tokenizer](/david/ember/issues/998#issuecomment-95650).
The runner verifies both input hashes. `--fixture` instead uses reconstructed
successors from `real-03`: those are **not** the model's proposals.

```sh
cargo build --release --locked -p ember-core --example p8_certificate_replay
python3 tools/tool-frame/p8_certificate_replay.py \
  --helper "${CARGO_TARGET_DIR:-target}/release/examples/p8_certificate_replay" \
  --tokenizer "$TOKENIZER_JSON" --run6 "$C96044_JSON" \
  --guard-stream "$WORK/named.p8g"
nvcc -std=c++17 -O2 -arch=sm_120 tools/tool-frame/p8_guard.cu -o "$WORK/p8_guard"
"$WORK/p8_guard" --cpu "$WORK/named.p8g"
python3 tools/tool-frame/p8_guard_cost.py "$C96044_JSON" "$WORK/named.p8g"
```

`--guard-stream` is optional. It creates a **new, private** little-endian
stream of tokenizer bitmaps, stop IDs, and named frames (including draft IDs).
Do not publish it. Each certificate is issued from the committed parser and
depth before considering draft IDs. On rejection, replay the same proposals
through the exact host path; compare every active word against scalar
`write_mask`. The parser-free prose control has no device predicate.

The second guard predicts **syntax, not the user's command**: the longest
committed suffix in the schema's opening or closing tags supplies a candidate
continuation. Before proposal, the host computes its exact rows from the live
parser. On device, an exact ID match advances one row; a veto fixes that row
and makes the remainder neutral. Any other divergence requires ordinary
verification. The cost report charges a fresh dense-row dictionary per
request, every hint descriptor, and the original upload span on each miss.
That dictionary is an alternative byte model, not a measured transfer or a
shared cache. The CUDA qualifier instead packs **each window independently**:
equal rows share one offset; a sparse row indexes 32-word exception groups,
and a dense row falls back to literals. It checks every decoded template word
before the guard replay and reports the encoded byte count.
On a miss that is a codec round-trip only: the verifier never consumes the
predicted rows. The scalar oracle checks the actual fallback plane instead.

On a reserved SM120 GPU with CUDA 13, `--cuda` in place of `--cpu` launches a
guard and a conditional plane writer as one CUDA graph. Qualification reads
back **after** graph completion and checks even the inactive tail on hits and
the untouched poisoned plane on misses. `--cpu` checks the same selector but
does not execute a CUDA graph. Neither mode runs a verifier or measures
inference throughput. A TP4 executor would also need a world-agreed predicate
before any rank enters a verifier collective, matched proposal confidence and
depth, and exactly-once verify/commit on either branch.

On c96044 (8 measured requests per workload, 4 distinct seeds per workload),
the compact predicate certified **0/46** named rounds: 40 had no ticket and
6 had a ticket but unsuitable drafts. The syntax hint certified **22/46**:
12 full matches and 10 at the first veto. All 170 prose rounds were already
parser-free; do not count them as grammar wins. Scalar comparison matched
6,544,800 verification words; including admission, the reader digest was
`8b5d6180d464a42f6a3c29c1862074bb13657dff45aa9a840b125f749f439a14`.

Dense named hint images took 4,233,920 bytes; independent encoded images
took 206,328 bytes (20.52× smaller), including row offsets and **all misses**.
This is not 20× faster inference: 24 rounds still need the exact host path
(1,833,016 bytes of the baseline's 4,390,608 changed-span upload). Encoding,
fallback and rank agreement have not been timed on the cards.

`--splice-stream "$WORK/named.p8g3"` instead of `--guard-stream` tests a third
arm on the same inputs. Before proposal it walks the schema hint, asking for a
compact certificate on the remaining depth at each reachable cursor. After
proposal the guard can consume an exact syntax prefix and then switch to the
stop-only or neutral template, without predicting the user's argument. A
different allowed transition still requires the exact fallback unless the
suffix certificate proves all its rows. Run the same `p8_guard --cpu` and
`p8_guard_cost.py` commands with the G3 file. The latter charges the extra
mode words on **every** round and counts the recorded fallback spans avoided
on **new** hits only. Neither byte counts nor coverage measure device latency.
For a proven neutral suffix, ordinary IDs cannot supply an added DSML marker
and invisible specials do not advance the parser. The guard checks this class
on every remaining proposal, **including those after an allowed EOS**; it
does not mark that suffix unreachable. Value-mode certificates retain the
stricter byte-budgeted plain class. The cost report charges the neutral-class
bitmap once per tokenizer.

`--held-out` in place of `--run6 "$C96044_JSON"` reconstructs single bash
calls from the reply slots in real-41 through real-64. These are successor
tokens in recorded tool calls, not sampled model proposals. Use coverage on
the pinned run6 proposals, not this projection, to decide on device testing.
