# API compatibility fixtures

Checked-in wire-shape corpus for the client/API compatibility ticket (docs/85).
It records the exact OpenAI-compatible, Anthropic-compatible and Ollama-compatible
request and reply shapes this server speaks.

## Honesty boundary

- Source pin: `github.com/NVIDIA/flare-local-inference@bce032c014bae34502ba22d3304fa084d5b40afe`.
- The files under `requests/` are client SDK request shapes: JSON a real client sends,
  made deterministic for review.
- The files under `responses/`, `streams/` and `errors/` are the exact bodies the pure
  builders emit. The `.sse` frames are parsed and compared frame-for-frame by the
  `api_compat_*_stream_matches_the_builder` tests, and the Ollama `.ndjson` lines by
  `serve::tests::ollama_reply_and_stream_builders_match_the_api_compat_fixtures`; the
  other responses/errors are pinned by the named builder field-shape tests recorded in
  `MANIFEST.json`. The test name is authoritative for the shape. JSON key order and
  the exemplar ids/timestamps are not part of the contract.
- `created`, `id`, Ollama `digest` and similar dynamic values are exemplars, not values
  a live server must reproduce byte for byte. The model id `org/checkpoint`, the ids
  such as `cmpl-ember-example`, `msg-ember-example` and `resp-ember-example`, and the
  epoch `1700000000` are placeholders chosen for determinism.
- There was **no GPU** and **no live-model capture** in the cell that produced this
  corpus. Nothing here was recorded from a running inference server. These fixtures
  document the protocol contract only.
- `docs/history/85-route-matrix.md` is the route/control matrix: which route accepts which
  controls, and which refusals are documented. Check it before assuming a control is
  honoured.

## Stream encoding

Every `.sse` file is LF-terminated (no CRLF), frame-separated by one blank line, and
ends with a blank line. `data:` lines carry a single JSON object, except the OpenAI
terminal `data: [DONE]` sentinel. Anthropic and Responses streams use named
`event:` lines and have no `[DONE]`.

Every `.ndjson` file is LF-terminated with exactly one JSON object per line and no
blank lines. Ollama generation streams use this form; the last line is the terminal
`done:true` object and there is no `[DONE]` sentinel.

## Files

| Path | Route | Kind |
| --- | --- | --- |
| `requests/chat.text.json` | `POST /v1/chat/completions` | request |
| `requests/chat.stream.json` | `POST /v1/chat/completions` | request |
| `requests/completions.text.json` | `POST /v1/completions` | request |
| `requests/completions.echo-zero-n2.json` | `POST /v1/completions` | request |
| `requests/completions.stream.json` | `POST /v1/completions` | request |
| `requests/completions.multi.json` | `POST /v1/completions` | request |
| `requests/completions.multi.stream.json` | `POST /v1/completions` | request |
| `requests/messages.text.json` | `POST /v1/messages` | request |
| `requests/messages.stream.json` | `POST /v1/messages` | request |
| `requests/messages.count_tokens.json` | `POST /v1/messages/count_tokens` | request |
| `requests/messages.output_config.json` | `POST /v1/messages` | request |
| `requests/responses.text.json` | `POST /v1/responses` | request |
| `requests/responses.stream.json` | `POST /v1/responses` | request |
| `requests/ollama.show.json` | `POST /api/show` | request |
| `requests/ollama.generate.json` | `POST /api/generate` | request |
| `requests/ollama.generate.stream.json` | `POST /api/generate` | request |
| `requests/ollama.chat.json` | `POST /api/chat` | request |
| `requests/ollama.chat.stream.json` | `POST /api/chat` | request |
| `requests/ollama.chat.python-default.json` | `POST /api/chat` | request |
| `responses/health.json` | `GET /health` | response |
| `responses/models.list.json` | `GET /v1/models` | response |
| `responses/models.list.audio.json` | `GET /v1/models` | response (vision+audio input) |
| `responses/models.retrieve.json` | `GET /v1/models/org/checkpoint` | response |
| `responses/completions.text.json` | `POST /v1/completions` | response |
| `responses/completions.echo-zero-n2.json` | `POST /v1/completions` | response |
| `responses/completions.multi.json` | `POST /v1/completions` | response |
| `responses/messages.text.json` | `POST /v1/messages` | response |
| `responses/messages.count_tokens.json` | `POST /v1/messages/count_tokens` | response |
| `responses/responses.text.json` | `POST /v1/responses` | response |
| `responses/ollama.tags.json` | `GET /api/tags` | response |
| `responses/ollama.show.json` | `POST /api/show` | response |
| `responses/ollama.show.audio.json` | `POST /api/show` | response (audio capability) |
| `responses/ollama.generate.json` | `POST /api/generate` | response |
| `responses/ollama.chat.json` | `POST /api/chat` | response |
| `errors/models.unknown.json` | `GET /v1/models/nope` | error |
| `errors/completions.fanout.json` | `POST /v1/completions` | error |
| `errors/completions.logprobs.json` | `POST /v1/completions` | error |
| `errors/messages.missing-version.json` | `POST /v1/messages` | error |
| `errors/messages.tools.json` | `POST /v1/messages` | error |
| `errors/messages.assistant-prefill.json` | `POST /v1/messages` | error |
| `errors/ollama.unknown-model.json` | `POST /api/generate` | error |
| `errors/ollama.unsupported-option.json` | `POST /api/generate` | error |
| `errors/ollama.assistant-prefill.json` | `POST /api/chat` | error |
| `errors/metrics.unknown-format.json` | `GET /metrics` | error |
| `errors/unknown-route.json` | `GET /v1/no-such-route` | error |
| `errors/request.too-large.json` | `POST /v1/chat/completions` | error |
| `streams/chat.sse` | `POST /v1/chat/completions` | stream |
| `streams/completions.sse` | `POST /v1/completions` | stream |
| `streams/completions.multi.sse` | `POST /v1/completions` | stream |
| `streams/messages.sse` | `POST /v1/messages` | stream |
| `streams/responses.sse` | `POST /v1/responses` | stream |
| `streams/ollama.generate.ndjson` | `POST /api/generate` | stream |
| `streams/ollama.chat.ndjson` | `POST /api/chat` | stream |

`MANIFEST.json` maps each path above to its route, method, kind and the test that
pins it.

The completion fixtures cover a single prompt, `n=2` with `max_tokens: 0`, a prompt
array of strings with `n=2` buffered and streamed, and the refusal when the prompt
count times `n` exceeds the 128-choice fan-out limit. In the multi-choice shapes a
choice index is `prompt_index * n + choice_index`.

## Error envelope

Error fixtures are `{"status": <http status>, "body": <the JSON body>}`. The body
keeps the protocol's own envelope: OpenAI-style routes use
`{"error":{"message","type","param","code"}}`, Anthropic routes use
`{"type":"error","error":{"type","message"}}`, and Ollama generation routes use
`{"error":"message"}`. The auth 401 for `/api/*` keeps the OpenAI-shaped envelope
that discovery already used.
