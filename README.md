<img src="docs/assets/ember-banner.webp" width="100%" alt="Ember: a fast pale craft trailing two red engine glows over a night coastline">

# Ember

Ember serves **DeepSeek V4.1 Flash** on four NVIDIA RTX PRO 6000 Blackwell cards
(tensor parallel 4). It is a **replay runtime** written in Rust: the model's
arithmetic lives in a signed package of captured CUDA graphs, and Ember loads that
package and replays it. There is no Python and no PyTorch at serve time.
Everything around the graphs is Ember's: which request runs when, where its KV
cache lives, what gets cached, when to speculate, and how four cards agree before
a token reaches a client.

The rule over all of it is **exact serving**: the same token ids as plain
one-token-at-a-time decode of the same package. A request the package cannot
honour gets a typed refusal instead of a silent approximation.

## Where packages come from

Packages are produced by the exporter in NVIDIA's
[hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference), which runs
the model once and captures every kernel launch, for every shape the package will
serve, as CUDA graphs. It then writes those graphs and the weights into one signed
file. The kernels inside are FlashInfer's
[b12x](https://github.com/flashinfer-ai/flashinfer/tree/main/flashinfer/experimental/b12x)
kernels. Our export patches add exact prefill attention kernels and other export
changes; they are not published yet. Ember verifies a package's signature
before it serves it.

## How a request is served

```mermaid
flowchart TB
  C[client] --> F[HTTP front]
  F --> W[world front: one wave to all four ranks]
  W --> R[four rank servers, one per card]
  subgraph R[each rank: one card, one CUDA context]
    CT[contract: chat template and tool grammar] --> PC[prefix cache restore]
    PC --> AD[admission: lane and KV pages]
    AD --> PF[prefill rungs]
    PF --> DC[decode rounds with MTP speculation]
  end
  R --> AG{all four ranks agree?}
  AG -->|yes| OUT[stream tokens to the client]
  AG -->|no| ABORT[typed 502]
```

- **Load.** Ember does what NVIDIA's loader does, explicitly. It reserves the
  package's virtual address ranges, maps every allocation at its declared
  address, copies the stored extents and registers the kernels. The graphs are
  address-baked, so nothing is recompiled.
- **Four cards, one answer.** `ember serve --gpus 0,1,2,3` runs one rank server
  per card in one process, and their graph launches run in lockstep. A rank's
  answer is published only when all four ranks return the same body and the same
  completion record. Otherwise the request fails with a typed 502, never with
  text one card disputes.
- **Contract.** The prompt is rendered with the package's own chat template and
  tool grammar. Which graphs a request runs follows from each graph's declared
  kind: init, prefill, snapshot or decode.
- **Prefix cache.** A follow-up turn restores the KV state of the prefix it
  shares with an earlier request, so only new tokens are prefilled. Snapshots
  are kept in memory, with an optional checkpoint tier on disk. Every restore is
  audited against page ownership.
- **Admission.** Each request gets a lane and KV pages from a shared pool, up to
  32 lanes, and can join while other lanes are decoding.
- **Prefill.** Prompts run through fixed-size captured rungs of 128, 1,024 and
  8,192 tokens. Long prompts run on two pipelined 4,096-row lanes.
- **Engram.** DeepSeek V4.1's Engram tables live in host RAM. The card hashes
  the token ids into a mapped host ring. A CPU worker per table gathers the rows
  and a transfer stream copies them back before the graph's lookup runs.
- **Speculative decode.** The captured decode graphs draft tokens with the
  model's MTP head, verify them with the full model and accept a prefix, all on
  the card. Ember decides which lanes speculate and how deep, and commits only
  the accepted prefix.
- **Logits gather.** The vocabulary is split across the four cards. One kernel
  writing to three peer cards at once collapses to about 1.3 GB/s on PCIe hosts
  where the cards hang off CPU root ports. Ember replaces it with four
  one-destination copies: 8.74 → 1.07 ms at 32 rows, bit-identical.

## Quick start

Requires Linux x86-64, Rust 1.94.1, four RTX PRO 6000 cards, a package and its
publisher profile.

```sh
cargo build --locked --release --features cuda
target/release/ember serve <package> --publisher <publisher.json> \
  --gpus 0,1,2,3 --contract --bind 127.0.0.1 --port 8000
```

`--contract` stages every request from the package's contracts and is required
to serve tools.

```sh
curl -fsS http://127.0.0.1:8000/health
MODEL=$(curl -fsS http://127.0.0.1:8000/v1/models | jq -r '.data[0].id')
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi in one word.\"}],\"max_tokens\":16}"
```

| family | routes |
|---|---|
| OpenAI | `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/responses`, `GET /v1/models` |
| Anthropic | `POST /v1/messages`, `POST /v1/messages/count_tokens` |
| Ollama | `GET /api/tags`, `POST /api/show`, `POST /api/generate`, `POST /api/chat` |
| operations | `GET /health`, `GET /metrics` |

Streaming is SSE for the OpenAI and Anthropic routes and NDJSON for Ollama.
Tool calls are served on `/v1/chat/completions`. Any OpenAI- or
Anthropic-compatible coding agent can use Ember as its model.

## Measured performance

lil-bench 1.7.1, one host (2× AMD EPYC 72F3, four RTX PRO 6000 on PCIe Gen4
root ports, no PCIe switch), 450 W cap, the same package for both engines.
Output tokens/s at empty context, and prefill tokens/s:

| engine | 1 stream | 8 | 16 | 32 | prefill 32k | prefill 128k |
|---|---:|---:|---:|---:|---:|---:|
| **Ember** | 283–289 | 1,074–1,095 | 1,337–1,350 | 1,518–1,521 | 21,012–21,275 | 23,372–23,475 |
| hyperflare (NVIDIA runtime) | 225.3 | 725.0 | 919.4 | 1,232.2 | 22,272 | 22,571 |

Under replayed coding-agent traffic at 16 concurrent agents (280 W), Ember
produced 474.8 output tokens/s against 380.0, with a p95 time to first token of
0.68 s against 5.68 s. Other platforms are not measured.

## Known limits

- **Omitted `max_tokens` defaults to 64 tokens.** Send `max_tokens`.
- **Wide speculation is off by default.** Speculating across many streams at
  once does not yet give token-identical output to plain decode, so it is
  opt-in.
- **CPU use under load.** At 16 agents Ember uses more CPU per output token than
  hyperflare (29.2 against 20.2 CPU-seconds per 1,000 tokens), mostly in the
  Engram workers. At idle it uses almost none.
- **PCIe relaxed ordering** must stay off; Ember aborts with it on.

## Repository

| path | what it is |
|---|---|
| `crates/ember-core` | package format, signatures, catalogue, graph records |
| `crates/ember-cuda` | thin CUDA driver bridge (`cuda` feature) |
| `crates/ember-ir` | reading address-baked CUDA launch records |
| `crates/ember-ref` | CPU reference ops and the grammar oracle |
| `crates/ember-capture` | capture, replay and diff one kernel launch |
| `crates/ember-export`, `crates/ember-repro` | graph emitter and package assembly |
| `crates/ember-cli` | the `ember` binary and its server (`src/serve/`) |
| `fixtures/`, `vendor/`, `trust/` | test packages, vendored template engine and prompt encoder, publisher trust root |

## License

Apache License 2.0; see `LICENSE` and `NOTICE`.
