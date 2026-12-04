<img src="docs/assets/ember-banner.webp" width="100%" alt="Ember: a fast pale craft trailing two red engine glows over a night coastline">

# Ember

Ember serves **DeepSeek V4.1 Flash on four NVIDIA RTX PRO 6000 Blackwell GPUs**.
It is a Rust runtime for signed [hyperflare](https://github.com/NVIDIA/hyperflare-inference)
packages. The package supplies the weights, CUDA graphs and request contracts;
Ember verifies it, loads one rank per GPU, and runs the four ranks as one HTTP
server. Neither Python nor PyTorch is needed at serve time.

## What's new since v0.1.1

- **More concurrent decodes can speculate.** The previous release drafted
  tokens for up to four streams at a time. With a matching set of signed
  graphs, Ember can now draft and verify across 32 or 64 streams. A package
  without the wide graphs does not acquire those capabilities from the server.
- **Returning conversations can outlive their GPU cache slots.** When the
  paged cache fills, Ember can move an idle conversation's attention state to
  host RAM. On return, all four ranks restore it into fresh GPU pages before
  reusing the prefix. The host tier is bounded, drops its oldest entries first,
  and does not survive a restart. A miss goes through normal prefill.
- **Less work between GPU launches.** During a wide speculative round, Ember
  can prepare the next round while the current graph runs. At a join or a
  change of shape it checks agreement across the ranks before proceeding.
- **Package-driven defaults.** The four-GPU boot below admits new requests
  while others decode. Session caching, speculative decoding and prefix
  continuation are selected from the available package graphs and memory;
  no extra tuning flags are needed to enable them.

## Build and serve

Use Linux x86-64 and Rust 1.94.1 (the tested toolchain). The CUDA build loads
the NVIDIA driver dynamically: you need a compatible driver to **serve**,
but not the CUDA toolkit or `nvcc` to **build**.

```sh
cargo build --locked --release --features cuda --bin ember
```

The tested machine has four 96 GB RTX PRO 6000 Blackwell cards with working
peer-to-peer transfers over PCIe. Plan for host RAM as well as VRAM:
DeepSeek's Engram lookup tables live in host memory. The measurement host
had about 503 GiB of RAM; that is a test configuration, not a minimum.

Obtain a four-rank GB202 replay package, not a raw model checkpoint. One
[public DeepSeek V4.1 Flash package](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE/tree/2f5e650ab0616ea54140e502d91ef3620d8bc0cb)
tested on this hardware is about 524 GB on disk. Keep `model.safetensors`
with its companion files. Obtain or verify the publisher profile through a
trusted channel: a profile supplied by an untrusted package is not itself
proof of provenance. The model and its production package are not included
in this repository.

**Privacy:** Ember journals request and reply content locally by default.
Set `XDG_STATE_HOME` to an absolute path on a private local volume for the
service account. Otherwise the journal goes under
`$HOME/.local/state/ember-request-records/`. Restrict access, allow space
for it and set a retention policy; old records are not automatically deleted.

```sh
target/release/ember serve /path/to/package/model.safetensors \
  --publisher /path/to/trusted/publisher.json \
  --gpus 0,1,2,3 --contract --bind 127.0.0.1 --port 8000
```

`--contract` uses the package's own prompt and tool-call rules. Once
`/health` returns HTTP 200, get the model ID from the server rather than
guessing it. This example uses `curl` and `jq`:

```sh
curl -fsS http://127.0.0.1:8000/health
model=$(curl -fsS http://127.0.0.1:8000/v1/models | jq -er '.data[0].id')
jq -n --arg model "$model" \
  '{model:$model, messages:[{role:"user",content:"Say hi in one word."}], max_tokens:16}' |
  curl -fsS http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' --data-binary @-
```

| API | Endpoints |
|---|---|
| OpenAI | `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/responses` |
| Anthropic | `POST /v1/messages`, `POST /v1/messages/count_tokens` |
| Ollama | `GET /api/tags`, `POST /api/show`, `POST /api/chat`, `POST /api/generate` |
| Operations | `GET /health`, `GET /metrics` |

## Four-card measurements

**Recorded coding conversations, 4 December 2026.** One pre-release build
replayed real multi-turn coding sessions, including tool calls and tool
results, against a tuned four-card package. Each concurrency level had two
warm-up turns per lane and a 60-second measurement window. Output tokens/s
is the **aggregate across clients**; time to first token is per request. These
are measurements of one boot, not guaranteed rates for the public package.

| Concurrent clients | Output tokens/s | Median time to first token | 95th percentile | Failed turns |
|---:|---:|---:|---:|---:|
| 1 | 422.5 | 53 ms | 97 ms | 0 |
| 4 | 858.2 | 54 ms | 299 ms | 0 |
| 8 | 1,230.9 | 23 ms | 174 ms | 0 |
| 16 | 1,596.5 | 70 ms | 216 ms | 0 |
| 32 | 1,941.0 | 157 ms | 462 ms | 0 |
| 64 | 2,620.6 | 334 ms | 1,958 ms | 1 |

At 64 clients the model emitted a tool call with a duplicate parameter name.
Ember refused it; the run did **not** pass the client's zero-failure check.
Higher total throughput also came with a longer wait for the slowest clients.

**Cold documents and returning conversations, 3 December 2026.** In a
separate four-card run with no cached input, the first token arrived in
**1.59 s for 65,404 input tokens** and **3.23 s for 130,850**. In a cache
pressure test on that package, a returning conversation reused **104,064
tokens** from a host checkpoint: **133 ms** to first token, versus **2.60 s**
on its cold request. These are individual request timings; a cold first turn
and a cached follow-up are not the same workload.

## License

Ember is licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for
third-party code and data. Model weights and replay packages are distributed
separately under their publishers' terms.
