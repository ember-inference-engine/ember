<img src="docs/assets/ember-banner.webp" width="100%" alt="Ember: a fast pale craft trailing two red engine glows over a night coastline">

# Ember

**Ember** is an independent, Apache-2.0 **Rust serving runtime** for signed
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) CUDA-graph packages —
purpose-built to serve **DeepSeek-V4.1-Flash on four PCIe NVIDIA RTX PRO 6000
Blackwell (96 GB) GPUs with no NVLink, no Python, and no PyTorch at serve time.**

A single native binary verifies the signed package, loads weights and captured
CUDA graphs directly via the CUDA Driver API (`libcuda.so.1`), orchestrates all
four GPUs as one server, and exposes OpenAI, Anthropic, and Ollama HTTP APIs
for interactive coding agents and high-concurrency agent swarms.

---

## What's New in `v0.3.1`

- **Host-RAM VMM & Prefix-Cache Stalls Eliminated (`+29.8%` Multi-Agent Fleet Decode):**
  Eliminates Host-RAM VMM demote/restore step stalls under sustained multi-turn
  agent concurrency (`3.50 ms` median host step stall, `0` stalls `> 250 ms`
  during heavy burst; **`3,095 tok/s`** peak multi-agent fleet decode vs
  `2,384 tok/s` in `v0.3.0`, and `0` VMM tier-migration failures across
  **110.7 million** live page demotions and promotions over a 4-hour, 52,170-request
  soak with `0` HTTP errors).
- **Async Wide P2P Hydration & Async Reply Snapshots:**
  Overlaps cross-rank KV hydration and Phase-3 reply snapshot bursts off the
  host critical path with fail-closed `WaveResident` invalidation, owner-pin
  retention, and DMA-safe rank-verified rollback.
- **Bounded Engram Gather Pool (`48 → 2` threads/rank) & WaitPredictor Fix:**
  Cuts host thread/scheduling overhead, eliminates WaitPredictor spin storms,
  and hardens pinned-DMA lifetimes.
- **MTP / SA-16 Headroom, Admission, Core Safety & Observability Hardening:**
  Preserves full SA-16 extension ceilings across split-depth bidding and DP-EP
  verification, locks down scalar-gate aborts (lock-free CAS), tightens package,
  protobuf-wire, trust-root, vision, chat, and live Mission Control dashboard
  guards.

---

## What's New in `v0.3.0`

- **Live Dual-Mode Switching (Narrow TP4 ↔ Wide DP4-EP4) & Live Lane Rebalancing:**
  Low-concurrency requests execute across all 4 GPUs together in Narrow TP4 + CP4
  prefill for minimal single-user latency. Under load, Ember seamlessly flips to
  Wide DP4-EP4 (up to C1024 fleet concurrency) with zero restart, zero KV loss,
  and live GPU-to-GPU session migration over PCIe BAR1 P2P when rank load skews.
- **Sharded-KV Decode (CP4 / DCP Decode):**
  Long-context low-concurrency sessions drop 3/4 of replicated KV pages per GPU
  in zero copy, grow pages only on each page's owning GPU, and reassemble over
  PCIe BAR1 P2P with zero recompute if concurrency widens.
- **Multi-Token Prediction (MTP-5) + Suffix Automaton Speculative Decoding (SA-16):**
  Layers a CPU Suffix Automaton on top of the model's MTP-5 draft head to mine
  repeating code and conversation spans, verifying up to 16 tokens per step per
  lane with exact token-for-token parity.
- **Two-Tier VRAM + Host-RAM KV Cache (CUDA VMM):**
  Automatically extends GPU KV cache into Host-NUMA system RAM via CUDA VMM
  (`auto` budget sized from free host RAM after Engram + OS headroom), demoting
  cold prefixes on VRAM pressure and promoting them back to VRAM on hit while
  keeping cross-GPU BAR1 P2P strictly inside physical VRAM.
- **Cross-GPU Prefix Cache Sharing over PCIe BAR1 P2P:**
  Unifies prefix caches across all 4 GPUs — when a request lands on a rank whose
  peer already holds its prompt prefix, Ember transfers KV pages directly
  GPU-to-GPU over PCIe BAR1 instead of recomputing.
- **Co-Execution Prefill + Decode, Two-Batch Overlap (TBO) & W4A4 MXFP4 Prefill:**
  Paced prefill sub-chunks co-execute in lockstep with sibling decode steps,
  TBO hides PCIe All-to-All behind attention/GEMM compute, and native Blackwell
  FP4 tensor cores accelerate heavy prefill.
- **Hot-Expert Shadow Replication (Dynamic Shadow EPLB):**
  Replicates hot MoE experts across ranks so heavily routed tokens execute
  locally without a PCIe hop.
- **Zero-Dependency Live Mission Control WebUI (`tools/observability/ember_live.py`):**
  Single-file Python stdlib dashboard for live fleet & per-lane decode tok/s,
  TTFT/ITL quantiles, per-lane MTP+SA-16 acceptance, VRAM + Host-RAM KV capacity,
  BAR1 P2P hydration, live rebalance, and Shadow EPLB telemetry.

---

## Quickstart

### Option 1: Prebuilt Linux x86-64 Tarball (Recommended for Bare Metal)

Requires only Linux x86-64 (`glibc >= 2.35`, Ubuntu 22.04+) and an NVIDIA GPU
driver (`libcuda.so.1`). No CUDA toolkit, no Python, no Docker required.

```sh
curl -fsSLO https://github.com/ember-inference-engine/ember/releases/download/v0.3.1/ember-v0.3.1-linux-x86_64.tar.gz
curl -fsSLO https://github.com/ember-inference-engine/ember/releases/download/v0.3.1/SHA256SUMS
sha256sum -c SHA256SUMS
tar -xzf ember-v0.3.1-linux-x86_64.tar.gz
cd ember-v0.3.1-linux-x86_64
```

Serve a signed four-GPU DeepSeek-V4.1-Flash Dual-Catalog DP4-EP4 package from
[huggingface.co/ember-inference-engine](https://huggingface.co/ember-inference-engine):

```sh
./ember serve /path/to/package/model.safetensors \
  --publisher /path/to/trusted/publisher.json \
  --max-batch 256 --contract --bind 127.0.0.1 --port 8000
```

### Option 2: Minimal Docker Image (~40 MB)

`nvidia-container-toolkit` injects `libcuda.so.1` from the host driver. Always
pass `--ipc=host` and `--ulimit memlock=-1` for multi-GPU IPC and pinned host
Engram tables:

```sh
docker run --rm --gpus all --ipc=host --ulimit memlock=-1 \
  -p 8000:8000 \
  -v /path/to/package-dir:/models:ro \
  ghcr.io/ember-inference-engine/ember:v0.3.1 \
  serve /models/model.safetensors \
    --publisher /models/publisher.json \
    --max-batch 256 --contract --bind 0.0.0.0 --port 8000
```

### Option 3: Build from Source

Requires Linux x86-64 and Rust 1.94.1 (no CUDA toolkit or `nvcc` needed at build
time):

```sh
cargo build --locked --release --features cuda --bin ember
```

### Verify & Query

Once `GET /health` returns HTTP `200`, discover the served model ID from
`/v1/models`:

```sh
curl -fsS http://127.0.0.1:8000/health
model=$(curl -fsS http://127.0.0.1:8000/v1/models | jq -er '.data[0].id')
jq -n --arg model "$model" \
  '{model:$model, messages:[{role:"user",content:"Say hi in one word."}], max_tokens:16}' |
  curl -fsS http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' --data-binary @-
```

### Live Mission Control WebUI

Monitor any running Ember server in your browser with Python 3 stdlib only (no
`pip install`, no Prometheus/Grafana required). It is included both in the
repository (`tools/observability/ember_live.py`) and in the prebuilt release
tarball (`ember_live.py`):

```sh
# From a git clone (local Ember server on port 8000):
python3 tools/observability/ember_live.py \
  --target http://127.0.0.1:8000 --port 8099 --page-tokens 128

# Or from the extracted release tarball:
python3 ./ember_live.py \
  --target http://127.0.0.1:8000 --port 8099 --page-tokens 128
```

Then open **`http://127.0.0.1:8099`** in your browser to watch live fleet and
per-lane decode throughput, TTFT/ITL quantiles, per-lane MTP-5 + SA-16
acceptance, VRAM + Host-RAM KV (VMM) capacity, BAR1 P2P hydration, and Shadow
EPLB telemetry. To watch an Ember server on another machine on your network,
replace `--target` with `http://<your-ember-host>:8000`.

### Supported HTTP APIs

| Surface | Endpoints |
|---|---|
| OpenAI | `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/responses` |
| Anthropic | `POST /v1/messages`, `POST /v1/messages/count_tokens` |
| Ollama | `GET /api/tags`, `POST /api/show`, `POST /api/chat`, `POST /api/generate` |
| Operations | `GET /health`, `GET /metrics` (Prometheus + JSON) |

**Privacy notice:** Ember journals request and reply records locally by default.
Set `XDG_STATE_HOME` to an absolute path on a private local volume for the
service account (default `$HOME/.local/state/ember-request-records/`) and
configure retention as appropriate for your environment.

---

## Verified 4× RTX PRO 6000 Blackwell Measurements (`v0.3.0`)

Hardware: **4× NVIDIA RTX PRO 6000 Blackwell Workstation (96 GB GDDR7 each,
PCIe Gen4 x16 with P2P, no NVLink, 325 W/card)** + host RAM for shared Engram
tables (`188.8 GiB`) and Two-Tier CUDA VMM Host-RAM KV cache (`372,762` VRAM +
`527,821` Host-NUMA VMM = **`115.3M` live KV tokens** across 4 GPUs).

### Live Multi-Container Autonomous Coding Swarms (`325 W/card`)

Measured across live Docker coding-agent fleets running three independent
open harnesses (**`DSH`**, **`Pi`**, and **`omp`** — multi-turn subagents, file
edits, tool calls, and test runs; **`0` HTTP ≠ 200 across every run**):

| Live Swarm Workload (`325 W`) | Requests (HTTP 200) | Prompt Tokens (Cached %) | Engine Prefill / Decode (tok/s) | TTFT p50 / p95 (s) | Per-Req Decode p50 | Errors / Refused Restores |
|---|---:|---:|---:|---:|---:|---:|
| **`DSH` 16–17 cells** (interactive coding) | 308 – 796 | 62.0M – 108.5M (**95.1–98.4%**) | 4,013 – 9,058 / 843 – 1,076 | **0.13 – 0.73** / 0.44 – 2.72 | **73.9 – 188.4 tok/s** | `0 / 0` |
| **`Pi` 96 cells** (13.3 min) | 2,177 | 175.2M (**92.5%**) | **17,279** / **1,956** | **1.05** / 3.58 | **28.4 tok/s** | `0 / 0` |
| **`omp` 96 cells** (bursts to 361 active) | 2,925 | 92.5M (**84.5%**) | **32,534** / **2,030** | 3.04 / 21.54 | 8.6 tok/s | `0 / 0` |
| **152-cell Mixed 3-Harness Soak (`31 DSH + 69 omp + 52 Pi`, 61.6 min)** | **13,518** | **969.2M** (**92.7%**) | **19,947** / **2,107** | **1.37** / 7.79 | 12.0 tok/s | **`0 / 0`** |

During the 61.6-minute 152-cell mixed soak (`12,350` tool calls, `6.54M` output
tokens), Two-Tier VRAM + Host-NUMA VMM scaled smoothly from `0 → 527,821`
Host-NUMA pages (`100%` of host tier = `67.6M` spilled tokens + `46.6M` in
VRAM), demoting `586,660` pages (`66.8 GB` PCIe) and swap-promoting `40,149`
pages (`4.57 GB`) back into GDDR7 with **`0` migration failures**.

### Full C1–C1024 Multi-Turn Agent Replay Ladder (`325 W/card`)

Descending multi-turn coding/tool-calling replay ladder (`42,460 × HTTP 200`,
`0` failed turns, `0` faults, `SINGLE-POWER`), plus Two-Tier Host-RAM VMM
verification at C512/C1024 (`31,788 × HTTP 200`, `0` failed turns):

| Fleet Concurrency | Output (tok/s) | Host-VMM ON (tok/s) | TTFT p50 / p95 (ms) | SA-16 Accept % | Active Mode |
|---:|---:|---:|---:|---:|---|
| **C1** | **496.0** | — | **6.3** / 17.3 | — | Narrow TP4 + SA-16 |
| **C4** | **1,098.1** | — | **15.8** / 32.3 | 54.8% | Narrow TP4 + SA-16 |
| **C8** | **1,461.1** | — | **16.4** / 62.1 | 51.5% | Narrow TP4 + SA-16 |
| **C16** | **1,938.5** | — | **25.5** / 107.4 | 56.0% | Narrow TP4 + SA-16 |
| **C32** | **2,842.8** | — | **33.9** / 92.3 | 38.3% | Narrow ↔ Wide |
| **C64** | **4,464.0** | — | **44.5** / 128.7 | 43.8% | Wide DP4-EP4 + CP-KV |
| **C128** | **6,687.8** | — | **57.1** / 177.3 | 46.4% | Wide DP4-EP4 + CP-KV |
| **C256** | **9,270.6** | — | **80.6** / 262.8 | 49.7% | Wide DP4-EP4 + CP-KV |
| **C512** | **12,363.9** | **11,734.6** | **115.3** / 419.9 | 53.7% *(63.4% VMM)* | Wide DP4-EP4 + VMM |
| **C1024** | **13,934.3** | **13,304.9** *(warm)* / **13,115.9** | **208.5** / 790.2 *(184.9–187.3 VMM)* | 50.2% *(60.2% VMM)* | Wide DP4-EP4 + VMM |

- **Cold unique-prompt CP4 prefill (`C1`, `0` cached tokens):** **32k in 0.730 s**
  (~44.9k tok/s), **64k in 1.302 s** (~50.3k tok/s), **128k in 2.553 s** (~51.3k tok/s).
- **Exactness & Quality:** **58/58** GSM8K (`STABLE-64`) at C8 and C32;
  **99.97–100%** schema-valid tool calls across all rungs; **128/128 (100.0%)**
  128k–768k W4A4 MXFP4 NIAH retrieval parity (vs `127/128` 8-bit baseline);
  **90.1% pass@2** (`50.3%` pass@1) on Aider Polyglot 4×225, `900/900` cases (v0.3 release-candidate build `ede45700a9`).

---

## Attributions & Acknowledgments

Ember stands on the shoulders of extraordinary open engineering from the
inference community:

- **[NVIDIA Hyperflare](https://github.com/NVIDIA/hyperflare-inference)** —
  reference package format, CUDA-graph serving architecture, and contracts
  (Apache-2.0).
- **[FlashInfer](https://github.com/flashinfer-ai/flashinfer) & `b12x` Authors** —
  Blackwell SM120 FP8/FP4 micro-scaled kernels and experimental `b12x` ops
  (Apache-2.0).
- **[Local Inference Lab](https://huggingface.co/local-inference-lab)** —
  pioneering open Blackwell package exports and recipes that enabled community
  work on 4× PCIe Blackwell systems.
- **[DeepSeek](https://github.com/deepseek-ai)** — DeepSeek-V4.1-Flash model
  architecture, Engram tables, DSML prompt encoder, and conformance recipes
  (MIT).

## License

Ember is licensed under the **[Apache License, Version 2.0](LICENSE)**.
See [NOTICE](NOTICE) for every third-party file and fixture in this repository,
[CARGO-NOTICES.txt](CARGO-NOTICES.txt) for all Rust crate dependencies, and
[docs/INDEPENDENCE.md](docs/INDEPENDENCE.md) for the line-by-line format-fact
ledger. Model weights and replay packages are distributed separately under their
publishers' terms.
