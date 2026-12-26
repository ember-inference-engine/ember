# Dual-Catalog Elastic Parallelism: Zero-Latency-Tax MoE Serving on Commodity PCIe Blackwell GPUs

**Technical Report · Zenodo v2 Draft (`Ember v0.4.0`, supersedes `v0.3.0` DOI `10.5281/zenodo.25412470`)** · `cs.DC` (Distributed, Parallel, and Cluster Computing); `cs.AI` (Artificial Intelligence) · December 2026

**David Sluys**  
*Ember Inference Engine* · `https://github.com/ember-inference-engine/ember` · `https://huggingface.co/ember-inference-engine` · Discord: `https://discord.gg/ebasbwX28`

---

> ### At a Glance (Result & Mechanism)
>
> **The Result:** On **4 commodity PCIe Gen4 $\times$16 NVIDIA RTX PRO 6000 Blackwell GPUs** wired to direct CPU root ports with **no NVLink and no PCIe switch** at **325 W/card** (`+250` core / `+6000` mem NVML VF offset), a single signed CUDA-graph package served by **Ember `v0.4.0`** (a standalone Apache-2.0 Rust runtime linking only `libcuda.so.1`) **beats the public `600 W` Hyperflare TP4 reference (`#895`, `+150` core / `+2500` mem) on decode at every published rung — and beats `450 W` pure Tensor Parallelism at every rung except `C=8`/`C=16` (within 3% at `125 W/card` less power; `377.5` `lil-bench` / `588.6–603.1` real coding at `C=1`, `3.3 ms` G6 / `7.2 ms` ladder median TTFT; `2,320–2,338` `lil-bench` / `2,848.5` real at `C=32`; `4,524.7` vs `2,580.5` at `C=64`)** while scaling past pure TP4's `C=128` wall (`4,100.6 tok/s`) to **`9,563.9 tok/s` at `C=256`** and **`14,300.4 tok/s` at `C=1024`** (`179.5 ms` p50 TTFT, `99.96%` cached, `180.0M`-token Two-Tier KV [`40.3M` GDDR7 + `139.7M` Host-NUMA VMM] ON, `0` failed turns). On unmodified public `lil-bench` (`v0.9.1` / CLI `1.7.1`), `v0.4.0` delivers **`51,230 tok/s` (`2.509 s`)** 128k cold prefill (`81.7%` of `600 W OC` `#895`'s `62,727 tok/s` at `54%` power cap = `1.51×` tok/s/W), **`2,337.8 tok/s` at `C=32` @ `128k` context** (`+0.7%` vs `ctx=0`), and **`13,530.3 tok/s`** (`10.89 tok/s/W` at `1,242 W` avg; `10.41 tok/s/W` at `1,300 W` cap; GPU board power) pure `ctx=0` decode at `C=1024`—with `0` faults across all suites.
>
> **Why Prior Systems Can't Do This (The Mechanism):** Grouped-Query Attention (GQA) shards KV heads across Tensor Parallel ranks, so switching parallelism modes forces multi-second stop-the-world KV layout re-sharding. **DeepSeek-V4.1-Flash** uses single-head compressed Multi-Head Latent Attention (MLA) whose paged KV blocks (`113,920 B/page`) and continuation rows (`3,043,840 B/slot`) are **bit-for-bit identical across TP4, DP4-EP4, and CP4**. Combining that layout invariance with in-place EP4-local MoE under TP4 Attention reduces `Narrow → Wide` escalation to a **`0.00 ms` / `0 B` metadata ownership flip** and `Wide → Narrow` live consolidation to **`0.42–2.79 ms`** of overlapped PCIe P2P whole-page copies—sharing all 96 routed experts/rank (`67.2 GiB/rank`) with zero weight duplication.

---

## Abstract

Serving frontier sparse Mixture-of-Experts (MoE) language models with Multi-Head Latent Attention (MLA), host-resident Engram tables, and speculative decoding on commodity multi-GPU PCIe servers without NVLink exposes a sharp static-parallelism dilemma. On four NVIDIA RTX PRO 6000 Blackwell GPUs (SM120a, 96 GB GDDR7 each, PCIe Gen4 $\times$16 direct CPU root ports, no switch, no NVLink) running DeepSeek-V4.1-Flash (384 routed NVFP4 experts, 96 experts/rank, 183.1 GiB 1$\times$ shared host Engram), pure Tensor Parallelism (TP4, `450 W`) achieves fast single-stream decode (**469.6 tok/s** at `C=1`) but duplicates KV caches across all four GPUs, saturating at `C=128` (**4,100.6 tok/s**) and unable to serve `C=256–1024`. Conversely, pure Data-Parallel Attention with Expert-Parallel MoE (DP4-EP4, `450 W`) scales via four disjoint KV pools to **6,980.2 tok/s** at `C=256`, yet pays an irreducible **8–11 ms/round** low-load floor—cutting `C=1` decode by **2.12$\times$** (**221.5 tok/s**).

We present **Ember `v0.4.0`** and the **Dual-Catalog DP4-EP4 + CP4** architecture: a single signed CUDA-graph package and standalone Apache-2.0 Rust runtime (zero Python, PyTorch, or NCCL at serve time) that removes the latency–throughput trade-off on commodity PCIe GPUs. Exploiting two structural invariants—(1) single-head MLA KV pages and continuation states are **100% layout-identical** across TP4, DP4-EP4, and CP4, and (2) TP4 Attention's output AllReduce replicates activations across ranks so each GPU executes its 96 resident EP4 routed experts locally with **zero EP All-to-All** and **zero routed-expert weight duplication**—Ember executes **`0.00 ms` / `0 B`** `Narrow → Wide` escalation and **`0.416–2.794 ms`** overlapped PCIe P2P `Wide → Narrow` consolidation.

Over one shared resident weight arena (`83.92 GiB/rank` mapped VRAM in `v0.4.0`, reclaiming `-6.68 GiB` fleet VRAM vs `v0.3.1`), `Ember v0.4.0` unifies dual-catalog switching, `CP4` context-parallel prefill and sharded-KV decode, causal split-depth `SA-16` speculation with fail-closed boot-time CUDA-graph attestation, live **Elastic `k4` Shadow Expert Load Balancing (`--ep-shadow auto`)**, demote-before-park Two-Tier GDDR7 + Host-NUMA VMM KV (`180.0M` live KV tokens = `40.3M` GDDR7 + `139.7M` Host-NUMA VMM), and agentic session primitives (Named Brain Anchors, `/v1/continuations`, `DELETE /v1/sessions/{id}`). Evaluated live at **325 W/card** across both unmodified public `lil-bench` (`v0.9.1` / CLI `1.7.1`: `377.5` C=1, `2,337.8` C=32 @ `128k`, `13,530.3 tok/s` pure `ctx=0` decode at `C=1024`, `51,230 tok/s` 128k cold prefill) and a full 10-rung real multi-turn coding agent ladder (`588.6–603.1` C=1 through `9,563.9` C=256 and `14,300.4 tok/s` warm `C=1024` with full `180.0M` Two-Tier KV active, `0` failed turns), `Ember v0.4.0` also achieves **`58/58` (`0` flips)** exact first-token logits/greedy parity, **`22/22` (`100%`)** 4k–128k NIAH recall, **`56/58` (`96.6%`)** GSM8K, **`35/36`** agentic coding, **`4/4`** speculative `response_format=json_schema`, and **`32/32`** concurrent wide-batch tool calling. To make every claim independently verifiable, we release the standalone runtime alongside clean Apache-2.0 `v0.4.0` snapshots of all three SM120a export-stack repositories and a step-by-step Self-Export Runbook.

---

## 1. Introduction

Interactive coding agents, multi-turn tool-calling workflows, long-context repository analysis, and parallel reinforcement-learning rollouts span three orders of magnitude of concurrency on a single node. Within one minute, a four-GPU PCIe workstation or 4U server can move from a single interactive developer turn (`C=1`, demanding sub-10 ms TTFT and >500 tok/s decode) to a burst of 128–1,024 concurrent agent turns (`C=128–1024`, demanding multi-thousand-tok/s aggregate throughput and >100M tokens of resident prefix KV cache), punctuated by 64k–128k-token cold prompt prefills.

### 1.1 Why Prior Systems Cannot Solve This Without a Latency Tax

On commodity 4$\times$ PCIe Blackwell servers without NVLink (`4× NVIDIA RTX PRO 6000 Blackwell`, 96 GB GDDR7, PCIe Gen4 $\times$16 direct CPU root ports), every static parallelism strategy leaves most of the envelope on the table:

1. **Pure Tensor Parallelism (TP4) hits a KV and collective wall at moderate concurrency.** Sharding attention heads, dense projections, and vocabulary minimizes per-rank weight traffic and reaches **469.6 tok/s** (`6.15 ms/round`) at `C=1` (`450 W`). Because every GPU replicates the full fleet's KV cache, throughput saturates at `C=128` (**4,100.6 tok/s**) and `C=256–1024` cannot fit.
2. **Pure DP4-EP4 pays a >2$\times$ low-load floor.** Four independent Data-Parallel attention replicas paired with Expert-Parallel MoE (`96/384` routed experts/rank) unlock 4$\times$ aggregate KV capacity and reach **6,980.2 tok/s** at `C=256`. At low load (`C=1–16`), however, every GPU streams replicated 40-layer dense/attention weights (`6.68 GB` vs `1.97 GB`), replicated BF16 LM heads (`2.65 GB` vs `0.66 GB`), 64-head MLA attention, replicated 3-layer draft weights, and PCIe EP All-to-All collectives—an irreducible **8–11 ms/round** floor that cuts `C=1` decode to **221.5 tok/s** (`2.12×` slower than TP4).
3. **GQA-based elastic parallelism incurs multi-second reconfiguration pauses.** Recent elastic serving frameworks such as *xInfer* [1] (`arXiv:2612.05145`) dynamically consolidate dense GQA replicas during offline long-tail batch drains on NVLink H100 clusters. Because GQA partitions KV heads across TP ranks, changing parallelism degree requires re-sharding head-partitioned KV tensors across GPUs—taking ~5 s on Qwen3-14B even with pipelined transfers. Multi-second pauses are viable for offline batch drains, but incompatible with interactive multi-turn agents whose concurrency fluctuates every few hundred milliseconds.

### 1.2 Key Architectural Insight

Two structural properties of **DeepSeek-V4.1-Flash** eliminate KV re-sharding and routed-weight duplication completely when paired with ahead-of-time signed CUDA-graph packaging:

1. **Layout-Invariant Single-Head MLA State:** DeepSeek-V4.1 compresses keys and values into a single latent head (`num_key_value_heads = 1`). Both its paged KV blocks (`113,920 B/page` across 8 planes) and live continuation states (`3,043,840 B/slot` across 45 bands) are **bit-for-bit identical** across TP4, DP4-EP4, and CP4. Switching modes never transposes or re-shards a single KV tensor: `Narrow → Wide` is a **`0.00 ms` / `0 B`** metadata ownership partition, and `Wide → Narrow` is pure whole-page PCIe P2P DMA (`0.42–2.79 ms` on PCIe Gen4 $\times$16).
2. **In-Place EP4-Local MoE Under TP4 Attention:** In low-concurrency **Narrow** mode (`TP4-Attention + EP4-local-MoE`), the TP4 attention output AllReduce leaves post-attention hidden states identically replicated on all four GPUs. Each GPU routes and evaluates only its **96 resident EP4 experts** in place—over the exact same `67.2 GiB/rank` weight arena used by **Wide** DP4-EP4—and sums partial expert outputs via one lossless BF16 AllReduce, eliminating EP All-to-All and requiring repacking of only `839.2 MiB/rank` of K-sharded/misaligned dense projections.

### 1.3 What Is New in Ember `v0.4.0`

- **Single-Package Dual-Catalog + CP4 Architecture (§3.1):** Unifies `narrow-*`, wide `DP4-EP4`, `coexec_prefill*`, and `cp4_*` (context-parallel prefill & sharded-KV decode) in one signed `277`-graph package over a shared `67.2 GiB/rank` routed-expert arena and `1×` deduplicated `183.1 GiB` host Engram.
- **Zero-Copy Escalation & Sub-Millisecond Live Consolidation (§3.2):** `0.00 ms` / `0 B` `Narrow → Wide` escalation and `0.416–2.794 ms` overlapped P2P `Wide → Narrow` consolidation with deterministic slot deconfliction, `restore*` sampler re-hydration, and cross-rank parked checkpoint sealing.
- **Causal Split-Depth `SA-16` Speculation, `HeteroMain` Overlap & Fail-Closed Boot Attestation (§3.3–§3.4):** Filtration-measurable causal verification width selection (exact target distribution at all $T \ge 0$), L2-hot reusable 64-row compact full-vocabulary scoring (`P > 64`), and fail-closed boot-time CUDA-graph pointer/offset attestation (`packed_mask_contract`).
- **Live Elastic `k4` Shadow Expert Load Balancing (§3.6):** Signed non-uniform per-layer `k4` CSF shadow sub-arenas (`640` fleet slots = `160` slots/rank averaging `K=4` across 40 MoE layers, allocated strictly across `34` active layers up to `max_layer_k=14` on hot early layers and `0` slots on the `6` cold late layers `[30, 31, 33, 35, 38, 39]`, `router_correction_bias`, rollback-safe 6-plane P2P refresh) deflecting **`15.87%–17.78%`** of remote routed expert calls across full ladders (`23.92%` at `C=256`; `18.10%` across 11.5 h live load) and eliminating **`8.32%–12.81%`** of inter-rank PCIe wire sends (`0` faults).
- **Static VRAM Hygiene, Demote-Before-Park Host-NUMA VMM & Agentic Session Stack (§3.7, §4):** Reclaimed **`-1.67 GiB/rank` (`-6.68 GiB` fleet)** of total mapped package VRAM (`85.59 → 83.92 GiB/rank`, including weights, 277 captured CUDA graphs, activations, and runtime buffers—not weights-only), expanding hot GDDR7 KV by `+23.4%` (`314,810` GDDR7 pages [`40.3M` tok; `73,249..=80,539`/rank] + `1,091,358` Host-NUMA VMM pages [`139.7M` tok; `272,839..=272,840`/rank] = **`1,406,168` fleet pages = `180.0M` live Two-Tier KV tokens**), paired with Named Brain Anchors, `/v1/continuations`, `DELETE /v1/sessions/{id}`, and a **100% Open & Reproducible SM120a Self-Export Kit**.

---

## 2. Background and Static Parallelism Characterization

### 2.1 Model Geometry and Commodity PCIe Blackwell Constraints

**DeepSeek-V4.1-Flash** (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) combines fine-grained sparse MoE routing, Multi-Head Latent Attention (MLA), multi-token speculative drafting (**DSpark**), and host-resident **Engram** lookup tables:
- **Backbone & Experts:** 40 target layers + 3 DSpark draft layers, 64 attention heads (`16`/rank under TP4, `64`/rank under DP4), and **384 routed NVFP4 MoE experts** (`top-6` active per token, shared expert width $N = 2304$). Under EP4, each GPU holds **96 full-width routed experts (`67.2 GiB/rank`)**.
- **Precision Contract:** Routed MoE experts use original checkpoint NVFP4 weights (`W4A8_MX` decode compute with `MXFP8` EP dispatch & combine [`--ep-dispatch-codec mxfp8 --ep-combine-codec mxfp8`] and lossless `BF16` Narrow TP4 AllReduce; `W4A4-MX` prefill compute with `MXFP4` EP dispatch and lossless `BF16` DMA; experimental `MXFP4` combine, `W4A4` verify, and `W4A4` draft knobs remain strictly OFF). `lm_head`, DSpark draft heads, MLA attention (`BF16`), shared MLP, norms, and KV cache remain at full checkpoint precision (FP32 target logits), verified to `58/58` (`0` flips) exact first-token parity (`top1` logprob max abs diff `0.000098`).
- **Single-Head Compressed MLA State:** Paged KV memory uses `128`-token pages of **`113,920 B/page`** across 8 physical planes; per-slot live continuation state occupies **`3,043,840 B/slot`** (`0x2e7200` bytes: 45 SWA/tail/draft bands $\times$ `67,584 B` of `128 × 528 B/tok` MXFP8 latents plus `2,560 B` metadata).
- **Host-Resident Engram:** **`183.11 GiB`** (`196.6 GB`) of mapped read-only host tables deduplicated **`1×`** in host RAM across all four ranks (down from `188.8 GiB` reported host footprint in `v0.3.0`) (with `io_uring` batched `O_DIRECT` fallback + SLRU hot-row cache and `_MM_HINT_T0` software prefetching).
- **PCIe Gen4 Blackwell Platform (No NVLink, No PCIe Switch):** Four NVIDIA RTX PRO 6000 Blackwell Workstation Edition GPUs (`sm_120a`, `96 GB` GDDR7, `97,887 MiB` usable) wired to **PCIe Gen4 $\times$16 direct CPU root ports** on NUMA node 1 (all cards support Gen5; host is Gen4), with `12/12` directed peer pairs enabled (`cuDeviceCanAccessPeer=1`, Relaxed Ordering ON). Measured direct P2P bandwidth is **27.0 GB/s** unidirectional (`24.7 GB/s` 64-page KV) and **53.9–62.9 GB/s** aggregate all-to-all.

### 2.2 Quantifying the Static Parallelism Dilemma

Table 0 compares pure TP4 (`TP4-C128`) and pure wide DP4-EP4 (`Wide-C256`) on the exact same 4$\times$ RTX PRO 6000 PCIe Gen4 host (`450 W/card`, real multi-turn agent trace ladder):

| Fleet Concurrency | Pure TP4 `C128` (`450 W`) | Pure Wide DP4-EP4 `C256` (`450 W`) | Ratio (`TP4 / Wide`) | Bottleneck Regime |
|---:|---:|---:|---:|---|
| **C=1** | **469.6 tok/s** (`6.15 ms`) | 221.5 tok/s (`17.16 ms`) | **2.12$\times$** | GDDR7 weight reads + EP collective floor |
| **C=4** | **1,088.6 tok/s** (`10.63 ms`) | 584.5 tok/s (`23.53 ms`) | **1.86$\times$** | Replicated dense/LM heads + EP skew |
| **C=8** | **1,513.4 tok/s** (`17.36 ms`) | 943.8 tok/s (`29.07 ms`) | **1.60$\times$** | Replicated dense/attn + 64h MLA |
| **C=16** | **2,000.4 tok/s** (`22.63 ms`) | 1,509.4 tok/s (`35.95 ms`) | **1.33$\times$** | Transition knee |
| **C=32** | **2,522.2 tok/s** (`33.19 ms`) | 2,191.3 tok/s (`40.70 ms`) | **1.15$\times$** | Crossover band (`C=16–32`) |
| **C=64** | 3,775.4 tok/s | **3,955.2 tok/s** | 0.95$\times$ | DP4 independent KV + 4$\times$ batch amortization |
| **C=128** | 4,100.6 tok/s | **6,791.0 tok/s** | **0.60$\times$** | TP4 collective & KV saturation wall |
| **C=256** | *unsupported* | **6,980.2 tok/s** | — | Only DP4-EP4 feasible |

At low load, pure DP4-EP4 pays five irreducible per-round overheads totaling **~8–11 ms/round**: replicated 40L dense/attention weights (`~3.2 ms`), replicated BF16 LM heads (`~1.5 ms`), 64-head vs 16-head MLA (`~1.5 ms`), replicated 3-layer DSpark drafting (`~1.0–1.4 ms`), and PCIe EP All-to-All + skew (`~1.5–2.5 ms`).

---

## 3. System Design

```mermaid
flowchart TD
    subgraph Client["Ember v0.4.0 Rust Serving Runtime (Zero Python / libcuda.so.1 only)"]
        REQ["OpenAI / Anthropic / Ollama HTTP+SSE · /v1/continuations · Brain Anchors"]
        CTRL["DualModeController + CP4 Router + Elastic k4 Shadow EPLB (--ep-shadow auto)"]
        ATT["Boot-Time Fail-Closed Contract & L2-Hot Multi-Strip Mask Attestor"]
    end

    subgraph Pkg["Single Signed 277-Graph Package (83.92 GiB/rank · C1024 = 256/rank x 4)"]
        direction LR
        W_SHARED["Zero-Copy Shared Arena: 96 EP4 Routed Experts (67.2 GiB/rank), MLA Projections, LM Head"]
        W_REPACK["SM120a-Aligned TP4 Narrow Repacks (839.2 MiB/rank) + Signed k4 Shadow CSF Arenas (640 slots)"]
        G_NARROW["Narrow Catalog (77 graphs): TP4-Attn + EP4-local MoE, Zero EP All-to-All"]
        G_WIDE["Wide Catalog (200 graphs): DP4-64h-Attn + PCIeEpAllToAll + HeteroMain + SA-16"]
        G_CP4["CP4 & Co-Exec Catalog: cp4_prefill*, cp4_decode*, cp4_packed-*, coexec_prefill*"]
    end

    subgraph GPUs["4x RTX PRO 6000 Blackwell (SM120a, 96 GiB, PCIe Gen4 x16 Direct Root Ports)"]
        direction LR
        R0["Rank 0: Experts 0..95 · GDDR7+VMM KV"]
        R1["Rank 1: Experts 96..191 · GDDR7+VMM KV"]
        R2["Rank 2: Experts 192..287 · GDDR7+VMM KV"]
        R3["Rank 3: Experts 288..383 · GDDR7+VMM KV"]
        R0 <-->|"cuMemcpyPeerAsync 53.9-62.9 GB/s agg"| R1
        R1 <-->|"TP4 AllReduce / PCIeEpAllToAll / k4 Shadow P2P"| R2
        R2 <-->|"Identical 1-head MLA 113,920 B/page"| R3
        R0 <--> R2
        R1 <--> R3
        R0 <--> R3
    end

    REQ --> CTRL
    ATT -.->|"Boot attestation"| Pkg
    CTRL -->|"<= K & KV <= 50%: Lockstep Narrow"| G_NARROW
    CTRL -->|"> K or KV > 50% or Image: 0.00 ms Wide"| G_WIDE
    CTRL -->|"Long-Context Sharded KV"| G_CP4
    W_SHARED --- G_NARROW
    W_SHARED --- G_WIDE
    W_SHARED --- G_CP4
    W_REPACK --- G_NARROW
    W_REPACK --- G_WIDE
    G_NARROW --> GPUs
    G_WIDE --> GPUs
    G_CP4 --> GPUs
```

### 3.1 Single-Package Dual-Catalog + CP4 Layout and SM120a Alignment

A single cryptographically signed `v0.4.0` package embeds **277 CUDA graphs** (`200` wide + `77` narrow, including `5` vision graphs) over one resident `67.2 GiB/rank` routed-expert arena and `1×` deduplicated `183.11 GiB` host Engram:

1. **Narrow Family (`narrow-*`, fleet $\le 32$):** Lockstep **TP4 Attention** (`16` heads/rank, vocab-parallel sampling, TP4-sharded DSpark drafting) + **EP4-local MoE**. Because TP4 attention AllReduce replicates activations across all four GPUs, each rank evaluates only its 96 resident experts locally and sums via one lossless BF16 AllReduce (**zero EP All-to-All**).
2. **Wide Family (DP4-EP4, up to `C=1024 = 256/rank × 4`):** **DP4 64-head Attention** over four independent MLA KV pools paired with `PCIeEpAllToAll` (`MXFP8` dispatch and `MXFP8` combine), live `k4` Elastic Shadow EPLB, and `HeteroMain` prefill/decode overlap.
3. **Context-Parallel (`cp4_*`) & Co-Execution (`coexec_prefill*`) Families:** Split long-context prefill and sharded-KV decode across all four GPUs for 4$\times$ prefill compute and sharded KV bandwidth without 4$\times$ KV duplication.
4. **SM120a `F8_128x4` Alignment & Zero-Copy Sharing:** All 40 layers of EP4 routed MoE weights (`67.2 GiB/rank`), 3 layers of DSpark EP4 MoE weights, `qkv_a`, indexer, `q_b`, shared narrow `wo_a`, `sink`, and the vocab-parallel BF16 LM head are shared zero-copy. Only K-sharded dense projections (`wo_b`, `shared_expert.w2`, Engram/DSpark dense) plus `shared_expert.w1w3`—whose symmetric TP4 shard width $N/4 = 576$ violates Blackwell SM120a's `F8_128x4` 128-row tiling ($576 \bmod 128 = 64 \neq 0$)—are repacked (`839.2 MiB/rank`).

### 3.2 Zero-Copy Escalation (`0.00 ms`) and Sub-Millisecond Live Consolidation (`0.42–2.79 ms`)

```mermaid
stateDiagram-v2
    [*] --> Narrow : Boot with dual-catalog narrow cap K
    Narrow --> Wide : Immediate Widen (0.00 ms, 0 B) when B_fleet > K or KV_frac > 0.50 or image
    Wide --> NarrowMirroring : 3 consecutive waves with B_fleet <= K and peer KV headroom OK
    NarrowMirroring --> Wide : AbortNarrowMirror (0 ms stall) if burst arrives during Phase-1 P2P
    NarrowMirroring --> CommitMirror : Phase-1 overlapped P2P whole-page mirror complete
    CommitMirror --> Narrow : Quiesced boundary (0.42-2.79 ms Gen4) Phase-2a/2b/2c
```

Every client session binds permanently to one `owner_rank` holding its HTTP/SSE socket, `OutputDecoder`, and `Grammar` matcher.
- **`Narrow → Wide` (`0.00 ms` / `0 B`, `0`-wave dwell):** Triggered immediately when $B_{\text{fleet}} > K_{\text{narrow}}$, replicated KV usage exceeds $\tau_{\text{kv}} = 0.50$, or an image request arrives. Sibling ranks simply drop mutable `MirrorLane` leases while keeping immutable whole prefix pages in their local `SessionCache` so returning Wide turns hit warm cache.
- **`Wide → Narrow` (`0.416–2.794 ms`, `3`-wave dwell):** Executes deterministic acyclic slot deconfliction, overlapped **Phase-1** coalesced `cuMemcpyPeerAsync` mirroring of uncached immutable whole KV pages behind live DP4 decode (abortable at `0 ms` stall on burst arrival), quiesced **Phase-2a/2b** evacuation and P2P copy of $0\text{--}1$ tail KV page (`113,920 B`) + continuation row (`3,043,840 B`) + optional penalty histogram (`517,120 B`), and **Phase-2c** batched rank-local `restore*` sampler re-hydration (`~15 µs`).
- **Cross-Rank Parked Checkpoint Sealing:** Follow-up turns returning to Narrow mode P2P-hydrate only uncached whole blocks plus one snapshot row (`~0.8–4 ms`) and pipeline `Snapshot` behind `Restore`, eliminating exact-parent misses (`no_exact_parent: 109 → 0`).

### 3.3 Heterogeneous EP Prefill/Decode Overlap (`HeteroMain`)

To prevent one prefilling rank from stalling three sibling decode ranks at lockstep EP4 barriers, Ember overlaps single-strip prefills ($\le 4096$ tokens) with sibling decode waves inside a signed world-total receive budget (`ep_hetero_recv_tokens = 8192`), attesting every wide `speculative{B}x1` graph at boot for `sampling_grammar_mask` enforcement and arming `(slot, generation)`-keyed `AllOnes` masks across all state-transition graphs so constrained tool calling never silently bypasses grammars.

### 3.4 Causal Two-Phase Split-Depth `SA-16` Speculation & Fail-Closed Boot Attestation

Ember decouples neural draft proposal (`packed-proposal{B}x{W}-drafts{D}`) from suffix-automaton-extended width-16 verification (`packed-verify{B}x16-drafts5-tokens{P}`). `SplitDepthController` selects verifier rung $P_u \to P_{u+1}$ using a **filtration-measurable causal stopping rule** inspecting only admitted prefix lengths, survivals, and immediate causal frontier confidences $\in \mathcal{F}_{P_u}$ (forecasting deeper jumps solely from historical conditional expectations), guaranteeing the **exact target distribution $p$ at all temperatures $T \ge 0$**.

At wide geometries (`P > 64`), compact full-vocabulary scoring (`V = 129,280`) is stripped into **L2-hot reusable `64`-row strips** (`_target_scores_compact_kernel` + `_target_scores_compact_finish`), reusing one 64-row `(64, V)` score buffer in SM120a L2 across strips rather than allocating a full `(P, V)` tensor in GDDR7. At boot, `packed_mask_contract` parses every captured CUDA graph protobuf and attests contiguous `0..P` row coverage via explicit `row_offset` (`arg 19` / Triton-elided `arg 18`), invariance of all 11 score pointers and 18 finish pointers, and bound grammar masks—failing closed before accepting traffic if any binding disagrees.

### 3.5 SM120a Blackwell Kernel Suite (`v0.4.0`)

Across `v0.3.0 → v0.4.0` (113 engineering changes integrated across runtime, SM120a kernels, recipes, and exporter), Ember incorporates a full Blackwell SM120a kernel suite over pure CuTe-DSL and Triton:
- **MoE & Routing:** Upgraded W4A8 Materialized MoE & Compact FC2 (4-warp TMA preload, direct register epilogues, warp-cooperative `csf_inline` bounds prefetch), NVFP4 CSF `mode=2` warp-ballot compaction (`2.75×–3.72×` sparse Narrow speedup with `0.0%` dense regression), and 1-warp fused EP-local top-$k$ routing (`−21.1%` to `−32.2%`).
- **Attention, Dense & Prefill:** Composed MLA L2 retention & inline page-table mapper, DSA `MultiQueryFusedMXFP4` scoring/carry/merge (`105/105` `compute-sanitizer` clean), `Prefill128x256` / `Bf16Prefill` LM-Head / `MXFP8MultiRowTCGemv` / `VocabSummary`, and fused `mHC` + `ReadOnlyFnFusedM18`.
- **PCIe Gen4 Transport & Host:** Pure CuTe-DSL SWAR/pipelined `PCIeEpAllToAll` (zero NCCL), `mul.hi.u64` Engram hashing, VA-ordered direct pinned host staging (`2.32×–3.09×`), and `io_uring` batched `O_DIRECT` Engram reads with SLRU hot-row caching.

### 3.6 Live Elastic `k4` Shadow Expert Load Balancing (`--ep-shadow auto`)

Static EP4 expert placement suffers transient load skew during real multi-turn coding workloads where hot experts concentrate on a subset of ranks. `Ember v0.4.0` ships **signed non-uniform per-layer `k4` CSF shadow sub-arenas** directly inside the package (`640` fleet slots = `160` slots/rank averaging `K=4` across 40 MoE layers, allocated strictly across `34` active layers up to `max_layer_k=14` on hot early layers and `0` slots on the `6` cold late layers `[30, 31, 33, 35, 38, 39]`, signed `w13` and `w2` CSF capacities verified at pack time, `router_correction_bias`, zero external `config.json`).

At runtime, `--ep-shadow auto` monitors per-expert routing skew, schedules rollback-safe P2P shadow weight refreshes between waves, and routes eligible hot experts locally on the requesting rank without an inter-rank PCIe All-to-All round trip. Across `v0.4.0` live evaluation, Elastic `k4` Shadow deflected **`15.87%–17.78%`** of remote routed expert tokens across full ladders (peaking at **`23.92%`** during sustained `C=256` profiled waves) and eliminated **`8.32%–12.81%`** of inter-rank PCIe wire sends (`6,071–7,388` swaps/suite, `11.35 ms` median refresh, **`0` faults**).

### 3.7 Static VRAM Hygiene, Demote-Before-Park Host-NUMA VMM & Agentic Session Stack

- **Static VRAM Reclamation (`−6.68 GiB` Fleet):** By dropping unused `MXFP8` weight `scale_rows`, releasing disposable scratch and warmup logits buffers, sharing narrow `wo_a` projections, fixing Engram declaration ownership retention, and enforcing strict `check_declaration_release` across all 4 ranks at export time, `v0.4.0` cuts total mapped package VRAM (weights + 277 captured CUDA graphs + activations + runtime buffers, not weights-only) from **`85.59 → 83.92 GiB/rank`** (**`−1.67 GiB/rank`**, **`−6.68 GiB` fleet**). That reclaimed headroom expands hot GDDR7 KV cache by **`+23.4%`** (`314,810` hot GDDR7 pages [`40.3M` tok; `73,249..=80,539`/rank] + `1,091,358` Host-NUMA VMM pages [`139.7M` tok; `272,839..=272,840`/rank] = **`1,406,168` fleet pages = `180.0M` live Two-Tier KV tokens**).
- **Demote-Before-Park Host-NUMA VMM & Zero-Copy Prefix Trees:** Idle session KV pages demote asynchronously into pinned Host-NUMA VMM (`L2`) before eviction, backed by `Arc<Vec<u32>>` zero-copy prefix token trees and live host-RAM headroom floors—achieving **`0 B`** spilled to slow L3 HostTier across 240-agent stress testing (`1.40M` demotions / `617k` promotions, `0` failures).
- **Agentic Session Primitives:** Named Pinned **Brain Anchors** share repository/workspace KV prefixes across sessions; **`/v1/continuations`** sends delta turns without re-serializing 100k+ token histories; **`DELETE /v1/sessions/{id}`** immediately reclaims dead-branch KV; and cache-preserving `allowed_tools` + compaction prefix preservation sustain **`98%–99.9%`** prefix cache hit rates across multi-turn coding fleets.

---

## 4. Packaging, Verification & 100% Open Reproducibility

Ember cleanly separates the **offline build-time package compiler** from the **standalone serve-time Rust runtime** (`ember-inference-engine/ember`, Apache-2.0, single Linux x86-64 binary linking only `libcuda.so.1`, zero Python/PyTorch/NCCL, ~48 MB Docker image `ghcr.io/ember-inference-engine/ember:v0.4.0`).

**Independent Reproducibility (`v0.4.0` Self-Export Kit):** Operators do not need to trust precompiled weights or graphs. Alongside the production-signed `v0.4.0` package on Hugging Face (`model.safetensors` SHA-256 `3e8010ff95f61719233fa0b0709bfca4d93649486767204a42b0989d2cd05f90`, `package_id` `441fa5ed80df48f5ac37ba0436ff45e8b5950664816bce2eea139a17957768d3`), we publish clean Apache-2.0 `v0.4.0` snapshots of all three Blackwell SM120a export-stack forks (`ember-inference-engine/flashinfer@v0.4.0`, `hyperflare-recipes@v0.4.0`, `hyperflare-inference@v0.4.0`) plus a step-by-step **`SELF_EXPORT_RUNBOOK.md`** to compile a functionally identical operator-signed package and statically verify (`ember inspect`, `unmapped_args_gate.py` `0/1,108`, `deepseek41_export_package_gate.py` `185/185`, `deepseek41_shadow_manifest_audit.py --num-layers 40 --csf`, `ember seal`) directly from `deepseek-ai/DeepSeek-V4.1-Flash-1214`.

---

## 5. Evaluation (100% Live 4-GPU Hardware Measurements)

> **Evidence Discipline:** Every single number in Section 5 is a **live hardware measurement** on our 4$\times$ RTX PRO 6000 Blackwell PCIe Gen4 server. Offline replay and analytical PCIe Gen5 models are kept strictly separate in **Appendix A**.

### 5.1 Reference Hardware, NVIDIA Driver Settings & Benchmark Methodology

| Component | Exact Reference Host Specification |
|---|---|
| **GPUs** | `4 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`96 GB`, VBIOS `98.02.81.00.07`, **`325 W`** cap for `v0.3.0`/`v0.4.0`; `450 W` for static baselines; **NVML VF offsets `+250 MHz` core / `+6000 MHz` memory** [`16,365 MHz` P2 / `17,001 MHz` max mem vs stock `14,001 MHz`; max boost `3,330–3,337 MHz`] active across all same-host runs; ECC off, persistence on) *(host also holds two unused RTX 5090s at `0/0` offset on NUMA node 0)* |
| **PCIe Topology** | **`Gen4 ×16` per card** (cards support Gen5; host is Gen4), **direct CPU root ports, no PCIe switch, no NVLink**, all four on **NUMA node 1**; Relaxed Ordering ON, `MaxPayload 256 B`, `MaxReadReq 512 B`, `BAR1 128 GiB`, `12/12` P2P `OK` |
| **CPU, RAM & Disk** | `2 × AMD EPYC 72F3` (`8C/16T` each, `4.14 GHz`, `512 MiB` L3), Supermicro `H12DSG-O-CPU`, `512 GB DDR4-3200`, `2 × 3.84 TB` NVMe RAID 0 |
| **Driver & OS** | NVIDIA **`615.71.09`** open kernel module (CUDA `13.4`), Ubuntu `24.04.5 LTS`, kernel `7.0.0-38-generic`, `iommu=pt transparent_hugepage=never` |

**Unofficial NVIDIA `/etc/modprobe.d` settings used to enable Workstation Blackwell PCIe P2P and Relaxed Ordering:**
```text
options nvidia NVreg_RegistryDwords="ForceP2P=0x11;RMForceP2PType=1;RMPcieP2PType=2;GrdmaPciTopoCheckOverride=1;EnableResizableBar=1"
options nvidia NVreg_EnablePCIERelaxedOrderingMode=1
```

**Speculative Benchmark Methodology Note:** Single-stream (`C=1`) speculative throughput depends strongly on prompt compressibility—repetitive boilerplate generation (e.g., generating a single-file HTML/JS game) drives draft and suffix-automaton acceptance near ceiling, whereas real reasoning and multi-turn code editing have much lower predictability. Similarly, pure zero-prefill decode sweeps report higher aggregate `tok/s` than workloads with continuous multi-turn prefills and constrained tool-calling grammars. To make comparisons completely apples-to-apples, we report **two clearly separated benchmark suites** with raw JSON receipts and exact repro commands:
1. **Suite A (§5.2) — Community Standard (`lil-bench`) & Pure-Decode Peak (`ctx=0`, `C=1 → C=1024`):** Unmodified pinned public `local-inference-lab/llm-inference-bench` (`lil-bench` 1.7.1 / `llm_decode_bench.py` 0.8.0) for direct comparison against published community/vendor numbers.
2. **Suite B (§5.3) — Real Multi-Turn Coding Agent Ladder (`C=1 → C=1024`, `--traces real --strict`):** Continuous multi-turn coding traces with live prefills, constrained tool-calling grammar masks, and session churn, comparing Pure TP4, Pure DP4-EP4, `Ember v0.3.0`, and `Ember v0.4.0` on identical hardware.

---

### 5.2 Suite A: Community Standard `lil-bench` (`1.7.1`) & Pure-Decode Peak (`Ember v0.4.0`, `325 W/card`)

*Table 1a — Unmodified public `lil-bench standard/1` + `C=32` (`local-inference-lab/llm-inference-bench` tag `v0.9.1`, commit `52216d70865a`, shipping CLI `1.7.1`, `325 W`, `--ep-shadow auto`, `gate: failures=0`):*

| Context | `C=1` (tok/s · p50 TTFT) | `C=8` (agg · /user · p50) | `C=16` (agg · /user · p50) | `C=32` (agg · /user · p50) |
|---:|---:|---:|---:|---:|
| **`0`** | **`377.5`** · `5.0 ms` | **`1,293.7`** · `161.7` · `13.0 ms` | **`1,819.7`** · `113.7` · `20.5 ms` | **`2,320.4`** · `72.5` · `33.2 ms` |
| **`64k`** (`65,536`) | **`314.9`** · `7.6 ms` | **`1,283.6`** · `160.5` · `14.8 ms` | **`1,775.6`** · `111.0` · `33.6 ms` | **`2,331.0`** · `72.8` · `50.4 ms` |
| **`128k`** (`131,072`) | **`313.6`** · `10.3 ms` | **`1,264.9`** · `158.1` · `25.0 ms` | **`1,759.2`** · `110.0` · `34.7 ms` | **`2,337.8`** · `73.1` · `57.0 ms` |

*Standalone cold CP4 prefill (`lil-bench standard/1`): **`32k` `45,900 tok/s` (`0.703 s`, 20 samples)** · **`128k` `51,230 tok/s` (`2.509 s`, 8 samples)** (full cold ladder `4k–128k`: `22,731` / `36,934` / `45,900` / `49,184` / `51,230 tok/s`, **`22/22` (`100%`)** NIAH).*

*Table 1b — Pure-Decode Peak (`llm_decode_bench.py`, `ctx=0`, 30 s steady-state windows, `max_tokens=2048`, `325 W/card` cap, avg `1,242 W` GPU board power via `nvidia-smi` = **`10.89 tok/s/W`** measured GPU avg / **`10.41 tok/s/W`** at `1,300 W` GPU TDP cap [excludes host CPU/DDR4 system draw], `0` failures, `6,071` live `k4` shadow swaps):*

| Fleet Concurrency | `C=1` | `C=32` | `C=128` | `C=256` | `C=512` | `C=1024` |
|---|---:|---:|---:|---:|---:|---:|
| **Pure-Decode Aggregate (tok/s)** | **`369.1`** | **`2,283.6`** | **`5,531.3`** | **`8,044.0`** | **`10,669.2`** | **`13,530.3`** |
| **Per-Lane Rate (tok/s/lane)** | `369.1` | `71.4` | `43.2` | `31.4` | `20.8` | `13.2` |
| **TTFT p50 (ms)** | `4.4` | `30.6` | `153.0` | `381.1` | `621.8` | `1,358.2` |

---

### 5.3 Suite B: Real Multi-Turn Coding Agent Pareto Ladder (`C=1 → C=1024`)

Table 2 compares **Pure TP4 (`450 W`)**, **Pure Wide DP4-EP4 (`450 W`)**, **Ember `v0.3.0` (`325 W`)**, and **Ember `v0.4.0` (`325 W`, `--ep-shadow auto`, full `180.0M`-token Two-Tier KV (`40.3M` GDDR7 + `139.7M` Host-NUMA VMM) ON)** on identical 4$\times$ RTX PRO 6000 PCIe Gen4 hardware under the **identical `--traces real --strict` multi-turn coding harness** (`0` failed turns, `0` server faults across every rung). Pure TP4 and Pure DP4-EP4 are static compiled Blackwell CUDA-graph reference packages (Hyperflare's static TP4 recipe and static wide DP4-EP4 without Dual-Catalog Narrow switching, given `+125 W/card` higher power than Ember `v0.4.0`). Externally on 4$\times$ RTX PRO 6000 serving DeepSeek-V4.1-Flash, official `vLLM v0.34.0` (`vllm-project/vllm#67142`, Max-Q 300 W PCIe, TP4 + DSpark k5) reports `121–128` std / `273–292` code tok/s at `C=1`, `588–652` tok/s at `C=16`, and `1.13M` KV tokens (`C=32` cap); `SGLang` (`sgl-project/sglang#52768`, 8$\times$ Server Edition) maintains separate static TP and DP/EP recipes; and `NVIDIA/hyperflare-inference#895` (`4× RTX PRO 6000 Workstation`, PCIe Gen4 $\times$16 root ports, **`600 W/card` + `+2500 MHz mem / +150 MHz core` OC**, TP4) reports `510.9` C=1 code, `1,103.7 / 1,667.8 / 2,148.2 / 2,580.5 tok/s` at `C=8/16/32/64` (`20.23M` KV), and `62,727 tok/s` 128k cold prefill. Both our host (`+250` core / `+6000` NVML mem VF offset = `16,365` P2 / `17,001 MHz` max mem) and `#895` (`+150` core / `+2500` mem) apply clock offsets on identical PCIe Gen4 root ports; at `325 W/card` (`−275 W/card` / `54%` power cap vs `#895`), Ember `v0.4.0` beats `#895` on decode at every published rung—even on unmodified `lil-bench` (`1,293.7 / 1,819.7 / 2,320.4`)—and delivers `51,230 tok/s` 128k cold prefill (`81.7%` of `#895` = `1.51×` tok/s/W). Real multi-turn coding traces (`588.6–603.1` C=1, `14,300.4` C=1024) outperform empty-context `lil-bench` (`377.5` C=1, `13,530.3` C=1024) because real repository/tool histories unlock exact `SA-16` suffix-automaton reuse alongside neural DSpark drafting (at `C=512`, `v0.4.0` Two-Tier VMM `11,696.5` tracks `v0.3.0` VMM `11,734.6` [`-0.3%`] and sits `-5.4%` below `v0.3.0` without VMM `12,363.9`; at `C=1024`, warm `14,300.4` beats `v0.3.0` VMM by `+7.5%` and no-VMM by `+2.6%`, while Pass 1 `13,740.0` beats `v0.3.0` VMM by `+3.3%`):

| Fleet `C` | Pure TP4 (`450 W`) | Pure DP4-EP4 (`450 W`) | Ember `v0.3.0` (`325 W`) | **Ember `v0.4.0` (`325 W`, VMM)** | `v0.4.0` TTFT p50 / p95 | `v0.4.0` vs Pure TP4 (`450 W`) | Active Regime |
|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | 469.6 | 221.5 | 496.0 | **`588.6`** *(603.1 G6)* | **`7.2` / `21.7 ms`** | **`+25.3%`** *(at −125 W/card)* | Narrow TP4 + SA-16 |
| **4** | 1,088.6 | 584.5 | 1,098.1 | **`1,195.9`** | `15.8` / `51.6 ms` | **`+9.9%`** | Narrow TP4 + SA-16 |
| **8** | 1,513.4 | 943.8 | 1,461.1 | **`1,504.6`** | `18.3` / `92.1 ms` | `0.99×` *(at −125 W)* | Narrow TP4 + SA-16 |
| **16** | 2,000.4 | 1,509.4 | 1,938.5 | **`1,940.5`** | `27.0` / `86.8 ms` | `0.97×` *(at −125 W)* | Narrow TP4 + SA-16 |
| **32** | 2,522.2 | 2,191.3 | 2,842.8 | **`2,848.5`** | `35.4` / `102.9 ms` | **`+12.9%`** | Narrow $\leftrightarrow$ Wide |
| **64** | 3,775.4 | 3,955.2 | 4,464.0 | **`4,524.7`** | `46.1` / `133.3 ms` | **`+19.8%`** | Wide + HeteroMain + k4 Shadow |
| **128** | 4,100.6 | 6,791.0 | 6,687.8 | **`6,847.0`** | `57.1` / `174.6 ms` | **`+67.0%`** | Wide + HeteroMain + k4 Shadow |
| **256** | *n/a* | 6,980.2 | 9,270.6 | **`9,563.9`** | `82.4` / `264.4 ms` | **`2.33×`** *(vs TP4 C128)* | Wide + HeteroMain + k4 Shadow |
| **512** | *n/a* | *n/a* | 12,363.9 *(11,735 VMM)* | **`11,696.5`** | `108.6` / `389.8 ms` | **`2.85×`** *(vs TP4 C128)* | Wide + HeteroMain + VMM |
| **1024** | *n/a* | *n/a* | 13,934.3 *(13,305 VMM)* | **`14,300.4`** *(13,740 p1)* | **`179.5` / `722.9 ms`** | **`3.49×`** *(vs TP4 C128)* | Wide + HeteroMain + VMM |

**PCIe Gen4 Profiling Headroom (`nsys` on `Ember v0.4.0`):** Hardware traces show that **`18.8%`** of `C=256` decode GPU time and **`40.5%–42.2%`** of `16k–64k` cold prefill GPU time are spent in PCIe Gen4 communication (`PCIeEpAllToAll` / P2P). On PCIe Gen5 $\times$16 or switched servers, both ceilings scale significantly higher without changing a line of code.

---

### 5.4 Quality, Exactness & Live Production Agent Swarms

**`Ember v0.4.0` Correctness & Quality Gates (`0` Faults):**
- **First-Token Logits & Greedy Parity (58 items):** **`58/58` (`0` flips)** against exact FP32 `head.weight` and `v0.3.1` (`top1` logprob median abs diff `0.000003`, max `0.000098`).
- **STABLE-64 GSM8K:** **`56/58` (`96.6%`)** in `13.1 s` (`58/58` on `v0.3.0`).
- **36-Item Agentic Coding Gate (`--greedy`):** **`35/36`** (`code_edit 12/12`, `multi_turn 10/10`, `tool_call 13/14`) in `5.30 s`.
- **Wide-Batch Concurrent Tool Calling:** **`32/32` (`100%`)** schema-valid.
- **Long-Context NIAH Recall:** **`22/22` (`100%`)** across `4k–128k` on `v0.4.0` (and **`128/128` (`100.0%`)** across `128k–768k` W4A4 MXFP4 prefill parity, McNemar $p=1.0000$).
- **Vision (`640×640` RGB PNG):** `HTTP 200` in **`0.317 s`**.

**Standard End-to-End Coding Eval — Aider Polyglot (`4 × 225 = 900` Tasks Single-Batch, `325 W/card`):**
On unmodified [Aider Polyglot](https://github.com/Aider-AI/polyglot-benchmark) (`4` simultaneous passes = `900` tasks), `Ember v0.3.0` RC (Host-NUMA KV off) completed all **`900/900` tasks in `38.2 min`** (`899/900` in `35.4 min`, **`90.1% pass@2`** [`811/900`], `50.3% pass@1`, `3.99 s` p50 TTFT, `0` server errors, vs `39.9 min` / `5.76 s` p50 TTFT on baseline DP4-EP4). On `Ember v0.4.0` (`--ep-shadow auto` active across 900 concurrent lanes), full `900/900` accuracy scored **`51.7% pass@1` (`465/900`) / `89.6% pass@2` (`806/900`)**.

**Live 11.5-Hour Production Coding Fleet & 4-Point Power-Cap Curve (Two-Tier GDDR7 + Host-NUMA VMM Active, `0` Server Faults):**
On `Ember v0.4.0`, 240 live concurrent containerized coding agents (+ 12 synthesis/scout agents + 1 isolated silicon-qualification cell = `253` sessions) ran continuously for **11 hours 31 minutes** performing real engineering on Ember's own codebase (`1,458` PRs opened, `57` passing isolated RTX 5090 silicon checks), completing **`198,584` requests** (`198,070` in the `41,464 s` pre-drain log; `196,600` counter Δ; **`0` server faults**, **`0` broken-off answers**, `1` client HTTP `404` on an expired 120 s continuation TTL, auto-recovered), processing **`26.79B` prompt tokens (`26.29B` cached = `98.1%`)**, `499.9M` uncached prefill tokens, and `175.0M` output tokens. Across the full 11.5 h window, Ember averaged **`4,223 tok/s` output (`4,245` engine decode) + `12,057 tok/s` uncached prefill simultaneously** (`0.50 s` p50 / `2.14 s` p95 / `5.18 s` p99 TTFT; `22.6 tok/s` p50 per-request decode), moved **`52.79M` PCIe VMM KV pages (`28.88M` demoted + `23.91M` promoted = `5.47 TiB` / `6.01 TB`) with `0` migration failures** and flat **`12.6 ms/step`** mean stall (`11.5–14.5 ms/step` across all 24 30-min spans), executed **`223,614` live Shadow EPLB swaps (`18.10%` remote deflected, `9.73%` wire sends cut)**, and kept `100.0%` Engram locked (`183.11 GiB` / `196.6 GB`). Across four cleanly separated power-cap windows (230k context cap, `0` queue), live fleet throughput scaled cleanly: **`325 W/card`** (`207.7 min`, `1,279 W` avg, `63 °C` max) **`4,216` decode + `10,023` prefill**; **`375 W/card`** (`34.0 min`, `1,456 W` avg, `70 °C`) **`4,695` decode + `10,579` prefill** (`92%` of `525 W` step rate at `71%` power cap); **`450 W/card`** (`346.9 min`, `1,637 W` avg, `68 °C`) **`4,448` decode + `12,886` prefill**; **`525 W/card`** (`30.5 min`, `1,779 W` avg, `75 °C`) **`5,142` decode + `11,585` prefill**. *(At the mid-run `6.9 h` Mission Control snapshot: `121,914` requests, `166.10M / 179.50M` live KV [`92.5%`: `36.09M` GDDR7 + `130.01M` Host-NUMA VMM], `99.99%` fleet prefix retention across `240` agents [`100.000%` across `4,370/4,370` audited Rank-0 consecutive turns], peaking at `7,059` live / `9,142–9,475 tok/s` decode. Earlier `v0.3.x` multi-harness fleets similarly sustained `13,518` `HTTP 200` requests over 61.6 min with `0` HTTP errors.)*

---

### 5.5 Live Transition Latency & Kernel Ablations (Hardware Measured)

**Direct PCIe Gen4 $\times$16 Mode-Switch Latency (`cuMemcpyPeerAsync`, 12 directed peer pairs):**

| Transition / Transport Path | Payload | Median Pause | Aggregate BW | Architectural Note |
|---|---:|---:|---:|---|
| **`Narrow → Wide` (ownership flip)** | **0 B** | **0.000 ms** | — | Zero-copy; prefix caches stay warm on all 4 ranks |
| **C=1 Phase-2b (`1→3` SWA + tail)** | 9.47 MB | **0.416 ms** | 22.8 GB/s | Single-head MLA whole-page copy |
| **C=4 Phase-2b (`4×(1→3)` all-to-all)** | 37.90 MB | **0.703 ms** | 53.9 GB/s | **6.6$\times$** faster than host-RAM bounce (`4.644 ms`) |
| **C=8 Phase-2b (`8×(1→3)` all-to-all)** | 75.79 MB | **1.344 ms** | 56.4 GB/s | `< 8%` of one wide decode round |
| **C=16 Phase-2b (`16×(1→3)` all-to-all)** | 151.58 MB | **2.794 ms** | 54.3 GB/s | Still sub-3 ms over PCIe Gen4 |

**Key Hardware Kernel & Runtime Ablations:**
- **Live Elastic `k4` Shadow EPLB (`v0.4.0`):** **`15.87%–17.78%`** remote routed experts deflected across full ladders (`23.92%` in profiled `C=256` waves), **`8.32%–12.81%`** inter-rank PCIe wire sends eliminated (`6,071–7,388` P2P swaps/suite, `11.35 ms/refresh`, `0` faults).
- **Fused EP-Local Routing (`1× SM120a`, `E=384, top-k=6, EP=4`):** Cuts launches `2 → 1`, reducing latency by **`−21.1%` to `−32.2%`** (`41.25 → 32.56 µs` at 1 tok; `46.15 → 31.28 µs` at 128 tok).
- **NVFP4 CSF `mode=2` Warp-Ballot Compaction (`REG:40 STACK:0`):** **`2.75×–3.72×`** faster on sparse Narrow MoE (`53.25 → 14.30 µs` at `6/384` active) with **`0.0%`** dense regression (`133.12 → 133.12 µs`).
- **Cross-Rank Checkpoint Sealing:** Eliminated `no_exact_parent` (`109 → 0`), cutting recomputed prompt tokens by **`−38%` to `−82%`** across `C=4–32`.
- **Zero-Allocation Host Fast Paths (CPU A/B):** VA-ordered direct pinned staging yields **`2.32×–3.09×`** speedups across `C=8–32`; decoupled 32-token Engram gather tiles + packed-window hashing yield **`1.17×–5.81×`**.

---

## 6. Related Work and Architectural Contrast

Elastic serving systems such as **SpotServe** [2], **AlpaServe** [3], and **xInfer** [1] (`arXiv:2612.05145`) dynamically adapt parallelism to load. `xInfer` is a strong reference point for **offline dense GQA serving**: combining Flexible Parallelism Switching (fitted arithmetic-intensity model, transfer-free bit-reversal weights, pipelined KV transfer, shared CUDA graphs) with a Distributed Overflow Queue on 8–32$\times$ H100 NVLink clusters for Qwen3 8B–32B, reducing `TP4 → TP8` reconfiguration from ~13 s to **~5 s**. Disaggregated PD/EP systems (DistServe [4], Splitwise [5], MegaScale-Infer [6], DeepSeek cluster EP [7]) separate prefill and decode across multi-node NVLink/InfiniBand fabrics.

The contrast between `xInfer` and Ember is **structural rather than a direct same-hardware benchmark**: they target different attention architectures, workloads, and interconnects:

| Architectural Dimension | xInfer (`arXiv:2612.05145`) [1] | Ember Dual-Catalog DP4-EP4 + CP4 (This Work) |
|---|---|---|
| **Target Workload** | Offline long-tail batch drains (RL rollouts, eval, curation) | Interactive multi-turn agents, tool use, long-context (`C=1–1024`) |
| **Model & Interconnect** | Dense GQA (Qwen3 8–32B) on 8–32$\times$ H100 (NVLink) | Sparse MoE + MLA + Speculation (DSV4.1-Flash) on 4$\times$ PCIe Gen4 Blackwell |
| **KV Mechanism on Switch** | **Head-sharded GQA → layout re-sharding** (~5 s pause on Qwen3-14B) | **Single-head MLA → identical page layout** (`0.00 ms` widen; `0.42–2.79 ms` P2P page copy) |
| **Weight Sharing** | Bit-reversal transfer-free TP layout | Zero-copy shared EP4 routed experts (`67.2 GiB/rank`) + `839 MiB/rank` SM120a repacks |
| **Dynamic Expert Skew** | Not applicable (dense models) | Live Elastic `k4` Shadow EPLB (`15.9%–23.9%` remote deflected, `0` faults) |
| **Serving Footprint** | Python/PyTorch/vLLM/SGLang stack | Standalone Apache-2.0 Rust binary (`libcuda.so.1` only, ~48 MB container) |

---

## 7. Discussion and Future Work

1. **Context-Aware $(B, \bar{L}_{\text{ctx}})$ Mode Switching:** Replacing a fixed lane cap $K_{\text{narrow}}$ with a lightweight online round-time predictor $\widehat{T}_{\text{narrow}}(B, \bar{L}_{\text{ctx}})$ vs. $\widehat{T}_{\text{wide}}(B, \bar{L}_{\text{ctx}})$ (inspired by `xInfer`'s arithmetic-intensity predictor) will track the true Pareto frontier across all context lengths.
2. **Sub-Millisecond Wide-to-Wide Straggler Migration:** Extending Ember's existing single-head MLA P2P page-copy primitive (`< 1 ms`/request) to migrate long-tail decode lanes across Wide DP ranks balances inter-rank output skew dynamically.
3. **Standalone SM120a Kernel Packaging & 8-GPU Three-Tier Catalogs:** Factoring the Blackwell PCIe/EP/mHC/CSF kernels cleanly for reuse and extending Dual-Catalog switching to three-tier catalogs (`TP8-Narrow` / `DP2×TP4-Mid` / `DP8-Wide`) on 8-GPU PCIe/NVLink nodes are direct next steps.

---

## 8. Conclusion

Static parallelism forces an unnecessary compromise when serving frontier sparse MoE models on commodity PCIe GPUs. By exploiting single-head MLA layout invariance and zero-copy shared EP4 routed experts, **Ember `v0.4.0`** unifies `TP4-Attention + EP4-local-MoE`, high-concurrency `DP4-EP4` with `HeteroMain` overlap, `CP4` long-context prefill/decode, live Elastic `k4` Shadow EPLB, and Two-Tier GDDR7 + Host-NUMA VMM KV caching inside one signed package served by a standalone Apache-2.0 Rust binary. On four PCIe Gen4 RTX PRO 6000 Blackwell cards with no NVLink at `325 W/card`, Ember `v0.4.0` beats `450 W` pure TP4 at `C=1` (**`588.6–603.1` vs `469.6 tok/s`**, `3.3–7.2 ms` TTFT) while scaling to **`14,300.4 tok/s` at `C=1024`** (`180.0M` Two-Tier KV active), **`13,530.3 tok/s`** (`10.89 tok/s/W` avg / `10.41 tok/s/W` TDP) pure `ctx=0` decode, **`51,230 tok/s`** (`2.509 s`) 128k cold prefill, and `2,337.8 tok/s` flat `C=32` decode at `128k` context—with all runtime and export-stack sources open for independent reproduction.

---

## Appendix A: Offline Replay & Analytical Transfer Models

*To keep Section 5 strictly limited to live 4-GPU hardware measurements, offline execution-ledger replays and analytical PCIe Gen5 transfer models are documented separately here.*

1. **Causal Split-Depth Verification Oracle Ablation (`[OFFLINE REPLAY]`):** Replaying recorded multi-turn verification ledgers shows that our filtration-measurable causal Dinkelbach rule retains **>99%** of a non-causal oracle's `C=1` speedup (`+10.01% / +9.32% / +8.59%` at `+0 / +50 / +100 µs` midpoint overhead) and **93%–98%** of multi-lane `B=4..16` speedups (`+3.28%` to `+5.23%`) while preserving exact target distribution $p$ at all temperatures $T \ge 0$.
2. **PCIe Gen5 $\times$16 Consolidation Transfer Model (`[MODELED]`):** Scaling our measured PCIe Gen4 $\times$16 Phase-2b P2P transfer payloads (`13–52 MB` across `C=4–16`) from measured `27.0 GB/s` unidirectional Gen4 to `48 GB/s` unidirectional PCIe Gen5 $\times$16 projects quiesced Phase-2 consolidation pauses of **`0.20–0.79 ms`** (with background overlapped Phase-1 transfers of `0.46–3.65 ms`).

---

## Acknowledgments

This work builds directly on open-source contributions across the systems community. We gratefully acknowledge **DeepSeek-AI** for DeepSeek-V4.1-Flash, Multi-Head Latent Attention, and fine-grained MoE/Engram architectures; **NVIDIA Hyperflare** for the signed CUDA-graph package format and reference runtime architecture; and **FlashInfer** and **Local Inference Lab** (`b12x` / `hyperflare-recipes` / `llm-inference-bench`) for SM120 Blackwell CUDA/CuTe-DSL kernel foundations, export recipes, and community benchmarking tools.

## References

[1] Ao Sun, Yinghao Chen, Shiju Wang, Weilin Zhao, Yuxiang Huang, Chaojun Xiao, Xu Han, and Zhiyuan Liu. *xInfer: Elastic Parallelism and Load Balancing for Long-Tail Offline LLM Inference*. arXiv:2612.05145, Dec 2026.  
[2] Xupeng Miao et al. *SpotServe: Serving Generative Large Language Models on Preemptible Instances*. ASPLOS 2024.  
[3] Zhuohan Li et al. *AlpaServe: Statistical Multiplexing with Model Parallelism for Deep Learning Serving*. OSDI 2023.  
[4] Yinmin Zhong et al. *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*. OSDI 2024.  
[5] Pratyush Patel et al. *Splitwise: Efficient Generative LLM Inference Using Phase Splitting*. ISCA 2024.  
[6] Ruidong Zhu et al. *MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism*. 2025.  
[7] DeepSeek-AI. *DeepSeek-V3 Technical Report*. arXiv:2412.19437, 2024.  
[8] David Sluys. *Ember `v0.4.0`: Independent Apache-2.0 Rust/CUDA Serving Runtime & Open SM120a Self-Export Kit*. `https://github.com/ember-inference-engine/ember` and `https://huggingface.co/ember-inference-engine`, Dec 2026.
