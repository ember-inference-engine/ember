# Ember — Elastic Dual-Catalog MoE Serving on Commodity PCIe GPUs

**On 4 commodity PCIe Gen4 ×16 Blackwell GPUs with no NVLink and no PCIe switch (`325 W/card`, `+250 core / +6000 mem` NVML VF offset), one signed CUDA-graph package served by Ember `v0.4.0` beats the public `600 W` Hyperflare TP4 reference (`#895`, `+150 core / +2500 mem`) on decode at every published rung — and beats `450 W` pure TP4 at every rung except `C=8`/`C=16` (within 3% at `125 W/card` less power; `377.5` `lil-bench` / `588.6–603.1` real coding at `C=1`, `3.3 ms` G6 / `7.2 ms` ladder TTFT; `2,320–2,338` `lil-bench` / `2,848.5` real at `C=32`; `4,524.7` vs `2,580.5` at `C=64`) — while scaling past TP4's wall to `9,563.9 tok/s` at `C=256` and `14,300.4 tok/s` at `C=1024` (`13,530.3` `ctx=0` pure decode, `180.0M`-token Two-Tier KV active, `0` failed turns), removing the latency–throughput trade-off rather than picking a side.**

Standalone Apache-2.0 Rust runtime — links only `libcuda.so.1` (zero Python, PyTorch, or NCCL at serve time).

![Ember v0.4.0 Dual-Catalog Pareto Curve — Pure TP4 vs Pure DP4-EP4 vs Ember v0.3.0 vs Ember v0.4.0](./docs/assets/ember_v040_pareto_hero.svg)

### Why Prior Systems Can't Do This (The Mechanism)
Grouped-Query Attention (GQA) shards KV heads across TP ranks, so switching parallelism degree forces multi-second KV layout re-sharding. **DeepSeek-V4.1-Flash** uses single-head compressed **Multi-Head Latent Attention (MLA)** whose KV pages (`113,920 B/page`) and continuation states (`3,043,840 B/slot`) are **bit-for-bit identical across TP4, DP4-EP4, and CP4**. Combining layout-invariant MLA KV with in-place EP4-local MoE under TP4 Attention yields:
- **`0.00 ms` / `0 B` `Narrow → Wide` escalation** (pure metadata ownership flip; prefix caches stay warm on all 4 ranks),
- **`0.42–2.79 ms` `Wide → Narrow` live consolidation** (overlapped PCIe P2P whole-page copies — no KV re-sharding), and
- **Zero routed-MoE weight duplication** (all 96 routed experts/rank shared in place across Narrow, Wide, and CP4 graphs).

### What Is Genuinely Novel Here (4 Systems Firsts)
1. **Sub-Millisecond Dual-Catalog Parallelism on Commodity PCIe GPUs (No NVLink, No Switch):** One signed `277`-graph package seamlessly flips between `TP4-Attn + EP4-Local MoE` (`Narrow`), `DP4-Attn + PCIeEpAllToAll` (`Wide`), and `CP4` context-parallel prefill/decode over one shared `67.2 GiB/rank` routed-expert arena — beating `450 W` pure TP4 at `C=1` (`588.6–603.1` vs `469.6 tok/s`) at `125 W/card` lower power while scaling `3.49×` past TP4's `C=128` wall to **`14,300.4 tok/s` at `C=1024`**.
2. **Live Elastic `k4` Shadow Expert Load Balancing Over PCIe (`--ep-shadow auto`):** Signed per-layer `k4` compressed-scale (CSF) shadow sub-arenas (`640` allocated slots = `40` layers × `4` ranks × `4` slots/rank; `34/40` layers actively swapping under load) perform live rollback-safe P2P expert swaps between waves, deflecting **`15.9%–23.9%`** of remote routed experts and eliminating **`8.3%–12.8%`** of inter-rank PCIe wire sends (`6,071–7,388` swaps/suite, `0` faults).
3. **Exact Filtration-Measurable Causal `SA-16` Speculation + Fail-Closed CUDA-Graph Attestation:** Decouples neural DSpark drafting from width-16 suffix-automaton verification via a statistically exact causal stopping rule (`T >= 0` zero bias) and attests every captured CUDA graph's L2-hot reusable 64-row verifier strip and grammar-mask pointers at boot — making **real coding agents (`588.6–603.1` C=1, `14,300.4` C=1024) run *faster* than empty-context `lil-bench` (`377.5` C=1, `13,530.3` C=1024)**.
4. **Zero-Python, Zero-NCCL Standalone Rust Runtime + `180M` Live VMM KV + 100% Open SM120a Self-Export Kit:** A single ~16 MB Linux binary (~48 MB Docker image) linking only `libcuda.so.1` achieves flat `0 → 128k` decode (`2,337.8 tok/s` at `C=32` @ `128k`, `+0.7%` vs `ctx=0`), **`51,230 tok/s`** (`2.509 s`) 128k cold prefill, `10.89 tok/s/W` measured GPU avg (`10.41 tok/s/W` GPU TDP cap; board power via `nvidia-smi`, excluding host CPU/DDR4) at `C=1024`, and `180.0M` live KV tokens (`40.3M` GDDR7 + `139.7M` Host-NUMA VMM) — with every line of runtime and SM120a export-stack code open under Apache-2.0 for independent reproduction.

### Skeptical Reviewer Checklist (Verify Don't Trust)
- **Third-party benchmark?** Suite 1 runs the unmodified pinned public `lil-bench` (`1.7.1`, `gate: failures=0`) — zero cherry-picked boilerplate prompts (`377.5 tok/s` at `C=1`, `51.2k` 128k prefill, `13.5k` pure decode at `C=1024`).
- **Same-harness & external baselines?** In Suite 2, Pure TP4 (`469.6`) and Pure DP4-EP4 (`221.5` / `6,980.2`) are the **upstream Hyperflare compiled Blackwell CUDA-graph reference packages** running the **exact same `--traces real --strict` coding harness** on the **exact same 4 GPUs** (`+125 W/card` higher power than Ember `v0.4.0`). Externally on 4× RTX PRO 6000, official `vLLM v0.34.0` ([`vllm#67142`](https://github.com/vllm-project/vllm/pull/67142), Max-Q 300 W) and `SGLang` ([`sglang#52768`](https://github.com/sgl-project/sglang/pull/52768), 8× Server) serve DeepSeek-V4.1 via static TP or separate static DP/EP recipes, and [`NVIDIA/hyperflare-inference#895`](https://github.com/NVIDIA/hyperflare-inference/issues/895) publishes a `600 W/card` overclocked (`+2500 mem / +150 core`) PCIe Gen4 TP4 reference — see the hardware-annotated external comparison table below. Ember is the only engine unifying sub-millisecond Dual-Catalog `TP4 ↔ DP4-EP4 + CP4` switching, live `k4` Shadow EPLB, and `180M` Two-Tier VMM KV in one signed package.
- **Accuracy intact?** **`58/58` (`0` flips)** exact first-token logits/greedy parity vs FP32 `head.weight` (`top1` max abs diff `0.000098`), `22/22` (`100%`) 4k–128k NIAH, `56/58` GSM8K, `35/36` agentic coding, `32/32` wide concurrent tools, `4/4` speculative `response_format=json_schema`.
- **Black-box binary/weights?** No — independently compile a functionally identical package from `deepseek-ai/DeepSeek-V4.1-Flash-1214` signed with your own key using our 3 Apache-2.0 forks + [`SELF_EXPORT_RUNBOOK.md`](https://github.com/ember-inference-engine/hyperflare-recipes/blob/v0.4.0/docs/SELF_EXPORT_RUNBOOK.md).
- **Live multi-hour VMM stress (not just warm replay)?** Across 240 live concurrent autonomous coding agents (**6.9 h continuous**, **`121,914` completed requests**, **`0` broken-off answers**, **`1` client HTTP `404`** on an expired continuation TTL [auto-recovered 11 s later at `99.1%` KV hit; `0` timeouts; dashboard counter `2` includes `1` pre-run fault before the 6.9 h window]), Ember sustained **`166.10M` live KV tokens (`92.5%`)** (`36.09M` GDDR7 + **`130.01M` Host-NUMA VMM**), **`49.18M` (`5.34 TB`) PCIe page migrations with `0` failures**, **`99.99%` fleet-wide prefix retention across all 240 agents** (`100.000%` across `4,370/4,370` audited Rank-0 consecutive turns; `98.0%–98.4%` raw cached share), **`133,028` live Shadow EPLB swaps (`2.27 TB` P2P)**, and `0.4%` collective wait (`2,998 tok/s` decode + `11.0k` prefill steady at `325 W/card`; `4,372 tok/s` 6h avg decode / `12.9k` prefill, up to `4,989` 30-min avg and **`9,142–9,475 tok/s` peak** at `450 W/card`, `53–64 °C`).

---

### Benchmark Suite 1 — Community Standard (`lil-bench 1.7.1`) & Pure-Decode Peak (`C=1 → C=1024`)
Measured on `4× NVIDIA RTX PRO 6000 Blackwell` (**PCIe Gen4 ×16 direct CPU root ports, NO PCIe switch, NO NVLink, `325 W/card`, `+250 core / +6000 mem` NVML VF offset** [`16,365 MHz` P2 / `17,001 MHz` max mem vs stock `14,001 MHz`], `--ep-shadow auto`, `0` failures) using the unmodified pinned public [`local-inference-lab/llm-inference-bench`](https://github.com/local-inference-lab/llm-inference-bench) (tag `v0.9.1`, commit `52216d70865a`, shipping `lil-bench 1.7.1` / `llm_decode_bench.py 0.8.0`):

| `lil-bench` Context | `C=1` (tok/s · p50 TTFT) | `C=8` (agg · /user · p50) | `C=16` (agg · /user · p50) | `C=32` (agg · /user · p50) |
|---:|---:|---:|---:|---:|
| **`0`** | **`377.5`** · `5.0 ms` | **`1,293.7`** · `161.7` · `13.0 ms` | **`1,819.7`** · `113.7` · `20.5 ms` | **`2,320.4`** · `72.5` · `33.2 ms` |
| **`64k`** (`65,536`) | **`314.9`** · `7.6 ms` | **`1,283.6`** · `160.5` · `14.8 ms` | **`1,775.6`** · `111.0` · `33.6 ms` | **`2,331.0`** · `72.8` · `50.4 ms` |
| **`128k`** (`131,072`) | **`313.6`** · `10.3 ms` | **`1,264.9`** · `158.1` · `25.0 ms` | **`1,759.2`** · `110.0` · `34.7 ms` | **`2,337.8`** · `73.1` · `57.0 ms` |

- **Standalone Cold CP4 Prefill (`lil-bench standard/1`):** **`32k`: `45,900 tok/s` (`0.703 s`)** · **`128k`: `51,230 tok/s` (`2.509 s`)** *(full ladder `4k/16k/32k/64k/128k`: `22.7k / 36.9k / 45.9k / 49.2k / 51.2k tok/s`, `22/22` NIAH)*.
- **Notice how flat decode stays to 128k context:** `C=8` drops only `-2.2%`, `C=16` drops `-3.3%`, and `C=32` actually holds **`2,337.8 tok/s` (`+0.7%`)** across `4.2M` live KV tokens!

**Pure-Decode Peak (`llm_decode_bench.py`, `ctx=0`, 30 s windows, `max_tokens=2048`, avg `1,242 W` GPU board power via `nvidia-smi` = **`10.89 tok/s/W`** measured GPU avg / **`10.41 tok/s/W`** at `1,300 W` GPU TDP cap; excludes host CPU/DDR4):**

| Fleet Concurrency | `C=1` | `C=32` | `C=128` | `C=256` | `C=512` | `C=1024` |
|---|---:|---:|---:|---:|---:|---:|
| **Aggregate Decode (tok/s)** | **`369.1`** | **`2,283.6`** | **`5,531.3`** | **`8,044.0`** | **`10,669.2`** | **`13,530.3`** |
| **Per-Stream (tok/s/lane)** | `369.1` | `71.4` | `43.2` | `31.4` | `20.8` | `13.2` |
| **TTFT p50 (ms)** | `4.4` | `30.6` | `153.0` | `381.1` | `621.8` | `1,358.2` |

#### Published External Reference Comparison (`4× RTX PRO 6000 Blackwell`, SKU / PCIe / Power / Clocks Labeled)
Every row cites a primary public GitHub receipt on `4× RTX PRO 6000 Blackwell` serving `DeepSeek-V4.1-Flash` (workloads and hardware caps differ across reports and are stated explicitly):

| Engine & Primary Public Source | GPU SKU · PCIe · Power · Clocks | Live KV Capacity | `C=1` Decode (tok/s) | `C=8 / 16 / 32 / 64` Agg. Decode (tok/s) | `128k` Cold Prefill (tok/s) | Peak Concurrency Tested |
|---|---|---:|---:|---:|---:|---:|
| **Official `vLLM 0.34.0`** TP4 + DSpark ([`vllm#67142`](https://github.com/vllm-project/vllm/pull/67142)) | 4× RTX PRO 6000 **Max-Q** · PCIe · 300 W · stock | `1.13M` *(2.72M no-spec)* | `121–128` std · `273–292` code | `— / 588–652 / — / —` | *not reported* | `C=32` *(DSpark cap)* |
| **Hyperflare TP4 + SM120 flags** ([`hyperflare#895`](https://github.com/NVIDIA/hyperflare-inference/issues/895)) | 4× RTX PRO 6000 **Workstation** · Gen4 ×16 root ports · **`600 W/card` + `+2500 mem / +150 core` OC** | `20.23M` (`67.8 GiB`) | `510.9` *(temp=0 code)* | `1,103.7 / 1,667.8 / 2,148.2 / 2,580.5` | **`62,727`** *(`600 W OC`)* | `C=64` *(TP4 cap)* |
| **Ember `v0.4.0` Dual-Catalog** *(this release)* | 4× RTX PRO 6000 **Workstation** · Gen4 ×16 root ports · **`325 W/card` + `+250 core / +6000 mem` NVML VF** *(`16,365` P2 / `17,001 MHz` max; `−275 W/card` vs `#895`)* | **`180.0M`** (`40.3M` GDDR7 + `139.7M` VMM) | **`377.5`** *(`lil-bench`)* · **`588.6–603.1`** *(real coding)* | **`1,293.7 / 1,819.7 / 2,320.4 / —`** *(`lil-bench`)* · **`1,504.6 / 1,940.5 / 2,848.5 / 4,524.7`** *(real)* | **`51,230`** *(`81.7%` of `600 W OC` at `54%` power cap = `1.51×` tok/s/W)* | **`C=1024`** (`13,530` pure / **`14,300`** real) |

*(Note: Both our host and `#895` run clock offsets on identical 4× RTX PRO 6000 Workstation PCIe Gen4 root ports — our host carries `+250 MHz` GPC / `+6000 MHz` NVML Mem VF offset [`+3000 MHz` in `nvidia-smi`: `16,365 MHz` P2 / `17,001 MHz` max vs stock `14,001 MHz`], active across all same-host `v0.3.x`/`v0.4.0`/baseline runs. At `325 W/card` [`−275 W/card` vs `#895`'s `600 W`], Ember `v0.4.0` beats `#895` on decode at every published rung — even on unmodified empty-context `lil-bench` at `C=8/16/32` — and reaches `5.54×` its `C=64` aggregate ceiling with `8.90×` the KV capacity. On cold 128k prefill, `51,230 tok/s` at `325 W` is `81.7%` of `#895`'s `62,727 tok/s` at `600 W` = `1.51×` tok/s/W.)*

### Benchmark Suite 2 — Real Multi-Turn Coding Agent Ladder (`C=1 → C=1024`)
Every column below runs the **exact same `--traces real --strict` multi-turn coding harness** (live prefills, constrained tool-calling grammar masks) on the **exact same 4× RTX PRO 6000 PCIe Gen4 GPUs**. `Pure TP4` (`450 W`) and `Pure DP4-EP4` (`450 W`) are the **upstream Hyperflare compiled Blackwell CUDA-graph reference packages**; `Ember v0.4.0` ran with a **`125 W/card` lower power cap (`325 W`)**, live `k4` Shadow EPLB, and full `180.0M`-token Two-Tier KV (`40.3M` GDDR7 + `139.7M` Host-NUMA VMM) active — **`0` failed turns, `0` server faults**:

| Fleet `C` | Pure TP4 (`450 W`) | Pure DP4-EP4 (`450 W`) | Ember `v0.3.0` (`325 W`) | **Ember `v0.4.0` (`325 W`, VMM)** | `v0.4.0` TTFT p50 / p95 | `v0.4.0` vs TP4 (`450 W`) |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | 469.6 | 221.5 | 496.0 | **`588.6`** *(603.1 G6)* | `7.2 / 21.7 ms` | **`+25.3%`** *(at −125 W/card)* |
| **4** | 1,088.6 | 584.5 | 1,098.1 | **`1,195.9`** | `15.8 / 51.6 ms` | **`+9.9%`** |
| **8** | 1,513.4 | 943.8 | 1,461.1 | **`1,504.6`** | `18.3 / 92.1 ms` | `0.99×` *(at −125 W)* |
| **16** | 2,000.4 | 1,509.4 | 1,938.5 | **`1,940.5`** | `27.0 / 86.8 ms` | `0.97×` *(at −125 W)* |
| **32** | 2,522.2 | 2,191.3 | 2,842.8 | **`2,848.5`** | `35.4 / 102.9 ms` | **`+12.9%`** |
| **64** | 3,775.4 | 3,955.2 | 4,464.0 | **`4,524.7`** | `46.1 / 133.3 ms` | **`+19.8%`** |
| **128** | 4,100.6 | 6,791.0 | 6,687.8 | **`6,847.0`** | `57.1 / 174.6 ms` | **`+67.0%`** |
| **256** | *n/a* | 6,980.2 | 9,270.6 | **`9,563.9`** | `82.4 / 264.4 ms` | **`2.33×`** *(vs TP4 C128)* |
| **512** | *n/a* | *n/a* | 12,363.9 *(11,735 VMM)* | **`11,696.5`** | `108.6 / 389.8 ms` | **`2.85×`** *(vs TP4 C128)* |
| **1024** | *n/a* | *n/a* | 13,934.3 *(13,305 VMM)* | **`14,300.4`** *(13,740 p1)* | **`179.5 / 722.9 ms`** | **`3.49×`** *(vs TP4 C128)* |

*(Note: `v0.4.0` ran the entire ladder with full `180.0M`-token Two-Tier KV active; at `C=512`, `11,696.5` matches `v0.3.0` VMM `11,734.6` (`-0.3%`) and trails `v0.3.0` without VMM `12,363.9` by `-5.4%`; at `C=1024`, warm `14,300.4` beats `v0.3.0` VMM `13,304.9` by `+7.5%` and `v0.3.0` without VMM `13,934.3` by `+2.6%`, while Pass 1 `13,740.0` sits `+3.3%` above `v0.3.0` VMM and `-1.4%` below `v0.3.0` without VMM.)*

> **Methodology & Baseline Note:** Single-stream (`C=1`) speculative `tok/s` varies significantly with prompt compressibility (repetitive boilerplate prompts inflate screenshots, while empty-context random prompts in `lil-bench` disable suffix-automaton reuse). Real multi-turn coding agents (`588.6–603.1` C=1, `14,300.4` C=1024) outperform empty-context `lil-bench` (`377.5` C=1, `13,530.3` C=1024) because real codebases unlock Ember's exact `SA-16` suffix-automaton verification alongside neural DSpark drafting. All four columns in Suite 2 ran the identical `--traces real --strict` harness on identical hardware (with Ember capped 125 W/card lower than the upstream compiled-graph TP4/DP4-EP4 baselines); `vLLM` (`v0.34.0`) and `SGLang` also serve DeepSeek-V4.1 on 4–8× RTX PRO 6000 via static TP or separate static DP/EP recipes, so unmodified `lil-bench` (`Suite 1`) plus the primary-source external table above provide cross-engine context.

### Live Production Stress — 240 Concurrent Autonomous Coding Agents (6.9 Hours, `0` Broken-Off Answers)
Beyond warm replay ladders, Ember `v0.4.0` served **240 live concurrent autonomous coding agents continuously for 6.9 hours** (**`121,914` completed requests**, **`16.03B` prompt tokens saved**, **`0` broken-off answers**, **`1` client HTTP `404`** on an expired 120 s continuation TTL [auto-recovered 11 s later at `99.1%` KV hit; `0` timeouts; dashboard counter `2` includes `1` pre-run fault before the stress run started], **`0` VMM migration failures**, `100.0%` Engram locked at `183.1 GB` / `p95 4.79 ms` / `0` faults):

![Ember v0.4.0 Mission Control — 5.1h Continuous 240-Agent Live Stress Charts (4× RTX PRO 6000 PCIe Gen4)](./docs/assets/ember_v040_mission_control_charts.png)

- **Live Two-Tier KV & PCIe VMM Under Fire:** Held **`166.10M / 179.50M` live KV tokens (`92.5%`)** (`36.09M` hot GDDR7 + **`130.01M` active in Host-NUMA VMM**), moving **`49.18M` KV pages (`5.34 TB`:** `2.84 TB` demoted + `2.50 TB` promoted across `539,512` async ops) over PCIe Gen4 with **`0` migration failures**, **`99.99%` fleet-wide prefix retention across all 240 agents** (`100.000%` across `4,370 / 4,370` audited Rank-0 consecutive turns; `98.0%–98.4%` raw cached share with the remaining `1.6%–2.0%` being brand-new tool output), **`133,028` live Shadow EPLB swaps (`2.27 TB` P2P traffic)**, and **`0.4%` collective wait share**.
- **Sustained Live Fleet Throughput (power caps cleanly separated):**
  - **`325 W/card` steady (`1,268 W` GPU avg, `60 °C` max):** **`2,998 tok/s` decode + `11,040 tok/s` prefill** simultaneously.
  - **`450 W/card` live (`5.1–5.3 h` steady window, `1,630 W` GPU avg, `53–64 °C`, `2.60–3.05 GHz`):** **`4,372 tok/s` 6h avg decode + `12,888 tok/s` 6h avg prefill** simultaneously — sustaining up to **`4,989 tok/s`** over a 30-min window and spiking to **`7,059` live / `9,142–9,475 tok/s` peak decode** at **`0.42–0.55 s` p50 TTFT** (`0` queue).

![Ember v0.4.0 Mission Control — Live Subsystem Telemetry (Shadow EPLB, Dual-Mode Rebalance, Host-NUMA VMM, MTP-5/SA-16 & Engram)](./docs/assets/ember_v040_mission_control_tables.png)

### Reference Hardware & NVIDIA Driver Settings
All benchmarks ran on **PCIe Gen4 ×16 direct CPU root ports with NO PCIe switch and NO NVLink** (cards capped at **325 W**). Hardware profiles show `18.8%` of `C=256` decode and `40.5%–42.2%` of cold prefill are PCIe Gen4 communication — PCIe Gen5 ×16 / switched hosts have substantial additional headroom.

- **GPUs:** `4 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`96 GB`, VBIOS `98.02.81.00.07`, `325 W` cap, **NVML VF offsets `+250 MHz` core / `+6000 MHz` memory** [`16,365 MHz` P2 compute / `17,001 MHz` max mem vs stock `14,001 MHz`; max boost `3,330–3,337 MHz`], ECC off, persistence on) *(active across all same-host `v0.3.0`/`v0.3.1`/`v0.4.0`/baseline runs; host also holds two unused RTX 5090s at `0/0` offset on NUMA node 0)*
- **PCIe:** `Gen4 ×16` direct CPU root ports, no switch, no NVLink, all 4 on NUMA node 1, Relaxed Ordering ON, `MaxPayload 256 B`, `MaxReadReq 512 B`, `BAR1 128 GiB`, `12/12` P2P `OK`
- **Host & Driver:** `2 × AMD EPYC 72F3`, Supermicro `H12DSG-O-CPU` (BIOS `3.3`), `512 GB DDR4-3200`, `2 × 3.84 TB` NVMe RAID 0, NVIDIA **`615.71.09`** open kernel module (CUDA `13.4`), Ubuntu `24.04.5 LTS`, kernel `7.0.0-38-generic`
- **Unofficial `/etc/modprobe.d` settings required for Workstation Blackwell PCIe P2P + Relaxed Ordering:**
  ```text
  options nvidia NVreg_RegistryDwords="ForceP2P=0x11;RMForceP2PType=1;RMPcieP2PType=2;GrdmaPciTopoCheckOverride=1;EnableResizableBar=1"
  options nvidia NVreg_EnablePCIERelaxedOrderingMode=1
  ```

### Quickstart & 100% Open Self-Export Kit
```bash
curl -fsSLO https://github.com/ember-inference-engine/ember/releases/download/v0.4.0/ember-v0.4.0-linux-x86_64.tar.gz
curl -fsSLO https://github.com/ember-inference-engine/ember/releases/download/v0.4.0/SHA256SUMS
sha256sum -c SHA256SUMS && tar -xzf ember-v0.4.0-linux-x86_64.tar.gz && cd ember-v0.4.0-linux-x86_64

# Serve DeepSeek-V4.1-Flash v0.4.0 (256 slots/rank × 4 ranks = C=1024 fleet) with live Elastic k4 Shadow EPLB:
./ember serve /path/to/model.safetensors \
  --publisher /path/to/publisher.json \
  --gpus 0,1,2,3 --max-batch 256 --max-queue 1024 \
  --ep-shadow auto --bind 0.0.0.0 --port 8080
```
- **Don't trust prebuilt packages:** Compile and cryptographically verify `v0.4.0` directly from DeepSeek's Hugging Face checkpoint using our three Apache-2.0 export forks ([`flashinfer@v0.4.0`](https://github.com/ember-inference-engine/flashinfer/tree/v0.4.0), [`hyperflare-recipes@v0.4.0`](https://github.com/ember-inference-engine/hyperflare-recipes/tree/v0.4.0), [`hyperflare-inference@v0.4.0`](https://github.com/ember-inference-engine/hyperflare-inference/tree/v0.4.0)) and **[`SELF_EXPORT_RUNBOOK.md`](https://github.com/ember-inference-engine/hyperflare-recipes/blob/v0.4.0/docs/SELF_EXPORT_RUNBOOK.md)**.
- **Community:** Discord **`ember-inference-engine`** (`https://discord.gg/ebasbwX28`) · Hugging Face (`https://huggingface.co/ember-inference-engine`) · Technical Report (`Zenodo v2`, supersedes `v0.3.0` `DOI: 10.5281/zenodo.25412470`).

---

*Included in this release: [`RELEASE_NOTES_v0.4.0.md`](./RELEASE_NOTES_v0.4.0.md) · [`BENCHMARK_COMMANDS.md`](./BENCHMARK_COMMANDS.md) · [`SELF_EXPORT_RUNBOOK.md`](./SELF_EXPORT_RUNBOOK.md) · [`HUGGINGFACE_MODEL_CARD.md`](./HUGGINGFACE_MODEL_CARD.md) · [Technical Report (`paper/dual_catalog_dp4_ep4_v040.pdf`)](./paper/dual_catalog_dp4_ep4_v040.pdf).*
