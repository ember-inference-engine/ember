---
license: mit
library_name: ember
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
tags:
  - ember
  - deepseek-v4
  - blackwell
  - sm120a
  - moe
  - mla
  - speculative-decoding
---

<img src="https://raw.githubusercontent.com/ember-inference-engine/ember/v0.4.1/docs/assets/ember-banner.webp" width="100%" alt="Ember: sleek titanium spacecraft with jade inlays and dual ember thrusters gliding over a night coastline">

# DeepSeek-V4.1-Flash — Ember `v0.4.1` Dual-Catalog DP4-EP4 + CP4 + Elastic `k4` Shadow Package (4× Blackwell SM120a)

Pre-compiled signed CUDA-graph package for **DeepSeek-V4.1-Flash**, built for `4× NVIDIA RTX PRO 6000 Blackwell` (`SM120a`, `PCIe Gen4 ×16`, no NVLink, no PCIe switch) and served by the standalone Apache-2.0 **[Ember `v0.4.1`](https://github.com/ember-inference-engine/ember/releases/tag/v0.4.1)** Rust runtime (`libcuda.so.1` only — zero Python, PyTorch, or NCCL).

Compiled from MIT-licensed `deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522` (model weights and package artifact under **MIT**; runtime and export build scripts under **Apache-2.0**). Because single-head MLA KV pages (`113,920 B/page`) are layout-identical across TP4, DP4-EP4, and CP4, one **285-graph** package runs Narrow TP4 at low concurrency (`0.00 ms` / `0 B` widen, `0.42–2.79 ms` consolidate) and Wide DP4-EP4 + CP4 up to `C=1024` with `180.0M` live Two-Tier KV tokens (`40.3M` GDDR7 + `139.7M` Host-NUMA VMM). Existing `v0.4.0` users updating via `hf download` benefit from Hugging Face Xet chunk deduplication (**`99.62%` deduplicated — only `1.96 GiB` changed across the `512.85 GiB` package**).

## Package Identity & Verification
- **`model.safetensors` SHA-256:** `7c086be294ed5e5642b13be9b474065c085e85ac2eca53e846da557acf643b44` (`20,179,344` bytes; `185` files, `512.853 GiB` logical, `1.963 GiB` Xet delta vs `v0.4.0`)
- **Signed `package_id`:** `db48b824fe27f426082aa571fe5ef22e571771261cb7fe106432004634209a59`
- **Publisher `key_fingerprint`:** `ef21a9002418d9d8768963ff02e3a7b061dd05a6b22a43104cd975784568f7f6`
- **Catalog Geometry:** Dual-Catalog DP4-EP4 + CP4 (`C1024` = `256/rank × 4`, narrow fleet `<= 32`), **`285`** signed CUDA graphs (`11,668` functions / `6,746` modules, `314.6 MB` serialized graphs, `packed_tool_mask == declared`), per-lane error isolation in packed speculation/sampling
- **Memory Footprint:** `~83.9 GiB/rank` total mapped package VRAM (weights + 285 captured CUDA graphs + activations + runtime buffers) leaving `~40.3M` hot GDDR7 KV tokens + `~139.7M` Host-NUMA VMM KV tokens = **`~180.0M` live KV tokens**; `183.11 GiB` mapped host Engram tables deduplicated `1×` across all 4 ranks (`>= 512 GiB` host RAM for full RAM Engram + full Host-NUMA VMM; `>= 256 GiB` with NVMe Engram offload)
- **Pack Gates:** `ember inspect` PASS (`285` graphs, `4` ranks) · `unmapped_args_gate.py` PASS (`0/1,140`) · `deepseek41_export_package_gate.py --check-companions --check-external-bodies` PASS (`184` companion files + `model.safetensors` = `185` files, `512.853 GiB`, `0` unaccounted bytes) · `deepseek41_shadow_manifest_audit.py --num-layers 40 --csf` PASS (`34` active layers) · `ember seal` VERIFIED (`6` signed bodies, `4` ranks)

## Precision & Elastic Shadow Contract
| Subsystem | Precision / Policy | Verification |
|---|---|---|
| **MoE Weights / Decode** | Native checkpoint (`NVFP4` / `W4A8_MX` with SM120a M64 tuning), `MXFP8` EP dispatch & combine (`--ep-dispatch-codec mxfp8 --ep-combine-codec mxfp8`); Narrow TP4 AllReduce lossless `BF16` | `58/58` (`0` flips) first-token logits parity vs `v0.4.0` (`median 3e-6 / max 1.2e-4`) |
| **MLA Attention & LM Head** | Full checkpoint (`BF16` attention, `FP32` target logits) | **`57/58` (`98.3%`)** GSM8K · `35/36` Agentic · `32/32` wide tools+JSON · `2/2` vision |
| **Prefill MoE / EP / DMA** | `W4A4-MX` / `MXFP4` dispatch / lossless `BF16` DMA (experimental `MXFP4` combine, `W4A4` verify & draft strictly OFF) | **`8/8` (`100%`)** `32k–256k` cold-prefill NIAH (`49.3–49.8k tok/s` at `128k–256k`, `5.09 s` TTFT at `256k`) |
| **Elastic Shadow EPLB** | Signed non-uniform `k4` CSF (`640` fleet slots = `160`/rank avg `K=4`, across `34` active layers up to `max_layer_k=14`; `0` slots on `[30,31,33,35,38,39]`, `router_correction_bias`) | `15.9%–23.9%` remote deflected (`18.10%` over 11.5 h), `8.3%–12.8%` PCIe sends cut (`0` faults) |

## Benchmark Summary (`v0.4.1`)
Measured on `4× RTX PRO 6000 Workstation` (`PCIe Gen4 ×16` direct CPU root ports, no NVLink/switch, NVML VF offsets `+250 MHz` core / `+6000 MHz` memory [`16,365 MHz` P2 / `17,001 MHz` max mem vs stock `14,001 MHz`], `--ep-shadow auto`, `0` faults; full tables and raw CSV telemetry in [`BENCHMARKS.md`](https://github.com/ember-inference-engine/ember/blob/v0.4.1/BENCHMARKS.md)):

- **Multi-Turn Coding Ladder @ `325 W/card` (`180M` VMM ON, `0` failed turns):** `C=1` `582.5` · `C=16` **`1,974.7`** *(new `325 W` record)* · `C=32` `2,766.7` · `C=64` `4,392.2` · `C=128` `6,844.6` · `C=256` `9,606.9` · `C=512` `11,993.8` · **`C=1024` `14,670.7 tok/s`** warm (`14,395.7` Pass 1).
- **Multi-Turn Coding Ladder @ `600 W/card` (warm, `12,540` turns, `0` failed, `1,920–2,118 W` avg GPU power):** `C=1` `595.2` · `C=16` `2,127.8` · `C=32` `3,245.0` · `C=64` **`5,313.0`** · `C=128` **`8,272.7`** · `C=256` **`11,968.7`** · `C=512` **`16,098.5`** · **`C=1024` `18,554.6 tok/s`**.
- **`lil-bench` (`1.7.1`) & Pure Decode @ `325 W/card`:** `C=1` `366.8 / 343.6 / 315.5` (`0 / 64k / 128k`) · `C=32` `2,330 / 2,250 / 2,247` (`0 / 64k / 128k`) · `128k` cold prefill `49,329` (`lil-bench`) / `49.3k–49.8k` (`128k–256k` NIAH) · pure decode `C=512` **`10,777.1`** (`+1.0%` vs `v0.4.0`) / `C=1024` `13,395.3`.
- **Aider Polyglot (`4 × 225 = 900` tasks, `325 W/card`):** `51.7% pass@1` (`465/900`) / `89.6% pass@2` (`806/900`), `0` server errors.
- **11.5-Hour Live 240-Agent Soak:** `198,584` requests, `26.79B` prompt tokens (`98.1%` cached), `4,223 tok/s` decode + `12,057 tok/s` prefill simultaneously, `52.79M` PCIe VMM migrations (`5.47 TiB`), `223,614` live shadow swaps, `0` server faults.

![Ember v0.4.1 Dual-Catalog Pareto Curve](https://raw.githubusercontent.com/ember-inference-engine/ember/v0.4.1/docs/assets/ember_v041_pareto_hero.svg)

![Ember v0.4.1 Mission Control — live 240-agent DeepSeek-V4.1-Flash soak](https://raw.githubusercontent.com/ember-inference-engine/ember/v0.4.1/docs/assets/ember_v041_mission_control.png)

*Live `v0.4.1` 240-agent soak in Ember Mission Control (`tools/observability/ember_live.py`, tribute to the late Gérald Genta): `7,149 tok/s` decode (`31.9 tok/s/lane`, `224` active lanes), `97.2%` cached, `63.0 / 179.8M` Two-Tier KV tokens (`VRAM 94.0%` + `Host-NUMA VMM 17.9%`), `17.7%` live Shadow EPLB deflection, `0 / 0` errors/rejects across `14,274` requests (`63 °C` max; 1h charts span 46 min at `325 W/card` + 14 min at `375 W/card`, `+250 / +6000 MHz` NVML VF offsets).*

## Quickstart & Self-Export
```bash
ember serve ./model.safetensors \
  --publisher ./publisher.json \
  --gpus 0,1,2,3 --max-batch 256 --max-queue 1024 \
  --ep-shadow auto --bind 0.0.0.0 --port 8080
```

Independently compile a functionally identical package signed with your own key from DeepSeek's Hugging Face checkpoint in **`1h23m`** (warm kernel cache) using [`SELF_EXPORT_RUNBOOK.md`](https://github.com/ember-inference-engine/ember/blob/v0.4.1/SELF_EXPORT_RUNBOOK.md).

- **GitHub:** https://github.com/ember-inference-engine/ember
- **Discord:** https://discord.gg/ebasbwX28
