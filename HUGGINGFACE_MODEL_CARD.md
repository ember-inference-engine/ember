---
license: mit
library_name: ember
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
tags:
  - ember
  - flare
  - deepseek-v4
  - blackwell
  - sm120a
  - moe
  - mla
  - speculative-decoding
---

# DeepSeek-V4.1-Flash — Ember `v0.4.0` Dual-Catalog DP4-EP4 + CP4 + Elastic `k4` Shadow Package (4× Blackwell SM120a)

**One signed CUDA-graph package that beats the public `600 W` Hyperflare TP4 reference ([`hyperflare#895`](https://github.com/NVIDIA/hyperflare-inference/issues/895)) on decode at every published rung — and beats `450 W` pure TP4 at every rung except `C=8`/`C=16` (within 3% at `125 W/card` less power; `377.5` `lil-bench` / `588.6–603.1` real coding at `C=1`, `3.3 ms` G6 / `7.2 ms` ladder TTFT) — while scaling to `14,300.4 tok/s` at `C=1024` (`9,563.9 tok/s` at `C=256`, `51,230 tok/s` 128k cold prefill, `180.0M` live KV tokens) on 4 commodity PCIe Gen4 ×16 RTX PRO 6000 Blackwell cards with no NVLink and no PCIe switch at `325 W/card` (`+250 core / +6000 mem` NVML VF offset, `16,365 MHz` P2 / `17,001 MHz` max mem).**

Compiled from MIT-licensed `deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522` (model weights & package artifact under **MIT**; standalone runtime & export forks under **Apache-2.0**) and served by the standalone Apache-2.0 **[Ember `v0.4.0`](https://github.com/ember-inference-engine/ember/releases/tag/v0.4.0)** Rust runtime (links only `libcuda.so.1`, zero Python/PyTorch/NCCL).

> **Why It Works:** Single-head MLA KV pages (`113,920 B/page`) are layout-identical across TP4, DP4-EP4, and CP4, so Ember switches `Narrow → Wide` in **`0.00 ms` / `0 B`** and `Wide → Narrow` in **`0.42–2.79 ms`** via overlapped PCIe P2P page copies while sharing all 96 routed experts/rank zero-copy.
>
> **100% Open & Independently Reproducible:** Inspect all 3 Apache-2.0 SM120a export forks ([`flashinfer@v0.4.0`](https://github.com/ember-inference-engine/flashinfer/tree/v0.4.0), [`hyperflare-recipes@v0.4.0`](https://github.com/ember-inference-engine/hyperflare-recipes/tree/v0.4.0), [`hyperflare-inference@v0.4.0`](https://github.com/ember-inference-engine/hyperflare-inference/tree/v0.4.0)) and independently compile a functionally identical package signed with your own key using **[`SELF_EXPORT_RUNBOOK.md`](https://github.com/ember-inference-engine/hyperflare-recipes/blob/v0.4.0/docs/SELF_EXPORT_RUNBOOK.md)**.

## Package Identity & Cryptographic Verification
- **`model.safetensors` SHA-256:** `3e8010ff95f61719233fa0b0709bfca4d93649486767204a42b0989d2cd05f90`
- **Signed `package_id`:** `441fa5ed80df48f5ac37ba0436ff45e8b5950664816bce2eea139a17957768d3`
- **Catalog Geometry:** Dual-Catalog DP4-EP4 + CP4 (`C1024` = `256/rank × 4`, narrow fleet `<= 32`), `277` signed CUDA graphs (`200` wide + `77` narrow, `5` vision), `packed_tool_mask == declared`
- **VRAM & Host Footprint:** **`83.918 GiB/rank`** total mapped package VRAM (weights + 277 captured CUDA graphs + activations + runtime buffers, not weights-only; `-6.68 GiB` fleet vs `v0.3.1` → `314,810` hot GDDR7 KV pages [`40.3M` tok; `73,249..=80,539`/rank] + `1,091,358` Host-NUMA VMM pages [`139.7M` tok; `272,839..=272,840`/rank] = **`1,406,168` fleet pages (`180.0M` live Two-Tier KV tokens)**); `183.11 GiB` (`196.6 GB`) mapped host Engram tables deduplicated `1×` across all 4 ranks (down from `188.8 GiB` reported host footprint in `v0.3.0`)
- **Pack Gates:** `ember inspect` PASS · `unmapped_args_gate.py` PASS (`0/1,108`) · `deepseek41_export_package_gate.py` PASS (`185/185`) · `deepseek41_shadow_manifest_audit.py --num-layers 40 --csf` PASS · `ember seal` VERIFIED

## Precision & Elastic Shadow Contract
| Subsystem | Precision / Policy | Verification |
|---|---|---|
| **MoE Weights / Decode** | Native checkpoint (`NVFP4` / `W4A8_MX`, lossless `BF16` EP combine) | `58/58` (`0` flips) first-token logits/greedy parity (`top1` max diff `0.000098`) |
| **MLA Attention & LM Head** | Full checkpoint (`BF16` attention, `FP32` target logits) | `56/58` (`96.6%`) GSM8K · `35/36` Agentic · `32/32` wide tools · `4/4` `response_format` |
| **Prefill MoE / EP / DMA** | `W4A4-MX` / `MXFP4` / `BF16` | `51,230 tok/s` (`2.509 s`) 128k cold prefill · `22/22` (`100%`) 4k–128k NIAH |
| **Elastic Shadow EPLB** | Signed `k4` CSF (`640` allocated slots = `40L×4×4`; `34/40` layers actively swapping, `router_correction_bias`) | `15.9%–23.9%` remote deflected, `8.3%–12.8%` PCIe sends cut (`0` faults) |

## Measured Benchmarks (`4× RTX PRO 6000 PCIe Gen4 ×16 Direct CPU Root Ports, No Switch/NVLink, 325 W, +250/+6000 NVML VF`, `--ep-shadow auto`)
- **Suite 1 — Unmodified public `lil-bench` (`1.7.1`) & `ctx=0` Pure-Decode Peak (`0` failures):**
  - Cold prefill: **`32k` `45,900 tok/s` (`0.703 s`)** · **`128k` `51,230 tok/s` (`2.509 s`)**
  - Decode (`0 / 64k / 128k` ctx): `C=1` **`377.5 / 314.9 / 313.6`** · `C=8` **`1,293.7 / 1,283.6 / 1,264.9`** · `C=16` **`1,819.7 / 1,775.6 / 1,759.2`** · **`C=32` `2,320.4 / 2,331.0 / 2,337.8 tok/s`**
  - Pure-Decode Peak (`ctx=0`): `C=1` `369.1` · `C=32` `2,283.6` · `C=128` `5,531.3` · `C=256` `8,044.0` · `C=512` `10,669.2` · **`C=1024` `13,530.3 tok/s`** (`10.89 tok/s/W` GPU board avg / `10.41 tok/s/W` GPU TDP cap via `nvidia-smi`; excludes host CPU/DDR4)
- **Suite 2 — Real Multi-Turn Agent Ladder (`--traces real --strict`, `180.0M` Two-Tier KV ON, `0` failed turns; identical harness & 4 GPUs vs upstream compiled-graph `450 W` Pure TP4 `469.6` C=1):**
  - `C=1` **`588.6`** *(603.1 G6)* · `C=4` **`1,195.9`** · `C=8` **`1,504.6`** · `C=16` **`1,940.5`** · `C=32` **`2,848.5`** · `C=64` **`4,524.7`** · `C=128` **`6,847.0`** · `C=256` **`9,563.9`** · `C=512` **`11,696.5`** · **`C=1024` `14,300.4 tok/s`** warm (`179.5 ms` p50 TTFT, `99.96%` cached; Pass 1 `13,740.0`).
- **Live 240-Agent Multi-Hour Stress (6.9 h continuous, `121,914` reqs, `0` broken-off answers, `1` client `404` on expired TTL [auto-recovered; dashboard total `2` includes `1` pre-run fault]):** **`166.10M / 179.50M` live KV (`92.5%`:** `36.09M` GDDR7 + **`130.01M` Host-NUMA VMM**), **`49.18M` (`5.34 TB`) zero-fail PCIe VMM migrations**, **`99.99%` fleet-wide prefix retention across all 240 agents** (`100.000%` across `4,370/4,370` audited Rank-0 turns; `98.0%–98.4%` cached), **`133,028` Shadow EPLB swaps (`2.27 TB` P2P)**, `2,998 tok/s` decode + `11.0k` prefill steady (`325 W/card`) and **`4,372 tok/s` 6h avg decode + `12.9k` prefill** (up to `4,989` 30m avg / **`9,142–9,475` peak**, `450 W/card`, `53–64 °C`).
- *(Reference host: `2× AMD EPYC 72F3`, Supermicro `H12DSG-O-CPU`, `512 GB DDR4-3200`, NVIDIA `615.71.09` open module / CUDA `13.4`, `12/12` P2P `OK` with unofficial `/etc/modprobe.d` `ForceP2P` + `NVreg_EnablePCIERelaxedOrderingMode=1`.)*

![Ember v0.4.0 Dual-Catalog Pareto Curve](https://raw.githubusercontent.com/ember-inference-engine/ember/v0.4.0/docs/assets/ember_v040_pareto_hero.svg)

![Ember v0.4.0 Mission Control — 5.1h Continuous 240-Agent Live Stress Charts](https://raw.githubusercontent.com/ember-inference-engine/ember/v0.4.0/docs/assets/ember_v040_mission_control_charts.png)

## Quickstart
```bash
ember serve ./model.safetensors \
  --publisher ./publisher.json \
  --gpus 0,1,2,3 --max-batch 256 --max-queue 1024 \
  --ep-shadow auto --bind 0.0.0.0 --port 8080
```

## Community
- **Discord (`ember-inference-engine`):** https://discord.gg/ebasbwX28
- **GitHub:** https://github.com/ember-inference-engine/ember
