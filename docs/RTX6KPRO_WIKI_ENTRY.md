# Ember (`v0.4.1`) — DeepSeek-V4.1-Flash on 4× RTX PRO 6000 Blackwell (PCIe)

> Ready-to-submit wiki entry drafted for [`local-inference-lab/rtx6kpro`](https://github.com/local-inference-lab/rtx6kpro) (`inference-engines/ember.md`). All numbers below come from public benchmarks (`lil-bench 1.7.1`, `llm_decode_bench.py`, Aider Polyglot), the `325 W` / `600 W` multi-turn coding ladders, and a live 11.5-hour 240-agent deployment on 4× RTX PRO 6000 Blackwell Workstation Edition GPUs over PCIe Gen4 ×16 with full hardware, power-cap, and clock-offset disclosure.

## Overview

[Ember](https://github.com/ember-inference-engine/ember) is a standalone Apache-2.0 Rust serving runtime (linking only `libcuda.so.1`, zero Python/PyTorch/NCCL at serve time) paired with an open SM120a CUDA-graph self-export kit (`flashinfer`, `hyperflare-recipes`, `hyperflare-inference` forks at tag `v0.4.1`, `1h23m` warm-cache self-export) targeting **DeepSeek-V4.1-Flash-1214** on 4× RTX PRO 6000 Blackwell (96 GB GDDR7 each, PCIe P2P without NVLink).

### Architectural Differences vs Static TP4 Engines

- **Dual-Catalog Elastic Switching (`Narrow` ↔ `Wide`):** Runs `TP4-Attn + EP4-local-MoE` at low concurrency and switches live to `DP4-Attn + EP4-MoE` (`0.00 ms / 0 B` widen, `0.42–2.79 ms` consolidate) using one shared `67.2 GiB/rank` routed-expert arena — exploiting DeepSeek-V4.1-Flash's layout-identical single-head MLA KV pages (`113,920 B/page`).
- **Disjoint Two-Tier KV (`180.0M` tokens):** `40.3M` disjoint 4× GDDR7 tokens + `139.7M` Host-NUMA VMM tokens (`512 GB` host RAM), eliminating the 64-slot / ~20M KV ceiling of replicated static TP4.
- **Overlapped Prefill & Decode (`HeteroMain`) + CP4 Sharded-KV Prefill:** Continues decoding across GPUs while concurrent long-context prefills run, avoiding multi-second decode stalls.
- **Live Elastic `k4` Shadow EPLB (`--ep-shadow auto`):** Non-uniform per-layer shadow expert replicas (`640` fleet slots = `160`/rank across `34` active MoE layers, `max_layer_k=14`, `0` on the 6 cold late layers) with rollback-safe 6-plane P2P swaps.
- **Precision Contract:** `W4A8_MX` decode MoE + `MXFP8` EP dispatch & combine, lossless `BF16` Narrow TP4 AllReduce & prefill DMA, `W4A4-MX` prefill MoE + `MXFP4` prefill EP dispatch; experimental `MXFP4` combine / `W4A4` verify / `W4A4` draft knobs remain OFF.

---

## Reference Hardware & Disclosure

- **GPUs:** 4× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`SM120a`, 96 GB GDDR7, ECC off, persistence mode on)
- **Interconnect:** PCIe **Gen4 ×16** direct CPU root ports (no NVLink, no PCIe switch, all 4 on NUMA node 1, `12/12` P2P `OK`)
- **Power & Clocks:** **`325 W/card`** default cap (plus explicitly labeled **`600 W/card`** peak warm ladder), NVML VF offsets **`+250 MHz` core / `+6000 MHz` mem** (`16,365 MHz` P2 / `17,001 MHz` max mem vs stock `14,001 MHz`)
- **Host & Driver:** 2× AMD EPYC 72F3, Supermicro H12DSG-O-CPU, `512 GB` DDR4-3200 (`183.11 GiB` RAM-locked Engram), NVIDIA `615.71.09` open kernel module / CUDA `13.4`, Ubuntu `24.04.5 LTS`
- **Required Workstation P2P `/etc/modprobe.d` options:**
  ```text
  options nvidia NVreg_RegistryDwords="ForceP2P=0x11;RMForceP2PType=1;RMPcieP2PType=2;GrdmaPciTopoCheckOverride=1;EnableResizableBar=1"
  options nvidia NVreg_EnablePCIERelaxedOrderingMode=1
  ```

---

## Quickstart (Prebuilt Package or Self-Export)

```bash
# 1. Standalone binary (~16 MB) + SHA-256 verification
curl -fsSLO https://github.com/ember-inference-engine/ember/releases/download/v0.4.1/ember-v0.4.1-linux-x86_64.tar.gz
curl -fsSLO https://github.com/ember-inference-engine/ember/releases/download/v0.4.1/SHA256SUMS
sha256sum -c SHA256SUMS && tar -xzf ember-v0.4.1-linux-x86_64.tar.gz

# 2. Download signed MIT-licensed package (HF Xet delta-friendly) OR self-export in ~1h23m via SELF_EXPORT_RUNBOOK.md
#    https://huggingface.co/ember-inference-engine/DeepSeek-V4.1-Flash-1214-DP4-EP4-C1024-FLARE

# 3. Serve (production flags; add --allow-ignore-eos only for lil-bench decode sweeps)
./ember-v0.4.1-linux-x86_64/ember serve /path/to/model.safetensors \
  --publisher /path/to/publisher.json \
  --gpus 0,1,2,3 --max-batch 256 --max-queue 1024 --ep-shadow auto \
  --bind 0.0.0.0 --port 8080
```

---

## Public Benchmark Results (`4× RTX PRO 6000 PCIe Gen4`)

### 1. Unmodified Pinned `lil-bench` (`1.7.1`, `325 W/card`, `0` failures)

| Test | Concurrency | Context | Throughput (tok/s) | Notes |
|---|---:|---:|---:|---|
| Cold Prefill | 1 | 32k | **43,208** | `v0.4.0` ref `45,900` |
| Cold Prefill | 1 | 128k | **49,329** | `v0.4.0` ref `51,230`; `256k` NIAH prefill `49.3–49.7k` (`5.09 s` TTFT) |
| Decode | 1 | 0 / 64k / 128k | **366.8 / 343.6 / 315.5** | Empty-ctx random prompt (`SA-16` inactive) |
| Decode | 8 | 0 / 64k / 128k | **1,254 / 1,220 / 1,224** | vs `1,103.7` on `600 W` static TP4 (`hyperflare#895`) |
| Decode | 16 | 0 / 64k / 128k | **1,762 / 1,701 / 1,718** | vs `1,667.8` on `600 W` static TP4 (`hyperflare#895`) |
| Decode | 32 | 0 / 64k / 128k | **2,330 / 2,250 / 2,247** | vs `2,148.2` on `600 W` static TP4 (`hyperflare#895`) |

### 2. Pure-Decode & Real-Coding Scaling (`C=1 → C=1024`)

| Concurrency | Pure Decode `ctx=0` (`325 W`) | Real Coding (`325 W`) | Real Coding (`600 W` warm) |
|---:|---:|---:|---:|
| `C=1` | 365.4 | 582.5 | 595.2 |
| `C=32` | 2,241.9 | 2,766.7 | **3,245.0** |
| `C=64` | — | 4,392.2 | **5,313.0** |
| `C=128` | 5,441.8 | 6,844.6 | **8,272.7** |
| `C=256` | 7,875.0 | 9,606.9 | **11,968.7** |
| `C=512` | **10,777.1** | 11,993.8 | **16,098.5** |
| **`C=1024`** | **`13,395.3`** | **`14,670.7`** *(14,395.7 p1)* | **`18,554.6`** |

### 3. Standard End-to-End Coding Eval, Exactness & 11.5-Hour Live Soak

- **Aider Polyglot (`4 × 225 = 900` tasks in one batch, `325 W`):** `v0.3.0` RC completed all **`900/900` tasks in `38.2 min`** (`899/900` in `35.4 min`, **`90.1% pass@2`**, `50.3% pass@1`, `3.99 s` p50 TTFT, `0` server errors); `v0.4.0` (`--ep-shadow auto`, 900 lanes) full `900/900` accuracy scored **`51.7% pass@1` (`465/900`) / `89.6% pass@2` (`806/900`)**.
- **Exactness (`v0.4.1`):** `58/58` (`0` flips) first-token logits parity vs `v0.4.0` (`median 3e-6 / max 1.2e-4`), **`57/58` (`98.3%`)** STABLE-64 GSM8K, `35/36` agentic, **`8/8` (`100%`)** `32k–256k` NIAH, `32/32` wide concurrent tools+JSON, `2/2` Vision `640×640` (`0.25 s`).
- **11.5-Hour Live 240-Agent Run:** `198,584` completed requests, `26.79B` prompt tokens (`98.1%` cached), `4,223 tok/s` decode + `12,057 tok/s` prefill simultaneously, `52.79M` zero-fail PCIe VMM page migrations (`5.47 TiB` / `6.01 TB`, flat `12.6 ms/step` stall), `223,614` live `k4` Shadow EPLB swaps (`18.10%` remote deflected), `0` server faults. Raw 30-min CSVs in `data/`.

### 4. Side-by-Side Mixed-Workload Verification (Any OpenAI-Compatible Server)

Ember ships a zero-dependency Python stdlib benchmark (`scripts/agent_fleet_bench.py`) to test the three multi-agent properties `lil-bench` does not cover — **prefill-under-decode ITL stalls**, **`C=64 → 256` concurrency scaling**, and **stateful KV pressure** — against any OpenAI-compatible server using the same script.

## Known Scope & Limitations

- Targets `4× RTX PRO 6000 Blackwell` (`SM120a`) with unofficial Workstation P2P `modprobe` options; PCIe Gen5 hosts run faster on EP collectives.
- On `128k` cold prefill, `325 W` Ember (`49,329` `lil-bench` / `49.6–49.8k` NIAH) is `~79%` of `600 W` static TP4 (`62.7k`, `~1.46×` tok/s/W). On empty-context `C=1` `lil-bench` (`366.8`), random prompts disable `SA-16` suffix reuse.
- Full RAM-locked Engram (`183.11 GiB`) + full `139.7M`-token Host-NUMA VMM requires `>= 512 GiB` host RAM (NVMe `io_uring` Engram offload works on `>= 256 GiB`).
- Independent third-party replications on additional 4× RTX PRO 6000 hosts are welcome — open an issue or post `lil-bench` / `agent_fleet_bench.py` JSON receipts.
