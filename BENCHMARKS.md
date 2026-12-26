# Ember `v0.4.1` — Benchmarks, Telemetry & Hardware Disclosure

All measurements below were taken on **`4× NVIDIA RTX PRO 6000 Blackwell Workstation Edition`** (`PCIe Gen4 ×16` direct CPU root ports, no NVLink, no PCIe switch, NVML VF offsets **`+250 MHz` core / `+6000 MHz` memory** [`16,365 MHz` P2 / `17,001 MHz` max mem vs stock `14,001 MHz`], `--ep-shadow auto`, `0` server faults). Power cap is **`325 W/card`** unless an explicit `600 W` or multi-point power-cap column/span states otherwise. Exact commands are in [`BENCHMARK_COMMANDS.md`](./BENCHMARK_COMMANDS.md); raw CSVs are in [`data/`](./data/).

---

## 1. Suite 1 — Public `lil-bench` (`1.7.1`), Pure Decode & Cold Prefill (`325 W/card`)

Measured with unmodified pinned [`local-inference-lab/llm-inference-bench`](https://github.com/local-inference-lab/llm-inference-bench) (tag `v0.9.1`, commit `52216d70865a`, shipping `lil-bench 1.7.1` / `llm_decode_bench.py 0.8.0`):

| `lil-bench` Context (`v0.4.1`, `325 W`) | `C=1` (tok/s) | `C=8` (agg) | `C=16` (agg) | `C=32` (agg) |
|---:|---:|---:|---:|---:|
| **`0`** | **`366.8`** | **`1,254`** | **`1,762`** | **`2,330`** |
| **`64k`** (`65,536`) | **`343.6`** | **`1,220`** | **`1,701`** | **`2,250`** |
| **`128k`** (`131,072`) | **`315.5`** | **`1,224`** | **`1,718`** | **`2,247`** |

*(Reference `v0.4.0` run on the same host recorded `C=1` `377.5 / 314.9 / 313.6`, `C=8` `1,293.7 / 1,283.6 / 1,264.9`, `C=16` `1,819.7 / 1,775.6 / 1,759.2`, `C=32` `2,320.4 / 2,331.0 / 2,337.8`, and `128k` cold prefill `51,230 tok/s`.)*

- **Cold CP4 Prefill (`v0.4.1`, `0` cached tokens):** `lil-bench` `32k` **`43,208 tok/s`** · `128k` **`49,329 tok/s`**; NIAH `8/8` exact 5-digit recall across `32k` (`42.3–42.8k`), `64k` (`47.7–48.0k`), `128k` (`49.6–49.8k`), and **`256k` (`49.3–49.7k tok/s`, `5.09 s` TTFT, `403–419 tok/s` CP-sharded KV decode)**.

**Pure-Decode Peak (`llm_decode_bench.py`, `ctx=0`, 30 s windows, `max_tokens=2048`, `325 W/card`):**

| Fleet Concurrency | `C=1` | `C=32` | `C=128` | `C=256` | `C=512` | `C=1024` |
|---|---:|---:|---:|---:|---:|---:|
| **Ember `v0.4.1` Aggregate Decode (tok/s)** | **`365.4`** | **`2,241.9`** | **`5,441.8`** | **`7,875.0`** | **`10,777.1`** | **`13,395.3`** |
| **Ember `v0.4.0` Reference (tok/s)** | `369.1` | `2,283.6` | `5,531.3` | `8,044.0` | `10,669.2` | `13,530.3` |

*(At `C=1024` on `325 W/card`: `v0.4.1` delivers `10.30 tok/s/W` at `1,300 W` TDP cap [`13,395.3 tok/s`]; the `v0.4.0` reference at `13,530.3 tok/s` averaged `1,242 W` GPU board power via `nvidia-smi` = `10.89 tok/s/W` measured GPU avg / `10.41 tok/s/W` TDP cap; excludes host CPU/DDR4.)*

### Published External Reference Points (`4× RTX PRO 6000 Blackwell`, DeepSeek-V4.1-Flash)

Each row cites a primary public GitHub receipt with GPU SKU, PCIe generation, power cap, and clocks labeled explicitly (workloads and caps differ across reports):

| Engine & Public Source | GPU SKU · PCIe · Power · Clocks | Live KV Capacity | `C=1` Decode (tok/s) | `C=8 / 16 / 32 / 64` Agg. Decode (tok/s) | `128k` Cold Prefill (tok/s) | Peak Concurrency Tested |
|---|---|---:|---:|---:|---:|---:|
| **`vLLM 0.34.0`** TP4 + DSpark ([`vllm#67142`](https://github.com/vllm-project/vllm/pull/67142)) | 4× RTX PRO 6000 **Max-Q** · PCIe · 300 W · stock | `1.13M` *(2.72M no-spec)* | `121–128` std · `273–292` code | `— / 588–652 / — / —` | *not reported* | `C=32` |
| **Static TP4 Reference** ([`hyperflare#895`](https://github.com/NVIDIA/hyperflare-inference/issues/895)) | 4× RTX PRO 6000 **Workstation** · Gen4 ×16 root ports · `600 W/card` + `+2500 mem / +150 core` OC | `20.23M` (`67.8 GiB`) | `510.9` *(temp=0 code)* | `1,103.7 / 1,667.8 / 2,148.2 / 2,580.5` | **`62,727`** *(`600 W OC`)* | `C=64` |
| **Ember `v0.4.1` (`325 W`)** | 4× RTX PRO 6000 **Workstation** · Gen4 ×16 root ports · `325 W/card` + `+250 core / +6000 mem` NVML VF | **`180.0M`** (`40.3M` GDDR7 + `139.7M` VMM) | **`366.8`** *(`lil-bench`)* · **`582.5`** *(real)* | **`1,254 / 1,762 / 2,330 / —`** *(`lil-bench`)* · **`1,472 / 1,975 / 2,767 / 4,392`** *(real)* | **`49,329`** *(`lil-bench`)* · **`49.6–49.8k`** *(NIAH; `256k`: `49.7k`)* | **`C=1024`** (`13.4k` pure / **`14,671`** real) |
| **Ember `v0.4.1` (`600 W`)** | 4× RTX PRO 6000 **Workstation** · Gen4 ×16 root ports · `600 W/card` + `+250 core / +6000 mem` NVML VF | **`180.0M`** (`40.3M` GDDR7 + `139.7M` VMM) | **`595.2`** *(real coding)* | **`1,574.4 / 2,127.8 / 3,245.0 / 5,313.0`** *(real)* | — | **`C=1024`** (**`18,554.6`** real) |

---

## 2. Suite 2 — Multi-Turn Coding Agent Ladder (`C=1 → C=1024`, `325 W` & `600 W`)

All columns ran the identical `--traces real` multi-turn coding harness (live prefills + constrained tool-calling grammar masks, `0` failed turns, `0` server faults) on the identical `4× RTX PRO 6000 PCIe Gen4` host with live `k4` Shadow EPLB and `180.0M`-token Two-Tier KV (`40.3M` GDDR7 + `139.7M` Host-NUMA VMM) active:

| Fleet `C` | Pure TP4 (`450 W`) | Pure DP4-EP4 (`450 W`) | Ember `v0.4.0` (`325 W`) | **Ember `v0.4.1` (`325 W`)** | **Ember `v0.4.1` (`600 W` warm)** | `600 W` vs `325 W` |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | 469.6 | 221.5 | 588.6 | **`582.5`** | **`595.2`** | `+2.2%` |
| **4** | 1,088.6 | 584.5 | 1,195.9 | **`1,170.7`** | **`1,235.8`** | `+5.6%` |
| **8** | 1,513.4 | 943.8 | 1,504.6 | **`1,471.9`** | **`1,574.4`** | `+7.0%` |
| **16** | 2,000.4 | 1,509.4 | 1,940.5 | **`1,974.7`** | **`2,127.8`** | `+7.8%` |
| **32** | 2,522.2 | 2,191.3 | 2,848.5 | **`2,766.7`** | **`3,245.0`** | `+17.3%` |
| **64** | 3,775.4 | 3,955.2 | 4,524.7 | **`4,392.2`** | **`5,313.0`** | `+21.0%` |
| **128** | 4,100.6 | 6,791.0 | 6,847.0 | **`6,844.6`** | **`8,272.7`** | `+20.9%` |
| **256** | *n/a* | 6,980.2 | 9,563.9 | **`9,606.9`** | **`11,968.7`** | `+24.6%` |
| **512** | *n/a* | *n/a* | 11,696.5 | **`11,993.8`** | **`16,098.5`** | `+34.2%` |
| **1024** | *n/a* | *n/a* | 14,300.4 *(13,740 p1)* | **`14,670.7`** *(14,396 p1)* | **`18,554.6`** | **`+26.5%`** |

### `600 W/card` Warm Ladder Telemetry Detail (`12,540` Turns, `0` Failed)

Warmed at `325 W`, then power cap raised to `600.00 W/card` (`2,400 W` fleet cap) for the timed 60 s rungs only (`--warm-turns 0`, `0` restarts, `0` errors):

| Rung | Decode (tok/s) | Turns / Fail | Cached % | Fleet GPU Power avg / max | Max Temp | SM Clock avg / max |
|---:|---:|---:|---:|---:|---:|---:|
| **`C=1024`** | **`18,554.6`** | `3,940 / 0` | `100.00%` | `1,920 / 2,258 W` | `72 °C` | `2,908 / 3,120 MHz` |
| **`C=512`** | **`16,098.5`** | `3,035 / 0` | `100.00%` | `1,961 / 2,279 W` | `77 °C` | `2,913 / 3,120 MHz` |
| **`C=256`** | **`11,968.7`** | `2,126 / 0` | `100.00%` | `2,009 / 2,307 W` | `79 °C` | `2,960 / 3,105 MHz` |
| **`C=128`** | **`8,272.7`** | `1,432 / 0` | `100.00%` | `2,100 / 2,294 W` | `81 °C` | `3,006 / 3,105 MHz` |
| **`C=64`** | **`5,313.0`** | `888 / 0` | `100.00%` | `2,118 / 2,271 W` | `82 °C` | `3,027 / 3,105 MHz` |
| **`C=32`** | **`3,245.0`** | `453 / 0` | `100.00%` | `2,025 / 2,210 W` | `78 °C` | `3,050 / 3,105 MHz` |
| **`C=16`** | **`2,127.8`** | `267 / 0` | `99.86%` | `1,896 / 1,989 W` | `77 °C` | `3,053 / 3,082 MHz` |
| **`C=8`** | **`1,574.4`** | `194 / 0` | `99.67%` | `1,844 / 1,957 W` | `73 °C` | `3,072 / 3,105 MHz` |
| **`C=4`** | **`1,235.8`** | `133 / 0` | `99.90%` | `1,864 / 1,920 W` | `71 °C` | `3,076 / 3,105 MHz` |
| **`C=1`** | **`595.2`** | `72 / 0` | `100.00%` | `1,745 / 1,820 W` | `71 °C` | `3,075 / 3,097 MHz` |

---

## 3. Aider Polyglot (`4 × 225 = 900` Tasks Single-Batch)

Four full passes of unmodified [Aider Polyglot](https://github.com/Aider-AI/polyglot-benchmark) (`900` tasks simultaneously, `325 W/card`, `0` server errors):

| Release (`4× RTX PRO 6000 @ 325 W`) | Tasks | `pass@1` | `pass@2` | Wall Time | TTFT p50 / p95 / p99 | Server Errors |
|---|---:|---:|---:|---|---:|---:|
| **Ember `v0.3.0` RC** *(Host-NUMA KV off)* | **`900 / 900`** | `50.3%` (`453/900`) | **`90.1%`** (`811/900`) | **`38.2 min`** (`899/900` in `35.4 min`, vs `39.9 min` baseline DP4-EP4) | `3.99 / 18.6 / 20.2 s` | **`0`** |
| **Ember `v0.4.0`** *(`--ep-shadow auto`, 900 lanes)* | **`900 / 900`** | **`51.7%`** (`465/900`) | **`89.6%`** (`806/900`) | Quality verified across all 900 tasks | — | — |

---

## 4. 11.5-Hour Live 240-Agent Stress Run

Ember `v0.4.0` served **240 live concurrent containerized coding agents** (+ 12 synthesis/scout agents + 1 isolated silicon-qualification cell = `253` sessions) continuously for **11 hours 31 minutes** working on Ember's own codebase (opening `1,458` PRs across kernels, export recipes, and runtime; `57` passing isolated RTX 5090 silicon checks):

- **Completed Totals (`0` Server Faults, `0` Broken-Off Answers, `0` VMM Failures):** `198,584` completed requests (`198,070` in the `41,464 s` pre-drain request log; `196,600` Prometheus counter Δ; `1` client HTTP `404` on an expired 120 s continuation TTL, auto-recovered), `26.79B` prompt tokens (`26.29B` cached = `98.1%`), `499.9M` uncached prefill tokens, `175.0M` output tokens, averaging **`4,223 tok/s` output + `12,057 tok/s` uncached prefill simultaneously** (`0.50 s` p50 / `2.14 s` p95 / `5.18 s` p99 TTFT; `22.6 tok/s` p50 per-request decode; `100.0%` Engram locked at `183.11 GiB`).
- **Two-Tier VMM & Shadow EPLB:** `52.79M` KV page migrations (`28.88M` demoted + `23.91M` promoted = `5.47 TiB` / `6.01 TB`, `0` failures, mean stall flat at `12.6 ms/step` across all 24 30-min windows) and `223,614` live Shadow EPLB swaps (`18.10%` remote deflected, `9.73%` PCIe wire sends cut, `0` faults).

**Measured 4-Point Live Power-Cap Curve (240 Live Agents, 230k Context Cap, `0` Queue):**

| Power Cap / Card | Window Duration | Live Decode (tok/s) | Live Prefill (tok/s) | Req/s | Stall / Step | Avg Fleet GPU Power | Max GPU Temp |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`325 W`** | `207.7 min` | **`4,216`** | **`10,023`** | `4.37/s` | `12.6 ms` | `1,279 W` | `63 °C` |
| **`375 W`** | `34.0 min` | **`4,695`** | **`10,579`** | `5.17/s` | `12.0 ms` | `1,456 W` | `70 °C` |
| **`450 W`** | `346.9 min` | **`4,448`** | **`12,886`** | `5.10/s` | `12.6 ms` | `1,637 W` | `68 °C` |
| **`525 W`** | `30.5 min` | **`5,142`** | **`11,585`** | `5.45/s` | `11.7 ms` | `1,779 W` | `75 °C` |

*(At `375 W/card`, the fleet sustains `92%` of `525 W`'s step rate at `71%` of the power cap. Raw CSVs: [`data/v041_benchmark_summary.csv`](./data/v041_benchmark_summary.csv), [`data/v040_live_agent_fleet_30min_spans.csv`](./data/v040_live_agent_fleet_30min_spans.csv), [`data/v040_power_cap_curve.csv`](./data/v040_power_cap_curve.csv), [`data/v040_benchmark_summary.csv`](./data/v040_benchmark_summary.csv).)*

![Ember Mission Control — Mid-Run (5.1h–6.9h) Live Stress Charts](./docs/assets/ember_v040_mission_control_charts.png)

*(Mid-run capture at `6.9 h`: `121,914` requests, `166.10M / 179.50M` live KV tokens [`92.5%`: `36.09M` GDDR7 + `130.01M` Host-NUMA VMM], `49.18M` VMM pages, `133,028` shadow swaps, `99.99%` prefix retention across `240` agents [`100.000%` across `4,370/4,370` audited Rank-0 consecutive turns]; dashboard error counter `2` includes `1` pre-run fault before the soak started.)*

![Ember Mission Control — Live Subsystem Telemetry](./docs/assets/ember_v040_mission_control_tables.png)

---

## 5. Precision Contract, Quality Gates & Limitations

- **Precision Contract:** Decode uses `W4A8_MX` MoE + `MXFP8` EP dispatch/combine (`--ep-dispatch-codec mxfp8 --ep-combine-codec mxfp8`), Narrow TP4 AllReduce and prefill DMA stay lossless `BF16`, prefill MoE uses `W4A4-MX` + `MXFP4` EP dispatch, and experimental `MXFP4` combine / `W4A4` verify / `W4A4` draft knobs remain strictly OFF.
- **Exactness & Quality Gates (`v0.4.1`):** `58/58` (`0` flips) first-token logits parity vs `v0.4.0` (`median 3e-6 / max 1.2e-4`), **`57/58` (`98.3%`)** GSM8K, `35/36` agentic coding, `32/32` wide concurrent tools+JSON, `2/2` vision, **`8/8` (`100%`)** `32k–256k` cold-prefill NIAH.
- **Scope & Limitations:**
  - Targets `4× NVIDIA RTX PRO 6000 Blackwell` (`SM120a`, `PCIe Gen4 ×16`, Workstation P2P `modprobe` options).
  - All same-host measurements carry `+250 MHz` core / `+6000 MHz` NVML memory VF offsets (`325 W/card` default, plus explicitly labeled `600 W/card` warm ladder and `450 W/card` static baselines).
  - Full RAM-resident Engram (`183.11 GiB`) + full `139.7M`-token Host-NUMA VMM requires `>= 512 GiB` host RAM (NVMe `io_uring` Engram offload works on `>= 256 GiB`).
  - Suite 2's recorded development-session trace corpus is private; Suite 1 (`lil-bench`), [`scripts/agent_fleet_bench.py`](./scripts/agent_fleet_bench.py), and Aider Polyglot are 100% public.

---

## 6. Reference Hardware & Driver Settings

- **GPUs:** `4 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`96 GB`, VBIOS `98.02.81.00.07`, `325 W` default cap / `600 W` peak ceiling run, NVML VF offsets `+250 MHz` core / `+6000 MHz` memory [`16,365 MHz` P2 / `17,001 MHz` max mem vs stock `14,001 MHz`; max boost `3,330–3,337 MHz`], ECC off, persistence on).
- **PCIe:** `Gen4 ×16` direct CPU root ports, no switch, no NVLink, all 4 on NUMA node 1, Relaxed Ordering ON, `MaxPayload 256 B`, `MaxReadReq 512 B`, `BAR1 128 GiB`, `12/12` P2P `OK`.
- **Host & Driver:** `2 × AMD EPYC 72F3`, Supermicro `H12DSG-O-CPU` (BIOS `3.3`), `512 GB DDR4-3200`, `2 × 3.84 TB` NVMe RAID 0, NVIDIA `615.71.09` open kernel module (CUDA `13.4`), Ubuntu `24.04.5 LTS`, kernel `7.0.0-38-generic`.
- **Unofficial `/etc/modprobe.d` settings for Workstation Blackwell PCIe P2P + Relaxed Ordering:**
  ```text
  options nvidia NVreg_RegistryDwords="ForceP2P=0x11;RMForceP2PType=1;RMPcieP2PType=2;GrdmaPciTopoCheckOverride=1;EnableResizableBar=1"
  options nvidia NVreg_EnablePCIERelaxedOrderingMode=1
  ```
