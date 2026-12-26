<img src="docs/assets/ember-banner.webp" width="100%" alt="Ember: sleek titanium spacecraft with jade inlays and dual ember thrusters gliding over a night coastline">

# Ember

**Ember** is a standalone Apache-2.0 Rust/CUDA inference engine for **DeepSeek-V4.1-Flash** on `4× NVIDIA RTX PRO 6000 Blackwell` (`PCIe Gen4 ×16`, no NVLink, no PCIe switch). It ships as a single ~16 MB Linux binary (~48 MB container) linking only `libcuda.so.1` — zero Python, PyTorch, or NCCL at serve time.

![Ember v0.4.1 Dual-Catalog Pareto Curve](./docs/assets/ember_v041_pareto_hero.svg)

## Architecture

- **Dual-Catalog Parallelism (`TP4 ↔ DP4-EP4 + CP4`):** DeepSeek-V4.1-Flash's single-head MLA KV pages (`113,920 B/page`) are layout-identical across TP4, DP4-EP4, and CP4. One signed 285-graph package runs Narrow TP4 at low concurrency (`0.00 ms` / `0 B` widen, `0.42–2.79 ms` consolidate over PCIe P2P) and Wide DP4-EP4 + CP4 up to `C=1024` while sharing all 96 routed experts/rank (`67.2 GiB/rank`) zero-copy.
- **Two-Tier Live KV (`180.0M` Tokens):** Pairs `40.3M` disjoint GDDR7 tokens across 4 ranks (`314,810` pages) with `139.7M` pinned Host-NUMA CUDA VMM tokens (`1,091,358` pages), keeping compact DSA index planes resident in GDDR7.
- **Overlapped Prefill & Decode (`HeteroMain`):** Slices long prefills (`<= 4096`-token strips) into lockstep co-execution alongside sibling-rank decode waves.
- **Live Elastic `k4` Shadow EPLB (`--ep-shadow auto`):** Non-uniform per-layer compressed-scale shadow expert replicas (`640` fleet slots across `34` active MoE layers, `0` on `6` cold late layers) perform rollback-safe PCIe P2P swaps between waves, deflecting `15.9%–23.9%` of remote expert calls with zero faults.
- **Exact Causal `SA-16` Speculation & Native Observability:** Combines neural DSpark drafting with a filtration-measurable width-16 suffix-automaton verifier (`T >= 0`, zero bias), fail-closed CUDA-graph boot attestation, live NVML GPU power/clock/VF `/metrics`, and zero-dependency **Ember Mission Control** (`tools/observability/ember_live.py`).

## At a Glance (`v0.4.1`)

All measurements below were taken on `4× NVIDIA RTX PRO 6000 Workstation` (`PCIe Gen4 ×16` direct CPU root ports, no NVLink, no PCIe switch, NVML VF offsets `+250 MHz` core / `+6000 MHz` memory). See [`BENCHMARKS.md`](./BENCHMARKS.md) for full `325 W` and `600 W` tables, precision contracts, hardware/modprobe settings, limitations, and raw CSV telemetry.

- **Multi-turn coding (`C=1 → C=1024`, `0` failed turns):**
  - **`325 W/card`:** `582.5 tok/s` (`C=1`) · `1,974.7` (`C=16`) · `6,844.6` (`C=128`) · `9,606.9` (`C=256`) · `11,993.8` (`C=512`) · **`14,670.7 tok/s`** warm at `C=1024` (`14,395.7` Pass 1).
  - **`600 W/card` (warm ladder, `12,540` turns):** `595.2` (`C=1`) · `5,313.0` (`C=64`) · `8,272.7` (`C=128`) · `11,968.7` (`C=256`) · `16,098.5` (`C=512`) · **`18,554.6 tok/s`** at `C=1024`.
- **Public `lil-bench` (`1.7.1`, `325 W/card`):** `C=1` `366.8` (`343.6` at `64k`, `315.5` at `128k`) · `C=32` `2,330` (`2,247` at `128k`) · `128k` cold prefill `49,329 tok/s` (`256k` NIAH `49.3k–49.7k`, `5.09 s` TTFT) · pure decode `10,777.1` (`C=512`) / `13,395.3` (`C=1024`).
- **Aider Polyglot & 11.5-hour live soak (`240` agents):** `900/900` single-batch Aider (`51.7% pass@1` / `89.6% pass@2`); 11.5 h continuous 240-agent soak (`198,584` requests, `26.79B` prompt tokens at `98.1%` cached, `4,223` decode + `12,057` prefill simultaneously, `52.79M` VMM migrations, `223,614` shadow swaps, `0` faults).
- **Exactness & Self-Export:** `58/58` (`0` flips) first-token logits parity (`median 3e-6 / max 1.2e-4`), **`57/58` (`98.3%`)** GSM8K, `35/36` agentic, `32/32` wide tools+JSON, `2/2` vision, **`8/8` (`100%`)** `32k–256k` NIAH; **`1h23m32s`** warm-cache open SM120a self-export (`16m47s` warm P5).

### Ember Mission Control (`v0.4.1` Live 240-Agent Soak)

![Ember v0.4.1 Mission Control — live 240-agent DeepSeek-V4.1-Flash soak](./docs/assets/ember_v041_mission_control.png)

*Zero-dependency live telemetry dashboard (`tools/observability/ember_live.py`), designed as a tribute to the late Gérald Genta (1931–2011) and his timeless ultra-thin octagonal engineering aesthetic. Captured during a live 240-agent `v0.4.1` soak: `7,149 tok/s` decode (`31.9 tok/s/lane` across `224` active lanes), `97.2%` prefix cache hit, `63.0 / 179.8M` live Two-Tier KV tokens (`VRAM 94.0%` + `Host-NUMA VMM 17.9%`), `17.7%` live Shadow EPLB remote deflection, `0 / 0` errors/rejects across `14,274` requests (`63 °C` max; 1h rolling charts span 46 min at `325 W/card` + 14 min after raising the cap to `375 W/card`, `+250 / +6000 MHz` NVML VF offsets).*

## Quickstart

```bash
curl -fsSLO https://github.com/ember-inference-engine/ember/releases/download/v0.4.1/ember-v0.4.1-linux-x86_64.tar.gz
curl -fsSLO https://github.com/ember-inference-engine/ember/releases/download/v0.4.1/SHA256SUMS
sha256sum -c SHA256SUMS && tar -xzf ember-v0.4.1-linux-x86_64.tar.gz && cd ember-v0.4.1-linux-x86_64

./ember serve /path/to/model.safetensors \
  --publisher /path/to/publisher.json \
  --gpus 0,1,2,3 --max-batch 256 --max-queue 1024 \
  --ep-shadow auto --bind 0.0.0.0 --port 8080
```

## Documentation & Artifacts

- **Benchmarks, Telemetry & Hardware Specs:** [`BENCHMARKS.md`](./BENCHMARKS.md) · [`BENCHMARK_COMMANDS.md`](./BENCHMARK_COMMANDS.md) · [`scripts/agent_fleet_bench.py`](./scripts/agent_fleet_bench.py) · [`data/`](./data/)
- **Self-Export & Model Package:** [`SELF_EXPORT_RUNBOOK.md`](./SELF_EXPORT_RUNBOOK.md) · [`HUGGINGFACE_MODEL_CARD.md`](./HUGGINGFACE_MODEL_CARD.md) · [Hugging Face](https://huggingface.co/ember-inference-engine)
- **Release Notes & Technical Report:** [`RELEASE_NOTES_v0.4.1.md`](./RELEASE_NOTES_v0.4.1.md) · [`paper/dual_catalog_dp4_ep4_v040.pdf`](./paper/dual_catalog_dp4_ep4_v040.pdf) · Zenodo (`DOI: 10.5281/zenodo.25412470`)
- **Licensing & Community:** [`LICENSE`](./LICENSE) (Apache-2.0) · [`NOTICE`](./NOTICE) · [Discord](https://discord.gg/ebasbwX28)
