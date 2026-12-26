# Ember `v0.4.1` Release Notes

### Title
`Ember v0.4.1 — 14.7k tok/s @ 325W / 18.6k @ 600W, 1h23m Open Self-Export, Live NVML Telemetry & Redesigned Mission Control`

### Body

**Ember `v0.4.1`** is a bundled runtime, package, observability, and open self-export upgrade for **DeepSeek-V4.1-Flash** on `4× NVIDIA RTX PRO 6000 Blackwell` (`PCIe Gen4 ×16`, no NVLink, no PCIe switch). It ships as a single ~16 MB Apache-2.0 Rust binary (`libcuda.so.1` only — zero Python, PyTorch, or NCCL at serve time) paired with a refreshed **285-graph** dual-catalog package (`v0.4.1` runtime also remains backward-compatible with `v0.4.0` packages; Hugging Face Xet deduplication gives **`99.62%` chunk reuse — only `1.96 GiB` changed across the `512.85 GiB` package**).

*(All measurements taken on `4× RTX PRO 6000 Workstation`, `PCIe Gen4 ×16` direct CPU root ports, NVML VF offsets `+250 MHz` core / `+6000 MHz` memory [`16,365 MHz` P2 / `17,001 MHz` max mem vs stock `14,001 MHz`], `--ep-shadow auto`, `0` server faults. Full `325 W` & `600 W` tables, hardware/modprobe settings, and raw CSV receipts are in [`BENCHMARKS.md`](./BENCHMARKS.md).)*

#### What's New in `v0.4.1`
1. **Faster Wide-Concurrency Runtime & `285`-Graph Package:**
   - **Real multi-turn coding ladder (`325 W/card`, `0` failed turns):** **`14,670.7 tok/s`** warm at `C=1024` (`14,395.7` Pass 1), **`11,993.8`** at `C=512` (`10,777.1` pure decode, `+1.0%` vs `v0.4.0`), **`9,606.9`** at `C=256`, **`6,844.6`** at `C=128`, and **`1,974.7`** at `C=16` (new `325 W` record).
   - **Unthrottled `600 W/card` warm ladder (`12,540` turns, `0` failed):** scales to **`18,554.6 tok/s`** at `C=1024`, **`16,098.5`** at `C=512`, **`11,968.7`** at `C=256`, **`8,272.7`** at `C=128`, and **`5,313.0`** at `C=64`.
   - **Errored-lane isolation, paged-pool hardening & kernel tuning:** Per-lane error isolation and sub-reason encoding in packed speculation/sampling so an isolated lane fault never suppresses a full wave, fail-closed paged-`PagePool` guards on live Wide lane rebalancing and Narrow mirroring (preventing legacy non-pooled page-table truncation/aliasing), pre-launch prefix abandon preserving warm cached prefixes on retryable admission refusals, SM120a W4A8 Phase-1 M64 decode tuning, and zero-copy host/proxy fast paths (homogeneous QoS FIFO fast path, zero-alloc continuation deltas, raw-cache reader fast-exits, session-cache pinned-overflow LRU hardening, priority-preserving DSA prefetch).
2. **Fast Open SM120a Self-Export (`7h15m` cold → `1h23m32s` warm-cache):**
   - Zero-regret `-58.4%` `comm.pcie` candidate pruning cut warm P5 tuning down to **`16m47s`** (`3,680/3,680` obligations ready, **`0` GPU re-measurements**) and first-ever cold P5 to `~3–4 h`, bringing a complete end-to-end warm-cache 285-graph export + fail-closed post-pack audit down to **`1h23m32s`**, alongside `PreparedWeightCatalog` / `ignition rebuild` plumbing for fast weight-reuse rebuilds.
3. **Live Native NVML GPU Telemetry (`/metrics`):**
   - Exposes per-rank GPU power draw, board power cap, SM/memory clocks, temperature, utilization, VRAM, and live NVML VF offsets (`+250 / +6000 MHz`) directly from `/metrics` with zero `nvidia-smi` subprocess polling.
4. **Redesigned Ember Mission Control (`tools/observability/ember_live.py`):**
   - Single-file zero-dependency live dashboard redesigned as a tribute to the late **Gérald Genta (1931–2011)** and his timeless ultra-thin octagonal engineering aesthetic: obsidian canvas, brushed-titanium `1px` octagonal-chamfered monobloc KPI deck, *Petite Tapisserie* chart wells with hover crosshair readouts, multi-hour `1m`–`24h` window selector, an inline SVG analog telemetry chronometer tracking live decode velocity + split-seconds peak, GPU power envelope, prefix-cache warmth, and coaxial two-tier KV fill (VRAM jade + Host-NUMA chalcedony), and raw `--target` URL/IP hiding by default (`--display-target` for safe labels, `--show-target` opt-in).

   ![Ember v0.4.1 Mission Control — live 240-agent DeepSeek-V4.1-Flash soak](https://raw.githubusercontent.com/ember-inference-engine/ember/v0.4.1/docs/assets/ember_v041_mission_control.png)

   *Live 240-agent `v0.4.1` soak in Ember Mission Control: `7,149 tok/s` decode (`31.9 tok/s/lane`, `224` active lanes), `97.2%` cached, `63.0 / 179.8M` Two-Tier KV tokens (`VRAM 94.0%` + `Host-NUMA VMM 17.9%`), `17.7%` live Shadow EPLB deflection, `0 / 0` errors/rejects across `14,274` requests (`63 °C` max; 1h rolling charts span 46 min at `325 W/card` + 14 min at `375 W/card`, `+250 / +6000 MHz` NVML VF offsets).*

5. **DeepSeek-Focused Cleanup:**
   - Removed legacy non-DeepSeek chat renderers, retired image preprocessors (`-2,268` net lines), and the legacy `--prefix-cache` CLI switch (the paged block-chain session cache is always on for non-deterministic boots), cleaned CLI `--help` / `README` branding, and bumped workspace crate versions cleanly to `0.4.1`.

#### Verification & Quality Gates (`v0.4.1` Package + Runtime, `0` Faults)
- **STABLE-64 first-token logits parity vs `v0.4.0`:** **`58/58` exact (`0` flips)**, median `3e-6` / max `1.2e-4`
- **GSM8K STABLE-64:** **`57/58` (`98.3%`)** · **Agentic Coding Gate (`36`):** **`35/36`** (`6.02 s`) · **32-Way Wide Tools + JSON:** **`32/32`**
- **Vision Smoke (`640×640` RGB):** **`2/2`** (`0.25 s` each) · **Long-Context Cold Prefill + NIAH (`32k–256k`):** **`8/8` (`100%`)** (`256k` cold prefill `49.3–49.7k tok/s`, `5.09 s` TTFT, `403–419 tok/s` decode)
- **Post-pack integrity:** `ember inspect` (`285` graphs), `unmapped_args_gate` (`1,140` rank-graphs, `0` unmapped), `export_package_gate` (`184` companion files + `model.safetensors` = `185` files, `512.853 GiB`, `0` unaccounted bytes), `shadow_manifest_audit --csf` (`34` active layers), `ember seal` **VERIFIED**.

#### Install & Links
- **Standalone Linux x86-64 binary:** `ember-v0.4.1-linux-x86_64.tar.gz` + `SHA256SUMS` (Docker: `ghcr.io/ember-inference-engine/ember:v0.4.1`)
- **Signed Package (Xet delta-friendly update):** [`huggingface.co/ember-inference-engine`](https://huggingface.co/ember-inference-engine) *(backward-compatible with `v0.4.0` packages)*
- **Full Benchmarks & Self-Export Runbook:** [`BENCHMARKS.md`](./BENCHMARKS.md) · [`SELF_EXPORT_RUNBOOK.md`](./SELF_EXPORT_RUNBOOK.md) · Discord (`https://discord.gg/ebasbwX28`)
