# Self-Export Runbook — DeepSeek-V4.1-Flash (Ember `v0.4.1`)

This runbook lets anyone audit the exact export stack and **independently compile the DeepSeek-V4.1-Flash `v0.4.1` dual-catalog package** directly from the official Hugging Face checkpoint (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) on a 4× Blackwell SM120a workstation — without trusting any pre-compiled weights or graphs.

---

## 1. Hardware & Software Prerequisites

- **GPUs:** `4× NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`96 GiB` VRAM each, `sm_120a`, ECC off, persistence mode on). Tested on **`PCIe Gen4 ×16` direct CPU root ports (no PCIe switch, no NVLink, all 4 on NUMA node 1)** at **`325 W`** power cap (and `600 W` peak ceiling ladder) with **NVML VF offsets `+250 MHz` core / `+6000 MHz` memory** (`16,365 MHz` P2 / `17,001 MHz` max mem vs stock `14,001 MHz`; `12/12` P2P read/write `OK`; PCIe Gen5 ×16 / switched hosts work identically and run faster on EP collectives). *(Reference test host: `2× AMD EPYC 72F3`, Supermicro `H12DSG-O-CPU`, `512 GB DDR4-3200`, `2× 3.84 TB Intel NVMe` RAID 0; host also holds two RTX 5090s on NUMA node 0 that took no part in export or benchmarks.)*
- **NVIDIA Driver & PCIe P2P Module Settings:** Tested on NVIDIA **`615.71.09`** open kernel module (CUDA driver `13.4`), Ubuntu `24.04.5 LTS`, kernel `7.0.0-38-generic` (`iommu=pt transparent_hugepage=never`). Direct P2P + PCIe Relaxed Ordering on Workstation Blackwell cards use these unofficial `/etc/modprobe.d` options:
  ```text
  options nvidia NVreg_RegistryDwords="ForceP2P=0x11;RMForceP2PType=1;RMPcieP2PType=2;GrdmaPciTopoCheckOverride=1;EnableResizableBar=1"
  options nvidia NVreg_EnablePCIERelaxedOrderingMode=1
  ```
- **Host RAM:** `>= 256 GiB` when using NVMe Engram disk offload (`io_uring` `O_DIRECT` + SLRU hot-row cache) or VRAM-only KV; **`>= 512 GiB` required** to hold both full RAM-resident Engram (`183.11 GiB`) and full `139.7M`-token Host-NUMA VMM KV (`~115.8 GiB`) simultaneously without disk offload (and recommended for full export). `Swap: 0 B` recommended to prevent page-cache stalls.
- **CLI Tools:** `git`, `python3` (`3.12+`), `jq`, `curl`, Rust toolchain (`1.85+` / `cargo`) for building `ember`.
- **Fast NVMe Disk:** `>= 750 GiB` free (`~550 GiB` peak export footprint: `~513 GiB` signed package + `~18 GiB` kernel/core caches + staging headroom).
- **OS & Toolchain:** Linux `x86_64`, NVIDIA Driver + CUDA `13.2` / `13.4`, Python `3.12` (with `Python.h` development headers), `git`, `uv`, C99 compiler (`gcc`/`clang`), Rust toolchain + `maturin` (to build `flare_heliopause`), OpenSSL headers (`libssl-dev`).
- **PyTorch:** `2.14.1+cu132` (matching the pinned runtime lockfile).

---

## 2. Exact Pinned Public Snapshot Sources (`v0.4.1`)

All three export-stack forks are Apache-2.0-preserving forks of their upstream foundations with our Blackwell SM120a optimizations on top:

| Component | Upstream Foundation | Public Snapshot Repo & Tag | Verified Code Commit |
|---|---|---|---|
| **Ember Runtime** | Original Rust runtime | `https://github.com/ember-inference-engine/ember` (`v0.4.1`) | `v0.4.1` release tag *(source `fc9c62e46c45`; full `325 W`/`600 W` ladders measured at `c94fea150b87`; release tag adds file-scope/raw-cache/continuation/priority fixes, pre-launch prefix abandon & paged-pool Wide rebalance / Narrow guards, legacy `--prefix-cache` CLI removal, redesigned Mission Control with default target-IP hiding, and `0.4.1` version bump, verified via final-binary silicon confirmation)* |
| **SM120a Kernels (`b12x` / FlashInfer fork)** | `local-inference-lab/flashinfer` | `https://github.com/ember-inference-engine/flashinfer` (`v0.4.1`) | `e40c6e0a57cb` |
| **Recipes (`hyperflare-recipes` fork)** | `local-inference-lab/hyperflare-recipes` | `https://github.com/ember-inference-engine/hyperflare-recipes` (`v0.4.1`) | `325fcec59c10` |
| **Exporter Runtime (`hyperflare-inference` fork)** | `NVIDIA/hyperflare-inference` | `https://github.com/ember-inference-engine/hyperflare-inference` (`v0.4.1`) | `cc47c30bb0e6` |
| **Base HF Weights** | Official DeepSeek checkpoint | `deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522` | Hugging Face immutable commit |

---

## 3. Step 1 — Clone the 3 Export Forks & Build an Isolated Venv

Build completely off-card (`CUDA_VISIBLE_DEVICES=""`) so no GPU is occupied during setup:

```bash
export WORK="$HOME/ember-v0.4.1-export"
mkdir -p "$WORK/src" "$WORK/caches" "$WORK/out"
cd "$WORK/src"

git clone --branch v0.4.1 --depth 1 https://github.com/ember-inference-engine/hyperflare-inference.git runtime
git clone --branch v0.4.1 --depth 1 https://github.com/ember-inference-engine/flashinfer.git flashinfer
git clone --branch v0.4.1 --depth 1 https://github.com/ember-inference-engine/hyperflare-recipes.git recipes
git clone --branch v0.4.1 --depth 1 https://github.com/ember-inference-engine/ember.git ember

# 1. Create Python 3.12 export venv from runtime's uv.lock
export VENV="$WORK/venv-export"
CUDA_VISIBLE_DEVICES="" uv venv --python 3.12 "$VENV"
CUDA_VISIBLE_DEVICES="" UV_PROJECT_ENVIRONMENT="$VENV" \
  uv sync --directory "$WORK/src/runtime" --frozen --no-install-project

# 2. Install pinned ignition runtime + native flare_heliopause extension (maturin)
CUDA_VISIBLE_DEVICES="" uv pip install --python "$VENV/bin/python" --no-deps -e "$WORK/src/runtime"
CUDA_VISIBLE_DEVICES="" uv pip install --python "$VENV/bin/python" --no-deps --reinstall "$WORK/src/runtime/heliopause"

# 3. Install pinned FlashInfer (+ b12x SM120a kernels) and hyperflare-recipes
git -C "$WORK/src/flashinfer" submodule update --init --recursive
CUDA_VISIBLE_DEVICES="" uv pip install --python "$VENV/bin/python" --no-deps --no-build-isolation "$WORK/src/flashinfer"
CUDA_VISIBLE_DEVICES="" uv pip install --python "$VENV/bin/python" --no-deps -e "$WORK/src/recipes"

# 4. Build the Ember Rust binary (for post-export inspection and serving)
cargo build --manifest-path "$WORK/src/ember/Cargo.toml" --release --features cuda
```

Verify the venv cleanly imports all 4 pinned components before touching any GPU:

```bash
CUDA_VISIBLE_DEVICES="" "$VENV/bin/python" -c "
import torch, triton, flashinfer, b12x, ignition, flare_heliopause, hyperflare_recipes
print('torch:', torch.__version__)
print('b12x:', b12x.__file__)
print('recipes:', hyperflare_recipes.__file__)
print('ignition:', ignition.__file__)
"
CUDA_VISIBLE_DEVICES="" "$VENV/bin/ignition" export deepseek-v4.1-flash --help >/dev/null && echo "CLI OK"
```

---

## 4. Step 2 — Configure Export Caches & Local Publisher Trust Root

Ember cryptographically verifies every package against the operator's `--publisher` trust root (`publisher.json`). When self-exporting, `ignition` signs the package with your local development publisher keypair (auto-generated on first export under `~/.config/flare/development-publisher.json`, or point `--publisher` at that file when serving with `ember serve`):

```bash
export HUB_CACHE="${HF_HOME:-$HOME/.cache/huggingface}/hub"
export KERNEL_CACHE="$WORK/caches/kernel-cache"
export CORE_CACHE="$WORK/caches/core-cache"
export STAGING="$WORK/caches/staging"
export PREFIX_CACHE="$WORK/caches/prefix-cache"
mkdir -p "$HUB_CACHE" "$KERNEL_CACHE" "$CORE_CACHE" "$STAGING" "$PREFIX_CACHE"

cat > "$WORK/flare-v0.4.1.toml" <<EOF
[preparation]
autotune_effort = "default"

[paths]
hub_cache = "$HUB_CACHE"
kernel_cache = "$KERNEL_CACHE"
core_cache = "$CORE_CACHE"
export_staging = "$STAGING"
prefix_cache = "$PREFIX_CACHE"
EOF
```

---

## 5. Step 3 — Run the Exact `v0.4.1` Export

### Transparent Precision & Elastic Shadow Contract (`k4`)

Every precision choice below is deliberate, verified on SM120a silicon, and documented transparently:

| Subsystem | Setting | Notes |
|---|---|---|
| **MoE Weights / Decode** | Native checkpoint (`NVFP4`/`W4A8_MX`) | Unmodified official weights + SM120a Phase-1 M64 decode tuning |
| **MLA Attention Compute** | `bf16` (`--mla-compute-mode bf16`) | Full BF16 attention |
| **EP Dispatch Codec** | `mxfp8` (`--ep-dispatch-codec mxfp8`) | Proven decode EP dispatch |
| **EP Combine Codec** | `mxfp8` (`--ep-combine-codec mxfp8`) | Proven decode EP combine |
| **Prefill MoE** | `W4A4-MX` (`--prefill-w4a4-mx`) | Proven ~2× prefill speedup |
| **Prefill EP Dispatch Codec** | `mxfp4` (`--prefill-ep-dispatch-codec mxfp4`) | Proven PCIe Gen4 prefill dispatch |
| **Prefill DMA Codec** | `bf16` (`--prefill-dma-codec bf16`) | Uncompressed BF16 DMA |
| **Experimental Precision Knobs** | **OFF** | No `--dp-ep-verify-w4a4-mx`, no `--draft-w4a4-mx`, no `--ep-combine-codec mxfp4`, no `--prefill-dma-codec mxfp8/mxfp4`, no `--dp-ep-verify-tbo` |
| **Elastic Shadow EPLB** | **`k4` preset** (`--ep-shadow-experts 14 --ep-shadow-layer-experts k4`) | `160` slots/rank across `34/40` active MoE layers (`0` slots on `[30,31,33,35,38,39]`), `router_correction_bias`, signed CSF shadow record capacities |

### Exact Export Command

*(Ensure all 4 GPUs are idle and optionally set your target power cap, e.g. `sudo nvidia-smi -pl 325`.)*

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export B12X_PREFILL_LIVE_TOKENS_GATING=1
export XDG_CACHE_HOME="$WORK/caches/xdg-cache"
mkdir -p "$XDG_CACHE_HOME"

"$VENV/bin/ignition" export \
  "deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522" \
  --gpus 0-3 \
  --config "$WORK/flare-v0.4.1.toml" \
  --compile-workers 12 \
  --verbose \
  --dp-ep \
  --max-concurrency-per-rank 256 \
  --dp-ep-narrow-max-fleet-concurrency 32 \
  --speculative-schedule split \
  --mtp-draft-tokens 5 \
  --split-speculative-drafts 5 \
  --sa-extension-depth 10 \
  --speculative-token-capacity 1536 \
  --speculative-graph-budget 64 \
  --packed-grammar-mask \
  --ep-dispatch-codec mxfp8 \
  --ep-combine-codec mxfp8 \
  --prefill-ep-dispatch-codec mxfp4 \
  --prefill-dma-codec bf16 \
  --ep-expert-layout interleaved \
  --ep-hetero-recv-tokens 8192 \
  --mla-compute-mode bf16 \
  --packed-prefill \
  --wide-packed-prefill \
  --full-4k-packed-prefill \
  --prefill-w4a4-mx \
  --prefill-chunk-size 4096 \
  --dp-ep-prefill-tbo \
  --dp-ep-coexec-prefill \
  --dp-ep-cp-prefill \
  --dp-ep-cp-sharded-kv-decode \
  --interleaved-kv-pages \
  --ep-shadow-experts 14 \
  --ep-shadow-layer-experts k4 \
  2>&1 | tee "$WORK/out/export.log"
```

### What to Expect (Timing & Stages)
- **P1–P4 (Load weights & construct 285-graph dual catalog):** `~2–3 min` (`Construct graph catalog 285/285`: `107.8 s`; `~83.9 GiB/rank` mapped device allocations on `95.59 GiB` usable GDDR7 → `~11.67 GiB/rank` free for hot GDDR7 KV + runtime pools).
- **P5 (Prepare & autotune `3,680` SM120a kernel obligations):**
  - **Warm kernel cache (re-export / iteration):** **`16m47s`** (`1,006.6 s`, `3,680/3,680` ready, **`0` GPU re-measurements**, `1,826` cached, `13,869` restored, `96` compilations) — enabled by zero-regret `-58.4%` `comm.pcie` candidate pruning in `v0.4.1`.
  - **Cold kernel cache (first-ever export):** `~3–4 hours` (down substantially from `~6 hours` in `v0.4.0` thanks to `-58.4%` `comm.pcie` candidate pruning).
- **P6–P9 (Compile 64 forwards, load/warm 255 forwards, capture 285 graphs, pack & sign `model.safetensors`):** **`~53 min`** (`Compile 64/64`: `20m43s`, `Load/warm 255/255`: `23m32s`, `Export native core`: `8m02s`).
- **Total verified warm-cache wall time:** **`1h23m32s`** (`5,012.1 s`, down from `v0.4.0`'s `7h15m18s` cold-cache export; first-ever cold-cache export is `~3–4 h`).
- At completion, note the final line: `Exported cache entry: <ENTRY_DIR>`.

---

## 6. Step 4 — Verify & Serve Your Self-Exported Package

```bash
export ENTRY="$(grep -a 'Exported cache entry: ' "$WORK/out/export.log" | tail -1 | sed 's/^.*Exported cache entry: //')"
export PACKAGE="$WORK/package-v0.4.1"
export EMBER="$WORK/src/ember/target/release/ember"

# 1. Hardlink into a clean package directory alongside your local publisher trust root
mkdir -p "$PACKAGE"
cp -al "$ENTRY"/. "$PACKAGE"/
cp "$HOME/.config/flare/development-publisher.json" "$PACKAGE/publisher.json"

# 2. Structural inspection (285 graphs, packed grammar mask, narrow + wide dual catalog)
"$EMBER" inspect --json "$PACKAGE/model.safetensors" > "$WORK/out/inspect.json"
jq '{graphs: .directory.graphs, packed_tool_mask: .execution.packed_tool_mask, narrow_graphs: (.narrow_catalog | length)}' "$WORK/out/inspect.json"

# 3. Zero unmapped reservation args audit (CPU-only)
CUDA_VISIBLE_DEVICES="" python3 "$WORK/src/ember/tools/export-kit/unmapped_args_gate.py" "$PACKAGE"

# 4. Complete export package structure & manifest audit (CPU-only)
CUDA_VISIBLE_DEVICES="" "$VENV/bin/python" "$WORK/src/recipes/scripts/deepseek41_export_package_gate.py" --check-companions --check-external-bodies "$PACKAGE"

# 5. Elastic shadow k4 + signed CSF manifest audit (CPU-only)
CUDA_VISIBLE_DEVICES="" "$VENV/bin/python" "$WORK/src/recipes/scripts/deepseek41_shadow_manifest_audit.py" --num-layers 40 --csf "$PACKAGE/model.safetensors"

# 6. Verify cryptographic seal against your local publisher key
"$EMBER" seal --publisher "$PACKAGE/publisher.json" "$PACKAGE/model.safetensors"

# 7. Serve with Ember (256 slots/rank × 4 ranks = C=1024 fleet, live Elastic k4 Shadow EPLB)!
"$EMBER" serve "$PACKAGE/model.safetensors" \
  --publisher "$PACKAGE/publisher.json" \
  --gpus 0,1,2,3 \
  --max-batch 256 --max-queue 1024 \
  --ep-shadow auto \
  --bind 127.0.0.1 --port 8080
```

> **Note on Reproducibility & Signing Keys:** This runbook generates a **local operator signing key** (`publisher.json`). It reproduces functionally identical compiled graphs and weights directly from DeepSeek's checkpoint, signed under *your* key (so its manifest signature and `model.safetensors` SHA-256 will differ from our production-signed Hugging Face release key).

---

## 7. Reference `v0.4.1` Qualification Receipts (`4× RTX PRO 6000 PCIe Gen4`)

*(All benchmarks run with NVML VF offsets `+250 MHz` core / `+6000 MHz` memory [`16,365 MHz` P2 / `17,001 MHz` max mem vs stock `14,001 MHz`], `--ep-shadow auto`, `0` server faults.)*

- **Reference Production-Signed `model.safetensors` SHA-256:** `7c086be294ed5e5642b13be9b474065c085e85ac2eca53e846da557acf643b44` (`185` files, `512.853 GiB` logical / `1.963 GiB` Xet delta vs `v0.4.0` [`99.62%` dedup], `package_id` `db48b824fe27f426082aa571fe5ef22e571771261cb7fe106432004634209a59`, `key_fingerprint` `ef21a9002418d9d8768963ff02e3a7b061dd05a6b22a43104cd975784568f7f6`, MIT-licensed model weights)
- **Mapped Device VRAM & Fleet KV Accounting:** `~83.9 GiB/rank` total mapped package VRAM (weights + 285 captured CUDA graphs + activations + runtime buffers, not weights-only) → **`314,810` hot GDDR7 KV pages (`40.3M` tokens) + `1,091,358` Host-NUMA VMM pages (`139.7M` tokens) = `1,406,168` total fleet pages (`180.0M` live Two-Tier KV tokens)**; `183.11 GiB` mapped host Engram tables (`196.6 GB`).
- **Export Wall-Clock:** **`1h23m32s`** (`5,012.1 s`, `rc=0`: Construct `285/285` `107.8 s`, P5 **`1,006.6 s` / `16m47s`** [`3,680/3,680` ready, **`0` measured**, `1,826` cached, `13,869` restored], Compile `64/64` `1,243.4 s`, Load/warm `255/255` `1,412.2 s`, `11,668` functions / `6,746` modules / `314.6 MB` graphs, Export `481.5 s`).
- **Static Package Gates:** `ember inspect` PASS (`285` graphs, `4` ranks); `unmapped_args_gate.py` PASS (`4` ranks / `1,140` graphs, `0` unmapped); `deepseek41_export_package_gate.py --check-companions --check-external-bodies` PASS (`184` companion files + `model.safetensors` = `185` files, `512.853 GiB` / `550.67 GB`, `0` unaccounted payload bytes); `deepseek41_shadow_manifest_audit.py --num-layers 40 --csf` PASS (`34` active layers, `shadow_experts: 14`); `ember seal` **VERIFIED** (`6` signed bodies, `4` ranks).
- **Correctness & Quality Gates (`0` faults):**
  - **58-Item First-Token Logits Parity vs `v0.4.0`:** **`58/58` (`0` flips)**, `top1` logprob median **`3e-6`** / p95 `5.5e-5` / max **`1.2e-4`**
  - **STABLE-64 GSM8K:** **`57/58` (`98.3%`)**
  - **36-Item Agentic Coding Gate (`--greedy`):** **`35/36`** (`code_edit 12/12`, `multi_turn 10/10`, `tool_call 13/14`) in `6.02 s`
  - **32-Way Wide-Batch Concurrent Tools + JSON:** **`32/32` (`100%`)** (`tool=16/16`, `json_schema=16/16`)
  - **Vision Smoke (`640×640` RGB PNG):** **`2/2`** (`0.25 s` each) · **Long-Context Cold Prefill + NIAH (`32k–256k`):** **`8/8` (`100%`)** (`256k` cold prefill `49.3–49.7k tok/s`, `5.09 s` TTFT, `403–419 tok/s` decode)
- **Unmodified Public `lil-bench` (`1.7.1`, `325 W/card`, `0` failures):**
  - Cold Prefill: `32k` **`43,208 tok/s`** · `128k` **`49,329 tok/s`** (NIAH `128k–256k` `49.3–49.8k tok/s`)
  - Decode (`0 / 64k / 128k` ctx): `C=1` **`366.8 / 343.6 / 315.5`** · `C=8` **`1,254 / 1,220 / 1,224`** · `C=16` **`1,762 / 1,701 / 1,718`** · **`C=32` `2,330 / 2,250 / 2,247 tok/s`**
  - Pure-Decode Peak (`llm_decode_bench.py 0.8.0`, `ctx=0`, `325 W/card`): `C=1` `365.4` · `C=32` `2,241.9` · `C=128` `5,441.8` · `C=256` `7,875.0` · **`C=512` `10,777.1`** (`+1.0%` vs `v0.4.0`) · **`C=1024` `13,395.3 tok/s`**
- **Full 10-Rung Real Multi-Turn Coding Agent Ladder (`--traces real --strict`, Two-Tier KV `180.0M` + `--ep-shadow auto`, `0` failed turns):**
  - **`325 W/card`:** `C=1` **`582.5`** · `C=4` `1,170.7` · `C=8` `1,471.9` · `C=16` **`1,974.7`** *(new `325 W` record)* · `C=32` `2,766.7` · `C=64` `4,392.2` · `C=128` `6,844.6` · `C=256` `9,606.9` · `C=512` `11,993.8` · **`C=1024` `14,670.7 tok/s`** warm (`14,395.7` Pass 1)
  - **`600 W/card` (warm ladder, `12,540` turns, `0` failed):** `C=1` **`595.2`** · `C=4` `1,235.8` · `C=8` `1,574.4` · `C=16` `2,127.8` · `C=32` **`3,245.0`** · `C=64` **`5,313.0`** · `C=128` **`8,272.7`** · `C=256` **`11,968.7`** · `C=512` **`16,098.5`** · **`C=1024` `18,554.6 tok/s`** (`1,920/2,258 W` fleet GPU power, `72 °C` max)

---

## 8. Community & Support

- **Discord (`ember-inference-engine`):** https://discord.gg/ebasbwX28
- **GitHub:** https://github.com/ember-inference-engine/ember
- **Hugging Face:** https://huggingface.co/ember-inference-engine
