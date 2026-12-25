# Self-Export Runbook — DeepSeek-V4.1-Flash (Ember `v0.4.0`)

This runbook lets anyone audit the exact export stack and **independently compile the DeepSeek-V4.1-Flash `v0.4.0` Flare package** directly from the official Hugging Face checkpoint (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) on a 4× Blackwell SM120a workstation — without trusting any pre-compiled weights or graphs.

---

## 1. Hardware & Software Prerequisites

- **GPUs:** `4× NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`96 GiB` VRAM each, `sm_120a`, ECC off, persistence mode on). Tested on **`PCIe Gen4 ×16` direct CPU root ports (no PCIe switch, no NVLink, all 4 on NUMA node 1)** at **`325 W`** power cap with **NVML VF offsets `+250 MHz` core / `+6000 MHz` memory** (`16,365 MHz` P2 / `17,001 MHz` max mem vs stock `14,001 MHz`; `12/12` P2P read/write `OK`; PCIe Gen5 ×16 / switched hosts work identically and run faster on EP collectives). *(Reference test host: `2× AMD EPYC 72F3`, Supermicro `H12DSG-O-CPU`, `512 GB DDR4-3200`, `2× 3.84 TB Intel NVMe` RAID 0; host also holds two RTX 5090s on NUMA node 0 that took no part in export or benchmarks.)*
- **NVIDIA Driver & PCIe P2P Module Settings:** Tested on NVIDIA **`615.71.09`** open kernel module (CUDA driver `13.4`), Ubuntu `24.04.5 LTS`, kernel `7.0.0-38-generic` (`iommu=pt transparent_hugepage=never`). Direct P2P + PCIe Relaxed Ordering on Workstation Blackwell cards use these unofficial `/etc/modprobe.d` options:
  ```text
  options nvidia NVreg_RegistryDwords="ForceP2P=0x11;RMForceP2PType=1;RMPcieP2PType=2;GrdmaPciTopoCheckOverride=1;EnableResizableBar=1"
  options nvidia NVreg_EnablePCIERelaxedOrderingMode=1
  ```
- **Host RAM:** `>= 256 GiB` when using NVMe Engram disk offload (`io_uring` `O_DIRECT` + SLRU hot-row cache) or VRAM-only KV; **`>= 512 GiB` required** to hold both full RAM-resident Engram (`183.11 GiB`) and full `139.7M`-token Host-NUMA VMM KV (`~115.8 GiB`) simultaneously without disk offload (and recommended for full export). `Swap: 0 B` recommended to prevent page-cache stalls.
- **CLI Tools:** `git`, `python3` (`3.12+`), `jq`, `curl`, Rust toolchain (`1.85+` / `cargo`) for building `ember`.
- **Fast NVMe Disk:** `>= 750 GiB` free (`~540 GiB` peak export footprint: `~506 GiB` weights + `~12 GiB` elastic shadow experts + `~4 GiB` deployments + `~18 GiB` kernel/core caches, plus `~200 GiB` safety headroom).
- **OS & Toolchain:** Linux `x86_64`, NVIDIA Driver + CUDA `13.2` / `13.4`, Python `3.12` (with `Python.h` development headers), `git`, `uv`, C99 compiler (`gcc`/`clang`), Rust toolchain + `maturin` (to build `flare_heliopause`), OpenSSL headers (`libssl-dev`).
- **PyTorch:** `2.14.1+cu132` (matching the pinned runtime lockfile).

---

## 2. Exact Pinned Public Snapshot Sources

All three export-stack forks are honest, Apache-2.0-preserving forks of their upstream foundations with our Blackwell SM120a optimizations on top:

| Component | Upstream Foundation | Public Snapshot Repo & Tag | Verified Code Subtree |
|---|---|---|---|
| **Ember Runtime** | Original Rust runtime | `https://github.com/ember-inference-engine/ember` (`v0.4.0`) | `138101ec46f9` |
| **SM120a Kernels (`b12x` / FlashInfer fork)** | `local-inference-lab/flashinfer` | `https://github.com/ember-inference-engine/flashinfer` (`v0.4.0`) | `flashinfer/experimental/b12x`: `6a38e4e1dc37` |
| **Recipes (`hyperflare-recipes` fork)** | `local-inference-lab/hyperflare-recipes` | `https://github.com/ember-inference-engine/hyperflare-recipes` (`v0.4.0`) | `hyperflare_recipes`: 0-AST-diff vs `085bfb7b21fc` |
| **Exporter Runtime (`hyperflare-inference` fork)** | `NVIDIA/hyperflare-inference` | `https://github.com/ember-inference-engine/hyperflare-inference` (`v0.4.0`) | `ignition`: `62f7b71edb48` |
| **Base HF Weights** | Official DeepSeek checkpoint | `deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522` | Hugging Face immutable commit |

---

## 3. Step 1 — Clone the 3 Export Forks & Build an Isolated Venv

Build completely off-card (`CUDA_VISIBLE_DEVICES=""`) so no GPU is occupied during setup:

```bash
export WORK="$HOME/ember-v0.4.0-export"
mkdir -p "$WORK/src" "$WORK/caches" "$WORK/out"
cd "$WORK/src"

git clone --branch v0.4.0 --depth 1 https://github.com/ember-inference-engine/hyperflare-inference.git runtime
git clone --branch v0.4.0 --depth 1 https://github.com/ember-inference-engine/flashinfer.git flashinfer
git clone --branch v0.4.0 --depth 1 https://github.com/ember-inference-engine/hyperflare-recipes.git recipes
git clone --branch v0.4.0 --depth 1 https://github.com/ember-inference-engine/ember.git ember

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

cat > "$WORK/flare-v0.4.0.toml" <<EOF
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

## 5. Step 3 — Run the Exact `v0.4.0` Export

### Transparent Precision & Elastic Shadow Contract (`k4`)

Every precision choice below is deliberate, verified on SM120a silicon, and documented transparently:

| Subsystem | Setting | Notes |
|---|---|---|
| **MoE Weights / Decode** | Native checkpoint (`NVFP4`/`W4A8`) | Unmodified official weights |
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
  --config "$WORK/flare-v0.4.0.toml" \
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
- **P1–P4 (Load weights & construct 277-graph dual catalog):** `~5–6 min` (`83.918 GiB/rank` mapped device allocations on `95.59 GiB` usable GDDR7 → `~11.67 GiB/rank` free for hot GDDR7 KV + runtime pools).
- **P5 (Prepare & autotune `3,605` SM120a kernel obligations):**
  - **Cold kernel cache (first-ever export):** `~6–7 hours` (compiles and benchmarks all SM120a kernels across all 277 graphs; subsequent re-exports reusing `$KERNEL_CACHE` drop to `~30–60 min`).
- **P6–P9 (Compile & capture 277 serving graphs, pack & sign `model.safetensors`):** `~60–70 min`.
- At completion, note the final line: `Exported cache entry: <ENTRY_DIR>`.

---

## 6. Step 4 — Verify & Serve Your Self-Exported Package

```bash
export ENTRY="$(grep -a 'Exported cache entry: ' "$WORK/out/export.log" | tail -1 | sed 's/^.*Exported cache entry: //')"
export PACKAGE="$WORK/package-v0.4.0"
export EMBER="$WORK/src/ember/target/release/ember"

# 1. Hardlink into a clean package directory alongside your local publisher trust root
mkdir -p "$PACKAGE"
cp -al "$ENTRY"/. "$PACKAGE"/
cp "$HOME/.config/flare/development-publisher.json" "$PACKAGE/publisher.json"

# 2. Structural inspection (277 graphs, packed grammar mask, narrow + wide dual catalog)
"$EMBER" inspect --json "$PACKAGE/model.safetensors" > "$WORK/out/inspect.json"
jq '{graphs: .directory.graphs, packed_tool_mask: .execution.packed_tool_mask, narrow_graphs: (.narrow_catalog | length)}' "$WORK/out/inspect.json"

# 3. Zero unmapped reservation args audit (CPU-only)
CUDA_VISIBLE_DEVICES="" python3 "$WORK/src/ember/tools/export-kit/unmapped_args_gate.py" "$PACKAGE"

# 4. Complete export package structure & manifest audit (CPU-only)
CUDA_VISIBLE_DEVICES="" "$VENV/bin/python" "$WORK/src/recipes/scripts/deepseek41_export_package_gate.py" "$PACKAGE"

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

## 7. Reference `v0.4.0` Qualification Receipts (4× RTX PRO 6000 PCIe Gen4 @ `325 W`)

- **Reference Production-Signed `model.safetensors` SHA-256:** `3e8010ff95f61719233fa0b0709bfca4d93649486767204a42b0989d2cd05f90` (`185` files, `package_id` `441fa5ed80df48f5ac37ba0436ff45e8b5950664816bce2eea139a17957768d3`; MIT-licensed model weights)
- **Mapped Device VRAM & Fleet KV Accounting:** `83.918 GiB/rank` total mapped package VRAM (weights + 277 captured CUDA graphs + activations + runtime buffers, not weights-only; `80.929 GiB/rank` stored device bytes, `~11.67 GiB/rank` free on `95.59 GiB` usable GDDR7) → **`314,810` hot GDDR7 KV pages (`40.3M` tokens; `73,249..=80,539`/rank) + `1,091,358` Host-NUMA VMM pages (`139.7M` tokens; `272,839..=272,840`/rank) = `1,406,168` total fleet pages (`180.0M` live Two-Tier KV tokens)** (`1,402,358` pages / `179.5M` tokens on sustained production boot); `183.11 GiB` mapped host Engram tables (`196.6 GB`, down from `188.8 GiB` reported host footprint in `v0.3.0`).
- **Export Wall-Clock:** `7h 15m 18s` total wrapper wall-clock (`26,070 s`: `25,988.2 s` phase sum [Load `42.2 s`, Construct `275.8 s`, P5 `21,593.6 s` / `3,605/3,605` ready / `0` rejected, P6 `1,506.1 s`, P7 `1,483.8 s`, Capture `644.5 s` / `277` graphs incl. `5` vision, Export `442.2 s`] + `~82 s` preflight/wrapper overhead)
- **Static Package Gates:** `ember inspect --json` PASS (`277` graphs: `200` wide + `77` narrow incl. `5` vision; `packed_tool_mask == declared`, `0` layout/geometry errors); `unmapped_args_gate.py` PASS (`4` ranks / `1,108` graphs, `0` unmapped); `deepseek41_export_package_gate.py` PASS (`185/185`); `deepseek41_shadow_manifest_audit.py --num-layers 40 --csf` PASS (signed `w13` & `w2` CSF record capacities); `ember seal` VERIFIED (`6` signed bodies, `4` ranks)
- **Correctness & Quality Gates (`0` faults):**
  - **58-Item First-Token Logits & Greedy Parity:** **`58/58` (`0` flips)** vs FP32 `head.weight` and vs `v0.3.1` (`top1` logprob max abs diff **`0.000098`**, median **`0.000003`**)
  - **STABLE-64 GSM8K:** **`56/58` (`96.6%`)** in `13.1 s`
  - **36-Item Agentic Coding Gate (`--greedy`):** **`35/36`** (`code_edit 12/12`, `multi_turn 10/10`, `tool_call 13/14`) in `5.30 s`
  - **32-Way Wide-Batch Concurrent Tools:** **`32/32` (`100%`)** · **Speculative `response_format=json_schema` + `tools`:** **`4/4` (`100%`)**
  - **Vision Smoke (`640×640` RGB PNG):** `HTTP 200` in `0.317 s` · **Long-Context NIAH Recall (`4k`–`128k`):** **`22/22` (`100%`)**
- **Unmodified Public `lil-bench` (`local-inference-lab/llm-inference-bench` tag `v0.9.1` / commit `52216d70865a`, CLI `1.7.1`, `0` failures):**
  - Cold Prefill: **`32k` `45,900 tok/s` (`0.703 s`)** · **`128k` `51,230 tok/s` (`2.509 s`)** (full `4k–128k` ladder: `22.7k / 36.9k / 45.9k / 49.2k / 51.2k tok/s`)
  - Decode (`0 / 64k / 128k` ctx): `C=1` **`377.5 / 314.9 / 313.6`** · `C=8` **`1,293.7 / 1,283.6 / 1,264.9`** · `C=16` **`1,819.7 / 1,775.6 / 1,759.2`** · **`C=32` `2,320.4 / 2,331.0 / 2,337.8 tok/s`** (`+0.7%` flat to `128k`)
  - Pure-Decode Peak (`llm_decode_bench.py 0.8.0`, `ctx=0`, `1,300 W` TDP cap / `1,242 W` measured avg): `C=1` `369.1` · `C=32` `2,283.6` · `C=128` `5,531.3` · `C=256` `8,044.0` · `C=512` `10,669.2` · **`C=1024` `13,530.3 tok/s`** (**`10.89 tok/s/W`** at measured `1,242 W` avg; **`10.41 tok/s/W`** at `1,300 W` TDP cap)
- **Full 10-Rung Real Multi-Turn Coding Agent Ladder (`--traces real --strict`, Two-Tier KV `180.0M` + `--ep-shadow auto` ON, `0` failed turns):**
  - `C=1` **`588.6`** *(603.1 G6)* · `C=4` **`1,195.9`** · `C=8` **`1,504.6`** · `C=16` **`1,940.5`** · `C=32` **`2,848.5`** · `C=64` **`4,524.7`** · `C=128` **`6,847.0`** · `C=256` **`9,563.9`** · `C=512` **`11,696.5`** *(vs `v0.3.0` `11,735` VMM / `12,364` no-VMM)* · **`C=1024` `14,300.4 tok/s`** warm (`179.5 ms` p50 TTFT, `99.96%` cached; Pass 1 `13,740.0`, `99.92%` cached)
- **Live Elastic `k4` Shadow EPLB:** `640` allocated signed `k4` slots (`40 layers × 4 ranks × 4 slots/rank/layer`), with `34/40` layers actively swapping under load (`6` layers stayed balanced below swap threshold) — deflecting **`15.87%–17.78%`** of remote experts across full ladders (peaking **`23.92%`** in profiled `C=256` waves) and eliminating **`8.32%–12.81%`** of inter-rank PCIe wire sends (`6,071–7,388` P2P swaps/suite, `0` faults).

---

## 8. Community & Support

- **Discord (`ember-inference-engine`):** https://discord.gg/ebasbwX28
- **GitHub:** https://github.com/ember-inference-engine/ember
- **Hugging Face:** https://huggingface.co/ember-inference-engine
