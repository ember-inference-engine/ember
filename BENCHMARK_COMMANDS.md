# Reproducible Benchmark Commands (`Ember v0.4.1`)

All numbers in the README, Release Notes, Hugging Face Model Card, and `BENCHMARKS.md` were measured on `4× NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`PCIe Gen4 ×16` direct CPU root ports, no PCIe switch, no NVLink, `325 W/card` default cap or explicitly labeled `600 W/card` peak warm ladder, NVML VF offsets `+250 MHz` core / `+6000 MHz` mem [`16,365 MHz` P2 / `17,001 MHz` max mem vs stock `14,001 MHz`], NVIDIA `615.71.09` / CUDA `13.4` with `ForceP2P` + `NVreg_EnablePCIERelaxedOrderingMode=1`).

## 1. Boot Ember `v0.4.1`

**Production boot (Suite 2 real-trace ladder & serving):**
```bash
ember serve /path/to/model.safetensors \
  --publisher /path/to/publisher.json \
  --gpus 0,1,2,3 --max-batch 256 --max-queue 1024 \
  --ep-shadow auto --self-test on \
  --bind 0.0.0.0 --port 8080
```

**`lil-bench` boot (adds `--allow-ignore-eos` required by `lil-bench` decode cells):**
```bash
ember serve /path/to/model.safetensors \
  --publisher /path/to/publisher.json \
  --gpus 0,1,2,3 --max-batch 256 --max-queue 1024 \
  --ep-shadow auto --self-test on --allow-ignore-eos \
  --bind 0.0.0.0 --port 8080
```

## 2. Suite 1A — Unmodified Pinned `lil-bench` (`standard/1` + `C=32`)
Pinned upstream repo: `https://github.com/local-inference-lab/llm-inference-bench` at tag **`v0.9.1`** (commit **`52216d70865a015b34689626d04a80b89c9dc45f`**, shipping `lil-bench 1.7.1` and `llm_decode_bench.py 0.8.0`):

```bash
# Standard matrix: 32k/128k standalone cold prefill + C1/C8/C16 decode at ctx=0/65536/131072
lil-bench --url http://127.0.0.1:8080/v1 --profile standard --no-upload --no-p2pmark

# C=32 decode at ctx=0/65536/131072 (30 s windows, max_tokens=2048)
python3 llm_decode_bench.py --url http://127.0.0.1:8080/v1 \
  --concurrencies 32 --contexts 0,65536,131072 --duration 30 --max-tokens 2048 --skip-prefill
```

## 3. Suite 1B — Pure-Decode Peak (`ctx=0`, `C=1 → C=1024`)
```bash
python3 llm_decode_bench.py --url http://127.0.0.1:8080/v1 \
  --concurrencies 1,32,128,256,512,1024 --contexts 0 --duration 30 --max-tokens 2048 --skip-prefill
```

## 4. Suite 2 — Open Mixed-Workload Agent Fleet Benchmark (100% Public, Any OpenAI-Compatible Server)

`lil-bench` tests isolated `C=1` cold prefill and isolated pure decode up to `C=32`, so it never tests prefill-under-decode stalls, concurrency ceilings past 64 slots, or KV thrashing past 20M tokens. [`scripts/agent_fleet_bench.py`](./scripts/agent_fleet_bench.py) is a zero-dependency Python 3 stdlib benchmark that exercises all three against **any** OpenAI-compatible `/v1/chat/completions` endpoint (Ember, vLLM, SGLang, or any other OpenAI-compatible server):

```bash
# 1. Prefill-under-decode ITL stall test (32 active decode streams + continuous 16k uncached prefills)
python3 scripts/agent_fleet_bench.py \
  --url http://127.0.0.1:8080/v1 --mode prefill-stall \
  --decode-concurrency 32 --prefill-workers 2 --prefill-tokens 16384 \
  --duration 60 --json-out prefill-stall.json

# 2. High-concurrency multi-turn coding sweep (C=1 -> C=256; raise ulimit -n for C=512/1024)
ulimit -n 65536
python3 scripts/agent_fleet_bench.py \
  --url http://127.0.0.1:8080/v1 --mode fleet-sweep \
  --concurrencies 1,32,64,128,256 --duration 60 --json-out fleet-sweep.json

# 3. Stateful KV pressure test (128 sessions × 32k context ≈ 4.2M tokens; scale sessions/context to push past 20M KV)
python3 scripts/agent_fleet_bench.py \
  --url http://127.0.0.1:8080/v1 --mode kv-pressure \
  --kv-sessions 128 --kv-context 32768 --kv-concurrency 64 \
  --turns-per-session 4 --json-out kv-pressure.json
```

*(Note: `scripts/agent_fleet_bench.py` is provided for independent side-by-side testing across servers; no numbers in the README or `BENCHMARKS.md` are drawn from this synthetic script.)*

## 5. Suite 3 — Standard End-to-End Coding Eval: Aider Polyglot (`4 × 225 = 900` Tasks Single-Batch)

Run the standard public [Aider Polyglot](https://github.com/Aider-AI/polyglot-benchmark) (`225` multi-language exercises across C++, Go, Java, JavaScript, Python, Rust) with 4 concurrent full passes (`900` tasks total in one batch) against the live server (`--max-batch 256 --max-queue 1024`, without `--allow-ignore-eos`). On our `4× RTX PRO 6000` (`325 W`), `v0.3.0` RC completed all `900/900` tasks in **`38.2 min`** (`899/900` in `35.4 min`, `90.1% pass@2`, `50.3% pass@1`, `3.99 s` p50 TTFT, `0` server errors), and `v0.4.0` (`--ep-shadow auto` active across 900 concurrent lanes) scored **`51.7% pass@1` (`465/900`) / `89.6% pass@2` (`806/900`)** across all 900 exercises.

Raw machine-readable CSV telemetry for the 11.5-hour 240-agent run, 4-point power-cap curve, and benchmark summary is archived under [`data/`](./data/).

## 6. Internal Multi-Turn Coding Trace Ladder (`C=1024 → C=1`)
> **Transparency note:** `tools/agent-replay/ladder.py` and the recorded development-session trace corpus contain private session logs and are **not** included in the public repository; Suite 1 (`lil-bench` + `llm_decode_bench.py`, §§2–3), Suite 2 (`scripts/agent_fleet_bench.py`, §4), and Suite 3 (Aider Polyglot, §5) are 100% public and reproducible on any deployment. For completeness, the exact internal replay invocations used for the `325 W` and `600 W` ladders were:
```bash
# 325 W/card full ladder (populates prefix cache on Pass 1):
python3 tools/agent-replay/ladder.py \
  --url http://127.0.0.1:8080 \
  --concurrencies 1024,512,256,128,64,32,16,8,4,1 \
  --traces real --strict --seconds 60 --replicate --seed 0

# Warm C=1024 re-run (at 325 W or after raising power limit to 600 W/card for timed rungs only):
python3 tools/agent-replay/ladder.py \
  --url http://127.0.0.1:8080 \
  --concurrencies 1024,512,256,128,64,32,16,8,4,1 --warm-turns 0 \
  --traces real --strict --seconds 60 --replicate --seed 0
```
