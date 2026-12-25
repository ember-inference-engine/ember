# Reproducible Benchmark Commands (`Ember v0.4.0`)

All numbers in the README, Release Notes, Hugging Face Model Card, and Technical Report were measured on `4× NVIDIA RTX PRO 6000 Blackwell` (PCIe Gen4 ×16 direct CPU root ports, no PCIe switch, no NVLink, `325 W/card`, NVML VF offsets `+250 MHz` core / `+6000 MHz` mem [`16,365 MHz` P2 / `17,001 MHz` max mem vs stock `14,001 MHz`], NVIDIA `615.71.09` / CUDA `13.4` with `ForceP2P` + `NVreg_EnablePCIERelaxedOrderingMode=1`).

## 1. Boot Ember `v0.4.0`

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

## 4. Suite 2 — Full 10-Rung Real Multi-Turn Coding Agent Ladder (`C=1024 → C=1`)
> **Repository note:** `tools/agent-replay/ladder.py` and the internal real-trace corpus contain private development-session logs and are **not** included in the public repository; Suite 1 (`lil-bench` + `llm_decode_bench.py`, §§2–3) is 100% public and directly reproducible on any `v0.4.0` deployment. For transparency, the exact internal Suite 2 invocation used on our reference host was:
```bash
python3 tools/agent-replay/ladder.py \
  --url http://127.0.0.1:8080 \
  --concurrencies 1024,512,256,128,64,32,16,8,4,1 \
  --traces real --strict --seconds 60 --replicate --seed 0

# Warm C=1024 re-run (with prefix cache already populated):
python3 tools/agent-replay/ladder.py \
  --url http://127.0.0.1:8080 \
  --concurrencies 1024 --warm-turns 0 \
  --traces real --strict --seconds 60 --replicate --seed 0
```
