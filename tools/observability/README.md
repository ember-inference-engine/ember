# Ember Live Observability & Dashboards

Ember natively exposes 290+ Prometheus metrics on `GET /metrics` (plus `/health`) without needing any extra flags or restarting `ember serve`.

This directory gives you three ways to watch and archive telemetry from a live Ember deployment:

1. **Zero-dependency Live Mission Control WebUI (`ember_live.py`)** — 1-second live sparklines and Ember-specific telemetry in a single stdlib Python script (no Docker, no npm, no `--cors-origin` required).
2. **High-Resolution Trace Recorder & Post-Run Receipt Analyzer (`ember_trace_record.py`)** — records 2-second `/metrics`, `/health`, optional `nvidia-smi`, and `/proc/meminfo` snapshots to gzipped NDJSON (`trace.jsonl.gz`), and summarizes either its own traces or any directory of raw `/metrics` scrape files into a reproducible Markdown + JSON + CSV receipt (`record`, `summarize`, `compare`).
3. **Prometheus + Grafana Docker Stack (`docker-compose.yml`)** — multi-day zoomable time-series history across restarts and binary swaps, pre-provisioned with the **Ember Swarm Command Center** dashboard and optional GPU hardware exporter scraping.

---

## Option 1: Instant Zero-Dependency Live WebUI (5 seconds)

Requires only Python 3.10+ (standard library only):

```bash
python3 tools/observability/ember_live.py --target http://<ember-host>:<port> --port 8099
```

Then open **`http://127.0.0.1:8099`** in your browser. In the Engram panel, a dash (`null` in `/api/snapshot`) means residency or gather telemetry is unavailable. Zero is a measured value.

Useful flags:
- `--interval 1.0` — scrape interval in seconds (default `1.0`).
- `--history 1800` — rolling in-memory sample buffer (default `1800` = 30 min at 1 s). A drop in lifetime request, decode or prefill counts starts fresh measurement windows without clearing chart history.
- `--quantile-window 60` — rolling window in seconds for TTFT/ITL/step p50/p95/p99 and acceptance rates.
- `--api-key <token>` — optional Bearer token if Ember runs with `--api-key`.
- `--display-target <label>` — optional safe label shown in the Mission Control header (by default the raw `--target` URL/IP is hidden from the header and API payloads so screenshots never leak internal addresses).
- `--show-target` — opt in to displaying the raw `--target` URL pill in the header.
- `--bind 0.0.0.0` — expose to other hosts on your LAN/Tailnet if desired.

Includes a searchable **Raw Metrics** drawer for inspecting every exported `ember_*` series live.

---

## Option 2: Prometheus + Grafana Stack (Full History + Zoom)

Start Prometheus (`:9090`) and Grafana (`:3000`) with one command:

```bash
EMBER_TARGET=<ember-host>:<port> \
  docker compose -f tools/observability/docker-compose.yml up -d
```

Then open **`http://localhost:3000`** — anonymous dark-mode access is enabled by default and lands directly on **Ember Swarm Command Center** (auto-refreshing every 2 s, 14-day Prometheus retention). Both ports bind to `127.0.0.1` by default so unauthenticated Grafana Admin is never exposed on `0.0.0.0` (override `GRAFANA_BIND` / `PROMETHEUS_BIND` only if you intentionally expose them on a trusted interface).

If `:3000` or `:9090` are already in use on your host, override the ports without touching any other stack:

```bash
EMBER_TARGET=<ember-host>:<port> \
GRAFANA_PORT=3090 PROMETHEUS_PORT=9095 \
  docker compose -f tools/observability/docker-compose.yml up -d
```

Alternatively, you can import `tools/observability/grafana/dashboards/ember-swarm.json` into an existing Grafana instance (add a Prometheus scrape job targeting `<ember-host>:<port>/metrics` at a 2 s interval).

### Adding Optional GPU Hardware Panels (Power, Temp, SM %, VRAM)

Run `nvidia_gpu_exporter` (`utkuozdemir/nvidia_gpu_exporter`, port `9835`) or NVIDIA `dcgm-exporter` (port `9400`) on the GPU host, then pass `GPU_EXPORTER_TARGET`:

```bash
EMBER_TARGET=<ember-host>:<port> \
GPU_EXPORTER_TARGET=<gpu-host>:9835 \
  docker compose -f tools/observability/docker-compose.yml up -d
```

To stop and remove containers (keeping historical Prometheus data in Docker volumes):

```bash
docker compose -f tools/observability/docker-compose.yml down
```

---

## Dashboard Coverage

- **Swarm Command Hero:** Dual-Mode indicator, live decode & prefill tok/s, active requests, queue depth, tokens/spec launch, Shadow EPLB hit %, KV pool used %, errors / 503s. The live WebUI shows Narrow TP or Wide DP without assuming a rank count. If Ember omits the mode gauge, the indicator reads “Dual-mode unavailable” (`narrow_active: null`).
- **Throughput & Concurrency:** Live + counter-derived decode/prefill tok/s, active requests, decode lanes, admission queue depth, queued prefill lanes.
- **Latency & Pipeline:** Rolling TTFT p50/p95/p99, ITL p50/p95/p99, step device time p50/p95, collective wait share %, host stall (ms in Grafana, µs in `ember_live.py`).
- **Dual-Mode & Live Rebalance:** Narrow vs Wide step rate by phase (`decode`/`prefill`/`hetero`), transitions (`narrow_to_wide` / `wide_to_narrow`), widen reasons, rebalance migrations/aborts, PCIe P2P vs dedup saved MB/s.
- **Speculation (MTP-5 + SA-16) & Dynamic Shadow EPLB:** Tokens/spec launch, tokens/packed row, SA-16 rolling & cumulative acceptance %, triggered lanes/s, Shadow EPLB hit %, remote sends eliminated %, oracle top-K ceiling %, refresh epochs, swaps applied, and P2P swap traffic.
- **KV Cache, Cross-Rank BAR1 P2P & Two-Tier Host-NUMA VMM:** VRAM KV pool used/free/capacity/watermark, cached prompt share %, prefix hit %, BAR1 P2P hydration hits, recompute tokens avoided, decline reasons, Host-NUMA VMM demoted/promoted pages & PCIe MB/s, snapshot overflow VRAM/host rows.
- **Engram & System Health:** Engram resident %, locked GB, gather p95 ms, major faults, active connections, request rate, timeouts, errors.

The live **Overflow Rows (VRAM / Host)** counts are disjoint. Together they equal the sum of the `exact` and `reply` rows in `ember_snapshot_overflow_rows`; the host gauge counts the subset in pinned memory.
