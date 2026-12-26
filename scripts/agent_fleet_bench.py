#!/usr/bin/env python3
"""Open, zero-dependency OpenAI-API benchmark for agentic LLM serving.

Measures the three real-world serving properties that isolated synthetic
benchmarks (cold single-user prefill + pure C=1..32 decode) do not exercise:

  1. prefill-stall  Hold N active streaming decode lanes while continuously
                    injecting large uncached prefills; measure simultaneous
                    decode+prefill tok/s and decode ITL p50/p95/p99/max stall.
  2. fleet-sweep    Multi-turn coding/tool-style traffic across configurable
                    concurrency rungs (e.g. C=1,32,64,128,256), reporting
                    aggregate output tok/s, TTFT p50/p95, cached share, and
                    failures/timeouts (exposes 32/64-slot hard ceilings).
  3. kv-pressure    Stateful multi-turn sessions with distinct per-session
                    code contexts to test prefix retention and throughput once
                    live KV exceeds static TP4 VRAM pools.

Standard library only (Python 3.10+). Works against any OpenAI-compatible
/v1/chat/completions server (Ember, Hyperflare, vLLM, SGLang).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any


# Deterministic, compressible synthetic Rust/Python codebase blocks (public,
# zero private traces). Each session gets a unique header salt so prefixes do
# not accidentally alias across distinct sessions unless desired.
_CODE_FUNCS = [
    (
        "pub fn merge_sorted_spans(a: &[Span], b: &[Span], out: &mut Vec<Span>) -> usize {\n"
        "    let (mut i, mut j) = (0usize, 0usize);\n"
        "    while i < a.len() && j < b.len() {\n"
        "        let next = if a[i].start <= b[j].start { i += 1; a[i - 1] } else { j += 1; b[j - 1] };\n"
        "        if let Some(last) = out.last_mut() {\n"
        "            if next.start <= last.end {\n"
        "                last.end = last.end.max(next.end);\n"
        "                continue;\n"
        "            }\n"
        "        }\n"
        "        out.push(next);\n"
        "    }\n"
        "    out.extend_from_slice(&a[i..]);\n"
        "    out.extend_from_slice(&b[j..]);\n"
        "    out.len()\n"
        "}\n"
    ),
    (
        "pub struct RingCredit {\n"
        "    pub capacity: u32,\n"
        "    pub inflight: u32,\n"
        "    pub epoch: u64,\n"
        "}\n"
        "impl RingCredit {\n"
        "    pub fn try_acquire(&mut self, need: u32) -> bool {\n"
        "        if self.inflight.saturating_add(need) > self.capacity { return false; }\n"
        "        self.inflight += need;\n"
        "        true\n"
        "    }\n"
        "    pub fn release(&mut self, done: u32) {\n"
        "        self.inflight = self.inflight.saturating_sub(done);\n"
        "        self.epoch = self.epoch.wrapping_add(1);\n"
        "    }\n"
        "}\n"
    ),
    (
        "def verify_monotonic_checkpoints(events: list[dict]) -> list[str]:\n"
        "    errors: list[str] = []\n"
        "    last_seq = -1\n"
        "    for idx, ev in enumerate(events):\n"
        "        seq = int(ev.get('seq', -1))\n"
        "        if seq <= last_seq:\n"
        "            errors.append(f'out_of_order@{idx}: {seq} <= {last_seq}')\n"
        "        last_seq = seq\n"
        "    return errors\n"
    ),
]


def make_code_context(approx_tokens: int, session_salt: str) -> str:
    """Build deterministic code context of roughly `approx_tokens` (~4 chars/tok)."""
    target_chars = max(64, approx_tokens * 4)
    chunks = [f"// Session workspace: {session_salt}\n// Module index and invariants\n"]
    total = len(chunks[0])
    idx = 0
    while total < target_chars:
        block = f"\n// --- {session_salt} :: file_{idx:04d} ---\n" + _CODE_FUNCS[idx % len(_CODE_FUNCS)]
        chunks.append(block)
        total += len(block)
        idx += 1
    return "".join(chunks)[:target_chars]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


@dataclass
class StreamResult:
    ok: bool
    status: int
    error: str = ""
    ttft_ms: float = 0.0
    e2e_ms: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    itls_ms: list[float] = field(default_factory=list)
    first_token_ts: float = 0.0
    end_ts: float = 0.0


async def _read_chunked(reader: asyncio.StreamReader):
    """Yield decoded payload chunks from an HTTP/1.1 chunked body."""
    while True:
        size_line = await reader.readline()
        if not size_line:
            return
        size_str = size_line.split(b";", 1)[0].strip()
        if not size_str:
            continue
        size = int(size_str, 16)
        if size == 0:
            # Drain trailing CRLF / trailer lines
            while True:
                trailer = await reader.readline()
                if not trailer or trailer in (b"\r\n", b"\n"):
                    break
            return
        data = await reader.readexactly(size)
        await reader.readexactly(2)  # trailing \r\n
        yield data


async def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    api_key: str | None,
    session_id: str | None,
    timeout_s: float,
) -> StreamResult:
    """Send one streaming /v1/chat/completions request using stdlib asyncio."""
    parsed = urllib.parse.urlparse(base_url.rstrip("/"))
    use_ssl = parsed.scheme == "https"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if use_ssl else 80)
    path_prefix = parsed.path.rstrip("/")
    path = f"{path_prefix}/chat/completions" if path_prefix.endswith("/v1") else f"{path_prefix}/v1/chat/completions"

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")

    headers = [
        f"POST {path} HTTP/1.1",
        f"Host: {host}:{port}",
        "Content-Type: application/json",
        "Accept: text/event-stream",
        f"Content-Length: {len(body)}",
        "Connection: close",
    ]
    if api_key:
        headers.append(f"Authorization: Bearer {api_key}")
    if session_id:
        headers.append(f"X-Session-Id: {session_id}")
    req_bytes = ("\r\n".join(headers) + "\r\n\r\n").encode("utf-8") + body

    t0 = time.perf_counter()
    writer: asyncio.StreamWriter | None = None
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=use_ssl),
            timeout=timeout_s,
        )
        writer.write(req_bytes)
        await asyncio.wait_for(writer.drain(), timeout=timeout_s)

        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        if not status_line:
            return StreamResult(ok=False, status=0, error="empty_response")
        parts = status_line.decode("latin1", "replace").strip().split(" ", 2)
        status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0

        resp_headers: dict[str, str] = {}
        while True:
            hline = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
            if not hline or hline in (b"\r\n", b"\n"):
                break
            if b":" in hline:
                k, v = hline.decode("latin1", "replace").split(":", 1)
                resp_headers[k.strip().lower()] = v.strip()

        if status != 200:
            err_body = await asyncio.wait_for(reader.read(512), timeout=5.0)
            return StreamResult(
                ok=False,
                status=status,
                error=err_body.decode("utf-8", "replace").strip()[:200],
                e2e_ms=(time.perf_counter() - t0) * 1000.0,
            )

        is_chunked = "chunked" in resp_headers.get("transfer-encoding", "").lower()
        itls_ms: list[float] = []
        first_ts: float | None = None
        last_tok_ts: float | None = None
        chunk_count = 0
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens = 0
        buf = b""

        def process_sse_line(raw_line: bytes) -> None:
            nonlocal first_ts, last_tok_ts, chunk_count, prompt_tokens, cached_tokens, completion_tokens
            line = raw_line.strip()
            if not line.startswith(b"data:"):
                return
            data_part = line[5:].strip()
            if not data_part or data_part == b"[DONE]":
                return
            try:
                obj = json.loads(data_part)
            except json.JSONDecodeError:
                return
            now = time.perf_counter()
            usage = obj.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                ptd = usage.get("prompt_tokens_details")
                if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                    cached_tokens = int(ptd["cached_tokens"])
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                has_tok = bool(
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("tool_calls")
                )
                if has_tok:
                    if first_ts is None:
                        first_ts = now
                    elif last_tok_ts is not None:
                        itls_ms.append((now - last_tok_ts) * 1000.0)
                    last_tok_ts = now
                    chunk_count += 1

        deadline = t0 + timeout_s
        if is_chunked:
            async for chunk in _read_chunked(reader):
                if time.perf_counter() > deadline:
                    return StreamResult(ok=False, status=status, error="stream_timeout")
                buf += chunk
                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    process_sse_line(raw_line)
        else:
            while True:
                rem = max(0.1, deadline - time.perf_counter())
                raw_line = await asyncio.wait_for(reader.readline(), timeout=rem)
                if not raw_line:
                    break
                process_sse_line(raw_line)
        if buf:
            process_sse_line(buf)

        end_ts = time.perf_counter()
        if completion_tokens == 0:
            completion_tokens = chunk_count
        ttft_ms = ((first_ts - t0) * 1000.0) if first_ts is not None else ((end_ts - t0) * 1000.0)
        return StreamResult(
            ok=True,
            status=status,
            ttft_ms=ttft_ms,
            e2e_ms=(end_ts - t0) * 1000.0,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            itls_ms=itls_ms,
            first_token_ts=first_ts or end_ts,
            end_ts=end_ts,
        )
    except Exception as exc:  # noqa: BLE001
        return StreamResult(
            ok=False,
            status=0,
            error=f"{type(exc).__name__}: {exc}",
            e2e_ms=(time.perf_counter() - t0) * 1000.0,
        )
    finally:
        if writer is not None:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:  # noqa: BLE001
                pass


async def detect_model(base_url: str, api_key: str | None, timeout_s: float) -> str:
    parsed = urllib.parse.urlparse(base_url.rstrip("/"))
    use_ssl = parsed.scheme == "https"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if use_ssl else 80)
    path_prefix = parsed.path.rstrip("/")
    path = f"{path_prefix}/models" if path_prefix.endswith("/v1") else f"{path_prefix}/v1/models"
    headers = [f"GET {path} HTTP/1.1", f"Host: {host}:{port}", "Connection: close"]
    if api_key:
        headers.append(f"Authorization: Bearer {api_key}")
    reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port, ssl=use_ssl), timeout=timeout_s)
    try:
        writer.write(("\r\n".join(headers) + "\r\n\r\n").encode("utf-8"))
        await writer.drain()
        raw = await asyncio.wait_for(reader.read(), timeout=timeout_s)
    finally:
        writer.close()
        await writer.wait_closed()
    body = raw.split(b"\r\n\r\n", 1)[-1]
    if b"\r\n" in body and not body.lstrip().startswith(b"{"):
        # Unchunk simple chunked response
        out = bytearray()
        idx = 0
        while idx < len(body):
            crlf = body.find(b"\r\n", idx)
            if crlf < 0:
                break
            sz = int(body[idx:crlf].split(b";", 1)[0].strip(), 16)
            if sz == 0:
                break
            start = crlf + 2
            out.extend(body[start : start + sz])
            idx = start + sz + 2
        body = bytes(out)
    data = json.loads(body.decode("utf-8"))
    models = data.get("data") or []
    if not models:
        raise RuntimeError("No models returned by /v1/models; pass --model explicitly")
    return str(models[0]["id"])


async def run_prefill_stall(args: argparse.Namespace, model: str) -> dict[str, Any]:
    """Measure decode ITL stalls while continuous uncached prefills land."""
    stop_at = time.perf_counter() + args.duration
    decode_results: list[StreamResult] = []
    prefill_results: list[StreamResult] = []
    start_ts = time.perf_counter()

    async def decode_worker(wid: int) -> None:
        base_ctx = make_code_context(args.decode_context, f"dec-{wid}")
        turn = 0
        while time.perf_counter() < stop_at:
            msgs = [
                {"role": "system", "content": "You are a concise Rust and Python systems engineer."},
                {"role": "user", "content": f"{base_ctx}\n\nTurn {turn}: write a thorough unit test suite and edge-case analysis for `merge_sorted_spans` and `RingCredit`."},
            ]
            res = await stream_chat_completion(
                args.url, model, msgs, args.max_tokens, args.temperature,
                args.api_key, f"stall-dec-{wid}", args.timeout,
            )
            decode_results.append(res)
            turn += 1

    async def prefill_worker(wid: int) -> None:
        seq = 0
        while time.perf_counter() < stop_at:
            # Unique prefix salt each iteration guarantees uncached cold prefill
            cold_ctx = make_code_context(args.prefill_tokens, f"cold-{wid}-{seq}-{time.monotonic_ns()}")
            msgs = [
                {"role": "user", "content": f"{cold_ctx}\n\nRespond with exactly one word: OK."},
            ]
            res = await stream_chat_completion(
                args.url, model, msgs, 8, args.temperature,
                args.api_key, f"stall-pf-{wid}-{seq}", args.timeout,
            )
            prefill_results.append(res)
            seq += 1
            if args.prefill_interval > 0:
                await asyncio.sleep(args.prefill_interval)

    tasks = [asyncio.create_task(decode_worker(i)) for i in range(args.decode_concurrency)]
    tasks += [asyncio.create_task(prefill_worker(i)) for i in range(args.prefill_workers)]
    await asyncio.gather(*tasks)
    wall_s = max(0.001, time.perf_counter() - start_ts)

    ok_dec = [r for r in decode_results if r.ok]
    ok_pf = [r for r in prefill_results if r.ok]
    all_itls = [x for r in ok_dec for x in r.itls_ms]
    dec_ttfts = [r.ttft_ms for r in ok_dec]
    pf_ttfts = [r.ttft_ms for r in ok_pf]
    total_dec_tok = sum(r.completion_tokens for r in ok_dec)
    total_pf_tok = sum(max(r.prompt_tokens - r.cached_tokens, args.prefill_tokens) for r in ok_pf)

    return {
        "mode": "prefill-stall",
        "decode_concurrency": args.decode_concurrency,
        "prefill_workers": args.prefill_workers,
        "prefill_tokens": args.prefill_tokens,
        "wall_s": round(wall_s, 2),
        "decode_ok": len(ok_dec),
        "decode_failed": len(decode_results) - len(ok_dec),
        "prefill_ok": len(ok_pf),
        "prefill_failed": len(prefill_results) - len(ok_pf),
        "simultaneous_decode_tok_s": round(total_dec_tok / wall_s, 1),
        "simultaneous_prefill_tok_s": round(total_pf_tok / wall_s, 1),
        "decode_ttft_p50_ms": round(percentile(dec_ttfts, 50), 1),
        "decode_ttft_p95_ms": round(percentile(dec_ttfts, 95), 1),
        "prefill_ttft_p50_ms": round(percentile(pf_ttfts, 50), 1),
        "decode_itl_p50_ms": round(percentile(all_itls, 50), 2),
        "decode_itl_p95_ms": round(percentile(all_itls, 95), 2),
        "decode_itl_p99_ms": round(percentile(all_itls, 99), 2),
        "decode_itl_max_ms": round(max(all_itls) if all_itls else 0.0, 2),
        "stalls_over_250ms": sum(1 for x in all_itls if x > 250.0),
        "stalls_over_1000ms": sum(1 for x in all_itls if x > 1000.0),
    }


async def run_fleet_rung(args: argparse.Namespace, model: str, concurrency: int) -> dict[str, Any]:
    """Run one multi-turn coding concurrency rung for `args.duration` seconds."""
    stop_at = time.perf_counter() + args.duration
    results: list[StreamResult] = []
    start_ts = time.perf_counter()

    async def worker(wid: int) -> None:
        base_ctx = make_code_context(args.decode_context, f"fleet-c{concurrency}-w{wid}")
        history: list[dict[str, Any]] = [
            {"role": "system", "content": "You are an autonomous coding agent. Emit concise diffs and tests."},
            {"role": "user", "content": f"Workspace context:\n{base_ctx}\n\nAudit `merge_sorted_spans` for edge cases."},
        ]
        turn = 0
        while time.perf_counter() < stop_at:
            res = await stream_chat_completion(
                args.url, model, history, args.max_tokens, args.temperature,
                args.api_key, f"fleet-c{concurrency}-w{wid}", args.timeout,
            )
            results.append(res)
            turn += 1
            if turn >= args.turns_per_session:
                history = history[:2]
                turn = 0
            else:
                history.append({"role": "assistant", "content": f"Checked invariant batch {turn}; ready for next check."})
                history.append({"role": "user", "content": f"Step {turn}: now check `RingCredit` overflow and wraparound."})

    await asyncio.gather(*(asyncio.create_task(worker(i)) for i in range(concurrency)))
    wall_s = max(0.001, time.perf_counter() - start_ts)

    ok = [r for r in results if r.ok]
    all_itls = [x for r in ok for x in r.itls_ms]
    ttfts = [r.ttft_ms for r in ok]
    tot_out = sum(r.completion_tokens for r in ok)
    tot_prompt = sum(r.prompt_tokens for r in ok)
    tot_cached = sum(r.cached_tokens for r in ok)
    cached_pct = (100.0 * tot_cached / tot_prompt) if tot_prompt > 0 else 0.0

    return {
        "concurrency": concurrency,
        "wall_s": round(wall_s, 2),
        "requests_ok": len(ok),
        "requests_failed": len(results) - len(ok),
        "agg_output_tok_s": round(tot_out / wall_s, 1),
        "per_lane_tok_s": round((tot_out / wall_s) / max(1, concurrency), 2),
        "ttft_p50_ms": round(percentile(ttfts, 50), 1),
        "ttft_p95_ms": round(percentile(ttfts, 95), 1),
        "itl_p99_ms": round(percentile(all_itls, 99), 2),
        "itl_max_ms": round(max(all_itls) if all_itls else 0.0, 2),
        "cached_share_pct": round(cached_pct, 2),
    }


async def run_kv_pressure(args: argparse.Namespace, model: str) -> dict[str, Any]:
    """Run stateful multi-turn sessions with distinct contexts to stress KV pools."""
    sessions = args.kv_sessions
    turns = args.turns_per_session
    sem = asyncio.Semaphore(args.kv_concurrency)
    per_turn: list[list[StreamResult]] = [[] for _ in range(turns)]
    start_ts = time.perf_counter()

    async def session_driver(sid: int) -> None:
        ctx = make_code_context(args.kv_context, f"kv-session-{sid:04d}")
        history: list[dict[str, Any]] = [
            {"role": "system", "content": "You are a code reviewer. Be concise."},
            {"role": "user", "content": f"{ctx}\n\nTurn 0: summarize the main invariants in 2 sentences."},
        ]
        for t in range(turns):
            async with sem:
                res = await stream_chat_completion(
                    args.url, model, history, args.max_tokens, args.temperature,
                    args.api_key, f"kv-s{sid}", args.timeout,
                )
            per_turn[t].append(res)
            history.append({"role": "assistant", "content": f"Turn {t} summary complete."})
            history.append({"role": "user", "content": f"Turn {t + 1}: list two edge cases for module file_{t:04d}."})

    await asyncio.gather(*(asyncio.create_task(session_driver(i)) for i in range(sessions)))
    wall_s = max(0.001, time.perf_counter() - start_ts)

    turn_summaries = []
    for t, rows in enumerate(per_turn):
        ok = [r for r in rows if r.ok]
        pt = sum(r.prompt_tokens for r in ok)
        ct = sum(r.cached_tokens for r in ok)
        turn_summaries.append({
            "turn": t,
            "ok": len(ok),
            "failed": len(rows) - len(ok),
            "ttft_p50_ms": round(percentile([r.ttft_ms for r in ok], 50), 1),
            "ttft_p95_ms": round(percentile([r.ttft_ms for r in ok], 95), 1),
            "cached_share_pct": round((100.0 * ct / pt) if pt > 0 else 0.0, 2),
        })
    all_ok = [r for rows in per_turn for r in rows if r.ok]
    all_total = sum(len(rows) for rows in per_turn)
    return {
        "mode": "kv-pressure",
        "sessions": sessions,
        "context_tokens_per_session": args.kv_context,
        "approx_live_kv_tokens": sessions * args.kv_context,
        "concurrency": args.kv_concurrency,
        "wall_s": round(wall_s, 2),
        "requests_ok": len(all_ok),
        "requests_failed": all_total - len(all_ok),
        "agg_output_tok_s": round(sum(r.completion_tokens for r in all_ok) / wall_s, 1),
        "turns": turn_summaries,
    }


def format_markdown(report: dict[str, Any]) -> str:
    lines = [f"### Agent Fleet Benchmark Report (`{report['model']}` @ `{report['url']}`)", ""]
    if "prefill_stall" in report:
        ps = report["prefill_stall"]
        lines += [
            "#### 1. Prefill-Under-Decode ITL Stall Test",
            "| Decode C | Prefill Workers × Tokens | Sim. Decode (tok/s) | Sim. Prefill (tok/s) | Decode ITL p50 / p95 / p99 / max (ms) | Stalls >250 ms / >1 s | Failed |",
            "|---:|---|---:|---:|---|---:|---:|",
            f"| {ps['decode_concurrency']} | {ps['prefill_workers']} × {ps['prefill_tokens']} | "
            f"**{ps['simultaneous_decode_tok_s']}** | **{ps['simultaneous_prefill_tok_s']}** | "
            f"{ps['decode_itl_p50_ms']} / {ps['decode_itl_p95_ms']} / **{ps['decode_itl_p99_ms']}** / **{ps['decode_itl_max_ms']}** | "
            f"{ps['stalls_over_250ms']} / {ps['stalls_over_1000ms']} | {ps['decode_failed'] + ps['prefill_failed']} |",
            "",
        ]
    if "fleet_sweep" in report:
        lines += [
            "#### 2. Multi-Turn Fleet Concurrency Sweep",
            "| Fleet C | Agg Output (tok/s) | Per-Lane (tok/s) | TTFT p50 / p95 (ms) | ITL p99 / max (ms) | Cached % | OK / Failed |",
            "|---:|---:|---:|---|---|---:|---:|",
        ]
        for r in report["fleet_sweep"]:
            lines.append(
                f"| **{r['concurrency']}** | **{r['agg_output_tok_s']}** | {r['per_lane_tok_s']} | "
                f"{r['ttft_p50_ms']} / {r['ttft_p95_ms']} | {r['itl_p99_ms']} / {r['itl_max_ms']} | "
                f"{r['cached_share_pct']}% | {r['requests_ok']} / {r['requests_failed']} |"
            )
        lines.append("")
    if "kv_pressure" in report:
        kv = report["kv_pressure"]
        lines += [
            f"#### 3. Stateful KV Pressure ({kv['sessions']} sessions × ~{kv['context_tokens_per_session']} tok ≈ {kv['approx_live_kv_tokens']:,} live KV tokens)",
            "| Turn | TTFT p50 / p95 (ms) | Cached Share % | OK / Failed |",
            "|---:|---|---:|---:|",
        ]
        for t in kv["turns"]:
            lines.append(
                f"| {t['turn']} | {t['ttft_p50_ms']} / {t['ttft_p95_ms']} | **{t['cached_share_pct']}%** | {t['ok']} / {t['failed']} |"
            )
        lines.append("")
    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> int:
    model = args.model or await detect_model(args.url, args.api_key, args.timeout)
    modes = [m.strip() for m in args.mode.split(",") if m.strip()]
    if "all" in modes:
        modes = ["prefill-stall", "fleet-sweep", "kv-pressure"]

    report: dict[str, Any] = {
        "url": args.url,
        "model": model,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if "prefill-stall" in modes:
        report["prefill_stall"] = await run_prefill_stall(args, model)
    if "fleet-sweep" in modes:
        concurrencies = [int(x) for x in args.concurrencies.split(",") if x.strip()]
        report["fleet_sweep"] = [await run_fleet_rung(args, model, c) for c in concurrencies]
    if "kv-pressure" in modes:
        report["kv_pressure"] = await run_kv_pressure(args, model)

    md = format_markdown(report)
    print(md)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"Wrote JSON receipt to {args.json_out}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Open mixed-workload OpenAI-API benchmark for agentic LLM serving.")
    p.add_argument("--url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible base URL")
    p.add_argument("--model", default=None, help="Model ID (auto-detected from /v1/models if omitted)")
    p.add_argument("--api-key", default=None, help="Optional Bearer token")
    p.add_argument("--mode", default="all", help="Comma-separated: prefill-stall,fleet-sweep,kv-pressure,all")
    p.add_argument("--duration", type=float, default=30.0, help="Seconds per rung / stall test")
    p.add_argument("--max-tokens", type=int, default=256, help="Max output tokens per decode turn")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    p.add_argument("--timeout", type=float, default=180.0, help="Per-request timeout in seconds")
    p.add_argument("--decode-concurrency", type=int, default=32, help="Active decode streams during prefill-stall")
    p.add_argument("--decode-context", type=int, default=2048, help="Approx context tokens per decode worker")
    p.add_argument("--prefill-workers", type=int, default=2, help="Background uncached prefill workers")
    p.add_argument("--prefill-tokens", type=int, default=16384, help="Approx uncached tokens per injected prefill")
    p.add_argument("--prefill-interval", type=float, default=0.5, help="Pause (s) between injected prefills per worker")
    p.add_argument("--concurrencies", default="1,32,64,128,256", help="Concurrency ladder for fleet-sweep")
    p.add_argument("--turns-per-session", type=int, default=4, help="Multi-turn depth per session")
    p.add_argument("--kv-sessions", type=int, default=128, help="Distinct stateful sessions for kv-pressure")
    p.add_argument("--kv-context", type=int, default=32768, help="Approx context tokens per kv-pressure session")
    p.add_argument("--kv-concurrency", type=int, default=64, help="Concurrent requests during kv-pressure")
    p.add_argument("--json-out", default=None, help="Optional path to save full JSON receipt")
    return p


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async(build_parser().parse_args())))
