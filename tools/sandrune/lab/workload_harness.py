#!/usr/bin/env python3
"""
TP-12 + SV-12 + TP-03:
Live HTTP Multi-User / Agent-Loop Workload Benchmark Harness for SandRunes.

Measures against any OpenAI-compatible HTTP endpoint:
  - p50 / p95 / p99 TTFT (streaming first-delta time, or honest e2e fallback)
  - p50 / p95 / p99 end-to-end latency
  - aggregate tok/s across concurrent users and multi-turn shared prefixes
  - prefix cache hit rate (cache_n / prompt_tokens_details.cached_tokens)
  - TP-03: W/K/A roofline efficiency & bottleneck attribution via roofline_ceiling
  - SV-12: thermal/power tokens-per-Joule from readable Linux/macOS sensors,
           or honest power_sensor="unavailable" when no unprivileged sensor exists.

Pure Python 3 standard library -- zero third-party dependencies.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import math
import os
from pathlib import Path
import platform
import re
import ssl
import subprocess
import sys
import time
from typing import Any, Callable, Sequence
import urllib.parse

_HERE = Path(__file__).resolve().parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import roofline_ceiling  # noqa: E402

SCHEMA_VERSION = "sandrune.workload_harness.v1"
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_DEFAULT_SHARED_PREFIX_UNIT = "You are a precise coding assistant. Follow instructions carefully. "


def _reject_control_chars(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{label} contains invalid control characters")
    return value


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return round(ordered[idx], 3)


def _parse_base_url(url: str) -> tuple[str, str, int, str]:
    clean = _reject_control_chars(url, "url").rstrip("/")
    parsed = urllib.parse.urlsplit(clean)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme: {parsed.scheme!r}")
    if not parsed.hostname:
        raise ValueError("URL must include a hostname")
    port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")
    return parsed.scheme, parsed.hostname, port, base_path


def _open_http_conn(scheme: str, host: str, port: int, timeout_s: float) -> http.client.HTTPConnection:
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout_s, context=ssl.create_default_context())
    return http.client.HTTPConnection(host, port, timeout=timeout_s)


def _build_shared_prefix(target_chars: int) -> str:
    if target_chars <= 0:
        return ""
    reps = (target_chars // len(_DEFAULT_SHARED_PREFIX_UNIT)) + 1
    return (_DEFAULT_SHARED_PREFIX_UNIT * reps)[:target_chars]


def _extract_usage_and_cache(payload: dict[str, Any]) -> tuple[int, int, int]:
    """Return (prompt_tokens, completion_tokens, cached_tokens) from OpenAI or llama.cpp JSON."""
    prompt_toks = 0
    comp_toks = 0
    cached_toks = 0
    usage = payload.get("usage")
    if isinstance(usage, dict):
        pt = usage.get("prompt_tokens")
        ct = usage.get("completion_tokens")
        if isinstance(pt, int) and not isinstance(pt, bool) and pt > 0:
            prompt_toks = pt
        if isinstance(ct, int) and not isinstance(ct, bool) and ct > 0:
            comp_toks = ct
        pd = usage.get("prompt_tokens_details")
        if isinstance(pd, dict):
            kt = pd.get("cached_tokens")
            if isinstance(kt, int) and not isinstance(kt, bool) and kt > 0:
                cached_toks = max(cached_toks, kt)
        direct_cached = usage.get("cached_tokens")
        if isinstance(direct_cached, int) and not isinstance(direct_cached, bool) and direct_cached > 0:
            cached_toks = max(cached_toks, direct_cached)
    timings = payload.get("timings")
    if isinstance(timings, dict):
        cache_n = timings.get("cache_n")
        if isinstance(cache_n, int) and not isinstance(cache_n, bool) and cache_n > 0:
            cached_toks = max(cached_toks, cache_n)
        if prompt_toks == 0:
            pe = timings.get("prompt_n")
            if isinstance(pe, int) and not isinstance(pe, bool) and pe > 0:
                prompt_toks = pe + cached_toks
        if comp_toks == 0:
            pred = timings.get("predicted_n")
            if isinstance(pred, int) and not isinstance(pred, bool) and pred > 0:
                comp_toks = pred
    return prompt_toks, comp_toks, cached_toks


def read_host_power_sample() -> dict[str, Any]:
    """SV-12: read unprivileged Linux/macOS power/thermal sensors, or report unavailable honestly."""
    os_name = platform.system().lower()
    if os_name == "linux":
        # Prefer hwmon power*_input (microwatts -> watts).
        hwmon_root = Path("/sys/class/hwmon")
        if hwmon_root.is_dir():
            for pfile in sorted(hwmon_root.glob("hwmon*/power*_input")):
                try:
                    uw = int(pfile.read_text(encoding="utf-8").strip())
                    if uw > 0:
                        return {
                            "power_sensor": str(pfile),
                            "watts": round(uw / 1_000_000.0, 3),
                            "temp_c": _read_linux_temp_c(),
                        }
                except (OSError, ValueError):
                    continue
        # Fallback: RAPL cumulative microjoules snapshot (needs two reads for watts).
        rapl = Path("/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj")
        if rapl.is_file():
            try:
                e0 = int(rapl.read_text(encoding="utf-8").strip())
                t0 = time.monotonic()
                time.sleep(0.05)
                e1 = int(rapl.read_text(encoding="utf-8").strip())
                dt = max(1e-6, time.monotonic() - t0)
                if e1 >= e0:
                    return {
                        "power_sensor": "intel-rapl:0",
                        "watts": round(((e1 - e0) / 1_000_000.0) / dt, 3),
                        "temp_c": _read_linux_temp_c(),
                    }
            except (OSError, ValueError):
                pass
        temp_c = _read_linux_temp_c()
        return {"power_sensor": "unavailable", "watts": None, "temp_c": temp_c}

    if os_name == "darwin":
        # Unprivileged ioreg thermal/power check (never invokes sudo powermetrics).
        try:
            out = subprocess.check_output(
                ["ioreg", "-r", "-c", "AppleSmartBattery", "-l"],
                text=True,
                timeout=2,
                stderr=subprocess.DEVNULL,
            )
            m_mv = re.search(r'"Voltage"\s*=\s*(\d+)', out)
            m_ma = re.search(r'"InstantAmperage"\s*=\s*(-?\d+)', out)
            m_temp = re.search(r'"Temperature"\s*=\s*(\d+)', out)
            temp_c = round(int(m_temp.group(1)) / 100.0, 2) if m_temp else None
            if m_mv and m_ma:
                mv = int(m_mv.group(1))
                ma = int(m_ma.group(1))
                # Negative amperage means discharging on battery.
                if mv > 0 and ma < 0:
                    watts = (mv * abs(ma)) / 1_000_000.0
                    return {
                        "power_sensor": "ioreg:AppleSmartBattery",
                        "watts": round(watts, 3),
                        "temp_c": temp_c,
                    }
            return {"power_sensor": "unavailable", "watts": None, "temp_c": temp_c}
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

    return {"power_sensor": "unavailable", "watts": None, "temp_c": None}


def _read_linux_temp_c() -> float | None:
    for zfile in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
        try:
            mc = int(zfile.read_text(encoding="utf-8").strip())
            if 0 < mc < 150_000:
                return round(mc / 1000.0, 2)
        except (OSError, ValueError):
            continue
    return None


def _execute_one_turn(
    *,
    scheme: str,
    host: str,
    port: int,
    base_path: str,
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    prompt_text: str,
    max_tokens: int,
    stream: bool,
    api_key: str | None,
    timeout_s: float,
) -> dict[str, Any]:
    path = f"{base_path}{endpoint}"
    if endpoint == "/v1/chat/completions":
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": stream,
            "cache_prompt": True,
        }
        if stream:
            body["stream_options"] = {"include_usage": True}
    else:
        body = {
            "model": model,
            "prompt": prompt_text,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": stream,
            "cache_prompt": True,
        }

    raw_req = json.dumps(body, ensure_ascii=True, allow_nan=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
        "Content-Length": str(len(raw_req)),
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn = _open_http_conn(scheme, host, port, timeout_s)
    t0 = time.monotonic()
    ttft_ms: float | None = None
    prompt_toks = 0
    comp_toks = 0
    cached_toks = 0
    chunk_toks = 0
    error = ""
    status = 0
    try:
        conn.request("POST", path, body=raw_req, headers=headers)
        resp = conn.getresponse()
        status = int(resp.status)
        if status >= 400:
            err_raw = resp.read(4096).decode("utf-8", "replace")
            error = f"HTTP {status}: {err_raw[:120]}"
        elif stream:
            seen_bytes = 0
            while True:
                line = resp.readline(65536)
                if not line:
                    break
                seen_bytes += len(line)
                if seen_bytes > _MAX_RESPONSE_BYTES:
                    error = "response byte limit exceeded"
                    break
                s = line.decode("utf-8", "replace").strip()
                if not s.startswith("data:"):
                    continue
                data_s = s[5:].strip()
                if data_s == "[DONE]":
                    break
                try:
                    ev = json.loads(data_s)
                except ValueError:
                    continue
                if not isinstance(ev, dict):
                    continue
                pt, ct, kt = _extract_usage_and_cache(ev)
                prompt_toks = max(prompt_toks, pt)
                comp_toks = max(comp_toks, ct)
                cached_toks = max(cached_toks, kt)
                choices = ev.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    ch0 = choices[0]
                    piece = ""
                    if isinstance(ch0.get("delta"), dict):
                        piece = str(ch0["delta"].get("content") or ch0["delta"].get("reasoning_content") or "")
                    elif isinstance(ch0.get("text"), str):
                        piece = ch0["text"]
                    if piece:
                        if ttft_ms is None:
                            ttft_ms = (time.monotonic() - t0) * 1000.0
                        chunk_toks += 1
        else:
            raw_resp = resp.read(_MAX_RESPONSE_BYTES)
            parsed = json.loads(raw_resp.decode("utf-8"))
            if isinstance(parsed, dict):
                prompt_toks, comp_toks, cached_toks = _extract_usage_and_cache(parsed)
                if comp_toks == 0:
                    choices = parsed.get("choices")
                    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                        ch0 = choices[0]
                        text = ""
                        if isinstance(ch0.get("message"), dict):
                            text = str(ch0["message"].get("content") or "")
                        elif isinstance(ch0.get("text"), str):
                            text = ch0["text"]
                        if text:
                            comp_toks = max(1, len(text) // 4)
        resp.close()
    except (OSError, http.client.HTTPException, ValueError) as exc:
        error = str(exc)[:160]
    finally:
        try:
            conn.close()
        except OSError:
            pass

    latency_ms = (time.monotonic() - t0) * 1000.0
    if ttft_ms is None and not error:
        ttft_ms = latency_ms
    eff_comp_toks = comp_toks if comp_toks > 0 else chunk_toks
    return {
        "ok": (200 <= status < 300) and not error,
        "status": status,
        "error": error,
        "ttft_ms": round(ttft_ms, 3) if ttft_ms is not None else None,
        "latency_ms": round(latency_ms, 3),
        "prompt_tokens": prompt_toks,
        "completion_tokens": eff_comp_toks,
        "cached_tokens": cached_toks,
    }


def compute_wka_attribution(
    *,
    achieved_tps: float,
    prefix_hit_rate: float,
    gguf_path: str | Path | None = None,
    device_bw_gbs: float | None = None,
    device_compute_tflops: float | None = None,
    active_params_b: float | None = None,
    ctx: int = 8192,
    kv_type: str = "f16",
    gen_tokens: int = 128,
) -> dict[str, Any]:
    """TP-03: compute achieved tok/s vs coupled W/K/A roofline efficiency."""
    if gguf_path is None or device_bw_gbs is None or active_params_b is None:
        return {
            "status": "unavailable",
            "reason": "supply --gguf, --device-bw-gbs, and --active-params-b for W/K/A roof attribution",
            "efficiency_pct": None,
            "coupled_roof_tps": None,
            "bottleneck_shares": None,
        }
    if device_bw_gbs <= 0.0 or active_params_b <= 0.0:
        raise ValueError("device_bw_gbs and active_params_b must be > 0")
    model = roofline_ceiling.load_model_spec_from_gguf(gguf_path, active_params_b=active_params_b)
    anchor = roofline_ceiling.DeviceAnchor(
        id="bench_device",
        label="Benchmark device",
        bw_gbs=float(device_bw_gbs),
        bw_is_empirical=True,
        compute_tflops=float(device_compute_tflops) if device_compute_tflops is not None else None,
        compute_is_measured=device_compute_tflops is not None,
        ram_gib=0.0,
        bw_source="caller-supplied",
        compute_source="caller-supplied" if device_compute_tflops is not None else "unavailable",
    )
    roof = roofline_ceiling.evaluate_roof(
        anchor,
        model,
        {
            "ctx": int(ctx),
            "kv_type": str(kv_type),
            "prefix_hit": float(prefix_hit_rate),
            "gen_tokens": int(gen_tokens),
        },
    )
    roof_tps = float(roof["coupled_roof_tps"])
    eff_pct = round((achieved_tps / roof_tps) * 100.0, 2) if roof_tps > 0.0 else None
    return {
        "status": "ok",
        "coupled_roof_tps": roof_tps,
        "bw_roof_tps": roof.get("bw_roof_tps"),
        "efficiency_pct": eff_pct,
        "bottleneck_shares": roof.get("bottleneck_shares"),
        "component_ms": roof.get("component_ms"),
    }


def run_workload(
    *,
    url: str,
    model: str,
    concurrency: int = 1,
    turns: int = 1,
    shared_prefix_chars: int = 0,
    max_tokens: int = 64,
    endpoint: str = "/v1/chat/completions",
    stream: bool = False,
    api_key: str | None = None,
    timeout_s: float = 60.0,
    gguf_path: str | Path | None = None,
    device_bw_gbs: float | None = None,
    device_compute_tflops: float | None = None,
    active_params_b: float | None = None,
    ctx: int = 8192,
    kv_type: str = "f16",
    power_reader: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run a concurrent multi-turn workload and return latency, cache, W/K/A, and power metrics."""
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or not (1 <= concurrency <= 128):
        raise ValueError("concurrency must be an integer in [1, 128]")
    if isinstance(turns, bool) or not isinstance(turns, int) or not (1 <= turns <= 64):
        raise ValueError("turns must be an integer in [1, 64]")
    if isinstance(shared_prefix_chars, bool) or not isinstance(shared_prefix_chars, int) or shared_prefix_chars < 0:
        raise ValueError("shared_prefix_chars must be a non-negative integer")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    if endpoint not in ("/v1/chat/completions", "/v1/completions"):
        raise ValueError(f"unsupported endpoint: {endpoint}")

    scheme, host, port, base_path = _parse_base_url(url)
    model_s = _reject_control_chars(model, "model")
    shared_prefix = _build_shared_prefix(shared_prefix_chars)
    p_reader = power_reader if power_reader is not None else read_host_power_sample

    p_before = p_reader()
    t_wall0 = time.monotonic()

    def _run_user(user_idx: int) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        history: list[dict[str, str]] = []
        if shared_prefix:
            history.append({"role": "system", "content": shared_prefix})
        for turn_idx in range(turns):
            user_msg = f"user={user_idx} turn={turn_idx}: summarize briefly."
            messages = [*history, {"role": "user", "content": user_msg}]
            prompt_text = f"{shared_prefix}\n{user_msg}" if shared_prefix else user_msg
            rec = _execute_one_turn(
                scheme=scheme,
                host=host,
                port=port,
                base_path=base_path,
                endpoint=endpoint,
                model=model_s,
                messages=messages,
                prompt_text=prompt_text,
                max_tokens=max_tokens,
                stream=stream,
                api_key=api_key,
                timeout_s=timeout_s,
            )
            rec["user_idx"] = user_idx
            rec["turn_idx"] = turn_idx
            results.append(rec)
            history.append({"role": "user", "content": user_msg})
            history.append({"role": "assistant", "content": "ok"})
        return results

    all_records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_run_user, u) for u in range(concurrency)]
        for fut in futs:
            all_records.extend(fut.result())

    wall_s = max(1e-6, time.monotonic() - t_wall0)
    p_after = p_reader()

    ok_recs = [r for r in all_records if r["ok"]]
    err_recs = [r for r in all_records if not r["ok"]]
    ttfts = [float(r["ttft_ms"]) for r in ok_recs if r["ttft_ms"] is not None]
    lats = [float(r["latency_ms"]) for r in ok_recs]
    total_prompt = sum(int(r["prompt_tokens"]) for r in ok_recs)
    total_comp = sum(int(r["completion_tokens"]) for r in ok_recs)
    total_cached = sum(int(r["cached_tokens"]) for r in ok_recs)
    cache_hit_rate = round(min(1.0, total_cached / float(total_prompt)), 4) if total_prompt > 0 else 0.0
    agg_tps = round(total_comp / wall_s, 3)
    req_with_cache = sum(1 for r in ok_recs if int(r["cached_tokens"]) > 0)

    watts_samples = [
        float(s["watts"])
        for s in (p_before, p_after)
        if isinstance(s, dict) and isinstance(s.get("watts"), (int, float)) and not isinstance(s.get("watts"), bool) and s["watts"] > 0
    ]
    avg_watts = round(sum(watts_samples) / len(watts_samples), 3) if watts_samples else None
    joules = (avg_watts * wall_s) if avg_watts is not None else None
    tok_per_joule = round(total_comp / joules, 4) if (joules is not None and joules > 0.0 and total_comp > 0) else None
    sensor_name = str(p_after.get("power_sensor") or p_before.get("power_sensor") or "unavailable")
    if avg_watts is None:
        sensor_name = "unavailable"
    temp_c = p_after.get("temp_c") if p_after.get("temp_c") is not None else p_before.get("temp_c")

    wka = compute_wka_attribution(
        achieved_tps=agg_tps,
        prefix_hit_rate=cache_hit_rate,
        gguf_path=gguf_path,
        device_bw_gbs=device_bw_gbs,
        device_compute_tflops=device_compute_tflops,
        active_params_b=active_params_b,
        ctx=ctx,
        kv_type=kv_type,
        gen_tokens=max_tokens,
    )

    return {
        "schema": SCHEMA_VERSION,
        "target": {"url": url, "endpoint": endpoint, "model": model_s, "stream": stream},
        "config": {
            "concurrency": concurrency,
            "turns": turns,
            "shared_prefix_chars": shared_prefix_chars,
            "max_tokens": max_tokens,
        },
        "requests": {
            "total": len(all_records),
            "ok": len(ok_recs),
            "errors": len(err_recs),
            "wall_s": round(wall_s, 4),
        },
        "ttft_mode": "stream_first_delta" if stream else "non_stream_e2e",
        "ttft_ms": {
            "p50": _percentile(ttfts, 50),
            "p95": _percentile(ttfts, 95),
            "p99": _percentile(ttfts, 99),
        },
        "latency_ms": {
            "p50": _percentile(lats, 50),
            "p95": _percentile(lats, 95),
            "p99": _percentile(lats, 99),
        },
        "tokens": {
            "prompt_tokens": total_prompt,
            "completion_tokens": total_comp,
            "cached_tokens": total_cached,
        },
        "aggregate_tok_per_sec": agg_tps,
        "prefix_cache_hit_rate": cache_hit_rate,
        "requests_with_cache_hit": req_with_cache,
        "wka_roofline": wka,
        "energy": {
            "power_sensor": sensor_name,
            "watts": avg_watts,
            "joules": round(joules, 4) if joules is not None else None,
            "tokens_per_joule": tok_per_joule,
            "temp_c": temp_c,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TP-12/SV-12/TP-03 SandRunes workload benchmark harness")
    parser.add_argument("--url", required=True, help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8080)")
    parser.add_argument("--model", required=True, help="Model name")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--turns", type=int, default=2)
    parser.add_argument("--shared-prefix-chars", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--endpoint", choices=("/v1/chat/completions", "/v1/completions"), default="/v1/chat/completions")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--api-key-env", default=None, help="Env var holding optional bearer token")
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--gguf", default=None, help="Optional GGUF for TP-03 W/K/A roof attribution")
    parser.add_argument("--device-bw-gbs", type=float, default=None)
    parser.add_argument("--device-compute-tflops", type=float, default=None)
    parser.add_argument("--active-params-b", type=float, default=None)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--kv-type", default="f16")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    api_key = os.environ.get(args.api_key_env, "").strip() if args.api_key_env else None
    report = run_workload(
        url=args.url,
        model=args.model,
        concurrency=args.concurrency,
        turns=args.turns,
        shared_prefix_chars=args.shared_prefix_chars,
        max_tokens=args.max_tokens,
        endpoint=args.endpoint,
        stream=args.stream,
        api_key=api_key or None,
        timeout_s=args.timeout_s,
        gguf_path=args.gguf,
        device_bw_gbs=args.device_bw_gbs,
        device_compute_tflops=args.device_compute_tflops,
        active_params_b=args.active_params_b,
        ctx=args.ctx,
        kv_type=args.kv_type,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(
            f"ok={report['requests']['ok']}/{report['requests']['total']} "
            f"ttft_p50={report['ttft_ms']['p50']}ms ttft_p95={report['ttft_ms']['p95']}ms "
            f"ttft_p99={report['ttft_ms']['p99']}ms "
            f"tok/s={report['aggregate_tok_per_sec']} "
            f"cache_hit={report['prefix_cache_hit_rate']:.2%} "
            f"power={report['energy']['power_sensor']}"
        )
    return 0 if report["requests"]["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
