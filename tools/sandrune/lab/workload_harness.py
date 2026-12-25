#!/usr/bin/env python3
"""TP-12/SV-12/TP-03: Live HTTP Multi-User / Agent-Loop Workload Benchmark Harness."""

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
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

_HERE = Path(__file__).resolve().parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    from . import _lab_common as _lc
except ImportError:
    import _lab_common as _lc  # type: ignore[no-redef]
import roofline_ceiling  # noqa: E402

SCHEMA_VERSION = "sandrune.workload_harness.v1"
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_DEFAULT_SHARED_PREFIX_UNIT = "You are a precise coding assistant. Follow instructions carefully. "


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    return round(ordered[min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))], 3)


def _pos_int(val: Any) -> int:
    return val if isinstance(val, int) and not isinstance(val, bool) and val > 0 else 0


def _build_shared_prefix(target_chars: int) -> str:
    if target_chars <= 0:
        return ""
    return (_DEFAULT_SHARED_PREFIX_UNIT * ((target_chars // len(_DEFAULT_SHARED_PREFIX_UNIT)) + 1))[:target_chars]


def _extract_usage_and_cache(payload: dict[str, Any]) -> tuple[int, int, int]:
    prompt_toks = comp_toks = cached_toks = 0
    usage = payload.get("usage")
    if isinstance(usage, dict):
        prompt_toks = _pos_int(usage.get("prompt_tokens"))
        comp_toks = _pos_int(usage.get("completion_tokens"))
        pd = usage.get("prompt_tokens_details")
        cached_toks = max(_pos_int(pd.get("cached_tokens")) if isinstance(pd, dict) else 0, _pos_int(usage.get("cached_tokens")))
    timings = payload.get("timings")
    if isinstance(timings, dict):
        cached_toks = max(cached_toks, _pos_int(timings.get("cache_n")))
        if prompt_toks == 0 and _pos_int(timings.get("prompt_n")):
            prompt_toks = _pos_int(timings.get("prompt_n")) + cached_toks
        if comp_toks == 0:
            comp_toks = _pos_int(timings.get("predicted_n"))
    return prompt_toks, comp_toks, cached_toks


def _read_linux_temp_c() -> float | None:
    for zfile in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
        try:
            mc = int(zfile.read_text(encoding="utf-8").strip())
            if 0 < mc < 150_000:
                return round(mc / 1000.0, 2)
        except (OSError, ValueError):
            continue
    return None


def read_host_power_sample() -> dict[str, Any]:
    """SV-12: read unprivileged Linux/macOS power/thermal sensors, or report unavailable."""
    os_name = platform.system().lower()
    if os_name == "linux":
        hwmon_root = Path("/sys/class/hwmon")
        if hwmon_root.is_dir():
            for pfile in sorted(hwmon_root.glob("hwmon*/power*_input")):
                try:
                    uw = int(pfile.read_text(encoding="utf-8").strip())
                    if uw > 0:
                        return {"power_sensor": str(pfile), "watts": round(uw / 1_000_000.0, 3), "temp_c": _read_linux_temp_c()}
                except (OSError, ValueError):
                    continue
        rapl = Path("/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj")
        if rapl.is_file():
            try:
                e0 = int(rapl.read_text(encoding="utf-8").strip())
                t0 = time.monotonic()
                time.sleep(0.05)
                e1 = int(rapl.read_text(encoding="utf-8").strip())
                if e1 >= e0:
                    return {"power_sensor": "intel-rapl:0", "watts": round(((e1 - e0) / 1_000_000.0) / max(1e-6, time.monotonic() - t0), 3), "temp_c": _read_linux_temp_c()}
            except (OSError, ValueError):
                pass
        return {"power_sensor": "unavailable", "watts": None, "temp_c": _read_linux_temp_c()}
    if os_name == "darwin":
        try:
            out = subprocess.check_output(["ioreg", "-r", "-c", "AppleSmartBattery", "-l"], text=True, timeout=2, stderr=subprocess.DEVNULL)
            m_mv = re.search(r'"Voltage"\s*=\s*(\d+)', out)
            m_ma = re.search(r'"InstantAmperage"\s*=\s*(-?\d+)', out)
            m_temp = re.search(r'"Temperature"\s*=\s*(\d+)', out)
            temp_c = round(int(m_temp.group(1)) / 100.0, 2) if m_temp else None
            if m_mv and m_ma and int(m_mv.group(1)) > 0 and int(m_ma.group(1)) < 0:
                return {"power_sensor": "ioreg:AppleSmartBattery", "watts": round((int(m_mv.group(1)) * abs(int(m_ma.group(1)))) / 1_000_000.0, 3), "temp_c": temp_c}
            return {"power_sensor": "unavailable", "watts": None, "temp_c": temp_c}
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return {"power_sensor": "unavailable", "watts": None, "temp_c": None}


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
    body: dict[str, Any] = {
        "model": model, "max_tokens": max_tokens, "temperature": 0.0, "stream": stream, "cache_prompt": True
    }
    if endpoint == "/v1/chat/completions":
        body["messages"] = messages
        if stream:
            body["stream_options"] = {"include_usage": True}
    else:
        body["prompt"] = prompt_text
    raw_req = json.dumps(body, ensure_ascii=True, allow_nan=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
        "Content-Length": str(len(raw_req)),
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    conn = _lc.open_http_conn(scheme, host, port, timeout_s)
    t0 = time.monotonic()
    ttft_ms: float | None = None
    prompt_toks = comp_toks = cached_toks = chunk_toks = status = 0
    error = ""
    try:
        conn.request("POST", f"{base_path}{endpoint}", body=raw_req, headers=headers)
        resp = conn.getresponse()
        status = int(resp.status)
        if status >= 400:
            error = f"HTTP {status}: {resp.read(4096).decode('utf-8', 'replace')[:120]}"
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
                prompt_toks, comp_toks, cached_toks = max(prompt_toks, pt), max(comp_toks, ct), max(cached_toks, kt)
                choices = ev.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    ch0 = choices[0]
                    piece = str((ch0.get("delta") or {}).get("content") or (ch0.get("delta") or {}).get("reasoning_content") or "") if isinstance(ch0.get("delta"), dict) else (ch0["text"] if isinstance(ch0.get("text"), str) else "")
                    if piece:
                        if ttft_ms is None:
                            ttft_ms = (time.monotonic() - t0) * 1000.0
                        chunk_toks += 1
        else:
            parsed = json.loads(resp.read(_MAX_RESPONSE_BYTES).decode("utf-8"))
            if isinstance(parsed, dict):
                prompt_toks, comp_toks, cached_toks = _extract_usage_and_cache(parsed)
                if comp_toks == 0:
                    choices = parsed.get("choices")
                    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                        ch0 = choices[0]
                        text = str((ch0.get("message") or {}).get("content") or "") if isinstance(ch0.get("message"), dict) else (ch0["text"] if isinstance(ch0.get("text"), str) else "")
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
    return {
        "ok": (200 <= status < 300) and not error,
        "status": status, "error": error,
        "ttft_ms": round(ttft_ms, 3) if ttft_ms is not None else None,
        "latency_ms": round(latency_ms, 3),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks if comp_toks > 0 else chunk_toks,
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
    if gguf_path is None or device_bw_gbs is None or active_params_b is None:
        return {"status": "unavailable", "reason": "supply --gguf, --device-bw-gbs, and --active-params-b for W/K/A roof attribution", "efficiency_pct": None, "coupled_roof_tps": None, "bottleneck_shares": None}
    if device_bw_gbs <= 0.0 or active_params_b <= 0.0:
        raise ValueError("device_bw_gbs and active_params_b must be > 0")
    model = roofline_ceiling.load_model_spec_from_gguf(gguf_path, active_params_b=active_params_b)
    anchor = roofline_ceiling.DeviceAnchor(
        id="bench_device", label="Benchmark device", bw_gbs=float(device_bw_gbs), bw_is_empirical=True,
        compute_tflops=float(device_compute_tflops) if device_compute_tflops is not None else None,
        compute_is_measured=device_compute_tflops is not None, ram_gib=0.0,
        bw_source="caller-supplied", compute_source="caller-supplied" if device_compute_tflops is not None else "unavailable",
    )
    roof = roofline_ceiling.evaluate_roof(anchor, model, {"ctx": int(ctx), "kv_type": str(kv_type), "prefix_hit": float(prefix_hit_rate), "gen_tokens": int(gen_tokens)})
    roof_tps = float(roof["coupled_roof_tps"])
    return {
        "status": "ok", "coupled_roof_tps": roof_tps, "bw_roof_tps": roof.get("bw_roof_tps"),
        "efficiency_pct": round((achieved_tps / roof_tps) * 100.0, 2) if roof_tps > 0.0 else None,
        "bottleneck_shares": roof.get("bottleneck_shares"), "component_ms": roof.get("component_ms"),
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
    _lc.require_int(concurrency, "concurrency", min_value=1, max_value=128)
    _lc.require_int(turns, "turns", min_value=1, max_value=64)
    _lc.require_int(shared_prefix_chars, "shared_prefix_chars", min_value=0)
    _lc.require_int(max_tokens, "max_tokens", min_value=1)
    if endpoint not in ("/v1/chat/completions", "/v1/completions"):
        raise ValueError(f"unsupported endpoint: {endpoint}")
    scheme, host, port, base_path = _lc.parse_base_url(url, label="url")
    model_s = _lc.reject_control_chars(model, "model", require_nonempty=True)
    shared_prefix = _build_shared_prefix(shared_prefix_chars)
    p_reader = power_reader if power_reader is not None else read_host_power_sample
    p_before = p_reader()
    t_wall0 = time.monotonic()

    def _run_user(user_idx: int) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        history = [{"role": "system", "content": shared_prefix}] if shared_prefix else []
        for turn_idx in range(turns):
            user_msg = f"user={user_idx} turn={turn_idx}: summarize briefly."
            rec = _execute_one_turn(
                scheme=scheme, host=host, port=port, base_path=base_path, endpoint=endpoint, model=model_s,
                messages=[*history, {"role": "user", "content": user_msg}],
                prompt_text=f"{shared_prefix}\n{user_msg}" if shared_prefix else user_msg,
                max_tokens=max_tokens, stream=stream, api_key=api_key, timeout_s=timeout_s,
            )
            rec["user_idx"], rec["turn_idx"] = user_idx, turn_idx
            results.append(rec)
            history.extend(({"role": "user", "content": user_msg}, {"role": "assistant", "content": "ok"}))
        return results

    all_records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for fut in [pool.submit(_run_user, u) for u in range(concurrency)]:
            all_records.extend(fut.result())

    wall_s = max(1e-6, time.monotonic() - t_wall0)
    p_after = p_reader()
    ok_recs = [r for r in all_records if r["ok"]]
    ttfts = [float(r["ttft_ms"]) for r in ok_recs if r["ttft_ms"] is not None]
    lats = [float(r["latency_ms"]) for r in ok_recs]
    total_prompt = sum(int(r["prompt_tokens"]) for r in ok_recs)
    total_comp = sum(int(r["completion_tokens"]) for r in ok_recs)
    total_cached = sum(int(r["cached_tokens"]) for r in ok_recs)
    cache_hit_rate = round(min(1.0, total_cached / float(total_prompt)), 4) if total_prompt > 0 else 0.0
    agg_tps = round(total_comp / wall_s, 3)

    watts_samples = [
        float(s["watts"]) for s in (p_before, p_after)
        if isinstance(s, dict) and isinstance(s.get("watts"), (int, float)) and not isinstance(s.get("watts"), bool) and s["watts"] > 0
    ]
    avg_watts = round(sum(watts_samples) / len(watts_samples), 3) if watts_samples else None
    joules = (avg_watts * wall_s) if avg_watts is not None else None
    sensor_name = "unavailable" if avg_watts is None else str(p_after.get("power_sensor") or p_before.get("power_sensor") or "unavailable")
    return {
        "schema": SCHEMA_VERSION,
        "target": {"url": url, "endpoint": endpoint, "model": model_s, "stream": stream},
        "config": {"concurrency": concurrency, "turns": turns, "shared_prefix_chars": shared_prefix_chars, "max_tokens": max_tokens},
        "requests": {"total": len(all_records), "ok": len(ok_recs), "errors": len(all_records) - len(ok_recs), "wall_s": round(wall_s, 4)},
        "ttft_mode": "stream_first_delta" if stream else "non_stream_e2e",
        "ttft_ms": {"p50": _percentile(ttfts, 50), "p95": _percentile(ttfts, 95), "p99": _percentile(ttfts, 99)},
        "latency_ms": {"p50": _percentile(lats, 50), "p95": _percentile(lats, 95), "p99": _percentile(lats, 99)},
        "tokens": {"prompt_tokens": total_prompt, "completion_tokens": total_comp, "cached_tokens": total_cached},
        "aggregate_tok_per_sec": agg_tps,
        "prefix_cache_hit_rate": cache_hit_rate,
        "requests_with_cache_hit": sum(1 for r in ok_recs if int(r["cached_tokens"]) > 0),
        "wka_roofline": compute_wka_attribution(
            achieved_tps=agg_tps, prefix_hit_rate=cache_hit_rate, gguf_path=gguf_path, device_bw_gbs=device_bw_gbs,
            device_compute_tflops=device_compute_tflops, active_params_b=active_params_b, ctx=ctx, kv_type=kv_type, gen_tokens=max_tokens,
        ),
        "energy": {
            "power_sensor": sensor_name,
            "watts": avg_watts,
            "joules": round(joules, 4) if joules is not None else None,
            "tokens_per_joule": round(total_comp / joules, 4) if (joules and total_comp > 0) else None,
            "temp_c": p_after.get("temp_c") if p_after.get("temp_c") is not None else p_before.get("temp_c"),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TP-12/SV-12/TP-03 SandRunes workload benchmark harness")
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--turns", type=int, default=2)
    ap.add_argument("--shared-prefix-chars", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--endpoint", choices=("/v1/chat/completions", "/v1/completions"), default="/v1/chat/completions")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--timeout-s", type=float, default=60.0)
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--device-bw-gbs", type=float, default=None)
    ap.add_argument("--device-compute-tflops", type=float, default=None)
    ap.add_argument("--active-params-b", type=float, default=None)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--kv-type", default="f16")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    api_key = os.environ.get(args.api_key_env, "").strip() if args.api_key_env else None
    report = run_workload(
        url=args.url, model=args.model, concurrency=args.concurrency, turns=args.turns,
        shared_prefix_chars=args.shared_prefix_chars, max_tokens=args.max_tokens, endpoint=args.endpoint,
        stream=args.stream, api_key=api_key or None, timeout_s=args.timeout_s, gguf_path=args.gguf,
        device_bw_gbs=args.device_bw_gbs, device_compute_tflops=args.device_compute_tflops,
        active_params_b=args.active_params_b, ctx=args.ctx, kv_type=args.kv_type,
    )
    if args.json:
        print(_lc.serialize_json_strict(report, trailing_nl=False))
    else:
        print(
            f"ok={report['requests']['ok']}/{report['requests']['total']} "
            f"ttft_p50={report['ttft_ms']['p50']}ms ttft_p95={report['ttft_ms']['p95']}ms "
            f"ttft_p99={report['ttft_ms']['p99']}ms tok/s={report['aggregate_tok_per_sec']} "
            f"cache_hit={report['prefix_cache_hit_rate']:.2%} power={report['energy']['power_sensor']}"
        )
    return 0 if report["requests"]["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
