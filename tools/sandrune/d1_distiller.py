#!/usr/bin/env python3
"""Jetson d1-2b / fast-peer Structured Pre-Distiller client.

Compresses large raw logs, test failures, or repo diffs (up to 20K+ chars)
into a bounded structured JSON payload using either:
  - Native lfm2-d1 decision model endpoint (`POST /v1/systemone`), when the
    target advertises `output_modalities: ["decisions"]`, or
  - OpenAI-compatible `POST /v1/chat/completions` with strict `response_format`
    `json_schema` (driving LLGuidance + speculative decoding fast-forward).

Pure Python 3 standard library. Enforces mesh host validation and DNS pinning
via `mesh.resolve_and_pin_mesh_host` (fail-closed against public/metadata IPs).
"""
from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
import urllib.parse
from typing import Any, Callable

try:
    from . import mesh  # type: ignore[import-not-found]
except ImportError:
    import mesh  # type: ignore[no-redef]


SCHEMA = "sandrune.d1_distiller.v1"
DEFAULT_MAX_INPUT_CHARS = 24_000
DEFAULT_MAX_OUTPUT_TOKENS = 512
DEFAULT_TIMEOUT_S = 30.0

DEFAULT_DISTILL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["pass", "fail", "warn", "unknown"]},
        "summary": {"type": "string"},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "line": {"type": "integer"},
                    "severity": {"type": "string", "enum": ["P0", "P1", "P2"]},
                    "message": {"type": "string"},
                },
                "required": ["file", "line", "severity", "message"],
                "additionalProperties": False,
            },
        },
        "next_action": {"type": "string"},
    },
    "required": ["status", "summary", "issues", "next_action"],
    "additionalProperties": False,
}


def _reject_control_chars(value: str, field: str) -> str:
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{field} must not contain control characters")
    return value


def _parse_base_url(base_url: str) -> tuple[str, str, int, str]:
    raw = _reject_control_chars(str(base_url or "").strip(), "base_url")
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported scheme in base_url: {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise ValueError("base_url must not contain embedded credentials")
    if not parsed.hostname:
        raise ValueError("base_url must include a host")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    pinned = mesh.resolve_and_pin_mesh_host(parsed.hostname, port)
    prefix = parsed.path.rstrip("/")
    return parsed.scheme, pinned["pinned_ip"], port, prefix


def _http_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    scheme, pinned_ip, port, prefix = _parse_base_url(base_url)
    conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(pinned_ip, port, timeout=max(1.0, float(timeout_s)))
    req_headers = {"Accept": "application/json"}
    body_bytes = None
    if payload is not None:
        body_bytes = json.dumps(payload, ensure_ascii=True, allow_nan=False).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    try:
        conn.request(method, prefix + path, body=body_bytes, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read(2 * 1024 * 1024)
        status = int(resp.status)
    finally:
        conn.close()
    try:
        data = json.loads(raw.decode("utf-8", errors="replace")) if raw else {}
    except json.JSONDecodeError:
        data = {"raw": raw.decode("utf-8", errors="replace")[:512]}
    if not isinstance(data, dict):
        data = {"data": data}
    return status, data


def detect_peer_mode(
    base_url: str,
    *,
    timeout_s: float = 5.0,
    http_fn: Callable[..., tuple[int, dict[str, Any]]] = _http_json,
) -> dict[str, Any]:
    """Inspect /v1/models to decide between native /v1/systemone and json_schema chat."""
    status, data = http_fn(base_url, "GET", "/v1/models", None, timeout_s=timeout_s)
    if status != 200:
        raise RuntimeError(f"/v1/models returned HTTP {status}")
    models = data.get("data") or data.get("models") or []
    first = models[0] if isinstance(models, list) and models else {}
    model_id = str(first.get("id") or first.get("name") or "")
    arch = first.get("architecture") if isinstance(first, dict) else {}
    modalities = arch.get("output_modalities") if isinstance(arch, dict) else []
    is_decision = (
        isinstance(modalities, list) and "decisions" in modalities
    ) or ("d1-" in model_id.lower())
    return {
        "model": model_id or "auto",
        "mode": "systemone" if is_decision else "json_schema_chat",
        "output_modalities": list(modalities) if isinstance(modalities, list) else [],
    }


def truncate_log_window(raw_text: str, max_chars: int = DEFAULT_MAX_INPUT_CHARS) -> tuple[str, bool]:
    """Keep head + tail of oversized logs so both header and final traceback survive."""
    cap = max(512, int(max_chars))
    if len(raw_text) <= cap:
        return raw_text, False
    head = cap // 3
    tail = cap - head - 32
    clipped = raw_text[:head] + "\n...[truncated middle]...\n" + raw_text[-tail:]
    return clipped, True


def distill_text(
    raw_text: str,
    *,
    base_url: str,
    task: str = "triage",
    schema: dict[str, Any] | None = None,
    actions: list[str] | None = None,
    max_input_chars: int = DEFAULT_MAX_INPUT_CHARS,
    max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    priority: str = "batch",
    mode: str = "auto",
    model: str | None = None,
    http_fn: Callable[..., tuple[int, dict[str, Any]]] = _http_json,
) -> dict[str, Any]:
    """Pre-distill raw logs/text into a compact structured JSON receipt."""
    t0 = time.monotonic()
    clipped, was_truncated = truncate_log_window(str(raw_text or ""), max_input_chars)
    resolved_mode = mode
    resolved_model = model or ""
    if resolved_mode == "auto":
        probe = detect_peer_mode(base_url, timeout_s=min(timeout_s, 10.0), http_fn=http_fn)
        resolved_mode = probe["mode"]
        if not resolved_model:
            resolved_model = probe["model"]

    req_headers = {"X-Sandrune-Priority": str(priority or "batch")}

    if resolved_mode == "systemone":
        action_list = actions or ["pass", "fail_compile", "fail_test", "fail_infra", "needs_human"]
        criteria = {str(act): None for act in action_list if str(act).strip()}
        if not criteria:
            criteria = {"pass": None, "fail_test": None, "needs_human": None}
        sysone_body = {
            "state": {
                "task": task,
                "truncated": was_truncated,
                "input_chars": len(raw_text or ""),
                "excerpt": clipped,
            },
            "questions": {
                "outcome": {
                    "type": "choice",
                    "instructions": f"Classify outcome for task: {task}",
                    "criteria": criteria,
                },
            },
        }
        status, resp = http_fn(
            base_url,
            "POST",
            "/v1/systemone",
            sysone_body,
            timeout_s=timeout_s,
            headers=req_headers,
        )
        if status != 200:
            raise RuntimeError(f"/v1/systemone returned HTTP {status}: {resp}")
        return {
            "schema": SCHEMA,
            "mode": "systemone",
            "model": resolved_model or "d1-2b",
            "input_chars": len(raw_text or ""),
            "sent_chars": len(clipped),
            "truncated": was_truncated,
            "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "structured": resp,
        }

    if resolved_mode != "json_schema_chat":
        raise ValueError(f"unsupported distiller mode: {resolved_mode!r}")

    active_schema = schema or DEFAULT_DISTILL_SCHEMA
    chat_body = {
        "model": resolved_model or "auto",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a structured pre-distiller. Compress the raw input into "
                    "concise JSON strictly matching the schema. Do not emit prose."
                ),
            },
            {"role": "user", "content": f"Task: {task}\n\n{clipped}"},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0.0,
        "max_tokens": max(64, int(max_tokens)),
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": f"sandrune_{task}",
                "strict": True,
                "schema": active_schema,
            },
        },
    }
    status, resp = http_fn(
        base_url,
        "POST",
        "/v1/chat/completions",
        chat_body,
        timeout_s=timeout_s,
        headers=req_headers,
    )
    if status != 200:
        raise RuntimeError(f"/v1/chat/completions returned HTTP {status}: {resp}")
    choices = resp.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise RuntimeError("missing choices in structured completion response")
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "").strip()
    try:
        parsed_obj = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"model emitted invalid JSON despite schema constraint: {exc}") from exc
    return {
        "schema": SCHEMA,
        "mode": "json_schema_chat",
        "model": resolved_model or str(resp.get("model") or "auto"),
        "input_chars": len(raw_text or ""),
        "sent_chars": len(clipped),
        "truncated": was_truncated,
        "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "timings": resp.get("timings") or {},
        "structured": parsed_obj,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SandRunes structured log/text pre-distiller (d1-2b / LLGuidance)")
    ap.add_argument("--url", required=True, help="Mesh peer base URL (e.g. http://100.75.187.127:46492)")
    ap.add_argument("--task", default="triage", help="Distillation task label")
    ap.add_argument("--mode", choices=("auto", "systemone", "json_schema_chat"), default="auto")
    ap.add_argument("--model", default="", help="Optional model override")
    ap.add_argument("--priority", default="batch", help="X-Sandrune-Priority header (interactive|normal|batch)")
    ap.add_argument("--max-input-chars", type=int, default=DEFAULT_MAX_INPUT_CHARS)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--in-file", default="-", help="Input file path or '-' for stdin")
    ap.add_argument("--probe-only", action="store_true", help="Only probe /v1/models and report mode")
    args = ap.parse_args(argv)

    if args.probe_only:
        res = detect_peer_mode(args.url, timeout_s=args.timeout)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.in_file == "-":
        raw_text = sys.stdin.read()
    else:
        with open(args.in_file, "r", encoding="utf-8", errors="replace") as fh:
            raw_text = fh.read()

    out = distill_text(
        raw_text,
        base_url=args.url,
        task=args.task,
        max_input_chars=args.max_input_chars,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
        priority=args.priority,
        mode=args.mode,
        model=args.model or None,
    )
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
