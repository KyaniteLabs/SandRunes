#!/usr/bin/env python3
"""Jetson d1-2b / fast-peer Structured Pre-Distiller client (pure stdlib, DNS-pinned)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Callable

try:
    from . import _lab_common as _lc
except ImportError:
    from tools.sandrune.lab import _lab_common as _lc  # type: ignore[no-redef]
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


def _parse_base_url(base_url: str) -> tuple[str, str, int, str]:
    return _lc.parse_base_url(base_url, label="base_url", reject_creds=True, pin_fn=mesh.resolve_and_pin_mesh_host)


def _http_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    return _lc.http_json(
        base_url, method, path, payload, timeout_s=timeout_s, headers=headers, pin_fn=mesh.resolve_and_pin_mesh_host
    )


def detect_peer_mode(
    base_url: str,
    *,
    timeout_s: float = 5.0,
    http_fn: Callable[..., tuple[int, dict[str, Any]]] = _http_json,
) -> dict[str, Any]:
    """Inspect /v1/models to choose native /v1/systemone vs json_schema chat."""
    status, data = http_fn(base_url, "GET", "/v1/models", None, timeout_s=timeout_s)
    if status != 200:
        raise RuntimeError(f"/v1/models returned HTTP {status}")
    models = data.get("data") or data.get("models") or []
    first = models[0] if isinstance(models, list) and models else {}
    model_id = str(first.get("id") or first.get("name") or "")
    arch = first.get("architecture") if isinstance(first, dict) else {}
    modalities = arch.get("output_modalities") if isinstance(arch, dict) else []
    is_decision = (isinstance(modalities, list) and "decisions" in modalities) or ("d1-" in model_id.lower())
    return {
        "model": model_id or "auto",
        "mode": "systemone" if is_decision else "json_schema_chat",
        "output_modalities": list(modalities) if isinstance(modalities, list) else [],
    }


def truncate_log_window(raw_text: str, max_chars: int = DEFAULT_MAX_INPUT_CHARS) -> tuple[str, bool]:
    cap = max(512, int(max_chars))
    if len(raw_text) <= cap:
        return raw_text, False
    head = cap // 3
    return raw_text[:head] + "\n...[truncated middle]...\n" + raw_text[-(cap - head - 32):], True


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
    t0 = time.monotonic()
    raw_str = str(raw_text or "")
    clipped, was_truncated = truncate_log_window(raw_str, max_input_chars)
    resolved_mode, resolved_model = mode, model or ""
    if resolved_mode == "auto":
        probe = detect_peer_mode(base_url, timeout_s=min(timeout_s, 10.0), http_fn=http_fn)
        resolved_mode = probe["mode"]
        resolved_model = resolved_model or probe["model"]
    req_headers = {"X-Sandrune-Priority": str(priority or "batch")}

    if resolved_mode == "systemone":
        action_list = actions or ["pass", "fail_compile", "fail_test", "fail_infra", "needs_human"]
        criteria = {str(act): None for act in action_list if str(act).strip()} or {
            "pass": None, "fail_test": None, "needs_human": None
        }
        body = {
            "state": {"task": task, "truncated": was_truncated, "input_chars": len(raw_str), "excerpt": clipped},
            "questions": {"outcome": {"type": "choice", "instructions": f"Classify outcome for task: {task}", "criteria": criteria}},
        }
        status, resp = http_fn(base_url, "POST", "/v1/systemone", body, timeout_s=timeout_s, headers=req_headers)
        if status != 200:
            raise RuntimeError(f"/v1/systemone returned HTTP {status}: {resp}")
        return {
            "schema": SCHEMA, "mode": "systemone", "model": resolved_model or "d1-2b",
            "input_chars": len(raw_str), "sent_chars": len(clipped), "truncated": was_truncated,
            "wall_ms": round((time.monotonic() - t0) * 1000.0, 2), "structured": resp,
        }

    if resolved_mode != "json_schema_chat":
        raise ValueError(f"unsupported distiller mode: {resolved_mode!r}")

    chat_body = {
        "model": resolved_model or "auto",
        "messages": [
            {"role": "system", "content": "You are a structured pre-distiller. Compress the raw input into concise JSON strictly matching the schema. Do not emit prose."},
            {"role": "user", "content": f"Task: {task}\n\n{clipped}"},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0.0,
        "max_tokens": max(64, int(max_tokens)),
        "response_format": {"type": "json_schema", "json_schema": {"name": f"sandrune_{task}", "strict": True, "schema": schema or DEFAULT_DISTILL_SCHEMA}},
    }
    status, resp = http_fn(base_url, "POST", "/v1/chat/completions", chat_body, timeout_s=timeout_s, headers=req_headers)
    if status != 200:
        raise RuntimeError(f"/v1/chat/completions returned HTTP {status}: {resp}")
    choices = resp.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise RuntimeError("missing choices in structured completion response")
    content = str((choices[0].get("message") or {}).get("content") or "").strip()
    try:
        parsed_obj = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"model emitted invalid JSON despite schema constraint: {exc}") from exc
    return {
        "schema": SCHEMA, "mode": "json_schema_chat", "model": resolved_model or str(resp.get("model") or "auto"),
        "input_chars": len(raw_str), "sent_chars": len(clipped), "truncated": was_truncated,
        "wall_ms": round((time.monotonic() - t0) * 1000.0, 2), "timings": resp.get("timings") or {}, "structured": parsed_obj,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SandRunes structured log/text pre-distiller (d1-2b / LLGuidance)")
    ap.add_argument("--url", required=True, help="Mesh peer base URL")
    ap.add_argument("--task", default="triage")
    ap.add_argument("--mode", choices=("auto", "systemone", "json_schema_chat"), default="auto")
    ap.add_argument("--model", default="")
    ap.add_argument("--priority", default="batch")
    ap.add_argument("--max-input-chars", type=int, default=DEFAULT_MAX_INPUT_CHARS)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--in-file", default="-")
    ap.add_argument("--probe-only", action="store_true")
    args = ap.parse_args(argv)
    if args.probe_only:
        print(_lc.serialize_json_strict(detect_peer_mode(args.url, timeout_s=args.timeout), trailing_nl=False))
        return 0
    raw_text = sys.stdin.read() if args.in_file == "-" else open(args.in_file, "r", encoding="utf-8", errors="replace").read()
    out = distill_text(
        raw_text, base_url=args.url, task=args.task, max_input_chars=args.max_input_chars,
        max_tokens=args.max_tokens, timeout_s=args.timeout, priority=args.priority, mode=args.mode, model=args.model or None,
    )
    print(_lc.serialize_json_strict(out, trailing_nl=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
