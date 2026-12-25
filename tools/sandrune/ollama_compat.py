#!/usr/bin/env python3
"""Ollama API compatibility translator for SandRunes router / server (/api/*)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any

OLLAMA_COMPAT_VERSION = "0.6.0-sandrunes"


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _model_details(meta: dict[str, Any]) -> dict[str, Any]:
    family = str(meta.get("family") or "llama")
    return {
        "parent_model": "",
        "format": "gguf",
        "family": family,
        "families": [family],
        "parameter_size": str(meta.get("parameter_size") or ""),
        "quantization_level": str(meta.get("quant") or "GGUF"),
    }


def _require_model_obj(payload: Any, label: str) -> str:
    if not isinstance(payload, dict):
        raise ValueError(f"{label} body must be a JSON object")
    model = str(payload.get("model") or "").strip()
    if not model:
        raise ValueError("missing required field: model")
    return model


def _encode_ndjson(obj: dict[str, Any]) -> bytes:
    return (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")


def build_version_response() -> dict[str, str]:
    return {"version": OLLAMA_COMPAT_VERSION}


def openai_models_to_ollama_tags(models: list[dict[str, Any]]) -> dict[str, Any]:
    """Convert OpenAI /v1/models list or mesh model rows into Ollama /api/tags payload."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    now = _utc_iso()
    for item in models:
        mid = str(item.get("id") or item.get("name") or "").strip()
        if not mid or mid in seen:
            continue
        seen.add(mid)
        out.append({
            "name": mid,
            "model": mid,
            "modified_at": now,
            "size": int(item.get("size_bytes") or item.get("size") or 0),
            "digest": str(item.get("digest") or f"sandrunes:{mid}"),
            "details": _model_details(item),
        })
    return {"models": out}


def openai_models_to_ollama_ps(models: list[dict[str, Any]]) -> dict[str, Any]:
    """Convert active serving models into Ollama /api/ps payload."""
    base = openai_models_to_ollama_tags(models)["models"]
    now = _utc_iso()
    for row in base:
        row["size_vram"] = row["size"]
        row["expires_at"] = now
    return {"models": base}


def build_show_response(model_name: str, *, details: dict[str, Any] | None = None) -> dict[str, Any]:
    d = details or {}
    return {
        "modelfile": f"FROM {model_name}\n",
        "parameters": "",
        "template": "{{ .Prompt }}",
        "details": _model_details(d),
        "model_info": {
            "general.architecture": str(d.get("family") or "llama"),
            "sandrunes.runtime": "sandrunes",
        },
    }


def ollama_chat_to_openai_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Translate Ollama POST /api/chat body into OpenAI POST /v1/chat/completions body."""
    model = _require_model_obj(payload, "Ollama /api/chat")
    messages = payload.get("messages")
    if not isinstance(messages, list):
        raise ValueError("missing or invalid field: messages")
    opts = payload.get("options") if isinstance(payload.get("options"), dict) else {}
    req: dict[str, Any] = {"model": model, "messages": messages, "stream": bool(payload.get("stream", True))}
    for key in ("temperature", "top_p", "stop", "seed"):
        if key in opts:
            req[key] = opts[key]
    if "num_predict" in opts and isinstance(opts["num_predict"], int) and opts["num_predict"] > 0:
        req["max_tokens"] = opts["num_predict"]
    if isinstance(payload.get("tools"), list):
        req["tools"] = payload["tools"]
    fmt = payload.get("format")
    if fmt == "json":
        req["response_format"] = {"type": "json_object"}
    elif isinstance(fmt, dict):
        req["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "ollama_schema", "schema": fmt, "strict": True},
        }
    return req


def ollama_generate_to_openai_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Translate Ollama POST /api/generate body into OpenAI /v1/chat/completions."""
    _require_model_obj(payload, "Ollama /api/generate")
    system = str(payload.get("system") or "").strip()
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": str(payload.get("prompt") or "")}
    ]
    return ollama_chat_to_openai_request({**payload, "messages": messages})


def normalize_ollama_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    """Convert OpenAI tool_calls (JSON-string args) into Ollama tool_calls (object args)."""
    if not isinstance(tool_calls, list):
        return []
    out: list[dict[str, Any]] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            args_obj: Any = raw_args
        elif isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
                args_obj = parsed if isinstance(parsed, dict) else {"raw": raw_args}
            except ValueError:
                args_obj = {"raw": raw_args}
        else:
            args_obj = {}
        entry: dict[str, Any] = {"function": {"name": str(fn.get("name") or ""), "arguments": args_obj}}
        if tc.get("id"):
            entry["id"] = str(tc["id"])
        out.append(entry)
    return out


def openai_chat_to_ollama_response(
    oai_resp: dict[str, Any],
    *,
    model: str,
    is_generate: bool = False,
) -> dict[str, Any]:
    """Translate non-streaming OpenAI chat completion JSON into Ollama format."""
    choices = oai_resp.get("choices") if isinstance(oai_resp.get("choices"), list) else []
    c0 = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = c0.get("message", {}) if isinstance(c0.get("message"), dict) else {}
    usage = oai_resp.get("usage") if isinstance(oai_resp.get("usage"), dict) else {}
    base: dict[str, Any] = {
        "model": str(oai_resp.get("model") or model),
        "created_at": _utc_iso(),
        "done": True,
        "done_reason": str(c0.get("finish_reason") or "stop"),
        "prompt_eval_count": int(usage.get("prompt_tokens") or 0),
        "eval_count": int(usage.get("completion_tokens") or 0),
    }
    if is_generate:
        base["response"] = str(msg.get("content") or "")
    else:
        out_msg: dict[str, Any] = {"role": str(msg.get("role") or "assistant"), "content": str(msg.get("content") or "")}
        tcs = normalize_ollama_tool_calls(msg.get("tool_calls"))
        if tcs:
            out_msg["tool_calls"] = tcs
        if msg.get("reasoning_content"):
            out_msg["thinking"] = msg["reasoning_content"]
        base["message"] = out_msg
    return base


def openai_sse_line_to_ollama_ndjson(
    line: str,
    *,
    model: str,
    is_generate: bool = False,
    done_reason: str = "stop",
) -> bytes | None:
    """Convert one OpenAI SSE `data: ...` line into an Ollama NDJSON chunk."""
    s = line.strip()
    if not s.startswith("data:"):
        return None
    payload_str = s[5:].strip()
    if payload_str == "[DONE]":
        done_obj: dict[str, Any] = {"model": model, "created_at": _utc_iso(), "done": True, "done_reason": done_reason or "stop"}
        done_obj["response" if is_generate else "message"] = "" if is_generate else {"role": "assistant", "content": ""}
        return _encode_ndjson(done_obj)
    try:
        chunk = json.loads(payload_str)
    except ValueError:
        return None
    choices = chunk.get("choices") if isinstance(chunk.get("choices"), list) else []
    if not choices or not isinstance(choices[0], dict):
        return None
    delta = choices[0].get("delta") if isinstance(choices[0].get("delta"), dict) else {}
    out: dict[str, Any] = {"model": str(chunk.get("model") or model), "created_at": _utc_iso(), "done": False}
    if is_generate:
        out["response"] = str(delta.get("content") or "")
    else:
        m: dict[str, Any] = {"role": "assistant", "content": str(delta.get("content") or "")}
        if delta.get("reasoning_content"):
            m["thinking"] = str(delta["reasoning_content"])
        tcs = normalize_ollama_tool_calls(delta.get("tool_calls"))
        if tcs:
            m["tool_calls"] = tcs
        out["message"] = m
    return _encode_ndjson(out)


def ollama_embed_to_openai_request(payload: dict[str, Any]) -> dict[str, Any]:
    model = _require_model_obj(payload, "Ollama embed")
    inp = payload.get("input") if "input" in payload else payload.get("prompt")
    if inp is None:
        raise ValueError("missing required field: input (or prompt)")
    return {"model": model, "input": inp}


def openai_embed_to_ollama_response(oai_resp: dict[str, Any], *, model: str, legacy: bool = False) -> dict[str, Any]:
    data = oai_resp.get("data") if isinstance(oai_resp.get("data"), list) else []
    vectors = [row.get("embedding", []) for row in data if isinstance(row, dict)]
    return {"embedding": vectors[0] if vectors else []} if legacy else {"model": str(oai_resp.get("model") or model), "embeddings": vectors}
