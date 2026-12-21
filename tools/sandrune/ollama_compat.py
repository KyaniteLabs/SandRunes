#!/usr/bin/env python3
"""
Ollama API compatibility translator for SandRunes router / server (/api/*).

Translates standard Ollama endpoints so existing clients (Open WebUI, Raycast,
Obsidian, Home Assistant, Continue, Cline, ollama-python/js) work seamlessly
against SandRunes without changing client code:
  - GET  /api/version
  - GET  /api/tags
  - GET  /api/ps
  - POST /api/show
  - POST /api/chat
  - POST /api/generate
  - POST /api/embed  &  POST /api/embeddings

Pure Python 3 standard library -- zero third-party dependencies.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any


OLLAMA_COMPAT_VERSION = "0.6.0-sandrunes"


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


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
        size_bytes = int(item.get("size_bytes") or item.get("size") or 0)
        quant = str(item.get("quant") or "GGUF")
        out.append({
            "name": mid,
            "model": mid,
            "modified_at": now,
            "size": size_bytes,
            "digest": str(item.get("digest") or f"sandrunes:{mid}"),
            "details": {
                "parent_model": "",
                "format": "gguf",
                "family": str(item.get("family") or "llama"),
                "families": [str(item.get("family") or "llama")],
                "parameter_size": str(item.get("parameter_size") or ""),
                "quantization_level": quant,
            },
        })
    return {"models": out}


def openai_models_to_ollama_ps(models: list[dict[str, Any]]) -> dict[str, Any]:
    """Convert active serving models into Ollama /api/ps payload."""
    base = openai_models_to_ollama_tags(models)["models"]
    for row in base:
        row["size_vram"] = row["size"]
        row["expires_at"] = _utc_iso()
    return {"models": base}


def build_show_response(model_name: str, *, details: dict[str, Any] | None = None) -> dict[str, Any]:
    d = details or {}
    return {
        "modelfile": f"FROM {model_name}\n",
        "parameters": "",
        "template": "{{ .Prompt }}",
        "details": {
            "parent_model": "",
            "format": "gguf",
            "family": str(d.get("family") or "llama"),
            "families": [str(d.get("family") or "llama")],
            "parameter_size": str(d.get("parameter_size") or ""),
            "quantization_level": str(d.get("quant") or "GGUF"),
        },
        "model_info": {
            "general.architecture": str(d.get("family") or "llama"),
            "sandrunes.runtime": "sandrunes",
        },
    }


def ollama_chat_to_openai_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Translate Ollama POST /api/chat body into OpenAI POST /v1/chat/completions body."""
    if not isinstance(payload, dict):
        raise ValueError("Ollama /api/chat body must be a JSON object")
    model = str(payload.get("model") or "").strip()
    if not model:
        raise ValueError("missing required field: model")
    messages = payload.get("messages")
    if not isinstance(messages, list):
        raise ValueError("missing or invalid field: messages")

    opts = payload.get("options") if isinstance(payload.get("options"), dict) else {}
    req: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": bool(payload.get("stream", True)),
    }
    if "temperature" in opts:
        req["temperature"] = opts["temperature"]
    if "top_p" in opts:
        req["top_p"] = opts["top_p"]
    if "num_predict" in opts and isinstance(opts["num_predict"], int) and opts["num_predict"] > 0:
        req["max_tokens"] = opts["num_predict"]
    if "stop" in opts:
        req["stop"] = opts["stop"]
    if "seed" in opts:
        req["seed"] = opts["seed"]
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
    """Translate Ollama POST /api/generate body into OpenAI /v1/chat/completions or /v1/completions."""
    if not isinstance(payload, dict):
        raise ValueError("Ollama /api/generate body must be a JSON object")
    model = str(payload.get("model") or "").strip()
    if not model:
        raise ValueError("missing required field: model")
    prompt = str(payload.get("prompt") or "")
    system = str(payload.get("system") or "").strip()
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    chat_payload = dict(payload)
    chat_payload["messages"] = messages
    return ollama_chat_to_openai_request(chat_payload)


def normalize_ollama_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    """Convert OpenAI tool_calls (JSON-string arguments) into Ollama tool_calls (object arguments)."""
    if not isinstance(tool_calls, list):
        return []
    normalized: list[dict[str, Any]] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = str(fn.get("name") or "")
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
        entry: dict[str, Any] = {"function": {"name": name, "arguments": args_obj}}
        if tc.get("id"):
            entry["id"] = str(tc["id"])
        normalized.append(entry)
    return normalized


def openai_chat_to_ollama_response(
    oai_resp: dict[str, Any],
    *,
    model: str,
    is_generate: bool = False,
) -> dict[str, Any]:
    """Translate non-streaming OpenAI chat completion JSON into Ollama /api/chat or /api/generate JSON."""
    choices = oai_resp.get("choices") if isinstance(oai_resp.get("choices"), list) else []
    msg = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
    content = str(msg.get("content") or "")
    finish = str(choices[0].get("finish_reason") or "stop") if choices and isinstance(choices[0], dict) else "stop"
    usage = oai_resp.get("usage") if isinstance(oai_resp.get("usage"), dict) else {}
    base: dict[str, Any] = {
        "model": str(oai_resp.get("model") or model),
        "created_at": _utc_iso(),
        "done": True,
        "done_reason": finish,
        "prompt_eval_count": int(usage.get("prompt_tokens") or 0),
        "eval_count": int(usage.get("completion_tokens") or 0),
    }
    if is_generate:
        base["response"] = content
    else:
        out_msg: dict[str, Any] = {"role": str(msg.get("role") or "assistant"), "content": content}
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
    if not s or not s.startswith("data:"):
        return None
    payload_str = s[5:].strip()
    if payload_str == "[DONE]":
        done_obj: dict[str, Any] = {
            "model": model,
            "created_at": _utc_iso(),
            "done": True,
            "done_reason": done_reason or "stop",
        }
        if is_generate:
            done_obj["response"] = ""
        else:
            done_obj["message"] = {"role": "assistant", "content": ""}
        return (json.dumps(done_obj, separators=(",", ":")) + "\n").encode("utf-8")
    try:
        chunk = json.loads(payload_str)
    except ValueError:
        return None
    choices = chunk.get("choices") if isinstance(chunk.get("choices"), list) else []
    if not choices or not isinstance(choices[0], dict):
        return None
    delta = choices[0].get("delta") if isinstance(choices[0].get("delta"), dict) else {}
    content = str(delta.get("content") or "")
    thinking = str(delta.get("reasoning_content") or "")
    out: dict[str, Any] = {
        "model": str(chunk.get("model") or model),
        "created_at": _utc_iso(),
        "done": False,
    }
    if is_generate:
        out["response"] = content
    else:
        m: dict[str, Any] = {"role": "assistant", "content": content}
        if thinking:
            m["thinking"] = thinking
        tcs = normalize_ollama_tool_calls(delta.get("tool_calls"))
        if tcs:
            m["tool_calls"] = tcs
        out["message"] = m
    return (json.dumps(out, separators=(",", ":")) + "\n").encode("utf-8")


def ollama_embed_to_openai_request(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Ollama embed body must be a JSON object")
    model = str(payload.get("model") or "").strip()
    if not model:
        raise ValueError("missing required field: model")
    inp = payload.get("input") if "input" in payload else payload.get("prompt")
    if inp is None:
        raise ValueError("missing required field: input (or prompt)")
    return {"model": model, "input": inp}


def openai_embed_to_ollama_response(oai_resp: dict[str, Any], *, model: str, legacy: bool = False) -> dict[str, Any]:
    data = oai_resp.get("data") if isinstance(oai_resp.get("data"), list) else []
    vectors = [row.get("embedding", []) for row in data if isinstance(row, dict)]
    if legacy:
        return {"embedding": vectors[0] if vectors else []}
    return {"model": str(oai_resp.get("model") or model), "embeddings": vectors}
