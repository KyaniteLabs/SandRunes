#!/usr/bin/env python3
"""
Zero-friction 1-command model hub, lifecycle, and agent-launcher helpers for SandRunes:
  - sandrunes pull <alias|org/repo[:quant]>
  - sandrunes run <alias|path|org/repo[:quant]>
  - sandrunes ps / load / unload / rm
  - sandrunes launch <claude|codex|opencode|cline|aider|openwebui>

Pure Python 3 standard library -- zero third-party dependencies.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import urllib.error
import urllib.request
from typing import Any

_HERE = Path(__file__).resolve().parent
CATALOG_PATH = _HERE / "model_catalog.json"

_HF_SPEC_RE = re.compile(r"^(?:hf\.co/|https://huggingface\.co/)?([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)(?::([A-Za-z0-9._-]+))?$")
_ALIAS_RE = re.compile(r"^[a-z0-9][a-z0-9._:-]{0,63}$")

# Curated short aliases matching Ollama-style ergonomics while mapping to verified HF GGUFs.
CURATED_ALIASES: dict[str, dict[str, str]] = {
    "qwen3:4b": {"hf": "unsloth/Qwen3-4B-GGUF:Q4_K_M", "note": "Fast 4B general/coding model"},
    "qwen3:8b": {"hf": "unsloth/Qwen3-8B-GGUF:Q4_K_M", "note": "Balanced 8B general/coding model"},
    "qwen3.5:4b": {"hf": "unsloth/Qwen3.5-4B-GGUF:Q4_K_M", "note": "Compact 4B reasoning/coding model"},
    "qwen3.5:9b": {"hf": "unsloth/Qwen3.5-9B-GGUF:Q4_K_M", "note": "Strong 9B dense model"},
    "qwen4:35b": {"hf": "unsloth/Qwen4-35B-A3B-GGUF:IQ2_XXS", "note": "Frontier 35B-A3B MoE (16 GiB fit)"},
    "qwen4:35b-q4": {"hf": "unsloth/Qwen4-35B-A3B-GGUF:Q4_K_M", "note": "Frontier 35B-A3B MoE (24 GiB fit)"},
    "gemma4:e4b": {"hf": "unsloth/gemma-4-e4b-it-GGUF:Q4_K_M", "note": "Edge 4B multimodal model"},
    "minicpm5:15b": {"hf": "openbmb/MiniCPM5-15B-GGUF:IQ4_XS", "note": "15B efficient desktop/handheld model"},
    "lfm2.5:1.2b": {"hf": "LiquidAI/LFM2.5-1.2B-GGUF:Q8_0", "note": "Ultra-fast 1.2B edge/SBC/iGPU model"},
    "lfm2.5:24b": {"hf": "LiquidAI/LFM2.5-24B-A2B-GGUF:Q3_K_M", "note": "24B-A2B sparse MoE (16 GiB fit)"},
    "bonsai:27b": {"hf": "prism-ml/Bonsai-27B-Q1_0-GGUF:Q1_0", "note": "1-bit 27B Q1_0 popcount model"},
    "muse-glimmer:30b": {"hf": "unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q4_K_XL", "note": "30B dense agentic coder"},
}

SUPPORTED_LAUNCH_TARGETS: tuple[str, ...] = (
    "claude",
    "codex",
    "opencode",
    "cline",
    "aider",
    "openwebui",
)


def _reject_ctrl(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(f"{label} contains disallowed control characters")
    return value.strip()


def resolve_model_spec(spec: str) -> dict[str, Any]:
    """Resolve a user model spec into local path, curated alias, or Hugging Face repo[:quant]."""
    clean = _reject_ctrl(spec, "model")
    p = Path(clean).expanduser()
    if p.is_file():
        return {"kind": "local", "path": str(p.resolve()), "spec": clean}

    low = clean.lower()
    if low in CURATED_ALIASES:
        entry = CURATED_ALIASES[low]
        return {
            "kind": "hf",
            "alias": low,
            "hf_spec": entry["hf"],
            "note": entry["note"],
        }

    # Check model_catalog.json id matches
    if CATALOG_PATH.is_file():
        try:
            catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
            for m in catalog.get("models", []):
                if str(m.get("id", "")).lower() == low:
                    hf_hint = m.get("hf_hint")
                    quants = m.get("quants") or []
                    default_q = quants[0].get("quant") if quants else None
                    if hf_hint:
                        hf_spec = f"{hf_hint}:{default_q}" if default_q and ":" not in hf_hint else hf_hint
                        return {"kind": "hf", "alias": low, "hf_spec": hf_spec, "note": m.get("summary", "")}
        except (OSError, ValueError):
            pass

    m_hf = _HF_SPEC_RE.match(clean)
    if m_hf:
        repo = m_hf.group(1)
        quant = m_hf.group(2)
        if ".." in repo or (quant and ".." in quant):
            raise ValueError("path traversal rejected in Hugging Face repo spec")
        hf_spec = f"{repo}:{quant}" if quant else repo
        return {"kind": "hf", "alias": None, "hf_spec": hf_spec, "note": "Hugging Face GGUF"}

    raise ValueError(
        f"unknown model spec {clean!r}; pass a local .gguf path, an alias ({', '.join(sorted(CURATED_ALIASES)[:5])}, ...), "
        "or hf.co/org/repo[:QUANT]"
    )


def default_models_dir(override: str | None = None) -> Path:
    raw = override or os.environ.get("SANDRUNES_MODELS_DIR") or os.environ.get("SANDRUNE_MODELS_DIR")
    if raw:
        _reject_ctrl(raw, "models_dir")
        return Path(raw).expanduser().resolve()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return (base / "llama.cpp").resolve()


def build_pull_command(
    spec: str,
    *,
    llama_cli_bin: str = "llama-cli",
    models_dir: str | None = None,
) -> dict[str, Any]:
    """Build a safe argv command to pull a GGUF into the local cache without hanging on stdin."""
    resolved = resolve_model_spec(spec)
    if resolved["kind"] == "local":
        return {
            "already_local": True,
            "path": resolved["path"],
            "argv": [],
            "env": {},
        }
    hf_spec = resolved["hf_spec"]
    cache_dir = default_models_dir(models_dir)
    bin_name = Path(llama_cli_bin).name.lower()
    if bin_name in ("llama", "llama.exe"):
        argv = [llama_cli_bin, "download", "-hf", hf_spec]
    else:
        argv = [llama_cli_bin, "-hf", hf_spec, "--single-turn", "-n", "0", "--no-display-prompt", "-p", ""]
    env = {"LLAMA_CACHE": str(cache_dir)}
    return {
        "already_local": False,
        "hf_spec": hf_spec,
        "alias": resolved.get("alias"),
        "cache_dir": str(cache_dir),
        "argv": argv,
        "env": env,
    }


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
        return json.loads(body) if body.strip() else {}


def _validate_loopback_base_url(base_url: str) -> str:
    clean = _reject_ctrl(base_url, "base_url").rstrip("/")
    if not (
        clean.startswith("http://127.0.0.1:")
        or clean.startswith("http://localhost:")
        or clean.startswith("http://[::1]:")
        or clean in ("http://127.0.0.1", "http://localhost", "http://[::1]")
    ):
        raise ValueError(f"base_url must be a loopback http:// URL, got {clean!r}")
    return clean


def list_loaded_models(base_url: str = "http://127.0.0.1:8080", *, token: str | None = None) -> dict[str, Any]:
    """Query llama-server /models (router or single-model mode)."""
    root = _validate_loopback_base_url(base_url)
    return _http_json(f"{root}/models", token=token)


def router_model_action(
    action: str,
    model_id: str,
    *,
    base_url: str = "http://127.0.0.1:8080",
    token: str | None = None,
) -> dict[str, Any]:
    """Call llama-server router /models/load or /models/unload."""
    if action not in ("load", "unload"):
        raise ValueError(f"unsupported router model action: {action!r}")
    root = _validate_loopback_base_url(base_url)
    mid = _reject_ctrl(model_id, "model")
    return _http_json(f"{root}/models/{action}", method="POST", payload={"model": mid}, token=token)


def remove_local_model(name: str, *, models_dir: str | None = None, dry_run: bool = False) -> dict[str, Any]:
    """Safely remove a GGUF file strictly inside models_dir (no symlink or parent traversal)."""
    target_name = _reject_ctrl(name, "model")
    if "/" in target_name or "\\" in target_name or ".." in target_name:
        raise ValueError("rm expects a model filename inside models_dir, not a traversal path")
    root = default_models_dir(models_dir)
    candidate = root / target_name
    if candidate.is_symlink():
        raise ValueError("refusing to delete symlinked model file")
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("resolved path escapes models_dir") from exc
    if not resolved.is_file() or not resolved.name.lower().endswith(".gguf"):
        raise FileNotFoundError(f"GGUF file not found in {root}: {target_name}")
    size_bytes = resolved.stat().st_size
    if not dry_run:
        resolved.unlink()
    return {"removed": not dry_run, "dry_run": dry_run, "path": str(resolved), "size_bytes": size_bytes}


def build_launch_plan(
    tool: str,
    *,
    base_url: str = "http://127.0.0.1:8080",
    model: str | None = None,
    api_key: str = "sandrunes-local",
) -> dict[str, Any]:
    """Generate exact env vars and launch command to wire popular agents/UIs to SandRunes."""
    low = _reject_ctrl(tool, "tool").lower()
    if low not in SUPPORTED_LAUNCH_TARGETS:
        raise ValueError(f"unsupported launch target {tool!r}; choose from {', '.join(SUPPORTED_LAUNCH_TARGETS)}")
    root = _reject_ctrl(base_url, "base_url").rstrip("/")
    if not (root.startswith("http://") or root.startswith("https://")):
        raise ValueError("base_url must start with http:// or https://")
    m = _reject_ctrl(model, "model") if model else "local"
    key = _reject_ctrl(api_key, "api_key")

    if low == "claude":
        env = {
            "ANTHROPIC_BASE_URL": root,
            "ANTHROPIC_AUTH_TOKEN": key,
            "ANTHROPIC_API_KEY": key,
        }
        cmd = ["claude", "--model", m]
        note = "Uses SandRunes native Anthropic /v1/messages + /v1/messages/count_tokens API"
    elif low == "codex":
        env = {
            "OPENAI_BASE_URL": f"{root}/v1",
            "OPENAI_API_KEY": key,
        }
        cmd = ["codex", "--model", m]
        note = "Uses SandRunes OpenAI /v1/responses + /v1/chat/completions API"
    elif low == "opencode":
        env = {
            "OPENAI_BASE_URL": f"{root}/v1",
            "OPENAI_API_KEY": key,
        }
        cmd = ["opencode"]
        note = "Uses SandRunes OpenAI-compatible /v1 endpoint"
    elif low == "cline":
        env = {
            "OPENAI_BASE_URL": f"{root}/v1",
            "OPENAI_API_KEY": key,
        }
        cmd = []
        note = "Set Cline API Provider = OpenAI Compatible, Base URL = OPENAI_BASE_URL"
    elif low == "aider":
        env = {
            "OPENAI_API_BASE": f"{root}/v1",
            "OPENAI_API_KEY": key,
        }
        cmd = ["aider", "--model", f"openai/{m}"]
        note = "Uses SandRunes OpenAI-compatible /v1 endpoint"
    else:  # openwebui
        env = {
            "OPENAI_API_BASE_URL": f"{root}/v1",
            "OPENAI_API_KEY": key,
        }
        cmd = [
            "docker", "run", "-d", "-p", "3000:8080",
            "-e", f"OPENAI_API_BASE_URL={root}/v1",
            "-e", f"OPENAI_API_KEY={key}",
            "--name", "open-webui",
            "ghcr.io/open-webui/open-webui:main",
        ]
        note = "Connects Open WebUI via SandRunes OpenAI /v1 endpoint (or point OLLAMA_BASE_URL at `sandrunes router` :8088)"

    exports = [f"export {k}={shlex.quote(v)}" for k, v in env.items()]
    shell_cmd = " ".join(shlex.quote(a) for a in cmd) if cmd else ""
    return {
        "tool": low,
        "base_url": root,
        "model": m,
        "env": env,
        "exports": exports,
        "argv": cmd,
        "command": shell_cmd,
        "note": note,
        "binary_found": bool(cmd and shutil.which(cmd[0])),
    }


def exec_launch_plan(plan: dict[str, Any]) -> int:
    argv = plan.get("argv") or []
    if not argv:
        raise RuntimeError(f"launch target {plan.get('tool')!r} has no CLI binary to exec; export env vars instead")
    if not shutil.which(argv[0]):
        raise FileNotFoundError(f"executable not found on PATH: {argv[0]}")
    env = os.environ.copy()
    env.update(plan.get("env") or {})
    proc = subprocess.run(argv, env=env, check=False)
    return int(proc.returncode)
