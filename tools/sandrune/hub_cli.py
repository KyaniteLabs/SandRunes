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
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import urllib.error
import urllib.request
from typing import Any, Iterable

_HERE = Path(__file__).resolve().parent
CATALOG_PATH = _HERE / "model_catalog.json"

_HF_SPEC_RE = re.compile(r"^(?:hf\.co/|https://huggingface\.co/)?([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)(?::([A-Za-z0-9._-]+))?$")
_ALIAS_RE = re.compile(r"^[a-z0-9][a-z0-9._:-]{0,63}$")
_QUANT_RE = re.compile(
    r"(IQ[1-4]_[A-Z0-9]+|Q[1-8]_[0-9A-Z_]+|TQ[12]_0|MXFP4|NVFP4|BF16|F16|F32|UD-Q[0-9]_[A-Z_]+)",
    re.IGNORECASE,
)
_SHARD_FILE_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
_LORA_HINT_RE = re.compile(r"(?:^|[._-])lora(?:[._-]|$)", re.IGNORECASE)
_GGUF_MAGIC = b"GGUF"
_KENG_MAGIC = b"KENG"
_KLOOP_MAGIC = b"KLOO"
GIB = 1024.0 ** 3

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
    """Safely remove a flat or nested HF-snapshot GGUF strictly inside models_dir (no symlink escape)."""
    target_name = _reject_ctrl(name, "model")
    if ".." in target_name or target_name.startswith(("/", "\\")):
        raise ValueError("rm expects a model filename inside models_dir, not a traversal path")
    root = default_models_dir(models_dir)
    if "/" not in target_name and "\\" not in target_name:
        candidate = root / target_name
        if candidate.is_symlink():
            raise ValueError("refusing to delete symlinked model file")
        resolved: Path | None = None
        if candidate.is_file():
            resolved = candidate.resolve()
        elif root.is_dir():
            # Also support nested HF revision snapshots (models--org--repo/snapshots/<rev>/<file>.gguf).
            matches: list[Path] = []
            for p in root.rglob(target_name):
                if p.is_symlink() or not p.is_file():
                    continue
                try:
                    rp = p.resolve()
                    rp.relative_to(root)
                    matches.append(rp)
                except ValueError:
                    continue
            if len(matches) == 1:
                resolved = matches[0]
            elif len(matches) > 1:
                raise ValueError(f"ambiguous model filename {target_name!r} matched {len(matches)} snapshot files")
        if resolved is None:
            raise FileNotFoundError(f"GGUF file not found in {root}: {target_name}")
    else:
        rel_path = Path(target_name)
        candidate = root / rel_path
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


def _is_gguf_file(path: Path) -> bool:
    """Verify actual GGUF magic bytes without reading or copying model weights."""
    try:
        if not path.is_file():
            return False
        with path.open("rb") as fh:
            return fh.read(4) == _GGUF_MAGIC
    except OSError:
        return False


def _has_magic(path: Path, magic: bytes) -> bool:
    try:
        if not path.is_file():
            return False
        with path.open("rb") as fh:
            return fh.read(len(magic)) == magic
    except OSError:
        return False


def _is_safetensors_file(path: Path) -> bool:
    """Verify safetensors little-endian 8-byte header length + leading JSON '{'."""
    try:
        if not path.is_file() or path.stat().st_size < 16:
            return False
        with path.open("rb") as fh:
            hdr_len = int.from_bytes(fh.read(8), "little")
            if hdr_len < 2 or hdr_len > 64 * 1024 * 1024:
                return False
            return fh.read(1) == b"{"
    except OSError:
        return False


def _scan_compatible_tree(root: Path, source: str, *, max_depth: int = 5) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Format-first scanner for GGUF (single & multi-shard), mmproj, LoRA, .keng, .kloop, and convertible SafeTensors."""
    models_out: list[dict[str, Any]] = []
    sidecars_out: list[dict[str, Any]] = []
    if not root.is_dir():
        return models_out, sidecars_out
    root_resolved = root.resolve()
    root_depth = len(root_resolved.parts)
    mmproj_by_dir: dict[Path, str] = {}
    keng_by_dir: dict[Path, str] = {}
    kloop_by_dir: dict[Path, str] = {}
    single_ggufs: list[Path] = []
    shard_groups: dict[tuple[Path, str, int], list[tuple[int, Path]]] = {}
    safetensor_dirs: dict[Path, list[Path]] = {}

    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        cur = Path(dirpath)
        # Skip hidden VCS / node_modules / build noise
        dirnames[:] = [d for d in dirnames if d not in (".git", "node_modules", "__pycache__", ".venv", "venv")]
        if len(cur.parts) - root_depth >= max_depth:
            dirnames[:] = []
        has_config_json = "config.json" in filenames
        for fn in sorted(filenames):
            low = fn.lower()
            fp = cur / fn
            if fp.is_symlink():
                continue
            if low.endswith(".gguf"):
                if not _is_gguf_file(fp):
                    continue
                if "mmproj" in low:
                    mmproj_by_dir.setdefault(cur, str(fp))
                    sidecars_out.append({
                        "kind": "mmproj",
                        "name": fn,
                        "source": source,
                        "path": str(fp),
                        "size_bytes": int(fp.stat().st_size),
                    })
                    continue
                if _LORA_HINT_RE.search(low):
                    sidecars_out.append({
                        "kind": "lora",
                        "name": fn,
                        "source": source,
                        "path": str(fp),
                        "size_bytes": int(fp.stat().st_size),
                    })
                    continue
                m_sh = _SHARD_FILE_RE.match(fn)
                if m_sh:
                    total = int(m_sh.group("total"))
                    idx = int(m_sh.group("idx"))
                    if total >= 2 and 1 <= idx <= total:
                        shard_groups.setdefault((cur, m_sh.group("stem"), total), []).append((idx, fp))
                        continue
                single_ggufs.append(fp)
            elif low.endswith(".keng") and (_has_magic(fp, _KENG_MAGIC) or fp.stat().st_size > 0):
                keng_by_dir.setdefault(cur, str(fp))
                sidecars_out.append({
                    "kind": "engram_v2",
                    "name": fn,
                    "source": source,
                    "path": str(fp),
                    "size_bytes": int(fp.stat().st_size),
                })
            elif low.endswith(".kloop") and (_has_magic(fp, _KLOOP_MAGIC) or fp.stat().st_size > 0):
                kloop_by_dir.setdefault(cur, str(fp))
                sidecars_out.append({
                    "kind": "kloop",
                    "name": fn,
                    "source": source,
                    "path": str(fp),
                    "size_bytes": int(fp.stat().st_size),
                })
            elif low.endswith(".safetensors") and has_config_json and _is_safetensors_file(fp):
                safetensor_dirs.setdefault(cur, []).append(fp)

    def _display_id(fp: Path, fallback_stem: str) -> str:
        rel_parts = fp.relative_to(root_resolved).parts
        if source == "hf" and len(rel_parts) >= 2 and rel_parts[0].startswith("models--"):
            repo_id = rel_parts[0][len("models--"):].replace("--", "/")
            return f"{repo_id}:{_extract_quant_label(fp.name, fallback_stem)}"
        return fallback_stem

    for fp in single_ggufs:
        st = fp.stat()
        models_out.append({
            "id": _display_id(fp, fp.stem),
            "name": fp.name,
            "format": "gguf",
            "ready_to_run": True,
            "convertible": False,
            "source": source,
            "path": str(fp),
            "size_bytes": int(st.st_size),
            "shards_present": 1,
            "shards_total": 1,
            "quant": _extract_quant_label(fp.name),
            "digest": None,
            "mmproj_path": mmproj_by_dir.get(fp.parent),
            "engram_path": keng_by_dir.get(fp.parent),
            "kloop_path": kloop_by_dir.get(fp.parent),
            "zero_copy": True,
        })

    for (parent, stem, total), shard_list in sorted(shard_groups.items()):
        shard_list.sort(key=lambda item: item[0])
        first_fp = shard_list[0][1]
        total_bytes = sum(int(p.stat().st_size) for _, p in shard_list)
        complete = len(shard_list) == total and [i for i, _ in shard_list] == list(range(1, total + 1))
        models_out.append({
            "id": _display_id(first_fp, stem),
            "name": first_fp.name,
            "format": "gguf_sharded",
            "ready_to_run": complete,
            "convertible": False,
            "source": source,
            "path": str(first_fp),
            "size_bytes": total_bytes,
            "shards_present": len(shard_list),
            "shards_total": total,
            "quant": _extract_quant_label(stem),
            "digest": None,
            "mmproj_path": mmproj_by_dir.get(parent),
            "engram_path": keng_by_dir.get(parent),
            "kloop_path": kloop_by_dir.get(parent),
            "zero_copy": True,
        })

    for st_dir, st_files in sorted(safetensor_dirs.items()):
        total_bytes = sum(int(p.stat().st_size) for p in st_files)
        rel_parts = st_dir.relative_to(root_resolved).parts
        if len(rel_parts) >= 2 and rel_parts[0].startswith("models--"):
            disp = rel_parts[0][len("models--"):].replace("--", "/")
        else:
            disp = st_dir.name
        models_out.append({
            "id": f"{disp}:safetensors",
            "name": st_dir.name,
            "format": "safetensors_convertible",
            "ready_to_run": False,
            "convertible": True,
            "convert_command": f"python3 convert_hf_to_gguf.py {shlex.quote(str(st_dir))} --outtype q8_0",
            "source": source,
            "path": str(st_dir),
            "size_bytes": total_bytes,
            "shards_present": len(st_files),
            "shards_total": len(st_files),
            "quant": "SAFETENSORS",
            "digest": None,
            "mmproj_path": None,
            "engram_path": keng_by_dir.get(st_dir),
            "kloop_path": kloop_by_dir.get(st_dir),
            "zero_copy": True,
        })

    return models_out, sidecars_out


def _extract_quant_label(name: str, fallback: str = "unknown") -> str:
    m = _QUANT_RE.search(name or "")
    return m.group(1).upper() if m else fallback


def _ollama_tag_from_manifest(manifest_path: Path, manifests_root: Path) -> str:
    rel = manifest_path.relative_to(manifests_root).parts
    # Typical layout: registry.ollama.ai/library/qwen3/8b -> qwen3:8b
    if len(rel) >= 3 and rel[1] == "library":
        return f"{rel[2]}:{rel[-1]}"
    if len(rel) >= 2:
        return f"{'/'.join(rel[:-1])}:{rel[-1]}"
    return manifest_path.name


def _scan_ollama_models(roots: Iterable[Path]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for base in roots:
        manifests_dir = base / "manifests"
        blobs_dir = base / "blobs"
        if not manifests_dir.is_dir() or not blobs_dir.is_dir():
            continue
        blobs_resolved = blobs_dir.resolve()
        for mf in sorted(manifests_dir.rglob("*")):
            if not mf.is_file() or mf.is_symlink():
                continue
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            layers = data.get("layers")
            if not isinstance(layers, list):
                continue
            model_digest = None
            projector_path = None
            for layer in layers:
                if not isinstance(layer, dict):
                    continue
                mt = str(layer.get("mediaType", ""))
                dg = str(layer.get("digest", ""))
                if not dg.startswith("sha256:"):
                    continue
                hex_part = dg.split(":", 1)[1].strip().lower()
                if not re.fullmatch(r"[0-9a-f]{64}", hex_part):
                    continue
                blob = (blobs_dir / f"sha256-{hex_part}").resolve()
                try:
                    blob.relative_to(blobs_resolved)
                except ValueError:
                    continue
                if mt == "application/vnd.ollama.image.model" and _is_gguf_file(blob):
                    model_digest = (dg, blob)
                elif mt == "application/vnd.ollama.image.projector" and _is_gguf_file(blob):
                    projector_path = str(blob)
            if not model_digest:
                continue
            dg, blob = model_digest
            tag = _ollama_tag_from_manifest(mf, manifests_dir)
            st = blob.stat()
            found.append({
                "id": tag,
                "name": tag,
                "format": "gguf",
                "ready_to_run": True,
                "convertible": False,
                "source": "ollama",
                "path": str(blob),
                "size_bytes": int(st.st_size),
                "shards_present": 1,
                "shards_total": 1,
                "quant": _extract_quant_label(tag, "gguf"),
                "digest": dg,
                "mmproj_path": projector_path,
                "engram_path": None,
                "kloop_path": None,
                "zero_copy": True,
            })
    return found


def _scan_gguf_tree(root: Path, source: str, *, max_depth: int = 5) -> list[dict[str, Any]]:
    models_out, _sidecars = _scan_compatible_tree(root, source, max_depth=max_depth)
    return models_out


def estimate_gguf_fit(
    size_bytes: int,
    *,
    host: Any | None = None,
    target_ctx: int = 8192,
) -> dict[str, Any]:
    """Estimate real weights + KV + runtime overhead fit against the live host hardware."""
    if host is None:
        import sys as _sys
        if str(_HERE) not in _sys.path:
            _sys.path.insert(0, str(_HERE))
        import autoconfig_serve  # noqa: E402
        host = autoconfig_serve.probe_host_profile()

    weights_gib = max(0.0, float(size_bytes) / GIB)
    is_uma = bool(getattr(host, "is_uma", False))
    total_ram = float(getattr(host, "total_ram_gib", 16.0))
    vram_gib = float(getattr(host, "vram_gib", total_ram if is_uma else 8.0))
    budget_gib = round(total_ram * 0.78, 2) if is_uma else round(vram_gib * 0.90, 2)
    overhead_gib = round(max(0.5, 0.08 * weights_gib), 2)

    # Approximate KV bytes/token scales sub-linearly with model size (conservative upper bound).
    kv_f16_per_tok_bytes = max(32768.0, min(524288.0, weights_gib * 22000.0))
    # Pick best KV type and context that fits cleanly inside budget_gib.
    chosen_kv = "q8_0"
    chosen_ctx = max(512, int(target_ctx))
    kv_scale = {"f16": 1.0, "q8_0": 0.53, "q4_0": 0.28}
    best: tuple[str, int, float, float] | None = None
    for kv_type in ("q8_0", "q4_0"):
        for ctx_cand in (chosen_ctx, 8192, 4096, 2048, 1024, 512):
            if ctx_cand > chosen_ctx:
                continue
            kv_gib = (ctx_cand * kv_f16_per_tok_bytes * kv_scale[kv_type]) / GIB
            total_need = weights_gib + kv_gib + overhead_gib
            headroom = budget_gib - total_need
            if headroom >= 0.0:
                best = (kv_type, ctx_cand, kv_gib, headroom)
                break
        if best is not None:
            break

    if best is not None:
        chosen_kv, chosen_ctx, kv_gib, headroom = best
        verdict = "fits" if headroom >= 1.0 else "tight"
        ngl = 999
    else:
        chosen_kv = "q4_0"
        chosen_ctx = 2048
        kv_gib = (chosen_ctx * kv_f16_per_tok_bytes * kv_scale["q4_0"]) / GIB
        headroom = budget_gib - (weights_gib + kv_gib + overhead_gib)
        verdict = "overflow"
        ngl = 0 if is_uma else max(0, int(math.floor(max(0.0, budget_gib - overhead_gib - kv_gib) / max(weights_gib, 0.1) * 32)))

    total_est = round(weights_gib + kv_gib + overhead_gib, 2)
    return {
        "weights_gib": round(weights_gib, 2),
        "kv_cache_gib": round(kv_gib, 2),
        "runtime_overhead_gib": overhead_gib,
        "estimated_total_gib": total_est,
        "available_budget_gib": budget_gib,
        "headroom_gib": round(headroom, 2),
        "fit_verdict": verdict,
        "fits": verdict in ("fits", "tight"),
        "recommended_ctx": chosen_ctx,
        "recommended_kv": chosen_kv,
        "recommended_ngl": ngl,
        "host_device_id": str(getattr(host, "device_id", "unknown")),
        "host_label": str(getattr(host, "label", "Unknown")),
        "host_is_uma": is_uma,
    }


def discover_local_ggufs(
    *,
    source: str = "all",
    ollama_dirs: Iterable[Path] | None = None,
    lmstudio_dirs: Iterable[Path] | None = None,
    hf_dirs: Iterable[Path] | None = None,
    local_dirs: Iterable[Path] | None = None,
    extra_dirs: Iterable[Path] | None = None,
    include_convertible: bool = True,
    host: Any | None = None,
    target_ctx: int = 8192,
    sanitized: bool = False,
) -> dict[str, Any]:
    """Universal format-first zero-copy discovery of every SandRunes-compatible weight & sidecar on disk."""
    valid_sources = ("all", "ollama", "lmstudio", "hf", "local", "apps", "custom")
    if source not in valid_sources:
        raise ValueError(f"unsupported discovery source {source!r}; choose from {', '.join(valid_sources)}")

    home = Path.home()
    xdg_cache = Path(os.environ.get("XDG_CACHE_HOME", "").strip() or (home / ".cache")).expanduser()
    xdg_data = Path(os.environ.get("XDG_DATA_HOME", "").strip() or (home / ".local" / "share")).expanduser()

    if ollama_dirs is None:
        o_list: list[Path] = []
        if os.environ.get("OLLAMA_MODELS"):
            o_list.append(Path(os.environ["OLLAMA_MODELS"]).expanduser())
        o_list.extend([home / ".ollama" / "models", Path("/usr/share/ollama/.ollama/models")])
        ollama_dirs = o_list

    if lmstudio_dirs is None:
        l_list: list[Path] = []
        if os.environ.get("LMSTUDIO_MODELS_DIR"):
            l_list.append(Path(os.environ["LMSTUDIO_MODELS_DIR"]).expanduser())
        l_list.extend([home / ".lmstudio" / "models", home / ".cache" / "lm-studio" / "models"])
        lmstudio_dirs = l_list

    if hf_dirs is None:
        h_list: list[Path] = [default_models_dir(), xdg_cache / "huggingface" / "hub"]
        if os.environ.get("HF_HOME"):
            h_list.append(Path(os.environ["HF_HOME"]).expanduser() / "hub")
        if os.environ.get("LLAMA_CACHE"):
            h_list.insert(0, Path(os.environ["LLAMA_CACHE"]).expanduser())
        hf_dirs = h_list

    app_dirs: list[tuple[str, Path]] = [
        ("jan", home / "jan" / "models"),
        ("jan", xdg_data / "jan" / "models"),
        ("gpt4all", xdg_data / "nomic.ai" / "GPT4All"),
        ("gpt4all", home / "Library" / "Application Support" / "nomic.ai" / "GPT4All"),
        ("ramalama", xdg_data / "ramalama" / "store"),
        ("docker_mr", home / ".docker" / "models"),
        ("localai", xdg_data / "localai" / "models"),
    ]

    if local_dirs is None:
        loc_list: list[Path] = [home / "models", home / "Downloads", home / "Documents"]
        env_dir = os.environ.get("SANDRUNES_MODELS_DIR") or os.environ.get("SANDRUNE_MODELS_DIR")
        if env_dir:
            loc_list.insert(0, Path(env_dir).expanduser())
        local_dirs = loc_list

    raw_items: list[dict[str, Any]] = []
    raw_sidecars: list[dict[str, Any]] = []
    if source in ("all", "ollama"):
        raw_items.extend(_scan_ollama_models(ollama_dirs))
    if source in ("all", "lmstudio"):
        for d in lmstudio_dirs:
            ms, sc = _scan_compatible_tree(d, "lmstudio", max_depth=5)
            raw_items.extend(ms)
            raw_sidecars.extend(sc)
    if source in ("all", "hf"):
        for d in hf_dirs:
            ms, sc = _scan_compatible_tree(d, "hf", max_depth=5)
            raw_items.extend(ms)
            raw_sidecars.extend(sc)
    if source in ("all", "apps"):
        for app_label, app_root in app_dirs:
            ms, sc = _scan_compatible_tree(app_root, app_label, max_depth=4)
            raw_items.extend(ms)
            raw_sidecars.extend(sc)
    if source in ("all", "local"):
        for d in local_dirs:
            ms, sc = _scan_compatible_tree(d, "local", max_depth=3)
            raw_items.extend(ms)
            raw_sidecars.extend(sc)
    if extra_dirs:
        for d in extra_dirs:
            ms, sc = _scan_compatible_tree(Path(d).expanduser(), "custom", max_depth=5)
            raw_items.extend(ms)
            raw_sidecars.extend(sc)

    # Deduplicate by filesystem inode (dev, ino) so zero-copy hardlinks/shared caches never double-count.
    deduped: dict[tuple[int, int] | str, dict[str, Any]] = {}
    for item in raw_items:
        if not include_convertible and item.get("format") == "safetensors_convertible":
            continue
        p = Path(item["path"])
        try:
            st = p.stat()
            key: tuple[int, int] | str = (int(st.st_dev), int(st.st_ino))
        except OSError:
            key = os.path.realpath(item["path"])
        if key in deduped:
            existing = deduped[key]
            if item["source"] not in existing["sources"]:
                existing["sources"].append(item["source"])
            for sk in ("mmproj_path", "engram_path", "kloop_path"):
                if item.get(sk) and not existing.get(sk):
                    existing[sk] = item[sk]
            continue
        fit = estimate_gguf_fit(item["size_bytes"], host=host, target_ctx=target_ctx)
        entry = {
            **item,
            "sources": [item["source"]],
            "fit": fit,
        }
        if sanitized:
            entry["path"] = Path(item["path"]).name
            for sk in ("mmproj_path", "engram_path", "kloop_path"):
                if entry.get(sk):
                    entry[sk] = Path(entry[sk]).name
            if entry.get("convert_command"):
                entry["convert_command"] = "python3 convert_hf_to_gguf.py <model_dir> --outtype q8_0"
        deduped[key] = entry

    deduped_sidecars: dict[tuple[int, int] | str, dict[str, Any]] = {}
    for sc in raw_sidecars:
        p = Path(sc["path"])
        try:
            st = p.stat()
            skey: tuple[int, int] | str = (int(st.st_dev), int(st.st_ino))
        except OSError:
            skey = os.path.realpath(sc["path"])
        if skey in deduped_sidecars:
            continue
        sc_entry = dict(sc)
        if sanitized:
            sc_entry["path"] = Path(sc["path"]).name
        deduped_sidecars[skey] = sc_entry

    models = sorted(
        deduped.values(),
        key=lambda m: (
            0 if m.get("ready_to_run") else 1,
            0 if m["fit"]["fit_verdict"] == "fits" else (1 if m["fit"]["fit_verdict"] == "tight" else 2),
            m["size_bytes"],
            m["id"],
        ),
    )
    by_source: dict[str, int] = {}
    by_format: dict[str, int] = {}
    for m in models:
        src = m["source"]
        fmt = str(m.get("format", "gguf"))
        by_source[src] = by_source.get(src, 0) + 1
        by_format[fmt] = by_format.get(fmt, 0) + 1
    return {
        "schema": "sandrune.discovered_models.v1",
        "zero_copy": True,
        "count": len(models),
        "by_source": by_source,
        "by_format": by_format,
        "models": models,
        "sidecars": sorted(deduped_sidecars.values(), key=lambda s: (s["kind"], s["name"])),
    }


discover_local_models = discover_local_ggufs


def find_discovered_model(
    spec: str,
    *,
    ollama_dirs: Iterable[Path] | None = None,
    lmstudio_dirs: Iterable[Path] | None = None,
    hf_dirs: Iterable[Path] | None = None,
    local_dirs: Iterable[Path] | None = None,
    host: Any | None = None,
    target_ctx: int = 8192,
) -> dict[str, Any] | None:
    """Match a short alias/tag/stem against already-downloaded local GGUFs without copying or re-downloading."""
    clean = _reject_ctrl(spec, "model").lower()
    inv = discover_local_ggufs(
        source="all",
        ollama_dirs=ollama_dirs,
        lmstudio_dirs=lmstudio_dirs,
        hf_dirs=hf_dirs,
        local_dirs=local_dirs,
        host=host,
        target_ctx=target_ctx,
        sanitized=False,
    )
    for m in inv["models"]:
        if not m.get("ready_to_run", True):
            continue
        mid = str(m.get("id", "")).lower()
        mname = str(m.get("name", "")).lower()
        stem = Path(mname).stem.lower()
        if clean in (mid, mname, stem):
            return m
    # Fuzzy match for curated alias (e.g. qwen3:4b -> Qwen3-4B...gguf)
    norm_clean = re.sub(r"[^a-z0-9]+", "", clean)
    if len(norm_clean) >= 4:
        for m in inv["models"]:
            if not m.get("ready_to_run", True):
                continue
            norm_id = re.sub(r"[^a-z0-9]+", "", str(m.get("id", "")).lower())
            norm_name = re.sub(r"[^a-z0-9]+", "", str(m.get("name", "")).lower())
            if norm_clean in norm_id or norm_clean in norm_name:
                return m
    return None


def check_server_ready(base_url: str = "http://127.0.0.1:8080", *, timeout: float = 2.0) -> dict[str, Any]:
    """Check loopback /health readiness before launching a coding agent against SandRunes."""
    root = _validate_loopback_base_url(base_url)
    try:
        data = _http_json(f"{root}/health", timeout=timeout)
        status = str(data.get("status", "ok")).lower()
        return {"ready": status in ("ok", "ready", "healthy"), "url": root, "detail": data}
    except Exception as exc:
        return {"ready": False, "url": root, "error": str(exc)}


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
