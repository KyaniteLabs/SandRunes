#!/usr/bin/env python3
"""Zero-friction model hub, local zero-copy discovery, lifecycle, and agent-launcher helpers."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any, Iterable
import urllib.request

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

_HERE = Path(__file__).resolve().parent
CATALOG_PATH = _HERE / "model_catalog.json"
_HF_SPEC_RE = re.compile(r"^(?:hf\.co/|https://huggingface\.co/)?([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)(?::([A-Za-z0-9._-]+))?$")
_QUANT_RE = re.compile(r"(IQ[1-4]_[A-Z0-9]+|Q[1-8]_[0-9A-Z_]+|TQ[12]_0|MXFP4|NVFP4|BF16|F16|F32|UD-Q[0-9]_[A-Z_]+)", re.IGNORECASE)
_SHARD_FILE_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
_LORA_HINT_RE = re.compile(r"(?:^|[._-])lora(?:[._-]|$)", re.IGNORECASE)
_GGUF_MAGIC, _KENG_MAGIC, _KLOOP_MAGIC, GIB = b"GGUF", b"KENG", b"KLOO", 1024.0 ** 3

CURATED_ALIASES: dict[str, dict[str, str]] = dict(_pb.load_planner_catalog("hub_cli_curated_aliases"))
SUPPORTED_LAUNCH_TARGETS: tuple[str, ...] = tuple(_pb.load_planner_catalog("hub_cli_launch_targets"))


def _reject_ctrl(value: str, label: str) -> str:
    return _pb.require_str(value, label).strip()


def resolve_remote_model_spec(spec: str) -> dict[str, Any]:
    clean = _reject_ctrl(spec, "model")
    low = clean.lower()
    if low in CURATED_ALIASES:
        return {"kind": "hf", "alias": low, "hf_spec": CURATED_ALIASES[low]["hf"], "note": CURATED_ALIASES[low]["note"]}
    if CATALOG_PATH.is_file():
        try:
            for m in json.loads(CATALOG_PATH.read_text(encoding="utf-8")).get("models", []):
                if str(m.get("id", "")).lower() == low and m.get("hf_hint"):
                    q = (m.get("quants") or [{}])[0].get("quant")
                    hf = m["hf_hint"]
                    return {"kind": "hf", "alias": low, "hf_spec": f"{hf}:{q}" if q and ":" not in hf else hf, "note": m.get("summary", "")}
        except (OSError, ValueError):
            pass
    if (m_hf := _HF_SPEC_RE.match(clean)):
        repo, quant = m_hf.group(1), m_hf.group(2)
        org, name = repo.split("/", 1)
        if org in (".", "..") or name in (".", "..") or ".." in repo or (quant and ".." in quant):
            raise ValueError("path traversal rejected in Hugging Face repo spec")
        return {"kind": "hf", "alias": None, "hf_spec": f"{repo}:{quant}" if quant else repo, "note": "Hugging Face GGUF"}
    raise ValueError(f"unknown model spec {clean!r}; pass a local .gguf path, an alias ({', '.join(sorted(CURATED_ALIASES)[:5])}, ...), or hf.co/org/repo[:QUANT]")


def resolve_model_spec(spec: str, *, allow_local_path: bool = True) -> dict[str, Any]:
    clean = _reject_ctrl(spec, "model")
    if allow_local_path:
        p = Path(clean).expanduser()
        if p.is_file():
            return {"kind": "local", "path": str(p.resolve()), "spec": clean}
    return resolve_remote_model_spec(clean)


def default_models_dir(override: str | None = None) -> Path:
    raw = override or os.environ.get("SANDRUNES_MODELS_DIR") or os.environ.get("SANDRUNE_MODELS_DIR")
    if raw:
        _reject_ctrl(raw, "models_dir")
        return Path(raw).expanduser().resolve()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    return ((Path(xdg).expanduser() if xdg else (Path.home() / ".cache")) / "llama.cpp").resolve()


def _build_pull_payload(
    resolved: dict[str, Any],
    *,
    llama_cli_bin: str = "llama-cli",
    models_dir: str | None = None,
) -> dict[str, Any]:
    if resolved["kind"] == "local":
        return {"already_local": True, "path": resolved["path"], "argv": [], "env": {}}
    cache_dir = default_models_dir(models_dir)
    argv = ([llama_cli_bin, "download", "-hf", resolved["hf_spec"]]
            if Path(llama_cli_bin).name.lower() in ("llama", "llama.exe")
            else [llama_cli_bin, "-hf", resolved["hf_spec"], "--single-turn", "-n", "0", "--no-display-prompt", "-p", ""])
    return {"already_local": False, "hf_spec": resolved["hf_spec"], "alias": resolved.get("alias"), "cache_dir": str(cache_dir), "argv": argv, "env": {"LLAMA_CACHE": str(cache_dir)}}


def build_remote_pull_command(
    spec: str,
    *,
    llama_cli_bin: str = "llama-cli",
    models_dir: str | None = None,
) -> dict[str, Any]:
    return _build_pull_payload(resolve_remote_model_spec(spec), llama_cli_bin=llama_cli_bin, models_dir=models_dir)


def build_pull_command(
    spec: str,
    *,
    llama_cli_bin: str = "llama-cli",
    models_dir: str | None = None,
    allow_local_path: bool = True,
) -> dict[str, Any]:
    resolved = resolve_model_spec(spec, allow_local_path=True) if allow_local_path else resolve_remote_model_spec(spec)
    return _build_pull_payload(resolved, llama_cli_bin=llama_cli_bin, models_dir=models_dir)


def _http_json(url: str, *, method: str = "GET", payload: dict[str, Any] | None = None, token: str | None = None, timeout: float = 10.0) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    if data is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
        return json.loads(body) if body.strip() else {}


def _validate_loopback_base_url(base_url: str) -> str:
    clean = _reject_ctrl(base_url, "base_url").rstrip("/")
    if not (any(clean.startswith(p) for p in ("http://127.0.0.1:", "http://localhost:", "http://[::1]:")) or clean in ("http://127.0.0.1", "http://localhost", "http://[::1]")):
        raise ValueError(f"base_url must be a loopback http:// URL, got {clean!r}")
    return clean


def list_loaded_models(base_url: str = "http://127.0.0.1:8080", *, token: str | None = None) -> dict[str, Any]:
    return _http_json(f"{_validate_loopback_base_url(base_url)}/models", token=token)


def router_model_action(action: str, model_id: str, *, base_url: str = "http://127.0.0.1:8080", token: str | None = None) -> dict[str, Any]:
    if action not in ("load", "unload"):
        raise ValueError(f"unsupported router model action: {action!r}")
    return _http_json(f"{_validate_loopback_base_url(base_url)}/models/{action}", method="POST", payload={"model": _reject_ctrl(model_id, "model")}, token=token)


def remove_local_model(name: str, *, models_dir: str | None = None, dry_run: bool = False) -> dict[str, Any]:
    target_name = _reject_ctrl(name, "model")
    if ".." in target_name or target_name.startswith(("/", "\\")):
        raise ValueError("rm expects a model filename inside models_dir, not a traversal path")
    root = default_models_dir(models_dir)
    candidate = root / target_name
    if candidate.is_symlink():
        raise ValueError("refusing to delete symlinked model file")
    resolved: Path | None = None
    if "/" not in target_name and "\\" not in target_name:
        if candidate.is_file():
            resolved = candidate.resolve()
        elif root.is_dir():
            matches = []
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


def _has_magic(path: Path, magic: bytes) -> bool:
    try:
        if not path.is_file():
            return False
        with path.open("rb") as fh:
            return fh.read(len(magic)) == magic
    except OSError:
        return False


def _is_gguf_file(path: Path) -> bool:
    return _has_magic(path, _GGUF_MAGIC)


def _is_safetensors_file(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size < 16:
            return False
        with path.open("rb") as fh:
            hdr_len = int.from_bytes(fh.read(8), "little")
            return 2 <= hdr_len <= 64 * 1024 * 1024 and fh.read(1) == b"{"
    except OSError:
        return False


def _extract_quant_label(name: str, fallback: str = "unknown") -> str:
    m = _QUANT_RE.search(name or "")
    return m.group(1).upper() if m else fallback


def _inspect_fitq2_dir(cur: Path, source: str, sidecar_maps: dict[str, dict[Path, str]]) -> dict[str, Any] | None:
    try:
        try:
            from . import fitq_bridge as _fb
        except ImportError:
            import fitq_bridge as _fb  # type: ignore[no-redef]
        plan = _fb.plan_fitq_checkpoint(cur, verify_tensors=False)
        ck_size = sum(p.stat().st_size for p in cur.glob("*.safetensors") if p.is_file() and not p.is_symlink())
        if ck_size <= 0:
            ck_size = int(plan["total_gpu_bytes"]) + int(plan["host_table_bytes"])
        wsha = str(plan["weights_sha256"])
        bpw = float(plan["effective_bpw"])
        out_gguf = cur / f"{cur.name}.gguf"
        conv_cmd = f"python3 -m tools.sandrune.fitq_bridge to-gguf {shlex.quote(str(cur))} {shlex.quote(str(out_gguf))}"
        return _model_entry(
            f"{cur.name}:fitq2", cur.name, "fitq2", source, str(cur), ck_size, f"FITQ2-{bpw:.1f}bpw",
            ready=False, convertible=True, shards_present=int(plan["shard_count"]), shards_total=int(plan["shard_count"]),
            digest=wsha, weights_sha256=wsha,
            mmproj=sidecar_maps["mmproj"].get(cur), engram=sidecar_maps["engram_v2"].get(cur), kloop=sidecar_maps["kloop"].get(cur),
            convert_command=conv_cmd,
        )
    except (OSError, ValueError):
        return None


def _model_entry(mid: str, name: str, fmt: str, source: str, path: str, size_bytes: int, quant: str, *, ready: bool = True, convertible: bool = False, shards_present: int = 1, shards_total: int = 1, digest: str | None = None, weights_sha256: str | None = None, mmproj: str | None = None, engram: str | None = None, kloop: str | None = None, convert_command: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": mid, "name": name, "format": fmt, "ready_to_run": ready, "convertible": convertible,
        "source": source, "path": path, "size_bytes": int(size_bytes), "shards_present": shards_present,
        "shards_total": shards_total, "quant": quant, "digest": digest,
        "mmproj_path": mmproj, "engram_path": engram, "kloop_path": kloop, "zero_copy": True,
    }
    # Preserve the discovery hint for older clients, but it has no trusted pairing.
    out["engram_binding_status"] = "unverified_candidate_only" if engram else "none"
    out["engram_auto_attach"] = False
    if weights_sha256 is not None:
        out["weights_sha256"] = weights_sha256
    if convert_command is not None:
        out["convert_command"] = convert_command
    return out


def _scan_compatible_tree(root: Path, source: str, *, max_depth: int = 5) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    models_out: list[dict[str, Any]] = []
    sidecars_out: list[dict[str, Any]] = []
    if not root.is_dir():
        return models_out, sidecars_out
    root_res = root.resolve()
    root_depth = len(root_res.parts)
    sidecar_maps: dict[str, dict[Path, str]] = {"mmproj": {}, "engram_v2": {}, "kloop": {}}
    single_ggufs: list[Path] = []
    shard_groups: dict[tuple[Path, str, int], list[tuple[int, Path]]] = {}
    st_dirs: dict[Path, list[Path]] = {}
    fitq2_dirs: set[Path] = set()

    for dirpath, dirnames, filenames in os.walk(root_res, followlinks=False):
        cur = Path(dirpath)
        dirnames[:] = [d for d in dirnames if d not in (".git", "node_modules", "__pycache__", ".venv", "venv")]
        if len(cur.parts) - root_depth >= max_depth:
            dirnames[:] = []
        has_cfg = "config.json" in filenames
        is_fitq2_dir = "fitq_manifest.json" in filenames and ("model.safetensors" in filenames or "model.safetensors.index.json" in filenames)
        if is_fitq2_dir:
            fitq2_dirs.add(cur)
        for fn in sorted(filenames):
            low, fp = fn.lower(), cur / fn
            if fp.is_symlink():
                continue
            if low.endswith(".gguf") and _is_gguf_file(fp):
                if "mmproj" in low or _LORA_HINT_RE.search(low):
                    kind = "mmproj" if "mmproj" in low else "lora"
                    if kind == "mmproj":
                        sidecar_maps["mmproj"].setdefault(cur, str(fp))
                    sidecars_out.append({"kind": kind, "name": fn, "source": source, "path": str(fp), "size_bytes": int(fp.stat().st_size)})
                    continue
                m_sh = _SHARD_FILE_RE.match(fn)
                if m_sh and int(m_sh.group("total")) >= 2 and 1 <= int(m_sh.group("idx")) <= int(m_sh.group("total")):
                    shard_groups.setdefault((cur, m_sh.group("stem"), int(m_sh.group("total"))), []).append((int(m_sh.group("idx")), fp))
                else:
                    single_ggufs.append(fp)
            elif low.endswith((".keng", ".kloop")):
                kind, magic = ("engram_v2", _KENG_MAGIC) if low.endswith(".keng") else ("kloop", _KLOOP_MAGIC)
                if _has_magic(fp, magic) or fp.stat().st_size > 0:
                    sidecar_maps[kind].setdefault(cur, str(fp))
                    entry = {"kind": kind, "name": fn, "source": source, "path": str(fp), "size_bytes": int(fp.stat().st_size)}
                    if kind == "engram_v2":
                        entry["binding_status"] = "unverified_candidate_only"
                    sidecars_out.append(entry)
            elif low.endswith(".safetensors") and has_cfg and not is_fitq2_dir and _is_safetensors_file(fp):
                st_dirs.setdefault(cur, []).append(fp)

    def _display_id(fp: Path, fallback: str) -> str:
        rel = fp.relative_to(root_res).parts
        if source == "hf" and len(rel) >= 2 and rel[0].startswith("models--"):
            return f"{rel[0][8:].replace('--', '/')}:{_extract_quant_label(fp.name, fallback)}"
        return fallback

    for fp in single_ggufs:
        pdir = fp.parent
        models_out.append(_model_entry(_display_id(fp, fp.stem), fp.name, "gguf", source, str(fp), fp.stat().st_size, _extract_quant_label(fp.name), mmproj=sidecar_maps["mmproj"].get(pdir), engram=sidecar_maps["engram_v2"].get(pdir), kloop=sidecar_maps["kloop"].get(pdir)))
    for (pdir, stem, total), s_list in sorted(shard_groups.items()):
        s_list.sort(key=lambda it: it[0])
        first = s_list[0][1]
        models_out.append(_model_entry(_display_id(first, stem), first.name, "gguf_sharded", source, str(first), sum(p.stat().st_size for _, p in s_list), _extract_quant_label(stem), ready=len(s_list) == total and [i for i, _ in s_list] == list(range(1, total + 1)), shards_present=len(s_list), shards_total=total, mmproj=sidecar_maps["mmproj"].get(pdir), engram=sidecar_maps["engram_v2"].get(pdir), kloop=sidecar_maps["kloop"].get(pdir)))
    for fq_dir in sorted(fitq2_dirs):
        entry = _inspect_fitq2_dir(fq_dir, source, sidecar_maps)
        if entry is not None:
            models_out.append(entry)
    for st_dir, st_files in sorted(st_dirs.items()):
        rel = st_dir.relative_to(root_res).parts
        disp = rel[0][8:].replace("--", "/") if len(rel) >= 2 and rel[0].startswith("models--") else st_dir.name
        models_out.append(_model_entry(f"{disp}:safetensors", st_dir.name, "safetensors_convertible", source, str(st_dir), sum(p.stat().st_size for p in st_files), "SAFETENSORS", ready=False, convertible=True, shards_present=len(st_files), shards_total=len(st_files), engram=sidecar_maps["engram_v2"].get(st_dir), kloop=sidecar_maps["kloop"].get(st_dir), convert_command=f"python3 convert_hf_to_gguf.py {shlex.quote(str(st_dir))} --outtype q8_0"))
    return models_out, sidecars_out


def _ollama_tag_from_manifest(manifest_path: Path, manifests_root: Path) -> str:
    rel = manifest_path.relative_to(manifests_root).parts
    if len(rel) >= 3 and rel[1] == "library":
        return f"{rel[2]}:{rel[-1]}"
    return f"{'/'.join(rel[:-1])}:{rel[-1]}" if len(rel) >= 2 else manifest_path.name


def _scan_ollama_models(roots: Iterable[Path]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for base in roots:
        m_dir, b_dir = base / "manifests", base / "blobs"
        if not m_dir.is_dir() or not b_dir.is_dir():
            continue
        b_res = b_dir.resolve()
        for mf in sorted(m_dir.rglob("*")):
            if not mf.is_file() or mf.is_symlink():
                continue
            try:
                layers = json.loads(mf.read_text(encoding="utf-8")).get("layers")
            except (OSError, ValueError):
                continue
            if not isinstance(layers, list):
                continue
            model_digest, proj = None, None
            for layer in layers:
                if not isinstance(layer, dict):
                    continue
                mt, dg = str(layer.get("mediaType", "")), str(layer.get("digest", ""))
                if not dg.startswith("sha256:"):
                    continue
                hx = dg.split(":", 1)[1].strip().lower()
                if not re.fullmatch(r"[0-9a-f]{64}", hx):
                    continue
                blob = (b_dir / f"sha256-{hx}").resolve()
                try:
                    blob.relative_to(b_res)
                except ValueError:
                    continue
                if mt == "application/vnd.ollama.image.model" and _is_gguf_file(blob):
                    model_digest = (dg, blob)
                elif mt == "application/vnd.ollama.image.projector" and _is_gguf_file(blob):
                    proj = str(blob)
            if model_digest:
                dg, blob = model_digest
                tag = _ollama_tag_from_manifest(mf, m_dir)
                found.append(_model_entry(tag, tag, "gguf", "ollama", str(blob), blob.stat().st_size, _extract_quant_label(tag, "gguf"), digest=dg, mmproj=proj))
    return found


def _scan_gguf_tree(root: Path, source: str, *, max_depth: int = 5) -> list[dict[str, Any]]:
    return _scan_compatible_tree(root, source, max_depth=max_depth)[0]


def estimate_gguf_fit(size_bytes: int, *, host: Any | None = None, target_ctx: int = 8192) -> dict[str, Any]:
    if host is None:
        if str(_HERE) not in sys.path:
            sys.path.insert(0, str(_HERE))
        import autoconfig_serve  # noqa: E402
        host = autoconfig_serve.probe_host_profile()
    w_gib = max(0.0, float(size_bytes) / GIB)
    is_uma = bool(getattr(host, "is_uma", False))
    total_ram = float(getattr(host, "total_ram_gib", 16.0))
    budget_gib = round(total_ram * 0.78, 2) if is_uma else round(float(getattr(host, "vram_gib", 8.0)) * 0.90, 2)
    overhead = round(max(0.5, 0.08 * w_gib), 2)
    kv_tok_f16 = max(32768.0, min(524288.0, w_gib * 22000.0))
    target_ctx = max(512, int(target_ctx))
    kv_scale = {"f16": 1.0, "q8_0": 0.53, "q4_0": 0.28}
    best = None
    for kv_t in ("q8_0", "q4_0"):
        for ctx_c in (target_ctx, 8192, 4096, 2048, 1024, 512):
            if ctx_c > target_ctx:
                continue
            kv_g = (ctx_c * kv_tok_f16 * kv_scale[kv_t]) / GIB
            if (hr := budget_gib - (w_gib + kv_g + overhead)) >= 0.0:
                best = (kv_t, ctx_c, kv_g, hr)
                break
        if best is not None:
            break
    if best is not None:
        kv_t, ctx_c, kv_g, hr = best
        verdict, ngl = ("fits" if hr >= 1.0 else "tight"), 999
    else:
        kv_t, ctx_c = "q4_0", 2048
        kv_g = (ctx_c * kv_tok_f16 * kv_scale["q4_0"]) / GIB
        hr = budget_gib - (w_gib + kv_g + overhead)
        verdict = "overflow"
        ngl = 0 if is_uma else max(0, int(math.floor(max(0.0, budget_gib - overhead - kv_g) / max(w_gib, 0.1) * 32)))
    return {
        "weights_gib": round(w_gib, 2), "kv_cache_gib": round(kv_g, 2), "runtime_overhead_gib": overhead,
        "estimated_total_gib": round(w_gib + kv_g + overhead, 2), "available_budget_gib": budget_gib,
        "headroom_gib": round(hr, 2), "fit_verdict": verdict, "fits": verdict in ("fits", "tight"),
        "recommended_ctx": ctx_c, "recommended_kv": kv_t, "recommended_ngl": ngl,
        "host_device_id": str(getattr(host, "device_id", "unknown")), "host_label": str(getattr(host, "label", "Unknown")), "host_is_uma": is_uma,
    }


def _dedup_key(path_str: str) -> tuple[int, int] | str:
    try:
        st = Path(path_str).stat()
        return (int(st.st_dev), int(st.st_ino))
    except OSError:
        return os.path.realpath(path_str)


def discover_local_ggufs(
    *, source: str = "all", ollama_dirs: Iterable[Path] | None = None, lmstudio_dirs: Iterable[Path] | None = None,
    hf_dirs: Iterable[Path] | None = None, local_dirs: Iterable[Path] | None = None,
    extra_dirs: Iterable[Path] | None = None, include_convertible: bool = True,
    host: Any | None = None, target_ctx: int = 8192, sanitized: bool = False,
) -> dict[str, Any]:
    """Universal format-first zero-copy discovery of local GGUFs and sidecars."""
    valid = ("all", "ollama", "lmstudio", "hf", "local", "apps", "custom")
    if source not in valid:
        raise ValueError(f"unsupported discovery source {source!r}; choose from {', '.join(valid)}")
    home = Path.home()
    xdg_c = Path(os.environ.get("XDG_CACHE_HOME", "").strip() or (home / ".cache")).expanduser()
    xdg_d = Path(os.environ.get("XDG_DATA_HOME", "").strip() or (home / ".local" / "share")).expanduser()
    if ollama_dirs is None:
        ollama_dirs = ([Path(os.environ["OLLAMA_MODELS"]).expanduser()] if os.environ.get("OLLAMA_MODELS") else []) + [home / ".ollama" / "models", Path("/usr/share/ollama/.ollama/models")]
    if lmstudio_dirs is None:
        lmstudio_dirs = ([Path(os.environ["LMSTUDIO_MODELS_DIR"]).expanduser()] if os.environ.get("LMSTUDIO_MODELS_DIR") else []) + [home / ".lmstudio" / "models", home / ".cache" / "lm-studio" / "models"]
    if hf_dirs is None:
        hf_dirs = ([Path(os.environ["LLAMA_CACHE"]).expanduser()] if os.environ.get("LLAMA_CACHE") else []) + [default_models_dir(), xdg_c / "huggingface" / "hub"] + ([Path(os.environ["HF_HOME"]).expanduser() / "hub"] if os.environ.get("HF_HOME") else [])
    if local_dirs is None:
        env_d = os.environ.get("SANDRUNES_MODELS_DIR") or os.environ.get("SANDRUNE_MODELS_DIR")
        local_dirs = ([Path(env_d).expanduser()] if env_d else []) + [home / "models", home / "Downloads", home / "Documents"]
    app_dirs = [
        ("jan", home / "jan" / "models"), ("jan", xdg_d / "jan" / "models"),
        ("gpt4all", xdg_d / "nomic.ai" / "GPT4All"), ("gpt4all", home / "Library" / "Application Support" / "nomic.ai" / "GPT4All"),
        ("ramalama", xdg_d / "ramalama" / "store"), ("docker_mr", home / ".docker" / "models"), ("localai", xdg_d / "localai" / "models"),
    ]

    raw_items: list[dict[str, Any]] = []
    raw_sc: list[dict[str, Any]] = []
    if source in ("all", "ollama"):
        raw_items.extend(_scan_ollama_models(ollama_dirs))
    scan_plan = [
        ("lmstudio", lmstudio_dirs, 5), ("hf", hf_dirs, 5), ("local", local_dirs, 3),
    ]
    for tag, dirs, depth in scan_plan:
        if source in ("all", tag):
            for d in dirs:
                ms, sc = _scan_compatible_tree(d, tag, max_depth=depth)
                raw_items.extend(ms)
                raw_sc.extend(sc)
    if source in ("all", "apps"):
        for lbl, root in app_dirs:
            ms, sc = _scan_compatible_tree(root, lbl, max_depth=4)
            raw_items.extend(ms)
            raw_sc.extend(sc)
    if extra_dirs:
        for d in extra_dirs:
            ms, sc = _scan_compatible_tree(Path(d).expanduser(), "custom", max_depth=5)
            raw_items.extend(ms)
            raw_sc.extend(sc)

    deduped: dict[tuple[int, int] | str, dict[str, Any]] = {}
    for item in raw_items:
        if not include_convertible and item.get("format") == "safetensors_convertible":
            continue
        k = _dedup_key(item["path"])
        if k in deduped:
            ex = deduped[k]
            if item["source"] not in ex["sources"]:
                ex["sources"].append(item["source"])
            for sk in ("mmproj_path", "engram_path", "kloop_path"):
                if item.get(sk) and not ex.get(sk):
                    ex[sk] = item[sk]
            continue
        entry = {**item, "sources": [item["source"]], "fit": estimate_gguf_fit(item["size_bytes"], host=host, target_ctx=target_ctx)}
        if sanitized:
            entry["path"] = Path(item["path"]).name
            for sk in ("mmproj_path", "engram_path", "kloop_path"):
                if entry.get(sk):
                    entry[sk] = Path(entry[sk]).name
            if entry.get("convert_command"):
                entry["convert_command"] = "python3 convert_hf_to_gguf.py <model_dir> --outtype q8_0"
        deduped[k] = entry

    deduped_sc: dict[tuple[int, int] | str, dict[str, Any]] = {}
    for sc in raw_sc:
        k = _dedup_key(sc["path"])
        if k not in deduped_sc:
            deduped_sc[k] = {**sc, "path": Path(sc["path"]).name} if sanitized else dict(sc)

    models = sorted(deduped.values(), key=lambda m: (0 if m.get("ready_to_run") else 1, 0 if m["fit"]["fit_verdict"] == "fits" else (1 if m["fit"]["fit_verdict"] == "tight" else 2), m["size_bytes"], m["id"]))
    by_source: dict[str, int] = {}
    by_format: dict[str, int] = {}
    for m in models:
        by_source[m["source"]] = by_source.get(m["source"], 0) + 1
        fmt = str(m.get("format", "gguf"))
        by_format[fmt] = by_format.get(fmt, 0) + 1
    return {"schema": "sandrune.discovered_models.v1", "zero_copy": True, "count": len(models), "by_source": by_source, "by_format": by_format, "models": models, "sidecars": sorted(deduped_sc.values(), key=lambda s: (s["kind"], s["name"]))}


discover_local_models = discover_local_ggufs


def find_discovered_model(spec: str, *, ollama_dirs: Iterable[Path] | None = None, lmstudio_dirs: Iterable[Path] | None = None, hf_dirs: Iterable[Path] | None = None, local_dirs: Iterable[Path] | None = None, host: Any | None = None, target_ctx: int = 8192) -> dict[str, Any] | None:
    clean = _reject_ctrl(spec, "model").lower()
    ready = [m for m in discover_local_ggufs(source="all", ollama_dirs=ollama_dirs, lmstudio_dirs=lmstudio_dirs, hf_dirs=hf_dirs, local_dirs=local_dirs, host=host, target_ctx=target_ctx)["models"] if m.get("ready_to_run", True)]
    for m in ready:
        if clean in (str(m.get("id", "")).lower(), str(m.get("name", "")).lower(), Path(str(m.get("name", ""))).stem.lower()):
            return m
    norm = re.sub(r"[^a-z0-9]+", "", clean)
    if len(norm) >= 4:
        for m in ready:
            if norm in re.sub(r"[^a-z0-9]+", "", str(m.get("id", "")).lower()) or norm in re.sub(r"[^a-z0-9]+", "", str(m.get("name", "")).lower()):
                return m
    return None


def check_server_ready(base_url: str = "http://127.0.0.1:8080", *, timeout: float = 2.0) -> dict[str, Any]:
    root = _validate_loopback_base_url(base_url)
    try:
        data = _http_json(f"{root}/health", timeout=timeout)
        return {"ready": str(data.get("status", "ok")).lower() in ("ok", "ready", "healthy"), "url": root, "detail": data}
    except Exception as exc:  # noqa: silent-swallow
        return {"ready": False, "url": root, "error": str(exc)}


def build_launch_plan(tool: str, *, base_url: str = "http://127.0.0.1:8080", model: str | None = None, api_key: str = "sandrunes-local") -> dict[str, Any]:
    low = _reject_ctrl(tool, "tool").lower()
    if low not in SUPPORTED_LAUNCH_TARGETS:
        raise ValueError(f"unsupported launch target {tool!r}; choose from {', '.join(SUPPORTED_LAUNCH_TARGETS)}")
    root = _reject_ctrl(base_url, "base_url").rstrip("/")
    if not (root.startswith("http://") or root.startswith("https://")):
        raise ValueError("base_url must start with http:// or https://")
    m, key = (_reject_ctrl(model, "model") if model else "local"), _reject_ctrl(api_key, "api_key")
    plans = {
        "claude": ({"ANTHROPIC_BASE_URL": root, "ANTHROPIC_AUTH_TOKEN": key, "ANTHROPIC_API_KEY": key}, ["claude", "--model", m], "Uses SandRunes native Anthropic /v1/messages + /v1/messages/count_tokens API"),
        "codex": ({"OPENAI_BASE_URL": f"{root}/v1", "OPENAI_API_KEY": key}, ["codex", "--model", m], "Uses SandRunes OpenAI /v1/responses + /v1/chat/completions API"),
        "opencode": ({"OPENAI_BASE_URL": f"{root}/v1", "OPENAI_API_KEY": key}, ["opencode"], "Uses SandRunes OpenAI-compatible /v1 endpoint"),
        "cline": ({"OPENAI_BASE_URL": f"{root}/v1", "OPENAI_API_KEY": key}, [], "Set Cline API Provider = OpenAI Compatible, Base URL = OPENAI_BASE_URL"),
        "aider": ({"OPENAI_API_BASE": f"{root}/v1", "OPENAI_API_KEY": key}, ["aider", "--model", f"openai/{m}"], "Uses SandRunes OpenAI-compatible /v1 endpoint"),
        "openwebui": ({"OPENAI_API_BASE_URL": f"{root}/v1", "OPENAI_API_KEY": key}, ["docker", "run", "-d", "-p", "3000:8080", "-e", f"OPENAI_API_BASE_URL={root}/v1", "-e", f"OPENAI_API_KEY={key}", "--name", "open-webui", "ghcr.io/open-webui/open-webui:main"], "Connects Open WebUI via SandRunes OpenAI /v1 endpoint (or point OLLAMA_BASE_URL at `sandrunes router` :8088)"),
    }
    env, cmd, note = plans[low]
    return {
        "tool": low, "base_url": root, "model": m, "env": env,
        "exports": [f"export {k}={shlex.quote(v)}" for k, v in env.items()],
        "argv": cmd, "command": " ".join(shlex.quote(a) for a in cmd) if cmd else "",
        "note": note, "binary_found": bool(cmd and shutil.which(cmd[0])),
    }


def exec_launch_plan(plan: dict[str, Any]) -> int:
    argv = plan.get("argv") or []
    if not argv:
        raise RuntimeError(f"launch target {plan.get('tool')!r} has no CLI binary to exec; export env vars instead")
    if not shutil.which(argv[0]):
        raise FileNotFoundError(f"executable not found on PATH: {argv[0]}")
    return int(subprocess.run(argv, env={**os.environ, **(plan.get("env") or {})}, check=False).returncode)
