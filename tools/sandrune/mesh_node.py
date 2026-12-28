#!/usr/bin/env python3
"""
SandRunes Node Beacon: ultra-lightweight presence beacon, hardware/thermal/RDMA
manifest publisher, and authenticated local llama-server / ggml-rpc-server
lifecycle controller.

Pure Python 3 standard library -- zero third-party dependencies.
Security invariants:
  - Only loopback, RFC1918 LAN, IPv6 ULA, Tailnet CGNAT (100.64.0.0/10), and
    Tailscale ULA (fd7a:115c:a1e0::/48) peers may query or control the beacon.
  - Public /v1/node/manifest never exposes secrets, bearer tokens, or raw /home/ paths.
  - Control mutations fail closed: require allow_control=True AND a non-empty
    control_token verified with hmac.compare_digest.
  - Model starts resolve strictly inside configured models_dir (no traversal or
    escaping symlinks); subprocesses run with shell=False and are stopped by PID only.
  - Client-only nodes unconditionally reject model and RPC start/swap mutations.
"""

from __future__ import annotations

import hmac
import http.client
import http.server
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any
from xml.sax.saxutils import escape as xml_escape

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import mesh  # noqa: E402
import sandrune_common  # noqa: E402

NODE_PROTOCOL_VERSION = 2
NODE_DEFAULT_PORT = mesh.MESH_NODE_DEFAULT_PORT
RPC_DEFAULT_PORT = 50052
NODE_MAX_BODY_BYTES = 16 * 1024
NODE_MANIFEST_CACHE_S = 5.0
NODE_VALID_ROLE_MODES = ("auto", "client-only")
NODE_VALID_KV_TYPES = ("auto", "f16", "q8_0", "q4_0")
_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_DEVICE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:._-]{0,47}$")
_QUANT_RE = re.compile(
    r"(IQ[1-4]_[A-Z0-9_]+|Q[1-8]_[0-9A-Z_]+|MXFP4|BF16|F16|F32|TQ[12]_0)",
    re.IGNORECASE,
)


def _reject_ctrl(value: str, label: str) -> str:
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{label} must not contain control characters")
    return value


def _sanitize_text(value: Any, max_len: int = 128) -> str:
    if value is None:
        return ""
    raw = str(value)
    cleaned = "".join(ch if 32 <= ord(ch) < 127 else " " for ch in raw).strip()
    return cleaned[:max_len]


def _reject_json_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON constant {name} is not allowed")


def node_config_path() -> Path:
    return mesh.mesh_config_dir() / "node.json"


def _read_sandrune_version() -> str:
    pkg = _HERE / "omarchy" / "PKGBUILD"
    try:
        if pkg.is_file():
            text = pkg.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"^pkgver=([0-9]+\.[0-9]+\.[0-9]+)", text, re.M)
            if m:
                return m.group(1)
    except OSError:
        pass
    return "0.9.0"


def _default_models_dirs(models_dir: str | Path | None = None) -> list[Path]:
    if models_dir is not None and str(models_dir).strip():
        return [Path(models_dir).expanduser()]
    env_dir = os.environ.get("SANDRUNE_MODELS_DIR", "").strip()
    if env_dir:
        return [Path(env_dir).expanduser()]
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    data_base = Path(xdg_data).expanduser() if xdg_data else (Path.home() / ".local" / "share")
    dirs = [Path.home() / "models", data_base / "sandrune" / "models"]
    out: list[Path] = []
    seen: set[str] = set()
    for d in dirs:
        key = str(d)
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def load_node_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or node_config_path()
    defaults: dict[str, Any] = {
        "node_name": _sanitize_text(socket.gethostname(), 48) or "sandrune-node",
        "role_mode": "auto",
        "port": NODE_DEFAULT_PORT,
        "allow_control": False,
        "control_token": None,
        "serve_ports": [8080],
        "rpc_port": RPC_DEFAULT_PORT,
        "thermal_reject_c": 85.0,
        "thermal_abort_c": 95.0,
    }
    if not cfg_path.is_file():
        return defaults
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return defaults
    if not isinstance(raw, dict):
        return defaults
    role_mode = str(raw.get("role_mode", "auto")).strip().lower()
    if role_mode not in NODE_VALID_ROLE_MODES:
        role_mode = "auto"
    port_raw = raw.get("port", NODE_DEFAULT_PORT)
    port = port_raw if isinstance(port_raw, int) and not isinstance(port_raw, bool) and 1 <= port_raw <= 65535 else NODE_DEFAULT_PORT
    rpc_port_raw = raw.get("rpc_port", RPC_DEFAULT_PORT)
    rpc_port = rpc_port_raw if isinstance(rpc_port_raw, int) and not isinstance(rpc_port_raw, bool) and 1 <= rpc_port_raw <= 65535 else RPC_DEFAULT_PORT
    tok = raw.get("control_token")
    clean_tok: str | None = None
    if isinstance(tok, str) and tok.strip():
        try:
            clean_tok = _reject_ctrl(tok.strip(), "control_token")
        except ValueError:
            clean_tok = None
    serve_ports: list[int] = []
    for sp in (raw.get("serve_ports") or [8080])[:16]:
        if isinstance(sp, int) and not isinstance(sp, bool) and 1 <= sp <= 65535 and sp not in serve_ports:
            serve_ports.append(sp)
    if not serve_ports:
        serve_ports = [8080]
    t_rej = raw.get("thermal_reject_c", 85.0)
    t_abt = raw.get("thermal_abort_c", 95.0)
    thermal_reject_c = float(t_rej) if isinstance(t_rej, (int, float)) and not isinstance(t_rej, bool) and math.isfinite(float(t_rej)) else 85.0
    thermal_abort_c = float(t_abt) if isinstance(t_abt, (int, float)) and not isinstance(t_abt, bool) and math.isfinite(float(t_abt)) else 95.0
    return {
        "node_name": _sanitize_text(raw.get("node_name") or defaults["node_name"], 48) or defaults["node_name"],
        "role_mode": role_mode,
        "port": port,
        "allow_control": bool(raw.get("allow_control", False)),
        "control_token": clean_tok,
        "serve_ports": serve_ports,
        "rpc_port": rpc_port,
        "thermal_reject_c": thermal_reject_c,
        "thermal_abort_c": thermal_abort_c,
    }


def save_node_config(cfg: dict[str, Any], path: Path | None = None) -> None:
    cfg_path = path or node_config_path()
    payload: dict[str, Any] = {
        "version": NODE_PROTOCOL_VERSION,
        "node_name": _sanitize_text(cfg.get("node_name") or socket.gethostname(), 48) or "sandrune-node",
        "role_mode": cfg.get("role_mode", "auto") if cfg.get("role_mode") in NODE_VALID_ROLE_MODES else "auto",
        "port": int(cfg.get("port", NODE_DEFAULT_PORT)),
        "allow_control": bool(cfg.get("allow_control", False)),
        "serve_ports": [int(p) for p in (cfg.get("serve_ports") or [8080]) if isinstance(p, int) and not isinstance(p, bool) and 1 <= p <= 65535],
        "rpc_port": int(cfg.get("rpc_port", RPC_DEFAULT_PORT)),
        "thermal_reject_c": float(cfg.get("thermal_reject_c", 85.0)),
        "thermal_abort_c": float(cfg.get("thermal_abort_c", 95.0)),
    }
    tok = cfg.get("control_token")
    if isinstance(tok, str) and tok.strip():
        payload["control_token"] = _reject_ctrl(tok.strip(), "control_token")
    sandrune_common.atomic_write_json(cfg_path, payload, mode=0o600, refuse_symlink=True)


def compute_node_role(
    role_mode: str,
    servers: list[dict[str, Any]],
    rpc_active: bool,
) -> str:
    """Authoritative SandRunes mesh node role classification."""
    if str(role_mode).strip().lower() == "client-only":
        return "client-only"
    if any(isinstance(s, dict) and s.get("status") == "online" for s in servers):
        return "serving"
    if rpc_active:
        return "rpc-worker"
    return "standby"


def _probe_mem_info_darwin() -> tuple[float | None, float | None]:
    try:
        import hardware as _hw_mod  # noqa: PLC0415
    except ImportError:
        try:
            from . import hardware as _hw_mod  # type: ignore[no-redef] # noqa: PLC0415
        except ImportError:
            _hw_mod = None
    if _hw_mod is not None:
        mi = _hw_mod.get_mem_info()
        if mi.total_gib > 0:
            return round(mi.total_gib, 2), round(mi.available_gib, 2)
    try:
        res = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=1.5, check=False)
        if res.returncode == 0 and res.stdout.strip().isdigit():
            total_gib = round(int(res.stdout.strip()) / (1024.0 ** 3), 2)
            return total_gib, round(total_gib * 0.65, 2)
    except (OSError, subprocess.SubprocessError):
        pass
    return None, None


def _probe_mem_info() -> tuple[float | None, float | None, float | None]:
    total_gib: float | None = None
    avail_gib: float | None = None
    if os.path.isfile("/proc/meminfo"):
        try:
            vals: dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        vals[parts[0].rstrip(":")] = int(parts[1])
            if "MemTotal" in vals:
                total_gib = round(vals["MemTotal"] / (1024.0 * 1024.0), 2)
            if "MemAvailable" in vals:
                avail_gib = round(vals["MemAvailable"] / (1024.0 * 1024.0), 2)
        except OSError:
            pass
    elif platform.system() == "Darwin":
        total_gib, avail_gib = _probe_mem_info_darwin()
    safe_budget: float | None = None
    if total_gib is not None and avail_gib is not None:
        safe_budget = round(max(0.0, min(avail_gib * 0.85, total_gib - 2.5)), 2)
    return total_gib, avail_gib, safe_budget


def _probe_thermal_c() -> float | None:
    best_c: float | None = None
    hwmon = Path("/sys/class/hwmon")
    if hwmon.is_dir():
        try:
            for d in hwmon.iterdir():
                for tf in d.glob("temp*_input"):
                    try:
                        raw = tf.read_text(encoding="utf-8").strip()
                        if raw.isdigit():
                            c = int(raw) / 1000.0
                            if 5.0 <= c <= 125.0 and (best_c is None or c > best_c):
                                best_c = round(c, 1)
                    except OSError:
                        continue
        except OSError:
            pass
    if best_c is None and shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if res.returncode == 0:
                first = res.stdout.strip().splitlines()[0].strip() if res.stdout.strip() else ""
                fv = float(first)
                if math.isfinite(fv) and 5.0 <= fv <= 125.0:
                    best_c = round(fv, 1)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return best_c


_CACHE_LOCK = threading.Lock()
_STATIC_GPU_CACHE: tuple[str, str, float | None] | None = None
_TB_CACHE_AT: float = 0.0
_TB_CACHE_IFACES: list[dict[str, str]] = []


def _probe_gpu_summary() -> tuple[str, str, bool, float | None]:
    global _STATIC_GPU_CACHE
    coopmat = bool(os.environ.get("HK_ENABLE_COOPMAT") in ("1", "true", "yes"))
    with _CACHE_LOCK:
        if _STATIC_GPU_CACHE is not None:
            gpu_c, backend_c, peak_bw_c = _STATIC_GPU_CACHE
            return gpu_c, backend_c, coopmat, peak_bw_c
    gpu = ""
    backend = ""
    peak_bw: float | None = None
    if platform.system() != "Darwin" and shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                line = res.stdout.strip().splitlines()[0]
                gpu = _sanitize_text(line.split(",")[0], 64)
                backend = "cuda/vulkan"
                if "2060" in gpu:
                    peak_bw = 264.0
                elif "orin" in gpu.lower():
                    peak_bw = 102.0
        except (OSError, subprocess.SubprocessError):
            pass
    if not gpu and platform.system() == "Darwin":
        try:
            res = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                gpu = _sanitize_text(res.stdout.strip(), 64)
                backend = "metal"
        except (OSError, subprocess.SubprocessError):
            pass
    if not gpu:
        gpu = _sanitize_text(f"{platform.system()} {platform.machine()}", 64)
        backend = "vulkan" if shutil.which("vulkaninfo") else "cpu"
    with _CACHE_LOCK:
        _STATIC_GPU_CACHE = (gpu, backend, peak_bw)
    return gpu, backend, coopmat, peak_bw


def _probe_vram_info() -> tuple[float | None, float | None]:
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 2:
                    free_gib = round(float(parts[0]) / 1024.0, 2)
                    tot_gib = round(float(parts[1]) / 1024.0, 2)
                    return free_gib, tot_gib
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    total_gib, avail_gib, _safe = _probe_mem_info()
    return avail_gib, total_gib


def detect_local_interconnects() -> tuple[bool, list[dict[str, str]]]:
    """
    Detect RDMA, Thunderbolt, LAN, and Tailnet interconnects without exposing
    public addresses or modifying system state.
    """
    has_rdma = False
    interfaces: list[dict[str, str]] = []
    ib_dir = Path("/sys/class/infiniband")
    if ib_dir.is_dir():
        try:
            devs = [d.name for d in ib_dir.iterdir() if d.is_dir()]
            if devs:
                has_rdma = True
                lan_ip_ib = mesh.detect_primary_lan_ip()
                if lan_ip_ib:
                    interfaces.append({"kind": "rdma", "ip": lan_ip_ib, "label": _sanitize_text(devs[0], 32)})
        except OSError:
            pass
    if platform.system() == "Darwin":
        global _TB_CACHE_AT, _TB_CACHE_IFACES
        cached_tb: list[dict[str, str]] | None = None
        with _CACHE_LOCK:
            now_tb = time.monotonic()
            if _TB_CACHE_AT > 0.0 and (now_tb - _TB_CACHE_AT) < 5.0:
                cached_tb = list(_TB_CACHE_IFACES)
        if cached_tb is not None:
            interfaces.extend(cached_tb)
        else:
            tb_found: list[dict[str, str]] = []
            try:
                res = subprocess.run(
                    ["ifconfig", "bridge0"],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                if res.returncode == 0 and "status: active" in res.stdout:
                    m = re.search(r"\binet\s+(\d+\.\d+\.\d+\.\d+)\b", res.stdout)
                    if m:
                        try:
                            canon, transport = mesh.classify_mesh_host(m.group(1))
                            if transport in ("lan", "tailnet"):
                                tb_found.append({"kind": "thunderbolt", "ip": canon, "label": "bridge0"})
                        except ValueError:
                            pass
            except (OSError, subprocess.SubprocessError):
                pass
            with _CACHE_LOCK:
                _TB_CACHE_IFACES = tb_found
                _TB_CACHE_AT = time.monotonic()
            interfaces.extend(tb_found)
    lan_ip = mesh.detect_primary_lan_ip()
    if lan_ip and not any(it["ip"] == lan_ip and it["kind"] in ("rdma", "thunderbolt") for it in interfaces):
        interfaces.append({"kind": "lan", "ip": lan_ip, "label": "lan"})
    ts_ip = mesh.detect_local_tailnet_ip()
    if ts_ip and not any(it["ip"] == ts_ip for it in interfaces):
        interfaces.append({"kind": "tailnet", "ip": ts_ip, "label": "tailnet"})
    return has_rdma, interfaces[:8]


def _scan_models_sanitized(
    dirs: list[Path],
    safe_budget_gib: float | None,
) -> tuple[list[dict[str, Any]], dict[str, Path]]:
    """
    Scan local model directories returning sanitized public metadata (zero raw
    filesystem paths) plus an internal model_id -> resolved Path map for safe starts.
    """
    public: list[dict[str, Any]] = []
    allow_map: dict[str, Path] = {}
    seen_names: set[str] = set()
    budget = safe_budget_gib if safe_budget_gib is not None else 0.0
    for base in dirs:
        try:
            base_resolved = base.resolve()
            if not base_resolved.is_dir():
                continue
        except OSError:
            continue
        try:
            entries = sorted(base_resolved.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for p in entries:
            if len(public) >= 64:
                break
            if p.suffix.lower() not in (".gguf", ".kloop", ".keng"):
                continue
            try:
                if p.is_symlink():
                    resolved = p.resolve()
                    if not resolved.is_relative_to(base_resolved):
                        continue
                else:
                    resolved = p.resolve()
                if not resolved.is_file():
                    continue
                size_bytes = resolved.stat().st_size
            except OSError:
                continue
            clean_name = _sanitize_text(p.name, 96)
            if not clean_name or clean_name in seen_names:
                continue
            if p.suffix.lower() != ".gguf":
                tag = "ADDON"
            elif budget > 0:
                sz = size_bytes / (1024.0 ** 3)
                if sz <= budget * 0.85:
                    tag = "FITS_CLEAN"
                elif sz <= budget:
                    tag = "TIGHT"
                else:
                    tag = "TOO_LARGE"
            else:
                tag = "UNKNOWN"
            seen_names.add(clean_name)
            q_match = _QUANT_RE.search(clean_name)
            quant = q_match.group(1).upper() if q_match else ""
            public.append({
                "model_id": clean_name,
                "name": clean_name,
                "size_gib": round(size_bytes / (1024.0 ** 3), 2),
                "tag": tag,
                "quant": quant,
            })
            allow_map[clean_name] = resolved
    return public, allow_map


def _tcp_port_open(host: str, port: int, timeout_s: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def _probe_local_llama_server(
    port: int,
    *,
    managed: bool = False,
    timeout_s: float = 0.45,
    hosts: tuple[str, ...] = ("127.0.0.1",),
) -> dict[str, Any] | None:
    """Probe local llama-server on each candidate host until one answers.

    Non-loopback binds are not reachable via 127.0.0.1 (and vice versa), so the
    caller passes every plausible local address; hosts are deduplicated.
    """
    seen: set[str] = set()
    for host in hosts:
        clean = str(host or "").strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        info = _probe_local_llama_server_on_host(clean, int(port), managed=managed, timeout_s=timeout_s)
        if info is not None:
            return info
    return None


def _probe_local_llama_server_on_host(
    host: str, port: int, *, managed: bool, timeout_s: float
) -> dict[str, Any] | None:
    pinned = mesh.resolve_and_pin_mesh_host(host, int(port), scheme="http")
    try:
        h_code, h_body = mesh._http_get_json_pinned(pinned, "/health", token=None, timeout_s=timeout_s)
    except (OSError, http.client.HTTPException, ValueError):
        return None
    if h_code in (401, 403):
        return {
            "port": int(port),
            "status": "auth_required",
            "active_model": "",
            "models": [],
            "engine": "SandRunes",
            "build_info": "",
            "n_ctx": 0,
            "slots_total": 0,
            "slots_busy": 0,
            "auth_required": True,
            "managed": managed,
        }
    if h_code != 200 or (isinstance(h_body, dict) and h_body.get("status") not in (None, "ok", "loading model")):
        return None
    models: list[str] = []
    auth_req = False
    try:
        m_code, m_body = mesh._http_get_json_pinned(pinned, "/v1/models", token=None, timeout_s=timeout_s)
        if m_code in (401, 403):
            auth_req = True
        elif m_code == 200 and isinstance(m_body, dict):
            for item in (m_body.get("data") or [])[:16]:
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    mid = _sanitize_text(item["id"], 96)
                    if mid and mid not in models:
                        models.append(mid)
    except (OSError, http.client.HTTPException, ValueError):
        pass
    details = mesh.probe_llama_details(pinned, token=None, timeout_s=timeout_s)
    return {
        "port": int(port),
        "status": "online",
        "active_model": models[0] if models else "",
        "models": models,
        "engine": details["engine"] or "SandRunes",
        "build_info": details["build_info"],
        "n_ctx": details["n_ctx"],
        "slots_total": details["slots_total"],
        "slots_busy": details["slots_busy"],
        "auth_required": auth_req,
        "managed": managed,
    }


def _find_sandrune_cli() -> str | None:
    cand = _HERE / "sandrune"
    if cand.is_file():
        return sys.executable
    return shutil.which("sandrune")


def _find_rpc_server_bin() -> str | None:
    candidates: list[Path] = []
    env_dir = os.environ.get("SANDRUNE_BIN_DIR", "").strip()
    if env_dir:
        base = Path(env_dir).expanduser()
        candidates.extend([base / "ggml-rpc-server", base / "rpc-server"])
    repo_bin = _HERE.parent.parent / "build-sandrune" / "bin"
    candidates.extend([repo_bin / "ggml-rpc-server", repo_bin / "rpc-server"])
    for p in candidates:
        if p.is_file() and os.access(str(p), os.X_OK):
            return str(p)
    for name in ("ggml-rpc-server", "rpc-server"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _terminate_pid_proc(proc: subprocess.Popen[Any], timeout_s: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    if os.name == "posix":
        # Children are spawned with start_new_session=True, so signalling the
        # process group also stops grandchildren (sandrune -> llama-server).
        try:
            pgid = os.getpgid(proc.pid)
        except (OSError, ProcessLookupError):
            pgid = None
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGTERM)
                proc.wait(timeout=timeout_s)
                return
            except ProcessLookupError:
                return
            except (OSError, subprocess.SubprocessError):
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except (OSError, ProcessLookupError):
                    pass
                try:
                    proc.wait(timeout=2.0)
                except (OSError, subprocess.SubprocessError):
                    pass
                return
    try:
        proc.terminate()
        proc.wait(timeout=timeout_s)
    except (OSError, subprocess.SubprocessError):
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except (OSError, subprocess.SubprocessError):
            pass


class NodeModelManager:
    """Thread-safe local llama-server child lifecycle controller (strict allowlist + PID kill)."""

    def __init__(self, models_dirs: list[Path], bind_host: str = "127.0.0.1") -> None:
        self._models_dirs = list(models_dirs)
        self._bind_host = bind_host
        self._lock = threading.Lock()
        self._op_lock = threading.RLock()
        self._procs: dict[int, dict[str, Any]] = {}

    def _resolve_model_path(self, model_name: str) -> Path:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model name must not be empty")
        raw = _reject_ctrl(model_name.strip(), "model")
        if "/" in raw or "\\" in raw or ".." in raw:
            raise ValueError("model name must not contain path separators or traversal")
        _, allow_map = _scan_models_sanitized(self._models_dirs, None)
        target = allow_map.get(raw)
        if target is None or not target.is_file():
            raise FileNotFoundError(f"model not found in allowed models directory: {raw}")
        return target

    def managed_ports(self) -> list[int]:
        with self._lock:
            dead = [p for p, info in self._procs.items() if info["proc"].poll() is not None]
            for p in dead:
                self._procs.pop(p, None)
            return sorted(self._procs.keys())

    def start_model(
        self,
        *,
        model: str,
        port: int = 8080,
        alias: str | None = None,
        ctx: int | None = None,
        kv_type: str = "auto",
        host: str | None = None,
        serve_token: str | None = None,
    ) -> dict[str, Any]:
        if isinstance(port, bool) or not isinstance(port, int) or not (1024 <= port <= 65535):
            raise ValueError("port must be an integer in 1024..65535")
        kv_clean = str(kv_type or "auto").strip().lower()
        if kv_clean not in NODE_VALID_KV_TYPES:
            raise ValueError(f"invalid kv_type {kv_type!r}")
        if ctx is not None and (isinstance(ctx, bool) or not isinstance(ctx, int) or not (512 <= ctx <= 1048576)):
            raise ValueError("ctx must be an integer in 512..1048576")
        bind = host or self._bind_host
        canon_host = mesh.resolve_bind_host_ip(bind)
        resolved_path = self._resolve_model_path(model)
        clean_alias = _sanitize_text(alias or resolved_path.stem, 64)
        if not _ALIAS_RE.fullmatch(clean_alias):
            clean_alias = re.sub(r"[^A-Za-z0-9._-]+", "-", clean_alias).lstrip("._-").rstrip("-")[:64]
            if not _ALIAS_RE.fullmatch(clean_alias):
                clean_alias = "sandrune-model"

        cli_script = _HERE / "sandrune"
        if cli_script.is_file():
            argv = [sys.executable, str(cli_script)]
        else:
            found = shutil.which("sandrune")
            if not found:
                raise RuntimeError("sandrune CLI executable not found")
            argv = [found]
        argv.extend([
            "serve",
            str(resolved_path),
            "--foreground",
            "--host",
            canon_host,
            "--port",
            str(port),
            "--alias",
            clean_alias,
        ])
        if ctx is not None:
            argv.extend(["--ctx", str(ctx)])
        if kv_clean != "auto":
            argv.extend(["--kv-type", kv_clean])
        env = dict(os.environ)
        if serve_token is not None and str(serve_token).strip():
            env["LLAMA_API_KEY"] = _reject_ctrl(str(serve_token).strip(), "serve_token")

        with self._op_lock:
            with self._lock:
                existing = self._procs.get(port)
                if existing is not None and existing["proc"].poll() is None:
                    raise RuntimeError(f"managed model already running on port {port}")
                proc = subprocess.Popen(
                    argv,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=env,
                    shell=False,
                    start_new_session=(os.name == "posix"),
                )
                self._procs[port] = {
                    "proc": proc,
                    "model": resolved_path.name,
                    "alias": clean_alias,
                    "started_at": time.time(),
                }
            # A CLI that dies immediately (bad flags, missing binary deps) must
            # surface as an error instead of a "started" response.
            time.sleep(0.15)
            if proc.poll() is not None:
                with self._lock:
                    if self._procs.get(port, {}).get("proc") is proc:
                        self._procs.pop(port, None)
                raise RuntimeError(
                    f"managed model exited immediately on port {port} (code {proc.returncode})"
                )
        return {
            "ok": True,
            "action": "model_start",
            "port": port,
            "pid": proc.pid,
            "model": resolved_path.name,
            "alias": clean_alias,
        }

    def stop_model(self, *, port: int | None = None) -> dict[str, Any]:
        with self._op_lock:
            targets: list[tuple[int, dict[str, Any]]] = []
            with self._lock:
                if port is not None:
                    info = self._procs.pop(int(port), None)
                    if info is not None:
                        targets.append((int(port), info))
                else:
                    for p, info in list(self._procs.items()):
                        targets.append((p, info))
                    self._procs.clear()
            if not targets:
                return {"ok": False, "action": "model_stop", "error": "no managed model running", "stopped": []}
            stopped: list[dict[str, Any]] = []
            for p, info in targets:
                _terminate_pid_proc(info["proc"])
                stopped.append({"port": p, "pid": info["proc"].pid, "model": info["model"]})
            return {"ok": True, "action": "model_stop", "stopped": stopped}

    def swap_model(
        self,
        *,
        model: str,
        port: int = 8080,
        alias: str | None = None,
        ctx: int | None = None,
        kv_type: str = "auto",
        host: str | None = None,
        serve_token: str | None = None,
    ) -> dict[str, Any]:
        with self._op_lock:
            prev_model: str | None = None
            with self._lock:
                old = self._procs.get(int(port))
                if old is not None:
                    prev_model = old["model"]
            # Validate target model BEFORE stopping the current server so a typo never causes downtime.
            self._resolve_model_path(model)
            if prev_model is not None:
                self.stop_model(port=int(port))
            started = self.start_model(
                model=model,
                port=int(port),
                alias=alias,
                ctx=ctx,
                kv_type=kv_type,
                host=host,
                serve_token=serve_token,
            )
            started["action"] = "model_swap"
            started["previous_model"] = prev_model
            return started

    def stop_all(self) -> None:
        with self._op_lock:
            with self._lock:
                items = list(self._procs.values())
                self._procs.clear()
            for info in items:
                _terminate_pid_proc(info["proc"])


class NodeRpcManager:
    """Thread-safe local ggml-rpc-server lifecycle controller (cache -c enabled by default)."""

    def __init__(self, default_bind_host: str = "127.0.0.1", default_port: int = RPC_DEFAULT_PORT) -> None:
        self._default_bind_host = default_bind_host
        self._default_port = int(default_port)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[Any] | None = None
        self._port: int = int(default_port)
        self._cache_enabled: bool = False
        self._device: str = ""

    def status(self) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is not None:
                self._proc = None
            alive = self._proc is not None
            port = self._port
            cache_en = self._cache_enabled
            dev = self._device
        if not alive and port > 0:
            # A non-loopback bind is invisible on 127.0.0.1 and vice versa.
            for probe_host in dict.fromkeys([h for h in (str(self._default_bind_host), "127.0.0.1") if h]):
                if _tcp_port_open(probe_host, port, timeout_s=0.15):
                    alive = True
                    break
        return {"active": alive, "port": port, "cache_enabled": cache_en, "device": dev}

    def start(
        self,
        *,
        host: str | None = None,
        port: int | None = None,
        use_cache: bool = True,
        device: str | None = None,
        threads: int | None = None,
    ) -> dict[str, Any]:
        bind = host or self._default_bind_host
        canon_host = mesh.resolve_bind_host_ip(bind)
        target_port = int(port if port is not None else self._default_port)
        if not (1024 <= target_port <= 65535):
            raise ValueError("RPC port must be in 1024..65535")
        clean_dev = ""
        if device is not None and str(device).strip():
            clean_dev = str(device).strip()
            if not _DEVICE_RE.fullmatch(clean_dev):
                raise ValueError("invalid RPC device identifier")
        rpc_bin = _find_rpc_server_bin()
        if not rpc_bin:
            raise RuntimeError("ggml-rpc-server binary not found (build with -DGGML_RPC=ON)")
        argv = [rpc_bin, "-H", canon_host, "-p", str(target_port)]
        if use_cache:
            argv.append("-c")
        if clean_dev:
            argv.extend(["--device", clean_dev])
        if threads is not None and isinstance(threads, int) and not isinstance(threads, bool) and 1 <= threads <= 256:
            argv.extend(["-t", str(threads)])

        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError(f"managed RPC worker already running on port {self._port}")
            proc = subprocess.Popen(
                argv,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=False,
                start_new_session=(os.name == "posix"),
            )
            self._proc = proc
            self._port = target_port
            self._cache_enabled = bool(use_cache)
            self._device = clean_dev
        return {
            "ok": True,
            "action": "rpc_start",
            "host": canon_host,
            "port": target_port,
            "pid": proc.pid,
            "cache_enabled": bool(use_cache),
            "device": clean_dev,
        }

    def stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            port = self._port
            self._proc = None
            self._cache_enabled = False
            self._device = ""
        if proc is None:
            return {"ok": False, "action": "rpc_stop", "error": "no managed RPC worker running"}
        _terminate_pid_proc(proc)
        return {"ok": True, "action": "rpc_stop", "port": port, "pid": proc.pid}


class NodeState:
    """Thread-safe manifest builder and controller backing SandruneNodeServer."""

    def __init__(
        self,
        *,
        config: dict[str, Any],
        models_dir: str | Path | None = None,
        bind_host: str = "127.0.0.1",
        config_path: Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self.config = dict(config)
        self.config_path = config_path or node_config_path()
        self.models_dirs = _default_models_dirs(models_dir)
        self.bind_host = bind_host
        self.version = _read_sandrune_version()
        self.model_manager = NodeModelManager(self.models_dirs, bind_host=bind_host)
        self.rpc_manager = NodeRpcManager(
            default_bind_host=bind_host,
            default_port=int(self.config.get("rpc_port", RPC_DEFAULT_PORT)),
        )
        self._hw_cache: dict[str, Any] | None = None
        self._hw_cache_at = 0.0

    def _collect_hw_and_models(self) -> tuple[dict[str, Any], list[dict[str, Any]], bool, list[dict[str, str]], float | None, float | None]:
        now = time.monotonic()
        with self._lock:
            cached = self._hw_cache
            age = now - self._hw_cache_at
        if cached is not None and age < NODE_MANIFEST_CACHE_S:
            return (
                cached["hw"],
                cached["models"],
                cached["rdma"],
                cached["ifaces"],
                cached["free_gib"],
                cached["tot_gib"],
            )
        mem_tot, mem_avail, safe_budget = _probe_mem_info()
        gpu, backend, coopmat, peak_bw = _probe_gpu_summary()
        thermal_c = _probe_thermal_c()
        has_rdma, ifaces = detect_local_interconnects()
        free_gib, tot_gib = _probe_vram_info()
        models, _allow = _scan_models_sanitized(self.models_dirs, safe_budget)
        cfg = self.get_config_copy()
        hw = {
            "gpu": gpu,
            "backend": backend,
            "coopmat": coopmat,
            "arch": _sanitize_text(platform.machine() or "unknown", 24),
            "os": _sanitize_text(platform.system().lower(), 24),
            "mem_total_gib": mem_tot,
            "mem_available_gib": mem_avail,
            "safe_budget_gib": safe_budget,
            "thermal_c": thermal_c,
            "thermal_reject_c": float(cfg.get("thermal_reject_c", 85.0)),
            "thermal_abort_c": float(cfg.get("thermal_abort_c", 95.0)),
            "peak_bw_gbs": peak_bw,
        }
        bundle = {
            "hw": hw,
            "models": models,
            "rdma": has_rdma,
            "ifaces": ifaces,
            "free_gib": free_gib,
            "tot_gib": tot_gib,
        }
        with self._lock:
            self._hw_cache = bundle
            self._hw_cache_at = time.monotonic()
        return hw, models, has_rdma, ifaces, free_gib, tot_gib

    def get_config_copy(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.config)

    def build_manifest(self) -> dict[str, Any]:
        cfg = self.get_config_copy()
        hw, models, has_rdma, ifaces, free_gib, tot_gib = self._collect_hw_and_models()
        managed = set(self.model_manager.managed_ports())
        ports: list[int] = []
        for p in [*sorted(managed), *(cfg.get("serve_ports") or [8080])]:
            if p not in ports:
                ports.append(int(p))
        servers: list[dict[str, Any]] = []
        for p in ports[:8]:
            info = _probe_local_llama_server(
                p, managed=(p in managed), hosts=(str(self.bind_host), "127.0.0.1")
            )
            if info is not None:
                servers.append(info)
        rpc_st = self.rpc_manager.status()
        role_mode = str(cfg.get("role_mode", "auto"))
        role = compute_node_role(role_mode, servers, bool(rpc_st["active"]))
        return {
            "service": "sandrune-node",
            "protocol": NODE_PROTOCOL_VERSION,
            "node_name": cfg.get("node_name", "sandrune-node"),
            "role": role,
            "role_mode": role_mode,
            "sandrune_installed": True,
            "sandrune_version": self.version,
            "engine": "SandRunes",
            "control_enabled": bool(cfg.get("allow_control", False) and cfg.get("control_token")),
            "auth_required": bool(cfg.get("control_token")),
            "hardware": hw,
            "servers": servers,
            "available_models": models,
            "rpc": {
                "active": bool(rpc_st["active"]),
                "port": int(rpc_st["port"]),
                "rdma": has_rdma,
                "cache_enabled": bool(rpc_st["cache_enabled"]),
                "device": _sanitize_text(rpc_st["device"], 48),
                "free_gib": free_gib,
                "total_gib": tot_gib,
                "interfaces": ifaces,
            },
        }

    def set_role_mode(self, role_mode: str) -> dict[str, Any]:
        mode = str(role_mode or "").strip().lower()
        if mode not in NODE_VALID_ROLE_MODES:
            raise ValueError(f"role_mode must be one of {NODE_VALID_ROLE_MODES}")
        with self._lifecycle_lock:
            with self._lock:
                self.config["role_mode"] = mode
                save_node_config(self.config, path=self.config_path)
                self._hw_cache_at = 0.0
            if mode == "client-only":
                self.model_manager.stop_all()
                self.rpc_manager.stop()
        manifest = self.build_manifest()
        return {"ok": True, "action": "set_role", "role_mode": mode, "role": manifest["role"]}

    def start_model(self, **kwargs: Any) -> dict[str, Any]:
        with self._lifecycle_lock:
            if self.get_config_copy().get("role_mode") == "client-only":
                raise PermissionError("Node is configured as client-only")
            return self.model_manager.start_model(**kwargs)

    def swap_model(self, **kwargs: Any) -> dict[str, Any]:
        with self._lifecycle_lock:
            if self.get_config_copy().get("role_mode") == "client-only":
                raise PermissionError("Node is configured as client-only")
            return self.model_manager.swap_model(**kwargs)

    def start_rpc(self, **kwargs: Any) -> dict[str, Any]:
        with self._lifecycle_lock:
            if self.get_config_copy().get("role_mode") == "client-only":
                raise PermissionError("Node is configured as client-only")
            return self.rpc_manager.start(**kwargs)

    def shutdown(self) -> None:
        with self._lifecycle_lock:
            self.model_manager.stop_all()
            self.rpc_manager.stop()


class SandruneNodeServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        node_state: NodeState,
        *,
        tailnet_only: bool = False,
    ) -> None:
        self.address_family = socket.AF_INET6 if ":" in str(server_address[0]) else socket.AF_INET
        self.node_state = node_state
        self.tailnet_only = bool(tailnet_only)
        self.auth_throttle = mesh.AuthFailureThrottle()
        self.tailnet_dns_name: str | None = mesh.detect_self_tailnet_dns() if self.tailnet_only else None
        self._dns_lock = threading.Lock()
        self._dns_probe_at = 0.0
        super().__init__(server_address, _NodeRequestHandler)

    def get_tailnet_dns_name(self) -> str | None:
        """Lazy-refresh the self Tailnet MagicDNS name (retry at most every 60s)."""
        if not self.tailnet_only:
            return None
        with self._dns_lock:
            if self.tailnet_dns_name is None:
                now = time.monotonic()
                if (now - self._dns_probe_at) >= 60.0:
                    self._dns_probe_at = now
                    name = mesh.detect_self_tailnet_dns()
                    if name:
                        self.tailnet_dns_name = name
            return self.tailnet_dns_name

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)):
            return
        super().handle_error(request, client_address)


class _NodeRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 15
    disable_nagle_algorithm = True

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _client_allowed(self) -> bool:
        srv: SandruneNodeServer = self.server  # type: ignore[assignment]
        peer_ip = str(self.client_address[0] or "").split("%", 1)[0]
        try:
            _canon, transport = mesh.classify_mesh_host(peer_ip)
        except ValueError:
            return False
        if srv.tailnet_only:
            return transport in ("loopback", "tailnet")
        return transport in ("loopback", "tailnet", "lan")

    def _host_header_allowed(self) -> bool:
        srv: SandruneNodeServer = self.server  # type: ignore[assignment]
        host_hdr = (self.headers.get("Host") or "").strip().lower()
        if not host_hdr:
            return False
        h = host_hdr
        port_num: int | None = None
        if h.startswith("["):
            end = h.find("]")
            if end < 0:
                return False
            rest = h[end + 1 :]
            if rest:
                if not (rest.startswith(":") and rest[1:].isascii() and rest[1:].isdigit()):
                    return False
                port_num = int(rest[1:])
            h = h[1:end]
        elif h.count(":") == 1:
            h, _, port_s = h.partition(":")
            if not (port_s.isascii() and port_s.isdigit()):
                return False
            port_num = int(port_s)
        expected_port = getattr(srv, "server_port", None)
        if expected_port is not None and (80 if port_num is None else port_num) != int(expected_port):
            return False
        bound_host = str(srv.server_address[0]).strip().lower().strip("[]")
        allowed_hosts = {bound_host, "127.0.0.1", "::1", "localhost"} if bound_host in ("127.0.0.1", "::1", "localhost") else {bound_host}
        if srv.tailnet_only:
            dns_name = srv.get_tailnet_dns_name()
            if dns_name:
                allowed_hosts.add(dns_name)
        return h in allowed_hosts

    @staticmethod
    def _parse_opt_port(raw: Any, default: int | None) -> int | None:
        if raw is None:
            return default
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError("port must be an integer in 1..65535")
        if not (1 <= raw <= 65535):
            raise ValueError("port must be an integer in 1..65535")
        return raw

    def _validate_tailnet_host(self, raw_host: Any) -> str | None:
        srv: SandruneNodeServer = self.server  # type: ignore[assignment]
        if raw_host is None or (isinstance(raw_host, str) and not raw_host.strip()):
            return str(srv.server_address[0]) if srv.tailnet_only else None
        if not isinstance(raw_host, str):
            raise ValueError("host must be a string")
        clean = _reject_ctrl(raw_host.strip(), "host")
        return mesh.resolve_bind_host_ip(clean, tailnet_only=srv.tailnet_only)

    def _require_control_auth(self) -> tuple[int, dict[str, Any]] | None:
        srv: SandruneNodeServer = self.server  # type: ignore[assignment]
        cfg = srv.node_state.get_config_copy()
        if not cfg.get("allow_control") or not cfg.get("control_token"):
            return 403, {"error": "control_disabled", "detail": "Node control is disabled on this beacon"}
        peer_ip = str(self.client_address[0] or "").split("%", 1)[0]
        if srv.auth_throttle.is_throttled(peer_ip):
            return 403, {"error": "auth_throttled", "detail": "Too many failed control token attempts"}
        auth_hdr = (self.headers.get("Authorization") or "").strip()
        if not auth_hdr.startswith("Bearer "):
            return 401, {"error": "unauthorized", "detail": "Bearer control token required"}
        provided = auth_hdr[7:].strip()
        expected = str(cfg["control_token"])
        if not provided or not hmac.compare_digest(provided, expected):
            srv.auth_throttle.record_failure(peer_ip)
            return 401, {"error": "unauthorized", "detail": "Invalid control token"}
        srv.auth_throttle.reset_ip(peer_ip)
        return None

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = (self.headers.get("Content-Length") or "").strip()
        if not raw_len.isascii() or not raw_len.isdigit():
            raise ValueError("Content-Length must be a positive integer")
        length = int(raw_len)
        if length <= 0 or length > NODE_MAX_BODY_BYTES:
            raise ValueError(f"request body must be 1..{NODE_MAX_BODY_BYTES} bytes")
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ValueError("truncated request body")
        obj = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
        if not isinstance(obj, dict):
            raise ValueError("JSON body must be an object")
        return obj

    def do_GET(self) -> None:
        if not self._client_allowed():
            self._send_json(403, {"error": "forbidden_peer"})
            return
        if not self._host_header_allowed():
            self._send_json(403, {"error": "forbidden_host"})
            return
        srv: SandruneNodeServer = self.server  # type: ignore[assignment]
        path = self.path.split("?", 1)[0]
        if path == "/v1/node/health":
            man = srv.node_state.build_manifest()
            self._send_json(200, {
                "ok": True,
                "service": "sandrune-node",
                "protocol": NODE_PROTOCOL_VERSION,
                "role": man["role"],
                "auth_required": man["auth_required"],
                "control_enabled": man["control_enabled"],
            })
            return
        if path == "/v1/node/manifest":
            self._send_json(200, srv.node_state.build_manifest())
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        if not self._client_allowed():
            self._send_json(403, {"error": "forbidden_peer"})
            return
        if not self._host_header_allowed():
            self._send_json(403, {"error": "forbidden_host"})
            return
        origin = (self.headers.get("Origin") or "").strip().lower()
        if origin:
            host_hdr = (self.headers.get("Host") or "").strip().lower()
            norm_host = host_hdr[:-3] if host_hdr.endswith(":80") else host_hdr
            if origin not in {f"http://{host_hdr}", f"http://{norm_host}"}:
                self._send_json(403, {"error": "forbidden_origin"})
                return
        sec_fetch = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch and sec_fetch not in ("same-origin", "none"):
            self._send_json(403, {"error": "forbidden_cross_site"})
            return
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            self._send_json(415, {"error": "unsupported_media_type"})
            return
        auth_err = self._require_control_auth()
        if auth_err is not None:
            self._send_json(auth_err[0], auth_err[1])
            return
        srv: SandruneNodeServer = self.server  # type: ignore[assignment]
        path = self.path.split("?", 1)[0]
        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_json(400, {"error": "invalid_request", "detail": _sanitize_text(exc, 160)})
            return

        if path == "/v1/node/role":
            try:
                res = srv.node_state.set_role_mode(str(body.get("role_mode", "")))
                self._send_json(200, res)
            except ValueError as exc:
                self._send_json(400, {"error": "invalid_role", "detail": _sanitize_text(exc, 160)})
            return

        try:
            if path == "/v1/node/model/start":
                raw_p = body["port"] if "port" in body else 8080
                if raw_p is None:
                    raise ValueError("port must be an integer in 1..65535")
                port_val = self._parse_opt_port(raw_p, 8080)
                if port_val is None:
                    raise ValueError("port must be an integer in 1..65535")
                res = srv.node_state.start_model(
                    model=str(body.get("model", "")),
                    port=port_val,
                    alias=body.get("alias"),
                    ctx=body.get("ctx"),
                    kv_type=str(body.get("kv_type", "auto")),
                    host=self._validate_tailnet_host(body.get("host")),
                    serve_token=body.get("serve_token"),
                )
                self._send_json(200, res)
            elif path == "/v1/node/model/stop":
                res = srv.node_state.model_manager.stop_model(
                    port=self._parse_opt_port(body.get("port"), None)
                )
                self._send_json(200 if res.get("ok") else 404, res)
            elif path == "/v1/node/model/swap":
                raw_p = body["port"] if "port" in body else 8080
                if raw_p is None:
                    raise ValueError("port must be an integer in 1..65535")
                port_val = self._parse_opt_port(raw_p, 8080)
                if port_val is None:
                    raise ValueError("port must be an integer in 1..65535")
                res = srv.node_state.swap_model(
                    model=str(body.get("model", "")),
                    port=port_val,
                    alias=body.get("alias"),
                    ctx=body.get("ctx"),
                    kv_type=str(body.get("kv_type", "auto")),
                    host=self._validate_tailnet_host(body.get("host")),
                    serve_token=body.get("serve_token"),
                )
                self._send_json(200, res)
            elif path == "/v1/node/rpc/start":
                res = srv.node_state.start_rpc(
                    host=self._validate_tailnet_host(body.get("host")),
                    port=self._parse_opt_port(body.get("port"), None),
                    use_cache=bool(body.get("use_cache", True)),
                    device=body.get("device"),
                    threads=body.get("threads"),
                )
                self._send_json(200, res)
            elif path == "/v1/node/rpc/stop":
                res = srv.node_state.rpc_manager.stop()
                self._send_json(200 if res.get("ok") else 404, res)
            else:
                self._send_json(404, {"error": "not_found"})
        except PermissionError as exc:
            self._send_json(403, {"error": "client_only_node", "detail": _sanitize_text(exc, 160)})
        except FileNotFoundError as exc:
            self._send_json(404, {"error": "model_not_found", "detail": _sanitize_text(exc, 160)})
        except ValueError as exc:
            self._send_json(400, {"error": "invalid_request", "detail": _sanitize_text(exc, 160)})
        except RuntimeError as exc:
            self._send_json(409, {"error": "conflict", "detail": _sanitize_text(exc, 160)})
        except OSError as exc:
            self._send_json(500, {"error": "exec_error", "detail": type(exc).__name__})


def _systemd_escape(arg: str) -> str:
    return arg.replace("\\", "\\\\").replace("%", "%%").replace("$", "$$").replace('"', '\\"')


def render_systemd_unit(
    *,
    role_mode: str = "auto",
    port: int = NODE_DEFAULT_PORT,
    tailnet: bool = True,
    allow_control: bool = False,
    node_name: str | None = None,
) -> str:
    mode = role_mode if role_mode in NODE_VALID_ROLE_MODES else "auto"
    exec_bin = shutil.which("sandrune") or str(_HERE / "sandrune")
    parts = [exec_bin, "node", "--role", mode, "--port", str(int(port))]
    if tailnet:
        parts.append("--tailnet")
    if allow_control:
        parts.append("--allow-control")
    if node_name:
        parts.extend(["--name", _sanitize_text(node_name, 48)])
    exec_line = " ".join(f'"{_systemd_escape(p)}"' for p in parts)
    service_body = [f"ExecStart={exec_line}\n", "Restart=on-failure\n", "RestartSec=3\n"]
    # Model/RPC control needs room beyond the 128M beacon-only budget: keep the
    # whole cgroup reachable for clean teardown instead of capping and killing it.
    if allow_control:
        service_body.append("KillMode=control-group\n")
    else:
        service_body.append("MemoryMax=128M\n")
    return (
        "[Unit]\n"
        "Description=SandRunes Mesh Node Beacon\n"
        "After=network-online.target\n\n"
        "[Service]\n"
        + "".join(service_body)
        + "\n[Install]\n"
        "WantedBy=default.target\n"
    )


def render_launchd_plist(
    *,
    role_mode: str = "auto",
    port: int = NODE_DEFAULT_PORT,
    tailnet: bool = True,
    allow_control: bool = False,
    node_name: str | None = None,
) -> str:
    mode = role_mode if role_mode in NODE_VALID_ROLE_MODES else "auto"
    exec_bin = shutil.which("sandrune") or str(_HERE / "sandrune")
    args = [exec_bin, "node", "--role", mode, "--port", str(int(port))]
    if tailnet:
        args.append("--tailnet")
    if allow_control:
        args.append("--allow-control")
    if node_name:
        args.extend(["--name", _sanitize_text(node_name, 48)])
    arg_xml = "\n".join(f"    <string>{xml_escape(a)}</string>" for a in args)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0">\n'
        "<dict>\n"
        "  <key>Label</key><string>tech.kyanitelabs.sandrune.node</string>\n"
        "  <key>ProgramArguments</key>\n"
        "  <array>\n"
        f"{arg_xml}\n"
        "  </array>\n"
        "  <key>RunAtLoad</key><true/>\n"
        "  <key>KeepAlive</key><true/>\n"
        "</dict>\n"
        "</plist>\n"
    )


def install_node_service(
    *,
    role_mode: str = "auto",
    port: int = NODE_DEFAULT_PORT,
    tailnet: bool = True,
    allow_control: bool = False,
    node_name: str | None = None,
) -> dict[str, Any]:
    if platform.system() == "Darwin":
        dest = Path.home() / "Library" / "LaunchAgents" / "tech.kyanitelabs.sandrune.node.plist"
        content = render_launchd_plist(
            role_mode=role_mode,
            port=port,
            tailnet=tailnet,
            allow_control=allow_control,
            node_name=node_name,
        )
        sandrune_common.atomic_write_text(dest, content, mode=0o644, refuse_symlink=True)
        return {"platform": "darwin", "path": str(dest), "enable_cmd": f"launchctl load -w '{dest}'"}
    dest = Path.home() / ".config" / "systemd" / "user" / "sandrune-node.service"
    content = render_systemd_unit(
        role_mode=role_mode,
        port=port,
        tailnet=tailnet,
        allow_control=allow_control,
        node_name=node_name,
    )
    sandrune_common.atomic_write_text(dest, content, mode=0o644, refuse_symlink=True)
    return {
        "platform": "linux",
        "path": str(dest),
        "enable_cmd": "systemctl --user daemon-reload && systemctl --user enable --now sandrune-node.service",
    }


def serve_node(
    *,
    host: str = "127.0.0.1",
    port: int = NODE_DEFAULT_PORT,
    role_mode: str = "auto",
    node_name: str | None = None,
    models_dir: str | None = None,
    allow_control: bool = False,
    control_token: str | None = None,
    tailnet_only: bool = False,
    advertise_mdns: bool | None = None,
) -> int:
    canon_host = mesh.resolve_bind_host_ip(host, tailnet_only=tailnet_only)
    if advertise_mdns is None:
        advertise_mdns = not bool(tailnet_only)
    cfg = load_node_config()
    cfg["role_mode"] = role_mode if role_mode in NODE_VALID_ROLE_MODES else cfg["role_mode"]
    cfg["port"] = int(port)
    if node_name:
        cfg["node_name"] = _sanitize_text(node_name, 48) or cfg["node_name"]
    # Sticky: an explicit --allow-control state wins over the saved config so a
    # later `sandrune node` without the flag turns control back off.
    cfg["allow_control"] = bool(allow_control)
    if control_token == "auto":
        cfg["control_token"] = mesh.generate_share_token()
        print(f"Generated SandRunes node control token: {cfg['control_token']}", file=sys.stderr)
    elif control_token is not None and str(control_token).strip():
        cfg["control_token"] = _reject_ctrl(str(control_token).strip(), "control_token")
    elif cfg["allow_control"] and not cfg.get("control_token"):
        cfg["control_token"] = mesh.generate_share_token()
        print(f"Generated SandRunes node control token: {cfg['control_token']}", file=sys.stderr)
    save_node_config(cfg)

    state = NodeState(config=cfg, models_dir=models_dir, bind_host=canon_host)
    httpd = SandruneNodeServer((canon_host, int(port)), state, tailnet_only=tailnet_only)
    advertiser: mesh.MeshAdvertiser | None = None
    if advertise_mdns:
        man = state.build_manifest()
        advertiser = mesh.MeshAdvertiser(
            port=int(port),
            node_name=cfg["node_name"],
            gpu=man["hardware"]["gpu"],
            model="",
            scope="tailnet" if tailnet_only else "lan",
            auth_required=bool(cfg.get("control_token")),
            tailnet_ip=mesh.detect_local_tailnet_ip(),
            service_type=mesh.MESH_NODE_SERVICE_TYPE,
            extra_txt={"role": man["role"], "ver": man["sandrune_version"]},
        )
        advertiser.start()

    bound_h, bound_p = httpd.server_address[:2]
    print(f"SandRunes Node Beacon v{state.version} listening on {bound_h}:{bound_p} (role_mode={cfg['role_mode']}, control={bool(cfg['allow_control'])})")
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nStopped SandRunes Node Beacon.")
    finally:
        if advertiser is not None:
            advertiser.stop()
        state.shutdown()
        httpd.server_close()
    return 0
