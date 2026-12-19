"""Fleet-safe SSH evaluator, VRAM guard (<150 MiB on RTX 2060), remote Z3 runner, and ABBA oracle."""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .device_profiles import DeviceProfile, matches_roof_device, normalize_device_uuid, resolve_device_profile
from .glsl_emitter import EmittedShader, mul_mm_b_type
from .kernel_space import QUANT_SPECS, KernelGenome

def get_remote_host() -> str:
    return os.environ.get("SANDRUNE_EVOLVE_HOST", "gpu-worker")


def get_forbidden_host_tokens() -> Tuple[str, ...]:
    raw = os.environ.get("SANDRUNE_EVOLVE_FORBIDDEN_HOSTS", "localhost,127.0.0.1,blocked-host")
    return tuple(t.strip().lower() for t in raw.split(",") if t.strip())


def get_remote_vk_icd() -> str:
    return os.environ.get("SANDRUNE_EVOLVE_VK_ICD", "").strip()


REMOTE_HOST = "gpu-worker"
REMOTE_BIN_DIR = "/tmp/sandrune-evolve-bin"
REMOTE_SPV_DIR = "/tmp/sandrune-evolve-spv"
ADB_REMOTE_DIR = "/data/local/tmp/sandrune-evolve"
ADB_REMOTE_BIN_DIR = f"{ADB_REMOTE_DIR}/bin"
ADB_REMOTE_SPV_DIR = f"{ADB_REMOTE_DIR}/spv"
ADB_REMOTE_OUT_DIR = f"{ADB_REMOTE_DIR}/out"
ADB_LOCAL_BIN_ENV = "SANDRUNE_ANDROID_VK_RUNNER"
FORBIDDEN_HOST_TOKENS: Tuple[str, ...] = ("localhost", "127.0.0.1", "blocked-host")
MAX_RTX2060_VRAM_MIB = 150.0
MAX_INTEL_UMA_MIB = 512.0
MAX_ANDROID_VRAM_MIB = 256.0
_ADB_SERIAL_RE = re.compile(r"\A[A-Za-z0-9._:@-]{1,128}\Z")
_ADB_SAFE_PATH_RE = re.compile(r"\A/[A-Za-z0-9._/-]{1,240}\Z")
_SAFE_FILENAME_RE = re.compile(r"\A[A-Za-z0-9._-]{1,200}\Z")
_ADB_RC_RE = re.compile(r"(?m)^__SANDRUNE_RC__=(\d+)\r?$")


def _parse_min_uma_avail_mib() -> int:
    raw = os.environ.get("SANDRUNE_EVOLVE_MIN_UMA_AVAIL_MIB", "2000").strip()
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"SANDRUNE_EVOLVE_MIN_UMA_AVAIL_MIB must be positive int, got {raw!r}") from exc
    if val < 256:
        raise ValueError(f"SANDRUNE_EVOLVE_MIN_UMA_AVAIL_MIB must be >= 256 MiB, got {val}")
    return val


def _parse_adb_min_avail_mib() -> int:
    raw = os.environ.get("SANDRUNE_ADB_MIN_AVAIL_MIB", "512").strip()
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"SANDRUNE_ADB_MIN_AVAIL_MIB must be positive int, got {raw!r}") from exc
    if val < 128:
        raise ValueError(f"SANDRUNE_ADB_MIN_AVAIL_MIB must be >= 128 MiB, got {val}")
    return val


def _parse_adb_max_temp_c() -> float:
    raw = os.environ.get("SANDRUNE_ADB_MAX_TEMP_C", "55.0").strip()
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"SANDRUNE_ADB_MAX_TEMP_C must be finite float, got {raw!r}") from exc
    if not math.isfinite(val) or val < 30.0 or val > 90.0:
        raise ValueError(f"SANDRUNE_ADB_MAX_TEMP_C must be in [30.0, 90.0], got {val}")
    return val


MIN_INTEL_HOST_AVAIL_MIB = _parse_min_uma_avail_mib()
ADB_MIN_AVAIL_MIB = _parse_adb_min_avail_mib()
ADB_MAX_TEMP_C = _parse_adb_max_temp_c()
REMOTE_VK_ICD = ""
REMOTE_FORWARDED_ENV_KEYS: frozenset[str] = frozenset()

_RUNNER_READY_HOSTS: set[str] = set()
_UPLOADED_SPVS: set[Tuple[str, str, int]] = set()


@dataclass(frozen=True)
class EvalResult:
    ok: bool
    parity_ok: bool
    nmse: float
    max_abs: float
    max_rel: float
    nan_inf: int
    reg_count: Optional[int]
    shmem_bytes: Optional[int]
    stack_bytes: Optional[int]
    local_mem_bytes: Optional[int]
    binary_size: Optional[int]
    median_us: float
    gflops: float
    vram_peak_mib: float
    samples_us: Tuple[float, ...]
    error: str = ""
    spill_count: Optional[int] = None
    fill_count: Optional[int] = None
    dispatch_width: Optional[int] = None
    cold_pool_mib: int = 0
    cold_pool_slots: int = 1
    cold_pool_bytes: Optional[int] = None
    cache_assisted: Optional[bool] = None


@dataclass(frozen=True)
class AbbaResult:
    ok: bool
    a_parity_ok: bool
    b_parity_ok: bool
    ab_parity_ok: bool
    a_nmse: float
    b_nmse: float
    max_ab_diff: float
    a_reg_count: Optional[int]
    b_reg_count: Optional[int]
    a_shmem_bytes: Optional[int]
    b_shmem_bytes: Optional[int]
    a_median_us: float
    b_median_us: float
    a_gflops: float
    b_gflops: float
    speedup_pct: float
    ci95_low_pct: float
    ci95_high_pct: float
    vram_peak_mib: float
    error: str = ""
    a_spill_count: Optional[int] = None
    b_spill_count: Optional[int] = None
    a_stack_bytes: Optional[int] = None
    b_stack_bytes: Optional[int] = None
    a_dispatch_width: Optional[int] = None
    b_dispatch_width: Optional[int] = None
    effective_iters: Optional[int] = None
    baab_alternation: bool = False
    cold_pool_mib: int = 0
    cold_pool_slots: int = 1
    cold_pool_visited_slots: Optional[int] = None
    cold_pool_allocated_bytes: Optional[int] = None
    cold_pool_bytes: Optional[int] = None
    cache_assisted: Optional[bool] = None
    samples_b_us: Tuple[float, ...] = ()
    device_name: str = ""
    generated_at: str = ""
    device_uuid: str = ""
    timing_source: str = ""
    candidate_cold_pool_bytes: Optional[int] = None


def _opt_int(d: Mapping[str, Any], key: str) -> Optional[int]:
    if key not in d or d[key] is None:
        return None
    val = d[key]
    if type(val) is not int or val < 0:
        raise ValueError(f"Counter {key!r} must be strict non-negative int or None, got {val!r} ({type(val).__name__})")
    return val


def _req_strict_bool(d: Mapping[str, Any], key: str) -> bool:
    if key not in d or type(d[key]) is not bool:
        got = None if key not in d else f"{d[key]!r} ({type(d[key]).__name__})"
        raise ValueError(f"Flag {key!r} must be strict bool, got {got}")
    return d[key]


def _opt_strict_bool(d: Mapping[str, Any], key: str, default: bool = False) -> bool:
    if key not in d:
        return default
    if type(d[key]) is not bool:
        raise ValueError(f"Flag {key!r} must be strict bool, got {d[key]!r} ({type(d[key]).__name__})")
    return d[key]


def _req_strict_int(d: Mapping[str, Any], key: str, *, min_val: int = 0) -> int:
    if key not in d or type(d[key]) is not int:
        got = None if key not in d else f"{d[key]!r} ({type(d[key]).__name__})"
        raise ValueError(f"Integer {key!r} must be strict int, got {got}")
    val = d[key]
    if val < min_val:
        raise ValueError(f"Integer {key!r} must be >= {min_val}, got {val}")
    return val


def _opt_strict_int(d: Mapping[str, Any], key: str, default: int = 0, *, min_val: int = 0) -> int:
    if key not in d:
        return default
    return _req_strict_int(d, key, min_val=min_val)


def _req_finite_float(
    val: Any,
    name: str,
    *,
    min_val: Optional[float] = None,
    strictly_positive: bool = False,
) -> float:
    if type(val) not in (int, float):
        raise ValueError(f"{name} must be int or float, got {val!r} ({type(val).__name__})")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds finite float range") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {fval}")
    if min_val is not None and fval < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {fval}")
    return fval


def _strict_samples(d: Mapping[str, Any], key: str) -> List[float]:
    raw = d.get(key)
    if not isinstance(raw, list) or len(raw) == 0:
        raise ValueError(f"{key!r} must be a non-empty list of positive finite numbers")
    return [_req_finite_float(x, f"{key}[{i}]", strictly_positive=True) for i, x in enumerate(raw)]


def parse_eval_result_json(data: Mapping[str, Any], est_mib: float) -> EvalResult:
    """Parse runner JSON output while keeping omitted hardware counters as None (unknown)."""
    samples = _strict_samples(data, "samples_us")
    return EvalResult(
        ok=True,
        parity_ok=_req_strict_bool(data, "parity_ok"),
        nmse=_req_finite_float(data["nmse"], "nmse", min_val=0.0),
        max_abs=_req_finite_float(data["max_abs"], "max_abs", min_val=0.0),
        max_rel=_req_finite_float(data["max_rel"], "max_rel", min_val=0.0),
        nan_inf=_req_strict_int(data, "nan_inf", min_val=0),
        reg_count=_opt_int(data, "reg_count"),
        shmem_bytes=_opt_int(data, "shmem_bytes"),
        stack_bytes=_opt_int(data, "stack_bytes"),
        local_mem_bytes=_opt_int(data, "local_mem_bytes"),
        binary_size=_opt_int(data, "binary_size"),
        median_us=_req_finite_float(data["median_us"], "median_us", strictly_positive=True),
        gflops=_req_finite_float(data["gflops"], "gflops", min_val=0.0),
        vram_peak_mib=_req_finite_float(data.get("vram_peak_mib", est_mib), "vram_peak_mib", min_val=0.0),
        samples_us=tuple(samples),
        spill_count=_opt_int(data, "spill_count"),
        fill_count=_opt_int(data, "fill_count"),
        dispatch_width=_opt_int(data, "dispatch_width"),
        cold_pool_mib=_opt_strict_int(data, "cold_pool_mib", default=0, min_val=0),
        cold_pool_slots=_opt_strict_int(data, "cold_pool_slots", default=1, min_val=1),
        cold_pool_bytes=_opt_int(data, "cold_pool_bytes"),
        cache_assisted=(
            None if "cache_assisted" not in data or data["cache_assisted"] is None
            else _req_strict_bool(data, "cache_assisted")
        ),
    )


def is_adb_target(host: str) -> bool:
    """Return True if host specifies an Android adb transport target ('adb:default' or 'adb:<serial>')."""
    return isinstance(host, str) and host.startswith("adb:")


def parse_adb_target(host: str) -> Optional[str]:
    """Validate an 'adb:<serial>' or 'adb:default' target and return the serial (or None for default)."""
    if not isinstance(host, str) or not host.startswith("adb:"):
        raise ValueError(f"Expected adb:<serial> or adb:default target, got {host!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in host):
        raise ValueError(f"ADB target contains disallowed control characters: {host!r}")
    spec = host[4:]
    if not spec or spec.startswith("-") or ".." in spec or not _ADB_SERIAL_RE.fullmatch(spec):
        raise ValueError(f"Invalid ADB target serial {spec!r}; rejecting potential shell or option injection")
    return None if spec == "default" else spec


def _adb_base_cmd(host: str) -> List[str]:
    serial = parse_adb_target(host)
    return ["adb"] if serial is None else ["adb", "-s", serial]


def _validate_safe_filename(name: str, label: str = "filename") -> str:
    if not isinstance(name, str) or not _SAFE_FILENAME_RE.fullmatch(name) or ".." in name:
        raise ValueError(f"Unsafe {label}: {name!r}")
    return name


def _validate_adb_remote_path(path: str) -> str:
    if not isinstance(path, str) or not path or any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
        raise ValueError(f"Unsafe Android remote path: {path!r}")
    cleaned = path.rstrip("/")
    if (
        ".." in cleaned
        or _ADB_SAFE_PATH_RE.fullmatch(cleaned) is None
        or not (cleaned == ADB_REMOTE_DIR or cleaned.startswith(ADB_REMOTE_DIR + "/"))
    ):
        raise ValueError(f"Android remote path must reside under {ADB_REMOTE_DIR}: {path!r}")
    return cleaned


def _parse_adb_shell_rc(proc_rc: int, stdout: str) -> Tuple[int, str, bool]:
    """Parse fail-closed __SANDRUNE_RC__=<int> sentinel from adb shell stdout."""
    matches = list(_ADB_RC_RE.finditer(stdout))
    clean_out = _ADB_RC_RE.sub("", stdout)
    if not matches:
        return (proc_rc if proc_rc != 0 else 1), clean_out, False
    remote_rc = int(matches[-1].group(1))
    if proc_rc == 0:
        return remote_rc, clean_out, True
    return (remote_rc if remote_rc != 0 else proc_rc), clean_out, True


def _resolve_local_android_runner(local_bin: Optional[Path] = None) -> Path:
    if local_bin is not None:
        cand = Path(local_bin)
    else:
        env_bin = os.environ.get(ADB_LOCAL_BIN_ENV, "").strip()
        if env_bin:
            if any(ord(ch) < 32 or ord(ch) == 127 for ch in env_bin):
                raise ValueError(f"{ADB_LOCAL_BIN_ENV} contains disallowed control characters")
            cand = Path(env_bin)
        else:
            repo_root = Path(__file__).resolve().parents[3]
            cand = repo_root / "mobile/android/build-arm64-v8a/bin/vk_runner"
    if not cand.is_file():
        raise RuntimeError(
            f"Android arm64-v8a vk_runner binary not found at {cand}; "
            f"build it with mobile/android/build_android.sh or set {ADB_LOCAL_BIN_ENV}"
        )
    return cand


def _adb_mem_and_thermal_probe_cmd() -> str:
    """Android /system/bin/sh probe emitting /proc/meminfo, thermal_zone max temp, and active vk_runner procs."""
    return (
        "UP=$(uptime 2>/dev/null || echo 'up unknown'); "
        "mt=0; ma=0; mf=0; ha=0; "
        "while IFS=' ' read -r k v _; do "
        "case \"$k\" in "
        "MemTotal:) case \"$v\" in ''|*[!0-9]*) ;; *) mt=$((v / 1024));; esac;; "
        "MemAvailable:) case \"$v\" in ''|*[!0-9]*) ;; *) ma=$((v / 1024)); ha=1;; esac;; "
        "MemFree:) case \"$v\" in ''|*[!0-9]*) ;; *) mf=$((v / 1024));; esac;; "
        "esac; "
        "done < /proc/meminfo; "
        "if [ \"$ha\" -eq 0 ]; then ma=$mf; fi; "
        "MAX_MC=-1; "
        "for tf in /sys/class/thermal/thermal_zone*/temp; do "
        "[ -r \"$tf\" ] || continue; "
        "v=$(head -n 1 \"$tf\" 2>/dev/null | tr -d ' \\t\\r\\n'); "
        "case \"$v\" in ''|'-'|*[!0-9-]*|?*-*) continue;; esac; "
        "if [ \"$v\" -gt 0 ] && [ \"$v\" -lt 150 ]; then v=$((v * 1000)); fi; "
        "if [ \"$v\" -ge 1000 ] && [ \"$v\" -le 150000 ] && [ \"$v\" -gt \"$MAX_MC\" ]; then MAX_MC=$v; fi; "
        "done; "
        "printf '%s\\n%d,%d\\nTEMP_MC=%s\\n__PROCS__\\n' \"$UP\" \"$mt\" \"$ma\" \"$MAX_MC\"; "
        "{ ps -A 2>/dev/null || ps; } | grep '[v]k_runner' || true"
    )


def _adb_inline_safety_prefix(min_avail_mib: int, max_temp_c: float) -> str:
    """Inline Android shell guard executed right before vk_runner."""
    max_mc = int(round(max_temp_c * 1000.0))
    return (
        "ACTIVE=$({ ps -A 2>/dev/null || ps; } | grep '[v]k_runner' || true); "
        'if [ -n "$ACTIVE" ]; then echo "CONFLICT:$ACTIVE" >&2; exit 91; fi; '
        "ma=0; mf=0; ha=0; "
        "while IFS=' ' read -r k v _; do "
        "case \"$k\" in "
        "MemAvailable:) case \"$v\" in ''|*[!0-9]*) ;; *) ma=$((v / 1024)); ha=1;; esac;; "
        "MemFree:) case \"$v\" in ''|*[!0-9]*) ;; *) mf=$((v / 1024));; esac;; "
        "esac; "
        "done < /proc/meminfo; "
        "if [ \"$ha\" -eq 0 ]; then ma=$mf; fi; "
        f'if [ -z "$ma" ] || [ "$ma" -lt {int(min_avail_mib)} ]; then '
        'echo "RAM_LOW:$ma" >&2; exit 92; fi; '
        "MAX_MC=-1; "
        "for tf in /sys/class/thermal/thermal_zone*/temp; do "
        "[ -r \"$tf\" ] || continue; "
        "v=$(head -n 1 \"$tf\" 2>/dev/null | tr -d ' \\t\\r\\n'); "
        "case \"$v\" in ''|'-'|*[!0-9-]*|?*-*) continue;; esac; "
        "if [ \"$v\" -gt 0 ] && [ \"$v\" -lt 150 ]; then v=$((v * 1000)); fi; "
        "if [ \"$v\" -ge 1000 ] && [ \"$v\" -le 150000 ] && [ \"$v\" -gt \"$MAX_MC\" ]; then MAX_MC=$v; fi; "
        "done; "
        f'if [ "$MAX_MC" -gt {max_mc} ]; then echo "THERMAL_HIGH:$MAX_MC" >&2; exit 93; fi; '
    )


def _adb_run_and_pull_json(
    host: str,
    run_cmd: str,
    *,
    min_avail_mib: int,
    max_temp_c: float,
) -> Tuple[int, str, str, Optional[Dict[str, Any]]]:
    """Run guarded command via adb shell, redirect JSON stdout to device file, and adb pull it back."""
    adb = _adb_base_cmd(host)
    run_id = uuid.uuid4().hex[:12]
    remote_json = _validate_adb_remote_path(f"{ADB_REMOTE_OUT_DIR}/runner_{run_id}.json")
    q_out_dir = shlex.quote(ADB_REMOTE_OUT_DIR)
    q_json = shlex.quote(remote_json)
    shell_cmd = (
        "( "
        + _adb_inline_safety_prefix(min_avail_mib, max_temp_c)
        + f"mkdir -p {q_out_dir} && {run_cmd} > {q_json}"
        + " ); __sr_rc=$?; printf '\\n__SANDRUNE_RC__=%d\\n' \"$__sr_rc\"; exit \"$__sr_rc\""
    )
    try:
        res = subprocess.run([*adb, "shell", shell_cmd], text=True, capture_output=True)
        eff_rc, clean_out, sentinel_ok = _parse_adb_shell_rc(res.returncode, res.stdout)
        if not sentinel_ok and res.returncode == 0:
            err = res.stderr.strip() or clean_out.strip()
            msg = "Missing __SANDRUNE_RC__ sentinel in adb shell output"
            if err:
                msg = f"{msg}: {err}"
            return eff_rc, clean_out, msg, None
        if eff_rc != 0:
            return eff_rc, clean_out, res.stderr, None
        with tempfile.TemporaryDirectory(prefix="sandrune_adb_pull_") as td:
            local_json = Path(td) / f"runner_{run_id}.json"
            pull = subprocess.run([*adb, "pull", remote_json, str(local_json)], text=True, capture_output=True)
            if pull.returncode != 0 or not local_json.is_file():
                err = pull.stderr.strip() or pull.stdout.strip() or f"adb pull failed for {remote_json}"
                return 1, clean_out, err, None
            raw = local_json.read_text(encoding="utf-8").strip()
            if not raw:
                return 1, "", f"Empty JSON output pulled from {remote_json}", None
            data = json.loads(raw.splitlines()[-1])
            return 0, raw, res.stderr, data
    finally:
        try:
            subprocess.run([*adb, "shell", f"rm -f {q_json}"], text=True, capture_output=True)
        except (OSError, subprocess.SubprocessError):
            pass


def _vendor_matches_device_name(expected_tok: str, dev_name: str, *, is_adb: bool) -> bool:
    if not expected_tok:
        return True
    low_dev = dev_name.lower()
    low_tok = expected_tok.lower()
    if not is_adb:
        return low_tok in low_dev
    aliases = {
        "qualcomm": ("qualcomm", "adreno"),
        "arm": ("arm", "mali", "immortalis"),
        "amd": ("amd", "xclipse", "radeon"),
    }
    return any(tok in low_dev for tok in aliases.get(low_tok, (low_tok,)))


def assert_safe_target(host: str, gpu_index: int) -> None:
    if is_adb_target(host):
        parse_adb_target(host)
        if gpu_index not in (0, 1):
            raise RuntimeError(f"Invalid GPU index {gpu_index}")
        return
    low = host.lower().strip()
    for tok in get_forbidden_host_tokens():
        if tok == low or low.startswith(tok + "."):
            raise RuntimeError(f"SAFETY VIOLATION: target host {host!r} is strictly off-limits!")
    if low in ("localhost", "127.0.0.1", ""):
        raise RuntimeError("SAFETY VIOLATION: refusing local GPU evaluation on localhost/loopback!")
    expected_host = get_remote_host()
    if host != expected_host:
        raise RuntimeError(f"Unsupported remote GPU host {host!r}; only {expected_host!r} is configured.")
    if gpu_index not in (0, 1):
        raise RuntimeError(f"Invalid GPU index {gpu_index}")


def estimate_vram_mib(
    op: str,
    quant_type: str,
    m: int,
    n: int,
    k: int,
    b_type: str = "",
    cold_pool_mib: int = 0,
) -> float:
    """Conservative upper-bound estimate of device VRAM allocated by vk_runner (MiB)."""
    if type(cold_pool_mib) is not int or cold_pool_mib < 0:
        raise ValueError(f"cold_pool_mib must be non-negative int, got {cold_pool_mib!r}")
    q = QUANT_SPECS[quant_type]
    a_bytes = (m * k // q["block_k"]) * q["block_bytes"]
    pool_slots = 1
    if cold_pool_mib > 0 and a_bytes > 0:
        pool_slots = max(1, min(2048, (cold_pool_mib * 1024 * 1024 + a_bytes - 1) // a_bytes))
    effective_a_bytes = a_bytes * pool_slots
    padded_n = max(n, 128) if op.startswith("mul_mm") else n
    if op in ("mul_mat_vecq", "mul_mmq") or b_type == "q8_1_x4":
        b_bytes = padded_n * ((k + 127) // 128) * 144
    else:
        b_elem = 4 if b_type == "f32" else 2
        b_bytes = padded_n * k * b_elem
    d_bytes = m * n * 4
    # Include transient upload/download staging buffer max(a, b, d) (single-slot staging)
    staging = max(a_bytes, b_bytes, d_bytes)
    total = effective_a_bytes + b_bytes + d_bytes + staging + (4 * 1024 * 1024)
    return total / (1024.0 * 1024.0)


def _ps_conflict_filter(gpu_index: int) -> str:
    """Return shell pipeline matching conflicting benchmarks by comm name for target gpu_index."""
    base = "ps -eo pid=,comm=,args= | awk '{c=$2; sub(/^.*\\//, \"\", c); if (c ~ /^(test-backend-op|llama-bench|llama-completio|vk_runner)/) print}'"
    if gpu_index == 1:
        # Ignore processes explicitly pinned to Intel UHD (Vulkan0); still block Vulkan1 and unfiltered runs.
        return f"{base} | grep -vE '(-b|-dev)[[:space:]]+Vulkan0([[:space:]]|$)' || true"
    if gpu_index == 0:
        # Ignore processes explicitly pinned to NVIDIA (Vulkan1); still block Vulkan0 and unfiltered runs.
        return f"{base} | grep -vE '(-b|-dev)[[:space:]]+Vulkan1([[:space:]]|$)' || true"
    return f"{base} || true"


def _uma_mem_probe_cmd() -> str:
    """Portable Linux + macOS shell command printing '<total_mib>,<avail_mib>'."""
    darwin_awk = (
        'tot=$(( $(sysctl -n hw.memsize) / 1048576 )); '
        'psize=$(pagesize); '
        'avail=$(vm_stat | awk -v ps="$psize" \''
        '/Pages free|Pages inactive|Pages speculative/ {gsub(/\\./, "", $NF); sum += $NF} '
        'END {printf "%d", (sum * ps) / 1048576}\'); '
        'echo "${tot},${avail}"'
    )
    return f"if command -v free >/dev/null 2>&1; then free -m | awk '/^Mem:/ {{print $2 \",\" $7}}'; else {darwin_awk}; fi"


def check_remote_safety(
    host: Optional[str] = None,
    gpu_index: int = 1,
    max_vram_mib: Optional[float] = None,
    *,
    min_avail_mib: Optional[int] = None,
    max_temp_c: Optional[float] = None,
) -> Dict[str, Any]:
    """Verify remote uptime, active benchmarks on target GPU, and memory/thermal bounds before running."""
    host = host if host is not None else get_remote_host()
    assert_safe_target(host, gpu_index)
    if is_adb_target(host):
        avail_floor = ADB_MIN_AVAIL_MIB if min_avail_mib is None else int(min_avail_mib)
        temp_ceil = ADB_MAX_TEMP_C if max_temp_c is None else float(max_temp_c)
        res = subprocess.run(
            [*_adb_base_cmd(host), "shell", _adb_mem_and_thermal_probe_cmd()],
            text=True,
            capture_output=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ADB preflight failed on {host}: {res.stderr.strip() or res.stdout.strip()}")
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if len(lines) < 4 or "__PROCS__" not in lines:
            raise RuntimeError(f"Unexpected ADB preflight output on {host}: {res.stdout!r}")
        uptime_line = lines[0]
        m_mem = re.match(r"^(\d+),\s*(\d+)$", lines[1])
        if not m_mem:
            raise RuntimeError(f"Cannot parse Android /proc/meminfo output: {lines[1]!r}")
        mem_total_mib = int(m_mem.group(1))
        mem_avail_mib = int(m_mem.group(2))
        temp_line = lines[2]
        m_temp = re.match(r"^TEMP_MC=(-?\d+)$", temp_line)
        if not m_temp:
            raise RuntimeError(f"Cannot parse Android thermal telemetry output: {temp_line!r}")
        raw_mc = int(m_temp.group(1))
        max_measured_c: Optional[float] = (raw_mc / 1000.0) if raw_mc >= 0 else None
        idx_procs = lines.index("__PROCS__")
        active_procs = [x for x in lines[idx_procs + 1 :] if x]
        if active_procs:
            raise RuntimeError(f"Conflicting GPU benchmark active on {host}: {active_procs}")
        if mem_avail_mib < avail_floor:
            raise RuntimeError(
                f"Android MemAvailable {mem_avail_mib} MiB < {avail_floor} MiB floor (total={mem_total_mib} MiB)"
            )
        if max_measured_c is not None and max_measured_c > temp_ceil:
            raise RuntimeError(
                f"Android thermal guard triggered on {host}: {max_measured_c:.1f} C > {temp_ceil:.1f} C ceiling"
            )
        return {
            "transport": "adb",
            "uptime": uptime_line,
            "vram_used_mib": max(0, mem_total_mib - mem_avail_mib),
            "vram_free_mib": mem_avail_mib,
            "ram_total_mib": mem_total_mib,
            "ram_avail_mib": mem_avail_mib,
            "max_temp_c": max_measured_c,
            "active_procs": active_procs,
        }
    vram_cap = float(MAX_RTX2060_VRAM_MIB if gpu_index == 1 else MAX_INTEL_UMA_MIB) if max_vram_mib is None else float(max_vram_mib)
    ps_pipe = _ps_conflict_filter(gpu_index)
    if gpu_index == 1:
        probe = (
            "uptime && "
            "nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits && "
            "echo __APPS__ && "
            "(nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -v '/app/llama-server' || true) && "
            "echo __PROCS__ && "
            f"({ps_pipe})"
        )
    else:
        probe = (
            "uptime && "
            f"({_uma_mem_probe_cmd()}) && "
            "echo __APPS__ && "
            "echo __PROCS__ && "
            f"({ps_pipe})"
        )
    res = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, probe], text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"SSH preflight failed on {host}: {res.stderr.strip()}")
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if len(lines) < 4 or "__APPS__" not in lines or "__PROCS__" not in lines:
        raise RuntimeError(f"Unexpected preflight output on {host}: {res.stdout!r}")
    uptime_line = lines[0]
    m_mem = re.match(r"^(\d+),\s*(\d+)$", lines[1])
    if not m_mem:
        raise RuntimeError(f"Cannot parse memory telemetry output: {lines[1]!r}")
    mem_a = int(m_mem.group(1))
    mem_b = int(m_mem.group(2))
    idx_apps = lines.index("__APPS__")
    idx_procs = lines.index("__PROCS__")
    extra_apps = [x for x in lines[idx_apps + 1 : idx_procs] if x]
    active_procs = [x for x in lines[idx_procs + 1 :] if x]
    if gpu_index == 1 and extra_apps:
        raise RuntimeError(f"Unexpected compute apps on RTX 2060 ({host}): {extra_apps}")
    if active_procs:
        raise RuntimeError(f"Conflicting GPU benchmark active on {host}: {active_procs}")
    if gpu_index == 1 and mem_b < max(180, int(vram_cap) + 30):
        raise RuntimeError(f"RTX 2060 free VRAM {mem_b} MiB too low (used={mem_a} MiB)")
    if gpu_index == 0 and mem_b < MIN_INTEL_HOST_AVAIL_MIB:
        raise RuntimeError(f"Intel UMA available host RAM {mem_b} MiB < {MIN_INTEL_HOST_AVAIL_MIB} MiB floor (total={mem_a} MiB)")
    return {
        "uptime": uptime_line,
        "vram_used_mib": mem_a if gpu_index == 1 else max(0, mem_a - mem_b),
        "vram_free_mib": mem_b,
        "ram_total_mib": mem_a if gpu_index == 0 else 0,
        "ram_avail_mib": mem_b if gpu_index == 0 else 0,
        "active_procs": active_procs,
    }


def ensure_remote_vk_runner(
    host: Optional[str] = None,
    force_rebuild: bool = False,
    local_bin: Optional[Path] = None,
) -> str:
    """Deploy vk_runner to remote SSH host (compiling from source) or Android adb target (pushing NDK binary)."""
    host = host if host is not None else get_remote_host()
    if is_adb_target(host):
        assert_safe_target(host, 0)
        remote_bin = _validate_adb_remote_path(f"{ADB_REMOTE_BIN_DIR}/vk_runner")
        if not force_rebuild and host in _RUNNER_READY_HOSTS:
            return remote_bin
        if force_rebuild:
            _RUNNER_READY_HOSTS.discard(host)
        android_bin = _resolve_local_android_runner(local_bin)
        adb = _adb_base_cmd(host)
        mkdir_cmd = f"mkdir -p {shlex.quote(ADB_REMOTE_BIN_DIR)} {shlex.quote(ADB_REMOTE_SPV_DIR)}"
        subprocess.run([*adb, "shell", mkdir_cmd], check=True, text=True, capture_output=True)
        subprocess.run([*adb, "push", str(android_bin), remote_bin], check=True, text=True, capture_output=True)
        subprocess.run([*adb, "shell", f"chmod 755 {shlex.quote(remote_bin)}"], check=True, text=True, capture_output=True)
        _RUNNER_READY_HOSTS.add(host)
        return remote_bin

    assert_safe_target(host, 1)
    remote_cpp = f"{REMOTE_BIN_DIR}/vk_runner.cpp"
    remote_bin = f"{REMOTE_BIN_DIR}/vk_runner"
    if not force_rebuild and host in _RUNNER_READY_HOSTS:
        return remote_bin

    if force_rebuild:
        _RUNNER_READY_HOSTS.discard(host)

    local_cpp = Path(__file__).resolve().parent / "vk_runner.cpp"
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"mkdir -p {REMOTE_BIN_DIR} {REMOTE_SPV_DIR}"],
        check=True, text=True, capture_output=True,
    )
    subprocess.run(
        ["scp", "-q", str(local_cpp), f"{host}:{remote_cpp}"],
        check=True, text=True, capture_output=True,
    )
    build_cmd = (
        f"if {'true' if force_rebuild else 'false'} || [ ! -x {remote_bin} ] || [ {remote_cpp} -nt {remote_bin} ]; then "
        f"g++ -O2 -std=c++17 {remote_cpp} -ldl -o {remote_bin}; fi"
    )
    res = subprocess.run(["ssh", "-o", "BatchMode=yes", host, build_cmd], text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"Remote vk_runner build failed:\n{res.stderr}\n{res.stdout}")
    _RUNNER_READY_HOSTS.add(host)
    return remote_bin


def _upload_spv(host: str, spv_path: Path) -> str:
    local_sz = spv_path.stat().st_size
    cache_key = (host, spv_path.name, local_sz)
    if is_adb_target(host):
        safe_name = _validate_safe_filename(spv_path.name, "spv filename")
        remote_spv = _validate_adb_remote_path(f"{ADB_REMOTE_SPV_DIR}/{safe_name}")
        if cache_key in _UPLOADED_SPVS:
            return remote_spv
        adb = _adb_base_cmd(host)
        q_spv = shlex.quote(remote_spv)
        chk = subprocess.run(
            [*adb, "shell", f"[ -s {q_spv} ] && wc -c < {q_spv} | tr -d ' \\r\\n' || echo 0"],
            text=True,
            capture_output=True,
        )
        if chk.returncode != 0 or chk.stdout.strip() != str(local_sz):
            subprocess.run([*adb, "push", str(spv_path), remote_spv], check=True, text=True, capture_output=True)
        _UPLOADED_SPVS.add(cache_key)
        return remote_spv

    remote_spv = f"{REMOTE_SPV_DIR}/{spv_path.name}"
    if cache_key in _UPLOADED_SPVS:
        return remote_spv

    chk = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"[ -s {remote_spv} ] && wc -c < {remote_spv} | tr -d ' ' || echo 0"],
        text=True, capture_output=True,
    )
    if chk.returncode != 0 or chk.stdout.strip() != str(local_sz):
        subprocess.run(["scp", "-q", str(spv_path), f"{host}:{remote_spv}"], check=True, text=True, capture_output=True)
    _UPLOADED_SPVS.add(cache_key)
    return remote_spv


def _inline_safety_prefix(gpu_index: int, max_vram_mib: float, profile: Optional[DeviceProfile] = None) -> str:
    """Remote shell guard executed in the same SSH call right before vk_runner."""
    min_free = max(180, int(max_vram_mib) + 30)
    runtime_device = profile is not None and bool(profile.device_name or profile.device_uuid)
    ps_pipe = _ps_conflict_filter(-1 if runtime_device else gpu_index)
    parts = [
        f"ACTIVE=$({ps_pipe})",
        'if [ -n "$ACTIVE" ]; then echo "CONFLICT:$ACTIVE" >&2; exit 91; fi',
    ]
    nvidia = profile.is_nvidia if runtime_device else gpu_index == 1
    if nvidia:
        parts.extend([
            "EXTRA_APPS=$(nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -v '/app/llama-server' || true)",
            'if [ -n "$EXTRA_APPS" ]; then echo "CONFLICT_APP:$EXTRA_APPS" >&2; exit 91; fi',
            "FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')",
            f'if [ -z "$FREE_MIB" ] || [ "$FREE_MIB" -lt {min_free} ]; then echo "VRAM_LOW:$FREE_MIB" >&2; exit 92; fi',
        ])
    else:
        parts.extend([
            f"AVAIL_MIB=$({_uma_mem_probe_cmd()} | cut -d, -f2)",
            f'if [ -z "$AVAIL_MIB" ] || [ "$AVAIL_MIB" -lt {MIN_INTEL_HOST_AVAIL_MIB} ]; then echo "RAM_LOW:$AVAIL_MIB" >&2; exit 92; fi',
        ])
    return "; ".join(parts) + "; "


def _runner_op_name(genome: KernelGenome) -> str:
    if genome.op == "mul_mat_vecq":
        return "mul_mat_vecq"
    if genome.op == "mul_mat_vec_fp":
        return "mul_mat_vec_fp"
    return "mul_mm"


def _runner_flags(genome: KernelGenome, emitted: EmittedShader, prefix: str = "") -> List[str]:
    is_mmv = genome.op in ("mul_mat_vecq", "mul_mat_vec_fp")
    req_sg = genome.warp_size if (genome.op == "mul_mm_cm1" or (is_mmv and genome.reduction in ("subgroup_no_shmem", "hybrid"))) else 0
    full_sg = 1 if (genome.op == "mul_mm_cm1" or (is_mmv and genome.reduction in ("subgroup_no_shmem", "hybrid"))) else 0
    flags = [
        f"--wg-denoms{prefix}", ",".join(str(x) for x in emitted.wg_denoms),
        f"--spec{prefix}", ",".join(str(x) for x in emitted.spec_constants),
        f"--req-sg{prefix}", str(req_sg),
        f"--full-sg{prefix}", str(full_sg),
    ]
    if emitted.spec_constant_map:
        flags.extend([
            f"--spec-map{prefix}",
            ",".join(f"{sid}={val}" for sid, val in emitted.spec_constant_map),
        ])
    return flags


def _expected_vendor_token(gpu_index: int, profile: Optional[DeviceProfile] = None) -> str:
    if profile is not None:
        v = (profile.vendor or "").strip().lower()
        if v == "nvidia":
            return "NVIDIA"
        if v == "intel":
            return "Intel"
        if v == "apple":
            return "Apple"
        if v == "amd":
            return "AMD"
        if v == "arm":
            return "ARM"
        if v == "qualcomm" and (gpu_index == 0 or bool(get_remote_vk_icd())):
            return "Qualcomm"
    return "NVIDIA" if gpu_index == 1 else "Intel"


def _vk_env_and_device_args(gpu_index: int, profile: Optional[DeviceProfile] = None) -> Tuple[str, List[str]]:
    """Return loader-isolated ICD env + device match args so libvulkan picks the intended GPU."""
    vendor = (profile.vendor or "").strip().lower() if profile is not None else ""
    tok = _expected_vendor_token(gpu_index, profile)
    vk_icd = get_remote_vk_icd()
    if profile is not None and (profile.device_name or profile.device_uuid):
        env = ""
        if vk_icd:
            q_icd = shlex.quote(vk_icd)
            env = f"VK_DRIVER_FILES={q_icd} VK_ICD_FILENAMES={q_icd}"
        device_args = ["--device-index", str(gpu_index)]
        if profile.device_uuid:
            device_args.extend(["--device-uuid", normalize_device_uuid(profile.device_uuid)])
        return env, device_args
    if vk_icd:
        q_icd = shlex.quote(vk_icd)
        env = f"VK_DRIVER_FILES={q_icd} VK_ICD_FILENAMES={q_icd}"
        return env, ["--device-match", tok] if tok else ["--device-index", str(gpu_index)]
    if vendor in ("apple", "amd", "arm") or (vendor == "qualcomm" and gpu_index == 0):
        return "", ["--device-match", tok] if tok else ["--device-index", str(gpu_index)]
    if vendor == "nvidia" or (vendor == "" and gpu_index == 1) or (vendor == "qualcomm" and gpu_index == 1):
        icd = "/usr/share/vulkan/icd.d/nvidia_icd.json"
        env = f"VK_DRIVER_FILES={icd} VK_ICD_FILENAMES={icd} GGML_VK_VISIBLE_DEVICES={gpu_index}"
        return env, ["--device-match", "NVIDIA"]
    icd = "/usr/share/vulkan/icd.d/intel_icd.json"
    env = f"VK_DRIVER_FILES={icd} VK_ICD_FILENAMES={icd} GGML_VK_VISIBLE_DEVICES={gpu_index}"
    return env, ["--device-match", "Intel"]


def run_remote_eval(
    genome: KernelGenome,
    emitted: EmittedShader,
    m: int,
    n: int,
    k: int,
    host: Optional[str] = None,
    gpu_index: int = 1,
    max_vram_mib: Optional[float] = None,
    warmup: int = 2,
    iters: int = 8,
    rounds: int = 5,
    seed: int = 42,
    profile: Optional[DeviceProfile] = None,
    env_overrides: Tuple[Tuple[str, str], ...] = (),
    cold_pool_mib: int = 0,
    local_runner: Optional[Path] = None,
) -> EvalResult:
    """Safely evaluate one compiled SPIR-V kernel on remote GPU via vk_runner."""
    host = host if host is not None else get_remote_host()
    if local_runner is None:
        assert_safe_target(host, gpu_index)
    elif gpu_index < 0 or max_vram_mib is None or not 0 < max_vram_mib < 150:
        raise ValueError("Local Vulkan evaluation requires a device index and a cap below 150 MiB")
    if type(cold_pool_mib) is not int or cold_pool_mib < 0:
        raise ValueError(f"cold_pool_mib must be non-negative int, got {cold_pool_mib!r}")
    if env_overrides:
        unsupported = [k_env for k_env, _ in env_overrides if k_env not in REMOTE_FORWARDED_ENV_KEYS]
        if unsupported:
            raise ValueError(f"Remote vk_runner adapter does not forward env_overrides: {unsupported}")
    adb_mode = local_runner is None and is_adb_target(host)
    default_cap = MAX_ANDROID_VRAM_MIB if adb_mode else (MAX_RTX2060_VRAM_MIB if gpu_index == 1 else MAX_INTEL_UMA_MIB)
    vram_cap = float(default_cap) if max_vram_mib is None else float(max_vram_mib)
    prof = resolve_device_profile(genome.device_profile, profile=profile)
    b_type = mul_mm_b_type(genome, prof)
    runner_op = _runner_op_name(genome)
    # Single-slot floor check (vk_runner safely caps cold_pool_slots to max_vram_mib)
    est_mib = estimate_vram_mib(genome.op, genome.quant_type, m, n, k, b_type=b_type)
    if est_mib > vram_cap:
        return EvalResult(False, False, 1.0, 0.0, 0.0, 0, None, None, None, None, None, 0.0, 0.0, est_mib, (), f"Estimated VRAM {est_mib:.1f} MiB > guard {vram_cap:.1f} MiB")

    if local_runner is not None:
        remote_bin = str(local_runner.resolve())
        remote_spv = str(emitted.spv_path.resolve())
        vk_env, dev_args = "", ["--device-index", str(gpu_index)]
    else:
        remote_bin = ensure_remote_vk_runner(host)
        remote_spv = _upload_spv(host, emitted.spv_path)
        if adb_mode:
            vk_env = ""
            dev_args = ["--device-index", str(gpu_index)]
        else:
            vk_env, dev_args = _vk_env_and_device_args(gpu_index, profile=prof)
    if (local_runner is not None or adb_mode) and prof.device_uuid:
        dev_args.extend(["--device-uuid", normalize_device_uuid(prof.device_uuid)])

    args = [
        remote_bin,
        "--mode", "eval",
        "--op", runner_op,
        "--quant", genome.quant_type,
        "--b-type", b_type,
        "--m", str(m), "--n", str(n), "--k", str(k),
        "--max-vram-mib", f"{vram_cap:.1f}",
        *dev_args,
        "--warmup", str(warmup), "--iters", str(iters), "--rounds", str(rounds), "--seed", str(seed),
    ]
    if cold_pool_mib > 0:
        args.extend(["--cold-pool-mib", str(cold_pool_mib)])
    args.extend([
        "--spv", remote_spv,
        *_runner_flags(genome, emitted, ""),
    ])
    run_part = (f"{vk_env} " if vk_env else "") + " ".join(shlex.quote(a) for a in args)
    if local_runner is not None:
        res = subprocess.run(args, text=True, capture_output=True, timeout=300)
        if res.returncode != 0:
            return EvalResult(False, False, 1.0, 0.0, 0.0, 0, None, None, None, None, None, 0.0, 0.0, est_mib, (), res.stderr.strip())
        data = json.loads(res.stdout.strip().splitlines()[-1])
    elif adb_mode:
        rc, out_s, err_s, pulled_data = _adb_run_and_pull_json(
            host, run_part, min_avail_mib=ADB_MIN_AVAIL_MIB, max_temp_c=ADB_MAX_TEMP_C
        )
        if rc == 91:
            raise RuntimeError(f"Conflicting GPU benchmark active on {host}: {err_s.strip()}")
        if rc == 92:
            raise RuntimeError(f"Memory safety guard failed on {host}: {err_s.strip()}")
        if rc == 93:
            raise RuntimeError(f"Thermal safety guard failed on {host}: {err_s.strip()}")
        if rc != 0 or pulled_data is None:
            err = err_s.strip() or out_s.strip()
            return EvalResult(False, False, 1.0, 0.0, 0.0, 0, None, None, None, None, None, 0.0, 0.0, est_mib, (), err)
        data = pulled_data
    else:
        env_cmd = _inline_safety_prefix(gpu_index, vram_cap, prof) + run_part
        res = subprocess.run(["ssh", "-o", "BatchMode=yes", host, env_cmd], text=True, capture_output=True)
        if res.returncode == 91:
            raise RuntimeError(f"Conflicting GPU benchmark active on {host}: {res.stderr.strip()}")
        if res.returncode == 92:
            raise RuntimeError(f"Memory safety guard failed on {host}: {res.stderr.strip()}")
        if res.returncode != 0:
            err = res.stderr.strip() or res.stdout.strip()
            return EvalResult(False, False, 1.0, 0.0, 0.0, 0, None, None, None, None, None, 0.0, 0.0, est_mib, (), err)
        data = json.loads(res.stdout.strip().splitlines()[-1])

    dev_name = str(data.get("device_name", ""))
    expected_tok = _expected_vendor_token(gpu_index, prof)
    if prof.device_name or prof.device_uuid:
        if not matches_roof_device(prof, {
            "name": dev_name, "device_uuid": data.get("device_uuid"), "vendor_id": data.get("vendor_id"),
        }):
            raise RuntimeError("Vulkan runner device does not match the probed profile")
    elif expected_tok and not _vendor_matches_device_name(expected_tok, dev_name, is_adb=adb_mode):
        raise RuntimeError(f"Expected {expected_tok} device for gpu_index={gpu_index}, got {dev_name!r}")
    return parse_eval_result_json(data, est_mib)


def _median_exact(vals: List[float]) -> float:
    """Exact median averaging the two middle elements for even-length inputs (matches vk_runner.cpp)."""
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _bootstrap_ci_speedup(samples_a: List[float], samples_b: List[float], seed: int = 1234) -> Tuple[float, float]:
    """Deterministic percentile CI for speedup_pct over paired ABBA round means."""
    import random

    if not samples_a or len(samples_a) != len(samples_b):
        raise ValueError("samples_a_us and samples_b_us must be non-empty and equal length")
    rng = random.Random(seed)
    n = len(samples_a)
    spds: List[float] = []
    for _ in range(1000):
        idxs = [rng.randrange(n) for _ in range(n)]
        ma = _median_exact([samples_a[i] for i in idxs])
        mb = _median_exact([samples_b[i] for i in idxs])
        if mb <= 0.0 or not math.isfinite(ma) or not math.isfinite(mb):
            raise ValueError("Sample medians must be finite and > 0")
        spds.append((ma - mb) / mb * 100.0)
    spds.sort()
    return (spds[25], spds[min(len(spds) - 1, 975)])


def beats_random_control(speedup_pct: float, random_speedup_pct: float) -> bool:
    return speedup_pct > random_speedup_pct


def parse_abba_result_json(data: Mapping[str, Any], est_mib: float) -> AbbaResult:
    """Parse ABBA JSON output while keeping absent spill/VGPR/stack/dispatch counters as None."""
    sa = _strict_samples(data, "samples_a_us")
    sb = _strict_samples(data, "samples_b_us")
    ci_lo, ci_hi = _bootstrap_ci_speedup(sa, sb)
    a, b = data["a"], data["b"]
    if not isinstance(a, Mapping) or not isinstance(b, Mapping):
        raise ValueError("ABBA JSON fields 'a' and 'b' must be mappings")
    return AbbaResult(
        samples_b_us=tuple(sb),
        device_name=data.get("device_name", ""),
        generated_at=data.get("generated_at", ""),
        device_uuid=data.get("device_uuid", ""),
        timing_source=data.get("timing_source", ""),
        ok=True,
        a_parity_ok=_req_strict_bool(a, "parity_ok"),
        b_parity_ok=_req_strict_bool(b, "parity_ok"),
        ab_parity_ok=_opt_strict_bool(data, "ab_parity_ok", default=False),
        a_nmse=_req_finite_float(a["nmse"], "a.nmse", min_val=0.0),
        b_nmse=_req_finite_float(b["nmse"], "b.nmse", min_val=0.0),
        max_ab_diff=_req_finite_float(data["max_ab_diff"], "max_ab_diff", min_val=0.0),
        a_reg_count=_opt_int(a, "reg_count"),
        b_reg_count=_opt_int(b, "reg_count"),
        a_shmem_bytes=_opt_int(a, "shmem_bytes"),
        b_shmem_bytes=_opt_int(b, "shmem_bytes"),
        a_median_us=_req_finite_float(a["median_us"], "a.median_us", strictly_positive=True),
        b_median_us=_req_finite_float(b["median_us"], "b.median_us", strictly_positive=True),
        a_gflops=_req_finite_float(a["gflops"], "a.gflops", min_val=0.0),
        b_gflops=_req_finite_float(b["gflops"], "b.gflops", min_val=0.0),
        speedup_pct=_req_finite_float(data["speedup_pct"], "speedup_pct"),
        ci95_low_pct=_req_finite_float(ci_lo, "ci95_low_pct"),
        ci95_high_pct=_req_finite_float(ci_hi, "ci95_high_pct"),
        vram_peak_mib=_req_finite_float(data.get("vram_peak_mib", est_mib), "vram_peak_mib", min_val=0.0),
        a_spill_count=_opt_int(a, "spill_count"),
        b_spill_count=_opt_int(b, "spill_count"),
        a_stack_bytes=_opt_int(a, "stack_bytes"),
        b_stack_bytes=_opt_int(b, "stack_bytes"),
        a_dispatch_width=_opt_int(a, "dispatch_width"),
        b_dispatch_width=_opt_int(b, "dispatch_width"),
        effective_iters=_opt_int(data, "effective_iters"),
        baab_alternation=_opt_strict_bool(data, "baab_alternation", default=False),
        cold_pool_mib=_opt_strict_int(data, "cold_pool_mib", default=0, min_val=0),
        cold_pool_slots=_opt_strict_int(data, "cold_pool_slots", default=1, min_val=1),
        cold_pool_visited_slots=_opt_int(data, "cold_pool_visited_slots"),
        cold_pool_allocated_bytes=_opt_int(data, "cold_pool_allocated_bytes"),
        cold_pool_bytes=_opt_int(data, "cold_pool_bytes"),
        candidate_cold_pool_bytes=_opt_int(data, "candidate_cold_pool_bytes"),
        cache_assisted=(
            None if "cache_assisted" not in data or data["cache_assisted"] is None
            else _req_strict_bool(data, "cache_assisted")
        ),
    )


def _run_remote_paired_runner(
    mode: str,
    genome_a: KernelGenome,
    emitted_a: EmittedShader,
    genome_b: KernelGenome,
    emitted_b: EmittedShader,
    m: int,
    n: int,
    k: int,
    *,
    host: str,
    gpu_index: int,
    max_vram_mib: Optional[float],
    warmup: int,
    iters: int,
    rounds: int,
    seed: int,
    auto_min_leg_ms: float,
    profile: Optional[DeviceProfile],
    env_overrides: Tuple[Tuple[str, str], ...],
    cold_pool_mib: int = 0,
    local_runner: Optional[Path] = None,
) -> Tuple[Optional[Dict[str, Any]], float, str]:
    """Execute vk_runner in paired 'abba' or 'aa' mode with strict safety & device checks."""
    if local_runner is None:
        assert_safe_target(host, gpu_index)
    elif gpu_index < 0 or max_vram_mib is None or not 0 < max_vram_mib < 150:
        raise ValueError("Local Vulkan evaluation requires a device index and a cap below 150 MiB")
    if type(cold_pool_mib) is not int or cold_pool_mib < 0:
        raise ValueError(f"cold_pool_mib must be non-negative int, got {cold_pool_mib!r}")
    min_leg_ms = _req_finite_float(auto_min_leg_ms, "auto_min_leg_ms", min_val=0.0)
    if env_overrides:
        unsupported = [k_env for k_env, _ in env_overrides if k_env not in REMOTE_FORWARDED_ENV_KEYS]
        if unsupported:
            raise ValueError(f"Remote vk_runner adapter does not forward env_overrides: {unsupported}")
    adb_mode = local_runner is None and is_adb_target(host)
    default_cap = MAX_ANDROID_VRAM_MIB if adb_mode else (MAX_RTX2060_VRAM_MIB if gpu_index == 1 else MAX_INTEL_UMA_MIB)
    vram_cap = float(default_cap) if max_vram_mib is None else float(max_vram_mib)
    prof = resolve_device_profile(genome_a.device_profile, profile=profile)
    b_type_a = mul_mm_b_type(genome_a, prof)
    b_type_b = mul_mm_b_type(genome_b, prof)
    if b_type_a != b_type_b:
        raise ValueError(
            f"ABBA activation buffer mismatch: genome_a uses b_type={b_type_a!r} vs genome_b b_type={b_type_b!r}"
        )
    b_type = b_type_a
    est_mib = estimate_vram_mib(genome_a.op, genome_a.quant_type, m, n, k, b_type=b_type)
    if est_mib > vram_cap:
        return None, est_mib, f"VRAM {est_mib:.1f} > {vram_cap:.1f}"

    if local_runner is not None:
        remote_bin = str(local_runner.resolve())
        remote_spv_a = str(emitted_a.spv_path.resolve())
        remote_spv_b = str(emitted_b.spv_path.resolve())
        vk_env, dev_args = "", ["--device-index", str(gpu_index)]
    else:
        remote_bin = ensure_remote_vk_runner(host)
        remote_spv_a = _upload_spv(host, emitted_a.spv_path)
        remote_spv_b = remote_spv_a if emitted_b.spv_path == emitted_a.spv_path else _upload_spv(host, emitted_b.spv_path)
        if adb_mode:
            vk_env = ""
            dev_args = ["--device-index", str(gpu_index)]
        else:
            vk_env, dev_args = _vk_env_and_device_args(gpu_index, profile=prof)
    if (local_runner is not None or adb_mode) and prof.device_uuid:
        dev_args.extend(["--device-uuid", normalize_device_uuid(prof.device_uuid)])

    args = [
        remote_bin,
        "--mode", mode,
        "--op", _runner_op_name(genome_a),
        "--quant", genome_a.quant_type,
        "--b-type", b_type,
        "--m", str(m), "--n", str(n), "--k", str(k),
        "--max-vram-mib", f"{vram_cap:.1f}",
        *dev_args,
        "--warmup", str(warmup), "--iters", str(iters), "--rounds", str(rounds), "--seed", str(seed),
    ]
    if min_leg_ms > 0.0:
        args.extend(["--auto-min-leg-ms", f"{min_leg_ms:.3f}"])
    if cold_pool_mib > 0:
        args.extend(["--cold-pool-mib", str(cold_pool_mib)])
    args.extend([
        "--spv", remote_spv_a,
        *_runner_flags(genome_a, emitted_a, ""),
        "--spv-b", remote_spv_b,
        *_runner_flags(genome_b, emitted_b, "-b"),
    ])
    run_part = (f"{vk_env} " if vk_env else "") + " ".join(shlex.quote(a) for a in args)
    if local_runner is not None:
        res = subprocess.run(args, text=True, capture_output=True, timeout=300)
        if res.returncode != 0:
            return None, est_mib, res.stderr.strip() or res.stdout.strip()
        data = json.loads(res.stdout.strip().splitlines()[-1])
    elif adb_mode:
        rc, out_s, err_s, pulled_data = _adb_run_and_pull_json(
            host, run_part, min_avail_mib=ADB_MIN_AVAIL_MIB, max_temp_c=ADB_MAX_TEMP_C
        )
        if rc == 91:
            raise RuntimeError(f"Conflicting GPU benchmark active on {host}: {err_s.strip()}")
        if rc == 92:
            raise RuntimeError(f"Memory safety guard failed on {host}: {err_s.strip()}")
        if rc == 93:
            raise RuntimeError(f"Thermal safety guard failed on {host}: {err_s.strip()}")
        if rc != 0 or pulled_data is None:
            return None, est_mib, err_s.strip() or out_s.strip()
        data = pulled_data
    else:
        env_cmd = _inline_safety_prefix(gpu_index, vram_cap, prof) + run_part
        res = subprocess.run(["ssh", "-o", "BatchMode=yes", host, env_cmd], text=True, capture_output=True)
        if res.returncode == 91:
            raise RuntimeError(f"Conflicting GPU benchmark active on {host}: {res.stderr.strip()}")
        if res.returncode == 92:
            raise RuntimeError(f"Memory safety guard failed on {host}: {res.stderr.strip()}")
        if res.returncode != 0:
            return None, est_mib, res.stderr.strip() or res.stdout.strip()
        data = json.loads(res.stdout.strip().splitlines()[-1])

    dev_name = str(data.get("device_name", ""))
    expected_tok = _expected_vendor_token(gpu_index, prof)
    if prof.device_name or prof.device_uuid:
        if not matches_roof_device(prof, {
            "name": dev_name, "device_uuid": data.get("device_uuid"), "vendor_id": data.get("vendor_id"),
        }):
            raise RuntimeError("Vulkan runner device does not match the probed profile")
    elif expected_tok and not _vendor_matches_device_name(expected_tok, dev_name, is_adb=adb_mode):
        raise RuntimeError(f"Expected {expected_tok} device for gpu_index={gpu_index}, got {dev_name!r}")
    return data, est_mib, ""


def run_remote_abba(
    genome_a: KernelGenome,
    emitted_a: EmittedShader,
    genome_b: KernelGenome,
    emitted_b: EmittedShader,
    m: int,
    n: int,
    k: int,
    host: Optional[str] = None,
    gpu_index: int = 1,
    max_vram_mib: Optional[float] = None,
    warmup: int = 3,
    iters: int = 10,
    rounds: int = 6,
    seed: int = 42,
    profile: Optional[DeviceProfile] = None,
    env_overrides: Tuple[Tuple[str, str], ...] = (),
    auto_min_leg_ms: float = 0.0,
    cold_pool_mib: int = 0,
    local_runner: Optional[Path] = None,
) -> AbbaResult:
    """Run interleaved A-B-B-A / B-A-A-B verification + timing on identical GPU buffers."""
    host = host if host is not None else get_remote_host()
    data, est_mib, err = _run_remote_paired_runner(
        "abba", genome_a, emitted_a, genome_b, emitted_b, m, n, k,
        host=host, gpu_index=gpu_index, max_vram_mib=max_vram_mib,
        warmup=warmup, iters=iters, rounds=rounds, seed=seed,
        auto_min_leg_ms=auto_min_leg_ms, profile=profile, env_overrides=env_overrides,
        cold_pool_mib=cold_pool_mib, local_runner=local_runner,
    )
    if data is None:
        return AbbaResult(False, False, False, False, 1.0, 1.0, 0.0, None, None, None, None, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, est_mib, err)
    return parse_abba_result_json(data, est_mib)


def calibrate_aa_noise_floor(
    genome: KernelGenome,
    emitted: EmittedShader,
    m: int,
    n: int,
    k: int,
    host: Optional[str] = None,
    gpu_index: int = 1,
    max_vram_mib: Optional[float] = None,
    warmup: int = 3,
    iters: int = 10,
    rounds: int = 6,
    seed: int = 42,
    auto_min_leg_ms: float = 0.0,
    profile: Optional[DeviceProfile] = None,
    env_overrides: Tuple[Tuple[str, str], ...] = (),
    cold_pool_mib: int = 0,
) -> Tuple[float, float, float]:
    """Run A/A self-calibration via vk_runner and return (noise_floor_pct, ci95_low_pct, ci95_high_pct)."""
    host = host if host is not None else get_remote_host()
    data, est_mib, err = _run_remote_paired_runner(
        "aa", genome, emitted, genome, emitted, m, n, k,
        host=host, gpu_index=gpu_index, max_vram_mib=max_vram_mib,
        warmup=warmup, iters=iters, rounds=rounds, seed=seed,
        auto_min_leg_ms=auto_min_leg_ms, profile=profile, env_overrides=env_overrides,
        cold_pool_mib=cold_pool_mib,
    )
    if data is None:
        raise RuntimeError(f"A/A calibration failed on {host}: {err}")
    parsed = parse_abba_result_json(data, est_mib)
    if "aa_noise_floor_pct" in data and data["aa_noise_floor_pct"] is not None:
        noise_floor_pct = _req_finite_float(data["aa_noise_floor_pct"], "aa_noise_floor_pct", min_val=0.0)
    else:
        noise_floor_pct = abs(parsed.speedup_pct)
    return (float(noise_floor_pct), float(parsed.ci95_low_pct), float(parsed.ci95_high_pct))


def run_remote_z3_proofs(swizzle_specs: List[Dict[str, Any]], host: Optional[str] = None) -> Dict[str, Any]:
    """Execute Z3 formal proofs on the configured remote SSH host via uv z3-solver (bijection, inverse, physical bounds, fragment contiguity)."""
    host = host if host is not None else get_remote_host()
    assert_safe_target(host, 1)
    payload_json = json.dumps(swizzle_specs)
    remote_script = f"""
import json, z3
specs = json.loads({payload_json!r})
results = []
for sp in specs:
    n = int(sp['n_bits'])
    rows = [int(x) for x in sp['rows']]
    inv_rows = [int(x) for x in sp['inv_rows']]
    s = z3.Solver()
    x1 = z3.BitVec('x1', n)
    x2 = z3.BitVec('x2', n)
    def apply_mat(x, mat_rows):
        out = z3.BitVecVal(0, n)
        for bi, rm in enumerate(mat_rows):
            p = z3.BitVecVal(0, n)
            for j in range(n):
                if (rm >> j) & 1:
                    p = p ^ ((x >> j) & z3.BitVecVal(1, n))
            out = out | (p << bi)
        return out
    y1, y2 = apply_mat(x1, rows), apply_mat(x2, rows)
    s.push()
    s.add(x1 != x2, y1 == y2)
    bij = (s.check() == z3.unsat)
    s.pop()

    s.push()
    s.add(apply_mat(y1, inv_rows) != x1)
    inv_ok = (s.check() == z3.unsat)
    s.pop()

    bounds_ok = True
    max_rows = sp.get('max_rows')
    max_cols = sp.get('max_cols')
    col_bits = sp.get('col_bits')
    if max_rows is not None and max_cols is not None and col_bits is not None:
        cb = int(col_bits)
        row_mask = z3.BitVecVal((1 << (n - cb)) - 1, n)
        col_mask = z3.BitVecVal((1 << cb) - 1, n)
        r_in = z3.LShR(x1, cb) & row_mask
        c_in = x1 & col_mask
        r_out = z3.LShR(y1, cb) & row_mask
        c_out = y1 & col_mask
        s.push()
        s.add(z3.ULT(r_in, int(max_rows)), z3.ULT(c_in, int(max_cols)))
        s.add(z3.Or(z3.UGE(r_out, int(max_rows)), z3.UGE(c_out, int(max_cols))))
        bounds_ok = (s.check() == z3.unsat)
        s.pop()

    frag_ok = True
    frag_elems = int(sp.get('frag_elems') or 1)
    if frag_elems > 1 and col_bits is not None:
        cb = int(col_bits)
        col_mask = z3.BitVecVal((1 << cb) - 1, n)
        row_mask = z3.BitVecVal((1 << (n - cb)) - 1, n)
        fmask = z3.BitVecVal(frag_elems - 1, n)
        c_in = x1 & col_mask
        c_out = y1 & col_mask
        r_in = z3.LShR(x1, cb) & row_mask
        r_out = z3.LShR(y1, cb) & row_mask
        s.push()
        # Any offset delta inside [0, frag_elems) in the same aligned fragment must preserve exact offset within output fragment and row
        delta = z3.BitVec('delta', n)
        x_d = x1 + delta
        y_d = apply_mat(x_d, rows)
        c_d_out = y_d & col_mask
        r_d_out = z3.LShR(y_d, cb) & row_mask
        s.add((c_in & fmask) == 0, z3.ULT(delta, frag_elems))
        s.add(z3.Or(r_d_out != r_out, c_d_out != (c_out + delta)))
        frag_ok = (s.check() == z3.unsat)
        s.pop()

    results.append({{
        'name': sp['name'],
        'n_bits': n,
        'rows': rows,
        'inv_rows': inv_rows,
        'max_rows': max_rows,
        'max_cols': max_cols,
        'col_bits': col_bits,
        'frag_elems': frag_elems,
        'bijection_unsat': bij,
        'inverse_unsat': inv_ok,
        'bounds_unsat': bounds_ok,
        'frag_contiguity_unsat': frag_ok,
    }})
print(json.dumps({{'all_passed': all(r['bijection_unsat'] and r['inverse_unsat'] and r['bounds_unsat'] and r['frag_contiguity_unsat'] for r in results), 'results': results}}))
"""
    cmd = ["/usr/local/bin/uv", "run", "--no-project", "--with", "z3-solver", "python3", "-"]
    res = subprocess.run(["ssh", "-o", "BatchMode=yes", host, *cmd], input=remote_script, text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"Remote Z3 proof run failed: {res.stderr.strip()}")
    return json.loads(res.stdout.strip().splitlines()[-1])
