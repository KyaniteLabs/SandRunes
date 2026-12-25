"""Fleet-safe SSH evaluator, VRAM guard (<150 MiB on RTX 2060), remote Z3 runner, and ABBA oracle."""
from __future__ import annotations

from dataclasses import field, make_dataclass
import json, math, os, random, re, shlex, subprocess, tempfile, uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .device_profiles import DeviceProfile, matches_roof_device, normalize_device_uuid, resolve_device_profile
from .glsl_emitter import EmittedShader, mul_mm_b_type
from .kernel_space import QUANT_SPECS, KernelGenome

REMOTE_HOST, REMOTE_BIN_DIR, REMOTE_SPV_DIR = "gpu-worker", "/tmp/sandrune-evolve-bin", "/tmp/sandrune-evolve-spv"
ADB_REMOTE_DIR = "/data/local/tmp/sandrune-evolve"
ADB_REMOTE_BIN_DIR, ADB_REMOTE_SPV_DIR, ADB_REMOTE_OUT_DIR = f"{ADB_REMOTE_DIR}/bin", f"{ADB_REMOTE_DIR}/spv", f"{ADB_REMOTE_DIR}/out"
ADB_LOCAL_BIN_ENV, REMOTE_VK_ICD = "SANDRUNE_ANDROID_VK_RUNNER", ""
FORBIDDEN_HOST_TOKENS: Tuple[str, ...] = ("localhost", "127.0.0.1", "blocked-host")
MAX_RTX2060_VRAM_MIB, MAX_INTEL_UMA_MIB, MAX_ANDROID_VRAM_MIB = 150.0, 512.0, 256.0
_ADB_SERIAL_RE, _ADB_SAFE_PATH_RE = re.compile(r"\A[A-Za-z0-9._:@-]{1,128}\Z"), re.compile(r"\A/[A-Za-z0-9._/-]{1,240}\Z")
_SAFE_FILENAME_RE, _ADB_RC_RE = re.compile(r"\A[A-Za-z0-9._-]{1,200}\Z"), re.compile(r"(?m)^__SANDRUNE_RC__=(\d+)\r?$")
REMOTE_FORWARDED_ENV_KEYS: frozenset[str] = frozenset()
_RUNNER_READY_HOSTS: set[str] = set()
_UPLOADED_SPVS: set[Tuple[str, str, int]] = set()
_VENDOR_TOKENS = {"nvidia": "NVIDIA", "intel": "Intel", "apple": "Apple", "amd": "AMD", "arm": "ARM"}

def get_remote_host() -> str:
    return os.environ.get("SANDRUNE_EVOLVE_HOST", "gpu-worker")

def get_forbidden_host_tokens() -> Tuple[str, ...]:
    return tuple(t.strip().lower() for t in os.environ.get("SANDRUNE_EVOLVE_FORBIDDEN_HOSTS", "localhost,127.0.0.1,blocked-host").split(",") if t.strip())

def get_remote_vk_icd() -> str:
    return os.environ.get("SANDRUNE_EVOLVE_VK_ICD", "").strip()

def _parse_env_num(name: str, default: str, is_float: bool, lo: float, hi: Optional[float] = None) -> Any:
    raw = os.environ.get(name, default).strip()
    try:
        val = float(raw) if is_float else int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be {'finite float' if is_float else 'positive int'}, got {raw!r}") from exc
    if (is_float and not math.isfinite(val)) or val < lo or (hi is not None and val > hi):
        raise ValueError(f"{name} must be {f'in [{lo}, {hi}]' if hi is not None else f'>= {int(lo)} MiB'}, got {val}")
    return val

MIN_INTEL_HOST_AVAIL_MIB: int = _parse_env_num("SANDRUNE_EVOLVE_MIN_UMA_AVAIL_MIB", "2000", False, 256)
ADB_MIN_AVAIL_MIB: int = _parse_env_num("SANDRUNE_ADB_MIN_AVAIL_MIB", "512", False, 128)
ADB_MAX_TEMP_C: float = _parse_env_num("SANDRUNE_ADB_MAX_TEMP_C", "55.0", True, 30.0, 90.0)

def _dc(name: str, req: Tuple[Tuple[str, Any], ...], opt: Tuple[Tuple[str, Any, Any], ...]) -> Any:
    return make_dataclass(name, [*req, *((n, t, field(default=d)) for n, t, d in opt)], frozen=True)

EvalResult = _dc(
    "EvalResult",
    (("ok", bool), ("parity_ok", bool), ("nmse", float), ("max_abs", float), ("max_rel", float), ("nan_inf", int),
     ("reg_count", Optional[int]), ("shmem_bytes", Optional[int]), ("stack_bytes", Optional[int]),
     ("local_mem_bytes", Optional[int]), ("binary_size", Optional[int]), ("median_us", float), ("gflops", float),
     ("vram_peak_mib", float), ("samples_us", Tuple[float, ...])),
    (("error", str, ""), ("spill_count", Optional[int], None), ("fill_count", Optional[int], None),
     ("dispatch_width", Optional[int], None), ("cold_pool_mib", int, 0), ("cold_pool_slots", int, 1),
     ("cold_pool_bytes", Optional[int], None), ("cache_assisted", Optional[bool], None)),
)
AbbaResult = _dc(
    "AbbaResult",
    (("ok", bool), ("a_parity_ok", bool), ("b_parity_ok", bool), ("ab_parity_ok", bool), ("a_nmse", float),
     ("b_nmse", float), ("max_ab_diff", float), ("a_reg_count", Optional[int]), ("b_reg_count", Optional[int]),
     ("a_shmem_bytes", Optional[int]), ("b_shmem_bytes", Optional[int]), ("a_median_us", float), ("b_median_us", float),
     ("a_gflops", float), ("b_gflops", float), ("speedup_pct", float), ("ci95_low_pct", float),
     ("ci95_high_pct", float), ("vram_peak_mib", float)),
    (("error", str, ""), ("a_spill_count", Optional[int], None), ("b_spill_count", Optional[int], None),
     ("a_stack_bytes", Optional[int], None), ("b_stack_bytes", Optional[int], None), ("a_dispatch_width", Optional[int], None),
     ("b_dispatch_width", Optional[int], None), ("effective_iters", Optional[int], None), ("baab_alternation", bool, False),
     ("cold_pool_mib", int, 0), ("cold_pool_slots", int, 1), ("cold_pool_visited_slots", Optional[int], None),
     ("cold_pool_allocated_bytes", Optional[int], None), ("cold_pool_bytes", Optional[int], None),
     ("cache_assisted", Optional[bool], None), ("samples_b_us", Tuple[float, ...], ()), ("device_name", str, ""),
     ("generated_at", str, ""), ("device_uuid", str, ""), ("timing_source", str, ""),
     ("candidate_cold_pool_bytes", Optional[int], None)),
)

def _opt_int(d: Mapping[str, Any], key: str) -> Optional[int]:
    if (val := d.get(key)) is None:
        return None
    if type(val) is not int or val < 0:
        raise ValueError(f"Counter {key!r} must be strict non-negative int or None, got {val!r} ({type(val).__name__})")
    return val

def _req_strict_bool(d: Mapping[str, Any], key: str) -> bool:
    if key not in d or type(d[key]) is not bool:
        raise ValueError(f"Flag {key!r} must be strict bool, got {None if key not in d else f'{d[key]!r} ({type(d[key]).__name__})'}")
    return d[key]

def _req_strict_int(d: Mapping[str, Any], key: str, *, min_val: int = 0) -> int:
    if key not in d or type(d[key]) is not int:
        raise ValueError(f"Integer {key!r} must be strict int, got {None if key not in d else f'{d[key]!r} ({type(d[key]).__name__})'}")
    if d[key] < min_val:
        raise ValueError(f"Integer {key!r} must be >= {min_val}, got {d[key]}")
    return d[key]

def _req_finite_float(val: Any, name: str, *, min_val: Optional[float] = None, strictly_positive: bool = False) -> float:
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
    if not isinstance(raw := d.get(key), list) or not raw:
        raise ValueError(f"{key!r} must be a non-empty list of positive finite numbers")
    return [_req_finite_float(x, f"{key}[{i}]", strictly_positive=True) for i, x in enumerate(raw)]

def parse_eval_result_json(data: Mapping[str, Any], est_mib: float) -> EvalResult:
    return EvalResult(
        ok=True, parity_ok=_req_strict_bool(data, "parity_ok"), nan_inf=_req_strict_int(data, "nan_inf", min_val=0),
        nmse=_req_finite_float(data["nmse"], "nmse", min_val=0.0), max_abs=_req_finite_float(data["max_abs"], "max_abs", min_val=0.0),
        max_rel=_req_finite_float(data["max_rel"], "max_rel", min_val=0.0),
        median_us=_req_finite_float(data["median_us"], "median_us", strictly_positive=True),
        gflops=_req_finite_float(data["gflops"], "gflops", min_val=0.0),
        vram_peak_mib=_req_finite_float(data.get("vram_peak_mib", est_mib), "vram_peak_mib", min_val=0.0),
        samples_us=tuple(_strict_samples(data, "samples_us")),
        cold_pool_mib=0 if "cold_pool_mib" not in data else _req_strict_int(data, "cold_pool_mib", min_val=0),
        cold_pool_slots=1 if "cold_pool_slots" not in data else _req_strict_int(data, "cold_pool_slots", min_val=1),
        cache_assisted=None if data.get("cache_assisted") is None else _req_strict_bool(data, "cache_assisted"),
        **{k: _opt_int(data, k) for k in ("reg_count", "shmem_bytes", "stack_bytes", "local_mem_bytes", "binary_size", "spill_count", "fill_count", "dispatch_width", "cold_pool_bytes")},
    )

def is_adb_target(host: str) -> bool:
    return isinstance(host, str) and host.startswith("adb:")

def parse_adb_target(host: str) -> Optional[str]:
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
    if ".." in cleaned or _ADB_SAFE_PATH_RE.fullmatch(cleaned) is None or not (cleaned == ADB_REMOTE_DIR or cleaned.startswith(ADB_REMOTE_DIR + "/")):
        raise ValueError(f"Android remote path must reside under {ADB_REMOTE_DIR}: {path!r}")
    return cleaned

def _parse_adb_shell_rc(proc_rc: int, stdout: str) -> Tuple[int, str, bool]:
    matches, clean_out = list(_ADB_RC_RE.finditer(stdout)), _ADB_RC_RE.sub("", stdout)
    if not matches:
        return (proc_rc if proc_rc != 0 else 1), clean_out, False
    rc = int(matches[-1].group(1))
    return (rc if proc_rc == 0 else (rc if rc != 0 else proc_rc)), clean_out, True

def _resolve_local_android_runner(local_bin: Optional[Path] = None) -> Path:
    if local_bin is not None:
        cand = Path(local_bin)
    elif env_bin := os.environ.get(ADB_LOCAL_BIN_ENV, "").strip():
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in env_bin):
            raise ValueError(f"{ADB_LOCAL_BIN_ENV} contains disallowed control characters")
        cand = Path(env_bin)
    else:
        cand = Path(__file__).resolve().parents[3] / "mobile/android/build-arm64-v8a/bin/vk_runner"
    if not cand.is_file():
        raise RuntimeError(f"Android arm64-v8a vk_runner binary not found at {cand}; build it with mobile/android/build_android.sh or set {ADB_LOCAL_BIN_ENV}")
    return cand

_ADB_MEM_SH = (
    "mt=0; ma=0; mf=0; ha=0; while IFS=' ' read -r k v _; do case \"$k\" in "
    "MemTotal:) case \"$v\" in ''|*[!0-9]*) ;; *) mt=$((v / 1024));; esac;; "
    "MemAvailable:) case \"$v\" in ''|*[!0-9]*) ;; *) ma=$((v / 1024)); ha=1;; esac;; "
    "MemFree:) case \"$v\" in ''|*[!0-9]*) ;; *) mf=$((v / 1024));; esac;; "
    "esac; done < /proc/meminfo; if [ \"$ha\" -eq 0 ]; then ma=$mf; fi; "
)
_ADB_THERMAL_SH = (
    "MAX_MC=-1; for tf in /sys/class/thermal/thermal_zone*/temp; do [ -r \"$tf\" ] || continue; "
    "v=$(head -n 1 \"$tf\" 2>/dev/null | tr -d ' \\t\\r\\n'); case \"$v\" in ''|'-'|*[!0-9-]*|?*-*) continue;; esac; "
    "if [ \"$v\" -gt 0 ] && [ \"$v\" -lt 150 ]; then v=$((v * 1000)); fi; "
    "if [ \"$v\" -ge 1000 ] && [ \"$v\" -le 150000 ] && [ \"$v\" -gt \"$MAX_MC\" ]; then MAX_MC=$v; fi; done; "
)

def _adb_mem_and_thermal_probe_cmd() -> str:
    return ("UP=$(uptime 2>/dev/null || echo 'up unknown'); " + _ADB_MEM_SH + _ADB_THERMAL_SH
            + "printf '%s\\n%d,%d\\nTEMP_MC=%s\\n__PROCS__\\n' \"$UP\" \"$mt\" \"$ma\" \"$MAX_MC\"; { ps -A 2>/dev/null || ps; } | grep '[v]k_runner' || true")

def _adb_inline_safety_prefix(min_avail_mib: int, max_temp_c: float) -> str:
    return ("ACTIVE=$({ ps -A 2>/dev/null || ps; } | grep '[v]k_runner' || true); if [ -n \"$ACTIVE\" ]; then echo \"CONFLICT:$ACTIVE\" >&2; exit 91; fi; "
            + _ADB_MEM_SH + f'if [ -z "$ma" ] || [ "$ma" -lt {int(min_avail_mib)} ]; then echo "RAM_LOW:$ma" >&2; exit 92; fi; '
            + _ADB_THERMAL_SH + f'if [ "$MAX_MC" -gt {int(round(max_temp_c * 1000.0))} ]; then echo "THERMAL_HIGH:$MAX_MC" >&2; exit 93; fi; ')

def _adb_run_and_pull_json(host: str, run_cmd: str, *, min_avail_mib: int, max_temp_c: float) -> Tuple[int, str, str, Optional[Dict[str, Any]]]:
    adb, run_id = _adb_base_cmd(host), uuid.uuid4().hex[:12]
    remote_json = _validate_adb_remote_path(f"{ADB_REMOTE_OUT_DIR}/runner_{run_id}.json")
    q_json = shlex.quote(remote_json)
    shell_cmd = f"( {_adb_inline_safety_prefix(min_avail_mib, max_temp_c)}mkdir -p {shlex.quote(ADB_REMOTE_OUT_DIR)} && {run_cmd} > {q_json} ); __sr_rc=$?; printf '\\n__SANDRUNE_RC__=%d\\n' \"$__sr_rc\"; exit \"$__sr_rc\""
    try:
        res = subprocess.run([*adb, "shell", shell_cmd], text=True, capture_output=True)
        eff_rc, clean_out, sentinel_ok = _parse_adb_shell_rc(res.returncode, res.stdout)
        if not sentinel_ok and res.returncode == 0:
            err = res.stderr.strip() or clean_out.strip()
            return eff_rc, clean_out, ("Missing __SANDRUNE_RC__ sentinel in adb shell output" + (f": {err}" if err else "")), None
        if eff_rc != 0:
            return eff_rc, clean_out, res.stderr, None
        with tempfile.TemporaryDirectory(prefix="sandrune_adb_pull_") as td:
            local_json = Path(td) / f"runner_{run_id}.json"
            pull = subprocess.run([*adb, "pull", remote_json, str(local_json)], text=True, capture_output=True)
            if pull.returncode != 0 or not local_json.is_file():
                return 1, clean_out, pull.stderr.strip() or pull.stdout.strip() or f"adb pull failed for {remote_json}", None
            if not (raw := local_json.read_text(encoding="utf-8").strip()):
                return 1, "", f"Empty JSON output pulled from {remote_json}", None
            return 0, raw, res.stderr, json.loads(raw.splitlines()[-1])
    finally:
        try:
            subprocess.run([*adb, "shell", f"rm -f {q_json}"], text=True, capture_output=True)
        except (OSError, subprocess.SubprocessError):
            pass  # best-effort remote temp cleanup

def _vendor_matches_device_name(expected_tok: str, dev_name: str, *, is_adb: bool) -> bool:
    if not expected_tok:
        return True
    ld, lt = dev_name.lower(), expected_tok.lower()
    if not is_adb:
        return lt in ld
    aliases = {"qualcomm": ("qualcomm", "adreno"), "arm": ("arm", "mali", "immortalis"), "amd": ("amd", "xclipse", "radeon")}
    return any(tok in ld for tok in aliases.get(lt, (lt,)))

def assert_safe_target(host: str, gpu_index: int) -> None:
    if is_adb_target(host):
        parse_adb_target(host)
    else:
        low = host.lower().strip()
        if any(tok == low or low.startswith(tok + ".") for tok in get_forbidden_host_tokens()):
            raise RuntimeError(f"SAFETY VIOLATION: target host {host!r} is strictly off-limits!")
        if low in ("localhost", "127.0.0.1", ""):
            raise RuntimeError("SAFETY VIOLATION: refusing local GPU evaluation on localhost/loopback!")
        if host != (exp := get_remote_host()):
            raise RuntimeError(f"Unsupported remote GPU host {host!r}; only {exp!r} is configured.")
    if gpu_index not in (0, 1):
        raise RuntimeError(f"Invalid GPU index {gpu_index}")

def estimate_vram_mib(op: str, quant_type: str, m: int, n: int, k: int, b_type: str = "", cold_pool_mib: int = 0) -> float:
    if type(cold_pool_mib) is not int or cold_pool_mib < 0:
        raise ValueError(f"cold_pool_mib must be non-negative int, got {cold_pool_mib!r}")
    q = QUANT_SPECS[quant_type]
    a_bytes = (m * k // q["block_k"]) * q["block_bytes"]
    slots = max(1, min(2048, (cold_pool_mib * 1024 * 1024 + a_bytes - 1) // a_bytes)) if (cold_pool_mib > 0 and a_bytes > 0) else 1
    pn = max(n, 128) if op.startswith("mul_mm") else n
    b_bytes = pn * ((k + 127) // 128) * 144 if (op in ("mul_mat_vecq", "mul_mmq") or b_type == "q8_1_x4") else pn * k * (4 if b_type == "f32" else 2)
    d_bytes = m * n * 4
    return (a_bytes * slots + b_bytes + d_bytes + max(a_bytes, b_bytes, d_bytes) + 4 * 1024 * 1024) / (1024.0 * 1024.0)

def _ps_conflict_filter(gpu_index: int) -> str:
    base = "ps -eo pid=,comm=,args= | awk '{c=$2; sub(/^.*\\//, \"\", c); if (c ~ /^(test-backend-op|llama-bench|llama-completio|vk_runner)/) print}'"
    return f"{base} | grep -vE '(-b|-dev)[[:space:]]+{'Vulkan0' if gpu_index == 1 else 'Vulkan1'}([[:space:]]|$)' || true" if gpu_index in (0, 1) else f"{base} || true"

def _uma_mem_probe_cmd() -> str:
    darwin = 'tot=$(( $(sysctl -n hw.memsize) / 1048576 )); psize=$(pagesize); avail=$(vm_stat | awk -v ps="$psize" \'/Pages free|Pages inactive|Pages speculative/ {gsub(/\\./, "", $NF); sum += $NF} END {printf "%d", (sum * ps) / 1048576}\'); echo "${tot},${avail}"'
    return f"if command -v free >/dev/null 2>&1; then free -m | awk '/^Mem:/ {{print $2 \",\" $7}}'; else {darwin}; fi"

def check_remote_safety(
    host: Optional[str] = None, gpu_index: int = 1, max_vram_mib: Optional[float] = None,
    *, min_avail_mib: Optional[int] = None, max_temp_c: Optional[float] = None,
) -> Dict[str, Any]:
    host = host if host is not None else get_remote_host()
    assert_safe_target(host, gpu_index)
    adb = is_adb_target(host)
    if adb:
        cmd = [*_adb_base_cmd(host), "shell", _adb_mem_and_thermal_probe_cmd()]
    else:
        ps_pipe = _ps_conflict_filter(gpu_index)
        probe = (f"uptime && nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits && echo __APPS__ && (nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -v '/app/llama-server' || true) && echo __PROCS__ && ({ps_pipe})"
                 if gpu_index == 1 else f"uptime && ({_uma_mem_probe_cmd()}) && echo __APPS__ && echo __PROCS__ && ({ps_pipe})")
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, probe]
    res = subprocess.run(cmd, text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"{'ADB' if adb else 'SSH'} preflight failed on {host}: {res.stderr.strip() or res.stdout.strip()}")
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if len(lines) < 4 or "__PROCS__" not in lines or (not adb and "__APPS__" not in lines):
        raise RuntimeError(f"Unexpected {'ADB ' if adb else ''}preflight output on {host}: {res.stdout!r}")
    if not (m_mem := re.match(r"^(\d+),\s*(\d+)$", lines[1])):
        raise RuntimeError(f"Cannot parse {'Android /proc/meminfo' if adb else 'memory telemetry'} output: {lines[1]!r}")
    mem_a, mem_b, idx_procs = int(m_mem.group(1)), int(m_mem.group(2)), lines.index("__PROCS__")
    active_procs = [x for x in lines[idx_procs + 1:] if x]
    if adb:
        if not (m_temp := re.match(r"^TEMP_MC=(-?\d+)$", lines[2])):
            raise RuntimeError(f"Cannot parse Android thermal telemetry output: {lines[2]!r}")
        max_c = (int(m_temp.group(1)) / 1000.0) if int(m_temp.group(1)) >= 0 else None
        avail_floor = ADB_MIN_AVAIL_MIB if min_avail_mib is None else int(min_avail_mib)
        temp_ceil = ADB_MAX_TEMP_C if max_temp_c is None else float(max_temp_c)
        if active_procs:
            raise RuntimeError(f"Conflicting GPU benchmark active on {host}: {active_procs}")
        if mem_b < avail_floor:
            raise RuntimeError(f"Android MemAvailable {mem_b} MiB < {avail_floor} MiB floor (total={mem_a} MiB)")
        if max_c is not None and max_c > temp_ceil:
            raise RuntimeError(f"Android thermal guard triggered on {host}: {max_c:.1f} C > {temp_ceil:.1f} C ceiling")
        return {"transport": "adb", "uptime": lines[0], "vram_used_mib": max(0, mem_a - mem_b), "vram_free_mib": mem_b, "ram_total_mib": mem_a, "ram_avail_mib": mem_b, "max_temp_c": max_c, "active_procs": active_procs}
    vram_cap = float(MAX_RTX2060_VRAM_MIB if gpu_index == 1 else MAX_INTEL_UMA_MIB) if max_vram_mib is None else float(max_vram_mib)
    extra_apps = [x for x in lines[lines.index("__APPS__") + 1:idx_procs] if x]
    if gpu_index == 1 and extra_apps:
        raise RuntimeError(f"Unexpected compute apps on RTX 2060 ({host}): {extra_apps}")
    if active_procs:
        raise RuntimeError(f"Conflicting GPU benchmark active on {host}: {active_procs}")
    if gpu_index == 1 and mem_b < max(180, int(vram_cap) + 30):
        raise RuntimeError(f"RTX 2060 free VRAM {mem_b} MiB too low (used={mem_a} MiB)")
    if gpu_index == 0 and mem_b < MIN_INTEL_HOST_AVAIL_MIB:
        raise RuntimeError(f"Intel UMA available host RAM {mem_b} MiB < {MIN_INTEL_HOST_AVAIL_MIB} MiB floor (total={mem_a} MiB)")
    return {"uptime": lines[0], "vram_used_mib": mem_a if gpu_index == 1 else max(0, mem_a - mem_b), "vram_free_mib": mem_b, "ram_total_mib": mem_a if gpu_index == 0 else 0, "ram_avail_mib": mem_b if gpu_index == 0 else 0, "active_procs": active_procs}

def ensure_remote_vk_runner(host: Optional[str] = None, force_rebuild: bool = False, local_bin: Optional[Path] = None) -> str:
    host = host if host is not None else get_remote_host()
    adb = is_adb_target(host)
    assert_safe_target(host, 0 if adb else 1)
    remote_bin = _validate_adb_remote_path(f"{ADB_REMOTE_BIN_DIR}/vk_runner") if adb else f"{REMOTE_BIN_DIR}/vk_runner"
    if not force_rebuild and host in _RUNNER_READY_HOSTS:
        return remote_bin
    _RUNNER_READY_HOSTS.discard(host)
    if adb:
        ab = _adb_base_cmd(host)
        subprocess.run([*ab, "shell", f"mkdir -p {shlex.quote(ADB_REMOTE_BIN_DIR)} {shlex.quote(ADB_REMOTE_SPV_DIR)}"], check=True, text=True, capture_output=True)
        subprocess.run([*ab, "push", str(_resolve_local_android_runner(local_bin)), remote_bin], check=True, text=True, capture_output=True)
        subprocess.run([*ab, "shell", f"chmod 755 {shlex.quote(remote_bin)}"], check=True, text=True, capture_output=True)
    else:
        rcpp = f"{REMOTE_BIN_DIR}/vk_runner.cpp"
        subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"mkdir -p {REMOTE_BIN_DIR} {REMOTE_SPV_DIR}"], check=True, text=True, capture_output=True)
        subprocess.run(["scp", "-q", str(Path(__file__).resolve().parent / "vk_runner.cpp"), f"{host}:{rcpp}"], check=True, text=True, capture_output=True)
        res = subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"if {'true' if force_rebuild else 'false'} || [ ! -x {remote_bin} ] || [ {rcpp} -nt {remote_bin} ]; then g++ -O2 -std=c++17 {rcpp} -ldl -o {remote_bin}; fi"], text=True, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(f"Remote vk_runner build failed:\n{res.stderr}\n{res.stdout}")
    _RUNNER_READY_HOSTS.add(host)
    return remote_bin

def _upload_spv(host: str, spv_path: Path) -> str:
    local_sz, adb = spv_path.stat().st_size, is_adb_target(host)
    cache_key = (host, spv_path.name, local_sz)
    remote_spv = _validate_adb_remote_path(f"{ADB_REMOTE_SPV_DIR}/{_validate_safe_filename(spv_path.name, 'spv filename')}") if adb else f"{REMOTE_SPV_DIR}/{spv_path.name}"
    if cache_key not in _UPLOADED_SPVS:
        if adb:
            ab, q = _adb_base_cmd(host), shlex.quote(remote_spv)
            chk = subprocess.run([*ab, "shell", f"[ -s {q} ] && wc -c < {q} | tr -d ' \\r\\n' || echo 0"], text=True, capture_output=True)
            if chk.returncode != 0 or chk.stdout.strip() != str(local_sz):
                subprocess.run([*ab, "push", str(spv_path), remote_spv], check=True, text=True, capture_output=True)
        else:
            chk = subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"[ -s {remote_spv} ] && wc -c < {remote_spv} | tr -d ' ' || echo 0"], text=True, capture_output=True)
            if chk.returncode != 0 or chk.stdout.strip() != str(local_sz):
                subprocess.run(["scp", "-q", str(spv_path), f"{host}:{remote_spv}"], check=True, text=True, capture_output=True)
        _UPLOADED_SPVS.add(cache_key)
    return remote_spv

def _inline_safety_prefix(gpu_index: int, max_vram_mib: float, profile: Optional[DeviceProfile] = None) -> str:
    rt = profile is not None and bool(profile.device_name or profile.device_uuid)
    parts = [f"ACTIVE=$({_ps_conflict_filter(-1 if rt else gpu_index)})", 'if [ -n "$ACTIVE" ]; then echo "CONFLICT:$ACTIVE" >&2; exit 91; fi']
    if profile.is_nvidia if rt else gpu_index == 1:
        parts.extend(["EXTRA_APPS=$(nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -v '/app/llama-server' || true)", 'if [ -n "$EXTRA_APPS" ]; then echo "CONFLICT_APP:$EXTRA_APPS" >&2; exit 91; fi', "FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')", f'if [ -z "$FREE_MIB" ] || [ "$FREE_MIB" -lt {max(180, int(max_vram_mib) + 30)} ]; then echo "VRAM_LOW:$FREE_MIB" >&2; exit 92; fi'])
    else:
        parts.extend([f"AVAIL_MIB=$({_uma_mem_probe_cmd()} | cut -d, -f2)", f'if [ -z "$AVAIL_MIB" ] || [ "$AVAIL_MIB" -lt {MIN_INTEL_HOST_AVAIL_MIB} ]; then echo "RAM_LOW:$AVAIL_MIB" >&2; exit 92; fi'])
    return "; ".join(parts) + "; "

def _runner_op_name(genome: KernelGenome) -> str:
    return genome.op if genome.op in ("mul_mat_vecq", "mul_mat_vec_fp") else "mul_mm"

def _runner_flags(genome: KernelGenome, emitted: EmittedShader, prefix: str = "") -> List[str]:
    subg = genome.op == "mul_mm_cm1" or (genome.op in ("mul_mat_vecq", "mul_mat_vec_fp") and genome.reduction in ("subgroup_no_shmem", "hybrid"))
    return [f"--wg-denoms{prefix}", ",".join(str(x) for x in emitted.wg_denoms), f"--spec{prefix}", ",".join(str(x) for x in emitted.spec_constants), f"--req-sg{prefix}", str(genome.warp_size if subg else 0), f"--full-sg{prefix}", str(int(subg)), *([f"--spec-map{prefix}", ",".join(f"{s}={v}" for s, v in emitted.spec_constant_map)] if emitted.spec_constant_map else [])]

def _expected_vendor_token(gpu_index: int, profile: Optional[DeviceProfile] = None) -> str:
    if profile is not None:
        v = (profile.vendor or "").strip().lower()
        if v in _VENDOR_TOKENS:
            return _VENDOR_TOKENS[v]
        if v == "qualcomm" and (gpu_index == 0 or bool(get_remote_vk_icd())):
            return "Qualcomm"
    return "NVIDIA" if gpu_index == 1 else "Intel"

def _vk_env_and_device_args(gpu_index: int, profile: Optional[DeviceProfile] = None) -> Tuple[str, List[str]]:
    vendor = (profile.vendor or "").strip().lower() if profile is not None else ""
    tok, vk_icd = _expected_vendor_token(gpu_index, profile), get_remote_vk_icd()
    icd_env = f"VK_DRIVER_FILES={shlex.quote(vk_icd)} VK_ICD_FILENAMES={shlex.quote(vk_icd)}" if vk_icd else ""
    if profile is not None and (profile.device_name or profile.device_uuid):
        return icd_env, ["--device-index", str(gpu_index)] + (["--device-uuid", normalize_device_uuid(profile.device_uuid)] if profile.device_uuid else [])
    if vk_icd or vendor in ("apple", "amd", "arm") or (vendor == "qualcomm" and gpu_index == 0):
        return icd_env, ["--device-match", tok] if tok else ["--device-index", str(gpu_index)]
    is_nv = vendor == "nvidia" or (vendor == "" and gpu_index == 1) or (vendor == "qualcomm" and gpu_index == 1)
    icd = "/usr/share/vulkan/icd.d/nvidia_icd.json" if is_nv else "/usr/share/vulkan/icd.d/intel_icd.json"
    return f"VK_DRIVER_FILES={icd} VK_ICD_FILENAMES={icd} GGML_VK_VISIBLE_DEVICES={gpu_index}", ["--device-match", "NVIDIA" if is_nv else "Intel"]

def _exec_vk_runner(
    mode: str, genome_a: KernelGenome, emitted_a: EmittedShader, m: int, n: int, k: int,
    *, genome_b: Optional[KernelGenome] = None, emitted_b: Optional[EmittedShader] = None,
    host: str, gpu_index: int, max_vram_mib: Optional[float], warmup: int, iters: int, rounds: int,
    seed: int, auto_min_leg_ms: float = 0.0, profile: Optional[DeviceProfile] = None,
    env_overrides: Tuple[Tuple[str, str], ...] = (), cold_pool_mib: int = 0, local_runner: Optional[Path] = None,
) -> Tuple[Optional[Dict[str, Any]], float, str]:
    if local_runner is None:
        assert_safe_target(host, gpu_index)
    elif gpu_index < 0 or max_vram_mib is None or not 0 < max_vram_mib < 150:
        raise ValueError("Local Vulkan evaluation requires a device index and a cap below 150 MiB")
    if type(cold_pool_mib) is not int or cold_pool_mib < 0:
        raise ValueError(f"cold_pool_mib must be non-negative int, got {cold_pool_mib!r}")
    min_leg_ms = _req_finite_float(auto_min_leg_ms, "auto_min_leg_ms", min_val=0.0)
    if unsupported := [k_e for k_e, _ in env_overrides if k_e not in REMOTE_FORWARDED_ENV_KEYS]:
        raise ValueError(f"Remote vk_runner adapter does not forward env_overrides: {unsupported}")
    adb_mode = local_runner is None and is_adb_target(host)
    vram_cap = float(MAX_ANDROID_VRAM_MIB if adb_mode else (MAX_RTX2060_VRAM_MIB if gpu_index == 1 else MAX_INTEL_UMA_MIB)) if max_vram_mib is None else float(max_vram_mib)
    prof = resolve_device_profile(genome_a.device_profile, profile=profile)
    b_type = mul_mm_b_type(genome_a, prof)
    if genome_b is not None and (b_type_b := mul_mm_b_type(genome_b, prof)) != b_type:
        raise ValueError(f"ABBA activation buffer mismatch: genome_a uses b_type={b_type!r} vs genome_b b_type={b_type_b!r}")
    est_mib = estimate_vram_mib(genome_a.op, genome_a.quant_type, m, n, k, b_type=b_type)
    if est_mib > vram_cap:
        return None, est_mib, (f"Estimated VRAM {est_mib:.1f} MiB > guard {vram_cap:.1f} MiB" if mode == "eval" else f"VRAM {est_mib:.1f} > {vram_cap:.1f}")
    if local_runner is not None:
        rbin, rspv_a, rspv_b = str(local_runner.resolve()), str(emitted_a.spv_path.resolve()), (str(emitted_b.spv_path.resolve()) if emitted_b is not None else "")
        vk_env, dev_args = "", ["--device-index", str(gpu_index)]
    else:
        rbin, rspv_a = ensure_remote_vk_runner(host), _upload_spv(host, emitted_a.spv_path)
        rspv_b = "" if emitted_b is None else (rspv_a if emitted_b.spv_path == emitted_a.spv_path else _upload_spv(host, emitted_b.spv_path))
        vk_env, dev_args = ("", ["--device-index", str(gpu_index)]) if adb_mode else _vk_env_and_device_args(gpu_index, profile=prof)
    if (local_runner is not None or adb_mode) and prof.device_uuid:
        dev_args.extend(["--device-uuid", normalize_device_uuid(prof.device_uuid)])
    args = [
        rbin, "--mode", mode, "--op", _runner_op_name(genome_a), "--quant", genome_a.quant_type, "--b-type", b_type,
        "--m", str(m), "--n", str(n), "--k", str(k), "--max-vram-mib", f"{vram_cap:.1f}", *dev_args,
        "--warmup", str(warmup), "--iters", str(iters), "--rounds", str(rounds), "--seed", str(seed),
        *(["--auto-min-leg-ms", f"{min_leg_ms:.3f}"] if min_leg_ms > 0.0 else []),
        *(["--cold-pool-mib", str(cold_pool_mib)] if cold_pool_mib > 0 else []),
        "--spv", rspv_a, *_runner_flags(genome_a, emitted_a, ""),
        *(["--spv-b", rspv_b, *_runner_flags(genome_b, emitted_b, "-b")] if genome_b is not None and emitted_b is not None else []),
    ]
    run_part = (f"{vk_env} " if vk_env else "") + " ".join(shlex.quote(a) for a in args)
    if local_runner is not None:
        res = subprocess.run(args, text=True, capture_output=True, timeout=300)
        if res.returncode != 0:
            return None, est_mib, res.stderr.strip() if mode == "eval" else (res.stderr.strip() or res.stdout.strip())
        data = json.loads(res.stdout.strip().splitlines()[-1])
    elif adb_mode:
        rc, out_s, err_s, pulled = _adb_run_and_pull_json(host, run_part, min_avail_mib=ADB_MIN_AVAIL_MIB, max_temp_c=ADB_MAX_TEMP_C)
        if rc in (91, 92, 93):
            raise RuntimeError(f"{({91: 'Conflicting GPU benchmark active', 92: 'Memory safety guard failed', 93: 'Thermal safety guard failed'}[rc])} on {host}: {err_s.strip()}")
        if rc != 0 or pulled is None:
            return None, est_mib, err_s.strip() or out_s.strip()
        data = pulled
    else:
        res = subprocess.run(["ssh", "-o", "BatchMode=yes", host, _inline_safety_prefix(gpu_index, vram_cap, prof) + run_part], text=True, capture_output=True)
        if res.returncode in (91, 92):
            raise RuntimeError(f"{'Conflicting GPU benchmark active' if res.returncode == 91 else 'Memory safety guard failed'} on {host}: {res.stderr.strip()}")
        if res.returncode != 0:
            return None, est_mib, res.stderr.strip() or res.stdout.strip()
        data = json.loads(res.stdout.strip().splitlines()[-1])
    dev_name, expected_tok = str(data.get("device_name", "")), _expected_vendor_token(gpu_index, prof)
    if prof.device_name or prof.device_uuid:
        if not matches_roof_device(prof, {"name": dev_name, "device_uuid": data.get("device_uuid"), "vendor_id": data.get("vendor_id")}):
            raise RuntimeError("Vulkan runner device does not match the probed profile")
    elif expected_tok and not _vendor_matches_device_name(expected_tok, dev_name, is_adb=adb_mode):
        raise RuntimeError(f"Expected {expected_tok} device for gpu_index={gpu_index}, got {dev_name!r}")
    return data, est_mib, ""

def run_remote_eval(
    genome: KernelGenome, emitted: EmittedShader, m: int, n: int, k: int, host: Optional[str] = None,
    gpu_index: int = 1, max_vram_mib: Optional[float] = None, warmup: int = 2, iters: int = 8, rounds: int = 5,
    seed: int = 42, profile: Optional[DeviceProfile] = None, env_overrides: Tuple[Tuple[str, str], ...] = (),
    cold_pool_mib: int = 0, local_runner: Optional[Path] = None,
) -> EvalResult:
    data, est_mib, err = _exec_vk_runner("eval", genome, emitted, m, n, k, host=host if host is not None else get_remote_host(), gpu_index=gpu_index, max_vram_mib=max_vram_mib, warmup=warmup, iters=iters, rounds=rounds, seed=seed, profile=profile, env_overrides=env_overrides, cold_pool_mib=cold_pool_mib, local_runner=local_runner)
    return EvalResult(False, False, 1.0, 0.0, 0.0, 0, None, None, None, None, None, 0.0, 0.0, est_mib, (), err) if data is None else parse_eval_result_json(data, est_mib)

def _median_exact(vals: List[float]) -> float:
    s, mid = sorted(vals), len(vals) // 2
    return s[mid] if len(s) % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])

def _bootstrap_ci_speedup(samples_a: List[float], samples_b: List[float], seed: int = 1234) -> Tuple[float, float]:
    if not samples_a or len(samples_a) != len(samples_b):
        raise ValueError("samples_a_us and samples_b_us must be non-empty and equal length")
    rng, n, spds = random.Random(seed), len(samples_a), []
    for _ in range(1000):
        idxs = [rng.randrange(n) for _ in range(n)]
        ma, mb = _median_exact([samples_a[i] for i in idxs]), _median_exact([samples_b[i] for i in idxs])
        if mb <= 0.0 or not math.isfinite(ma) or not math.isfinite(mb):
            raise ValueError("Sample medians must be finite and > 0")
        spds.append((ma - mb) / mb * 100.0)
    spds.sort()
    return (spds[25], spds[min(len(spds) - 1, 975)])

def beats_random_control(speedup_pct: float, random_speedup_pct: float) -> bool:
    return speedup_pct > random_speedup_pct

def parse_abba_result_json(data: Mapping[str, Any], est_mib: float) -> AbbaResult:
    sa, sb = _strict_samples(data, "samples_a_us"), _strict_samples(data, "samples_b_us")
    ci_lo, ci_hi = _bootstrap_ci_speedup(sa, sb)
    a, b = data["a"], data["b"]
    if not isinstance(a, Mapping) or not isinstance(b, Mapping):
        raise ValueError("ABBA JSON fields 'a' and 'b' must be mappings")
    return AbbaResult(
        samples_b_us=tuple(sb), device_name=data.get("device_name", ""), generated_at=data.get("generated_at", ""),
        device_uuid=data.get("device_uuid", ""), timing_source=data.get("timing_source", ""), ok=True,
        a_parity_ok=_req_strict_bool(a, "parity_ok"), b_parity_ok=_req_strict_bool(b, "parity_ok"),
        ab_parity_ok=False if "ab_parity_ok" not in data else _req_strict_bool(data, "ab_parity_ok"),
        a_nmse=_req_finite_float(a["nmse"], "a.nmse", min_val=0.0), b_nmse=_req_finite_float(b["nmse"], "b.nmse", min_val=0.0),
        max_ab_diff=_req_finite_float(data["max_ab_diff"], "max_ab_diff", min_val=0.0),
        a_median_us=_req_finite_float(a["median_us"], "a.median_us", strictly_positive=True),
        b_median_us=_req_finite_float(b["median_us"], "b.median_us", strictly_positive=True),
        a_gflops=_req_finite_float(a["gflops"], "a.gflops", min_val=0.0), b_gflops=_req_finite_float(b["gflops"], "b.gflops", min_val=0.0),
        speedup_pct=_req_finite_float(data["speedup_pct"], "speedup_pct"),
        ci95_low_pct=_req_finite_float(ci_lo, "ci95_low_pct"), ci95_high_pct=_req_finite_float(ci_hi, "ci95_high_pct"),
        vram_peak_mib=_req_finite_float(data.get("vram_peak_mib", est_mib), "vram_peak_mib", min_val=0.0),
        baab_alternation=False if "baab_alternation" not in data else _req_strict_bool(data, "baab_alternation"),
        cold_pool_mib=0 if "cold_pool_mib" not in data else _req_strict_int(data, "cold_pool_mib", min_val=0),
        cold_pool_slots=1 if "cold_pool_slots" not in data else _req_strict_int(data, "cold_pool_slots", min_val=1),
        cache_assisted=None if data.get("cache_assisted") is None else _req_strict_bool(data, "cache_assisted"),
        **{f"{s}_{k}": _opt_int(sub, k) for s, sub in (("a", a), ("b", b)) for k in ("reg_count", "shmem_bytes", "spill_count", "stack_bytes", "dispatch_width")},
        **{k: _opt_int(data, k) for k in ("effective_iters", "cold_pool_visited_slots", "cold_pool_allocated_bytes", "cold_pool_bytes", "candidate_cold_pool_bytes")},
    )

def _run_remote_paired_runner(mode: str, ga: KernelGenome, ema: EmittedShader, gb: KernelGenome, emb: EmittedShader, m: int, n: int, k: int, **kw: Any) -> Tuple[Optional[Dict[str, Any]], float, str]:
    return _exec_vk_runner(mode, ga, ema, m, n, k, genome_b=gb, emitted_b=emb, **kw)

def run_remote_abba(
    genome_a: KernelGenome, emitted_a: EmittedShader, genome_b: KernelGenome, emitted_b: EmittedShader,
    m: int, n: int, k: int, host: Optional[str] = None, gpu_index: int = 1, max_vram_mib: Optional[float] = None,
    warmup: int = 3, iters: int = 10, rounds: int = 6, seed: int = 42, profile: Optional[DeviceProfile] = None,
    env_overrides: Tuple[Tuple[str, str], ...] = (), auto_min_leg_ms: float = 0.0, cold_pool_mib: int = 0, local_runner: Optional[Path] = None,
) -> AbbaResult:
    data, est_mib, err = _run_remote_paired_runner("abba", genome_a, emitted_a, genome_b, emitted_b, m, n, k, host=host if host is not None else get_remote_host(), gpu_index=gpu_index, max_vram_mib=max_vram_mib, warmup=warmup, iters=iters, rounds=rounds, seed=seed, auto_min_leg_ms=auto_min_leg_ms, profile=profile, env_overrides=env_overrides, cold_pool_mib=cold_pool_mib, local_runner=local_runner)
    return AbbaResult(False, False, False, False, 1.0, 1.0, 0.0, None, None, None, None, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, est_mib, err) if data is None else parse_abba_result_json(data, est_mib)

def calibrate_aa_noise_floor(
    genome: KernelGenome, emitted: EmittedShader, m: int, n: int, k: int, host: Optional[str] = None,
    gpu_index: int = 1, max_vram_mib: Optional[float] = None, warmup: int = 3, iters: int = 10, rounds: int = 6,
    seed: int = 42, auto_min_leg_ms: float = 0.0, profile: Optional[DeviceProfile] = None,
    env_overrides: Tuple[Tuple[str, str], ...] = (), cold_pool_mib: int = 0,
) -> Tuple[float, float, float]:
    host = host if host is not None else get_remote_host()
    data, est_mib, err = _run_remote_paired_runner("aa", genome, emitted, genome, emitted, m, n, k, host=host, gpu_index=gpu_index, max_vram_mib=max_vram_mib, warmup=warmup, iters=iters, rounds=rounds, seed=seed, auto_min_leg_ms=auto_min_leg_ms, profile=profile, env_overrides=env_overrides, cold_pool_mib=cold_pool_mib)
    if data is None:
        raise RuntimeError(f"A/A calibration failed on {host}: {err}")
    parsed = parse_abba_result_json(data, est_mib)
    noise = _req_finite_float(data["aa_noise_floor_pct"], "aa_noise_floor_pct", min_val=0.0) if data.get("aa_noise_floor_pct") is not None else abs(parsed.speedup_pct)
    return (float(noise), float(parsed.ci95_low_pct), float(parsed.ci95_high_pct))

def run_remote_z3_proofs(swizzle_specs: List[Dict[str, Any]], host: Optional[str] = None) -> Dict[str, Any]:
    host = host if host is not None else get_remote_host()
    assert_safe_target(host, 1)
    script = f"""
import json, z3
results = []
for sp in json.loads({json.dumps(swizzle_specs)!r}):
    n, rows, inv_rows = int(sp['n_bits']), [int(x) for x in sp['rows']], [int(x) for x in sp['inv_rows']]
    s, x1, x2 = z3.Solver(), z3.BitVec('x1', n), z3.BitVec('x2', n)
    def apply_mat(x, mat_rows):
        out = z3.BitVecVal(0, n)
        for bi, rm in enumerate(mat_rows):
            p = z3.BitVecVal(0, n)
            for j in range(n):
                if (rm >> j) & 1:
                    p = p ^ ((x >> j) & z3.BitVecVal(1, n))
            out = out | (p << bi)
        return out
    def unsat(*cs):
        s.push()
        s.add(*cs)
        ok = s.check() == z3.unsat
        s.pop()
        return ok
    y1, y2 = apply_mat(x1, rows), apply_mat(x2, rows)
    bij, inv_ok = unsat(x1 != x2, y1 == y2), unsat(apply_mat(y1, inv_rows) != x1)
    mr, mc, cb, fe = sp.get('max_rows'), sp.get('max_cols'), sp.get('col_bits'), int(sp.get('frag_elems') or 1)
    bounds_ok = frag_ok = True
    if cb is not None:
        cbi = int(cb)
        rm, cm = z3.BitVecVal((1 << (n - cbi)) - 1, n), z3.BitVecVal((1 << cbi) - 1, n)
        ri, ci, ro, co = z3.LShR(x1, cbi) & rm, x1 & cm, z3.LShR(y1, cbi) & rm, y1 & cm
        if mr is not None and mc is not None:
            bounds_ok = unsat(z3.ULT(ri, int(mr)), z3.ULT(ci, int(mc)), z3.Or(z3.UGE(ro, int(mr)), z3.UGE(co, int(mc))))
        if fe > 1:
            d = z3.BitVec('delta', n)
            yd = apply_mat(x1 + d, rows)
            frag_ok = unsat((ci & z3.BitVecVal(fe - 1, n)) == 0, z3.ULT(d, fe), z3.Or((z3.LShR(yd, cbi) & rm) != ro, (yd & cm) != (co + d)))
    results.append({{'name': sp['name'], 'n_bits': n, 'rows': rows, 'inv_rows': inv_rows, 'max_rows': mr, 'max_cols': mc, 'col_bits': cb, 'frag_elems': fe, 'bijection_unsat': bij, 'inverse_unsat': inv_ok, 'bounds_unsat': bounds_ok, 'frag_contiguity_unsat': frag_ok}})
print(json.dumps({{'all_passed': all(r['bijection_unsat'] and r['inverse_unsat'] and r['bounds_unsat'] and r['frag_contiguity_unsat'] for r in results), 'results': results}}))
"""
    res = subprocess.run(["ssh", "-o", "BatchMode=yes", host, "/usr/local/bin/uv", "run", "--no-project", "--with", "z3-solver", "python3", "-"], input=script, text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"Remote Z3 proof run failed: {res.stderr.strip()}")
    return json.loads(res.stdout.strip().splitlines()[-1])
