#!/usr/bin/env python3
"""Measure a 3-arm ABCCBA release rigor suite on one host with verifiable counters."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import threading
import time
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_ledger_validate as blv  # noqa: E402
import bench_rigor_gate as brg  # noqa: E402
import stat_bench as sb  # noqa: E402
from ratchet.broker import FencingLeaseStore, MeasurementEpoch  # noqa: E402

ARMS = ("upstream_stock", "prior_release", "candidate")
ABCCBA = ("upstream_stock", "prior_release", "candidate", "candidate", "prior_release", "upstream_stock")
ARENA_SCHEMA = "sandrunes.eval_arena.v1"

GGML_BLOCK_INFO: dict[int, tuple[int, int]] = {
    0: (4, 1), 1: (2, 1), 2: (18, 32), 3: (20, 32), 6: (22, 32), 7: (24, 32),
    8: (34, 32), 9: (40, 32), 10: (84, 256), 11: (110, 256), 12: (144, 256),
    13: (176, 256), 14: (210, 256), 15: (292, 256), 16: (66, 256), 17: (74, 256),
    18: (98, 256), 19: (50, 256), 20: (18, 32), 21: (110, 256), 22: (82, 256),
    23: (136, 256), 24: (1, 1), 25: (2, 1), 26: (4, 1), 27: (8, 1), 28: (8, 1),
    29: (56, 256), 30: (2, 1),
}

PERF_EVAL_RE = re.compile(
    r"(?:common_perf_print|llama_perf_context_print):\s+eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*(?:tokens|runs)\s*\([^)]*?([+-]?(?:[\d.]+|inf|nan))\s*tokens per second",
    re.IGNORECASE,
)
PERF_TOTAL_RE = re.compile(
    r"(?:common_perf_print|llama_perf_context_print):\s+total time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens"
)
BUILD_COMMIT_RE = re.compile(r"\bcommit\s+([0-9a-fA-F]{7,40})\b")
TASK_SUITE_ID_DEFAULT = "builtin-arithmetic-smoke-v1"

PLATFORM_ROOFLINE_DEFAULTS: dict[str, tuple[float, float]] = {
    "apple_m1": (68.25, 52.0),
    "apple_m1_pro": (200.0, 150.0),
    "apple_m4": (120.0, 95.0),
    "turing_rtx2060": (336.0, 260.0),
    "turing_rtx2060_maxq": (264.0, 205.0),
    "rdna2_vangogh": (88.0, 68.0),
    "jetson_orin_nano": (68.0, 52.0),
}

SHARED_LIB_PATTERNS = (
    "libggml*.dylib",
    "libggml*.so*",
    "libllama*.dylib",
    "libllama*.so*",
    "libmtmd*.dylib",
    "libmtmd*.so*",
    "ggml*.dll",
    "llama*.dll",
    "mtmd*.dll",
)

# Minimal deterministic solvability fallback only; does not establish general task quality.
TASK_SPECS: list[tuple[str, int]] = [
    ('Compute 17 + 25.', 42),
    ('Compute 43 + 58.', 101),
    ('Compute 92 - 37.', 55),
    ('Compute 14 * 6.', 84),
    ('Compute 15 * 8.', 120),
    ('Compute 16 * 5.', 80),
    ('Compute 27 + 38.', 65),
    ('Compute 73 - 29.', 44),
    ('Compute 12 * 11.', 132),
    ('Compute 45 - 18.', 27),
    ('Compute 19 + 46.', 65),
    ('Compute 13 * 9.', 117),
]

FEWSHOT_PREFIX = (
    "Q: Compute 7 + 5. Give only the integer.\nA: 12\n\n"
    "Q: Compute 8 * 4. Give only the integer.\nA: 32\n\n"
)

def task_rest_flags(ngl: int) -> list[str]:
    return ["-ngl", str(ngl), "-fa", "1", "-c", "4096", "-n", "24", "--temp", "0", "--seed", "1234", "-no-cnv", "-r", "Q:"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _host_cpu_tag() -> str:
    mach = platform.machine().lower()
    if mach in ("arm64", "aarch64"):
        return "cpu_arm"
    if mach in ("x86_64", "amd64", "x64"):
        return "cpu_x86"
    return "cpu"


_SYSTEM_LIB_PREFIXES = frozenset(
    Path(p).resolve() for p in ("/", "/usr", "/usr/local", "/opt/homebrew")
)


def _collect_shared_libs(binary: Path) -> dict[str, str]:
    bin_dir = Path(os.path.abspath(binary)).parent
    search_dirs: list[Path] = [bin_dir]
    prefix = bin_dir.parent
    if bin_dir.name == "bin" and prefix.resolve() not in _SYSTEM_LIB_PREFIXES:
        search_dirs.extend((prefix / "lib", prefix / "lib" / "ggml"))
    libs_by_real: dict[str, str] = {}
    for d in search_dirs:
        if not d.is_dir():
            continue
        for pattern in SHARED_LIB_PATTERNS:
            for candidate in sorted(d.glob(pattern)):
                if not candidate.is_file():
                    continue
                real = candidate.resolve()
                if not real.is_file():
                    continue
                libs_by_real.setdefault(str(real), real.name)
    return libs_by_real


def binary_bundle_sha256(binary: Path) -> str:
    """Hash executable plus on-disk sibling shared libs; ignores runtime loader overrides (DYLD_LIBRARY_PATH/LD_LIBRARY_PATH)."""
    exe_sha = sha256_file(binary)
    libs_by_real = _collect_shared_libs(binary)
    if not libs_by_real:
        return exe_sha
    entries = sorted(
        ((canonical, sha256_file(Path(real_path))) for real_path, canonical in libs_by_real.items()),
        key=lambda item: (item[0], item[1]),
    )
    manifest = f"exe:{binary.name}:{exe_sha}\n" + "".join(
        f"lib:{canonical}:{lib_sha}\n" for canonical, lib_sha in entries
    )
    return sha256_text(manifest)


def gguf_active_weight_bytes(path: Path) -> int:
    with open(path, "rb") as fh:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", fh.read(24))
        if magic != b"GGUF" or ver not in (2, 3):
            raise ValueError(f"Not a supported GGUF file: {path}")

        def read_exact(n: int) -> bytes:
            b = fh.read(n)
            if len(b) != n:
                raise ValueError("Unexpected EOF in GGUF header")
            return b

        def read_str() -> str:
            n = struct.unpack("<Q", read_exact(8))[0]
            return read_exact(n).decode("utf-8")

        for _ in range(n_kv):
            read_str()
            vt = struct.unpack("<I", read_exact(4))[0]
            if vt in (0, 1, 7):
                read_exact(1)
            elif vt in (2, 3):
                read_exact(2)
            elif vt in (4, 5, 6):
                read_exact(4)
            elif vt == 8:
                read_str()
            elif vt == 9:
                et = struct.unpack("<I", read_exact(4))[0]
                cnt = struct.unpack("<Q", read_exact(8))[0]
                if et == 8:
                    for _i in range(cnt):
                        read_str()
                else:
                    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                    if et not in sizes:
                        raise ValueError(f"Unsupported GGUF array element type {et}")
                    read_exact(sizes[et] * cnt)
            elif vt in (10, 11, 12):
                read_exact(8)
            else:
                raise ValueError(f"Unsupported GGUF metadata type {vt}")

        tensors: list[tuple[str, list[int], int]] = []
        for _ in range(n_tensors):
            name = read_str()
            nd = struct.unpack("<I", read_exact(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", read_exact(8 * nd)))
            gtype = struct.unpack("<I", read_exact(4))[0]
            struct.unpack("<Q", read_exact(8))
            tensors.append((name, dims, gtype))

    has_output = any(name == "output.weight" for name, _, _ in tensors)
    total = 0
    for name, dims, gtype in tensors:
        if name == "token_embd.weight" and has_output:
            continue
        if gtype not in GGML_BLOCK_INFO:
            raise ValueError(f"Unknown GGML tensor type {gtype} for {name}")
        block_bytes, block_elems = GGML_BLOCK_INFO[gtype]
        numel = 1
        for d in dims:
            numel *= d
        total += (numel // block_elems) * block_bytes
    if total <= 0:
        raise ValueError("Computed non-positive active weight bytes")
    return total


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def verify_binary_commit(binary: Path, expected_sha: str, cwd: Path) -> dict[str, str]:
    if not binary.is_file():
        raise RuntimeError(f"Missing binary: {binary}")
    if not brg._is_sha(expected_sha):
        raise RuntimeError(f"Invalid expected commit SHA: {expected_sha!r}")
    proc = subprocess.run(
        [str(binary), "--version"], cwd=cwd, input=b"", capture_output=True, timeout=30, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{binary} --version failed rc={proc.returncode}")
    combined = proc.stdout.decode(errors="replace") + "\n" + proc.stderr.decode(errors="replace")
    match = BUILD_COMMIT_RE.search(combined)
    if not match:
        raise RuntimeError(f"{binary} --version did not report a build commit: {combined[-240:]!r}")
    reported = match.group(1).lower()
    if reported == "unknown" or not brg._shas_match(reported, expected_sha):
        raise RuntimeError(f"{binary} build commit {reported!r} does not match expected {expected_sha!r}")
    shared_libs_count = len(_collect_shared_libs(binary))
    return {
        "verified_build_commit": reported,
        "binary_sha256": binary_bundle_sha256(binary),
        "executable_sha256": sha256_file(binary),
        "shared_libs_count": str(shared_libs_count),
    }


def load_tasks_file(path: Path) -> tuple[str, str, list[tuple[str, str]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("tasks file must be a JSON object")
    suite_id = str(data.get("task_suite_id") or "").strip()
    if not suite_id:
        raise ValueError("tasks file requires non-empty task_suite_id")
    raw_tasks = data.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ValueError("tasks file requires a non-empty tasks list")
    tasks: list[tuple[str, str]] = []
    for idx, entry in enumerate(raw_tasks):
        if not isinstance(entry, dict):
            raise ValueError(f"tasks[{idx}] must be an object")
        prompt = entry.get("prompt")
        expected = entry.get("expected")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"tasks[{idx}].prompt must be a non-empty string")
        if expected is None or not str(expected).strip():
            raise ValueError(f"tasks[{idx}].expected must be non-empty")
        tasks.append((prompt, str(expected).strip()))
    return suite_id, sha256_file(path), tasks


def load_arena_tasks_file(path: Path) -> tuple[str, str, list[dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != ARENA_SCHEMA:
        raise ValueError(f"arena file schema must be {ARENA_SCHEMA!r}")
    raw_tasks = data.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ValueError("arena file requires a non-empty tasks list")
    suite_id = f"{ARENA_SCHEMA}:{data.get('version', '1.0.0')}"
    valid_graders = {"exact_int", "exact_token", "json_schema_match", "regex_group"}
    seen_ids: set[str] = set()
    tasks: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_tasks):
        if not isinstance(entry, dict):
            raise ValueError(f"arena tasks[{idx}] must be an object")
        tid = str(entry.get("id") or "").strip()
        if not tid or tid in seen_ids:
            raise ValueError(f"arena tasks[{idx}] has missing or duplicate id {tid!r}")
        seen_ids.add(tid)
        grader = str(entry.get("grader") or "").strip()
        if grader not in valid_graders:
            raise ValueError(f"arena tasks[{idx}] has invalid grader {grader!r}")
        prompt = entry.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"arena tasks[{idx}].prompt must be non-empty string")
        max_tok = entry.get("max_tokens", 128)
        if not brg._is_int(max_tok) or not (16 <= int(max_tok) <= 2048):
            raise ValueError(f"arena tasks[{idx}].max_tokens must be int in [16, 2048], got {max_tok!r}")
        stops = entry.get("stop_sequences")
        if stops is None:
            stops = []
        if not isinstance(stops, list) or not all(isinstance(s, str) for s in stops):
            raise ValueError(f"arena tasks[{idx}].stop_sequences must be a list of strings")
        tasks.append({
            "id": tid,
            "category": str(entry.get("category") or "general"),
            "ctx_tier": str(entry.get("ctx_tier") or "standard_4k"),
            "max_tokens": int(max_tok),
            "stop_sequences": list(stops),
            "prompt": prompt,
            "grader": grader,
            "expected": entry.get("expected"),
        })
    return suite_id, sha256_file(path), tasks


def extract_response_text(stdout: str, prompt: str, stop_sequences: list[str] | None = None) -> str:
    tail = stdout.split(prompt, 1)[1] if (prompt and prompt in stdout) else stdout
    answer = tail.removesuffix("[end of text]")
    # Strip closed reasoning blocks before stop-sequence splitting so blank lines
    # inside <think>...</think> do not truncate the final answer. Leave an unclosed
    # <think> intact so strict grading fails it.
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL)
    stripped_lead = answer.lstrip()
    if stripped_lead.startswith("</think>"):
        stripped_lead = stripped_lead[len("</think>"):].lstrip()
    answer = stripped_lead
    for seq in stop_sequences or []:
        if seq and seq in answer:
            answer = answer.split(seq, 1)[0]
    return answer.strip().removesuffix("[end of text]").strip()


def _extract_json_object(text: str) -> dict[str, Any] | None:
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    try:
        obj = json.loads(text, object_pairs_hook=unique_object)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def grade_arena_task(stdout: str, prompt: str, task_spec: dict[str, Any]) -> bool:
    grader = str(task_spec.get("grader") or "")
    expected = task_spec.get("expected")
    text = extract_response_text(stdout, prompt, task_spec.get("stop_sequences"))
    if grader == "exact_int":
        if isinstance(expected, bool) or not isinstance(expected, (int, str)):
            return False
        try:
            exp_int = str(int(expected))
        except ValueError:
            return False
        return re.fullmatch(r"-?[0-9]+", text) is not None and text == exp_int
    if grader == "exact_token":
        return isinstance(expected, str) and text == expected.strip()
    if grader == "json_schema_match":
        if not isinstance(expected, dict):
            return False
        obj = _extract_json_object(text)
        if obj is None:
            return False
        req_keys = expected.get("required_keys") or []
        exact_vals = expected.get("exact_values") or {}
        if set(obj) != set(req_keys) | set(exact_vals):
            return False
        # Python equates True with 1 and 1.0 with 1, including inside nested lists.
        return all(
            json.dumps(obj[k], sort_keys=True) == json.dumps(v, sort_keys=True)
            for k, v in exact_vals.items()
        )
    if grader == "regex_group":
        if not isinstance(expected, dict):
            return False
        pattern = str(expected.get("pattern") or "")
        grp = int(expected.get("group", 1))
        val = str(expected.get("value") or "")
        m = re.fullmatch(pattern, text)
        if m is None:
            return False
        try:
            return m.group(grp).strip() == val.strip()
        except IndexError:
            return False
    return grade_output(stdout, prompt, str(expected))


def task_prompt(expr: str, ans: int) -> tuple[str, int]:
    return (f"{FEWSHOT_PREFIX}Q: {expr} Give only the integer.\nA:", ans)


def grade_output(stdout: str, prompt: str, expected: int | str) -> bool:
    tail = stdout.split(prompt, 1)[1] if prompt in stdout else stdout
    answer = tail.partition("Q:")[0].strip().removesuffix("[end of text]").strip()
    return answer == str(expected).strip()


def parse_perf(stderr: str, *, allow_zero_eval: bool = False) -> tuple[int, float, float]:
    matches = PERF_EVAL_RE.findall(stderr)
    totals = PERF_TOTAL_RE.findall(stderr)
    if not matches or not totals:
        raise ValueError(f"Could not find perf timing lines in stderr tail: {stderr[-400:]!r}")
    ms_str, ntok, tps = matches[-1]
    eval_ms = float(ms_str)
    total_ms = float(totals[-1][0])
    n = int(ntok)
    rate = float(tps)
    if (
        allow_zero_eval
        and n == 1
        and eval_ms == 0.0
        and total_ms > 0.0
        and (not math.isfinite(rate) or rate <= 0.0)
    ):
        return 1, 0.0, total_ms / 1000.0
    if n <= 0 or rate <= 0.0 or total_ms <= 0.0 or not math.isfinite(rate):
        raise ValueError(f"Non-positive perf counters: n={n}, tps={rate}, total_ms={total_ms}")
    return n, rate, total_ms / 1000.0


def run_proc(argv: list[str], cwd: Path, timeout_s: float) -> tuple[str, str, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(argv, cwd=cwd, input=b"", capture_output=True, timeout=timeout_s, check=False)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed rc={proc.returncode}: {argv[:3]} stderr={proc.stderr.decode(errors='replace')[-400:]}")
    return proc.stdout.decode(errors="replace"), proc.stderr.decode(errors="replace"), wall


_DEFAULT_RUN_PROC = run_proc


def external_load_clean(exclude_pids: set[int] | None = None) -> bool:
    proc = subprocess.run(["pgrep", "-fl", "llama-"], capture_output=True, text=True, check=False)
    if proc.returncode not in (0, 1):
        raise RuntimeError("Cannot verify competing llama processes")
    excluded = {str(pid) for pid in (exclude_pids if exclude_pids is not None else {os.getpid()})}
    competing: list[str] = []
    for raw_ln in proc.stdout.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        parts = ln.split(None, 1)
        if parts[0] in excluded:
            continue
        cmd = parts[1] if len(parts) > 1 else ""
        exe = Path(cmd.split(None, 1)[0]).name if cmd else ""
        if exe == "pgrep":
            continue
        competing.append(ln)
    return len(competing) == 0


def sample_host_state() -> dict[str, Any]:
    """Sample load average, competing heavy processes, and best-effort thermal/AC state."""
    load1 = -1.0
    try:
        load1 = round(float(os.getloadavg()[0]), 3)
    except OSError:
        pass
    cpu_count = os.cpu_count() or 1
    ac_online: bool | None = None
    if sys.platform != "darwin":
        for ac_glob in ("/sys/class/power_supply/AC*/online", "/sys/class/power_supply/ACAD/online"):
            for match in sorted(Path("/").glob(ac_glob.lstrip("/"))):
                try:
                    ac_online = match.read_text(encoding="utf-8").strip() == "1"
                    break
                except OSError:
                    continue
            if ac_online is not None:
                break
    if ac_online is None and sys.platform == "darwin":
        try:
            pmset_batt = subprocess.run(
                ["pmset", "-g", "batt"], capture_output=True, text=True, timeout=2, check=False
            )
        except (OSError, subprocess.SubprocessError):
            pmset_batt = None
        if pmset_batt is not None:
            batt_text = (pmset_batt.stdout or "") + "\n" + (pmset_batt.stderr or "")
            if "AC Power" in batt_text:
                ac_online = True
            elif "Battery Power" in batt_text:
                ac_online = False
    thermal_c: float | None = None
    for tz in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp"))[:4]:
        try:
            raw_t = float(tz.read_text(encoding="utf-8").strip())
            c_val = raw_t / 1000.0 if raw_t > 200.0 else raw_t
            if thermal_c is None or c_val > thermal_c:
                thermal_c = round(c_val, 1)
        except (OSError, ValueError):
            continue
    cpu_speed_limit_pct: int | None = None
    if sys.platform == "darwin":
        try:
            pmset_therm = subprocess.run(
                ["pmset", "-g", "therm"], capture_output=True, text=True, timeout=2, check=False
            )
        except (OSError, subprocess.SubprocessError):
            pmset_therm = None
        if pmset_therm is not None:
            therm_text = (pmset_therm.stdout or "") + "\n" + (pmset_therm.stderr or "")
            match = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", therm_text)
            if match:
                cpu_speed_limit_pct = int(match.group(1))
    return {
        "load1": load1,
        "cpu_count": cpu_count,
        "load_ratio": round(load1 / max(1, cpu_count), 3) if load1 >= 0.0 else None,
        "ac_online": ac_online,
        "thermal_c": thermal_c,
        "cpu_speed_limit_pct": cpu_speed_limit_pct,
    }


def _external_load_ok_with_samples(exclude_pids: set[int] | None = None) -> tuple[bool, dict[str, Any]]:
    clean = external_load_clean(exclude_pids=exclude_pids)
    state = sample_host_state()
    if state.get("load_ratio") is not None and state["load_ratio"] > 1.5:
        clean = False
    if state.get("ac_online") is False:
        clean = False
    cpu_speed_limit_pct = state.get("cpu_speed_limit_pct")
    if (
        isinstance(cpu_speed_limit_pct, int)
        and not isinstance(cpu_speed_limit_pct, bool)
        and cpu_speed_limit_pct < 95
    ):
        clean = False
    return clean, state


def _run_proc_with_mid_sampling(
    argv: list[str], cwd: Path, timeout_s: float, *, sample_interval_s: float = 2.0
) -> tuple[str, str, float, bool, list[dict[str, Any]]]:
    pre_ok, pre_state = _external_load_ok_with_samples()
    samples: list[dict[str, Any]] = [{"phase": "pre", "clean": pre_ok, **pre_state}]
    stop_evt = threading.Event()
    mid_ok_box = [True]
    exclude_pids: set[int] = {os.getpid()}

    def _sampler() -> None:
        while not stop_evt.wait(sample_interval_s):
            try:
                ok_m, st_m = _external_load_ok_with_samples(exclude_pids=set(exclude_pids))
            except RuntimeError:
                ok_m, st_m = False, sample_host_state()
            if not ok_m:
                mid_ok_box[0] = False
            samples.append({"phase": "mid", "clean": ok_m, **st_m})

    t = threading.Thread(target=_sampler, daemon=True)
    sampler_started = False
    try:
        # Honor an injected run_proc; production launches via Popen before starting sampler so child PID is excluded.
        if run_proc is not _DEFAULT_RUN_PROC:
            t.start()
            sampler_started = True
            out, err, wall = run_proc(argv, cwd, timeout_s=timeout_s)
        else:
            t0 = time.perf_counter()
            proc = subprocess.Popen(
                argv, cwd=cwd, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            exclude_pids.add(proc.pid)
            t.start()
            sampler_started = True
            try:
                out_b, err_b = proc.communicate(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                raise
            wall = time.perf_counter() - t0
            out = out_b.decode(errors="replace")
            err = err_b.decode(errors="replace")
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Command failed rc={proc.returncode}: {argv[:3]} stderr={err[-400:]}"
                )
    finally:
        stop_evt.set()
        if sampler_started:
            t.join(timeout=2.0)
    post_ok, post_state = _external_load_ok_with_samples()
    samples.append({"phase": "post", "clean": post_ok, **post_state})
    return out, err, wall, (pre_ok and mid_ok_box[0] and post_ok), samples


def make_roofline(median_tps: float, active_bytes: float, pin_peak: float, stream_roof: float) -> dict[str, float]:
    bw_gbs = active_bytes / 1e9 * median_tps
    return {
        "active_bytes_per_tok": active_bytes,
        "pin_peak_gbs": pin_peak,
        "stream_copy_roof_gbs": stream_roof,
        "pin_peak_pct": 100.0 * bw_gbs / pin_peak,
        "stream_copy_roof_pct": 100.0 * bw_gbs / stream_roof,
    }


def summarize_task_pair(runs: list[dict[str, Any]]) -> dict[str, float]:
    solved = [r for r in runs if r["ok"]]
    if not solved:
        raise ValueError("Arm solved zero of two cold runs on a task pair; refusing to fabricate positive metrics")
    # Failed attempts and process startup still cost time and tokens.
    mean_sec = sum(r["wall_s"] for r in runs) / len(solved)
    mean_compute = sum(r["compute_s"] for r in runs) / len(solved)
    mean_tok = sum(r["out_tokens"] for r in runs) / len(solved)
    mean_tps = statistics.median(r["gen_tps"] for r in runs)
    return {
        "sec_per_solved_task": mean_sec,
        "compute_s_per_solved_task": mean_compute,
        "solved_tasks_per_sec": 1.0 / mean_sec,
        "tokens_per_solved_task": mean_tok,
        "tg_tps": mean_tps,
    }


def build_suite(
    *,
    cell_specs: list[dict[str, Any]],
    task_cell_spec: dict[str, Any],
    active_bytes_q4: float,
    active_bytes_q2: float,
    pin_peak_gbs: float,
    stream_roof_gbs: float,
    model_sha_q4: str,
    model_sha_q2: str,
    model_path_q4: str,
    model_path_q2: str,
    shas: dict[str, str],
    claimed_changes: list[dict[str, Any]] | None = None,
    waived_surfaces: list[dict[str, Any]] | None = None,
    holm_strategy: str | None = None,
    epoch_id: str | None = None,
    candidate_source_tree_sha: str | None = None,
) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    for spec in cell_specs:
        metric = spec["metric"]
        pairs = {arm: {metric: spec["pairs"][arm]} for arm in ARMS}
        if spec["task"].startswith("tg"):
            active = active_bytes_q2 if spec["quant"] == "Q2_K" else active_bytes_q4
            roof = {arm: make_roofline(statistics.median(pairs[arm][metric]), active, pin_peak_gbs, stream_roof_gbs) for arm in ARMS}
        else:
            roof = None
        arm_meta_map = spec.get("arm_meta") or {}
        arms_entry = {
            arm: {
                "sha": shas[arm],
                "binary": f"bin/{arm}/{spec['binary_name']}",
                **(arm_meta_map.get(arm) or {}),
            }
            for arm in ARMS
        }
        cell: dict[str, Any] = {
            "cell_id": spec["cell_id"],
            "kind": "throughput",
            "task": spec["task"],
            "platform": spec["platform"],
            "backend": spec["backend"],
            "model_path": spec["model_path"],
            "model_sha256": model_sha_q2 if spec["quant"] == "Q2_K" else model_sha_q4,
            "quant": spec["quant"],
            "ctx": spec["ctx"],
            "kv_type": "f16",
            "cli_flags": spec["tail_flags"],
            "iso_config": True,
            "args_by_arm": {arm: [f"bin/{arm}/{spec['binary_name']}", *spec["tail_flags"]] for arm in ARMS},
            "arms": arms_entry,
            "n_pairs": len(spec["pairs"]["candidate"]),
            "cold_launch_r1": True,
            "schedule": "ABCCBA",
            "exercised_tags": spec["exercised_tags"],
            "host_unconfounded": bool(spec["host_unconfounded"]),
            "runtime_counter_proof": spec["runtime_counter_proof"],
            "raw_pair_observations": spec["raw_observations"],
            "comparisons": [],
            "pairs": pairs,
        }
        if roof is not None:
            cell["roofline"] = roof
        cells.append(cell)

    tspec = task_cell_spec
    tmetric_names = [
        ("tg_tps", True),
        ("sec_per_solved_task", False),
        ("compute_s_per_solved_task", False),
        ("solved_tasks_per_sec", True),
        ("tokens_per_solved_task", False),
    ]
    t_arm_meta = tspec.get("arm_meta") or {}
    t_arms_entry = {
        arm: {
            "sha": shas[arm],
            "binary": f"bin/{arm}/llama-completion",
            **(t_arm_meta.get(arm) or {}),
        }
        for arm in ARMS
    }
    tcell: dict[str, Any] = {
        "cell_id": tspec["cell_id"],
        "kind": "task_arena",
        "task": "task_arena",
        "platform": tspec["platform"],
        "backend": tspec["backend"],
        "model_path": model_path_q4,
        "model_sha256": model_sha_q4,
        "quant": "Q4_K_M",
        "ctx": tspec["ctx"],
        "kv_type": "f16",
        "cli_flags": tspec["tail_flags_no_prompt"],
        "iso_config": True,
        "args_by_arm": {arm: [f"bin/{arm}/llama-completion", *tspec["tail_flags_no_prompt"], "-p", tspec["first_prompt"]] for arm in ARMS},
        "arms": t_arms_entry,
        "n_pairs": len(tspec["pairs"]["candidate"]["tg_tps"]),
        "n_tasks": tspec["n_tasks"],
        "usable_ctx_tokens": tspec["usable_ctx_tokens"],
        "baseline_passed": tspec["baseline_passed"],
        "candidate_passed": tspec["candidate_passed"],
        "stratum": tspec.get("stratum", "iso_passing_speedup"),
        "quality_delta": bool(tspec.get("quality_delta", False)),
        "cold_launch_r1": True,
        "schedule": "ABCCBA",
        "exercised_tags": tspec["exercised_tags"],
        "host_unconfounded": bool(tspec["host_unconfounded"]),
        "task_prompts": tspec.get("task_prompts", [task_prompt(*row)[0] for row in TASK_SPECS]),
        "pairs": tspec["pairs"],
        "raw_task_observations": tspec["raw_tasks"],
        "metric_definition": tspec["metric_definition"],
        "comparisons": (
            []
            if tspec.get("stratum") == "correctness_rescue"
            else [
                {"baseline_arm": base, "metric": m, "higher_is_better": hib}
                for base in ("upstream_stock", "prior_release")
                for m, hib in tmetric_names
            ]
        ),
    }
    if tspec.get("task_suite_id"):
        tcell["task_suite_id"] = tspec["task_suite_id"]
    if tspec.get("task_suite_sha256"):
        tcell["task_suite_sha256"] = tspec["task_suite_sha256"]
    if tspec.get("pilot_parity_exact") is not None:
        tcell["pilot_parity_exact"] = tspec["pilot_parity_exact"]
    tcell["roofline"] = {
        arm: make_roofline(
            statistics.median(tcell["pairs"][arm]["tg_tps"]) if tcell["pairs"][arm]["tg_tps"] else 0.0,
            active_bytes_q4,
            pin_peak_gbs,
            stream_roof_gbs,
        )
        for arm in ARMS
    }
    cells.append(tcell)

    for cell in cells:
        if cell["kind"] != "throughput":
            continue
        m = next(iter(cell["pairs"]["candidate"].keys()))
        cell["comparisons"] = [
            {"baseline_arm": base, "metric": m, "higher_is_better": True}
            for base in ("upstream_stock", "prior_release")
        ]

    platforms = {str(c.get("platform") or "unknown") for c in cells}
    effective_holm_strategy = holm_strategy or ("stratified_host" if len(platforms) > 1 else "global")
    use_stratified = effective_holm_strategy == "stratified_host"
    hyps_by_family: dict[str, list[dict[str, Any]]] = {}
    total_hyps = 0
    for cell in cells:
        valid_comps: list[dict[str, Any]] = []
        for comp in cell["comparisons"]:
            base = cell["pairs"][comp["baseline_arm"]].get(comp["metric"])
            cand = cell["pairs"]["candidate"].get(comp["metric"])
            if not base or not cand or len(base) != len(cand):
                continue
            _, comp["p_wilcoxon"] = sb.wilcoxon_signed_rank_diffs_exact([math.log(c / b) for b, c in zip(base, cand)])
            comp["median_ratio"] = statistics.median([c / b for b, c in zip(base, cand)])
            comp["ci_lo"], comp["ci_hi"] = brg.paired_bootstrap_ci(base, cand)
            comp["bootstrap_resamples"] = brg.BOOTSTRAP_MIN_RESAMPLES
            comp["bootstrap_seed"] = brg.BOOTSTRAP_SEED
            fam = (
                str(cell.get("holm_family") or f"{cell.get('platform') or 'unknown'}:{comp['baseline_arm']}")
                if use_stratified
                else "global"
            )
            hyps_by_family.setdefault(fam, []).append(comp)
            total_hyps += 1
            valid_comps.append(comp)
        cell["comparisons"] = valid_comps
    for fam_name, fam_hyps in hyps_by_family.items():
        pvals = [h["p_wilcoxon"] for h in fam_hyps]
        adj = blv.holm_bonferroni(pvals, family_m=len(pvals))
        for comp, p_holm in zip(fam_hyps, adj):
            comp["p_holm"] = p_holm
            better = comp["median_ratio"] > 1.0 if comp["higher_is_better"] else comp["median_ratio"] < 1.0
            if p_holm >= brg.ALPHA or comp["ci_lo"] <= 1.0 <= comp["ci_hi"]:
                comp["verdict"] = "INCONCLUSIVE"
            else:
                comp["verdict"] = "WIN" if better else "REGRESSION"

    if claimed_changes is not None:
        effective_claims = list(claimed_changes)
    elif any("q2_k_arm_repack" in (c.get("exercised_tags") or []) for c in cells):
        effective_claims = [{"id": "w8-q2k-arm-repack", "required_tags": ["q2_k_arm_repack"]}]
    else:
        effective_claims = [{"id": "release-task-arena", "required_tags": ["task_arena"]}]
    effective_waivers = list(waived_surfaces) if waived_surfaces is not None else []
    suite_obj: dict[str, Any] = {
        "schema": brg.SCHEMA,
        "suite_id": f"release-{shas['prior_release'][:12]}-to-{shas['candidate'][:12]}",
        "holm_strategy": effective_holm_strategy,
        "planned_holm_family_m": (
            {fam: len(fhyps) for fam, fhyps in hyps_by_family.items()}
            if use_stratified
            else total_hyps
        ),
        "claimed_changes": effective_claims,
        "waived_surfaces": effective_waivers,
        "summary": {
            "iso_passing_speedup": {"cell_ids": [c["cell_id"] for c in cells if c.get("stratum") != "correctness_rescue"]},
        },
        "cells": cells,
    }
    if epoch_id:
        suite_obj["epoch_id"] = epoch_id
    if candidate_source_tree_sha:
        suite_obj["candidate_source_tree_sha"] = candidate_source_tree_sha
    return suite_obj


def run_bench_cell(
    *, cell_id: str, task: str, metric: str, model: Path, model_rel: str, quant: str,
    ngl: int, n_prompt: int, n_gen: int, extra_tags: list[str], binary_name: str,
    bins: dict[str, Path], cwd: Path, n_pairs: int = 12,
    runs_log: Path | None = None, arm_shas: dict[str, str] | None = None,
    arm_meta: dict[str, dict[str, str]] | None = None,
    platform_name: str = "apple_m1", gpu_backend: str = "Metal",
) -> dict[str, Any]:
    tail = ["-m", model_rel, "-ngl", str(ngl), "-fa", "1", "-r", "1", "-p", str(n_prompt), "-n", str(n_gen), "-o", "json"]
    is_arm64 = platform.machine().lower() in ("arm64", "aarch64")
    measure_repack = quant == "Q2_K" and ngl == 0 and is_arm64
    if measure_repack:
        # ggml-cpu/repack.cpp logs the selected layout at repack time.
        tail.append("--verbose")
    argv_tail = ["-m", str(model), *tail[2:]]
    pairs = {arm: [] for arm in ARMS}
    raw_obs: list[dict[str, Any]] = []
    repacked: list[int] = []
    observed_ctx: int | None = None
    clean = True
    for pair_idx in range(n_pairs):
        pair_vals: dict[str, list[float]] = {arm: [] for arm in ARMS}
        candidate_counts: list[int] = []
        for arm in ABCCBA:
            argv = [str(bins[arm] / "llama-bench"), *argv_tail]
            out, err, wall, obs_clean, host_samples = _run_proc_with_mid_sampling(argv, cwd, timeout_s=600)
            if not obs_clean:
                clean = False
            rows = json.loads(out[out.index("["):out.rindex("]") + 1])
            matched = [r for r in rows if int(r["n_gen"]) == n_gen and int(r["n_prompt"]) == n_prompt and float(r["avg_ts"]) > 0]
            if not matched:
                raise RuntimeError(f"llama-bench produced no matching rows in {cell_id} pair {pair_idx}: {out[:300]}")
            row_commits: set[str] = set()
            row_records: list[dict[str, Any]] = []
            for r in matched:
                if int(r.get("n_gpu_layers", -1)) != ngl:
                    raise RuntimeError(f"n_gpu_layers {r.get('n_gpu_layers')} != expected {ngl} in {cell_id}")
                n_depth = int(r.get("n_depth", 0))
                row_ctx = int(r["n_prompt"]) + int(r["n_gen"]) + n_depth
                if row_ctx <= 0:
                    raise RuntimeError(f"Non-positive observed ctx {row_ctx} in {cell_id}")
                if observed_ctx is None:
                    observed_ctx = row_ctx
                elif row_ctx != observed_ctx:
                    raise RuntimeError(f"Inconsistent observed ctx {row_ctx} != {observed_ctx} in {cell_id}")
                if "build_commit" in r and r["build_commit"] is not None:
                    rc = str(r["build_commit"]).strip().lower()
                    if not brg._is_sha(rc):
                        raise RuntimeError(f"Invalid build_commit {r['build_commit']!r} in {cell_id} {arm}")
                    if arm_shas and arm in arm_shas and not brg._shas_match(rc, arm_shas[arm]):
                        raise RuntimeError(f"build_commit {rc!r} != expected {arm_shas[arm]!r} in {cell_id} {arm}")
                    row_commits.add(rc)
                row_records.append({
                    "avg_ts": r["avg_ts"],
                    "n_gen": r["n_gen"],
                    "n_prompt": r["n_prompt"],
                    "n_depth": n_depth,
                })
            if len(row_commits) > 1:
                raise RuntimeError(f"Conflicting build_commit values {sorted(row_commits)} in {cell_id} {arm}")
            pair_vals[arm].extend(float(r["avg_ts"]) for r in matched)
            obs: dict[str, Any] = {"pair": pair_idx, "arm": arm, "wall_s": wall, "rows": row_records, "host_samples": host_samples}
            if row_commits:
                obs["build_commit"] = next(iter(row_commits))
            if measure_repack:
                count = len(re.findall(r"\brepack: repack tensor \S+ with q2_K_8x[48]\s*$", err, re.M))
                obs["runtime_counters"] = {"q2_k_arm_repack": count}
                if arm == "candidate":
                    if count == 0:
                        raise RuntimeError(f"{cell_id} pair {pair_idx}: no ARM Q2_K tensor repack observed")
                    candidate_counts.append(count)
            raw_obs.append(obs)
            if runs_log is not None:
                append_jsonl(runs_log, {
                    "ts_utc": datetime.now(timezone.utc).isoformat(),
                    "cell_id": cell_id,
                    "host_clean": obs_clean,
                    **obs,
                })
        for arm in ARMS:
            pairs[arm].append(statistics.median(pair_vals[arm]))
        if measure_repack:
            repacked.append(min(candidate_counts))
    if observed_ctx is None:
        raise RuntimeError(f"No observed context recorded for {cell_id}")
    result: dict[str, Any] = {
        "cell_id": cell_id, "task": task, "metric": metric, "pairs": pairs,
        "exercised_tags": extra_tags + ([gpu_backend.lower()] if ngl > 0 else [_host_cpu_tag()]) + (["q2_k_arm_repack"] if repacked else []),
        "platform": platform_name, "backend": gpu_backend if ngl > 0 else "CPU",
        "model_path": model_rel, "quant": quant, "ctx": observed_ctx,
        "tail_flags": tail, "binary_name": binary_name,
        "host_unconfounded": clean, "raw_observations": raw_obs,
        "runtime_counter_proof": {"q2_k_arm_repack": repacked} if repacked else {},
    }
    if arm_meta is not None:
        result["arm_meta"] = arm_meta
    return result


def run_task_cell(
    *, model: Path, bins: dict[str, Path], cwd: Path, ngl: int = 0,
    tasks: list[tuple[str, str]] | None = None,
    arena_tasks: list[dict[str, Any]] | None = None,
    runs_log: Path | None = None,
    arm_meta: dict[str, dict[str, str]] | None = None,
    task_suite_id: str = TASK_SUITE_ID_DEFAULT,
    task_suite_sha256: str = "",
    quality_delta: bool = False,
    max_pilot_retries: int = 2,
    platform_name: str = "apple_m1",
    gpu_backend: str = "Metal",
    ctx: int = 4096,
    n_pairs: int | None = None,
) -> dict[str, Any]:
    if n_pairs is not None and (not isinstance(n_pairs, int) or isinstance(n_pairs, bool) or n_pairs < 1):
        raise ValueError(f"n_pairs must be a positive int or None, got {n_pairs!r}")
    use_arena = arena_tasks is not None
    if use_arena:
        work_items: list[dict[str, Any]] = list(arena_tasks or [])
    else:
        raw_pairs: list[tuple[str, str]] = (
            tasks
            if tasks is not None
            else [(task_prompt(expr, ans)[0], str(ans)) for expr, ans in TASK_SPECS]
        )
        work_items = [
            {"id": f"task_{i:02d}", "prompt": p, "expected": e, "max_tokens": 24, "stop_sequences": ["Q:"], "grader": "legacy"}
            for i, (p, e) in enumerate(raw_pairs, 1)
        ]

    has_long_16k = any(item.get("ctx_tier") == "long_16k" for item in work_items)
    effective_ctx = max(ctx, 16384) if has_long_16k else ctx

    def _ctx_for(item: dict[str, Any]) -> int:
        return max(ctx, 16384) if item.get("ctx_tier") == "long_16k" else ctx

    def _flags_for(item: dict[str, Any]) -> list[str]:
        if not use_arena:
            return ["-m", str(model), *task_rest_flags(ngl)]
        flags = [
            "-m", str(model), "-ngl", str(ngl), "-fa", "1", "-c", str(_ctx_for(item)),
            "-n", str(item["max_tokens"]), "--temp", "0", "--seed", "1234", "-no-cnv",
        ]
        for seq in item.get("stop_sequences") or []:
            if seq:
                flags.extend(["-r", seq])
        return flags

    def _grade(stdout: str, item: dict[str, Any]) -> bool:
        if item.get("grader") == "legacy":
            return grade_output(stdout, item["prompt"], item["expected"])
        return grade_arena_task(stdout, item["prompt"], item)

    rest = task_rest_flags(ngl)
    pilot_passed_by_arm: dict[str, int] = {arm: 0 for arm in ARMS}
    pilot_resp_by_task: dict[str, dict[str, str]] = {}
    for item in work_items:
        base_tail = _flags_for(item)
        pilot_resp_by_task[item["id"]] = {}
        for arm in ARMS:
            last_tail = ""
            passed_pilot = False
            resp_sha = ""
            for _attempt in range(max(1, max_pilot_retries)):
                out, err, _wall = run_proc([str(bins[arm] / "llama-completion"), *base_tail, "-p", item["prompt"]], cwd, timeout_s=300)
                parse_perf(err, allow_zero_eval=quality_delta)
                last_tail = out[-120:]
                resp_sha = sha256_text(extract_response_text(out, item["prompt"], item.get("stop_sequences")))
                if _grade(out, item):
                    passed_pilot = True
                    break
            pilot_resp_by_task[item["id"]][arm] = resp_sha
            if passed_pilot:
                pilot_passed_by_arm[arm] += 1
            elif not quality_delta and n_pairs is None:
                raise RuntimeError(
                    f"Untimed symmetric pilot failed on {arm} for task {item['id']} ({item['expected']}): tail={last_tail!r}"
                )
    if not quality_delta and n_pairs is not None:
        zero_arms = [arm for arm in ARMS if pilot_passed_by_arm[arm] == 0]
        if zero_arms:
            raise RuntimeError(f"Untimed symmetric pilot solved 0/{len(work_items)} tasks on arm(s): {zero_arms}")
    pilot_parity_exact = sum(
        1 for shas in pilot_resp_by_task.values() if len(set(shas.values())) == 1
    )

    backend = gpu_backend if ngl > 0 else "CPU"
    cell_id = f"{platform_name}_{backend.lower()}_task_arena"
    eff_metric_names = ("tg_tps", "sec_per_solved_task", "compute_s_per_solved_task", "solved_tasks_per_sec", "tokens_per_solved_task")
    pairs: dict[str, dict[str, list[float]]] = {arm: {m: [] for m in eff_metric_names} for arm in ARMS}
    clean = True
    raw_tasks: list[dict[str, Any]] = []
    pass_counts = {arm: 0 for arm in ARMS}
    pair_schedule = (
        [(pair_idx, list(work_items)) for pair_idx in range(n_pairs)]
        if n_pairs is not None
        else [(pair_idx, [item]) for pair_idx, item in enumerate(work_items)]
    )
    ok_by_arm_task: dict[tuple[str, str], list[bool]] = {}
    for pair_idx, pair_items in pair_schedule:
        runs_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
        for item in pair_items:
            base_tail = _flags_for(item)
            for arm in ABCCBA:
                out, err, wall, obs_clean, host_samples = _run_proc_with_mid_sampling(
                    [str(bins[arm] / "llama-completion"), *base_tail, "-p", item["prompt"]], cwd, timeout_s=300
                )
                if not obs_clean:
                    clean = False
                ntok, gen_tps, compute_s = parse_perf(err, allow_zero_eval=quality_delta)
                load_s = max(0.0, wall - compute_s)
                resp_text = extract_response_text(out, item["prompt"], item.get("stop_sequences"))
                ok = _grade(out, item)
                rec: dict[str, Any] = {
                    "ok": ok,
                    "wall_s": wall,
                    "compute_s": compute_s,
                    "load_s": load_s,
                    "out_tokens": ntok,
                    "gen_tps": gen_tps,
                    "output_sha256": sha256_text(resp_text),
                    "host_samples": host_samples,
                }
                if use_arena or n_pairs is not None:
                    rec["task_id"] = item["id"]
                ok_by_arm_task.setdefault((arm, item["id"]), []).append(ok)
                runs_by_arm[arm].append(rec)
                task_obs = {"pair": pair_idx, "arm": arm, **rec}
                raw_tasks.append(task_obs)
                if runs_log is not None:
                    append_jsonl(runs_log, {
                        "ts_utc": datetime.now(timezone.utc).isoformat(),
                        "cell_id": cell_id,
                        "host_clean": obs_clean,
                        **task_obs,
                    })
        for arm in ARMS:
            if quality_delta and not any(r["ok"] for r in runs_by_arm[arm]):
                pos_tps = [r["gen_tps"] for r in runs_by_arm[arm] if r["gen_tps"] > 0.0]
                mean_tps = statistics.median(pos_tps) if pos_tps else 0.0
                pairs[arm]["tg_tps"].append(mean_tps)
                continue
            summary = summarize_task_pair(runs_by_arm[arm])
            for m, v in summary.items():
                pairs[arm][m].append(v)
    for arm in ARMS:
        pass_counts[arm] = sum(
            1 for item in work_items
            if ok_by_arm_task.get((arm, item["id"])) and all(ok_by_arm_task[(arm, item["id"])])
        )
    tail_with_model = ["-m", f"models/{model.name}", *rest]
    stratum = "correctness_rescue" if (pass_counts["prior_release"] == 0 and pass_counts["candidate"] > 0) else "iso_passing_speedup"
    result: dict[str, Any] = {
        "cell_id": cell_id, "platform": platform_name, "backend": backend,
        "ctx": effective_ctx, "usable_ctx_tokens": effective_ctx, "n_tasks": len(work_items),
        "baseline_passed": pass_counts["prior_release"], "candidate_passed": pass_counts["candidate"],
        "stratum": stratum,
        "quality_delta": bool(quality_delta),
        "pilot_parity_exact": pilot_parity_exact,
        "exercised_tags": ([gpu_backend.lower()] if ngl > 0 else [_host_cpu_tag()]) + ["task_arena"], "host_unconfounded": clean,
        "pairs": pairs, "raw_tasks": raw_tasks,
        "task_prompts": [item["prompt"] for item in work_items],
        "task_suite_id": task_suite_id,
        "task_suite_sha256": task_suite_sha256,
        "metric_definition": "sec_per_solved_task = total elapsed wall time of both attempts divided by successful attempts",
        "tail_flags_no_prompt": tail_with_model, "first_prompt": work_items[0]["prompt"],
    }
    if arm_meta is not None:
        result["arm_meta"] = arm_meta
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-q4", type=Path, required=True)
    ap.add_argument("--model-q2", type=Path, required=True)
    ap.add_argument("--bench-bin-dir", type=Path, action="append", required=True, help="ARM_DIR containing llama-bench, repeated 3 times (up, prior, cand)")
    ap.add_argument("--cpu-bench-bin-dir", type=Path, action="append", required=True, help="CPU-only ARM_DIR containing llama-bench, repeated 3 times")
    ap.add_argument("--cli-bin-dir", type=Path, action="append", required=True, help="ARM_DIR containing llama-completion, repeated 3 times")
    ap.add_argument("--upstream-sha", required=True)
    ap.add_argument("--prior-sha", required=True)
    ap.add_argument("--candidate-sha", required=True)
    ap.add_argument("--task-ngl", type=int, default=0)
    ap.add_argument("--git-repo", type=Path, default=None, help="Git repo with prior and candidate commits for diff-surface check")
    ap.add_argument("--plan", type=Path, default=None, help="Approved pre-run release plan JSON (validated before running)")
    ap.add_argument("--tasks-file", type=Path, default=None, help="JSON file with task_suite_id and tasks [{prompt, expected}]")
    ap.add_argument("--arena-file", type=Path, default=None, help="Frozen sandrunes.eval_arena.v1 JSON file")
    ap.add_argument("--quality-delta", action="store_true", help="Mark task_arena cell as quality/rescue (exempt greedy token-SHA parity)")
    ap.add_argument("--platform", default="apple_m1", help="Host platform identifier for cell IDs and stratified Holm")
    ap.add_argument("--gpu-backend", default="Metal", help="GPU backend label used when -ngl > 0 (e.g. Metal, Vulkan, CUDA, OpenCL)")
    ap.add_argument("--ctx", type=int, default=4096, help="Context size for task_arena runs")
    ap.add_argument("--stratify-holm", action="store_true", help="Use within-host stratified Holm-Bonferroni")
    ap.add_argument("--lease-store", type=Path, default=None, help="Path to FencingLeaseStore JSON for exclusive host/build locking")
    ap.add_argument("--smoke", action="store_true", help="Run 1 pair per cell and 1 task to verify pipeline persistence end-to-end")
    ap.add_argument("--pin-peak-gbs", type=float, default=None)
    ap.add_argument("--stream-roof-gbs", type=float, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    gpu_backend = args.gpu_backend.strip()
    if not gpu_backend:
        raise ValueError("--gpu-backend must be non-empty")
    default_pin_peak, default_stream_roof = PLATFORM_ROOFLINE_DEFAULTS.get(args.platform, (68.25, 52.0))
    pin_peak_gbs = args.pin_peak_gbs if args.pin_peak_gbs is not None else default_pin_peak
    stream_roof_gbs = args.stream_roof_gbs if args.stream_roof_gbs is not None else default_stream_roof
    if not math.isfinite(pin_peak_gbs) or pin_peak_gbs <= 0:
        raise ValueError(f"--pin-peak-gbs must be finite and > 0, got {pin_peak_gbs}")
    if not math.isfinite(stream_roof_gbs) or stream_roof_gbs <= 0:
        raise ValueError(f"--stream-roof-gbs must be finite and > 0, got {stream_roof_gbs}")
    if stream_roof_gbs > pin_peak_gbs:
        raise ValueError(f"--stream-roof-gbs ({stream_roof_gbs}) must be <= --pin-peak-gbs ({pin_peak_gbs})")

    if len(args.bench_bin_dir) != 3 or len(args.cpu_bench_bin_dir) != 3 or len(args.cli_bin_dir) != 3:
        ap.error("Provide exactly 3 bin dirs for each of --bench-bin-dir, --cpu-bench-bin-dir, --cli-bin-dir")
    shas = {"upstream_stock": args.upstream_sha, "prior_release": args.prior_sha, "candidate": args.candidate_sha}
    bench_bins = {arm: args.bench_bin_dir[i] for i, arm in enumerate(ARMS)}
    cpu_bench_bins = {arm: args.cpu_bench_bin_dir[i] for i, arm in enumerate(ARMS)}
    cli_bins = {arm: args.cli_bin_dir[i] for i, arm in enumerate(ARMS)}
    for p in (args.model_q4, args.model_q2):
        if not p.is_file():
            ap.error(f"Missing model file: {p}")
    args.raw_dir.mkdir(parents=True, exist_ok=True)

    plan: dict[str, Any] | None = None
    if args.plan is not None:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        plan_res = brg.validate_suite(plan, mode="release", plan_only=True, git_repo=args.git_repo)
        if not plan_res["ok"]:
            raise RuntimeError(f"Pre-run plan failed validation: {plan_res['errors']}")

    task_suite_id = TASK_SUITE_ID_DEFAULT
    task_suite_sha256 = ""
    tasks_override: list[tuple[str, str]] | None = None
    arena_override: list[dict[str, Any]] | None = None
    if args.arena_file is not None:
        task_suite_id, task_suite_sha256, arena_override = load_arena_tasks_file(args.arena_file)
    elif args.tasks_file is not None:
        task_suite_id, task_suite_sha256, tasks_override = load_tasks_file(args.tasks_file)
    else:
        task_suite_sha256 = sha256_text(
            json.dumps(
                {"task_suite_id": task_suite_id, "tasks": [[e, str(a)] for e, a in TASK_SPECS]},
                sort_keys=True,
            )
        )

    cand_tree_sha: str | None = None
    if args.git_repo is not None:
        pkg_dir = str(_THIS_DIR / "packaging")
        if pkg_dir not in sys.path:
            sys.path.insert(0, pkg_dir)
        import release_preflight as rp  # noqa: E402
        try:
            cand_tree_sha = rp._tree_sha_excluding_receipts(args.git_repo, args.candidate_sha)
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError):
            tree_proc = subprocess.run(
                ["git", "-C", str(args.git_repo), "rev-parse", f"{args.candidate_sha}^{{tree}}"],
                capture_output=True, text=True, check=False,
            )
            if tree_proc.returncode == 0 and tree_proc.stdout.strip():
                cand_tree_sha = tree_proc.stdout.strip()

    lease_store = FencingLeaseStore(args.lease_store) if args.lease_store is not None else None
    epoch_id: str | None = None
    build_lock_gen: int | None = None
    build_lock_key: str | None = None
    if lease_store is not None:
        epoch = MeasurementEpoch(
            source_tree_sha=(cand_tree_sha or (args.candidate_sha if len(args.candidate_sha) == 40 else sha256_text(args.candidate_sha)[:40])),
            toolchain_fp=platform.python_version(),
            build_flags_sha=sha256_text(f"ngl={args.task_ngl}:ctx={args.ctx}"),
            deps_sha=sha256_text(task_suite_id),
            target_arch=platform.machine().lower(),
            gpu_id=args.platform,
            driver_fp="runtime",
            firmware_fp="runtime",
            os_fp=platform.platform(),
            power_state="ac_unknown",
            model_sha256=sha256_file(args.model_q4),
            runtime_cfg_sha=sha256_text(f"quality_delta={args.quality_delta}"),
        )
        epoch_id = epoch.epoch_id()
        build_lock_key = epoch.binary_key()
        lock_res = lease_store.acquire_build_lock(build_key=build_lock_key, worker_id=f"{platform.node()}:{os.getpid()}")
        if not lock_res["ok"]:
            raise RuntimeError(f"Cannot acquire build lock: {lock_res['reason']}")
        build_lock_gen = int(lock_res["lock"]["fencing_gen"])

    # Wrap everything after acquire_build_lock so any pre-task failure releases the BUILDING lock.
    try:
        # Verify every binary reports the expected commit and has a distinct digest before spending run time.
        metal_meta: dict[str, dict[str, str]] = {}
        cpu_meta: dict[str, dict[str, str]] = {}
        cli_meta: dict[str, dict[str, str]] = {}
        for label, bin_map, bname, target_meta in (
            ("bench-bin-dir", bench_bins, "llama-bench", metal_meta),
            ("cpu-bench-bin-dir", cpu_bench_bins, "llama-bench", cpu_meta),
            ("cli-bin-dir", cli_bins, "llama-completion", cli_meta),
        ):
            for arm in ARMS:
                target_meta[arm] = verify_binary_commit(bin_map[arm] / bname, shas[arm], args.raw_dir)
            digests = [target_meta[arm]["binary_sha256"] for arm in ARMS]
            if len(set(digests)) != len(ARMS):
                raise RuntimeError(f"{label}: expected 3 distinct binary_sha256 digests across arms")

        active_q4 = float(gguf_active_weight_bytes(args.model_q4))
        active_q2 = float(gguf_active_weight_bytes(args.model_q2))
        sha_q4 = sha256_file(args.model_q4)
        sha_q2 = sha256_file(args.model_q2)
        q4_rel = f"models/{args.model_q4.name}"
        q2_rel = f"models/{args.model_q2.name}"
        runs_log = args.raw_dir / "runs.jsonl"
        n_pairs = 1 if args.smoke else 12

        gpu_tag = gpu_backend.lower()
        cell_defs = [
            (f"{args.platform}_{gpu_tag}_q4km_tg64", "tg64", "tg64_tps", args.model_q4, q4_rel, "Q4_K_M", 99, 0, 64, ["decode"], "llama-bench"),
            (f"{args.platform}_{gpu_tag}_q4km_pp512", "pp512", "pp512_tps", args.model_q4, q4_rel, "Q4_K_M", 99, 512, 0, ["prefill"], "llama-bench"),
            (f"{args.platform}_cpu_q2k_tg64", "tg64", "tg64_tps", args.model_q2, q2_rel, "Q2_K", 0, 0, 64, ["decode", "q2_k"], "llama-bench"),
        ]
        cell_specs = []
        for cell_id, task, metric, mp, mrel, quant, ngl, npr, ngen, tags, bname in cell_defs:
            print(f"[release-rigor] running {cell_id} ({n_pairs} ABCCBA pair(s) = {n_pairs * 6} cold runs)", flush=True)
            spec = run_bench_cell(
                cell_id=cell_id, task=task, metric=metric, model=mp, model_rel=mrel, quant=quant,
                ngl=ngl, n_prompt=npr, n_gen=ngen, extra_tags=tags, binary_name=bname,
                bins=(bench_bins if ngl > 0 else cpu_bench_bins), cwd=args.raw_dir,
                n_pairs=n_pairs, runs_log=runs_log, arm_shas=shas,
                arm_meta=(metal_meta if ngl > 0 else cpu_meta),
                platform_name=args.platform, gpu_backend=gpu_backend,
            )
            write_json_atomic(args.raw_dir / f"{spec['cell_id']}.cell.json", spec)
            cell_specs.append(spec)

        if args.smoke:
            source_tasks = (
                tasks_override
                if tasks_override is not None
                else [(task_prompt(expr, ans)[0], str(ans)) for expr, ans in TASK_SPECS]
            )
            selected_tasks: list[tuple[str, str]] | None = source_tasks[:1]
        else:
            selected_tasks = tasks_override

        selected_arena: list[dict[str, Any]] | None = arena_override[:1] if (args.smoke and arena_override is not None) else arena_override
        print(f"[release-rigor] running symmetric untimed pilot + {'1-pair smoke' if args.smoke else '12-pair'} task arena", flush=True)
        tcell = run_task_cell(
            model=args.model_q4, bins=cli_bins, cwd=args.raw_dir, ngl=args.task_ngl,
            tasks=(None if selected_arena is not None else selected_tasks),
            arena_tasks=selected_arena,
            runs_log=runs_log, arm_meta=cli_meta,
            task_suite_id=task_suite_id, task_suite_sha256=task_suite_sha256,
            quality_delta=args.quality_delta,
            platform_name=args.platform, gpu_backend=gpu_backend,
            ctx=args.ctx,
        )
    finally:
        if lease_store is not None and build_lock_key is not None and build_lock_gen is not None:
            lease_store.release_build_lock(build_key=build_lock_key, fencing_gen=build_lock_gen)
    write_json_atomic(args.raw_dir / f"{tcell['cell_id']}.cell.json", tcell)

    suite = build_suite(
        cell_specs=cell_specs, task_cell_spec=tcell,
        active_bytes_q4=active_q4, active_bytes_q2=active_q2,
        pin_peak_gbs=pin_peak_gbs, stream_roof_gbs=stream_roof_gbs,
        model_sha_q4=sha_q4, model_sha_q2=sha_q2,
        model_path_q4=q4_rel, model_path_q2=q2_rel, shas=shas,
        claimed_changes=plan.get("claimed_changes") if plan is not None else None,
        waived_surfaces=plan.get("waived_surfaces") if plan is not None else None,
        holm_strategy=("stratified_host" if args.stratify_holm else None),
        epoch_id=epoch_id,
        candidate_source_tree_sha=cand_tree_sha,
    )
    if args.smoke:
        suite["smoke_run"] = True
    if args.git_repo is not None:
        diff_out = subprocess.check_output(
            ["git", "diff", "--name-only", f"{args.prior_sha}..{args.candidate_sha}"],
            cwd=args.git_repo, text=True,
        )
        suite["touched_paths"] = [p for p in diff_out.splitlines() if p.strip()]
    res = brg.validate_suite(suite, mode="release", git_repo=args.git_repo)
    pub_errors: list[str] = []
    if plan is not None and not args.smoke and res["ok"]:
        pkg_dir = str(_THIS_DIR / "packaging")
        if pkg_dir not in sys.path:
            sys.path.insert(0, pkg_dir)
        import release_preflight as rp  # noqa: E402
        pub_errors = rp._publication_errors(suite, args.candidate_sha, args.prior_sha, plan=plan)
    write_json_atomic(args.out, suite)
    summary: dict[str, Any] = {
        "rigor_ok": res["ok"],
        "pub_ok": not pub_errors,
        "pub_errors": pub_errors,
        "n_cells": res["n_cells"],
        "codes": res["codes"],
        "errors": res["errors"],
        "task_pass": {c["cell_id"]: (c.get("baseline_passed"), c.get("candidate_passed")) for c in suite["cells"] if c["kind"] == "task_arena"},
        "host_unconfounded": {c["cell_id"]: c["host_unconfounded"] for c in suite["cells"]},
        "verdicts": [f"{c['cell_id']}:{cmp['metric']}:{cmp['verdict']}" for c in suite["cells"] for cmp in c["comparisons"] if cmp["baseline_arm"] == "prior_release"],
    }
    if args.smoke:
        summary["smoke_ok"] = True
    write_json_atomic(args.out.with_suffix(".report.json"), summary)
    print(json.dumps(summary, indent=2), flush=True)
    if args.smoke:
        return 0
    return 0 if (res["ok"] and not pub_errors) else 1


if __name__ == "__main__":
    sys.exit(main())
