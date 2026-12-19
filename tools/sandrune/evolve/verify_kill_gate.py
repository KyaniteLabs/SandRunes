"""End-to-end Kill Gate verifier: applies localized patch in remote /tmp sandbox, builds test-backend-ops, runs real parity + ABBA perf."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .device_profiles import get_device_profile
from .export_patch import (
    DEFAULT_INTEL_PATCH_PATH,
    DEFAULT_PATCH_PATH,
    exported_production_genome,
    get_verified_intel_gen9_winners,
    get_verified_turing_winners,
    patch_sha256,
)
from .glsl_emitter import emit_and_compile
from .hardware_eval import (
    MAX_INTEL_UMA_MIB,
    MAX_RTX2060_VRAM_MIB,
    MIN_INTEL_HOST_AVAIL_MIB,
    get_remote_host,
    assert_safe_target,
    check_remote_safety,
    estimate_vram_mib,
    run_remote_abba,
)
from .kernel_space import KernelGenome, baseline_genome
from .map_elites import DEFAULT_ARCHIVE_PATH, ConstrainedMapElitesArchive

REPO_ROOT = Path(__file__).resolve().parents[3]
REMOTE_VERIFY_ROOT = "/tmp/sandrune-evolve-verify"
REMOTE_INTEL_VERIFY_ROOT = "/tmp/sandrune-evolve-verify-intel"
def get_stock_bin_dir() -> str:
    return os.environ.get("SANDRUNE_STOCK_BIN_DIR", "/opt/sandrune/bin")


STOCK_BIN_DIR = "/opt/sandrune/bin"
DEFAULT_RECEIPT_PATH = Path(__file__).resolve().parent / "receipts" / "kill_gate_receipt.json"
DEFAULT_INTEL_RECEIPT_PATH = Path(__file__).resolve().parent / "receipts" / "kill_gate_receipt_intel_uhd_gen9.json"


def _run_ssh(host: str, cmd: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(["ssh", "-o", "BatchMode=yes", host, cmd], text=True, capture_output=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"SSH command failed ({res.returncode}):\nCMD: {cmd}\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")
    return res


def _build_provenance_sha256(patch_path: Path, repo_root: Path = REPO_ROOT) -> str:
    """Hash candidate patch + synced Vulkan backend + test-backend-ops sources for build provenance."""
    h = hashlib.sha256()
    h.update(f"patch:{patch_sha256(patch_path)}\n".encode("utf-8"))
    vk_dir = repo_root / "ggml" / "src" / "ggml-vulkan"
    tracked_paths: List[Path] = []
    if vk_dir.is_dir():
        tracked_paths.extend(p for p in vk_dir.rglob("*") if p.is_file())
    test_ops = repo_root / "tests" / "test-backend-ops.cpp"
    if test_ops.is_file():
        tracked_paths.append(test_ops)
    for p in sorted(tracked_paths, key=lambda x: x.relative_to(repo_root).as_posix()):
        rel = p.relative_to(repo_root).as_posix()
        data = p.read_bytes()
        h.update(f"file:{rel}:{len(data)}\n".encode("utf-8"))
        h.update(data)
    return h.hexdigest()


def _sync_and_build_remote(
    patch_path: Path,
    host: Optional[str] = None,
    verify_root: str = REMOTE_VERIFY_ROOT,
) -> str:
    host = host if host is not None else get_remote_host()
    assert_safe_target(host, 1)
    if not patch_path.is_file() or not patch_path.read_text(encoding="utf-8").strip():
        raise RuntimeError(f"Patch missing or empty: {patch_path}")
    sha = patch_sha256(patch_path)
    prov_sha = _build_provenance_sha256(patch_path)

    # Invalidate any prior repo & verified build stamp BEFORE uploading candidate.patch so --skip-build never matches a stale build.
    _run_ssh(
        host,
        f"rm -rf {verify_root}/repo {verify_root}/build_verified.sha256 && "
        f"mkdir -p {verify_root}/repo {verify_root}/build",
    )

    # Stream clean working tree snapshot over tar (anchor top-level excludes so cmake/build-info.cmake stays!)
    tar_cmd = [
        "tar", "-cf", "-",
        "--exclude=./.git",
        "--exclude=./build*",
        "--exclude=./tools/sandrune/evolve/archive",
        "--exclude=./tools/sandrune/evolve/receipts",
        "--exclude=__pycache__",
        "-C", str(REPO_ROOT),
        ".",
    ]
    p_tar = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE)
    p_ssh = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", host, f"tar -xf - -C {verify_root}/repo"],
        stdin=p_tar.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if p_tar.stdout is None:
        raise RuntimeError("tar stdout pipe missing")
    p_tar.stdout.close()
    _out, err = p_ssh.communicate()
    rc_tar = p_tar.wait()
    if rc_tar != 0 or p_ssh.returncode != 0:
        raise RuntimeError(f"Repo sync failed (tar={rc_tar}, ssh={p_ssh.returncode}): {err}")

    remote_patch = f"{verify_root}/candidate.patch"
    subprocess.run(["scp", "-q", str(patch_path), f"{host}:{remote_patch}"], check=True, text=True, capture_output=True)
    _run_ssh(
        host,
        f"cd {verify_root}/repo && patch -p1 --batch --forward < {remote_patch}",
    )

    # Build inside ephemeral ubuntu:24.04 container capped at 4 CPUs with LunarG shaderc for DP4A/coopmat
    build_script = (
        "set -e; "
        "export DEBIAN_FRONTEND=noninteractive; "
        "rm -rf /work/build/* /work/build/.[!.]* /work/build/..?* 2>/dev/null || true; "
        "apt-get update -qq && "
        "apt-get install -y -qq --no-install-recommends curl gpg ca-certificates >/dev/null; "
        "curl -fsSL https://packages.lunarg.com/lunarg-signing-key-pub.asc "
        "| gpg --dearmor -o /usr/share/keyrings/lunarg.gpg; "
        "echo 'deb [signed-by=/usr/share/keyrings/lunarg.gpg] https://packages.lunarg.com/vulkan noble main' "
        "> /etc/apt/sources.list.d/lunarg-vulkan-noble.list; "
        "apt-get update -qq && "
        "apt-get install -y -qq --no-install-recommends "
        "build-essential cmake ninja-build libvulkan-dev vulkan-headers spirv-headers shaderc glslang-tools pkg-config >/dev/null; "
        "cmake -B /work/build -S /work/repo -G Ninja "
        "-DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=ON "
        "-DGGML_NATIVE=OFF -DGGML_LLAMAFILE=OFF -DLLAMA_OPENSSL=OFF "
        "-DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF && "
        "grep -q GGML_VULKAN_INTEGER_DOT_GLSLC_SUPPORT /work/build/build.ninja && "
        "grep -q GGML_VULKAN_COOPMAT_GLSLC_SUPPORT /work/build/build.ninja && "
        "cmake --build /work/build --target test-backend-ops -j 4 && "
        "chmod -R a+rX /work/build"
    )
    docker_cmd = (
        f"docker run --rm --cpus=4 -v {verify_root}:/work ubuntu:24.04 "
        f"bash -lc {json.dumps(build_script)}"
    )
    _run_ssh(host, docker_cmd)
    _run_ssh(host, f"printf '%s\\n' {shlex.quote(prov_sha)} > {verify_root}/build_verified.sha256")
    return sha


def _parse_test_counts(output: str) -> Tuple[int, int]:
    """Extract (passed_count, failed_count) from test-backend-ops test output."""
    passed = 0
    failed = 0
    for ln in output.splitlines():
        m = re.search(r"(\d+)\s*/\s*(\d+)\s+tests?\s+passed", ln, re.IGNORECASE)
        if m:
            p_n = int(m.group(1))
            tot_n = int(m.group(2))
            passed += p_n
            failed += max(0, tot_n - p_n)
            continue
        if re.search(r"\bFAIL\b", ln) and "tests passed" not in ln:
            failed += 1
        elif re.search(r":\s*OK\b", ln):
            passed += 1
    return passed, failed


def _parse_perf_and_prof(output: str) -> Dict[str, Any]:
    """Parse test-backend-ops perf timing (us, GFLOPS) and SANDRUNE_PROF=1 pipeline stats."""
    us_val = 0.0
    gflops_val = 0.0
    for ln in output.splitlines():
        m = re.search(
            r"([\d.]+)\s+us/run(?:\s*-\s*[\d.]+\s+\w+FLOP/run)?\s*-\s*([\d.]+)\s+(GFLOPS|TFLOPS)",
            ln,
            re.IGNORECASE,
        )
        if m:
            us_val = float(m.group(1))
            gf = float(m.group(2))
            if m.group(3).upper() == "TFLOPS":
                gf *= 1000.0
            gflops_val = gf
            break
        m2 = re.search(r"([\d.]+)\s+us/run", ln)
        if m2:
            us_val = float(m2.group(1))
            break

    pipelines: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    for ln in output.splitlines():
        mp = re.search(r"ggml_vulkan:\s+pipeline stats for\s+(\S+):", ln)
        if mp:
            cur = {
                "pipeline": mp.group(1),
                "reg_count": 0,
                "shmem_bytes": 0,
                "stack_bytes": 0,
                "spill_count": 0,
                "fill_count": 0,
                "dispatch_width": 0,
            }
            pipelines.append(cur)
            continue
        if cur is not None:
            mr = re.search(r"(?:Register Count|GPRs|GRF count|Max live registers):\s*(\d+)", ln)
            if mr:
                cur["reg_count"] = int(mr.group(1))
            ms = re.search(r"(?:Shared Memory Size|LDS Size|Workgroup Memory Size):\s*(\d+)", ln)
            if ms:
                cur["shmem_bytes"] = int(ms.group(1))
            mk = re.search(r"(?:Stack Size|Spills|Scratch Memory Size):\s*(\d+)", ln)
            if mk:
                cur["stack_bytes"] = int(mk.group(1))
            msp = re.search(r"Spill Count:\s*(\d+)", ln)
            if msp:
                cur["spill_count"] = int(msp.group(1))
            mfl = re.search(r"Fill Count:\s*(\d+)", ln)
            if mfl:
                cur["fill_count"] = int(mfl.group(1))
            mdw = re.search(r"Max dispatch width:\s*(\d+)", ln)
            if mdw:
                cur["dispatch_width"] = int(mdw.group(1))
    return {"us": us_val, "gflops": gflops_val, "pipelines": pipelines}


def _parse_vram_telemetry(raw_out: str, before_mib: int) -> Tuple[int, int, int]:
    """Fail-closed parser for live nvidia-smi peak telemetry: returns (samples, peak_mib, delta_mib)."""
    m_cnt = re.search(r"__VRAM_SAMPLES__=(\d+)", raw_out)
    m_pk = re.search(r"__VRAM_PEAK_MIB__=(\d+)", raw_out)
    if not m_cnt or not m_pk:
        return 0, 0, -1
    samples = int(m_cnt.group(1))
    peak = int(m_pk.group(1))
    if samples <= 0 or peak <= 0:
        return 0, 0, -1
    return samples, peak, max(0, peak - before_mib)


def _suite_vram_ok(suite: Dict[str, Any], max_vram_mib: float = MAX_RTX2060_VRAM_MIB) -> bool:
    """Require valid live nvidia-smi samples and strict < max_vram_mib transient delta."""
    return (
        int(suite.get("vram_samples", 0)) > 0
        and int(suite.get("vram_peak_mib", 0)) > 0
        and 0 <= int(suite.get("vram_peak_delta_mib", -1)) < max_vram_mib
    )


def _nvidia_env(bin_dir: str, prof_filter: str = "", disable_coopmat2: bool = True) -> str:
    # With NVIDIA-only ICD selected via VK_DRIVER_FILES, RTX 2060 is device index 0 inside ggml-vulkan.
    # GGML_VK_DISABLE_COOPMAT2=1 ensures apples-to-apples KHR_coopmat (cm1) execution across stock and patched binaries.
    icd = "/usr/share/vulkan/icd.d/nvidia_icd.json"
    env = (
        f"VK_DRIVER_FILES={icd} VK_ICD_FILENAMES={icd} "
        f"GGML_VK_VISIBLE_DEVICES=0 LD_LIBRARY_PATH={bin_dir}"
    )
    if disable_coopmat2:
        env += " GGML_VK_DISABLE_COOPMAT2=1"
    if prof_filter:
        env += f" SANDRUNE_PROF=1 SANDRUNE_PROF_FILTER={prof_filter}"
    return env


def _intel_env(bin_dir: str, prof_filter: str = "") -> str:
    icd = "/usr/share/vulkan/icd.d/intel_icd.json"
    env = (
        f"VK_DRIVER_FILES={icd} VK_ICD_FILENAMES={icd} "
        f"GGML_VK_VISIBLE_DEVICES=0 LD_LIBRARY_PATH={bin_dir}"
    )
    if prof_filter:
        env += f" SANDRUNE_PROF=1 SANDRUNE_PROF_FILTER={prof_filter}"
    return env


def _is_gpu_conflict_error(exc: Exception) -> bool:
    msg = str(exc)
    return ("Unexpected compute apps" in msg) or ("Conflicting GPU benchmark" in msg)


def _wait_until_gpu_idle(
    host: str,
    gpu_index: int = 1,
    max_vram_mib: Optional[float] = None,
    max_wait_s: int = 300,
) -> Dict[str, Any]:
    """Wait politely when another fleet workload is actively using target GPU; fail closed on memory/SSH errors."""
    deadline = time.monotonic() + max_wait_s
    while True:
        try:
            return check_remote_safety(host=host, gpu_index=gpu_index, max_vram_mib=max_vram_mib)
        except RuntimeError as exc:
            if not _is_gpu_conflict_error(exc) or time.monotonic() >= deadline:
                raise
            time.sleep(5.0)


def _run_abba_yielding(
    ga: KernelGenome,
    ema: Any,
    gb: KernelGenome,
    emb: Any,
    m: int,
    n: int,
    k: int,
    host: str,
    gpu_index: int = 1,
    iters: int = 10,
    rounds: int = 6,
    max_attempts: int = 6,
) -> Any:
    """Run run_remote_abba while politely yielding to active fleet benchmarks between attempts."""
    vram_cap = MAX_RTX2060_VRAM_MIB if gpu_index == 1 else MAX_INTEL_UMA_MIB
    for attempt in range(max_attempts):
        _wait_until_gpu_idle(host=host, gpu_index=gpu_index, max_vram_mib=vram_cap)
        try:
            return run_remote_abba(ga, ema, gb, emb, m, n, k, host=host, gpu_index=gpu_index, max_vram_mib=vram_cap, iters=iters, rounds=rounds)
        except RuntimeError as exc:
            if not _is_gpu_conflict_error(exc) or attempt + 1 >= max_attempts:
                raise
            _wait_until_gpu_idle(host=host, gpu_index=gpu_index, max_vram_mib=vram_cap)
    raise RuntimeError("Exhausted _run_abba_yielding attempts")


def run_kill_gate_verification(
    patch_path: Path = DEFAULT_PATCH_PATH,
    receipt_path: Path = DEFAULT_RECEIPT_PATH,
    archive_path: Path = DEFAULT_ARCHIVE_PATH,
    host: Optional[str] = None,
    skip_build: bool = False,
) -> Dict[str, Any]:
    """Run real test-backend-ops correctness + interleaved ABBA perf verification bound to exported winners."""
    host = host if host is not None else get_remote_host()
    assert_safe_target(host, 1)
    archive = ConstrainedMapElitesArchive.load(archive_path)
    winners = get_verified_turing_winners(archive, min_speedup_pct=5.0)
    if not winners:
        raise RuntimeError(f"No verified winners ready for Kill Gate in {archive_path}")

    p_sha = patch_sha256(patch_path)
    prov_sha = _build_provenance_sha256(patch_path)
    if skip_build:
        verify_cmd = (
            f"[ -x {REMOTE_VERIFY_ROOT}/build/bin/test-backend-ops ] && "
            f"[ -f {REMOTE_VERIFY_ROOT}/build_verified.sha256 ] && "
            f"cat {REMOTE_VERIFY_ROOT}/build_verified.sha256"
        )
        chk = _run_ssh(host, verify_cmd, check=True)
        remote_sha = chk.stdout.strip().splitlines()[0].strip() if chk.stdout.strip() else ""
        if remote_sha != prov_sha:
            raise RuntimeError(
                f"--skip-build verified provenance mismatch: remote={remote_sha!r} vs local={prov_sha!r}"
            )
    else:
        p_sha = _sync_and_build_remote(patch_path, host=host)

    patched_bin = f"{REMOTE_VERIFY_ROOT}/build/bin/test-backend-ops"
    patched_lib = f"{REMOTE_VERIFY_ROOT}/build/bin"
    stock_dir = get_stock_bin_dir()
    stock_bin = f"{stock_dir}/test-backend-ops"
    stock_lib = stock_dir

    # 1. Bounded (<150 MiB VRAM) test-backend-ops correctness suites on RTX 2060 (Vulkan0 under nvidia_icd.json).
    # Excludes single huge allocators: quant N=4096 (173 MiB), F16 N=2105344 (>385 MiB), and MUL_MAT_ID m=2880 / N=65536 (153-200 MiB).
    test_suites = [
        ("MUL_MAT", "type_a=(q4_K|q5_K|q8_0|q4_0),type_b=(f32|f16),m=[0-9]+,n=([1-9]|[1-9][0-9]|[1-5][0-9]{2}),k="),
        ("MUL_MAT", "type_a=f16,type_b=(f32|f16),m=[0-9]+,n=([1-9]|[1-9][0-9]|[1-5][0-9]{2}),k="),
        ("MUL_MAT_ID", "type_a=(q4_K|q5_K|q8_0|q4_0|f16),type_b=(f32|f16),.*,m=([1-9]|[1-9][0-9]|[1-9][0-9]{2}|1[0-9]{3}),n=([1-9]|[1-9][0-9]|[1-9][0-9]{2}|[1-4][0-9]{3}),k="),
    ]
    test_results: List[Dict[str, Any]] = []
    total_passed = 0
    total_failed = 0

    for op_name, param_re in test_suites:
        pre = _wait_until_gpu_idle(host=host, gpu_index=1, max_vram_mib=MAX_RTX2060_VRAM_MIB)
        inner_cmd = (
            f"{_nvidia_env(patched_lib)} {patched_bin} test -b Vulkan0 -o {op_name} "
            f"-p {shlex.quote(param_re)}"
        )
        script = (
            "monf=$(mktemp /tmp/vram_mon_XXXXXX); "
            "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 50 > \"$monf\" 2>/dev/null & "
            "mon=$!; "
            f"{inner_cmd}; rc=$?; "
            "kill $mon 2>/dev/null; wait $mon 2>/dev/null || true; "
            "samples=$(grep -cE '^[0-9]+$' \"$monf\" || true); "
            "samples=${samples:-0}; "
            "if [ \"$samples\" -gt 0 ]; then peak=$(awk 'BEGIN{m=0} /^[0-9]+$/{if($1>m)m=$1} END{print m}' \"$monf\"); else peak=0; fi; "
            "rm -f \"$monf\"; "
            "echo \"__VRAM_SAMPLES__=$samples\"; "
            "echo \"__VRAM_PEAK_MIB__=$peak\"; "
            "exit $rc"
        )
        res = _run_ssh(host, "bash -c " + shlex.quote(script), check=False)
        post = _wait_until_gpu_idle(host=host, gpu_index=1, max_vram_mib=MAX_RTX2060_VRAM_MIB)
        raw_out = res.stdout + "\n" + res.stderr
        vram_samples, vram_peak, vram_delta = _parse_vram_telemetry(raw_out, int(pre["vram_used_mib"]))
        cleaned_lines = [
            ln for ln in res.stdout.splitlines()
            if not ln.startswith("__VRAM_PEAK_MIB__=") and not ln.startswith("__VRAM_SAMPLES__=")
        ]
        passed_n, failed_n = _parse_test_counts(raw_out)
        total_passed += passed_n
        total_failed += failed_n + (1 if res.returncode != 0 and failed_n == 0 else 0)
        test_results.append({
            "op": op_name,
            "param_filter": param_re,
            "returncode": res.returncode,
            "passed": passed_n,
            "failed": failed_n,
            "vram_samples": vram_samples,
            "vram_used_before_mib": pre["vram_used_mib"],
            "vram_peak_mib": vram_peak,
            "vram_peak_delta_mib": vram_delta,
            "vram_used_after_mib": post["vram_used_mib"],
            "tail": (cleaned_lines[-8:] if cleaned_lines else res.stderr.splitlines()[-8:]),
        })

    # 2. Real interleaved A-B-B-A perf comparisons bound directly to the exported winner regimes
    perf_by_regime: Dict[str, Dict[str, Any]] = {}
    for slot, (winner_g, vk_spd, rnd_spd, rkey) in winners.items():
        m, n, k = 4096, (512 if slot == "mm_l" else (64 if slot == "mm_m" else (32 if slot == "mm_n32" else (16 if slot == "mm_n16" else (4 if slot == "mv_q4k_n4" else 1))))), 14336
        ta = winner_g.quant_type
        est_mib = estimate_vram_mib(winner_g.op, ta, m, n, k)
        if est_mib >= MAX_RTX2060_VRAM_MIB:
            raise RuntimeError(f"Winner {rkey} exceeds VRAM guard: {est_mib:.1f} MiB")

        p_regex = f"type_a={ta},type_b=f32,m={m},n={n},k={k}"
        sa: List[float] = []
        sb: List[float] = []
        prof_a: List[Dict[str, Any]] = []
        prof_b: List[Dict[str, Any]] = []

        for r in range(3):
            _wait_until_gpu_idle(host=host, gpu_index=1, max_vram_mib=MAX_RTX2060_VRAM_MIB)
            pf_arg = ("matmul" if winner_g.op.startswith("mul_mm") else "mul_mat") if r == 0 else ""
            ra1 = _run_ssh(host, f"{_nvidia_env(stock_lib, pf_arg)} {stock_bin} perf -b Vulkan0 -o MUL_MAT -p {p_regex}")
            rb1 = _run_ssh(host, f"{_nvidia_env(patched_lib, pf_arg)} {patched_bin} perf -b Vulkan0 -o MUL_MAT -p {p_regex}")
            rb2 = _run_ssh(host, f"{_nvidia_env(patched_lib)} {patched_bin} perf -b Vulkan0 -o MUL_MAT -p {p_regex}")
            ra2 = _run_ssh(host, f"{_nvidia_env(stock_lib)} {stock_bin} perf -b Vulkan0 -o MUL_MAT -p {p_regex}")
            pa1 = _parse_perf_and_prof(ra1.stdout + "\n" + ra1.stderr)
            pb1 = _parse_perf_and_prof(rb1.stdout + "\n" + rb1.stderr)
            pb2 = _parse_perf_and_prof(rb2.stdout + "\n" + rb2.stderr)
            pa2 = _parse_perf_and_prof(ra2.stdout + "\n" + ra2.stderr)
            if r == 0:
                prof_a = pa1["pipelines"]
                prof_b = pb1["pipelines"]
            if pa1["us"] > 0 and pa2["us"] > 0:
                sa.append(0.5 * (pa1["us"] + pa2["us"]))
            if pb1["us"] > 0 and pb2["us"] > 0:
                sb.append(0.5 * (pb1["us"] + pb2["us"]))

        med_a = sorted(sa)[len(sa) // 2] if sa else 0.0
        med_b = sorted(sb)[len(sb) // 2] if sb else 0.0
        e2e_spd = ((med_a - med_b) / med_b * 100.0) if (med_a > 0 and med_b > 0) else 0.0
        flops = 2.0 * m * n * k
        max_stack_b = max((int(p.get("stack_bytes", 0)) for p in prof_b), default=0)
        cm1_exercised = True if not winner_g.op.startswith("mul_mm") else not any("stream_k" in str(p.get("pipeline", "")) for p in prof_b)

        # Revalidate the ACTUAL exported production specialization against baseline AND Random Search controls (raw & lowered).
        prof_dev = get_device_profile("nvidia_turing")
        exported_g = exported_production_genome(winner_g)
        base_g = baseline_genome(prof_dev, winner_g.op, ta, m, n, k)
        em_base = emit_and_compile(base_g, prof_dev)
        em_exp = emit_and_compile(exported_g, prof_dev)
        if not em_base.spirv_valid or not em_exp.spirv_valid:
            raise RuntimeError(f"Exported/baseline SPIR-V compile invalid for {rkey}")
        exp_vs_base = _run_abba_yielding(base_g, em_base, exported_g, em_exp, m, n, k, host=host, gpu_index=1, iters=10, rounds=6)

        rnd_raw_dict = (archive.abba_receipts.get(rkey, {}).get("random_search_control") or {}).get("best_genome")
        if not rnd_raw_dict:
            raise RuntimeError(f"Missing random_search_control.best_genome for {rkey}")
        rnd_raw_g = KernelGenome.from_dict(rnd_raw_dict)
        rnd_prod_g = exported_production_genome(rnd_raw_g)
        em_rnd_raw = emit_and_compile(rnd_raw_g, prof_dev)
        em_rnd_prod = emit_and_compile(rnd_prod_g, prof_dev)
        if not em_rnd_raw.spirv_valid or not em_rnd_prod.spirv_valid:
            raise RuntimeError(f"Random control SPIR-V compile invalid for {rkey}")
        exp_vs_rnd_raw = _run_abba_yielding(rnd_raw_g, em_rnd_raw, exported_g, em_exp, m, n, k, host=host, gpu_index=1, iters=10, rounds=6)
        exp_vs_rnd_prod = _run_abba_yielding(rnd_prod_g, em_rnd_prod, exported_g, em_exp, m, n, k, host=host, gpu_index=1, iters=10, rounds=6)

        exported_prof_matches_runner = (
            len(prof_b) > 0
            and exp_vs_base.b_reg_count == prof_b[0]["reg_count"]
            and exp_vs_base.b_shmem_bytes == prof_b[0]["shmem_bytes"]
        )

        all_ok = (
            e2e_spd >= 5.0
            and vk_spd >= 5.0
            and vk_spd > rnd_spd
            and exp_vs_base.ok
            and exp_vs_base.a_parity_ok
            and exp_vs_base.b_parity_ok
            and exp_vs_base.ab_parity_ok
            and exp_vs_base.speedup_pct >= 5.0
            and exp_vs_base.speedup_pct > rnd_spd
            and exp_vs_base.vram_peak_mib < MAX_RTX2060_VRAM_MIB
            and exp_vs_rnd_raw.ok
            and exp_vs_rnd_raw.a_parity_ok
            and exp_vs_rnd_raw.b_parity_ok
            and exp_vs_rnd_raw.ab_parity_ok
            and exp_vs_rnd_raw.speedup_pct > 0.0
            and exp_vs_rnd_raw.ci95_low_pct > 0.0
            and exp_vs_rnd_prod.ok
            and exp_vs_rnd_prod.a_parity_ok
            and exp_vs_rnd_prod.b_parity_ok
            and exp_vs_rnd_prod.ab_parity_ok
            and (
                exported_g.genome_id() == rnd_prod_g.genome_id()
                or (exp_vs_rnd_prod.speedup_pct > 0.0 and exp_vs_rnd_prod.ci95_low_pct > 0.0)
            )
            and len(prof_b) > 0
            and max_stack_b == 0
            and cm1_exercised
            and exported_prof_matches_runner
        )
        perf_by_regime[rkey] = {
            "slot": slot,
            "regime": rkey,
            "archive_winner_genome_id": winner_g.genome_id(),
            "exported_genome_id": exported_g.genome_id(),
            "exported_genome": exported_g.to_dict(),
            "shape": f"{ta} {m}x{n}x{k}",
            "est_vram_mib": round(est_mib, 1),
            "archive_winner_vk_runner_abba_speedup_pct": round(vk_spd, 2),
            "random_search_abba_speedup_pct": round(rnd_spd, 2),
            "exported_vs_baseline_vk_runner_abba": asdict(exp_vs_base),
            "random_raw_genome_id": rnd_raw_g.genome_id(),
            "exported_vs_random_raw_abba": asdict(exp_vs_rnd_raw),
            "random_prod_genome_id": rnd_prod_g.genome_id(),
            "exported_vs_random_prod_abba": asdict(exp_vs_rnd_prod),
            "exported_prof_matches_runner": exported_prof_matches_runner,
            "stock_us": round(med_a, 2),
            "patched_us": round(med_b, 2),
            "stock_gflops": round(flops / (med_a * 1e3), 1) if med_a > 0 else 0.0,
            "patched_gflops": round(flops / (med_b * 1e3), 1) if med_b > 0 else 0.0,
            "e2e_abba_speedup_pct": round(e2e_spd, 2),
            "samples_stock_us": sa,
            "samples_patched_us": sb,
            "stock_prof": prof_a,
            "patched_prof": prof_b,
            "cm1_exercised": cm1_exercised,
            "all_gates_passed": all_ok,
        }

    # 3. Sibling narrow-N generalization check for mm_n32 across real tests/test-backend-ops.cpp shapes (17 <= n <= 32)
    sibling_results: List[Dict[str, Any]] = []
    if "mm_n32" in winners:
        sibling_shapes = [
            ("q4_K", 4096, 17, 14336),
            ("q4_K", 4096, 24, 14336),
            ("q4_K", 14336, 24, 4096),
            ("q4_K", 14336, 32, 4096),
        ]
        for ta, m, n, k in sibling_shapes:
            est_mib = estimate_vram_mib("mul_mm_cm1", ta, m, n, k)
            if est_mib >= MAX_RTX2060_VRAM_MIB:
                raise RuntimeError(f"Sibling {ta} {m}x{n}x{k} exceeds VRAM guard: {est_mib:.1f} MiB")
            p_regex = f"type_a={ta},type_b=f32,m={m},n={n},k={k}"
            sa_sib: List[float] = []
            sb_sib: List[float] = []
            prof_a_sib: List[Dict[str, Any]] = []
            prof_b_sib: List[Dict[str, Any]] = []
            for r in range(3):
                _wait_until_gpu_idle(host=host, gpu_index=1, max_vram_mib=MAX_RTX2060_VRAM_MIB)
                pf_arg = "matmul" if r == 0 else ""
                ra1 = _run_ssh(host, f"{_nvidia_env(stock_lib, pf_arg)} {stock_bin} perf -b Vulkan0 -o MUL_MAT -p {p_regex}")
                rb1 = _run_ssh(host, f"{_nvidia_env(patched_lib, pf_arg)} {patched_bin} perf -b Vulkan0 -o MUL_MAT -p {p_regex}")
                rb2 = _run_ssh(host, f"{_nvidia_env(patched_lib)} {patched_bin} perf -b Vulkan0 -o MUL_MAT -p {p_regex}")
                ra2 = _run_ssh(host, f"{_nvidia_env(stock_lib)} {stock_bin} perf -b Vulkan0 -o MUL_MAT -p {p_regex}")
                pa1 = _parse_perf_and_prof(ra1.stdout + "\n" + ra1.stderr)
                pb1 = _parse_perf_and_prof(rb1.stdout + "\n" + rb1.stderr)
                pb2 = _parse_perf_and_prof(rb2.stdout + "\n" + rb2.stderr)
                pa2 = _parse_perf_and_prof(ra2.stdout + "\n" + ra2.stderr)
                if r == 0:
                    prof_a_sib = pa1["pipelines"]
                    prof_b_sib = pb1["pipelines"]
                if pa1["us"] > 0 and pa2["us"] > 0:
                    sa_sib.append(0.5 * (pa1["us"] + pa2["us"]))
                if pb1["us"] > 0 and pb2["us"] > 0:
                    sb_sib.append(0.5 * (pb1["us"] + pb2["us"]))
            med_a_s = sorted(sa_sib)[len(sa_sib) // 2] if sa_sib else 0.0
            med_b_s = sorted(sb_sib)[len(sb_sib) // 2] if sb_sib else 0.0
            sib_spd = ((med_a_s - med_b_s) / med_b_s * 100.0) if (med_a_s > 0 and med_b_s > 0) else 0.0
            flops_s = 2.0 * m * n * k
            max_stack_s = max((int(p.get("stack_bytes", 0)) for p in prof_b_sib), default=0)
            cm1_ok_s = not any("stream_k" in str(p.get("pipeline", "")) for p in prof_b_sib)
            no_reg_ok = (len(sa_sib) > 0 and len(sb_sib) > 0 and len(prof_b_sib) > 0 and max_stack_s == 0 and cm1_ok_s and sib_spd >= -1.0)
            sibling_results.append({
                "shape": f"{ta} {m}x{n}x{k}",
                "est_vram_mib": round(est_mib, 1),
                "stock_us": round(med_a_s, 2),
                "patched_us": round(med_b_s, 2),
                "stock_gflops": round(flops_s / (med_a_s * 1e3), 1) if med_a_s > 0 else 0.0,
                "patched_gflops": round(flops_s / (med_b_s * 1e3), 1) if med_b_s > 0 else 0.0,
                "e2e_abba_speedup_pct": round(sib_spd, 2),
                "samples_stock_us": sa_sib,
                "samples_patched_us": sb_sib,
                "stock_prof": prof_a_sib,
                "patched_prof": prof_b_sib,
                "cm1_exercised": cm1_ok_s,
                "no_regression_ok": no_reg_ok,
            })

    # 4. Informational NV_coopmat2 (cm2) reference measurement on q4_K 4096x32x14336
    cm2_ref: Optional[Dict[str, Any]] = None
    if "mm_n32" in winners:
        _wait_until_gpu_idle(host=host, gpu_index=1, max_vram_mib=MAX_RTX2060_VRAM_MIB)
        rcm2 = _run_ssh(
            host,
            f"{_nvidia_env(patched_lib, 'matmul', disable_coopmat2=False)} {patched_bin} perf -b Vulkan0 -o MUL_MAT -p type_a=q4_K,type_b=f32,m=4096,n=32,k=14336",
            check=False,
        )
        if rcm2.returncode == 0:
            pcm2 = _parse_perf_and_prof(rcm2.stdout + "\n" + rcm2.stderr)
            flops_ref = 2.0 * 4096 * 32 * 14336
            cm2_ref = {
                "shape": "q4_K 4096x32x14336",
                "us": round(pcm2["us"], 2),
                "gflops": round(flops_ref / (pcm2["us"] * 1e3), 1) if pcm2["us"] > 0 else 0.0,
                "prof": pcm2["pipelines"],
            }

    kill_gate_passed = (
        total_failed == 0
        and total_passed > 0
        and all(_suite_vram_ok(s, MAX_RTX2060_VRAM_MIB) for s in test_results)
        and len(perf_by_regime) > 0
        and all(v["all_gates_passed"] for v in perf_by_regime.values())
        and (not sibling_results or all(s["no_regression_ok"] for s in sibling_results))
    )

    receipt = {
        "patch_path": str(patch_path),
        "patch_sha256": p_sha,
        "coopmat2_disabled_for_cm1_parity": True,
        "test_backend_ops_correctness": {
            "total_passed": total_passed,
            "total_failed": total_failed,
            "suites": test_results,
        },
        "test_backend_ops_perf_abba": list(perf_by_regime.values()),
        "sibling_generalization_abba": sibling_results,
        "nv_coopmat2_reference": cm2_ref,
        "kill_gate_passed": kill_gate_passed,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def run_intel_kill_gate_verification(
    patch_path: Path = DEFAULT_INTEL_PATCH_PATH,
    receipt_path: Path = DEFAULT_INTEL_RECEIPT_PATH,
    archive_path: Path = DEFAULT_ARCHIVE_PATH,
    host: Optional[str] = None,
    skip_build: bool = False,
) -> Dict[str, Any]:
    """Run real test-backend-ops correctness + interleaved ABBA + spill elimination Kill Gate on Intel UHD Gen9 Vulkan0."""
    host = host if host is not None else get_remote_host()
    assert_safe_target(host, 0)
    archive = ConstrainedMapElitesArchive.load(archive_path)
    winners = get_verified_intel_gen9_winners(archive, min_speedup_pct=5.0)
    if not winners:
        raise RuntimeError(f"No verified Intel UHD Gen9 winners ready for Kill Gate in {archive_path}")

    p_sha = patch_sha256(patch_path)
    prov_sha = _build_provenance_sha256(patch_path)
    if skip_build:
        verify_cmd = (
            f"[ -x {REMOTE_INTEL_VERIFY_ROOT}/build/bin/test-backend-ops ] && "
            f"[ -f {REMOTE_INTEL_VERIFY_ROOT}/build_verified.sha256 ] && "
            f"cat {REMOTE_INTEL_VERIFY_ROOT}/build_verified.sha256"
        )
        chk = _run_ssh(host, verify_cmd, check=True)
        remote_sha = chk.stdout.strip().splitlines()[0].strip() if chk.stdout.strip() else ""
        if remote_sha != prov_sha:
            raise RuntimeError(
                f"--skip-build verified provenance mismatch: remote={remote_sha!r} vs local={prov_sha!r}"
            )
    else:
        p_sha = _sync_and_build_remote(patch_path, host=host, verify_root=REMOTE_INTEL_VERIFY_ROOT)

    patched_bin = f"{REMOTE_INTEL_VERIFY_ROOT}/build/bin/test-backend-ops"
    patched_lib = f"{REMOTE_INTEL_VERIFY_ROOT}/build/bin"
    stock_dir = get_stock_bin_dir()
    stock_bin = f"{stock_dir}/test-backend-ops"
    stock_lib = stock_dir

    # 1. Real test-backend-ops correctness on Vulkan0 across target quants, F16, and F32 (excludes N=2105344)
    test_suites = [
        ("MUL_MAT", "type_a=(q4_K|q5_K|q8_0|q4_0|q2_K|q3_K|q6_K|iq4_xs|f16|f32),type_b=(f32|f16),m=[0-9]+,n=([1-9]|[1-9][0-9]{1,3}|[1-6][0-9]{4}),k="),
        ("MUL_MAT_ID", "type_a=(q4_K|q8_0|iq4_xs|f16|f32),type_b=(f32|f16)"),
    ]
    test_results: List[Dict[str, Any]] = []
    total_passed = 0
    total_failed = 0

    for op_name, param_re in test_suites:
        pre = _wait_until_gpu_idle(host=host, gpu_index=0, max_vram_mib=MAX_INTEL_UMA_MIB)
        inner_cmd = (
            f"{_intel_env(patched_lib)} {patched_bin} test -b Vulkan0 -o {op_name} "
            f"-p {shlex.quote(param_re)}"
        )
        res = _run_ssh(host, inner_cmd, check=False)
        post = _wait_until_gpu_idle(host=host, gpu_index=0, max_vram_mib=MAX_INTEL_UMA_MIB)
        raw_out = res.stdout + "\n" + res.stderr
        passed_n, failed_n = _parse_test_counts(raw_out)
        total_passed += passed_n
        total_failed += failed_n + (1 if res.returncode != 0 and failed_n == 0 else 0)
        test_results.append({
            "op": op_name,
            "param_filter": param_re,
            "returncode": res.returncode,
            "passed": passed_n,
            "failed": failed_n,
            "ram_avail_before_mib": pre["ram_avail_mib"],
            "ram_avail_after_mib": post["ram_avail_mib"],
            "ram_guard_ok": (pre["ram_avail_mib"] >= MIN_INTEL_HOST_AVAIL_MIB and post["ram_avail_mib"] >= MIN_INTEL_HOST_AVAIL_MIB),
            "tail": (res.stdout.splitlines()[-8:] if res.stdout.splitlines() else res.stderr.splitlines()[-8:]),
        })

    # 2. Real interleaved A-B-B-A perf comparisons bound directly to exported Intel Gen9 winners.
    # tuple: (evo_m, evo_n, evo_k, e2e_m, e2e_n, e2e_k, vk_iters)
    # test-backend-ops registers 4096x512x14336 (all_types) and 4096x32x14336 (q4_K),
    # exercising the exact evolved m_warptile / m_warptile_mmq / s_warptile_mmq tiles.
    slot_dims = {
        "mm_m_q4k": (4096, 64, 4096, 4096, 512, 14336, 3),
        "mm_s_q4k": (4096, 32, 4096, 4096, 32, 14336, 4),
        "mm_m_f16": (4096, 64, 4096, 4096, 512, 14336, 3),
    }
    prof_dev = get_device_profile("intel_uhd_gen9")
    perf_by_regime: Dict[str, Dict[str, Any]] = {}
    for slot, (winner_g, vk_spd, rnd_spd, rkey) in winners.items():
        evo_m, evo_n, evo_k, e2e_m, e2e_n, e2e_k, vk_iters = slot_dims[slot]
        ta = winner_g.quant_type
        p_regex = f"type_a={ta},type_b=f32,m={e2e_m},n={e2e_n},k={e2e_k}"
        sa: List[float] = []
        sb: List[float] = []
        prof_a: List[Dict[str, Any]] = []
        prof_b: List[Dict[str, Any]] = []

        for r in range(3):
            _wait_until_gpu_idle(host=host, gpu_index=0, max_vram_mib=MAX_INTEL_UMA_MIB)
            pf_arg = "matmul" if r == 0 else ""
            ra1 = _run_ssh(host, f"{_intel_env(stock_lib, pf_arg)} {stock_bin} perf -b Vulkan0 -o MUL_MAT -p {p_regex}")
            rb1 = _run_ssh(host, f"{_intel_env(patched_lib, pf_arg)} {patched_bin} perf -b Vulkan0 -o MUL_MAT -p {p_regex}")
            rb2 = _run_ssh(host, f"{_intel_env(patched_lib)} {patched_bin} perf -b Vulkan0 -o MUL_MAT -p {p_regex}")
            ra2 = _run_ssh(host, f"{_intel_env(stock_lib)} {stock_bin} perf -b Vulkan0 -o MUL_MAT -p {p_regex}")
            pa1 = _parse_perf_and_prof(ra1.stdout + "\n" + ra1.stderr)
            pb1 = _parse_perf_and_prof(rb1.stdout + "\n" + rb1.stderr)
            pb2 = _parse_perf_and_prof(rb2.stdout + "\n" + rb2.stderr)
            pa2 = _parse_perf_and_prof(ra2.stdout + "\n" + ra2.stderr)
            if r == 0:
                prof_a = pa1["pipelines"]
                prof_b = pb1["pipelines"]
            if pa1["us"] > 0 and pa2["us"] > 0:
                sa.append(0.5 * (pa1["us"] + pa2["us"]))
            if pb1["us"] > 0 and pb2["us"] > 0:
                sb.append(0.5 * (pb1["us"] + pb2["us"]))

        med_a = sorted(sa)[len(sa) // 2] if sa else 0.0
        med_b = sorted(sb)[len(sb) // 2] if sb else 0.0
        e2e_spd = ((med_a - med_b) / med_b * 100.0) if (med_a > 0 and med_b > 0) else 0.0
        flops = 2.0 * e2e_m * e2e_n * e2e_k
        max_stack_b = max((int(p.get("stack_bytes", 0)) for p in prof_b), default=0)
        max_spill_b = max((int(p.get("spill_count", 0)) for p in prof_b), default=0)
        max_regs_b = max((int(p.get("reg_count", 0)) for p in prof_b), default=0)
        simd_b = max((int(p.get("dispatch_width", 0)) for p in prof_b), default=0)

        exported_g = exported_production_genome(winner_g)
        base_g = baseline_genome(prof_dev, winner_g.op, ta, evo_m, evo_n, evo_k)
        em_base = emit_and_compile(base_g, prof_dev)
        em_exp = emit_and_compile(exported_g, prof_dev)
        if not em_base.spirv_valid or not em_exp.spirv_valid:
            raise RuntimeError(f"Exported/baseline SPIR-V compile invalid for {rkey}")
        exp_vs_base = _run_abba_yielding(base_g, em_base, exported_g, em_exp, evo_m, evo_n, evo_k, host=host, gpu_index=0, iters=vk_iters, rounds=6)

        rnd_raw_dict = (archive.abba_receipts.get(rkey, {}).get("random_search_control") or {}).get("best_genome")
        if not rnd_raw_dict:
            raise RuntimeError(f"Missing random_search_control.best_genome for {rkey}")
        rnd_raw_g = KernelGenome.from_dict(rnd_raw_dict)
        rnd_prod_g = exported_production_genome(rnd_raw_g)
        em_rnd_raw = emit_and_compile(rnd_raw_g, prof_dev)
        em_rnd_prod = emit_and_compile(rnd_prod_g, prof_dev)
        if not em_rnd_raw.spirv_valid or not em_rnd_prod.spirv_valid:
            raise RuntimeError(f"Random control SPIR-V compile invalid for {rkey}")
        exp_vs_rnd_raw = _run_abba_yielding(rnd_raw_g, em_rnd_raw, exported_g, em_exp, evo_m, evo_n, evo_k, host=host, gpu_index=0, iters=vk_iters, rounds=6)
        exp_vs_rnd_prod = _run_abba_yielding(rnd_prod_g, em_rnd_prod, exported_g, em_exp, evo_m, evo_n, evo_k, host=host, gpu_index=0, iters=vk_iters, rounds=6)

        primary_b = next(
            (p for p in prof_b if "split_k" not in str(p.get("pipeline", ""))),
            prof_b[0] if prof_b else None,
        )
        exported_prof_matches_runner = (
            primary_b is not None
            and exp_vs_base.b_reg_count == primary_b["reg_count"]
            and exp_vs_base.b_shmem_bytes == primary_b["shmem_bytes"]
        )

        rnd_prod_ok = (
            exported_g.genome_id() == rnd_prod_g.genome_id()
            or (
                exp_vs_rnd_prod.ci95_high_pct >= 0.0
                if exported_g.genome_id() == winner_g.genome_id()
                else (exp_vs_rnd_prod.speedup_pct > 0.0 and exp_vs_rnd_prod.ci95_low_pct > 0.0)
            )
        )

        all_ok = (
            e2e_spd >= 5.0
            and vk_spd >= 5.0
            and vk_spd > rnd_spd
            and exp_vs_base.ok
            and exp_vs_base.a_parity_ok
            and exp_vs_base.b_parity_ok
            and exp_vs_base.ab_parity_ok
            and exp_vs_base.speedup_pct >= 5.0
            and exp_vs_base.speedup_pct > rnd_spd
            and exp_vs_rnd_raw.ok
            and exp_vs_rnd_raw.a_parity_ok
            and exp_vs_rnd_raw.b_parity_ok
            and exp_vs_rnd_raw.ab_parity_ok
            and exp_vs_rnd_raw.speedup_pct > 0.0
            and exp_vs_rnd_raw.ci95_low_pct > 0.0
            and exp_vs_rnd_prod.ok
            and exp_vs_rnd_prod.a_parity_ok
            and exp_vs_rnd_prod.b_parity_ok
            and exp_vs_rnd_prod.ab_parity_ok
            and rnd_prod_ok
            and len(prof_b) > 0
            and max_stack_b == 0
            and max_spill_b == 0
            and 0 < max_regs_b <= 128
            and simd_b >= 16
            and exported_prof_matches_runner
        )
        perf_by_regime[rkey] = {
            "slot": slot,
            "regime": rkey,
            "archive_winner_genome_id": winner_g.genome_id(),
            "exported_genome_id": exported_g.genome_id(),
            "exported_genome": exported_g.to_dict(),
            "evo_shape": f"{ta} {evo_m}x{evo_n}x{evo_k}",
            "e2e_shape": f"{ta} {e2e_m}x{e2e_n}x{e2e_k}",
            "shape": f"{ta} {e2e_m}x{e2e_n}x{e2e_k}",
            "archive_winner_vk_runner_abba_speedup_pct": round(vk_spd, 2),
            "random_search_abba_speedup_pct": round(rnd_spd, 2),
            "exported_vs_baseline_vk_runner_abba": asdict(exp_vs_base),
            "random_raw_genome_id": rnd_raw_g.genome_id(),
            "exported_vs_random_raw_abba": asdict(exp_vs_rnd_raw),
            "random_prod_genome_id": rnd_prod_g.genome_id(),
            "exported_vs_random_prod_abba": asdict(exp_vs_rnd_prod),
            "exported_prof_matches_runner": exported_prof_matches_runner,
            "stock_us": round(med_a, 2),
            "patched_us": round(med_b, 2),
            "stock_gflops": round(flops / (med_a * 1e3), 1) if med_a > 0 else 0.0,
            "patched_gflops": round(flops / (med_b * 1e3), 1) if med_b > 0 else 0.0,
            "e2e_abba_speedup_pct": round(e2e_spd, 2),
            "samples_stock_us": sa,
            "samples_patched_us": sb,
            "stock_prof": prof_a,
            "patched_prof": prof_b,
            "all_gates_passed": all_ok,
        }

    # 3. Full LLM & sibling shape generalization check on test-backend-ops
    sibling_shapes = [
        ("q8_0", 4096, 512, 14336),
        ("q4_0", 4096, 512, 14336),
        ("q5_K", 4096, 512, 14336),
        ("iq4_xs", 4096, 512, 14336),
        ("f32", 4096, 512, 14336),
        ("q4_K", 14336, 32, 4096),
        ("q4_K", 4096, 33, 14336),
    ]
    sibling_results: List[Dict[str, Any]] = []
    for ta, m, n, k in sibling_shapes:
        p_regex = f"type_a={ta},type_b=f32,m={m},n={n},k={k}"
        sa_sib: List[float] = []
        sb_sib: List[float] = []
        prof_a_sib: List[Dict[str, Any]] = []
        prof_b_sib: List[Dict[str, Any]] = []
        for r in range(2):
            _wait_until_gpu_idle(host=host, gpu_index=0, max_vram_mib=MAX_INTEL_UMA_MIB)
            pf_arg = "matmul" if r == 0 else ""
            ra1 = _run_ssh(host, f"{_intel_env(stock_lib, pf_arg)} {stock_bin} perf -b Vulkan0 -o MUL_MAT -p {p_regex}")
            rb1 = _run_ssh(host, f"{_intel_env(patched_lib, pf_arg)} {patched_bin} perf -b Vulkan0 -o MUL_MAT -p {p_regex}")
            rb2 = _run_ssh(host, f"{_intel_env(patched_lib)} {patched_bin} perf -b Vulkan0 -o MUL_MAT -p {p_regex}")
            ra2 = _run_ssh(host, f"{_intel_env(stock_lib)} {stock_bin} perf -b Vulkan0 -o MUL_MAT -p {p_regex}")
            pa1 = _parse_perf_and_prof(ra1.stdout + "\n" + ra1.stderr)
            pb1 = _parse_perf_and_prof(rb1.stdout + "\n" + rb1.stderr)
            pb2 = _parse_perf_and_prof(rb2.stdout + "\n" + rb2.stderr)
            pa2 = _parse_perf_and_prof(ra2.stdout + "\n" + ra2.stderr)
            if r == 0:
                prof_a_sib = pa1["pipelines"]
                prof_b_sib = pb1["pipelines"]
            if pa1["us"] > 0 and pa2["us"] > 0:
                sa_sib.append(0.5 * (pa1["us"] + pa2["us"]))
            if pb1["us"] > 0 and pb2["us"] > 0:
                sb_sib.append(0.5 * (pb1["us"] + pb2["us"]))
        med_a_s = sorted(sa_sib)[len(sa_sib) // 2] if sa_sib else 0.0
        med_b_s = sorted(sb_sib)[len(sb_sib) // 2] if sb_sib else 0.0
        sib_spd = ((med_a_s - med_b_s) / med_b_s * 100.0) if (med_a_s > 0 and med_b_s > 0) else 0.0
        flops_s = 2.0 * m * n * k
        max_stack_s = max((int(p.get("stack_bytes", 0)) for p in prof_b_sib), default=0)
        max_spill_s = max((int(p.get("spill_count", 0)) for p in prof_b_sib), default=0)
        no_reg_ok = (len(sa_sib) > 0 and len(sb_sib) > 0 and len(prof_b_sib) > 0 and max_stack_s == 0 and max_spill_s == 0 and sib_spd >= -1.0)
        sibling_results.append({
            "shape": f"{ta} {m}x{n}x{k}",
            "stock_us": round(med_a_s, 2),
            "patched_us": round(med_b_s, 2),
            "stock_gflops": round(flops_s / (med_a_s * 1e3), 1) if med_a_s > 0 else 0.0,
            "patched_gflops": round(flops_s / (med_b_s * 1e3), 1) if med_b_s > 0 else 0.0,
            "e2e_abba_speedup_pct": round(sib_spd, 2),
            "samples_stock_us": sa_sib,
            "samples_patched_us": sb_sib,
            "stock_prof": prof_a_sib,
            "patched_prof": prof_b_sib,
            "no_regression_ok": no_reg_ok,
        })

    kill_gate_passed = (
        total_failed == 0
        and total_passed > 0
        and all(s["ram_guard_ok"] and s["failed"] == 0 and s["returncode"] == 0 for s in test_results)
        and len(perf_by_regime) == len(slot_dims)
        and all(v["all_gates_passed"] for v in perf_by_regime.values())
        and all(s["no_regression_ok"] for s in sibling_results)
    )

    receipt = {
        "device_profile": "intel_uhd_gen9",
        "patch_path": str(patch_path),
        "patch_sha256": p_sha,
        "build_provenance_sha256": prov_sha,
        "test_backend_ops_correctness": {
            "total_passed": total_passed,
            "total_failed": total_failed,
            "suites": test_results,
        },
        "test_backend_ops_perf_abba": list(perf_by_regime.values()),
        "sibling_generalization_abba": sibling_results,
        "kill_gate_passed": kill_gate_passed,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt
