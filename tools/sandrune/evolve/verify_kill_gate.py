"""End-to-end Kill Gate verifier: applies localized patch in remote /tmp sandbox, builds test-backend-ops, runs real parity + ABBA perf."""
from __future__ import annotations

from dataclasses import asdict
import hashlib, json, os, re, shlex, subprocess, time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .device_profiles import get_device_profile
from .export_patch import (
    DEFAULT_INTEL_PATCH_PATH, DEFAULT_PATCH_PATH, exported_production_genome,
    get_verified_intel_gen9_winners, get_verified_turing_winners, patch_sha256,
)
from .glsl_emitter import emit_and_compile
from .hardware_eval import (
    MAX_INTEL_UMA_MIB, MAX_RTX2060_VRAM_MIB, MIN_INTEL_HOST_AVAIL_MIB,
    assert_safe_target, check_remote_safety, estimate_vram_mib, get_remote_host, run_remote_abba,
)
from .kernel_space import KernelGenome, baseline_genome
from .map_elites import DEFAULT_ARCHIVE_PATH, ConstrainedMapElitesArchive

REPO_ROOT = Path(__file__).resolve().parents[3]
REMOTE_VERIFY_ROOT, REMOTE_INTEL_VERIFY_ROOT, STOCK_BIN_DIR = "/tmp/sandrune-evolve-verify", "/tmp/sandrune-evolve-verify-intel", "/opt/sandrune/bin"
DEFAULT_RECEIPT_PATH = Path(__file__).resolve().parent / "receipts" / "kill_gate_receipt.json"
DEFAULT_INTEL_RECEIPT_PATH = Path(__file__).resolve().parent / "receipts" / "kill_gate_receipt_intel_uhd_gen9.json"
_PROF_STAT_PATTERNS = (
    ("reg_count", re.compile(r"(?:Register Count|GPRs|GRF count|Max live registers):\s*(\d+)")),
    ("shmem_bytes", re.compile(r"(?:Shared Memory Size|LDS Size|Workgroup Memory Size):\s*(\d+)")),
    ("stack_bytes", re.compile(r"(?:Stack Size|Scratch Memory Size|Scratch Size):\s*(\d+)")),
    ("spill_count", re.compile(r"(?:Spill Count|Spills|Spilled VGPRs):\s*(\d+)")),
    ("fill_count", re.compile(r"Fill Count:\s*(\d+)")),
    ("dispatch_width", re.compile(r"Max dispatch width:\s*(\d+)")),
)

def get_stock_bin_dir() -> str:
    return os.environ.get("SANDRUNE_STOCK_BIN_DIR", "/opt/sandrune/bin")

def _run_ssh(host: str, cmd: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(["ssh", "-o", "BatchMode=yes", host, cmd], text=True, capture_output=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"SSH command failed ({res.returncode}):\nCMD: {cmd}\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")
    return res

def _build_provenance_sha256(patch_path: Path, repo_root: Path = REPO_ROOT) -> str:
    h = hashlib.sha256()
    h.update(f"patch:{patch_sha256(patch_path)}\n".encode("utf-8"))
    vk_dir, test_ops = repo_root / "ggml" / "src" / "ggml-vulkan", repo_root / "tests" / "test-backend-ops.cpp"
    tracked = ([p for p in vk_dir.rglob("*") if p.is_file()] if vk_dir.is_dir() else []) + ([test_ops] if test_ops.is_file() else [])
    for p in sorted(tracked, key=lambda x: x.relative_to(repo_root).as_posix()):
        data = p.read_bytes()
        h.update(f"file:{p.relative_to(repo_root).as_posix()}:{len(data)}\n".encode("utf-8"))
        h.update(data)
    return h.hexdigest()

def _sync_and_build_remote(patch_path: Path, host: Optional[str] = None, verify_root: str = REMOTE_VERIFY_ROOT) -> str:
    host = host if host is not None else get_remote_host()
    assert_safe_target(host, 1)
    if not patch_path.is_file() or not patch_path.read_text(encoding="utf-8").strip():
        raise RuntimeError(f"Patch missing or empty: {patch_path}")
    sha, prov_sha = patch_sha256(patch_path), _build_provenance_sha256(patch_path)
    _run_ssh(host, f"rm -rf {verify_root}/repo {verify_root}/build_verified.sha256 && mkdir -p {verify_root}/repo {verify_root}/build")
    p_tar = subprocess.Popen(["tar", "-cf", "-", "--exclude=./.git", "--exclude=./build*", "--exclude=./tools/sandrune/evolve/archive", "--exclude=./tools/sandrune/evolve/receipts", "--exclude=__pycache__", "-C", str(REPO_ROOT), "."], stdout=subprocess.PIPE)
    p_ssh = subprocess.Popen(["ssh", "-o", "BatchMode=yes", host, f"tar -xf - -C {verify_root}/repo"], stdin=p_tar.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p_tar.stdout is None:
        raise RuntimeError("tar stdout pipe missing")
    p_tar.stdout.close()
    _out, err = p_ssh.communicate()
    if p_tar.wait() != 0 or p_ssh.returncode != 0:
        raise RuntimeError(f"Repo sync failed (tar={p_tar.returncode}, ssh={p_ssh.returncode}): {err}")
    remote_patch = f"{verify_root}/candidate.patch"
    subprocess.run(["scp", "-q", str(patch_path), f"{host}:{remote_patch}"], check=True, text=True, capture_output=True)
    _run_ssh(host, f"cd {verify_root}/repo && patch -p1 --batch --forward < {remote_patch}")
    build_script = (
        "set -e; export DEBIAN_FRONTEND=noninteractive; rm -rf /work/build/* /work/build/.[!.]* /work/build/..?* 2>/dev/null || true; "
        "apt-get update -qq && apt-get install -y -qq --no-install-recommends curl gpg ca-certificates >/dev/null; "
        "curl -fsSL https://packages.lunarg.com/lunarg-signing-key-pub.asc | gpg --dearmor -o /usr/share/keyrings/lunarg.gpg; "
        "echo 'deb [signed-by=/usr/share/keyrings/lunarg.gpg] https://packages.lunarg.com/vulkan noble main' > /etc/apt/sources.list.d/lunarg-vulkan-noble.list; "
        "apt-get update -qq && apt-get install -y -qq --no-install-recommends build-essential cmake ninja-build libvulkan-dev vulkan-headers spirv-headers shaderc glslang-tools pkg-config >/dev/null; "
        "cmake -B /work/build -S /work/repo -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_LLAMAFILE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF && "
        "grep -q GGML_VULKAN_INTEGER_DOT_GLSLC_SUPPORT /work/build/build.ninja && grep -q GGML_VULKAN_COOPMAT_GLSLC_SUPPORT /work/build/build.ninja && cmake --build /work/build --target test-backend-ops -j 4 && chmod -R a+rX /work/build"
    )
    _run_ssh(host, f"docker run --rm --cpus=4 -v {verify_root}:/work ubuntu:24.04 bash -lc {json.dumps(build_script)}")
    _run_ssh(host, f"printf '%s\\n' {shlex.quote(prov_sha)} > {verify_root}/build_verified.sha256")
    return sha

def _parse_test_counts(output: str) -> Tuple[int, int]:
    passed = failed = 0
    for ln in output.splitlines():
        if m := re.search(r"(\d+)\s*/\s*(\d+)\s+tests?\s+passed", ln, re.I):
            passed, failed = passed + int(m.group(1)), failed + max(0, int(m.group(2)) - int(m.group(1)))
        elif re.search(r"\bFAIL\b", ln) and "tests passed" not in ln:
            failed += 1
        elif re.search(r":\s*OK\b", ln):
            passed += 1
    return passed, failed

def _parse_perf_and_prof(output: str) -> Dict[str, Any]:
    us_val = gflops_val = 0.0
    for ln in output.splitlines():
        if m := re.search(r"([\d.]+)\s+us/run(?:\s*-\s*[\d.]+\s+\w+FLOP/run)?\s*-\s*([\d.]+)\s+(GFLOPS|TFLOPS)", ln, re.I):
            us_val, gflops_val = float(m.group(1)), float(m.group(2)) * (1000.0 if m.group(3).upper() == "TFLOPS" else 1.0)
            break
        if m2 := re.search(r"([\d.]+)\s+us/run", ln):
            us_val = float(m2.group(1))
            break
    pipelines: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    for ln in output.splitlines():
        if mp := re.search(r"ggml_vulkan:\s+pipeline stats for\s+(\S+):", ln):
            cur = {
                "pipeline": mp.group(1),
                "reg_count": None,
                "shmem_bytes": None,
                "stack_bytes": None,
                "spill_count": None,
                "fill_count": None,
                "dispatch_width": None,
                "observed_stats": [],
                "contradictory_stats": [],
            }
            pipelines.append(cur)
        elif cur is not None:
            for key, pat in _PROF_STAT_PATTERNS:
                if mm := pat.search(ln):
                    val = int(mm.group(1))
                    prev = cur[key]
                    if prev is not None and prev != val:
                        cur["contradictory_stats"].append(f"{key}:{prev}!={val}")
                        cur[key] = max(prev, val)
                    else:
                        cur[key] = val
                    if key not in cur["observed_stats"]:
                        cur["observed_stats"].append(key)
    return {"us": us_val, "gflops": gflops_val, "pipelines": pipelines}


def _prof_zero_spills_observed(pipelines: List[Dict[str, Any]], *, require_spill_count: bool = False) -> bool:
    """Return True only when pipeline stats are consistent, observed, and report zero spills/stack."""
    if not pipelines:
        return False
    for p in pipelines:
        if p.get("contradictory_stats"):
            return False
        sb = p.get("stack_bytes")
        sc = p.get("spill_count")
        if sb is None and sc is None:
            return False
        if sb is not None and int(sb) != 0:
            return False
        if sc is not None and int(sc) != 0:
            return False
        if require_spill_count and sc is None:
            return False
    return True

def _parse_vram_telemetry(raw_out: str, before_mib: int) -> Tuple[int, int, int]:
    mc, mp = re.search(r"__VRAM_SAMPLES__=(\d+)", raw_out), re.search(r"__VRAM_PEAK_MIB__=(\d+)", raw_out)
    if not mc or not mp or int(mc.group(1)) <= 0 or int(mp.group(1)) <= 0:
        return 0, 0, -1
    return int(mc.group(1)), int(mp.group(1)), max(0, int(mp.group(1)) - before_mib)

def _suite_vram_ok(suite: Dict[str, Any], max_vram_mib: float = MAX_RTX2060_VRAM_MIB) -> bool:
    return int(suite.get("vram_samples", 0)) > 0 and int(suite.get("vram_peak_mib", 0)) > 0 and 0 <= int(suite.get("vram_peak_delta_mib", -1)) < max_vram_mib

def _vk_env(icd: str, bin_dir: str, prof_filter: str = "", disable_coopmat2: bool = False) -> str:
    return f"VK_DRIVER_FILES={icd} VK_ICD_FILENAMES={icd} GGML_VK_VISIBLE_DEVICES=0 LD_LIBRARY_PATH={bin_dir}" + (" GGML_VK_DISABLE_COOPMAT2=1" if disable_coopmat2 else "") + (f" SANDRUNE_PROF=1 SANDRUNE_PROF_FILTER={prof_filter}" if prof_filter else "")

def _nvidia_env(bin_dir: str, prof_filter: str = "", disable_coopmat2: bool = True) -> str:
    return _vk_env("/usr/share/vulkan/icd.d/nvidia_icd.json", bin_dir, prof_filter, disable_coopmat2)

def _intel_env(bin_dir: str, prof_filter: str = "") -> str:
    return _vk_env("/usr/share/vulkan/icd.d/intel_icd.json", bin_dir, prof_filter, False)

def _is_gpu_conflict_error(exc: Exception) -> bool:
    return "Unexpected compute apps" in str(exc) or "Conflicting GPU benchmark" in str(exc)

def _wait_until_gpu_idle(host: str, gpu_index: int = 1, max_vram_mib: Optional[float] = None, max_wait_s: int = 300) -> Dict[str, Any]:
    deadline = time.monotonic() + max_wait_s
    while True:
        try:
            return check_remote_safety(host=host, gpu_index=gpu_index, max_vram_mib=max_vram_mib)
        except RuntimeError as exc:
            if not _is_gpu_conflict_error(exc) or time.monotonic() >= deadline:
                raise
            time.sleep(5.0)

def _run_abba_yielding(ga: KernelGenome, ema: Any, gb: KernelGenome, emb: Any, m: int, n: int, k: int, host: str, gpu_index: int = 1, iters: int = 10, rounds: int = 6, max_attempts: int = 6) -> Any:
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

def _run_abba_perf_rounds(
    host: str, gpu_index: int, vram_cap: float, env_fn: Callable[[str, str], str],
    stock_bin: str, stock_lib: str, patched_bin: str, patched_lib: str, p_regex: str, pf_label: str, rounds: int,
) -> Tuple[List[float], List[float], List[Dict[str, Any]], List[Dict[str, Any]], float, float, float]:
    sa: List[float] = []
    sb: List[float] = []
    prof_a: List[Dict[str, Any]] = []
    prof_b: List[Dict[str, Any]] = []
    for r in range(rounds):
        _wait_until_gpu_idle(host=host, gpu_index=gpu_index, max_vram_mib=vram_cap)
        pf = pf_label if r == 0 else ""
        pa1, pb1, pb2, pa2 = [_parse_perf_and_prof(res.stdout + "\n" + res.stderr) for bdir, bpath, flt in ((stock_lib, stock_bin, pf), (patched_lib, patched_bin, pf), (patched_lib, patched_bin, ""), (stock_lib, stock_bin, "")) for res in [_run_ssh(host, f"{env_fn(bdir, flt)} {bpath} perf -b Vulkan0 -o MUL_MAT -p {p_regex}")]]
        if r == 0:
            prof_a, prof_b = pa1["pipelines"], pb1["pipelines"]
        # Fail closed on partial/unparsed rounds so arm A and arm B never pair mismatched blocks.
        if pa1["us"] > 0 and pa2["us"] > 0 and pb1["us"] > 0 and pb2["us"] > 0:
            sa.append(0.5 * (pa1["us"] + pa2["us"]))
            sb.append(0.5 * (pb1["us"] + pb2["us"]))
    med_a, med_b = (sorted(sa)[len(sa) // 2] if sa else 0.0), (sorted(sb)[len(sb) // 2] if sb else 0.0)
    return sa, sb, prof_a, prof_b, med_a, med_b, (((med_a - med_b) / med_b * 100.0) if (len(sa) == rounds and med_a > 0 and med_b > 0) else 0.0)

def _abba_parity_ok(res: Any) -> bool:
    return bool(res.ok and res.a_parity_ok and res.b_parity_ok and res.ab_parity_ok)

def _run_kill_gate_common(*, intel: bool, patch_path: Path, receipt_path: Path, archive_path: Path, host: Optional[str], skip_build: bool) -> Dict[str, Any]:
    host = host if host is not None else get_remote_host()
    gpu_index, vram_cap = (0, MAX_INTEL_UMA_MIB) if intel else (1, MAX_RTX2060_VRAM_MIB)
    verify_root, env_fn = (REMOTE_INTEL_VERIFY_ROOT, _intel_env) if intel else (REMOTE_VERIFY_ROOT, _nvidia_env)
    assert_safe_target(host, gpu_index)
    archive = ConstrainedMapElitesArchive.load(archive_path)
    winners = (get_verified_intel_gen9_winners if intel else get_verified_turing_winners)(archive, min_speedup_pct=5.0)
    if not winners:
        raise RuntimeError(f"No verified {'Intel UHD Gen9 ' if intel else ''}winners ready for Kill Gate in {archive_path}")
    p_sha, prov_sha = patch_sha256(patch_path), _build_provenance_sha256(patch_path)
    if skip_build:
        chk = _run_ssh(host, f"[ -x {verify_root}/build/bin/test-backend-ops ] && [ -f {verify_root}/build_verified.sha256 ] && cat {verify_root}/build_verified.sha256", check=True)
        if (remote_sha := (chk.stdout.strip().splitlines()[0].strip() if chk.stdout.strip() else "")) != prov_sha:
            raise RuntimeError(f"--skip-build verified provenance mismatch: remote={remote_sha!r} vs local={prov_sha!r}")
    else:
        p_sha = _sync_and_build_remote(patch_path, host=host, verify_root=verify_root)

    patched_lib, stock_lib = f"{verify_root}/build/bin", get_stock_bin_dir()
    patched_bin, stock_bin = f"{patched_lib}/test-backend-ops", f"{stock_lib}/test-backend-ops"
    test_suites = (
        [("MUL_MAT", "type_a=(q4_K|q5_K|q8_0|q4_0|q2_K|q3_K|q6_K|iq4_xs|f16|f32),type_b=(f32|f16),m=[0-9]+,n=([1-9]|[1-9][0-9]{1,3}|[1-6][0-9]{4}),k="), ("MUL_MAT_ID", "type_a=(q4_K|q8_0|iq4_xs|f16|f32),type_b=(f32|f16)")] if intel else
        [("MUL_MAT", "type_a=(q4_K|q5_K|q8_0|q4_0),type_b=(f32|f16),m=[0-9]+,n=([1-9]|[1-9][0-9]|[1-5][0-9]{2}),k="), ("MUL_MAT", "type_a=f16,type_b=(f32|f16),m=[0-9]+,n=([1-9]|[1-9][0-9]|[1-5][0-9]{2}),k="), ("MUL_MAT_ID", "type_a=(q4_K|q5_K|q8_0|q4_0|f16),type_b=(f32|f16),.*,m=([1-9]|[1-9][0-9]|[1-9][0-9]{2}|1[0-9]{3}),n=([1-9]|[1-9][0-9]|[1-9][0-9]{2}|[1-4][0-9]{3}),k=")]
    )
    test_results: List[Dict[str, Any]] = []
    total_passed = total_failed = 0
    for op_name, param_re in test_suites:
        pre = _wait_until_gpu_idle(host=host, gpu_index=gpu_index, max_vram_mib=vram_cap)
        inner = f"{env_fn(patched_lib, '')} {patched_bin} test -b Vulkan0 -o {op_name} -p {shlex.quote(param_re)}"
        res = _run_ssh(host, inner if intel else "bash -c " + shlex.quote(
            f"monf=$(mktemp /tmp/vram_mon_XXXXXX); nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 50 > \"$monf\" 2>/dev/null & mon=$!; {inner}; rc=$?; kill $mon 2>/dev/null; wait $mon 2>/dev/null || true; samples=$(grep -cE '^[0-9]+$' \"$monf\" || true); samples=${{samples:-0}}; if [ \"$samples\" -gt 0 ]; then peak=$(awk 'BEGIN{{m=0}} /^[0-9]+$/{{if($1>m)m=$1}} END{{print m}}' \"$monf\"); else peak=0; fi; rm -f \"$monf\"; echo \"__VRAM_SAMPLES__=$samples\"; echo \"__VRAM_PEAK_MIB__=$peak\"; exit $rc"
        ), check=False)
        post = _wait_until_gpu_idle(host=host, gpu_index=gpu_index, max_vram_mib=vram_cap)
        raw_out = res.stdout + "\n" + res.stderr
        passed_n, failed_n = _parse_test_counts(raw_out)
        total_passed, total_failed = total_passed + passed_n, total_failed + failed_n + (1 if res.returncode != 0 and failed_n == 0 else 0)
        entry: Dict[str, Any] = {"op": op_name, "param_filter": param_re, "returncode": res.returncode, "passed": passed_n, "failed": failed_n}
        if intel:
            entry.update(ram_avail_before_mib=pre["ram_avail_mib"], ram_avail_after_mib=post["ram_avail_mib"], ram_guard_ok=(pre["ram_avail_mib"] >= MIN_INTEL_HOST_AVAIL_MIB and post["ram_avail_mib"] >= MIN_INTEL_HOST_AVAIL_MIB), tail=(res.stdout.splitlines()[-8:] if res.stdout.splitlines() else res.stderr.splitlines()[-8:]))
        else:
            vs, vp, vd = _parse_vram_telemetry(raw_out, int(pre["vram_used_mib"]))
            cleaned = [ln for ln in res.stdout.splitlines() if not ln.startswith(("__VRAM_PEAK_MIB__=", "__VRAM_SAMPLES__="))]
            entry.update(vram_samples=vs, vram_used_before_mib=pre["vram_used_mib"], vram_peak_mib=vp, vram_peak_delta_mib=vd, vram_used_after_mib=post["vram_used_mib"], tail=(cleaned[-8:] if cleaned else res.stderr.splitlines()[-8:]))
        test_results.append(entry)

    intel_dims = {"mm_m_q4k": (4096, 64, 4096, 4096, 512, 14336, 3), "mm_s_q4k": (4096, 32, 4096, 4096, 32, 14336, 4), "mm_m_f16": (4096, 64, 4096, 4096, 512, 14336, 3)}
    turing_n = {"mm_l": 512, "mm_m": 64, "mm_n32": 32, "mm_n16": 16, "mv_q4k_n4": 4}
    prof_dev = get_device_profile("intel_uhd_gen9" if intel else "nvidia_turing")
    perf_by_regime: Dict[str, Dict[str, Any]] = {}
    for slot, (winner_g, vk_spd, rnd_spd, rkey) in winners.items():
        if intel:
            evo_m, evo_n, evo_k, e2e_m, e2e_n, e2e_k, vk_iters = intel_dims[slot]
            est_mib = 0.0
        else:
            evo_m, evo_n, evo_k = e2e_m, e2e_n, e2e_k = 4096, turing_n.get(slot, 1), 14336
            vk_iters, est_mib = 10, estimate_vram_mib(winner_g.op, winner_g.quant_type, e2e_m, e2e_n, e2e_k)
            if est_mib >= MAX_RTX2060_VRAM_MIB:
                raise RuntimeError(f"Winner {rkey} exceeds VRAM guard: {est_mib:.1f} MiB")
        ta = winner_g.quant_type
        sa, sb, prof_a, prof_b, med_a, med_b, e2e_spd = _run_abba_perf_rounds(host, gpu_index, vram_cap, env_fn, stock_bin, stock_lib, patched_bin, patched_lib, f"type_a={ta},type_b=f32,m={e2e_m},n={e2e_n},k={e2e_k}", "matmul" if (intel or winner_g.op.startswith("mul_mm")) else "mul_mat", 3)
        exported_g, base_g = exported_production_genome(winner_g), baseline_genome(prof_dev, winner_g.op, ta, evo_m, evo_n, evo_k)
        if not (rnd_raw_dict := (archive.abba_receipts.get(rkey, {}).get("random_search_control") or {}).get("best_genome")):
            raise RuntimeError(f"Missing random_search_control.best_genome for {rkey}")
        rnd_raw_g = KernelGenome.from_dict(rnd_raw_dict)
        rnd_prod_g = exported_production_genome(rnd_raw_g)
        em_exp, em_base, em_rnd_raw, em_rnd_prod = [emit_and_compile(g, prof_dev) for g in (exported_g, base_g, rnd_raw_g, rnd_prod_g)]
        if not em_base.spirv_valid or not em_exp.spirv_valid:
            raise RuntimeError(f"Exported/baseline SPIR-V compile invalid for {rkey}")
        if not em_rnd_raw.spirv_valid or not em_rnd_prod.spirv_valid:
            raise RuntimeError(f"Random control SPIR-V compile invalid for {rkey}")
        exp_vs_base, exp_vs_rnd_raw, exp_vs_rnd_prod = [_run_abba_yielding(ga, ea, exported_g, em_exp, evo_m, evo_n, evo_k, host=host, gpu_index=gpu_index, iters=vk_iters, rounds=6) for ga, ea in ((base_g, em_base), (rnd_raw_g, em_rnd_raw), (rnd_prod_g, em_rnd_prod))]
        primary_b = (next((p for p in prof_b if "split_k" not in str(p.get("pipeline", ""))), prof_b[0] if prof_b else None) if intel else (prof_b[0] if prof_b else None))
        matches_runner = bool(primary_b is not None and exp_vs_base.b_reg_count == primary_b["reg_count"] and exp_vs_base.b_shmem_bytes == primary_b["shmem_bytes"])
        rnd_prod_ok = exported_g.genome_id() == rnd_prod_g.genome_id() or (exp_vs_rnd_prod.ci95_high_pct >= 0.0 if (intel and exported_g.genome_id() == winner_g.genome_id()) else (exp_vs_rnd_prod.speedup_pct > 0.0 and exp_vs_rnd_prod.ci95_low_pct > 0.0))
        cm1_ex = True if (intel or not winner_g.op.startswith("mul_mm")) else not any("stream_k" in str(p.get("pipeline", "")) for p in prof_b)
        zero_spills_ok = _prof_zero_spills_observed(prof_b, require_spill_count=intel)
        regs_observed = [int(p["reg_count"]) for p in prof_b if p.get("reg_count") is not None]
        widths_observed = [int(p["dispatch_width"]) for p in prof_b if p.get("dispatch_width") is not None]
        extra_ok = (
            zero_spills_ok
            and bool(regs_observed) and 0 < max(regs_observed) <= 128
            and bool(widths_observed) and max(widths_observed) >= 16
        ) if intel else (
            zero_spills_ok
            and bool(regs_observed) and max(regs_observed) > 0
            and exp_vs_base.vram_peak_mib < MAX_RTX2060_VRAM_MIB
            and cm1_ex
        )
        all_ok = (len(sa) == 3 and len(sb) == 3 and e2e_spd >= 5.0 and vk_spd >= 5.0 and vk_spd > rnd_spd and _abba_parity_ok(exp_vs_base) and exp_vs_base.speedup_pct >= 5.0 and exp_vs_base.speedup_pct > rnd_spd and _abba_parity_ok(exp_vs_rnd_raw) and exp_vs_rnd_raw.speedup_pct > 0.0 and exp_vs_rnd_raw.ci95_low_pct > 0.0 and _abba_parity_ok(exp_vs_rnd_prod) and rnd_prod_ok and bool(prof_b) and zero_spills_ok and matches_runner and extra_ok)
        flops = 2.0 * e2e_m * e2e_n * e2e_k
        perf_by_regime[rkey] = {
            "slot": slot, "regime": rkey, "archive_winner_genome_id": winner_g.genome_id(), "exported_genome_id": exported_g.genome_id(),
            "exported_genome": exported_g.to_dict(), "shape": f"{ta} {e2e_m}x{e2e_n}x{e2e_k}",
            "archive_winner_vk_runner_abba_speedup_pct": round(vk_spd, 2), "random_search_abba_speedup_pct": round(rnd_spd, 2),
            "exported_vs_baseline_vk_runner_abba": asdict(exp_vs_base), "random_raw_genome_id": rnd_raw_g.genome_id(),
            "exported_vs_random_raw_abba": asdict(exp_vs_rnd_raw), "random_prod_genome_id": rnd_prod_g.genome_id(),
            "exported_vs_random_prod_abba": asdict(exp_vs_rnd_prod), "exported_prof_matches_runner": matches_runner,
            "stock_us": round(med_a, 2), "patched_us": round(med_b, 2),
            "stock_gflops": round(flops / (med_a * 1e3), 1) if med_a > 0 else 0.0, "patched_gflops": round(flops / (med_b * 1e3), 1) if med_b > 0 else 0.0,
            "op_perf_abba_speedup_pct": round(e2e_spd, 2), "e2e_abba_speedup_pct": round(e2e_spd, 2), "samples_stock_us": sa, "samples_patched_us": sb,
            "stock_prof": prof_a, "patched_prof": prof_b, "all_gates_passed": all_ok,
            **({"evo_shape": f"{ta} {evo_m}x{evo_n}x{evo_k}", "e2e_shape": f"{ta} {e2e_m}x{e2e_n}x{e2e_k}"} if intel else {"est_vram_mib": round(est_mib, 1), "cm1_exercised": cm1_ex}),
        }

    sib_shapes = ([("q8_0", 4096, 512, 14336), ("q4_0", 4096, 512, 14336), ("q5_K", 4096, 512, 14336), ("iq4_xs", 4096, 512, 14336), ("f32", 4096, 512, 14336), ("q4_K", 14336, 32, 4096), ("q4_K", 4096, 33, 14336)] if intel else ([("q4_K", 4096, 17, 14336), ("q4_K", 4096, 24, 14336), ("q4_K", 14336, 24, 4096), ("q4_K", 14336, 32, 4096)] if "mm_n32" in winners else []))
    sibling_results: List[Dict[str, Any]] = []
    for ta, m, n, k in sib_shapes:
        est_mib = 0.0 if intel else estimate_vram_mib("mul_mm_cm1", ta, m, n, k)
        if not intel and est_mib >= MAX_RTX2060_VRAM_MIB:
            raise RuntimeError(f"Sibling {ta} {m}x{n}x{k} exceeds VRAM guard: {est_mib:.1f} MiB")
        sa_s, sb_s, pa_s, pb_s, med_a_s, med_b_s, sib_spd = _run_abba_perf_rounds(host, gpu_index, vram_cap, env_fn, stock_bin, stock_lib, patched_bin, patched_lib, f"type_a={ta},type_b=f32,m={m},n={n},k={k}", "matmul", 2 if intel else 3)
        flops_s = 2.0 * m * n * k
        cm1_s = not any("stream_k" in str(p.get("pipeline", "")) for p in pb_s)
        sib_zero_spills = _prof_zero_spills_observed(pb_s, require_spill_count=intel)
        extra_s = sib_zero_spills if intel else (sib_zero_spills and cm1_s)
        expected_rounds = 2 if intel else 3
        sibling_results.append({
            "shape": f"{ta} {m}x{n}x{k}", "stock_us": round(med_a_s, 2), "patched_us": round(med_b_s, 2),
            "stock_gflops": round(flops_s / (med_a_s * 1e3), 1) if med_a_s > 0 else 0.0, "patched_gflops": round(flops_s / (med_b_s * 1e3), 1) if med_b_s > 0 else 0.0,
            "op_perf_abba_speedup_pct": round(sib_spd, 2), "e2e_abba_speedup_pct": round(sib_spd, 2), "samples_stock_us": sa_s, "samples_patched_us": sb_s, "stock_prof": pa_s, "patched_prof": pb_s,
            "no_regression_ok": bool(len(sa_s) == expected_rounds and len(sb_s) == expected_rounds and pb_s and sib_zero_spills and extra_s and sib_spd >= -1.0),
            **({} if intel else {"est_vram_mib": round(est_mib, 1), "cm1_exercised": cm1_s}),
        })

    cm2_ref: Optional[Dict[str, Any]] = None
    if not intel and "mm_n32" in winners:
        _wait_until_gpu_idle(host=host, gpu_index=1, max_vram_mib=MAX_RTX2060_VRAM_MIB)
        rcm2 = _run_ssh(host, f"{_nvidia_env(patched_lib, 'matmul', disable_coopmat2=False)} {patched_bin} perf -b Vulkan0 -o MUL_MAT -p type_a=q4_K,type_b=f32,m=4096,n=32,k=14336", check=False)
        if rcm2.returncode == 0:
            pcm2 = _parse_perf_and_prof(rcm2.stdout + "\n" + rcm2.stderr)
            cm2_ref = {"shape": "q4_K 4096x32x14336", "us": round(pcm2["us"], 2), "gflops": round((2.0 * 4096 * 32 * 14336) / (pcm2["us"] * 1e3), 1) if pcm2["us"] > 0 else 0.0, "prof": pcm2["pipelines"]}

    suites_ok = (
        all(s["ram_guard_ok"] and s["failed"] == 0 and s["returncode"] == 0 and s["passed"] > 0 for s in test_results)
        if intel
        else all(_suite_vram_ok(s, MAX_RTX2060_VRAM_MIB) and s["failed"] == 0 and s["returncode"] == 0 and s["passed"] > 0 for s in test_results)
    )
    siblings_ok = bool(sibling_results) and len(sibling_results) == len(sib_shapes) and all(s["no_regression_ok"] for s in sibling_results)
    receipt: Dict[str, Any] = {
        **({"device_profile": "intel_uhd_gen9", "build_provenance_sha256": prov_sha} if intel else {"coopmat2_disabled_for_cm1_parity": True, "nv_coopmat2_reference": cm2_ref}),
        "patch_path": str(patch_path), "patch_sha256": p_sha,
        "test_backend_ops_correctness": {"total_passed": total_passed, "total_failed": total_failed, "suites": test_results},
        "test_backend_ops_perf_abba": list(perf_by_regime.values()), "sibling_generalization_abba": sibling_results,
        "kill_gate_passed": (total_failed == 0 and total_passed > 0 and suites_ok and (len(perf_by_regime) == len(intel_dims) if intel else bool(perf_by_regime)) and all(v["all_gates_passed"] for v in perf_by_regime.values()) and siblings_ok),
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt

def run_kill_gate_verification(patch_path: Path = DEFAULT_PATCH_PATH, receipt_path: Path = DEFAULT_RECEIPT_PATH, archive_path: Path = DEFAULT_ARCHIVE_PATH, host: Optional[str] = None, skip_build: bool = False) -> Dict[str, Any]:
    return _run_kill_gate_common(intel=False, patch_path=patch_path, receipt_path=receipt_path, archive_path=archive_path, host=host, skip_build=skip_build)

def run_intel_kill_gate_verification(patch_path: Path = DEFAULT_INTEL_PATCH_PATH, receipt_path: Path = DEFAULT_INTEL_RECEIPT_PATH, archive_path: Path = DEFAULT_ARCHIVE_PATH, host: Optional[str] = None, skip_build: bool = False) -> Dict[str, Any]:
    return _run_kill_gate_common(intel=True, patch_path=patch_path, receipt_path=receipt_path, archive_path=archive_path, host=host, skip_build=skip_build)
