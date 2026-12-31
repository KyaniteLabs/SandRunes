#!/usr/bin/env python3
"""Measure a 3-arm ABCCBA release rigor suite on one host with verifiable counters."""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import time
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_ledger_validate as blv  # noqa: E402
import bench_rigor_gate as brg  # noqa: E402

ARMS = ("upstream_stock", "prior_release", "candidate")
ABCCBA = ("upstream_stock", "prior_release", "candidate", "candidate", "prior_release", "upstream_stock")

GGML_BLOCK_INFO: dict[int, tuple[int, int]] = {
    0: (4, 1), 1: (2, 1), 2: (18, 32), 3: (20, 32), 6: (22, 32), 7: (24, 32),
    8: (34, 32), 9: (40, 32), 10: (84, 256), 11: (110, 256), 12: (144, 256),
    13: (176, 256), 14: (210, 256), 15: (292, 256), 16: (66, 256), 17: (74, 256),
    18: (98, 256), 19: (50, 256), 20: (18, 32), 21: (110, 256), 22: (82, 256),
    23: (136, 256), 24: (1, 1), 25: (2, 1), 26: (4, 1), 27: (8, 1), 28: (8, 1),
    29: (56, 256), 30: (2, 1),
}

PERF_EVAL_RE = re.compile(
    r"(?:common_perf_print|llama_perf_context_print):\s+eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*(?:tokens|runs)\s*\([^)]*?([\d.]+)\s*tokens per second"
)
PERF_TOTAL_RE = re.compile(
    r"(?:common_perf_print|llama_perf_context_print):\s+total time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens"
)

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
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def task_prompt(expr: str, ans: int) -> tuple[str, int]:
    return (f"{FEWSHOT_PREFIX}Q: {expr} Give only the integer.\nA:", ans)


def grade_output(stdout: str, prompt: str, expected: int) -> bool:
    tail = stdout.split(prompt, 1)[1] if prompt in stdout else stdout
    answer = tail.partition("Q:")[0].strip().removesuffix("[end of text]").strip()
    return answer == str(expected)


def parse_perf(stderr: str) -> tuple[int, float, float]:
    matches = PERF_EVAL_RE.findall(stderr)
    totals = PERF_TOTAL_RE.findall(stderr)
    if not matches or not totals:
        raise ValueError(f"Could not find perf timing lines in stderr tail: {stderr[-400:]!r}")
    _ms, ntok, tps = matches[-1]
    total_ms = float(totals[-1][0])
    n = int(ntok)
    rate = float(tps)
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


def external_load_clean() -> bool:
    proc = subprocess.run(["pgrep", "-fl", "llama-"], capture_output=True, text=True, check=False)
    if proc.returncode not in (0, 1):
        raise RuntimeError("Cannot verify competing llama processes")
    lines = [ln for ln in proc.stdout.splitlines() if "pgrep" not in ln]
    return len(lines) == 0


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
    mean_tok = sum(r["out_tokens"] for r in runs) / len(solved)
    mean_tps = statistics.median(r["gen_tps"] for r in runs)
    return {
        "sec_per_solved_task": mean_sec,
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
            "arms": {arm: {"sha": shas[arm], "binary": f"bin/{arm}/{spec['binary_name']}"} for arm in ARMS},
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
        ("tg_tps", True), ("sec_per_solved_task", False),
        ("solved_tasks_per_sec", True), ("tokens_per_solved_task", False),
    ]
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
        "arms": {arm: {"sha": shas[arm], "binary": f"bin/{arm}/llama-completion"} for arm in ARMS},
        "n_pairs": len(tspec["pairs"]["candidate"]["tg_tps"]),
        "n_tasks": tspec["n_tasks"],
        "usable_ctx_tokens": tspec["usable_ctx_tokens"],
        "baseline_passed": tspec["baseline_passed"],
        "candidate_passed": tspec["candidate_passed"],
        "stratum": "iso_passing_speedup",
        "cold_launch_r1": True,
        "schedule": "ABCCBA",
        "exercised_tags": tspec["exercised_tags"],
        "host_unconfounded": bool(tspec["host_unconfounded"]),
        "task_prompts": [task_prompt(*row)[0] for row in TASK_SPECS],
        "pairs": tspec["pairs"],
        "raw_task_observations": tspec["raw_tasks"],
        "metric_definition": tspec["metric_definition"],
        "comparisons": [
            {"baseline_arm": base, "metric": m, "higher_is_better": hib}
            for base in ("upstream_stock", "prior_release")
            for m, hib in tmetric_names
        ],
    }
    tcell["roofline"] = {
        arm: make_roofline(statistics.median(tcell["pairs"][arm]["tg_tps"]), active_bytes_q4, pin_peak_gbs, stream_roof_gbs)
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

    hyps = []
    for cell in cells:
        for comp in cell["comparisons"]:
            base = cell["pairs"][comp["baseline_arm"]][comp["metric"]]
            cand = cell["pairs"]["candidate"][comp["metric"]]
            comp["p_wilcoxon"], _ = blv.exact_wilcoxon_signed_rank([math.log(c / b) for b, c in zip(base, cand)])
            comp["median_ratio"] = statistics.median([c / b for b, c in zip(base, cand)])
            comp["ci_lo"], comp["ci_hi"] = brg.paired_bootstrap_ci(base, cand)
            comp["bootstrap_resamples"] = brg.BOOTSTRAP_MIN_RESAMPLES
            comp["bootstrap_seed"] = brg.BOOTSTRAP_SEED
            hyps.append(comp)
    pvals = [h["p_wilcoxon"] for h in hyps]
    adj = blv.holm_bonferroni(pvals, family_m=len(pvals))
    for comp, p_holm in zip(hyps, adj):
        comp["p_holm"] = p_holm
        better = comp["median_ratio"] > 1.0 if comp["higher_is_better"] else comp["median_ratio"] < 1.0
        if p_holm >= brg.ALPHA or comp["ci_lo"] <= 1.0 <= comp["ci_hi"]:
            comp["verdict"] = "INCONCLUSIVE"
        else:
            comp["verdict"] = "WIN" if better else "REGRESSION"

    return {
        "schema": brg.SCHEMA,
        "suite_id": f"release-{shas['prior_release'][:12]}-to-{shas['candidate'][:12]}",
        "planned_holm_family_m": len(hyps),
        "claimed_changes": [
            {"id": "w8-q2k-arm-repack", "required_tags": ["q2_k_arm_repack"]},
        ],
        "waived_surfaces": [
            {"tag": "vulkan", "reason": "Not measured on Apple Metal host; requires separate Vulkan receipt"},
            {"tag": "cuda", "reason": "Not measured on Apple Metal host; requires separate CUDA receipt"},
            {"tag": "cpu_x86", "reason": "Not measured on ARM64 host; requires x86 CPU receipt"},
            {"tag": "moe_cache_fit", "reason": "Dense Qwen3.5-4B benchmark does not exercise MoE cache fit"},
            {"tag": "speculative", "reason": "Speculative decoding disabled in iso-config flags for this suite"},
            {"tag": "fitq2", "reason": "FITQ2 kernels not exercised by Q4_K_M or Q2_K benchmark cells"},
            {"tag": "grammar_schema", "reason": "Unconstrained greedy tasks do not exercise grammar schema paths"},
            {"tag": "geom_kv", "reason": "M3 geometric KV simulation modules not used in inference run"},
        ],
        "summary": {
            "iso_passing_speedup": {"cell_ids": [c["cell_id"] for c in cells if c.get("stratum") != "correctness_rescue"]},
        },
        "cells": cells,
    }


def run_bench_cell(
    *, cell_id: str, task: str, metric: str, model: Path, model_rel: str, quant: str,
    ngl: int, n_prompt: int, n_gen: int, extra_tags: list[str], binary_name: str,
    bins: dict[str, Path], cwd: Path,
) -> dict[str, Any]:
    tail = ["-m", model_rel, "-ngl", str(ngl), "-fa", "1", "-r", "1", "-p", str(n_prompt), "-n", str(n_gen), "-o", "json"]
    measure_repack = quant == "Q2_K" and ngl == 0
    if measure_repack:
        if platform.machine().lower() not in ("arm64", "aarch64"):
            raise RuntimeError("The ARM repack measurement requires an ARM64 host")
        # ggml-cpu/repack.cpp logs the selected layout at repack time.
        tail.append("--verbose")
    argv_tail = ["-m", str(model), *tail[2:]]
    pairs = {arm: [] for arm in ARMS}
    raw_obs: list[dict[str, Any]] = []
    repacked: list[int] = []
    clean = True
    for pair_idx in range(12):
        pair_vals: dict[str, list[float]] = {arm: [] for arm in ARMS}
        candidate_counts: list[int] = []
        for arm in ABCCBA:
            if not external_load_clean():
                clean = False
            argv = [str(bins[arm] / "llama-bench"), *argv_tail]
            out, err, wall = run_proc(argv, cwd, timeout_s=600)
            rows = json.loads(out[out.index("["):out.rindex("]") + 1])
            matched = [r for r in rows if int(r["n_gen"]) == n_gen and int(r["n_prompt"]) == n_prompt and float(r["avg_ts"]) > 0]
            if not matched:
                raise RuntimeError(f"llama-bench produced no matching rows in {cell_id} pair {pair_idx}: {out[:300]}")
            for r in matched:
                if int(r.get("n_gpu_layers", -1)) != ngl:
                    raise RuntimeError(f"n_gpu_layers {r.get('n_gpu_layers')} != expected {ngl} in {cell_id}")
            pair_vals[arm].extend(float(r["avg_ts"]) for r in matched)
            obs = {"pair": pair_idx, "arm": arm, "wall_s": wall, "rows": [
                {"avg_ts": r["avg_ts"], "n_gen": r["n_gen"], "n_prompt": r["n_prompt"]} for r in matched
            ]}
            if measure_repack:
                count = len(re.findall(r"\brepack: repack tensor \S+ with q2_K_8x[48]\s*$", err, re.M))
                obs["runtime_counters"] = {"q2_k_arm_repack": count}
                if arm == "candidate":
                    if count == 0:
                        raise RuntimeError(f"{cell_id} pair {pair_idx}: no ARM Q2_K tensor repack observed")
                    candidate_counts.append(count)
            raw_obs.append(obs)
        for arm in ARMS:
            pairs[arm].append(statistics.median(pair_vals[arm]))
        if measure_repack:
            repacked.append(min(candidate_counts))
    return {
        "cell_id": cell_id, "task": task, "metric": metric, "pairs": pairs,
        "exercised_tags": extra_tags + (["metal"] if ngl > 0 else ["cpu_arm"]) + (["q2_k_arm_repack"] if repacked else []),
        "platform": "apple_m1", "backend": "Metal" if ngl > 0 else "CPU",
        "model_path": model_rel, "quant": quant, "ctx": 8192,
        "tail_flags": tail, "binary_name": binary_name,
        "host_unconfounded": clean, "raw_observations": raw_obs,
        "runtime_counter_proof": {"q2_k_arm_repack": repacked} if repacked else {},
    }


def run_task_cell(
    *, model: Path, bins: dict[str, Path], cwd: Path, ngl: int = 0,
) -> dict[str, Any]:
    rest = task_rest_flags(ngl)
    base_tail = ["-m", str(model), *rest]
    for spec_row in TASK_SPECS:
        prompt, expected = task_prompt(*spec_row)
        for arm in ARMS:
            out, err, _wall = run_proc([str(bins[arm] / "llama-completion"), *base_tail, "-p", prompt], cwd, timeout_s=300)
            parse_perf(err)
            if not grade_output(out, prompt, expected):
                raise RuntimeError(f"Untimed symmetric pilot failed on {arm} for task {expected}: tail={out[-120:]!r}")

    pairs: dict[str, dict[str, list[float]]] = {arm: {m: [] for m in ("tg_tps", "sec_per_solved_task", "solved_tasks_per_sec", "tokens_per_solved_task")} for arm in ARMS}
    clean = True
    raw_tasks: list[dict[str, Any]] = []
    pass_counts = {arm: 0 for arm in ARMS}
    for pair_idx, spec_row in enumerate(TASK_SPECS):
        prompt, expected = task_prompt(*spec_row)
        runs_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
        for arm in ABCCBA:
            if not external_load_clean():
                clean = False
            out, err, wall = run_proc([str(bins[arm] / "llama-completion"), *base_tail, "-p", prompt], cwd, timeout_s=300)
            ntok, gen_tps, compute_s = parse_perf(err)
            ok = grade_output(out, prompt, expected)
            rec = {"ok": ok, "wall_s": wall, "compute_s": compute_s, "out_tokens": ntok, "gen_tps": gen_tps}
            runs_by_arm[arm].append(rec)
            raw_tasks.append({"pair": pair_idx, "arm": arm, **rec})
        for arm in ARMS:
            summary = summarize_task_pair(runs_by_arm[arm])
            for m, v in summary.items():
                pairs[arm][m].append(v)
            if all(r["ok"] for r in runs_by_arm[arm]):
                pass_counts[arm] += 1
    tail_with_model = ["-m", "models/qwen35-4b-q4_k_m.gguf", *rest]
    backend = "Metal" if ngl > 0 else "CPU"
    return {
        "cell_id": f"apple_m1_{backend.lower()}_task_arena", "platform": "apple_m1", "backend": backend,
        "ctx": 4096, "usable_ctx_tokens": 4096, "n_tasks": len(TASK_SPECS),
        "baseline_passed": pass_counts["prior_release"], "candidate_passed": pass_counts["candidate"],
        "exercised_tags": (["metal"] if ngl > 0 else ["cpu_arm"]) + ["task_arena"], "host_unconfounded": clean,
        "pairs": pairs, "raw_tasks": raw_tasks,
        "metric_definition": "sec_per_solved_task = total elapsed wall time of both attempts divided by successful attempts",
        "tail_flags_no_prompt": tail_with_model, "first_prompt": task_prompt(*TASK_SPECS[0])[0],
    }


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
    ap.add_argument("--pin-peak-gbs", type=float, default=68.25)
    ap.add_argument("--stream-roof-gbs", type=float, default=52.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, required=True)
    args = ap.parse_args(argv)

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

    active_q4 = float(gguf_active_weight_bytes(args.model_q4))
    active_q2 = float(gguf_active_weight_bytes(args.model_q2))
    sha_q4 = sha256_file(args.model_q4)
    sha_q2 = sha256_file(args.model_q2)
    q4_rel = f"models/{args.model_q4.name}"
    q2_rel = f"models/{args.model_q2.name}"

    cell_defs = [
        ("apple_m1_metal_q4km_tg64", "tg64", "tg64_tps", args.model_q4, q4_rel, "Q4_K_M", 99, 0, 64, ["decode"], "llama-bench"),
        ("apple_m1_metal_q4km_pp512", "pp512", "pp512_tps", args.model_q4, q4_rel, "Q4_K_M", 99, 512, 0, ["prefill"], "llama-bench"),
        ("apple_m1_cpu_q2k_tg64", "tg64", "tg64_tps", args.model_q2, q2_rel, "Q2_K", 0, 0, 64, ["decode", "q2_k"], "llama-bench"),
    ]
    cell_specs = []
    for cell_id, task, metric, mp, mrel, quant, ngl, npr, ngen, tags, bname in cell_defs:
        print(f"[release-rigor] running {cell_id} (12 ABCCBA pairs = 72 cold runs)", flush=True)
        spec = run_bench_cell(cell_id=cell_id, task=task, metric=metric, model=mp, model_rel=mrel, quant=quant,
                              ngl=ngl, n_prompt=npr, n_gen=ngen, extra_tags=tags, binary_name=bname,
                              bins=(bench_bins if ngl > 0 else cpu_bench_bins), cwd=args.raw_dir)
        cell_specs.append(spec)

    print("[release-rigor] running symmetric untimed pilot + 12-pair task arena", flush=True)
    tcell = run_task_cell(model=args.model_q4, bins=cli_bins, cwd=args.raw_dir, ngl=args.task_ngl)

    suite = build_suite(
        cell_specs=cell_specs, task_cell_spec=tcell,
        active_bytes_q4=active_q4, active_bytes_q2=active_q2,
        pin_peak_gbs=args.pin_peak_gbs, stream_roof_gbs=args.stream_roof_gbs,
        model_sha_q4=sha_q4, model_sha_q2=sha_q2,
        model_path_q4=q4_rel, model_path_q2=q2_rel, shas=shas,
    )
    if args.git_repo is not None:
        diff_out = subprocess.check_output(
            ["git", "diff", "--name-only", f"{args.prior_sha}..{args.candidate_sha}"],
            cwd=args.git_repo, text=True,
        )
        suite["touched_paths"] = [p for p in diff_out.splitlines() if p.strip()]
    res = brg.validate_suite(suite, mode="release", git_repo=args.git_repo)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(suite, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "rigor_ok": res["ok"], "n_cells": res["n_cells"], "codes": res["codes"], "errors": res["errors"],
        "task_pass": {c["cell_id"]: (c.get("baseline_passed"), c.get("candidate_passed")) for c in suite["cells"] if c["kind"] == "task_arena"},
        "host_unconfounded": {c["cell_id"]: c["host_unconfounded"] for c in suite["cells"]},
        "verdicts": [f"{c['cell_id']}:{cmp['metric']}:{cmp['verdict']}" for c in suite["cells"] for cmp in c["comparisons"] if cmp["baseline_arm"] == "prior_release"],
    }
    args.out.with_suffix(".report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
