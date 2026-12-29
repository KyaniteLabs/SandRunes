"""CLI for Sandrune Compiled-SPIR-V Formal Verifier & CEGIS."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from .cegis import CegisResult, compile_cegis_closed_loop
from .compiler import DEFAULT_SHADER_DIR, REPO_ROOT, compile_shaders
from .dogfood_v07 import V07_DOGFOOD_SHADERS, compile_v07_dogfood_shaders
from .mutations import compile_mutated_shaders
from .remote import MAX_WORKERS, cap_workers, run_z3_task, validate_remote_host

def _rehydrate_cegis(raw_list: list[dict[str, Any]]) -> list[CegisResult]:
    return [CegisResult.from_dict(item) for item in raw_list]

def _summarize_checks(checks: list[dict[str, Any]], res: dict[str, Any], n_shaders: int, t0: float, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    counts = {k: sum(1 for c in checks if c.get("status") == s) for k, s in (("pass", "PASS"), ("host_guarded", "HOST-GUARDED"), ("fail", "FAIL"))}
    unknown = len(checks) - (counts["pass"] + counts["host_guarded"] + counts["fail"])
    counts["unknown"] = unknown
    ok = len(checks) > 0 and counts["fail"] == 0 and unknown == 0 and counts["pass"] > 0
    return {
        "ok": ok, "shaders_compiled": n_shaders, "counts": counts,
        "execution": res.get("execution", {}), "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "results": checks, **(extra or {}),
    }

def _run_verify(remote_host: str | None, workers: int) -> dict[str, Any]:
    t0, compiled = time.monotonic(), compile_shaders(workers=workers)
    res = run_z3_task("verify", {"workers": cap_workers(workers)}, {k: cs.spv_bytes for k, cs in compiled.items()}, remote_host, True, REPO_ROOT, 600)
    return _summarize_checks(res["results"], res, len(compiled), t0)

def _run_cegis(remote_host: str | None, timeout_ms: int, target_names: list[str] | None = None) -> dict[str, Any]:
    t0 = time.monotonic()
    synth_res = run_z3_task("cegis_synth", {"timeout_ms": timeout_ms, "targets": target_names}, {}, remote_host, timeout_sec=300)
    cegis_objs = _rehydrate_cegis(synth_res["results"])
    spv_files = {f"cegis_{name}__{side}": raw for name, pair in compile_cegis_closed_loop(cegis_objs).items() for side, raw in zip(("base", "cand"), pair)}
    ver_res = run_z3_task("cegis_verify", {"results": [r.to_dict() for r in cegis_objs]}, spv_files, remote_host, timeout_sec=300)
    items = ver_res["results"]
    n_proven, n_spv = sum(1 for r in items if r["proven"]), sum(1 for r in items if r["spv_verified"])
    return {
        "ok": len(items) > 0 and n_proven == len(items) and n_spv == len(items),
        "counts": {"total": len(items), "proven": n_proven, "spv_verified": n_spv},
        "execution": ver_res.get("execution", {}), "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2), "results": items,
    }

def _run_self_test(remote_host: str | None, workers: int) -> dict[str, Any]:
    t0, mutated = time.monotonic(), compile_mutated_shaders(workers=workers)
    res = run_z3_task("self_test", {}, {k: cs.spv_bytes for k, cs in mutated.items()}, remote_host, False, REPO_ROOT, 300)
    items = res["results"]
    n_killed = sum(1 for m in items if m["killed"] and m["compiled_ok"] and m["spirv_val_ok"])
    return {
        "ok": len(items) > 0 and n_killed == len(items), "counts": {"total": len(items), "killed": n_killed},
        "execution": res.get("execution", {}), "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2), "results": items,
    }

def _run_dogfood_v07(remote_host: str | None, workers: int, shader_dir: Path, source_commit: str = "") -> dict[str, Any]:
    t0, compiled = time.monotonic(), compile_v07_dogfood_shaders(shader_dir=shader_dir, workers=workers)
    cpp_cand = shader_dir.parent / "ggml-vulkan.cpp"
    res = run_z3_task(
        "dogfood_v07", {"workers": cap_workers(workers)}, {k: cs.spv_bytes for k, cs in compiled.items()},
        remote_host, cpp_cand.is_file(), shader_dir.parent.parent.parent if cpp_cand.is_file() else REPO_ROOT,
        600, cpp_cand if cpp_cand.is_file() else None,
    )
    cf = shader_dir.parent / "COMMIT_SHA"
    return _summarize_checks(res["results"], res, len(compiled), t0, {
        "source_commit": source_commit.strip() or (cf.read_text(encoding="utf-8").strip() if cf.is_file() else ""),
        "shader_dir": str(shader_dir), "shader_names": sorted(V07_DOGFOOD_SHADERS),
    })

def _print_verify_human(data: dict[str, Any]) -> None:
    c = data["counts"]
    print(f"\n=== SPIR-V VERIFY ({data['shaders_compiled']} shaders, {data['elapsed_ms']:.1f}ms) ===")
    for r in data["results"]:
        print(f"  [{r['status']:12s}] {r['elapsed_ms']:7.1f}ms | {r['category']:8s} | {r['name']} | {r['details']}")
        if r.get("host_guard"):
            print(f"                 guard: {r['host_guard']}")
        if r.get("counterexample"):
            print(f"                 cex:   {r['counterexample']}")
    print(f"Verify summary: PASS={c['pass']}, HOST-GUARDED={c['host_guarded']}, FAIL={c['fail']}")

def _print_cegis_human(data: dict[str, Any]) -> None:
    c = data["counts"]
    print(f"\n=== CEGIS BIT-HACK SYNTHESIS ({c['proven']}/{c['total']} proven, {c['spv_verified']}/{c['total']} SPIR-V verified, {data['elapsed_ms']:.1f}ms) ===")
    for r in data["results"]:
        b_ops, c_ops = (r.get("spv_baseline_ops") or {}).get("total_exec_ops", "-"), (r.get("spv_cand_ops") or {}).get("total_exec_ops", "-")
        status = "VERIFIED" if (r["proven"] and r["spv_verified"]) else "FAILED"
        print(f"  [{status:8s}] {r['name']} (len={r['synthesized_len']}, unsat<={r['minimal_unsat_len']}, iters={r['cegis_iters']}, exec_ops: {b_ops} -> {c_ops})")
        print(f"             expr: {r['glsl_expr']}" + (f"  bias={r['bias_fp16']}" if r.get("bias_fp16") is not None else ""))
        print(f"             spv:  {r['spv_details']}")

def _print_selftest_human(data: dict[str, Any]) -> None:
    c = data["counts"]
    print(f"\n=== MUTATION SELF-TESTS ({c['killed']}/{c['total']} killed, {data['elapsed_ms']:.1f}ms) ===")
    for m in data["results"]:
        print(f"  [{'KILLED' if m['killed'] else 'SURVIVED':8s}] {m['elapsed_ms']:7.1f}ms | {m['name']} ({m['shader']}) -> {m['verifier_status']}")
        print(f"             mut: {m['mutation_desc']}\n             cex: {m['counterexample']}")

def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--remote", default=None, help="SSH host for Z3/CEGIS offload (hosts in SANDRUNE_VERIFY_BANNED_HOSTS rejected)")
    common.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"Worker cap <= {MAX_WORKERS} (clamped automatically)")
    common.add_argument("--json", action="store_true", help="Emit machine-readable JSON on stdout")
    common.add_argument("--timeout-ms", type=int, default=15000, help="Per-check Z3 timeout in ms (for cegis)")
    ap = argparse.ArgumentParser(prog="python3 -m tools.sandrune.verify_spirv", description="Sandrune Compiled-SPIR-V Formal Verifier & CEGIS Bit-Hack Synthesizer")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", parents=[common], help="Verify all 24 compiled Sandrune SPIR-V shaders")
    p_cegis = sub.add_parser("cegis", parents=[common], help="Run CEGIS bit-hack synthesis & closed-loop SPIR-V check")
    p_cegis.add_argument("--target", action="append", dest="targets", default=None, help="Optional CEGIS target filter")
    sub.add_parser("self-test", parents=[common], help="Run real compiled-GLSL mutation anti-vacuity self-tests")
    sub.add_parser("all", parents=[common], help="Run verify + cegis + self-test")
    p_dog = sub.add_parser("dogfood-v07", parents=[common], help="Compile & formally verify v0.7 shader directory")
    p_dog.add_argument("--shader-dir", default=str(DEFAULT_SHADER_DIR), help="Path to v0.7 vulkan-shaders directory")
    p_dog.add_argument("--source-commit", default="", help="Optional source commit SHA recorded in JSON output")
    return ap

def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    remote_host: str | None = None
    if args.remote is not None:
        try:
            remote_host = validate_remote_host(args.remote)
        except ValueError as exc:
            sys.stderr.write(f"Error: {exc}\n")
            return 2
    workers = cap_workers(args.workers)
    if args.workers > MAX_WORKERS and not args.json:
        sys.stderr.write(f"Note: clamping --workers {args.workers} -> {workers} (max {MAX_WORKERS})\n")
    try:
        dispatch = {
            "verify": (lambda: _run_verify(remote_host, workers), _print_verify_human),
            "cegis": (lambda: _run_cegis(remote_host, args.timeout_ms, getattr(args, "targets", None)), _print_cegis_human),
            "self-test": (lambda: _run_self_test(remote_host, workers), _print_selftest_human),
            "dogfood-v07": (lambda: _run_dogfood_v07(remote_host, workers, Path(args.shader_dir), getattr(args, "source_commit", "")), _print_verify_human),
        }
        if args.command in dispatch:
            runner, printer = dispatch[args.command]
            out = runner()
            print(json.dumps(out, indent=2)) if args.json else printer(out)
            return 0 if out["ok"] else 1
        if args.command == "all":
            v_out, c_out, s_out = _run_verify(remote_host, workers), _run_cegis(remote_host, args.timeout_ms, None), _run_self_test(remote_host, workers)
            bundle = {"ok": v_out["ok"] and c_out["ok"] and s_out["ok"], "verify": v_out, "cegis": c_out, "self_test": s_out}
            if args.json:
                print(json.dumps(bundle, indent=2))
            else:
                _print_verify_human(v_out)
                _print_cegis_human(c_out)
                _print_selftest_human(s_out)
                print(f"\nOVERALL M2 STATUS: {'ALL GATES PASS' if bundle['ok'] else 'FAILED'}")
            return 0 if bundle["ok"] else 1
        ap.print_help()
        return 2
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)})) if args.json else sys.stderr.write(f"Error: {exc}\n")
        return 1
