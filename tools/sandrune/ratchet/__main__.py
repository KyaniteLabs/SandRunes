#!/usr/bin/env python3
"""Unified CLI for the SandRunes Monotonic Ratchet Suite (`python3 -m tools.sandrune.ratchet`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import (
    dispatch_learner,
    impact,
    isa_lab,
    metamorphic,
    planning_probe,
    replay_battery,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SandRunes Monotonic Ratchet CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("replay", help="Run the 7-case Historical-Regression Replay Battery")
    sub.add_parser("plan-probe", help="Inspect ggml-vulkan.cpp invariants & run planning probes")
    p_isa = sub.add_parser("isa-lab", help="Probe compilers and/or verify declared Vulkan shader matrix")
    p_isa.add_argument("--verify-matrix", action="store_true", help="Compile & spirv-val declared shader matrix")
    p_isa.add_argument("--require-toolchain", action="store_true", help="Fail non-zero if glslc/spirv-val absent")
    sub.add_parser("metamorphic", help="Run metamorphic & differential graph verification checks")
    p_imp = sub.add_parser("impact", help="Classify impacted cells for changed files")
    p_imp.add_argument("--files", nargs="*", default=[])
    p_imp.add_argument("--seed", default="cli")
    sub.add_parser("pgo-plan", help="Emit controlled Host PGO + ThinLTO + BOLT build plan")
    sub.add_parser("self-test", help="Run replay + planning invariants + metamorphic checks")

    args = ap.parse_args(argv)

    if args.cmd == "replay":
        res = replay_battery.run_replay_battery()
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    if args.cmd == "plan-probe":
        inv = planning_probe.inspect_vulkan_source_invariants(REPO_ROOT)
        print(json.dumps({"invariants": inv, "profiles": list(planning_probe.FROZEN_PROFILES.keys())}, indent=2))
        return 0 if inv["ok"] else 1

    if args.cmd == "isa-lab":
        if args.verify_matrix or args.require_toolchain:
            res = isa_lab.verify_shader_matrix(REPO_ROOT, require_toolchain=args.require_toolchain)
            print(json.dumps(res, indent=2))
            return 0 if res["ok"] else 1
        print(json.dumps({"schema": isa_lab.SCHEMA, "compilers": isa_lab.probe_available_compilers()}, indent=2))
        return 0

    if args.cmd == "metamorphic":
        res = metamorphic.run_metamorphic_suite()
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    if args.cmd == "impact":
        default_cells = [
            {"cell_id": f"{k}|vulkan|q4_K|tg64", "backend": "vulkan", "quant": "q4_K"}
            for k in planning_probe.FROZEN_PROFILES
        ]
        res = impact.classify_impact(
            args.files,
            default_cells,
            shader_dir=REPO_ROOT / "ggml/src/ggml-vulkan/vulkan-shaders",
            seed_key=args.seed,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "pgo-plan":
        print(json.dumps(dispatch_learner.build_host_pgo_bolt_plan(), indent=2))
        return 0

    if args.cmd == "self-test":
        r_rep = replay_battery.run_replay_battery()
        r_inv = planning_probe.inspect_vulkan_source_invariants(REPO_ROOT)
        r_met = metamorphic.run_metamorphic_suite()
        ok = bool(r_rep["ok"] and r_inv["ok"] and r_met["ok"])
        print(json.dumps({"ok": ok, "replay": r_rep, "planning_invariants": r_inv, "metamorphic": r_met}, indent=2))
        return 0 if ok else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
