#!/usr/bin/env python3
"""
SP-07 verifier: opt-in draft/target placement lever in `sandrune serve`.

Layers:
  1. Source-bound structural checks on tools/sandrune/sandrune: the
     --spec-draft-place flag, SANDRUNE_SPEC_DRAFT_PLACE in SANDRUNE_OVERRIDE_VARS,
     the -devd/-ngld wiring in cmd_serve, and the preflight registration.
  2. Behavioural checks of _place_spec_draft on synthetic device inventories:
     every placement resolves to a legal -devd token, second-gpu never selects
     the target device, fit and "no second GPU" refusals, env fallback, and the
     default (lever off) leaves -devd absent.

Exits 0 only when every check passes. ASCII-only.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CLI = REPO / "tools/sandrune/sandrune"
PREFLIGHT = REPO / "tools/sandrune/preflight_check.py"

FAILURES: list[str] = []


def check(cond: bool, msg: str) -> None:
    if cond:
        print(f"  [PASS] {msg}")
    else:
        FAILURES.append(msg)
        print(f"  [FAIL] {msg}")


def expect_exit(fn, *args) -> str:
    try:
        fn(*args)
    except SystemExit as exc:
        return str(exc)
    return ""


def load_cli():
    loader = importlib.machinery.SourceFileLoader("sandrune_cli_sp07_test", str(CLI))
    spec = importlib.util.spec_from_loader("sandrune_cli_sp07_test", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def check_sources() -> None:
    print("[1] source contracts")
    src = CLI.read_text(encoding="utf-8")
    check(re.search(r'^\s*"SANDRUNE_SPEC_DRAFT_PLACE",$', src, re.M) is not None,
          "SANDRUNE_SPEC_DRAFT_PLACE listed in SANDRUNE_OVERRIDE_VARS")
    m = re.search(r"^SANDRUNE_OVERRIDE_VARS = \((.*?)^\)", src, re.S | re.M)
    check(m is not None and "SANDRUNE_SPEC_DRAFT_PLACE" in m.group(1),
          "env var lives inside the SANDRUNE_OVERRIDE_VARS tuple")
    check(re.search(r'ps(?:_spec)?\.add_argument\("--spec-draft-place", default=None, choices=list\(SERVE_SPEC_DRAFT_PLACEMENTS\)', src) is not None,
          "--spec-draft-place registered on the serve parser with default None (opt-in)")
    check(re.search(r'^SERVE_SPEC_DRAFT_PLACEMENTS = \("auto", "gpu", "second-gpu", "cpu"\)$', src, re.M) is not None,
          "placement vocabulary is exactly auto, gpu, second-gpu, cpu")
    check('"-devd"' in src and "draft_args.extend" in src, "cmd_serve emits -devd from the resolved placement")
    check('ERROR: --spec-draft-place requires --draft-model' in src, "lever refuses to run without --draft-model")
    check('"--spec-draft-device"' not in src and '"--device-draft"' not in src,
          "placement is the only route to the draft device flag (no conflicting alias)")
    pf = PREFLIGHT.read_text(encoding="utf-8")
    check(
        '"tools/sandrune/verify_spec_draft_placement.py",' in pf
        or ('def discover_formal_scripts(' in pf and '.glob("verify_*.py")' in pf),
        "verifier registered or auto-discovered in preflight_check.py",
    )


def check_behavior(mod) -> None:
    print("[2] placement behaviour")
    hybrid = {"selected_id": "Vulkan0", "all_devices": [
        {"id": "Vulkan0", "name": "target", "free_mib": 8000},
        {"id": "Vulkan1", "name": "spare-small", "free_mib": 700},
        {"id": "Vulkan2", "name": "spare-big", "free_mib": 1500},
        {"id": "CPU", "name": "cpu", "free_mib": 0},
    ]}
    uma = {"selected_id": "MTL0", "all_devices": [{"id": "MTL0", "name": "uma", "free_mib": 16000}]}
    legal = {"auto", "gpu", "second-gpu", "cpu"}

    for place in mod.SERVE_SPEC_DRAFT_PLACEMENTS:
        res = mod._place_spec_draft(place, hybrid, "auto", 500)
        check(res["placement"] in legal, f"{place}: placement in vocabulary")
        dev = res["device"]
        check(dev is None or dev == "none" or re.fullmatch(r"(Vulkan|MTL)\d+", dev) is not None,
              f"{place}: -devd token legal ({dev!r})")

    res = mod._place_spec_draft("second-gpu", hybrid, "auto", 500)
    check(res["device"] == "Vulkan2", "second-gpu picks the spare GPU with the most free memory")
    check(res["device"] != hybrid["selected_id"], "second-gpu never selects the target device")
    res = mod._place_spec_draft("second-gpu", hybrid, "Vulkan2", 500)
    check(res["device"] == "Vulkan0", "second-gpu avoids an explicitly selected target (-dev Vulkan2)")

    res = mod._place_spec_draft("auto", hybrid, "auto", 500)
    check(res["placement"] == "second-gpu", "auto prefers a fitting second GPU")
    res = mod._place_spec_draft("auto", hybrid, "auto", 1000)
    check(res["placement"] == "cpu", "auto falls back to CPU when the drafter cannot fit the spare GPU")
    res = mod._place_spec_draft("auto", hybrid, "auto", 4000)
    check(res["placement"] == "gpu", "auto stays on the target GPU when the drafter fits neither spare GPU nor CPU")
    res = mod._place_spec_draft("auto", uma, "auto", 500)
    check(res["placement"] == "cpu" and res["device"] == "none",
          "auto on single-GPU UMA with a small drafter goes to CPU (-devd none)")
    res = mod._place_spec_draft("auto", uma, "auto", 4 * mod.SERVE_SPEC_DRAFT_CPU_MAX_MIB)
    check(res["placement"] == "gpu", "auto on UMA with a large drafter stays on the target GPU")
    res = mod._place_spec_draft("gpu", uma, "auto", 500)
    check(res["placement"] == "gpu" and res["device"] == "MTL0", "gpu placement pins the selected target device")

    err = expect_exit(mod._place_spec_draft, "second-gpu", uma, "auto", 500)
    check(err.startswith("ERROR: --spec-draft-place second-gpu needs a second GPU"), "second-gpu refuses single-GPU hosts")
    err = expect_exit(mod._place_spec_draft, "second-gpu", hybrid, "auto", 1000)
    check(err.startswith("ERROR: --spec-draft-place second-gpu: Vulkan2 has 1500 MiB free"), "second-gpu refuses when it does not fit")

    cpu = mod._place_spec_draft("cpu", hybrid, "auto", 500)
    check(cpu["device"] == "none" and cpu["draft_threads"] >= 1, "cpu placement uses -devd none and a thread default")

    print("[3] opt-in default and env fallback")
    class _Args:
        spec_draft_place = None
    os.environ.pop("SANDRUNE_SPEC_DRAFT_PLACE", None)
    check(mod._spec_draft_place_arg(_Args()) is None, "lever off by default (no flag, no env)")
    os.environ["SANDRUNE_SPEC_DRAFT_PLACE"] = "CPU"
    check(mod._spec_draft_place_arg(_Args()) == "cpu", "env value is case-insensitive")
    os.environ["SANDRUNE_SPEC_DRAFT_PLACE"] = "tpu"
    err = expect_exit(mod._spec_draft_place_arg, _Args())
    check(err.startswith("ERROR: invalid --spec-draft-place 'tpu'"), "invalid env value is refused")
    os.environ.pop("SANDRUNE_SPEC_DRAFT_PLACE", None)

    src = CLI.read_text(encoding="utf-8")
    check('lv["spec_place"] = place' in src and 'if place is not None and not has_draft' in src,
          "levers record spec_place and gate it on --draft-model")


def main() -> int:
    for path in (Path(__file__),):
        text = path.read_text(encoding="utf-8")
        bad = sorted({ch for ch in text if ord(ch) > 127})
        if bad:
            print(f"non-ASCII characters in {path.name}: {bad}")
            return 1
    check_sources()
    check_behavior(load_cli())
    if FAILURES:
        print(f"\nverify_spec_draft_placement: FAILED ({len(FAILURES)} issue(s))")
        return 1
    print("\nverify_spec_draft_placement: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
