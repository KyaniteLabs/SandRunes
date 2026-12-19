#!/usr/bin/env python3
"""
Deterministic Sandrune pre-PR / pre-release preflight guardrail.

Catches mechanical regressions before code review:
  1. Formal verification suite (tools/sandrune/verify_formal.py)
  2. Python AST + pyflakes lint on tools/sandrune/*.py and CLI/TUI scripts
  3. Shell syntax check on tools/sandrune/omarchy/PKGBUILD
  4. README.md dash hygiene (0 em-dashes, 0 en-dashes)
  5. Version consistency across PKGBUILD, README.md, CHANGELOG.md, INDEX.md, llms.txt, docs/sandrune/llms.txt
  6. Formal check count consistency across docs vs live verify_formal.py output
  7. IQ4_XS prescale constant sync between mul_mat_vec_iq4_xs.comp and docs
  8. Internal sprint-label leak check across public docs
  9. git diff --check and ASCII-only check on added C/C++/GLSL lines

Usage:
  python3 tools/sandrune/preflight_check.py [--skip-formal] [--base main]
"""

from __future__ import annotations

import argparse
import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY_FILES = [
    REPO / "tools/sandrune/local_stt.py",
    REPO / "tools/sandrune/test_local_stt.py",
    REPO / "tools/sandrune/sandrune",
    REPO / "tools/sandrune/sandrune-tui",
    REPO / "tools/sandrune/code_mode.py",
    REPO / "tools/sandrune/mesh.py",
    REPO / "tools/sandrune/mcp_bridge.py",
    REPO / "tools/sandrune/test_mesh.py",
    REPO / "tools/sandrune/test_unified_chat_and_mcp.py",
    REPO / "tools/sandrune/ui_server.py",
    REPO / "tools/sandrune/model_recommender.py",
    REPO / "tools/sandrune/roofline_ceiling.py",
    REPO / "tools/sandrune/test_inference_levers.py",
    REPO / "tools/sandrune/bench_matrix.py",
    REPO / "tools/sandrune/bench_memory_roof.py",
    REPO / "tools/sandrune/bench_metal_roof.py",
    REPO / "tools/sandrune/bench_cuda_roof.py",
    REPO / "tools/sandrune/test_code_mode.py",
    REPO / "tools/sandrune/test_ui_code_mode.py",
    REPO / "tools/sandrune/test_sandrune_ui_and_tui.py",
    REPO / "tools/sandrune/test_tui_design.py",
    REPO / "tools/sandrune/test_model_recommender.py",
    REPO / "tools/sandrune/test_bench_matrix.py",
    REPO / "tools/sandrune/test_bench_memory_roof.py",
    REPO / "tools/sandrune/test_bench_metal_roof.py",
    REPO / "tools/sandrune/test_bench_cuda_roof.py",
    REPO / "tools/sandrune/verify_formal.py",
    REPO / "tools/sandrune/verify_fwht_kq.py",
    REPO / "tools/sandrune/verify_q4_0_sb8.py",
    REPO / "tools/sandrune/verify_q5_0_fp16.py",
    REPO / "tools/sandrune/verify_iq3_dp4a.py",
    REPO / "tools/sandrune/verify_mxfp4_sb16.py",
    REPO / "tools/sandrune/verify_batch3.py",
    REPO / "tools/sandrune/verify_gdn_chunk16.py",
    REPO / "tools/sandrune/verify_agx_pipeline.py",
    REPO / "tools/sandrune/verify_vk_fusion.py",
    REPO / "tools/sandrune/verify_qwen4_1m_wins.py",
    REPO / "tools/sandrune/preflight_check.py",
]
PUBLIC_DOCS = [
    REPO / "README.md",
    REPO / "BENCHMARKS.md",
    REPO / "CHANGELOG.md",
    REPO / "AGENTS.md",
    REPO / "llms.txt",
    REPO / "docs/sandrune/INDEX.md",
    REPO / "docs/sandrune/llms.txt",
    REPO / "docs/sandrune/REVIEW-CHECKLIST.md",
]


def run(cmd: list[str], cwd: Path = REPO) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)


def fail(errors: list[str], msg: str) -> None:
    errors.append(msg)
    print(f"[FAIL] {msg}")


def ok(msg: str) -> None:
    print(f"[PASS] {msg}")


def check_python_syntax_and_lint(errors: list[str]) -> None:
    for p in PY_FILES:
        try:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except SyntaxError as exc:
            fail(errors, f"Python syntax error in {p.relative_to(REPO)}: {exc}")
            return
    ok(f"Python AST parse ({len(PY_FILES)} files)")

    if shutil.which("pyflakes"):
        cmd = ["pyflakes", *[str(p) for p in PY_FILES]]
    elif shutil.which("uv"):
        cmd = ["uv", "run", "--no-project", "--with", "pyflakes", "pyflakes", *[str(p) for p in PY_FILES]]
    else:
        print("[SKIP] pyflakes not available on PATH and uv not found")
        return

    res = run(cmd)
    if res.returncode != 0:
        fail(errors, f"pyflakes failed:\n{res.stdout}{res.stderr}".strip())
    else:
        ok(f"pyflakes clean ({len(PY_FILES)} files)")


def check_pkgbuild(errors: list[str]) -> str | None:
    pkgbuild = REPO / "tools/sandrune/omarchy/PKGBUILD"
    res = run(["bash", "-n", str(pkgbuild)])
    if res.returncode != 0:
        fail(errors, f"PKGBUILD syntax error: {res.stderr.strip()}")
        return None
    text = pkgbuild.read_text(encoding="utf-8")
    m = re.search(r"^pkgver=([0-9]+\.[0-9]+\.[0-9]+)", text, re.M)
    if not m:
        fail(errors, "PKGBUILD missing semver pkgver=X.Y.Z")
        return None
    ver = m.group(1)
    ok(f"PKGBUILD syntax OK (pkgver base {ver})")
    return ver


def check_formal(errors: list[str], skip_formal: bool) -> int | None:
    if skip_formal:
        print("[SKIP] verify_formal.py (--skip-formal)")
        return None
    script = REPO / "tools/sandrune/verify_formal.py"
    if shutil.which("uv"):
        cmd = [
            "uv", "run", "--no-project",
            "--with", "z3-solver", "--with", "hypothesis", "--with", "sympy",
            "python3", str(script),
        ]
    else:
        cmd = [sys.executable, str(script)]
    env_res = subprocess.run(
        cmd, cwd=REPO, text=True, capture_output=True,
        env={**__import__("os").environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    if env_res.returncode != 0:
        fail(errors, f"verify_formal.py failed:\n{env_res.stdout}\n{env_res.stderr}".strip())
        return None
    m = re.search(r"ALL (\d+) CHECKS PASSED", env_res.stdout)
    count = int(m.group(1)) if m else None
    ok(f"verify_formal.py ({count}/{count} PASS)" if count else "verify_formal.py PASS")

    for extra_rel in (
        "tools/sandrune/verify_fwht_kq.py",
        "tools/sandrune/verify_q4_0_sb8.py",
        "tools/sandrune/verify_q5_0_fp16.py",
        "tools/sandrune/verify_iq3_dp4a.py",
        "tools/sandrune/verify_mxfp4_sb16.py",
        "tools/sandrune/verify_batch3.py",
        "tools/sandrune/verify_gdn_chunk16.py",
        "tools/sandrune/verify_agx_pipeline.py",
        "tools/sandrune/verify_vk_fusion.py",
        "tools/sandrune/verify_qwen4_1m_wins.py",
    ):
        extra = REPO / extra_rel
        if shutil.which("uv"):
            ecmd = [
                "uv", "run", "--no-project",
                "--with", "z3-solver", "--with", "hypothesis", "--with", "sympy", "--with", "numpy",
                "python3", str(extra),
            ]
        else:
            ecmd = [sys.executable, str(extra)]
        eres = subprocess.run(
            ecmd, cwd=REPO, text=True, capture_output=True,
            env={**__import__("os").environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        if eres.returncode != 0:
            fail(errors, f"{extra.name} failed:\n{eres.stdout}\n{eres.stderr}".strip())
        else:
            ok(f"{extra.name} PASS")
    return count


def check_readme_dashes(errors: list[str]) -> None:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    em = readme.count("\u2014")
    en = readme.count("\u2013")
    if em or en:
        fail(errors, f"README.md contains disallowed dashes: em={em}, en={en}")
    else:
        ok("README.md dash hygiene (em=0, en=0)")


def check_doc_sync(errors: list[str], pkg_ver: str | None, formal_count: int | None) -> None:
    # Version presence across primary release docs
    if pkg_ver:
        ver_tag = f"v{pkg_ver}"
        for rel in ("README.md", "CHANGELOG.md", "docs/sandrune/INDEX.md", "llms.txt", "docs/sandrune/llms.txt"):
            txt = (REPO / rel).read_text(encoding="utf-8")
            if ver_tag not in txt:
                fail(errors, f"{rel} missing current release tag {ver_tag}")
        ok(f"Release version {ver_tag} synced across primary docs")

    # Formal check count sync
    if formal_count is not None:
        pat = re.compile(rf"\b{formal_count}\s*/\s*{formal_count}\b")
        for rel in ("README.md", "AGENTS.md", "docs/sandrune/INDEX.md", "docs/sandrune/llms.txt"):
            txt = (REPO / rel).read_text(encoding="utf-8")
            if not pat.search(txt):
                fail(errors, f"{rel} missing formal check count {formal_count}/{formal_count}")
        ok(f"Formal check count {formal_count}/{formal_count} synced across docs")

    # IQ4_XS prescale constant sync vs live shader
    iq4_shader = (REPO / "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iq4_xs.comp").read_text(encoding="utf-8")
    if "0.0625" in iq4_shader and "* 16.0" in iq4_shader:
        for rel in ("README.md", "docs/sandrune/INDEX.md", "llms.txt", "docs/sandrune/llms.txt"):
            txt = (REPO / rel).read_text(encoding="utf-8")
            if re.search(r"IQ4_XS[^\n]*1/128", txt):
                fail(errors, f"{rel} has stale IQ4_XS 1/128 reference (shader uses 1/16)")
        ok("IQ4_XS prescale constant (1/16) synced across shader and docs")

    # Internal sprint-label and fleet-runbook leak scan
    leak_pat = re.compile(
        r"\bWave\s+[0-9]+[A-Z]?\b|tailscale\s+status|t3_environment_links|~/.ssh/config"
        r"|Astra\s+6\.3|GLM\s+5\.4|DeepSeek\s+V4\.1|keep\s+Claude\s+Opus\s+off",
        re.IGNORECASE,
    )
    for p in PUBLIC_DOCS:
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        m = leak_pat.search(txt)
        if m:
            fail(errors, f"Internal label or fleet ref '{m.group(0)}' leaked in {p.relative_to(REPO)}")
    ok("No internal sprint labels or fleet refs in public docs")


def check_structural_invariants(errors: list[str], pkg_ver: str | None) -> None:
    # 1. Verify mobile/ios/App/project.yml MARKETING_VERSION matches PKGBUILD pkgver
    ios_proj = REPO / "mobile/ios/App/project.yml"
    if pkg_ver and ios_proj.is_file():
        m_ios = re.search(
            r'^\s*MARKETING_VERSION:\s*"?([0-9]+\.[0-9]+\.[0-9]+)"?',
            ios_proj.read_text(encoding="utf-8"),
            re.M,
        )
        if not m_ios or m_ios.group(1) != pkg_ver:
            fail(
                errors,
                f"mobile/ios/App/project.yml MARKETING_VERSION ({m_ios.group(1) if m_ios else 'missing'}) != PKGBUILD {pkg_ver}",
            )
        else:
            ok(f"iOS MARKETING_VERSION {pkg_ver} synced with PKGBUILD")

    # 2. Verify PKGBUILD installs all shipped runtime Python modules & UI asset
    pkgbuild_txt = (REPO / "tools/sandrune/omarchy/PKGBUILD").read_text(encoding="utf-8")
    required_pkg_assets = (
        "tools/sandrune/model_recommender.py",
        "tools/sandrune/code_mode.py",
        "tools/sandrune/mesh.py",
        "tools/sandrune/mcp_bridge.py",
        "tools/sandrune/ui_server.py",
        "tools/sandrune/ui_assets/index.html",
        "tools/sandrune/local_stt.py",
        "tools/sandrune/bench_matrix.py",
        "tools/sandrune/sandrune_evolve.py",
    )
    missing_pkg = [a for a in required_pkg_assets if a not in pkgbuild_txt]
    if missing_pkg:
        fail(errors, f"PKGBUILD missing shipped runtime asset(s): {', '.join(missing_pkg)}")
    else:
        ok(f"PKGBUILD packages all {len(required_pkg_assets)} required runtime assets")

    # 3. Verify all GitHub Actions workflows pin external actions to 40-hex SHAs & declare permissions
    wf_dir = REPO / ".github/workflows"
    if wf_dir.is_dir():
        wf_issues: list[str] = []
        for wf in sorted(wf_dir.glob("*.yml")):
            txt = wf.read_text(encoding="utf-8")
            if not re.search(r"^permissions:", txt, re.M):
                wf_issues.append(f"{wf.name}: missing top-level permissions:")
            for m in re.finditer(r"^\s*-?\s*uses:\s*([^\s#]+)", txt, re.M):
                ref = m.group(1).strip().strip("'\"")
                if ref.startswith("./"):
                    continue
                if not re.search(r"@[0-9a-f]{40}$", ref):
                    wf_issues.append(f"{wf.name}: unpinned action '{ref}'")
        if wf_issues:
            fail(errors, "GitHub workflow supply-chain check failed:\n  " + "\n  ".join(wf_issues))
        else:
            ok("GitHub Actions workflows SHA-pinned with explicit permissions")

    # 4. AST-verify loopback-only guard invariants in ui_server.py
    ui_srv = REPO / "tools/sandrune/ui_server.py"
    if ui_srv.is_file():
        tree = ast.parse(ui_srv.read_text(encoding="utf-8"), filename=str(ui_srv))
        fn_calls: dict[str, set[str]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
                attrs = {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
                fn_calls[node.name] = names | attrs
        ui_issues: list[str] = []
        if "_is_loopback_bind_host" not in fn_calls.get("create_ui_server", set()):
            ui_issues.append("create_ui_server missing _is_loopback_bind_host check")
        for handler in ("_handle_read", "_handle_code_post", "_handle_chat_stream", "_handle_peers_post", "_handle_stt"):
            syms = fn_calls.get(handler, set())
            if "_is_loopback_peer" not in syms and "client_address" not in syms:
                ui_issues.append(f"{handler} missing loopback peer check")
        if ui_issues:
            fail(errors, "ui_server.py loopback invariant check failed: " + "; ".join(ui_issues))
        else:
            ok("ui_server.py loopback bind & peer invariants verified by AST")

    # 5. Keep AGENTS.md under 25 KB so harness context loading never truncates verification gates
    agents_md = REPO / "AGENTS.md"
    if agents_md.is_file():
        sz = agents_md.stat().st_size
        if sz > 25000:
            fail(errors, f"AGENTS.md is {sz} bytes (> 25000 limit; move historical reference to docs/sandrune/)")
        else:
            ok(f"AGENTS.md size OK ({sz} bytes <= 25000)")


def check_git_diff_and_ascii(errors: list[str], base: str) -> None:
    ref_res = run(["git", "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}"])
    if ref_res.returncode != 0:
        fail(errors, f"Invalid --base git ref: {base}")
        return

    diff_check_cmds = [["git", "diff", "--check"], ["git", "diff", "--cached", "--check"]]
    if base != "HEAD":
        diff_check_cmds.insert(0, ["git", "diff", "--check", base, "HEAD"])
    for cmd in diff_check_cmds:
        res = run(cmd)
        if res.returncode != 0:
            fail(errors, f"{' '.join(cmd)} failed:\n{res.stdout}{res.stderr}".strip())
            return
    ok(f"git diff --check clean (base={base})")

    # Check added C/C++/GLSL lines strictly against validated base ref
    diff_res = run(["git", "diff", "-U0", base, "--", "*.c", "*.cpp", "*.h", "*.hpp", "*.comp", "*.glsl"])
    if diff_res.returncode != 0:
        fail(errors, f"git diff -U0 {base} failed:\n{diff_res.stderr}".strip())
        return

    bad_files: list[str] = []
    cur_file = ""
    for line in diff_res.stdout.splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:]
        elif line.startswith("+") and not line.startswith("+++"):
            if any(ord(ch) >= 128 for ch in line):
                bad_files.append(f"{cur_file}: {line[1:].strip()[:80]}")
    if bad_files:
        fail(errors, "Non-ASCII characters added in C/C++/GLSL:\n  " + "\n  ".join(bad_files[:10]))
    else:
        ok("Added C/C++/GLSL lines are strictly ASCII")


def main() -> int:
    ap = argparse.ArgumentParser(description="Sandrune deterministic preflight check")
    ap.add_argument("--skip-formal", action="store_true", help="Skip verify_formal.py")
    ap.add_argument("--base", default="HEAD", help="Git ref for C/C++/GLSL ASCII diff check (default: HEAD)")
    args = ap.parse_args()

    errors: list[str] = []
    check_python_syntax_and_lint(errors)
    pkg_ver = check_pkgbuild(errors)
    formal_count = check_formal(errors, args.skip_formal)
    check_readme_dashes(errors)
    check_doc_sync(errors, pkg_ver, formal_count)
    check_structural_invariants(errors, pkg_ver)
    check_git_diff_and_ascii(errors, args.base)

    if errors:
        print(f"\nPREFLIGHT FAILED ({len(errors)} issue(s))")
        return 1
    print("\n=== SANDRUNE PREFLIGHT: ALL CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
