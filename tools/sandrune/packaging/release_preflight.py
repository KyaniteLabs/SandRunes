#!/usr/bin/env python3
"""One-shot pre-tag release readiness gate for SandRunes.

Catches version drift, unpinned bootstrap defaults, broken release-note links,
GPU OCI runtime smoke regressions, uncached/4-vCPU release workflows, and
optional live org-runner/secret gaps BEFORE pushing a release tag.

Usage:
  python3 tools/sandrune/packaging/release_preflight.py --tag v1.0.1
  python3 tools/sandrune/packaging/release_preflight.py --tag v1.1.0 --check-org-runners --check-secrets --json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
_SANDRUNE_DIR = _THIS_DIR.parent
_REPO_ROOT = _THIS_DIR.parents[2]
for _dir in (str(_THIS_DIR), str(_SANDRUNE_DIR)):
    if _dir not in sys.path:
        sys.path.insert(0, _dir)

import bench_rigor_gate  # noqa: E402
import prepare_release_notes  # noqa: E402

_TAG_RE = re.compile(r"^v([0-9]+\.[0-9]+\.[0-9]+(-[A-Za-z0-9.]+)?)$")


def _record(checks: list[dict[str, Any]], name: str, ok: bool, detail: str, *, severity: str = "fail") -> None:
    checks.append({
        "name": name,
        "status": "PASS" if ok else ("WARN" if severity == "warn" else "FAIL"),
        "detail": detail,
    })


def run_release_preflight(
    repo_root: Path,
    tag: str,
    *,
    repo_slug: str = "KyaniteLabs/SandRunes",
    check_org_runners: bool = False,
    check_secrets: bool = False,
    site_url: str | None = None,
    bench_ledger: Path | None = None,
    require_bench_rigor: bool = False,
) -> dict[str, Any]:
    m = _TAG_RE.match(tag)
    if not m:
        raise ValueError(f"Invalid release tag (expected vX.Y.Z): {tag!r}")
    version = m.group(1)
    checks: list[dict[str, Any]] = []

    # 1. Version parity across all release metadata files
    version_targets: list[tuple[str, str, str]] = [
        ("pkgbuild_version", "tools/sandrune/omarchy/PKGBUILD", rf"(?m)^pkgver={re.escape(version)}(?:\.r|$)"),
        ("pyproject_version", "packaging/pypi/pyproject.toml", rf'(?m)^version\s*=\s*"{re.escape(version)}"$'),
        ("bootstrap_default_version", "tools/sandrune/runtime_bootstrap.py", rf'(?m)^DEFAULT_VERSION\s*=\s*"{re.escape(tag)}"$'),
        ("ios_marketing_version", "mobile/ios/App/project.yml", rf'(?m)^\s*MARKETING_VERSION:\s*"?{re.escape(version)}"?\s*$'),
        ("citation_version", "CITATION.cff", rf'(?m)^version:\s*"{re.escape(version)}"$'),
        ("changelog_heading", "CHANGELOG.md", rf"(?m)^## \[{re.escape(tag)}\]"),
    ]
    for name, rel_path, pattern in version_targets:
        fpath = repo_root / rel_path
        if not fpath.is_file():
            _record(checks, name, False, f"Missing file: {rel_path}")
            continue
        text = fpath.read_text(encoding="utf-8")
        matched = re.search(pattern, text) is not None
        _record(checks, name, matched, f"{rel_path} matches {version}" if matched else f"{rel_path} does not match {version}")

    # 2. runtime_bootstrap manifest exits 0 for DEFAULT_VERSION (catches unpinned-tag regression)
    bootstrap_py = repo_root / "tools/sandrune/runtime_bootstrap.py"
    if bootstrap_py.is_file():
        proc = subprocess.run(
            [sys.executable, str(bootstrap_py), "manifest", "--version", tag],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        ok_boot = proc.returncode == 0
        detail = f"manifest --version {tag} exited {proc.returncode}"
        if not ok_boot and proc.stderr.strip():
            detail = f"{detail}: {proc.stderr.strip().splitlines()[-1]}"
        _record(checks, "runtime_bootstrap_manifest", ok_boot, detail)
    else:
        _record(checks, "runtime_bootstrap_manifest", False, "Missing tools/sandrune/runtime_bootstrap.py")

    # 3. Release notes relative-link rewrite & target existence
    notes_path = repo_root / "docs/sandrune/RELEASE-NOTES.md"
    if notes_path.is_file():
        _rendered, rewritten, missing = prepare_release_notes.rewrite_relative_links(
            notes_path.read_text(encoding="utf-8"),
            repo=repo_slug,
            tag=tag,
            source_rel_dir="docs/sandrune",
            repo_root=repo_root,
        )
        _record(
            checks,
            "release_notes_links",
            len(missing) == 0,
            f"Rewrote {rewritten} relative links with 0 missing targets" if not missing else "; ".join(missing[:5]),
        )
    else:
        _record(checks, "release_notes_links", False, "Missing docs/sandrune/RELEASE-NOTES.md")

    # 4. Dockerfile & OCI smoke-test GPU runtime invariants
    df_path = repo_root / "Dockerfile"
    build_sh_path = repo_root / "packaging/oci/build_image.sh"
    if df_path.is_file() and build_sh_path.is_file():
        df = df_path.read_text(encoding="utf-8")
        bsh = build_sh_path.read_text(encoding="utf-8")
        rocm_idx = df.find("FROM runtime-common AS rocm")
        vulkan_idx = df.find("FROM ${BASE_IMAGE} AS builder-vulkan")
        rocm_stage = df[rocm_idx:vulkan_idx] if rocm_idx >= 0 and vulkan_idx > rocm_idx else ""
        has_rocm_ld = "/opt/rocm/lib" in rocm_stage and "LD_LIBRARY_PATH" in rocm_stage
        _record(
            checks,
            "oci_rocm_ld_library_path",
            has_rocm_ld,
            "Dockerfile rocm stage exports /opt/rocm/lib in LD_LIBRARY_PATH"
            if has_rocm_ld
            else "Dockerfile rocm stage missing /opt/rocm/lib in LD_LIBRARY_PATH (causes exit 127 in smoke test)",
        )
        cuda_idx = df.find("FROM ${CUDA_RUNTIME_IMAGE} AS cuda")
        rocm_bld_idx = df.find("FROM ubuntu:24.04 AS builder-rocm")
        cuda_stage = df[cuda_idx:rocm_bld_idx] if cuda_idx >= 0 and rocm_bld_idx > cuda_idx else ""
        has_cuda_stub_copy = "/opt/sandrunes/cuda-stubs/libcuda.so.1" in cuda_stage
        default_ld_clean = "/opt/sandrunes/cuda-stubs" not in "\n".join(
            ln for ln in cuda_stage.splitlines() if "LD_LIBRARY_PATH" in ln
        )
        has_bsh_stub = "/opt/sandrunes/cuda-stubs" in bsh
        ok_cuda_smoke = has_cuda_stub_copy and default_ld_clean and has_bsh_stub
        _record(
            checks,
            "oci_cuda_stub_smoke_guard",
            ok_cuda_smoke,
            "Dockerfile stages cuda-stubs outside default LD_LIBRARY_PATH and build_image.sh binds it for smoke tests"
            if ok_cuda_smoke
            else "CUDA OCI smoke-test stub wiring incomplete (causes exit 127 on driverless CI runners)",
        )
    else:
        _record(checks, "oci_gpu_smoke_guards", False, "Missing Dockerfile or packaging/oci/build_image.sh")

    # 5. Release & OCI workflow performance + link-rewrite invariants
    rel_wf = repo_root / ".github/workflows/sandrune-release.yml"
    oci_wf = repo_root / ".github/workflows/sandrune-oci.yml"
    if rel_wf.is_file() and oci_wf.is_file():
        rel_txt = rel_wf.read_text(encoding="utf-8")
        oci_txt = oci_wf.read_text(encoding="utf-8")
        has_notes_prep = "prepare_release_notes.py" in rel_txt
        _record(
            checks,
            "release_workflow_notes_rewrite",
            has_notes_prep,
            "sandrune-release.yml rewrites relative RELEASE-NOTES links via prepare_release_notes.py"
            if has_notes_prep
            else "sandrune-release.yml publishes raw RELEASE-NOTES.md with broken relative links",
        )
        has_fast_gpu = (
            ("blacksmith-8vcpu-ubuntu-2404" in rel_txt or "blacksmith-16vcpu-ubuntu-2404" in rel_txt)
            and "CMAKE_CUDA_COMPILER_LAUNCHER=ccache" in rel_txt
            and "CMAKE_HIP_COMPILER_LAUNCHER=ccache" in rel_txt
            and ("blacksmith-8vcpu-ubuntu-2404" in oci_txt or "blacksmith-16vcpu-ubuntu-2404" in oci_txt)
        )
        _record(
            checks,
            "release_gpu_runner_and_ccache",
            has_fast_gpu,
            "CUDA/ROCm release and OCI workflows use Blacksmith Linux runners with GPU ccache"
            if has_fast_gpu
            else "CUDA/ROCm release or OCI workflow missing Blacksmith Linux runner or GPU ccache",
        )
        paid_non_linux = []
        for wf in sorted((repo_root / ".github/workflows").glob("*.yml")):
            wf_txt = wf.read_text(encoding="utf-8")
            if "blacksmith-" in wf_txt and ("-macos-" in wf_txt or "-windows-" in wf_txt):
                paid_non_linux.append(wf.name)
        _record(
            checks,
            "zero_paid_macos_windows_runners",
            not paid_non_linux,
            "No workflows use paid Blacksmith macOS/Windows runners (free public GitHub runners active)"
            if not paid_non_linux
            else f"Paid Blacksmith macOS/Windows runner found in: {', '.join(paid_non_linux)}",
        )
    else:
        _record(checks, "release_workflows_present", False, "Missing sandrune-release.yml or sandrune-oci.yml")

    # 6. Optional live org runner inventory check (warns if idle faster Blacksmith runners exist)
    if check_org_runners:
        org = repo_slug.split("/", 1)[0]
        proc = subprocess.run(
            ["gh", "api", f"orgs/{org}/actions/runner-groups", "-q", ".runner_groups[].name"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            groups = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            has_bs16 = any("blacksmith-16vcpu" in g for g in groups)
            _record(
                checks,
                "org_runner_inventory",
                has_bs16,
                f"Detected {len(groups)} org runner groups (blacksmith-16vcpu available={has_bs16})",
                severity="warn",
            )
        else:
            _record(checks, "org_runner_inventory", False, "Unable to query org runner groups via gh api", severity="warn")

    # 7. Optional repo secret check (warns if HOMEBREW_TAP_TOKEN is unset so operators know before tagging)
    if check_secrets:
        proc = subprocess.run(
            ["gh", "secret", "list", "--repo", repo_slug],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            has_tap_tok = "HOMEBREW_TAP_TOKEN" in proc.stdout
            _record(
                checks,
                "homebrew_tap_token_secret",
                has_tap_tok,
                "HOMEBREW_TAP_TOKEN secret configured for zero-touch Homebrew sync"
                if has_tap_tok
                else "HOMEBREW_TAP_TOKEN not set; Homebrew tap will require post-release manual sync",
                severity="warn",
            )
        else:
            _record(checks, "homebrew_tap_token_secret", False, "Unable to list repo secrets via gh", severity="warn")

    # 8. Optional org-wide public-claims-gate check (offline or live against site_url)
    gate_path = Path(os.environ.get("PUBLIC_CLAIMS_GATE", str(Path.home() / ".agents/bin/public-claims-gate.py")))
    if gate_path.is_file():
        cmd = [sys.executable, str(gate_path), "--repo", str(repo_root), "--version", version]
        if site_url:
            cmd.extend(["--site-url", site_url])
        else:
            cmd.append("--offline")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        out_line = (proc.stdout.strip() or proc.stderr.strip() or f"rc={proc.returncode}").splitlines()[-1]
        _record(checks, "public_claims_gate", proc.returncode == 0, out_line)

    # 9. Optional release benchmark rigor gate
    if bench_ledger is not None or require_bench_rigor:
        ledger_path = (
            Path(bench_ledger)
            if bench_ledger is not None
            else repo_root / "docs" / "sandrune" / "receipts" / f"release_{tag}_rigor.json"
        )
        if not ledger_path.is_file():
            _record(
                checks,
                "bench_rigor_gate",
                False,
                f"MISSING_BENCH_LEDGER: {ledger_path} does not exist",
            )
        else:
            try:
                suite_data = json.loads(ledger_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                _record(
                    checks,
                    "bench_rigor_gate",
                    False,
                    f"INVALID_BENCH_LEDGER_JSON: could not load {ledger_path}: {exc}",
                )
            else:
                res = bench_rigor_gate.validate_suite(suite_data, mode="release", git_repo=repo_root)
                if res["ok"]:
                    detail = f"PASS {ledger_path.name} ({res['n_cells']} cells, 0 violations)"
                else:
                    codes = ", ".join(res["codes"]) if res["codes"] else "UNKNOWN"
                    detail = f"FAIL {ledger_path.name}: {codes} ({res['n_violations']} violation(s))"
                _record(checks, "bench_rigor_gate", bool(res["ok"]), detail)

    failed = [c for c in checks if c["status"] == "FAIL"]
    warnings = [c for c in checks if c["status"] == "WARN"]
    return {
        "tag": tag,
        "version": version,
        "passed": len(failed) == 0,
        "total_checks": len(checks),
        "failed_count": len(failed),
        "warning_count": len(warnings),
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="One-shot pre-tag release readiness gate for SandRunes.")
    parser.add_argument("--tag", required=True, help="Target release tag (e.g. v1.0.1)")
    parser.add_argument("--repo", default="KyaniteLabs/SandRunes", help="GitHub OWNER/REPO")
    parser.add_argument("--repo-root", type=Path, default=_REPO_ROOT, help="Repository root")
    parser.add_argument("--site-url", default=None, help="Optional live website URL for public-claims-gate")
    parser.add_argument("--check-org-runners", action="store_true", help="Query GitHub org runner groups via gh api")
    parser.add_argument("--check-secrets", action="store_true", help="Check HOMEBREW_TAP_TOKEN secret presence via gh")
    parser.add_argument("--bench-ledger", type=Path, default=None, help="Path to release sandrunes.rigor_suite.v1 JSON to validate via bench_rigor_gate")
    parser.add_argument("--require-bench-rigor", action="store_true", help="Require release bench_rigor_gate PASS (defaults to docs/sandrune/receipts/release_<tag>_rigor.json)")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args(argv)

    report = run_release_preflight(
        args.repo_root.resolve(),
        args.tag,
        repo_slug=args.repo,
        check_org_runners=args.check_org_runners,
        check_secrets=args.check_secrets,
        site_url=args.site_url,
        bench_ledger=args.bench_ledger,
        require_bench_rigor=args.require_bench_rigor,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for item in report["checks"]:
            print(f"[{item['status']}] {item['name']}: {item['detail']}")
        verdict = "PASS" if report["passed"] else "FAIL"
        print(
            f"=== RELEASE PREFLIGHT {verdict}: "
            f"{report['total_checks'] - report['failed_count']}/{report['total_checks']} passed, "
            f"{report['failed_count']} failed, {report['warning_count']} warning(s) ==="
        )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
