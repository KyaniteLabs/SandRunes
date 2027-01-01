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
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request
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


def _published_baseline(repo_root: Path, repo_slug: str, tag: str) -> str:
    api_base = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    url = f"{api_base}/repos/{repo_slug}/releases?per_page=100"
    headers = {"User-Agent": "sandrunes-release-preflight"}
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as response:
        releases = json.load(response)
    stable = [r for r in releases if not r["draft"] and not r["prerelease"] and r.get("published_at")
              and r["tag_name"] != tag and re.fullmatch(r"v\d+\.\d+\.\d+", r["tag_name"])]
    if not stable:
        raise ValueError("No prior public stable release found")
    prior = max(stable, key=lambda r: r["published_at"])["tag_name"]
    subprocess.run(["git", "fetch", "--no-tags", "origin", f"refs/tags/{prior}"],
                   cwd=repo_root, check=True, capture_output=True, text=True, timeout=60)
    return subprocess.check_output(
        ["git", "rev-parse", "--verify", "FETCH_HEAD^{commit}"], cwd=repo_root, text=True,
    ).strip()


def _verified_counter_tags(cell: dict[str, Any]) -> set[str]:
    """Require per-run candidate observations, independent of workload token counts."""
    proof = cell.get("runtime_counter_proof")
    rows = cell.get("raw_pair_observations")
    if cell.get("host_unconfounded") is not True or not isinstance(proof, dict) or not isinstance(rows, list):
        return set()
    candidate = [row for row in rows if isinstance(row, dict) and row.get("arm") == "candidate"]
    # Each ABCCBA pair contains two candidate runs. Both must activate the feature.
    n = cell["n_pairs"]
    if len(candidate) != 2 * n:
        return set()
    for i, row in enumerate(candidate):
        if type(row.get("pair")) is not int or row["pair"] != i // 2 or not isinstance(row.get("runtime_counters"), dict):
            return set()
    verified = set()
    for tag in cell.get("exercised_tags", []):
        if not isinstance(tag, str):
            continue
        counts = proof.get(tag)
        if not isinstance(counts, list) or len(counts) != n or not all(type(v) is int and v > 0 for v in counts):
            continue
        runs = [row["runtime_counters"].get(tag) for row in candidate]
        if all(type(v) is int and v > 0 for v in runs) and counts == [min(a, b) for a, b in zip(runs[::2], runs[1::2])]:
            verified.add(tag)
    return verified


_RECEIPT_ONLY_PREFIXES = ("docs/sandrune/receipts/",)
_RECEIPT_ONLY_FILES = frozenset({"docs/sandrune/RELEASE-NOTES.md", "CHANGELOG.md"})


def _waiver_tag(entry: dict[str, Any]) -> str:
    return str(entry.get("tag") or entry.get("surface") or "").strip()


def _tree_sha_excluding_receipts(repo_root: Path, commit_sha: str) -> str:
    """Hash git tree entries excluding receipt dirs and release docs for non-circular binding."""
    out = subprocess.check_output(
        ["git", "-C", str(repo_root), "ls-tree", "-r", "--full-tree", commit_sha],
        text=True,
        timeout=30,
    )
    filtered = [
        ln for ln in out.splitlines()
        if ln
        and not ln.split("\t", 1)[-1].startswith(_RECEIPT_ONLY_PREFIXES)
        and ln.split("\t", 1)[-1] not in _RECEIPT_ONLY_FILES
    ]
    return hashlib.sha256("\n".join(filtered).encode("utf-8")).hexdigest()


def _verify_receipt_provenance(
    repo_root: Path,
    head_sha: str,
    candidate_sha: str,
    suite: dict[str, Any],
) -> tuple[bool, str]:
    """Allow direct tag equality OR a strictly descending receipt-only commit / matching source tree."""
    if bench_rigor_gate._shas_match(head_sha, candidate_sha):
        return True, f"direct match {candidate_sha}"
    anc = subprocess.run(
        ["git", "-C", str(repo_root), "merge-base", "--is-ancestor", candidate_sha, head_sha],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if anc.returncode != 0:
        return False, f"candidate {candidate_sha} is not HEAD {head_sha} or an ancestor of it"
    bound_tree = suite.get("candidate_source_tree_sha")
    if isinstance(bound_tree, str) and bench_rigor_gate._HEX64_RE.fullmatch(bound_tree):
        try:
            cand_tree = _tree_sha_excluding_receipts(repo_root, candidate_sha)
            head_tree = _tree_sha_excluding_receipts(repo_root, head_sha)
        except (OSError, subprocess.SubprocessError) as exc:
            return False, f"cannot compute source_tree_sha for {candidate_sha}..{head_sha}: {exc}"
        if cand_tree != bound_tree:
            return False, f"source_tree_sha mismatch on candidate: cand={cand_tree[:12]} != suite={bound_tree[:12]}"
        if head_tree != bound_tree:
            return False, f"source_tree_sha mismatch on head: head={head_tree[:12]} != suite={bound_tree[:12]}"
        return True, f"source_tree_sha match ({bound_tree[:12]})"
    # Non-circular post-bench commit: candidate_sha is an ancestor of head_sha and
    # diff touches only docs/sandrune/receipts/ or release docs.
    diff_out = subprocess.check_output(
        ["git", "-C", str(repo_root), "diff", "--name-only", f"{candidate_sha}..{head_sha}"],
        text=True,
        timeout=30,
    )
    changed = [ln.strip() for ln in diff_out.splitlines() if ln.strip()]
    non_receipt = [
        p for p in changed
        if not p.startswith(_RECEIPT_ONLY_PREFIXES) and p not in _RECEIPT_ONLY_FILES
    ]
    if non_receipt:
        return False, f"non-receipt paths modified between {candidate_sha} and {head_sha}: {', '.join(non_receipt[:5])}"
    return True, f"receipt commit {head_sha[:12]} descends cleanly from {candidate_sha[:12]}"


def _publication_errors(
    suite: dict[str, Any],
    candidate: str,
    prior: str,
    *,
    plan: dict[str, Any] | None = None,
    git_repo: Path | None = None,
) -> list[str]:
    """Additional requirements for a statistically valid suite used for publication."""
    errors: list[str] = []
    observed = []
    expected_eff_dir = {
        "sec_per_solved_task": False,
        "compute_s_per_solved_task": False,
        "solved_tasks_per_sec": True,
        "tokens_per_solved_task": False,
    }
    for cell in suite["cells"]:
        cid = cell.get("cell_id", "unnamed")
        if cell.get("host_unconfounded") is not True:
            errors.append(f"{cid}: host_unconfounded must be true")
        for arm, expected in (("candidate", candidate), ("prior_release", prior)):
            if str(cell["arms"][arm]["sha"]).lower() != expected.lower():
                errors.append(f"{cid}: {arm} must match {expected}")
        bin_digests: list[str] = []
        for arm in bench_rigor_gate.ARMS:
            arm_meta = cell["arms"].get(arm) if isinstance(cell.get("arms"), dict) else None
            if not isinstance(arm_meta, dict):
                errors.append(f"{cid}: missing arm metadata for {arm}")
                continue
            vcommit = arm_meta.get("verified_build_commit")
            if not bench_rigor_gate._shas_match(vcommit, arm_meta.get("sha")):
                errors.append(f"{cid}: {arm} verified_build_commit {vcommit!r} does not match {arm_meta.get('sha')!r}")
            bsha = arm_meta.get("binary_sha256")
            if not isinstance(bsha, str) or bench_rigor_gate._HEX64_RE.fullmatch(bsha) is None:
                errors.append(f"{cid}: {arm} binary_sha256 must be a 64-hex lowercase digest")
            else:
                bin_digests.append(bsha)
        if len(bin_digests) == len(bench_rigor_gate.ARMS) and len(set(bin_digests)) != len(bench_rigor_gate.ARMS):
            errors.append(f"{cid}: binary_sha256 must be distinct across all 3 arms")
        prior_comps = [c for c in cell["comparisons"] if c.get("baseline_arm") == "prior_release"]
        if cell.get("stratum") != "correctness_rescue":
            all_metrics = {c.get("metric") for c in cell["comparisons"]}
            prior_metrics = {c.get("metric") for c in prior_comps}
            missing_prior = sorted(str(m) for m in (all_metrics - prior_metrics))
            if not prior_comps or missing_prior:
                errors.append(f"{cid}: missing prior_release comparisons for {', '.join(missing_prior) or 'all metrics'}")
        if cell["kind"] == "task_arena":
            if cell["candidate_passed"] < cell["baseline_passed"]:
                errors.append(f"{cid}: fewer tasks solved")
            elif cell["candidate_passed"] == 0:
                errors.append(f"{cid}: no solved tasks")
            elif cell.get("stratum") != "correctness_rescue":
                for metric, hib in expected_eff_dir.items():
                    matches = [c for c in prior_comps if c.get("metric") == metric]
                    if len(matches) != 1 or (matches[0].get("higher_is_better", True) is not False) is not hib:
                        dir_lbl = "higher-is-better" if hib else "lower-is-better"
                        errors.append(f"{cid}: require {dir_lbl} {metric} vs prior release")
            for code, msg in bench_rigor_gate.validate_raw_task_observations(cell, require_present=True):
                errors.append(f"{cid}: {code}: {msg}")
        else:
            for code, msg in bench_rigor_gate.validate_raw_throughput_observations(cell, require_present=True):
                errors.append(f"{cid}: {code}: {msg}")
        for comp in prior_comps:
            p_holm, lo, hi = comp.get("p_holm"), comp.get("ci_lo"), comp.get("ci_hi")
            if (isinstance(p_holm, (int, float)) and not isinstance(p_holm, bool)
                    and p_holm < bench_rigor_gate.ALPHA
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (lo, hi))):
                higher_better = comp.get("higher_is_better", True) is not False
                if (hi < 1.0) if higher_better else (lo > 1.0):
                    errors.append(f"{cid}: significant prior-release regression in {comp.get('metric')}")
        observed.append(_verified_counter_tags(cell))
    all_verified_tags = set().union(*observed) if observed else set()
    for claim in suite["claimed_changes"]:
        if not any(set(claim["required_tags"]) <= seen for seen in observed):
            errors.append(f"{claim.get('id')}: missing positive per-pair runtime counters on an unconfounded host")
    suite_waived = {
        _waiver_tag(w)
        for w in (suite.get("waived_surfaces") or [])
        if isinstance(w, dict) and _waiver_tag(w)
    }
    plan_waived: set[str] = set()
    if plan is None:
        if suite.get("waived_surfaces"):
            errors.append("waived_surfaces requires an approved pre-run release plan")
    else:
        plan_cells = plan.get("cells") or []
        plan_cell_ids = {str(p.get("cell_id") or "") for p in plan_cells if isinstance(p, dict)}
        suite_cells = {c.get("cell_id"): c for c in suite["cells"]}
        extra_cells = sorted(str(cid) for cid in set(suite_cells) - plan_cell_ids)
        if extra_cells:
            errors.append(f"plan: unexpected post-hoc suite cell(s) not in pre-run plan: {', '.join(extra_cells)}")
        for pcell in plan_cells:
            pcid = pcell.get("cell_id", "unnamed")
            for arm, expected in (("candidate", candidate), ("prior_release", prior)):
                actual = str(((pcell.get("arms") or {}).get(arm) or {}).get("sha") or "")
                if actual.lower() != expected.lower():
                    errors.append(f"plan:{pcid}: {arm} must match {expected}")
            scell = suite_cells.get(pcid)
            if scell is None:
                errors.append(f"plan:{pcid}: planned cell missing from suite")
                continue
            for field in ("kind", "platform", "backend", "quant", "model_path"):
                if scell.get(field) != pcell.get(field):
                    errors.append(f"plan:{pcid}: {field} {scell.get(field)!r} != planned {pcell.get(field)!r}")
            min_pairs = pcell.get("planned_pairs") if pcell.get("planned_pairs") is not None else pcell.get("n_pairs")
            if not bench_rigor_gate._is_int(min_pairs) or scell.get("n_pairs", 0) < min_pairs:
                errors.append(f"plan:{pcid}: n_pairs {scell.get('n_pairs')!r} < planned {min_pairs!r}")
            planned_tags = {str(t) for t in (pcell.get("exercised_tags") or [])}
            suite_tags = {str(t) for t in (scell.get("exercised_tags") or [])}
            if not (planned_tags <= suite_tags):
                errors.append(f"plan:{pcid}: missing planned exercised_tags {sorted(planned_tags - suite_tags)}")
            if pcell.get("kind") == "task_arena":
                if not bench_rigor_gate._is_int(pcell.get("n_tasks")) or scell.get("n_tasks", 0) < pcell["n_tasks"]:
                    errors.append(f"plan:{pcid}: n_tasks {scell.get('n_tasks')!r} < planned {pcell.get('n_tasks')!r}")
                if not bench_rigor_gate._is_int(pcell.get("usable_ctx_tokens")) or scell.get("usable_ctx_tokens", 0) < pcell["usable_ctx_tokens"]:
                    errors.append(f"plan:{pcid}: usable_ctx_tokens {scell.get('usable_ctx_tokens')!r} < planned {pcell.get('usable_ctx_tokens')!r}")
        suite_claims = {
            (str(c.get("id") or ""), frozenset(str(t) for t in (c.get("required_tags") or [])))
            for c in (suite.get("claimed_changes") or [])
            if isinstance(c, dict)
        }
        plan_claim_keys: set[tuple[str, frozenset[str]]] = set()
        for claim in (plan.get("claimed_changes") or []):
            if not isinstance(claim, dict):
                continue
            key = (str(claim.get("id") or ""), frozenset(str(t) for t in (claim.get("required_tags") or [])))
            plan_claim_keys.add(key)
            if key not in suite_claims:
                errors.append(f"plan:claim:{key[0]}: missing or altered required_tags vs pre-run plan")
        if isinstance(plan.get("claimed_changes"), list):
            extra_claims = sorted(cid for cid, _ in (suite_claims - plan_claim_keys))
            if extra_claims:
                errors.append(f"plan: unexpected post-hoc claimed_changes not in pre-run plan: {', '.join(extra_claims)}")
        for w in (plan.get("waived_surfaces") or []):
            if not isinstance(w, dict):
                errors.append("plan:waived_surfaces: entry must be an object {tag/surface, reason, approved_by}")
                continue
            wtag = _waiver_tag(w)
            wreason = str(w.get("reason") or "").strip()
            wapprover = str(w.get("approved_by") or "").strip()
            if not wtag or len(wreason) < 12 or not wapprover:
                errors.append(f"plan:waived_surfaces[{wtag or '?'}]: requires tag/surface, reason (>= 12 chars), and approved_by")
                continue
            plan_waived.add(wtag)
        extra_waived = sorted(suite_waived - plan_waived)
        if extra_waived:
            errors.append(f"unauthorized post-hoc waived_surfaces not in pre-run plan: {', '.join(extra_waived)}")
        plan_m = plan.get("planned_holm_family_m")
        suite_m = suite.get("planned_holm_family_m")
        if isinstance(plan_m, dict):
            if not isinstance(suite_m, dict):
                errors.append(f"planned_holm_family_m {suite_m!r} must be a dict matching pre-run plan")
            else:
                for fam, pm in sorted(plan_m.items()):
                    if not bench_rigor_gate._is_int(pm):
                        continue
                    sm = suite_m.get(fam)
                    if fam not in suite_m or not bench_rigor_gate._is_int(sm) or sm < pm:
                        errors.append(f"planned_holm_family_m[{fam!r}] {sm!r} < pre-run plan {pm}")
                extra_fams = sorted(str(f) for f in (set(suite_m) - set(plan_m)))
                if extra_fams:
                    errors.append(f"plan: unexpected post-hoc Holm family key(s) in planned_holm_family_m: {', '.join(extra_fams)}")
        elif bench_rigor_gate._is_int(plan_m):
            if not bench_rigor_gate._is_int(suite_m) or suite_m < plan_m:
                errors.append(f"planned_holm_family_m {suite_m!r} < pre-run plan {plan_m}")
    # Close tag-spoofing loophole: diff-derived runtime surfaces must be backed by
    # verified per-pair runtime counters OR pre-approved plan waivers (not only author claims).
    diff_paths: list[str] = []
    raw_touched = suite.get("touched_paths")
    if isinstance(raw_touched, list):
        diff_paths.extend(str(p) for p in raw_touched if isinstance(p, str))
    if git_repo is not None:
        try:
            diff_paths.extend(bench_rigor_gate._git_diff_paths(git_repo, prior, candidate))
        except (OSError, subprocess.SubprocessError, RuntimeError):
            pass
    if diff_paths:
        required_diff_tags = set(bench_rigor_gate._required_surfaces_from_paths(diff_paths).keys())
        shared_d2 = tuple(p for p in bench_rigor_gate._DORY2_SHARED_FILES if p in diff_paths)
        if git_repo is not None and shared_d2:
            try:
                if bench_rigor_gate._git_diff_touches_symbol(git_repo, prior, candidate, shared_d2, bench_rigor_gate._DORY2_SYM_RE):
                    required_diff_tags.add("dory2_loop")
            except (OSError, subprocess.SubprocessError, RuntimeError):
                pass
        covered_tags = all_verified_tags | plan_waived
        uncovered_diff = sorted(required_diff_tags - covered_tags)
        if uncovered_diff:
            errors.append(
                f"unverified diff surfaces missing positive per-pair counters or approved plan waivers: {', '.join(uncovered_diff)}"
            )
    return errors


def run_release_preflight(
    repo_root: Path,
    tag: str,
    *,
    repo_slug: str = "KyaniteLabs/SandRunes",
    check_org_runners: bool = False,
    check_secrets: bool = False,
    site_url: str | None = None,
    bench_ledger: Path | None = None,
    bench_plan: Path | None = None,
    require_bench_rigor: bool = False,
    publish: bool = False,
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
        ("bootstrap_package_version", "tools/sandrune/runtime_bootstrap.py", rf'(?m)^PACKAGE_VERSION\s*=\s*"{re.escape(tag)}"$'),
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

    # 2. The default runtime must already have a published manifest.
    bootstrap_py = repo_root / "tools/sandrune/runtime_bootstrap.py"
    if bootstrap_py.is_file():
        proc = subprocess.run(
            [sys.executable, str(bootstrap_py), "manifest"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            manifest = json.loads(proc.stdout)
        except ValueError:
            manifest = {}
        ok_boot = proc.returncode == 0 and isinstance(manifest, dict) and manifest.get("pinned") is True
        detail = f"default runtime {manifest['version']} pinned" if ok_boot else "default runtime has no verified manifest"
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
    if publish or bench_ledger is not None or require_bench_rigor:
        ledger_path = (
            Path(bench_ledger)
            if bench_ledger is not None
            else repo_root / "docs" / "sandrune" / "receipts" / f"release_{tag}_rigor.json"
        )
        try:
            if publish and bench_ledger is None:
                subprocess.run(
                    ["git", "fetch", "--no-tags", "origin", "+refs/heads/main:refs/remotes/origin/main"],
                    cwd=repo_root, check=True, capture_output=True, text=True, timeout=60,
                )
                ref = f"origin/main:{ledger_path.relative_to(repo_root).as_posix()}"
                raw = subprocess.check_output(["git", "show", ref], cwd=repo_root, text=True)
            else:
                raw = ledger_path.read_text(encoding="utf-8")
            suite = json.loads(raw)
        except (FileNotFoundError, subprocess.CalledProcessError):
            _record(checks, "bench_rigor_gate", False, f"MISSING_BENCH_LEDGER: {ledger_path.name}")
        except (OSError, ValueError) as exc:
            _record(checks, "bench_rigor_gate", False, f"INVALID_BENCH_LEDGER_JSON: {exc}")
        else:
            res = bench_rigor_gate.validate_suite(suite, mode="release", git_repo=repo_root)
            detail = f"{ledger_path.name} ({res['n_cells']} cells)" if res["ok"] else ", ".join(res["codes"])
            _record(checks, "bench_rigor_gate", res["ok"], detail)
            if publish:
                plan_path = (
                    Path(bench_plan)
                    if bench_plan is not None
                    else repo_root / "docs" / "sandrune" / "receipts" / f"release_{tag}_plan.json"
                )
                plan: dict[str, Any] | None = None
                plan_ok = False
                try:
                    if bench_plan is None and bench_ledger is None:
                        plan_ref = f"origin/main:{plan_path.relative_to(repo_root).as_posix()}"
                        plan_raw = subprocess.check_output(["git", "show", plan_ref], cwd=repo_root, text=True)
                    else:
                        plan_raw = plan_path.read_text(encoding="utf-8")
                    plan = json.loads(plan_raw)
                except (FileNotFoundError, subprocess.CalledProcessError):
                    _record(checks, "bench_plan", False, f"MISSING_BENCH_PLAN: {plan_path.name}")
                except (OSError, ValueError) as exc:
                    _record(checks, "bench_plan", False, f"INVALID_BENCH_PLAN_JSON: {exc}")
                else:
                    plan_res = bench_rigor_gate.validate_suite(
                        plan, mode="release", plan_only=True, git_repo=repo_root
                    )
                    plan_ok = bool(plan_res["ok"])
                    pdetail = (
                        f"{plan_path.name} ({plan_res['n_cells']} cells)"
                        if plan_ok
                        else ", ".join(plan_res["codes"])
                    )
                    _record(checks, "bench_plan", plan_ok, pdetail)
                if res["ok"] and plan_ok:
                    try:
                        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
                        prior = _published_baseline(repo_root, repo_slug, tag)
                        cand_shas = sorted({
                            str(c["arms"]["candidate"]["sha"]).lower()
                            for c in (suite.get("cells") or [])
                            if isinstance(c, dict) and isinstance(c.get("arms"), dict) and isinstance(c["arms"].get("candidate"), dict)
                            and bench_rigor_gate._is_sha(c["arms"]["candidate"].get("sha"))
                        })
                        if len(cand_shas) != 1:
                            errors = [f"expected single candidate sha across cells, got {cand_shas!r}"]
                            cand_target = head
                        else:
                            cand_target = cand_shas[0]
                            prov_ok, prov_detail = _verify_receipt_provenance(repo_root, head, cand_target, suite)
                            errors = [] if prov_ok else [f"circular or invalid receipt provenance: {prov_detail}"]
                        errors.extend(_publication_errors(suite, cand_target, prior, plan=plan, git_repo=repo_root))
                        _record(checks, "release_evidence", not errors, "; ".join(errors) or f"{prior} -> {cand_target} (HEAD={head[:12]})")
                    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
                        _record(checks, "release_evidence", False, f"Cannot verify release evidence: {exc}")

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
    parser.add_argument("--publish", action="store_true", help="Verify reviewed evidence against HEAD and the prior published release")
    parser.add_argument("--bench-ledger", type=Path, default=None, help="Path to release sandrunes.rigor_suite.v1 JSON to validate via bench_rigor_gate")
    parser.add_argument("--bench-plan", type=Path, default=None, help="Path to approved pre-run release plan JSON for --publish")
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
        bench_plan=args.bench_plan,
        require_bench_rigor=args.require_bench_rigor,
        publish=args.publish,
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
