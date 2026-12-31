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
 10. CI ASan/UBSan step builds AND runs all fast C++ unit tests (no false-green coverage)

Usage:
  python3 tools/sandrune/preflight_check.py [--skip-formal] [--base main]
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_REAL_REPO = REPO
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import _core  # noqa: E402

CACHE_PATH = Path.home() / ".cache" / "sandrune" / "preflight_v1.json"
CACHE_SCHEMA = "sandrune.preflight_cache.v1"
_AST_CACHE_LOCK = threading.Lock()
_AST_CACHE: dict[Path, tuple[str, list[str], ast.AST]] = {}


def _parse_py_cached(path: Path) -> tuple[str, list[str], ast.AST]:
    """Read and ast.parse a Python file once per preflight invocation."""
    key = path.resolve()
    with _AST_CACHE_LOCK:
        cached = _AST_CACHE.get(key)
    if cached is not None:
        return cached
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    entry = (src, src.splitlines(), tree)
    with _AST_CACHE_LOCK:
        _AST_CACHE[key] = entry
    return entry
# Pre-existing pyflakes deferred cleanup list (kept empty; all files must pass cleanly).
PYFLAKES_PENDING_CLEANUP: tuple[str, ...] = ()


def discover_py_files() -> list[Path]:
    discovered = sorted(
        p for p in (REPO / "tools/sandrune").rglob("*.py")
        if "__pycache__" not in p.parts
    )
    for script in (REPO / "tools/sandrune/sandrune", REPO / "tools/sandrune/sandrune-tui"):
        if script.is_file():
            discovered.append(script)
    return discovered


def discover_public_docs() -> list[Path]:
    docs: set[Path] = set()
    for p in REPO.glob("*.md"):
        if p.is_file():
            docs.add(p)
    for rel in ("llms.txt", "docs/sandrune/llms.txt"):
        p = REPO / rel
        if p.is_file():
            docs.add(p)
    docs_dir = REPO / "docs"
    if docs_dir.is_dir():
        for p in docs_dir.rglob("*.md"):
            rel = str(p.relative_to(REPO)).replace("\\", "/")
            if rel.startswith("docs/sandrune/patches/"):
                continue
            docs.add(p)
    return sorted(docs)


PY_FILES = discover_py_files()
PUBLIC_DOCS = discover_public_docs()
# Historical docs that predate the expanded PUBLIC_DOCS leak gate (private IP/host/path
# checks still run unconditionally against every doc including these).
LEGACY_SPRINT_LABEL_ALLOWLIST: frozenset[str] = frozenset({
    "docs/sandrune/archive/M3-GEOMETRIC-KV-PHASE1-REPORT.md",
    "docs/sandrune/archive/M3-GEOMETRIC-KV-PHASE2-REPORT.md",
    "docs/sandrune/archive/V1-UI-COMPETITIVE-AUDIT.md",
    "docs/sandrune/archive/V1-VIRAL-REASSESSMENT-ASTRA63.md",
})

# Fast CPU-only C++ unit test targets that the ASan/UBSan CI step must both build
# (cmake --build --target) and execute (./build-asan/bin/<name>). Keep in sync with
# .github/workflows/sandrune-ci.yml ("Build & run targeted C++ tests with ASan/UBSan").
CI_ASAN_STEP_NAME = "Build & run targeted C++ tests with ASan/UBSan"
CI_ASAN_WORKFLOW = REPO / ".github/workflows/sandrune-ci.yml"
CI_ASAN_UNIT_TESTS: tuple[str, ...] = (
    "test-minicpm5-compounding-loop",
    "test-kv-cache",
    "test-server-component",
    "test-llama-mmap",
    "test-server-prefix-cache",
    "test-speculative-policy",
    "test-moe-cache-policy",
    "test-sandrune-multiplier-fsm",
    "test-server-kv-evict",
    "test-server-cache-sched",
    "test-server-kv-head-alloc",
    "test-server-kv-crosslayer",
    "test-server-prefix-index",
    "test-server-prefix-snapshot",
    "test-server-radix-tree",
    "test-server-slot-sched-wiring",
    "test-server-spec-sched",
    "test-server-block-sparse-attn",
    "test-server-mla-latent",
    "test-ple-cache",
    "test-lazy-cpu-mmap",
    "test-qwen4-1m-remediation",
    "test-speculative-tree",
    "test-common-spec-wiring",
    "test-grammar-mask",
    "test-vocab-shortlist",
    "test-target-vocab-limit",
    "test-self-spec-draft",
    "test-dory2-cond-hoist",
    "test-lwsp-backend-parity",
    "test-kloop-v4-loader",
    "test-dense-early-exit",
    "test-layer-skip-runtime",
    "test-vk-fp8-guard",
    "test-fp8-guard-runtime",
    "test-vk-tensor-core-select",
    "test-vk-tier13-wiring",
    "test-fitq2-conformance",
    "test-neuralsplice-oecp",
)


def run(cmd: list[str], cwd: Path = REPO) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)


def fail(errors: list[str], msg: str) -> None:
    errors.append(msg)
    print(f"[FAIL] {msg}")


def ok(msg: str) -> None:
    print(f"[PASS] {msg}")


def warn_or_fail(errors: list[str], strict: bool, msg: str) -> None:
    if strict:
        fail(errors, msg)
    else:
        print(f"[WARN] {msg}")


def _non_doc_body(fn: ast.FunctionDef) -> list[ast.stmt]:
    body = fn.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def _has_name_or_attr(node: ast.AST, targets: set[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in targets:
            return True
        if isinstance(sub, ast.Attribute) and sub.attr in targets:
            return True
    return False


def _body_exits(stmts: list[ast.stmt]) -> bool:
    return bool(stmts) and isinstance(stmts[-1], (ast.Return, ast.Raise))


def _is_negated_target(expr: ast.expr, targets: set[str]) -> bool:
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        return _has_name_or_attr(expr.operand, targets)
    return False


def _is_ineq_target(expr: ast.expr, targets: set[str]) -> bool:
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Compare) and _has_name_or_attr(sub.left, targets):
            if any(isinstance(op, ast.NotEq) for op in sub.ops):
                return True
    return False


def _has_entry_guard(
    fn: ast.FunctionDef | None,
    max_stmt_idx: int,
    targets: set[str],
    allow_raise_only: bool = False,
    require_negated: bool = False,
    require_neq: bool = False,
) -> bool:
    if fn is None:
        return False
    for stmt in _non_doc_body(fn)[:max_stmt_idx]:
        if isinstance(stmt, ast.If):
            if require_negated:
                matched = _is_negated_target(stmt.test, targets)
            elif require_neq:
                matched = _is_ineq_target(stmt.test, targets)
            else:
                matched = _has_name_or_attr(stmt.test, targets)
            if not matched:
                continue
            if allow_raise_only:
                if stmt.body and isinstance(stmt.body[-1], ast.Raise):
                    return True
            elif _body_exits(stmt.body):
                return True
    return False


def _class_method(tree: ast.AST, class_name: str, method_name: str) -> ast.FunctionDef | None:
    """Look up a method inside ONE named class so do_GET/do_POST of different handlers never collide."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    return None


def _has_assigned_result_guard(fn: ast.FunctionDef | None, max_stmt_idx: int, source_targets: set[str]) -> bool:
    """`x = <source_targets>(...)` followed early by `if x ...:` whose body returns/raises."""
    if fn is None:
        return False
    assigned: set[str] = set()
    for stmt in _non_doc_body(fn)[:max_stmt_idx]:
        if isinstance(stmt, ast.Assign) and _has_name_or_attr(stmt.value, source_targets):
            assigned.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
        elif (
            isinstance(stmt, ast.If)
            and assigned
            and _has_name_or_attr(stmt.test, assigned)
            and _body_exits(stmt.body)
        ):
            return True
    return False


def check_python_syntax_and_lint(errors: list[str], require_tools: bool = False, strict: bool = False) -> None:
    if shutil.which("pyflakes"):
        cmd = ["pyflakes"]
    elif shutil.which("uv"):
        cmd = ["uv", "run", "--no-project", "--with", "pyflakes", "pyflakes"]
    else:
        parse_errs = []
        for p in PY_FILES:
            try:
                _parse_py_cached(p)
            except SyntaxError as exc:
                parse_errs.append(f"Python syntax error in {p.relative_to(REPO)}: {exc}")
                break
        if parse_errs:
            fail(errors, parse_errs[0])
            return
        ok(f"Python AST parse ({len(PY_FILES)} auto-discovered files)")
        msg = "pyflakes not available on PATH and uv not found"
        if require_tools:
            fail(errors, msg)
        else:
            print(f"[SKIP] {msg}")
        return

    strict_files = [
        str(p) for p in PY_FILES
        if strict or str(p.relative_to(REPO)).replace("\\", "/") not in PYFLAKES_PENDING_CLEANUP
    ]
    deferred_files = [
        str(p) for p in PY_FILES
        if not strict and str(p.relative_to(REPO)).replace("\\", "/") in PYFLAKES_PENDING_CLEANUP
    ]
    if cmd == ["pyflakes"] and len(strict_files) >= 32:
        n_shards = min(4, os.cpu_count() or 4)
        shards = [strict_files[i::n_shards] for i in range(n_shards)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_shards) as pool:
            results = list(pool.map(lambda sh: run([*cmd, *sh]), shards))
        bad_out = "\n".join((r.stdout + r.stderr).strip() for r in results if r.returncode != 0).strip()
        if bad_out:
            fail(errors, f"pyflakes failed:\n{bad_out}")
        else:
            ok(f"Python AST parse & pyflakes clean ({len(strict_files)} files)")
    else:
        res = run([*cmd, *strict_files])
        if res.returncode != 0:
            fail(errors, f"pyflakes failed:\n{res.stdout}{res.stderr}".strip())
        else:
            ok(f"Python AST parse & pyflakes clean ({len(strict_files)} files)")
    if deferred_files:
        dres = run([*cmd, *deferred_files])
        if dres.returncode != 0:
            warn_or_fail(
                errors,
                strict,
                f"pyflakes pending cleanup ({len(deferred_files)} m3_geom_kv files):\n{dres.stdout}{dres.stderr}".strip(),
            )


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


def _formal_deps_available() -> bool:
    for mod in ("z3", "hypothesis", "sympy", "numpy"):
        try:
            __import__(mod)
        except Exception:  # noqa: silent-swallow
            return False
    return True


def _run_formal_script(args: tuple[str, list[str], str]) -> tuple[str, int, float, str, str]:
    name, cmd, cwd_str = args
    t0 = time.monotonic()
    res = subprocess.run(
        cmd,
        cwd=cwd_str,
        text=True,
        capture_output=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    return name, res.returncode, time.monotonic() - t0, res.stdout, res.stderr


def discover_formal_scripts(repo_root: Path = REPO) -> list[Path]:
    return sorted(
        p for p in (repo_root / "tools/sandrune/verifiers").glob("verify_*.py")
        if p.is_file() and p.name != "verify_formal.py"
    )


def check_formal(errors: list[str], skip_formal: bool, *, require_tools: bool = False) -> int | None:
    if skip_formal:
        print("[SKIP] verify_formal.py (--skip-formal)", flush=True)
        return None
    has_deps = _formal_deps_available()
    use_uv = (not has_deps) and bool(shutil.which("uv"))

    def _cmd_for(script: Path) -> list[str]:
        if use_uv:
            return [
                "uv", "run", "--no-project",
                "--with", "z3-solver", "--with", "hypothesis", "--with", "sympy", "--with", "numpy",
                "python3", str(script),
            ]
        return [sys.executable, str(script)]

    script = REPO / "tools/sandrune/verify_formal.py"
    _, rc, dt, out, err = _run_formal_script((script.name, _cmd_for(script), str(REPO)))
    if rc != 0:
        fail(errors, f"verify_formal.py failed:\n{out}\n{err}".strip())
        return None
    m = re.search(r"ALL (\d+) CHECKS PASSED", out)
    if not m:
        fail(errors, "verify_formal.py exited 0 without emitting 'ALL N CHECKS PASSED' summary")
        return None
    count = int(m.group(1))
    print(f"[PASS] verify_formal.py ({count}/{count} PASS, {dt:.1f}s)", flush=True)

    has_shader_tools = all(
        shutil.which(t) or (Path("/usr/bin") / t).is_file()
        for t in ("glslc", "spirv-val", "spirv-opt")
    )
    jobs: list[tuple[str, list[str], str]] = []
    for extra in discover_formal_scripts(REPO):
        if extra.name == "verify_agx_pipeline.py" and not has_shader_tools:
            if require_tools:
                fail(errors, f"{extra.name} required (--require-tools) but glslc/spirv-val/spirv-opt missing")
            else:
                print(f"[SKIP] {extra.name} (glslc/spirv-val/spirv-opt not installed on host)", flush=True)
            continue
        jobs.append((extra.name, _cmd_for(extra), str(REPO)))

    workers = max(1, min(4, os.cpu_count() or 2, len(jobs)))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for name, jrc, jdt, jout, jerr in pool.map(_run_formal_script, jobs):
            if jrc != 0:
                fail(errors, f"{name} failed:\n{jout}\n{jerr}".strip())
            else:
                print(f"[PASS] {name} PASS ({jdt:.1f}s)", flush=True)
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
    # The README links to published downloads even while a new version is in preparation.
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    if 'href="https://github.com/KyaniteLabs/SandRunes/releases/latest">Latest release</a>' not in readme:
        fail(errors, "README.md must link to the latest published SandRunes release")
    else:
        ok("README.md links to the latest published release")
    if pkg_ver:
        ver_tag = f"v{pkg_ver}"
        for rel in ("CHANGELOG.md", "docs/sandrune/INDEX.md", "llms.txt", "docs/sandrune/llms.txt"):
            txt = (REPO / rel).read_text(encoding="utf-8")
            if ver_tag not in txt:
                fail(errors, f"{rel} missing package version {ver_tag}")
            else:
                ok(f"{rel} includes package version {ver_tag}")
        pypi_pp = REPO / "packaging/pypi/pyproject.toml"
        if pypi_pp.is_file():
            ptxt = pypi_pp.read_text(encoding="utf-8")
            if f'version = "{pkg_ver}"' not in ptxt:
                fail(errors, f"packaging/pypi/pyproject.toml version out of sync with PKGBUILD ({pkg_ver})")
            else:
                ok(f"packaging/pypi/pyproject.toml version {pkg_ver} synced with PKGBUILD")
        for sdk_rel, marker in (
            ("sdk/typescript/package.json", f'"version": "{pkg_ver}"'),
            ("sdk/python/pyproject.toml", f'version = "{pkg_ver}"'),
            ("sdk/python/sandrunes_sdk/__init__.py", f'__version__ = "{pkg_ver}"'),
        ):
            sdk_f = REPO / sdk_rel
            if not sdk_f.is_file() or marker not in sdk_f.read_text(encoding="utf-8"):
                fail(errors, f"{sdk_rel} version out of sync with PKGBUILD ({pkg_ver})")
        ok(f"SDK TypeScript/Python versions {pkg_ver} synced with PKGBUILD")
        rb_py = REPO / "tools/sandrune/runtime_bootstrap.py"
        if rb_py.is_file():
            rtxt = rb_py.read_text(encoding="utf-8")
            if f'PACKAGE_VERSION = "{ver_tag}"' not in rtxt:
                fail(errors, f"tools/sandrune/runtime_bootstrap.py PACKAGE_VERSION out of sync with PKGBUILD ({ver_tag})")
            else:
                ok(f"tools/sandrune/runtime_bootstrap.py PACKAGE_VERSION {ver_tag} synced with PKGBUILD")
        cl_txt = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
        if not re.search(rf"^## \[{re.escape(ver_tag)}\]", cl_txt, re.M):
            fail(errors, f"CHANGELOG.md missing release section heading '## [{ver_tag}]'")
        else:
            ok(f"CHANGELOG.md has release heading '## [{ver_tag}]'")
        hb_rb = REPO / "packaging/homebrew/sandrunes.rb"
        if hb_rb.is_file() and f'version "{pkg_ver}"' in hb_rb.read_text(encoding="utf-8"):
            stale_re = re.compile(
                rf"remain at 0\.|stay at v0\.|tag is cut after this release PR merges|before {re.escape(ver_tag)} digests are pinned",
                re.I,
            )
            stale_hits: list[str] = []
            for rel in ("CHANGELOG.md", "docs/sandrune/RELEASE-NOTES.md", "packaging/pypi/README.md"):
                p = REPO / rel
                if p.is_file():
                    m = stale_re.search(p.read_text(encoding="utf-8"))
                    if m:
                        stale_hits.append(f"{rel} ('{m.group(0)}')")
            if stale_hits:
                fail(errors, f"Stale pre-tag release wording after {ver_tag} manifests pinned: {', '.join(stale_hits)}")
            else:
                ok(f"Post-tag release docs clean of stale pre-{ver_tag} manifest deferral notes")

    # Release-vs-PR CI parity checks (prevent silent release-only breakage)
    pkg_wf = REPO / ".github/workflows/sandrune-packaging.yml"
    if pkg_wf.is_file():
        ptxt = pkg_wf.read_text(encoding="utf-8")
        if not re.search(r"python3?\s+-m\s+build\s+packaging/pypi", ptxt):
            fail(errors, "sandrune-packaging.yml must run `python -m build packaging/pypi` (matching sandrune-release.yml sdist round-trip)")
        else:
            ok("sandrune-packaging.yml runs python -m build sdist-to-wheel round-trip")
    oci_wf = REPO / ".github/workflows/sandrune-oci.yml"
    if oci_wf.is_file():
        otxt = oci_wf.read_text(encoding="utf-8")
        m_pub = re.search(r"(?ms)^  publish-oci:.*?^\s+timeout-minutes:\s*(\d+)", otxt)
        if not m_pub or int(m_pub.group(1)) < 120:
            found = m_pub.group(1) if m_pub else "missing"
            fail(errors, f"sandrune-oci.yml publish-oci timeout-minutes ({found}) must be >= 120 for CUDA/ROCm builds")
        else:
            ok(f"sandrune-oci.yml publish-oci timeout-minutes={m_pub.group(1)} (>= 120)")
        if "::warning::" in otxt or "gpu_trigger" in otxt or "should_build" in otxt:
            fail(errors, "sandrune-oci.yml must not warn-and-pass or skip selected matrix targets behind step conditions")
        else:
            ok("sandrune-oci.yml cannot pass a selected target without building and pushing it")
    rel_wf = REPO / ".github/workflows/sandrune-release.yml"
    if rel_wf.is_file():
        rtxt = rel_wf.read_text(encoding="utf-8")
        if ("release_preflight.py --tag" not in rtxt or "--publish" not in rtxt
                or "GITHUB_STEP_SUMMARY" not in rtxt or "SKIPPED_UNCONFIGURED" in rtxt
                or "::warning::" in rtxt):
            fail(errors, "sandrune-release.yml must run release_preflight --publish and fail closed (no skipped release doors or warnings)")
        else:
            ok("sandrune-release.yml gates publication on release evidence and fails closed on unconfigured doors")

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
        rel = str(p.relative_to(REPO)).replace("\\", "/")
        if rel in LEGACY_SPRINT_LABEL_ALLOWLIST:
            continue
        txt = p.read_text(encoding="utf-8")
        m = leak_pat.search(txt)
        if m:
            fail(errors, f"Internal label or fleet ref '{m.group(0)}' leaked in {rel}")
    ok(f"No internal sprint labels or fleet refs in {len(PUBLIC_DOCS)} public docs")

    # Internal sprint-label leak scan over the shipped mesh control-plane sources themselves. Wave-N ONLY:
    # these files legitimately reference `tailscale status`, so the broader fleet-ref pattern is not applied.
    wave_pat = re.compile(r"\bWave\s+[0-9]+[A-Z]?\b")
    for rel in (
        "tools/sandrune/mesh.py",
        "tools/sandrune/mesh_node.py",
        "tools/sandrune/mesh_router.py",
        "tools/sandrune/mesh_split.py",
        "tools/sandrune/ui_mesh_bridge.py",
        "tools/sandrune/sandrune",
        "tools/sandrune/sandrune-tui",
    ):
        src = REPO / rel
        if not src.is_file():
            continue
        m = wave_pat.search(src.read_text(encoding="utf-8"))
        if m:
            fail(errors, f"Internal sprint label '{m.group(0)}' leaked in {rel}")
    ok("No internal sprint labels in mesh control-plane sources")


def validate_github_workflows(wf_dir: Path, strict_invariants: bool = True) -> list[str]:
    """Validate workflow YAML, pinning, permissions, concurrency, cache keys, and pipefail safety."""
    wf_issues: list[str] = []
    try:
        import yaml as _yaml  # type: ignore[import-not-found]
    except ImportError:
        _yaml = None
    grep_q_pipe_pat = re.compile(r"(?:echo\s+|find\s+)[^|\n]*\|\s*grep\s+(?:-[A-Za-z]*q[A-Za-z]*\b)")
    for wf in sorted(wf_dir.glob("*.yml")):
        txt = wf.read_text(encoding="utf-8")
        if _yaml is not None:
            try:
                parsed_wf = _yaml.safe_load(txt)
                if not isinstance(parsed_wf, dict):
                    wf_issues.append(f"{wf.name}: YAML root is not a mapping")
                else:
                    on_block = parsed_wf.get("on") if "on" in parsed_wf else parsed_wf.get(True)
                    pushes_main = False
                    if isinstance(on_block, dict) and isinstance(on_block.get("push"), dict):
                        branches = on_block["push"].get("branches") or []
                        pushes_main = "main" in branches
                    conc = parsed_wf.get("concurrency")
                    if strict_invariants and not isinstance(conc, dict):
                        wf_issues.append(f"{wf.name}: missing top-level concurrency:")
                    elif strict_invariants and pushes_main and isinstance(conc, dict) and conc.get("cancel-in-progress") is True:
                        wf_issues.append(f"{wf.name}: cancel-in-progress: true aborts pushes to main (use github.event_name == 'pull_request')")
                    perms = parsed_wf.get("permissions")
                    if strict_invariants and wf.name == "sandrune-release.yml" and isinstance(perms, dict) and perms.get("contents") == "write":
                        wf_issues.append(f"{wf.name}: top-level permissions must be contents: read (scope write to publish-release)")
                    for jname, jdef in (parsed_wf.get("jobs") or {}).items():
                        if not isinstance(jdef, dict):
                            continue
                        job_shell = ((jdef.get("defaults") or {}).get("run") or {}).get("shell")
                        for s_idx, step in enumerate(jdef.get("steps") or [], 1):
                            if not isinstance(step, dict):
                                continue
                            uses = str(step.get("uses") or "")
                            if strict_invariants and uses.startswith("actions/cache@"):
                                cache_key = str((step.get("with") or {}).get("key") or "")
                                if "${{ github.sha }}" in cache_key:
                                    wf_issues.append(f"{wf.name}: job '{jname}' step {s_idx} actions/cache key contains github.sha")
                            run_txt = str(step.get("run") or "")
                            step_shell = step.get("shell") or job_shell
                            if jdef.get("container") and "pipefail" in run_txt and step_shell != "bash":
                                wf_issues.append(
                                    f"{wf.name}: container job '{jname}' step {s_idx} uses pipefail without shell: bash"
                                )
                            if strict_invariants and "pipefail" in (run_txt + " " + str(step_shell or "")) and grep_q_pipe_pat.search(run_txt):
                                wf_issues.append(
                                    f"{wf.name}: job '{jname}' step {s_idx} pipes echo/find into grep -q under pipefail (SIGPIPE hazard)"
                                )
                            if (
                                strict_invariants
                                and "cmake -B" in run_txt
                                and "COMPILER_LAUNCHER=ccache" in run_txt
                                and "CMAKE_SYSTEM_NAME" not in run_txt
                                and "CMAKE_TOOLCHAIN_FILE" not in run_txt
                                and "-DGGML_NATIVE=OFF" not in run_txt
                            ):
                                wf_issues.append(
                                    f"{wf.name}: ccache cmake step missing -DGGML_NATIVE=OFF (heterogeneous runner SIGILL hazard)"
                                )
                            if (
                                strict_invariants
                                and wf.name == "sandrune-release.yml"
                                and "cmake -B" in run_txt
                                and "-DGGML_NATIVE=OFF" not in run_txt
                            ):
                                wf_issues.append(
                                    "sandrune-release.yml: release cmake build missing -DGGML_NATIVE=OFF"
                                )
            except _yaml.YAMLError as exc:
                wf_issues.append(f"{wf.name}: YAML syntax error: {exc}")
        # Stdlib fallback checks (run even when PyYAML is not installed on dev hosts).
        if strict_invariants:
            if not re.search(r"^concurrency:", txt, re.M):
                msg = f"{wf.name}: missing top-level concurrency:"
                if msg not in wf_issues:
                    wf_issues.append(msg)
            if re.search(r"branches:\s*\[[^\]]*\bmain\b", txt):
                m_conc = re.search(r"^concurrency:\s*$", txt, re.M)
                if m_conc:
                    conc_lines: list[str] = []
                    for cline in txt[m_conc.end() + 1 :].splitlines():
                        if cline.strip() == "" or cline.startswith((" ", "\t")):
                            conc_lines.append(cline)
                        else:
                            break
                    if any(re.match(r"^\s+cancel-in-progress:\s*true\s*$", cl) for cl in conc_lines):
                        msg = f"{wf.name}: cancel-in-progress: true aborts pushes to main (use github.event_name == 'pull_request')"
                        if msg not in wf_issues:
                            wf_issues.append(msg)
            if wf.name == "sandrune-release.yml" and re.search(r"^permissions:\s*\n\s+contents:\s*write\b", txt, re.M):
                msg = f"{wf.name}: top-level permissions must be contents: read (scope write to publish-release)"
                if msg not in wf_issues:
                    wf_issues.append(msg)
            if re.search(r"^\s+key:.*\$\{\{\s*github\.sha\s*\}\}", txt, re.M):
                msg = f"{wf.name}: actions/cache key contains github.sha"
                if msg not in wf_issues:
                    wf_issues.append(msg)
            if "pipefail" in txt and grep_q_pipe_pat.search(txt):
                msg = f"{wf.name}: pipes echo/find into grep -q under pipefail (SIGPIPE hazard)"
                if not any("SIGPIPE hazard" in x and x.startswith(f"{wf.name}:") for x in wf_issues):
                    wf_issues.append(msg)
            if _yaml is None and re.search(r"^\s+container:\s*$", txt, re.M) and "pipefail" in txt and not re.search(r"^\s+shell:\s*bash\s*$", txt, re.M):
                wf_issues.append(f"{wf.name}: container job uses pipefail without shell: bash")
            if _yaml is None:
                if (
                    "cmake -B" in txt
                    and "COMPILER_LAUNCHER=ccache" in txt
                    and "CMAKE_SYSTEM_NAME" not in txt
                    and "CMAKE_TOOLCHAIN_FILE" not in txt
                    and "-DGGML_NATIVE=OFF" not in txt
                ):
                    wf_issues.append(f"{wf.name}: ccache cmake step missing -DGGML_NATIVE=OFF (heterogeneous runner SIGILL hazard)")
                if wf.name == "sandrune-release.yml" and "cmake -B" in txt and "-DGGML_NATIVE=OFF" not in txt:
                    wf_issues.append("sandrune-release.yml: release cmake build missing -DGGML_NATIVE=OFF")
        # Pure-stdlib shift-left check: forbid unindented heredoc delimiters inside run: | blocks
        in_run_block = False
        run_indent = 0
        for lineno, raw_line in enumerate(txt.splitlines(), 1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            cur_indent = len(raw_line) - len(raw_line.lstrip(" "))
            if in_run_block:
                if cur_indent <= run_indent:
                    if cur_indent == 0 and not re.match(r"^[A-Za-z0-9_-]+\s*:", raw_line) and not raw_line.startswith("# "):
                        wf_issues.append(f"{wf.name}:{lineno}: unindented line inside YAML run block: {raw_line[:40]!r}")
                    in_run_block = False
            if re.match(r"^\s+run:\s*\|\s*$", raw_line):
                in_run_block = True
                run_indent = cur_indent
        if not re.search(r"^permissions:", txt, re.M):
            wf_issues.append(f"{wf.name}: missing top-level permissions:")
        for m in re.finditer(r"^\s*-?\s*uses:\s*([^\s#]+)", txt, re.M):
            ref = m.group(1).strip().strip("'\"")
            if ref.startswith("./"):
                continue
            if not re.search(r"@[0-9a-f]{40}$", ref):
                wf_issues.append(f"{wf.name}: unpinned action '{ref}'")
    return wf_issues


def check_engram_attach_lifecycle(repo_root: Path, errors: list[str], strict_invariants: bool = False) -> None:
    hdr = repo_root / "src/models/kyanite_engram_v2.hpp"
    if not hdr.is_file() or "attach_graph_input" not in hdr.read_text(encoding="utf-8", errors="ignore"):
        warn_or_fail(errors, strict_invariants, "src/models/kyanite_engram_v2.hpp missing attach_graph_input definition")
        return
    callers: list[str] = []
    for p in sorted((repo_root / "src/models").glob("*.cpp")):
        if "attach_graph_input(" in p.read_text(encoding="utf-8", errors="ignore"):
            callers.append(p.name)
    if len(callers) < 2:
        warn_or_fail(
            errors,
            strict_invariants,
            f"Engram v2 attach_graph_input called in only {len(callers)} model(s) (< 2): {callers}",
        )
    else:
        ok(f"Engram v2 attach_graph_input defined and wired in {len(callers)} models ({', '.join(callers)})")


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
        "tools/sandrune/model_catalog.json",
        "tools/sandrune/code_mode.py",
        "tools/sandrune/mesh.py",
        "tools/sandrune/mesh_node.py",
        "tools/sandrune/mesh_router.py",
        "tools/sandrune/mesh_split.py",
        "tools/sandrune/mcp_bridge.py",
        "tools/sandrune/ui_server.py",
        "tools/sandrune/ui_mesh_bridge.py",
        "tools/sandrune/session_store.py",
        "tools/sandrune/fitq_bridge.py",
        "tools/sandrune/neuralsplice.py",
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

    # 3. Verify all GitHub Actions workflows parse as valid YAML, pin external actions to 40-hex SHAs & declare permissions
    wf_dir = REPO / ".github/workflows"
    if wf_dir.is_dir():
        wf_issues = validate_github_workflows(wf_dir, strict_invariants=True)
        if wf_issues:
            fail(errors, "GitHub workflow YAML & supply-chain check failed:\n  " + "\n  ".join(wf_issues))
        else:
            ok("GitHub Actions workflows valid YAML, SHA-pinned, concurrent, cache-safe, and least-privilege")

    # 4. AST-verify loopback-only ENTRY guards in ui_server.py (P2-32: reject dead/late guards)
    ui_srv = REPO / "tools/sandrune/ui_server.py"
    if ui_srv.is_file():
        check_ui_server_entry_guards(ui_srv, errors)

    # 5. AST-verify fail-closed ENTRY guards on the Node beacon and router HTTP handlers.
    #    Methods are looked up inside their named class so do_GET/do_POST of different handlers never collide.
    entry_issues: list[str] = []
    node_srv = REPO / "tools/sandrune/mesh_node.py"
    if node_srv.is_file():
        node_tree = ast.parse(node_srv.read_text(encoding="utf-8"), filename=str(node_srv))
        for verb in ("do_GET", "do_POST"):
            handler_fn = _class_method(node_tree, "_NodeRequestHandler", verb)
            for guard_name in ("_client_allowed", "_host_header_allowed"):
                if not _has_entry_guard(handler_fn, 3, {guard_name}, require_negated=True):
                    entry_issues.append(
                        f"mesh_node.py _NodeRequestHandler.{verb} missing early 'if not {guard_name}' return guard"
                    )
    router_srv = REPO / "tools/sandrune/mesh_router.py"
    if router_srv.is_file():
        router_tree = ast.parse(router_srv.read_text(encoding="utf-8"), filename=str(router_srv))
        for verb, window in (("do_GET", 8), ("do_POST", 6)):
            handler_fn = _class_method(router_tree, "_RouterRequestHandler", verb)
            if not _has_entry_guard(handler_fn, window, {"_authorized"}, require_negated=True):
                entry_issues.append(
                    f"mesh_router.py _RouterRequestHandler.{verb} missing early 'if not _authorized' return guard"
                )
            if not _has_assigned_result_guard(handler_fn, window, {"_check_request_origin"}):
                entry_issues.append(
                    f"mesh_router.py _RouterRequestHandler.{verb} missing early '_check_request_origin' result return guard"
                )
    if entry_issues:
        fail(errors, "mesh_node.py/mesh_router.py entry-guard check failed: " + "; ".join(entry_issues))
    else:
        ok("mesh_node.py & mesh_router.py request-handler entry-guard invariants verified by AST")

    # 6. Keep AGENTS.md under 25 KB so harness context loading never truncates verification gates
    agents_md = REPO / "AGENTS.md"
    if agents_md.is_file():
        sz = agents_md.stat().st_size
        if sz > 25000:
            fail(errors, f"AGENTS.md is {sz} bytes (> 25000 limit; move historical reference to docs/sandrune/)")
        else:
            ok(f"AGENTS.md size OK ({sz} bytes <= 25000)")


def _strip_c_comments(src: str) -> str:
    """Strip C/C++/ObjC line and block comments while preserving line breaks."""
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith(("/*", "//")):
            return "\n" * tok.count("\n")
        return tok
    return re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', _repl, src, flags=re.S)


def check_cross_layer_invariants(errors: list[str], strict_invariants: bool = False) -> None:
    raw_assert_pat = re.compile(r"\bassert\s*\(")
    env_mut_pat = re.compile(r"\b(?:setenv|unsetenv)\s*\(")
    unsafe_num_pat = re.compile(r"\b(?:atoi|stoi|stoul)\s*\(|\bstrtof\s*\([^,]+,\s*nullptr\s*\)")

    # 1. Hard gate: zero raw assert() in SandRunes-owned C++/ObjC++/Metal (ggml-metal + src/models + mobile)
    owned_assert_dirs = (
        REPO / "ggml/src/ggml-metal",
        REPO / "src/models",
        REPO / "mobile/android/jni",
        REPO / "mobile/ios/src",
    )
    owned_asserts: list[str] = []
    for d in owned_assert_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix in (".c", ".cpp", ".h", ".hpp", ".m", ".mm"):
                clean = _strip_c_comments(p.read_text(encoding="utf-8", errors="ignore"))
                for lineno, line in enumerate(clean.splitlines(), 1):
                    if raw_assert_pat.search(line):
                        owned_asserts.append(f"{p.relative_to(REPO)}:{lineno}")
    if owned_asserts:
        fail(errors, f"Raw assert() found in SandRunes-owned C++/ObjC++/Metal (use GGML_ASSERT): {', '.join(owned_asserts[:10])}")
    else:
        ok("SandRunes-owned C++/ObjC++/Metal have 0 raw assert() calls")

    # 1b. Hard gate: zero setenv()/unsetenv() in library & mobile native paths
    env_mut_hits: list[str] = []
    for d in (REPO / "src", REPO / "mobile/android/jni", REPO / "mobile/ios/src", REPO / "ggml/src/ggml-metal"):
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix in (".c", ".cpp", ".h", ".hpp", ".m", ".mm"):
                clean = _strip_c_comments(p.read_text(encoding="utf-8", errors="ignore"))
                for lineno, line in enumerate(clean.splitlines(), 1):
                    if env_mut_pat.search(line):
                        env_mut_hits.append(f"{p.relative_to(REPO)}:{lineno}")
    if env_mut_hits:
        fail(errors, f"setenv()/unsetenv() forbidden in library/mobile paths: {', '.join(env_mut_hits[:10])}")
    else:
        ok("Library and mobile native paths have 0 setenv()/unsetenv() calls")

    # 1c. Hard gate: zero unguarded atoi/stoi/stoul/strtof(..., nullptr) in SandRunes-owned adapter & mobile files
    owned_parse_files = (
        REPO / "src/models/kloop_v2_loader.hpp",
        REPO / "src/models/lfm2moe.cpp",
        REPO / "src/models/minicpm5-moe.cpp",
        REPO / "src/models/minicpm5-kloop-v3.cpp",
        REPO / "src/models/kyanite_engram_v2.hpp",
        REPO / "mobile/android/jni/sandrune_jni.cpp",
        REPO / "mobile/ios/src/sandrune_ios.mm",
    )
    parse_hits: list[str] = []
    for p in owned_parse_files:
        if not p.is_file():
            continue
        clean = _strip_c_comments(p.read_text(encoding="utf-8", errors="ignore"))
        for lineno, line in enumerate(clean.splitlines(), 1):
            if unsafe_num_pat.search(line):
                parse_hits.append(f"{p.relative_to(REPO)}:{lineno}")
    if parse_hits:
        fail(errors, f"Unguarded atoi/stoi/stoul/strtof found in SandRunes-owned code: {', '.join(parse_hits[:10])}")
    else:
        ok("SandRunes-owned adapter/mobile files have 0 unguarded atoi/stoi/stoul/strtof calls")

    # 1d. Hard gate: zero raw std::ifstream in POSIX-path adapter loaders (use O_NOFOLLOW snapshot loader)
    ifstream_hits: list[str] = []
    for rel in (
        "src/models/kloop_v2_loader.hpp",
        "src/models/lfm2moe.cpp",
        "src/models/minicpm5-moe.cpp",
        "src/models/kyanite_engram_v2.hpp",
    ):
        p = REPO / rel
        if not p.is_file():
            continue
        clean = _strip_c_comments(p.read_text(encoding="utf-8", errors="ignore"))
        for lineno, line in enumerate(clean.splitlines(), 1):
            if "std::ifstream" in line:
                ifstream_hits.append(f"{rel}:{lineno}")
    if ifstream_hits:
        fail(errors, f"Raw std::ifstream found in adapter loader (use O_NOFOLLOW snapshot): {', '.join(ifstream_hits[:10])}")
    else:
        ok("Adapter loaders have 0 raw std::ifstream calls")

    # 2. Hard gate: zero -DNDEBUG-strippable assert()/pack_assert() added in Mesa Honeykrisp patch (D2-01/P2-08)
    mesa_patch = REPO / "docs/sandrune/patches/mesa-honeykrisp-coopmat-rfc.patch"
    if mesa_patch.is_file():
        patch_asserts = re.findall(r"^\+.*\b(?:pack_)?assert\s*\(", mesa_patch.read_text(encoding="utf-8"), re.M)
        if patch_asserts:
            fail(errors, f"Mesa patch adds {len(patch_asserts)} debug-only assert()/pack_assert() call(s)")
        else:
            ok("Mesa Honeykrisp patch has 0 debug-only assert()/pack_assert() calls")

    # 3. Hard gate: Virtual MmTypeA ID parity across ggml_type_ids.glsl, verify_agx_pipeline.py, ggml-vulkan-types.h, and ggml-vulkan.cpp (D1-04/D7-01)
    ids_glsl = REPO / "ggml/src/ggml-vulkan/vulkan-shaders/ggml_type_ids.glsl"
    agx_ver = REPO / "tools/sandrune/verifiers/verify_agx_pipeline.py"
    vk_cpp = REPO / "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
    vk_types = REPO / "ggml/src/ggml-vulkan/ggml-vulkan-types.h"
    if ids_glsl.is_file() and agx_ver.is_file() and vk_cpp.is_file():
        glsl_ids = {
            m.group(1): int(m.group(2))
            for m in re.finditer(r"^#define\s+(GGML_TYPE_\w+_SB\d+)\s+(\d+)u\b", ids_glsl.read_text(encoding="utf-8"), re.M)
        }
        py_ids = {
            m.group(1): int(m.group(2))
            for m in re.finditer(r'"(GGML_TYPE_\w+_SB\d+)":\s*(\d+)', agx_ver.read_text(encoding="utf-8"))
        }
        vk_txt = vk_cpp.read_text(encoding="utf-8")
        vk_types_txt = vk_types.read_text(encoding="utf-8") if vk_types.is_file() else ""
        id_issues: list[str] = []
        if glsl_ids != py_ids:
            id_issues.append(f"ggml_type_ids.glsl {glsl_ids} != verify_agx_pipeline.py {py_ids}")
        for name, val in sorted(glsl_ids.items()):
            vk_const = name.replace("GGML_TYPE_", "GGML_VK_TYPE_", 1)
            defined_in_types = re.search(rf"\b{vk_const}\s*=\s*{val}u\b", vk_types_txt) is not None
            used_via_traits = (
                defined_in_types
                and re.search(r"ggml_vk_soa_layout_traits_for\([^)]*\)\.mm_type_a\b", vk_txt) is not None
            )
            if f"{val}u" not in vk_txt and not used_via_traits:
                id_issues.append(f"{name}={val}u not referenced in ggml-vulkan.cpp or GGML_VK_TYPE_* traits")
        if id_issues:
            fail(errors, "Virtual MmTypeA ID parity failed: " + "; ".join(id_issues))
        else:
            ok(f"Virtual MmTypeA ID parity verified ({len(glsl_ids)} SB IDs)")

    # 4. SoA layout exhaustiveness in ggml_vk_soa_sb_bytes / ggml_vk_soa_layout_traits_for (D7-01/P2-28)
    if vk_types.is_file() and vk_cpp.is_file():
        vk_types_txt = vk_types.read_text(encoding="utf-8")
        m_enum = re.search(r"enum class vk_soa_layout\s*:[^{]*\{([^}]+)\}", vk_types_txt)
        if m_enum:
            members = [
                tok.split("=")[0].strip()
                for tok in m_enum.group(1).split(",")
                if tok.strip() and not tok.strip().startswith("//")
            ]
            non_none = [m for m in members if m and m != "NONE"]
            vk_txt = vk_cpp.read_text(encoding="utf-8")
            m_sb = re.search(r"ggml_vk_soa_sb_bytes\s*\([^)]*\)\s*\{(.*?)\n\}", vk_txt, re.S)
            sb_body = m_sb.group(1) if m_sb else ""
            if "ggml_vk_soa_layout_traits_for" in sb_body:
                m_tr = re.search(r"ggml_vk_soa_layout_traits_for\s*\([^)]*\)\s*\{(.*?)\n\}", vk_types_txt, re.S)
                check_body = m_tr.group(1) if m_tr else ""
                check_label = "ggml_vk_soa_layout_traits_for"
            else:
                check_body = sb_body
                check_label = "ggml_vk_soa_sb_bytes"
            missing_sb = [m for m in non_none if f"vk_soa_layout::{m}" not in check_body]
            if missing_sb:
                fail(errors, f"{check_label} missing vk_soa_layout case(s): {', '.join(missing_sb)}")
            else:
                ok(f"{check_label} covers all {len(non_none)} vk_soa_layout members")

    # 5. Cross-PR tracked invariants (WARN on origin/main until Wave 1/2B land; FAIL under --strict-invariants)
    # (a) Engram v2 attach_graph_input definition and model call sites (non-vacuous check)
    check_engram_attach_lifecycle(REPO, errors, strict_invariants=strict_invariants)

    # (b) SANDRUNE_OVERRIDE_VARS sync vs ggml-vulkan.cpp GGML_VK_FORCE_* / *_DISABLE (P2-13)
    cli_path = REPO / "tools/sandrune/sandrune"
    if cli_path.is_file() and vk_cpp.is_file():
        cli_txt = cli_path.read_text(encoding="utf-8")
        vk_txt = vk_cpp.read_text(encoding="utf-8")
        m_ov = re.search(r"SANDRUNE_OVERRIDE_VARS\s*=\s*\((.*?)\)", cli_txt, re.S)
        ov_vars = set(re.findall(r'"([A-Z0-9_]+)"', m_ov.group(1))) if m_ov else set()
        vk_flags = set(re.findall(r'"(GGML_VK_FORCE_[A-Z0-9_]+|GGML_VK_[A-Z0-9_]+_DISABLE)"', vk_txt))
        missing_ov = sorted(vk_flags - ov_vars)
        if missing_ov:
            warn_or_fail(
                errors, strict_invariants,
                f"SANDRUNE_OVERRIDE_VARS missing {len(missing_ov)} Vulkan flag(s) (P2-13, pending t3-fix-control): {', '.join(missing_ov)}",
            )
        else:
            ok(f"SANDRUNE_OVERRIDE_VARS covers all {len(vk_flags)} FORCE/*_DISABLE Vulkan flags")

    # (c) Shared Mesh SSRF vector fixture parity (D6-02/P2-27)
    vec_exists = any((REPO / rel).is_file() for rel in ("tools/sandrune/mesh_host_vectors.json", "tests/mesh_ssrf_vectors.json"))
    if not vec_exists:
        warn_or_fail(errors, strict_invariants, "Shared Mesh SSRF conformance vector fixture missing (D6-02/P2-27, pending t3-fix-control)")
    else:
        ok("Shared Mesh SSRF conformance vector fixture present")

    # (d) mobile/ ThermalGate mutex & tools/server make_room bounded wait (D6-01/D4-01)
    tg = REPO / "mobile/ios/src/ThermalGate.hpp"
    if tg.is_file():
        tg_txt = tg.read_text(encoding="utf-8")
        if "std::mutex" not in tg_txt:
            warn_or_fail(errors, strict_invariants, "mobile/ios/src/ThermalGate.hpp includes <mutex> without std::mutex member (D6-01, pending t3-fix-control)")
        else:
            ok("mobile/ios/src/ThermalGate.hpp synchronized with std::mutex")
    sm_sched = REPO / "tools/server/server-models-sched.cpp"
    if sm_sched.is_file():
        sm_txt = _strip_c_comments(sm_sched.read_text(encoding="utf-8"))
        has_unbounded = "models.cv.wait(" in sm_txt
        has_bounded = ("models.cv.wait_for(" in sm_txt) or ("models.cv.wait_until(" in sm_txt)
        if has_unbounded or not has_bounded:
            warn_or_fail(errors, strict_invariants, "tools/server/server-models-sched.cpp uses unbounded models.cv.wait() (use wait_for/wait_until)")
        else:
            ok("tools/server/server-models-sched.cpp uses bounded wait_for()/wait_until()")


def check_ci_unit_coverage(errors: list[str]) -> None:
    """Deterministically enforce that the ASan/UBSan CI step builds AND runs all fast
    C++ unit tests, so a test can never silently drop out of sanitizer coverage (false green)."""
    if not CI_ASAN_WORKFLOW.is_file():
        fail(errors, f"CI workflow not found: {CI_ASAN_WORKFLOW.relative_to(REPO)}")
        return

    lines = CI_ASAN_WORKFLOW.read_text(encoding="utf-8").splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip() == f"- name: {CI_ASAN_STEP_NAME}":
            start = i
            break
    if start is None:
        fail(errors, f"CI step '{CI_ASAN_STEP_NAME}' not found in {CI_ASAN_WORKFLOW.relative_to(REPO)}")
        return

    # Collect the step's YAML block up to the next step at the same list indentation.
    indent = len(lines[start]) - len(lines[start].lstrip())
    block_lines = [lines[start]]
    for line in lines[start + 1 :]:
        lstripped = line.strip()
        if lstripped.startswith("- ") and (len(line) - len(line.lstrip())) <= indent:
            break
        block_lines.append(line)

    # Reassemble backslash-continued shell commands into single logical lines.
    logical: list[str] = []
    pending = ""
    for raw in block_lines:
        stripped = raw.rstrip()
        if stripped.endswith("\\"):
            pending += stripped[:-1] + " "
        else:
            logical.append(pending + stripped)
            pending = ""
    if pending:
        logical.append(pending)

    built: set[str] = set()
    active_lines: list[str] = []
    for logical_line in logical:
        code_only = re.sub(r"(?:^|\s)#.*$", "", logical_line)
        active_lines.append(code_only)
        if "cmake --build" in code_only and "--target" in code_only:
            _, _, targets = code_only.partition("--target")
            built.update(targets.split())

    block = "\n".join(active_lines)
    not_built = [name for name in CI_ASAN_UNIT_TESTS if name not in built]
    not_run = [
        name
        for name in CI_ASAN_UNIT_TESTS
        if not re.search(r"\./build-asan/bin/" + re.escape(name) + r"(?![A-Za-z0-9._-])", block)
    ]
    if not_built or not_run:
        detail: list[str] = []
        if not_built:
            detail.append("not in --target: " + ", ".join(not_built))
        if not_run:
            detail.append("not executed: " + ", ".join(not_run))
        fail(errors, f"CI ASan/UBSan step does not cover all fast C++ unit tests: {'; '.join(detail)}")
    else:
        ok(f"CI ASan/UBSan step builds and runs all {len(CI_ASAN_UNIT_TESTS)} fast C++ unit tests")


def check_ui_v62_semantic_parity(errors: list[str]) -> None:
    """Shift-left guardrail (#286/#287): enforce v6.2 Pale Silica semantic roles,
    static substrate, themed modals, mobile Documents/Engram wiring, and Web GUI endpoints."""
    ios_ui = REPO / "mobile/ios/Sources/SandruneKit/UI"
    and_ui = REPO / "mobile/android/kotlin/tech/kyanitelabs/sandrune/ui"

    ios_app = (ios_ui / "SandruneMobileAppView.swift").read_text(encoding="utf-8")
    ios_theme = (ios_ui / "SilicaTheme.swift").read_text(encoding="utf-8")
    ios_gauge = (ios_ui / "SiliconRoofGaugeView.swift").read_text(encoding="utf-8")
    ios_state = (ios_ui / "SandruneMobileState.swift").read_text(encoding="utf-8")
    ios_dev = (ios_ui / "SandruneDeviceView.swift").read_text(encoding="utf-8")

    and_app = (and_ui / "SandruneMobileApp.kt").read_text(encoding="utf-8")
    and_theme = (and_ui / "SilicaTheme.kt").read_text(encoding="utf-8")
    and_gauge = (and_ui / "SiliconRoofGauge.kt").read_text(encoding="utf-8")
    and_state = (and_ui / "SandruneMobileState.kt").read_text(encoding="utf-8")

    web_html = (REPO / "tools/sandrune/ui_assets/index.html").read_text(encoding="utf-8")
    ui_srv = (REPO / "tools/sandrune/ui_server.py").read_text(encoding="utf-8")
    tui_src = (REPO / "tools/sandrune/sandrune-tui").read_text(encoding="utf-8")
    waybar_css = (REPO / "tools/sandrune/omarchy/waybar-sandrune.css").read_text(encoding="utf-8")

    issues: list[str] = []
    # 1. Cross-surface semantic token & shell regression guard (#287)
    if ".tint(theme.accentCopper)" in ios_app or ".tint(theme.euvCyan)" not in ios_app:
        issues.append("iOS app root .tint must bind to theme.euvCyan (petrol), never accentCopper (cream)")
    if "Silica Reticle v6.0" in ios_app or "Silica Reticle v6.0" in and_app:
        issues.append("Legacy v6.0 shell banner found in mobile UI")
    if "Form {" in ios_app or ".foregroundColor(.red)" in ios_app or ".foregroundColor(.secondary)" in ios_app:
        issues.append("Unthemed stock SwiftUI Form/.red/.secondary found in SandruneMobileAppView.swift")
    if "TimelineView(" in ios_theme:
        issues.append("Animated TimelineView loop regressed into iOS SilicaAsciiBackground")
    if "while (true)" in and_theme:
        issues.append("Infinite animation loop regressed into Android SilicaAsciiBackground")
    if "primary = silicaColors.accentCopper" in and_theme or "primary = silicaColors.euvCyan" not in and_theme:
        issues.append("Android Material colorScheme.primary must bind to silicaColors.euvCyan, never accentCopper")
    if "theme.duneOchre.opacity(0.45)" in ios_gauge or "colors.duneOchre.copy(alpha = 0.45f)" in and_gauge:
        issues.append("Neon chartreuse dune fill regressed into mobile SiliconRoofGauge")
    if "--accent:var(--euv-cyan)" not in web_html or "#asciiBg" in web_html:
        issues.append("Web GUI must bind --accent to --euv-cyan and omit legacy #asciiBg gutter")
    if "color: @sr_warn_ink" not in waybar_css:
        issues.append("Waybar .warn must use theme-safe @sr_warn_ink")
    if "(24, 24, 24, 24, 24" in tui_src or "(223, 187, 80, 79," in tui_src:
        issues.append("sandrune-tui palette regressed to monochrome light or beige/green-error dark slots")

    # 2. Mobile storage and explicit-only .keng Engram v2 wiring: KENG v1
    # does not bind a payload to a target checkpoint. Keep discovery separate
    # from load authority and verify both ordinary and explicit picker paths.
    if ("userDocumentsDirectory" not in ios_state or "engine.loadExplicit(files, originalURL: url" not in ios_state or "SandruneFileIdentity.capture(url) == expected" not in ios_state
            or "engramURL: resolveSiblingEngram" in ios_state or "engramURL ?? item.engramURL" in ios_state
            or ios_state.count("resolveSiblingEngram(") != 1
            or "await viewModel.loadExplicitModel(target, expected: identity, sidecar: picked)" not in ios_app
            or "engramTarget = nil" not in ios_app or "Load selected + .keng" not in ios_app):
        issues.append("iOS missing Documents scan or explicit-only model-bound .keng selection; sibling inference must not load")
    if "phase == .active" not in ios_dev or ".refreshable" not in ios_app:
        issues.append("iOS missing foreground active rescan or pull-to-refresh in Models")
    if ("DIRECTORY_DOWNLOADS" not in and_state or "DIRECTORY_DOCUMENTS" not in and_state
            or and_state.count("resolveSiblingEngram(") != 1 or "engramPath = resolveSiblingEngram" in and_state
            or "resolveSiblingEngram(" in and_app or "entry.engramPath ?:" in and_app
            or "engramPath = null" not in and_app or "controller.loadExplicitModel(files, File(path), identity" not in and_app or "LocalFileIdentity.capture(original) == expected" not in and_state
            or "engramTarget = null" not in and_app or "Load selected + .keng" not in and_app):
        issues.append("Android missing Downloads/Documents scan or explicit-only model-bound .keng selection; sibling inference must not load")
    if "Lifecycle.Event.ON_RESUME" not in and_app:
        issues.append("Android missing ON_RESUME model rescan hook")

    # 3. Web GUI live-endpoint contract check
    mesh_router_src = (REPO / "tools/sandrune/mesh_router.py").read_text(encoding="utf-8") if (REPO / "tools/sandrune/mesh_router.py").is_file() else ""
    router_known = {"/models", "/models/load", "/models/unload", "/v1/models", "/v1/chat/completions"}
    for ep in sorted(set(re.findall(r"['\"](/(?:api|v1|models)(?:/[a-zA-Z0-9_{}.-]+)*)['\"]", web_html))):
        clean_ep = ep.split("?")[0]
        if clean_ep in router_known or clean_ep.startswith("/api/stt/"):
            continue
        if clean_ep not in ui_srv and clean_ep not in mesh_router_src:
            issues.append(f"Web GUI references unknown endpoint {clean_ep}")

    if issues:
        fail(errors, "UI v6.2 / mobile storage / endpoint contract failed:\n  " + "\n  ".join(issues))
    else:
        ok("UI v6.2 semantic parity, mobile Documents+Engram wiring, and Web GUI endpoint contracts verified")


def check_python_hygiene(errors: list[str]) -> None:
    """CONTRIBUTING.md naming + whitespace rules as executable checks:
    Python filenames are lowercase underscores; no trailing whitespace in
    tools/sandrune Python sources (new files included)."""
    bad_names = [
        p.name for p in sorted((REPO / "tools/sandrune").rglob("*.py"))
        if not re.fullmatch(r"[a-z0-9_]+", p.stem)
    ]
    if bad_names:
        fail(errors, "Python filenames must be lowercase underscores: " + ", ".join(bad_names))
    else:
        ok("tools/sandrune Python filenames are lowercase underscores")

    trailing: list[str] = []
    for p in sorted((REPO / "tools/sandrune").rglob("*.py")):
        try:
            for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if line != line.rstrip():
                    trailing.append(f"{p.relative_to(REPO)}:{i}")
                    if len(trailing) >= 5:
                        break
        except OSError:
            continue
        if len(trailing) >= 5:
            break
    if trailing:
        fail(errors, "Trailing whitespace in tools/sandrune Python sources: " + ", ".join(trailing) + " ...")
    else:
        ok("tools/sandrune Python sources have no trailing whitespace")

    ts = REPO / "tools/sandrune"
    required_dirs = ("verifiers", "receipts", "tests", "lab")
    missing_dirs = [d for d in required_dirs if not (ts / d).is_dir()]
    stray_verifiers = sorted(p.name for p in ts.glob("verify_*.py") if p.name != "verify_formal.py")
    stray_receipts = sorted(p.name for p in ts.glob("*receipt*.json"))
    if missing_dirs or stray_verifiers or stray_receipts:
        parts = []
        if missing_dirs:
            parts.append(f"missing dirs: {missing_dirs}")
        if stray_verifiers:
            parts.append(f"stray root verifiers (move to verifiers/): {stray_verifiers}")
        if stray_receipts:
            parts.append(f"stray root receipts (move to receipts/): {stray_receipts}")
        fail(errors, "tools/sandrune package layout violation: " + "; ".join(parts))
    else:
        ok("tools/sandrune package layout contract clean (verifiers/, receipts/, tests/, lab/)")

def _has_shared_guard_entry(fn: ast.FunctionDef | None, require_loopback_only: bool = False) -> bool:
    """Entry via the shared _guard_json_post prologue: either
    `body = self._guard_json_post(...)` + `if body is None: return`, or
    `if self._guard_json_post(...) is None: return`. Loopback-strict routes must pass
    loopback_only=True. The shared guard itself is checked separately below."""
    if fn is None:
        return False
    stmts = _non_doc_body(fn)
    if not stmts:
        return False
    first = stmts[0]
    if isinstance(first, ast.Assign) and isinstance(first.value, ast.Call) \
            and isinstance(first.value.func, ast.Attribute) and first.value.func.attr == "_guard_json_post":
        call = first.value
        tail = stmts[1] if len(stmts) > 1 else None
    elif isinstance(first, ast.If) and isinstance(first.test, ast.Compare) \
            and isinstance(first.test.ops[0], ast.Is) \
            and isinstance(first.test.comparators[0], ast.Constant) \
            and first.test.comparators[0].value is None \
            and isinstance(first.test.left, ast.Call) \
            and isinstance(first.test.left.func, ast.Attribute) \
            and first.test.left.func.attr == "_guard_json_post":
        call = first.test.left
        tail = first
    else:
        return False
    if require_loopback_only:
        strict = any(
            kw.arg == "loopback_only" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in call.keywords
        )
        if not strict:
            return False
    if isinstance(tail, ast.If) and isinstance(tail.test, ast.Compare) \
            and isinstance(tail.test.ops[0], ast.Is) \
            and isinstance(tail.test.comparators[0], ast.Constant) \
            and tail.test.comparators[0].value is None:
        return _body_exits(tail.body)
    return False


def _first_attr_idx(stmts: list[ast.stmt], attr: str) -> int:
    """Index of the first statement that touches `.<attr>`, or -1."""
    for idx, stmt in enumerate(stmts):
        if any(isinstance(n, ast.Attribute) and n.attr == attr for n in ast.walk(stmt)):
            return idx
    return -1


def _assigned_names(stmt: ast.stmt) -> set[str]:
    if isinstance(stmt, ast.Assign):
        return {t.id for t in stmt.targets if isinstance(t, ast.Name)}
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        return {stmt.target.id}
    return set()


def _returns_none(stmts: list[ast.stmt]) -> bool:
    return bool(stmts) and isinstance(stmts[-1], ast.Return) and (
        stmts[-1].value is None
        or (isinstance(stmts[-1].value, ast.Constant) and stmts[-1].value.value is None)
    )


def _shared_guard_prologue_issues(fn: ast.FunctionDef) -> list[str]:
    """Invariants of _guard_json_post itself: `loopback_only` selects the peer gate, a denied peer
    returns, same-origin is checked before tailnet auth, a failed auth is raised on before the body
    is read, and a _RequestError is answered and reported as None."""
    stmts = _non_doc_body(fn)
    issues: list[str] = []
    gate = stmts[0].value if stmts and isinstance(stmts[0], ast.Assign) else None
    gate_ok = (
        isinstance(gate, ast.IfExp)
        and isinstance(gate.test, ast.Name)
        and gate.test.id == "loopback_only"
        and _has_name_or_attr(gate.body, {"_is_loopback_peer"})
        and _has_name_or_attr(gate.orelse, {"_peer_allowed"})
    )
    if not gate_ok:
        issues.append("_guard_json_post missing 'loopback_only' choice between _is_loopback_peer and _peer_allowed")
    elif not _has_entry_guard(fn, 2, {"allowed"}, require_negated=True):
        issues.append("_guard_json_post missing fail-closed 'if not allowed' return guard")
    try_idx = next((i for i, s in enumerate(stmts) if isinstance(s, ast.Try)), -1)
    if try_idx < 0:
        issues.append("_guard_json_post missing its _RequestError try block")
        return issues
    if _first_attr_idx(stmts[:try_idx], "_read_json_object") >= 0:
        issues.append("_guard_json_post must not read the body before same-origin and tailnet auth")
    block = stmts[try_idx].body
    i_origin = _first_attr_idx(block, "_require_same_origin_json_post")
    i_auth = _first_attr_idx(block, "_check_tailnet_auth")
    i_read = _first_attr_idx(block, "_read_json_object")
    if not 0 <= i_origin < i_auth:
        issues.append("_guard_json_post must call _require_same_origin_json_post before _check_tailnet_auth")
    i_auth_gate = -1
    if i_auth >= 0:
        names = _assigned_names(block[i_auth])
        i_auth_gate = next(
            (
                i
                for i in range(i_auth + 1, len(block))
                if isinstance(block[i], ast.If)
                and _has_name_or_attr(block[i].test, names)
                and _body_exits(block[i].body)
            ),
            -1,
        )
    if not i_auth < i_auth_gate < i_read:
        issues.append("_guard_json_post must raise on a failed _check_tailnet_auth before _read_json_object")
    caught = [
        h for h in stmts[try_idx].handlers if h.type is not None and _has_name_or_attr(h.type, {"_RequestError"})
    ]
    if not caught:
        issues.append("_guard_json_post must catch _RequestError")
    for handler in caught:
        if _first_attr_idx(handler.body, "_send_json") < 0 or not _returns_none(handler.body):
            issues.append("_guard_json_post must answer a _RequestError with _send_json and return None")
    return issues


# Every handler whose first statement must be a peer gate. The flag is True for the loopback-ONLY
# routes (Code Mode, the MCP bridge, the runner-models proxy): there the tailnet-aware
# _peer_allowed fallback must never substitute for the strict _is_loopback_peer gate.
_UI_PEER_GATED_HANDLERS: tuple[tuple[str, bool], ...] = (
    ("_handle_read", False),
    ("_handle_code_post", True),
    ("_handle_chat_stream", False),
    ("_handle_peers_post", False),
    ("_handle_mesh_control_post", False),
    ("_handle_auth_login", False),
    ("_handle_auth_logout", False),
    ("_handle_mcp_post", True),
    ("_handle_sessions_post", False),
    ("_handle_failover_drill_post", False),
    ("_handle_runner_models_post", True),
)


def check_ui_server_entry_guards(ui_srv: Path, errors: list[str]) -> None:
    """AST-verify the loopback/tailnet ENTRY guards in one ui_server.py (P2-32: reject dead/late guards)."""
    tree = ast.parse(ui_srv.read_text(encoding="utf-8"), filename=str(ui_srv))
    fn_nodes = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}

    ui_issues: list[str] = []
    if not _has_entry_guard(
        fn_nodes.get("create_ui_server"), 6, {"_is_loopback_bind_host"},
        allow_raise_only=True, require_negated=True,
    ):
        ui_issues.append("create_ui_server missing early 'if not _is_loopback_bind_host' raise guard")
    if not _has_entry_guard(
        fn_nodes.get("_peer_allowed"), 5, {"_is_loopback_peer"}, require_negated=False,
    ) or not _has_entry_guard(
        fn_nodes.get("_peer_allowed"), 5, {"allow_tailnet"}, require_negated=True,
    ):
        ui_issues.append("_peer_allowed missing early '_is_loopback_peer' / 'if not allow_tailnet' fail-closed guards")
    for handler, loopback_only in _UI_PEER_GATED_HANDLERS:
        targets = {"_is_loopback_peer"} if loopback_only else {"_is_loopback_peer", "_peer_allowed"}
        label = "_is_loopback_peer" if loopback_only else "_is_loopback_peer/_peer_allowed"
        if not (
            _has_entry_guard(fn_nodes.get(handler), 1, targets, require_negated=True)
            or _has_shared_guard_entry(fn_nodes.get(handler), require_loopback_only=loopback_only)
        ):
            ui_issues.append(f"{handler} missing first-statement 'if not {label}' return guard")
    shared_guard = fn_nodes.get("_guard_json_post")
    if shared_guard is not None:
        ui_issues.extend(_shared_guard_prologue_issues(shared_guard))
    if not _has_entry_guard(
        fn_nodes.get("_handle_stt"), 3, {"client_address"}, require_neq=True,
    ):
        ui_issues.append("_handle_stt missing early 'client_address != ...' return guard")
    if ui_issues:
        fail(errors, "ui_server.py loopback entry-guard check failed: " + "; ".join(ui_issues))
    else:
        ok("ui_server.py loopback/tailnet bind & peer entry-guard invariants verified by AST")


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

    # Check added C/C++/ObjC/GLSL lines strictly against validated base ref
    diff_res = run(["git", "diff", "-U0", base, "--", "*.c", "*.cpp", "*.h", "*.hpp", "*.m", "*.mm", "*.comp", "*.glsl"])
    if diff_res.returncode != 0:
        fail(errors, f"git diff -U0 {base} failed:\n{diff_res.stderr}".strip())
        return

    bad_files: list[str] = []
    bad_asserts: list[str] = []
    cur_file = ""
    raw_assert_pat = re.compile(r"\bassert\s*\(")
    for line in diff_res.stdout.splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:]
        elif line.startswith("+") and not line.startswith("+++"):
            if any(ord(ch) >= 128 for ch in line):
                bad_files.append(f"{cur_file}: {line[1:].strip()[:80]}")
            if (
                cur_file.endswith((".c", ".cpp", ".h", ".hpp", ".m", ".mm"))
                and "/tests/" not in f"/{cur_file}"
                and not cur_file.startswith("tests/")
                and raw_assert_pat.search(line[1:])
            ):
                bad_asserts.append(f"{cur_file}: {line[1:].strip()[:80]}")
    if bad_files:
        fail(errors, "Non-ASCII characters added in C/C++/ObjC/GLSL:\n  " + "\n  ".join(bad_files[:10]))
    else:
        ok("Added C/C++/ObjC/GLSL lines are strictly ASCII")
    if bad_asserts:
        fail(errors, "New raw assert() added in non-test C/C++/ObjC (use GGML_ASSERT):\n  " + "\n  ".join(bad_asserts[:10]))
    else:
        ok("No new raw assert() added in non-test C/C++/ObjC")


DIFF_SCOPED_TEST_RULES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (
        (
            "Dockerfile",
            "packaging/oci/",
            ".github/workflows/sandrune-oci.yml",
            "tools/sandrune/packaging/resolve_release_identity.sh",
        ),
        ("tools.sandrune.test_oci_packaging", "tools.sandrune.tests.test_oci_identity"),
    ),
    (
        (".github/workflows/sandrune-ios.yml", "mobile/ios/"),
        ("tools.sandrune.test_ios_portability",),
    ),
    (
        (".github/workflows/sandrune-android.yml", "mobile/android/"),
        ("tools.sandrune.test_android_portability",),
    ),
    (
        (".github/workflows/sandrune-windows.yml",),
        ("tools.sandrune.test_windows_portability",),
    ),
    (
        (
            ".github/workflows/sandrune-release.yml",
            "packaging/",
            "tools/sandrune/packaging/",
            "tools/sandrune/runtime_bootstrap.py",
        ),
        (
            "tools.sandrune.tests.test_release_preflight",
            "tools.sandrune.tests.test_release_doors_and_manifests",
            "tools.sandrune.test_runtime_bootstrap",
        ),
    ),
    (
        (
            ".github/workflows/sandrune-ci.yml",
            ".github/workflows/sandrune-public-claims.yml",
            ".githooks/",
            "tools/sandrune/install_git_hooks.sh",
        ),
        ("tools.sandrune.tests.test_shift_left_gates",),
    ),
    (
        (".github/workflows/sandrune-sdk-publish.yml", "sdk/"),
        ("tools.sandrune.tests.test_sdk_publish_workflow",),
    ),
)

_POSIX_ONLY_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s*[<"](unistd\.h|sys/mman\.h|dlfcn\.h|sys/ioctl\.h|sys/socket\.h|arpa/inet\.h|netdb\.h|pthread\.h)[>"]'
)
_GNU_ATTR_RE = re.compile(r"\b__attribute__\s*\(\s*\(")
_CROSS_PLATFORM_C_PREFIXES: tuple[str, ...] = ("src/", "common/", "include/", "tools/", "ggml/src/")
_PLATFORM_ONLY_PATH_RE = re.compile(
    r"(?:^|[/._-])(?:tests|test|linux|posix|unix|darwin|macos|apple|metal|dmabuf|android|ios|opencl|sycl|musa|cann|ane|omarchy|vulkan-shaders)(?:/|[._-])",
    re.IGNORECASE,
)
_GLSL_TEMPLATE_MACRO_RE = re.compile(
    r"\b(?:A_TYPE|B_TYPE|D_TYPE|ACC_TYPE|FLOAT_TYPE|LOAD_VEC_A|LOAD_VEC_B|BLOCK_SIZE|QUANT_K|DEQUANT_FUNC|MUL_MAT_ID|DATA_A_|K_QUANTS_PER_ITERATION|NEED_COMMON_DEFS)\b"
)
# Shaders that pass the standalone heuristic above but still need the defines
# vulkan-shaders-gen.cpp injects through an included template header. The
# values mirror the corresponding dict in process_shaders().
_GLSL_STANDALONE_DEFINES: dict[str, tuple[str, ...]] = {
    "ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp": (
        "FLOAT_TYPE=float", "USE_SUBGROUP_ADD=1", "USE_SUBGROUP_CLUSTERED=1",
    ),
    "ggml/src/ggml-vulkan/vulkan-shaders/lightning_indexer.comp": (
        "FLOAT_TYPE=float", "FLOAT_TYPEV4=vec4", "DATA_A_IQ4_NL=1",
    ),
}


def select_diff_scoped_tests(changed_files: list[str], repo_root: Path = REPO) -> list[str]:
    """Return deterministic, deduplicated unittest module names triggered by changed_files."""
    selected: list[str] = []
    seen: set[str] = set()

    def _add(mod: str) -> None:
        if mod not in seen:
            seen.add(mod)
            selected.append(mod)

    for rel in changed_files:
        norm = rel.replace("\\", "/")
        for patterns, modules in DIFF_SCOPED_TEST_RULES:
            matched = any(
                norm.startswith(pat) if pat.endswith("/") else norm == pat
                for pat in patterns
            )
            if matched:
                for mod in modules:
                    _add(mod)

        # Auto-map changed Python modules and test files under tools/sandrune/.
        if norm == "tools/sandrune/sandrune":
            if (repo_root / "tools/sandrune/tests/test_cli_tier13_wiring.py").is_file():
                _add("tools.sandrune.tests.test_cli_tier13_wiring")
            continue
        if norm.startswith("tools/sandrune/tests/") and norm.endswith(".py"):
            name = norm[len("tools/sandrune/tests/"):-3]
            if "/" not in name and name.startswith("test_"):
                _add(f"tools.sandrune.tests.{name}")
            continue
        if norm.startswith("tools/sandrune/packaging/") and norm.endswith(".py"):
            stem = norm[len("tools/sandrune/packaging/"):-3]
            if "/" not in stem and stem != "__init__":
                if (repo_root / "tools/sandrune/tests" / f"test_{stem}.py").is_file():
                    _add(f"tools.sandrune.tests.test_{stem}")
            continue
        if norm.startswith("tools/sandrune/") and norm.endswith(".py"):
            stem = norm[len("tools/sandrune/"):-3]
            if "/" not in stem and stem != "__init__":
                if stem.startswith("test_"):
                    _add(f"tools.sandrune.{stem}")
                else:
                    if (repo_root / "tools/sandrune/tests" / f"test_{stem}.py").is_file():
                        _add(f"tools.sandrune.tests.test_{stem}")
                    if (repo_root / "tools/sandrune" / f"test_{stem}.py").is_file():
                        _add(f"tools.sandrune.test_{stem}")
    return selected


_ARG_FLAG_RE = re.compile(r'"(--[a-z0-9][a-z0-9-]*)"')
_ARG_EXAMPLE_RE = re.compile(r"\bLLAMA_EXAMPLE_[A-Z0-9_]+\b")
_PLANNER_FLAG_LIT_RE = re.compile(r"""(['"])(--[a-z0-9][a-z0-9-]*)(?:=[^'"]*)?\1""")
_PLANNER_EXAMPLE_GATE_TOKENS: tuple[str, ...] = (
    "target_example",
    "TREE_NODES_EXAMPLES",
    "LLAMA_EXAMPLE_",
)


def _skip_c_string_or_comment(text: str, i: int) -> int:
    """Advance past a C string literal, char literal, or comment starting at i."""
    n = len(text)
    ch = text[i]
    if ch == "/" and i + 1 < n and text[i + 1] == "/":
        nl = text.find("\n", i + 2)
        return n if nl == -1 else nl + 1
    if ch == "/" and i + 1 < n and text[i + 1] == "*":
        end = text.find("*/", i + 2)
        return n if end == -1 else end + 2
    if ch in ('"', "'"):
        i += 1
        while i < n:
            if text[i] == "\\":
                i += 2
                continue
            if text[i] == ch:
                return i + 1
            i += 1
        return n
    return i + 1


def _find_matching_delim(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching close_ch for open_ch at open_idx, or -1."""
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "'") or (ch == "/" and i + 1 < n and text[i + 1] in ("/", "*")):
            i = _skip_c_string_or_comment(text, i)
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def parse_non_server_cli_flags(arg_cpp_text: str) -> set[str]:
    """Parse common/arg.cpp and return --flags scoped exclusively outside SERVER/COMMON."""
    flag_regs: dict[str, list[set[str] | None]] = {}
    pos = 0
    marker = "common_arg("
    n = len(arg_cpp_text)
    while True:
        idx = arg_cpp_text.find(marker, pos)
        if idx == -1:
            break
        open_paren = idx + len(marker) - 1
        close_paren = _find_matching_delim(arg_cpp_text, open_paren, "(", ")")
        if close_paren == -1:
            break
        pos = close_paren + 1

        # Extract flag literals from leading braced initializer list(s) of common_arg(...).
        flags: set[str] = set()
        scan = open_paren + 1
        while scan < close_paren:
            ch = arg_cpp_text[scan]
            if ch.isspace() or ch == ",":
                scan += 1
                continue
            if ch == "/" and scan + 1 < close_paren and arg_cpp_text[scan + 1] in ("/", "*"):
                scan = _skip_c_string_or_comment(arg_cpp_text, scan)
                continue
            if ch == "{":
                close_brace = _find_matching_delim(arg_cpp_text, scan, "{", "}")
                if close_brace == -1:
                    break
                list_txt = arg_cpp_text[scan + 1:close_brace]
                flags.update(_ARG_FLAG_RE.findall(list_txt))
                scan = close_brace + 1
                continue
            break

        if not flags:
            continue

        # Scan chained method calls following common_arg(...) up to ';'.
        chain_end = close_paren + 1
        paren_depth = 0
        while chain_end < n:
            ch = arg_cpp_text[chain_end]
            if ch in ('"', "'") or (ch == "/" and chain_end + 1 < n and arg_cpp_text[chain_end + 1] in ("/", "*")):
                chain_end = _skip_c_string_or_comment(arg_cpp_text, chain_end)
                continue
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                if paren_depth == 0:
                    break
                paren_depth -= 1
            elif ch == ";" and paren_depth == 0:
                break
            chain_end += 1

        chain_txt = arg_cpp_text[close_paren + 1:chain_end]
        examples: set[str] | None = None
        ex_idx = chain_txt.find(".set_examples(")
        if ex_idx != -1:
            ex_open = chain_txt.find("{", ex_idx)
            if ex_open != -1:
                ex_close = _find_matching_delim(chain_txt, ex_open, "{", "}")
                if ex_close != -1:
                    examples = set(_ARG_EXAMPLE_RE.findall(chain_txt[ex_open + 1:ex_close]))
        for fl in flags:
            flag_regs.setdefault(fl, []).append(examples)

    non_server: set[str] = set()
    for fl, regs in flag_regs.items():
        if not regs:
            continue
        if all(
            r is not None
            and "LLAMA_EXAMPLE_SERVER" not in r
            and "LLAMA_EXAMPLE_COMMON" not in r
            for r in regs
        ):
            non_server.add(fl)
    return non_server


def _enclosing_scope_text(source_text: str, lines: list[str], lineno_1based: int) -> str:
    """Return text of the innermost enclosing function/block for a line."""
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        lo = max(0, lineno_1based - 16)
        hi = min(len(lines), lineno_1based + 15)
        return "\n".join(lines[lo:hi])

    best_span: tuple[int, int] | None = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.If)):
            start = getattr(node, "lineno", 0)
            end = getattr(node, "end_lineno", start)
            if start <= lineno_1based <= end:
                # Prefer innermost function; allow innermost if-block if no function encloses.
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if best_span is None or (end - start) < (best_span[1] - best_span[0]):
                        best_span = (start, end)
                elif best_span is None:
                    best_span = (start, end)
    if best_span is not None:
        return "\n".join(lines[best_span[0] - 1:best_span[1]])
    lo = max(0, lineno_1based - 16)
    hi = min(len(lines), lineno_1based + 15)
    return "\n".join(lines[lo:hi])


def scan_planner_non_server_flags(
    source_text: str,
    non_server_flags: set[str],
    line_filter: set[int] | None = None,
) -> list[str]:
    """Flag string literals matching non-server CLI flags unless gated on example scope."""
    if not non_server_flags:
        return []
    lines = source_text.splitlines()
    hits: list[str] = []
    for lineno, line in enumerate(lines, 1):
        if line_filter is not None and lineno not in line_filter:
            continue
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        for m in _PLANNER_FLAG_LIT_RE.finditer(line):
            flag = m.group(2)
            if flag not in non_server_flags:
                continue
            scope_txt = _enclosing_scope_text(source_text, lines, lineno)
            if any(tok in scope_txt for tok in _PLANNER_EXAMPLE_GATE_TOKENS):
                continue
            hits.append(f"line {lineno}: non-server CLI flag '{flag}' emitted without example-scope gate")
    return hits


def check_planner_server_cli_flags(
    errors: list[str],
    added_py: dict[str, set[int]],
    arg_cpp_path: Path | None = None,
) -> None:
    """Verify newly added Python planner lines do not emit non-server flags unguarded."""
    if not added_py:
        ok("Planner/common/arg.cpp server CLI flag-scope check: no added Python lines")
        return
    cpp_path = arg_cpp_path or (REPO / "common/arg.cpp")
    if not cpp_path.is_file():
        print("[SKIP] common/arg.cpp not found for server CLI flag-scope check")
        return
    non_server_flags = parse_non_server_cli_flags(cpp_path.read_text(encoding="utf-8", errors="replace"))
    issues: list[str] = []
    for rel, lines_set in sorted(added_py.items()):
        norm = rel.replace("\\", "/")
        if "/tests/" in f"/{norm}" or norm.startswith("tests/") or Path(norm).name.startswith("test_"):
            continue
        fp = REPO / rel
        if not fp.is_file():
            continue
        txt = fp.read_text(encoding="utf-8", errors="replace")
        for hit in scan_planner_non_server_flags(txt, non_server_flags, line_filter=lines_set):
            issues.append(f"{rel}:{hit}")
    if issues:
        fail(errors, "Non-server CLI flag(s) referenced in added Python planner lines:\n  " + "\n  ".join(issues[:10]))
    else:
        ok(f"Planner/common/arg.cpp server CLI flag-scope check clean ({len(non_server_flags)} non-server flags)")


_PRINTF_CALL_RE = re.compile(
    r"\b(?:printf|fprintf|sprintf|snprintf|LOG_(?:INF|WRN|ERR|DBG|CNT)|GGML_LOG_(?:INFO|WARN|ERROR|DEBUG))\s*\("
)
_PRINTF_SPEC_RE = re.compile(r"%%|%(?:[-+ #0]*)(?:\*|\d+)?(?:\.(?:\*|\d+))?(hh|h|ll|l|j|z|t|L)?([diuoxXfFeEgGaAcspn])")
_PRINTF_64_ULL_CAST_RE = re.compile(
    r"\(\s*(?:uint64_t|int64_t|unsigned\s+long\s+long|long\s+long)\s*\)|\b\d+(?:ULL|LL|ull|ll)\b"
)
_PRINTF_STDINT64_CAST_RE = re.compile(r"\(\s*(?:uint64_t|int64_t)\s*\)")
_C_STR_LIT_RE = re.compile(r'"(?:\\.|[^"\\])*"')


def _split_top_level_args(arg_text: str) -> list[str]:
    """Split C function call arguments on top-level commas."""
    args: list[str] = []
    cur: list[str] = []
    depth = 0
    i = 0
    n = len(arg_text)
    while i < n:
        ch = arg_text[i]
        if ch in ('"', "'"):
            j = _skip_c_string_or_comment(arg_text, i)
            cur.append(arg_text[i:j])
            i = j
            continue
        if ch in ("(", "[", "{"):
            depth += 1
        elif ch in (")", "]", "}"):
            if depth > 0:
                depth -= 1
        elif ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


def scan_darwin_arm64_printf_portability(rel_path: str, text: str, added_lines: set[int]) -> list[str]:
    """Flag added printf-family calls with Darwin arm64 -Wformat mismatches on 64-bit/size_t types."""
    norm = rel_path.replace("\\", "/")
    if not norm.endswith((".c", ".cc", ".cpp", ".h", ".hpp", ".m", ".mm")):
        return []
    if not added_lines:
        return []
    clean = _strip_c_comments(text)
    issues: list[str] = []
    seen_hits: set[tuple[int, str]] = set()
    for m in _PRINTF_CALL_RE.finditer(clean):
        open_paren = m.end() - 1
        close_paren = _find_matching_delim(clean, open_paren, "(", ")")
        if close_paren == -1:
            continue
        start_line = clean.count("\n", 0, m.start()) + 1
        end_line = clean.count("\n", 0, close_paren) + 1
        if not any(start_line <= ln <= end_line for ln in added_lines):
            continue
        args = _split_top_level_args(clean[open_paren + 1:close_paren])
        if len(args) < 2:
            continue
        # Find the format string argument (0 for printf/LOG_*, 1 for fprintf/sprintf, 2 for snprintf).
        fmt_idx = -1
        for idx, arg in enumerate(args):
            if idx > 2:
                break
            if '"' in arg and not re.search(r"\bPRI[udi]64\b", arg):
                if _C_STR_LIT_RE.search(arg):
                    fmt_idx = idx
                    break
        if fmt_idx == -1:
            continue
        fmt_arg = args[fmt_idx]
        # Skip formats using PRI*64 macros (portable across LP64 Linux and Darwin arm64).
        fmt_parts = _C_STR_LIT_RE.findall(fmt_arg)
        if not fmt_parts:
            continue
        fmt_str = "".join(p[1:-1] for p in fmt_parts)
        val_args = args[fmt_idx + 1:]
        arg_pos = 0
        for sm in _PRINTF_SPEC_RE.finditer(fmt_str):
            tok = sm.group(0)
            if tok == "%%":
                continue
            # Skip dynamic width/precision '*' arguments.
            arg_pos += tok.count("*")
            length_mod = sm.group(1) or ""
            conv = sm.group(2)
            if arg_pos >= len(val_args):
                break
            val_expr = val_args[arg_pos]
            arg_pos += 1
            if length_mod == "z" and conv in ("u", "d"):
                if _PRINTF_64_ULL_CAST_RE.search(val_expr):
                    key = (start_line, f"%z{conv}")
                    if key not in seen_hits:
                        seen_hits.add(key)
                        issues.append(
                            f"{norm}:{start_line}: Darwin arm64 -Wformat hazard: '%z{conv}' paired with 64-bit/long-long arg '{val_expr}' (use PRIu64/PRId64 or (size_t))"
                        )
            elif length_mod == "l" and conv in ("u", "d"):
                if _PRINTF_STDINT64_CAST_RE.search(val_expr):
                    key = (start_line, f"%l{conv}")
                    if key not in seen_hits:
                        seen_hits.add(key)
                        issues.append(
                            f"{norm}:{start_line}: Darwin arm64 -Wformat hazard: '%l{conv}' paired with fixed-width 64-bit arg '{val_expr}' (use PRIu64/PRId64)"
                        )
    return issues


_JSON_DEPTH_HELPERS: tuple[str, ...] = (
    "_check_json_nesting_depth",
    "check_json_nesting_depth",
    "MAX_JSON_DEPTH",
    "loads_strict_json",
)


def _node_calls_json_loads(node: ast.AST) -> list[int]:
    """Return line numbers of json.loads(...) calls inside node."""
    lines: list[int] = []
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "loads"
            and isinstance(sub.func.value, ast.Name)
            and sub.func.value.id == "json"
        ):
            lines.append(getattr(sub, "lineno", 0))
    return lines


def _handler_catches_recursion_error(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return False
    if isinstance(handler.type, ast.Name) and handler.type.id == "RecursionError":
        return True
    if isinstance(handler.type, ast.Tuple):
        return any(isinstance(elt, ast.Name) and elt.id == "RecursionError" for elt in handler.type.elts)
    return False


def scan_unbounded_json_loads(rel_path: str, text: str, added_lines: set[int]) -> list[str]:
    """Fail closed when added code catches RecursionError around json.loads without a depth guard."""
    norm = rel_path.replace("\\", "/")
    if not norm.endswith(".py") or not added_lines:
        return []
    if norm.endswith("/planner_base.py") or norm == "planner_base.py":
        return []
    if "/tests/" in f"/{norm}" or norm.startswith("tests/"):
        return []
    try:
        tree = ast.parse(text, filename=norm)
    except SyntaxError:
        return []

    issues: list[str] = []
    lines = text.splitlines()
    # Map each Try node to its innermost enclosing function (if any).
    parent_fn: dict[ast.AST, ast.AST] = {}
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.walk(fn):
                if isinstance(child, ast.Try):
                    prev = parent_fn.get(child)
                    if prev is None or (
                        (getattr(fn, "end_lineno", 0) - getattr(fn, "lineno", 0))
                        < (getattr(prev, "end_lineno", 0) - getattr(prev, "lineno", 0))
                    ):
                        parent_fn[child] = fn

    for stmt in ast.walk(tree):
        if not isinstance(stmt, ast.Try):
            continue
        if not any(_handler_catches_recursion_error(h) for h in stmt.handlers):
            continue
        try_start = getattr(stmt, "lineno", 0)
        try_end = getattr(stmt, "end_lineno", try_start)
        if not any(try_start <= ln <= try_end for ln in added_lines):
            continue
        loads_lines: list[int] = []
        for body_stmt in stmt.body:
            loads_lines.extend(_node_calls_json_loads(body_stmt))
        if not loads_lines:
            continue
        owner = parent_fn.get(stmt)
        if owner is not None:
            ctx_txt = "\n".join(lines[getattr(owner, "lineno", 1) - 1:getattr(owner, "end_lineno", try_end)])
        else:
            ctx_txt = "\n".join(lines[max(0, try_start - 1):try_end])
        if any(helper in ctx_txt for helper in _JSON_DEPTH_HELPERS):
            continue
        issues.append(
            f"{norm}:{loads_lines[0]}: RecursionError around json.loads() without bounded depth guard (Python 3.15 _json may not raise RecursionError)"
        )
    return issues


def _changed_files_against_base(base: str) -> list[str]:
    cmds = [
        ["git", "diff", "--name-only"],
        ["git", "diff", "--cached", "--name-only"],
    ]
    if base != "HEAD":
        cmds.insert(0, ["git", "diff", "--name-only", f"{base}...HEAD"])
    files: set[str] = set()
    for cmd in cmds:
        res = run(cmd)
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                line = line.strip()
                if line:
                    files.add(line)
    return sorted(files)


def _added_line_numbers_by_file(base: str, pathspecs: list[str]) -> dict[str, set[int]]:
    """Map repo-relative file path -> set of 1-based line numbers added relative to base."""
    res = run(["git", "diff", "-U0", base, "--", *pathspecs])
    if res.returncode != 0:
        return {}
    out: dict[str, set[int]] = {}
    cur_file = ""
    cur_line = 0
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    for line in res.stdout.splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:]
            out.setdefault(cur_file, set())
        elif line.startswith("@@ "):
            m = hunk_re.match(line)
            if m:
                cur_line = int(m.group(1))
        elif line.startswith("+") and not line.startswith("+++"):
            if cur_file and cur_line > 0:
                out[cur_file].add(cur_line)
                cur_line += 1
    return {k: v for k, v in out.items() if v}


def _preprocessor_stack_at_line(lines: list[str], lineno_1based: int) -> list[tuple[str, str, bool]]:
    """Return active preprocessor conditional stack [(directive, expr, in_else)] at lineno_1based."""
    stack: list[tuple[str, str, bool]] = []
    pp_re = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$")
    limit = min(lineno_1based - 1, len(lines))
    for i in range(limit):
        m = pp_re.match(lines[i])
        if not m:
            continue
        directive = m.group(1)
        expr = m.group(2).strip()
        if directive in ("if", "ifdef", "ifndef"):
            stack.append((directive, expr, False))
        elif directive == "elif" and stack:
            stack[-1] = ("if", expr, False)
        elif directive == "else" and stack:
            orig_dir, orig_expr, _ = stack[-1]
            stack[-1] = (orig_dir, orig_expr, True)
        elif directive == "endif" and stack:
            stack.pop()
    return stack


def _is_line_guarded_for_win32(lines: list[str], lineno_1based: int) -> bool:
    for directive, expr, in_else in _preprocessor_stack_at_line(lines, lineno_1based):
        if not in_else:
            if directive == "ifndef" and re.search(r"\b_WIN32\b", expr):
                return True
            if directive == "ifdef" and re.search(r"\b(?:__linux__|__unix__|__APPLE__|__FreeBSD__|__POSIX__)\b", expr):
                return True
            if directive == "if":
                if re.search(r"!\s*defined\s*\(\s*_WIN32\s*\)|!\s*defined\s+_WIN32\b", expr):
                    return True
                if re.search(r"defined\s*\(\s*(?:__linux__|__unix__|__APPLE__|__FreeBSD__)\s*\)", expr) and "_WIN32" not in expr:
                    return True
        else:
            if directive == "ifdef" and re.search(r"\b_WIN32\b", expr):
                return True
            if directive == "if" and re.search(r"(?<!!)defined\s*\(\s*_WIN32\s*\)", expr):
                return True
    return False


def _is_line_guarded_for_msvc(lines: list[str], lineno_1based: int) -> bool:
    if _is_line_guarded_for_win32(lines, lineno_1based):
        return True
    for directive, expr, in_else in _preprocessor_stack_at_line(lines, lineno_1based):
        if not in_else:
            if directive == "ifndef" and re.search(r"\b_MSC_VER\b", expr):
                return True
            if directive == "ifdef" and re.search(r"\b(?:__GNUC__|__clang__)\b", expr):
                return True
            if directive == "if":
                if re.search(r"!\s*defined\s*\(\s*_MSC_VER\s*\)|!\s*defined\s+_MSC_VER\b", expr):
                    return True
                if re.search(r"defined\s*\(\s*(?:__GNUC__|__clang__)\s*\)", expr) and "_MSC_VER" not in expr:
                    return True
        else:
            if directive == "ifdef" and re.search(r"\b_MSC_VER\b", expr):
                return True
            if directive == "if" and re.search(r"(?<!!)defined\s*\(\s*_MSC_VER\s*\)", expr):
                return True
    return False


def scan_msvc_portability_in_file(rel_path: str, file_text: str, added_lines: set[int]) -> list[str]:
    """Flag newly added POSIX-only headers or unguarded GNU attributes in cross-platform C/C++."""
    norm = rel_path.replace("\\", "/")
    if not norm.endswith((".c", ".cpp", ".h", ".hpp")):
        return []
    if not norm.startswith(_CROSS_PLATFORM_C_PREFIXES):
        return []
    if _PLATFORM_ONLY_PATH_RE.search(norm):
        return []
    lines = file_text.splitlines()
    issues: list[str] = []
    for ln in sorted(added_lines):
        if ln < 1 or ln > len(lines):
            continue
        raw = lines[ln - 1]
        m_inc = _POSIX_ONLY_INCLUDE_RE.match(raw)
        if m_inc and not _is_line_guarded_for_win32(lines, ln):
            issues.append(f"{norm}:{ln}: unguarded POSIX header <{m_inc.group(1)}> (wrap in #ifndef _WIN32)")
        if _GNU_ATTR_RE.search(raw) and not _is_line_guarded_for_msvc(lines, ln):
            issues.append(f"{norm}:{ln}: unguarded __attribute__((...)) breaks MSVC (wrap in #if defined(__GNUC__) || defined(__clang__))")
    return issues


def check_glsl_syntax_text(rel_path: str, shader_text: str) -> list[str]:
    """Fast static balance check for braces and #if/#endif blocks in GLSL/compute shaders."""
    issues: list[str] = []
    # Strip block comments (preserving line breaks) and line comments.
    stripped = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), shader_text, flags=re.DOTALL)
    stripped = re.sub(r"//[^\n]*", "", stripped)
    brace_depth = 0
    pp_depth = 0
    pp_re = re.compile(r"^\s*#\s*(if|ifdef|ifndef|endif)\b")
    for idx, line in enumerate(stripped.splitlines(), 1):
        m = pp_re.match(line)
        if m:
            if m.group(1) == "endif":
                pp_depth -= 1
                if pp_depth < 0:
                    issues.append(f"{rel_path}:{idx}: unmatched #endif")
                    pp_depth = 0
            else:
                pp_depth += 1
        brace_depth += line.count("{") - line.count("}")
        if brace_depth < 0:
            issues.append(f"{rel_path}:{idx}: unmatched closing brace '}}'")
            brace_depth = 0
    if pp_depth != 0:
        issues.append(f"{rel_path}: unbalanced preprocessor directives ({pp_depth} unclosed #if/#ifdef/#ifndef)")
    if brace_depth != 0:
        issues.append(f"{rel_path}: unbalanced braces ({brace_depth} unclosed '{{')")
    return issues


def is_standalone_comp_shader(shader_text: str) -> bool:
    """True if a .comp shader has #version and does not rely on vulkan-shaders-gen template macros."""
    if not re.search(r"^\s*#\s*version\b", shader_text, re.MULTILINE):
        return False
    return _GLSL_TEMPLATE_MACRO_RE.search(shader_text) is None


def check_diff_scoped_guards(errors: list[str], base: str, run_diff_tests: bool = True) -> None:
    """Run fast diff-scoped workflow/packaging tests, MSVC portability scan, and GLSL syntax/SPIR-V checks."""
    changed = _changed_files_against_base(base)

    # 1. Diff-scoped workflow/packaging/Python unit tests.
    triggered_mods = select_diff_scoped_tests(changed)
    if os.environ.get("SANDRUNE_IN_DIFF_TESTS") == "1":
        ok("Diff-scoped tests skipped (SANDRUNE_IN_DIFF_TESTS=1 recursion guard)")
    elif run_diff_tests and triggered_mods:
        # Strip git-hook inherited GIT_* env vars so unittest fixtures creating temp git repos stay isolated.
        env = {
            k: v for k, v in os.environ.items()
            if not k.startswith("GIT_") or k in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL")
        }
        env["PYTHONPATH"] = f"{REPO / 'tools/sandrune'}{os.pathsep}{REPO}"
        env["SANDRUNE_IN_DIFF_TESTS"] = "1"
        res = subprocess.run(
            [sys.executable, "-m", "unittest", *triggered_mods],
            cwd=REPO,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout).strip().splitlines()[-20:]
            fail(
                errors,
                f"Diff-scoped workflow/packaging tests failed ({', '.join(triggered_mods)}):\n  "
                + "\n  ".join(detail),
            )
        else:
            ok(f"Diff-scoped workflow/packaging tests passed ({len(triggered_mods)} module(s))")
    else:
        ok("Diff-scoped workflow/packaging tests: no matching workflow/packaging diff")

    # 2. Windows MSVC portability and Darwin arm64 printf static scans on added C/C++ lines.
    added_c = _added_line_numbers_by_file(base, ["*.c", "*.cpp", "*.h", "*.hpp"])
    msvc_issues: list[str] = []
    darwin_printf_issues: list[str] = []
    for rel, lines_set in sorted(added_c.items()):
        fp = REPO / rel
        if fp.is_file():
            c_txt = fp.read_text(encoding="utf-8", errors="replace")
            msvc_issues.extend(scan_msvc_portability_in_file(rel, c_txt, lines_set))
            darwin_printf_issues.extend(scan_darwin_arm64_printf_portability(rel, c_txt, lines_set))
    if msvc_issues:
        fail(errors, "Windows MSVC portability issues in added C/C++ lines:\n  " + "\n  ".join(msvc_issues[:10]))
    else:
        ok("Windows MSVC portability static scan clean on added C/C++ lines")
    if darwin_printf_issues:
        fail(errors, "Darwin arm64 printf -Wformat issues in added C/C++ lines:\n  " + "\n  ".join(darwin_printf_issues[:10]))
    else:
        ok("Darwin arm64 printf -Wformat static scan clean on added C/C++ lines")

    # 2b. Python planner <-> common/arg.cpp CLI flag-scope sync & bounded JSON depth guard.
    added_py = _added_line_numbers_by_file(base, ["tools/sandrune/*.py", "tools/sandrune/sandrune"])
    check_planner_server_cli_flags(errors, added_py)
    json_depth_issues: list[str] = []
    for rel, lines_set in sorted(added_py.items()):
        fp = REPO / rel
        if fp.is_file():
            py_txt = fp.read_text(encoding="utf-8", errors="replace")
            json_depth_issues.extend(scan_unbounded_json_loads(rel, py_txt, lines_set))
    if json_depth_issues:
        fail(errors, "Unbounded json.loads() RecursionError guard(s) in added Python lines:\n  " + "\n  ".join(json_depth_issues[:10]))
    else:
        ok("Python 3.15 bounded JSON depth guard clean on added Python lines")

    # 3. Diff-scoped GLSL syntax and standalone SPIR-V compile/validation.
    changed_shaders = [p for p in changed if p.endswith((".comp", ".glsl")) and (REPO / p).is_file()]
    glsl_issues: list[str] = []
    compiled_count = 0
    glslc_bin = shutil.which("glslc")
    spirv_val_bin = shutil.which("spirv-val")
    for rel in changed_shaders:
        fp = REPO / rel
        txt = fp.read_text(encoding="utf-8", errors="replace")
        glsl_issues.extend(check_glsl_syntax_text(rel, txt))
        if rel.endswith(".comp") and glslc_bin and (rel in _GLSL_STANDALONE_DEFINES or is_standalone_comp_shader(txt)):
            with tempfile.TemporaryDirectory() as tmp:
                spv = Path(tmp) / "shader.spv"
                define_args = [f"-D{d}" for d in _GLSL_STANDALONE_DEFINES.get(rel, ())]
                comp_res = subprocess.run(
                    [glslc_bin, "-fshader-stage=compute", "-I", str(fp.parent), "--target-env=vulkan1.2", *define_args, str(fp), "-o", str(spv)],
                    cwd=REPO,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                if comp_res.returncode != 0:
                    err_txt = (comp_res.stderr or comp_res.stdout).strip()
                    if "extension not supported" in err_txt.lower() or "is not supported" in err_txt.lower():
                        print(f"[SKIP] glslc lacks extension required by {rel}")
                    else:
                        glsl_issues.append(f"{rel}: glslc failed: {err_txt.splitlines()[0] if err_txt else comp_res.returncode}")
                else:
                    compiled_count += 1
                    if spirv_val_bin and spv.is_file():
                        val_res = subprocess.run([spirv_val_bin, str(spv)], cwd=REPO, text=True, capture_output=True, check=False)
                        if val_res.returncode != 0:
                            v_err = (val_res.stderr or val_res.stdout).strip()
                            glsl_issues.append(f"{rel}: spirv-val failed: {v_err.splitlines()[0] if v_err else val_res.returncode}")
    if glsl_issues:
        fail(errors, "GLSL/SPIR-V diff-scoped check failed:\n  " + "\n  ".join(glsl_issues[:10]))
    elif changed_shaders:
        ok(f"GLSL/SPIR-V diff-scoped check passed ({len(changed_shaders)} shader(s), {compiled_count} compiled)")
    else:
        ok("GLSL/SPIR-V diff-scoped check: no changed shaders")


def check_shift_left_v1_guardrails(errors: list[str]) -> None:
    """Shift-left gates for #285, #288, and #292 so mobile/mesh/release regressions fail at PR time."""
    # 1. Every _sandrune*._tcp service browsed in Swift must be declared in iOS Info.plist NSBonjourServices.
    swift_mesh = REPO / "mobile/ios/Sources/SandruneKit/Mesh/SandruneMesh.swift"
    ios_plist = REPO / "mobile/ios/App/Info.plist"
    kt_mesh = REPO / "mobile/android/kotlin/tech/kyanitelabs/sandrune/SandruneMeshClient.kt"
    if swift_mesh.is_file() and ios_plist.is_file():
        sw_txt = swift_mesh.read_text(encoding="utf-8")
        pl_txt = ios_plist.read_text(encoding="utf-8")
        browsed = sorted(set(re.findall(r'"(_sandrune[a-z0-9-]*\._tcp)"', sw_txt)))
        missing_bonjour = [svc for svc in browsed if f"<string>{svc}</string>" not in pl_txt]
        if missing_bonjour:
            fail(errors, f"mobile/ios/App/Info.plist NSBonjourServices missing browsed service(s): {missing_bonjour}")
        else:
            ok(f"iOS Info.plist NSBonjourServices covers all {len(browsed)} browsed _sandrune*._tcp services")
        if "manifest.servers" not in sw_txt:
            fail(errors, "SandruneMesh.swift does not consume manifest.servers[].port (hardcoded 8080 regression)")
        else:
            ok("SandruneMesh.swift resolves manifest.servers[].port")
    if kt_mesh.is_file():
        kt_txt = kt_mesh.read_text(encoding="utf-8")
        if "manifest.servers" not in kt_txt:
            fail(errors, "SandruneMeshClient.kt does not consume manifest.servers[].port (hardcoded 8080 regression)")
        else:
            ok("SandruneMeshClient.kt resolves manifest.servers[].port")

    # 2. iOS CI must enforce Swift 6 language-mode typechecking (#292).
    ios_ci = REPO / ".github/workflows/sandrune-ios.yml"
    if ios_ci.is_file():
        ios_ci_txt = ios_ci.read_text(encoding="utf-8")
        if "-swift-version 6" not in ios_ci_txt:
            fail(errors, ".github/workflows/sandrune-ios.yml missing -swift-version 6 compile check")
        else:
            ok("iOS CI enforces Swift 6 language-mode typecheck")

    # 3. Release workflow must exclude test_*.py, build ggml-rpc-server (never nonexistent rpc-server),
    # and run post-extraction smoke validation (#288).
    rel_ci = REPO / ".github/workflows/sandrune-release.yml"
    if rel_ci.is_file():
        rel_txt = rel_ci.read_text(encoding="utf-8")
        if re.search(r"(?<![a-zA-Z0-9_-])rpc-server(?![a-zA-Z0-9_-])", rel_txt):
            fail(errors, ".github/workflows/sandrune-release.yml references nonexistent target 'rpc-server' (use ggml-rpc-server)")
        elif "ggml-rpc-server" not in rel_txt or "! -name 'test_*.py'" not in rel_txt:
            fail(errors, ".github/workflows/sandrune-release.yml missing ggml-rpc-server or test_*.py exclusion")
        else:
            ok("Release workflow builds ggml-rpc-server, excludes test_*.py, and smoke-tests extracted archive")

    # 4. Mobile anti-loop sampler parity (#293): both iOS and Android must use the shared
    # penalties + top_k + min_p + prompt llama_sampler_accept chain and ship a C++ regression test.
    sampler_hdr = REPO / "mobile/common/sandrune_mobile_sampler.h"
    ios_mm = REPO / "mobile/ios/src/sandrune_ios.mm"
    android_jni = REPO / "mobile/android/jni/sandrune_jni.cpp"
    sampler_test = REPO / "mobile/tests/test_mobile_sampler.cpp"
    if not sampler_hdr.is_file() or not sampler_test.is_file():
        fail(errors, "Missing mobile/common/sandrune_mobile_sampler.h or mobile/tests/test_mobile_sampler.cpp (#293)")
    else:
        hdr_txt = sampler_hdr.read_text(encoding="utf-8")
        missing_api = [
            tok for tok in (
                "llama_sampler_init_penalties",
                "llama_sampler_init_top_k",
                "llama_sampler_init_min_p",
                "llama_sampler_accept",
            )
            if tok not in hdr_txt
        ]
        if missing_api:
            fail(errors, f"mobile/common/sandrune_mobile_sampler.h missing anti-loop APIs: {missing_api}")
        else:
            ios_txt = ios_mm.read_text(encoding="utf-8") if ios_mm.is_file() else ""
            and_txt = android_jni.read_text(encoding="utf-8") if android_jni.is_file() else ""
            bad_mobile: list[str] = []
            for label, txt in (("iOS sandrune_ios.mm", ios_txt), ("Android sandrune_jni.cpp", and_txt)):
                if "sandrune_mobile_build_sampler_chain" not in txt or "sandrune_mobile_accept_prompt_tokens" not in txt:
                    bad_mobile.append(label)
            if bad_mobile:
                fail(errors, f"Mobile native bridge missing shared anti-loop sampler chain (#293): {bad_mobile}")
            else:
                ok("Mobile iOS + Android share anti-loop sampler chain (penalties/top_k/min_p/accept) with C++ fixture test")

    # 5. C++ getenv() env-var sync (#291): every non-test SANDRUNE_*/GGML_VK_* getenv()
    # must be registered in SANDRUNE_OVERRIDE_VARS (or SANDRUNE_DISABLE_PREFIXES) and docs/sandrune/ENV-VARS.md.
    cli_path = REPO / "tools/sandrune/sandrune"
    env_doc = REPO / "docs/sandrune/ENV-VARS.md"
    if cli_path.is_file() and env_doc.is_file():
        cli_txt, _, cli_ast = _parse_py_cached(cli_path)
        doc_txt = env_doc.read_text(encoding="utf-8")
        ov_vars: set[str] = set()
        dis_pfx: tuple[str, ...] = ()
        for node in ast.walk(cli_ast):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "SANDRUNE_OVERRIDE_VARS" and isinstance(node.value, (ast.Tuple, ast.List, ast.Set)):
                        ov_vars = {elt.value for elt in node.value.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str)}
                    elif isinstance(tgt, ast.Name) and tgt.id == "SANDRUNE_DISABLE_PREFIXES" and isinstance(node.value, (ast.Tuple, ast.List)):
                        dis_pfx = tuple(elt.value for elt in node.value.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str))
        plural_ov = {"SANDRUNES_" + v[len("SANDRUNE_"):] for v in ov_vars if v.startswith("SANDRUNE_")}
        getenv_pat = re.compile(r'getenv\s*\(\s*"((?:SANDRUNE|SANDRUNES|GGML_VK)_[A-Z0-9_]+)"\s*\)')
        cpp_env_vars: set[str] = set()
        for base in ("ggml/src", "src", "tools", "common", "mobile"):
            bp = REPO / base
            if not bp.is_dir():
                continue
            for cf in bp.rglob("*"):
                if cf.suffix not in (".c", ".cc", ".cpp", ".h", ".hpp", ".m", ".mm", ".cu"):
                    continue
                rel_cf = str(cf.relative_to(REPO)).replace("\\", "/")
                if "/tests/" in f"/{rel_cf}" or rel_cf.startswith("tests/"):
                    continue
                for m_ev in getenv_pat.finditer(cf.read_text(encoding="utf-8", errors="ignore")):
                    cpp_env_vars.add(m_ev.group(1))
        missing_cli = sorted(
            v for v in cpp_env_vars
            if v not in ov_vars
            and v not in plural_ov
            and not any(v.startswith(p) for p in dis_pfx)
            and not v.startswith("SANDRUNES_DISABLE_")
        )
        missing_doc = sorted(v for v in cpp_env_vars if f"`{v}`" not in doc_txt)
        if missing_cli:
            fail(errors, f"SANDRUNE_OVERRIDE_VARS missing C++ getenv() var(s) (#291): {', '.join(missing_cli[:10])}")
        elif missing_doc:
            fail(errors, f"docs/sandrune/ENV-VARS.md missing C++ getenv() var(s) (#291): {', '.join(missing_doc[:10])}")
        else:
            ok(f"All {len(cpp_env_vars)} C++ SANDRUNE/GGML_VK getenv() vars synced with CLI and docs/sandrune/ENV-VARS.md")

    # 6. Viral Bets #1-#5 presence (universal discovery, prove, ABBA self-optimize, constrained proof, fleet failover).
    hub_py = REPO / "tools/sandrune/hub_cli.py"
    prove_py = REPO / "tools/sandrune/prove.py"
    opt_py = REPO / "tools/sandrune/self_optimize.py"
    cp_py = REPO / "tools/sandrune/constrained_proof.py"
    fo_py = REPO / "tools/sandrune/fleet_orchestrator.py"
    if not hub_py.is_file() or "def discover_local_ggufs(" not in hub_py.read_text(encoding="utf-8"):
        fail(errors, "tools/sandrune/hub_cli.py missing discover_local_ggufs() (Bet #1)")
    elif not prove_py.is_file() or "def render_prove_card_png(" not in prove_py.read_text(encoding="utf-8"):
        fail(errors, "tools/sandrune/prove.py missing render_prove_card_png() (Bet #2)")
    elif not opt_py.is_file() or "def run_self_optimize(" not in opt_py.read_text(encoding="utf-8"):
        fail(errors, "tools/sandrune/self_optimize.py missing run_self_optimize() (Bet #3)")
    elif not cp_py.is_file() or "def evaluate_zero_swap_gate(" not in cp_py.read_text(encoding="utf-8"):
        fail(errors, "tools/sandrune/constrained_proof.py missing evaluate_zero_swap_gate() (Bet #4)")
    elif not fo_py.is_file() or "class FleetFailoverFSM" not in fo_py.read_text(encoding="utf-8"):
        fail(errors, "tools/sandrune/fleet_orchestrator.py missing FleetFailoverFSM (Bet #5)")
    else:
        ok("All 5 viral bets wired (discovery, prove, ABBA self-optimize, constrained proof, fleet failover FSM)")

    # 7. Zero broad silent exception swallows in ALL non-test Python files under tools/sandrune/ (#289).
    swallow_hits: list[str] = []
    bare_except_re = re.compile(r"\bexcept\s*:")
    scan_py = sorted((REPO / "tools/sandrune").rglob("*.py")) + [
        REPO / "tools/sandrune/sandrune",
        REPO / "tools/sandrune/sandrune-tui",
    ]
    for pf in scan_py:
        if not pf.is_file():
            continue
        rel_pf = str(pf.relative_to(REPO)).replace("\\", "/")
        if "/test_" in f"/{rel_pf}" or pf.name.startswith(("test_", "verify_")):
            continue
        # Sound prefilter: any bare/Exception/BaseException handler contains one of these tokens.
        raw_src = pf.read_text(encoding="utf-8")
        if "Exception" not in raw_src and "BaseException" not in raw_src and bare_except_re.search(raw_src) is None:
            continue
        try:
            _, lines_pf, tree_pf = _parse_py_cached(pf)
        except SyntaxError:
            continue
        for node in ast.walk(tree_pf):
            if not isinstance(node, ast.ExceptHandler):
                continue
            exc_name = ast.unparse(node.type) if node.type else "bare"
            if exc_name not in ("bare", "Exception", "BaseException"):
                continue
            body = node.body
            is_trivial = len(body) == 1 and (
                isinstance(body[0], (ast.Pass, ast.Continue))
                or (isinstance(body[0], ast.Return) and (body[0].value is None or (isinstance(body[0].value, ast.Constant) and body[0].value.value is None)))
            )
            if not is_trivial:
                continue
            hdr_line = lines_pf[node.lineno - 1] if node.lineno <= len(lines_pf) else ""
            body_line = lines_pf[body[0].lineno - 1] if body[0].lineno <= len(lines_pf) else ""
            if "noqa: silent-swallow" not in hdr_line and "noqa: silent-swallow" not in body_line:
                swallow_hits.append(f"{rel_pf}:{node.lineno} ({exc_name})")
    if swallow_hits:
        fail(errors, f"Unannotated broad silent exception swallow(s) (#289): {', '.join(swallow_hits[:10])}")
    else:
        ok("Zero unannotated broad silent Python exception swallows across ALL non-test tools/sandrune/ files")

    # 8. Explicit server-context multiplier FSM wired & formally verified (#290).
    fsm_hdr = REPO / "tools/server/server-sandrune-fsm.h"
    srv_ctx = REPO / "tools/server/server-context.cpp"
    fsm_test = REPO / "tests/test-sandrune-multiplier-fsm.cpp"
    if not fsm_hdr.is_file() or not fsm_test.is_file():
        fail(errors, "Missing tools/server/server-sandrune-fsm.h or tests/test-sandrune-multiplier-fsm.cpp (#290)")
    elif not srv_ctx.is_file() or "sandrune_fsm.validate(" not in srv_ctx.read_text(encoding="utf-8"):
        fail(errors, "tools/server/server-context.cpp does not validate multipliers through sandrune_fsm (#290)")
    else:
        ok("Explicit server-context multiplier FSM wired with C++ ASan test and Z3/BFS formal verifier")


def check_tp07_dmabuf_contract(errors: list[str]) -> None:
    """Pin the TP-07 dmabuf hardening contract in the import header source."""
    rel = "ggml/src/ggml-vulkan/ggml-vulkan-dmabuf-import.h"
    path = REPO / rel
    if not path.is_file():
        fail(errors, f"Missing {rel}")
        return
    txt = path.read_text(encoding="utf-8", errors="replace")

    seal_mask = "F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL"
    if seal_mask not in txt or "F_ADD_SEALS, k_host_seals" not in txt:
        fail(errors, f"{rel} does not seal the exported memfd with {seal_mask}")
    else:
        ok(f"{rel} seals the exported memfd with {seal_mask}")

    if "MFD_CLOEXEC | MFD_ALLOW_SEALING" not in txt:
        fail(errors, f"{rel} does not create the memfd with MFD_CLOEXEC")
    else:
        ok(f"{rel} creates the memfd with MFD_CLOEXEC")

    m_flag = re.search(r"create\.flags\s*=\s*UDMABUF_FLAGS_CLOEXEC\s*;", txt)
    m_ioctl = re.search(r"UDMABUF_CREATE, &create", txt)
    m_assign = re.search(r"out\.dmabuf_fd = dmabuf_fd", txt)
    if not m_flag or not m_ioctl or not m_assign or not (m_flag.start() < m_ioctl.start() < m_assign.start()):
        fail(errors, f"{rel} does not request CLOEXEC atomically in UDMABUF_CREATE")
    else:
        ok(f"{rel} requests CLOEXEC atomically in UDMABUF_CREATE")


_LEAK_TOKEN_SALT = b"sandrune-leak-v1:"
_PRIVATE_TOKEN_DIGESTS = frozenset({
    "0488c9b201d29ca1255d08db",
    "0f6a81f4655ccc2de7169e65",
    "12fed1ed7f30e69e7b8d65c4",
    "15af3f884f96d9379a920cc5",
    "1e032f6a9f7920425c11f036",
    "20aa7b18fd920323ee7d791b",
    "2b632883118e2dd3ac6fc5e5",
    "2d59ce1f52da1d5a5c2511e0",
    "2f6d4f68fcb5f8f769a88b33",
    "4018a34c70f8656ec9a617e3",
    "43d712da30afda94033761ba",
    "47d2386abd30a531b4197a1c",
    "4c33b558b19961895a869ac6",
    "5d115a347c5bcf0444f346f2",
    "6442c8f4af4b97e0bb7f12c3",
    "677e204bf4662b9fc287ba34",
    "72833b1a0bfad4bc3e73e1db",
    "7a6aa8e771d378b3893deadd",
    "7f4fc9ae7621ec047fba8297",
    "897ab97f29bf35f1bddb34ab",
    "b2d9301beafc094e90fa0c0b",
    "b46ea0308a35a29ae5f48010",
    "d6133d2a1791bbe17918c8a7",
    "df361ee3dea1278ecc9c3326",
    "e6f9a9971be233d6f7d1a630",
    "f75ba3bd5addf5b3c8d9d5eb",
})
_PRIVATE_ALIAS_DIGESTS = frozenset({
    "81216f3e86a769787cd21490",
})
_PRIVATE_BIGRAM_DIGESTS = frozenset({
    "00a64651397a5d8529b1e2c7",
})
_DOC_EXTRA_TOKEN_DIGESTS = frozenset({
    "eb23d1a8a310fbb0a6ef6874",
})


def _token_digest(tok: str) -> str:
    return hashlib.sha256(_LEAK_TOKEN_SALT + tok.lower().encode("utf-8")).hexdigest()[:24]


def _line_of(txt: str, pos: int) -> int:
    return txt.count("\n", 0, pos) + 1


_SPLIT_SEP_RE = re.compile(r"[._-]+")
_SPLIT_DOT_RE = re.compile(r"\.+")
_NON_WS_WORD_SPLIT_RE = re.compile(r"[^a-z0-9\s]+")


def _token_hits_digests(tok: str, digests: frozenset[str]) -> str | None:
    if _token_digest(tok) in digests:
        return "token"
    if len(tok) >= 12 and _token_digest(tok[:12]) in digests:
        return "token-prefix"
    if "." in tok or "_" in tok or "-" in tok:
        for part in _SPLIT_SEP_RE.split(tok):
            if len(part) >= 3 and _token_digest(part) in digests:
                return "token-segment"
            if len(part) >= 12 and _token_digest(part[:12]) in digests:
                return "token-prefix"
        if "." in tok:
            for p in _SPLIT_DOT_RE.split(tok):
                if len(p) >= 3:
                    if _token_digest(p) in digests:
                        return "token-segment"
                    if len(p) >= 12 and _token_digest(p[:12]) in digests:
                        return "token-prefix"
    return None


def _find_hashed_token_hit(
    txt: str,
    token_pat: re.Pattern[str],
    digests: frozenset[str],
    *,
    alias_pat: re.Pattern[str] | None = None,
    alias_digests: frozenset[str] = frozenset(),
    word_pat: re.Pattern[str] | None = None,
    bigram_digests: frozenset[str] = frozenset(),
    safe_tokens: set[str] | None = None,
    safe_aliases: set[str] | None = None,
    safe_bigrams: set[str] | None = None,
) -> tuple[int, str] | None:
    txt_lower = txt.lower()
    if digests:
        tokens = set(token_pat.findall(txt_lower))
        unseen = tokens - safe_tokens if safe_tokens is not None else tokens
        hit_tok = False
        for tok in unseen:
            if _token_hits_digests(tok, digests) is not None:
                hit_tok = True
                break
            if safe_tokens is not None:
                safe_tokens.add(tok)
        if hit_tok:
            for tm in token_pat.finditer(txt):
                tok = tm.group(0).lower()
                if safe_tokens is not None and tok in safe_tokens:
                    continue
                kind = _token_hits_digests(tok, digests)
                if kind is not None:
                    return (_line_of(txt, tm.start()), kind)
    if alias_pat and alias_digests and (":/" in txt_lower or ":~/" in txt_lower):
        hosts = set(alias_pat.findall(txt_lower))
        unseen_hosts = hosts - safe_aliases if safe_aliases is not None else hosts
        hit_alias = False
        for host in unseen_hosts:
            if _token_digest(host) in alias_digests:
                hit_alias = True
                break
            if safe_aliases is not None:
                safe_aliases.add(host)
        if hit_alias:
            for am in alias_pat.finditer(txt):
                host = am.group(1).lower()
                if _token_digest(host) in alias_digests:
                    return (_line_of(txt, am.start()), "host-alias")
    if word_pat and bigram_digests:
        bigrams: set[str] = set()
        for chunk in _NON_WS_WORD_SPLIT_RE.split(txt_lower):
            ws = chunk.split()
            if len(ws) > 1:
                bigrams.update(f"{a} {b}" for a, b in zip(ws, ws[1:]))
        unseen_bigrams = bigrams - safe_bigrams if safe_bigrams is not None else bigrams
        hit_bigram = False
        for bg in unseen_bigrams:
            if _token_digest(bg) in bigram_digests:
                hit_bigram = True
                break
            if safe_bigrams is not None:
                safe_bigrams.add(bg)
        if hit_bigram:
            prev: str | None = None
            prev_end = -1
            for wm in word_pat.finditer(txt):
                w = wm.group(0).lower()
                if prev is not None and txt[prev_end:wm.start()].isspace():
                    if _token_digest(f"{prev} {w}") in bigram_digests:
                        return (_line_of(txt, wm.start()), "bigram")
                prev = w
                prev_end = wm.end()
    return None


def _scan_fleet_leak_chunk(args: tuple[str, list[str], frozenset[str]]) -> tuple[int, list[str]]:
    repo_str, rels, pub_doc_rels = args
    repo_root = Path(repo_str)
    cgnat_pat = re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")
    cgnat_low_test_pat = re.compile(r"^100\.64\.(?:0|1|2|10)\.\d{1,2}$")
    cgnat_test_allowlist = frozenset({
        "tests/mesh_ssrf_vectors.json",
        "tools/sandrune/verify_formal.py",
        "tools/sandrune/harvest_calib_corpus.py",
        "mobile/ios/Tests/SandruneKitTests/SandruneKitTests.swift",
        "tools/server/tests/unit/test_proxy.py",
    })
    home_path_test_allowlist = frozenset({
        "ui/apps/chat/tests/unit/glob-search-children.test.ts",
        "ui/apps/chat/tests/unit/mention-badge.test.ts",
    })
    upstream_token_allowlist = frozenset({
        # Upstream Nix package attribute name for NVIDIA Jetson Orin builds.
        ".devops/nix/jetson-support.nix",
    })
    rfc1918_pat = re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")
    rfc1918_doc_ok = re.compile(r"^192\.168\.(?:0\.0|1\.\d{1,3})$")
    rfc1918_test_ok = re.compile(r"^192\.168\.(?:4\.4|10\.\d{1,3})$")
    rfc1918_rpc_doc_ok = re.compile(r"^192\.168\.88\.(?:10|11)$")
    home_path_pat = re.compile(
        r"/(?:Users|home)/(?!runner\b|ubuntu\b|user\b|alice\b|bob\b|devcontainer\b|secret-user\b|abc\b|REDACTED\b)[A-Za-z0-9._-]{3,}/",
        re.IGNORECASE,
    )
    private_pat = re.compile(
        r"t3[_-]thread|t3[-]code|"
        r"\bworld[-_]?[ab]\b|"
        r":4681[0]\b|:4685[0]\b",
        re.IGNORECASE,
    )
    doc_extra_pat = re.compile(r"\btask-\d{3,}\b|\bLane\s+[ABC][12]\b", re.IGNORECASE)
    token_pat = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{1,}")
    alias_pat = re.compile(r"\b([A-Za-z0-9_-]{2,}):~?/")
    word_pat = re.compile(r"[A-Za-z0-9]+")
    binary_suffixes = (
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".gguf", ".bin",
        ".ico", ".woff2", ".ttf", ".pt", ".safetensors",
    )

    hits: list[str] = []
    scanned = 0
    safe_tokens: set[str] = set()
    safe_aliases: set[str] = set()
    safe_bigrams: set[str] = set()
    safe_doc_tokens: set[str] = set()

    for rel in rels:
        if rel.startswith("docs/sandrune/patches/"):
            continue
        if rel.lower().endswith(binary_suffixes):
            continue
        path = repo_root / rel
        if not path.is_file():
            continue
        raw = path.read_bytes()
        if b"\x00" in raw[:8192]:
            continue
        scanned += 1
        txt = raw.decode("utf-8", errors="ignore")
        m = private_pat.search(txt)
        if m:
            hits.append(f"{rel}:{_line_of(txt, m.start())}: private-leak-gate (structural)")
            continue
        if rel not in home_path_test_allowlist:
            hm = home_path_pat.search(txt)
            if hm:
                hits.append(f"{rel}:{_line_of(txt, hm.start())}: private-leak-gate (home-path)")
                continue
        if rel not in upstream_token_allowlist:
            tok_hit = _find_hashed_token_hit(
                txt, token_pat, _PRIVATE_TOKEN_DIGESTS,
                alias_pat=alias_pat, alias_digests=_PRIVATE_ALIAS_DIGESTS,
                word_pat=word_pat, bigram_digests=_PRIVATE_BIGRAM_DIGESTS,
                safe_tokens=safe_tokens, safe_aliases=safe_aliases, safe_bigrams=safe_bigrams,
            )
            if tok_hit:
                hits.append(f"{rel}:{tok_hit[0]}: private-leak-gate ({tok_hit[1]})")
                continue
        is_cgnat_test_file = rel in cgnat_test_allowlist or (
            (rel.startswith("tools/sandrune/test_") or rel.startswith("tools/sandrune/tests/test_"))
            and rel.endswith(".py")
        )
        if "192.168." in txt:
            ip_line = None
            for rm in rfc1918_pat.finditer(txt):
                ip = rm.group(0)
                if rfc1918_doc_ok.match(ip):
                    continue
                if is_cgnat_test_file and rfc1918_test_ok.match(ip):
                    continue
                if rel == "tools/rpc/README.md" and rfc1918_rpc_doc_ok.match(ip):
                    continue
                ip_line = _line_of(txt, rm.start())
                break
            if ip_line is not None:
                hits.append(f"{rel}:{ip_line}: private-leak-gate (rfc1918-ip)")
                continue
        if "100." in txt:
            cgnat_line = None
            for cm in cgnat_pat.finditer(txt):
                ip = cm.group(0)
                if ip == "100.64.0.0":
                    continue
                if is_cgnat_test_file and (cgnat_low_test_pat.match(ip) or ip == "100.127." + "255.254"):
                    continue
                cgnat_line = _line_of(txt, cm.start())
                break
            if cgnat_line is not None:
                hits.append(f"{rel}:{cgnat_line}: private-leak-gate (cgnat-ip)")
                continue
        if rel in pub_doc_rels:
            m2 = doc_extra_pat.search(txt)
            if m2:
                hits.append(f"{rel}:{_line_of(txt, m2.start())}: private-leak-gate (doc-marker)")
                continue
            doc_tok_hit = _find_hashed_token_hit(
                txt, token_pat, _DOC_EXTRA_TOKEN_DIGESTS, safe_tokens=safe_doc_tokens,
            )
            if doc_tok_hit:
                hits.append(f"{rel}:{doc_tok_hit[0]}: private-leak-gate (doc-{doc_tok_hit[1]})")
    return scanned, hits


def check_world_b_fleet_leaks(errors: list[str]) -> None:
    """Enforce the public repo vs private fleet firewall on ALL non-binary tracked text files."""
    ls_res = run(["git", "ls-files"])
    if ls_res.returncode != 0:
        fail(errors, f"git ls-files failed in fleet leak check: {ls_res.stderr.strip()}")
        return

    pub_doc_rels = frozenset(str(p.relative_to(REPO)).replace("\\", "/") for p in PUBLIC_DOCS)
    tracked = ls_res.stdout.splitlines()
    n_workers = max(1, min(4, os.cpu_count() or 2))
    if len(tracked) < 256 or n_workers == 1:
        scanned, hits = _scan_fleet_leak_chunk((str(REPO), tracked, pub_doc_rels))
    else:
        chunks = [tracked[i::n_workers] for i in range(n_workers)]
        scanned = 0
        hits = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            for c_scanned, c_hits in pool.map(
                _scan_fleet_leak_chunk,
                [(str(REPO), ch, pub_doc_rels) for ch in chunks if ch],
            ):
                scanned += c_scanned
                hits.extend(c_hits)
    if hits:
        fail(errors, "Private fleet leak(s) detected:\n  " + "\n  ".join(hits[:15]))
    else:
        ok(f"Public repo leak gate clean ({scanned} tracked files scanned)")


def _compute_cache_key(args: argparse.Namespace) -> str | None:
    """Compute a content-addressed cache key covering HEAD, resolved base SHA, index/worktree diff, untracked files, tools, and flags."""
    head_res = run(["git", "rev-parse", "HEAD"])
    base_res = run(["git", "rev-parse", args.base])
    status_res = run(["git", "status", "--porcelain", "-z", "-uall"])
    if head_res.returncode != 0 or base_res.returncode != 0 or status_res.returncode != 0:
        return None
    has_shader_tools = int(all(
        shutil.which(t) or (Path("/usr/bin") / t).is_file()
        for t in ("glslc", "spirv-val", "spirv-opt")
    ))
    h = hashlib.sha256()
    h.update(CACHE_SCHEMA.encode("utf-8"))
    h.update(
        f"|base={args.base}:{base_res.stdout.strip()}|sf={int(args.skip_formal)}|rt={int(args.require_tools)}|si={int(args.strict_invariants)}|dt={int(not args.no_diff_tests)}|st={has_shader_tools}|".encode("utf-8")
    )
    h.update(head_res.stdout.strip().encode("utf-8"))
    h.update(b"\0")
    h.update(status_res.stdout.encode("utf-8", errors="replace"))
    if status_res.stdout:
        diff_res = subprocess.run(["git", "diff", "HEAD", "--binary"], cwd=REPO, capture_output=True)
        if diff_res.returncode != 0:
            return None
        h.update(b"\0DIFF\0")
        h.update(hashlib.sha256(diff_res.stdout).digest())
        for entry in status_res.stdout.split("\0"):
            if entry.startswith("?? "):
                rel = entry[3:]
                fp = REPO / rel
                try:
                    st = os.lstat(fp)
                    h.update(f"\0U:{rel}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8", errors="replace"))
                except OSError:
                    h.update(f"\0U:{rel}:MISSING".encode("utf-8", errors="replace"))
    return h.hexdigest()


def _try_replay_cache(cache_key: str) -> bool:
    if not CACHE_PATH.is_file():
        return False
    try:
        data = _core.read_json_nofollow(CACHE_PATH)
    except (OSError, ValueError):
        return False
    if (
        isinstance(data, dict)
        and data.get("schema") == CACHE_SCHEMA
        and data.get("key") == cache_key
        and data.get("ok") is True
        and isinstance(data.get("summary"), str)
    ):
        print(data["summary"], end="" if data["summary"].endswith("\n") else "\n")
        print(f"[PASS] preflight cache hit ({cache_key[:12]})")
        return True
    return False


def check_benchmark_svgs(errors: list[str]) -> None:
    """Verify the 4 deterministic v1 benchmark SVGs exist, parse cleanly, leak nothing, and stay in sync."""
    import xml.etree.ElementTree as ET

    charts_dir = REPO / "docs/sandrune/charts"
    expected_svgs = (
        "v1-cross-silicon-speedup.svg",
        "v1-qwen35-7quant-pareto.svg",
        "v1-big-dense-and-vram.svg",
        "v1-dram-roofline-saturation.svg",
    )
    svg_leak_pat = re.compile(
        r"/(?:Users|home)/(?!runner\b|ubuntu\b|user\b|alice\b|bob\b|devcontainer\b|secret-user\b|abc\b|REDACTED\b)[A-Za-z0-9._-]{3,}/"
        r"|:4681[0]\b|:4685[0]\b"
        r"|\bWave\s+[0-9]+[A-Z]?\b"
        r"|t3[_-]thread|t3[-]code|\bworld[-_]?[ab]\b"
        r"|\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"
        r"|\b192\.168\.\d{1,3}\.\d{1,3}\b",
        re.IGNORECASE,
    )
    bad = False
    for name in expected_svgs:
        svg_path = charts_dir / name
        if not svg_path.is_file():
            fail(errors, f"Benchmark SVG missing: {svg_path.relative_to(REPO)}")
            bad = True
            continue
        raw = svg_path.read_text(encoding="utf-8")
        try:
            root = ET.fromstring(raw)
        except ET.ParseError as exc:
            fail(errors, f"Benchmark SVG XML parse error in {name}: {exc}")
            bad = True
            continue
        if not root.tag.endswith("svg"):
            fail(errors, f"Benchmark SVG root is not <svg> in {name}")
            bad = True
            continue
        m = svg_leak_pat.search(raw)
        if m:
            fail(errors, f"Benchmark SVG leak token {m.group(0)!r} in {name}")
            bad = True

    gen_script = REPO / "tools/sandrune/generate_benchmark_svgs.py"
    if not gen_script.is_file():
        fail(errors, "Missing tools/sandrune/generate_benchmark_svgs.py")
        return
    res = run([sys.executable, str(gen_script), "--check"])
    if res.returncode != 0:
        detail = (res.stderr or res.stdout).strip()
        fail(errors, f"Benchmark SVGs out of sync with generator: {detail}")
        bad = True
    if not bad:
        ok(f"Benchmark SVGs valid XML, leak-free, and generator-synced ({len(expected_svgs)} charts)")


def check_silicon_receipt_template(errors: list[str]) -> None:
    """Guard .github/ISSUE_TEMPLATE/050-silicon-receipt.yml against closed hardware enums."""
    tpl = REPO / ".github/ISSUE_TEMPLATE/050-silicon-receipt.yml"
    if not tpl.is_file():
        fail(errors, f"Silicon receipt template missing: {tpl.relative_to(REPO)}")
        return
    txt = tpl.read_text(encoding="utf-8")
    low = txt.lower()
    issues: list[str] = []
    if "voluntary" not in low or "privacy" not in low:
        issues.append("template must explicitly state voluntary sharing and privacy guarantees")
    hw_kw = re.compile(r"\b(?:hardware|silicon|chip|device|soc|gpu|accelerator|board)\b", re.IGNORECASE)
    for block in re.split(r"(?m)^\s*-\s+type:\s*", txt)[1:]:
        lines = block.splitlines()
        item_type = lines[0].strip().strip("'\"").lower() if lines else ""
        if item_type != "dropdown":
            continue
        id_m = re.search(r"(?m)^\s*id:\s*([^\n]+)", block)
        lbl_m = re.search(r"(?m)^\s*label:\s*([^\n]+)", block)
        meta = f"{id_m.group(1) if id_m else ''} {lbl_m.group(1) if lbl_m else ''}"
        if hw_kw.search(meta):
            issues.append(f"closed dropdown forbidden on hardware field: {meta.strip()!r}")
    if issues:
        fail(errors, "050-silicon-receipt.yml guard failed: " + "; ".join(issues))
    else:
        ok("050-silicon-receipt.yml uses open hardware input with voluntary/privacy notice")


def check_markdown_diff_blocks(paths: list[str], errors: list[str]) -> None:
    """Run git apply --check on fenced diff/patch blocks containing --- a/ and +++ b/ headers."""
    md_files: list[Path] = []
    for raw_p in paths:
        p = Path(raw_p).expanduser()
        if not p.is_absolute():
            p = REPO / p
        if p.is_file():
            md_files.append(p)
        elif p.is_dir():
            md_files.extend(sorted(p.rglob("*.md")))
        else:
            fail(errors, f"--check-diffs path not found: {raw_p}")
            return
    fence_re = re.compile(r"```(?:diff|patch)[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL)
    checked = 0
    failed = 0
    for mf in md_files:
        txt = mf.read_text(encoding="utf-8", errors="replace")
        for bi, m in enumerate(fence_re.finditer(txt), 1):
            body = m.group(1)
            if "--- a/" not in body or "+++ b/" not in body:
                continue
            checked += 1
            patch_bytes = (body if body.endswith("\n") else body + "\n").encode("utf-8")
            res = subprocess.run(
                ["git", "-C", str(REPO), "apply", "--check", "-"],
                input=patch_bytes,
                capture_output=True,
                check=False,
            )
            if res.returncode != 0:
                failed += 1
                detail = res.stderr.decode("utf-8", errors="replace").strip().splitlines()
                head_msg = detail[0] if detail else f"exit {res.returncode}"
                fail(errors, f"markdown diff check failed: {mf.name} block #{bi}: {head_msg}")
    if failed == 0:
        ok(f"markdown diff check passed ({checked} patch block(s) across {len(md_files)} file(s))")


def check_no_unwired_or_fake_multipliers(errors: list[str], repo_root: Path = REPO) -> None:
    """Fail closed on fake control-plane estimators, uncataloged unwired Python modules, or zero-caller C++ headers."""
    # 1. Ban control_plane_estimator / control_plane_selector strings in tools/server/ and common/.
    banned_tokens = ("control_plane_estimator", "control_plane_selector")
    for sub in ("tools/server", "common"):
        base = repo_root / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix not in (".cpp", ".cc", ".c", ".h", ".hpp"):
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            for tok in banned_tokens:
                if tok in txt:
                    fail(errors, f"fake multiplier scope token '{tok}' forbidden in {p.relative_to(repo_root)}")

    # 2. Every non-test .py file under tools/sandrune/ must be transitively reachable
    #    from {sandrune, sandrune-tui, preflight_check.py} OR explicitly tagged in CATALOG.md.
    sr = repo_root / "tools/sandrune"
    if sr.is_dir():
        allowed_tags = ("[CI-GATE]", "[RELEASE-TOOL]", "[OFFLINE-LAB]", "[OFFLINE-SIMULATION]", "[PROBE]", "[TEST-HELPER]")
        catalog_path = sr / "CATALOG.md"
        catalog_text = catalog_path.read_text(encoding="utf-8", errors="replace") if catalog_path.is_file() else ""
        tagged_paths: set[str] = set()
        for line in catalog_text.splitlines():
            if not any(tag in line for tag in allowed_tags):
                continue
            for m in re.finditer(r"`(tools/sandrune/[^`]+?\.py)`", line):
                tagged_paths.add(m.group(1))

        py_files = sorted(
            p for p in sr.rglob("*.py")
            if "tests" not in p.parts and not p.name.startswith("test_")
        )
        all_code: dict[str, str] = {}
        for p in py_files + [sr / "sandrune", sr / "sandrune-tui"]:
            if p.is_file():
                all_code[str(p.relative_to(repo_root))] = p.read_text(encoding="utf-8", errors="replace")
        entrypoints = {"tools/sandrune/sandrune", "tools/sandrune/sandrune-tui", "tools/sandrune/preflight_check.py"}
        reachable = {ep for ep in entrypoints if ep in all_code}
        changed = True
        while changed:
            changed = False
            for ep in list(reachable):
                txt = all_code.get(ep, "")
                for cand in all_code:
                    if cand in reachable:
                        continue
                    stem = Path(cand).stem
                    if stem == "__init__":
                        stem = Path(cand).parent.name
                    if re.search(rf"\b{re.escape(stem)}\b", txt):
                        reachable.add(cand)
                        changed = True
        uncataloged = sorted(set(all_code.keys()) - reachable - tagged_paths)
        if uncataloged:
            fail(
                errors,
                f"unwired & uncataloged Python module(s) ({len(uncataloged)}): "
                + ", ".join(uncataloged[:8])
                + (f" (+{len(uncataloged) - 8} more)" if len(uncataloged) > 8 else "")
                + " -- wire into sandrune/sandrune-tui or declare explicit role tag in tools/sandrune/CATALOG.md",
            )

    # 3. Every tools/server/server-*.h, ggml/src/ggml-vulkan/ggml-vulkan-*.h, and Tier-2/3 common/*.h
    #    header must have >= 1 production reference outside tests/, OR be explicitly declared
    #    [LIBLLAMA-STAGED] in tools/sandrune/CATALOG.md with an active tests/test-*.cpp ASan suite.
    staged_headers: set[str] = set()
    catalog_for_hdrs = repo_root / "tools/sandrune/CATALOG.md"
    if catalog_for_hdrs.is_file():
        for line in catalog_for_hdrs.read_text(encoding="utf-8", errors="replace").splitlines():
            if "[LIBLLAMA-STAGED]" not in line:
                continue
            for m in re.finditer(r"`((?:tools/server|common|ggml)/[^`]+?\.h)`", line):
                staged_headers.add(m.group(1))

    hdr_candidates: list[Path] = []
    if (repo_root / "tools/server").is_dir():
        hdr_candidates.extend(sorted((repo_root / "tools/server").glob("server-*.h")))
    if (repo_root / "ggml/src/ggml-vulkan").is_dir():
        hdr_candidates.extend(sorted((repo_root / "ggml/src/ggml-vulkan").glob("ggml-vulkan-*.h")))
    for cname in ("speculative-tree.h", "self-spec-draft.h", "vocab-shortlist.h", "dense-early-exit.h"):
        cp = repo_root / "common" / cname
        if cp.is_file():
            hdr_candidates.append(cp)

    if hdr_candidates:
        prod_texts: list[tuple[str, str]] = []
        for base_name in ("src", "ggml", "common", "tools/server", "examples"):
            bdir = repo_root / base_name
            if not bdir.is_dir():
                continue
            for ext in ("*.cpp", "*.c", "*.cc", "*.h", "*.hpp", "*.cu", "*.metal"):
                for fp in bdir.rglob(ext):
                    prod_texts.append((str(fp.relative_to(repo_root)), fp.read_text(encoding="utf-8", errors="replace")))
        test_texts: list[str] = []
        tdir = repo_root / "tests"
        if tdir.is_dir():
            for fp in sorted(tdir.glob("test-*.cpp")):
                test_texts.append(fp.read_text(encoding="utf-8", errors="replace"))
        for hp in hdr_candidates:
            rel = str(hp.relative_to(repo_root))
            bname = hp.name
            has_prod_caller = any(r != rel and bname in t for r, t in prod_texts)
            if has_prod_caller:
                continue
            if rel in staged_headers and any(bname in tt for tt in test_texts):
                continue
            fail(errors, f"zero production callers for header {rel}")

    if not any("fake multiplier" in e or "unwired & uncataloged" in e or "zero production callers" in e for e in errors):
        ok(f"no fake estimators, uncataloged modules, or zero-caller headers ({len(hdr_candidates)} headers checked)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Sandrune deterministic preflight check")
    ap.add_argument("--skip-formal", action="store_true", help="Skip verify_formal.py")
    ap.add_argument("--base", default="HEAD", help="Git ref for C/C++/ObjC/GLSL ASCII diff check (default: HEAD)")
    ap.add_argument("--require-tools", action="store_true", help="Fail closed if pyflakes/uv is missing")
    ap.add_argument("--strict-invariants", action="store_true", help="Treat cross-PR Wave 1/2B invariants as hard failures")
    ap.add_argument("--no-cache", action="store_true", help="Bypass git-state preflight memoization cache")
    ap.add_argument("--no-diff-tests", action="store_true", help="Skip diff-scoped workflow/packaging unit tests")
    ap.add_argument("--check-diffs", action="append", default=[], help="Validate fenced diff/patch blocks in file or directory via git apply --check")
    args = ap.parse_args()

    cache_key: str | None = None
    if not args.no_cache and not args.check_diffs:
        cache_key = _compute_cache_key(args)
        if cache_key and _try_replay_cache(cache_key):
            return 0

    _AST_CACHE.clear()
    errors: list[str] = []
    pkg_ver = check_pkgbuild(errors)
    check_readme_dashes(errors)
    check_benchmark_svgs(errors)
    check_silicon_receipt_template(errors)
    if args.check_diffs:
        check_markdown_diff_blocks(args.check_diffs, errors)
    check_tp07_dmabuf_contract(errors)
    check_ui_v62_semantic_parity(errors)
    check_ci_unit_coverage(errors)
    check_python_hygiene(errors)

    def _run_bucket(fn):
        local_errs: list[str] = []
        ret = fn(local_errs)
        return local_errs, ret

    # Launch subprocess-bound checks first so they execute across CPU cores
    # with zero Python GIL contention while the main thread runs pure-Python checks.
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        f_lint = pool.submit(_run_bucket, lambda e: check_python_syntax_and_lint(e, require_tools=args.require_tools, strict=args.strict_invariants))
        f_formal = pool.submit(_run_bucket, lambda e: check_formal(e, args.skip_formal, require_tools=args.require_tools))
        f_leaks = pool.submit(_run_bucket, check_world_b_fleet_leaks)

        check_shift_left_v1_guardrails(errors)
        check_cross_layer_invariants(errors, strict_invariants=args.strict_invariants)
        check_structural_invariants(errors, pkg_ver)
        check_no_unwired_or_fake_multipliers(errors)
        check_git_diff_and_ascii(errors, args.base)
        check_diff_scoped_guards(errors, args.base, run_diff_tests=not args.no_diff_tests)

        lint_errs, _ = f_lint.result()
        formal_errs, formal_count = f_formal.result()
        leak_errs, _ = f_leaks.result()
        errors.extend(lint_errs)
        errors.extend(formal_errs)
        errors.extend(leak_errs)

    check_doc_sync(errors, pkg_ver, formal_count)

    if errors:
        print(f"\nPREFLIGHT FAILED ({len(errors)} issue(s))")
        return 1
    print("\n=== SANDRUNE PREFLIGHT: ALL CHECKS PASSED ===")
    if not args.no_cache and cache_key:
        try:
            _core.atomic_write_json(
                CACHE_PATH,
                {
                    "schema": CACHE_SCHEMA,
                    "key": cache_key,
                    "ok": True,
                    "summary": (
                        f"[PASS] All preflight checks cached (py_files={len(PY_FILES)}, "
                        f"pkgver={pkg_ver}, skip_formal={args.skip_formal}, strict={args.strict_invariants})"
                    ),
                },
                mode=0o600,
            )
        except OSError as exc:
            print(f"[WARN] failed to write preflight cache: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
