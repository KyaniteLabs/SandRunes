#!/usr/bin/env python3
"""Conservative Dependency-Derived Impact Classifier & Random Audit Sampler.

Closes Astra M2, M8, & 10x Upgrade #9:
  - Rejects path traversal (`..`, absolute paths, null bytes) -> FULL_FAIL_CLOSED.
  - Only skips an explicit harmless allowlist (docs/, *.md, tools/sandrune/tests/);
    runtime tooling under tools/sandrune/ (e.g. serve_recipes.py or new modules)
    conservatively escalates to FULL_CONSERVATIVE.
  - Maintains independent per-backend quant scopes so editing a quant-specific
    Vulkan shader alongside a generic Metal file never drops Metal Q8/F16 cells.
  - Traverses nested shader directories recursively, parses both `"..."` and
    `<...>` #include directives, and escalates deleted/missing or unresolved
    shader dependencies conservatively.

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Sequence

SCHEMA = "sandrune.ratchet.impact.v1"

_ESCALATE_FULL_PREFIXES = (
    "CMakeLists.txt",
    "cmake/",
    "ggml/CMakeLists.txt",
    "ggml/include/",
    "ggml/src/CMakeLists.txt",
    "ggml/src/ggml.c",
    "ggml/src/ggml-alloc.c",
    "ggml/src/ggml-backend",
    "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
    "ggml/src/ggml-vulkan/ggml-vulkan-common.h",
    "ggml/src/ggml-vulkan/ggml-vulkan-types.h",
    "ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp",
    "include/",
    "tests/test-backend-ops.cpp",
    ".github/workflows/",
    "docs/sandrune/evals/",
    "tools/sandrune/ratchet",
    "tools/sandrune/ratchet_evidence.py",
    "tools/sandrune/bench_rigor_gate.py",
    "tools/sandrune/run_release_rigor_bench.py",
    "tools/sandrune/packaging/release_preflight.py",
    "tools/sandrune/stat_bench.py",
)

_HARMLESS_EXACT = frozenset({"llms.txt", ".gitignore", "LICENSE"})
_HARMLESS_PREFIXES = ("docs/", "tools/sandrune/tests/")

_QUANT_FILE_RE = re.compile(r"(q[1-8]_[01k]|iq[1-4]_(?:xxs|xs|s|nl|m)|tq[12]_0|mxfp4|bf16|f16)", re.IGNORECASE)
_INCLUDE_RE = re.compile(r'^\s*#include\s+["<]([^">]+)[">]', re.MULTILINE)


def _normalize_repo_path(raw: str) -> str | None:
    """Return a clean normalized relative POSIX path, or None if unsafe/traversal."""
    if not isinstance(raw, str) or "\x00" in raw:
        return None
    s = raw.strip().replace("\\", "/")
    if not s or s.startswith("/") or re.match(r"^[A-Za-z]:/", s):
        return None
    parts = [p for p in s.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    return "/".join(parts)


def build_shader_reverse_include_graph(shader_dir: Path) -> tuple[dict[str, set[str]], set[str], set[str]]:
    """Map each shader header (.glsl/.h) to all files that transitively include it.

    Returns (reverse_include_map, known_files, unresolved_includes).
    """
    rev: dict[str, set[str]] = {}
    known_files: set[str] = set()
    unresolved: set[str] = set()
    if not shader_dir.is_dir():
        return rev, known_files, unresolved

    direct: dict[str, set[str]] = {}
    all_paths = [p for p in sorted(shader_dir.rglob("*")) if p.is_file() and p.suffix in (".comp", ".glsl", ".h")]
    rel_set = {p.relative_to(shader_dir).as_posix() for p in all_paths}
    name_to_rels: dict[str, list[str]] = {}
    for rel in rel_set:
        known_files.add(rel)
        name_to_rels.setdefault(Path(rel).name, []).append(rel)

    for p in all_paths:
        rel = p.relative_to(shader_dir).as_posix()
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for inc in _INCLUDE_RE.findall(txt):
            inc_norm = inc.replace("\\", "/").lstrip("./")
            # Resolve relative to file's directory first, then shader_dir root, then basename.
            rel_cand = (p.parent / inc_norm).resolve()
            resolved_keys: list[str] = []
            try:
                cand_rel = rel_cand.relative_to(shader_dir.resolve()).as_posix()
                if cand_rel in rel_set:
                    resolved_keys.append(cand_rel)
            except ValueError:
                pass
            if not resolved_keys and inc_norm in rel_set:
                resolved_keys.append(inc_norm)
            if not resolved_keys and Path(inc_norm).name in name_to_rels:
                resolved_keys.extend(name_to_rels[Path(inc_norm).name])
            if not resolved_keys:
                unresolved.add(inc_norm)
                unresolved.add(rel)
                direct.setdefault(inc_norm, set()).add(rel)
                direct.setdefault(Path(inc_norm).name, set()).add(rel)
            else:
                for rk in resolved_keys:
                    direct.setdefault(rk, set()).add(rel)
                    direct.setdefault(Path(rk).name, set()).add(rel)

    for hdr in list(direct.keys()):
        visited: set[str] = set()
        stack = list(direct[hdr])
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(direct.get(cur, ()))
            stack.extend(direct.get(Path(cur).name, ()))
        rev[hdr] = visited
    return rev, known_files, unresolved


def classify_impact(
    changed_files: Sequence[str] | None,
    all_cells: Sequence[dict[str, Any]],
    *,
    shader_dir: Path | None = None,
    audit_sample_fraction: float = 0.15,
    audit_min_samples: int = 1,
    seed_key: str = "default",
) -> dict[str, Any]:
    """Conservatively classify affected cells and add a seeded random audit sample."""
    all_ids = [str(c["cell_id"]) for c in all_cells]
    if changed_files is None or len(changed_files) == 0:
        return {
            "schema": SCHEMA,
            "mode": "FULL_FAIL_CLOSED",
            "reason": "empty or failed changed_files list escalates to full coverage",
            "selected_cells": all_ids,
            "audit_cells": [],
            "skipped_cells": [],
        }

    norm: list[str] = []
    for raw in changed_files:
        cleaned = _normalize_repo_path(raw)
        if cleaned is None:
            return {
                "schema": SCHEMA,
                "mode": "FULL_FAIL_CLOSED",
                "reason": f"unsafe or traversal path escalates to full coverage: {raw!r}",
                "selected_cells": all_ids,
                "audit_cells": [],
                "skipped_cells": [],
            }
        norm.append(cleaned)

    # Escalate immediately on any shared core/build/header/harness/workflow file.
    for f in norm:
        if any(f == p or f.startswith(p) for p in _ESCALATE_FULL_PREFIXES):
            return {
                "schema": SCHEMA,
                "mode": "FULL_SHARED_DEPENDENCY",
                "reason": f"shared/core dependency changed: {f}",
                "selected_cells": all_ids,
                "audit_cells": [],
                "skipped_cells": [],
            }

    rev_inc, known_shaders, unresolved_inc = build_shader_reverse_include_graph(shader_dir) if shader_dir else ({}, set(), set())
    # Per-backend quant scope: None means ALL quants on that backend; set[str] means targeted quants.
    backend_quants: dict[str, set[str] | None] = {}
    unknown_runtime_files: list[str] = []

    def _add_backend_scope(backend: str, quants: set[str] | None) -> None:
        if backend not in backend_quants:
            backend_quants[backend] = None if quants is None else set(quants)
            return
        if backend_quants[backend] is None or quants is None:
            backend_quants[backend] = None
        else:
            backend_quants[backend].update(quants)

    for f in norm:
        if f in _HARMLESS_EXACT or f.endswith(".md") or any(f.startswith(p) for p in _HARMLESS_PREFIXES):
            continue
        if f.startswith("ggml/src/ggml-vulkan/vulkan-shaders/"):
            rel_sh = f[len("ggml/src/ggml-vulkan/vulkan-shaders/"):]
            fname = Path(rel_sh).name
            # Deleted/missing shader when shader_dir is known -> escalate conservatively.
            if shader_dir is not None and rel_sh not in known_shaders:
                return {
                    "schema": SCHEMA,
                    "mode": "FULL_CONSERVATIVE",
                    "reason": f"deleted or missing shader dependency: {f}",
                    "selected_cells": all_ids,
                    "audit_cells": [],
                    "skipped_cells": [],
                }
            if rel_sh in unresolved_inc or fname in unresolved_inc:
                return {
                    "schema": SCHEMA,
                    "mode": "FULL_CONSERVATIVE",
                    "reason": f"unresolved shader include dependency: {f}",
                    "selected_cells": all_ids,
                    "audit_cells": [],
                    "skipped_cells": [],
                }
            expanded = {rel_sh}
            expanded.update(rev_inc.get(rel_sh, ()))
            expanded.update(rev_inc.get(fname, ()))
            sh_quants: set[str] = set()
            generic = False
            for sh in expanded:
                ms = _QUANT_FILE_RE.findall(Path(sh).name)
                if ms:
                    sh_quants.update(q.lower() for q in ms)
                else:
                    generic = True
            _add_backend_scope("vulkan", None if (generic or not sh_quants) else sh_quants)
        elif f.startswith("ggml/src/ggml-metal/"):
            _add_backend_scope("metal", None)
        elif f.startswith("ggml/src/ggml-cuda/"):
            _add_backend_scope("cuda", None)
        elif f.startswith("ggml/src/ggml-cpu/"):
            _add_backend_scope("cpu", None)
        else:
            unknown_runtime_files.append(f)

    if unknown_runtime_files:
        return {
            "schema": SCHEMA,
            "mode": "FULL_CONSERVATIVE",
            "reason": f"unclassified or cross-backend runtime files: {', '.join(unknown_runtime_files[:5])}",
            "selected_cells": all_ids,
            "audit_cells": [],
            "skipped_cells": [],
        }

    if not backend_quants:
        return {
            "schema": SCHEMA,
            "mode": "DOCS_OR_TOOLING_ONLY",
            "reason": "no backend or runtime files changed",
            "selected_cells": [],
            "audit_cells": [],
            "skipped_cells": all_ids,
        }

    selected: list[str] = []
    unaffected: list[str] = []
    for c in all_cells:
        cid = str(c["cell_id"])
        backend = str(c.get("backend", "")).lower()
        quant = str(c.get("quant", "")).lower()
        if backend in backend_quants:
            q_scope = backend_quants[backend]
            if q_scope is None or any(q in quant for q in q_scope):
                selected.append(cid)
            else:
                unaffected.append(cid)
        else:
            unaffected.append(cid)

    audit_cells: list[str] = []
    if unaffected and audit_sample_fraction > 0.0:
        n_audit = min(len(unaffected), max(audit_min_samples, int(round(len(unaffected) * audit_sample_fraction))))
        seed_int = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:12], 16)
        rng = random.Random(seed_int)
        audit_cells = sorted(rng.sample(unaffected, n_audit))

    final_selected = sorted(set(selected) | set(audit_cells))
    skipped = [cid for cid in all_ids if cid not in final_selected]
    scope_desc = {b: (["*"] if qs is None else sorted(qs)) for b, qs in sorted(backend_quants.items())}
    return {
        "schema": SCHEMA,
        "mode": "TARGETED_WITH_AUDIT",
        "reason": f"backend_scopes={scope_desc}",
        "selected_cells": final_selected,
        "audit_cells": audit_cells,
        "skipped_cells": skipped,
    }


def main() -> int:
    print(json.dumps({"schema": SCHEMA, "status": "ready"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
