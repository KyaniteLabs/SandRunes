#!/usr/bin/env python3
"""Learned Deterministic C++ Dispatch Boundary Synthesizer & Host PGO/BOLT Planner.

Closes Astra M11 & m2 (and implements 10x Upgrades #6 and #7):
  - Rejects non-finite/bool feature inputs during training and prediction.
  - Strictly allowlists C++ feature identifiers, function names, and kernel
    labels (zero C++ injection or broken quoting).
  - Emits round-trip-exact floating-point thresholds (`repr(float)`) plus
    explicit `std::isfinite` guards so generated C++ is behaviorally identical
    to Python and makes the fallback reachable.
  - Verifies generated threshold semantics against Python on training samples
    and adjacent representable values (`math.nextafter`).
  - Requires non-empty disjoint profile/validation fixture manifests in Host
    PGO/ThinLTO/BOLT plans with build-flag-consistent variant names.

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Any, Sequence

SCHEMA = "sandrune.ratchet.dispatch_learner.v1"
PGO_SCHEMA = "sandrune.ratchet.pgo_bolt.v1"
_CPP_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_KERNEL_LABEL_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")


@dataclass
class TreeNode:
    label: str | None = None
    feature: str | None = None
    threshold: float | None = None
    left: TreeNode | None = None
    right: TreeNode | None = None
    samples: int = 0
    purity: float = 1.0


def _require_cpp_ident(name: str, val: Any) -> str:
    if not isinstance(val, str) or not _CPP_IDENT_RE.fullmatch(val):
        raise ValueError(f"{name} must be a valid C++ identifier [A-Za-z_][A-Za-z0-9_]*, got {val!r}")
    return val


def _require_kernel_label(name: str, val: Any) -> str:
    if not isinstance(val, str) or not _KERNEL_LABEL_RE.fullmatch(val):
        raise ValueError(f"{name} must match [A-Za-z0-9_.:-]+, got {val!r}")
    return val


def _require_finite_feature(feat: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"feature {feat!r} must be finite non-bool number, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"feature {feat!r} must be finite non-bool number, got {val!r}")
    return fv


def _gini(labels: Sequence[str]) -> float:
    n = len(labels)
    if n == 0:
        return 0.0
    counts = Counter(labels)
    return 1.0 - sum((c / n) ** 2 for c in counts.values())


def fit_dispatch_tree(
    rows: Sequence[dict[str, Any]],
    features: Sequence[str],
    *,
    label_key: str = "best_kernel",
    max_depth: int = 3,
    min_samples_leaf: int = 2,
) -> TreeNode:
    """Fit a deterministic bounded-depth CART tree over validated finite numeric features."""
    if not rows or not features:
        raise ValueError("rows and features must be non-empty")
    clean_feats = [_require_cpp_ident("feature", f) for f in features]
    if len(set(clean_feats)) != len(clean_feats):
        raise ValueError("features must be distinct")

    validated_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        if not isinstance(r, dict):
            raise ValueError(f"rows[{idx}] must be a dict")
        lbl = _require_kernel_label(f"rows[{idx}][{label_key!r}]", r.get(label_key))
        clean_row: dict[str, Any] = {label_key: lbl}
        for feat in clean_feats:
            clean_row[feat] = _require_finite_feature(feat, r.get(feat))
        validated_rows.append(clean_row)

    def _build(subset: list[dict[str, Any]], depth: int) -> TreeNode:
        labels = [str(r[label_key]) for r in subset]
        most_common, top_cnt = Counter(labels).most_common(1)[0]
        purity = top_cnt / len(labels)
        if depth >= max_depth or purity == 1.0 or len(subset) < 2 * min_samples_leaf:
            return TreeNode(label=most_common, samples=len(subset), purity=purity)

        base_gini = _gini(labels)
        best_gain = 0.0
        best_feat: str | None = None
        best_thresh: float | None = None
        best_split: tuple[list[dict[str, Any]], list[dict[str, Any]]] | None = None

        for feat in clean_feats:
            vals = sorted({float(r[feat]) for r in subset})
            if len(vals) < 2:
                continue
            thresholds = [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)]
            for th in thresholds:
                left = [r for r in subset if float(r[feat]) <= th]
                right = [r for r in subset if float(r[feat]) > th]
                if len(left) < min_samples_leaf or len(right) < min_samples_leaf:
                    continue
                weighted = (
                    len(left) * _gini([str(r[label_key]) for r in left])
                    + len(right) * _gini([str(r[label_key]) for r in right])
                ) / len(subset)
                gain = base_gini - weighted
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = th
                    best_split = (left, right)

        if best_split is None or best_feat is None or best_thresh is None:
            return TreeNode(label=most_common, samples=len(subset), purity=purity)

        return TreeNode(
            feature=best_feat,
            threshold=best_thresh,
            left=_build(best_split[0], depth + 1),
            right=_build(best_split[1], depth + 1),
            samples=len(subset),
            purity=purity,
        )

    return _build(validated_rows, 0)


def predict_dispatch_tree(node: TreeNode, sample: dict[str, Any]) -> str:
    cur = node
    while cur.label is None:
        assert cur.feature is not None and cur.threshold is not None
        assert cur.left is not None and cur.right is not None
        val = _require_finite_feature(cur.feature, sample.get(cur.feature))
        cur = cur.left if val <= cur.threshold else cur.right
    return cur.label


def _format_roundtrip_threshold(th: float) -> str:
    if not math.isfinite(th):
        raise ValueError(f"non-finite threshold: {th!r}")
    if th.is_integer() and abs(th) <= (1 << 53):
        return f"{int(th)}.0"
    return repr(float(th))


def _collect_tree_features(node: TreeNode) -> list[str]:
    feats: list[str] = []

    def _walk(cur: TreeNode) -> None:
        if cur.label is not None:
            _require_kernel_label("leaf.label", cur.label)
            return
        assert cur.feature is not None and cur.threshold is not None
        _require_cpp_ident("node.feature", cur.feature)
        if cur.feature not in feats:
            feats.append(cur.feature)
        if cur.left:
            _walk(cur.left)
        if cur.right:
            _walk(cur.right)

    _walk(node)
    return feats


def emit_cpp_dispatch_predicate(
    node: TreeNode,
    *,
    fn_name: str = "sandrune_select_learned_dispatch",
    fallback_enum: str = "SANDRUNE_KERNEL_FALLBACK",
) -> str:
    """Emit deterministic, ASCII-only, injection-safe C++ dispatch code with reachable fallback."""
    safe_fn = _require_cpp_ident("fn_name", fn_name)
    safe_fb = _require_kernel_label("fallback_enum", fallback_enum)
    used_feats = _collect_tree_features(node)

    lines: list[str] = [
        "// Auto-synthesized deterministic dispatch boundary (verify adjacent shapes before merge).",
        f"static inline const char * {safe_fn}(const sandrune_dispatch_features_t & f) {{",
    ]
    for feat in used_feats:
        lines.append(f'    if (!std::isfinite(static_cast<double>(f.{feat}))) {{ return "{safe_fb}"; }}')

    def _emit(cur: TreeNode, indent: int) -> None:
        pad = " " * indent
        if cur.label is not None:
            lbl = _require_kernel_label("leaf.label", cur.label)
            lines.append(f'{pad}return "{lbl}";')
            return
        assert cur.feature is not None and cur.threshold is not None
        assert cur.left is not None and cur.right is not None
        feat = _require_cpp_ident("node.feature", cur.feature)
        th_str = _format_roundtrip_threshold(cur.threshold)
        lines.append(f"{pad}if (static_cast<double>(f.{feat}) <= {th_str}) {{")
        _emit(cur.left, indent + 4)
        lines.append(f"{pad}}} else {{")
        _emit(cur.right, indent + 4)
        lines.append(f"{pad}}}")

    _emit(node, 4)
    lines.append(f'    return "{safe_fb}";')
    lines.append("}")
    code = "\n".join(lines) + "\n"
    code.encode("ascii")
    return code


def verify_emitted_threshold_parity(node: TreeNode, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Verify round-trip formatted thresholds evaluate identically to Python on training & adjacent floats."""
    def _eval_formatted(cur: TreeNode, sample: dict[str, Any]) -> str:
        while cur.label is None:
            assert cur.feature is not None and cur.threshold is not None
            assert cur.left is not None and cur.right is not None
            emitted_th = float(_format_roundtrip_threshold(cur.threshold))
            v = float(sample[cur.feature])
            cur = cur.left if v <= emitted_th else cur.right
        return cur.label

    mismatches = 0
    checked = 0
    for r in rows:
        checked += 1
        if predict_dispatch_tree(node, r) != _eval_formatted(node, r):
            mismatches += 1
    for b in extract_adjacent_boundary_cases(node):
        feat = b["feature"]
        th = float(b["threshold"])
        base_row = dict(rows[0]) if rows else {feat: th}
        for pv in (math.nextafter(th, -math.inf), th, math.nextafter(th, math.inf)):
            s = dict(base_row)
            s[feat] = pv
            checked += 1
            if predict_dispatch_tree(node, s) != _eval_formatted(node, s):
                mismatches += 1
    return {"ok": mismatches == 0, "checked": checked, "mismatches": mismatches}


def extract_adjacent_boundary_cases(node: TreeNode) -> list[dict[str, Any]]:
    """Extract adjacent threshold boundary test values (nextafter below, exact, nextafter above, int neighbors)."""
    out: list[dict[str, Any]] = []

    def _walk(cur: TreeNode) -> None:
        if cur.label is not None:
            return
        assert cur.feature is not None and cur.threshold is not None
        t = float(cur.threshold)
        lo = math.floor(t)
        hi = math.ceil(t)
        probes = sorted({
            math.nextafter(t, -math.inf),
            t,
            math.nextafter(t, math.inf),
            float(lo),
            float(hi + 1),
        })
        out.append({"feature": cur.feature, "threshold": t, "probe_values": probes})
        if cur.left:
            _walk(cur.left)
        if cur.right:
            _walk(cur.right)

    _walk(node)
    return out


def build_host_pgo_bolt_plan(
    *,
    compiler: str = "clang++",
    enable_thinlto: bool = True,
    enable_bolt: bool = True,
    profile_workload_id: str = "sanitized_train_replay_v1",
    validation_workload_id: str = "heldout_eval_replay_v1",
    profile_fixtures: Sequence[str] = ("train_code_replay_01", "train_json_replay_02"),
    validation_fixtures: Sequence[str] = ("eval_code_heldout_01", "eval_chat_heldout_02"),
) -> dict[str, Any]:
    """Generate a controlled host-side PGO + ThinLTO + BOLT plan with verified disjoint fixtures."""
    if not isinstance(compiler, str) or not compiler.strip():
        raise ValueError("compiler must be non-empty string")
    if not isinstance(profile_workload_id, str) or not profile_workload_id.strip():
        raise ValueError("profile_workload_id must be non-empty string")
    if not isinstance(validation_workload_id, str) or not validation_workload_id.strip():
        raise ValueError("validation_workload_id must be non-empty string")
    if profile_workload_id.strip() == validation_workload_id.strip():
        raise ValueError("profile_workload_id and validation_workload_id must be distinct (held-out validation required)")

    prof_set = {str(x).strip() for x in profile_fixtures if isinstance(x, str) and x.strip()}
    val_set = {str(x).strip() for x in validation_fixtures if isinstance(x, str) and x.strip()}
    if not prof_set or not val_set:
        raise ValueError("profile_fixtures and validation_fixtures must both be non-empty")
    overlap = sorted(prof_set & val_set)
    if overlap:
        raise ValueError(f"data leakage: profile_fixtures and validation_fixtures overlap on {overlap}")

    variants: list[dict[str, Any]] = [
        {"id": "baseline_release", "cmake_flags": ["-DCMAKE_BUILD_TYPE=Release"]},
        {
            "id": "pgo_only",
            "stage1_flags": ["-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_FLAGS=-fprofile-generate=pgo-prof"],
            "merge_cmd": ["llvm-profdata", "merge", "-output=pgo.profdata", "pgo-prof/"],
            "stage2_flags": ["-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_FLAGS=-fprofile-use=pgo.profdata"],
        },
    ]
    if enable_thinlto:
        variants.append({
            "id": "pgo_thinlto",
            "stage2_flags": [
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_CXX_FLAGS=-fprofile-use=pgo.profdata -flto=thin",
                "-DCMAKE_EXE_LINKER_FLAGS=-flto=thin",
            ],
        })
    if enable_bolt:
        bolt_id = "pgo_thinlto_bolt" if enable_thinlto else "pgo_bolt"
        bolt_stage2 = (
            ["-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_FLAGS=-fprofile-use=pgo.profdata -flto=thin"]
            if enable_thinlto
            else ["-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_FLAGS=-fprofile-use=pgo.profdata"]
        )
        variants.append({
            "id": bolt_id,
            "stage2_flags": bolt_stage2,
            "link_flags": ["-Wl,--emit-relocs"],
            "bolt_cmd": [
                "llvm-bolt", "build-pgo/bin/llama-server",
                "-o", "build-pgo/bin/llama-server.bolt",
                "-data=perf.fdata", "-reorder-blocks=ext-tsp", "-reorder-functions=hfsort+", "-split-functions",
            ],
        })
    return {
        "schema": PGO_SCHEMA,
        "compiler": compiler.strip(),
        "profile_workload_id": profile_workload_id.strip(),
        "validation_workload_id": validation_workload_id.strip(),
        "profile_fixtures": sorted(prof_set),
        "validation_fixtures": sorted(val_set),
        "tracked_counters": ["icache_misses", "branch_misses", "cpu_cycles_per_token", "gpu_idle_gap_us"],
        "variants": variants,
    }
