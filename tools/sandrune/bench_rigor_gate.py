#!/usr/bin/env python3
"""Fail-closed scientific-rigor gate for SandRunes release benchmark suites.

Validates a ``sandrunes.rigor_suite.v1`` release suite, or inspects a legacy /
scratch ledger and enumerates every violation deterministically. The gate passes
only when every throughput, continuity, and task-arena cell is a cold-launch
interleaved 3-arm comparison (``upstream_stock`` vs ``prior_release`` vs
``candidate``) whose stored statistics can be recomputed exactly from the raw
per-pair arrays.

Reused from ``bench_ledger_validate`` (no duplication): the exact doubled-rank
two-sided Wilcoxon signed-rank test, Holm-Bonferroni step-down adjustment, and
the privacy leak scan.

Violation codes (each fails closed with rc=1):

``MISSING_UPSTREAM_STOCK_ARM``
    a release cell lacks the ``upstream_stock`` arm (2-arm scratch design).
``MISSING_REQUIRED_ARM``
    ``candidate`` or ``prior_release`` is absent from a release cell.
``MIXED_BASELINE_SHAS``
    a baseline or candidate git SHA drifts across cells (``91be8fb9`` next to
    ``1212d814``), or an arm SHA is not 7..40 hex characters.
``NON_ISO_CONFIG``
    ``iso_config`` is not ``true`` or ``args_by_arm`` differ beyond the binary.
``UNDERPOWERED_PAIRS``
    ``n_pairs < 12``, truncated raw arrays, or ``n_tasks < 12``.
``NON_COLD_INTERLEAVED``
    ``cold_launch_r1`` is not ``true`` (``-r 1`` separate process per run) or the
    schedule is not ``ABCCBA`` (``ABBA`` only under ``--mode micro-ablation``).
``STAT_MISMATCH_OR_OVERCLAIM``
    stored ``p_wilcoxon`` / ``median_ratio`` / CI / ``p_holm`` disagree with the
    recomputed values (tolerance ``1e-4``), raw values are not finite ``> 0``,
    the bootstrap is under-resampled or off-seed, or ``comparisons`` is empty.
``STAT_OVERCLAIM``
    ``WIN`` / ``REGRESSION`` verdict with ``p_holm >= 0.05`` or a 95% CI that
    straddles ``1.0``, or a verdict that contradicts the ratio direction.
``IMPOSSIBLE_PIN_CEILING``
    ``pin_peak_pct`` outside ``(0, 100]``, ``stream_copy_roof_pct <= 0``,
    ``stream_copy_roof_gbs > pin_peak_gbs``, or stored percentages that disagree
    with ``100 * bw_gbs / peak`` by more than ``0.15`` points.
``MISSING_DUAL_ROOFLINE``
    a decode (``tg`` / task) cell lacks ``active_bytes_per_tok``,
    ``pin_peak_gbs``, ``stream_copy_roof_gbs``, ``pin_peak_pct``, or
    ``stream_copy_roof_pct`` for any arm, or ``median_tps`` cannot be derived.
``IMPRACTICAL_WEIGHT_QUANT``
    ``F16`` / ``BF16`` / ``F32`` / ``FP16`` / ``FP32`` weight quant without
    ``--allow-diagnostic-fp``.
``UNSTRATIFIED_CORRECTNESS_RESCUE``
    a ``baseline_passed == 0 -> candidate_passed > 0`` rescue is not tagged
    ``stratum == "correctness_rescue"`` or is pooled into the
    ``summary.iso_passing_speedup`` geomean.
``UNEXERCISED_CLAIMED_CHANGE``
    a ``claimed_changes[].required_tags`` set is not covered by any executed
    cell's ``exercised_tags`` (or ``claimed_changes`` is empty in release mode).
``MISSING_TASK_ARENA_CELLS``
    a PR or release suite contains zero ``kind == "task_arena"`` cells
    (pure ``llama-bench`` ``tok/s`` proxy suites cannot pass PR or release verification).
``CONFOUNDED_HOST``
    a PR or release cell lacks ``host_unconfounded: true`` or carries dirty /
    malformed per-run ``host_samples`` telemetry.
``COMPUTE_LATENCY_REGRESSION``
    a non-rescue task-arena cell shows a statistically significant
    ``prior_release`` regression in ``compute_s_per_solved_task``
    (``p_holm < 0.05`` and 95% CI lower bound ``> 1.0``).
``UNEXERCISED_GIT_DIFF_SURFACE``
    runtime files modified in ``prior_release..candidate`` (from ``touched_paths``
    or ``--git-repo``) map to a subsystem tag that zero executed cells exercise
    and no explicit ``waived_surfaces`` entry documents.
``TASK_ARENA_CONTRACT``
    a task-arena cell lacks ``usable_ctx_tokens >= 4096``, pass counts, or the
    ``sec_per_solved_task`` / ``compute_s_per_solved_task`` /
    ``solved_tasks_per_sec`` / ``tokens_per_solved_task`` endpoints.
``SCHEMA_MISMATCH``
    the document is not a ``sandrunes.rigor_suite.v1`` suite (legacy inspection).
``LEAK_DETECTED``
    privacy leak scan hit (home paths, private markers, tokens).

Statistics conventions
----------------------
* Wilcoxon diffs are ``log(cand_i / base_i)``; ``median_ratio = median(cand_i / base_i)``.
* 95% paired bootstrap CI: ``random.Random(20261227)``, ``2000`` resamples
  (``bootstrap_resamples`` may raise it, never lower it), pair ratios resampled
  with replacement, median ratio per resample, linear-interpolated 2.5 / 97.5
  percentiles.
* ``p_holm`` is Holm-Bonferroni across ALL primary hypotheses in the suite.
* Roofline bandwidth uses decimal GB, matching ``roofline_ceiling.py``:
  ``bw_gbs = active_bytes_per_tok / 1e9 * median_tps``.

Zero third-party dependencies (Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import random
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    from . import bench_ledger_validate as blv  # type: ignore[no-redef]
    from . import stat_bench as sb  # type: ignore[no-redef]
except ImportError:  # direct script or PYTHONPATH=tools/sandrune execution
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import bench_ledger_validate as blv  # type: ignore[no-redef]
    import stat_bench as sb  # type: ignore[no-redef]

SCHEMA = "sandrunes.rigor_suite.v1"
MODES = ("release", "pr", "micro-ablation")
ARMS = ("upstream_stock", "prior_release", "candidate")
BASELINE_ARMS = ("upstream_stock", "prior_release")
RELEASE_SCHEDULE = "ABCCBA"
ABLATION_SCHEDULE = "ABBA"
SCHEDULE_ARMS = {RELEASE_SCHEDULE: 3, ABLATION_SCHEDULE: 2}
MIN_PAIRS = 12
MIN_PAIRS_PR = 10
MIN_TASKS = 12
MIN_USABLE_CTX_TOKENS = 4096
ALPHA = blv.ALPHA
STAT_TOL = 1e-4
PCT_TOL = 0.15
BOOTSTRAP_SEED = 20261227
BOOTSTRAP_MIN_RESAMPLES = 2000
FULL_PRECISION_QUANTS = frozenset({"F16", "BF16", "F32", "FP16", "FP32"})
STRATA = ("iso_passing_speedup", "correctness_rescue")
RESCUE_STRATUM = "correctness_rescue"
SPEEDUP_STRATUM = "iso_passing_speedup"
TASK_ARENA_KIND = "task_arena"
TASK_EFFICIENCY_METRICS = (
    "sec_per_solved_task",
    "compute_s_per_solved_task",
    "solved_tasks_per_sec",
    "tokens_per_solved_task",
)
OVERCLAIM_VERDICTS = ("WIN", "REGRESSION")

GIT_DIFF_SURFACE_RULES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"^(common/speculative|src/models/dflash|tools/server/server-spec)"), "speculative", "speculative decoding / DFlash"),
    (re.compile(r"^src/llama-grammar"), "grammar_schema", "constrained grammar / VocabTrie / GramMaskCache"),
    (re.compile(r"^(src/llama-moe-cache|common/fit)"), "moe_cache_fit", "MoE host/VRAM cache and fitter"),
    (re.compile(r"^ggml/.*fitq2"), "fitq2", "FITQ 2.0 quantized decode"),
    (re.compile(r"^ggml/src/ggml-vulkan/"), "vulkan", "Vulkan backend"),
    (re.compile(r"^ggml/src/ggml-opencl/"), "opencl", "OpenCL backend"),
    (re.compile(r"^ggml/src/ggml-metal/"), "metal", "Metal backend"),
    (re.compile(r"^ggml/src/ggml-cuda/"), "cuda", "CUDA backend"),
    (re.compile(r"^ggml/src/ggml-cpu/arch/x86/"), "cpu_x86", "x86 AVX2/AVX-512 CPU kernels"),
    (re.compile(r"^ggml/src/ggml-cpu/arch/arm/"), "cpu_arm", "ARM64 NEON/I8MM CPU kernels"),
    (re.compile(r"^src/models/(llada|dream|rnd1)"), "dllm", "diffusion text dLLM"),
    (re.compile(r"^tools/mtmd/models/(music|yue2|drama3|snake-vae)"), "music_gen", "music generation"),
    (
        re.compile(
            r"^(src/models/(kokoro|qwen3tts|pockettts|zonos3|moshi)|"
            r"tools/mtmd/models/(parakeet|voxtral|chatterbox|fish-s2|voxcpm2|vibevoice|nemotron-omni|mimo-audio))"
        ),
        "audio_speech",
        "audio/speech/omni",
    ),
    (re.compile(r"^(mobile/android/|mobile/common/)"), "android_mobile", "Android/mobile ARM64 JNI, autotune, CLI, and APK runtime"),
    (re.compile(r"^(src/models/dory2|tests/test-dory2)"), "dory2_loop", "Dory 2.0 looped hybrid decoder and loop_draft"),
)
_DORY2_SHARED_FILES: tuple[str, ...] = (
    "src/llama-context.cpp",
    "src/llama-model.cpp",
    "include/llama.h",
    "common/speculative.cpp",
    "common/speculative.h",
    "tools/server/server-context.cpp",
)
_DORY2_SYM_RE = re.compile(r"dory2", re.I)
ROOFLINE_FIELDS = (
    "active_bytes_per_tok",
    "pin_peak_gbs",
    "stream_copy_roof_gbs",
    "pin_peak_pct",
    "stream_copy_roof_pct",
)
_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class _Report:
    """Ordered violation collector; one entry per (code, scope, message)."""

    def __init__(self) -> None:
        self.violations: list[dict[str, str]] = []

    def add(self, code: str, scope: str, message: str) -> None:
        self.violations.append({"code": code, "scope": scope, "message": message})

    @property
    def codes(self) -> list[str]:
        return sorted({v["code"] for v in self.violations})

    def errors(self) -> list[str]:
        return [f"{v['code']} [{v['scope']}]: {v['message']}" for v in self.violations]


@dataclass(frozen=True)
class _Hypothesis:
    """One recomputed primary hypothesis (candidate vs one baseline on one metric)."""

    label: str
    comparison: dict[str, Any]
    p_wilcoxon: float
    median_ratio: float
    ci_lo: float
    ci_hi: float
    family: str = "global"


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated percentile of an already sorted list (numpy ``linear``)."""
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _median_of_sorted(vals: list[float]) -> float:
    """Median of an already sorted list; identical to ``statistics.median``."""
    half = len(vals) >> 1
    return vals[half] if len(vals) & 1 else (vals[half - 1] + vals[half]) / 2.0


def paired_bootstrap_ci(
    base: list[float],
    cand: list[float],
    *,
    resamples: int = BOOTSTRAP_MIN_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Deterministic 95% paired bootstrap CI on ``median(cand / base)``.

    Pair ratios are resampled with replacement from ``random.Random(seed)``;
    each resample contributes one median ratio. The 2.5% and 97.5% percentiles
    of the sorted resample medians bound the interval.
    """
    n = len(base)
    if n == 0 or len(cand) != n:
        raise ValueError("paired bootstrap needs equally sized non-empty arrays")
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    ratios = [c / b for b, c in zip(base, cand)]
    rng = random.Random(seed)
    meds: list[float] = []
    for _ in range(resamples):
        meds.append(_median_of_sorted(sorted(rng.choices(ratios, k=n))))
    meds.sort()
    return _percentile(meds, 0.025), _percentile(meds, 0.975)


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _positive_int(val: Any) -> int | None:
    return val if _is_int(val) and val > 0 else None


def _is_sha(val: Any) -> bool:
    return isinstance(val, str) and _SHA_RE.fullmatch(val.strip().lower()) is not None


def _shas_match(sha_a: Any, sha_b: Any) -> bool:
    return _is_sha(sha_a) and _is_sha(sha_b) and len(
        _sha_groups([str(sha_a).strip().lower(), str(sha_b).strip().lower()])
    ) == 1


def _sha_groups(shas: list[str]) -> list[list[str]]:
    """Group SHAs so abbreviated and full forms of one commit share a group."""
    groups: list[list[str]] = []
    for sha in sorted(set(shas)):
        for grp in groups:
            if any(sha.startswith(g) or g.startswith(sha) for g in grp):
                grp.append(sha)
                break
        else:
            groups.append([sha])
    return groups


def _extract_cells(data: dict[str, Any]) -> list[Any]:
    """Cells of a rigor suite, or the row/comparison lists of a legacy ledger."""
    for key in ("cells", "rows", "comparisons", "receipts"):
        raw = data.get(key)
        if isinstance(raw, dict):
            return [
                {**entry, "cell_id": cid} if isinstance(entry, dict) and not entry.get("cell_id") else entry
                for cid, entry in raw.items()
            ]
        if isinstance(raw, list):
            return list(raw)
    return []


def _cell_id(cell: dict[str, Any], idx: int) -> str:
    return str(cell.get("cell_id") or cell.get("id") or f"cells[{idx}]")


def _comparisons(cell: dict[str, Any]) -> list[dict[str, Any]]:
    raw = cell.get("comparisons")
    return [c for c in raw if isinstance(c, dict)] if isinstance(raw, list) else []


def _is_decode_cell(cell: dict[str, Any]) -> bool:
    if str(cell.get("kind") or "") == TASK_ARENA_KIND:
        return True
    for key in ("task", "primary_metric", "metric"):
        if str(cell.get(key) or "").lower().startswith("tg"):
            return True
    return False


def _series(cell: dict[str, Any], arm: str, metric: str) -> list[Any] | None:
    pairs = cell.get("pairs")
    if not isinstance(pairs, dict):
        return None
    arm_pairs = pairs.get(arm)
    if not isinstance(arm_pairs, dict):
        return None
    arr = arm_pairs.get(metric)
    return arr if isinstance(arr, list) else None


def _tps_metric(cell: dict[str, Any]) -> str | None:
    """The single comparison metric carrying tokens/s, or None when absent/ambiguous."""
    names = {str(c.get("metric") or "") for c in _comparisons(cell) if "tps" in str(c.get("metric") or "").lower()}
    if len(names) == 1:
        return names.pop()
    if not names and cell.get("stratum") == RESCUE_STRATUM:
        cand_pairs = ((cell.get("pairs") or {}).get("candidate")) if isinstance(cell.get("pairs"), dict) else None
        if isinstance(cand_pairs, dict):
            fallback = {str(k) for k in cand_pairs if "tps" in str(k).lower()}
            if len(fallback) == 1:
                return fallback.pop()
    return None


def _speedup_pool(summary: Any) -> set[str]:
    if not isinstance(summary, dict):
        return set()
    pool = summary.get(SPEEDUP_STRATUM)
    ids: Any = pool.get("cell_ids", pool.get("cells")) if isinstance(pool, dict) else pool
    return {str(x) for x in ids} if isinstance(ids, list) else set()


def _iso_args(raw: Any) -> Any:
    """Normalize one arm's CLI args with the binary path removed."""
    if isinstance(raw, list):
        if not raw or not all(isinstance(tok, str) for tok in raw):
            return None
        return tuple(raw[1:])
    if isinstance(raw, dict):
        trimmed = {k: v for k, v in raw.items() if k not in ("binary", "binary_path")}
        return json.dumps(trimmed, sort_keys=True)
    return None


def _check_arms(cell: dict[str, Any], cid: str, rep: _Report, release: bool) -> list[str]:
    """Required-arm presence and SHA syntax; returns the arms with object entries."""
    arms_raw = cell.get("arms")
    if not isinstance(arms_raw, dict) or not arms_raw:
        code = "MISSING_UPSTREAM_STOCK_ARM" if release else "MISSING_REQUIRED_ARM"
        design = "release cells are 3-arm (upstream_stock, prior_release, candidate)" if release else "micro-ablation cells need candidate plus one baseline arm"
        rep.add(code, cid, f"arms: must be a non-empty object; {design}")
        return []
    found = [arm for arm in ARMS if arm in arms_raw]
    if release:
        for arm in ARMS:
            if arm not in found:
                code = "MISSING_UPSTREAM_STOCK_ARM" if arm == "upstream_stock" else "MISSING_REQUIRED_ARM"
                rep.add(code, cid, f"arms.{arm}: absent from release cell (found arms: {sorted(arms_raw)})")
    elif "candidate" not in found or not any(b in found for b in BASELINE_ARMS):
        rep.add("MISSING_REQUIRED_ARM", cid, "micro-ablation cells require candidate plus one baseline arm")
    present: list[str] = []
    arm_shas: list[tuple[str, str]] = []
    for arm in found:
        entry = arms_raw[arm]
        if not isinstance(entry, dict):
            rep.add("MISSING_REQUIRED_ARM", cid, f"arms.{arm}: must be an object with a sha")
            continue
        present.append(arm)
        raw_sha = entry.get("sha")
        if not _is_sha(raw_sha):
            rep.add("MIXED_BASELINE_SHAS", cid, f"arms.{arm}.sha: must be a 7..40-char hex git SHA, got {raw_sha!r}")
        else:
            arm_shas.append((arm, str(raw_sha).strip().lower()))
    for i in range(len(arm_shas)):
        arm_a, sha_a = arm_shas[i]
        for arm_b, sha_b in arm_shas[i + 1 :]:
            if len(_sha_groups([sha_a, sha_b])) == 1:
                rep.add("MIXED_BASELINE_SHAS", cid, f"arms.{arm_a}.sha and arms.{arm_b}.sha collide on the same commit ({sha_a})")
    return present


def _check_iso_config(cell: dict[str, Any], cid: str, arms: list[str], rep: _Report, *, plan_only: bool = False) -> None:
    if cell.get("iso_config") is not True:
        rep.add("NON_ISO_CONFIG", cid, f"iso_config must be true, got {cell.get('iso_config')!r}")
    for key in ("model_path", "quant", "kv_type", "backend"):
        val = cell.get(key)
        if not isinstance(val, str) or not val.strip():
            rep.add("NON_ISO_CONFIG", cid, f"{key}: must be a non-empty string shared by all arms")
    digest = cell.get("model_sha256")
    if not isinstance(digest, str) or _HEX64_RE.fullmatch(digest) is None:
        rep.add("NON_ISO_CONFIG", cid, "model_sha256: must be the 64-hex lowercase digest shared by all arms")
    ctx = cell.get("ctx") if cell.get("ctx") is not None else (cell.get("n_ctx") if plan_only else None)
    if not _is_int(ctx) or ctx <= 0:
        rep.add("NON_ISO_CONFIG", cid, f"ctx: must be a positive int context window, got {ctx!r}")
    flags = cell.get("cli_flags")
    if not isinstance(flags, list) or not all(isinstance(f, str) for f in flags):
        rep.add("NON_ISO_CONFIG", cid, "cli_flags: must be a list of strings identical across arms")
    args_by_arm = cell.get("args_by_arm")
    if args_by_arm is None:
        return
    if not isinstance(args_by_arm, dict):
        rep.add("NON_ISO_CONFIG", cid, "args_by_arm: must be an object mapping arm -> args")
        return
    normalized: dict[str, Any] = {}
    for arm, raw in args_by_arm.items():
        norm = _iso_args(raw)
        if norm is None:
            rep.add("NON_ISO_CONFIG", cid, f"args_by_arm.{arm}: must be a token list (binary first) or an object with 'binary'")
        else:
            normalized[str(arm)] = norm
    values = list(normalized.values())
    if len(values) >= 2 and any(v != values[0] for v in values[1:]):
        rep.add("NON_ISO_CONFIG", cid, f"args_by_arm: arms differ beyond binary path: {json.dumps(normalized, sort_keys=True)}")
    for arm in arms:
        if arm not in args_by_arm:
            rep.add("NON_ISO_CONFIG", cid, f"args_by_arm.{arm}: missing for an executed arm")


def _check_design(cell: dict[str, Any], cid: str, rep: _Report, mode: str, *, plan_only: bool = False) -> None:
    min_pairs = MIN_PAIRS_PR if mode == "pr" else MIN_PAIRS
    raw_pairs = cell.get("n_pairs")
    if raw_pairs is None and plan_only:
        raw_pairs = cell.get("planned_pairs")
    if _positive_int(raw_pairs) is None or int(raw_pairs) < min_pairs:
        field_name = "n_pairs/planned_pairs" if plan_only else "n_pairs"
        rep.add("UNDERPOWERED_PAIRS", cid, f"{field_name} must be an int >= {min_pairs}, got {raw_pairs!r}")
    if cell.get("cold_launch_r1") is not True:
        rep.add("NON_COLD_INTERLEAVED", cid, f"cold_launch_r1 must be true (-r 1 separate process per run), got {cell.get('cold_launch_r1')!r}")
    schedule = str(cell.get("schedule") or "")
    allowed = (RELEASE_SCHEDULE,) if mode in ("release", "pr") else (RELEASE_SCHEDULE, ABLATION_SCHEDULE)
    if schedule not in allowed:
        rep.add("NON_COLD_INTERLEAVED", cid, f"schedule must be {' or '.join(allowed)} in --mode {mode}, got {schedule!r}")
        return
    arms_raw = cell.get("arms")
    n_arms = sum(1 for arm in ARMS if isinstance(arms_raw, dict) and arm in arms_raw)
    if SCHEDULE_ARMS[schedule] != n_arms:
        rep.add("NON_COLD_INTERLEAVED", cid, f"schedule {schedule} interleaves {SCHEDULE_ARMS[schedule]} arms, cell carries {n_arms}")


def _check_quant(cell: dict[str, Any], cid: str, rep: _Report, allow_diagnostic_fp: bool) -> None:
    quant = str(cell.get("quant") or "").strip().upper()
    if quant in FULL_PRECISION_QUANTS and not allow_diagnostic_fp:
        rep.add("IMPRACTICAL_WEIGHT_QUANT", cid, f"weight quant {quant} exceeds Q8_0; --allow-diagnostic-fp is for diagnostic runs only")


def validate_raw_task_observations(cell: dict[str, Any], *, require_present: bool) -> list[tuple[str, str]]:
    """Recompute task pass counts and per-pair metrics from individual attempt logs."""
    raw = cell.get("raw_task_observations")
    if raw is None:
        return [("TASK_ARENA_CONTRACT", "raw_task_observations: missing per-attempt task observations")] if require_present else []
    if not isinstance(raw, list) or not raw:
        return [("TASK_ARENA_CONTRACT", "raw_task_observations: must be a non-empty list")]
    n_pairs = _positive_int(cell.get("n_pairs"))
    n_tasks = _positive_int(cell.get("n_tasks"))
    if n_pairs is None or n_tasks is None:
        return [("TASK_ARENA_CONTRACT", f"raw_task_observations: require positive n_pairs and n_tasks, got {cell.get('n_pairs')!r}/{cell.get('n_tasks')!r}")]
    raw_qd = cell.get("quality_delta", False)
    if not isinstance(raw_qd, bool):
        return [("TASK_ARENA_CONTRACT", f"quality_delta must be a bool, got {raw_qd!r}")]
    has_task_id = any(isinstance(rec, dict) and isinstance(rec.get("task_id"), str) and rec.get("task_id", "").strip() for rec in raw)
    if not has_task_id and n_pairs != n_tasks:
        return [("TASK_ARENA_CONTRACT", f"raw_task_observations: decoupling n_pairs ({n_pairs}) from n_tasks ({n_tasks}) requires task_id on each record")]
    arms_raw = cell.get("arms")
    expected_arms = (
        list(ARMS)
        if require_present
        else ([arm for arm in ARMS if isinstance(arms_raw, dict) and arm in arms_raw] or list(ARMS))
    )
    errors: list[tuple[str, str]] = []
    buckets: dict[tuple[str, int], list[dict[str, Any]]] = {(arm, p): [] for arm in expected_arms for p in range(n_pairs)}
    by_task: dict[tuple[str, str], list[dict[str, Any]]] = {}
    task_ids_by_arm: dict[str, set[str]] = {arm: set() for arm in expected_arms}
    sha_by_key: dict[tuple[str, int, str], list[str]] = {}
    for idx, rec in enumerate(raw):
        if not isinstance(rec, dict):
            errors.append(("TASK_ARENA_CONTRACT", f"raw_task_observations[{idx}]: must be an object"))
            continue
        arm = rec.get("arm")
        pair = rec.get("pair")
        ok = rec.get("ok")
        wall_s = rec.get("wall_s")
        out_tokens = rec.get("out_tokens")
        gen_tps = rec.get("gen_tps")
        if arm not in expected_arms:
            errors.append(("TASK_ARENA_CONTRACT", f"raw_task_observations[{idx}].arm: unexpected arm {arm!r}"))
            continue
        if not _is_int(pair) or pair < 0 or pair >= n_pairs:
            errors.append(("TASK_ARENA_CONTRACT", f"raw_task_observations[{idx}].pair: expected int in [0, {n_pairs}), got {pair!r}"))
            continue
        if not isinstance(ok, bool):
            errors.append(("TASK_ARENA_CONTRACT", f"raw_task_observations[{idx}].ok: must be a bool, got {ok!r}"))
            continue
        if not _is_finite_num(wall_s) or float(wall_s) <= 0.0:
            errors.append(("TASK_ARENA_CONTRACT", f"raw_task_observations[{idx}].wall_s: must be finite > 0, got {wall_s!r}"))
            continue
        if "load_s" in rec and (not _is_finite_num(rec.get("load_s")) or float(rec["load_s"]) < 0.0):
            errors.append(("TASK_ARENA_CONTRACT", f"raw_task_observations[{idx}].load_s: must be finite >= 0, got {rec.get('load_s')!r}"))
            continue
        if "compute_s" in rec:
            cs = rec.get("compute_s")
            if not _is_finite_num(cs) or float(cs) <= 0.0:
                errors.append(("TASK_ARENA_CONTRACT", f"raw_task_observations[{idx}].compute_s: must be finite > 0, got {cs!r}"))
                continue
            if float(wall_s) + 1e-6 < float(cs):
                errors.append(("TASK_ARENA_CONTRACT", f"raw_task_observations[{idx}]: wall_s ({wall_s}) < compute_s ({cs})"))
                continue
        if not _is_int(out_tokens) or out_tokens <= 0:
            errors.append(("TASK_ARENA_CONTRACT", f"raw_task_observations[{idx}].out_tokens: must be int > 0, got {out_tokens!r}"))
            continue
        allow_zero_tps = raw_qd is True and ok is False
        if not _is_finite_num(gen_tps) or (float(gen_tps) < 0.0 if allow_zero_tps else float(gen_tps) <= 0.0):
            errors.append(("TASK_ARENA_CONTRACT", f"raw_task_observations[{idx}].gen_tps: must be finite {'>= 0' if allow_zero_tps else '> 0'}, got {gen_tps!r}"))
            continue
        tid = ""
        if has_task_id:
            raw_tid = rec.get("task_id")
            if not isinstance(raw_tid, str) or not raw_tid.strip():
                errors.append(("TASK_ARENA_CONTRACT", f"raw_task_observations[{idx}].task_id: must be a non-empty string"))
                continue
            tid = raw_tid.strip()
            task_ids_by_arm[arm].add(tid)
            by_task.setdefault((arm, tid), []).append(rec)
        if isinstance(rec.get("output_sha256"), str) and rec["output_sha256"].strip():
            osha = rec["output_sha256"].strip().lower()
            if _HEX64_RE.fullmatch(osha) is None:
                errors.append(("TASK_ARENA_CONTRACT", f"raw_task_observations[{idx}].output_sha256: must be 64-hex lowercase"))
                continue
            sha_by_key.setdefault((arm, int(pair), tid), []).append(osha)
        buckets[(arm, pair)].append(rec)
    if errors:
        return errors

    for arm in expected_arms:
        for p in range(n_pairs):
            cnt = len(buckets[(arm, p)])
            if has_task_id:
                if cnt < 2 or cnt % 2 != 0:
                    errors.append(("TASK_ARENA_CONTRACT", f"raw_task_observations: expected even >= 2 attempts for ({arm}, pair={p}), got {cnt}"))
            elif cnt != 2:
                errors.append(("TASK_ARENA_CONTRACT", f"raw_task_observations: expected 2 attempts for ({arm}, pair={p}), got {cnt}"))
        if has_task_id and len(task_ids_by_arm[arm]) != n_tasks:
            errors.append(("TASK_ARENA_CONTRACT", f"raw_task_observations: arm {arm} covered {len(task_ids_by_arm[arm])} unique task_id(s), expected {n_tasks}"))
    if has_task_id and not errors:
        for p in range(n_pairs):
            counts = [Counter(str(rec["task_id"]).strip() for rec in buckets[(arm, p)]) for arm in expected_arms]
            if any(c != counts[0] for c in counts) or any(n != 2 for n in counts[0].values()):
                errors.append(("TASK_ARENA_CONTRACT", f"pair={p} requires the same tasks twice per arm"))
    if errors:
        return errors

    if raw_qd is False:
        if require_present or has_task_id or bool(sha_by_key):
            for arm in expected_arms:
                if arm not in ("prior_release", "candidate"):
                    continue
                for p in range(n_pairs):
                    for rec in buckets[(arm, p)]:
                        osha = rec.get("output_sha256")
                        if not isinstance(osha, str) or _HEX64_RE.fullmatch(osha.strip().lower()) is None:
                            errors.append(("TASK_ARENA_CONTRACT", f"lossless quality_delta=false arena run ({arm}, pair={p}, task_id={rec.get('task_id')!r}) requires 64-hex output_sha256"))
                            break
        all_keys = {k[1:] for k in sha_by_key if k[0] in ("prior_release", "candidate")}
        for pair_k, tid_k in sorted(all_keys):
            p_shas = sha_by_key.get(("prior_release", pair_k, tid_k), [])
            c_shas = sha_by_key.get(("candidate", pair_k, tid_k), [])
            if not p_shas or not c_shas or len(set(p_shas + c_shas)) != 1:
                label = f"pair={pair_k}" + (f", task_id={tid_k}" if tid_k else "")
                errors.append(("TASK_ARENA_CONTRACT", f"lossless quality_delta=false greedy output_sha256 mismatch at {label}"))
    else:
        kld = cell.get("kld_delta")
        if kld is not None and (not _is_finite_num(kld) or float(kld) > 0.0):
            errors.append(("TASK_ARENA_CONTRACT", f"quality_delta=true kld_delta must be <= 0.0 (non-regression), got {kld!r}"))
        top_p = cell.get("top_p_agreement")
        if top_p is not None and (not _is_finite_num(top_p) or not (0.0 <= float(top_p) <= 1.0)):
            errors.append(("TASK_ARENA_CONTRACT", f"quality_delta=true top_p_agreement must be in [0, 1], got {top_p!r}"))
        if require_present or has_task_id:
            b_pass = cell.get("baseline_passed")
            c_pass = cell.get("candidate_passed")
            has_pass_gain = _is_int(b_pass) and _is_int(c_pass) and c_pass > b_pass
            if not has_pass_gain and kld is None and top_p is None:
                errors.append((
                    "TASK_ARENA_CONTRACT",
                    "quality_delta=true requires candidate_passed > baseline_passed or recorded kld_delta/top_p_agreement",
                ))
    if errors:
        return errors

    if has_task_id:
        passed = {
            arm: sum(1 for tid in task_ids_by_arm[arm] if all(r["ok"] for r in by_task[(arm, tid)]))
            for arm in expected_arms
        }
    else:
        passed = {
            arm: sum(1 for p in range(n_pairs) if all(r["ok"] for r in buckets[(arm, p)]))
            for arm in expected_arms
        }
    if "prior_release" in passed and (not _is_int(cell.get("baseline_passed")) or cell.get("baseline_passed") != passed["prior_release"]):
        errors.append(("TASK_ARENA_CONTRACT", f"baseline_passed {cell.get('baseline_passed')!r} != recomputed {passed['prior_release']}"))
    if "candidate" in passed and (not _is_int(cell.get("candidate_passed")) or cell.get("candidate_passed") != passed["candidate"]):
        errors.append(("TASK_ARENA_CONTRACT", f"candidate_passed {cell.get('candidate_passed')!r} != recomputed {passed['candidate']}"))

    pairs_obj = cell.get("pairs") if isinstance(cell.get("pairs"), dict) else {}
    for arm in expected_arms:
        arm_pairs = pairs_obj.get(arm)
        if not isinstance(arm_pairs, dict):
            continue
        tg_arr = arm_pairs.get("tg_tps")
        present_eff = [m for m in TASK_EFFICIENCY_METRICS if isinstance(arm_pairs.get(m), list) and len(arm_pairs[m]) == n_pairs]
        for p in range(n_pairs):
            runs = buckets[(arm, p)]
            if isinstance(tg_arr, list) and len(tg_arr) == n_pairs:
                exp_tps = statistics.median(float(r["gen_tps"]) for r in runs)
                stored = tg_arr[p]
                if not _is_finite_num(stored) or abs(float(stored) - exp_tps) > STAT_TOL * max(1.0, abs(exp_tps)):
                    errors.append(("STAT_MISMATCH_OR_OVERCLAIM", f"pairs.{arm}.tg_tps[{p}]: stored {stored!r} != recomputed {exp_tps:.6f}"))
            if not present_eff:
                continue
            solved = [r for r in runs if r["ok"]]
            if not solved:
                errors.append(("STAT_MISMATCH_OR_OVERCLAIM", f"pairs.{arm}: zero solved attempts in pair {p} cannot support task-efficiency metrics"))
                continue
            exp_sec = sum(float(r["wall_s"]) for r in runs) / len(solved)
            expected_map: dict[str, float] = {
                "sec_per_solved_task": exp_sec,
                "solved_tasks_per_sec": 1.0 / exp_sec,
                "tokens_per_solved_task": sum(int(r["out_tokens"]) for r in runs) / len(solved),
            }
            if "compute_s_per_solved_task" in present_eff:
                bad_cs = False
                for r in runs:
                    cs = r.get("compute_s")
                    if not _is_finite_num(cs) or float(cs) <= 0.0 or float(cs) > float(r["wall_s"]) + 1e-6:
                        errors.append(("TASK_ARENA_CONTRACT", f"pairs.{arm}.compute_s_per_solved_task[{p}]: missing or invalid per-attempt compute_s ({cs!r})"))
                        bad_cs = True
                        break
                if bad_cs:
                    continue
                expected_map["compute_s_per_solved_task"] = sum(float(r["compute_s"]) for r in runs) / len(solved)
            for metric in present_eff:
                stored = arm_pairs[metric][p]
                exp = expected_map[metric]
                if not _is_finite_num(stored) or abs(float(stored) - exp) > STAT_TOL * max(1.0, abs(exp)):
                    errors.append(("STAT_MISMATCH_OR_OVERCLAIM", f"pairs.{arm}.{metric}[{p}]: stored {stored!r} != recomputed {exp:.6f}"))
    return errors


def validate_raw_throughput_observations(cell: dict[str, Any], *, require_present: bool) -> list[tuple[str, str]]:
    """Recompute per-pair throughput medians from individual llama-bench observations."""
    raw = cell.get("raw_pair_observations")
    if raw is None:
        return [("STAT_MISMATCH_OR_OVERCLAIM", "raw_pair_observations: missing per-run throughput observations")] if require_present else []
    if not isinstance(raw, list) or not raw:
        return [("STAT_MISMATCH_OR_OVERCLAIM", "raw_pair_observations: must be a non-empty list")]
    has_rows = any(isinstance(obs, dict) and "rows" in obs for obs in raw)
    if not require_present and not has_rows:
        return []
    n_pairs = _positive_int(cell.get("n_pairs"))
    if n_pairs is None:
        return [("STAT_MISMATCH_OR_OVERCLAIM", f"raw_pair_observations: invalid n_pairs {cell.get('n_pairs')!r}")]
    arms_raw = cell.get("arms") if isinstance(cell.get("arms"), dict) else {}
    expected_arms = (
        list(ARMS)
        if require_present
        else ([arm for arm in ARMS if arm in arms_raw] or list(ARMS))
    )
    errors: list[tuple[str, str]] = []
    buckets: dict[tuple[str, int], list[dict[str, Any]]] = {(arm, p): [] for arm in expected_arms for p in range(n_pairs)}
    for idx, obs in enumerate(raw):
        if not isinstance(obs, dict):
            errors.append(("STAT_MISMATCH_OR_OVERCLAIM", f"raw_pair_observations[{idx}]: must be an object"))
            continue
        arm = obs.get("arm")
        pair = obs.get("pair")
        rows = obs.get("rows")
        if arm not in expected_arms:
            errors.append(("STAT_MISMATCH_OR_OVERCLAIM", f"raw_pair_observations[{idx}].arm: unexpected arm {arm!r}"))
            continue
        if not _is_int(pair) or pair < 0 or pair >= n_pairs:
            errors.append(("STAT_MISMATCH_OR_OVERCLAIM", f"raw_pair_observations[{idx}].pair: expected int in [0, {n_pairs}), got {pair!r}"))
            continue
        if not isinstance(rows, list) or not rows:
            errors.append(("STAT_MISMATCH_OR_OVERCLAIM", f"raw_pair_observations[{idx}].rows: must be a non-empty list"))
            continue
        bad_row = False
        for ridx, row in enumerate(rows):
            if not isinstance(row, dict) or not _is_finite_num(row.get("avg_ts")) or float(row["avg_ts"]) <= 0.0:
                errors.append(("STAT_MISMATCH_OR_OVERCLAIM", f"raw_pair_observations[{idx}].rows[{ridx}].avg_ts: must be finite > 0"))
                bad_row = True
        if bad_row:
            continue
        if "build_commit" in obs:
            obs_sha = obs.get("build_commit")
            arm_sha = arms_raw[arm].get("sha") if isinstance(arms_raw.get(arm), dict) else None
            if not _is_sha(obs_sha) or (_is_sha(arm_sha) and not _shas_match(obs_sha, arm_sha)):
                errors.append(("MIXED_BASELINE_SHAS", f"raw_pair_observations[{idx}].build_commit: {obs_sha!r} does not match arms.{arm}.sha {arm_sha!r}"))
                continue
        buckets[(arm, pair)].append(obs)
    if errors:
        return errors

    for arm in expected_arms:
        for p in range(n_pairs):
            if len(buckets[(arm, p)]) != 2:
                errors.append(("STAT_MISMATCH_OR_OVERCLAIM", f"raw_pair_observations: expected 2 runs for ({arm}, pair={p}), got {len(buckets[(arm, p)])}"))
    if errors:
        return errors

    pairs_obj = cell.get("pairs") if isinstance(cell.get("pairs"), dict) else {}
    for arm in expected_arms:
        arm_pairs = pairs_obj.get(arm)
        if not isinstance(arm_pairs, dict):
            continue
        for metric, arr in arm_pairs.items():
            if not isinstance(arr, list) or len(arr) != n_pairs:
                continue
            for p in range(n_pairs):
                vals = [float(row["avg_ts"]) for obs in buckets[(arm, p)] for row in obs["rows"]]
                exp = statistics.median(vals)
                stored = arr[p]
                if not _is_finite_num(stored) or abs(float(stored) - exp) > STAT_TOL * max(1.0, abs(exp)):
                    errors.append(("STAT_MISMATCH_OR_OVERCLAIM", f"pairs.{arm}.{metric}[{p}]: stored {stored!r} != recomputed {exp:.6f}"))
    return errors


def _check_host_samples(raw: Any, field_name: str, cid: str, rep: _Report) -> None:
    if not isinstance(raw, list):
        return
    for idx, rec in enumerate(raw):
        if not isinstance(rec, dict) or "host_samples" not in rec:
            continue
        samples = rec.get("host_samples")
        if not isinstance(samples, list) or not samples:
            rep.add("CONFOUNDED_HOST", cid, f"{field_name}[{idx}].host_samples: must be a non-empty list")
            continue
        for sidx, sample in enumerate(samples):
            if not isinstance(sample, dict):
                rep.add("CONFOUNDED_HOST", cid, f"{field_name}[{idx}].host_samples[{sidx}]: must be an object")
                continue
            if sample.get("clean") is not True:
                rep.add("CONFOUNDED_HOST", cid, f"{field_name}[{idx}].host_samples[{sidx}].clean: expected true, got {sample.get('clean')!r}")
            if sample.get("ac_online") is False:
                rep.add("CONFOUNDED_HOST", cid, f"{field_name}[{idx}].host_samples[{sidx}].ac_online: host running on battery")
            lr = sample.get("load_ratio")
            if lr is not None and (not _is_finite_num(lr) or float(lr) < 0.0 or float(lr) > 1.5):
                rep.add("CONFOUNDED_HOST", cid, f"{field_name}[{idx}].host_samples[{sidx}].load_ratio: expected in [0, 1.5], got {lr!r}")


def _check_pr_arena(cell: dict[str, Any], cid: str, rep: _Report) -> None:
    arena_path = Path(__file__).resolve().parents[2] / "docs/sandrune/evals/sandrunes_arena_v1.json"
    try:
        content = arena_path.read_bytes()
        arena = json.loads(content)
        task_ids = {str(task["id"]).strip() for task in arena["tasks"]}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        rep.add("TASK_ARENA_CONTRACT", cid, f"cannot read frozen arena: {exc}")
        return
    expected_sha = hashlib.sha256(content).hexdigest()
    if cell.get("task_suite_sha256") != expected_sha:
        rep.add("TASK_ARENA_CONTRACT", cid, "task_suite_sha256 must match the frozen arena")
    raw = cell.get("raw_task_observations")
    if not isinstance(raw, list) or not raw:
        rep.add("TASK_ARENA_CONTRACT", cid, "missing raw_task_observations for PR")
        return
    for idx, rec in enumerate(raw):
        tid = rec.get("task_id") if isinstance(rec, dict) else None
        if not isinstance(tid, str) or tid.strip() not in task_ids:
            rep.add("TASK_ARENA_CONTRACT", cid, f"raw_task_observations[{idx}].task_id {tid!r} is not in the frozen arena")


def _check_task_arena(cell: dict[str, Any], cid: str, rep: _Report, *, plan_only: bool = False) -> bool:
    """Task-arena contract; returns True when the cell is a 0 -> N pass rescue."""
    n_tasks = cell.get("n_tasks")
    if not _is_int(n_tasks):
        rep.add("TASK_ARENA_CONTRACT", cid, f"n_tasks: must be an int, got {n_tasks!r}")
    elif n_tasks < MIN_TASKS:
        rep.add("UNDERPOWERED_PAIRS", cid, f"n_tasks must be >= {MIN_TASKS}, got {n_tasks}")
    usable = cell.get("usable_ctx_tokens")
    if not _is_int(usable) or usable < MIN_USABLE_CTX_TOKENS:
        rep.add("TASK_ARENA_CONTRACT", cid, f"usable_ctx_tokens: must be an int >= {MIN_USABLE_CTX_TOKENS}, got {usable!r}")
    if plan_only:
        metrics = {str(c.get("metric") or "") for c in _comparisons(cell)}
        for key in ("metrics", "planned_metrics"):
            raw = cell.get(key)
            if isinstance(raw, list):
                metrics.update(str(m) for m in raw if isinstance(m, str) and m.strip())
        for metric in TASK_EFFICIENCY_METRICS:
            if metric not in metrics:
                rep.add("TASK_ARENA_CONTRACT", cid, f"metrics/planned_metrics: missing primary task-efficiency endpoint {metric!r}")
        return False
    passed: dict[str, int] = {}
    for key in ("baseline_passed", "candidate_passed"):
        val = cell.get(key)
        if not _is_int(val) or val < 0 or (_is_int(n_tasks) and val > n_tasks):
            rep.add("TASK_ARENA_CONTRACT", cid, f"{key}: must be an int in [0, n_tasks], got {val!r}")
        else:
            passed[key] = val
    rescue = passed.get("baseline_passed") == 0 and passed.get("candidate_passed", 0) > 0
    if not (rescue and cell.get("stratum") == RESCUE_STRATUM):
        metrics = {str(c.get("metric") or "") for c in _comparisons(cell)}
        for metric in TASK_EFFICIENCY_METRICS:
            if metric not in metrics:
                rep.add("TASK_ARENA_CONTRACT", cid, f"comparisons: missing primary task-efficiency endpoint {metric!r}")
    for code, msg in validate_raw_task_observations(cell, require_present=False):
        rep.add(code, cid, msg)
    return rescue


def _check_stratum(cell: dict[str, Any], cid: str, rescue: bool, summary: Any, rep: _Report) -> None:
    stratum = cell.get("stratum", SPEEDUP_STRATUM)
    if stratum not in STRATA:
        rep.add("TASK_ARENA_CONTRACT", cid, f"stratum: must be one of {STRATA}, got {stratum!r}")
        return
    if rescue:
        if stratum != RESCUE_STRATUM:
            rep.add(
                "UNSTRATIFIED_CORRECTNESS_RESCUE",
                cid,
                f"baseline_passed=0 -> candidate_passed>0 rescue must set stratum='{RESCUE_STRATUM}', got {stratum!r}",
            )
        if cid in _speedup_pool(summary):
            rep.add("UNSTRATIFIED_CORRECTNESS_RESCUE", cid, f"correctness rescue cell must not be pooled into summary.{SPEEDUP_STRATUM}")
    elif stratum == RESCUE_STRATUM:
        rep.add("UNSTRATIFIED_CORRECTNESS_RESCUE", cid, f"stratum='{RESCUE_STRATUM}' but the baseline solved tasks (not a rescue)")


def _require_close(stored: Any, exact: float, name: str, label: str, rep: _Report) -> None:
    if not _is_finite_num(stored):
        rep.add("STAT_MISMATCH_OR_OVERCLAIM", label, f"{name}: missing or non-numeric, recomputed {exact:.6f}")
    elif abs(float(stored) - exact) > STAT_TOL:
        rep.add("STAT_MISMATCH_OR_OVERCLAIM", label, f"{name}: stored {stored!r} != recomputed {exact:.6f} (tol {STAT_TOL})")


def _check_stats(
    cell: dict[str, Any],
    cid: str,
    arms: list[str],
    rep: _Report,
    hyps: list[_Hypothesis],
    *,
    waive_comparisons: bool,
    require_both_baselines: bool = False,
    stratify_holm: bool = False,
) -> None:
    n_pairs = _positive_int(cell.get("n_pairs"))
    comparisons = cell.get("comparisons")
    if not isinstance(comparisons, list) or not comparisons:
        if not waive_comparisons:
            rep.add("STAT_MISMATCH_OR_OVERCLAIM", cid, "comparisons: must be a non-empty list of primary hypotheses")
        return
    resamples = cell.get("bootstrap_resamples", BOOTSTRAP_MIN_RESAMPLES)
    if not _is_int(resamples) or resamples < BOOTSTRAP_MIN_RESAMPLES:
        rep.add("STAT_MISMATCH_OR_OVERCLAIM", cid, f"bootstrap_resamples: must be an int >= {BOOTSTRAP_MIN_RESAMPLES}, got {resamples!r}")
        resamples = BOOTSTRAP_MIN_RESAMPLES
    seed = cell.get("bootstrap_seed", BOOTSTRAP_SEED)
    if seed != BOOTSTRAP_SEED:
        rep.add("STAT_MISMATCH_OR_OVERCLAIM", cid, f"bootstrap_seed: must be {BOOTSTRAP_SEED}, got {seed!r}")
        seed = BOOTSTRAP_SEED
    if n_pairs is None:
        return
    seen_baselines_by_metric: dict[str, set[str]] = {}
    for cidx, comp in enumerate(comparisons):
        label = f"{cid}#c{cidx}"
        if not isinstance(comp, dict):
            rep.add("SCHEMA_MISMATCH", label, "comparison must be an object")
            continue
        metric = str(comp.get("metric") or "")
        baseline_arm = str(comp.get("baseline_arm") or "")
        if not metric or baseline_arm not in BASELINE_ARMS:
            rep.add("SCHEMA_MISMATCH", label, f"comparison needs metric and baseline_arm in {BASELINE_ARMS}, got {metric!r}/{baseline_arm!r}")
            continue
        seen_baselines_by_metric.setdefault(metric, set()).add(baseline_arm)
        label = f"{label} ({metric} vs {baseline_arm})"
        if baseline_arm not in arms or "candidate" not in arms:
            continue
        base = _series(cell, baseline_arm, metric)
        cand = _series(cell, "candidate", metric)
        valid = True
        for arm_name, arr in ((baseline_arm, base), ("candidate", cand)):
            if arr is None:
                rep.add("UNDERPOWERED_PAIRS", label, f"pairs.{arm_name}.{metric}: missing raw per-pair array")
                valid = False
            elif len(arr) != n_pairs:
                rep.add("UNDERPOWERED_PAIRS", label, f"pairs.{arm_name}.{metric}: len {len(arr)} != n_pairs {n_pairs}")
                valid = False
            elif not all(_is_finite_num(x) and float(x) > 0.0 for x in arr):
                rep.add("STAT_MISMATCH_OR_OVERCLAIM", label, f"pairs.{arm_name}.{metric}: every value must be finite and > 0")
                valid = False
        if not valid:
            continue
        fb = [float(x) for x in base]
        fc = [float(x) for x in cand]
        ratios = [c / b for b, c in zip(fb, fc)]
        try:
            _, p_wil = sb.wilcoxon_signed_rank_diffs_exact([math.log(r) for r in ratios])
        except ValueError as exc:
            rep.add("STAT_MISMATCH_OR_OVERCLAIM", label, f"Wilcoxon unavailable for {len(ratios)} pairs: {exc}")
            continue
        median_ratio = statistics.median(ratios)
        ci_lo, ci_hi = paired_bootstrap_ci(fb, fc, resamples=int(resamples), seed=int(seed))
        _require_close(comp.get("p_wilcoxon"), p_wil, "p_wilcoxon", label, rep)
        _require_close(comp.get("median_ratio"), median_ratio, "median_ratio", label, rep)
        _require_close(comp.get("ci_lo"), ci_lo, "ci_lo", label, rep)
        _require_close(comp.get("ci_hi"), ci_hi, "ci_hi", label, rep)
        explicit_fam = str(cell.get("holm_family") or "").strip()
        if explicit_fam:
            family = explicit_fam
        elif stratify_holm:
            family = f"{cell.get('platform') or 'unknown'}:{baseline_arm}"
        else:
            family = "global"
        hyps.append(_Hypothesis(label, comp, p_wil, median_ratio, ci_lo, ci_hi, family=family))
    if require_both_baselines and not waive_comparisons:
        for metric, seen in sorted(seen_baselines_by_metric.items()):
            missing = sorted(set(BASELINE_ARMS) - seen)
            if missing:
                rep.add("STAT_MISMATCH_OR_OVERCLAIM", cid, f"comparisons for {metric}: missing baseline_arm {', '.join(missing)}")


def _check_holm(hyps: list[_Hypothesis], rep: _Report, planned_m: int | dict[str, int] | None) -> None:
    if not hyps:
        return
    families: dict[str, list[_Hypothesis]] = {}
    for hyp in hyps:
        families.setdefault(hyp.family, []).append(hyp)
    for fam_name, fam_hyps in families.items():
        fam_m: int | None = None
        if isinstance(planned_m, dict):
            if fam_name not in planned_m or _positive_int(planned_m.get(fam_name)) is None:
                rep.add("STAT_MISMATCH_OR_OVERCLAIM", fam_name, f"planned_holm_family_m missing positive entry for family {fam_name!r}")
                continue
            fam_m = int(planned_m[fam_name])
            if fam_m < len(fam_hyps):
                rep.add("STAT_MISMATCH_OR_OVERCLAIM", fam_name, f"planned_holm_family_m[{fam_name!r}]={fam_m} < executed hypotheses {len(fam_hyps)}")
                continue
        elif len(families) == 1:
            fam_m = _positive_int(planned_m)
        elif _positive_int(planned_m) is not None:
            fam_m = max(len(fam_hyps), int(planned_m))
        adjusted = blv.holm_bonferroni([h.p_wilcoxon for h in fam_hyps], family_m=fam_m)
        for hyp, p_holm in zip(fam_hyps, adjusted):
            comp = hyp.comparison
            _require_close(comp.get("p_holm"), p_holm, "p_holm", hyp.label, rep)
            verdict = str(comp.get("verdict") or "")
            if verdict not in OVERCLAIM_VERDICTS:
                continue
            higher_is_better = comp.get("higher_is_better", True) is not False
            better = hyp.median_ratio > 1.0 if higher_is_better else hyp.median_ratio < 1.0
            problems: list[str] = []
            if p_holm >= ALPHA:
                problems.append(f"p_holm={p_holm:.6g} >= {ALPHA}")
            if hyp.ci_lo <= 1.0 <= hyp.ci_hi:
                problems.append(f"95% CI [{hyp.ci_lo:.4f}, {hyp.ci_hi:.4f}] straddles 1.0")
            if verdict == "WIN" and not better:
                problems.append(f"median_ratio={hyp.median_ratio:.4f} is not an improvement (higher_is_better={higher_is_better})")
            if verdict == "REGRESSION" and better:
                problems.append(f"median_ratio={hyp.median_ratio:.4f} is an improvement (higher_is_better={higher_is_better})")
            for problem in problems:
                rep.add("STAT_OVERCLAIM", hyp.label, f"verdict={verdict}: {problem}")


def _check_roofline(cell: dict[str, Any], cid: str, arms: list[str], rep: _Report) -> None:
    roof = cell.get("roofline")
    if roof is None:
        if _is_decode_cell(cell):
            rep.add("MISSING_DUAL_ROOFLINE", cid, f"decode cell must report {', '.join(ROOFLINE_FIELDS)} for every arm")
        return
    if not isinstance(roof, dict):
        rep.add("MISSING_DUAL_ROOFLINE", cid, "roofline: must be an object mapping arm -> dual-roofline fields")
        return
    medians: dict[str, float] = {}
    tps_metric = _tps_metric(cell)
    if tps_metric is not None:
        for arm in arms:
            allow_zero_arm = cell.get("stratum") == RESCUE_STRATUM and arm != "candidate"
            arr = _series(cell, arm, tps_metric)
            if isinstance(arr, list) and arr and all(
                _is_finite_num(x) and (float(x) >= 0.0 if allow_zero_arm else float(x) > 0.0)
                for x in arr
            ):
                medians[arm] = statistics.median(float(x) for x in arr)
    for arm in arms:
        allow_zero_arm = cell.get("stratum") == RESCUE_STRATUM and arm != "candidate"
        entry = roof.get(arm)
        if not isinstance(entry, dict):
            rep.add("MISSING_DUAL_ROOFLINE", cid, f"roofline.{arm}: missing")
            continue
        vals: dict[str, float] = {}
        for field in ROOFLINE_FIELDS:
            raw = entry.get(field)
            if _is_finite_num(raw):
                vals[field] = float(raw)
            else:
                rep.add("MISSING_DUAL_ROOFLINE", cid, f"roofline.{arm}.{field}: missing or non-numeric, got {raw!r}")
        if len(vals) < len(ROOFLINE_FIELDS):
            continue
        if vals["active_bytes_per_tok"] <= 0.0 or vals["pin_peak_gbs"] <= 0.0 or vals["stream_copy_roof_gbs"] <= 0.0:
            rep.add(
                "MISSING_DUAL_ROOFLINE",
                cid,
                f"roofline.{arm}: active_bytes_per_tok, pin_peak_gbs and stream_copy_roof_gbs must be > 0",
            )
            continue
        if vals["stream_copy_roof_gbs"] > vals["pin_peak_gbs"]:
            rep.add(
                "IMPOSSIBLE_PIN_CEILING",
                cid,
                f"roofline.{arm}: stream_copy_roof_gbs {vals['stream_copy_roof_gbs']} > pin_peak_gbs {vals['pin_peak_gbs']}",
            )
        pin_bad = (
            vals["pin_peak_pct"] > 100.0
            or (vals["pin_peak_pct"] < 0.0 if allow_zero_arm else vals["pin_peak_pct"] <= 0.0)
            or (vals["stream_copy_roof_pct"] < 0.0 if allow_zero_arm else vals["stream_copy_roof_pct"] <= 0.0)
        )
        if pin_bad:
            lo_bound = "[0, 100]" if allow_zero_arm else "(0, 100]"
            cmp_op = ">= 0" if allow_zero_arm else "> 0"
            rep.add(
                "IMPOSSIBLE_PIN_CEILING",
                cid,
                f"roofline.{arm}: pin_peak_pct must be in {lo_bound} and stream_copy_roof_pct {cmp_op}, "
                f"got {vals['pin_peak_pct']} / {vals['stream_copy_roof_pct']}",
            )
        median_tps = medians.get(arm)
        if median_tps is None:
            rep.add("MISSING_DUAL_ROOFLINE", cid, f"roofline.{arm}: cannot derive median_tps from a single tps comparison with valid pairs")
            continue
        bw_gbs = vals["active_bytes_per_tok"] / 1e9 * median_tps
        for field, peak_key in (("pin_peak_pct", "pin_peak_gbs"), ("stream_copy_roof_pct", "stream_copy_roof_gbs")):
            expected = 100.0 * bw_gbs / vals[peak_key]
            if abs(vals[field] - expected) > PCT_TOL:
                rep.add(
                    "IMPOSSIBLE_PIN_CEILING",
                    cid,
                    f"roofline.{arm}.{field}: stored {vals[field]} != 100 * bw_gbs / {peak_key} = {expected:.3f} "
                    f"(bw_gbs={bw_gbs:.3f}, tol {PCT_TOL})",
                )


def _check_sha_consistency(
    shas: dict[str, list[tuple[str, str]]],
    upstream_by_platform: dict[tuple[str, str], list[tuple[str, str]]],
    rep: _Report,
) -> None:
    def report(arm: str, scope: str, entries: list[tuple[str, str]]) -> None:
        groups = _sha_groups([sha for _, sha in entries])
        if len(groups) > 1:
            detail = ", ".join(f"{cid}={sha}" for cid, sha in entries)
            rep.add("MIXED_BASELINE_SHAS", "suite", f"{arm} SHA must be identical across {scope} cells: {detail}")

    for arm in ("prior_release", "candidate"):
        report(arm, "all suite", shas[arm])
    for (platform, backend), entries in sorted(upstream_by_platform.items()):
        report("upstream_stock", f"the {platform or '?'}/{backend or '?'}", entries)


def _required_surfaces_from_paths(paths: list[str]) -> dict[str, tuple[str, list[str]]]:
    """Map touched repository paths to required ``exercised_tags`` -> (label, sample_paths)."""
    required: dict[str, tuple[str, list[str]]] = {}
    for raw_p in paths:
        norm = str(raw_p).strip().lstrip("./")
        if not norm:
            continue
        for pat, tag, label in GIT_DIFF_SURFACE_RULES:
            if pat.search(norm):
                if tag not in required:
                    required[tag] = (label, [norm])
                elif len(required[tag][1]) < 3 and norm not in required[tag][1]:
                    required[tag][1].append(norm)
    return required


def _git_diff_paths(git_repo: Path, prior_sha: str, cand_sha: str) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(git_repo), "diff", "--name-only", f"{prior_sha}..{cand_sha}"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or f"git diff exit {proc.returncode}").strip())
    return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]


def _git_diff_touches_symbol(
    git_repo: Path,
    prior_sha: str,
    cand_sha: str,
    rel_paths: tuple[str, ...],
    pattern: re.Pattern[str],
) -> list[str]:
    """Return subset of ``rel_paths`` whose +/- diff hunks match ``pattern``."""
    if not rel_paths:
        return []
    proc = subprocess.run(
        ["git", "-C", str(git_repo), "diff", "-U0", f"{prior_sha}..{cand_sha}", "--", *rel_paths],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or f"git diff -U0 exit {proc.returncode}").strip())
    matched: list[str] = []
    old_path = ""
    cur_path = ""
    for line in proc.stdout.splitlines():
        if line.startswith("diff --git "):
            old_path = ""
            cur_path = ""
        elif line.startswith("--- a/"):
            old_path = line[6:].strip()
        elif line.startswith("+++ b/"):
            cur_path = line[6:].strip()
        elif line.startswith("+++ /dev/null"):
            cur_path = old_path
        elif (line.startswith("+") and not line.startswith("+++")) or (line.startswith("-") and not line.startswith("---")):
            if cur_path and pattern.search(line[1:]) and cur_path not in matched:
                matched.append(cur_path)
    return matched


def _check_git_diff_surfaces(
    data: dict[str, Any],
    cells: list[Any],
    shas: dict[str, list[tuple[str, str]]],
    rep: _Report,
    release: bool,
    *,
    git_repo: Path | None,
) -> None:
    paths: list[str] = []
    raw_touched = data.get("touched_paths")
    if raw_touched is not None:
        if not isinstance(raw_touched, list) or not all(isinstance(p, str) for p in raw_touched):
            rep.add("UNEXERCISED_GIT_DIFF_SURFACE", "suite", "touched_paths: must be a list of repository-relative file paths")
            return
        paths.extend(raw_touched)
    if git_repo is not None:
        prior_groups = _sha_groups([sha for _, sha in shas["prior_release"]])
        cand_groups = _sha_groups([sha for _, sha in shas["candidate"]])
        if len(prior_groups) == 1 and len(cand_groups) == 1:
            prior_sha = max(prior_groups[0], key=len)
            cand_sha = max(cand_groups[0], key=len)
            try:
                paths.extend(_git_diff_paths(git_repo, prior_sha, cand_sha))
            except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
                rep.add("UNEXERCISED_GIT_DIFF_SURFACE", "suite", f"git diff {prior_sha}..{cand_sha} failed in {git_repo}: {exc}")
                return
        elif release:
            rep.add("UNEXERCISED_GIT_DIFF_SURFACE", "suite", "cannot resolve unique prior_release..candidate git range for surface check")
            return
    if not paths:
        return

    waived: set[str] = set()
    raw_waivers = data.get("waived_surfaces")
    if raw_waivers is not None:
        if not isinstance(raw_waivers, list):
            rep.add("UNEXERCISED_GIT_DIFF_SURFACE", "suite", "waived_surfaces: must be a list of {tag, reason} objects")
        else:
            for idx, entry in enumerate(raw_waivers):
                scope = f"waived_surfaces[{idx}]"
                if not isinstance(entry, dict):
                    rep.add("UNEXERCISED_GIT_DIFF_SURFACE", scope, "waiver must be an object {tag, reason}")
                    continue
                tag = str(entry.get("tag") or entry.get("surface") or "").strip()
                reason = str(entry.get("reason") or "").strip()
                if not tag or len(reason) < 12:
                    rep.add("UNEXERCISED_GIT_DIFF_SURFACE", scope, "waiver requires non-empty 'tag'/'surface' and 'reason' (>= 12 chars)")
                    continue
                waived.add(tag)

    exercised_all = {
        str(t)
        for cell in cells
        if isinstance(cell, dict) and isinstance(cell.get("exercised_tags"), list)
        for t in (cell.get("exercised_tags") or [])
    }
    required_surfaces = _required_surfaces_from_paths(paths)
    shared_d2 = tuple(p for p in _DORY2_SHARED_FILES if p in paths)
    if git_repo is not None and shared_d2:
        prior_groups = _sha_groups([sha for _, sha in shas["prior_release"]])
        cand_groups = _sha_groups([sha for _, sha in shas["candidate"]])
        if len(prior_groups) == 1 and len(cand_groups) == 1:
            prior_sha = max(prior_groups[0], key=len)
            cand_sha = max(cand_groups[0], key=len)
            try:
                hit_d2 = _git_diff_touches_symbol(git_repo, prior_sha, cand_sha, shared_d2, _DORY2_SYM_RE)
            except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
                rep.add("UNEXERCISED_GIT_DIFF_SURFACE", "suite", f"git diff -U0 {prior_sha}..{cand_sha} failed in {git_repo}: {exc}")
                return
            if hit_d2:
                if "dory2_loop" not in required_surfaces:
                    required_surfaces["dory2_loop"] = ("Dory 2.0 looped hybrid decoder and loop_draft", hit_d2[:3])
                else:
                    for p in hit_d2:
                        if len(required_surfaces["dory2_loop"][1]) < 3 and p not in required_surfaces["dory2_loop"][1]:
                            required_surfaces["dory2_loop"][1].append(p)
    for tag, (label, sample_files) in sorted(required_surfaces.items()):
        if tag not in exercised_all and tag not in waived:
            rep.add(
                "UNEXERCISED_GIT_DIFF_SURFACE",
                f"surface:{tag}",
                f"modified {label} ({', '.join(sample_files)}) is not exercised by any cell's exercised_tags",
            )


def _check_claimed_changes(data: dict[str, Any], cells: list[Any], rep: _Report, release: bool) -> None:
    claimed = data.get("claimed_changes")
    if not isinstance(claimed, list) or not claimed:
        if release:
            rep.add("UNEXERCISED_CLAIMED_CHANGE", "suite", "claimed_changes: must be a non-empty list in --mode release")
        return
    exercised = [
        {str(t) for t in cell.get("exercised_tags") or []}
        for cell in cells
        if isinstance(cell, dict) and isinstance(cell.get("exercised_tags"), list)
    ]
    for idx, claim in enumerate(claimed):
        if not isinstance(claim, dict):
            rep.add("UNEXERCISED_CLAIMED_CHANGE", f"claimed_changes[{idx}]", "claim must be an object {id, required_tags}")
            continue
        label = str(claim.get("id") or f"claimed_changes[{idx}]")
        tags = claim.get("required_tags")
        if not isinstance(tags, list) or not tags or not all(isinstance(t, str) and t for t in tags):
            rep.add("UNEXERCISED_CLAIMED_CHANGE", label, "required_tags: must be a non-empty list of strings")
            continue
        required = set(tags)
        if not any(required <= tags_cell for tags_cell in exercised):
            rep.add("UNEXERCISED_CLAIMED_CHANGE", label, f"no executed cell has exercised_tags covering {sorted(required)}")


def validate_suite(
    data: Any,
    *,
    mode: str = "release",
    allow_diagnostic_fp: bool = False,
    git_repo: Path | None = None,
    plan_only: bool = False,
) -> dict[str, Any]:
    """Validate a rigor suite (or inspect a legacy ledger) and return a structured report."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    rep = _Report()
    if not isinstance(data, dict):
        rep.add("SCHEMA_MISMATCH", "suite", "root JSON value must be an object")
        return _summary(rep, mode, 0, allow_diagnostic_fp, plan_only=plan_only)
    leaks: list[str] = []
    blv._scan_leaks(data, leaks)
    for msg in leaks:
        rep.add("LEAK_DETECTED", "suite", msg)
    if data.get("schema") != SCHEMA:
        rep.add("SCHEMA_MISMATCH", "suite", f"schema must be '{SCHEMA}', got {data.get('schema')!r}")
    cells = _extract_cells(data)
    if not cells:
        rep.add("SCHEMA_MISMATCH", "suite", "no cells found (expected a top-level 'cells' list)")
    release = mode == "release"
    require_three_arms = mode in ("release", "pr")
    stratify_holm = (
        str(data.get("holm_strategy") or "").strip() == "stratified_host"
        or any(isinstance(c, dict) and bool(str(c.get("holm_family") or "").strip()) for c in cells)
    )
    summary = data.get("summary")
    hyps: list[_Hypothesis] = []
    shas: dict[str, list[tuple[str, str]]] = {arm: [] for arm in ARMS}
    upstream_by_platform: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for idx, cell in enumerate(cells):
        if not isinstance(cell, dict):
            rep.add("SCHEMA_MISMATCH", f"cells[{idx}]", "cell must be an object")
            continue
        cid = _cell_id(cell, idx)
        arms = _check_arms(cell, cid, rep, require_three_arms)
        _check_iso_config(cell, cid, arms, rep, plan_only=plan_only)
        _check_design(cell, cid, rep, mode, plan_only=plan_only)
        _check_quant(cell, cid, rep, allow_diagnostic_fp)
        rescue = False
        if str(cell.get("kind") or "") == TASK_ARENA_KIND:
            rescue = _check_task_arena(cell, cid, rep, plan_only=plan_only)
            if not plan_only:
                _check_stratum(cell, cid, rescue, summary, rep)
                if mode == "pr":
                    _check_pr_arena(cell, cid, rep)
        if not plan_only:
            if require_three_arms and cell.get("host_unconfounded") is not True:
                rep.add("CONFOUNDED_HOST", cid, f"host_unconfounded must be true, got {cell.get('host_unconfounded')!r}")
            _check_host_samples(
                cell.get("raw_task_observations") if str(cell.get("kind") or "") == TASK_ARENA_KIND else cell.get("raw_pair_observations"),
                "raw_task_observations" if str(cell.get("kind") or "") == TASK_ARENA_KIND else "raw_pair_observations",
                cid,
                rep,
            )
            _check_stats(
                cell,
                cid,
                arms,
                rep,
                hyps,
                waive_comparisons=rescue and cell.get("stratum") == RESCUE_STRATUM,
                require_both_baselines=require_three_arms,
                stratify_holm=stratify_holm,
            )
            _check_roofline(cell, cid, arms, rep)
            if str(cell.get("kind") or "") != TASK_ARENA_KIND:
                for code, msg in validate_raw_throughput_observations(cell, require_present=False):
                    rep.add(code, cid, msg)
            elif require_three_arms and cell.get("stratum") != RESCUE_STRATUM:
                for comp in _comparisons(cell):
                    if comp.get("baseline_arm") == "prior_release" and comp.get("metric") == "compute_s_per_solved_task":
                        p_holm = comp.get("p_holm")
                        ci_lo = comp.get("ci_lo")
                        if _is_finite_num(p_holm) and float(p_holm) < ALPHA and _is_finite_num(ci_lo) and float(ci_lo) > 1.0:
                            rep.add(
                                "COMPUTE_LATENCY_REGRESSION",
                                cid,
                                f"significant prior_release regression in compute_s_per_solved_task (p_holm={float(p_holm):.6g}, ci_lo={float(ci_lo):.4f})",
                            )
        arms_raw = cell.get("arms")
        for arm in ARMS:
            entry = arms_raw.get(arm) if isinstance(arms_raw, dict) else None
            if isinstance(entry, dict) and _is_sha(entry.get("sha")):
                sha = str(entry["sha"]).strip().lower()
                shas[arm].append((cid, sha))
                if arm == "upstream_stock":
                    key = (str(cell.get("platform") or ""), str(cell.get("backend") or ""))
                    upstream_by_platform.setdefault(key, []).append((cid, sha))
    _check_sha_consistency(shas, upstream_by_platform, rep)
    if not plan_only:
        raw_m = data.get("planned_holm_family_m")
        planned_m: int | dict[str, int] | None = (
            raw_m if isinstance(raw_m, dict) else _positive_int(raw_m)
        )
        _check_holm(hyps, rep, planned_m)
    _check_claimed_changes(data, cells, rep, release)
    if require_three_arms and cells and data.get("schema") == SCHEMA:
        if not any(isinstance(c, dict) and str(c.get("kind") or "") == TASK_ARENA_KIND for c in cells):
            rep.add(
                "MISSING_TASK_ARENA_CELLS",
                "suite",
                "PR and release suites must include at least one kind='task_arena' cell measuring sec_per_solved_task, "
                "compute_s_per_solved_task, solved_tasks_per_sec, and tokens_per_solved_task; pure tok/s llama-bench suites are rejected",
            )
    _check_git_diff_surfaces(data, cells, shas, rep, release, git_repo=git_repo)
    return _summary(rep, mode, len(cells), allow_diagnostic_fp, plan_only=plan_only)


def _summary(rep: _Report, mode: str, n_cells: int, allow_diagnostic_fp: bool, *, plan_only: bool = False) -> dict[str, Any]:
    return {
        "ok": not rep.violations,
        "mode": mode,
        "plan_only": plan_only,
        "allow_diagnostic_full_precision": allow_diagnostic_fp,
        "n_cells": n_cells,
        "n_violations": len(rep.violations),
        "codes": rep.codes,
        "violations": rep.violations,
        "errors": rep.errors(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed SandRunes release benchmark rigor gate")
    ap.add_argument("suite_path", help="Path to a sandrunes.rigor_suite.v1 JSON or a legacy ledger JSON")
    ap.add_argument("--mode", choices=MODES, default="release", help="release (default, 3-arm ABCCBA), pr (3-arm ABCCBA, >=10 pairs), or micro-ablation (ABBA allowed)")
    ap.add_argument("--plan-only", action="store_true", help="Pre-run manifest check: enforce structural, arm, schedule, iso-config, task_arena, and git-diff gates while skipping post-run stats")
    ap.add_argument("--allow-diagnostic-fp", action="store_true", help="Allow F16/BF16/F32 weight quants for diagnostic runs")
    ap.add_argument("--git-repo", type=Path, default=None, help="Repository path to mechanically verify git diff prior_release..candidate surface coverage")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    args = ap.parse_args(argv)

    path = Path(args.suite_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"FAIL: could not load {path}: {exc}", file=sys.stderr)
        return 1

    res = validate_suite(
        data,
        mode=args.mode,
        allow_diagnostic_fp=args.allow_diagnostic_fp,
        git_repo=args.git_repo,
        plan_only=args.plan_only,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"RIGOR_GATE={'PASS' if res['ok'] else 'FAIL'} mode={res['mode']} n_cells={res['n_cells']} "
            f"violations={res['n_violations']}"
        )
        if res["codes"]:
            print(f"  codes: {', '.join(res['codes'])}")
        for err in res["errors"][:40]:
            print(f"  FAIL: {err}")
        if len(res["errors"]) > 40:
            print(f"  ... ({len(res['errors']) - 40} more)")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
