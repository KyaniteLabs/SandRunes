#!/usr/bin/env python3
"""QT-10 offline model pruning planner: depth layer-drop and width/head pruning."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import math
import os
import re
import stat
import sys
import unicodedata
from typing import Any, Sequence

from pathlib import Path
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.model_pruner_qt10.v1"
VOCAB_PRUNE_SCHEMA = "sandrune.model_pruner_slimq_vocab.v1"
GIB = float(1024 ** 3)
MAX_MAGNITUDE = 1e12
_DEPTH_KEYS = frozenset(_pb.load_planner_catalog("model_pruner_depth_keys"))
_WIDTH_KEYS = frozenset(_pb.load_planner_catalog("model_pruner_width_keys"))
_VOCAB_KEYS = frozenset(_pb.load_planner_catalog("model_pruner_vocab_keys"))
_DTYPE_GGML_TYPE: dict[str, int] = dict(_pb.load_planner_catalog("quant_planner.dtype_ggml_type"))
_BYTE_TOKEN_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
_SPECIAL_TOKEN_RE = re.compile(r"^(?:<\|.*\|>|<[A-Za-z0-9_/\-]+>|\[[A-Z0-9_]+\])$")


class PruneError(ValueError):
    """Fail-closed validation error (strict subclass of ValueError)."""


def _check_finite_float(value: Any, name: str) -> float:
    try:
        f = _pb.require_finite_float(value, name, error_cls=PruneError)
    except OverflowError:
        raise PruneError(f"{name} overflows the float range") from None
    if f > MAX_MAGNITUDE or f < -MAX_MAGNITUDE:
        raise PruneError(f"{name} must satisfy |x| <= {MAX_MAGNITUDE:g}")
    return f


def _check_pos_int(value: Any, name: str) -> int:
    return _pb.require_int(value, name, min_value=1, error_cls=PruneError)


def _check_ratio(value: Any, name: str) -> float:
    f = _check_finite_float(value, name)
    if f <= 0.0 or f > 1.0:
        raise PruneError(f"{name} must lie in (0, 1] (got {f!r})")
    return f


def _check_importances(values: Any, name: str) -> list[float]:
    if isinstance(values, bool) or not isinstance(values, (list, tuple)):
        raise PruneError(f"{name} must be a list of importances")
    seq = list(values)
    if not seq:
        raise PruneError(f"{name} must not be empty")
    out: list[float] = []
    for i, v in enumerate(seq):
        f = _check_finite_float(v, f"{name}[{i}]")
        if f < 0.0:
            raise PruneError(f"{name}[{i}] must be non-negative")
        out.append(f)
    return out


def plan_depth_pruning(
    layer_importances: Sequence[float],
    *,
    target_keep_ratio: float = 0.75,
    protect_first: int = 2,
    protect_last: int = 2,
    layer_bytes: int = 100_000_000,
    shared_bytes: int = 200_000_000,
    kld_measured: float | None = None,
    kld_max: float = 0.05,
) -> dict:
    """Plan deterministic depth layer-dropping with first/last protection."""
    imps = _check_importances(layer_importances, "layer_importances")
    ratio = _check_ratio(target_keep_ratio, "target_keep_ratio")
    _pb.require_int(protect_first, "protect_first", min_value=0, error_cls=PruneError)
    _pb.require_int(protect_last, "protect_last", min_value=0, error_cls=PruneError)
    if protect_first + protect_last >= len(imps):
        raise PruneError("protect_first + protect_last must leave at least one droppable layer")
    lb = _check_pos_int(layer_bytes, "layer_bytes")
    _check_pos_int(shared_bytes, "shared_bytes")
    kld_limit = _check_finite_float(kld_max, "kld_max")
    if kld_limit < 0.0:
        raise PruneError("kld_max must be non-negative")
    kld: float | None = None
    if kld_measured is not None:
        kld = _check_finite_float(kld_measured, "kld_measured")
        if kld < 0.0:
            raise PruneError("kld_measured must be non-negative")

    n = len(imps)
    protected = set(range(protect_first)) | set(range(n - protect_last, n))
    middle = [i for i in range(n) if i not in protected]
    min_keep = protect_first + protect_last
    target_keep = min(n, max(max(1, min_keep), int(math.floor(n * ratio))))
    n_drop = len(middle) - (target_keep - min_keep)
    order = sorted(middle, key=lambda i: (imps[i], i))
    dropped = sorted(order[:n_drop])
    kept = sorted(i for i in range(n) if i not in dropped)

    compression_ratio = (shared_bytes + n * lb) / (shared_bytes + len(kept) * lb)
    est_speedup = max(1.0, n / len(kept))
    total_imp = sum(imps)
    retained_ratio = 1.0 if total_imp <= 0.0 else sum(imps[i] for i in kept) / total_imp

    gate = "HOLD_UNVERIFIED" if kld is None else ("PASS" if kld <= kld_limit else "FAIL_KLD_EXCEEDED")
    if not dropped:
        healing = 0
    elif gate == "FAIL_KLD_EXCEEDED":
        healing = 100 * len(dropped) + 1000
    elif gate == "HOLD_UNVERIFIED":
        healing = 100 * len(dropped) + 200
    else:
        healing = 100 * len(dropped)

    return {
        "schema": SCHEMA,
        "kept_layers": kept,
        "dropped_layers": dropped,
        "compression_ratio": round(compression_ratio, 6),
        "est_speedup": round(est_speedup, 6),
        "retained_importance_ratio": round(retained_ratio, 6),
        "kld_gate": gate,
        "healing_steps_recommended": healing,
    }


def plan_width_pruning(
    head_importances: Sequence[float],
    *,
    n_kv_heads: int,
    target_head_keep_ratio: float = 0.75,
) -> dict:
    """Plan GQA-divisible width pruning, dropping Q heads evenly per KV group."""
    imps = _check_importances(head_importances, "head_importances")
    n_kv = _check_pos_int(n_kv_heads, "n_kv_heads")
    ratio = _check_ratio(target_head_keep_ratio, "target_head_keep_ratio")
    n_q = len(imps)
    if n_q % n_kv != 0:
        raise PruneError("head_importances length must be divisible by n_kv_heads")
    groups_total = n_q // n_kv
    drop_per_group = groups_total - min(groups_total, max(1, int(math.floor(groups_total * ratio))))
    kept: list[int] = []
    dropped: list[int] = []
    for g in range(n_kv):
        group = list(range(g * groups_total, (g + 1) * groups_total))
        g_drop = set(sorted(group, key=lambda h: (imps[h], h))[:drop_per_group])
        for h in group:
            (dropped if h in g_drop else kept).append(h)
    kept.sort()
    dropped.sort()
    return {
        "schema": SCHEMA,
        "kept_heads": kept,
        "dropped_heads": dropped,
        "head_reduction_ratio": round((n_q - len(kept)) / n_q, 6),
        "gqa_valid": len(kept) % n_kv == 0 and len(kept) >= n_kv,
    }


def _check_token_id(value: Any, name: str, *, vocab_size: int | None = None) -> int:
    tid = _pb.require_int(value, name, min_value=0, error_cls=PruneError)
    if vocab_size is not None and tid >= vocab_size:
        raise PruneError(f"{name} ({tid}) out of range for vocab_size {vocab_size}")
    return tid


def _resolve_ggml_block_spec(ggml_type: int | str, name: str = "ggml_type") -> tuple[int, str | None, int, int]:
    if isinstance(ggml_type, bool):
        raise PruneError(f"{name} must be a dtype name or ggml type id (got {ggml_type!r})")
    if isinstance(ggml_type, str):
        key = ggml_type.strip().lower()
        if key not in _DTYPE_GGML_TYPE:
            raise PruneError(f"unknown {name} {ggml_type!r}")
        tid = _DTYPE_GGML_TYPE[key]
        dtype_name: str | None = key
    elif isinstance(ggml_type, int):
        tid = ggml_type
        if tid not in _pb.GGML_TYPE_SPEC:
            raise PruneError(f"unknown {name} id {tid!r}")
        reverse = {v: k for k, v in _DTYPE_GGML_TYPE.items()}
        dtype_name = reverse.get(tid)
    else:
        raise PruneError(f"{name} must be a dtype name or ggml type id (got {ggml_type!r})")
    qk, blk_bytes = _pb.GGML_TYPE_SPEC[tid]
    return tid, dtype_name, qk, blk_bytes


def _normalize_bpe_merges(
    merges: Sequence[Sequence[int]] | Mapping[int, Sequence[int]],
    *,
    vocab_size: int | None = None,
) -> tuple[list[tuple[int, int, int]], dict[int, tuple[int, int]]]:
    """Validate and normalize BPE merge rules into (ordered_triples, merged_to_parents)."""
    ordered: list[tuple[int, int, int]] = []
    parents: dict[int, tuple[int, int]] = {}
    if isinstance(merges, Mapping):
        for raw_m, raw_pair in merges.items():
            m_id = _check_token_id(raw_m, "merges key", vocab_size=vocab_size)
            if isinstance(raw_pair, (str, bytes)) or not isinstance(raw_pair, Sequence) or len(raw_pair) != 2:
                raise PruneError(f"merges[{m_id}] must be a (left_id, right_id) pair")
            l_id = _check_token_id(raw_pair[0], f"merges[{m_id}][0]", vocab_size=vocab_size)
            r_id = _check_token_id(raw_pair[1], f"merges[{m_id}][1]", vocab_size=vocab_size)
            if m_id == l_id or m_id == r_id:
                raise PruneError(f"merges[{m_id}] self-references merged token {m_id}")
            ordered.append((l_id, r_id, m_id))
            parents[m_id] = (l_id, r_id)
    elif isinstance(merges, Sequence) and not isinstance(merges, (str, bytes)):
        for idx, entry in enumerate(merges):
            if isinstance(entry, (str, bytes)) or not isinstance(entry, Sequence) or len(entry) != 3:
                raise PruneError(f"merges[{idx}] must be a 3-tuple (left_id, right_id, merged_id)")
            l_id = _check_token_id(entry[0], f"merges[{idx}][0]", vocab_size=vocab_size)
            r_id = _check_token_id(entry[1], f"merges[{idx}][1]", vocab_size=vocab_size)
            m_id = _check_token_id(entry[2], f"merges[{idx}][2]", vocab_size=vocab_size)
            if m_id == l_id or m_id == r_id:
                raise PruneError(f"merges[{idx}] self-references merged token {m_id}")
            if m_id in parents and parents[m_id] != (l_id, r_id):
                raise PruneError(f"conflicting BPE merge parents for token {m_id}: {parents[m_id]} vs {(l_id, r_id)}")
            parents[m_id] = (l_id, r_id)
            ordered.append((l_id, r_id, m_id))
    else:
        raise PruneError("merges must be a sequence of (left_id, right_id, merged_id) triples or a mapping")

    # Fail closed on cycles in the merge DAG (a valid BPE merge graph is acyclic).
    state: dict[int, int] = {}  # 1 = visiting, 2 = done
    for start in parents:
        if state.get(start, 0) != 0:
            continue
        stack: list[tuple[int, int]] = [(start, 0)]
        state[start] = 1
        while stack:
            node, child_idx = stack[-1]
            pair = parents.get(node)
            if pair is None or child_idx >= 2:
                state[node] = 2
                stack.pop()
                continue
            stack[-1] = (node, child_idx + 1)
            nxt = pair[child_idx]
            nxt_state = state.get(nxt, 0)
            if nxt_state == 1:
                raise PruneError(f"cycle detected in BPE merge graph involving token {nxt}")
            if nxt_state == 0 and nxt in parents:
                state[nxt] = 1
                stack.append((nxt, 0))
    return ordered, parents


def _check_token_id_list(values: Any, name: str, *, vocab_size: int | None = None, allow_empty: bool = False) -> list[int]:
    if isinstance(values, (str, bytes, bool)) or not isinstance(values, Sequence):
        raise PruneError(f"{name} must be a sequence of token IDs")
    out = [_check_token_id(v, f"{name}[{i}]", vocab_size=vocab_size) for i, v in enumerate(values)]
    if not allow_empty and not out:
        raise PruneError(f"{name} must not be empty")
    return out


def compute_bpe_closure(
    merges: Sequence[Sequence[int]] | Mapping[int, Sequence[int]],
    keep_token_ids: Sequence[int],
    *,
    required_token_ids: Sequence[int] | None = None,
    vocab_size: int | None = None,
) -> dict[str, Any]:
    """Close `keep_token_ids` under inverse BPE merges so every kept merge stays reachable.

    SLIM-Q (arxiv:2612.46551) lossless BPE-closure guarantee: if merged token C = merge(A, B)
    is kept, both constituents A and B (recursively to base byte/char atoms) are retained.
    """
    v_size = _check_pos_int(vocab_size, "vocab_size") if vocab_size is not None else None
    ordered, parents = _normalize_bpe_merges(merges, vocab_size=v_size)
    seed_keep = _check_token_id_list(keep_token_ids, "keep_token_ids", vocab_size=v_size, allow_empty=False)
    req = (
        _check_token_id_list(required_token_ids, "required_token_ids", vocab_size=v_size, allow_empty=True)
        if required_token_ids is not None
        else []
    )

    seed_set = set(seed_keep) | set(req)
    closed_set = set(seed_set)
    worklist = list(closed_set)
    while worklist:
        tid = worklist.pop()
        pair = parents.get(tid)
        if pair is None:
            continue
        for constituent in pair:
            if constituent not in closed_set:
                closed_set.add(constituent)
                worklist.append(constituent)

    closed_ids = sorted(closed_set)
    added_ids = sorted(closed_set - seed_set)
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(closed_ids)}
    kept_merges = [[l_id, r_id, m_id] for l_id, r_id, m_id in ordered if m_id in closed_set]
    remapped_merges = [[old_to_new[l_id], old_to_new[r_id], old_to_new[m_id]] for l_id, r_id, m_id in kept_merges]

    return {
        "seed_token_ids": sorted(seed_set),
        "closure_added_ids": added_ids,
        "closed_token_ids": closed_ids,
        "old_to_new_id": old_to_new,
        "kept_merges": kept_merges,
        "remapped_merges": remapped_merges,
        "closure_valid": True,
    }


def validate_bpe_closure(
    merges: Sequence[Sequence[int]] | Mapping[int, Sequence[int]],
    kept_token_ids: Sequence[int],
    *,
    vocab_size: int | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Verify every kept merged token has both BPE merge parents present in `kept_token_ids`."""
    v_size = _check_pos_int(vocab_size, "vocab_size") if vocab_size is not None else None
    _, parents = _normalize_bpe_merges(merges, vocab_size=v_size)
    kept = _check_token_id_list(kept_token_ids, "kept_token_ids", vocab_size=v_size, allow_empty=False)
    kept_set = set(kept)

    violations: list[dict[str, Any]] = []
    checked_merges = 0
    for m_id in sorted(kept_set):
        pair = parents.get(m_id)
        if pair is None:
            continue
        checked_merges += 1
        missing = [p for p in pair if p not in kept_set]
        if missing:
            violations.append({
                "merged_id": m_id,
                "left_id": pair[0],
                "right_id": pair[1],
                "missing_parents": sorted(set(missing)),
            })

    valid = len(violations) == 0
    if strict and not valid:
        first = violations[0]
        raise PruneError(
            f"BPE closure violated: kept token {first['merged_id']} is missing constituent parent(s) "
            f"{first['missing_parents']} (total violations: {len(violations)})"
        )
    return {
        "valid": valid,
        "kept_count": len(kept_set),
        "checked_merges": checked_merges,
        "violations": violations,
    }


def select_tokens_by_script(
    vocab: Sequence[str],
    *,
    allowed_scripts: Sequence[str] = ("latin", "ascii", "common"),
    required_token_ids: Sequence[int] | None = None,
) -> list[int]:
    """Select token IDs whose characters belong to `allowed_scripts` plus byte/special tokens."""
    if isinstance(vocab, (str, bytes)) or not isinstance(vocab, Sequence) or not vocab:
        raise PruneError("vocab must be a non-empty sequence of token strings")
    if isinstance(allowed_scripts, (str, bytes)) or not isinstance(allowed_scripts, Sequence) or not allowed_scripts:
        raise PruneError("allowed_scripts must be a non-empty sequence of script names")
    allowed = {s.strip().upper() for s in allowed_scripts if isinstance(s, str) and s.strip()}
    if not allowed:
        raise PruneError("allowed_scripts must contain at least one non-empty script name")
    req = set(_check_token_id_list(required_token_ids, "required_token_ids", vocab_size=len(vocab), allow_empty=True)) if required_token_ids is not None else set()

    selected: list[int] = []
    for tid, tok in enumerate(vocab):
        if not isinstance(tok, str):
            raise PruneError(f"vocab[{tid}] must be a string")
        if tid in req or not tok or _BYTE_TOKEN_RE.match(tok) or _SPECIAL_TOKEN_RE.match(tok):
            selected.append(tid)
            continue
        keep = True
        for ch in tok:
            cp = ord(ch)
            if cp < 0x80:
                if "ASCII" in allowed or "LATIN" in allowed or "COMMON" in allowed:
                    continue
                keep = False
                break
            cat = unicodedata.category(ch)
            if cat[0] in ("Z", "P", "S", "N", "C") and "COMMON" in allowed:
                continue
            uname = unicodedata.name(ch, "")
            if not any(script in uname for script in allowed):
                keep = False
                break
        if keep:
            selected.append(tid)
    return selected


def _build_copy_runs(kept_sorted: Sequence[int], row_nbytes: int) -> list[dict[str, int]]:
    runs: list[dict[str, int]] = []
    if not kept_sorted:
        return runs
    run_src_start = kept_sorted[0]
    run_dst_start = 0
    run_len = 1
    for dst_idx in range(1, len(kept_sorted)):
        tid = kept_sorted[dst_idx]
        if tid == run_src_start + run_len:
            run_len += 1
        else:
            runs.append({
                "src_row_start": run_src_start,
                "dst_row_start": run_dst_start,
                "row_count": run_len,
                "src_byte_offset": run_src_start * row_nbytes,
                "dst_byte_offset": run_dst_start * row_nbytes,
                "nbytes": run_len * row_nbytes,
            })
            run_src_start = tid
            run_dst_start = dst_idx
            run_len = 1
    runs.append({
        "src_row_start": run_src_start,
        "dst_row_start": run_dst_start,
        "row_count": run_len,
        "src_byte_offset": run_src_start * row_nbytes,
        "dst_byte_offset": run_dst_start * row_nbytes,
        "nbytes": run_len * row_nbytes,
    })
    return runs


def plan_vocab_row_splicing(
    *,
    n_embd: int,
    n_vocab: int,
    kept_token_ids: Sequence[int],
    ggml_type: int | str = "q4_k",
    tied_embeddings: bool = True,
    output_ggml_type: int | str | None = None,
) -> dict[str, Any]:
    """Build a zero-dequant block-aligned row slicing spec for `[n_embd, n_vocab]` tensors."""
    embd = _check_pos_int(n_embd, "n_embd")
    vocab = _check_pos_int(n_vocab, "n_vocab")
    if not isinstance(tied_embeddings, bool):
        raise PruneError(f"tied_embeddings must be a boolean (got {tied_embeddings!r})")
    raw_kept = _check_token_id_list(kept_token_ids, "kept_token_ids", vocab_size=vocab, allow_empty=False)
    kept_sorted = sorted(set(raw_kept))
    if len(kept_sorted) != len(raw_kept):
        raise PruneError("kept_token_ids must not contain duplicates")

    def _tensor_spec(tensor_name: str, dtype_arg: int | str) -> dict[str, Any]:
        tid, dname, qk, blk_bytes = _resolve_ggml_block_spec(dtype_arg, f"{tensor_name}.ggml_type")
        if embd % qk != 0:
            raise PruneError(
                f"zero-dequant row slicing requires n_embd ({embd}) % QK ({qk}) == 0 for {tensor_name} ({dname or tid})"
            )
        blocks_per_row = embd // qk
        row_nbytes = blocks_per_row * blk_bytes
        orig_bytes = vocab * row_nbytes
        pruned_bytes = len(kept_sorted) * row_nbytes
        runs = _build_copy_runs(kept_sorted, row_nbytes)
        return {
            "name": tensor_name,
            "ggml_type_id": tid,
            "dtype": dname,
            "qk": qk,
            "block_bytes": blk_bytes,
            "blocks_per_row": blocks_per_row,
            "row_nbytes": row_nbytes,
            "orig_shape": [embd, vocab],
            "pruned_shape": [embd, len(kept_sorted)],
            "orig_bytes": orig_bytes,
            "pruned_bytes": pruned_bytes,
            "saved_bytes": orig_bytes - pruned_bytes,
            "zero_dequant": True,
            "copy_runs": runs,
            "copy_run_count": len(runs),
        }

    tensors = [_tensor_spec("token_embd.weight", ggml_type)]
    if not tied_embeddings:
        tensors.append(_tensor_spec("output.weight", output_ggml_type if output_ggml_type is not None else ggml_type))

    orig_total = sum(t["orig_bytes"] for t in tensors)
    pruned_total = sum(t["pruned_bytes"] for t in tensors)
    saved_total = orig_total - pruned_total
    return {
        "n_embd": embd,
        "orig_vocab": vocab,
        "pruned_vocab": len(kept_sorted),
        "dropped_vocab": vocab - len(kept_sorted),
        "vocab_reduction_pct": round(100.0 * (vocab - len(kept_sorted)) / vocab, 4),
        "tied_embeddings": tied_embeddings,
        "zero_dequant_eligible": True,
        "orig_total_bytes": orig_total,
        "pruned_total_bytes": pruned_total,
        "saved_total_bytes": saved_total,
        "saved_total_gib": round(saved_total / GIB, 6),
        "tensors": tensors,
    }


def splice_quantized_rows(
    raw_tensor: bytes | bytearray | memoryview,
    *,
    n_embd: int,
    n_vocab: int,
    kept_token_ids: Sequence[int],
    ggml_type: int | str,
) -> bytes:
    """Slice raw quantized `[n_embd, n_vocab]` tensor bytes for `kept_token_ids` with zero dequant."""
    if not isinstance(raw_tensor, (bytes, bytearray, memoryview)):
        raise PruneError("raw_tensor must be a bytes-like object")
    spec = plan_vocab_row_splicing(
        n_embd=n_embd,
        n_vocab=n_vocab,
        kept_token_ids=kept_token_ids,
        ggml_type=ggml_type,
        tied_embeddings=True,
    )
    t_spec = spec["tensors"][0]
    mv = memoryview(raw_tensor).cast("B")
    if len(mv) != t_spec["orig_bytes"]:
        raise PruneError(
            f"raw_tensor length ({len(mv)}) does not match expected orig_bytes ({t_spec['orig_bytes']})"
        )
    out = bytearray(t_spec["pruned_bytes"])
    for run in t_spec["copy_runs"]:
        s0 = run["src_byte_offset"]
        d0 = run["dst_byte_offset"]
        nb = run["nbytes"]
        out[d0:d0 + nb] = mv[s0:s0 + nb]
    return bytes(out)


def plan_vocab_pruning(
    *,
    merges: Sequence[Sequence[int]] | Mapping[int, Sequence[int]],
    keep_token_ids: Sequence[int],
    n_embd: int,
    n_vocab: int,
    ggml_type: int | str = "q4_k",
    required_token_ids: Sequence[int] | None = None,
    tied_embeddings: bool = True,
    output_ggml_type: int | str | None = None,
) -> dict[str, Any]:
    """Plan lossless BPE-closure vocab pruning plus zero-dequant block-aligned row splicing."""
    vocab = _check_pos_int(n_vocab, "n_vocab")
    closure = compute_bpe_closure(
        merges,
        keep_token_ids,
        required_token_ids=required_token_ids,
        vocab_size=vocab,
    )
    validation = validate_bpe_closure(merges, closure["closed_token_ids"], vocab_size=vocab, strict=True)
    splicing = plan_vocab_row_splicing(
        n_embd=n_embd,
        n_vocab=vocab,
        kept_token_ids=closure["closed_token_ids"],
        ggml_type=ggml_type,
        tied_embeddings=tied_embeddings,
        output_ggml_type=output_ggml_type,
    )
    return {
        "schema": VOCAB_PRUNE_SCHEMA,
        "paper_ref": "arxiv:2612.46551",
        "lossless_bpe_closure": validation["valid"],
        "closure": {
            "seed_count": len(closure["seed_token_ids"]),
            "closure_added_count": len(closure["closure_added_ids"]),
            "closed_count": len(closure["closed_token_ids"]),
            "closure_added_ids": closure["closure_added_ids"],
            "kept_token_ids": closure["closed_token_ids"],
            "kept_merge_count": len(closure["kept_merges"]),
            "remapped_merges": closure["remapped_merges"],
            "validation": validation,
        },
        "splicing": splicing,
    }


def _strict_parse_float(text: str) -> float:
    f = float(text)
    if math.isinf(f) or math.isnan(f):
        raise ValueError(f"non-finite float literal {text!r}")
    return f


def load_plan(payload: str) -> dict:
    """Parse a JSON payload and dispatch to depth or width pruning."""
    try:
        doc = json.loads(
            payload,
            object_pairs_hook=_pb.reject_duplicate_json_keys,
            parse_float=_strict_parse_float,
            parse_constant=_pb.reject_json_constant,
        )
    except RecursionError:
        raise PruneError("input JSON nesting is too deep") from None
    except ValueError as exc:
        raise PruneError(str(exc)) from None
    if not isinstance(doc, dict):
        raise PruneError("input JSON must be an object")
    has_depth = "layer_importances" in doc
    has_width = "head_importances" in doc
    has_vocab = "keep_token_ids" in doc or "merges" in doc
    if sum((has_depth, has_width, has_vocab)) > 1:
        raise PruneError("input must specify only one pruning mode (depth, width, or vocab), not both")
    if has_depth:
        unknown = sorted(set(doc) - _DEPTH_KEYS)
        if unknown:
            raise PruneError(f"unknown key(s) for depth pruning: {', '.join(unknown)}")
        kwargs = {k: doc[k] for k in _DEPTH_KEYS - {"layer_importances"} if k in doc}
        return plan_depth_pruning(doc["layer_importances"], **kwargs)
    if has_width:
        unknown = sorted(set(doc) - _WIDTH_KEYS)
        if unknown:
            raise PruneError(f"unknown key(s) for width pruning: {', '.join(unknown)}")
        if "n_kv_heads" not in doc:
            raise PruneError("width pruning requires n_kv_heads")
        kwargs = {"n_kv_heads": doc["n_kv_heads"]}
        if "target_head_keep_ratio" in doc:
            kwargs["target_head_keep_ratio"] = doc["target_head_keep_ratio"]
        return plan_width_pruning(doc["head_importances"], **kwargs)
    if has_vocab:
        unknown = sorted(set(doc) - _VOCAB_KEYS)
        if unknown:
            raise PruneError(f"unknown key(s) for vocab pruning: {', '.join(unknown)}")
        for req_key in ("merges", "keep_token_ids", "n_embd", "n_vocab"):
            if req_key not in doc:
                raise PruneError(f"vocab pruning requires {req_key}")
        kwargs = {k: doc[k] for k in _VOCAB_KEYS if k in doc}
        return plan_vocab_pruning(**kwargs)
    raise PruneError("input must contain layer_importances, head_importances + n_kv_heads, or merges + keep_token_ids")


def dumps_strict(plan: dict) -> str:
    """Serialize a plan to strict JSON (no NaN/Infinity allowed)."""
    return _pb.dumps_strict_json(plan, indent=None)


def _read_regular_file(path: str) -> str:
    """Open `path` without following symlinks and require a regular file."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise PruneError("input path must be a regular file")
        fh = os.fdopen(fd, "r", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise
    with fh:
        return fh.read()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QT-10 offline pruning planner")
    parser.add_argument("--in", dest="inp", required=True, help="input JSON file")
    parser.add_argument("--json", action="store_true", help="emit strict JSON")
    args = parser.parse_args(argv)
    try:
        plan = load_plan(_read_regular_file(args.inp))
    except (ValueError, OSError, UnicodeDecodeError, OverflowError, RecursionError, ZeroDivisionError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 2
    if args.json:
        print(dumps_strict(plan))
    elif "kept_layers" in plan:
        print(
            f"depth pruning: kept {len(plan['kept_layers'])} layers, dropped {len(plan['dropped_layers'])}, "
            f"compression {plan['compression_ratio']:.3f}x, speedup {plan['est_speedup']:.3f}x, "
            f"kld gate {plan['kld_gate']}"
        )
    elif "kept_heads" in plan:
        print(
            f"width pruning: kept {len(plan['kept_heads'])} heads, dropped {len(plan['dropped_heads'])}, "
            f"reduction {plan['head_reduction_ratio']:.3f}"
        )
    else:
        sp = plan["splicing"]
        print(
            f"vocab pruning: kept {sp['pruned_vocab']}/{sp['orig_vocab']} tokens "
            f"(-{sp['vocab_reduction_pct']:.2f}%), saved {sp['saved_total_gib']:.4f} GiB (zero-dequant)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
