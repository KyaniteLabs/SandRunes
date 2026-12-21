#!/usr/bin/env python3
"""
SandRunes Distributed Layer-Splitting Planner (`ggml-rpc`).

Combines:
  - `exo`-style placement preview (exact per-node layer allocation, memory delta
    before/after load, interconnect class, RDMA preference)
  - `prima.cpp` Halda-style heterogeneous partitioning (joint bandwidth + RTT +
    safe-memory allocation, automatic zero-layer straggler pruning, and
    single-node short-circuit when one device fits the model cleanly)

Pure Python 3 standard library -- zero third-party dependencies.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import re
import shlex
import socket
import sys
import time
from typing import Any, Mapping, Sequence

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import mesh  # noqa: E402
import mesh_parallel  # noqa: E402

SPLIT_STRATEGIES = ("auto", "min-latency", "balanced-pipeline", "memory-weighted")
_KV_BYTES_MULT = {"f16": 1.0, "auto": 0.55, "q8_0": 0.55, "q4_0": 0.30}
_DEFAULT_BW_GBS = 40.0
_OVERHEAD_GIB = 0.65
_SAFE_PACK_RATIO = 0.90
_SIZE_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)\s*([gGmM](?:i?[bB])?)?$")


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fv = float(val)
        if math.isfinite(fv):
            return fv
    return default


def _validate_model_name(name: Any) -> str:
    text = str(name or "").strip()
    if not text:
        raise ValueError("model name must not be empty")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ValueError("model name must not contain control characters")
    return text


def estimate_model_requirements(
    model_or_size: str | Path | None = None,
    *,
    weights_gib: float | None = None,
    n_layers: int | None = None,
    n_ctx: int = 8192,
    kv_type: str = "q8_0",
    model_name: str | None = None,
    allow_fs_probe: bool = True,
) -> dict[str, Any]:
    """Estimate memory footprint and layer count for a GGUF path, name, or GiB size.

    allow_fs_probe=False skips is_file()/stat() filesystem access entirely
    (for read-only or credential-free planning contexts).
    """
    clean_ctx = max(512, min(int(n_ctx), 1048576))
    kv_clean = str(kv_type or "q8_0").strip().lower()
    if kv_clean not in _KV_BYTES_MULT:
        kv_clean = "q8_0"

    w_gib: float | None = None
    name = str(model_name or "").strip()
    if weights_gib is not None:
        fv = float(weights_gib)
        if not math.isfinite(fv) or fv <= 0.0:
            raise ValueError("weights_gib must be finite and > 0")
        w_gib = fv

    if model_or_size is not None and str(model_or_size).strip():
        raw = str(model_or_size).strip()
        m_sz = _SIZE_RE.fullmatch(raw)
        if w_gib is None and m_sz:
            num = float(m_sz.group(1))
            unit = (m_sz.group(2) or "g").lower()
            w_gib = (num / 1024.0) if unit.startswith("m") else num
            if not name:
                name = f"model-{w_gib:.1f}GiB"
        else:
            p = Path(raw).expanduser()
            if allow_fs_probe and w_gib is None and p.is_file():
                try:
                    w_gib = p.stat().st_size / (1024.0 ** 3)
                except OSError:
                    w_gib = None
            if not name:
                name = p.name if p.name else raw

    if w_gib is None or w_gib <= 0.0:
        raise ValueError("could not determine model weights_gib; pass a GGUF path or --weights-gib")

    if not name:
        name = f"model-{w_gib:.1f}GiB"
    name = _validate_model_name(name)

    if n_layers is not None and int(n_layers) >= 1:
        layers = int(n_layers)
    elif w_gib >= 30.0:
        layers = 80
    elif w_gib >= 16.0:
        layers = 64
    elif w_gib >= 8.0:
        layers = 40
    elif w_gib >= 3.5:
        layers = 32
    else:
        layers = 28

    # Approximate KV cache GiB scaling gently with model size and context length.
    kv_base_per_8k = max(0.25, min(4.5, 0.35 + (w_gib * 0.045)))
    kv_gib = kv_base_per_8k * (clean_ctx / 8192.0) * _KV_BYTES_MULT[kv_clean]
    overhead_gib = _OVERHEAD_GIB
    total_gib = w_gib + kv_gib + overhead_gib

    return {
        "name": name,
        "weights_gib": round(w_gib, 3),
        "kv_gib": round(kv_gib, 3),
        "overhead_gib": round(overhead_gib, 3),
        "total_gib": round(total_gib, 3),
        "n_layers": layers,
        "n_ctx": clean_ctx,
        "kv_type": kv_clean,
        "gib_per_layer": round(total_gib / layers, 5),
    }


def _effective_budget_gib(node: dict[str, Any]) -> float:
    safe = _safe_float(node.get("safe_budget_gib"), 0.0)
    if safe > 0.0:
        return safe
    rpc = node.get("rpc") if isinstance(node.get("rpc"), dict) else {}
    rpc_free = _safe_float(rpc.get("free_gib"), 0.0)
    if rpc_free > 0.0:
        return round(rpc_free * 0.85, 2)
    mem_avail = _safe_float(node.get("mem_available_gib"), 0.0)
    if mem_avail > 0.0:
        return round(mem_avail * 0.85, 2)
    return 0.0


def _effective_bw_gbs(node: dict[str, Any]) -> float:
    bw = _safe_float(node.get("peak_bw_gbs"), 0.0)
    if bw > 0.0:
        return bw
    gpu = str(node.get("gpu") or "").lower()
    if "m4 max" in gpu:
        return 464.0
    if "m4 pro" in gpu:
        return 232.0
    if "m4" in gpu or "orin" in gpu:
        return 102.0
    if "m1 pro" in gpu or "m2 pro" in gpu:
        return 168.0
    if "m1 max" in gpu or "m2 max" in gpu or "m3 max" in gpu:
        return 340.0
    if "2060" in gpu:
        return 264.0
    if "vangogh" in gpu or "rdna2" in gpu or "steam deck" in gpu:
        return 85.0
    if "m1" in gpu:
        return 58.0
    return _DEFAULT_BW_GBS


def select_best_rpc_link(
    node: dict[str, Any],
    *,
    is_coordinator: bool = False,
) -> dict[str, Any]:
    """
    Pick the fastest safe interconnect for ggml-rpc:
      LOCAL > RDMA (RoCEv2/TB5) > Thunderbolt > LAN Direct > Tailnet Direct > DERP.
    """
    rpc = node.get("rpc") if isinstance(node.get("rpc"), dict) else {}
    raw_rpc_port = rpc.get("port")
    if raw_rpc_port is None:
        rpc_port = 50052
    elif isinstance(raw_rpc_port, bool) or not isinstance(raw_rpc_port, int) or not (1 <= raw_rpc_port <= 65535):
        raise ValueError(f"invalid RPC port {raw_rpc_port!r}")
    else:
        rpc_port = raw_rpc_port

    if is_coordinator or node.get("is_local"):
        ep_local = mesh.validate_mesh_endpoint("127.0.0.1", rpc_port)
        return {
            "kind": "loopback",
            "label": "LOCAL",
            "ip": ep_local["host"],
            "port": ep_local["port"],
            "endpoint": f"{ep_local['host']}:{ep_local['port']}",
            "rdma": False,
            "rtt_ms": 0.0,
            "is_derp": False,
        }

    link_mode = str(node.get("link_mode") or "unknown").lower()
    transport = str(node.get("transport") or "lan").lower()
    lat = _safe_float(node.get("latency_ms"), 0.0)
    host = str(node.get("host") or "").strip()
    host_ep = mesh.validate_mesh_endpoint(host, rpc_port)
    canon_host = host_ep["host"]
    fmt_host = f"[{canon_host}]" if ":" in canon_host else canon_host

    # Check DERP relay FIRST so a relayed peer's self-reported LAN/RDMA interfaces
    # can never bypass allow_derp=False or hijack a local LAN address.
    is_derp = link_mode.startswith("relay:")
    if is_derp:
        return {
            "kind": "tailnet-relay",
            "label": "DERP",
            "ip": canon_host,
            "port": rpc_port,
            "endpoint": f"{fmt_host}:{rpc_port}",
            "rdma": False,
            "rtt_ms": round(max(25.0, lat if lat > 0 else 40.0), 2),
            "is_derp": True,
        }

    # Only inspect peer-advertised LAN/RDMA/Thunderbolt interfaces for non-Tailnet peers.
    if transport != "tailnet" and host_ep["transport"] != "tailnet":
        ifaces = rpc.get("interfaces") if isinstance(rpc.get("interfaces"), list) else []
        for pref_kind, label, default_rtt, is_rdma in (
            ("rdma", "RDMA", 0.08, True),
            ("thunderbolt", "TB-BR", 0.15, bool(rpc.get("rdma"))),
            ("lan", "LAN", 0.4, False),
        ):
            for iface in ifaces:
                if not isinstance(iface, dict):
                    continue
                if str(iface.get("kind", "")).lower() != pref_kind:
                    continue
                ip = str(iface.get("ip", "")).strip()
                if not ip:
                    continue
                try:
                    ep = mesh.validate_mesh_endpoint(ip, rpc_port)
                except ValueError:
                    continue
                # Never allow a remote node's rpc.interfaces to target loopback or non-LAN ranges.
                if ep["transport"] != "lan":
                    continue
                rtt = default_rtt if is_rdma else max(default_rtt, lat if lat > 0 else default_rtt)
                fmt_ip = f"[{ep['host']}]" if ":" in ep["host"] else ep["host"]
                return {
                    "kind": pref_kind,
                    "label": label,
                    "ip": ep["host"],
                    "port": rpc_port,
                    "endpoint": f"{fmt_ip}:{rpc_port}",
                    "rdma": is_rdma,
                    "rtt_ms": round(rtt, 2),
                    "is_derp": False,
                }

    if transport == "tailnet" or host_ep["transport"] == "tailnet":
        return {
            "kind": "tailnet-direct",
            "label": "TS-DIR",
            "ip": canon_host,
            "port": rpc_port,
            "endpoint": f"{fmt_host}:{rpc_port}",
            "rdma": bool(rpc.get("rdma")),
            "rtt_ms": round(max(0.8, lat if lat > 0 else 2.5), 2),
            "is_derp": False,
        }
    return {
        "kind": "lan-direct",
        "label": "LAN",
        "ip": canon_host,
        "port": rpc_port,
        "endpoint": f"{fmt_host}:{rpc_port}",
        "rdma": bool(rpc.get("rdma")),
        "rtt_ms": round(max(0.4, lat if lat > 0 else 0.8), 2),
        "is_derp": False,
    }


def _evaluate_plan(
    *,
    strategy: str,
    model: dict[str, Any],
    items: list[dict[str, Any]],
    alloc_layers: list[int],
) -> dict[str, Any]:
    n_layers = int(model["n_layers"])
    total_req = float(model["total_gib"])
    gib_per_layer = total_req / n_layers
    allocations: list[dict[str, Any]] = []
    warnings: list[str] = []
    cursor = 0
    compute_ms = 0.0
    net_ms = 0.0
    used_nodes = 0
    total_cap = 0.0

    for item, count in zip(items, alloc_layers):
        node = item["node"]
        link = item["link"]
        budget = item["budget"]
        bw = item["bw"]
        if count <= 0:
            continue
        used_nodes += 1
        total_cap += budget
        delta_gib = round(count * gib_per_layer, 3)
        start_l = cursor
        end_l = cursor + count - 1
        cursor += count
        # Compute time per token approximates reading layer weights over DRAM/VRAM bandwidth.
        compute_ms += (delta_gib / max(bw, 1.0)) * 1000.0
        if not item["is_coordinator"]:
            net_ms += float(link["rtt_ms"])
        if link["is_derp"]:
            warnings.append(f"{node.get('name', node.get('host'))} uses DERP relay; expect severe RPC latency.")
        rpc = node.get("rpc") if isinstance(node.get("rpc"), dict) else {}
        rpc_active = bool(rpc.get("active", False))
        needs_rpc_start = (not item["is_coordinator"]) and (not rpc_active)
        if needs_rpc_start:
            warnings.append(f"Start RPC worker on {node.get('name', node.get('host'))} before loading split.")
        t_c = node.get("thermal_c")
        t_rej = node.get("thermal_reject_c")
        if isinstance(t_c, (int, float)) and isinstance(t_rej, (int, float)) and t_c >= t_rej:
            warnings.append(f"{node.get('name', node.get('host'))} is warm ({t_c:.1f}C >= {t_rej:.1f}C).")

        allocations.append({
            "node_id": node.get("id") or node.get("node_id") or "",
            "name": node.get("name") or node.get("host") or "",
            "host": node.get("host") or "",
            "rpc_endpoint": link["endpoint"],
            "is_coordinator": item["is_coordinator"],
            "layers_start": start_l,
            "layers_end": end_l,
            "layer_count": count,
            "tensor_split_weight": count / n_layers,
            "mem_before_free_gib": round(budget, 2),
            "mem_delta_gib": delta_gib,
            "mem_after_free_gib": round(max(0.0, budget - delta_gib), 2),
            "peak_bw_gbs": round(bw, 1),
            "link_label": link["label"],
            "link_rtt_ms": link["rtt_ms"],
            "rdma": bool(link["rdma"]),
            "rpc_active": rpc_active,
            "needs_rpc_start": needs_rpc_start,
        })

    # Add return hop from last remote worker back to coordinator for logits/sampling.
    if used_nodes > 1 and not allocations[-1]["is_coordinator"]:
        net_ms += float(allocations[-1]["link_rtt_ms"])

    tpot_ms = max(0.01, compute_ms + net_ms)
    est_tps = round(1000.0 / tpot_ms, 2)
    net_pct = round((net_ms / tpot_ms) * 100.0, 1) if tpot_ms > 0 else 0.0
    fits = (cursor == n_layers) and all(a["mem_delta_gib"] <= a["mem_before_free_gib"] + 0.05 for a in allocations)

    rpc_endpoints = [a["rpc_endpoint"] for a in allocations if not a["is_coordinator"]]
    # src/llama.cpp:276-285 parity: llama_prepare_model_devices() registers
    # [RPC_0, RPC_1, ..., local_GPU], so remote RPC allocations (in rpc_endpoints
    # order) come first and the coordinator's local allocation goes last.
    remote_allocs = [a for a in allocations if not a["is_coordinator"]]
    coord_allocs = [a for a in allocations if a["is_coordinator"]]
    ordered_for_llama = remote_allocs + coord_allocs
    ts_weights = [f"{a['tensor_split_weight']:.3f}" for a in ordered_for_llama]
    rpc_arg = ",".join(rpc_endpoints)
    tensor_split_arg = ",".join(ts_weights)
    is_split = len(allocations) > 1

    safe_model_name = _validate_model_name(model.get("name"))
    if is_split:
        serve_argv = [
            "sandrune", "serve", safe_model_name,
            "--alias", "split",
            "--rpc-nodes", rpc_arg,
            "--tensor-split", tensor_split_arg,
        ]
    else:
        serve_argv = ["sandrune", "serve", safe_model_name]
    serve_cmd = shlex.join(serve_argv)

    return {
        "plan_id": f"{strategy}-{used_nodes}n",
        "strategy": strategy,
        "recommended": False,
        "fits": fits,
        "is_split": is_split,
        "node_count": len(allocations),
        "est_tg_tps": est_tps,
        "est_tpot_ms": round(tpot_ms, 2),
        "network_overhead_pct": net_pct,
        "total_required_gib": round(total_req, 2),
        "total_capacity_gib": round(total_cap, 2),
        "allocations": allocations,
        "rpc_arg": rpc_arg,
        "tensor_split_arg": tensor_split_arg,
        "tensor_split_order": [a["name"] for a in ordered_for_llama],
        "split_mode": "layer",
        "serve_cmd": serve_cmd,
        "warnings": list(dict.fromkeys(warnings)),
    }


def _allocate_fill_fastest(items: list[dict[str, Any]], n_layers: int, gib_per_layer: float) -> list[int] | None:
    counts = [0] * len(items)
    remaining = n_layers
    order = sorted(
        range(len(items)),
        key=lambda i: (-items[i]["bw"], 0 if items[i]["is_coordinator"] else 1, items[i]["link"]["rtt_ms"]),
    )
    for idx in order:
        if remaining <= 0:
            break
        cap_layers = int(math.floor((items[idx]["budget"] * _SAFE_PACK_RATIO) / gib_per_layer))
        if cap_layers <= 0:
            continue
        take = min(remaining, cap_layers)
        counts[idx] = take
        remaining -= take
    return counts if remaining == 0 else None


def _allocate_weighted(
    items: list[dict[str, Any]],
    n_layers: int,
    gib_per_layer: float,
    weight_key: str,
) -> list[int] | None:
    caps = [int(math.floor((it["budget"] * _SAFE_PACK_RATIO) / gib_per_layer)) for it in items]
    if sum(caps) < n_layers:
        return None
    raw_w = [max(0.01, float(it[weight_key])) for it in items]
    counts = [0] * len(items)
    remaining = n_layers
    active = [i for i, c in enumerate(caps) if c > 0]
    while remaining > 0 and active:
        tot_w = sum(raw_w[i] for i in active)
        progressed = False
        for i in list(active):
            room = caps[i] - counts[i]
            if room <= 0:
                active.remove(i)
                continue
            share = max(1, int(math.floor((raw_w[i] / tot_w) * remaining)))
            take = min(room, share, remaining)
            if take > 0:
                counts[i] += take
                remaining -= take
                progressed = True
            if counts[i] >= caps[i]:
                active.remove(i)
            if remaining <= 0:
                break
        if not progressed:
            break
    if remaining > 0:
        for i in active:
            room = caps[i] - counts[i]
            take = min(room, remaining)
            counts[i] += take
            remaining -= take
            if remaining <= 0:
                break
    return counts if remaining == 0 else None


def plan_mesh_split(
    nodes: list[dict[str, Any]],
    model_spec: dict[str, Any],
    *,
    strategy: str = "auto",
    allow_derp: bool = False,
    max_nodes: int = 4,
    include_standby: bool = True,
    disabled_ids: set[str] | None = None,
    trusted_only: bool = True,
) -> dict[str, Any]:
    """
    Compute ranked ggml-rpc placement previews across discovered mesh nodes.
    Enforces mesh.is_trusted_mesh_node() by default (trusted_only=True) so
    untrusted LAN mDNS nodes are never auto-selected for unauthenticated ggml-rpc.
    """
    _validate_model_name(model_spec.get("name"))
    strat = str(strategy or "auto").strip().lower()
    if strat not in SPLIT_STRATEGIES:
        strat = "auto"
    disabled = disabled_ids or set()
    max_n = max(1, min(int(max_nodes), 16))
    n_layers = int(model_spec["n_layers"])
    total_req = float(model_spec["total_gib"])
    gib_per_layer = total_req / max(1, n_layers)

    eligible: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    derp_blocked_count = 0

    for node in nodes:
        name = str(node.get("name") or node.get("host") or "node")
        nid = str(node.get("id") or node.get("node_id") or "")
        role = str(node.get("role") or "tailnet-peer")
        if nid in disabled:
            excluded.append({"name": name, "reason": "drained"})
            continue
        if role == "client-only":
            excluded.append({"name": name, "reason": "client-only"})
            continue
        if role == "tailnet-peer":
            excluded.append({"name": name, "reason": "no_sandrune_beacon"})
            continue
        if node.get("status") == "offline":
            excluded.append({"name": name, "reason": "offline"})
            continue
        if role == "standby" and not include_standby:
            excluded.append({"name": name, "reason": "standby_excluded"})
            continue
        if trusted_only and not mesh.is_trusted_mesh_node(node):
            excluded.append({"name": name, "reason": "untrusted_node"})
            continue
        t_c = node.get("thermal_c")
        t_abt = node.get("thermal_abort_c")
        if isinstance(t_c, (int, float)) and isinstance(t_abt, (int, float)) and t_c >= t_abt:
            excluded.append({"name": name, "reason": f"thermal_abort ({t_c:.1f}C)"})
            continue
        budget = _effective_budget_gib(node)
        if budget <= 0.5:
            excluded.append({"name": name, "reason": "unknown_or_low_memory"})
            continue
        is_coord = bool(node.get("is_local"))
        try:
            link = select_best_rpc_link(node, is_coordinator=is_coord)
        except ValueError:
            excluded.append({"name": name, "reason": "invalid_endpoint"})
            continue
        if link["is_derp"] and not allow_derp:
            derp_blocked_count += 1
            excluded.append({"name": name, "reason": "derp_relay_blocked"})
            continue
        eligible.append({
            "node": node,
            "link": link,
            "budget": budget,
            "bw": _effective_bw_gbs(node),
            "is_coordinator": is_coord,
        })

    # Prefer local node as coordinator; fallback to highest-BW node.
    eligible.sort(key=lambda it: (0 if it["is_coordinator"] else 1, -it["bw"], it["link"]["rtt_ms"]))
    if eligible and not eligible[0]["is_coordinator"]:
        eligible[0]["is_coordinator"] = True
        eligible[0]["link"] = select_best_rpc_link(eligible[0]["node"], is_coordinator=True)
    pool = eligible[:max_n]

    plans: list[dict[str, Any]] = []

    # 1. Single-node short-circuit plan when one device fits cleanly.
    single_fits = [it for it in pool if (it["budget"] * _SAFE_PACK_RATIO) >= total_req]
    if single_fits:
        fastest = max(single_fits, key=lambda it: it["bw"])
        plans.append(_evaluate_plan(strategy="single-node", model=model_spec, items=[fastest], alloc_layers=[n_layers]))

    # 2. Multi-node strategies (only when >1 eligible node).
    if len(pool) >= 2:
        wanted = ("min-latency", "balanced-pipeline", "memory-weighted") if strat == "auto" else (strat,)
        for s_name in wanted:
            if s_name == "min-latency":
                alloc = _allocate_fill_fastest(pool, n_layers, gib_per_layer)
            elif s_name == "balanced-pipeline":
                alloc = _allocate_weighted(pool, n_layers, gib_per_layer, "bw")
            else:
                alloc = _allocate_weighted(pool, n_layers, gib_per_layer, "budget")
            if alloc is None:
                continue
            cand = _evaluate_plan(strategy=s_name, model=model_spec, items=pool, alloc_layers=alloc)
            # Straggler pruning: iteratively drop slowest remote node while remaining nodes fit and beat est_tg_tps.
            cur_pool = list(pool)
            cur_alloc = list(alloc)
            while len(cur_pool) >= 2 and s_name == "balanced-pipeline":
                non_zero_idx = [i for i, c in enumerate(cur_alloc) if c > 0]
                if len(non_zero_idx) <= 1:
                    break
                slowest_i = min(
                    (i for i in non_zero_idx if not cur_pool[i]["is_coordinator"]),
                    key=lambda i: cur_pool[i]["bw"] / (1.0 + cur_pool[i]["link"]["rtt_ms"]),
                    default=-1,
                )
                if slowest_i < 0:
                    break
                reduced = [cur_pool[i] for i in non_zero_idx if i != slowest_i]
                reduced_alloc = _allocate_weighted(reduced, n_layers, gib_per_layer, "bw")
                if reduced_alloc is None:
                    break
                reduced_plan = _evaluate_plan(strategy=s_name, model=model_spec, items=reduced, alloc_layers=reduced_alloc)
                if reduced_plan["est_tg_tps"] > cand["est_tg_tps"]:
                    excluded.append({"name": str(cur_pool[slowest_i]["node"].get("name", "")), "reason": "pruned_straggler"})
                    cand = reduced_plan
                    cur_pool = reduced
                    cur_alloc = reduced_alloc
                    continue
                break
            # Record any zero-layer nodes in min-latency/weighted plans honestly.
            for item, count in zip(pool, alloc):
                if count == 0 and s_name == "min-latency":
                    excluded.append({
                        "name": str(item["node"].get("name") or item["node"].get("host")),
                        "reason": "pruned_straggler",
                    })
            if not any(p["plan_id"] == cand["plan_id"] for p in plans):
                plans.append(cand)

    # Rank plans: prefer feasible, highest est_tg_tps, and prefer single-node on ties.
    plans.sort(key=lambda p: (0 if p["fits"] else 1, -p["est_tg_tps"], 0 if not p["is_split"] else 1))
    if strat != "auto":
        exact = [p for p in plans if p["strategy"] == strat]
        if exact:
            plans = exact + [p for p in plans if p["strategy"] != strat]

    recommended: dict[str, Any] | None = None
    if plans:
        plans[0]["recommended"] = True
        recommended = plans[0]

    # Deduplicate excluded list preserving first reason.
    dedup_excluded: list[dict[str, str]] = []
    seen_ex: set[str] = set()
    for ex in excluded:
        key = f"{ex['name']}:{ex['reason']}"
        if key not in seen_ex:
            seen_ex.add(key)
            dedup_excluded.append(ex)

    return {
        "model": model_spec,
        "strategy": strat,
        "allow_derp": bool(allow_derp),
        "derp_blocked_count": derp_blocked_count,
        "eligible_count": len(pool),
        "total_safe_budget_gib": round(sum(it["budget"] for it in pool), 2),
        "plans": plans,
        "recommended_plan": recommended,
        "excluded_nodes": dedup_excluded,
    }


def load_model_spec_from_env() -> dict[str, Any] | None:
    raw = os.environ.get("SANDRUNE_SPLIT_MODEL", "").strip()
    if not raw:
        return None
    try:
        return estimate_model_requirements(raw)
    except ValueError:
        return None


_GIB_BYTES = 1024 ** 3
_DEFAULT_RPC_PORT = 50052
_EXEC_SCHEMA = "sandrune.mesh_parallel_exec.v1"
_EXEC_STRATEGY_TO_MODE: dict[str, str] = {
    "auto": "auto",
    "local": "local",
    "single-node": "local",
    "pipeline": "pipeline",
    "rpc_split": "pipeline",
    "min-latency": "pipeline",
    "balanced-pipeline": "pipeline",
    "memory-weighted": "pipeline",
    "expert": "expert",
    "tensor": "tensor",
}


class RpcPreflightError(RuntimeError):
    """Raised when required ggml-rpc peers fail TCP preflight verification."""

    def __init__(
        self,
        message: str,
        *,
        dead_peers: list[dict[str, Any]] | None = None,
        probe_results: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.dead_peers = list(dead_peers or [])
        self.probe_results = dict(probe_results or {})


def _validate_probe_timeout(timeout: float) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError(f"probe timeout must be a number, got {type(timeout).__name__}")
    fv = float(timeout)
    if not math.isfinite(fv) or not (0.05 <= fv <= 30.0):
        raise ValueError(f"probe timeout must be finite and in [0.05, 30.0], got {timeout!r}")
    return fv


def _format_endpoint(host: str, port: int) -> str:
    fmt_h = f"[{host}]" if ":" in host else host
    return f"{fmt_h}:{port}"


def _parse_rpc_endpoint(entry: str | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(entry, Mapping):
        if "endpoint" in entry and entry["endpoint"] is not None:
            raw_unstripped = str(entry["endpoint"])
        elif "host" in entry and entry["host"] is not None:
            raw_host = str(entry["host"])
            if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_host):
                raise ValueError("RPC peer endpoint must not contain control characters")
            host = raw_host.strip()
            port_raw = entry.get("port", _DEFAULT_RPC_PORT)
            if isinstance(port_raw, bool) or not isinstance(port_raw, int) or not (1 <= port_raw <= 65535):
                raise ValueError(f"invalid RPC port {port_raw!r}")
            fmt_h = f"[{host}]" if ":" in host and not host.startswith("[") else host
            raw_unstripped = f"{fmt_h}:{port_raw}"
        else:
            raise ValueError("RPC peer mapping must include 'endpoint' or 'host'")
    elif isinstance(entry, str):
        raw_unstripped = entry
    else:
        raise ValueError(f"RPC peer endpoint must be str or mapping, got {type(entry).__name__}")

    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_unstripped):
        raise ValueError("RPC peer endpoint must not contain control characters")
    raw = raw_unstripped.strip()
    if not raw:
        raise ValueError("RPC peer endpoint must not be empty")
    if "://" in raw:
        raise ValueError(f"RPC peer endpoint must be host:port without URL scheme: {raw!r}")
    ep = mesh.parse_mesh_target(raw, default_port=_DEFAULT_RPC_PORT)
    return {
        "host": ep["host"],
        "port": ep["port"],
        "transport": ep["transport"],
        "endpoint": _format_endpoint(ep["host"], ep["port"]),
    }


def _tcp_probe_one(target: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    t0 = time.monotonic()
    pinned_ip = target["pinned_ip"]
    port = target["port"]
    try:
        with socket.create_connection((pinned_ip, port), timeout=timeout_s):
            rtt_ms = round((time.monotonic() - t0) * 1000.0, 3)
        return {
            "endpoint": target["endpoint"],
            "host": target["host"],
            "pinned_ip": pinned_ip,
            "port": port,
            "transport": target["transport"],
            "reachable": True,
            "rtt_ms": rtt_ms,
            "error": None,
        }
    except OSError as exc:
        return {
            "endpoint": target["endpoint"],
            "host": target["host"],
            "pinned_ip": pinned_ip,
            "port": port,
            "transport": target["transport"],
            "reachable": False,
            "rtt_ms": None,
            "error": str(exc),
        }


def probe_rpc_peers(
    endpoints: Sequence[str | Mapping[str, Any]],
    timeout: float = 1.5,
) -> dict[str, dict[str, Any]]:
    """
    Validate and TCP-probe ggml-rpc peer endpoints with a bounded timeout.

    Every endpoint is validated through mesh.classify_mesh_host() and DNS-pinned
    through mesh.resolve_and_pin_mesh_host() BEFORE opening any socket, so
    public internet, link-local / cloud metadata (169.254.0.0/16, fe80::/10),
    multicast, unspecified, and malformed endpoints raise ValueError fail-closed.
    """
    if isinstance(endpoints, (str, bytes, Mapping)) or not isinstance(endpoints, Sequence):
        raise ValueError("endpoints must be a sequence of host:port strings or mappings")
    timeout_s = _validate_probe_timeout(timeout)

    targets: list[dict[str, Any]] = []
    dns_failures: dict[str, dict[str, Any]] = {}
    seen: dict[str, None] = {}
    for raw in endpoints:
        parsed = _parse_rpc_endpoint(raw)
        key = parsed["endpoint"]
        if key in seen:
            continue
        seen[key] = None
        try:
            pinned = mesh.resolve_and_pin_mesh_host(parsed["host"], parsed["port"])
        except ValueError as exc:
            msg = str(exc)
            # Fail closed on host-policy/rebinding rejections; treat plain DNS
            # lookup misses as unreachable so --allow-fallback can drop them.
            if msg.startswith("failed to resolve mesh host "):
                dns_failures[key] = {
                    "endpoint": key,
                    "host": parsed["host"],
                    "pinned_ip": None,
                    "port": parsed["port"],
                    "transport": parsed["transport"],
                    "reachable": False,
                    "rtt_ms": None,
                    "error": msg,
                }
                continue
            raise
        targets.append({
            **parsed,
            "pinned_ip": pinned["pinned_ip"],
        })

    results_by_key: dict[str, dict[str, Any]] = dict(dns_failures)
    if len(targets) == 1:
        res = _tcp_probe_one(targets[0], timeout_s)
        results_by_key[res["endpoint"]] = res
    elif len(targets) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(targets))) as ex:
            futs = [ex.submit(_tcp_probe_one, tgt, timeout_s) for tgt in targets]
            for fut in futs:
                res = fut.result()
                results_by_key[res["endpoint"]] = res

    ordered: dict[str, dict[str, Any]] = {}
    for key in seen:
        ordered[key] = results_by_key[key]
    return ordered


def _sanitize_peer_id(raw: str, used: set[str]) -> str:
    cleaned = "".join(ch if (32 < ord(ch) < 127) else "-" for ch in raw.strip())
    if not cleaned:
        cleaned = "peer"
    candidate = cleaned
    suffix = 2
    while candidate in used:
        candidate = f"{cleaned}-{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _effective_link_bw_gbps(node: dict[str, Any], link: dict[str, Any], host_transport: str) -> float:
    raw = node.get("link_bw_gbps")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        fv = float(raw)
        if math.isfinite(fv) and fv > 0.0:
            return fv
    if host_transport == "loopback" or link.get("kind") == "loopback":
        return 100.0
    kind = str(link.get("kind") or "")
    if kind == "rdma":
        return 80.0
    if kind == "thunderbolt":
        return 40.0
    if kind in ("lan", "lan-direct"):
        return 10.0
    if kind == "tailnet-direct":
        return 1.0
    if kind == "tailnet-relay":
        return 0.1
    return 1.0


def _to_mesh_parallel_model(model_spec: Mapping[str, Any]) -> mesh_parallel.ModelSpec:
    n_layers = int(model_spec["n_layers"])
    if n_layers < 1:
        raise ValueError("model n_layers must be >= 1")
    weights_gib = float(model_spec["weights_gib"])
    if not math.isfinite(weights_gib) or weights_gib <= 0.0:
        raise ValueError("model weights_gib must be finite and > 0")
    kv_gib = float(model_spec.get("kv_gib", 0.0))
    overhead_gib = float(model_spec.get("overhead_gib", _OVERHEAD_GIB))
    if not (math.isfinite(kv_gib) and kv_gib >= 0.0 and math.isfinite(overhead_gib) and overhead_gib >= 0.0):
        raise ValueError("model kv_gib and overhead_gib must be finite and >= 0")

    weights_bytes = max(1, int(math.ceil(weights_gib * _GIB_BYTES)))
    kv_bytes_total = int(math.ceil(kv_gib * _GIB_BYTES))
    non_layer_bytes = int(math.ceil(overhead_gib * _GIB_BYTES))
    layer_bytes = max(1, int(math.ceil(weights_bytes / n_layers)))
    kv_bytes_per_layer = int(math.ceil(kv_bytes_total / n_layers)) if kv_bytes_total > 0 else 0
    hidden_raw = model_spec.get("hidden_bytes_per_token", 8192)
    hidden_bytes = int(hidden_raw) if isinstance(hidden_raw, int) and not isinstance(hidden_raw, bool) and hidden_raw >= 1 else 8192
    is_moe = bool(model_spec.get("is_moe", False))
    n_experts = int(model_spec.get("n_experts", 0)) if is_moe else 0
    active_experts = int(model_spec.get("active_experts", 0)) if is_moe else 0

    return mesh_parallel.ModelSpec(
        n_layers=n_layers,
        layer_bytes=layer_bytes,
        non_layer_bytes=non_layer_bytes,
        kv_bytes_per_layer=kv_bytes_per_layer,
        hidden_bytes_per_token=hidden_bytes,
        is_moe=is_moe,
        n_experts=n_experts,
        active_experts=active_experts,
    )


def _format_exec_tensor_split(raw_weights: Sequence[float]) -> list[str]:
    # Single 4-decimal rounding keeps |sum - 1.0| <= k * 5e-5 (<= 5e-4 for k <= 10).
    return [f"{w:.4f}" for w in raw_weights]


def _build_failover_order(failover_by_peer: Mapping[str, Mapping[str, Any]]) -> list[str]:
    feasible = [
        (float(info.get("step_ms", float("inf"))), pid)
        for pid, info in failover_by_peer.items()
        if info.get("feasible") is True
    ]
    feasible.sort(key=lambda pair: (pair[0], pair[1]))
    return [pid for _, pid in feasible]


def build_parallel_exec_plan(
    nodes: Sequence[Mapping[str, Any]],
    model_spec: Mapping[str, Any],
    *,
    strategy: str = "auto",
    act_quant: str = "q8_0",
    allow_derp: bool = False,
    allow_fallback: bool = False,
    verify_peers: bool = False,
    probe_timeout_s: float = 1.5,
    stage_timeout_ms: float = mesh_parallel.DEFAULT_STAGE_TIMEOUT_MS,
    max_nodes: int = 4,
    include_standby: bool = True,
    disabled_ids: set[str] | None = None,
    trusted_only: bool = True,
    llama_server_bin: str = "llama-server",
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Build a runnable ggml-rpc execution plan using SV-04 (mesh_parallel.py).

    Validates all candidate RPC peer hosts through mesh.classify_mesh_host()
    (rejecting public internet, link-local / metadata, multicast, and malformed
    hosts fail-closed). When verify_peers=True, runs bounded TCP probes on
    planned remote RPC endpoints and fails closed unless allow_fallback=True
    (in which case dead peers are dropped and SV-04 re-plans on survivors).
    """
    safe_model_name = _validate_model_name(model_spec.get("name"))
    strat = str(strategy or "auto").strip().lower()
    if strat not in _EXEC_STRATEGY_TO_MODE:
        raise ValueError(f"unsupported split strategy: {strategy!r}")
    mp_mode = _EXEC_STRATEGY_TO_MODE[strat]
    _validate_probe_timeout(probe_timeout_s)
    max_n = max(1, min(int(max_nodes), 16))
    reserve_frac = round(1.0 - _SAFE_PACK_RATIO, 6)
    disabled = disabled_ids or set()
    mp_model = _to_mesh_parallel_model(model_spec)

    if any(ord(ch) < 32 or ord(ch) == 127 for ch in str(llama_server_bin or "")):
        raise ValueError("llama_server_bin must not contain control characters")
    bin_str = str(llama_server_bin or "llama-server").strip() or "llama-server"

    raw_model_target = str(model_path).strip() if model_path is not None and str(model_path).strip() else safe_model_name
    safe_model_target = _validate_model_name(raw_model_target)

    eligible: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    derp_blocked_count = 0
    used_peer_ids: set[str] = set()

    for raw_node in nodes:
        node = dict(raw_node)
        name = str(node.get("name") or node.get("host") or "node")
        nid = str(node.get("id") or node.get("node_id") or "")
        role = str(node.get("role") or "tailnet-peer")
        if nid in disabled:
            excluded.append({"name": name, "reason": "drained"})
            continue
        if role == "client-only":
            excluded.append({"name": name, "reason": "client-only"})
            continue
        if role == "tailnet-peer":
            excluded.append({"name": name, "reason": "no_sandrune_beacon"})
            continue
        if node.get("status") == "offline":
            excluded.append({"name": name, "reason": "offline"})
            continue
        if role == "standby" and not include_standby:
            excluded.append({"name": name, "reason": "standby_excluded"})
            continue
        if trusted_only and not mesh.is_trusted_mesh_node(node):
            excluded.append({"name": name, "reason": "untrusted_node"})
            continue
        t_c = node.get("thermal_c")
        t_abt = node.get("thermal_abort_c")
        if isinstance(t_c, (int, float)) and isinstance(t_abt, (int, float)) and t_c >= t_abt:
            excluded.append({"name": name, "reason": f"thermal_abort ({t_c:.1f}C)"})
            continue
        budget = _effective_budget_gib(node)
        if budget <= 0.5:
            excluded.append({"name": name, "reason": "unknown_or_low_memory"})
            continue

        is_local = bool(node.get("is_local"))
        # Validate non-local hosts strictly; let ValueError propagate fail-closed
        # for public internet, metadata (169.254.0.0/16), or malformed hosts.
        link = select_best_rpc_link(node, is_coordinator=is_local)
        if link["is_derp"] and not allow_derp:
            derp_blocked_count += 1
            excluded.append({"name": name, "reason": "derp_relay_blocked"})
            continue

        _, host_transport = mesh.classify_mesh_host(str(link["ip"]))
        peer_id = _sanitize_peer_id(nid or name or str(link["endpoint"]), used_peer_ids)
        bw_gbps = _effective_bw_gbs(node)
        link_bw_gbps = _effective_link_bw_gbps(node, link, host_transport)
        rtt_ms = max(0.0, float(link["rtt_ms"]))
        mp_peer = mesh_parallel.MeshPeer(
            peer_id=peer_id,
            free_vram_bytes=max(1, int(math.floor(budget * _GIB_BYTES))),
            mem_bw_gbps=max(0.01, bw_gbps),
            link_bw_gbps=link_bw_gbps,
            link_rtt_ms=rtt_ms,
            healthy=True,
        )
        eligible.append({
            "peer_id": peer_id,
            "node": node,
            "name": name,
            "link": link,
            "budget": budget,
            "bw": bw_gbps,
            "is_local": is_local,
            "mp_peer": mp_peer,
        })

    if not eligible:
        raise ValueError("INFEASIBLE_CLUSTER: no eligible SandRunes nodes available")

    eligible.sort(key=lambda it: (0 if it["is_local"] else 1, -it["bw"], it["link"]["rtt_ms"], it["peer_id"]))
    pool = eligible[:max_n]
    by_peer_id: dict[str, dict[str, Any]] = {it["peer_id"]: it for it in pool}
    mp_peers = [it["mp_peer"] for it in pool]

    plan = mesh_parallel.plan_mesh_parallel(
        mp_peers,
        mp_model,
        mode=mp_mode,
        act_quant=act_quant,
        reserve_frac=reserve_frac,
        stage_timeout_ms=stage_timeout_ms,
    )

    probe_results: dict[str, dict[str, Any]] = {}
    dropped_peers: list[dict[str, Any]] = []
    dead_peer_ids: set[str] = set()

    if verify_peers:
        for _ in range(len(pool) + 1):
            remote_stages = [
                st for st in plan.stages
                if not by_peer_id[str(st["peer_id"])]["is_local"]
            ]
            to_probe = [
                by_peer_id[str(st["peer_id"])]["link"]["endpoint"]
                for st in remote_stages
                if by_peer_id[str(st["peer_id"])]["link"]["endpoint"] not in probe_results
            ]
            if to_probe:
                probe_results.update(probe_rpc_peers(to_probe, timeout=probe_timeout_s))

            dead_in_plan: list[dict[str, Any]] = []
            for st in remote_stages:
                pid = str(st["peer_id"])
                entry = by_peer_id[pid]
                ep = entry["link"]["endpoint"]
                pr = probe_results.get(ep)
                if pr is None or not pr.get("reachable"):
                    dead_in_plan.append({
                        "peer_id": pid,
                        "name": entry["name"],
                        "endpoint": ep,
                        "error": pr.get("error") if pr else "not probed",
                    })
            if not dead_in_plan:
                break
            if not allow_fallback:
                names = ", ".join(f"{d['name']}({d['endpoint']})" for d in dead_in_plan)
                raise RpcPreflightError(
                    f"RPC preflight failed: unreachable peer(s): {names} (pass --allow-fallback to re-plan)",
                    dead_peers=dead_in_plan,
                    probe_results=probe_results,
                )
            for d in dead_in_plan:
                dead_peer_ids.add(d["peer_id"])
                dropped_peers.append(d)
                excluded.append({"name": d["name"], "reason": "rpc_unreachable"})

            surviving = [p for p in mp_peers if p.peer_id not in dead_peer_ids]
            if not surviving:
                raise RpcPreflightError(
                    "INFEASIBLE_CLUSTER: all candidate RPC peers are unreachable",
                    dead_peers=dropped_peers,
                    probe_results=probe_results,
                )
            if len(dead_in_plan) == 1 and len(dead_peer_ids) == 1:
                plan = plan.failover_plan(dead_in_plan[0]["peer_id"])
            else:
                plan = mesh_parallel.plan_mesh_parallel(
                    surviving,
                    mp_model,
                    mode="auto",
                    act_quant=act_quant,
                    reserve_frac=reserve_frac,
                    stage_timeout_ms=stage_timeout_ms,
                )

    # Emit --rpc and --tensor-split in llama_prepare_model_devices() order:
    # [RPC_0, RPC_1, ..., local_GPU].
    remote_stage_pairs = [
        (st, by_peer_id[str(st["peer_id"])])
        for st in plan.stages
        if not by_peer_id[str(st["peer_id"])]["is_local"]
    ]
    local_stage_pairs = [
        (st, by_peer_id[str(st["peer_id"])])
        for st in plan.stages
        if by_peer_id[str(st["peer_id"])]["is_local"]
    ]
    ordered_pairs = remote_stage_pairs + local_stage_pairs

    rpc_endpoints = [entry["link"]["endpoint"] for _, entry in remote_stage_pairs]
    rpc_arg = ",".join(rpc_endpoints)
    is_split = bool(rpc_endpoints)

    n_layers = mp_model.n_layers
    total_assigned = max(1, sum(int(st["assigned_vram_bytes"]) for st, _ in ordered_pairs))
    raw_weights: list[float] = []
    for st, _ in ordered_pairs:
        if plan.mode == "pipeline":
            raw_weights.append(int(st["layer_count"]) / n_layers)
        elif plan.mode == "local" and len(ordered_pairs) == 1:
            raw_weights.append(1.0)
        else:
            raw_weights.append(int(st["assigned_vram_bytes"]) / total_assigned)

    ts_weights = _format_exec_tensor_split(raw_weights) if is_split else []
    tensor_split_arg = ",".join(ts_weights)
    split_mode = "row" if plan.mode == "tensor" else "layer"

    llama_server_argv = [bin_str, "-m", safe_model_target]
    n_ctx_raw = model_spec.get("n_ctx")
    if isinstance(n_ctx_raw, int) and not isinstance(n_ctx_raw, bool) and n_ctx_raw >= 1:
        llama_server_argv.extend(["-c", str(n_ctx_raw)])
    if is_split:
        llama_server_argv.extend([
            "--rpc", rpc_arg,
            "--tensor-split", tensor_split_arg,
            "--split-mode", split_mode,
        ])

    allocations: list[dict[str, Any]] = []
    for idx, (st, entry) in enumerate(ordered_pairs):
        ep = entry["link"]["endpoint"]
        probe = probe_results.get(ep)
        raw_w = raw_weights[idx]
        allocations.append({
            "peer_id": entry["peer_id"],
            "node_id": entry["node"].get("id") or entry["node"].get("node_id") or "",
            "name": entry["name"],
            "host": entry["node"].get("host") or "",
            "rpc_endpoint": ep,
            "is_local": entry["is_local"],
            "role": str(st["role"]),
            "layers_start": int(st["layers_start"]),
            "layers_end": int(st["layers_end"]),
            "layer_count": int(st["layer_count"]),
            "tensor_split_weight": raw_w,
            "assigned_vram_bytes": int(st["assigned_vram_bytes"]),
            "usable_vram_bytes": int(st["usable_vram_bytes"]),
            "free_after_bytes": int(st["free_after_bytes"]),
            "link_label": entry["link"]["label"],
            "link_rtt_ms": entry["link"]["rtt_ms"],
            "reachable": probe["reachable"] if probe is not None else None,
        })

    warnings = list(plan.warnings)
    if dropped_peers:
        warnings.append(
            "Dropped unreachable RPC peer(s): "
            + ", ".join(f"{d['name']}({d['endpoint']})" for d in dropped_peers)
        )
    if plan.stage_timeout_exceeded:
        warnings.append("Link budget exceeded stage_timeout_ms.")

    dedup_excluded: list[dict[str, str]] = []
    seen_ex: set[str] = set()
    for ex in excluded:
        key = f"{ex['name']}:{ex['reason']}"
        if key not in seen_ex:
            seen_ex.add(key)
            dedup_excluded.append(ex)

    link_budget = {
        "act_quant": plan.act_quant,
        "act_bytes_per_hop": plan.act_bytes_per_hop,
        "total_wire_bytes_per_token": plan.total_wire_bytes_per_token,
        "network_ms": round(plan.network_ms, 6),
        "compute_ms": round(plan.compute_ms, 6),
        "step_ms": round(plan.step_ms, 6),
        "stage_timeout_ms": plan.stage_timeout_ms,
        "stage_timeout_exceeded": plan.stage_timeout_exceeded,
        "ok": not plan.stage_timeout_exceeded,
    }

    return {
        "schema": _EXEC_SCHEMA,
        "model": dict(model_spec),
        "strategy": "rpc_split" if is_split else "local",
        "parallel_mode": plan.mode,
        "requested_strategy": strat,
        "is_split": is_split,
        "is_failover": bool(dropped_peers),
        "dropped_peers": dropped_peers,
        "failover_order": _build_failover_order(plan.failover_by_peer),
        "failover_by_peer": {k: dict(v) for k, v in plan.failover_by_peer.items()},
        "link_budget": link_budget,
        "verify_peers": bool(verify_peers),
        "probe_results": probe_results,
        "allow_fallback": bool(allow_fallback),
        "allow_derp": bool(allow_derp),
        "derp_blocked_count": derp_blocked_count,
        "est_tg_tps": round(plan.tokens_per_sec, 2),
        "est_tpot_ms": round(plan.step_ms, 2),
        "rpc_endpoints": rpc_endpoints,
        "rpc_arg": rpc_arg,
        "tensor_split_arg": tensor_split_arg,
        "tensor_split_order": [entry["name"] for _, entry in ordered_pairs],
        "split_mode": split_mode,
        "llama_server_argv": llama_server_argv,
        "exec_cmd": shlex.join(llama_server_argv),
        "allocations": allocations,
        "excluded_nodes": dedup_excluded,
        "warnings": list(dict.fromkeys(warnings)),
        "parallel_plan": plan.to_dict(),
    }
