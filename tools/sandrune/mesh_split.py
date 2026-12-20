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

import math
import os
from pathlib import Path
import re
import shlex
import sys
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import mesh  # noqa: E402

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
            "tensor_split_weight": round(count / n_layers, 4),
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
