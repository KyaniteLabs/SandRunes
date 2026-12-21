#!/usr/bin/env python3
"""Generate ready-to-apply Hermes -> SandRunes :8088 local fleet routing config.

Routes pruned Hermes background seats through the SandRunes mesh router (:8088)
with `X-Sandrune-Priority: batch` so live interactive desk sessions (Pi / T3)
always preempt background Hermes work via PriorityGate. Read-only generator:
never mutates live Hermes gateway configs automatically.
"""
from __future__ import annotations

import argparse
import json
from typing import Any

SCHEMA = "sandrune.hermes_local_router.v1"

DEFAULT_8_SEATS: tuple[dict[str, str], ...] = (
    {"seat": "engineering", "tier": "heavy_code", "model": "qwen4-35b-a3b", "priority": "batch"},
    {"seat": "platform", "tier": "heavy_code", "model": "qwen4-35b-a3b", "priority": "batch"},
    {"seat": "chief-scientist", "tier": "heavy_code", "model": "cascade-3-30b-a3b", "priority": "batch"},
    {"seat": "security", "tier": "review", "model": "cascade-3-30b-a3b", "priority": "batch"},
    {"seat": "product", "tier": "routine", "model": "cascade-3-30b-a3b", "priority": "batch"},
    {"seat": "design", "tier": "routine", "model": "cascade-3-30b-a3b", "priority": "batch"},
    {"seat": "growth-comms", "tier": "routine", "model": "cascade-3-30b-a3b", "priority": "batch"},
    {"seat": "cco", "tier": "routine", "model": "cascade-3-30b-a3b", "priority": "batch"},
)


def build_hermes_routing_plan(
    *,
    router_url: str = "http://100.74.110.12:8088/v1",
    seats: list[dict[str, str]] | None = None,
    d1_distiller_url: str = "http://100.75.187.127:46492",
    fallback_cloud: str = "zai/glm-5.4",
) -> dict[str, Any]:
    seat_rows = list(seats) if seats is not None else [dict(s) for s in DEFAULT_8_SEATS]
    provider_block = {
        "sandrune-fleet-batch": {
            "api": router_url.rstrip("/"),
            "transport": "chat_completions",
            "api_key_env": "SANDRUNE_ROUTER_TOKEN",
            "extra_headers": {
                "X-Sandrune-Priority": "batch",
                "X-Mesh-Client": "hermes-batch",
            },
            "models": {
                "qwen4-35b-a3b": {"context_length": 32768},
                "cascade-3-30b-a3b": {"context_length": 65536},
            },
            "request_timeout_seconds": 180,
            "fallback": fallback_cloud,
        }
    }
    return {
        "schema": SCHEMA,
        "router_url": router_url.rstrip("/"),
        "d1_distiller_url": d1_distiller_url.rstrip("/"),
        "seat_count": len(seat_rows),
        "desk_preemption_header": {"X-Sandrune-Priority": "interactive"},
        "batch_header": {"X-Sandrune-Priority": "batch"},
        "provider_snippet": provider_block,
        "seats": seat_rows,
        "notes": [
            "Read-only plan: apply manually during an approved Hermes maintenance window.",
            "Desk Pi/T3 traffic sends X-Sandrune-Priority: interactive (P0) and preempts Hermes batch (P2).",
            "Do not touch :8791/:8793/:9120/:18790 without maintenance window approval.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate Hermes 8-seat local SandRunes :8088 routing plan")
    ap.add_argument("--router-url", default="http://100.74.110.12:8088/v1")
    ap.add_argument("--d1-url", default="http://100.75.187.127:46492")
    ap.add_argument("--fallback", default="zai/glm-5.4")
    ap.add_argument("--json", action="store_true", help="Emit JSON plan")
    args = ap.parse_args(argv)
    plan = build_hermes_routing_plan(
        router_url=args.router_url,
        d1_distiller_url=args.d1_url,
        fallback_cloud=args.fallback,
    )
    print(json.dumps(plan, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
