#!/usr/bin/env python3
"""Generate ready-to-apply Hermes -> SandRunes :8088 local fleet routing config."""
from __future__ import annotations

import argparse
import os
from typing import Any

from pathlib import Path
import sys
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.hermes_local_router.v1"
DEFAULT_8_SEATS: tuple[dict[str, str], ...] = tuple(_pb.load_planner_catalog("hermes_local_router_default_8_seats"))


def build_hermes_routing_plan(
    *,
    router_url: str | None = None,
    seats: list[dict[str, str]] | None = None,
    d1_distiller_url: str | None = None,
    fallback_cloud: str = "zai/glm-5.4",
) -> dict[str, Any]:
    resolved_router_url = (router_url or os.environ.get("SANDRUNE_ROUTER_URL") or "http://127.0.0.1:8088/v1").rstrip("/")
    resolved_d1_url = (d1_distiller_url or os.environ.get("SANDRUNE_D1_URL") or "http://127.0.0.1:46492").rstrip("/")
    seat_rows = list(seats) if seats is not None else [dict(s) for s in DEFAULT_8_SEATS]
    return {
        "schema": SCHEMA,
        "router_url": resolved_router_url,
        "d1_distiller_url": resolved_d1_url,
        "seat_count": len(seat_rows),
        "desk_preemption_header": {"X-Sandrune-Priority": "interactive"},
        "batch_header": {"X-Sandrune-Priority": "batch"},
        "provider_snippet": {
            "sandrune-fleet-batch": {
                "api": resolved_router_url,
                "transport": "chat_completions",
                "api_key_env": "SANDRUNE_ROUTER_TOKEN",
                "extra_headers": {"X-Sandrune-Priority": "batch", "X-Sandrune-Client": "agent-batch"},
                "models": {
                    "qwen4-35b-a3b": {"context_length": 32768},
                    "cascade-3-30b-a3b": {"context_length": 65536},
                },
                "request_timeout_seconds": 180,
                "fallback": fallback_cloud,
            }
        },
        "seats": seat_rows,
        "notes": [
            "Read-only plan: apply manually during an approved maintenance window.",
            "Interactive client traffic sends X-Sandrune-Priority: interactive (P0) and preempts batch traffic (P2).",
            "Do not restart protected background services without maintenance window approval.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate Hermes 8-seat local SandRunes :8088 routing plan")
    ap.add_argument("--router-url", default=os.environ.get("SANDRUNE_ROUTER_URL", "http://127.0.0.1:8088/v1"))
    ap.add_argument("--d1-url", default=os.environ.get("SANDRUNE_D1_URL", "http://127.0.0.1:46492"))
    ap.add_argument("--fallback", default="zai/glm-5.4")
    ap.add_argument("--json", action="store_true", help="Emit JSON plan")
    args = ap.parse_args(argv)
    print(_pb.dumps_strict_json(build_hermes_routing_plan(
        router_url=args.router_url, d1_distiller_url=args.d1_url, fallback_cloud=args.fallback,
    )))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
