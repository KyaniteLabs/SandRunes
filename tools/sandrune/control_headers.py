#!/usr/bin/env python3
"""Canonical X-Sandrune-* control-plane headers and priority normalization."""

from __future__ import annotations

from typing import Mapping

HDR_PRIORITY = "X-Sandrune-Priority"
HDR_ROUTE = "X-Sandrune-Route"
HDR_CLIENT = "X-Sandrune-Client"
HDR_TASK_CLASS = "X-Sandrune-Task-Class"
HDR_ROUTED_MODEL = "X-Sandrune-Routed-Model"
HDR_SYSTEMONE_MS = "X-Sandrune-Systemone-Ms"

LEGACY_HDR_PRIORITY = "X-Mesh-Priority"
LEGACY_HDR_ROUTE = "X-Mesh-Route"
LEGACY_HDR_CLIENT = "X-Mesh-Client"

PRIORITY_ALIASES: dict[str, str] = {
    "P0": "P0",
    "INTERACTIVE": "P0",
    "DESK": "P0",
    "URGENT": "P0",
    "CHAT": "P0",
    "HIGH": "P0",
    "P1": "P1",
    "NORMAL": "P1",
    "DEFAULT": "P1",
    "MEDIUM": "P1",
    "P2": "P2",
    "BATCH": "P2",
    "BACKGROUND": "P2",
    "LOW": "P2",
    "AGENT_BATCH": "P2",
    "AUTOMATION": "P2",
}


def read_header(headers: Mapping[str, str], canonical: str, *legacy: str) -> str | None:
    """Read canonical header first, falling back to legacy aliases case-sensitively via Mapping.get."""
    val = headers.get(canonical)
    if val is not None and str(val).strip():
        return str(val).strip()
    for alias in legacy:
        lval = headers.get(alias)
        if lval is not None and str(lval).strip():
            return str(lval).strip()
    return None


def normalize_priority(raw: str | None) -> str:
    """Normalize X-Sandrune-Priority (or legacy X-Mesh-Priority) into P0, P1, or P2."""
    if not raw:
        return "P1"
    return PRIORITY_ALIASES.get(str(raw).strip().upper(), "P1")
