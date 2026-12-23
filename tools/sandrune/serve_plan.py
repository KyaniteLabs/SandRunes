#!/usr/bin/env python3
"""Pure serve-plan resolution helpers for `sandrune serve`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ServeDispatchMode:
    """Resolved execution mode for `sandrune serve` across OS platforms."""

    mode: str  # foreground | launchd | windows_ps1 | systemd
    implicit_foreground_note: str | None = None


def resolve_serve_dispatch_mode(
    *,
    platform: str,
    foreground: bool,
    dry_run: bool,
    launchd: bool,
    has_systemctl: bool,
) -> ServeDispatchMode:
    """Choose how `sandrune serve` executes; macOS defaults interactively to foreground."""
    if foreground:
        return ServeDispatchMode(mode="foreground")
    if platform == "win32":
        return ServeDispatchMode(mode="windows_ps1")
    if platform == "darwin" and launchd:
        return ServeDispatchMode(mode="launchd")
    if platform == "darwin" and not dry_run and not has_systemctl:
        return ServeDispatchMode(
            mode="foreground",
            implicit_foreground_note=(
                "Note: running in --foreground mode on macOS "
                "(pass --launchd --start for a background LaunchAgent)."
            ),
        )
    return ServeDispatchMode(mode="systemd")


def resolve_serve_plan(
    *,
    platform: str,
    foreground: bool,
    dry_run: bool,
    launchd: bool,
    has_systemctl: bool,
    toml_recipe: dict[str, Any] | None = None,
    requested_ctx: int | None = None,
    requested_kv_type: str | None = None,
    requested_alias: str | None = None,
    requested_port: int | None = None,
) -> dict[str, Any]:
    """Combine dispatch mode with optional TOML recipe defaults without mutating global state."""
    dispatch = resolve_serve_dispatch_mode(
        platform=platform,
        foreground=foreground,
        dry_run=dry_run,
        launchd=launchd,
        has_systemctl=has_systemctl,
    )
    kv_block = (toml_recipe or {}).get("quant_and_kv", {}) if isinstance(toml_recipe, dict) else {}
    srv_block = (toml_recipe or {}).get("server", {}) if isinstance(toml_recipe, dict) else {}
    ctx = requested_ctx if requested_ctx is not None else kv_block.get("ctx_size")
    kv_type = requested_kv_type if requested_kv_type is not None else kv_block.get("kv_cache_k")
    alias = requested_alias if requested_alias is not None else srv_block.get("alias")
    port = requested_port if requested_port is not None else srv_block.get("port")
    return {
        "mode": dispatch.mode,
        "implicit_foreground_note": dispatch.implicit_foreground_note,
        "ctx": ctx,
        "kv_type": kv_type,
        "alias": alias,
        "port": port,
        "recipe_id": ((toml_recipe or {}).get("recipe") or {}).get("id") if isinstance(toml_recipe, dict) else None,
    }
