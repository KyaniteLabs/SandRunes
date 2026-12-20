#!/usr/bin/env python3
"""
Shared helpers for the SandRunes Web GUI mesh surface (consumed by ui_server.py).

Pure Python 3 standard library. Keeps session-token + login-throttle state and the
Smart Fleet Router candidate resolution out of the HTTP handler so both can be
unit-tested without binding a socket:

  * AutoRouteCandidate          -- typed replacement for the 7-tuple routed candidate
  * SessionTokenStore           -- 12 h expiring + revocable UI session cookies and
                                   per-peer-IP failed-login throttling (caller answers 403)
  * resolve_control_token_for_node -- saved-peer / local control token lookup
  * build_auto_route_candidates -- trusted-only, IP-pinned, token-quarantine-skipping
                                   candidate list for ``peer_id == "__auto__"``
"""

from __future__ import annotations

import hmac
import secrets
import threading
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any

SESSION_TTL_S = 43200.0
SESSION_MAX_ACTIVE = 64
LOGIN_MAX_FAILURES = 10
LOGIN_WINDOW_S = 60.0
_FAILURE_IP_CAP = 4096


@dataclass(frozen=True)
class AutoRouteCandidate:
    """One pinned, ranked mesh candidate for an auto-routed chat completion."""

    pinned: dict[str, Any]
    target: urllib.parse.SplitResult
    token: str | None
    node_id: str
    name: str
    link_mode: str
    model: str


class SessionTokenStore:
    """Thread-safe expiring session tokens plus per-IP failed-login throttling.

    The store never decides HTTP status codes. Callers answer ``403`` for a
    throttled peer (never 429) so rate limiting is indistinguishable from any
    other forbidden request.
    """

    def __init__(
        self,
        *,
        ttl_s: float = SESSION_TTL_S,
        max_active: int = SESSION_MAX_ACTIVE,
        max_failures: int = LOGIN_MAX_FAILURES,
        window_s: float = LOGIN_WINDOW_S,
    ) -> None:
        self._ttl_s = max(1.0, float(ttl_s))
        self._max_active = max(1, int(max_active))
        self._max_failures = max(1, int(max_failures))
        self._window_s = max(0.001, float(window_s))
        self._lock = threading.Lock()
        self._sessions: dict[str, float] = {}
        self._failures: dict[str, list[float]] = {}

    def _purge_sessions_locked(self, now: float) -> None:
        for tok in [k for k, exp in self._sessions.items() if exp <= now]:
            self._sessions.pop(tok, None)

    def make_cookie(self) -> str:
        tok = secrets.token_urlsafe(32)
        now = time.monotonic()
        with self._lock:
            self._purge_sessions_locked(now)
            while len(self._sessions) >= self._max_active:
                self._sessions.pop(next(iter(self._sessions)), None)
            self._sessions[tok] = now + self._ttl_s
        return tok

    def verify_cookie(self, value: str) -> bool:
        clean = value.strip()
        if not clean:
            return False
        now = time.monotonic()
        with self._lock:
            self._purge_sessions_locked(now)
            return any(hmac.compare_digest(clean, active) for active in self._sessions)

    def revoke_cookie(self, value: str) -> None:
        clean = value.strip()
        if not clean:
            return
        with self._lock:
            for active in list(self._sessions):
                if hmac.compare_digest(clean, active):
                    self._sessions.pop(active, None)

    @staticmethod
    def _ip_key(ip: str) -> str:
        return str(ip or "").split("%", 1)[0].strip()

    def record_failure(self, ip: str) -> None:
        key = self._ip_key(ip)
        if not key:
            return
        now = time.monotonic()
        with self._lock:
            hits = [t for t in self._failures.get(key, []) if (now - t) < self._window_s]
            hits.append(now)
            self._failures[key] = hits
            if len(self._failures) > _FAILURE_IP_CAP:
                for stale in [k for k, v in self._failures.items() if not v or (now - v[-1]) >= self._window_s]:
                    self._failures.pop(stale, None)

    def is_throttled(self, ip: str) -> bool:
        key = self._ip_key(ip)
        if not key:
            return False
        now = time.monotonic()
        with self._lock:
            hits = self._failures.get(key)
            if not hits:
                return False
            recent = [t for t in hits if (now - t) < self._window_s]
            if not recent:
                self._failures.pop(key, None)
                return False
            self._failures[key] = recent
            return len(recent) >= self._max_failures

    def reset_ip(self, ip: str) -> None:
        key = self._ip_key(ip)
        if not key:
            return
        with self._lock:
            self._failures.pop(key, None)


def resolve_control_token_for_node(
    node: dict[str, Any],
    pinned: dict[str, Any],
    mesh_mod: Any,
    node_mod: Any = None,
) -> tuple[str | None, bool, str | None]:
    """Resolve the beacon control token for ``node`` bound to the already pinned endpoint.

    Saved peers match on host + scheme + beacon port. A saved entry without a
    beacon port matches on serve port, or on the mere presence of a control token
    when the node answers on the default beacon port. Local nodes fall back to the
    node daemon's own ``control_token``.

    Returns ``(token, quarantined, error_code)``; ``error_code`` is one of
    ``"token_quarantined"`` / ``"control_token_required"`` or ``None`` on success.
    """
    bport = int(node.get("beacon_port") or mesh_mod.MESH_NODE_DEFAULT_PORT)
    node_port = int(node.get("port", 8080))
    node_host = str(node.get("host") or "").lower()
    node_scheme = str(node.get("scheme", "http")).lower()
    for sp in mesh_mod.load_saved_peers():
        sp_bport = sp.get("beacon_port")
        if sp_bport is not None:
            sp_port_ok = int(sp_bport) == bport
        else:
            sp_port_ok = int(sp.get("port", 8080)) == node_port or (
                bport == mesh_mod.MESH_NODE_DEFAULT_PORT and bool(sp.get("control_token"))
            )
        if (
            sp["host"].lower() != node_host
            or str(sp.get("scheme", "http")).lower() != node_scheme
            or not sp_port_ok
        ):
            continue
        tok, quarantined = mesh_mod._resolve_control_token_for_pinned(sp, pinned)
        if quarantined:
            return None, True, "token_quarantined"
        if tok:
            return str(tok), False, None
    if node.get("is_local") and node_mod is not None:
        ncfg = node_mod.load_node_config()
        if ncfg.get("control_token"):
            return str(ncfg["control_token"]), False, None
    return None, False, "control_token_required"


def build_auto_route_candidates(
    cands: list[dict[str, Any]],
    *,
    model_name: str,
    mesh_mod: Any,
    trusted_only: bool = True,
) -> list[AutoRouteCandidate]:
    """Pin and tokenize ranked mesh nodes for an auto-routed chat completion.

    ``is_trusted_mesh_node`` is enforced by default: auto-routing (plain chat
    included) only fails over across loopback/local/saved peers and verified
    Tailnet peers, so unverified LAN mDNS peers and fake LAN beacons can never
    receive prompts. Callers may pass ``trusted_only=False`` only for explicit
    paths that intentionally admit untrusted LAN peers. Any candidate whose
    saved bearer token is quarantined by the (scheme, pinned_ip) binding is
    skipped rather than prompted unauthenticated.
    """
    out: list[AutoRouteCandidate] = []
    saved_peers_cache = mesh_mod.load_saved_peers()
    for cand in cands:
        if trusted_only and not mesh_mod.is_trusted_mesh_node(cand):
            continue
        try:
            rp = mesh_mod.resolve_and_pin_mesh_host(
                str(cand["host"]), int(cand["port"]), scheme=str(cand.get("scheme", "http"))
            )
        except (KeyError, TypeError, ValueError):
            continue
        cname = str(cand.get("name", rp["host"]))
        clink = str(cand.get("link_mode", "unknown"))
        rp["name"] = cname
        rp["link_mode"] = clink
        ctok: str | None = None
        quarantined = False
        for sp in saved_peers_cache:
            if sp["id"] == rp["id"] and sp.get("token"):
                ctok, quarantined = mesh_mod._token_allowed_for_pinned(sp, rp)
                break
        if quarantined:
            continue
        cmodel = str(cand.get("active_model")) if (model_name == "local" and cand.get("active_model")) else model_name
        out.append(
            AutoRouteCandidate(
                pinned=rp,
                target=urllib.parse.urlsplit(rp["base_url"]),
                token=ctok,
                node_id=str(cand.get("id") or rp["id"]),
                name=cname,
                link_mode=clink,
                model=cmodel,
            )
        )
    return out
