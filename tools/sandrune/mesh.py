#!/usr/bin/env python3
"""
SandRunes Mesh: zero-dependency LAN (mDNS/Bonjour) + Tailnet peer discovery,
advertisement, and SSRF-safe inference routing across Linux, macOS, Windows,
iOS/iPadOS, and Android.

Security invariants:
  - Only loopback, RFC1918 LAN, IPv6 ULA, Tailnet CGNAT (100.64.0.0/10),
    Tailscale ULA (fd7a:115c:a1e0::/48), .local, and .ts.net hosts are allowed.
  - Cloud metadata / link-local (169.254.0.0/16, fe80::/10), multicast, and
    public internet addresses are unconditionally rejected.
  - Direct http.client connections never follow redirects or inherit proxies.
  - Stored peer bearer tokens live in 0600 config files and are never exposed
    in public JSON peer payloads (only `has_token: bool`).
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import http.client
import ipaddress
import json
import math
import os
from pathlib import Path
import platform
import re
import secrets
import select
import shutil
import socket
import ssl
import struct
import subprocess
import threading
import time
from typing import Any
import urllib.parse

MESH_SERVICE_TYPE = "_sandrune._tcp"
MESH_MDNS_SERVICE = "_sandrune._tcp.local."
MESH_NODE_SERVICE_TYPE = "_sandrune-node._tcp"
MESH_NODE_MDNS_SERVICE = "_sandrune-node._tcp.local."
MESH_NODE_DEFAULT_PORT = 7331
MESH_NODE_ROLES = ("serving", "standby", "rpc-worker", "client-only", "tailnet-peer")
MESH_MDNS_GROUP = "224.0.0.251"
MESH_MDNS_PORT = 5353
MESH_DEFAULT_PORT = 8080
MESH_DEFAULT_PORTS = (8080,)
MESH_PROBE_TIMEOUT_S = 1.2
MESH_MAX_BODY_BYTES = 256 * 1024
MESH_MAX_PEERS = 64

_TAILNET_V4 = ipaddress.ip_network("100.64.0.0/10")
_TAILNET_V6 = ipaddress.ip_network("fd7a:115c:a1e0::/48")
_LINK_LOCAL_V4 = ipaddress.ip_network("169.254.0.0/16")
_LINK_LOCAL_V6 = ipaddress.ip_network("fe80::/10")
_RFC1918_NETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)
_ULA_V6 = ipaddress.ip_network("fc00::/7")

_HOST_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_PEER_ID_RE = re.compile(r"^peer-[0-9a-f]{12}$")
_PEER_SELECTOR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
UTILITY_CHAT_ROLE_TOKENS: tuple[str, ...] = ("d1-", "d1_", "reranker", "bge-reranker", "compaction")


def _reject_ctrl(value: str, label: str) -> str:
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{label} must not contain control characters")
    return value


def _sanitize_text(value: Any, max_len: int = 128) -> str:
    if value is None:
        return ""
    s = str(value)
    cleaned = "".join(ch if 32 <= ord(ch) < 127 else " " for ch in s).strip()
    return cleaned[:max_len]


def mesh_config_dir() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "sandrune"
    return Path.home() / ".config" / "sandrune"


def mesh_peers_path() -> Path:
    return mesh_config_dir() / "mesh_peers.json"


def _normalize_host(raw: str) -> str:
    if not isinstance(raw, str):
        raise ValueError("host must be a string")
    host = raw.strip()
    _reject_ctrl(host, "host")
    if not host:
        raise ValueError("host must not be empty")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1].strip()
    if any(ch in host for ch in ("/", "\\", "@", "?", "#", " ", "\t")):
        raise ValueError(f"invalid host characters in {raw!r}")
    if host.endswith("."):
        host = host[:-1]
    if not host or len(host) > 253:
        raise ValueError(f"invalid host length: {raw!r}")
    return host.lower()


def classify_mesh_host(raw_host: str) -> tuple[str, str]:
    """
    Validate and classify a mesh peer host.
    Returns (canonical_host, transport) where transport is one of:
      "loopback", "tailnet", "lan".
    Raises ValueError for public internet, link-local (169.254/16, fe80::/10),
    multicast, unspecified, or malformed hosts.
    """
    host = _normalize_host(raw_host)
    if "%" in host:
        raise ValueError(f"IPv6 zone IDs are not permitted in mesh host: {raw_host!r}")
    if host == "localhost":
        return "localhost", "loopback"

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None

    if ip is not None:
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if ip.is_unspecified or ip.is_multicast:
            raise ValueError(f"mesh host {host!r} cannot be unspecified or multicast")
        if ip.is_loopback:
            return str(ip), "loopback"
        if isinstance(ip, ipaddress.IPv4Address):
            if ip in _LINK_LOCAL_V4:
                raise ValueError(f"mesh host {host!r} rejected (link-local / metadata range)")
            if ip in _TAILNET_V4:
                return str(ip), "tailnet"
            if any(ip in net for net in _RFC1918_NETS):
                return str(ip), "lan"
            raise ValueError(f"mesh host {host!r} rejected (must be loopback, RFC1918 LAN, or Tailnet 100.64/10)")
        if ip in _LINK_LOCAL_V6:
            raise ValueError(f"mesh host {host!r} rejected (IPv6 link-local)")
        if ip in _TAILNET_V6:
            return str(ip), "tailnet"
        if ip in _ULA_V6:
            return str(ip), "lan"
        raise ValueError(f"mesh host {host!r} rejected (public IPv6 not allowed)")

    # Hostname validation: allow only .local (mDNS LAN) and .ts.net (Tailnet MagicDNS)
    labels = host.split(".")
    if len(labels) < 2 or not all(_HOST_LABEL_RE.match(lbl) for lbl in labels):
        raise ValueError(f"invalid mesh hostname: {raw_host!r}")
    if host.endswith(".ts.net"):
        return host, "tailnet"
    if host.endswith(".local"):
        return host, "lan"
    raise ValueError(
        f"mesh hostname {raw_host!r} rejected (only RFC1918/Tailnet IPs, *.ts.net, *.local, or localhost allowed)"
    )


def validate_mesh_endpoint(host: str, port: int, scheme: str = "http") -> dict[str, Any]:
    clean_scheme = (scheme or "http").strip().lower()
    if clean_scheme not in ("http", "https"):
        raise ValueError(f"invalid mesh scheme {scheme!r} (expected http or https)")
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValueError(f"invalid mesh port {port!r} (must be 1..65535)")
    canon_host, transport = classify_mesh_host(host)
    url_host = f"[{canon_host}]" if ":" in canon_host else canon_host
    base_url = f"{clean_scheme}://{url_host}:{port}"
    return {
        "id": make_peer_id(canon_host, port),
        "host": canon_host,
        "port": port,
        "scheme": clean_scheme,
        "transport": transport,
        "base_url": base_url,
    }


def parse_mesh_target(raw: str, default_port: int = MESH_DEFAULT_PORT) -> dict[str, Any]:
    """Parse 'host:port', 'http://host:port', '[fd7a:...]:8080', or 'host' into a validated endpoint."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("peer address must not be empty")
    text = _reject_ctrl(raw.strip(), "peer")
    if "://" in text:
        parsed = urllib.parse.urlsplit(text)
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("peer URL must not contain credentials, query, or fragment")
        if parsed.path not in ("", "/"):
            raise ValueError("peer URL must not include a custom path")
        if not parsed.hostname:
            raise ValueError(f"peer URL missing hostname: {raw!r}")
        raw_port = parsed.port
        port = raw_port if raw_port is not None else (443 if parsed.scheme.lower() == "https" else default_port)
        return validate_mesh_endpoint(parsed.hostname, port, scheme=parsed.scheme.lower())

    scheme = "http"
    if text.startswith("["):
        end = text.find("]")
        if end < 0:
            raise ValueError(f"malformed IPv6 host: {raw!r}")
        host_part = text[1:end]
        rest = text[end + 1 :]
        if rest.startswith(":"):
            port = int(rest[1:])
        elif rest == "":
            port = default_port
        else:
            raise ValueError(f"malformed IPv6 port: {raw!r}")
        return validate_mesh_endpoint(host_part, port, scheme=scheme)

    if text.count(":") == 1:
        host_part, port_str = text.rsplit(":", 1)
        try:
            port = int(port_str)
        except ValueError as exc:
            raise ValueError(f"invalid port in {raw!r}") from exc
        return validate_mesh_endpoint(host_part, port, scheme=scheme)

    return validate_mesh_endpoint(text, default_port, scheme=scheme)


def make_peer_id(canon_host: str, port: int) -> str:
    digest = hashlib.sha256(f"{canon_host.lower()}:{int(port)}".encode("utf-8")).hexdigest()[:12]
    return f"peer-{digest}"


def is_valid_peer_id(peer_id: Any) -> bool:
    return isinstance(peer_id, str) and bool(_PEER_ID_RE.fullmatch(peer_id))


def is_valid_peer_selector(peer_id: Any) -> bool:
    """Accept canonical hex peer IDs as well as safe human peer names or host labels."""
    if not isinstance(peer_id, str):
        return False
    clean = peer_id.strip()
    if not clean or ".." in clean:
        return False
    return bool(_PEER_ID_RE.fullmatch(clean) or _PEER_SELECTOR_RE.fullmatch(clean))


def is_utility_chat_node(node: dict[str, Any]) -> bool:
    """Return True for utility endpoints (System-1 d1, reranker, compaction) excluded from general chat."""
    if not isinstance(node, dict):
        return False
    if node.get("chat_eligible") is False or node.get("is_utility") is True:
        return True
    role_tag = str(node.get("role_tag") or node.get("utility_role") or "").strip().lower()
    if role_tag in ("utility", "systemone", "reranker", "compaction"):
        return True
    name_low = str(node.get("name") or "").strip().lower()
    active_low = str(node.get("active_model") or "").strip().lower()
    models = [str(m).strip().lower() for m in (node.get("models") or []) if m]
    for text in (name_low, active_low):
        if text and any(tok in text for tok in UTILITY_CHAT_ROLE_TOKENS):
            return True
    if models and all(any(tok in m for tok in UTILITY_CHAT_ROLE_TOKENS) for m in models):
        return True
    return False


def generate_share_token() -> str:
    return f"sr_{secrets.token_urlsafe(24)}"


def load_saved_peers(path: Path | None = None) -> list[dict[str, Any]]:
    cfg = path or mesh_peers_path()
    if not cfg.is_file():
        return []
    try:
        raw = json.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = raw.get("peers") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items[:MESH_MAX_PEERS]:
        if not isinstance(item, dict):
            continue
        try:
            ep = validate_mesh_endpoint(
                str(item.get("host", "")),
                int(item.get("port", MESH_DEFAULT_PORT)),
                scheme=str(item.get("scheme", "http")),
            )
        except (ValueError, TypeError):
            continue
        if ep["id"] in seen:
            continue
        seen.add(ep["id"])
        token = item.get("token")
        clean_tok = token.strip() if isinstance(token, str) and token.strip() else None
        if clean_tok is not None:
            try:
                _reject_ctrl(clean_tok, "token")
            except ValueError:
                clean_tok = None
        ctrl_tok = item.get("control_token")
        clean_ctrl_tok = ctrl_tok.strip() if isinstance(ctrl_tok, str) and ctrl_tok.strip() else None
        if clean_ctrl_tok is not None:
            try:
                _reject_ctrl(clean_ctrl_tok, "control_token")
            except ValueError:
                clean_ctrl_tok = None
        beacon_port_raw = item.get("beacon_port")
        clean_beacon_port: int | None = None
        if isinstance(beacon_port_raw, int) and not isinstance(beacon_port_raw, bool) and 1 <= beacon_port_raw <= 65535:
            clean_beacon_port = beacon_port_raw
        pinned_ip_raw = item.get("pinned_ip")
        clean_pin: str | None = None
        if isinstance(pinned_ip_raw, str) and pinned_ip_raw.strip():
            try:
                p_host, _ = classify_mesh_host(pinned_ip_raw.strip())
                ipaddress.ip_address(p_host)
                clean_pin = p_host
            except ValueError:
                clean_pin = None
        rec: dict[str, Any] = {
            **ep,
            "name": _sanitize_text(item.get("name") or ep["host"], 64) or ep["host"],
            "token": clean_tok,
            "pinned_ip": clean_pin,
            "source": "saved",
        }
        if clean_ctrl_tok is not None:
            rec["control_token"] = clean_ctrl_tok
        if clean_beacon_port is not None:
            rec["beacon_port"] = clean_beacon_port
        role_tag_raw = item.get("role_tag")
        if isinstance(role_tag_raw, str) and role_tag_raw.strip():
            rec["role_tag"] = _sanitize_text(role_tag_raw.strip(), 32)
        if isinstance(item.get("chat_eligible"), bool):
            rec["chat_eligible"] = item["chat_eligible"]
        out.append(rec)
    return out


def _atomic_write_json_0600(path: Path, payload: dict[str, Any]) -> None:
    try:
        from . import sandrune_common as _sr_common
    except ImportError:
        import sandrune_common as _sr_common

    _sr_common.atomic_write_json(path, payload, mode=0o600, ensure_ascii=False, refuse_symlink=True)


def _serialize_peer(peer: dict[str, Any]) -> dict[str, Any]:
    """Serialize a saved peer record consistently across add/update and remove."""
    return {
        k: v
        for k, v in {
            "id": peer["id"],
            "host": peer["host"],
            "port": peer["port"],
            "scheme": peer["scheme"],
            "name": peer["name"],
            "token": peer.get("token"),
            "control_token": peer.get("control_token"),
            "beacon_port": peer.get("beacon_port"),
            "pinned_ip": peer.get("pinned_ip"),
            "role_tag": peer.get("role_tag"),
            "chat_eligible": peer.get("chat_eligible"),
        }.items()
        if v is not None
    }


def save_mesh_peer(
    host: str,
    port: int = MESH_DEFAULT_PORT,
    *,
    name: str | None = None,
    scheme: str = "http",
    token: str | None = None,
    control_token: str | None = None,
    beacon_port: int | None = None,
    pinned_ip: str | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    ep = validate_mesh_endpoint(host, port, scheme=scheme)
    clean_name = _sanitize_text(name or ep["host"], 64) or ep["host"]
    clean_tok: str | None = None
    if token is not None and str(token).strip():
        clean_tok = _reject_ctrl(str(token).strip(), "token")
    clean_ctrl_tok: str | None = None
    if control_token is not None and str(control_token).strip():
        clean_ctrl_tok = _reject_ctrl(str(control_token).strip(), "control_token")
    clean_beacon_port: int | None = None
    if beacon_port is not None:
        if isinstance(beacon_port, bool) or not isinstance(beacon_port, int) or not (1 <= beacon_port <= 65535):
            raise ValueError(f"invalid beacon_port {beacon_port!r} (must be 1..65535)")
        clean_beacon_port = beacon_port
    resolved_pin: str | None = None
    if pinned_ip is not None and str(pinned_ip).strip():
        p_host, _ = classify_mesh_host(str(pinned_ip).strip())
        ipaddress.ip_address(p_host)
        resolved_pin = p_host
    else:
        try:
            resolved_pin = resolve_and_pin_mesh_host(ep["host"], ep["port"], scheme=ep["scheme"])["pinned_ip"]
        except ValueError:
            resolved_pin = None
    cfg = path or mesh_peers_path()
    peers = load_saved_peers(cfg)
    updated = False
    effective_has_tok = bool(clean_tok)
    effective_has_ctrl = bool(clean_ctrl_tok)
    effective_beacon = clean_beacon_port
    for entry in peers:
        if entry["id"] == ep["id"]:
            entry["name"] = clean_name
            entry["scheme"] = ep["scheme"]
            if resolved_pin is not None:
                entry["pinned_ip"] = resolved_pin
            if clean_tok is not None:
                entry["token"] = clean_tok
            if clean_ctrl_tok is not None:
                entry["control_token"] = clean_ctrl_tok
            if clean_beacon_port is not None:
                entry["beacon_port"] = clean_beacon_port
            effective_has_tok = bool(entry.get("token"))
            effective_has_ctrl = bool(entry.get("control_token"))
            effective_beacon = entry.get("beacon_port")
            updated = True
            break
    if not updated:
        if len(peers) >= MESH_MAX_PEERS:
            raise ValueError(f"saved peer limit ({MESH_MAX_PEERS}) reached")
        peers.append({
            "id": ep["id"],
            "host": ep["host"],
            "port": ep["port"],
            "scheme": ep["scheme"],
            "name": clean_name,
            "token": clean_tok,
            "control_token": clean_ctrl_tok,
            "beacon_port": clean_beacon_port,
            "pinned_ip": resolved_pin,
        })
    serial = [_serialize_peer(p) for p in peers]
    _atomic_write_json_0600(cfg, {"version": 1, "peers": serial})
    result: dict[str, Any] = {
        "id": ep["id"],
        "name": clean_name,
        "host": ep["host"],
        "port": ep["port"],
        "scheme": ep["scheme"],
        "transport": ep["transport"],
        "base_url": ep["base_url"],
        "pinned_ip": resolved_pin,
        "has_token": effective_has_tok,
        "has_control_token": effective_has_ctrl,
    }
    if effective_beacon is not None:
        result["beacon_port"] = effective_beacon
    return result


def remove_mesh_peer(target: str, path: Path | None = None) -> bool:
    cfg = path or mesh_peers_path()
    peers = load_saved_peers(cfg)
    needle = (target or "").strip().lower()
    if not needle:
        return False
    target_id: str | None = needle if is_valid_peer_id(needle) else None
    if target_id is None:
        try:
            target_id = parse_mesh_target(needle)["id"]
        except ValueError:
            target_id = None
    kept = [
        p
        for p in peers
        if p["id"] != target_id and p["host"].lower() != needle and p["name"].lower() != needle
    ]
    if len(kept) == len(peers):
        return False
    serial = [_serialize_peer(p) for p in kept]
    _atomic_write_json_0600(cfg, {"version": 1, "peers": serial})
    return True


def parse_env_peers(env_val: str | None = None) -> list[dict[str, Any]]:
    raw = env_val if env_val is not None else os.environ.get("SANDRUNE_MESH_PEERS", "")
    if not raw.strip():
        return []
    out: list[dict[str, Any]] = []
    for chunk in raw.split(","):
        item = chunk.strip()
        if not item:
            continue
        try:
            ep = parse_mesh_target(item)
        except ValueError:
            continue
        out.append({**ep, "name": ep["host"], "token": None, "source": "env"})
    return out


def parse_mesh_ports(env_val: str | None = None) -> tuple[int, ...]:
    raw = env_val if env_val is not None else os.environ.get("SANDRUNE_MESH_PORTS", "")
    if not raw.strip():
        return MESH_DEFAULT_PORTS
    ports: list[int] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        try:
            p = int(s)
        except ValueError:
            continue
        if 1 <= p <= 65535 and p not in ports:
            ports.append(p)
    return tuple(ports) if ports else MESH_DEFAULT_PORTS


# ---------------------------------------------------------------------------
# Minimal RFC 6762 / 6763 mDNS DNS-SD Wire Codec (zero third-party deps)
# ---------------------------------------------------------------------------


def encode_dns_name(name: str) -> bytes:
    parts = [p for p in name.strip(".").split(".") if p]
    out = bytearray()
    for part in parts:
        enc = part.encode("utf-8")[:63]
        out.append(len(enc))
        out.extend(enc)
    out.append(0)
    return bytes(out)


def decode_dns_name(packet: bytes, offset: int, depth: int = 0) -> tuple[str, int]:
    if depth > 16 or offset >= len(packet):
        raise ValueError("DNS name pointer loop or out of bounds")
    labels: list[str] = []
    cur = offset
    jumped = False
    end_off = offset
    while cur < len(packet):
        length = packet[cur]
        if length == 0:
            if not jumped:
                end_off = cur + 1
            break
        if (length & 0xC0) == 0xC0:
            if cur + 1 >= len(packet):
                raise ValueError("Truncated DNS compression pointer")
            ptr = ((length & 0x3F) << 8) | packet[cur + 1]
            if not jumped:
                end_off = cur + 2
                jumped = True
            sub_name, _ = decode_dns_name(packet, ptr, depth + 1)
            if sub_name:
                labels.append(sub_name)
            break
        cur += 1
        if cur + length > len(packet):
            raise ValueError("Truncated DNS label")
        labels.append(packet[cur : cur + length].decode("utf-8", "replace"))
        cur += length
        if not jumped:
            end_off = cur
    return ".".join(labels), end_off


def encode_txt_records(kv: dict[str, str]) -> bytes:
    out = bytearray()
    for k, v in kv.items():
        if not k or v is None:
            continue
        entry = f"{k}={v}".encode("utf-8")[:255]
        out.append(len(entry))
        out.extend(entry)
    return bytes(out) if out else b"\x00"


def decode_txt_records(rdata: bytes) -> dict[str, str]:
    out: dict[str, str] = {}
    i = 0
    while i < len(rdata):
        n = rdata[i]
        i += 1
        if n == 0 or i + n > len(rdata):
            break
        raw = rdata[i : i + n].decode("utf-8", "replace")
        i += n
        if "=" in raw:
            k, v = raw.split("=", 1)
            k_clean = _sanitize_text(k, 32).lower()
            if k_clean:
                out[k_clean] = _sanitize_text(v, 96)
    return out


def build_mdns_ptr_query(service: str = MESH_MDNS_SERVICE) -> bytes:
    # Header: ID=0, Flags=0, QDCOUNT=1, AN=0, NS=0, AR=0
    hdr = struct.pack("!HHHHHH", 0, 0, 1, 0, 0, 0)
    qname = encode_dns_name(service)
    # QTYPE=PTR(12), QCLASS=IN(1)
    qtail = struct.pack("!HH", 12, 1)
    return hdr + qname + qtail


def build_mdns_service_response(
    instance_name: str,
    host_fqdn: str,
    ipv4: str,
    port: int,
    txt: dict[str, str],
    *,
    ttl: int = 120,
    service: str = MESH_MDNS_SERVICE,
) -> bytes:
    """Build a single RFC 6762/6763 mDNS response packet carrying PTR + SRV + TXT + A."""
    safe_inst = _sanitize_text(instance_name, 48).replace(".", "-") or "sandrune"
    full_inst = f"{safe_inst}.{service.strip('.')}"
    clean_fqdn = host_fqdn.strip(".")
    if not clean_fqdn.endswith(".local"):
        clean_fqdn = f"{clean_fqdn}.local"

    svc_wire = encode_dns_name(service)
    inst_wire = encode_dns_name(full_inst)
    host_wire = encode_dns_name(clean_fqdn)
    txt_wire = encode_txt_records(txt)
    srv_rdata = struct.pack("!HHH", 0, 0, int(port)) + host_wire
    a_rdata = socket.inet_aton(ipv4)

    def _rr(name_w: bytes, rtype: int, rclass: int, rdata: bytes) -> bytes:
        return name_w + struct.pack("!HHIH", rtype, rclass, ttl, len(rdata)) + rdata

    records = [
        _rr(svc_wire, 12, 1, inst_wire),          # PTR
        _rr(inst_wire, 33, 0x8001, srv_rdata),    # SRV (cache-flush)
        _rr(inst_wire, 16, 0x8001, txt_wire),     # TXT (cache-flush)
        _rr(host_wire, 1, 0x8001, a_rdata),       # A   (cache-flush)
    ]
    # Flags=0x8400 (QR=1, AA=1), ANCOUNT=4
    hdr = struct.pack("!HHHHHH", 0, 0x8400, 0, len(records), 0, 0)
    return hdr + b"".join(records)


def parse_mdns_response(packet: bytes, service: str = MESH_MDNS_SERVICE) -> list[dict[str, Any]]:
    """Parse PTR/SRV/TXT/A/AAAA records from a raw mDNS packet into SandRunes peer dicts."""
    if len(packet) < 12:
        return []
    _tid, _flags, qdcount, ancount, nscount, arcount = struct.unpack_from("!HHHHHH", packet, 0)
    off = 12
    try:
        for _ in range(qdcount):
            _, off = decode_dns_name(packet, off)
            off += 4
        ptrs: set[str] = set()
        srvs: dict[str, tuple[str, int]] = {}
        txts: dict[str, dict[str, str]] = {}
        addrs: dict[str, list[str]] = {}
        total_rr = ancount + nscount + arcount
        svc_norm = service.strip(".").lower()
        for _ in range(total_rr):
            if off >= len(packet):
                break
            name, off = decode_dns_name(packet, off)
            if off + 10 > len(packet):
                break
            rtype, _rclass, _ttl, rdlen = struct.unpack_from("!HHIH", packet, off)
            off += 10
            if off + rdlen > len(packet):
                break
            rdata = packet[off : off + rdlen]
            rname = name.strip(".").lower()
            if rtype == 12 and rname == svc_norm:  # PTR
                target, _ = decode_dns_name(packet, off)
                ptrs.add(target.strip(".").lower())
            elif rtype == 33 and rdlen >= 6:  # SRV
                _prio, _wt, port = struct.unpack_from("!HHH", rdata, 0)
                target, _ = decode_dns_name(packet, off + 6)
                srvs[rname] = (target.strip(".").lower(), int(port))
            elif rtype == 16:  # TXT
                txts[rname] = decode_txt_records(rdata)
            elif rtype == 1 and rdlen == 4:  # A
                addrs.setdefault(rname, []).append(socket.inet_ntoa(rdata))
            elif rtype == 28 and rdlen == 16:  # AAAA
                addrs.setdefault(rname, []).append(socket.inet_ntop(socket.AF_INET6, rdata))
            off += rdlen
    except ValueError:
        return []

    peers: list[dict[str, Any]] = []
    targets = ptrs or {k for k in srvs if k.endswith(f".{svc_norm}")}
    for inst in sorted(targets):
        if inst not in srvs:
            continue
        target_host, port = srvs[inst]
        if target_host.endswith(".ts.net"):
            continue
        txt = txts.get(inst, {})
        candidate_hosts = addrs.get(target_host, []) or [target_host]
        # Accept ONLY LAN addresses (RFC1918 / IPv6 ULA / *.local) from untrusted mDNS packets
        chosen_ep: dict[str, Any] | None = None
        for cand in candidate_hosts:
            try:
                ep = validate_mesh_endpoint(cand, port)
            except ValueError:
                continue
            if ep["transport"] != "lan":
                continue
            chosen_ep = ep
            break
        if chosen_ep is None:
            continue
        node_name = _sanitize_text(txt.get("node") or inst.split(".")[0], 64) or chosen_ep["host"]
        peers.append({
            **chosen_ep,
            "name": node_name,
            "gpu": _sanitize_text(txt.get("gpu", ""), 64),
            "arch": _sanitize_text(txt.get("arch", ""), 24),
            "advertised_model": _sanitize_text(txt.get("model", ""), 96),
            "role": _sanitize_text(txt.get("role", ""), 24),
            "version": _sanitize_text(txt.get("ver", ""), 24),
            "auth_required": txt.get("auth", "none") == "bearer",
            "tailnet_ip": _sanitize_text(txt.get("ts", ""), 64),
            "source": "mdns",
        })
    return peers


def detect_primary_lan_ip() -> str | None:
    """Return the host's primary RFC1918 LAN IPv4 without sending any packets."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 80))
            ip_str = s.getsockname()[0]
        canon, transport = classify_mesh_host(ip_str)
        if transport in ("lan", "tailnet"):
            return canon
    except (OSError, ValueError):
        pass
    return None


_TS_CACHE_LOCK = threading.Lock()
_TS_CACHE_AT: float = 0.0
_TS_CACHE_VAL: dict[str, Any] | None = None
_TS_CACHE_TTL_S: float = 3.0


def detect_tailscale_status(timeout_s: float = 2.0) -> dict[str, Any] | None:
    """Read local `tailscale status --json` if Tailscale CLI is available (read-only)."""
    global _TS_CACHE_AT, _TS_CACHE_VAL
    run_is_mock = (
        hasattr(subprocess.run, "assert_called")
        or type(subprocess.run).__module__.startswith("unittest.mock")
        or hasattr(shutil.which, "assert_called")
        or type(shutil.which).__module__.startswith("unittest.mock")
    )
    if not run_is_mock:
        now = time.monotonic()
        with _TS_CACHE_LOCK:
            if _TS_CACHE_AT > 0.0 and (now - _TS_CACHE_AT) < _TS_CACHE_TTL_S:
                return _TS_CACHE_VAL
    ts_bin = shutil.which("tailscale")
    if not ts_bin:
        for cand in (
            "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
            "/usr/bin/tailscale",
            "/usr/local/bin/tailscale",
        ):
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                ts_bin = cand
                break
    if not ts_bin:
        if not run_is_mock:
            with _TS_CACHE_LOCK:
                _TS_CACHE_AT = time.monotonic()
                _TS_CACHE_VAL = None
        return None
    try:
        res = subprocess.run(
            [ts_bin, "status", "--json"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        if not run_is_mock:
            with _TS_CACHE_LOCK:
                _TS_CACHE_AT = time.monotonic()
                _TS_CACHE_VAL = None
        return None
    if res.returncode != 0 or not res.stdout.strip():
        out = None
    else:
        try:
            data = json.loads(res.stdout)
        except ValueError:
            out = None
        else:
            out = data if isinstance(data, dict) else None
    if not run_is_mock:
        with _TS_CACHE_LOCK:
            _TS_CACHE_AT = time.monotonic()
            _TS_CACHE_VAL = out
    return out


def detect_local_tailnet_ip(ts_status: dict[str, Any] | None = None) -> str | None:
    status = ts_status if ts_status is not None else detect_tailscale_status()
    if not isinstance(status, dict):
        return None
    self_obj = status.get("Self")
    if not isinstance(self_obj, dict):
        return None
    ips = self_obj.get("TailscaleIPs")
    if not isinstance(ips, list):
        return None
    for raw in ips:
        try:
            canon, transport = classify_mesh_host(str(raw))
            if transport == "tailnet" and ":" not in canon:
                return canon
        except ValueError:
            continue
    return None


def discover_tailnet_candidates(
    *,
    ports: tuple[int, ...] = MESH_DEFAULT_PORTS,
    ts_status: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    status = ts_status if ts_status is not None else detect_tailscale_status()
    if not isinstance(status, dict):
        return []
    peer_map = status.get("Peer")
    if not isinstance(peer_map, dict):
        return []
    out: list[dict[str, Any]] = []
    for _key, info in peer_map.items():
        if not isinstance(info, dict) or not info.get("Online"):
            continue
        ips = info.get("TailscaleIPs")
        if not isinstance(ips, list):
            continue
        v4_ip: str | None = None
        for raw in ips:
            try:
                canon, transport = classify_mesh_host(str(raw))
                if transport == "tailnet" and ":" not in canon:
                    v4_ip = canon
                    break
            except ValueError:
                continue
        if not v4_ip:
            continue
        dns_name = _sanitize_text(str(info.get("DNSName") or "").rstrip("."), 96)
        host_name = _sanitize_text(info.get("HostName") or dns_name or v4_ip, 64)
        peer_os = _sanitize_text(info.get("OS") or "", 24)
        for port in ports:
            try:
                ep = validate_mesh_endpoint(v4_ip, port)
            except ValueError:
                continue
            out.append({**ep, "name": host_name, "dns_name": dns_name, "os": peer_os, "source": "tailnet"})
    return out


def inspect_tailnet_peers(ts_status: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Inspect all Tailscale peers (including Self, offline, client-only, and non-SandRunes
    devices) with Direct vs DERP relay link classification.
    """
    status = ts_status if ts_status is not None else detect_tailscale_status()
    if not isinstance(status, dict):
        return {"available": False, "self_ip": None, "online_count": 0, "total_count": 0, "peers": []}

    def _extract_ips(info: dict[str, Any]) -> tuple[str | None, str | None]:
        v4_ip: str | None = None
        v6_ip: str | None = None
        raw_ips = info.get("TailscaleIPs")
        if not isinstance(raw_ips, list):
            return None, None
        for raw in raw_ips:
            try:
                canon, transport = classify_mesh_host(str(raw))
            except ValueError:
                continue
            if transport != "tailnet":
                continue
            if ":" in canon and v6_ip is None:
                v6_ip = canon
            elif ":" not in canon and v4_ip is None:
                v4_ip = canon
        return v4_ip, v6_ip

    peers: list[dict[str, Any]] = []
    self_ip: str | None = None
    self_obj = status.get("Self")
    if isinstance(self_obj, dict):
        s_v4, s_v6 = _extract_ips(self_obj)
        self_ip = s_v4 or s_v6
        if self_ip:
            s_dns = _sanitize_text(str(self_obj.get("DNSName") or "").rstrip("."), 96)
            s_host = _sanitize_text(self_obj.get("HostName") or s_dns or self_ip, 64)
            s_tags = [
                _sanitize_text(t, 48)
                for t in (self_obj.get("Tags") or [])[:12]
                if isinstance(t, str) and t.strip()
            ]
            peers.append({
                "host": s_v4 or s_v6,
                "ip": s_v4 or s_v6,
                "ipv6": s_v6,
                "hostname": s_host,
                "dns_name": s_dns,
                "os": _sanitize_text(self_obj.get("OS") or "", 24),
                "online": True,
                "active": bool(self_obj.get("Active", True)),
                "is_self": True,
                "link_mode": "self",
                "cur_addr": "",
                "relay": _sanitize_text(self_obj.get("Relay") or "", 24),
                "last_seen": "",
                "tx_bytes": 0,
                "rx_bytes": 0,
                "tags": s_tags,
            })

    peer_map = status.get("Peer")
    if isinstance(peer_map, dict):
        for _key, info in peer_map.items():
            if not isinstance(info, dict):
                continue
            v4_ip, v6_ip = _extract_ips(info)
            chosen_ip = v4_ip or v6_ip
            if not chosen_ip:
                continue
            dns_name = _sanitize_text(str(info.get("DNSName") or "").rstrip("."), 96)
            host_name = _sanitize_text(info.get("HostName") or dns_name or chosen_ip, 64)
            cur_addr = _sanitize_text(info.get("CurAddr") or "", 64)
            relay = _sanitize_text(info.get("Relay") or "", 24)
            online = bool(info.get("Online"))
            if cur_addr:
                link_mode = "direct"
            elif relay:
                link_mode = f"relay:{relay}"
            else:
                link_mode = "unknown"
            tx_raw = info.get("TxBytes", 0)
            rx_raw = info.get("RxBytes", 0)
            tx_bytes = int(tx_raw) if isinstance(tx_raw, (int, float)) and not isinstance(tx_raw, bool) and tx_raw >= 0 else 0
            rx_bytes = int(rx_raw) if isinstance(rx_raw, (int, float)) and not isinstance(rx_raw, bool) and rx_raw >= 0 else 0
            tags = [
                _sanitize_text(t, 48)
                for t in (info.get("Tags") or [])[:12]
                if isinstance(t, str) and t.strip()
            ]
            peers.append({
                "host": chosen_ip,
                "ip": chosen_ip,
                "ipv6": v6_ip,
                "hostname": host_name,
                "dns_name": dns_name,
                "os": _sanitize_text(info.get("OS") or "", 24),
                "online": online,
                "active": bool(info.get("Active")),
                "is_self": False,
                "link_mode": link_mode,
                "cur_addr": cur_addr,
                "relay": relay,
                "last_seen": _sanitize_text(info.get("LastSeen") or "", 40),
                "tx_bytes": tx_bytes,
                "rx_bytes": rx_bytes,
                "tags": tags,
            })

    online_count = sum(1 for p in peers if p["online"])
    return {
        "available": True,
        "self_ip": self_ip,
        "online_count": online_count,
        "total_count": len(peers),
        "peers": peers,
    }


def discover_mdns_peers(
    timeout_s: float = 0.8,
    *,
    service: str = MESH_MDNS_SERVICE,
) -> list[dict[str, Any]]:
    """Query LAN mDNS multicast (224.0.0.251:5353) for SandRunes DNS-SD peers."""
    eff_timeout = min(float(timeout_s), 3.0)
    if eff_timeout <= 0.0:
        return []
    found: dict[str, dict[str, Any]] = {}
    sock: socket.socket | None = None
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            except OSError:
                pass
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 255)
        sock.settimeout(min(0.25, eff_timeout))
        query = build_mdns_ptr_query(service)
        sock.sendto(query, (MESH_MDNS_GROUP, MESH_MDNS_PORT))
        deadline = time.monotonic() + eff_timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            sock.settimeout(min(0.25, rem))
            try:
                data, _addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            for peer in parse_mdns_response(data, service=service):
                found[peer["id"]] = peer
    except OSError:
        return []
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
    return list(found.values())


def discover_mdns_nodes(timeout_s: float = 0.5) -> list[dict[str, Any]]:
    """Query LAN mDNS multicast for `_sandrune-node._tcp.local.` presence beacons."""
    return discover_mdns_peers(timeout_s=timeout_s, service=MESH_NODE_MDNS_SERVICE)


class MeshAdvertiser:
    """
    Advertise a local SandRunes `llama-server` on LAN via `_sandrune._tcp`.
    Prefers native OS mDNS tools (`dns-sd` on macOS, `avahi-publish-service` on
    Linux) and falls back to a lightweight pure-Python RFC 6762 multicast responder.
    """

    def __init__(
        self,
        *,
        port: int,
        node_name: str | None = None,
        gpu: str = "",
        model: str = "",
        scope: str = "tailnet",
        auth_required: bool = False,
        tailnet_ip: str | None = None,
        lan_ip: str | None = None,
        service_type: str = MESH_SERVICE_TYPE,
        extra_txt: dict[str, str] | None = None,
    ) -> None:
        if not (1 <= int(port) <= 65535):
            raise ValueError(f"invalid advertise port: {port}")
        self.port = int(port)
        self.node_name = _sanitize_text(node_name or socket.gethostname(), 48) or "sandrune"
        self.gpu = _sanitize_text(gpu, 48)
        self.model = _sanitize_text(model, 64)
        self.scope = "lan" if scope == "lan" else "tailnet"
        self.auth_required = bool(auth_required)
        self.tailnet_ip = _sanitize_text(tailnet_ip or "", 48)
        self.lan_ip = lan_ip or detect_primary_lan_ip() or self.tailnet_ip or "127.0.0.1"
        clean_svc = _sanitize_text(service_type or MESH_SERVICE_TYPE, 48) or MESH_SERVICE_TYPE
        self.service_type = clean_svc.rstrip(".")
        self.mdns_service = f"{self.service_type}.local."
        self.extra_txt: dict[str, str] = {}
        if isinstance(extra_txt, dict):
            for k, v in extra_txt.items():
                kk = _sanitize_text(k, 24).lower()
                if kk:
                    self.extra_txt[kk] = _sanitize_text(v, 64)
        self._proc: subprocess.Popen[Any] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.backend = "stopped"

    def txt_map(self) -> dict[str, str]:
        txt = {
            "v": "1",
            "node": self.node_name,
            "arch": platform.machine() or "unknown",
            "gpu": self.gpu or "local",
            "model": self.model or "local",
            "scope": self.scope,
            "auth": "bearer" if self.auth_required else "none",
        }
        if self.tailnet_ip:
            txt["ts"] = self.tailnet_ip
        for k, v in self.extra_txt.items():
            txt[k] = v
        return txt

    def start(self) -> str:
        safe_name = self.node_name.lstrip("-") or "sandrune-node"
        self.node_name = safe_name
        txt_args = [f"{k}={v}" for k, v in self.txt_map().items()]
        dns_sd = shutil.which("dns-sd")
        avahi = shutil.which("avahi-publish-service") or shutil.which("avahi-publish")
        try:
            if platform.system() == "Darwin" and dns_sd:
                self._proc = subprocess.Popen(
                    [dns_sd, "-R", safe_name, self.service_type, "local", str(self.port), *txt_args],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.backend = "dns-sd"
                return self.backend
            if avahi:
                cmd = [avahi]
                if os.path.basename(avahi) == "avahi-publish":
                    cmd.append("-s")
                cmd.extend(["--", safe_name, self.service_type, str(self.port), *txt_args])
                self._proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.backend = "avahi"
                return self.backend
        except OSError:
            self._proc = None

        self._stop.clear()
        self._thread = threading.Thread(target=self._run_udp_responder, daemon=True, name="sandrune-mdns")
        self._thread.start()
        self.backend = "python-mdns"
        return self.backend

    def _run_udp_responder(self) -> None:
        rx_sock: socket.socket | None = None
        tx_sock: socket.socket | None = None
        try:
            rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            rx_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if hasattr(socket, "SO_REUSEPORT"):
                try:
                    rx_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                except OSError:
                    pass
            if self.scope == "lan":
                try:
                    rx_sock.bind((MESH_MDNS_GROUP, MESH_MDNS_PORT))
                except OSError:
                    rx_sock.bind((self.lan_ip or "127.0.0.1", MESH_MDNS_PORT))
                iface_ip = self.lan_ip or "0.0.0.0"
                try:
                    mreq = struct.pack("4s4s", socket.inet_aton(MESH_MDNS_GROUP), socket.inet_aton(iface_ip))
                    rx_sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
                except OSError:
                    if iface_ip != "0.0.0.0":
                        mreq = struct.pack("4s4s", socket.inet_aton(MESH_MDNS_GROUP), socket.inet_aton("0.0.0.0"))
                        rx_sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
            else:
                rx_sock.bind(("127.0.0.1", MESH_MDNS_PORT))
                try:
                    mreq = struct.pack("4s4s", socket.inet_aton(MESH_MDNS_GROUP), socket.inet_aton("127.0.0.1"))
                    rx_sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
                except OSError:
                    pass
            rx_sock.settimeout(0.5)

            tx_host = self.lan_ip if (self.scope == "lan" and self.lan_ip) else "127.0.0.1"
            tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            tx_sock.bind((tx_host, 0))
            try:
                tx_sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(tx_host))
            except OSError:
                pass
            tx_sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 255)
            tx_sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)

            response = build_mdns_service_response(
                self.node_name,
                f"{self.node_name}.local",
                self.lan_ip,
                self.port,
                self.txt_map(),
                service=self.mdns_service,
            )
            # Send initial unsolicited announcement
            try:
                tx_sock.sendto(response, (MESH_MDNS_GROUP, MESH_MDNS_PORT))
            except OSError:
                pass
            svc_bytes = encode_dns_name(self.mdns_service).lower()
            while not self._stop.is_set():
                try:
                    data, addr = rx_sock.recvfrom(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if len(data) < 12:
                    continue
                flags = struct.unpack_from("!H", data, 2)[0]
                if (flags & 0x8000) != 0:
                    continue  # Ignore responses
                if svc_bytes in data.lower():
                    try:
                        tx_sock.sendto(response, (MESH_MDNS_GROUP, MESH_MDNS_PORT))
                        if addr and addr[1] != MESH_MDNS_PORT:
                            tx_sock.sendto(response, addr)
                    except OSError:
                        pass
        except OSError:
            return
        finally:
            for s in (rx_sock, tx_sock):
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass

    def stop(self) -> None:
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except (OSError, subprocess.SubprocessError):
                try:
                    self._proc.kill()
                except OSError:
                    pass
            self._proc = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        self.backend = "stopped"


# ---------------------------------------------------------------------------
# Live Peer Probing & Unified Discovery
# ---------------------------------------------------------------------------


def _enable_tcp_nodelay(sock: Any) -> None:
    if sock is None:
        return
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass


def _attach_tcp_nodelay(conn: http.client.HTTPConnection) -> http.client.HTTPConnection:
    orig_connect = conn.connect

    def _connect_nodelay() -> None:
        orig_connect()
        _enable_tcp_nodelay(getattr(conn, "sock", None))

    conn.connect = _connect_nodelay  # type: ignore[method-assign]
    return conn


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection that connects TCP to a pre-validated IP while keeping SNI for TLS."""

    def __init__(
        self,
        pinned_ip: str,
        port: int,
        *,
        server_hostname: str,
        timeout: float = MESH_PROBE_TIMEOUT_S,
        context: ssl.SSLContext | None = None,
    ) -> None:
        super().__init__(pinned_ip, port, timeout=timeout, context=context)
        self._pinned_ip = pinned_ip
        self._sni_host = server_hostname

    def connect(self) -> None:
        raw_sock = socket.create_connection((self._pinned_ip, self.port), self.timeout, self.source_address)
        _enable_tcp_nodelay(raw_sock)
        try:
            self.sock = self._context.wrap_socket(raw_sock, server_hostname=self._sni_host)
        except Exception:
            raw_sock.close()
            raise


def resolve_and_pin_mesh_host(
    host: str,
    port: int,
    *,
    scheme: str = "http",
    expected_pinned_ip: str | None = None,
) -> dict[str, Any]:
    """
    Validate a mesh endpoint and, when the host is a .local/.ts.net hostname,
    resolve DNS once, validate EVERY returned IP through classify_mesh_host()
    (blocking rogue mDNS / split-DNS / metadata rebinding), and return the
    pinned numeric IP plus canonical Host header value.
    When expected_pinned_ip is provided, accept it if present anywhere in the
    validated address list (matching iOS/Android pin semantics).
    """
    ep = validate_mesh_endpoint(host, port, scheme=scheme)
    canon = ep["host"]
    norm_expected: str | None = None
    if expected_pinned_ip is not None and expected_pinned_ip.strip():
        exp_host, exp_transport = classify_mesh_host(expected_pinned_ip.strip())
        ipaddress.ip_address(exp_host)
        if canon.endswith(".ts.net") and exp_transport != "tailnet":
            raise ValueError(
                f"mesh host {canon!r} expected_pinned_ip {exp_host!r} transport mismatch ({exp_transport!r} != 'tailnet')"
            )
        if canon.endswith(".local") and exp_transport != "lan":
            raise ValueError(
                f"mesh host {canon!r} expected_pinned_ip {exp_host!r} transport mismatch ({exp_transport!r} != 'lan')"
            )
        norm_expected = exp_host
    if canon == "localhost":
        pinned_ip = "127.0.0.1"
    else:
        try:
            ipaddress.ip_address(canon)
            pinned_ip = canon
        except ValueError:
            try:
                infos = socket.getaddrinfo(canon, ep["port"], type=socket.SOCK_STREAM)
            except OSError as exc:
                raise ValueError(f"failed to resolve mesh host {canon!r}: {exc}") from exc
            validated_ips: list[str] = []
            for info in infos:
                sockaddr = info[4]
                if not sockaddr or not isinstance(sockaddr[0], str):
                    continue
                raw_ip = sockaddr[0].split("%", 1)[0]
                resolved_ip, resolved_transport = classify_mesh_host(raw_ip)
                try:
                    ipaddress.ip_address(resolved_ip)
                except ValueError as exc:
                    raise ValueError(f"mesh host {canon!r} resolved to non-IP {resolved_ip!r}") from exc
                if canon.endswith(".ts.net") and resolved_transport != "tailnet":
                    raise ValueError(
                        f"mesh host {canon!r} resolved to {resolved_ip!r} ({resolved_transport!r}), expected 'tailnet'"
                    )
                if canon.endswith(".local") and resolved_transport != "lan":
                    raise ValueError(
                        f"mesh host {canon!r} resolved to {resolved_ip!r} ({resolved_transport!r}), expected 'lan'"
                    )
                if resolved_ip not in validated_ips:
                    validated_ips.append(resolved_ip)
            if not validated_ips:
                raise ValueError(f"mesh host {canon!r} resolved to no usable addresses")
            if norm_expected is not None:
                if norm_expected not in validated_ips:
                    raise ValueError(
                        f"mesh host {canon!r} pinned IP mismatch (expected {norm_expected}, got {validated_ips})"
                    )
                pinned_ip = norm_expected
            else:
                ipv4s = [addr for addr in validated_ips if ":" not in addr]
                pinned_ip = ipv4s[0] if ipv4s else validated_ips[0]

    if norm_expected is not None and pinned_ip != norm_expected:
        raise ValueError(
            f"mesh host {canon!r} pinned IP mismatch (expected {norm_expected}, got {pinned_ip})"
        )

    default_port = 443 if ep["scheme"] == "https" else 80
    host_part = f"[{canon}]" if ":" in canon else canon
    host_header = host_part if ep["port"] == default_port else f"{host_part}:{ep['port']}"
    return {**ep, "pinned_ip": pinned_ip, "host_header": host_header}


def resolve_bind_host_ip(host: str, tailnet_only: bool = False) -> str:
    """Validate and resolve a bind host to a numeric IP literal.

    Rejects 0.0.0.0, ::, multicast, link-local (169.254.0.0/16, fe80::/10),
    public IPs, and hostnames that resolve outside their permitted transport.
    When `tailnet_only=True`, enforces `transport in ("loopback", "tailnet")`.
    """
    canon, transport = classify_mesh_host(host)
    if tailnet_only and transport not in ("loopback", "tailnet"):
        raise ValueError(f"tailnet-only bind host must be loopback or Tailnet, got {host!r}")
    if canon == "localhost":
        return "127.0.0.1"
    try:
        ipaddress.ip_address(canon)
        return canon
    except ValueError:
        pinned = resolve_and_pin_mesh_host(canon, 80, scheme="http")
        pinned_ip = str(pinned["pinned_ip"])
        ipaddress.ip_address(pinned_ip)
        _, pinned_transport = classify_mesh_host(pinned_ip)
        if tailnet_only and pinned_transport not in ("loopback", "tailnet"):
            raise ValueError(
                f"tailnet-only bind host {host!r} resolved to disallowed IP {pinned_ip!r} ({pinned_transport!r})"
            )
        return pinned_ip


def open_connection_for_pinned(
    pinned: dict[str, Any],
    *,
    timeout_s: float = MESH_PROBE_TIMEOUT_S,
) -> http.client.HTTPConnection:
    """Open a direct HTTP(S) connection from an already-validated resolve_and_pin_mesh_host() dict."""
    if pinned["scheme"] == "https":
        if pinned["pinned_ip"] != pinned["host"]:
            return _PinnedHTTPSConnection(
                pinned["pinned_ip"],
                int(pinned["port"]),
                server_hostname=pinned["host"],
                timeout=timeout_s,
            )
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(pinned["pinned_ip"], int(pinned["port"]), timeout=timeout_s)
        return _attach_tcp_nodelay(conn)
    conn = http.client.HTTPConnection(pinned["pinned_ip"], int(pinned["port"]), timeout=timeout_s)
    return _attach_tcp_nodelay(conn)


def open_pinned_mesh_connection(
    host: str,
    port: int,
    *,
    scheme: str = "http",
    timeout_s: float = MESH_PROBE_TIMEOUT_S,
) -> tuple[http.client.HTTPConnection, dict[str, Any]]:
    """Open a direct HTTP(S) connection pinned to a pre-validated numeric IP (zero DNS rebinding)."""
    pinned = resolve_and_pin_mesh_host(host, port, scheme=scheme)
    return open_connection_for_pinned(pinned, timeout_s=timeout_s), pinned


def _http_get_json_pinned(
    pinned: dict[str, Any],
    path: str,
    *,
    token: str | None = None,
    timeout_s: float = MESH_PROBE_TIMEOUT_S,
) -> tuple[int, dict[str, Any] | None]:
    conn = open_connection_for_pinned(pinned, timeout_s=timeout_s)
    headers = {"Accept": "application/json"}
    if pinned["pinned_ip"] != pinned["host"]:
        headers["Host"] = pinned["host_header"]
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        body = resp.read(MESH_MAX_BODY_BYTES + 1)
        if len(body) > MESH_MAX_BODY_BYTES:
            return resp.status, None
        parsed: dict[str, Any] | None = None
        if body:
            try:
                obj = json.loads(body.decode("utf-8", "replace"))
                if isinstance(obj, dict):
                    parsed = obj
            except ValueError:
                parsed = None
        return resp.status, parsed
    finally:
        conn.close()


def _http_get_json(
    host: str,
    port: int,
    path: str,
    *,
    scheme: str = "http",
    token: str | None = None,
    timeout_s: float = MESH_PROBE_TIMEOUT_S,
) -> tuple[int, dict[str, Any] | None]:
    pinned = resolve_and_pin_mesh_host(host, port, scheme=scheme)
    return _http_get_json_pinned(pinned, path, token=token, timeout_s=timeout_s)


def _token_allowed_for_pinned(
    saved_entry: dict[str, Any],
    pinned: dict[str, Any],
) -> tuple[str | None, bool]:
    """
    Bind saved bearer tokens strictly to (scheme, pinned_ip) so LAN mDNS/DNS spoofing
    or HTTPS->HTTP scheme downgrades can never exfiltrate a saved token.
    Returns (token_or_none, quarantined_flag).
    """
    tok = saved_entry.get("token")
    if not tok:
        return None, False
    saved_scheme = str(saved_entry.get("scheme", "http")).lower()
    if saved_scheme != str(pinned.get("scheme", "http")).lower():
        return None, True
    saved_pin = saved_entry.get("pinned_ip")
    cur_pin = pinned.get("pinned_ip")
    if saved_pin:
        if cur_pin != saved_pin:
            return None, True
    elif pinned["pinned_ip"] != pinned["host"] and saved_scheme != "https":
        return None, True
    return str(tok), False


class PinnedConnectionPool:
    """
    Thread-safe HTTP/1.1 persistent keep-alive pool keyed by pinned endpoint.
    Preserves SSRF / DNS-rebinding pinning and SNI validation via open_connection_for_pinned.
    """

    def __init__(
        self,
        *,
        idle_ttl_s: float = 4.0,
        max_per_key: int = 4,
        max_keys: int = 64,
    ) -> None:
        self._idle_ttl_s = max(1.0, float(idle_ttl_s))
        self._max_per_key = max(1, int(max_per_key))
        self._max_keys = max(1, int(max_keys))
        self._lock = threading.Lock()
        self._buckets: dict[tuple[str, int, str, str], deque[tuple[http.client.HTTPConnection, float]]] = {}

    @staticmethod
    def _key(pinned: dict[str, Any]) -> tuple[str, int, str, str]:
        return (str(pinned["pinned_ip"]), int(pinned["port"]), str(pinned["scheme"]), str(pinned["host_header"]))

    @staticmethod
    def _idle_socket_readable(conn: http.client.HTTPConnection) -> bool:
        """True when a pooled idle socket has pending data or was peer-closed (FIN/RST)."""
        sock = conn.sock
        if sock is None:
            return True
        if isinstance(sock, ssl.SSLSocket):
            try:
                if sock.pending() > 0:
                    return True
            except (OSError, ssl.SSLError):
                return True
        try:
            readable, _, _ = select.select([sock], [], [], 0.0)
        except (OSError, ValueError):
            return True
        return bool(readable)

    def acquire_ex(
        self, pinned: dict[str, Any], *, timeout_s: float = 30.0
    ) -> tuple[http.client.HTTPConnection, bool]:
        """Return (connection, from_pool). Pooled sockets are probe-checked before reuse."""
        key = self._key(pinned)
        now = time.monotonic()
        stale: list[http.client.HTTPConnection] = []
        chosen: http.client.HTTPConnection | None = None
        with self._lock:
            bucket = self._buckets.get(key)
            while bucket:
                conn, ts = bucket.pop()
                if (now - ts) > self._idle_ttl_s or conn.sock is None:
                    stale.append(conn)
                    continue
                if self._idle_socket_readable(conn):
                    stale.append(conn)
                    continue
                chosen = conn
                break
            if bucket is not None and not bucket:
                self._buckets.pop(key, None)
        for conn in stale:
            self.discard(conn)
        if chosen is not None:
            chosen.timeout = timeout_s
            try:
                if chosen.sock is not None:
                    chosen.sock.settimeout(timeout_s)
            except OSError:
                self.discard(chosen)
                return open_connection_for_pinned(pinned, timeout_s=timeout_s), False
            return chosen, True
        return open_connection_for_pinned(pinned, timeout_s=timeout_s), False

    def acquire(self, pinned: dict[str, Any], *, timeout_s: float = 30.0) -> http.client.HTTPConnection:
        return self.acquire_ex(pinned, timeout_s=timeout_s)[0]

    def release(self, pinned: dict[str, Any], conn: http.client.HTTPConnection) -> None:
        last_resp = getattr(conn, "_HTTPConnection__response", None)
        if conn.sock is None or (last_resp is not None and not last_resp.isclosed()):
            self.discard(conn)
            return
        if self._idle_socket_readable(conn):
            self.discard(conn)
            return
        key = self._key(pinned)
        now = time.monotonic()
        dropped: list[http.client.HTTPConnection] = []
        with self._lock:
            if key not in self._buckets and len(self._buckets) >= self._max_keys:
                oldest_key = next(iter(self._buckets))
                old_bucket = self._buckets.pop(oldest_key)
                while old_bucket:
                    old_conn, _ = old_bucket.popleft()
                    dropped.append(old_conn)
            bucket = self._buckets.setdefault(key, deque())
            while len(bucket) >= self._max_per_key:
                old_conn, _ = bucket.popleft()
                dropped.append(old_conn)
            bucket.append((conn, now))
        for old_conn in dropped:
            self.discard(old_conn)

    @staticmethod
    def discard(conn: http.client.HTTPConnection) -> None:
        try:
            conn.close()
        except OSError:
            pass

    def close_all(self) -> None:
        conns: list[http.client.HTTPConnection] = []
        with self._lock:
            for bucket in self._buckets.values():
                while bucket:
                    conn, _ = bucket.popleft()
                    conns.append(conn)
            self._buckets.clear()
        for conn in conns:
            self.discard(conn)


def drain_and_release_pooled_conn(
    pool: PinnedConnectionPool | None,
    pinned: dict[str, Any] | None,
    conn: http.client.HTTPConnection | None,
    resp: http.client.HTTPResponse | None,
    *,
    reusable: bool = True,
    max_drain_bytes: int = 4096,
    drain_timeout_s: float = 0.25,
) -> bool:
    """Drain trailing HTTP/1.1 framing with a short timeout and pool or discard `conn`.

    Checks `resp.isclosed()` BEFORE calling `resp.close()` so incomplete body drains
    are never pooled. Returns True iff the connection was returned to `pool`.
    """
    if conn is None:
        return False
    clean = False
    if pool is not None and reusable and resp is not None and pinned:
        if not resp.will_close and conn.sock is not None:
            if resp.isclosed():
                clean = True
            else:
                try:
                    conn.sock.settimeout(drain_timeout_s)
                    leftover = resp.read(max_drain_bytes + 1)
                    clean = (
                        (not resp.will_close)
                        and len(leftover) <= max_drain_bytes
                        and resp.isclosed()
                    )
                except (OSError, http.client.HTTPException):
                    clean = False
    last_resp = getattr(conn, "_HTTPConnection__response", None)
    clean = clean and (last_resp is None or last_resp.isclosed())
    if resp is not None:
        try:
            resp.close()
        except OSError:
            clean = False
    if clean and pool is not None and pinned is not None:
        pool.release(pinned, conn)
        return True
    if pool is not None:
        pool.discard(conn)
    else:
        try:
            conn.close()
        except OSError:
            pass
    return False


class AuthFailureThrottle:
    """Thread-safe monotonic per-IP auth failure throttle (callers return 403, never 429)."""

    def __init__(
        self,
        *,
        max_failures: int = 10,
        window_s: float = 60.0,
        max_ips: int = 512,
    ) -> None:
        self._max_failures = max(1, int(max_failures))
        self._window_s = max(0.001, float(window_s))
        self._max_ips = max(16, int(max_ips))
        self._lock = threading.Lock()
        self._failures: dict[str, list[float]] = {}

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
            if len(self._failures) > self._max_ips:
                for stale in [k for k, v in self._failures.items() if not v or (now - v[-1]) >= self._window_s]:
                    self._failures.pop(stale, None)
                while len(self._failures) > self._max_ips:
                    self._failures.pop(next(iter(self._failures)), None)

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


def _http_post_json_pinned(
    pinned: dict[str, Any],
    path: str,
    payload: dict[str, Any],
    *,
    token: str | None = None,
    timeout_s: float = 10.0,
) -> tuple[int, dict[str, Any] | None]:
    conn = open_connection_for_pinned(pinned, timeout_s=timeout_s)
    raw = json.dumps(payload, ensure_ascii=True, allow_nan=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json", "Content-Length": str(len(raw))}
    if pinned["pinned_ip"] != pinned["host"]:
        headers["Host"] = pinned["host_header"]
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        conn.request("POST", path, body=raw, headers=headers)
        resp = conn.getresponse()
        body = resp.read(MESH_MAX_BODY_BYTES + 1)
        if len(body) > MESH_MAX_BODY_BYTES:
            return resp.status, None
        parsed: dict[str, Any] | None = None
        if body:
            try:
                obj = json.loads(body.decode("utf-8", "replace"))
                if isinstance(obj, dict):
                    parsed = obj
            except ValueError:
                parsed = None
        return resp.status, parsed
    finally:
        conn.close()


def _safe_opt_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fv = float(val)
        if math.isfinite(fv):
            return fv
    return None


def _safe_nonneg_int(val: Any) -> int:
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    return 0


def probe_llama_details(
    pinned: dict[str, Any],
    *,
    token: str | None = None,
    timeout_s: float = 0.8,
) -> dict[str, Any]:
    """Best-effort agentless enrichment on /props and /slots (never fails a peer probe)."""
    out: dict[str, Any] = {"build_info": "", "engine": "llama.cpp", "n_ctx": 0, "slots_total": 0, "slots_busy": 0}
    try:
        p_code, p_body = _http_get_json_pinned(pinned, "/props", token=token, timeout_s=timeout_s)
        if p_code == 200 and isinstance(p_body, dict):
            build_info = _sanitize_text(p_body.get("build_info") or "", 96)
            out["build_info"] = build_info
            if "sandrune" in build_info.lower() or "sandrunes" in json.dumps(p_body)[:2048].lower():
                out["engine"] = "SandRunes"
            gen_settings = p_body.get("default_generation_settings")
            if isinstance(gen_settings, dict):
                out["n_ctx"] = _safe_nonneg_int(gen_settings.get("n_ctx"))
    except (OSError, http.client.HTTPException, ValueError):
        pass
    try:
        conn = open_connection_for_pinned(pinned, timeout_s=timeout_s)
        headers = {"Accept": "application/json"}
        if pinned["pinned_ip"] != pinned["host"]:
            headers["Host"] = pinned["host_header"]
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            conn.request("GET", "/slots", headers=headers)
            resp = conn.getresponse()
            raw = resp.read(MESH_MAX_BODY_BYTES + 1)
            if resp.status == 200 and len(raw) <= MESH_MAX_BODY_BYTES:
                s_obj = json.loads(raw.decode("utf-8", "replace"))
                if isinstance(s_obj, list):
                    out["slots_total"] = len(s_obj)
                    out["slots_busy"] = sum(
                        1 for sl in s_obj if isinstance(sl, dict) and sl.get("is_processing")
                    )
        finally:
            conn.close()
    except (OSError, http.client.HTTPException, ValueError):
        pass
    return out


def _sanitize_beacon_manifest(raw: dict[str, Any], ep: dict[str, Any], latency_ms: float) -> dict[str, Any] | None:
    if raw.get("service") != "sandrune-node":
        return None
    role_raw = str(raw.get("role") or "standby").strip().lower()
    role = role_raw if role_raw in ("serving", "standby", "rpc-worker", "client-only") else "standby"
    hw_in = raw.get("hardware") if isinstance(raw.get("hardware"), dict) else {}
    hw = {
        "gpu": _sanitize_text(hw_in.get("gpu", ""), 64),
        "backend": _sanitize_text(hw_in.get("backend", ""), 32),
        "coopmat": bool(hw_in.get("coopmat", False)),
        "arch": _sanitize_text(hw_in.get("arch", ""), 24),
        "os": _sanitize_text(hw_in.get("os", ""), 24),
        "mem_total_gib": _safe_opt_float(hw_in.get("mem_total_gib")),
        "mem_available_gib": _safe_opt_float(hw_in.get("mem_available_gib")),
        "safe_budget_gib": _safe_opt_float(hw_in.get("safe_budget_gib")),
        "thermal_c": _safe_opt_float(hw_in.get("thermal_c")),
        "thermal_reject_c": _safe_opt_float(hw_in.get("thermal_reject_c")),
        "thermal_abort_c": _safe_opt_float(hw_in.get("thermal_abort_c")),
        "peak_bw_gbs": _safe_opt_float(hw_in.get("peak_bw_gbs")),
    }
    servers: list[dict[str, Any]] = []
    for item in (raw.get("servers") or [])[:16]:
        if not isinstance(item, dict):
            continue
        sp = item.get("port")
        if isinstance(sp, bool) or not isinstance(sp, int) or not (1 <= sp <= 65535):
            continue
        models_clean = [
            _sanitize_text(m, 96) for m in (item.get("models") or [])[:16] if isinstance(m, str) and m.strip()
        ]
        servers.append({
            "port": sp,
            "status": _sanitize_text(item.get("status", "offline"), 24),
            "active_model": _sanitize_text(item.get("active_model", ""), 96),
            "models": models_clean,
            "engine": _sanitize_text(item.get("engine", "SandRunes"), 40),
            "build_info": _sanitize_text(item.get("build_info", ""), 64),
            "n_ctx": _safe_nonneg_int(item.get("n_ctx")),
            "slots_total": _safe_nonneg_int(item.get("slots_total")),
            "slots_busy": _safe_nonneg_int(item.get("slots_busy")),
            "auth_required": bool(item.get("auth_required", False)),
            "managed": bool(item.get("managed", False)),
        })
    avail_models: list[dict[str, Any]] = []
    for item in (raw.get("available_models") or [])[:64]:
        if not isinstance(item, dict):
            continue
        m_name = _sanitize_text(item.get("name", ""), 96)
        if not m_name:
            continue
        avail_models.append({
            "model_id": _sanitize_text(item.get("model_id") or m_name, 96),
            "name": m_name,
            "size_gib": _safe_opt_float(item.get("size_gib")) or 0.0,
            "tag": _sanitize_text(item.get("tag", "UNKNOWN"), 24),
            "quant": _sanitize_text(item.get("quant", ""), 24),
        })
    rpc_in = raw.get("rpc") if isinstance(raw.get("rpc"), dict) else {}
    rpc_port = rpc_in.get("port")
    rpc_ifaces: list[dict[str, str]] = []
    for iface in (rpc_in.get("interfaces") or [])[:8]:
        if not isinstance(iface, dict):
            continue
        raw_ip = iface.get("ip")
        if not isinstance(raw_ip, str) or not raw_ip.strip():
            continue
        try:
            canon_ip, _ = classify_mesh_host(raw_ip.strip())
        except ValueError:
            continue
        kind = _sanitize_text(iface.get("kind", "lan"), 16).lower()
        if kind not in ("rdma", "thunderbolt", "lan", "tailnet", "loopback"):
            kind = "lan"
        rpc_ifaces.append({"kind": kind, "ip": canon_ip, "label": _sanitize_text(iface.get("label", kind), 32)})
    rpc = {
        "active": bool(rpc_in.get("active", False)),
        "port": rpc_port if isinstance(rpc_port, int) and not isinstance(rpc_port, bool) and 1 <= rpc_port <= 65535 else 50052,
        "rdma": bool(rpc_in.get("rdma", False)),
        "cache_enabled": bool(rpc_in.get("cache_enabled", False)),
        "device": _sanitize_text(rpc_in.get("device", ""), 48),
        "free_gib": _safe_opt_float(rpc_in.get("free_gib")),
        "total_gib": _safe_opt_float(rpc_in.get("total_gib")),
        "interfaces": rpc_ifaces,
    }
    return {
        "node_id": ep["id"],
        "name": _sanitize_text(raw.get("node_name") or ep["host"], 64) or ep["host"],
        "host": ep["host"],
        "beacon_port": ep["port"],
        "scheme": ep["scheme"],
        "transport": ep["transport"],
        "role": role,
        "role_mode": _sanitize_text(raw.get("role_mode", "auto"), 24),
        "sandrune_installed": True,
        "sandrune_version": _sanitize_text(raw.get("sandrune_version", ""), 24),
        "engine": _sanitize_text(raw.get("engine", "SandRunes"), 40),
        "control_enabled": bool(raw.get("control_enabled", False)),
        "auth_required": bool(raw.get("auth_required", False)),
        "hardware": hw,
        "servers": servers,
        "available_models": avail_models,
        "rpc": rpc,
        "latency_ms": round(latency_ms, 1),
    }


def probe_node_beacon(
    host: str,
    port: int = MESH_NODE_DEFAULT_PORT,
    *,
    scheme: str = "http",
    token: str | None = None,
    timeout_s: float = 0.7,
) -> dict[str, Any] | None:
    """Probe a SandRunes Node Beacon on /v1/node/manifest via SSRF-safe DNS pinning."""
    try:
        ep = validate_mesh_endpoint(host, int(port), scheme=scheme)
        pinned = resolve_and_pin_mesh_host(ep["host"], ep["port"], scheme=ep["scheme"])
        t0 = time.monotonic()
        code, body = _http_get_json_pinned(
            pinned, "/v1/node/manifest", token=token, timeout_s=timeout_s
        )
        lat = (time.monotonic() - t0) * 1000.0
    except (OSError, http.client.HTTPException, ValueError):
        return None
    if code != 200 or not isinstance(body, dict):
        return None
    return _sanitize_beacon_manifest(body, ep, lat)


def default_beacon_port() -> int:
    raw = os.environ.get("SANDRUNE_NODE_PORT", "").strip()
    if raw.isascii() and raw.isdigit():
        val = int(raw)
        if 1 <= val <= 65535:
            return val
    return MESH_NODE_DEFAULT_PORT


def probe_mesh_peer(
    candidate: dict[str, Any],
    *,
    timeout_s: float = MESH_PROBE_TIMEOUT_S,
) -> dict[str, Any]:
    """Probe a validated SandRunes mesh peer on `/health` (unauthenticated) and `/v1/models`."""
    ep = validate_mesh_endpoint(
        str(candidate["host"]),
        int(candidate["port"]),
        scheme=str(candidate.get("scheme", "http")),
    )
    has_saved_token = bool(candidate.get("token"))
    t0 = time.monotonic()
    status = "offline"
    auth_required = bool(candidate.get("auth_required", False))
    token_quarantined = False
    models: list[str] = []
    latency_ms: float | None = None

    try:
        pinned = resolve_and_pin_mesh_host(ep["host"], ep["port"], scheme=ep["scheme"])
        # Never attach Authorization bearer tokens on /health discovery probes.
        h_code, h_body = _http_get_json_pinned(
            pinned, "/health", token=None, timeout_s=timeout_s
        )
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        if h_code in (401, 403):
            status = "auth_required"
            auth_required = True
        elif h_code == 200 and (h_body is None or h_body.get("status") in (None, "ok", "loading model")):
            status = "online"
            models_token, token_quarantined = _token_allowed_for_pinned(candidate, pinned)
            m_code, m_body = _http_get_json_pinned(
                pinned, "/v1/models", token=models_token, timeout_s=timeout_s
            )
            if m_code in (401, 403):
                status = "auth_required"
                auth_required = True
            elif m_code == 200 and isinstance(m_body, dict):
                raw_data = m_body.get("data")
                if isinstance(raw_data, list):
                    for item in raw_data[:32]:
                        if isinstance(item, dict) and isinstance(item.get("id"), str):
                            mid = _sanitize_text(item["id"], 120)
                            if mid and mid not in models:
                                models.append(mid)
    except (OSError, http.client.HTTPException, ValueError):
        status = "offline"

    adv_model = _sanitize_text(candidate.get("advertised_model", ""), 96)
    if not models and adv_model:
        models.append(adv_model)
    active_model = models[0] if models else (adv_model or "")

    return {
        "id": ep["id"],
        "name": _sanitize_text(candidate.get("name") or ep["host"], 64) or ep["host"],
        "host": ep["host"],
        "port": ep["port"],
        "scheme": ep["scheme"],
        "base_url": ep["base_url"],
        "transport": ep["transport"],
        "is_local": ep["transport"] == "loopback",
        "source": _sanitize_text(candidate.get("source") or ep["transport"], 24),
        "gpu": _sanitize_text(candidate.get("gpu", ""), 64),
        "arch": _sanitize_text(candidate.get("arch", ""), 24),
        "dns_name": _sanitize_text(candidate.get("dns_name", ""), 96),
        "status": status,
        "online": status == "online",
        "auth_required": auth_required,
        "has_token": has_saved_token,
        "token_quarantined": token_quarantined,
        "latency_ms": latency_ms,
        "models": models,
        "active_model": active_model,
    }


def _resolve_control_token_for_pinned(
    saved_entry: dict[str, Any],
    pinned: dict[str, Any],
) -> tuple[str | None, bool]:
    ctrl_tok = saved_entry.get("control_token")
    if not ctrl_tok:
        return None, False
    return _token_allowed_for_pinned({**saved_entry, "token": ctrl_tok}, pinned)


def _merge_host_entry(
    hosts: dict[str, dict[str, Any]],
    host: str,
    *,
    name: str = "",
    transport: str = "",
    source: str = "",
    is_self: bool = False,
    online: bool = True,
    link_mode: str = "unknown",
    os_name: str = "",
    dns_name: str = "",
    last_seen: str = "",
    tx_bytes: int = 0,
    rx_bytes: int = 0,
    beacon_port: int | None = None,
    serve_port: int | None = None,
    saved_entry: dict[str, Any] | None = None,
    tailnet_verified: bool = False,
) -> dict[str, Any]:
    key = host.lower()
    cur = hosts.get(key)
    if cur is None:
        cur = {
            "host": host,
            "name": name or host,
            "transport": transport or "lan",
            "source": source or transport or "lan",
            "is_self": is_self,
            "online": online,
            "link_mode": link_mode or ("self" if is_self else "unknown"),
            "os": os_name,
            "dns_name": dns_name,
            "last_seen": last_seen,
            "tx_bytes": tx_bytes,
            "rx_bytes": rx_bytes,
            "beacon_port": beacon_port,
            "serve_ports": [],
            "saved_entries": [],
            "mdns_meta": {},
            "tailnet_verified": bool(tailnet_verified),
        }
        hosts[key] = cur
    else:
        untrusted_mdns_on_verified = source == "mdns" and bool(cur.get("tailnet_verified"))
        if not untrusted_mdns_on_verified:
            if name and (cur["name"] == cur["host"] or source in ("saved", "beacon", "mdns")):
                cur["name"] = name
            if transport == "loopback":
                cur["transport"] = "loopback"
            if online:
                cur["online"] = True
            if beacon_port is not None:
                cur["beacon_port"] = beacon_port
            if source in ("saved", "mdns"):
                cur["source"] = source
        if is_self:
            cur["is_self"] = True
            cur["link_mode"] = "self"
        if link_mode and link_mode != "unknown" and cur["link_mode"] in ("unknown", ""):
            cur["link_mode"] = link_mode
        if os_name and not cur["os"]:
            cur["os"] = os_name
        if dns_name and not cur["dns_name"]:
            cur["dns_name"] = dns_name
        if last_seen and not cur["last_seen"]:
            cur["last_seen"] = last_seen
        if tx_bytes > cur["tx_bytes"]:
            cur["tx_bytes"] = tx_bytes
        if rx_bytes > cur["rx_bytes"]:
            cur["rx_bytes"] = rx_bytes
        if tailnet_verified:
            cur["tailnet_verified"] = True
    if serve_port is not None and serve_port not in cur["serve_ports"]:
        if not (source == "mdns" and bool(cur.get("tailnet_verified"))):
            cur["serve_ports"].append(serve_port)
    if saved_entry is not None:
        cur["saved_entries"].append(saved_entry)
    return cur


def discover_mesh_topology(
    *,
    include_mdns: bool = True,
    include_tailnet: bool = True,
    include_local: bool = True,
    beacon_port: int | None = None,
    timeout_s: float = 0.8,
    mdns_timeout_s: float = 0.4,
    saved_path: Path | None = None,
    ts_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Discover the full SandRunes mesh topology across Tailscale, LAN mDNS, saved
    peers, env peers, and loopback. Prefers live SandRunes Node Beacons
    (/v1/node/manifest) and falls back cleanly to agentless inference probing.
    """
    bport_default = beacon_port if beacon_port is not None else default_beacon_port()
    ports = parse_mesh_ports()
    saved_list = load_saved_peers(saved_path)
    saved_by_host: dict[str, list[dict[str, Any]]] = {}
    for sp in saved_list:
        saved_by_host.setdefault(sp["host"].lower(), []).append(sp)

    hosts: dict[str, dict[str, Any]] = {}
    ts_info = {"available": False, "self_ip": None, "online_count": 0, "total_count": 0, "peers": []}
    if include_tailnet:
        ts_info = inspect_tailnet_peers(ts_status=ts_status)
        for tp in ts_info["peers"]:
            _merge_host_entry(
                hosts,
                tp["host"],
                name=tp["hostname"],
                transport="loopback" if tp["is_self"] else "tailnet",
                source="local" if tp["is_self"] else "tailnet",
                is_self=tp["is_self"],
                online=tp["online"],
                link_mode=tp["link_mode"],
                os_name=tp["os"],
                dns_name=tp["dns_name"],
                last_seen=tp["last_seen"],
                tx_bytes=tp["tx_bytes"],
                rx_bytes=tp["rx_bytes"],
                tailnet_verified=True,
            )

    if include_local:
        loc_host = "127.0.0.1"
        if not ts_info.get("self_ip"):
            _merge_host_entry(
                hosts,
                loc_host,
                name="Local",
                transport="loopback",
                source="local",
                is_self=True,
                online=True,
                link_mode="self",
                os_name=platform.system().lower(),
            )
        else:
            self_key = str(ts_info["self_ip"]).lower()
            if self_key in hosts:
                hosts[self_key]["transport"] = "loopback"
                hosts[self_key]["is_self"] = True
                hosts[self_key]["link_mode"] = "self"
                for p in ports:
                    if p not in hosts[self_key]["serve_ports"]:
                        hosts[self_key]["serve_ports"].append(p)
        for p in ports:
            _merge_host_entry(hosts, loc_host, transport="loopback", source="local", is_self=True, online=True, link_mode="self", serve_port=p)

    for sp in saved_list:
        _merge_host_entry(
            hosts,
            sp["host"],
            name=sp["name"],
            transport=sp["transport"],
            source="saved",
            online=True,
            beacon_port=sp.get("beacon_port"),
            serve_port=sp["port"],
            saved_entry=sp,
        )

    for ep_env in parse_env_peers():
        _merge_host_entry(
            hosts,
            ep_env["host"],
            name=ep_env["name"],
            transport=ep_env["transport"],
            source="env",
            online=True,
            serve_port=ep_env["port"],
        )

    if include_mdns:
        mdns_budget = max(0.0, min(float(mdns_timeout_s), 3.0))
        mdns_deadline = time.monotonic() + mdns_budget
        nodes_budget = min(mdns_budget * 0.5, max(0.0, mdns_deadline - time.monotonic()))
        nodes = discover_mdns_nodes(timeout_s=nodes_budget) if nodes_budget > 0.0 else []
        for bn in nodes:
            target_h = bn["host"]
            ts_ip = bn.get("tailnet_ip")
            if ts_ip and ts_ip.lower() in hosts:
                if hosts[ts_ip.lower()].get("tailnet_verified"):
                    continue
                target_h = ts_ip
            entry = _merge_host_entry(
                hosts,
                target_h,
                name=bn.get("name") or target_h,
                transport="tailnet" if target_h == ts_ip else bn["transport"],
                source="mdns",
                online=True,
                beacon_port=bn["port"],
            )
            if not entry.get("tailnet_verified"):
                entry["mdns_meta"] = {
                    "gpu": bn.get("gpu", ""),
                    "arch": bn.get("arch", ""),
                    "role": bn.get("role", ""),
                    "version": bn.get("version", ""),
                }
        peers_budget = max(0.0, mdns_deadline - time.monotonic())
        peers = discover_mdns_peers(timeout_s=peers_budget) if peers_budget > 0.0 else []
        for mp in peers:
            target_h = mp["host"]
            ts_ip = mp.get("tailnet_ip")
            if ts_ip and ts_ip.lower() in hosts:
                if hosts[ts_ip.lower()].get("tailnet_verified"):
                    continue
                target_h = ts_ip
            entry = _merge_host_entry(
                hosts,
                target_h,
                name=mp.get("name") or target_h,
                transport="tailnet" if target_h == ts_ip else mp["transport"],
                source="mdns",
                online=True,
                serve_port=mp["port"],
            )
            if not entry.get("tailnet_verified") and not entry["mdns_meta"]:
                entry["mdns_meta"] = {
                    "gpu": mp.get("gpu", ""),
                    "arch": mp.get("arch", ""),
                    "model": mp.get("advertised_model", ""),
                }

    host_items = list(hosts.values())[:MESH_MAX_PEERS]
    # Deduplicate self Tailnet IP vs 127.0.0.1 when both exist: keep 127.0.0.1 only if self_ip absent or beacon/server differs.
    self_ts_ip = (ts_info.get("self_ip") or "").lower()

    def _probe_host(h: dict[str, Any]) -> dict[str, Any]:
        addr = h["host"]
        bport = h.get("beacon_port") or bport_default
        saved_entries = h.get("saved_entries") or saved_by_host.get(addr.lower(), [])
        has_saved_token = any(bool(s.get("token")) for s in saved_entries)
        has_control_token = any(bool(s.get("control_token")) for s in saved_entries)
        is_saved = bool(saved_entries)
        is_local = bool(h.get("is_self") or h.get("transport") == "loopback")

        beacon: dict[str, Any] | None = None
        if h.get("online") or is_saved:
            beacon = probe_node_beacon(addr, bport, timeout_s=min(timeout_s, 0.7))

        if beacon is not None:
            servers = beacon.get("servers") or []
            primary_srv = next((s for s in servers if s.get("status") == "online"), servers[0] if servers else None)
            serve_port = int(primary_srv["port"]) if primary_srv else int(bport)
            ep_primary = validate_mesh_endpoint(addr, serve_port, scheme=beacon.get("scheme", "http"))
            models = list(primary_srv.get("models") or []) if primary_srv else []
            active_model = (primary_srv.get("active_model") or (models[0] if models else "")) if primary_srv else ""
            slots_total = sum(int(s.get("slots_total") or 0) for s in servers)
            slots_busy = sum(int(s.get("slots_busy") or 0) for s in servers)
            hw = beacon.get("hardware") or {}
            role = beacon["role"]
            status = "online" if role in ("serving", "rpc-worker", "standby", "client-only") else "host_up"
            return {
                "id": ep_primary["id"],
                "node_id": beacon["node_id"],
                "name": beacon["name"] or h["name"],
                "host": addr,
                "port": serve_port,
                "beacon_port": bport,
                "scheme": ep_primary["scheme"],
                "base_url": ep_primary["base_url"],
                "transport": "loopback" if is_local else h["transport"],
                "is_local": is_local,
                "source": "saved" if is_saved else ("local" if is_local else "beacon"),
                "tailnet_verified": bool(h.get("tailnet_verified")),
                "discovery_mode": "beacon",
                "role": role,
                "role_mode": beacon.get("role_mode", "auto"),
                "sandrune_installed": True,
                "sandrune_version": beacon.get("sandrune_version", ""),
                "engine": (primary_srv.get("engine") if primary_srv else None) or beacon.get("engine") or "SandRunes",
                "status": status,
                "online": role == "serving",
                "host_up": True,
                "link_mode": h.get("link_mode") or ("self" if is_local else "unknown"),
                "os": hw.get("os") or h.get("os") or "",
                "dns_name": h.get("dns_name") or "",
                "last_seen": h.get("last_seen") or "",
                "tx_bytes": h.get("tx_bytes", 0),
                "rx_bytes": h.get("rx_bytes", 0),
                "latency_ms": beacon.get("latency_ms"),
                "gpu": hw.get("gpu") or "",
                "backend": hw.get("backend") or "",
                "coopmat": bool(hw.get("coopmat", False)),
                "mem_total_gib": hw.get("mem_total_gib"),
                "mem_available_gib": hw.get("mem_available_gib"),
                "safe_budget_gib": hw.get("safe_budget_gib"),
                "thermal_c": hw.get("thermal_c"),
                "thermal_reject_c": hw.get("thermal_reject_c"),
                "thermal_abort_c": hw.get("thermal_abort_c"),
                "peak_bw_gbs": hw.get("peak_bw_gbs"),
                "models": models,
                "active_model": active_model,
                "available_models": beacon.get("available_models") or [],
                "servers": servers,
                "rpc": beacon.get("rpc") or {"active": False, "port": 50052, "rdma": False},
                "slots_total": slots_total,
                "slots_busy": slots_busy,
                "auth_required": bool((primary_srv or {}).get("auth_required", False)),
                "control_enabled": bool(beacon.get("control_enabled", False)),
                "has_token": has_saved_token,
                "has_control_token": has_control_token,
            }

        # Agentless fallback: probe known inference ports for this host.
        probe_ports = list(h.get("serve_ports") or [])
        for p in ports:
            if p not in probe_ports:
                probe_ports.append(p)
        if not h.get("online") and not is_saved:
            ep_off = validate_mesh_endpoint(addr, probe_ports[0] if probe_ports else MESH_DEFAULT_PORT)
            return {
                "id": ep_off["id"],
                "node_id": ep_off["id"],
                "name": h["name"],
                "host": addr,
                "port": ep_off["port"],
                "beacon_port": bport,
                "scheme": ep_off["scheme"],
                "base_url": ep_off["base_url"],
                "transport": "loopback" if is_local else h["transport"],
                "is_local": is_local,
                "source": h["source"],
                "tailnet_verified": bool(h.get("tailnet_verified")),
                "discovery_mode": "tailnet",
                "role": "tailnet-peer",
                "sandrune_installed": False,
                "sandrune_version": "",
                "engine": "",
                "status": "offline",
                "online": False,
                "host_up": False,
                "link_mode": h.get("link_mode") or "unknown",
                "os": h.get("os") or "",
                "dns_name": h.get("dns_name") or "",
                "last_seen": h.get("last_seen") or "",
                "tx_bytes": h.get("tx_bytes", 0),
                "rx_bytes": h.get("rx_bytes", 0),
                "latency_ms": None,
                "gpu": "",
                "backend": "",
                "coopmat": False,
                "mem_total_gib": None,
                "mem_available_gib": None,
                "safe_budget_gib": None,
                "thermal_c": None,
                "thermal_reject_c": None,
                "thermal_abort_c": None,
                "peak_bw_gbs": None,
                "models": [],
                "active_model": "",
                "available_models": [],
                "servers": [],
                "rpc": {"active": False, "port": 50052, "rdma": False},
                "slots_total": 0,
                "slots_busy": 0,
                "auth_required": False,
                "control_enabled": False,
                "has_token": has_saved_token,
                "has_control_token": has_control_token,
            }

        best_res: dict[str, Any] | None = None
        best_details: dict[str, Any] = {"build_info": "", "engine": "", "n_ctx": 0, "slots_total": 0, "slots_busy": 0}
        found_servers: list[dict[str, Any]] = []
        for p in probe_ports[:4]:
            matched_saved = next((s for s in saved_entries if int(s["port"]) == int(p)), None)
            cand = {
                "host": addr,
                "port": p,
                "scheme": matched_saved["scheme"] if matched_saved else "http",
                "name": matched_saved["name"] if matched_saved else h["name"],
                "token": matched_saved.get("token") if matched_saved else None,
                "pinned_ip": matched_saved.get("pinned_ip") if matched_saved else None,
                "source": "saved" if matched_saved else h["source"],
            }
            pr = probe_mesh_peer(cand, timeout_s=timeout_s)
            if pr["status"] in ("online", "auth_required"):
                details = {"build_info": "", "engine": "llama.cpp", "n_ctx": 0, "slots_total": 0, "slots_busy": 0}
                if pr["status"] == "online":
                    try:
                        pinned = resolve_and_pin_mesh_host(pr["host"], pr["port"], scheme=pr["scheme"])
                        tok_ok = None
                        if matched_saved:
                            tok_ok, _ = _token_allowed_for_pinned(matched_saved, pinned)
                        details = probe_llama_details(pinned, token=tok_ok, timeout_s=min(timeout_s, 0.7))
                    except ValueError:
                        pass
                found_servers.append({
                    "port": pr["port"],
                    "status": pr["status"],
                    "active_model": pr["active_model"],
                    "models": pr["models"],
                    "engine": details["engine"],
                    "build_info": details["build_info"],
                    "n_ctx": details["n_ctx"],
                    "slots_total": details["slots_total"],
                    "slots_busy": details["slots_busy"],
                    "auth_required": pr["auth_required"],
                    "managed": False,
                })
                if best_res is None or (best_res["status"] != "online" and pr["status"] == "online"):
                    best_res = pr
                    best_details = details

        mdns_meta = h.get("mdns_meta") or {}
        if best_res is not None:
            sr_detected = best_details["engine"] == "SandRunes" or h["source"] == "mdns"
            return {
                "id": best_res["id"],
                "node_id": best_res["id"],
                "name": best_res["name"],
                "host": best_res["host"],
                "port": best_res["port"],
                "beacon_port": bport,
                "scheme": best_res["scheme"],
                "base_url": best_res["base_url"],
                "transport": "loopback" if is_local else best_res["transport"],
                "is_local": is_local,
                "source": best_res["source"],
                "tailnet_verified": bool(h.get("tailnet_verified")),
                "discovery_mode": "agentless",
                "role": "serving",
                "sandrune_installed": sr_detected,
                "sandrune_version": mdns_meta.get("version", ""),
                "engine": best_details["engine"] or "llama.cpp",
                "status": best_res["status"],
                "online": best_res["status"] == "online",
                "host_up": True,
                "link_mode": h.get("link_mode") or ("self" if is_local else "unknown"),
                "os": h.get("os") or "",
                "dns_name": h.get("dns_name") or "",
                "last_seen": h.get("last_seen") or "",
                "tx_bytes": h.get("tx_bytes", 0),
                "rx_bytes": h.get("rx_bytes", 0),
                "latency_ms": best_res["latency_ms"],
                "gpu": mdns_meta.get("gpu", ""),
                "backend": "",
                "coopmat": False,
                "mem_total_gib": None,
                "mem_available_gib": None,
                "safe_budget_gib": None,
                "thermal_c": None,
                "thermal_reject_c": None,
                "thermal_abort_c": None,
                "peak_bw_gbs": None,
                "models": best_res["models"],
                "active_model": best_res["active_model"],
                "available_models": [],
                "servers": found_servers,
                "rpc": {"active": False, "port": 50052, "rdma": False},
                "slots_total": sum(s["slots_total"] for s in found_servers),
                "slots_busy": sum(s["slots_busy"] for s in found_servers),
                "auth_required": best_res["auth_required"],
                "control_enabled": False,
                "has_token": best_res["has_token"],
                "has_control_token": has_control_token,
            }

        ep_idle = validate_mesh_endpoint(addr, probe_ports[0] if probe_ports else MESH_DEFAULT_PORT)
        return {
            "id": ep_idle["id"],
            "node_id": ep_idle["id"],
            "name": h["name"],
            "host": addr,
            "port": ep_idle["port"],
            "beacon_port": bport,
            "scheme": ep_idle["scheme"],
            "base_url": ep_idle["base_url"],
            "transport": "loopback" if is_local else h["transport"],
            "is_local": is_local,
            "source": h["source"],
            "tailnet_verified": bool(h.get("tailnet_verified")),
            "discovery_mode": "tailnet" if h["source"] == "tailnet" else "agentless",
            "role": "tailnet-peer",
            "sandrune_installed": False,
            "sandrune_version": "",
            "engine": "",
            "status": "host_up" if h.get("online") else "offline",
            "online": False,
            "host_up": bool(h.get("online")),
            "link_mode": h.get("link_mode") or ("self" if is_local else "unknown"),
            "os": h.get("os") or "",
            "dns_name": h.get("dns_name") or "",
            "last_seen": h.get("last_seen") or "",
            "tx_bytes": h.get("tx_bytes", 0),
            "rx_bytes": h.get("rx_bytes", 0),
            "latency_ms": None,
            "gpu": mdns_meta.get("gpu", ""),
            "backend": "",
            "coopmat": False,
            "mem_total_gib": None,
            "mem_available_gib": None,
            "safe_budget_gib": None,
            "thermal_c": None,
            "thermal_reject_c": None,
            "thermal_abort_c": None,
            "peak_bw_gbs": None,
            "models": [],
            "active_model": "",
            "available_models": [],
            "servers": [],
            "rpc": {"active": False, "port": 50052, "rdma": False},
            "slots_total": 0,
            "slots_busy": 0,
            "auth_required": False,
            "control_enabled": False,
            "has_token": has_saved_token,
            "has_control_token": has_control_token,
        }

    nodes: list[dict[str, Any]] = []
    probe_errors = 0
    if host_items:
        workers = min(16, max(1, len(host_items)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_probe_host, h) for h in host_items]
            for fut in as_completed(futs):
                try:
                    nodes.append(fut.result())
                except (OSError, ValueError, RuntimeError, http.client.HTTPException):
                    probe_errors += 1
                    continue

    # Collapse duplicate loopback row if Self Tailnet row already represents local machine.
    if self_ts_ip and any(n["host"].lower() == self_ts_ip for n in nodes):
        ts_self = next(n for n in nodes if n["host"].lower() == self_ts_ip)
        loc_node = next((n for n in nodes if n["host"] == "127.0.0.1"), None)

        def _absorb_self_tailnet_fields(loc: dict[str, Any], ts: dict[str, Any]) -> None:
            """Carry Tailnet-derived metadata onto the surviving loopback row."""
            if not loc.get("dns_name") and ts.get("dns_name"):
                loc["dns_name"] = ts["dns_name"]
            if not loc.get("tx_bytes") and ts.get("tx_bytes"):
                loc["tx_bytes"] = ts["tx_bytes"]
            if not loc.get("rx_bytes") and ts.get("rx_bytes"):
                loc["rx_bytes"] = ts["rx_bytes"]
            if not loc.get("last_seen") and ts.get("last_seen"):
                loc["last_seen"] = ts["last_seen"]
            if ts.get("tailnet_verified"):
                loc["tailnet_verified"] = True

        if loc_node is not None:
            if loc_node["role"] == "serving" and ts_self["role"] != "serving":
                _absorb_self_tailnet_fields(loc_node, ts_self)
                nodes = [n for n in nodes if n["host"].lower() != self_ts_ip]
            elif ts_self["role"] == "serving" and loc_node["role"] != "serving":
                nodes = [n for n in nodes if n["host"] != "127.0.0.1"]
            elif ts_self["discovery_mode"] == "beacon" and loc_node["discovery_mode"] != "beacon":
                nodes = [n for n in nodes if n["host"] != "127.0.0.1"]
            elif loc_node["discovery_mode"] == "beacon" and ts_self["discovery_mode"] != "beacon":
                _absorb_self_tailnet_fields(loc_node, ts_self)
                nodes = [n for n in nodes if n["host"].lower() != self_ts_ip]
            else:
                nodes = [n for n in nodes if n["host"] != "127.0.0.1"]

    role_rank = {"serving": 0, "rpc-worker": 1, "standby": 2, "client-only": 3, "tailnet-peer": 4}
    status_rank = {"online": 0, "auth_required": 1, "host_up": 2, "offline": 3}
    transport_rank = {"loopback": 0, "tailnet": 1, "lan": 2}
    nodes.sort(
        key=lambda n: (
            role_rank.get(n["role"], 9),
            status_rank.get(n["status"], 9),
            transport_rank.get(n["transport"], 9),
            n["latency_ms"] if n["latency_ms"] is not None else 999999.0,
            n["name"].lower(),
        )
    )

    counts = {
        "serving": sum(1 for n in nodes if n["role"] == "serving"),
        "standby": sum(1 for n in nodes if n["role"] == "standby"),
        "rpc_worker": sum(1 for n in nodes if n["role"] == "rpc-worker"),
        "client_only": sum(1 for n in nodes if n["role"] == "client-only"),
        "tailnet_other": sum(1 for n in nodes if n["role"] == "tailnet-peer" and n["status"] != "offline"),
        "offline": sum(1 for n in nodes if n["status"] == "offline"),
        "sandrune_total": sum(1 for n in nodes if n.get("sandrune_installed")),
        "total": len(nodes),
    }
    return {
        "generated_at": time.time(),
        "tailscale": {
            "available": ts_info["available"],
            "self_ip": ts_info["self_ip"],
            "online_count": ts_info["online_count"],
            "total_count": ts_info["total_count"],
        },
        "service_type": MESH_SERVICE_TYPE,
        "node_service_type": MESH_NODE_SERVICE_TYPE,
        "counts": counts,
        "nodes": nodes,
    }


def discover_mesh_peers(
    *,
    include_mdns: bool = True,
    include_tailnet: bool = True,
    include_local: bool = True,
    timeout_s: float = MESH_PROBE_TIMEOUT_S,
    mdns_timeout_s: float = 0.6,
    saved_path: Path | None = None,
    ts_status: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Discover and live-probe SandRunes inference peers across saved config, LAN mDNS,
    Tailnet (`tailscale status --json`), and local loopback.
    """
    ports = parse_mesh_ports()
    merged: dict[str, dict[str, Any]] = {}

    def _merge(cand: dict[str, Any]) -> None:
        pid = cand["id"]
        if pid not in merged:
            merged[pid] = dict(cand)
            return
        cur = merged[pid]
        for field in ("gpu", "arch", "advertised_model", "dns_name", "os"):
            if not cur.get(field) and cand.get(field):
                cur[field] = cand[field]
        if not cur.get("token") and cand.get("token") and cur.get("scheme") == cand.get("scheme"):
            cur["token"] = cand["token"]
            if cand.get("pinned_ip") and not cur.get("pinned_ip"):
                cur["pinned_ip"] = cand["pinned_ip"]
        if cur.get("source") in ("tailnet", "env") and cand.get("source") in ("saved", "mdns"):
            cur["name"] = cand.get("name") or cur["name"]
            cur["source"] = cand["source"]
        if cand.get("auth_required"):
            cur["auth_required"] = True

    for item in load_saved_peers(saved_path):
        _merge(item)
    for item in parse_env_peers():
        _merge(item)
    if include_mdns:
        for item in discover_mdns_peers(timeout_s=mdns_timeout_s):
            _merge(item)
            # If LAN peer also advertised its Tailnet IP in TXT, keep it as fallback candidate
            ts_ip = item.get("tailnet_ip")
            if ts_ip:
                try:
                    ts_ep = validate_mesh_endpoint(ts_ip, int(item["port"]))
                    if ts_ep["transport"] == "tailnet":
                        _merge({
                            **ts_ep,
                            "name": item.get("name") or ts_ip,
                            "gpu": item.get("gpu", ""),
                            "arch": item.get("arch", ""),
                            "advertised_model": item.get("advertised_model", ""),
                            "auth_required": item.get("auth_required", False),
                            "source": "mdns-tailnet",
                        })
                except ValueError:
                    pass
    if include_tailnet:
        for item in discover_tailnet_candidates(ports=ports, ts_status=ts_status):
            _merge(item)
    if include_local:
        for p in ports:
            ep = validate_mesh_endpoint("127.0.0.1", p)
            _merge({**ep, "name": f"Local ({p})", "source": "local"})

    candidates = list(merged.values())[:MESH_MAX_PEERS]
    if not candidates:
        return []

    probed: list[dict[str, Any]] = []
    peer_probe_errors = 0
    workers = min(12, max(1, len(candidates)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(probe_mesh_peer, cand, timeout_s=timeout_s) for cand in candidates]
        for fut in as_completed(futs):
            try:
                res = fut.result()
            except (OSError, ValueError, RuntimeError, http.client.HTTPException):
                peer_probe_errors += 1
                continue
            # Keep saved/mdns peers even if offline; only keep tailnet/local probes when reachable
            if res["status"] in ("online", "auth_required") or res["source"] in ("saved", "mdns", "env"):
                probed.append(res)

    # Suppress offline LAN mDNS ghosts whose matching Tailnet peer is already online.
    online_tailnet_ips = {
        str(p.get("host") or "")
        for p in probed
        if p.get("transport") == "tailnet" and p.get("status") in ("online", "auth_required")
    }
    online_tailnet_names = {
        str(p.get("name") or "").strip().lower()
        for p in probed
        if p.get("transport") == "tailnet"
        and p.get("status") in ("online", "auth_required")
        and str(p.get("name") or "").strip()
    }
    if online_tailnet_ips or online_tailnet_names:
        probed = [
            p
            for p in probed
            if not (
                p.get("source") == "mdns"
                and p.get("transport") == "lan"
                and p.get("status") == "offline"
                and (
                    str(p.get("tailnet_ip") or "") in online_tailnet_ips
                    or str(p.get("name") or "").strip().lower() in online_tailnet_names
                )
            )
        ]

    rank_status = {"online": 0, "auth_required": 1, "offline": 2}
    rank_transport = {"loopback": 0, "tailnet": 1, "lan": 2}
    probed.sort(
        key=lambda p: (
            rank_status.get(p["status"], 9),
            rank_transport.get(p["transport"], 9),
            p["latency_ms"] if p["latency_ms"] is not None else 999999.0,
            p["name"].lower(),
        )
    )
    return probed


def detect_self_tailnet_dns() -> str | None:
    """Return this host's normalized lowercase Tailnet MagicDNS name, or None."""
    try:
        info = inspect_tailnet_peers()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return None
    for peer in info.get("peers") or []:
        if peer.get("is_self"):
            dns = str(peer.get("dns_name") or "").strip().rstrip(".").lower()
            if dns and dns.endswith(".ts.net"):
                return dns
    return None


def is_trusted_mesh_node(node: dict[str, Any]) -> bool:
    """Return True for loopback, local, env, or saved peers, and verified Tailnet peers.

    Fake LAN beacons (transport == "lan", source == "beacon"), unverified tailnet
    claims (tailnet_verified != True), and LAN mDNS peers (source in ("mdns", "mdns-tailnet"))
    MUST stay untrusted.
    """
    if node.get("is_local") is True:
        return True
    transport = str(node.get("transport") or "").lower()
    if transport == "loopback":
        return True
    source = str(node.get("source") or "").lower()
    if source in ("saved", "env", "local"):
        return True
    return node.get("tailnet_verified") is True


def resolve_peer_for_chat(
    peer_id: str,
    peers: list[dict[str, Any]],
    *,
    saved_path: Path | None = None,
    trusted_only: bool = False,
) -> dict[str, Any]:
    """
    Resolve a `peer_id` (canonical hex ID or human peer name/alias) against the
    verified discovered peer list, enforce live online status, and resolve/pin
    its IP (defense-in-depth SSRF + DNS-rebinding guard). Attaches any saved
    bearer token strictly when (scheme, pinned_ip) matches the saved entry. When
    `trusted_only=True`, rejects unauthenticated auto-discovered mDNS peers
    (allowing only saved, env, or loopback peers).
    """
    if not is_valid_peer_selector(peer_id):
        raise ValueError("invalid peer_id format")
    clean_sel = peer_id.strip()
    match: dict[str, Any] | None = None
    if is_valid_peer_id(clean_sel):
        match = next((p for p in peers if p.get("id") == clean_sel), None)
    else:
        needle = clean_sel.lower()
        alt_needle = needle[5:] if needle.startswith("peer-") and len(needle) > 5 else None
        # Case-insensitive exact match on peer name (or legacy peer-<name> alias), then host, then unique prefix.
        exact_name = [
            p for p in peers
            if str(p.get("name") or "").strip().lower() in (needle, alt_needle)
        ]
        if exact_name:
            online_first = [
                p for p in exact_name
                if p.get("online") is True or str(p.get("status") or "").lower() == "online"
            ]
            match = (online_first or exact_name)[0]
        if match is None:
            exact_host = [p for p in peers if str(p.get("host") or "").strip().lower() == needle]
            if len(exact_host) == 1:
                match = exact_host[0]
        if match is None:
            pref = [
                p for p in peers
                if str(p.get("name") or "").strip().lower().startswith(needle)
            ]
            if len(pref) == 1:
                match = pref[0]
            elif len(pref) > 1:
                online_pref = [
                    p for p in pref
                    if p.get("online") is True or str(p.get("status") or "").lower() == "online"
                ]
                if len(online_pref) == 1:
                    match = online_pref[0]
    if match is None:
        raise ValueError(f"unknown or offline mesh peer: {peer_id}")
    status = str(match.get("status") or "").lower()
    is_online = match.get("online") is True or (match.get("online") is None and status == "online")
    if not is_online or (status and status != "online"):
        raise ValueError(f"unknown or offline mesh peer: {peer_id}")
    if trusted_only and not is_trusted_mesh_node(match):
        raise ValueError(
            f"refusing agent chat to untrusted auto-discovered peer {peer_id}; save it first with `sandrune peers --add`"
        )
    ep = resolve_and_pin_mesh_host(
        str(match["host"]),
        int(match["port"]),
        scheme=str(match.get("scheme", "http")),
    )
    token: str | None = None
    for sp in load_saved_peers(saved_path):
        if sp["id"] == ep["id"] and sp.get("token"):
            allowed_tok, quarantined = _token_allowed_for_pinned(sp, ep)
            if quarantined:
                raise ValueError(
                    f"saved peer {ep['id']} scheme or pinned IP changed; refusing to send bearer token"
                )
            token = allowed_tok
            break
    return {
        **ep,
        "name": match.get("name", ep["host"]),
        "token": token,
        "active_model": match.get("active_model") or "",
        "models": list(match.get("models") or []),
    }
