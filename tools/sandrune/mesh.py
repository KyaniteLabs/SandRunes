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

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import http.client
import ipaddress
import json
import os
from pathlib import Path
import platform
import re
import secrets
import shutil
import socket
import ssl
import struct
import subprocess
import tempfile
import threading
import time
from typing import Any
import urllib.parse

MESH_SERVICE_TYPE = "_sandrune._tcp"
MESH_MDNS_SERVICE = "_sandrune._tcp.local."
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
        pinned_ip_raw = item.get("pinned_ip")
        clean_pin: str | None = None
        if isinstance(pinned_ip_raw, str) and pinned_ip_raw.strip():
            try:
                p_host, _ = classify_mesh_host(pinned_ip_raw.strip())
                ipaddress.ip_address(p_host)
                clean_pin = p_host
            except ValueError:
                clean_pin = None
        out.append({
            **ep,
            "name": _sanitize_text(item.get("name") or ep["host"], 64) or ep["host"],
            "token": clean_tok,
            "pinned_ip": clean_pin,
            "source": "saved",
        })
    return out


def _atomic_write_json_0600(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        try:
            os.fchmod(fd, 0o600)
        except (AttributeError, OSError):
            pass
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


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
            "pinned_ip": peer.get("pinned_ip"),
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
    pinned_ip: str | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    ep = validate_mesh_endpoint(host, port, scheme=scheme)
    clean_name = _sanitize_text(name or ep["host"], 64) or ep["host"]
    clean_tok: str | None = None
    if token is not None and str(token).strip():
        clean_tok = _reject_ctrl(str(token).strip(), "token")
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
    for entry in peers:
        if entry["id"] == ep["id"]:
            entry["name"] = clean_name
            entry["scheme"] = ep["scheme"]
            if resolved_pin is not None:
                entry["pinned_ip"] = resolved_pin
            if clean_tok is not None:
                entry["token"] = clean_tok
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
            "pinned_ip": resolved_pin,
        })
    serial = [_serialize_peer(p) for p in peers]
    _atomic_write_json_0600(cfg, {"version": 1, "peers": serial})
    return {
        "id": ep["id"],
        "name": clean_name,
        "host": ep["host"],
        "port": ep["port"],
        "scheme": ep["scheme"],
        "transport": ep["transport"],
        "base_url": ep["base_url"],
        "pinned_ip": resolved_pin,
        "has_token": bool(clean_tok),
    }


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
        txt = txts.get(inst, {})
        candidate_hosts = addrs.get(target_host, []) or [target_host]
        # Prefer IPv4 LAN/Tailnet addresses over hostname when available
        chosen_ep: dict[str, Any] | None = None
        for cand in candidate_hosts:
            try:
                chosen_ep = validate_mesh_endpoint(cand, port)
                break
            except ValueError:
                continue
        if chosen_ep is None:
            continue
        node_name = _sanitize_text(txt.get("node") or inst.split(".")[0], 64) or chosen_ep["host"]
        peers.append({
            **chosen_ep,
            "name": node_name,
            "gpu": _sanitize_text(txt.get("gpu", ""), 64),
            "arch": _sanitize_text(txt.get("arch", ""), 24),
            "advertised_model": _sanitize_text(txt.get("model", ""), 96),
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


def detect_tailscale_status(timeout_s: float = 2.0) -> dict[str, Any] | None:
    """Read local `tailscale status --json` if Tailscale CLI is available (read-only)."""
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
        return None
    if res.returncode != 0 or not res.stdout.strip():
        return None
    try:
        data = json.loads(res.stdout)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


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
            out.append({
                **ep,
                "name": host_name,
                "dns_name": dns_name,
                "os": peer_os,
                "source": "tailnet",
            })
    return out


def discover_mdns_peers(timeout_s: float = 0.8) -> list[dict[str, Any]]:
    """Query LAN mDNS multicast (224.0.0.251:5353) for `_sandrune._tcp.local.` peers."""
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
        sock.settimeout(min(0.25, max(0.05, timeout_s)))
        query = build_mdns_ptr_query(MESH_MDNS_SERVICE)
        sock.sendto(query, (MESH_MDNS_GROUP, MESH_MDNS_PORT))
        deadline = time.monotonic() + max(0.1, min(timeout_s, 3.0))
        while time.monotonic() < deadline:
            try:
                data, _addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            for peer in parse_mdns_response(data):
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
                    [dns_sd, "-R", safe_name, MESH_SERVICE_TYPE, "local", str(self.port), *txt_args],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.backend = "dns-sd"
                return self.backend
            if avahi:
                cmd = [avahi]
                if os.path.basename(avahi) == "avahi-publish":
                    cmd.append("-s")
                cmd.extend(["--", safe_name, MESH_SERVICE_TYPE, str(self.port), *txt_args])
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
        sock: socket.socket | None = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if hasattr(socket, "SO_REUSEPORT"):
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                except OSError:
                    pass
            sock.bind(("", MESH_MDNS_PORT))
            mreq = struct.pack("4s4s", socket.inet_aton(MESH_MDNS_GROUP), socket.inet_aton("0.0.0.0"))
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 255)
            sock.settimeout(0.5)
            response = build_mdns_service_response(
                self.node_name,
                f"{self.node_name}.local",
                self.lan_ip,
                self.port,
                self.txt_map(),
            )
            # Send initial unsolicited announcement
            try:
                sock.sendto(response, (MESH_MDNS_GROUP, MESH_MDNS_PORT))
            except OSError:
                pass
            svc_bytes = encode_dns_name(MESH_MDNS_SERVICE).lower()
            while not self._stop.is_set():
                try:
                    data, addr = sock.recvfrom(4096)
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
                        sock.sendto(response, (MESH_MDNS_GROUP, MESH_MDNS_PORT))
                        if addr and addr[1] != MESH_MDNS_PORT:
                            sock.sendto(response, addr)
                    except OSError:
                        pass
        except OSError:
            return
        finally:
            if sock is not None:
                try:
                    sock.close()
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
        exp_host, _ = classify_mesh_host(expected_pinned_ip.strip())
        ipaddress.ip_address(exp_host)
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
                resolved_ip, _ = classify_mesh_host(raw_ip)
                try:
                    ipaddress.ip_address(resolved_ip)
                except ValueError as exc:
                    raise ValueError(f"mesh host {canon!r} resolved to non-IP {resolved_ip!r}") from exc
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
    return {
        **ep,
        "pinned_ip": pinned_ip,
        "host_header": host_header,
    }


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
        return http.client.HTTPSConnection(pinned["pinned_ip"], int(pinned["port"]), timeout=timeout_s)
    return http.client.HTTPConnection(pinned["pinned_ip"], int(pinned["port"]), timeout=timeout_s)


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
    workers = min(12, max(1, len(candidates)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(probe_mesh_peer, cand, timeout_s=timeout_s) for cand in candidates]
        for fut in as_completed(futs):
            try:
                res = fut.result()
            except Exception:
                continue
            # Keep saved/mdns peers even if offline; only keep tailnet/local probes when reachable
            if res["status"] in ("online", "auth_required") or res["source"] in ("saved", "mdns", "env"):
                probed.append(res)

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


def resolve_peer_for_chat(
    peer_id: str,
    peers: list[dict[str, Any]],
    *,
    saved_path: Path | None = None,
    trusted_only: bool = False,
) -> dict[str, Any]:
    """
    Resolve a `peer_id` against the verified discovered peer list, enforce live
    online status, and resolve/pin its IP (defense-in-depth SSRF + DNS-rebinding
    guard). Attaches any saved bearer token strictly when (scheme, pinned_ip)
    matches the saved entry. When `trusted_only=True`, rejects unauthenticated
    auto-discovered mDNS peers (allowing only saved, env, or loopback peers).
    """
    if not is_valid_peer_id(peer_id):
        raise ValueError("invalid peer_id format")
    match = next((p for p in peers if p.get("id") == peer_id), None)
    if match is None:
        raise ValueError(f"unknown or offline mesh peer: {peer_id}")
    status = str(match.get("status") or "").lower()
    is_online = match.get("online") is True or (match.get("online") is None and status == "online")
    if not is_online or (status and status != "online"):
        raise ValueError(f"unknown or offline mesh peer: {peer_id}")
    if trusted_only:
        src = str(match.get("source") or "").lower()
        is_loc = match.get("is_local") is True or match.get("transport") == "loopback"
        if not is_loc and src not in ("saved", "env", "local"):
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
    }
