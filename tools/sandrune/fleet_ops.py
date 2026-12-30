#!/usr/bin/env python3
"""Pure-stdlib fleet operations guardrail CLI: census, parity, check-route, and safe-rm.

Reads host topology from JSON (default: ~/.config/sandrune/fleet_topology.json) so public
repository code carries zero private hostnames, IPs, or usernames.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import ipaddress
import json
import pathlib
import shlex
import subprocess
import sys
from typing import Any

DEFAULT_TOPOLOGY = pathlib.Path.home() / ".config/sandrune/fleet_topology.json"


def load_topology(path: str | pathlib.Path) -> dict[str, Any]:
    resolved = pathlib.Path(path).expanduser()
    if not resolved.is_file():
        raise SystemExit(
            f"ERROR: fleet topology file not found at {resolved} "
            "(pass --topology <path> or create ~/.config/sandrune/fleet_topology.json)"
        )
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"ERROR: invalid fleet topology JSON at {resolved}: {exc}") from exc
    if not isinstance(data, dict):
        raise SystemExit(f"ERROR: fleet topology root at {resolved} must be a JSON object")
    return data


def build_ssh_cmd(ssh_target: str, remote_cmd: str, *, use_stdin: bool = False) -> list[str]:
    """Build SSH command args, refusing -n whenever stdin data will be piped."""
    flags = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
    if not use_stdin:
        flags.insert(0, "-n")
    if ":" in ssh_target and "@" not in ssh_target:
        jump, inner = ssh_target.split(":", 1)
        inner_q = remote_cmd.replace("'", "'\"'\"'")
        return ["ssh", *flags, jump, f"ssh -o BatchMode=yes -o ConnectTimeout=8 {inner} '{inner_q}'"]
    return ["ssh", *flags, ssh_target, remote_cmd]


def build_bounded_remote_script(remote_cmd: str, timeout_s: int = 60) -> str:
    """Wrap a remote command with PID logging and a hard timeout (1..3600s)."""
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, int) or not (1 <= timeout_s <= 3600):
        raise ValueError(f"timeout_s must be an integer in 1..3600, got {timeout_s!r}")
    if not remote_cmd or not remote_cmd.strip():
        raise ValueError("remote_cmd must be non-empty")
    return f'echo "REMOTE_PID=$$"; timeout {timeout_s} bash -lc {shlex.quote(remote_cmd)}'


def validate_ssh_args(argv: list[str], *, has_stdin: bool) -> list[str]:
    issues: list[str] = []
    if has_stdin and "-n" in argv:
        issues.append("ssh -n redirects stdin from /dev/null and silently swallows heredoc/pipe scripts")
    return issues


def is_public_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str.strip("[]"))
    except ValueError:
        return False
    return bool(addr.is_global)


def evaluate_overlay_route(status_text: str, target_ip: str, *, size_bytes: int = 0) -> dict[str, Any]:
    """Detect WAN hairpin or relay endpoints on overlay peers before bulk (>1 GiB) transfers."""
    bulk = size_bytes >= 1024 * 1024 * 1024
    matched_line = ""
    target_tok = target_ip.strip()
    for line in status_text.splitlines():
        if target_tok and target_tok in line.split():
            matched_line = line.strip()
            break
    if not matched_line:
        return {
            "ok": not bulk,
            "route": "unknown",
            "warning": "target IP absent from status output",
            **({"reason": "refusing >= 1 GiB transfer over unverified overlay route"} if bulk else {}),
        }
    low = matched_line.lower()
    if "relay " in low:
        return {
            "ok": not bulk,
            "route": "relay",
            "line": matched_line,
            "reason": "overlay traffic uses relay; switch to direct LAN for transfers >= 1 GiB",
        }
    if "direct " in low:
        after = matched_line.split("direct ", 1)[1].split()[0].rstrip(",;")
        host_part = after.rsplit(":", 1)[0] if ":" in after else after
        if is_public_ip(host_part):
            return {
                "ok": not bulk,
                "route": "wan_hairpin",
                "endpoint": after,
                "line": matched_line,
                "reason": "direct endpoint is a public WAN IP (NAT hairpin); switch to RFC1918 LAN IP",
            }
        return {"ok": True, "route": "direct_lan", "endpoint": after, "line": matched_line}
    return {"ok": True, "route": "direct_unknown", "line": matched_line}


def sha256_tree(root: pathlib.Path) -> list[tuple[str, int, str]]:
    """Return sorted (relative_path, size_bytes, sha256_hex) manifest for regular files under root."""
    out: list[tuple[str, int, str]] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        h = hashlib.sha256()
        with p.open("rb") as fh:
            while True:
                buf = fh.read(4 * 1024 * 1024)
                if not buf:
                    break
                h.update(buf)
        out.append((str(p.relative_to(root)), p.stat().st_size, h.hexdigest()))
    return out


def verify_safe_to_remove(
    src_manifest: list[tuple[str, int, str]],
    dst_manifest: list[tuple[str, int, str]],
    inbound_symlinks: list[str],
) -> tuple[bool, list[str]]:
    """Fail-closed deletion guard requiring zero inbound symlinks and identical sorted manifest."""
    reasons: list[str] = []
    if inbound_symlinks:
        reasons.append(f"inbound symlink reference(s) found: {inbound_symlinks[:5]}")
    if sorted(src_manifest) != sorted(dst_manifest):
        src_set = set(src_manifest)
        dst_set = set(dst_manifest)
        missing = sorted(src_set - dst_set)
        reasons.append(f"manifest mismatch: {len(missing)} source file(s) absent or differing at destination")
    if not src_manifest:
        reasons.append("source manifest is empty; refusing blind removal")
    return len(reasons) == 0, reasons


def probe_host(host: dict[str, Any], req_configs: list[str]) -> dict[str, Any]:
    repo_path = host.get("repo_path")
    cfg_dir = host.get("config_dir")
    df_paths = host.get("df_paths") or ["/"]
    health_urls = host.get("health_urls") or []

    lines = ["set -u"]
    if repo_path:
        lines.append(f"echo SHA=$(git -C '{repo_path}' rev-parse --short HEAD 2>/dev/null || echo MISSING)")
    else:
        lines.append("echo SHA=NA")
    if cfg_dir:
        parts = []
        for c in req_configs:
            fp = f"{cfg_dir}/{c}"
            parts.append(
                f"if [ -f '{fp}' ]; then "
                f"m=$(stat -Lc '%a' '{fp}' 2>/dev/null || stat -Lf '%Lp' '{fp}' 2>/dev/null || echo ERR); "
                f"echo '{c}:'\"$m\"; "
                f"else echo '{c}:MISSING'; fi"
            )
        missing_cmd = "; ".join(parts)
        lines.append(f"echo CFG=$({missing_cmd} | tr '\\n' ' ')")
    else:
        lines.append("echo CFG=NA")
    lines.append("echo DF=$(df -P " + " ".join(f"'{p}'" for p in df_paths) + " 2>/dev/null | awk 'NR>1{print $6\":\"$5\":\"$4}' | paste -sd, -)")
    if health_urls:
        hcmd = " ".join(
            f"curl -s -o /dev/null -w '{u}=%{{http_code}},' --max-time 3 '{u}' || echo '{u}=ERR,'"
            for u in health_urls
        )
        lines.append(f"echo HEALTH=$({hcmd})")
    else:
        lines.append("echo HEALTH=NA")
    script = "; ".join(lines)

    try:
        if host.get("ssh_target") == "local":
            res = subprocess.run(["bash", "-c", script], text=True, capture_output=True, timeout=15)
        else:
            cmd = build_ssh_cmd(host["ssh_target"], script, use_stdin=False)
            res = subprocess.run(cmd, text=True, capture_output=True, timeout=18)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"name": host["name"], "ok": False, "error": str(exc)}

    if res.returncode != 0:
        return {"name": host["name"], "ok": False, "error": res.stderr.strip() or f"exit {res.returncode}"}

    parsed: dict[str, Any] = {"name": host["name"], "ok": True}
    for ln in res.stdout.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            parsed[k.strip().lower()] = v.strip()
    return parsed


def cmd_census(args: argparse.Namespace) -> int:
    topo = load_topology(args.topology)
    req_cfgs = topo.get("required_client_configs") or []
    hosts = topo.get("hosts") or []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(8, len(hosts)))) as pool:
        rows = list(pool.map(lambda h: probe_host(h, req_cfgs), hosts))
    print(json.dumps({"expected_git_sha": topo.get("expected_git_sha"), "hosts": rows}, indent=2))
    return 0 if all(r.get("ok") for r in rows) else 1


def cmd_parity(args: argparse.Namespace) -> int:
    topo = load_topology(args.topology)
    exp_sha = topo.get("expected_git_sha")
    req_cfgs = topo.get("required_client_configs") or []
    hosts = topo.get("hosts") or []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(8, len(hosts)))) as pool:
        rows = list(pool.map(lambda h: probe_host(h, req_cfgs), hosts))
    failures: list[str] = []
    for r in rows:
        name = r["name"]
        if not r.get("ok"):
            failures.append(f"{name}: unreachable ({r.get('error')})")
            continue
        sha = r.get("sha", "NA")
        if exp_sha and sha not in ("NA", exp_sha) and not sha.startswith(exp_sha):
            failures.append(f"{name}: git SHA {sha} != expected {exp_sha}")
        cfg = r.get("cfg", "NA")
        if cfg != "NA":
            if "MISSING" in cfg:
                failures.append(f"{name}: missing client config(s): {cfg}")
            for tok in cfg.split():
                if ":" in tok:
                    fname, mode = tok.split(":", 1)
                    if mode == "MISSING":
                        continue
                    if not mode.isdigit():
                        failures.append(f"{name}: {fname} stat/permission probe failed ({mode})")
                    elif mode not in ("600", "400"):
                        failures.append(f"{name}: {fname} mode {mode} exceeds 0600")
    payload = {"ok": len(failures) == 0, "expected_git_sha": exp_sha, "failures": failures, "hosts": rows}
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        for f in failures:
            print(f"FAIL: {f}")
        print(f"FLEET_PARITY={'PASS' if payload['ok'] else 'FAIL'}")
    return 0 if payload["ok"] else 1


def cmd_check_route(args: argparse.Namespace) -> int:
    if args.status_file:
        text = pathlib.Path(args.status_file).read_text(encoding="utf-8")
    else:
        try:
            res = subprocess.run(["tailscale", "status"], text=True, capture_output=True, timeout=10)
            if res.returncode != 0:
                err = (res.stderr or res.stdout or f"exit {res.returncode}").strip()
                print(json.dumps({"ok": False, "error": f"tailscale status failed: {err}"}))
                return 1
            text = res.stdout
        except (OSError, subprocess.SubprocessError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}))
            return 1
    out = evaluate_overlay_route(text, args.target_ip, size_bytes=int(args.size_gib * 1024**3))
    print(json.dumps(out, indent=2))
    return 0 if out.get("ok") else 2


def cmd_safe_rm(args: argparse.Namespace) -> int:
    src = pathlib.Path(args.src)
    dst = pathlib.Path(args.dst)
    if not src.is_dir() or not dst.is_dir():
        print("FAIL: both --src and --dst must be existing directories", file=sys.stderr)
        return 2
    inbound: list[str] = []
    for root_s in args.scan_root or []:
        rp = pathlib.Path(root_s)
        if not rp.is_dir():
            continue
        for p in rp.rglob("*"):
            if p.is_symlink():
                try:
                    target = str(p.resolve(strict=False))
                except OSError:
                    continue
                if target == str(src.resolve()) or target.startswith(str(src.resolve()) + "/"):
                    inbound.append(str(p))
    ok, reasons = verify_safe_to_remove(sha256_tree(src), sha256_tree(dst), inbound)
    if not ok:
        print(json.dumps({"ok": False, "reasons": reasons}, indent=2), file=sys.stderr)
        return 2
    print(json.dumps({"ok": True, "note": "verified safe; dry-run only in guardrail CLI"}, indent=2))
    return 0


def cmd_bounded_cmd(args: argparse.Namespace) -> int:
    try:
        script = build_bounded_remote_script(args.remote_cmd, timeout_s=args.timeout_s)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 2
    argv = build_ssh_cmd(args.target, script, use_stdin=False)
    if args.dry_run:
        print(json.dumps({"ok": True, "dry_run": True, "timeout_s": args.timeout_s, "argv": argv}, indent=2))
        return 0
    try:
        res = subprocess.run(argv, text=True, capture_output=True, timeout=args.timeout_s + 10, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 1
    if res.stdout:
        sys.stdout.write(res.stdout)
    if res.stderr:
        sys.stderr.write(res.stderr)
    return int(res.returncode)


def main() -> int:
    ap = argparse.ArgumentParser(description="SandRunes fleet operations guardrail CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("census", help="Parallel host health, git SHA, and disk census")
    p_c.add_argument("--topology", default=str(DEFAULT_TOPOLOGY))
    p_c.set_defaults(func=cmd_census)

    p_p = sub.add_parser("parity", help="Assert deployed git SHA and 0600 client-config parity")
    p_p.add_argument("--topology", default=str(DEFAULT_TOPOLOGY))
    p_p.add_argument("--json", action="store_true")
    p_p.set_defaults(func=cmd_parity)

    p_r = sub.add_parser("check-route", help="Detect WAN hairpin or relay before bulk transfers")
    p_r.add_argument("--target-ip", required=True)
    p_r.add_argument("--size-gib", type=float, default=1.0)
    p_r.add_argument("--status-file", help="Read overlay status output from file instead of live CLI")
    p_r.set_defaults(func=cmd_check_route)

    p_b = sub.add_parser("bounded-cmd", help="Run a remote command with ssh -n, REMOTE_PID logging, and hard timeout")
    p_b.add_argument("--target", required=True)
    p_b.add_argument("--timeout-s", type=int, default=60)
    p_b.add_argument("--cmd", dest="remote_cmd", required=True)
    p_b.add_argument("--dry-run", action="store_true")
    p_b.set_defaults(func=cmd_bounded_cmd)

    p_s = sub.add_parser("safe-rm", help="Verify zero inbound symlinks and identical SHA-256 manifest before deleting staging")
    p_s.add_argument("--src", required=True)
    p_s.add_argument("--dst", required=True)
    p_s.add_argument("--scan-root", action="append", help="Directory to scan for symlinks targeting --src")
    p_s.set_defaults(func=cmd_safe_rm)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
