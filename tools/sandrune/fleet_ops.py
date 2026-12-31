#!/usr/bin/env python3
"""Pure-stdlib fleet operations guardrail CLI: census, parity, check-route, safe-rm, build-doctor, stack-check.

Reads host topology from JSON (default: ~/.config/sandrune/fleet_topology.json) so public
repository code carries zero private hostnames, IPs, or usernames.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import ipaddress
import json
import os
import pathlib
import re
import shlex
import shutil
import signal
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
    return f'echo "REMOTE_PID=$$"; timeout -k 5s --signal=TERM {timeout_s} bash -lc {shlex.quote(remote_cmd)}'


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
        proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=args.timeout_s + 10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
            print(json.dumps({"ok": False, "error": f"bounded-cmd local timeout after {args.timeout_s + 10}s"}), file=sys.stderr)
            return 124
    except (OSError, subprocess.SubprocessError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 1
    if stdout:
        sys.stdout.write(stdout)
    if stderr:
        sys.stderr.write(stderr)
    return int(proc.returncode)


_CCACHE_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")


def _parse_ccache_size_gib(raw: str) -> float | None:
    """Parse a ccache max_size string (e.g. '5.0G', '10Gi', '512M', '0') into GiB.

    Returns float('inf') for 0 (ccache unlimited), or None if unparseable.
    """
    m = _CCACHE_SIZE_RE.match(raw)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if val == 0.0:
        return float("inf")
    scale_bytes = {
        "": 1.0,
        "b": 1.0,
        "k": 1000.0,
        "kb": 1000.0,
        "ki": 1024.0,
        "kib": 1024.0,
        "m": 1000.0**2,
        "mb": 1000.0**2,
        "mi": 1024.0**2,
        "mib": 1024.0**2,
        "g": 1000.0**3,
        "gb": 1000.0**3,
        "gi": 1024.0**3,
        "gib": 1024.0**3,
        "t": 1000.0**4,
        "tb": 1000.0**4,
        "ti": 1024.0**4,
        "tib": 1024.0**4,
    }
    factor = scale_bytes.get(unit)
    if factor is None:
        return None
    return (val * factor) / float(1024**3)


def _read_ccache_conf(path: pathlib.Path) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        out[k.strip().lower()] = v.strip()
    return out


def _probe_ccache_config(
    config_dir: pathlib.Path,
    *,
    ccache_conf: pathlib.Path | None = None,
    use_ccache_cli: bool = True,
) -> tuple[dict[str, str], str]:
    """Return (config_map, source) for max_size and hash_dir."""
    cfg: dict[str, str] = {}
    if use_ccache_cli and shutil.which("ccache"):
        sources: list[str] = []
        for key in ("max_size", "hash_dir"):
            try:
                res = subprocess.run(
                    ["ccache", "--get-config", key],
                    text=True,
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                break
            if res.returncode == 0 and res.stdout.strip():
                cfg[key] = res.stdout.strip()
                sources.append(key)
        if len(sources) == 2:
            return cfg, "ccache-cli"

    candidates: list[pathlib.Path] = []
    if ccache_conf is not None:
        candidates.append(ccache_conf)
    else:
        env_conf = os.environ.get("CCACHE_CONFIGPATH")
        if env_conf:
            candidates.append(pathlib.Path(env_conf))
        env_dir = os.environ.get("CCACHE_DIR")
        if env_dir:
            candidates.append(pathlib.Path(env_dir) / "ccache.conf")
        candidates.append(config_dir / "ccache" / "ccache.conf")
        candidates.append(pathlib.Path.home() / ".ccache" / "ccache.conf")

    for cand in candidates:
        if cand.is_file():
            parsed = _read_ccache_conf(cand)
            for key in ("max_size", "hash_dir"):
                if key not in cfg and key in parsed:
                    cfg[key] = parsed[key]
            if "max_size" in cfg and "hash_dir" in cfg:
                return cfg, f"file:{cand}"
    return cfg, "fallback" if cfg else "missing"


def check_local_build_health(
    config_dir: pathlib.Path | None = None,
    min_ccache_gib: float = 4.0,
    *,
    ccache_conf: pathlib.Path | None = None,
    uid: int | None = None,
    use_ccache_cli: bool = True,
) -> dict[str, Any]:
    """Inspect local XDG config dir ownership/writability and ccache config."""
    if config_dir is None:
        xdg = os.environ.get("XDG_CONFIG_HOME")
        config_dir = pathlib.Path(xdg) if xdg else pathlib.Path.home() / ".config"
    my_uid = os.getuid() if uid is None else uid
    my_gid = os.getgid()

    failures: list[str] = []
    remediation: list[str] = []
    checks: dict[str, Any] = {}

    if not config_dir.exists():
        failures.append(f"config dir missing: {config_dir}")
        remediation.append(f"mkdir -p {shlex.quote(str(config_dir))}")
        checks["config_dir"] = {"ok": False, "path": str(config_dir), "exists": False}
    else:
        st = config_dir.stat()
        owned = st.st_uid == my_uid
        writable = os.access(config_dir, os.W_OK | os.X_OK)
        cfg_ok = owned and writable
        checks["config_dir"] = {
            "ok": cfg_ok,
            "path": str(config_dir),
            "exists": True,
            "uid": st.st_uid,
            "expected_uid": my_uid,
            "writable": writable,
        }
        if not owned:
            failures.append(f"config dir {config_dir} owned by uid {st.st_uid}, expected {my_uid}")
            remediation.append(f"sudo chown -R {my_uid}:{my_gid} {shlex.quote(str(config_dir))}")
        if not writable:
            failures.append(f"config dir {config_dir} is not writable/traversable by current user")
            remediation.append(f"chmod u+rwx {shlex.quote(str(config_dir))}")

    cc_cfg, cc_src = _probe_ccache_config(
        config_dir,
        ccache_conf=ccache_conf,
        use_ccache_cli=use_ccache_cli,
    )
    raw_max = cc_cfg.get("max_size", "")
    parsed_gib = _parse_ccache_size_gib(raw_max) if raw_max else None
    raw_hash_dir = cc_cfg.get("hash_dir", "").strip().lower()

    size_ok = parsed_gib is not None and parsed_gib >= min_ccache_gib
    hash_dir_ok = raw_hash_dir == "false"

    rec_gib = max(1, int(min_ccache_gib) if float(min_ccache_gib).is_integer() else int(min_ccache_gib) + 1)
    if not size_ok:
        failures.append(
            f"ccache max_size ({raw_max or 'unset'}) is below required {min_ccache_gib:g} GiB (source: {cc_src})"
        )
        remediation.append(f"ccache --set-config max_size={rec_gib}Gi")
    if not hash_dir_ok:
        failures.append(
            f"ccache hash_dir ({raw_hash_dir or 'unset'}) must be false (source: {cc_src})"
        )
        remediation.append("ccache --set-config hash_dir=false")

    checks["ccache"] = {
        "ok": size_ok and hash_dir_ok,
        "source": cc_src,
        "max_size_raw": raw_max or None,
        "max_size_gib": None if parsed_gib is None else ("unlimited" if parsed_gib == float("inf") else round(parsed_gib, 3)),
        "min_ccache_gib": min_ccache_gib,
        "hash_dir": raw_hash_dir or None,
    }

    return {
        "ok": len(failures) == 0,
        "checks": checks,
        "failures": failures,
        "remediation": remediation,
    }


def cmd_build_doctor(args: argparse.Namespace) -> int:
    if not args.local:
        raise SystemExit("ERROR: build-doctor requires --local")
    if args.min_ccache_gib <= 0:
        raise SystemExit("ERROR: --min-ccache-gib must be positive")
    report = check_local_build_health(min_ccache_gib=args.min_ccache_gib)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for f in report["failures"]:
            print(f"FAIL: {f}")
        for r in report["remediation"]:
            print(f"FIX: {r}")
        print(f"BUILD_DOCTOR={'PASS' if report['ok'] else 'FAIL'}")
    return 0 if report["ok"] else 1


def _git_run(repo: pathlib.Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )


def discover_branches_with_prefix(repo: pathlib.Path, prefix: str) -> list[str]:
    res = _git_run(repo, ["for-each-ref", "--format=%(refname)", prefix])
    if res.returncode != 0:
        raise SystemExit(f"ERROR: git for-each-ref failed for prefix {prefix!r}: {res.stderr.strip()}")
    return [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]


def check_pairwise_merge(repo: pathlib.Path, base: str, ref_a: str, ref_b: str) -> dict[str, Any]:
    """Run a zero-checkout in-memory 3-way merge via git merge-tree --write-tree."""
    mb_res = _git_run(repo, ["merge-base", ref_a, ref_b])
    if mb_res.returncode != 0 or not mb_res.stdout.strip():
        mb_res = _git_run(repo, ["merge-base", base, ref_a])
    if mb_res.returncode != 0 or not mb_res.stdout.strip():
        raise SystemExit(
            f"ERROR: could not compute merge-base for {ref_a} and {ref_b}: {mb_res.stderr.strip()}"
        )
    mb = mb_res.stdout.strip()
    mt_res = _git_run(repo, ["merge-tree", "--write-tree", "--name-only", f"--merge-base={mb}", ref_a, ref_b])
    if mt_res.returncode == 0:
        return {"branch_a": ref_a, "branch_b": ref_b, "merge_base": mb, "conflict": False, "files": []}
    if mt_res.returncode == 1:
        lines = mt_res.stdout.splitlines()
        files: list[str] = []
        for ln in lines[1:]:
            if not ln.strip():
                break
            files.append(ln.strip())
        return {"branch_a": ref_a, "branch_b": ref_b, "merge_base": mb, "conflict": True, "files": files}
    raise SystemExit(
        f"ERROR: git merge-tree failed for {ref_a} vs {ref_b}: {(mt_res.stderr or mt_res.stdout).strip()}"
    )


def compute_merge_waves(branches: list[str], conflicts: list[dict[str, Any]]) -> list[list[str]]:
    """Group branches into conflict-free sequential merge waves using greedy coloring."""
    adj: dict[str, set[str]] = {b: set() for b in branches}
    for c in conflicts:
        a, b = c["branch_a"], c["branch_b"]
        if a in adj and b in adj:
            adj[a].add(b)
            adj[b].add(a)
    waves: list[list[str]] = []
    for branch in branches:
        placed = False
        for wave in waves:
            if not any(other in adj[branch] for other in wave):
                wave.append(branch)
                placed = True
                break
        if not placed:
            waves.append([branch])
    return waves


def run_stack_check(repo: pathlib.Path, base: str, branches: list[str]) -> dict[str, Any]:
    conflicts: list[dict[str, Any]] = []
    for i in range(len(branches)):
        for j in range(i + 1, len(branches)):
            res = check_pairwise_merge(repo, base, branches[i], branches[j])
            if res["conflict"]:
                conflicts.append(res)
    waves = compute_merge_waves(branches, conflicts)
    return {
        "ok": len(conflicts) == 0,
        "base": base,
        "branches": branches,
        "conflicts": conflicts,
        "waves": waves,
    }


def cmd_stack_check(args: argparse.Namespace) -> int:
    repo = pathlib.Path(args.repo).resolve()
    branches: list[str] = []
    seen: set[str] = set()
    for ref in list(args.branches or []):
        if ref not in seen:
            branches.append(ref)
            seen.add(ref)
    if args.prefix:
        for ref in discover_branches_with_prefix(repo, args.prefix):
            if ref not in seen:
                branches.append(ref)
                seen.add(ref)
    if not branches:
        raise SystemExit("ERROR: stack-check requires --branches <ref>... or --prefix <ref-prefix>")
    report = run_stack_check(repo, args.base, branches)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for c in report["conflicts"]:
            fstr = ", ".join(c["files"]) if c["files"] else "(unknown files)"
            print(f"CONFLICT: {c['branch_a']} <-> {c['branch_b']} [{fstr}]")
        for idx, wave in enumerate(report["waves"], 1):
            print(f"WAVE {idx}: {', '.join(wave)}")
        print(f"STACK_CHECK={'PASS' if report['ok'] else 'FAIL'} ({len(report['conflicts'])} conflict pair(s))")
    if report["ok"] or args.report_only:
        return 0
    return 1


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

    p_d = sub.add_parser("build-doctor", help="Check local config dir ownership/writability and ccache config")
    p_d.add_argument("--local", action="store_true", help="Inspect the local machine directly without a topology file")
    p_d.add_argument("--min-ccache-gib", type=float, default=4.0, help="Minimum ccache max_size in GiB (default: 4.0)")
    p_d.add_argument("--json", action="store_true")
    p_d.set_defaults(func=cmd_build_doctor)

    p_k = sub.add_parser("stack-check", help="Zero-checkout pairwise branch conflict check via git merge-tree")
    p_k.add_argument("--base", default="origin/main", help="Base ref for merge-base fallback (default: origin/main)")
    p_k.add_argument("--branches", nargs="+", help="Explicit branch/ref list to check pairwise")
    p_k.add_argument("--prefix", help="Discover refs matching this prefix (e.g. refs/remotes/origin/v1.2/)")
    p_k.add_argument("--repo", default=".", help="Git repository path (default: .)")
    p_k.add_argument("--report-only", action="store_true", help="Always exit 0 even when conflicts are found")
    p_k.add_argument("--json", action="store_true")
    p_k.set_defaults(func=cmd_stack_check)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
