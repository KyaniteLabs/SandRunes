#!/usr/bin/env python3
"""End-to-end operator-journey acceptance gate for SandRunes Web UI, CLI, TUI, and fleet parity.

Tests the client entry points a human actually uses rather than stopping at raw API probes:
  1. Web UI source/live contract (hash auto-unlock, online Auto default, utility-role exclusion,
     route_meta SSE attribution, and optional headless Playwright desktop+mobile run).
  2. CLI `sandrune chat` journey (zero-flag default, human peer-name resolution, attribution line).
  3. TUI `sandrune-tui --once` exit code 0.
  4. Optional fleet git-SHA and 0600 client-config parity check via fleet_ops.py.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[2]
UTILITY_TOKENS = ("d1-", "d1_", "reranker", "compaction", "bge-reranker")


def is_utility_model_name(text: str) -> bool:
    low = (text or "").lower()
    return any(tok in low for tok in UTILITY_TOKENS)


def check_ui_static_contracts(
    ui_html_path: pathlib.Path,
    ui_server_path: pathlib.Path,
) -> list[str]:
    """Static source checks covering split-brain Auto, attribution, landing default, and hash unlock."""
    issues: list[str] = []
    html = ui_html_path.read_text(encoding="utf-8")
    srv = ui_server_path.read_text(encoding="utf-8")

    if "route_meta" not in srv:
        issues.append("ui_server.py missing route_meta SSE attribution frame")
    if "X-Sandrune-Routed-Model" not in srv:
        issues.append("ui_server.py does not propagate X-Sandrune-Routed-Model header")
    if "route_meta" not in html:
        issues.append("ui_assets/index.html does not render route_meta attribution badge")
    if "replaceState" not in html or "#token=" not in html and "token=" not in html:
        issues.append("ui_assets/index.html missing #token= hash unlock with history.replaceState scrub")
    if re.search(r"selectedPeerId\s*=\s*['\"]{2}", html) and "__auto__" not in html.split("selectedPeerId")[1][:300]:
        issues.append("ui_assets/index.html defaults selectedPeerId to empty string instead of online __auto__")
    if re.search(r"!\s*p\.is_local", html):
        issues.append("ui_assets/index.html filters !p.is_local in peer selector (hides local/tunneled chat peers)")
    if not any(tok in srv.lower() for tok in ("utility", "reranker", "compaction")):
        issues.append("ui_server.py lacks explicit utility-role exclusion for chat routing")
    if "referrerPolicy:'same-origin'" not in html and 'referrerPolicy: "same-origin"' not in html:
        issues.append("ui_assets/index.html missing referrerPolicy:'same-origin' on same-origin POST fetch calls")
    if "_loopHost" not in html or "state.autoCode&&state.loopbackClient" not in html.replace(" ", ""):
        issues.append("ui_assets/index.html missing non-loopback _loopHost default or autoCode&&loopbackClient clamp")
    if "if(S.loading)return" not in html or "S.runnerUrl==='http://127.0.0.1:8080'" not in html:
        issues.append("ui_assets/index.html missing probeRunner startup/non-loopback :8080 guard")
    return issues


def check_cli_static_contracts(sandrune_cli_path: pathlib.Path, mesh_py_path: pathlib.Path) -> list[str]:
    issues: list[str] = []
    cli = sandrune_cli_path.read_text(encoding="utf-8")
    mesh = mesh_py_path.read_text(encoding="utf-8")
    if "X-Sandrune-Routed-Model" not in cli and "routed_model" not in cli:
        issues.append("tools/sandrune/sandrune cmd_chat does not surface routed model/host attribution")
    if "resolve_peer_for_chat" not in mesh and "resolve_peer_for_chat" not in cli:
        issues.append("mesh.py / sandrune missing human peer-name resolution before peer_id hex validation")
    return issues


def run_live_http_ui_probe(ui_url: str, timeout_s: float = 8.0) -> dict[str, Any]:
    """Read-only HTTP check confirming UI serves HTML (not bare API JSON unauthorized)."""
    req = urllib.request.Request(ui_url, headers={"User-Agent": "sandrune-operator-journey-gate/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            ctype = resp.headers.get("Content-Type", "")
            body = resp.read(65536).decode("utf-8", errors="replace")
            ok = resp.status == 200 and "text/html" in ctype.lower() and "<html" in body.lower()
            issues = [] if ok else [f"UI URL returned status={resp.status} content_type={ctype}"]
            return {"ok": ok, "status": resp.status, "content_type": ctype, "issues": issues}
    except urllib.error.HTTPError as exc:
        return {"ok": False, "status": exc.code, "issues": [f"UI HTTP error {exc.code}: {exc.reason}"]}
    except (OSError, urllib.error.URLError, ValueError) as exc:
        return {"ok": False, "issues": [f"UI unreachable: {type(exc).__name__}: {exc}"]}


def run_playwright_journey(ui_url: str, ui_token_file: str | None, timeout_ms: int = 25000) -> dict[str, Any]:
    """Optional real headless Chromium check across desktop 1440x900 and mobile 390x844."""
    try:
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
    except ImportError:
        return {"ok": False, "skipped": True, "issues": ["playwright Python package not installed"]}

    token = ""
    if ui_token_file:
        tp = pathlib.Path(ui_token_file).expanduser()
        if not tp.is_file():
            return {"ok": False, "issues": [f"ui_token_file missing: {tp}"]}
        token = tp.read_text(encoding="utf-8").strip()

    target_url = f"{ui_url.rstrip('/')}/#token={token}" if token else ui_url
    parsed_host = (urllib.parse.urlsplit(ui_url).hostname or "").strip().lower()
    is_loopback = parsed_host in ("127.0.0.1", "localhost", "::1")
    issues: list[str] = []
    console_errors: list[str] = []
    page_errors: list[str] = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            for label, width, height in (("desktop", 1440, 900), ("mobile", 390, 844)):
                ctx = browser.new_context(viewport={"width": width, "height": height})
                page = ctx.new_page()
                page.on("pageerror", lambda err: page_errors.append(str(err)))
                page.on(
                    "console",
                    lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
                )
                page.goto(target_url, wait_until="domcontentloaded", timeout=timeout_ms)
                page.wait_for_timeout(300)
                sync_deadline = time.monotonic() + 2.7
                while time.monotonic() < sync_deadline:
                    if page.locator("#bar .pill.live").count() > 0:
                        break
                    page.wait_for_timeout(150)
                cur_url = page.url
                if "#token=" in cur_url:
                    issues.append(f"{label}: URL still exposes #token= hash (replaceState scrub missing)")
                overflow = page.evaluate("document.documentElement.scrollWidth > window.innerWidth + 1")
                if overflow:
                    issues.append(f"{label}: horizontal overflow detected at {width}x{height}")
                body_text = page.inner_text("body")
                if "Local server offline" in body_text:
                    issues.append(f"{label}: chat view shows 'Local server offline' default")
                if "Paste your token" in body_text or "Unlock UI" in body_text:
                    if token:
                        issues.append(f"{label}: UI remained locked even with #token= hash supplied")
                opts = page.evaluate(
                    "Array.from(document.querySelectorAll('select option')).map(o => o.textContent || '')"
                )
                bad_opts = [o.strip() for o in opts if is_utility_model_name(o)]
                if bad_opts:
                    issues.append(f"{label}: utility model(s) exposed in chat dropdown: {bad_opts[:5]}")
                if not is_loopback:
                    chat_btn = page.locator('[data-ws="runner"]')
                    if chat_btn.count() > 0:
                        chat_btn.first.click()
                        page.wait_for_timeout(300)
                    auto_cb = page.locator('[data-chat-opt="autoCode"]')
                    if auto_cb.count() > 0 and auto_cb.first.is_checked():
                        issues.append(f"{label}: autoCode checkbox checked on non-loopback host {parsed_host}")
                ctx.close()
            browser.close()
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        issues.append(f"playwright execution failed: {type(exc).__name__}: {exc}")

    if page_errors:
        issues.append(f"page errors: {page_errors[:3]}")
    if console_errors:
        issues.append(f"console errors: {console_errors[:3]}")
    return {"ok": len(issues) == 0, "issues": issues}


def run_cli_journey(sandrune_bin: str, prompt: str, peer: str | None = None, timeout_s: float = 25.0) -> dict[str, Any]:
    cmd = [sandrune_bin, "chat", "--no-auto-code"]
    if peer:
        cmd.extend(["--peer", peer])
    cmd.append(prompt)
    try:
        res = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout_s)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "issues": [f"sandrune chat failed to launch: {exc}"]}
    issues: list[str] = []
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    if res.returncode != 0:
        issues.append(f"sandrune chat exit={res.returncode}: {combined.strip()[:240]}")
    if "ConnectionRefusedError" in combined:
        issues.append("sandrune chat defaulted to dead local server (ConnectionRefusedError)")
    if "invalid peer_id format" in combined:
        issues.append("sandrune chat rejected human peer name (invalid peer_id format)")
    if res.returncode == 0 and "[" not in (res.stderr or "") and "model" not in (res.stderr or "").lower():
        issues.append("sandrune chat printed no model/host attribution header on stderr")
    return {"ok": len(issues) == 0, "returncode": res.returncode, "issues": issues}


def run_tui_once(tui_bin: str, timeout_s: float = 15.0) -> dict[str, Any]:
    try:
        res = subprocess.run(
            [tui_bin, "--once"],
            text=True,
            capture_output=True,
            timeout=timeout_s,
            env={**os.environ, "TERM": os.environ.get("TERM", "xterm-256color")},
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "issues": [f"sandrune-tui --once failed to launch: {exc}"]}
    ok = res.returncode == 0
    return {"ok": ok, "returncode": res.returncode, "issues": [] if ok else [f"sandrune-tui exit={res.returncode}"]}


def run_parity_gate(topology_path: str) -> dict[str, Any]:
    fleet_ops = REPO / "tools/sandrune/fleet_ops.py"
    if not fleet_ops.is_file():
        return {"ok": False, "issues": ["tools/sandrune/fleet_ops.py not found"]}
    try:
        res = subprocess.run(
            [sys.executable, str(fleet_ops), "parity", "--topology", topology_path, "--json"],
            text=True,
            capture_output=True,
            timeout=45,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "issues": [f"fleet_ops parity failed: {exc}"]}
    try:
        payload = json.loads(res.stdout) if res.stdout.strip() else {}
    except json.JSONDecodeError:
        payload = {"raw": res.stdout[:240]}
    issues = [] if res.returncode == 0 else [f"fleet parity failed: {payload.get('failures', payload)}"]
    return {"ok": res.returncode == 0, "details": payload, "issues": issues}


def main() -> int:
    ap = argparse.ArgumentParser(description="SandRunes end-to-end operator-journey acceptance gate")
    ap.add_argument("--static", action="store_true", help="Run static UI/CLI source contract checks")
    ap.add_argument("--ui-url", help="Live Web UI URL to probe")
    ap.add_argument("--ui-token-file", help="Path to 0600 UI token file for Playwright #token= auto-unlock")
    ap.add_argument("--playwright", action="store_true", help="Execute headless Chromium desktop+mobile journey")
    ap.add_argument("--cli-auto", action="store_true", help="Run zero-flag sandrune chat auto journey")
    ap.add_argument("--cli-peer", help="Run named --peer <name> sandrune chat journey")
    ap.add_argument("--tui", action="store_true", help="Run sandrune-tui --once")
    ap.add_argument("--topology", help="Run fleet_ops.py parity check against topology JSON")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    run_static = args.static or not any(
        (args.ui_url, args.playwright, args.cli_auto, args.cli_peer, args.tui, args.topology)
    )

    results: dict[str, Any] = {}
    all_ok = True

    if run_static:
        ui_issues = check_ui_static_contracts(
            REPO / "tools/sandrune/ui_assets/index.html",
            REPO / "tools/sandrune/ui_server.py",
        )
        cli_issues = check_cli_static_contracts(
            REPO / "tools/sandrune/sandrune",
            REPO / "tools/sandrune/mesh.py",
        )
        issues = ui_issues + cli_issues
        results["static_contracts"] = {"ok": len(issues) == 0, "issues": issues}
        if issues:
            all_ok = False

    if args.ui_url:
        r = run_live_http_ui_probe(args.ui_url)
        results["ui_http"] = r
        if not r["ok"]:
            all_ok = False

    if args.playwright:
        if not args.ui_url:
            results["playwright"] = {"ok": False, "issues": ["--playwright requires --ui-url"]}
            all_ok = False
        else:
            r = run_playwright_journey(args.ui_url, args.ui_token_file)
            results["playwright"] = r
            if not r["ok"] and not r.get("skipped"):
                all_ok = False

    sandrune_bin = str(REPO / "tools/sandrune/sandrune")
    if args.cli_auto:
        r = run_cli_journey(sandrune_bin, "Reply OK")
        results["cli_auto"] = r
        if not r["ok"]:
            all_ok = False

    if args.cli_peer:
        r = run_cli_journey(sandrune_bin, "Reply OK", peer=args.cli_peer)
        results["cli_peer"] = r
        if not r["ok"]:
            all_ok = False

    if args.tui:
        r = run_tui_once(str(REPO / "tools/sandrune/sandrune-tui"))
        results["tui"] = r
        if not r["ok"]:
            all_ok = False

    if args.topology:
        r = run_parity_gate(args.topology)
        results["parity"] = r
        if not r["ok"]:
            all_ok = False

    summary = {"ok": all_ok, "checks": results}
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        for name, res in results.items():
            tag = "PASS" if res.get("ok") else ("SKIP" if res.get("skipped") else "FAIL")
            print(f"[{tag}] {name}")
            for issue in res.get("issues", []):
                print(f"  - {issue}")
        print(f"OPERATOR_JOURNEY_GATE={'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
