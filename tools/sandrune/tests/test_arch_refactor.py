#!/usr/bin/env python3
"""Unit tests for the falsification-hardened SandRunes architecture refactor."""

from __future__ import annotations

import ast
import importlib
import importlib.machinery
import importlib.util
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
HERE, REPO_ROOT = _ts.SANDRUNE_DIR, _ts.REPO_ROOT
for p in (REPO_ROOT, HERE, REPO_ROOT / "sdk" / "python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import code_mode  # noqa: E402
import control_headers  # noqa: E402
import hardware  # noqa: E402
import hermes_local_router  # noqa: E402
import mesh_router  # noqa: E402
import model_recommender  # noqa: E402
import serve_plan  # noqa: E402
import serve_recipes  # noqa: E402
import ui_server  # noqa: E402
from sandrunes_sdk.client import SandRunesClient, SandRunesError  # noqa: E402


class TestArchitectureRefactor(unittest.TestCase):
    def test_hardware_imports_and_isolated_tui_loader(self) -> None:
        self.assertEqual((hardware.STEAM_DECK_BW.peak_dram_gbs, hardware.STEAM_DECK_BW.sustained_roof_gbs, hardware.APPLE_PEAK_BW_GBS["M4"], hardware.APPLE_SUSTAINED_BW_GBS["M4"], model_recommender.APPLE_GPU_BANDWIDTH_GBS["M4"], hardware.DEVICE_SUSTAINED_BW_GBS["RADV VANGOGH"]),
                         (88.0, 84.1, 120.0, 106.5, 106.5, hardware.STEAM_DECK_BW.sustained_roof_gbs))
        imported = set()
        for node in ast.walk(ast.parse((HERE / "hardware.py").read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("curses", imported)
        self.assertTrue(not hasattr(ui_server, "_load_tui_probe_module") and ui_server._hardware is not None and ui_server._hardware.APPLE_SUSTAINED_BW_GBS["M4"] == 106.5)

        pkg_mr = importlib.import_module("tools.sandrune.model_recommender")
        pkg_ui = importlib.import_module("tools.sandrune.ui_server")
        self.assertTrue(pkg_mr.APPLE_GPU_BANDWIDTH_GBS["M4"] == 106.5 and pkg_ui._hardware is not None)
        self.assertIsNotNone(importlib.import_module("tools.sandrune.autoconfig_serve"))
        self.assertIsNotNone(importlib.import_module("tools.sandrune.mesh_router"))
        hw_defs = {n.name for n in ast.parse((HERE / "hardware.py").read_text(encoding="utf-8")).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        tui_defs = [n.name for n in ast.parse((HERE / "sandrune-tui").read_text(encoding="utf-8")).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        self.assertEqual(sorted(hw_defs.intersection(tui_defs)), [])

        orig_path = list(sys.path)
        try:
            sys.path = [p for p in sys.path if Path(p or ".").resolve() != HERE]
            loader = importlib.machinery.SourceFileLoader("_sr_tui_isolated_test", str(HERE / "sandrune-tui"))
            spec = importlib.util.spec_from_loader("_sr_tui_isolated_test", loader)
            self.assertIsNotNone(spec)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["_sr_tui_isolated_test"] = mod
            loader.exec_module(mod)
            self.assertEqual((mod.APPLE_PEAK_BW_GBS["M4"], mod.compact_path(Path.home() / "foo")), (120.0, "~/foo"))
        finally:
            sys.path = orig_path
            sys.modules.pop("_sr_tui_isolated_test", None)

    def test_headers_routing_serve_plan_recipes_and_code_mode(self) -> None:
        self.assertEqual(control_headers.read_header({"X-Sandrune-Route": "fast", "X-Mesh-Route": "old"}, control_headers.HDR_ROUTE, control_headers.LEGACY_HDR_ROUTE), "fast")
        self.assertEqual(control_headers.read_header({"X-Mesh-Route": "old"}, control_headers.HDR_ROUTE, control_headers.LEGACY_HDR_ROUTE), "old")
        for raw, exp in (("DESK", "P0"), ("URGENT", "P0"), ("CHAT", "P0"), ("AGENT_BATCH", "P2"), ("automation", "P2"), ("HERMES", "P1")):
            self.assertEqual(control_headers.normalize_priority(raw), exp)
        self.assertIs(mesh_router.PRIORITY_ALIASES, control_headers.PRIORITY_ALIASES)

        seats = {s["seat"] for s in hermes_local_router.DEFAULT_8_SEATS}
        self.assertTrue({"research", "communications", "operations"} <= seats and not ({"chief-scientist", "growth-comms", "cco"} & seats))
        eh = hermes_local_router.build_hermes_routing_plan()["provider_snippet"]["sandrune-fleet-batch"]["extra_headers"]
        self.assertTrue(eh["X-Sandrune-Client"] == "agent-batch" and "X-Mesh-Client" not in eh)

        for plat, dry, ld, sc, exp in (
            ("darwin", False, False, False, "foreground"), ("darwin", False, True, False, "launchd"),
            ("darwin", True, False, False, "systemd"), ("win32", False, False, False, "windows_ps1"),
            ("linux", False, False, True, "systemd"),
        ):
            r = serve_plan.resolve_serve_dispatch_mode(platform=plat, foreground=False, dry_run=dry, launchd=ld, has_systemctl=sc)
            self.assertEqual(r.mode, exp)
            if plat == "darwin" and not dry and not ld:
                self.assertIsNotNone(r.implicit_foreground_note)

        recipes = serve_recipes.list_toml_recipes()
        ids = {r["recipe"]["id"] for r in recipes}
        self.assertTrue(len(recipes) >= 3 and {"16gb-mac-coding-moe", "16gb-mac-1bit-27b", "16gb-mac-longctx-64k"} <= ids)
        moe = serve_recipes.load_toml_recipe("16gb-mac-coding-moe")
        plan = serve_plan.resolve_serve_plan(platform="darwin", foreground=False, dry_run=False, launchd=False, has_systemctl=False, toml_recipe=moe, requested_ctx=8192)
        self.assertEqual((plan["mode"], plan["ctx"], plan["kv_type"], plan["recipe_id"]), ("foreground", 8192, moe["quant_and_kv"]["kv_cache_k"], "16gb-mac-coding-moe"))
        for bad in ("", "nonexistent-preset-xyz"):
            with self.assertRaises(serve_recipes.RecipeError):
                serve_recipes.load_toml_recipe(bad)

        caps_off, caps_on = code_mode.sandbox_capabilities(allow_unsandboxed=False), code_mode.sandbox_capabilities(allow_unsandboxed=True)
        if sys.platform == "linux":
            self.assertIn(caps_off["tier"], ("seccomp-bpf", "none"))
        else:
            self.assertTrue(caps_off["tier"] == "none" and not caps_off["usable"] and not code_mode.is_code_mode_usable(allow_unsandboxed=False))
        self.assertTrue(caps_on["usable"] and code_mode.is_code_mode_usable(allow_unsandboxed=True))

    def test_sdk_control_origin_and_ui_index_html(self) -> None:
        client = SandRunesClient("http://127.0.0.1:8080", default_route="coding")
        calls = []

        def fake_404(base, method, path, data, *, priority=None, route=None, extra_headers=None):
            calls.append((base, method, path, client._headers(priority=priority, route=route, extra=extra_headers)))
            raise SandRunesError("original 404", status=404)

        client._do_request_json = fake_404  # type: ignore[method-assign]
        for method, path, payload in (("GET", "/v1/mesh/topology", None), ("POST", "/v1/sandrune/fleet/plan", {"test": True}), ("GET", "/v1/models", None)):
            with self.assertRaises(SandRunesError) as ctx:
                client._request_json(method, path, payload)
            self.assertTrue(ctx.exception.status == 404 and "original 404" in str(ctx.exception))
        self.assertTrue([c[0] for c in calls] == ["http://127.0.0.1:8080"] * 3 and calls[0][3]["X-Sandrune-Route"] == "coding" and "X-Mesh-Route" not in calls[0][3])

        c2 = SandRunesClient("http://127.0.0.1:8080", control_url="http://127.0.0.1:9099")
        seen = []

        def fake_ok(base, method, path, data, *, priority=None, route=None, extra_headers=None):
            seen.append(base)
            return {"ok": True}

        c2._do_request_json = fake_ok  # type: ignore[method-assign]
        c2._request_json("GET", "/v1/mesh/topology")
        c2._request_json("POST", "/v1/sandrune/fleet/plan", {"test": True})
        c2.models()
        self.assertEqual(seen, ["http://127.0.0.1:9099", "http://127.0.0.1:9099", "http://127.0.0.1:8080"])

        raw = (HERE / "ui_assets" / "index.html").read_bytes()
        text = raw.decode("ascii")
        self.assertTrue(len(raw) < 150 * 1024 and "cmMode==='agent'" not in text and '[data-cm="goal"]' not in text and "S.threads.push(" in text and "saveThreads()" in text)
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        m_esc, m_hi = re.search(r"const esc=.*", text), re.search(r"function hiCode\(raw\)\{.*?\n\}", text, re.S)
        self.assertTrue(m_esc is not None and m_hi is not None)
        js = (f"{m_esc.group(0)}\n{m_hi.group(0)}\n"
              "const out = hiCode(\"class Foo:\\n  x = 'hello' # class 42\"); console.log(out);\n"
              "if (out.includes('<span <span')) process.exit(2);\n"
              "const opens = (out.match(/<span /g) || []).length, closes = (out.match(/<\\/span>/g) || []).length;\n"
              "if (opens !== closes || opens === 0) process.exit(3);\n"
              "if (!out.includes('<span class=\"tokS\">&#39;hello&#39;</span>')) process.exit(4);\n"
              "if (!out.includes('<span class=\"tokC\"># class 42</span>')) process.exit(5);\n")
        proc = subprocess.run([node, "-e", js], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout!r} stderr={proc.stderr!r}")


if __name__ == "__main__":
    unittest.main()
