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

HERE = Path(__file__).resolve().parents[1]
REPO_ROOT = HERE.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
SDK_PY_ROOT = REPO_ROOT / "sdk" / "python"
if str(SDK_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(SDK_PY_ROOT))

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


class TestHardwareModule(unittest.TestCase):
    def test_bandwidth_split_and_m4_anchor(self) -> None:
        self.assertEqual(hardware.STEAM_DECK_BW.peak_dram_gbs, 88.0)
        self.assertEqual(hardware.STEAM_DECK_BW.sustained_roof_gbs, 84.1)
        self.assertEqual(hardware.APPLE_PEAK_BW_GBS["M4"], 120.0)
        self.assertEqual(hardware.APPLE_SUSTAINED_BW_GBS["M4"], 106.5)
        self.assertEqual(model_recommender.APPLE_GPU_BANDWIDTH_GBS["M4"], 106.5)
        self.assertEqual(
            hardware.DEVICE_SUSTAINED_BW_GBS["RADV VANGOGH"],
            hardware.STEAM_DECK_BW.sustained_roof_gbs,
        )

    def test_zero_curses_dependency(self) -> None:
        tree = ast.parse((HERE / "hardware.py").read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("curses", imported)

    def test_ui_server_uses_hardware_directly(self) -> None:
        self.assertFalse(hasattr(ui_server, "_load_tui_probe_module"))
        self.assertIsNotNone(ui_server._hardware)
        self.assertEqual(ui_server._hardware.APPLE_SUSTAINED_BW_GBS["M4"], 106.5)

    def test_package_imports_and_no_tui_compact_path_shadow(self) -> None:
        pkg_mr = importlib.import_module("tools.sandrune.model_recommender")
        pkg_ui = importlib.import_module("tools.sandrune.ui_server")
        pkg_ac = importlib.import_module("tools.sandrune.autoconfig_serve")
        pkg_rt = importlib.import_module("tools.sandrune.mesh_router")
        self.assertEqual(pkg_mr.APPLE_GPU_BANDWIDTH_GBS["M4"], 106.5)
        self.assertIsNotNone(pkg_ui._hardware)
        self.assertIsNotNone(pkg_ac)
        self.assertIsNotNone(pkg_rt)

        tui_tree = ast.parse((HERE / "sandrune-tui").read_text(encoding="utf-8"))
        hw_tree = ast.parse((HERE / "hardware.py").read_text(encoding="utf-8"))
        hw_defs = {n.name for n in hw_tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        tui_defs = [n.name for n in tui_tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        self.assertEqual(sorted(hw_defs.intersection(tui_defs)), [])

    def test_sandrune_tui_source_loader_without_tools_on_path(self) -> None:
        orig_path = list(sys.path)
        try:
            sys.path = [p for p in sys.path if Path(p or ".").resolve() != HERE]
            loader = importlib.machinery.SourceFileLoader("_sr_tui_isolated_test", str(HERE / "sandrune-tui"))
            spec = importlib.util.spec_from_loader("_sr_tui_isolated_test", loader)
            assert spec is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules["_sr_tui_isolated_test"] = mod
            loader.exec_module(mod)
            self.assertEqual(mod.APPLE_PEAK_BW_GBS["M4"], 120.0)
            self.assertEqual(mod.compact_path(Path.home() / "foo"), "~/foo")
        finally:
            sys.path = orig_path
            sys.modules.pop("_sr_tui_isolated_test", None)


class TestControlHeadersAndRouting(unittest.TestCase):
    def test_headers_and_priority_aliases(self) -> None:
        self.assertEqual(control_headers.read_header({"X-Sandrune-Route": "fast", "X-Mesh-Route": "old"}, control_headers.HDR_ROUTE, control_headers.LEGACY_HDR_ROUTE), "fast")
        self.assertEqual(control_headers.read_header({"X-Mesh-Route": "old"}, control_headers.HDR_ROUTE, control_headers.LEGACY_HDR_ROUTE), "old")
        self.assertEqual(control_headers.normalize_priority("DESK"), "P0")
        self.assertEqual(control_headers.normalize_priority("URGENT"), "P0")
        self.assertEqual(control_headers.normalize_priority("CHAT"), "P0")
        self.assertEqual(control_headers.normalize_priority("AGENT_BATCH"), "P2")
        self.assertEqual(control_headers.normalize_priority("automation"), "P2")
        self.assertEqual(control_headers.normalize_priority("HERMES"), "P1")
        self.assertIs(mesh_router.PRIORITY_ALIASES, control_headers.PRIORITY_ALIASES)

    def test_hermes_local_router_generic_seats_and_client_header(self) -> None:
        seats = {s["seat"] for s in hermes_local_router.DEFAULT_8_SEATS}
        self.assertIn("research", seats)
        self.assertIn("communications", seats)
        self.assertIn("operations", seats)
        self.assertNotIn("chief-scientist", seats)
        self.assertNotIn("growth-comms", seats)
        self.assertNotIn("cco", seats)
        plan = hermes_local_router.build_hermes_routing_plan()
        extra_headers = plan["provider_snippet"]["sandrune-fleet-batch"]["extra_headers"]
        self.assertEqual(extra_headers["X-Sandrune-Client"], "agent-batch")
        self.assertNotIn("X-Mesh-Client", extra_headers)


class TestServePlanAndTomlRecipes(unittest.TestCase):
    def test_serve_dispatch_modes(self) -> None:
        mac_fg = serve_plan.resolve_serve_dispatch_mode(
            platform="darwin", foreground=False, dry_run=False, launchd=False, has_systemctl=False
        )
        self.assertEqual(mac_fg.mode, "foreground")
        self.assertIsNotNone(mac_fg.implicit_foreground_note)

        mac_launchd = serve_plan.resolve_serve_dispatch_mode(
            platform="darwin", foreground=False, dry_run=False, launchd=True, has_systemctl=False
        )
        self.assertEqual(mac_launchd.mode, "launchd")

        mac_dry = serve_plan.resolve_serve_dispatch_mode(
            platform="darwin", foreground=False, dry_run=True, launchd=False, has_systemctl=False
        )
        self.assertEqual(mac_dry.mode, "systemd")

        win = serve_plan.resolve_serve_dispatch_mode(
            platform="win32", foreground=False, dry_run=False, launchd=False, has_systemctl=False
        )
        self.assertEqual(win.mode, "windows_ps1")

        linux = serve_plan.resolve_serve_dispatch_mode(
            platform="linux", foreground=False, dry_run=False, launchd=False, has_systemctl=True
        )
        self.assertEqual(linux.mode, "systemd")

    def test_toml_recipes_parse_and_merge_plan(self) -> None:
        recipes = serve_recipes.list_toml_recipes()
        ids = {r["recipe"]["id"] for r in recipes}
        self.assertGreaterEqual(len(recipes), 3)
        self.assertIn("16gb-mac-coding-moe", ids)
        self.assertIn("16gb-mac-1bit-27b", ids)
        self.assertIn("16gb-mac-longctx-64k", ids)

        moe = serve_recipes.load_toml_recipe("16gb-mac-coding-moe")
        plan = serve_plan.resolve_serve_plan(
            platform="darwin",
            foreground=False,
            dry_run=False,
            launchd=False,
            has_systemctl=False,
            toml_recipe=moe,
            requested_ctx=8192,
        )
        self.assertEqual(plan["mode"], "foreground")
        self.assertEqual(plan["ctx"], 8192)
        self.assertEqual(plan["kv_type"], moe["quant_and_kv"]["kv_cache_k"])
        self.assertEqual(plan["recipe_id"], "16gb-mac-coding-moe")

        with self.assertRaises(serve_recipes.RecipeError):
            serve_recipes.load_toml_recipe("")
        with self.assertRaises(serve_recipes.RecipeError):
            serve_recipes.load_toml_recipe("nonexistent-preset-xyz")


class TestCodeModeCapabilities(unittest.TestCase):
    def test_sandbox_capabilities_explicit_override(self) -> None:
        caps_off = code_mode.sandbox_capabilities(allow_unsandboxed=False)
        caps_on = code_mode.sandbox_capabilities(allow_unsandboxed=True)
        if sys.platform == "linux":
            self.assertIn(caps_off["tier"], ("seccomp-bpf", "none"))
        else:
            self.assertEqual(caps_off["tier"], "none")
            self.assertFalse(caps_off["usable"])
            self.assertFalse(code_mode.is_code_mode_usable(allow_unsandboxed=False))
        self.assertTrue(caps_on["usable"])
        self.assertTrue(code_mode.is_code_mode_usable(allow_unsandboxed=True))


class TestPythonSdkControlOrigin(unittest.TestCase):
    def test_control_404_does_not_discover_or_replay(self) -> None:
        client = SandRunesClient("http://127.0.0.1:8080", default_route="coding")
        calls: list[tuple[str, str, str, dict[str, str]]] = []

        def fake_do(base, method, path, data, *, priority=None, route=None, extra_headers=None):
            hdrs = client._headers(priority=priority, route=route, extra=extra_headers)
            calls.append((base, method, path, hdrs))
            raise SandRunesError("original 404", status=404)

        client._do_request_json = fake_do  # type: ignore[method-assign]
        for method, path, payload in (
            ("GET", "/v1/mesh/topology", None),
            ("POST", "/v1/sandrune/fleet/plan", {"test": True}),
            ("GET", "/v1/models", None),
        ):
            with self.assertRaises(SandRunesError) as ctx:
                client._request_json(method, path, payload)
            self.assertEqual(ctx.exception.status, 404)
            self.assertIn("original 404", str(ctx.exception))
        self.assertEqual([c[0] for c in calls], ["http://127.0.0.1:8080"] * 3)
        self.assertEqual(calls[0][3]["X-Sandrune-Route"], "coding")
        self.assertNotIn("X-Mesh-Route", calls[0][3])

    def test_explicit_control_url_keeps_inference_separate(self) -> None:
        client = SandRunesClient("http://127.0.0.1:8080", control_url="http://127.0.0.1:9099")
        seen: list[str] = []

        def fake_do(base, method, path, data, *, priority=None, route=None, extra_headers=None):
            seen.append(base)
            return {"ok": True}

        client._do_request_json = fake_do  # type: ignore[method-assign]
        client._request_json("GET", "/v1/mesh/topology")
        client._request_json("POST", "/v1/sandrune/fleet/plan", {"test": True})
        client.models()
        self.assertEqual(seen, ["http://127.0.0.1:9099", "http://127.0.0.1:9099", "http://127.0.0.1:8080"])


class TestUiIndexHtml(unittest.TestCase):
    def test_size_ascii_dead_code_and_sync_sessions(self) -> None:
        raw = (HERE / "ui_assets" / "index.html").read_bytes()
        self.assertLess(len(raw), 150 * 1024)
        text = raw.decode("ascii")
        self.assertNotIn("cmMode==='agent'", text)
        self.assertNotIn('[data-cm="goal"]', text)
        self.assertIn("S.threads.push(", text)
        self.assertIn("saveThreads()", text)

    def test_hicode_single_pass_lexer_in_node(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        text = (HERE / "ui_assets" / "index.html").read_text(encoding="ascii")
        m_esc = re.search(r"const esc=.*", text)
        m_hi = re.search(r"function hiCode\(raw\)\{.*?\n\}", text, re.S)
        self.assertIsNotNone(m_esc)
        self.assertIsNotNone(m_hi)
        assert m_esc and m_hi
        js = (
            f"{m_esc.group(0)}\n"
            f"{m_hi.group(0)}\n"
            "const out = hiCode(\"class Foo:\\n  x = 'hello' # class 42\");\n"
            "console.log(out);\n"
            "if (out.includes('<span <span')) process.exit(2);\n"
            "const opens = (out.match(/<span /g) || []).length;\n"
            "const closes = (out.match(/<\\/span>/g) || []).length;\n"
            "if (opens !== closes || opens === 0) process.exit(3);\n"
            "if (!out.includes('<span class=\"tokS\">&#39;hello&#39;</span>')) process.exit(4);\n"
            "if (!out.includes('<span class=\"tokC\"># class 42</span>')) process.exit(5);\n"
        )
        proc = subprocess.run([node, "-e", js], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout!r} stderr={proc.stderr!r}")


if __name__ == "__main__":
    unittest.main()
