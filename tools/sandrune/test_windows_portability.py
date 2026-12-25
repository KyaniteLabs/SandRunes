#!/usr/bin/env python3
"""Unit tests for Windows native support across sandrune, sandrune-tui, and bench_memory_roof."""

from __future__ import annotations

import ast
from contextlib import redirect_stderr, redirect_stdout
import ctypes
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
from tests import _test_support as _ts  # noqa: E402
import bench_memory_roof as bmr  # noqa: E402

sandrune_cli = _ts.load_cli_module("sandrune_cli_win_test", "sandrune")
sandrune_tui = _ts.load_cli_module("sandrune_tui_win_test", "sandrune-tui")


def _make_fake_windll(total_b: int, avail_b: int, page_t: int, page_a: int, *, ok: int = 1):
    def _gms(ptr_arg) -> int:
        if not ok:
            return 0
        st = ctypes.cast(ptr_arg, ctypes.POINTER(sandrune_cli._MEMORYSTATUSEX)).contents
        st.ullTotalPhys, st.ullAvailPhys, st.ullTotalPageFile, st.ullAvailPageFile = total_b, avail_b, page_t, page_a
        return 1

    return types.SimpleNamespace(kernel32=types.SimpleNamespace(GlobalMemoryStatusEx=_gms))


class TestWindowsPortability(unittest.TestCase):
    def test_zero_bare_asserts_in_production_modules(self) -> None:
        for rel in ("sandrune", "sandrune-tui", "bench_memory_roof.py", "test_windows_portability.py"):
            p = TOOLS_DIR / rel
            asserts = [n.lineno for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"), filename=str(p))) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"Found bare assert in {rel}: {asserts}")

    def test_win32_ram_detection_via_global_memory_status_ex(self) -> None:
        gib = 1024 ** 3
        with mock.patch.object(sys, "platform", "win32"), mock.patch.object(ctypes, "windll", _make_fake_windll(32 * gib, 20 * gib, 40 * gib, 26 * gib), create=True):
            mem = sandrune_cli.get_mem_info_gib()
            for k, v in (("total", 32.0), ("available", 20.0), ("swap_total", 8.0), ("swap_free", 6.0)):
                self.assertAlmostEqual(mem[k], v, places=4)
            tmem = sandrune_tui.get_mem_info()
            self.assertAlmostEqual(tmem.total_gib, 32.0, places=4)
            self.assertAlmostEqual(tmem.available_gib, 20.0, places=4)
        with mock.patch.object(sys, "platform", "win32"), mock.patch.object(ctypes, "windll", _make_fake_windll(0, 0, 0, 0, ok=0), create=True):
            mem_fail = sandrune_cli.get_mem_info_gib()
            self.assertEqual((mem_fail["total"], mem_fail["available"]), (0.0, 0.0))

    def test_win32_exe_resolution_cache_dir_and_path_dll_prepending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir, lib_dir, local_app = root / "build-sandrune/bin/Release", root / "build-sandrune/bin/lib", root / "LocalAppData"
            for d in (bin_dir, lib_dir, local_app):
                d.mkdir(parents=True)
            for name in ("llama-bench.exe", "llama-server.exe"):
                exe = bin_dir / name
                exe.write_bytes(b"MZ")
                os.chmod(exe, 0o755)
            clean_env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")}
            clean_env.update(SANDRUNE_BIN_DIR=str(bin_dir), LOCALAPPDATA=str(local_app), PATH=r"C:\Windows\System32")
            with mock.patch.object(sys, "platform", "win32"), mock.patch.dict(os.environ, clean_env, clear=True):
                self.assertEqual(sandrune_cli.find_sandrune_bin("llama-bench"), bin_dir.resolve())
                self.assertEqual(sandrune_cli.find_sandrune_bin("llama-server"), bin_dir.resolve())
                self.assertEqual(sandrune_cli._cache_dir(), local_app / "sandrune")
                env_out = sandrune_cli.sandrune_env(bin_dir.resolve())
                parts = env_out["PATH"].split(";")
                self.assertEqual(parts[0], str(bin_dir.resolve()))
                self.assertIn(r"C:\Windows\System32", parts)
                for bad in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
                    self.assertNotIn(bad, env_out)

    def test_win32_powershell_quoting_and_control_char_rejection(self) -> None:
        self.assertEqual(sandrune_cli.ps_quote_arg("plain"), "'plain'")
        self.assertEqual(sandrune_cli.ps_quote_arg("it's $env:PATH %x%"), "'it''s $env:PATH %x%'")
        self.assertEqual(sandrune_cli.ps_env_line("KYANITE_ENGRAM_PATH", r"C:\Models\o'reilly.keng"), "$env:KYANITE_ENGRAM_PATH = 'C:\\Models\\o''reilly.keng'")
        for sq in ("\u2018", "\u2019", "\u201a", "\u201b"):
            self.assertEqual(sandrune_cli.ps_quote_arg(f"foo{sq}; calc.exe; {sq}bar"), f"'foo{sq}{sq}; calc.exe; {sq}{sq}bar'")
        for bad in ("a\nb", "a\rb", "a\x00b", "a\x1bb", "a\u0085b", "a\u2028b", "a\u2029b"):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                sandrune_cli.ps_quote_arg(bad)

    def test_win32_doctor_and_advise_mocked_gpu_and_ram(self) -> None:
        gib = 1024 ** 3
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir, local_app = root / "bin", root / "AppDataLocal"
            cache_dir = local_app / "sandrune"
            bin_dir.mkdir()
            cache_dir.mkdir(parents=True)
            (cache_dir / "vk_pipeline_cache_0123456789abcdef0123456789abcdef.bin").write_bytes(b"PCACHE")
            bench_exe = bin_dir / "llama-bench.exe"
            bench_exe.write_bytes(b"MZ")
            os.chmod(bench_exe, 0o755)
            model_path = root / "qwen3-8b-q4_k_m.gguf"
            _ts.write_synthetic_gguf(model_path)
            ld_out = "ggml_vulkan: 0 = NVIDIA GeForce RTX 4090 | uma: 0 | rebar: 1 | fp16: 1 | bf16: 1 | fp4: 0 | warp size: 32 | shared memory: 49152 | int dot: 1 | matrix cores: KHR_coopmat\n  Vulkan0: NVIDIA GeForce RTX 4090 (24564 MiB, 22000 MiB free)\n"
            vk_out = "GPU0:\ndeviceName = NVIDIA GeForce RTX 4090\ndriverName = NVIDIA\ndriverInfo = 572.16\napiVersion = 1.4.303\nsubgroupSize = 32\nVK_KHR_push_descriptor\nVK_KHR_cooperative_matrix\nVK_KHR_shader_integer_dot_product\n"

            def fake_which(cmd: str) -> str | None:
                return str(root / f"{cmd.removesuffix('.exe')}.exe") if cmd in ("vulkaninfo.exe", "vulkaninfo", "nvidia-smi.exe", "nvidia-smi") else None

            def fake_run(cmd, **kwargs):
                exe = Path(cmd[0]).name.lower()
                if "llama-bench" in exe:
                    return subprocess.CompletedProcess(cmd, 0, stdout=ld_out, stderr="")
                if "vulkaninfo" in exe:
                    return subprocess.CompletedProcess(cmd, 0, stdout=vk_out, stderr="")
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unexpected")

            def fake_co(cmd, **kwargs):
                if "--query-gpu=power.draw" in cmd:
                    return "42.5\n"
                if "--query-gpu=index,name,memory.free,memory.total" in cmd:
                    return "0, NVIDIA GeForce RTX 4090, 22000, 24564\n"
                raise OSError("unexpected check_output")

            with mock.patch.object(sys, "platform", "win32"), \
                 mock.patch.object(ctypes, "windll", _make_fake_windll(64 * gib, 48 * gib, 72 * gib, 50 * gib), create=True), \
                 mock.patch.dict(os.environ, {"SANDRUNE_BIN_DIR": str(bin_dir), "LOCALAPPDATA": str(local_app), "PATH": str(root)}, clear=False), \
                 mock.patch.object(sandrune_cli.shutil, "which", side_effect=fake_which), \
                 mock.patch.object(sandrune_cli.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(sandrune_cli.subprocess, "check_output", side_effect=fake_co):
                doc_out, adv_out = io.StringIO(), io.StringIO()
                with redirect_stdout(doc_out):
                    sandrune_cli.cmd_doctor(types.SimpleNamespace(coopmat=False, device="auto"))
                for tok in ("NVIDIA GeForce RTX 4090", "48.00 / 64.00 GiB available", "Pipeline Cache  : 1 file(s)", "21.48 / 23.99 GiB free [nvidia_vram]"):
                    self.assertIn(tok, doc_out.getvalue())
                with redirect_stdout(adv_out):
                    sandrune_cli.cmd_advise(types.SimpleNamespace(model=str(model_path), device="auto"))
                for tok in ("FITS_CLEAN", "native KHR_coopmat matrix cores active"):
                    self.assertIn(tok, adv_out.getvalue())

    def test_win32_serve_generates_powershell_launcher_and_foreground(self) -> None:
        gib = 1024 ** 3
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir, local_app, home_dir = root / "bin", root / "LocalAppData", root / "FakeHome"
            for d in (bin_dir, local_app, home_dir):
                d.mkdir()
            srv_exe = bin_dir / "llama-server.exe"
            srv_exe.write_bytes(b"MZ")
            os.chmod(srv_exe, 0o755)
            model_path = root / "model's.gguf"
            _ts.write_synthetic_gguf(model_path)
            args = types.SimpleNamespace(
                model=str(model_path), alias="win-test", device="auto", host="127.0.0.1", port=8080, ctx=4096,
                kv_type="q8_0", mmproj=None, moe_k=None, moe_k_schedule=None, loop=None, loop_passes=None,
                loop_repulsion_beta=None, engram=None, profile="ac", coopmat=False, force=False, dry_run=False,
                start=False, foreground=False,
            )
            vk_sum = {"device": "RTX 4090\u2028calc.exe\u2029\u0085GPU", "driver": "NVIDIA", "api": "1.4.303",
                      "subgroup_size": 32, "coopmat": True, "push_desc": True, "int_dot": True, "all_devices": [], "selected_id": ""}
            with mock.patch.object(sys, "platform", "win32"), \
                 mock.patch.object(ctypes, "windll", _make_fake_windll(32 * gib, 24 * gib, 40 * gib, 30 * gib), create=True), \
                 mock.patch.dict(os.environ, {"SANDRUNE_BIN_DIR": str(bin_dir), "LOCALAPPDATA": str(local_app), "PATH": str(root)}, clear=False), \
                 mock.patch.object(sandrune_cli.Path, "home", return_value=home_dir), \
                 mock.patch.object(sandrune_cli.shutil, "which", return_value=None), \
                 mock.patch.object(sandrune_cli, "list_backend_devices", return_value=[]), \
                 mock.patch.object(sandrune_cli, "get_vulkan_summary", return_value=vk_sum):
                with redirect_stdout(io.StringIO()):
                    sandrune_cli.cmd_serve(args)
                ps_path = local_app / "sandrune/services/sandrune-win-test.ps1"
                self.assertTrue(ps_path.is_file())
                self.assertFalse((home_dir / ".config/systemd/user").exists())
                self.assertTrue(ps_path.read_bytes().startswith(b"\xef\xbb\xbf"))
                ps_txt = ps_path.read_text(encoding="utf-8-sig")
                for tok in ("$ErrorActionPreference = 'Stop'", "$ErrorActionPreference = 'Continue'\n& ", "$env:PATH =", "llama-server.exe", "model''s.gguf"):
                    self.assertIn(tok, ps_txt)
                first = ps_txt.splitlines()[0]
                self.assertTrue(first.startswith("# SandRunes ("))
                self.assertIn("RTX 4090 calc.exe GPU", first)
                for sep in ("\u0085", "\u2028", "\u2029"):
                    self.assertNotIn(sep, ps_txt)

                args.foreground = True
                seen_cmds: list[list[str]] = []

                class _FakePopen:
                    def __init__(self, cmd, **kwargs):
                        seen_cmds.append(list(cmd))
                        self.returncode = 0

                    def wait(self, timeout=None):
                        return 0

                    def terminate(self):
                        return None

                    def kill(self):
                        return None

                with mock.patch.object(sandrune_cli.subprocess, "Popen", _FakePopen), redirect_stdout(io.StringIO()):
                    sandrune_cli.cmd_serve(args)
                self.assertEqual(len(seen_cmds), 1)
                self.assertTrue(seen_cmds[0][0].endswith("llama-server.exe"))

    def test_tui_fallback_and_cp1252_safe_stdout(self) -> None:
        gib = 1024 ** 3
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), \
             mock.patch.object(sys, "platform", "win32"), \
             mock.patch.object(ctypes, "windll", _make_fake_windll(16 * gib, 12 * gib, 20 * gib, 14 * gib), create=True), \
             mock.patch.object(sandrune_tui, "HAS_CURSES", False), \
             mock.patch.object(sandrune_tui.shutil, "which", return_value=None), \
             mock.patch.object(sandrune_tui, "find_sandrune_cli", return_value=None), \
             mock.patch.object(sys.stdin, "isatty", return_value=True), \
             mock.patch.object(out, "isatty", return_value=True):
            rc = sandrune_tui.main(["--no-color"])
        self.assertEqual(rc, 0)
        self.assertIn("SANDRUNES", out.getvalue())
        self.assertIn("12.00 / 16.00 GiB avail", out.getvalue())
        self.assertIn("windows-curses", err.getvalue())

        class _StrictCp1252:
            encoding = "cp1252"

            def __init__(self) -> None:
                self.chunks: list[str] = []

            def write(self, data: str) -> int:
                data.encode("cp1252", errors="strict")
                self.chunks.append(data)
                return len(data)

            def flush(self) -> None:
                pass

        stream = _StrictCp1252()
        with mock.patch.object(sys, "stdout", stream):
            sandrune_tui._safe_stdout_print("\u25c6 SANDRUNES \u2500\u2500 OK")
        rendered = "".join(stream.chunks)
        self.assertIn("SANDRUNES", rendered)
        self.assertIn("OK", rendered)

    def test_bench_memory_roof_windows_compile_and_sdk_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, out, dotted = root / "vk_roof_probe.cpp", root / "vk_roof_probe", root / "vk_roof_probe.v1"
            src.write_text("int main() { return 0; }\n", encoding="ascii")
            with mock.patch.object(bmr.shutil, "which", return_value=r"C:\VS\cl.exe"):
                cmd_m, bin_m = bmr.build_probe_compile_cmd(src, out, platform_name="win32")
                cmd_dm, bin_dm = bmr.build_probe_compile_cmd(src, dotted, platform_name="win32")
            self.assertEqual(bin_m.suffix, ".exe")
            self.assertNotIn("-ldl", cmd_m)
            for fl in ("/std:c++17", "/EHsc"):
                self.assertIn(fl, cmd_m)
            self.assertTrue(any(a.startswith("/Fe:") and a.endswith(".exe") for a in cmd_m))
            self.assertEqual(bin_dm, root / "vk_roof_probe.v1.exe")
            self.assertIn(f"/Fe:{root / 'vk_roof_probe.v1.exe'}", cmd_dm)
            self.assertIn(f"/Fo:{root / 'vk_roof_probe.v1.obj'}", cmd_dm)

            cmd_g, bin_g = bmr.build_probe_compile_cmd(src, out, cxx="clang++.exe", platform_name="win32")
            cmd_dg, bin_dg = bmr.build_probe_compile_cmd(src, dotted, cxx="clang++.exe", platform_name="win32")
            self.assertEqual((bin_g.suffix, bin_dg, cmd_dg[-1]), (".exe", root / "vk_roof_probe.v1.exe", str(root / "vk_roof_probe.v1.exe")))
            self.assertNotIn("-ldl", cmd_g)
            self.assertIn("-std=c++17", cmd_g)
            cmd_l, bin_l = bmr.build_probe_compile_cmd(src, out, cxx="g++", platform_name="linux")
            self.assertIn("-ldl", cmd_l)
            self.assertEqual(bin_l, out)

            def fake_msvc_run(cmd, **kwargs):
                for arg in cmd:
                    if arg.startswith(("/Fe:", "/Fo:")):
                        p = Path(arg[4:])
                        p.write_bytes(b"MZ" if arg.startswith("/Fe:") else b"OBJ")
                        if arg.startswith("/Fe:"):
                            os.chmod(p, 0o755)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch.object(sys, "platform", "win32"), mock.patch.object(bmr.shutil, "which", return_value=r"C:\VS\cl.exe"), mock.patch.object(bmr.subprocess, "run", side_effect=fake_msvc_run):
                built = bmr.compile_probe_binary(src, dotted)
            self.assertEqual(built, root / "vk_roof_probe.v1.exe")
            self.assertTrue(built.is_file())
            self.assertFalse((root / "vk_roof_probe.v1.obj").exists())

            sdk_bin = root / "VulkanSDK/Bin"
            sdk_bin.mkdir(parents=True)
            for exe in ("glslc.exe", "spirv-val.exe"):
                p = sdk_bin / exe
                p.write_bytes(b"MZ")
                os.chmod(p, 0o755)
            with mock.patch.object(sys, "platform", "win32"), mock.patch.dict(os.environ, {"LOCALAPPDATA": str(root / "LocalAppData"), "SANDRUNE_COOPMAT_ICD": ""}, clear=False):
                self.assertNotIn(root / "LocalAppData/sandrune/models", sandrune_tui.default_coopmat_icd_candidates())
            with mock.patch.object(sys, "platform", "win32"), mock.patch.object(bmr.shutil, "which", return_value=None), mock.patch.dict(os.environ, {"VULKAN_SDK": str(root / "VulkanSDK"), "SANDRUNE_SPIRV_BIN_DIR": ""}, clear=False):
                self.assertEqual(bmr.resolve_spirv_tool("glslc"), sdk_bin / "glslc.exe")
                self.assertEqual(bmr.resolve_spirv_tool("spirv-val"), sdk_bin / "spirv-val.exe")


if __name__ == "__main__":
    unittest.main()
