#!/usr/bin/env python3
"""Unit tests for Windows native support across sandrune, sandrune-tui, and bench_memory_roof."""

from __future__ import annotations

import ast
import ctypes
import importlib.machinery
import importlib.util
import io
import os
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_memory_roof as bmr  # noqa: E402


def _load_script_module(mod_name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(mod_name, str(path))
    spec = importlib.util.spec_from_loader(mod_name, loader)
    if spec is None:
        raise RuntimeError(f"Unable to load module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    loader.exec_module(mod)
    return mod


sandrune_cli = _load_script_module("sandrune_cli_win_test", TOOLS_DIR / "sandrune")
sandrune_tui = _load_script_module("sandrune_tui_win_test", TOOLS_DIR / "sandrune-tui")


def _make_fake_windll(total_bytes: int, avail_bytes: int, page_total: int, page_avail: int, *, ok: int = 1):
    def _global_mem_status_ex(ptr_arg) -> int:
        if not ok:
            return 0
        stat_obj = ctypes.cast(ptr_arg, ctypes.POINTER(sandrune_cli._MEMORYSTATUSEX)).contents
        stat_obj.ullTotalPhys = total_bytes
        stat_obj.ullAvailPhys = avail_bytes
        stat_obj.ullTotalPageFile = page_total
        stat_obj.ullAvailPageFile = page_avail
        return 1

    kernel32 = types.SimpleNamespace(GlobalMemoryStatusEx=_global_mem_status_ex)
    return types.SimpleNamespace(kernel32=kernel32)


def _write_minimal_gguf(path: Path) -> None:
    # GGUF v3 header: magic (4B), version=3 (u32), n_tensors=0 (u64), n_kv=0 (u64)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))


class TestWindowsPortability(unittest.TestCase):
    def test_zero_bare_asserts_in_production_modules(self) -> None:
        for rel in ("sandrune", "sandrune-tui", "bench_memory_roof.py", "test_windows_portability.py"):
            p = TOOLS_DIR / rel
            text = p.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=str(p))
            asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"Found bare assert in {rel}: {[a.lineno for a in asserts]}")

    def test_win32_ram_detection_via_global_memory_status_ex(self) -> None:
        gib = 1024 ** 3
        fake_windll = _make_fake_windll(
            total_bytes=32 * gib,
            avail_bytes=20 * gib,
            page_total=40 * gib,
            page_avail=26 * gib,
        )
        with mock.patch.object(sys, "platform", "win32"), mock.patch.object(ctypes, "windll", fake_windll, create=True):
            mem = sandrune_cli.get_mem_info_gib()
            self.assertAlmostEqual(mem["total"], 32.0, places=4)
            self.assertAlmostEqual(mem["available"], 20.0, places=4)
            self.assertAlmostEqual(mem["swap_total"], 8.0, places=4)
            self.assertAlmostEqual(mem["swap_free"], 6.0, places=4)

            tmem = sandrune_tui.get_mem_info()
            self.assertAlmostEqual(tmem.total_gib, 32.0, places=4)
            self.assertAlmostEqual(tmem.available_gib, 20.0, places=4)

        fail_windll = _make_fake_windll(0, 0, 0, 0, ok=0)
        with mock.patch.object(sys, "platform", "win32"), mock.patch.object(ctypes, "windll", fail_windll, create=True):
            mem_fail = sandrune_cli.get_mem_info_gib()
            self.assertEqual(mem_fail["total"], 0.0)
            self.assertEqual(mem_fail["available"], 0.0)

    def test_win32_exe_resolution_cache_dir_and_path_dll_prepending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "build-sandrune" / "bin" / "Release"
            lib_dir = root / "build-sandrune" / "bin" / "lib"
            local_app = root / "LocalAppData"
            bin_dir.mkdir(parents=True)
            lib_dir.mkdir(parents=True)
            local_app.mkdir(parents=True)

            bench_exe = bin_dir / "llama-bench.exe"
            server_exe = bin_dir / "llama-server.exe"
            bench_exe.write_bytes(b"MZ")
            server_exe.write_bytes(b"MZ")
            os.chmod(bench_exe, 0o755)
            os.chmod(server_exe, 0o755)

            env_patch = {
                "SANDRUNE_BIN_DIR": str(bin_dir),
                "LOCALAPPDATA": str(local_app),
                "PATH": r"C:\Windows\System32",
            }
            clean_env = {
                k: v for k, v in os.environ.items()
                if k not in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")
            }
            clean_env.update(env_patch)
            with mock.patch.object(sys, "platform", "win32"), mock.patch.dict(os.environ, clean_env, clear=True):
                self.assertEqual(sandrune_cli.find_sandrune_bin("llama-bench"), bin_dir.resolve())
                self.assertEqual(sandrune_cli.find_sandrune_bin("llama-server"), bin_dir.resolve())
                self.assertEqual(sandrune_cli._cache_dir(), local_app / "sandrune")

                env_out = sandrune_cli.sandrune_env(bin_dir.resolve())
                parts = env_out["PATH"].split(";")
                self.assertEqual(parts[0], str(bin_dir.resolve()))
                self.assertIn(r"C:\Windows\System32", parts)
                self.assertNotIn("LD_LIBRARY_PATH", env_out)
                self.assertNotIn("DYLD_LIBRARY_PATH", env_out)

    def test_win32_powershell_quoting_and_control_char_rejection(self) -> None:
        self.assertEqual(sandrune_cli.ps_quote_arg("plain"), "'plain'")
        self.assertEqual(sandrune_cli.ps_quote_arg("it's $env:PATH %x%"), "'it''s $env:PATH %x%'")
        self.assertEqual(sandrune_cli.ps_env_line("KYANITE_ENGRAM_PATH", r"C:\Models\o'reilly.keng"), "$env:KYANITE_ENGRAM_PATH = 'C:\\Models\\o''reilly.keng'")
        for sq in ("\u2018", "\u2019", "\u201a", "\u201b"):
            payload = f"foo{sq}; calc.exe; {sq}bar"
            expected = f"'foo{sq}{sq}; calc.exe; {sq}{sq}bar'"
            self.assertEqual(sandrune_cli.ps_quote_arg(payload), expected)
        for bad in ("a\nb", "a\rb", "a\x00b", "a\x1bb", "a\u0085b", "a\u2028b", "a\u2029b"):
            with self.assertRaises(SystemExit):
                sandrune_cli.ps_quote_arg(bad)

    def test_win32_doctor_and_advise_mocked_gpu_and_ram(self) -> None:
        gib = 1024 ** 3
        fake_windll = _make_fake_windll(64 * gib, 48 * gib, 72 * gib, 50 * gib)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            local_app = root / "AppDataLocal"
            cache_dir = local_app / "sandrune"
            bin_dir.mkdir()
            cache_dir.mkdir(parents=True)
            (cache_dir / "vk_pipeline_cache_0123456789abcdef0123456789abcdef.bin").write_bytes(b"PCACHE")
            bench_exe = bin_dir / "llama-bench.exe"
            bench_exe.write_bytes(b"MZ")
            os.chmod(bench_exe, 0o755)
            model_path = root / "qwen3-8b-q4_k_m.gguf"
            _write_minimal_gguf(model_path)

            list_dev_out = (
                "ggml_vulkan: 0 = NVIDIA GeForce RTX 4090 | uma: 0 | rebar: 1 | fp16: 1 | bf16: 1 | fp4: 0 | "
                "warp size: 32 | shared memory: 49152 | int dot: 1 | matrix cores: KHR_coopmat\n"
                "  Vulkan0: NVIDIA GeForce RTX 4090 (24564 MiB, 22000 MiB free)\n"
            )
            vkinfo_out = (
                "GPU0:\n"
                "deviceName = NVIDIA GeForce RTX 4090\n"
                "driverName = NVIDIA\n"
                "driverInfo = 572.16\n"
                "apiVersion = 1.4.303\n"
                "subgroupSize = 32\n"
                "VK_KHR_push_descriptor\n"
                "VK_KHR_cooperative_matrix\n"
                "VK_KHR_shader_integer_dot_product\n"
            )

            def fake_which(cmd: str) -> str | None:
                if cmd in ("vulkaninfo.exe", "vulkaninfo"):
                    return str(root / "vulkaninfo.exe")
                if cmd in ("nvidia-smi.exe", "nvidia-smi"):
                    return str(root / "nvidia-smi.exe")
                return None

            def fake_subproc_run(cmd, **kwargs):
                exe = Path(cmd[0]).name.lower()
                if "llama-bench" in exe:
                    return subprocess.CompletedProcess(cmd, 0, stdout=list_dev_out, stderr="")
                if "vulkaninfo" in exe:
                    return subprocess.CompletedProcess(cmd, 0, stdout=vkinfo_out, stderr="")
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unexpected")

            def fake_check_output(cmd, **kwargs):
                if "--query-gpu=power.draw" in cmd:
                    return "42.5\n"
                if "--query-gpu=index,name,memory.free,memory.total" in cmd:
                    return "0, NVIDIA GeForce RTX 4090, 22000, 24564\n"
                raise OSError("unexpected check_output")

            env_patch = {
                "SANDRUNE_BIN_DIR": str(bin_dir),
                "LOCALAPPDATA": str(local_app),
                "PATH": str(root),
            }
            with (
                mock.patch.object(sys, "platform", "win32"),
                mock.patch.object(ctypes, "windll", fake_windll, create=True),
                mock.patch.dict(os.environ, env_patch, clear=False),
                mock.patch.object(sandrune_cli.shutil, "which", side_effect=fake_which),
                mock.patch.object(sandrune_cli.subprocess, "run", side_effect=fake_subproc_run),
                mock.patch.object(sandrune_cli.subprocess, "check_output", side_effect=fake_check_output),
            ):
                doc_out = io.StringIO()
                with redirect_stdout(doc_out):
                    sandrune_cli.cmd_doctor(types.SimpleNamespace(coopmat=False, device="auto"))
                doc_txt = doc_out.getvalue()
                self.assertIn("NVIDIA GeForce RTX 4090", doc_txt)
                self.assertIn("48.00 / 64.00 GiB available", doc_txt)
                self.assertIn("Pipeline Cache  : 1 file(s)", doc_txt)
                self.assertIn("21.48 / 23.99 GiB free [nvidia_vram]", doc_txt)

                adv_out = io.StringIO()
                with redirect_stdout(adv_out):
                    sandrune_cli.cmd_advise(types.SimpleNamespace(model=str(model_path), device="auto"))
                adv_txt = adv_out.getvalue()
                self.assertIn("FITS_CLEAN", adv_txt)
                self.assertIn("native KHR_coopmat matrix cores active", adv_txt)

    def test_win32_serve_generates_powershell_launcher_and_foreground(self) -> None:
        gib = 1024 ** 3
        fake_windll = _make_fake_windll(32 * gib, 24 * gib, 40 * gib, 30 * gib)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            local_app = root / "LocalAppData"
            home_dir = root / "FakeHome"
            bin_dir.mkdir()
            local_app.mkdir()
            home_dir.mkdir()
            srv_exe = bin_dir / "llama-server.exe"
            srv_exe.write_bytes(b"MZ")
            os.chmod(srv_exe, 0o755)
            model_path = root / "model's.gguf"
            _write_minimal_gguf(model_path)

            env_patch = {
                "SANDRUNE_BIN_DIR": str(bin_dir),
                "LOCALAPPDATA": str(local_app),
                "PATH": str(root),
            }
            serve_args = types.SimpleNamespace(
                model=str(model_path),
                alias="win-test",
                device="auto",
                host="127.0.0.1",
                port=8080,
                ctx=4096,
                kv_type="q8_0",
                mmproj=None,
                moe_k=None,
                moe_k_schedule=None,
                loop=None,
                loop_passes=None,
                loop_repulsion_beta=None,
                engram=None,
                profile="ac",
                coopmat=False,
                force=False,
                dry_run=False,
                start=False,
                foreground=False,
            )

            with (
                mock.patch.object(sys, "platform", "win32"),
                mock.patch.object(ctypes, "windll", fake_windll, create=True),
                mock.patch.dict(os.environ, env_patch, clear=False),
                mock.patch.object(sandrune_cli.Path, "home", return_value=home_dir),
                mock.patch.object(sandrune_cli.shutil, "which", return_value=None),
                mock.patch.object(sandrune_cli, "list_backend_devices", return_value=[]),
                mock.patch.object(
                    sandrune_cli,
                    "get_vulkan_summary",
                    return_value={
                        "device": "RTX 4090\u2028calc.exe\u2029\u0085GPU",
                        "driver": "NVIDIA",
                        "api": "1.4.303",
                        "subgroup_size": 32,
                        "coopmat": True,
                        "push_desc": True,
                        "int_dot": True,
                        "all_devices": [],
                        "selected_id": "",
                    },
                ),
            ):
                out = io.StringIO()
                with redirect_stdout(out):
                    sandrune_cli.cmd_serve(serve_args)
                ps_path = local_app / "sandrune" / "services" / "sandrune-win-test.ps1"
                self.assertTrue(ps_path.is_file())
                self.assertFalse((home_dir / ".config" / "systemd" / "user").exists())
                ps_raw = ps_path.read_bytes()
                self.assertTrue(ps_raw.startswith(b"\xef\xbb\xbf"), "Generated .ps1 must have UTF-8 BOM for PS 5.1")
                ps_txt = ps_path.read_text(encoding="utf-8-sig")
                self.assertIn("$ErrorActionPreference = 'Stop'", ps_txt)
                self.assertIn("$ErrorActionPreference = 'Continue'\n& ", ps_txt)
                self.assertIn("$env:PATH =", ps_txt)
                self.assertIn("llama-server.exe", ps_txt)
                self.assertIn("model''s.gguf", ps_txt)
                first_line = ps_txt.splitlines()[0]
                self.assertTrue(first_line.startswith("# SandRunes ("))
                self.assertIn("RTX 4090 calc.exe GPU", first_line)
                for sep in ("\u0085", "\u2028", "\u2029"):
                    self.assertNotIn(sep, ps_txt)

                # Foreground execution path
                serve_args.foreground = True
                seen_cmds: list[list[str]] = []

                class _FakePopen:
                    def __init__(self, cmd, **kwargs):
                        seen_cmds.append(list(cmd))
                        self.returncode = 0

                    def wait(self, timeout=None):
                        return 0

                    def terminate(self):
                        pass

                    def kill(self):
                        pass

                with mock.patch.object(sandrune_cli.subprocess, "Popen", _FakePopen):
                    fg_out = io.StringIO()
                    with redirect_stdout(fg_out):
                        sandrune_cli.cmd_serve(serve_args)
                self.assertEqual(len(seen_cmds), 1)
                self.assertTrue(seen_cmds[0][0].endswith("llama-server.exe"))

    def test_tui_graceful_fallback_without_curses(self) -> None:
        gib = 1024 ** 3
        fake_windll = _make_fake_windll(16 * gib, 12 * gib, 20 * gib, 14 * gib)
        out = io.StringIO()
        err = io.StringIO()
        with (
            redirect_stdout(out),
            redirect_stderr(err),
            mock.patch.object(sys, "platform", "win32"),
            mock.patch.object(ctypes, "windll", fake_windll, create=True),
            mock.patch.object(sandrune_tui, "HAS_CURSES", False),
            mock.patch.object(sandrune_tui.shutil, "which", return_value=None),
            mock.patch.object(sandrune_tui, "find_sandrune_cli", return_value=None),
            mock.patch.object(sys.stdin, "isatty", return_value=True),
            mock.patch.object(out, "isatty", return_value=True),
        ):
            rc = sandrune_tui.main(["--no-color"])
        self.assertEqual(rc, 0)
        self.assertIn("SANDRUNES", out.getvalue())
        self.assertIn("12.00 / 16.00 GiB avail", out.getvalue())
        self.assertIn("windows-curses", err.getvalue())

    def test_bench_memory_roof_windows_compile_and_sdk_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "vk_roof_probe.cpp"
            out = root / "vk_roof_probe"
            src.write_text("int main() { return 0; }\n", encoding="ascii")

            with mock.patch.object(bmr.shutil, "which", return_value=r"C:\VS\cl.exe"):
                cmd_msvc, bin_msvc = bmr.build_probe_compile_cmd(src, out, platform_name="win32")
            self.assertEqual(bin_msvc.suffix, ".exe")
            self.assertNotIn("-ldl", cmd_msvc)
            self.assertIn("/std:c++17", cmd_msvc)
            self.assertIn("/EHsc", cmd_msvc)
            self.assertTrue(any(a.startswith("/Fe:") and a.endswith(".exe") for a in cmd_msvc))

            cmd_gnu, bin_gnu = bmr.build_probe_compile_cmd(src, out, cxx="clang++.exe", platform_name="win32")
            self.assertEqual(bin_gnu.suffix, ".exe")
            self.assertNotIn("-ldl", cmd_gnu)
            self.assertIn("-std=c++17", cmd_gnu)

            cmd_lin, bin_lin = bmr.build_probe_compile_cmd(src, out, cxx="g++", platform_name="linux")
            self.assertIn("-ldl", cmd_lin)
            self.assertEqual(bin_lin, out)

            # Dotted stem must preserve '.v1' when appending '.exe' and clean up intermediate '.obj'
            dotted_out = root / "vk_roof_probe.v1"
            with mock.patch.object(bmr.shutil, "which", return_value=r"C:\VS\cl.exe"):
                cmd_dot_msvc, bin_dot_msvc = bmr.build_probe_compile_cmd(src, dotted_out, platform_name="win32")
            self.assertEqual(bin_dot_msvc, root / "vk_roof_probe.v1.exe")
            self.assertIn(f"/Fe:{root / 'vk_roof_probe.v1.exe'}", cmd_dot_msvc)
            self.assertIn(f"/Fo:{root / 'vk_roof_probe.v1.obj'}", cmd_dot_msvc)

            cmd_dot_gnu, bin_dot_gnu = bmr.build_probe_compile_cmd(src, dotted_out, cxx="clang++.exe", platform_name="win32")
            self.assertEqual(bin_dot_gnu, root / "vk_roof_probe.v1.exe")
            self.assertEqual(cmd_dot_gnu[-1], str(root / "vk_roof_probe.v1.exe"))

            def fake_msvc_run(cmd, **kwargs):
                for arg in cmd:
                    if arg.startswith("/Fe:"):
                        exe_p = Path(arg[4:])
                        exe_p.write_bytes(b"MZ")
                        os.chmod(exe_p, 0o755)
                    elif arg.startswith("/Fo:"):
                        Path(arg[4:]).write_bytes(b"OBJ")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                mock.patch.object(sys, "platform", "win32"),
                mock.patch.object(bmr.shutil, "which", return_value=r"C:\VS\cl.exe"),
                mock.patch.object(bmr.subprocess, "run", side_effect=fake_msvc_run),
            ):
                built = bmr.compile_probe_binary(src, dotted_out)
            self.assertEqual(built, root / "vk_roof_probe.v1.exe")
            self.assertTrue(built.is_file())
            self.assertFalse((root / "vk_roof_probe.v1.obj").exists())

            sdk_bin = root / "VulkanSDK" / "Bin"
            sdk_bin.mkdir(parents=True)
            glslc_exe = sdk_bin / "glslc.exe"
            spirv_val_exe = sdk_bin / "spirv-val.exe"
            glslc_exe.write_bytes(b"MZ")
            spirv_val_exe.write_bytes(b"MZ")
            os.chmod(glslc_exe, 0o755)
            os.chmod(spirv_val_exe, 0o755)

            with (
                mock.patch.object(sys, "platform", "win32"),
                mock.patch.dict(os.environ, {"LOCALAPPDATA": str(root / "LocalAppData"), "SANDRUNE_COOPMAT_ICD": ""}, clear=False),
            ):
                icd_cands = sandrune_tui.default_coopmat_icd_candidates()
                self.assertNotIn(root / "LocalAppData" / "sandrune/models", icd_cands)

            with (
                mock.patch.object(sys, "platform", "win32"),
                mock.patch.object(bmr.shutil, "which", return_value=None),
                mock.patch.dict(os.environ, {"VULKAN_SDK": str(root / "VulkanSDK"), "SANDRUNE_SPIRV_BIN_DIR": ""}, clear=False),
            ):
                self.assertEqual(bmr.resolve_spirv_tool("glslc"), glslc_exe)
                self.assertEqual(bmr.resolve_spirv_tool("spirv-val"), spirv_val_exe)

    def test_tui_safe_stdout_handles_strict_cp1252(self) -> None:
        class _StrictCp1252Stream:
            encoding = "cp1252"

            def __init__(self) -> None:
                self.chunks: list[str] = []

            def write(self, data: str) -> int:
                data.encode("cp1252", errors="strict")
                self.chunks.append(data)
                return len(data)

            def flush(self) -> None:
                pass

        stream = _StrictCp1252Stream()
        with mock.patch.object(sys, "stdout", stream):
            sandrune_tui._safe_stdout_print("\u25c6 SANDRUNES \u2500\u2500 OK")
        rendered = "".join(stream.chunks)
        self.assertIn("SANDRUNES", rendered)
        self.assertIn("OK", rendered)


if __name__ == "__main__":
    unittest.main()
