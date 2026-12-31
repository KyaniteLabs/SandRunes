#!/usr/bin/env python3
"""Unit tests for SHA-256-pinned runtime_bootstrap.py and PyPI wheel config."""

from __future__ import annotations

import hashlib
import io
import json
import pathlib
import sys
import tarfile
import tempfile
import tomllib
import unittest
from unittest import mock
import zipfile

_DIR = pathlib.Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))
from tests import _test_support as _ts  # noqa: E402
import runtime_bootstrap as rb  # noqa: E402


def _make_runtime_tar(dest: pathlib.Path, *, version: str = "v0.10.3", include_escape: bool = False, include_symlink_escape: bool = False) -> str:
    root_name = f"sandrunes-{version}-linux-x86_64-cuda"
    with tarfile.open(dest, "w:gz") as tf:
        for bname in rb.REQUIRED_BINARIES_UNIX:
            data = f"#!/bin/sh\necho {bname}\n".encode("utf-8")
            ti = tarfile.TarInfo(f"{root_name}/bin/{bname}")
            ti.size, ti.mode = len(data), 0o755
            tf.addfile(ti, io.BytesIO(data))
        if include_escape:
            bad = tarfile.TarInfo("../evil.txt")
            bad.size = 3
            tf.addfile(bad, io.BytesIO(b"bad"))
        if include_symlink_escape:
            sym = tarfile.TarInfo(f"{root_name}/bin/escape")
            sym.type, sym.linkname = tarfile.SYMTYPE, "../../../../etc/passwd"
            tf.addfile(sym)
    return hashlib.sha256(dest.read_bytes()).hexdigest()


class TestRuntimeBootstrap(unittest.TestCase):
    def test_pinned_v100_digests_are_valid_hex(self) -> None:
        table = rb.PINNED_DIGESTS["v1.0.0"]
        self.assertEqual(len(table), 9)
        for target, digest in table.items():
            self.assertEqual(len(digest), 64, target)
            int(digest, 16)

    def test_pinned_v0103_digests_are_valid_hex(self) -> None:
        table = rb.PINNED_DIGESTS["v0.10.3"]
        self.assertEqual(len(table), 9)
        for target, digest in table.items():
            self.assertEqual(len(digest), 64, target)
            int(digest, 16)

    def test_target_resolution_matrix(self) -> None:
        cases = (
            (("darwin", "arm64", "auto"), ("macos-arm64-metal", "tar.gz")),
            (("linux", "x86_64", "cuda"), ("linux-x86_64-cuda", "tar.gz")),
            (("linux", "x86_64", "rocm"), ("linux-x86_64-rocm", "tar.gz")),
            (("linux", "x86_64", "vulkan"), ("linux-x86_64-vulkan", "tar.gz")),
            (("linux", "x86_64", "cpu"), ("linux-x86_64-cpu", "tar.gz")),
            (("linux", "aarch64", "vulkan"), ("linux-arm64-vulkan", "tar.gz")),
            (("linux", "aarch64", "cpu"), ("linux-arm64-cpu", "tar.gz")),
            (("windows", "AMD64", "vulkan"), ("windows-x64-vulkan", "zip")),
            (("windows", "ARM64", "cpu"), ("windows-arm64-cpu", "zip")),
        )
        for args, expected in cases:
            with self.subTest(args=args):
                self.assertEqual(rb.resolve_target(*args), expected)

    def test_sysroot_backend_autodetect(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "dev").mkdir()
            (root / "usr/lib/x86_64-linux-gnu").mkdir(parents=True)
            for rel, expected in (
                (None, "cpu"), ("usr/lib/x86_64-linux-gnu/libvulkan.so.1", "vulkan"),
                ("dev/kfd", "rocm"), ("dev/nvidia0", "cuda"),
            ):
                if rel:
                    (root / rel).write_bytes(b"")
                self.assertEqual(rb.detect_backend("linux", "x86_64", sysroot=root), expected)

    def test_validation_rejects_bad_inputs(self) -> None:
        for fn, args in (
            (rb.assert_https_url, ("http://example.com/file.tar.gz",)),
            (rb.assert_https_url, ("https://user:pass@example.com/file.tar.gz",)),
            (rb.validate_version, ("../bad",)),
            (rb.validate_sha256, ("deadbeef",)),
            (rb.resolve_pinned_sha256, ("v0.0.1", "linux-x86_64-cuda")),
        ):
            with self.subTest(fn=fn.__name__, args=args), self.assertRaises(ValueError):
                fn(*args)

    def test_safe_extract_blocks_tar_and_zip_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            tar_slip, tar_sym, zip_slip = root / "slip.tar.gz", root / "sym.tar.gz", root / "slip.zip"
            _make_runtime_tar(tar_slip, include_escape=True)
            _make_runtime_tar(tar_sym, include_symlink_escape=True)
            with zipfile.ZipFile(zip_slip, "w") as zf:
                zf.writestr("../escape.txt", b"bad")
            for fn, src, out in ((rb.safe_extract_tar, tar_slip, "out1"), (rb.safe_extract_tar, tar_sym, "out2"), (rb.safe_extract_zip, zip_slip, "out3")):
                with self.subTest(out=out), self.assertRaises(ValueError):
                    fn(src, root / out)

    def test_download_and_install_sha256_pass_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            tar_path = root / "runtime.tar.gz"
            good_sha = _make_runtime_tar(tar_path)
            payload = tar_path.read_bytes()

            class _FakeResp(io.BytesIO):
                def __enter__(self) -> "_FakeResp":
                    return self

                def __exit__(self, *_: object) -> None:
                    self.close()

            kw = dict(version="v0.10.3", os_name="linux", arch="x86_64", backend="cuda")
            with mock.patch("urllib.request.urlopen", return_value=_FakeResp(payload)), self.assertRaises(ValueError):
                rb.download_and_install(**kw, cache_dir=root / "cache-bad", override_sha256="0" * 64)
            with mock.patch("urllib.request.urlopen", return_value=_FakeResp(payload)):
                res = rb.download_and_install(**kw, cache_dir=root / "cache-ok", override_sha256=good_sha)
            self.assertTrue(res["ok"])
            self.assertFalse(res["cached"])
            self.assertTrue((pathlib.Path(res["bin_dir"]) / "llama-server").is_file())
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("should use cache")):
                res2 = rb.download_and_install(**kw, cache_dir=root / "cache-ok", override_sha256=good_sha)
            self.assertTrue(res2["ok"])
            self.assertTrue(res2["cached"])

    def test_default_fetch_uses_complete_stable_pins(self) -> None:
        table = rb.PINNED_DIGESTS["v1.0.1"]
        manifests = {
            "v1.9.0": table, "v1.10.0": table, "v1.11.0-rc1": table,
            "v1.11.1": {"linux-x86_64-cpu": "a" * 64},
            "v1.11.2": {**table, "linux-x86_64-cpu": "invalid"},
        }
        self.assertEqual(rb._default_runtime(manifests), "v1.10.0")
        with self.assertRaises(ValueError):
            rb._default_runtime({"v1.11.1": {}})
        result = rb.download_and_install(os_name="linux", arch="x86_64", backend="cpu", dry_run=True)
        self.assertEqual(result["sha256_source"], "pinned-manifest")
        self.assertEqual(result["sha256"], rb.PINNED_DIGESTS[rb.DEFAULT_VERSION][result["target"]])
        for args in ([], ["fetch"], ["manifest"]):
            self.assertEqual(rb.build_parser().parse_args(args).version, result["version"])
        self.assertEqual(rb.build_parser().parse_args(["fetch", "--version", "v0.10.3"]).version, "v0.10.3")

    def test_dry_run_and_manifest_json(self) -> None:
        self.assertRegex(rb.DEFAULT_VERSION, r"^v\d+\.\d+\.\d+$")
        res = rb.download_and_install(version="v0.10.3", os_name="linux", arch="x86_64", backend="rocm", dry_run=True)
        self.assertTrue(res["ok"])
        self.assertEqual((res["target"], res["sha256"]), ("linux-x86_64-rocm", rb.PINNED_DIGESTS["v0.10.3"]["linux-x86_64-rocm"]))
        self.assertTrue(res["url"].startswith("https://github.com/KyaniteLabs/SandRunes/releases/download/v0.10.3/"))
        self.assertIn("cuda", json.dumps(rb.PINNED_DIGESTS))
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("dry_run must not touch network")):
            unpinned = rb.download_and_install(version="v9.9.9", os_name="linux", arch="x86_64", backend="cuda", dry_run=True)
        self.assertTrue(unpinned["ok"])
        self.assertIsNone(unpinned["sha256"])
        self.assertEqual(unpinned["sha256_source"], "release-sha256sums")
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(rb.main(["manifest"]), 0)
            self.assertEqual(rb.main(["manifest", "--version", "v1.0.0"]), 0)
            self.assertEqual(rb.main(["manifest", "--version", "v9.9.9"]), 1)

    def test_unpinned_release_fetches_and_verifies_sha256sums(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            tar_path = root / "runtime-v9.tar.gz"
            good_sha = _make_runtime_tar(tar_path, version="v9.9.9")
            payload = tar_path.read_bytes()
            filename = "sandrunes-v9.9.9-linux-x86_64-cuda.tar.gz"
            sums_url = "https://github.com/KyaniteLabs/SandRunes/releases/download/v9.9.9/SHA256SUMS.txt"
            dl_url = f"https://github.com/KyaniteLabs/SandRunes/releases/download/v9.9.9/{filename}"

            class _FakeResp(io.BytesIO):
                def __enter__(self) -> "_FakeResp":
                    return self

                def __exit__(self, *_: object) -> None:
                    self.close()

            def make_opener(sums_body: str):
                def _open(req, timeout=0):
                    url = req.full_url if hasattr(req, "full_url") else str(req)
                    if url == sums_url:
                        return _FakeResp(sums_body.encode("utf-8"))
                    if url == dl_url:
                        return _FakeResp(payload)
                    raise AssertionError(f"unexpected url: {url}")
                return _open

            kw = dict(version="v9.9.9", os_name="linux", arch="x86_64", backend="cuda")
            with mock.patch("urllib.request.urlopen", side_effect=make_opener(f"{good_sha}  {filename}\n")):
                res = rb.download_and_install(**kw, cache_dir=root / "ok")
            self.assertTrue(res["ok"])
            self.assertEqual(res["sha256"], good_sha)
            self.assertEqual(res["sha256_source"], "release-sha256sums")

            with mock.patch("urllib.request.urlopen", side_effect=make_opener(f"{'0' * 64}  {filename}\n")), self.assertRaises(ValueError):
                rb.download_and_install(**kw, cache_dir=root / "mismatch")

            with mock.patch("urllib.request.urlopen", side_effect=make_opener(f"{good_sha}  other.tar.gz\n")), self.assertRaises(ValueError):
                rb.download_and_install(**kw, cache_dir=root / "missing")

            with mock.patch("urllib.request.urlopen", side_effect=make_opener(f"not-a-digest  {filename}\n")), self.assertRaises(ValueError):
                rb.download_and_install(**kw, cache_dir=root / "malformed")

            with mock.patch("urllib.request.urlopen", side_effect=make_opener(f"{good_sha}  {filename}\n{'1' * 64}  {filename}\n")), self.assertRaises(ValueError):
                rb.download_and_install(**kw, cache_dir=root / "conflict")

    def test_pypi_pyproject_contract(self) -> None:
        proj = tomllib.loads((_ts.REPO_ROOT / "packaging/pypi/pyproject.toml").read_text(encoding="utf-8"))["project"]
        self.assertEqual((proj["name"], proj["version"], proj["dependencies"]), ("sandrunes", rb.PACKAGE_VERSION.lstrip("v"), []))
        for expected in ("sandrunes", "sandrune", "sandrunes-tui", "sandrune-tui", "sandrunes-bootstrap"):
            self.assertIn(expected, proj["scripts"])

    def test_pypi_setup_stages_repo_and_sdist_payload(self) -> None:
        import importlib.util
        import pathlib
        import sys
        import types

        setup_path = _ts.REPO_ROOT / "packaging/pypi/setup.py"
        spec = importlib.util.spec_from_file_location("sandrunes_pypi_setup", setup_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        stub_mods: dict[str, types.ModuleType] = {}
        if importlib.util.find_spec("setuptools") is None:
            st = types.ModuleType("setuptools")
            st.setup = lambda **kw: None
            st_cmd = types.ModuleType("setuptools.command")
            st_bp = types.ModuleType("setuptools.command.build_py")
            st_bp.build_py = type("build_py", (), {})
            st_sd = types.ModuleType("setuptools.command.sdist")
            st_sd.sdist = type("sdist", (), {})
            stub_mods = {
                "setuptools": st,
                "setuptools.command": st_cmd,
                "setuptools.command.build_py": st_bp,
                "setuptools.command.sdist": st_sd,
            }
        with mock.patch.dict(sys.modules, stub_mods):
            spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # 1. Stage from repo checkout (simulating sdist.make_release_tree).
            sdist_root = root / "sdist_extract"
            sdist_root.mkdir()
            mod._stage_sandrunes_pkg(sdist_root / "sandrunes_pkg")
            self.assertTrue((sdist_root / "sandrunes_pkg/LICENSE").is_file())
            self.assertTrue((sdist_root / "sandrunes_pkg/tools/sandrune/sandrune").is_file())
            self.assertTrue((sdist_root / "sandrunes_pkg/tools/sandrune/ui_assets/index.html").is_file())
            staged_files = [
                p.relative_to(sdist_root).as_posix()
                for p in (sdist_root / "sandrunes_pkg").rglob("*")
                if p.is_file()
            ]
            self.assertFalse([p for p in staged_files if "/test_" in p or p.startswith("test_")])

            # 2. Re-stage from extracted sdist (simulating `python -m build` build_py in /tmp).
            build_lib = root / "build_lib"
            with mock.patch.object(mod, "HERE", sdist_root):
                mod._stage_sandrunes_pkg(build_lib / "sandrunes_pkg")
            self.assertTrue((build_lib / "sandrunes_pkg/tools/sandrune/runtime_bootstrap.py").is_file())
            self.assertTrue((build_lib / "sandrunes_pkg/tools/sandrune/sandrune").is_file())


if __name__ == "__main__":
    unittest.main()
