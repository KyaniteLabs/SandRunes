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
import zipfile
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import runtime_bootstrap as rb  # noqa: E402


def _make_runtime_tar(dest: pathlib.Path, *, include_escape: bool = False, include_symlink_escape: bool = False) -> str:
    root_name = "sandrunes-v0.10.3-linux-x86_64-cuda"
    with tarfile.open(dest, "w:gz") as tf:
        for bname in rb.REQUIRED_BINARIES_UNIX:
            data = f"#!/bin/sh\necho {bname}\n".encode("utf-8")
            ti = tarfile.TarInfo(f"{root_name}/bin/{bname}")
            ti.size = len(data)
            ti.mode = 0o755
            tf.addfile(ti, io.BytesIO(data))
        if include_escape:
            bad = tarfile.TarInfo("../evil.txt")
            bad.size = 3
            tf.addfile(bad, io.BytesIO(b"bad"))
        if include_symlink_escape:
            sym = tarfile.TarInfo(f"{root_name}/bin/escape")
            sym.type = tarfile.SYMTYPE
            sym.linkname = "../../../../etc/passwd"
            tf.addfile(sym)
    return hashlib.sha256(dest.read_bytes()).hexdigest()


class TestRuntimeBootstrap(unittest.TestCase):
    def test_pinned_v0103_digests_are_valid_hex(self) -> None:
        table = rb.PINNED_DIGESTS["v0.10.3"]
        self.assertEqual(len(table), 9)
        for target, digest in table.items():
            self.assertEqual(len(digest), 64, target)
            int(digest, 16)

    def test_target_resolution_matrix(self) -> None:
        self.assertEqual(rb.resolve_target("darwin", "arm64", "auto"), ("macos-arm64-metal", "tar.gz"))
        self.assertEqual(rb.resolve_target("linux", "x86_64", "cuda"), ("linux-x86_64-cuda", "tar.gz"))
        self.assertEqual(rb.resolve_target("linux", "x86_64", "rocm"), ("linux-x86_64-rocm", "tar.gz"))
        self.assertEqual(rb.resolve_target("linux", "x86_64", "vulkan"), ("linux-x86_64-vulkan", "tar.gz"))
        self.assertEqual(rb.resolve_target("linux", "x86_64", "cpu"), ("linux-x86_64-cpu", "tar.gz"))
        self.assertEqual(rb.resolve_target("linux", "aarch64", "vulkan"), ("linux-arm64-vulkan", "tar.gz"))
        self.assertEqual(rb.resolve_target("linux", "aarch64", "cpu"), ("linux-arm64-cpu", "tar.gz"))
        self.assertEqual(rb.resolve_target("windows", "AMD64", "vulkan"), ("windows-x64-vulkan", "zip"))
        self.assertEqual(rb.resolve_target("windows", "ARM64", "cpu"), ("windows-arm64-cpu", "zip"))

    def test_sysroot_backend_autodetect(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "dev").mkdir()
            (root / "usr/lib/x86_64-linux-gnu").mkdir(parents=True)
            self.assertEqual(rb.detect_backend("linux", "x86_64", sysroot=root), "cpu")

            (root / "usr/lib/x86_64-linux-gnu/libvulkan.so.1").write_bytes(b"")
            self.assertEqual(rb.detect_backend("linux", "x86_64", sysroot=root), "vulkan")

            (root / "dev/kfd").write_bytes(b"")
            self.assertEqual(rb.detect_backend("linux", "x86_64", sysroot=root), "rocm")

            (root / "dev/nvidia0").write_bytes(b"")
            self.assertEqual(rb.detect_backend("linux", "x86_64", sysroot=root), "cuda")

    def test_validation_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            rb.assert_https_url("http://example.com/file.tar.gz")
        with self.assertRaises(ValueError):
            rb.assert_https_url("https://user:pass@example.com/file.tar.gz")
        with self.assertRaises(ValueError):
            rb.validate_version("../bad")
        with self.assertRaises(ValueError):
            rb.validate_sha256("deadbeef")
        with self.assertRaises(ValueError):
            rb.resolve_pinned_sha256("v0.0.1", "linux-x86_64-cuda")

    def test_safe_extract_blocks_tar_and_zip_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            tar_slip = root / "slip.tar.gz"
            _make_runtime_tar(tar_slip, include_escape=True)
            with self.assertRaises(ValueError):
                rb.safe_extract_tar(tar_slip, root / "out1")

            tar_sym = root / "sym.tar.gz"
            _make_runtime_tar(tar_sym, include_symlink_escape=True)
            with self.assertRaises(ValueError):
                rb.safe_extract_tar(tar_sym, root / "out2")

            zip_slip = root / "slip.zip"
            with zipfile.ZipFile(zip_slip, "w") as zf:
                zf.writestr("../escape.txt", b"bad")
            with self.assertRaises(ValueError):
                rb.safe_extract_zip(zip_slip, root / "out3")

    def test_download_and_install_sha256_pass_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            tar_path = root / "runtime.tar.gz"
            good_sha = _make_runtime_tar(tar_path)
            payload = tar_path.read_bytes()

            class _FakeResp(io.BytesIO):
                def __enter__(self) -> "_FakeResp":
                    return self

                def __exit__(self, *exc: object) -> None:
                    self.close()

            with mock.patch("urllib.request.urlopen", return_value=_FakeResp(payload)):
                with self.assertRaises(ValueError):
                    rb.download_and_install(
                        version="v0.10.3",
                        os_name="linux",
                        arch="x86_64",
                        backend="cuda",
                        cache_dir=root / "cache-bad",
                        override_sha256="0" * 64,
                    )

            with mock.patch("urllib.request.urlopen", return_value=_FakeResp(payload)):
                res = rb.download_and_install(
                    version="v0.10.3",
                    os_name="linux",
                    arch="x86_64",
                    backend="cuda",
                    cache_dir=root / "cache-ok",
                    override_sha256=good_sha,
                )
            self.assertTrue(res["ok"])
            self.assertFalse(res["cached"])
            self.assertTrue((pathlib.Path(res["bin_dir"]) / "llama-server").is_file())

            # Second call reuses cache without network access.
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("should use cache")):
                res2 = rb.download_and_install(
                    version="v0.10.3",
                    os_name="linux",
                    arch="x86_64",
                    backend="cuda",
                    cache_dir=root / "cache-ok",
                    override_sha256=good_sha,
                )
            self.assertTrue(res2["ok"])
            self.assertTrue(res2["cached"])

    def test_dry_run_and_manifest_json(self) -> None:
        res = rb.download_and_install(
            version="v0.10.3",
            os_name="linux",
            arch="x86_64",
            backend="rocm",
            dry_run=True,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["target"], "linux-x86_64-rocm")
        self.assertEqual(res["sha256"], rb.PINNED_DIGESTS["v0.10.3"]["linux-x86_64-rocm"])
        self.assertTrue(res["url"].startswith("https://github.com/KyaniteLabs/SandRunes/releases/download/v0.10.3/"))
        self.assertIn("cuda", json.dumps(rb.PINNED_DIGESTS))

    def test_pypi_pyproject_contract(self) -> None:
        pp = REPO / "packaging/pypi/pyproject.toml"
        data = tomllib.loads(pp.read_text(encoding="utf-8"))
        proj = data["project"]
        self.assertEqual(proj["name"], "sandrunes")
        self.assertEqual(proj["version"], "0.10.3")
        self.assertEqual(proj["dependencies"], [])
        scripts = proj["scripts"]
        for expected in ("sandrunes", "sandrune", "sandrunes-tui", "sandrune-tui", "sandrunes-bootstrap"):
            self.assertIn(expected, scripts)


if __name__ == "__main__":
    unittest.main()
