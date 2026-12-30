#!/usr/bin/env python3
"""Unit tests for cuda_prebuild_bundle.py packing, SHA-256 verification, and tar safety."""

from __future__ import annotations

import io
import json
import os
import pathlib
import tarfile
import tempfile
import unittest

import cuda_prebuild_bundle as cpb  # noqa: E402


def _make_bundle_with_member(out_path: pathlib.Path, member: tarfile.TarInfo, data: bytes = b"") -> None:
    manifest = {
        "schema": cpb.SCHEMA_VERSION,
        "arm": "test",
        "commit": "abcdef0123456789",
        "cuda_archs": "75;86;89",
        "created_at_utc": "2026-12-30T00:00:00Z",
        "files": [],
    }
    mb = json.dumps(manifest).encode("utf-8")
    with tarfile.open(out_path, mode="w:gz") as tf:
        mi = tarfile.TarInfo(name=cpb.MANIFEST_NAME)
        mi.size = len(mb)
        mi.mode = 0o644
        tf.addfile(mi, io.BytesIO(mb))
        if data:
            tf.addfile(member, io.BytesIO(data))
        else:
            tf.addfile(member)


class TestCudaPrebuildBundle(unittest.TestCase):
    def test_pack_unpack_roundtrip_and_mismatch_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            bdir = root / "build"
            (bdir / "bin").mkdir(parents=True)
            (bdir / "lib64").mkdir(parents=True)
            bench = bdir / "bin/llama-bench"
            bench.write_bytes(b"#!/bin/sh\necho bench\n")
            os.chmod(bench, 0o755)
            ops = bdir / "bin/test-backend-ops"
            ops.write_bytes(b"ops-binary")
            os.chmod(ops, 0o755)
            so_real = bdir / "lib64/libggml.so.0"
            so_real.write_bytes(b"ggml-shared-lib")
            (bdir / "lib64/libggml.so").symlink_to("libggml.so.0")
            llama_so = bdir / "lib64/libllama.so.0"
            llama_so.write_bytes(b"llama-shared-lib")

            bundle = root / "out/bundle.tar.gz"
            manifest = cpb.pack_bundle(
                arm="candidate",
                commit="abcdef0123456789deadbeef",
                build_dir=bdir,
                cuda_archs="75;86;89",
                out_path=bundle,
            )
            self.assertTrue(bundle.is_file())
            packed_paths = [f["path"] for f in manifest["files"]]
            self.assertIn("bin/llama-bench", packed_paths)
            self.assertIn("bin/test-backend-ops", packed_paths)
            self.assertIn("lib64/libggml.so.0", packed_paths)
            self.assertIn("lib64/libggml.so", packed_paths)
            self.assertIn("lib64/libllama.so.0", packed_paths)

            dest = root / "unpack_ok"
            um = cpb.unpack_bundle(
                bundle_path=bundle,
                dest_dir=dest,
                expect_commit="abcdef0",
                expect_arm="candidate",
            )
            self.assertEqual(um["arm"], "candidate")
            self.assertEqual((dest / "bin/llama-bench").read_bytes(), b"#!/bin/sh\necho bench\n")
            self.assertTrue((dest / "lib64/libggml.so").is_symlink())
            self.assertEqual(os.readlink(dest / "lib64/libggml.so"), "libggml.so.0")

            with self.assertRaises(SystemExit) as ctx_c:
                cpb.unpack_bundle(bundle_path=bundle, dest_dir=root / "u_bad_c", expect_commit="1111111")
            self.assertIn("commit mismatch", str(ctx_c.exception))

            with self.assertRaises(SystemExit) as ctx_a:
                cpb.unpack_bundle(bundle_path=bundle, dest_dir=root / "u_bad_a", expect_arm="main")
            self.assertIn("arm mismatch", str(ctx_a.exception))

    def test_pack_fails_when_llama_bench_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            bdir = root / "empty_build"
            bdir.mkdir()
            with self.assertRaises(SystemExit) as ctx:
                cpb.pack_bundle(
                    arm="main",
                    commit="abcdef012345",
                    build_dir=bdir,
                    cuda_archs="75",
                    out_path=root / "bundle.tar.gz",
                )
            self.assertIn("llama-bench", str(ctx.exception))

    def test_unpack_detects_tampered_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            bdir = root / "build"
            (bdir / "bin").mkdir(parents=True)
            (bdir / "bin/llama-bench").write_bytes(b"original-bytes")
            bundle = root / "orig.tar.gz"
            manifest = cpb.pack_bundle(
                arm="main",
                commit="abcdef012345",
                build_dir=bdir,
                cuda_archs="75",
                out_path=bundle,
            )
            tampered = root / "tampered.tar.gz"
            mb = json.dumps(manifest).encode("utf-8")
            with tarfile.open(tampered, mode="w:gz") as tf:
                mi = tarfile.TarInfo(name=cpb.MANIFEST_NAME)
                mi.size = len(mb)
                mi.mode = 0o644
                tf.addfile(mi, io.BytesIO(mb))
                fi = tarfile.TarInfo(name="bin/llama-bench")
                payload = b"tampered-bytes"
                fi.size = len(payload)
                fi.mode = 0o755
                tf.addfile(fi, io.BytesIO(payload))
            with self.assertRaises(SystemExit) as ctx:
                cpb.unpack_bundle(bundle_path=tampered, dest_dir=root / "dest")
            self.assertIn("sha256 mismatch", str(ctx.exception))

    def test_unpack_blocks_unsafe_tar_members(self) -> None:
        cases: list[tuple[str, tarfile.TarInfo, bytes]] = []

        ti_abs = tarfile.TarInfo(name="/etc/passwd")
        ti_abs.size = 4
        cases.append(("abs", ti_abs, b"evil"))

        ti_dotdot = tarfile.TarInfo(name="../escape.txt")
        ti_dotdot.size = 4
        cases.append(("dotdot", ti_dotdot, b"evil"))

        ti_nested_dotdot = tarfile.TarInfo(name="bin/../../escape.txt")
        ti_nested_dotdot.size = 4
        cases.append(("nested_dotdot", ti_nested_dotdot, b"evil"))

        ti_dev = tarfile.TarInfo(name="bin/devnull")
        ti_dev.type = tarfile.CHRTYPE
        cases.append(("chrdev", ti_dev, b""))

        ti_fifo = tarfile.TarInfo(name="bin/pipe")
        ti_fifo.type = tarfile.FIFOTYPE
        cases.append(("fifo", ti_fifo, b""))

        ti_suid = tarfile.TarInfo(name="bin/llama-bench")
        ti_suid.size = 4
        ti_suid.mode = 0o4755
        cases.append(("setuid", ti_suid, b"evil"))

        ti_sgid = tarfile.TarInfo(name="bin/llama-bench")
        ti_sgid.size = 4
        ti_sgid.mode = 0o2755
        cases.append(("setgid", ti_sgid, b"evil"))

        ti_sym_esc = tarfile.TarInfo(name="bin/evil_link")
        ti_sym_esc.type = tarfile.SYMTYPE
        ti_sym_esc.linkname = "../../outside"
        cases.append(("symlink_escape", ti_sym_esc, b""))

        ti_sym_abs = tarfile.TarInfo(name="bin/abs_link")
        ti_sym_abs.type = tarfile.SYMTYPE
        ti_sym_abs.linkname = "/etc/shadow"
        cases.append(("symlink_abs", ti_sym_abs, b""))

        ti_lnk_esc = tarfile.TarInfo(name="bin/evil_hardlink")
        ti_lnk_esc.type = tarfile.LNKTYPE
        ti_lnk_esc.linkname = "../outside"
        cases.append(("hardlink_escape", ti_lnk_esc, b""))

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for label, member, data in cases:
                with self.subTest(case=label):
                    bpath = root / f"{label}.tar.gz"
                    _make_bundle_with_member(bpath, member, data)
                    dest = root / f"dest_{label}"
                    with self.assertRaises(SystemExit) as ctx:
                        cpb.unpack_bundle(bundle_path=bpath, dest_dir=dest)
                    self.assertIn("unsafe bundle member", str(ctx.exception))
                    self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()
