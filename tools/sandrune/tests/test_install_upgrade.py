"""End-to-end installer upgrade regression using only inert local archives."""

from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

INSTALL_SH = Path(__file__).resolve().parents[1] / "packaging" / "install.sh"


def _make_stub(bindir: Path, name: str, body: str) -> None:
    path = bindir / name
    path.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@unittest.skipUnless(os.name == "posix", "POSIX installer")
class TestInstallUpgrade(unittest.TestCase):
    def test_install_sh_second_version_switches_current_and_launcher(self) -> None:
        # Run the real installer twice with a harmless, checksummed local archive.
        # The curl stub only copies the named fixture; no network or actual installation.
        import hashlib
        import io
        import tarfile

        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            root = Path(td).resolve()
            stub_dir = root / "stubs"
            stub_dir.mkdir()
            _make_stub(stub_dir, "uname", 'case "$1" in -s) echo Linux;; -m) echo x86_64;; *) exit 1;; esac')
            home = root / "home"
            home.mkdir()
            env = {"HOME": str(home), "PATH": f"{stub_dir}:/usr/bin:/bin"}
            prefix = root / "opt"
            bindir = root / "bin"
            env.update(SANDRUNES_PREFIX=str(prefix), SANDRUNES_BIN_DIR_INSTALL=str(bindir))
            _make_stub(stub_dir, "curl", '''
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) cp "$FIXTURE_ARCHIVE" "$2"; exit $? ;;
    *) shift ;;
  esac
done
exit 1
''')
            for tag in ("v0.10.3", "v0.10.4"):
                archive = root / f"{tag}.tar.gz"
                top = f"sandrunes-{tag}-linux-x86_64-cpu"
                with tarfile.open(archive, "w:gz") as tar:
                    for name, payload in (
                        ("bin/llama-cli", b"#!/bin/sh\nexit 0\n"),
                        ("bin/llama-server", b"#!/bin/sh\nexit 0\n"),
                        ("tools/sandrune/sandrune", f"print({tag!r})\n".encode()),
                    ):
                        item = tarfile.TarInfo(f"{top}/{name}")
                        item.size = len(payload)
                        item.mode = 0o755
                        tar.addfile(item, io.BytesIO(payload))
                env["FIXTURE_ARCHIVE"] = str(archive)
                digest = hashlib.sha256(archive.read_bytes()).hexdigest()
                result = subprocess.run(
                    ["sh", str(INSTALL_SH), "--version", tag, "--backend", "cpu", "--sha256", digest],
                    env=env, capture_output=True, text=True, timeout=25,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual((prefix / "current").resolve(), prefix / "versions" / tag)
                launched = subprocess.run(
                    [str(bindir / "sandrunes")], env=env, capture_output=True, text=True, timeout=10,
                )
                self.assertEqual((launched.returncode, launched.stdout.strip()), (0, tag))


if __name__ == "__main__":
    unittest.main()
