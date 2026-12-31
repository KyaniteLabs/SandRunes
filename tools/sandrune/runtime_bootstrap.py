#!/usr/bin/env python3
"""SHA-256-pinned on-demand SandRunes runtime & CUDA/ROCm cubin bootstrapper.

Downloads verified prebuilt native binaries (including CUDA/ROCm cubins, Vulkan
shaders, Metal libraries, or portable CPU builds) from GitHub Releases into a
user-local XDG cache directory. Pure Python stdlib; zero third-party deps.
"""

from __future__ import annotations

import argparse
import ctypes.util
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from typing import Any

DEFAULT_REPO = "KyaniteLabs/SandRunes"
PACKAGE_VERSION = "v1.0.1"
VALID_BACKENDS = ("auto", "metal", "cuda", "rocm", "vulkan", "cpu")

# Verified against SHA256SUMS.txt from the public v1.0.1, v1.0.0, and v0.10.3 GitHub Releases.
PINNED_DIGESTS: dict[str, dict[str, str]] = {
    "v1.0.1": {
        "macos-arm64-metal": "6a77c93cb0695bbc0a9f1ed9beddcf140410bbf03331ba0d86e6b25909f2db38",
        "linux-x86_64-cuda": "cb10ebfcad45ec5ffea00ad93825999ec529e764a4a62971c959be90e68105f6",
        "linux-x86_64-rocm": "0c842db80401f0179d53111f9f1fe87a8e1ebe15f4bd2db0a3b432c1aa03d69d",
        "linux-x86_64-vulkan": "7f44f3134c70307da8932a872e81016e19634be57923796e9bd2273280863a8a",
        "linux-x86_64-cpu": "fffc82da4ac6bb530acd0ceca56f28ef93689630e6802dfd23ed8e3827f230aa",
        "linux-arm64-vulkan": "f49333d8ca8d6723b9f00a454a143c7fd9e22c040075d2b19a65682bd1b5cf45",
        "linux-arm64-cpu": "5c6513bbfd60e919982643300083bc4bee0f4263ce44b5fed4655b5000fbe523",
        "windows-x64-vulkan": "6dda828f3ad2d0c384cd06822148ddb0bbb5f3583849816dfd64cb4f6a4b6a9e",
        "windows-arm64-cpu": "47c16cb56bf3f48f67fa1159c01824572f9e6f5d591b527f3dc63bf9ff11afe3",
    },
    "v1.0.0": {
        "macos-arm64-metal": "9728f3bb688407250883c6d3af9ff4b2f3c70ed831dde86de2cf2d451373efe3",
        "linux-x86_64-cuda": "9d5aa6c0d03251ca50c65a0c8eefd74ff6378ea0f2e68cab8c8a16aa38db5b6f",
        "linux-x86_64-rocm": "978fd9f657f381a89ce520295b030b0fd9d6f179c7916b54059ae0aca4f5aa75",
        "linux-x86_64-vulkan": "3a82f70b25fe3b4d11dfb297a560d17fc83a8fa26fa06534acc4a6f77498d901",
        "linux-x86_64-cpu": "233c211afedc2f1836c0c520690c6186d42cbae651eca81897730237a23c8a20",
        "linux-arm64-vulkan": "40289cf8a3241d5115c4134a02696425ae6ad2e49508930f34a9d89f5d7b9d85",
        "linux-arm64-cpu": "750afe7c3456578c25ff82089c9816ae3d63f972a9d59f7b4c99fc92dd01916f",
        "windows-x64-vulkan": "be32c94ae9053b484d580654ca9cd22c10c0792e216dec78ec3faad9e9cc13da",
        "windows-arm64-cpu": "9fc62b7179cab09f8532cad9c474fb9054b613018353b11cd73e512302b7a415",
    },
    "v0.10.3": {
        "macos-arm64-metal": "cc7fc81204a3993fbcf333acfc51a15a9c71017126f309b08e00911a6a6a7e0f",
        "linux-x86_64-cuda": "5d224e1899c2b7d17f34398b9db103619bc68315e9bd7e350f674096d65cd99f",
        "linux-x86_64-rocm": "febdedc76959bd07041be7d25ebff0eccc79fbce7125f666fb648537d5fa0903",
        "linux-x86_64-vulkan": "b25ff1576739abc054e0913ba1b7e65c296032e5a26b510bed41163e389caacc",
        "linux-x86_64-cpu": "ea3bd72d3a3339dfed53f95ea56d7fba07e77f60db2051a61dd9909d75befd5e",
        "linux-arm64-vulkan": "5b5326c6511c345a6e27609f51e022e92ef490f26d5cc47fcdc516f2ee8e7d07",
        "linux-arm64-cpu": "03f7df7eaab5fbe4125d783426c6d824fbb13fcf31e4c4433eccf0c11397b9a5",
        "windows-x64-vulkan": "5f34b926225a8f0ee98e12dbbdc318f7680b2f6995d2251d4e317ab36d07db97",
        "windows-arm64-cpu": "3cabe8a9954c32c0ef00651d42016cff71e94d59cba330c1d8286dc4eca43a6b",
    },
}

SUPPORTED_TARGETS: tuple[str, ...] = tuple(sorted(PINNED_DIGESTS["v1.0.0"]))

REQUIRED_BINARIES_UNIX = ("llama-server", "llama-cli", "llama-quantize", "ggml-rpc-server")
REQUIRED_BINARIES_WIN = ("llama-server.exe", "llama-cli.exe", "llama-quantize.exe", "ggml-rpc-server.exe")

_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_VERSION_RE = re.compile(r"^v?[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z]+)*$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _default_runtime(manifests: dict[str, dict[str, str]]) -> str:
    # Release prep changes PACKAGE_VERSION before the archives exist.
    complete = [
        tag for tag, table in manifests.items()
        if re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag)
        and all(_SHA256_RE.fullmatch(table.get(target, "")) for target in SUPPORTED_TARGETS)
    ]
    if not complete:
        raise ValueError("No stable runtime has published checksums for all supported targets")
    return max(complete, key=lambda tag: tuple(map(int, tag[1:].split("."))))


DEFAULT_VERSION = _default_runtime(PINNED_DIGESTS)


def default_cache_dir() -> pathlib.Path:
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return pathlib.Path(xdg) / "sandrunes"
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA", "").strip()
        if local:
            return pathlib.Path(local) / "sandrunes"
    return pathlib.Path.home() / ".cache" / "sandrunes"


def validate_repo(repo: str) -> str:
    if not _REPO_RE.match(repo):
        raise ValueError(f"invalid repository slug: {repo!r}")
    return repo


def validate_version(version: str) -> str:
    if not _VERSION_RE.match(version):
        raise ValueError(f"invalid version tag: {version!r}")
    return version if version.startswith("v") else f"v{version}"


def validate_sha256(digest: str) -> str:
    if not _SHA256_RE.match(digest):
        raise ValueError(f"invalid SHA-256 digest (expected 64 hex chars): {digest!r}")
    return digest.lower()


def assert_https_url(url: str) -> str:
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise ValueError("control character in URL")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"refusing non-HTTPS URL: {url!r}")
    if parsed.username or parsed.password:
        raise ValueError("refusing URL with embedded credentials")
    if not parsed.netloc:
        raise ValueError(f"invalid URL host: {url!r}")
    return url


def normalize_os(system_name: str | None = None) -> str:
    raw = (system_name or platform.system()).strip().lower()
    if raw in ("linux",):
        return "linux"
    if raw in ("darwin", "macos"):
        return "macos"
    if raw in ("windows", "win32"):
        return "windows"
    raise ValueError(f"unsupported OS: {raw!r}")


def normalize_arch(machine_name: str | None = None) -> str:
    raw = (machine_name or platform.machine()).strip().lower()
    if raw in ("x86_64", "amd64", "x64"):
        return "x86_64"
    if raw in ("arm64", "aarch64"):
        return "arm64"
    raise ValueError(f"unsupported architecture: {raw!r}")


def _lib_exists(name: str, sysroot: pathlib.Path | None = None) -> bool:
    if sysroot is not None:
        return any((sysroot / sub / name).exists() for sub in ("lib", "lib64", "usr/lib", "usr/lib64", "usr/lib/x86_64-linux-gnu", "usr/lib/aarch64-linux-gnu"))
    base = name.split(".so", 1)[0]
    if base.startswith("lib"):
        base = base[3:]
    if ctypes.util.find_library(base):
        return True
    candidates = (
        f"/usr/lib/{name}",
        f"/usr/lib64/{name}",
        f"/usr/lib/x86_64-linux-gnu/{name}",
        f"/usr/lib/aarch64-linux-gnu/{name}",
        f"/opt/rocm/lib/{name}",
    )
    return any(pathlib.Path(c).exists() for c in candidates)


def detect_backend(os_name: str, arch: str, *, sysroot: pathlib.Path | None = None) -> str:
    if os_name == "macos" and arch == "arm64":
        return "metal"
    if os_name == "windows":
        return "vulkan" if arch == "x86_64" else "cpu"
    if os_name == "linux":
        if arch == "x86_64":
            has_cuda = (
                (sysroot / "dev/nvidia0").exists()
                if sysroot is not None
                else (shutil.which("nvidia-smi") is not None or _lib_exists("libcuda.so.1"))
            )
            if has_cuda:
                return "cuda"
            has_rocm = (
                ((sysroot / "dev/kfd").exists() or _lib_exists("libamdhip64.so", sysroot=sysroot))
                if sysroot is not None
                else (shutil.which("rocminfo") is not None or pathlib.Path("/dev/kfd").exists() or _lib_exists("libamdhip64.so"))
            )
            if has_rocm:
                return "rocm"
        if _lib_exists("libvulkan.so.1", sysroot=sysroot):
            return "vulkan"
        return "cpu"
    raise ValueError(f"cannot detect backend for {os_name}/{arch}")


def resolve_target(
    os_name: str | None = None,
    arch: str | None = None,
    backend: str = "auto",
    *,
    sysroot: pathlib.Path | None = None,
) -> tuple[str, str]:
    b = backend.strip().lower()
    if b not in VALID_BACKENDS:
        raise ValueError(f"invalid backend {backend!r} (expected one of {', '.join(VALID_BACKENDS)})")
    norm_os = normalize_os(os_name)
    norm_arch = normalize_arch(arch)
    chosen = detect_backend(norm_os, norm_arch, sysroot=sysroot) if b == "auto" else b

    if norm_os == "windows":
        win_arch = "x64" if norm_arch == "x86_64" else "arm64"
        target = f"windows-{win_arch}-{chosen}"
        ext = "zip"
    else:
        target = f"{norm_os}-{norm_arch}-{chosen}"
        ext = "tar.gz"

    if target not in SUPPORTED_TARGETS:
        supported = ", ".join(SUPPORTED_TARGETS)
        raise ValueError(f"unsupported target {target!r}; supported release targets: {supported}")
    return target, ext


def archive_url(repo: str, version: str, target: str, ext: str) -> str:
    safe_repo = validate_repo(repo)
    safe_ver = validate_version(version)
    filename = f"sandrunes-{safe_ver}-{target}.{ext}"
    return assert_https_url(f"https://github.com/{safe_repo}/releases/download/{safe_ver}/{filename}")


def resolve_pinned_sha256(version: str, target: str, override_sha256: str | None = None) -> tuple[str, str]:
    if override_sha256:
        return validate_sha256(override_sha256), "explicit"
    safe_ver = validate_version(version)
    table = PINNED_DIGESTS.get(safe_ver)
    if not table or target not in table:
        raise ValueError(
            f"no pinned SHA-256 digest for {safe_ver}/{target}; pass --sha256 <64-hex> explicitly"
        )
    return table[target], "pinned-manifest"


def _parse_sha256sums(text: str, filename: str) -> str:
    found: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, name = parts[0], parts[1].strip()
        if name.startswith("*"):
            name = name[1:]
        if name == filename:
            found.append(validate_sha256(digest))
    if not found:
        raise ValueError(f"missing SHA-256 entry for {filename!r} in SHA256SUMS.txt")
    if len(set(found)) != 1:
        raise ValueError(f"conflicting SHA-256 entries for {filename!r} in SHA256SUMS.txt")
    return found[0]


def fetch_release_sha256(repo: str, version: str, target: str, ext: str) -> str:
    safe_repo = validate_repo(repo)
    safe_ver = validate_version(version)
    filename = f"sandrunes-{safe_ver}-{target}.{ext}"
    sums_url = assert_https_url(f"https://github.com/{safe_repo}/releases/download/{safe_ver}/SHA256SUMS.txt")
    req = urllib.request.Request(sums_url, headers={"User-Agent": f"sandrunes-bootstrap/{safe_ver}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("SHA256SUMS.txt exceeds 1 MiB limit")
    return _parse_sha256sums(raw.decode("utf-8"), filename)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _safe_join(dest_root: pathlib.Path, rel_path: str) -> pathlib.Path:
    if "\x00" in rel_path:
        raise ValueError(f"null byte in archive member: {rel_path!r}")
    p = pathlib.PurePosixPath(rel_path.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"path traversal in archive member: {rel_path!r}")
    candidate = (dest_root / pathlib.Path(*p.parts)).resolve()
    root_resolved = dest_root.resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise ValueError(f"archive member escapes destination root: {rel_path!r}")
    return candidate


def safe_extract_tar(archive_path: pathlib.Path, dest_dir: pathlib.Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, mode="r:*") as tf:
        members = tf.getmembers()
        for m in members:
            target_path = _safe_join(dest_dir, m.name)
            if m.ischr() or m.isblk() or m.isfifo():
                raise ValueError(f"special device/fifo member rejected: {m.name!r}")
            if m.issym() or m.islnk():
                link_target = m.linkname
                if pathlib.PurePosixPath(link_target).is_absolute():
                    raise ValueError(f"absolute symlink/hardlink rejected: {m.name!r} -> {link_target!r}")
                if m.issym():
                    resolved_link = (target_path.parent / link_target).resolve()
                else:
                    resolved_link = _safe_join(dest_dir, link_target)
                if resolved_link != root_resolved and root_resolved not in resolved_link.parents:
                    raise ValueError(f"escaping symlink/hardlink rejected: {m.name!r} -> {link_target!r}")
        for m in members:
            if m.isdir():
                _safe_join(dest_dir, m.name).mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                out_path = _safe_join(dest_dir, m.name)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                if src is None:
                    raise ValueError(f"cannot read archive member: {m.name!r}")
                with src, out_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.chmod(out_path, stat.S_IMODE(m.mode) & 0o755)
            elif m.issym():
                out_path = _safe_join(dest_dir, m.name)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if out_path.exists() or out_path.is_symlink():
                    out_path.unlink()
                os.symlink(m.linkname, out_path)
            elif m.islnk():
                out_path = _safe_join(dest_dir, m.name)
                link_src = _safe_join(dest_dir, m.linkname)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if out_path.exists() or out_path.is_symlink():
                    out_path.unlink()
                os.link(link_src, out_path)


def safe_extract_zip(archive_path: pathlib.Path, dest_dir: pathlib.Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, mode="r") as zf:
        for info in zf.infolist():
            mode_type = (info.external_attr >> 16) & 0o170000
            if mode_type == stat.S_IFLNK:
                raise ValueError(f"symlink entry rejected in zip archive: {info.filename!r}")
            out_path = _safe_join(dest_dir, info.filename)
            if info.is_dir():
                out_path.mkdir(parents=True, exist_ok=True)
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, mode="r") as src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            unix_mode = (info.external_attr >> 16) & 0o755
            if unix_mode:
                os.chmod(out_path, unix_mode)


def find_bin_dir(install_root: pathlib.Path) -> pathlib.Path | None:
    direct = install_root / "bin"
    if direct.is_dir():
        return direct
    for child in sorted(install_root.iterdir()) if install_root.is_dir() else ():
        cand = child / "bin"
        if child.is_dir() and cand.is_dir():
            return cand
    return None


def verify_install_dir(install_root: pathlib.Path, *, windows: bool = False) -> dict[str, Any]:
    bin_dir = find_bin_dir(install_root)
    if bin_dir is None:
        return {"ok": False, "reason": f"no bin/ directory found under {install_root}"}
    required = REQUIRED_BINARIES_WIN if windows else REQUIRED_BINARIES_UNIX
    missing = [name for name in required if not (bin_dir / name).is_file()]
    return {
        "ok": len(missing) == 0,
        "bin_dir": str(bin_dir),
        "missing": missing,
    }


def cached_bin_dir(version: str = DEFAULT_VERSION, backend: str = "auto", cache_dir: pathlib.Path | None = None) -> pathlib.Path | None:
    try:
        safe_ver = validate_version(version)
        target, _ = resolve_target(backend=backend)
    except ValueError:
        return None
    root = (cache_dir or default_cache_dir()) / "runtime" / safe_ver / target
    if not root.is_dir():
        return None
    verdict = verify_install_dir(root, windows=target.startswith("windows-"))
    return pathlib.Path(verdict["bin_dir"]) if verdict.get("ok") else None


def download_and_install(
    *,
    repo: str = DEFAULT_REPO,
    version: str = DEFAULT_VERSION,
    backend: str = "auto",
    os_name: str | None = None,
    arch: str | None = None,
    cache_dir: pathlib.Path | None = None,
    override_sha256: str | None = None,
    dry_run: bool = False,
    sysroot: pathlib.Path | None = None,
) -> dict[str, Any]:
    safe_repo = validate_repo(repo)
    safe_ver = validate_version(version)
    target, ext = resolve_target(os_name=os_name, arch=arch, backend=backend, sysroot=sysroot)
    expected_sha: str | None
    if override_sha256 or safe_ver in PINNED_DIGESTS:
        expected_sha, sha_source = resolve_pinned_sha256(safe_ver, target, override_sha256=override_sha256)
    else:
        expected_sha, sha_source = None, "release-sha256sums"
    url = archive_url(safe_repo, safe_ver, target, ext)
    root = (cache_dir or default_cache_dir()).expanduser().resolve()
    dest = root / "runtime" / safe_ver / target

    plan: dict[str, Any] = {
        "repo": safe_repo,
        "version": safe_ver,
        "target": target,
        "url": url,
        "sha256": expected_sha,
        "sha256_source": sha_source,
        "install_dir": str(dest),
        "dry_run": dry_run,
    }

    if dry_run:
        plan["ok"] = True
        return plan

    existing = verify_install_dir(dest, windows=target.startswith("windows-"))
    if existing.get("ok"):
        plan.update({"ok": True, "cached": True, "bin_dir": existing["bin_dir"]})
        return plan

    if expected_sha is None:
        expected_sha = fetch_release_sha256(safe_repo, safe_ver, target, ext)
        plan["sha256"] = expected_sha

    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = pathlib.Path(tempfile.mkdtemp(prefix=f".sandrunes-{target}-", dir=str(dest.parent)))
    tmp_archive = stage / f"download.{ext}"
    extract_root = stage / "extracted"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": f"sandrunes-bootstrap/{safe_ver}"})
        h = hashlib.sha256()
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_archive.open("wb") as fh:
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                h.update(buf)
                fh.write(buf)
        actual_sha = h.hexdigest().lower()
        if actual_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {target}: expected {expected_sha}, got {actual_sha}")

        if ext == "zip":
            safe_extract_zip(tmp_archive, extract_root)
        else:
            safe_extract_tar(tmp_archive, extract_root)

        tmp_archive.unlink()
        # Flatten top-level archive folder when present.
        entries = list(extract_root.iterdir())
        payload_dir = entries[0] if len(entries) == 1 and entries[0].is_dir() else extract_root

        check = verify_install_dir(payload_dir, windows=target.startswith("windows-"))
        if not check.get("ok"):
            raise ValueError(f"extracted archive failed verification: {check}")

        backup: pathlib.Path | None = None
        if dest.exists():
            backup = stage / "previous"
            os.replace(dest, backup)
        try:
            os.replace(payload_dir, dest)
        except OSError:
            if backup is not None and backup.exists():
                os.replace(backup, dest)
            raise
        if backup is not None and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)

    final_check = verify_install_dir(dest, windows=target.startswith("windows-"))
    plan.update({"ok": bool(final_check.get("ok")), "cached": False, "bin_dir": final_check.get("bin_dir")})
    return plan


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="SHA-256-pinned SandRunes runtime & CUDA/ROCm bootstrapper")
    sub = ap.add_subparsers(dest="cmd")

    p_f = sub.add_parser("fetch", help="Download and verify prebuilt native runtime binaries")
    p_f.add_argument("--repo", default=DEFAULT_REPO)
    p_f.add_argument("--version", default=DEFAULT_VERSION)
    p_f.add_argument("--backend", default="auto", choices=VALID_BACKENDS)
    p_f.add_argument("--os", dest="os_name", default=None)
    p_f.add_argument("--arch", default=None)
    p_f.add_argument("--cache-dir", default=None)
    p_f.add_argument("--sha256", dest="override_sha256", default=None)
    p_f.add_argument("--dry-run", action="store_true")
    p_f.add_argument("--json", action="store_true")

    p_m = sub.add_parser("manifest", help="Print pinned release targets and SHA-256 digests")
    p_m.add_argument("--version", default=DEFAULT_VERSION)

    p_v = sub.add_parser("verify", help="Verify an installed runtime directory contains required binaries")
    p_v.add_argument("--path", required=True)
    p_v.add_argument("--windows", action="store_true")

    # Allow top-level flags without explicit subcommand for ergonomic `sandrunes-bootstrap --dry-run`.
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--version", default=DEFAULT_VERSION)
    ap.add_argument("--backend", default="auto", choices=VALID_BACKENDS)
    ap.add_argument("--os", dest="os_name", default=None)
    ap.add_argument("--arch", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--sha256", dest="override_sha256", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "manifest":
        safe_ver = validate_version(args.version)
        table = PINNED_DIGESTS.get(safe_ver, {})
        payload = {
            "version": safe_ver,
            "pinned": bool(table),
            "sha256_source": "pinned-manifest" if table else "release-sha256sums",
            "pinned_versions": sorted(PINNED_DIGESTS),
            "supported_targets": list(SUPPORTED_TARGETS),
            "targets": table,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if table else 1
    if args.cmd == "verify":
        res = verify_install_dir(pathlib.Path(args.path), windows=bool(args.windows))
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    try:
        res = download_and_install(
            repo=args.repo,
            version=args.version,
            backend=args.backend,
            os_name=args.os_name,
            arch=args.arch,
            cache_dir=pathlib.Path(args.cache_dir) if args.cache_dir else None,
            override_sha256=args.override_sha256,
            dry_run=bool(args.dry_run),
        )
    except (OSError, ValueError, urllib.error.URLError, tarfile.TarError, zipfile.BadZipFile) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        mode = "DRY-RUN" if res.get("dry_run") else ("CACHED" if res.get("cached") else "INSTALLED")
        print(f"{mode} {res['target']} ({res['version']}) -> {res['install_dir']}")
        print(f"  url    : {res['url']}")
        print(f"  sha256 : {res['sha256']} ({res['sha256_source']})")
        if res.get("bin_dir"):
            print(f"  bin    : {res['bin_dir']}")
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
