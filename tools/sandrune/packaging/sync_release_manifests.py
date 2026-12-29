#!/usr/bin/env python3
"""Deterministically sync SandRunes release version and SHA-256 digests into packaging manifests.

Pure-stdlib CLI that reads a unified ``SHA256SUMS.txt`` and updates:
  - ``packaging/homebrew/sandrunes.rb``
  - ``tools/sandrune/packaging/sandrunes.rb``
  - ``tools/sandrune/packaging/sandrunes.scoop.json``
  - ``tools/sandrune/packaging/sandrunes.winget.yaml``
  - ``tools/sandrune/omarchy/PKGBUILD``

By default this runs in dry-run mode (no checkout mutations). Pass ``--write`` to
update the repository manifests atomically, and/or ``--homebrew-tap-out PATH``
to emit the updated Homebrew tap formula without mutating the repo checkout.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]

_TAG_RE = re.compile(r"^v([0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9.]+)?)$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

HOMEBREW_TARGETS: tuple[str, ...] = (
    "macos-arm64-metal.tar.gz",
    "linux-arm64-vulkan.tar.gz",
    "linux-x86_64-vulkan.tar.gz",
)
WINDOWS_X64_TARGET = "windows-x64-vulkan.zip"


def validate_tag(tag: str) -> str:
    """Validate release tag format ``vX.Y.Z[-prerelease]`` and return version without leading ``v``."""
    match = _TAG_RE.match(tag.strip())
    if not match:
        raise ValueError(f"invalid release tag {tag!r}; expected vX.Y.Z or vX.Y.Z-prerelease")
    return match.group(1)


def parse_sha256sums(path: Path) -> dict[str, str]:
    """Parse ``SHA256SUMS.txt`` into ``{basename: lowercase_sha256}``."""
    if not path.is_file():
        raise FileNotFoundError(f"SHA256SUMS file not found: {path}")
    checksums: dict[str, str] = {}
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"{path}:{lineno}: malformed SHA256SUMS line: {raw_line!r}")
        digest, fname = parts[0].lower(), parts[1].strip()
        if fname.startswith("*"):
            fname = fname[1:]
        if not _SHA256_RE.match(digest):
            raise ValueError(f"{path}:{lineno}: invalid SHA-256 digest: {parts[0]!r}")
        checksums[os.path.basename(fname)] = digest
    if not checksums:
        raise ValueError(f"{path}: no checksum entries found")
    return checksums


def _archive_sha(checksums: dict[str, str], tag: str, suffix: str) -> str:
    name = f"sandrunes-{tag}-{suffix}"
    digest = checksums.get(name)
    if not digest:
        raise KeyError(f"missing checksum for {name} in SHA256SUMS.txt")
    return digest


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def render_homebrew_formula(text: str, tag: str, version: str, checksums: dict[str, str]) -> str:
    """Return updated Homebrew formula text with new version and per-archive SHA-256 values."""
    out = re.sub(
        r"(# Checksums verified against SHA256SUMS\.txt from the )v[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9.]+)?( GitHub Release\.)",
        rf"\g<1>{tag}\g<2>",
        text,
        count=1,
    )
    out, ver_count = re.subn(
        r'^(\s*version\s+)"[^"]+"',
        rf'\g<1>"{version}"',
        out,
        count=1,
        flags=re.M,
    )
    if ver_count != 1:
        raise ValueError("Homebrew formula missing version \"...\" line")

    for suffix in HOMEBREW_TARGETS:
        digest = _archive_sha(checksums, tag, suffix)
        pat = re.compile(
            rf'(url\s+"[^"]*{re.escape(suffix)}"\n\s*sha256\s+")[0-9a-fA-F]{{64}}(")',
            re.M,
        )
        out, count = pat.subn(rf"\g<1>{digest}\g<2>", out, count=1)
        if count != 1:
            raise ValueError(f"Homebrew formula missing url+sha256 block for {suffix}")
    return out


def render_scoop_manifest(text: str, tag: str, version: str, checksums: dict[str, str]) -> str:
    """Return updated Scoop JSON manifest with version, URL, extract_dir, and pinned SHA-256."""
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Scoop manifest root must be a JSON object")
    digest = _archive_sha(checksums, tag, WINDOWS_X64_TARGET)
    data["version"] = version
    arch = data.setdefault("architecture", {})
    if not isinstance(arch, dict) or not isinstance(arch.get("64bit"), dict):
        raise ValueError("Scoop manifest missing architecture.64bit object")
    bit64 = arch["64bit"]
    bit64["url"] = f"https://github.com/KyaniteLabs/SandRunes/releases/download/{tag}/sandrunes-{tag}-{WINDOWS_X64_TARGET}"
    bit64["extract_dir"] = f"sandrunes-{tag}-windows-x64-vulkan"
    bit64["hash"] = digest
    return json.dumps(data, indent=2) + "\n"


def render_winget_manifest(text: str, tag: str, version: str, checksums: dict[str, str]) -> str:
    """Return updated WinGet YAML manifest with version, paths, URL, and uppercase SHA-256."""
    digest_upper = _archive_sha(checksums, tag, WINDOWS_X64_TARGET).upper()
    out, pv_count = re.subn(
        r"^(PackageVersion:\s*)\S+",
        rf"\g<1>{version}",
        text,
        count=1,
        flags=re.M,
    )
    if pv_count != 1:
        raise ValueError("WinGet manifest missing PackageVersion line")

    out, rel_count = re.subn(
        r"(RelativeFilePath:\s*)sandrunes-v[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9.]+)?(-windows-x64-vulkan\\)",
        rf"\g<1>sandrunes-{tag}\g<2>",
        out,
    )
    if rel_count < 1:
        raise ValueError("WinGet manifest missing RelativeFilePath entries for windows-x64-vulkan")

    out, url_count = re.subn(
        r"^(\s*InstallerUrl:\s*)https://github\.com/KyaniteLabs/SandRunes/releases/download/[^\s]+",
        rf"\g<1>https://github.com/KyaniteLabs/SandRunes/releases/download/{tag}/sandrunes-{tag}-{WINDOWS_X64_TARGET}",
        out,
        count=1,
        flags=re.M,
    )
    if url_count != 1:
        raise ValueError("WinGet manifest missing InstallerUrl line")

    out, sha_count = re.subn(
        r"^(\s*InstallerSha256:\s*)[0-9a-fA-F]{64}",
        rf"\g<1>{digest_upper}",
        out,
        count=1,
        flags=re.M,
    )
    if sha_count != 1:
        raise ValueError("WinGet manifest missing InstallerSha256 line")
    return out


def render_pkgbuild(text: str, version: str) -> str:
    """Return updated Arch/Omarchy PKGBUILD base version while keeping git pkgver structure."""
    out, top_count = re.subn(
        r"^(pkgver=)[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9.]+)?(\.r[0-9]+\.g[0-9a-fA-F]+)?$",
        lambda m: f"{m.group(1)}{version}{m.group(2) or ''}",
        text,
        count=1,
        flags=re.M,
    )
    if top_count != 1:
        raise ValueError("PKGBUILD missing pkgver=... line")

    out, fallback_count = re.subn(
        r"(printf ')[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9.]+)?(\.r%s\.g%s\\n')",
        rf"\g<1>{version}\g<2>",
        out,
        count=1,
    )
    if fallback_count != 1:
        raise ValueError("PKGBUILD missing pkgver() fallback printf line")
    return out


def sync_manifests(
    *,
    tag: str,
    sha256sums_path: Path,
    repo_root: Path = DEFAULT_REPO_ROOT,
    write: bool = False,
    homebrew_tap_out: Path | None = None,
) -> dict[str, object]:
    """Compute (and optionally write) updated release manifest files."""
    version = validate_tag(tag)
    checksums = parse_sha256sums(sha256sums_path)

    primary_hb = repo_root / "packaging/homebrew/sandrunes.rb"
    if not primary_hb.is_file():
        raise FileNotFoundError(f"missing Homebrew formula: {primary_hb}")
    hb_rendered = render_homebrew_formula(primary_hb.read_text(encoding="utf-8"), tag, version, checksums)

    if homebrew_tap_out is not None:
        _atomic_write(homebrew_tap_out, hb_rendered)

    results: list[dict[str, object]] = []
    if write or homebrew_tap_out is None:
        targets: list[tuple[Path, str]] = [
            (primary_hb, hb_rendered),
            (
                repo_root / "tools/sandrune/packaging/sandrunes.rb",
                render_homebrew_formula(
                    (repo_root / "tools/sandrune/packaging/sandrunes.rb").read_text(encoding="utf-8"),
                    tag,
                    version,
                    checksums,
                ),
            ),
            (
                repo_root / "tools/sandrune/packaging/sandrunes.scoop.json",
                render_scoop_manifest(
                    (repo_root / "tools/sandrune/packaging/sandrunes.scoop.json").read_text(encoding="utf-8"),
                    tag,
                    version,
                    checksums,
                ),
            ),
            (
                repo_root / "tools/sandrune/packaging/sandrunes.winget.yaml",
                render_winget_manifest(
                    (repo_root / "tools/sandrune/packaging/sandrunes.winget.yaml").read_text(encoding="utf-8"),
                    tag,
                    version,
                    checksums,
                ),
            ),
            (
                repo_root / "tools/sandrune/omarchy/PKGBUILD",
                render_pkgbuild(
                    (repo_root / "tools/sandrune/omarchy/PKGBUILD").read_text(encoding="utf-8"),
                    version,
                ),
            ),
        ]
        for path, rendered in targets:
            original = path.read_text(encoding="utf-8")
            changed = rendered != original
            if write and changed:
                _atomic_write(path, rendered)
            results.append({"path": str(path), "changed": changed, "written": bool(write and changed)})

    return {
        "tag": tag,
        "version": version,
        "write": write,
        "homebrew_tap_out": str(homebrew_tap_out) if homebrew_tap_out is not None else None,
        "manifests": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--tag", required=True, help="Release tag (e.g. v0.10.3 or v1.0.0)")
    parser.add_argument("--sha256sums", required=True, type=Path, help="Path to unified SHA256SUMS.txt")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT, help="Repository root path")
    parser.add_argument("--write", action="store_true", help="Write updated manifests back to repo checkout")
    parser.add_argument("--homebrew-tap-out", type=Path, default=None, help="Write updated Formula/sandrunes.rb here")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = parser.parse_args(argv)

    try:
        summary = sync_manifests(
            tag=args.tag,
            sha256sums_path=args.sha256sums,
            repo_root=args.repo_root,
            write=args.write,
            homebrew_tap_out=args.homebrew_tap_out,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        mode = "WROTE" if args.write else "DRY-RUN"
        print(f"sync_release_manifests ({mode}) for {summary['tag']}:")
        if summary["homebrew_tap_out"]:
            print(f"  [TAP] {summary['homebrew_tap_out']}")
        for item in summary["manifests"]:
            state = "WRITTEN" if item["written"] else ("WOULD UPDATE" if item["changed"] else "UNCHANGED")
            print(f"  [{state}] {item['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
