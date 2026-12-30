#!/usr/bin/env python3
"""Pure-stdlib packer/unpacker for prebuilt CUDA benchmark bundles.

Packages llama-bench (plus optional test binaries and shared libraries) with a
SHA-256 manifest.json, and validates every tar member before extraction.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import os
import pathlib
import posixpath
import stat
import tarfile
import tempfile
from typing import Any

MANIFEST_NAME = "manifest.json"
SCHEMA_VERSION = "sandrune.cuda_prebuild_bundle.v1"
REQUIRED_BINS = ("bin/llama-bench",)
OPTIONAL_BINS = ("bin/test-backend-ops", "bin/test-fitq2-conformance")
LIB_GLOBS = (
    "lib*/libggml*.so*",
    "lib*/libllama*.so*",
    "bin/libggml*.so*",
    "bin/libllama*.so*",
)


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _validate_rel_member_path(name: str) -> str:
    if not name or "\x00" in name:
        raise ValueError(f"invalid empty or NUL tar member path: {name!r}")
    if name.startswith("/") or name.startswith("\\"):
        raise ValueError(f"absolute tar member path rejected: {name!r}")
    if "\\" in name:
        raise ValueError(f"backslash in tar member path rejected: {name!r}")
    norm = posixpath.normpath(name)
    if norm in ("", "."):
        raise ValueError(f"degenerate tar member path rejected: {name!r}")
    if norm.startswith("/") or norm == ".." or norm.startswith("../"):
        raise ValueError(f"path traversal tar member rejected: {name!r}")
    parts = norm.split("/")
    if ".." in parts:
        raise ValueError(f"path traversal tar member rejected: {name!r}")
    return norm


def _validate_link_target(member_rel: str, linkname: str, *, kind: str) -> None:
    if not linkname or "\x00" in linkname:
        raise ValueError(f"empty or NUL {kind} target rejected for {member_rel!r}")
    if linkname.startswith("/") or linkname.startswith("\\") or "\\" in linkname:
        raise ValueError(f"absolute or backslash {kind} target rejected: {member_rel!r} -> {linkname!r}")
    if kind == "hardlink":
        resolved = posixpath.normpath(linkname)
    else:
        parent = posixpath.dirname(member_rel)
        resolved = posixpath.normpath(posixpath.join(parent, linkname)) if parent else posixpath.normpath(linkname)
    if resolved in ("", ".") or resolved.startswith("/") or resolved == ".." or resolved.startswith("../"):
        raise ValueError(f"escaping {kind} target rejected: {member_rel!r} -> {linkname!r}")


def validate_tar_member(member: tarfile.TarInfo) -> str:
    """Validate a tar member is safe to extract; returns normalized relative path."""
    norm = _validate_rel_member_path(member.name)
    if member.ischr() or member.isblk() or member.isfifo():
        raise ValueError(f"special/device tar member rejected: {norm!r}")
    if member.mode & (stat.S_ISUID | stat.S_ISGID):
        raise ValueError(f"setuid/setgid bit rejected on tar member: {norm!r} (mode={oct(member.mode)})")
    if member.issym():
        _validate_link_target(norm, member.linkname, kind="symlink")
    elif member.islnk():
        _validate_link_target(norm, member.linkname, kind="hardlink")
    elif not (member.isfile() or member.isdir()):
        raise ValueError(f"unsupported tar member type rejected: {norm!r}")
    return norm


def _collect_build_artifacts(build_dir: pathlib.Path) -> list[tuple[str, pathlib.Path]]:
    """Collect required/optional binaries and shared libraries from build_dir."""
    if not build_dir.is_dir():
        raise SystemExit(f"ERROR: build directory does not exist: {build_dir}")
    resolved_root = build_dir.resolve()
    items: dict[str, pathlib.Path] = {}

    for rel in REQUIRED_BINS:
        cand = build_dir / rel
        if not cand.exists() and not cand.is_symlink():
            raise SystemExit(f"ERROR: required binary missing from build dir: {cand}")
        items[rel] = cand

    for rel in OPTIONAL_BINS:
        cand = build_dir / rel
        if cand.exists() or cand.is_symlink():
            items[rel] = cand

    for pattern in LIB_GLOBS:
        for cand in sorted(build_dir.glob(pattern)):
            if not (cand.is_file() or cand.is_symlink()):
                continue
            rel = str(cand.relative_to(build_dir)).replace(os.sep, "/")
            if rel not in items:
                items[rel] = cand

    for rel, cand in sorted(items.items()):
        _validate_rel_member_path(rel)
        if cand.is_symlink():
            target = os.readlink(cand)
            _validate_link_target(rel, target, kind="symlink")
        else:
            if not cand.resolve().is_relative_to(resolved_root):
                raise SystemExit(f"ERROR: artifact escapes build directory: {cand}")
    return sorted(items.items())


def pack_bundle(
    *,
    arm: str,
    commit: str,
    build_dir: pathlib.Path,
    cuda_archs: str,
    out_path: pathlib.Path,
) -> dict[str, Any]:
    if not arm.strip():
        raise SystemExit("ERROR: --arm must be non-empty")
    if not commit.strip():
        raise SystemExit("ERROR: --commit must be non-empty")
    if not cuda_archs.strip():
        raise SystemExit("ERROR: --cuda-archs must be non-empty")

    artifacts = _collect_build_artifacts(build_dir)
    files_manifest: list[dict[str, Any]] = []
    for rel, src in artifacts:
        if src.is_symlink():
            files_manifest.append({
                "path": rel,
                "type": "symlink",
                "linkname": os.readlink(src),
            })
        else:
            st = src.stat()
            files_manifest.append({
                "path": rel,
                "type": "file",
                "size": st.st_size,
                "sha256": _sha256_file(src),
                "mode": stat.S_IMODE(st.st_mode) & ~(stat.S_ISUID | stat.S_ISGID),
            })

    manifest: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "arm": arm.strip(),
        "commit": commit.strip(),
        "cuda_archs": cuda_archs.strip(),
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": files_manifest,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".cuda_bundle_", suffix=".tar.gz", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = pathlib.Path(tmp_name)
    try:
        with tarfile.open(tmp_path, mode="w:gz") as tf:
            m_info = tarfile.TarInfo(name=MANIFEST_NAME)
            m_info.size = len(manifest_bytes)
            m_info.mode = 0o644
            tf.addfile(m_info, io.BytesIO(manifest_bytes))

            for rel, src in artifacts:
                if src.is_symlink():
                    l_info = tarfile.TarInfo(name=rel)
                    l_info.type = tarfile.SYMTYPE
                    l_info.linkname = os.readlink(src)
                    l_info.mode = 0o777
                    tf.addfile(l_info)
                else:
                    st = src.stat()
                    f_info = tarfile.TarInfo(name=rel)
                    f_info.size = st.st_size
                    f_info.mode = stat.S_IMODE(st.st_mode) & ~(stat.S_ISUID | stat.S_ISGID)
                    with src.open("rb") as fh:
                        tf.addfile(f_info, fh)
        os.replace(tmp_path, out_path)
    except Exception:  # noqa: cleanup-then-reraise
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return manifest


def _commit_matches(actual: str, expected: str) -> bool:
    if actual == expected:
        return True
    return len(expected) >= 7 and actual.startswith(expected)


def unpack_bundle(
    *,
    bundle_path: pathlib.Path,
    dest_dir: pathlib.Path,
    expect_commit: str | None = None,
    expect_arm: str | None = None,
) -> dict[str, Any]:
    if not bundle_path.is_file():
        raise SystemExit(f"ERROR: bundle file not found: {bundle_path}")

    try:
        tf = tarfile.open(bundle_path, mode="r:*")
    except (OSError, tarfile.TarError) as exc:
        raise SystemExit(f"ERROR: failed to open bundle {bundle_path}: {exc}") from exc

    with tf:
        members = tf.getmembers()
        validated: list[tuple[tarfile.TarInfo, str]] = []
        manifest_member: tarfile.TarInfo | None = None
        for member in members:
            try:
                norm = validate_tar_member(member)
            except ValueError as exc:
                raise SystemExit(f"ERROR: unsafe bundle member: {exc}") from exc
            if norm == MANIFEST_NAME:
                if not member.isfile():
                    raise SystemExit("ERROR: manifest.json must be a regular file")
                manifest_member = member
            validated.append((member, norm))

        if manifest_member is None:
            raise SystemExit("ERROR: bundle is missing manifest.json")
        m_fh = tf.extractfile(manifest_member)
        if m_fh is None:
            raise SystemExit("ERROR: could not read manifest.json from bundle")
        try:
            manifest = json.loads(m_fh.read().decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise SystemExit(f"ERROR: invalid manifest.json: {exc}") from exc
        if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA_VERSION:
            raise SystemExit(f"ERROR: unsupported manifest schema: {manifest.get('schema') if isinstance(manifest, dict) else type(manifest).__name__}")

        if expect_commit and not _commit_matches(str(manifest.get("commit", "")), expect_commit):
            raise SystemExit(
                f"ERROR: bundle commit mismatch: got {manifest.get('commit')!r}, expected {expect_commit!r}"
            )
        if expect_arm and str(manifest.get("arm", "")) != expect_arm:
            raise SystemExit(
                f"ERROR: bundle arm mismatch: got {manifest.get('arm')!r}, expected {expect_arm!r}"
            )

        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_root = dest_dir.resolve()
        for member, norm in validated:
            out_file = (dest_root / norm).resolve(strict=False)
            if not out_file.is_relative_to(dest_root):
                raise SystemExit(f"ERROR: extracted path escapes destination: {norm!r}")
            if member.isdir():
                out_file.mkdir(parents=True, exist_ok=True)
                continue
            out_file.parent.mkdir(parents=True, exist_ok=True)
            if member.issym():
                if out_file.exists() or out_file.is_symlink():
                    out_file.unlink()
                os.symlink(member.linkname, out_file)
            elif member.islnk():
                link_src = (dest_root / posixpath.normpath(member.linkname)).resolve(strict=False)
                if not link_src.is_relative_to(dest_root) or not link_src.exists():
                    raise SystemExit(f"ERROR: hardlink target missing or escapes destination: {norm!r} -> {member.linkname!r}")
                if out_file.exists() or out_file.is_symlink():
                    out_file.unlink()
                os.link(link_src, out_file)
            elif member.isfile():
                src_fh = tf.extractfile(member)
                if src_fh is None:
                    raise SystemExit(f"ERROR: failed to read member stream: {norm!r}")
                with out_file.open("wb") as dst_fh:
                    while True:
                        buf = src_fh.read(1024 * 1024)
                        if not buf:
                            break
                        dst_fh.write(buf)
                os.chmod(out_file, stat.S_IMODE(member.mode) & ~(stat.S_ISUID | stat.S_ISGID))

        files_entries = manifest.get("files")
        if not isinstance(files_entries, list):
            raise SystemExit("ERROR: manifest.json 'files' must be a list")
        for entry in files_entries:
            if not isinstance(entry, dict) or "path" not in entry:
                raise SystemExit("ERROR: invalid manifest file entry")
            try:
                rel = _validate_rel_member_path(str(entry["path"]))
            except ValueError as exc:
                raise SystemExit(f"ERROR: unsafe manifest path: {exc}") from exc
            target = dest_root / rel
            etype = entry.get("type", "file")
            if etype == "symlink":
                if not target.is_symlink():
                    raise SystemExit(f"ERROR: expected symlink missing after extract: {rel}")
                actual_link = os.readlink(target)
                if actual_link != entry.get("linkname"):
                    raise SystemExit(f"ERROR: symlink target mismatch for {rel}")
            else:
                if not target.is_file() or target.is_symlink():
                    raise SystemExit(f"ERROR: expected regular file missing after extract: {rel}")
                actual_size = target.stat().st_size
                if actual_size != int(entry.get("size", -1)):
                    raise SystemExit(
                        f"ERROR: size mismatch for {rel}: got {actual_size}, expected {entry.get('size')}"
                    )
                actual_sha = _sha256_file(target)
                if actual_sha != entry.get("sha256"):
                    raise SystemExit(
                        f"ERROR: sha256 mismatch for {rel}: got {actual_sha}, expected {entry.get('sha256')}"
                    )
    return manifest


def cmd_pack(args: argparse.Namespace) -> int:
    manifest = pack_bundle(
        arm=args.arm,
        commit=args.commit,
        build_dir=pathlib.Path(args.build_dir),
        cuda_archs=args.cuda_archs,
        out_path=pathlib.Path(args.out),
    )
    print(json.dumps({"ok": True, "out": str(args.out), "file_count": len(manifest["files"]), "commit": manifest["commit"], "arm": manifest["arm"]}, indent=2))
    return 0


def cmd_unpack(args: argparse.Namespace) -> int:
    manifest = unpack_bundle(
        bundle_path=pathlib.Path(args.bundle),
        dest_dir=pathlib.Path(args.dest),
        expect_commit=args.expect_commit,
        expect_arm=args.expect_arm,
    )
    print(json.dumps({"ok": True, "dest": str(args.dest), "file_count": len(manifest["files"]), "commit": manifest["commit"], "arm": manifest["arm"]}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack or safely unpack prebuilt CUDA benchmark bundles")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Package CUDA benchmark binaries and libs with SHA-256 manifest")
    p_pack.add_argument("--arm", required=True, help="Experiment arm label (e.g. main, candidate)")
    p_pack.add_argument("--commit", required=True, help="Git commit SHA used to build the bundle")
    p_pack.add_argument("--build-dir", required=True, help="CMake build directory containing bin/llama-bench")
    p_pack.add_argument("--cuda-archs", required=True, help="CUDA arch list (e.g. 75;86;89)")
    p_pack.add_argument("--out", required=True, help="Output .tar.gz bundle path")
    p_pack.set_defaults(func=cmd_pack)

    p_unpack = sub.add_parser("unpack", help="Safely validate and unpack a CUDA benchmark bundle")
    p_unpack.add_argument("--bundle", required=True, help="Path to input .tar.gz bundle")
    p_unpack.add_argument("--dest", required=True, help="Destination extraction directory")
    p_unpack.add_argument("--expect-commit", help="Fail unless manifest commit matches (exact or >=7-char prefix)")
    p_unpack.add_argument("--expect-arm", help="Fail unless manifest arm matches exactly")
    p_unpack.set_defaults(func=cmd_unpack)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
