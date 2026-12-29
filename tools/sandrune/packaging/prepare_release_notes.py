#!/usr/bin/env python3
"""Render GitHub Release notes with absolute blob URLs and zero broken relative links.

Usage:
  python3 tools/sandrune/packaging/prepare_release_notes.py --tag v1.0.1 --out /tmp/notes.md
  python3 tools/sandrune/packaging/prepare_release_notes.py --tag v1.0.1 --check
"""

from __future__ import annotations

import argparse
import posixpath
import re
import sys
from pathlib import Path

_LINK_RE = re.compile(r"(!?\[[^\]]+\])\(([^)\s]+)\)")
_TAG_RE = re.compile(r"^v[0-9]+\.[0-9]+\.[0-9]+(-[A-Za-z0-9.]+)?$")
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


def rewrite_relative_links(
    markdown: str,
    *,
    repo: str,
    tag: str,
    source_rel_dir: str,
    repo_root: Path | None = None,
) -> tuple[str, int, list[str]]:
    """Rewrite relative Markdown links to absolute GitHub blob URLs.

    Returns (rewritten_markdown, rewritten_count, missing_local_targets).
    """
    if not _REPO_RE.match(repo):
        raise ValueError(f"Invalid GitHub repository slug: {repo!r}")
    if not _TAG_RE.match(tag):
        raise ValueError(f"Invalid release tag: {tag!r}")

    rewritten = 0
    missing: list[str] = []
    norm_dir = posixpath.normpath(source_rel_dir.strip("/")) if source_rel_dir.strip("/") else ""

    def _replace(match: re.Match[str]) -> str:
        nonlocal rewritten
        prefix, raw_target = match.group(1), match.group(2)
        if raw_target.startswith(("http://", "https://", "mailto:", "#")):
            return match.group(0)

        path_part, sep, fragment = raw_target.partition("#")
        joined = posixpath.normpath(posixpath.join(norm_dir, path_part)) if norm_dir else posixpath.normpath(path_part)
        if joined.startswith("..") or joined == ".":
            missing.append(f"escapes repo root: {raw_target}")
            return match.group(0)

        if repo_root is not None:
            resolved = (repo_root / joined).resolve()
            try:
                resolved.relative_to(repo_root.resolve())
            except ValueError:
                missing.append(f"escapes repo root: {raw_target}")
                return match.group(0)
            if not resolved.exists():
                missing.append(f"missing local target for {raw_target} -> {joined}")

        url = f"https://github.com/{repo}/blob/{tag}/{joined}"
        if sep:
            url = f"{url}#{fragment}"
        rewritten += 1
        return f"{prefix}({url})"

    rendered = _LINK_RE.sub(_replace, markdown)

    for match in _LINK_RE.finditer(rendered):
        target = match.group(2)
        if not target.startswith(("http://", "https://", "mailto:", "#")):
            missing.append(f"unresolved relative link after rewrite: {target}")

    return rendered, rewritten, missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare GitHub Release notes with absolute tag URLs.")
    parser.add_argument("--tag", required=True, help="Release tag (e.g. v1.0.1)")
    parser.add_argument("--repo", default="KyaniteLabs/SandRunes", help="GitHub OWNER/REPO")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3], help="Repository root")
    parser.add_argument("--notes", type=Path, default=None, help="Source notes file (default: docs/sandrune/RELEASE-NOTES.md)")
    parser.add_argument("--out", type=Path, default=None, help="Write rendered release notes to this path")
    parser.add_argument("--check", action="store_true", help="Verify all links rewrite cleanly and targets exist")
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    notes_path = (args.notes if args.notes is not None else repo_root / "docs/sandrune/RELEASE-NOTES.md").resolve()
    if not notes_path.is_file():
        print(f"ERROR: release notes file not found: {notes_path}", file=sys.stderr)
        return 1

    try:
        rel_dir = notes_path.parent.relative_to(repo_root).as_posix()
    except ValueError:
        rel_dir = "docs/sandrune"

    markdown = notes_path.read_text(encoding="utf-8")
    rendered, count, missing = rewrite_relative_links(
        markdown,
        repo=args.repo,
        tag=args.tag,
        source_rel_dir=rel_dir,
        repo_root=repo_root,
    )
    if missing:
        for err in missing:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")

    print(f"[PASS] prepare_release_notes: tag={args.tag} rewritten={count} unresolved=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
