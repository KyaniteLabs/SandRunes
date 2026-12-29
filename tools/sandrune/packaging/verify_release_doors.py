#!/usr/bin/env python3
"""Verify published SandRunes release doors (GitHub Release, Homebrew tap, GHCR OCI, PyPI).

Pure-stdlib CLI that checks live public reachability and version/SHA parity:
  - GitHub Release ``SHA256SUMS.txt`` + referenced archive HTTP 200 (+ ``install.sh --dry-run``)
  - ``KyaniteLabs/homebrew-tap`` ``Formula/sandrunes.rb`` version and SHA-256 parity
  - Unauthenticated GHCR anonymous token + manifest pull returning HTTP 200
  - PyPI ``https://pypi.org/pypi/sandrunes/json`` version parity
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_REPO = "KyaniteLabs/SandRunes"
DEFAULT_TAP_REPO = "KyaniteLabs/homebrew-tap"
DEFAULT_OCI_REPO = "kyanitelabs/sandrunes"
DEFAULT_SITE_URL = "https://sandrunes.dev"
ALL_OCI_TARGETS: tuple[str, ...] = ("cpu", "vulkan", "cuda", "rocm")
DEFAULT_INSTALL_SH = Path(__file__).resolve().parent / "install.sh"

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_OCI_ACCEPT = (
    "application/vnd.oci.image.index.v1+json, "
    "application/vnd.oci.image.manifest.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json, "
    "application/vnd.docker.distribution.manifest.v2+json"
)


@dataclass(frozen=True)
class HttpResult:
    status: int
    body: bytes
    headers: dict[str, str]
    error: str = ""


@dataclass(frozen=True)
class DoorResult:
    door: str
    ok: bool
    status: str
    detail: str
    hint: str = ""


HttpOpener = Callable[[str, str, dict[str, str], float], HttpResult]


def default_http_open(url: str, method: str, headers: dict[str, str], timeout: float) -> HttpResult:
    """Perform one HTTP request using stdlib urllib and return status/body/headers."""
    req = urllib.request.Request(url, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read() if method != "HEAD" else b""
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return HttpResult(status=int(resp.status), body=raw, headers=hdrs)
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read() if exc.fp is not None else b""
        except OSError:
            err_body = b""
        hdrs = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
        return HttpResult(status=int(exc.code), body=err_body, headers=hdrs, error=str(exc.reason))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return HttpResult(status=0, body=b"", headers={}, error=str(exc))


def _parse_sha256sums_text(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(None, 1)
        if len(parts) != 2:
            continue
        digest, fname = parts[0].lower(), os.path.basename(parts[1].strip().lstrip("*"))
        if _SHA256_RE.match(digest) and fname:
            out[fname] = digest
    return out


def _check_archive_reachable(url: str, opener: HttpOpener, timeout: float) -> HttpResult:
    res = opener(url, "HEAD", {"User-Agent": "sandrunes-verify-release-doors/1.0"}, timeout)
    if res.status in (403, 405):
        return opener(
            url,
            "GET",
            {"User-Agent": "sandrunes-verify-release-doors/1.0", "Range": "bytes=0-0"},
            timeout,
        )
    return res


def check_github_release(
    *,
    repo: str,
    tag: str,
    opener: HttpOpener = default_http_open,
    timeout: float = 20.0,
    install_sh: Path | None = None,
) -> tuple[list[DoorResult], dict[str, str]]:
    """Verify GitHub Release SHA256SUMS.txt, referenced archive URLs, and optional install.sh --dry-run."""
    results: list[DoorResult] = []
    base = f"https://github.com/{repo}/releases/download/{urllib.parse.quote(tag, safe='')}"
    sums_url = f"{base}/SHA256SUMS.txt"
    sums_res = opener(sums_url, "GET", {"User-Agent": "sandrunes-verify-release-doors/1.0"}, timeout)
    if sums_res.status != 200:
        results.append(
            DoorResult(
                door="github_release_sha256sums",
                ok=False,
                status=f"HTTP {sums_res.status}" if sums_res.status else "NETWORK_ERROR",
                detail=f"{sums_url} failed ({sums_res.error or 'unexpected status'})",
                hint=f"Ensure release {tag} is published (not draft) and SHA256SUMS.txt is attached.",
            )
        )
        return results, {}

    checksums = _parse_sha256sums_text(sums_res.body.decode("utf-8", errors="replace"))
    if not checksums:
        results.append(
            DoorResult(
                door="github_release_sha256sums",
                ok=False,
                status="EMPTY",
                detail=f"{sums_url} contained no valid SHA-256 entries",
            )
        )
        return results, {}

    results.append(
        DoorResult(
            door="github_release_sha256sums",
            ok=True,
            status="HTTP 200",
            detail=f"Parsed {len(checksums)} entries from {sums_url}",
        )
    )

    missing: list[str] = []
    for fname in sorted(checksums):
        arch_url = f"{base}/{urllib.parse.quote(fname, safe='')}"
        arch_res = _check_archive_reachable(arch_url, opener, timeout)
        if arch_res.status not in (200, 206):
            missing.append(f"{fname} (HTTP {arch_res.status or 'ERR'})")
    if missing:
        results.append(
            DoorResult(
                door="github_release_archives",
                ok=False,
                status="MISSING_ASSETS",
                detail=f"{len(missing)}/{len(checksums)} archives unreachable: {', '.join(missing[:5])}",
                hint=f"Re-upload missing assets to release {tag}.",
            )
        )
    else:
        results.append(
            DoorResult(
                door="github_release_archives",
                ok=True,
                status="HTTP 200",
                detail=f"All {len(checksums)} archives referenced in SHA256SUMS.txt are reachable",
            )
        )

    if install_sh is not None and install_sh.is_file():
        env = os.environ.copy()
        env["SANDRUNES_VERSION"] = tag
        proc = subprocess.run(
            ["sh", str(install_sh), "--dry-run"],
            capture_output=True,
            text=True,
            timeout=15,
            env=env,
        )
        if proc.returncode == 0:
            results.append(
                DoorResult(
                    door="install_sh_dry_run",
                    ok=True,
                    status="PASS",
                    detail=f"{install_sh.name} --dry-run exited 0 for {tag}",
                )
            )
        else:
            results.append(
                DoorResult(
                    door="install_sh_dry_run",
                    ok=False,
                    status=f"EXIT_{proc.returncode}",
                    detail=(proc.stderr or proc.stdout).strip()[:240],
                )
            )
    return results, checksums


def check_homebrew_tap(
    *,
    tap_repo: str,
    tag: str,
    expected_checksums: dict[str, str] | None = None,
    opener: HttpOpener = default_http_open,
    timeout: float = 20.0,
) -> DoorResult:
    """Verify Homebrew tap Formula/sandrunes.rb version and optional SHA-256 parity."""
    version = tag.lstrip("v")
    url = f"https://raw.githubusercontent.com/{tap_repo}/main/Formula/sandrunes.rb"
    res = opener(url, "GET", {"User-Agent": "sandrunes-verify-release-doors/1.0"}, timeout)
    if res.status != 200:
        return DoorResult(
            door="homebrew_tap",
            ok=False,
            status=f"HTTP {res.status}" if res.status else "NETWORK_ERROR",
            detail=f"Failed to fetch {url} ({res.error or 'unexpected status'})",
            hint=f"Publish Formula/sandrunes.rb to {tap_repo} (run sync_release_manifests.py --homebrew-tap-out).",
        )
    text = res.body.decode("utf-8", errors="replace")
    ver_match = re.search(r'^\s*version\s+"([^"]+)"', text, re.M)
    actual_ver = ver_match.group(1) if ver_match else ""
    if actual_ver != version:
        return DoorResult(
            door="homebrew_tap",
            ok=False,
            status="VERSION_MISMATCH",
            detail=f"{tap_repo} Formula/sandrunes.rb has version {actual_ver!r}, expected {version!r}",
            hint="Update Formula/sandrunes.rb from the release homebrew-tap-formula artifact.",
        )

    if expected_checksums:
        mismatches: list[str] = []
        for suffix in ("macos-arm64-metal.tar.gz", "linux-arm64-vulkan.tar.gz", "linux-x86_64-vulkan.tar.gz"):
            exp = expected_checksums.get(f"sandrunes-{tag}-{suffix}")
            if not exp:
                continue
            m = re.search(
                rf'url\s+"[^"]*{re.escape(suffix)}"\s*\n\s*sha256\s+"([0-9a-fA-F]{{64}})"',
                text,
                re.M,
            )
            if not m or m.group(1).lower() != exp.lower():
                mismatches.append(suffix)
        if mismatches:
            return DoorResult(
                door="homebrew_tap",
                ok=False,
                status="SHA_MISMATCH",
                detail=f"SHA-256 mismatch in {tap_repo} for: {', '.join(mismatches)}",
                hint="Re-sync Formula/sandrunes.rb using sync_release_manifests.py.",
            )

    return DoorResult(
        door="homebrew_tap",
        ok=True,
        status="HTTP 200",
        detail=f"{tap_repo} Formula/sandrunes.rb matches version {version}",
    )


def resolve_oci_manifest_tag(tag: str, target: str) -> str:
    """Resolve the GHCR manifest tag for a release tag and target."""
    if tag.endswith(f"-{target}"):
        return tag
    if target == "vulkan":
        return tag
    return f"{tag}-{target}"


def check_oci_anonymous(
    *,
    oci_repo: str,
    tag: str,
    target: str,
    opener: HttpOpener = default_http_open,
    timeout: float = 20.0,
) -> DoorResult:
    """Verify anonymous GHCR pull token and OCI manifest reachability (no credentials)."""
    manifest_tag = resolve_oci_manifest_tag(tag, target)
    door_name = f"oci_ghcr_{target}"
    private_hint = (
        f"GHCR package visibility may have defaulted to Private in GitHub Org settings; "
        f"change ghcr.io/{oci_repo} visibility to Public under Package settings -> Change visibility."
    )
    token_url = (
        f"https://ghcr.io/token?service=ghcr.io"
        f"&scope={urllib.parse.quote(f'repository:{oci_repo}:pull', safe=':/')}"
    )
    tok_res = opener(token_url, "GET", {"User-Agent": "sandrunes-verify-release-doors/1.0"}, timeout)
    if tok_res.status in (401, 403):
        return DoorResult(
            door=door_name,
            ok=False,
            status=f"HTTP {tok_res.status}",
            detail=f"Anonymous GHCR token request denied for {oci_repo}:{manifest_tag}",
            hint=private_hint,
        )
    if tok_res.status != 200:
        return DoorResult(
            door=door_name,
            ok=False,
            status=f"HTTP {tok_res.status}" if tok_res.status else "NETWORK_ERROR",
            detail=f"GHCR token endpoint failed ({tok_res.error or 'unexpected status'})",
        )
    try:
        token = str(json.loads(tok_res.body.decode("utf-8")).get("token") or "")
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return DoorResult(
            door=door_name,
            ok=False,
            status="INVALID_TOKEN_RESPONSE",
            detail=f"Failed to decode GHCR token JSON: {exc}",
        )
    if not token:
        return DoorResult(
            door=door_name,
            ok=False,
            status="EMPTY_TOKEN",
            detail="GHCR token response omitted 'token'",
            hint=private_hint,
        )

    manifest_url = f"https://ghcr.io/v2/{oci_repo}/manifests/{urllib.parse.quote(manifest_tag, safe='')}"
    man_res = opener(
        manifest_url,
        "GET",
        {
            "User-Agent": "sandrunes-verify-release-doors/1.0",
            "Authorization": f"Bearer {token}",
            "Accept": _OCI_ACCEPT,
        },
        timeout,
    )
    if man_res.status in (401, 403):
        return DoorResult(
            door=door_name,
            ok=False,
            status=f"HTTP {man_res.status}",
            detail=f"Anonymous GHCR manifest pull denied for {oci_repo}:{manifest_tag}",
            hint=private_hint,
        )
    if man_res.status != 200:
        return DoorResult(
            door=door_name,
            ok=False,
            status=f"HTTP {man_res.status}" if man_res.status else "NETWORK_ERROR",
            detail=f"GHCR manifest pull failed for {oci_repo}:{manifest_tag} ({man_res.error or 'unexpected status'})",
            hint=f"Verify tag {manifest_tag} was pushed to ghcr.io/{oci_repo}.",
        )
    digest = man_res.headers.get("docker-content-digest", "")
    suffix = f" ({digest})" if digest else ""
    return DoorResult(
        door=door_name,
        ok=True,
        status="HTTP 200",
        detail=f"Anonymous pull OK for ghcr.io/{oci_repo}:{manifest_tag}{suffix}",
    )


def check_pypi(
    *,
    tag: str,
    opener: HttpOpener = default_http_open,
    timeout: float = 20.0,
) -> DoorResult:
    """Verify PyPI project 'sandrunes' exposes the matching release version."""
    expected_ver = tag.lstrip("v")
    url = "https://pypi.org/pypi/sandrunes/json"
    res = opener(url, "GET", {"User-Agent": "sandrunes-verify-release-doors/1.0"}, timeout)
    if res.status == 404:
        return DoorResult(
            door="pypi",
            ok=False,
            status="HTTP 404",
            detail="PyPI project 'sandrunes' was not found (HTTP 404)",
            hint="Configure PyPI OIDC Trusted Publishing and set repository variable SANDRUNES_PYPI_ENABLED=true.",
        )
    if res.status != 200:
        return DoorResult(
            door="pypi",
            ok=False,
            status=f"HTTP {res.status}" if res.status else "NETWORK_ERROR",
            detail=f"PyPI JSON query failed ({res.error or 'unexpected status'})",
        )
    try:
        payload: dict[str, Any] = json.loads(res.body.decode("utf-8"))
        actual_ver = str((payload.get("info") or {}).get("version") or "")
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return DoorResult(
            door="pypi",
            ok=False,
            status="INVALID_JSON",
            detail=f"Failed to parse PyPI JSON: {exc}",
        )
    if actual_ver != expected_ver:
        return DoorResult(
            door="pypi",
            ok=False,
            status="VERSION_MISMATCH",
            detail=f"PyPI 'sandrunes' version is {actual_ver!r}, expected {expected_ver!r}",
            hint="Run build-and-publish-pypi for this tag.",
        )
    return DoorResult(
        door="pypi",
        ok=True,
        status="HTTP 200",
        detail=f"PyPI 'sandrunes' matches version {expected_ver}",
    )


def check_website(
    *,
    site_url: str = DEFAULT_SITE_URL,
    opener: HttpOpener = default_http_open,
    timeout: float = 20.0,
) -> DoorResult:
    """Verify the public SandRunes website returns HTTP 200."""
    res = _check_archive_reachable(site_url, opener, timeout)
    if res.status in (200, 206):
        return DoorResult(
            door="public_website",
            ok=True,
            status=f"HTTP {res.status}",
            detail=f"{site_url} reachable",
        )
    return DoorResult(
        door="public_website",
        ok=False,
        status=f"HTTP {res.status}" if res.status else "NETWORK_ERROR",
        detail=f"{site_url} failed ({res.error or 'unexpected status'})",
        hint="Check site deployment status and DNS/TLS configuration.",
    )


def check_tag_parity(
    *,
    tag: str,
    repo_root: Path | None = None,
    remote: str = "origin",
) -> DoorResult:
    """Verify local git tag commit matches the remote tag commit."""
    cwd = str(repo_root) if repo_root is not None else None
    local_proc = subprocess.run(
        ["git", "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}"],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if local_proc.returncode != 0:
        return DoorResult(
            door="git_tag_parity",
            ok=False,
            status="LOCAL_MISSING",
            detail=f"Local tag {tag} not found",
            hint=f"Run: git fetch {remote} --tags --force",
        )
    local_sha = local_proc.stdout.strip()
    remote_proc = subprocess.run(
        ["git", "ls-remote", "--tags", remote, f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}"],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=20,
    )
    if remote_proc.returncode != 0:
        return DoorResult(
            door="git_tag_parity",
            ok=False,
            status="REMOTE_ERROR",
            detail=f"git ls-remote {remote} failed: {(remote_proc.stderr or remote_proc.stdout).strip()[:200]}",
        )
    remote_sha = ""
    peeled_sha = ""
    for line in remote_proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        if parts[1] == f"refs/tags/{tag}^{{}}":
            peeled_sha = parts[0]
        elif parts[1] == f"refs/tags/{tag}":
            remote_sha = parts[0]
    expected_sha = peeled_sha or remote_sha
    if not expected_sha:
        return DoorResult(
            door="git_tag_parity",
            ok=False,
            status="REMOTE_MISSING",
            detail=f"Tag {tag} not found on {remote}",
        )
    if local_sha != expected_sha:
        return DoorResult(
            door="git_tag_parity",
            ok=False,
            status="DRIFT",
            detail=f"Local tag {tag} points to {local_sha[:10]}, {remote} points to {expected_sha[:10]}",
            hint=f"Run: git fetch {remote} --tags --force",
        )
    return DoorResult(
        door="git_tag_parity",
        ok=True,
        status="MATCH",
        detail=f"Local and {remote} tag {tag} both resolve to {local_sha[:10]}",
    )


def verify_doors(
    *,
    tag: str,
    repo: str = DEFAULT_REPO,
    tap_repo: str = DEFAULT_TAP_REPO,
    oci_repo: str = DEFAULT_OCI_REPO,
    site_url: str = DEFAULT_SITE_URL,
    require_github_release: bool = False,
    require_oci_targets: list[str] | None = None,
    require_homebrew: bool = False,
    require_pypi: bool = False,
    require_site: bool = False,
    require_tag_parity: bool = False,
    install_sh: Path | None = DEFAULT_INSTALL_SH,
    opener: HttpOpener | None = None,
    timeout: float = 20.0,
) -> list[DoorResult]:
    """Run all requested release-door checks and return structured DoorResult items."""
    http_open = opener or default_http_open
    results: list[DoorResult] = []
    checksums: dict[str, str] | None = None
    if require_github_release:
        gh_results, checksums = check_github_release(
            repo=repo,
            tag=tag,
            opener=http_open,
            timeout=timeout,
            install_sh=install_sh,
        )
        results.extend(gh_results)
    if require_homebrew:
        results.append(
            check_homebrew_tap(
                tap_repo=tap_repo,
                tag=tag,
                expected_checksums=checksums,
                opener=http_open,
                timeout=timeout,
            )
        )
    for target in require_oci_targets or []:
        results.append(
            check_oci_anonymous(
                oci_repo=oci_repo,
                tag=tag,
                target=target,
                opener=http_open,
                timeout=timeout,
            )
        )
    if require_pypi:
        results.append(check_pypi(tag=tag, opener=http_open, timeout=timeout))
    if require_site:
        results.append(check_website(site_url=site_url, opener=http_open, timeout=timeout))
    if require_tag_parity:
        results.append(check_tag_parity(tag=tag))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--tag", required=True, help="Release tag to verify (e.g. v1.0.0)")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub repository (OWNER/NAME)")
    parser.add_argument("--tap-repo", default=DEFAULT_TAP_REPO, help="Homebrew tap repository (OWNER/NAME)")
    parser.add_argument("--oci-repo", default=DEFAULT_OCI_REPO, help="GHCR repository path (owner/name)")
    parser.add_argument("--site-url", default=DEFAULT_SITE_URL, help="Public website URL")
    parser.add_argument(
        "--all-doors",
        action="store_true",
        help="Verify GitHub Release, Homebrew tap, all 4 GHCR OCI targets (cpu/vulkan/cuda/rocm), and public website",
    )
    parser.add_argument("--require-github-release", action="store_true", help="Check Release SHA256SUMS.txt + assets")
    parser.add_argument(
        "--require-oci-target",
        dest="require_oci_targets",
        action="append",
        default=[],
        help="Check anonymous GHCR pull for target (repeatable: cpu, vulkan, cuda, rocm)",
    )
    parser.add_argument("--require-homebrew", action="store_true", help="Check Homebrew tap formula version/SHA parity")
    parser.add_argument("--require-pypi", action="store_true", help="Check PyPI project version parity")
    parser.add_argument("--require-site", action="store_true", help="Check public website HTTP 200")
    parser.add_argument("--require-tag-parity", action="store_true", help="Check local git tag matches origin")
    parser.add_argument("--install-sh", type=Path, default=DEFAULT_INSTALL_SH, help="Path to install.sh for --dry-run")
    parser.add_argument("--timeout", type=float, default=20.0, help="Per-request timeout in seconds")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args(argv)

    req_gh = args.require_github_release or args.all_doors
    req_hb = args.require_homebrew or args.all_doors
    req_site = args.require_site or args.all_doors
    req_oci = list(args.require_oci_targets)
    if args.all_doors:
        for t in ALL_OCI_TARGETS:
            if t not in req_oci:
                req_oci.append(t)

    if not (req_gh or req_oci or req_hb or args.require_pypi or req_site or args.require_tag_parity):
        print("ERROR: select --all-doors or at least one --require-* check", file=sys.stderr)
        return 2

    results = verify_doors(
        tag=args.tag,
        repo=args.repo,
        tap_repo=args.tap_repo,
        oci_repo=args.oci_repo,
        site_url=args.site_url,
        require_github_release=req_gh,
        require_oci_targets=req_oci,
        require_homebrew=req_hb,
        require_pypi=args.require_pypi,
        require_site=req_site,
        require_tag_parity=args.require_tag_parity,
        install_sh=args.install_sh,
        timeout=args.timeout,
    )
    all_ok = all(r.ok for r in results)

    if args.json:
        print(json.dumps({"tag": args.tag, "ok": all_ok, "results": [asdict(r) for r in results]}, indent=2))
    else:
        for r in results:
            label = "PASS" if r.ok else "FAIL"
            print(f"[{label}] {r.door} ({r.status}): {r.detail}")
            if r.hint and not r.ok:
                print(f"       HINT: {r.hint}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
