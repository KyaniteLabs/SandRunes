#!/usr/bin/env python3
"""Unit tests for v1 launch gates: aliases, manifest sync, release doors, bot PR check, CITATION.cff."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

REPO_ROOT = _ts.SANDRUNE_DIR.parents[1]
sys.path.insert(0, str(_ts.SANDRUNE_DIR))
sys.path.insert(0, str(_ts.SANDRUNE_DIR / "packaging"))

import check_public_text as cpt  # noqa: E402
import hub_cli  # noqa: E402
import sync_release_manifests as srm  # noqa: E402
import verify_release_doors as vrd  # noqa: E402


EXPECTED_13_ALIASES = (
    "qwen3:4b",
    "qwen3.5:4b",
    "qwen3.5:9b",
    "lfm3:1.7b",
    "dory2:4b",
    "bonsai:27b",
    "gemma4:e4b",
    "inkling2:mini",
    "minicpm5:15b",
    "cascade3:30b",
    "qwen4:35b",
    "muse1.5:30b",
    "qwen3.8:27b",
)


class ModelAliasesTests(unittest.TestCase):
    def test_all_13_website_and_readme_aliases_resolve(self):
        for alias in EXPECTED_13_ALIASES:
            with self.subTest(alias=alias):
                resolved = hub_cli.resolve_remote_model_spec(alias)
                self.assertEqual(resolved["kind"], "hf")
                self.assertEqual(resolved["alias"], alias)
                self.assertIn("/", resolved["hf_spec"])
                self.assertIn(":", resolved["hf_spec"])
                self.assertTrue(resolved["note"])

    def test_six_added_aliases_exact_targets(self):
        expected = {
            "lfm3:1.7b": "LiquidAI/LFM3-1.7B-GGUF:Q4_K_M",
            "dory2:4b": "Xylolabs/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF:Q4_K_M",
            "inkling2:mini": "unsloth/Inkling-2-Mini-GGUF:UD-Q2_K_XL",
            "cascade3:30b": "bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF:IQ2_XS",
            "muse1.5:30b": "unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q4_K_XL",
            "qwen3.8:27b": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL",
            "minicpm5:15b": "openbmb/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M",
            "lfm2.5:1.2b": "LiquidAI/LFM2.5-1.2B-Instruct-GGUF:Q8_0",
            "bonsai:27b": "prism-ml/Bonsai-27B-gguf:Q1_0",
        }
        for alias, hf_spec in expected.items():
            self.assertEqual(hub_cli.resolve_remote_model_spec(alias)["hf_spec"], hf_spec)


class SyncReleaseManifestsTests(unittest.TestCase):
    def _stage_repo(self, tmp: Path) -> None:
        for rel in (
            "packaging/homebrew/sandrunes.rb",
            "tools/sandrune/packaging/sandrunes.rb",
            "tools/sandrune/packaging/sandrunes.scoop.json",
            "tools/sandrune/packaging/sandrunes.winget.yaml",
            "tools/sandrune/omarchy/PKGBUILD",
        ):
            dst = tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO_ROOT / rel, dst)

    def test_updates_all_5_manifests_and_tap_output(self):
        tag = "v1.2.3"
        shas = {
            f"sandrunes-{tag}-macos-arm64-metal.tar.gz": "1" * 64,
            f"sandrunes-{tag}-linux-arm64-vulkan.tar.gz": "2" * 64,
            f"sandrunes-{tag}-linux-x86_64-vulkan.tar.gz": "3" * 64,
            f"sandrunes-{tag}-windows-x64-vulkan.zip": "a" * 64,
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._stage_repo(root)
            sums = root / "SHA256SUMS.txt"
            sums.write_text("".join(f"{h}  {n}\n" for n, h in shas.items()), encoding="utf-8")
            tap_out = root / "tap" / "Formula" / "sandrunes.rb"

            # Dry-run with --homebrew-tap-out must NOT mutate repo manifests.
            before_hb = (root / "packaging/homebrew/sandrunes.rb").read_text(encoding="utf-8")
            srm.sync_manifests(tag=tag, sha256sums_path=sums, repo_root=root, write=False, homebrew_tap_out=tap_out)
            self.assertEqual((root / "packaging/homebrew/sandrunes.rb").read_text(encoding="utf-8"), before_hb)
            self.assertIn('version "1.2.3"', tap_out.read_text(encoding="utf-8"))
            self.assertIn("1" * 64, tap_out.read_text(encoding="utf-8"))

            # Full --write updates all 5 files deterministically.
            srm.sync_manifests(tag=tag, sha256sums_path=sums, repo_root=root, write=True, homebrew_tap_out=tap_out)
            for hb_rel in ("packaging/homebrew/sandrunes.rb", "tools/sandrune/packaging/sandrunes.rb"):
                txt = (root / hb_rel).read_text(encoding="utf-8")
                self.assertIn('version "1.2.3"', txt)
                self.assertIn("from the v1.2.3 GitHub Release.", txt)
                for suffix in srm.HOMEBREW_TARGETS:
                    self.assertIn(shas[f"sandrunes-{tag}-{suffix}"], txt)

            scoop = json.loads((root / "tools/sandrune/packaging/sandrunes.scoop.json").read_text(encoding="utf-8"))
            self.assertEqual(scoop["version"], "1.2.3")
            self.assertEqual(scoop["architecture"]["64bit"]["hash"], "a" * 64)
            self.assertEqual(scoop["architecture"]["64bit"]["extract_dir"], "sandrunes-v1.2.3-windows-x64-vulkan")

            winget = (root / "tools/sandrune/packaging/sandrunes.winget.yaml").read_text(encoding="utf-8")
            self.assertIn("PackageVersion: 1.2.3", winget)
            self.assertIn("sandrunes-v1.2.3-windows-x64-vulkan\\bin\\llama-server.exe", winget)
            self.assertIn(f"InstallerSha256: {'A' * 64}", winget)

            pkgbuild = (root / "tools/sandrune/omarchy/PKGBUILD").read_text(encoding="utf-8")
            self.assertIn("pkgver=1.2.3.r0.g0000000", pkgbuild)
            self.assertIn("printf '1.2.3.r%s.g%s\\n'", pkgbuild)
            self.assertIn("sha256sums=('SKIP')", pkgbuild)


class VerifyReleaseDoorsTests(unittest.TestCase):
    def test_all_doors_pass_with_mocked_200(self):
        tag = "v1.0.0"
        sums_body = (
            f"{'1' * 64}  sandrunes-{tag}-macos-arm64-metal.tar.gz\n"
            f"{'2' * 64}  sandrunes-{tag}-linux-arm64-vulkan.tar.gz\n"
            f"{'3' * 64}  sandrunes-{tag}-linux-x86_64-vulkan.tar.gz\n"
        ).encode("utf-8")
        sums_body += "".join(
            f"{'4' * 64}  sandrunes-{tag}-{suffix}\n" for suffix in vrd.RELEASE_ARCHIVES
            if suffix.encode() not in sums_body
        ).encode()
        tap_body = (
            'version "1.0.0"\n'
            'url "https://example/sandrunes-v#{version}-macos-arm64-metal.tar.gz"\n'
            f'sha256 "{"1" * 64}"\n'
            'url "https://example/sandrunes-v#{version}-linux-arm64-vulkan.tar.gz"\n'
            f'sha256 "{"2" * 64}"\n'
            'url "https://example/sandrunes-v#{version}-linux-x86_64-vulkan.tar.gz"\n'
            f'sha256 "{"3" * 64}"\n'
        ).encode("utf-8")

        def fake_open(url: str, method: str, headers: dict[str, str], timeout: float) -> vrd.HttpResult:
            if url.endswith("/SHA256SUMS.txt"):
                return vrd.HttpResult(200, sums_body, {})
            if url.endswith((".tar.gz", ".zip", ".apk")):
                return vrd.HttpResult(200, b"", {})
            if url.endswith("/Formula/sandrunes.rb"):
                return vrd.HttpResult(200, tap_body, {})
            if url.startswith("https://ghcr.io/token"):
                return vrd.HttpResult(200, json.dumps({"token": "anon-tok"}).encode(), {})
            if url.startswith("https://ghcr.io/v2/"):
                self.assertEqual(headers.get("Authorization"), "Bearer anon-tok")
                return vrd.HttpResult(200, b"{}", {"docker-content-digest": f"sha256:{'b' * 64}"})
            if url == "https://pypi.org/pypi/sandrunes/json":
                return vrd.HttpResult(200, json.dumps({"info": {"version": "1.0.0"}}).encode(), {})
            return vrd.HttpResult(404, b"", {}, "not found")

        results = vrd.verify_doors(
            tag=tag,
            require_github_release=True,
            require_homebrew=True,
            require_oci_targets=["vulkan", "cpu"],
            require_pypi=True,
            install_sh=None,
            opener=fake_open,
        )
        self.assertTrue(results)
        self.assertTrue(all(r.ok for r in results), results)

    def test_private_ghcr_403_prints_actionable_hint(self):
        def fake_open(url: str, method: str, headers: dict[str, str], timeout: float) -> vrd.HttpResult:
            if url.startswith("https://ghcr.io/token"):
                return vrd.HttpResult(200, json.dumps({"token": "anon-tok"}).encode(), {})
            return vrd.HttpResult(403, b"", {}, "Forbidden")

        res = vrd.check_oci_anonymous(
            oci_repo="kyanitelabs/sandrunes",
            tag="v1.0.0-vulkan",
            target="vulkan",
            opener=fake_open,
        )
        self.assertFalse(res.ok)
        self.assertEqual(res.status, "HTTP 403")
        self.assertIn("Private", res.hint)
        self.assertIn("Public", res.hint)

    def test_pypi_404_prints_actionable_hint(self):
        def fake_open(url: str, method: str, headers: dict[str, str], timeout: float) -> vrd.HttpResult:
            return vrd.HttpResult(404, b"", {}, "Not Found")

        res = vrd.check_pypi(tag="v1.0.0", opener=fake_open)
        self.assertFalse(res.ok)
        self.assertEqual(res.status, "HTTP 404")
        self.assertIn("Trusted Publishing", res.hint)

    def test_stale_site_cannot_pass_with_matching_history_or_script(self):
        for body in (
            b"Current release is <code>v1.0.0</code>. History v1.0.1",
            b"<script>Current release is v1.0.1</script>",
            b"Current release is v1.0.1-rc1",
            b"Current release is v1.0.10",
            b"Current release is v1.0.1. Current release is v1.0.0.",
            b"",
        ):
            with self.subTest(body=body):
                opener = mock.Mock(return_value=vrd.HttpResult(200, body, {}))
                self.assertFalse(vrd.check_website(tag="v1.0.1", opener=opener).ok)
                self.assertEqual(opener.call_args.args[1], "GET")

    def test_truncated_checksums_do_not_define_the_required_assets(self):
        body = f"{'a' * 64}  sandrunes-v1.0.1-linux-x86_64-cpu.tar.gz\n".encode()
        results, _ = vrd.check_github_release(repo="example/project", tag="v1.0.1",
                                             opener=mock.Mock(return_value=vrd.HttpResult(200, body, {})))
        self.assertIn("android-arm64.apk", next(r.detail for r in results if not r.ok))

    def test_unexpected_extra_checksum_asset_fails_exact_set(self):
        body = "".join(f"{'a' * 64}  sandrunes-v1.0.1-{s}\n" for s in vrd.RELEASE_ARCHIVES).encode()
        body += f"{'a' * 64}  sandrunes-v1.0.1-stale-extra.tar.gz\n".encode()
        opener = mock.Mock(return_value=vrd.HttpResult(200, body, {}))
        results, _ = vrd.check_github_release(repo="example/project", tag="v1.0.1", opener=opener, install_sh=None)
        failed = [r for r in results if r.door == "github_release_archives"][0]
        self.assertFalse(failed.ok)
        self.assertIn("unexpected sandrunes-v1.0.1-stale-extra.tar.gz", failed.detail)

    def test_tag_parity_fetches_tag_when_missing_from_local_checkout(self):
        remote_sha = "3" * 40
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            if "rev-parse" in cmd and "refs/tags/" in cmd[-1]:
                return mock.Mock(returncode=128, stdout="", stderr="not found")
            if "rev-parse" in cmd:
                return mock.Mock(returncode=0, stdout=remote_sha + "\n", stderr="")
            if "ls-remote" in cmd:
                return mock.Mock(returncode=0, stdout=f"{remote_sha}\trefs/tags/v1.0.1^{{}}\n", stderr="")
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch.object(vrd.subprocess, "run", side_effect=fake_run):
            res = vrd.check_tag_parity(tag="v1.0.1")
        self.assertTrue(res.ok, res)
        self.assertTrue(any(c[:2] == ["git", "fetch"] for c in calls))

    def test_website_and_all_doors_cli_expand_all_four_oci_targets(self):
        seen_urls: list[str] = []
        sha_mac = "a" * 64

        def fake_open(url: str, method: str, headers: dict[str, str], timeout: float) -> vrd.HttpResult:
            seen_urls.append(url)
            if url.endswith("SHA256SUMS.txt"):
                body = "".join(f"{sha_mac}  sandrunes-v1.0.0-{s}\n" for s in vrd.RELEASE_ARCHIVES)
                return vrd.HttpResult(200, body.encode(), {})
            if url == vrd.DEFAULT_SITE_URL:
                return vrd.HttpResult(200, b"Current release is <code>v1.0.0</code>.", {})
            if url == "https://pypi.org/pypi/sandrunes/json":
                return vrd.HttpResult(200, b'{"info":{"version":"1.0.0"}}', {})
            if "Formula/sandrunes.rb" in url:
                return vrd.HttpResult(
                    200,
                    (
                        'version "1.0.0"\n'
                        'url "https://example.invalid/sandrunes-v#{version}-macos-arm64-metal.tar.gz"\n'
                        f'sha256 "{sha_mac}"\n'
                        'url "https://example.invalid/linux-arm64-vulkan.tar.gz"\n'
                        f'sha256 "{sha_mac}"\n'
                        'url "https://example.invalid/linux-x86_64-vulkan.tar.gz"\n'
                        f'sha256 "{sha_mac}"\n'
                    ).encode(),
                    {},
                )
            if url.startswith("https://ghcr.io/token"):
                return vrd.HttpResult(200, json.dumps({"token": "tok"}).encode(), {})
            return vrd.HttpResult(200, b"{}", {"docker-content-digest": "sha256:" + "d" * 64})

        with mock.patch.object(vrd, "default_http_open", side_effect=fake_open), mock.patch.object(
            vrd, "DEFAULT_INSTALL_SH", None
        ):
            rc = vrd.main(["--tag", "v1.0.0", "--all-doors", "--json"])
        self.assertEqual(rc, 0)
        for target in ("cpu", "vulkan", "cuda", "rocm"):
            expected_suffix = "manifests/v1.0.0" if target == "vulkan" else f"manifests/v1.0.0-{target}"
            self.assertTrue(any(u.endswith(expected_suffix) for u in seen_urls), (target, seen_urls))
        self.assertIn("https://pypi.org/pypi/sandrunes/json", seen_urls)
        self.assertTrue(any(u == vrd.DEFAULT_SITE_URL for u in seen_urls))

    def test_tag_parity_detects_local_drift(self):
        local_sha = "1" * 40
        remote_sha = "2" * 40

        def fake_run(cmd, **kwargs):
            if "rev-parse" in cmd:
                return mock.Mock(returncode=0, stdout=local_sha + "\n", stderr="")
            return mock.Mock(returncode=0, stdout=f"{remote_sha}\trefs/tags/v1.0.0^{{}}\n", stderr="")

        with mock.patch.object(vrd.subprocess, "run", side_effect=fake_run):
            res = vrd.check_tag_parity(tag="v1.0.0")
        self.assertFalse(res.ok)
        self.assertEqual(res.status, "DRIFT")
        self.assertIn("git fetch origin --tags --force", res.hint)


class CheckPublicTextBotTests(unittest.TestCase):
    def _run_pr(self, *, login: str, title: str, body: str, commit_msg: str = "clean commit") -> list[cpt.Finding]:
        pr_json = json.dumps({"user": {"login": login}, "title": title, "body": body})
        commits_json = json.dumps([{"sha": "abcdef0123456789", "commit": {"message": commit_msg}}])

        def fake_gh(*args: str) -> str:
            if "--paginate" in args:
                return commits_json
            return pr_json

        with mock.patch.object(cpt, "_gh_json", side_effect=fake_gh):
            return cpt.check_pull_request("KyaniteLabs/SandRunes", 999)

    def test_bot_pr_exempt_from_disclosure_only(self):
        for bot in ("dependabot[bot]", "app/dependabot", "github-actions[bot]", "app/github-actions"):
            findings = self._run_pr(login=bot, title="build(deps): bump foo", body="Bumps foo from 1 to 2.")
            self.assertEqual([f for f in findings if f.blocking], [], bot)

    def test_bot_pr_still_blocks_secret_and_path_leaks(self):
        findings = self._run_pr(
            login="dependabot[bot]",
            title="bump with ghp_" + "z" * 36,
            body="copied from /Users/alice/secret",
        )
        rules = {f.rule for f in findings if f.blocking}
        self.assertIn("token-shaped string", rules)
        self.assertIn("home path", rules)
        self.assertNotIn("no AI usage disclosure line", rules)

    def test_human_pr_still_requires_disclosure(self):
        findings = self._run_pr(login="contributor", title="docs: fix typo", body="Fixed a typo.")
        rules = {f.rule for f in findings if f.blocking}
        self.assertIn("no AI usage disclosure line", rules)

    def test_dependabot_dco_trailer_allowed_other_github_mail_blocked(self):
        ok = self._run_pr(
            login="dependabot[bot]",
            title="build(deps): bump foo",
            body="Bumps foo.",
            commit_msg="build(deps): bump foo\n\nSigned-off-by: dependabot[bot] <support@github.com>\n",
        )
        self.assertEqual([f for f in ok if f.blocking], [])
        bad = self._run_pr(
            login="dependabot[bot]",
            title="build(deps): bump foo",
            body="Bumps foo.",
            commit_msg="Contact foo@github.com for access\n",
        )
        self.assertIn("mail address outside the allowlist", {f.rule for f in bad if f.blocking})

    def test_blocks_internal_audit_narration_and_priority_tags(self):
        bad = self._run_pr(
            login="contributor",
            title="fix: resolve truth-audit P0 and P1 issues",
            body="P0 - fix thing caught in the wild.\n\nAI usage disclosure: assisted.",
        )
        rules = {f.rule for f in bad if f.blocking}
        self.assertIn("internal audit narration", rules)
        self.assertIn("internal priority tag", rules)
        clean = self._run_pr(
            login="contributor",
            title="fix: update SECURITY.md and model aliases",
            body="Updates SECURITY.md and P2P docs.\n\nAI usage disclosure: assisted.",
        )
        self.assertEqual([f for f in clean if f.blocking], [])


class WindowsManifestsAndServeHelpTests(unittest.TestCase):
    def test_windows_manifests_expose_sandrunes_cmd(self):
        scoop = json.loads((REPO_ROOT / "tools/sandrune/packaging/sandrunes.scoop.json").read_text(encoding="utf-8"))
        self.assertIn(["bin\\sandrunes.cmd", "sandrunes"], scoop["bin"])
        self.assertIn(["bin\\sandrune.cmd", "sandrune"], scoop["bin"])
        winget = (REPO_ROOT / "tools/sandrune/packaging/sandrunes.winget.yaml").read_text(encoding="utf-8")
        self.assertIn("bin\\sandrunes.cmd", winget)
        self.assertIn("PortableCommandAlias: sandrunes", winget)

    def test_serve_help_documents_ple_state_and_spec_adapt_flags(self):
        import subprocess
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools/sandrune/sandrune"), "serve", "--help-advanced"],
            capture_output=True,
            text=True,
            check=True,
        )
        for flag in ("--ple-memory", "--state-type", "--spec-draft-adapt", "--spec-draft-adapt-window"):
            self.assertIn(flag, proc.stdout)


class CitationCffTests(unittest.TestCase):
    def test_citation_cff_has_required_fields(self):
        text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
        for needle in (
            "cff-version: 1.2.0",
            'title: "SandRunes"',
            "license: MIT",
            'repository-code: "https://github.com/KyaniteLabs/SandRunes"',
            'url: "https://sandrunes.dev"',
            "authors:",
            'name: "KyaniteLabs"',
        ):
            self.assertIn(needle, text)


if __name__ == "__main__":
    unittest.main()
