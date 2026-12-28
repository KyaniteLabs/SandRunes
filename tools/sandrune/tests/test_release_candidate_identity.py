"""Configure-only regression: the native CLI and OECP discovery share one artifact identity."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
CMAKE = shutil.which("cmake")
FLAGS = [
    "-DGGML_METAL=OFF", "-DGGML_VULKAN=OFF", "-DGGML_CUDA=OFF",
    "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_TOOLS=ON",
    "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_BUILD_APP=OFF",
    "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_BUILD_COMMON=ON",
]


@unittest.skipUnless(CMAKE, "cmake unavailable")
class TestReleaseCandidateIdentity(unittest.TestCase):
    def configure(self, dest, version, *, env_values=None, extra=()):
        env = dict(os.environ)
        for key in ("SANDRUNES_BUILD_VERSION", "SANDRUNES_SOURCE_MANIFEST_SHA256"):
            env.pop(key, None)
        env.update(env_values or {})
        return subprocess.run(
            [CMAKE, "-S", str(REPO), "-B", str(dest), *FLAGS,
             f"-DSANDRUNES_BUILD_VERSION={version}", *extra],
            env=env, capture_output=True, text=True, timeout=120,
        )

    def test_public_default_and_explicit_rc_are_identical_on_native_surfaces(self):
        pkg = (REPO / "tools/sandrune/omarchy/PKGBUILD").read_text()
        expected = re.search(r"^pkgver=([0-9]+\.[0-9]+\.[0-9]+)", pkg, re.M).group(1)
        with tempfile.TemporaryDirectory() as tmp:
            for supplied, wanted in (("", expected), ("1.0.0-rc1", "1.0.0-rc1")):
                with self.subTest(version=supplied):
                    dest = Path(tmp) / (supplied or "default")
                    proc = self.configure(dest, supplied)
                    self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                    header = (dest / "src/sandrune-build.h").read_text()
                    self.assertIn(f'#define SANDRUNE_ENGINE_VERSION "{wanted}"', header)
                    # Compile definitions are generated from the exact same configured target.
                    compile_db = dest / "compile_commands.json"
                    if compile_db.is_file():
                        commands = json.loads(compile_db.read_text())
                        cli = next(c for c in commands if Path(c["file"]).name == "fast_cli.c")
                        self.assertIn(f"SANDRUNES_VERSION=\\\"{wanted}\\\"", cli["command"])

    def test_malformed_build_version_fails_configure(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = self.configure(Path(tmp), "not-a-version")
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Invalid SandRunes build version", proc.stdout + proc.stderr)

    def test_environment_version_and_manifest_and_explicit_precedence(self):
        digest = "a1" * 32
        with tempfile.TemporaryDirectory() as tmp:
            env = {"SANDRUNES_BUILD_VERSION": "1.0.0-rc1",
                   "SANDRUNES_SOURCE_MANIFEST_SHA256": digest}
            dest = Path(tmp) / "env"
            proc = self.configure(dest, "", env_values=env)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            header = (dest / "src/sandrune-build.h").read_text()
            self.assertIn('#define SANDRUNE_ENGINE_VERSION "1.0.0-rc1"', header)
            self.assertIn(f'#define SANDRUNE_ENGINE_BUILD "manifest-sha256-{digest}"', header)
            dest = Path(tmp) / "explicit"
            selected = "b2" * 32
            proc = self.configure(dest, "1.0.0-rc2", env_values=env,
                                  extra=[f"-DSANDRUNES_SOURCE_MANIFEST_SHA256={selected}"])
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            header = (dest / "src/sandrune-build.h").read_text()
            self.assertIn('#define SANDRUNE_ENGINE_VERSION "1.0.0-rc2"', header)
            self.assertIn(f'#define SANDRUNE_ENGINE_BUILD "manifest-sha256-{selected}"', header)

    def test_malformed_source_manifest_fails_configure(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = self.configure(Path(tmp), "", env_values={
                "SANDRUNES_SOURCE_MANIFEST_SHA256": "g" * 64})
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Invalid SandRunes source manifest SHA-256", proc.stdout + proc.stderr)

    @unittest.skipUnless(shutil.which("bash"), "bash unavailable")
    def test_release_workflow_relay_validates_tag_without_shell_interpolation(self):
        workflow = (REPO / ".github/workflows/sandrune-release.yml").read_text()
        self.assertNotIn("${{ inputs.tag || github.ref_name }}", workflow)
        self.assertIn("RELEASE_INPUT_TAG: ${{ inputs.tag }}", workflow)
        self.assertEqual(workflow.count("ref: ${{ needs.resolve-release.outputs.source_sha }}"), 0)
        self.assertEqual(workflow.count("Confirm immutable source checkout"), 6)
        self.assertIn("cache-disabled: true", workflow)
        self.assertEqual(workflow.count("needs: resolve-release"), 6)
        self.assertEqual(workflow.count("resolve_release_identity.sh verify"), 4)
        self.assertIn("group: release-publish-${{ needs.resolve-release.outputs.tag }}", workflow)
        guards = re.findall(
            r'(?m)^          if ! \[\[ "\$\{RELEASE_TAG\}" =~ .*\n'
            r'          [ ]{2}echo .*\n          [ ]{2}exit 1\n          fi',
            workflow)
        self.assertEqual(len(guards), 10)
        self.assertEqual(len(set(guards)), 1)
        self.assertEqual(workflow.count('export SANDRUNES_BUILD_VERSION="${RELEASE_TAG#v}"'), 5)
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "injected"
            script = guards[0] + '\nexport SANDRUNES_BUILD_VERSION="${RELEASE_TAG#v}"\nprintf "%s" "$SANDRUNES_BUILD_VERSION"'
            for tag, expected in (("v1.0.0-rc1", "1.0.0-rc1"), ("v0.10.3", "0.10.3")):
                proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                                      env={**os.environ, "RELEASE_TAG": tag})
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(proc.stdout, expected)
            for bad in ("v1", "v1.0.0;bad", f'v1.0.0$(touch "{marker}")'):
                proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                                      env={**os.environ, "RELEASE_TAG": bad})
                self.assertNotEqual(proc.returncode, 0)
                self.assertFalse(marker.exists())

    @unittest.skipUnless(shutil.which("bash") and shutil.which("git"), "bash/git unavailable")
    def test_release_tag_binding_and_retag_using_local_git_only(self):
        script = REPO / "tools/sandrune/packaging/resolve_release_identity.sh"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            remote = root / "remote"
            checkout = root / "checkout"
            out = root / "outputs"
            env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}
            def git(cwd, *args):
                proc = subprocess.run(["git", *args], cwd=cwd, env=env,
                                      capture_output=True, text=True, check=True)
                return proc.stdout.strip()
            remote.mkdir()
            git(remote, "init", "-b", "main")
            git(remote, "config", "user.name", "Release identity fixture")
            git(remote, "config", "user.email", "release-fixture@example.invalid")
            git(remote, "commit", "--allow-empty", "-m", "source A")
            a = git(remote, "rev-parse", "HEAD")
            git(remote, "tag", "-a", "v1.0.0", "-m", "annotated source A", a)
            annotated = git(remote, "rev-parse", "v1.0.0")
            git(remote, "commit", "--allow-empty", "-m", "source B")
            b = git(remote, "rev-parse", "HEAD")
            git(remote, "tag", "v1.0.1", b)
            git(root, "clone", str(remote), str(checkout))
            git(checkout, "checkout", "--detach", a)

            def resolve(event, ref, sha, tag="", attach=False):
                out.write_text("")
                result = subprocess.run(["bash", str(script), "resolve"], cwd=checkout,
                    env={**env, "GITHUB_EVENT_NAME": event, "GITHUB_REF": ref,
                         "GITHUB_SHA": sha, "RELEASE_INPUT_TAG": tag,
                         "RELEASE_ATTACH": "true" if attach else "false", "GITHUB_OUTPUT": str(out)},
                    capture_output=True, text=True)
                values = dict(line.split("=", 1) for line in out.read_text().splitlines())
                return result, values
            def expected(event, ref, sha, tag, attach, publish, selected):
                result, values = resolve(event, ref, sha, tag, attach)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(values, {"tag": selected, "source_sha": a,
                                           "publish": "true" if publish else "false"})
            def reject(event, ref, sha, tag="", attach=False):
                result, values = resolve(event, ref, sha, tag, attach)
                self.assertNotEqual(result.returncode, 0, (result.stdout, result.stderr))
                self.assertFalse(values)
            # A real annotated tag object supplied as event SHA peels to A.
            expected("push", "refs/tags/v1.0.0", annotated, "", False, True, "v1.0.0")
            expected("workflow_dispatch", "refs/tags/v1.0.0", a, "", False, False, "v1.0.0")
            expected("workflow_dispatch", "refs/tags/v1.0.0", a, "v1.0.0", True, True, "v1.0.0")
            expected("workflow_dispatch", "refs/heads/main", a, "v1.0.0", True, True, "v1.0.0")
            expected("workflow_dispatch", "refs/heads/feature", a, "v9.0.0", False, False, "v9.0.0")
            expected("workflow_dispatch", "refs/heads/main", a, "", False, False, "v0.10.3")
            reject("workflow_dispatch", "refs/tags/v1.0.0", a, "v0.10.3", True)
            reject("workflow_dispatch", "refs/tags/v1.0.0", a, "v0.10.3", False)
            reject("workflow_dispatch", "refs/heads/main", a, "v1.0.1", True)
            reject("workflow_dispatch", "refs/heads/main", a, "v9.0.0", True)
            reject("workflow_dispatch", "refs/heads/main", a, "", True)
            reject("workflow_dispatch", "refs/heads/feature", a, "v1.0.0", True)
            reject("workflow_dispatch", "refs/heads/main", b, "v1.0.0", True)
            reject("workflow_dispatch", "refs/heads/main", a, "v01.0.0", False)
            # Lightweight tag positive on B, then restore A for publish check.
            git(checkout, "checkout", "--detach", b)
            result, values = resolve("push", "refs/tags/v1.0.1", b)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(values["source_sha"], b)
            git(checkout, "checkout", "--detach", a)
            def verify():
                return subprocess.run(["bash", str(script), "verify"], cwd=checkout,
                    env={**env, "RELEASE_TAG": "v1.0.0", "RELEASE_SOURCE_SHA": a},
                    capture_output=True, text=True)
            result = verify()
            self.assertEqual(result.returncode, 0, result.stderr)
            # Only mutate this inert local fixture tag, never a real repository.
            git(remote, "tag", "-f", "v1.0.0", b)
            self.assertNotEqual(verify().returncode, 0)
            reject("push", "refs/tags/v1.0.0", a)
