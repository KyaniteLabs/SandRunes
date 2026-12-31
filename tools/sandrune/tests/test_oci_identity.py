"""Driverless, no-network OCI identity/argv regression tests."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
OCI = REPO / "packaging/oci"


@unittest.skipUnless(shutil.which("bash") and shutil.which("git"), "bash/git unavailable")
class OCIIdentity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.checkout = self.root / "checkout"
        self.checkout.mkdir()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.log = self.root / "argv.jsonl"
        self.env = {**{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
                    "PATH": str(self.bin) + os.pathsep + os.environ["PATH"],
                    "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null",
                    "ARGV_LOG": str(self.log)}
        for key in ("SANDRUNES_BUILD_VERSION", "SANDRUNES_SOURCE_COMMIT"):
            self.env.pop(key, None)
        self.git("init", "-b", "main")
        self.git("config", "user.name", "OCI fixture")
        self.git("config", "user.email", "oci-fixture@example.invalid")
        (self.checkout / "tracked").write_text("fixture")
        self.git("add", "tracked")
        self.git("commit", "-m", "fixture")
        self.sha = self.git("rev-parse", "HEAD")
        self.stub("cmake", '''#!/usr/bin/env python3
import json, os, sys
with open(os.environ["ARGV_LOG"], "a") as out: print(json.dumps(["cmake", *sys.argv[1:]]), file=out)
''')
        self.stub("docker", '''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
with open(os.environ["ARGV_LOG"], "a") as out: print(json.dumps(["docker", *args]), file=out)
if args[:2] == ["image", "inspect"]:
    print(os.environ["FAKE_REVISION"] if "revision" in args[3] else os.environ["FAKE_VERSION"])
elif args[0] == "run" and "sandrunes-fast" in args[args.index("--entrypoint")+1]:
    print("sandrunes " + os.environ["FAKE_RUNTIME_VERSION"])
elif args[0] == "run" and "llama-server" in args[args.index("--entrypoint")+1]:
    print("version: 1.1.1-dev (build 1, commit " + os.environ.get("FAKE_SERVER_COMMIT", os.environ["FAKE_REVISION"]) + ")")
elif args[0] not in ("build", "run"):
    raise SystemExit(99)
''')

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.checkout, env=self.env,
                              capture_output=True, text=True, check=True).stdout.strip()

    def stub(self, name, source):
        f = self.bin / name
        f.write_text(source)
        f.chmod(0o755)

    def run_script(self, script, args, extra=None):
        self.log.write_text("")
        result = subprocess.run(["bash", str(OCI / script), *args], cwd=self.checkout,
                                env={**self.env, **(extra or {})}, capture_output=True, text=True)
        return result, [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_all_docker_targets_consume_explicit_identity_and_build_fast_cli(self):
        dockerfile = (REPO / "Dockerfile").read_text()
        for target in ("cpu", "vulkan", "cuda", "rocm"):
            stage = dockerfile.split(f" AS builder-{target}\n", 1)[1].split("\nFROM ", 1)[0]
            self.assertIn("ARG SANDRUNES_BUILD_VERSION=", stage)
            self.assertIn("ARG SANDRUNES_SOURCE_COMMIT=", stage)
            self.assertIn("bash packaging/oci/configure_identity.sh -B /build", stage)
            self.assertIn("llama-mtmd-cli sandrunes-fast", stage)

    def test_native_cmake_argv_pins_version_source_and_preserves_default(self):
        args = ["-B", "/tmp/oci-fixture"]
        result, calls = self.run_script("configure_identity.sh", args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls, [["cmake", *args]])
        result, calls = self.run_script("configure_identity.sh", args, {
            "SANDRUNES_BUILD_VERSION": "1.0.0-rc1", "SANDRUNES_SOURCE_COMMIT": self.sha})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls, [["cmake", *args, "-DSANDRUNES_BUILD_VERSION=1.0.0-rc1",
                                  f"-DLLAMA_BUILD_COMMIT={self.sha}"]])
        for env in ({"SANDRUNES_SOURCE_COMMIT": "0"*40},
                    {"SANDRUNES_BUILD_VERSION": "invalid version"}):
            result, calls = self.run_script("configure_identity.sh", args, env)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(calls, [])

    def test_all_target_build_argv_smokes_and_labels(self):
        version = "1.0.0-rc1"
        env = {"FAKE_REVISION": self.sha, "FAKE_VERSION": version, "FAKE_RUNTIME_VERSION": version}
        for target in ("cpu", "vulkan", "cuda", "rocm"):
            result, calls = self.run_script("build_image.sh", [target, "v"+version, version, self.sha], env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("SANDRUNES_BUILD_VERSION="+version, calls[0])
            self.assertIn("SANDRUNES_SOURCE_COMMIT="+self.sha, calls[0])
            self.assertIn("org.opencontainers.image.revision="+self.sha, calls[0])
            self.assertIn("org.opencontainers.image.version="+version, calls[0])
            self.assertTrue(any("/opt/sandrunes/bin/sandrunes-fast" in call for call in calls))
            self.assertFalse(any(call[1] == "push" for call in calls))
        result, calls = self.run_script("build_image.sh", ["cpu", "pr", "", self.sha], env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any("SANDRUNES_BUILD_VERSION" in arg for arg in calls[0]))

    def test_oci_mismatch_refuses_before_build_or_after_smoke(self):
        version = "1.0.0-rc1"
        args = ["cpu", "v"+version, version, self.sha]
        env = {"FAKE_REVISION": self.sha, "FAKE_VERSION": version, "FAKE_RUNTIME_VERSION": version}
        for modified in ({"FAKE_REVISION": "0"*40}, {"FAKE_VERSION": "0.10.3"},
                         {"FAKE_RUNTIME_VERSION": "0.10.3"}, {"FAKE_SERVER_COMMIT": "0"*40}):
            result, calls = self.run_script("build_image.sh", args, {**env, **modified})
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(calls and calls[0][1] == "build")
            self.assertFalse(any(call[1] == "push" for call in calls))
        result, calls = self.run_script("build_image.sh", [*args[:-1], "0"*40], env)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, [])
        (self.checkout / "tracked").write_text("tampered")
        result, calls = self.run_script("build_image.sh", args, env)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, [])
        self.git("restore", "tracked")
        (self.checkout / "untracked").write_text("extra")
        result, calls = self.run_script("build_image.sh", args, env)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, [])

    def test_publish_uses_shared_tag_resolver_and_immutable_source(self):
        workflow = (REPO / ".github/workflows/sandrune-oci.yml").read_text()
        self.assertIn("needs: [resolve-oci-publish, plan-oci]", workflow)
        self.assertNotIn("ref: ${{ needs.resolve-oci-publish.outputs.source_sha }}", workflow)
        self.assertIn("resolve_release_identity.sh resolve", workflow)
        self.assertIn("resolve_release_identity.sh verify", workflow)
        self.assertIn("github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')", workflow)
        self.assertNotIn("docker push", workflow.split("  resolve-oci-publish:", 1)[0])
        self.assertEqual(workflow.count("resolve_release_identity.sh verify"), 5)
