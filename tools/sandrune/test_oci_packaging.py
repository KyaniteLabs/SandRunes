#!/usr/bin/env python3
"""Static contract tests for multi-target Dockerfile and OCI dry-run workflow."""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

import yaml

REPO = pathlib.Path(__file__).resolve().parents[2]


class TestOciPackaging(unittest.TestCase):
    def test_dockerfile_defines_all_four_targets_and_vulkan_default(self) -> None:
        df = (REPO / "Dockerfile").read_text(encoding="utf-8")
        stages = re.findall(r"^FROM\s+\S+\s+AS\s+([A-Za-z0-9_-]+)\s*$", df, flags=re.MULTILINE)
        for target in ("cpu", "cuda", "rocm", "vulkan"):
            self.assertIn(target, stages, f"missing Dockerfile target: {target}")
        self.assertEqual(stages[-1], "vulkan", "default final Dockerfile stage must remain vulkan")
        self.assertIn('CMAKE_CUDA_ARCHITECTURES="61;75;80;86;89;90"', df)
        self.assertIn('AMDGPU_TARGETS="gfx1030;gfx1100;gfx1101;gfx1102;gfx1151"', df)
        self.assertGreaterEqual(df.count("-DGGML_NATIVE=OFF"), 4)
        self.assertIn("USER sandrunes", df)
        self.assertIn("test_*.py", df)
        self.assertEqual(df.count("rm -rf /opt/sandrunes/tools/sandrune/tests"), 2)
        self.assertIn("HEALTHCHECK", df)
        self.assertIn("ARG BASE_IMAGE=ubuntu:24.04", df)
        # GPU runtime smoke guards: catch missing ROCm/CUDA shared libraries before a multi-minute OCI build.
        rocm_stage = df[df.index("FROM runtime-common AS rocm"):df.index("FROM ${BASE_IMAGE} AS builder-vulkan")]
        self.assertIn("/opt/rocm/lib", rocm_stage)
        self.assertIn("LD_LIBRARY_PATH", rocm_stage)
        cuda_stage = df[df.index("FROM ${CUDA_RUNTIME_IMAGE} AS cuda"):df.index("FROM ubuntu:24.04 AS builder-rocm")]
        self.assertIn("/opt/sandrunes/cuda-stubs/libcuda.so.1", cuda_stage)
        for line in cuda_stage.splitlines():
            if "LD_LIBRARY_PATH" in line:
                self.assertNotIn("/opt/sandrunes/cuda-stubs", line)
        build_sh = (REPO / "packaging/oci/build_image.sh").read_text(encoding="utf-8")
        self.assertIn("/opt/sandrunes/cuda-stubs", build_sh)
        self.assertIn('docker run "${fast_run_args[@]}" "$image" --version', build_sh)
        self.assertIn('fast_run_args+=(-e "LD_LIBRARY_PATH=/opt/sandrunes/bin:/usr/local/cuda/lib64:/opt/sandrunes/cuda-stubs")', build_sh)

    def test_oci_workflow_is_dry_run_by_default_and_least_privilege(self) -> None:
        wf_text = (REPO / ".github/workflows/sandrune-oci.yml").read_text(encoding="utf-8")
        workflow = yaml.load(wf_text, Loader=yaml.BaseLoader)
        self.assertEqual(workflow["permissions"], {"contents": "read"})
        self.assertIn("concurrency", workflow)
        self.assertEqual(workflow["on"]["pull_request"], {"branches": ["main"]})
        self.assertNotIn("paths", workflow["on"]["pull_request"])
        self.assertIn("merge_group", workflow["on"])
        self.assertEqual(workflow["on"]["workflow_dispatch"]["inputs"]["push_images"]["default"], "false")
        jobs = workflow["jobs"]
        build, resolve, publish, gate = (jobs[name] for name in ("build-oci", "resolve-oci-publish", "publish-oci", "oci-gate"))
        self.assertEqual(build["permissions"], {"contents": "read"})
        self.assertNotIn("permissions", resolve)  # inherits workflow-wide read-only contents
        for job in (build, publish):
            self.assertEqual(job["strategy"]["matrix"]["target"], "${{ fromJSON(needs.plan-oci.outputs.targets) }}")
        self.assertEqual(" ".join(build["if"].split()),
                         "((github.event_name == 'pull_request' || github.event_name == 'merge_group') && needs.plan-oci.outputs.run == 'true') || ((github.event_name == 'workflow_dispatch' || github.event_name == 'workflow_call') && !inputs.push_images)")
        self.assertEqual(gate["needs"], ["plan-oci", "build-oci"])
        self.assertEqual(" ".join(gate["if"].split()),
                         "always() && (github.event_name == 'pull_request' || github.event_name == 'merge_group')")
        gate_step = gate["steps"][0]
        for res_plan, plan_run, res_build, expect_ok in (
            ("success", "false", "skipped", True),
            ("success", "false", "success", True),
            ("success", "true", "success", True),
            ("success", "true", "skipped", False),
            ("success", "true", "failure", False),
            ("success", "true", "cancelled", False),
            ("success", "false", "failure", False),
            ("failure", "false", "skipped", False),
            ("success", "", "skipped", False),
        ):
            rc = subprocess.run(
                ["bash", "-c", gate_step["run"]],
                env={**os.environ, "RES_PLAN": res_plan, "PLAN_RUN": plan_run, "RES_BUILD": res_build},
                capture_output=True,
                text=True,
            ).returncode
            self.assertEqual(rc == 0, expect_ok, (res_plan, plan_run, res_build, rc))
        self.assertIn("blacksmith-8vcpu-ubuntu-2404", build["runs-on"])
        self.assertIn("ubuntu-24.04", build["runs-on"])
        for job in (build, publish):
            self.assertIn("plan-oci", job["needs"])
            step = next(s for s in job["steps"] if "packaging/oci/build_image.sh" in s.get("run", ""))
            self.assertNotIn("if", step, "A named target cannot pass without building")
        self.assertNotIn("::warning::", wf_text)
        self.assertEqual(" ".join(resolve["if"].split()),
                         "(github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')) || ((github.event_name == 'workflow_dispatch' || github.event_name == 'workflow_call') && inputs.push_images)")
        for job in (build, resolve):
            for step in job["steps"]:
                command = step.get("run", "")
                self.assertNotIn("docker push", command)
                self.assertNotIn("docker login", command)
                if "release_preflight.py" not in command:
                    self.assertNotIn("GITHUB_TOKEN", str(step.get("env", {})))
                self.assertNotEqual(step.get("continue-on-error"), "true")
        self.assertEqual(resolve["outputs"]["publish"], "${{ steps.identity.outputs.publish }}")
        identity = next(step for step in resolve["steps"] if step.get("id") == "identity")
        self.assertEqual(identity["env"], {"RELEASE_INPUT_TAG": "${{ inputs.tag }}", "RELEASE_ATTACH": "${{ inputs.push_images }}"})
        self.assertEqual(identity["run"], "bash tools/sandrune/packaging/resolve_release_identity.sh resolve")
        self.assertIn("resolve-oci-publish", publish["needs"])
        self.assertEqual(publish["if"], "needs.resolve-oci-publish.outputs.publish == 'true'")
        self.assertEqual(publish["permissions"], {"contents": "read", "packages": "write", "id-token": "write", "attestations": "write"})
        self.assertTrue(any("actions/attest-build-provenance@" in step.get("uses", "") for step in publish["steps"]))
        self.assertNotIn("pull_request", publish["if"])
        checkout = next(step for step in publish["steps"] if step.get("uses", "").startswith("actions/checkout@"))
        self.assertNotIn("ref", checkout.get("with", {}))
        push = next(step for step in publish["steps"] if "docker push" in step.get("run", ""))
        self.assertNotEqual(push.get("continue-on-error"), "true")
        commands = [line.strip() for line in push["run"].splitlines() if line.strip()]
        verify = "bash tools/sandrune/packaging/resolve_release_identity.sh verify"
        pushes = [i for i, line in enumerate(commands) if line.startswith("docker push ")]
        self.assertEqual(len(pushes), 4)
        for i in pushes:
            self.assertEqual(commands[i - 1], verify, "each push requires an immediately prior tag check")
        build_index = next(i for i, line in enumerate(commands) if "packaging/oci/build_image.sh" in line)
        login_index = next(i for i, line in enumerate(commands) if "docker login" in line)
        self.assertLess(commands.index(verify), build_index)
        self.assertLess(build_index, login_index)
        self.assertTrue(any("docker logout ghcr.io" in step.get("run", "") for step in publish["steps"]))

    def test_real_matrix_selection(self):
        wf = yaml.load((REPO / ".github/workflows/sandrune-oci.yml").read_text(), Loader=yaml.BaseLoader)
        plan = next(step for step in wf["jobs"]["plan-oci"]["steps"] if step.get("id") == "plan")
        all_targets = ["cpu", "vulkan", "cuda", "rocm"]
        with tempfile.TemporaryDirectory() as td:
            output = pathlib.Path(td) / "outputs"
            def select(event, target="", trusted="true", base="HEAD"):
                output.write_text("")
                env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
                env.update(GITHUB_EVENT_NAME=event, BASE_SHA=base, TRUSTED_PR=trusted, REQUESTED=target,
                           GITHUB_OUTPUT=str(output), GITHUB_STEP_SUMMARY=str(output.with_suffix(".md")))
                subprocess.run(["bash", "-c", plan["run"]], env=env, cwd=REPO, check=True, capture_output=True)
                kv = dict(line.split("=", 1) for line in output.read_text().splitlines() if "=" in line)
                return json.loads(kv["targets"]), kv["run"] == "true"
            self.assertEqual(select("push"), (all_targets, True))
            self.assertEqual(select("workflow_dispatch", "all"), (all_targets, True))
            self.assertEqual(select("workflow_call"), (all_targets, True))
            for target in all_targets:
                self.assertEqual(select("workflow_dispatch", target), ([target], True))
                self.assertEqual(select("workflow_call", target), ([target], True))
            self.assertEqual(select("pull_request"), (["cpu", "vulkan"], False))
            self.assertEqual(select("merge_group"), (["cpu", "vulkan"], False))
            empty = subprocess.check_output(["git", "hash-object", "-t", "tree", "/dev/null"], text=True).strip()
            self.assertEqual(select("pull_request", base=empty), (all_targets, True))
            self.assertEqual(select("pull_request", base=empty, trusted="false"), (["cpu", "vulkan"], True))
            self.assertEqual(select("merge_group", base=empty), (all_targets, True))
            with self.assertRaises(subprocess.CalledProcessError):
                select("pull_request", base="unknown-base")
            with self.assertRaises(subprocess.CalledProcessError):
                select("workflow_dispatch", "invalid")

    def test_release_depends_on_real_jobs_and_live_verification(self):
        wf = yaml.load((REPO / ".github/workflows/sandrune-release.yml").read_text(), Loader=yaml.BaseLoader)
        jobs = wf["jobs"]
        self.assertIn('--publish', str(jobs["resolve-release"]["steps"]))
        self.assertIn("HOMEBREW_TAP_TOKEN", str(jobs["resolve-release"]["steps"]))
        self.assertEqual(jobs["publish-images"]["uses"], "./.github/workflows/sandrune-oci.yml")
        self.assertEqual(jobs["publish-images"]["with"],
                         {"target": "all", "tag": "${{ needs.resolve-release.outputs.tag }}", "push_images": "true"})
        for build_job in ("build-artifacts", "build-linux-cuda", "build-linux-rocm", "build-android-arm64", "build-ios-xcframework", "build-baremetal-uefi"):
            self.assertIn(build_job, jobs["publish-release"]["needs"])
        self.assertNotIn("workflow_dispatch')", jobs["publish-release"]["if"])
        self.assertIn("publish-release", jobs["publish-images"]["needs"])
        self.assertIn("build-and-publish-pypi", jobs["publish-images"]["needs"])
        self.assertIn("publish-sdk", jobs["publish-images"]["needs"])
        self.assertIn("needs.publish-release.result == 'success'", jobs["publish-images"]["if"])
        self.assertIn("needs.build-and-publish-pypi.result == 'success'", jobs["publish-images"]["if"])
        self.assertIn("needs.publish-sdk.result == 'success'", jobs["publish-images"]["if"])
        self.assertIn("publish-release", jobs["publish-sdk"]["needs"])
        self.assertIn("build-and-publish-pypi", jobs["publish-sdk"]["needs"])
        oci_wf = yaml.load((REPO / ".github/workflows/sandrune-oci.yml").read_text(), Loader=yaml.BaseLoader)
        oci_preflight = next(
            s for s in oci_wf["jobs"]["resolve-oci-publish"]["steps"]
            if "release_preflight.py" in str(s.get("run", ""))
        )
        self.assertEqual(oci_preflight.get("env", {}).get("GH_TOKEN"), "${{ secrets.GITHUB_TOKEN }}")
        verify = jobs["verify-public-release"]
        for req_job in ("publish-release", "build-and-publish-pypi", "publish-images", "publish-sdk"):
            self.assertIn(req_job, verify["needs"])
        self.assertIn("--all-doors --require-tag-parity", str(verify["steps"]))
        self.assertIn("audit-public-release", jobs)
        self.assertNotIn("needs", jobs["audit-public-release"])
        for job_name in ("build-artifacts", "publish-images", "publish-release", "build-and-publish-pypi", "verify-public-release"):
            self.assertNotEqual(jobs[job_name].get("if", ""), "always()")
        check = next(s for s in verify["steps"] if "RESULTS" in s.get("env", {}))
        for status in ("success", "failure", "skipped", "cancelled"):
            rc = subprocess.run(["bash", "-c", check["run"]],
                                env={**os.environ, "RESULTS": json.dumps(["success", status, "success"])}).returncode
            self.assertEqual(rc == 0, status == "success")

    @unittest.skipUnless(shutil.which("bash") and shutil.which("git"), "bash/git unavailable")
    def test_oci_publish_resolver_fails_closed_on_real_local_git_fixture(self) -> None:
        # Actual shared resolver; the only remote is an inert local fixture directory.
        script = REPO / "tools/sandrune/packaging/resolve_release_identity.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            origin = root / "origin"
            checkout = root / "checkout"
            outputs = root / "outputs"
            env = {
                **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": "/dev/null",
            }
            def git(cwd, *args):
                return subprocess.run(["git", *args], cwd=cwd, env=env,
                                      capture_output=True, text=True, check=True).stdout.strip()
            origin.mkdir()
            git(origin, "init", "-b", "main")
            git(origin, "config", "user.name", "OCI fixture")
            git(origin, "config", "user.email", "oci-fixture@example.invalid")
            git(origin, "commit", "--allow-empty", "-m", "source A")
            a = git(origin, "rev-parse", "HEAD")
            git(origin, "tag", "-a", "v1.0.0", "-m", "source A", a)
            tag_object = git(origin, "rev-parse", "v1.0.0")
            git(origin, "commit", "--allow-empty", "-m", "source B")
            b = git(origin, "rev-parse", "HEAD")
            git(origin, "tag", "v1.0.1", b)
            git(root, "clone", str(origin), str(checkout))
            git(checkout, "checkout", "--detach", a)
            def resolve(event, ref, sha, tag="", attach=False):
                outputs.write_text("")
                result = subprocess.run(["bash", str(script), "resolve"], cwd=checkout,
                    env={**env, "GITHUB_EVENT_NAME": event, "GITHUB_REF": ref, "GITHUB_SHA": sha,
                         "RELEASE_INPUT_TAG": tag, "RELEASE_ATTACH": str(attach).lower(),
                         "GITHUB_OUTPUT": str(outputs)}, capture_output=True, text=True)
                values = dict(line.split("=", 1) for line in outputs.read_text().splitlines())
                return result, values
            def reject(*args):
                result, values = resolve(*args)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(values, {})
            result, values = resolve("workflow_dispatch", "refs/heads/main", a)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(values, {"tag": "v1.0.0", "source_sha": a, "publish": "false"})
            reject("pull_request", "refs/pull/1/merge", a)
            reject("push", "refs/heads/main", a)
            reject("workflow_dispatch", "refs/tags/v1.0.0", a, "v1.0.1", True)
            reject("workflow_dispatch", "refs/heads/main", a, "v1.0.1", True)
            reject("workflow_dispatch", "refs/heads/main", b, "v1.0.0", True)
            result, values = resolve("workflow_dispatch", "refs/tags/v1.0.0", a)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(values["publish"], "false")
            result, values = resolve("push", "refs/tags/v1.0.0", tag_object)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(values, {"tag": "v1.0.0", "source_sha": a, "publish": "true"})
            result, values = resolve("workflow_dispatch", "refs/heads/main", a, "v1.0.0", True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(values, {"tag": "v1.0.0", "source_sha": a, "publish": "true"})
            def verify():
                return subprocess.run(["bash", str(script), "verify"], cwd=checkout,
                    env={**env, "RELEASE_TAG": "v1.0.0", "RELEASE_SOURCE_SHA": a},
                    capture_output=True, text=True)
            self.assertEqual(verify().returncode, 0)
            git(origin, "tag", "-f", "v1.0.0", b)
            self.assertNotEqual(verify().returncode, 0)
            reject("push", "refs/tags/v1.0.0", a)


if __name__ == "__main__":
    unittest.main()
