#!/usr/bin/env python3
"""Static contract tests for multi-target Dockerfile and OCI dry-run workflow."""

from __future__ import annotations

import pathlib
import re
import unittest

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

    def test_oci_workflow_is_dry_run_by_default_and_least_privilege(self) -> None:
        wf_text = (REPO / ".github/workflows/sandrune-oci.yml").read_text(encoding="utf-8")
        self.assertRegex(wf_text, r"(?m)^permissions:\n  contents: read$")
        self.assertIn("\nconcurrency:\n", wf_text)
        self.assertIn("push_images:", wf_text)
        self.assertRegex(wf_text, r"push_images:[\s\S]{0,160}default: false")
        self.assertIn("target: [cpu, vulkan, cuda, rocm]", wf_text)
        build_block, publish_block = wf_text.split("\n  publish-oci:\n", 1)
        self.assertNotRegex(build_block, r"(?m)^\s*packages:\s*write\b")
        self.assertNotIn("docker push", build_block)
        self.assertIn("startsWith(github.ref, 'refs/tags/v')", publish_block)
        self.assertIn("github.event_name == 'workflow_dispatch' && inputs.push_images", publish_block)
        self.assertNotIn("pull_request", publish_block)
        self.assertRegex(publish_block, r"(?m)^\s*packages:\s*write$")
        self.assertIn("docker logout ghcr.io", publish_block)


if __name__ == "__main__":
    unittest.main()
