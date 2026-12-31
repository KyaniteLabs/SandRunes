#!/usr/bin/env python3
"""Contract tests for .github/workflows/sandrune-sdk-publish.yml and SDK manifests."""

from __future__ import annotations

import json
import re
import tomllib
import unittest
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOW_PATH = REPO_ROOT / ".github/workflows/sandrune-sdk-publish.yml"
PKGBUILD_PATH = REPO_ROOT / "tools/sandrune/omarchy/PKGBUILD"
TS_PACKAGE_JSON = REPO_ROOT / "sdk/typescript/package.json"
TS_README = REPO_ROOT / "sdk/typescript/README.md"
PY_PYPROJECT = REPO_ROOT / "sdk/python/pyproject.toml"
PY_INIT = REPO_ROOT / "sdk/python/sandrunes_sdk/__init__.py"


def _load_workflow() -> tuple[str, dict]:
    raw = WORKFLOW_PATH.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw)
    assert isinstance(parsed, dict)
    return raw, parsed


def _get_on_block(wf: dict) -> dict:
    # PyYAML 1.1 parses bare `on:` as boolean True.
    on_block = wf.get("on") if "on" in wf else wf.get(True)
    assert isinstance(on_block, dict), "workflow missing `on:` mapping"
    return on_block


def _pkgbuild_base_version() -> str:
    txt = PKGBUILD_PATH.read_text(encoding="utf-8")
    m = re.search(r"^pkgver=([0-9]+\.[0-9]+\.[0-9]+)", txt, re.M)
    assert m, "PKGBUILD missing semver pkgver=X.Y.Z"
    return m.group(1)


class TestSdkPublishWorkflow(unittest.TestCase):
    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_workflow_yaml_triggers_and_dry_run_default(self) -> None:
        raw, wf = _load_workflow()
        self.assertTrue(raw.strip())
        on_block = _get_on_block(wf)

        pr = on_block.get("pull_request")
        self.assertIsInstance(pr, dict)
        self.assertIn("main", pr.get("branches", []))
        self.assertIn("sdk/**", pr.get("paths", []))
        self.assertIn(".github/workflows/sandrune-sdk-publish.yml", pr.get("paths", []))

        self.assertNotIn("push", on_block, "independent tag push trigger must be removed to prevent racing sandrune-release.yml")

        wcall = on_block.get("workflow_call")
        self.assertIsInstance(wcall, dict)
        call_publish = wcall["inputs"]["publish"]
        self.assertEqual(call_publish.get("type"), "boolean")
        self.assertIs(call_publish.get("default"), False)

        dispatch = on_block.get("workflow_dispatch")
        self.assertIsInstance(dispatch, dict)
        publish_input = dispatch["inputs"]["publish"]
        self.assertEqual(publish_input.get("type"), "boolean")
        self.assertIs(publish_input.get("default"), False)

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_least_privilege_permissions_concurrency_and_sha_pinning(self) -> None:
        raw, wf = _load_workflow()
        self.assertEqual(wf.get("permissions"), {"contents": "read"})

        conc = wf.get("concurrency")
        self.assertIsInstance(conc, dict)
        self.assertIn("group", conc)
        self.assertEqual(conc.get("cancel-in-progress"), "${{ github.event_name == 'pull_request' }}")

        # Every external action ref must be pinned to a 40-hex commit SHA.
        uses_refs = re.findall(r"^\s*-?\s*uses:\s*([^\s#]+)", raw, re.M)
        self.assertGreaterEqual(len(uses_refs), 6)
        for ref in uses_refs:
            ref = ref.strip().strip("'\"")
            if ref.startswith("./"):
                continue
            self.assertRegex(ref, r"@[0-9a-f]{40}$", f"unpinned action reference: {ref}")

        jobs = wf["jobs"]
        for val_job in ("validate-typescript", "validate-python"):
            self.assertNotIn("permissions", jobs[val_job], f"{val_job} should inherit read-only permissions")

        for pub_job in ("publish-npm", "publish-pypi"):
            job_perms = jobs[pub_job].get("permissions")
            self.assertEqual(job_perms, {"contents": "read", "id-token": "write"})
            self.assertIn("validate-typescript", jobs[pub_job].get("needs", []))
            self.assertIn("validate-python", jobs[pub_job].get("needs", []))
            job_if = str(jobs[pub_job].get("if", ""))
            self.assertIn("inputs.publish == true", job_if)
            self.assertIn("refs/tags/v", job_if)

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_validation_steps_cover_dry_run_pack_tests_and_python_build(self) -> None:
        _raw, wf = _load_workflow()
        ts_runs = "\n".join(str(s.get("run", "")) for s in wf["jobs"]["validate-typescript"]["steps"])
        self.assertIn("npm pack --dry-run", ts_runs.replace("npx -y npm@11.21.3 pack --dry-run", "npm pack --dry-run"))
        self.assertIn("node --test", ts_runs)
        self.assertIn("tsc -p tsconfig.json", ts_runs)

        py_runs = "\n".join(str(s.get("run", "")) for s in wf["jobs"]["validate-python"]["steps"])
        self.assertIn("python -m build sdk/python", py_runs)
        self.assertIn("test_sdk_control_origin.py", py_runs)

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_oidc_provenance_and_unconfigured_warnings(self) -> None:
        raw, wf = _load_workflow()
        self.assertNotIn("SANDRUNES_PYPI_ENABLED", raw)

        npm_steps = wf["jobs"]["publish-npm"]["steps"]
        npm_gate_idx = [
            i for i, s in enumerate(npm_steps)
            if "release_preflight.py --tag \"$TAG\" --publish" in str(s.get("run", ""))
        ]
        self.assertEqual(len(npm_gate_idx), 1)
        npm_gate = npm_steps[npm_gate_idx[0]]
        self.assertIn("steps.identity.outputs.publish == 'true'", str(npm_gate.get("if", "")))
        self.assertIn("vars.SANDRUNES_NPM_ENABLED == 'true'", str(npm_gate.get("if", "")))
        npm_pub_idx = [i for i, s in enumerate(npm_steps) if "publish --provenance" in str(s.get("run", ""))]
        self.assertEqual(len(npm_pub_idx), 1)
        self.assertLess(npm_gate_idx[0], npm_pub_idx[0])
        npm_pub = npm_steps[npm_pub_idx[0]]
        self.assertIn("vars.SANDRUNES_NPM_ENABLED == 'true'", str(npm_pub.get("if", "")))
        self.assertIn("--access public", str(npm_pub.get("run", "")))
        self.assertNotIn("NPM_TOKEN", json.dumps(wf))
        self.assertNotIn("NODE_AUTH_TOKEN", json.dumps(wf))

        npm_warn = [s for s in npm_steps if "SANDRUNES_NPM_ENABLED != 'true'" in str(s.get("if", ""))]
        self.assertEqual(len(npm_warn), 1)
        self.assertIn("::warning::", str(npm_warn[0].get("run", "")))
        self.assertIn("GITHUB_STEP_SUMMARY", str(npm_warn[0].get("run", "")))

        pypi_steps = wf["jobs"]["publish-pypi"]["steps"]
        pypi_gate_idx = [
            i for i, s in enumerate(pypi_steps)
            if "release_preflight.py --tag \"$TAG\" --publish" in str(s.get("run", ""))
        ]
        self.assertEqual(len(pypi_gate_idx), 1)
        pypi_gate = pypi_steps[pypi_gate_idx[0]]
        self.assertIn("steps.identity.outputs.publish == 'true'", str(pypi_gate.get("if", "")))
        self.assertIn("vars.SANDRUNES_SDK_PYPI_ENABLED == 'true'", str(pypi_gate.get("if", "")))
        pypi_pub_idx = [
            i for i, s in enumerate(pypi_steps)
            if str(s.get("uses", "")).startswith("pypa/gh-action-pypi-publish@")
        ]
        self.assertEqual(len(pypi_pub_idx), 1)
        self.assertLess(pypi_gate_idx[0], pypi_pub_idx[0])
        self.assertIn("vars.SANDRUNES_SDK_PYPI_ENABLED == 'true'", str(pypi_steps[pypi_pub_idx[0]].get("if", "")))

        pypi_warn = [s for s in pypi_steps if "SANDRUNES_SDK_PYPI_ENABLED != 'true'" in str(s.get("if", ""))]
        self.assertEqual(len(pypi_warn), 1)
        self.assertIn("::warning::", str(pypi_warn[0].get("run", "")))
        self.assertIn("GITHUB_STEP_SUMMARY", str(pypi_warn[0].get("run", "")))

    def test_sdk_versions_synced_with_pkgbuild(self) -> None:
        pkg_ver = _pkgbuild_base_version()

        ts_pkg = json.loads(TS_PACKAGE_JSON.read_text(encoding="utf-8"))
        self.assertEqual(ts_pkg["name"], "@sandrunes/sdk")
        self.assertEqual(ts_pkg["version"], pkg_ver)

        py_meta = tomllib.loads(PY_PYPROJECT.read_text(encoding="utf-8"))["project"]
        self.assertEqual(py_meta["name"], "sandrunes-sdk")
        self.assertEqual(py_meta["version"], pkg_ver)

        init_txt = PY_INIT.read_text(encoding="utf-8")
        m_init = re.search(r'^__version__\s*=\s*"([^"]+)"', init_txt, re.M)
        self.assertIsNotNone(m_init)
        self.assertEqual(m_init.group(1), pkg_ver)

    def test_typescript_readme_links_and_no_lockfile_ci_claim(self) -> None:
        txt = TS_README.read_text(encoding="utf-8")
        self.assertNotIn("npm ci", txt)
        self.assertNotIn("\u2014", txt)
        self.assertNotIn("\u2013", txt)
        for m in re.finditer(r"\[[^\]]+\]\(([^)#]+)", txt):
            url = m.group(1).strip()
            if url.startswith(("http://", "https://", "mailto:")):
                continue
            target = (TS_README.parent / url).resolve()
            self.assertTrue(target.exists(), f"broken relative link in sdk/typescript/README.md: {url}")


if __name__ == "__main__":
    unittest.main()
