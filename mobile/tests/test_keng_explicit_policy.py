"""Cross-surface source/real Hub inventory regressions for unbound KENG files."""
from pathlib import Path
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
IOS = REPO / "mobile/ios/Sources/SandruneKit/UI"
ANDROID = REPO / "mobile/android/kotlin/tech/kyanitelabs/sandrune/ui"
sys.path.insert(0, str(REPO / "tools/sandrune"))


class TestKengExplicitPolicy(unittest.TestCase):
    def test_mobile_model_load_never_trusts_metadata_or_sibling(self):
        ios_state = (IOS / "SandruneMobileState.swift").read_text()
        ios_app = (IOS / "SandruneMobileAppView.swift").read_text()
        and_state = (ANDROID / "SandruneMobileState.kt").read_text()
        and_app = (ANDROID / "SandruneMobileApp.kt").read_text()
        self.assertNotIn("engramURL: resolveSiblingEngram", ios_state)
        self.assertNotIn("engramURL ?? item.engramURL", ios_state)
        self.assertNotIn("engramPath = resolveSiblingEngram", and_state)
        self.assertNotIn("entry.engramPath ?: resolveSiblingEngram", and_app)
        self.assertIn("engine.loadExplicit(files, originalURL: url", ios_state)
        self.assertIn("engramPath = null", and_app)
        self.assertIn("Load selected + .keng", ios_app)
        self.assertIn("Load selected + .keng", and_app)
        self.assertIn("engramTarget", ios_app)
        self.assertIn("engramTarget", and_app)

    def test_explicit_snapshot_identity_and_same_handle_invariants(self):
        ios_state = (IOS / "SandruneMobileState.swift").read_text()
        ios_app = (IOS / "SandruneMobileAppView.swift").read_text()
        and_state = (ANDROID / "SandruneMobileState.kt").read_text()
        and_app = (ANDROID / "SandruneMobileApp.kt").read_text()
        for token in ("lstat(url.path", "fstat(handle.fileDescriptor", "SandruneFileIdentity.capture(url) == expected", "copyChecked(sourceEngram", "engine.loadExplicit(files, originalURL: url", "256 * 1024 * 1024"):
            self.assertIn(token, ios_state)
        self.assertNotIn("copyItem(at: url, to: destURL)", ios_state)
        for token in ("Os.lstat", "Os.fstat", "LocalFileIdentity.capture(original) == expected", "copyChecked(sidecar", "files.verify()", "staged?.remove()", "256L * 1024 * 1024"):
            self.assertIn(token, and_state)
        self.assertIn("SandruneFileIdentity.capture(url)", ios_app)
        self.assertIn("LocalFileIdentity.capture(File(requireNotNull(selected.filePath)))", and_app)

    def test_explicit_lifecycle_reclaims_only_owned_unleased_data(self):
        ios_state = (IOS / "SandruneMobileState.swift").read_text()
        and_state = (ANDROID / "SandruneMobileState.kt").read_text()
        for token in ("LOCK_EX | LOCK_NB", "children.contains(\"owner\")", "SandruneExplicitLease.scavenge", "not a split shard"):
            self.assertIn(token, ios_state)
        for token in ("active.contains(dir.absolutePath)", "file.channel.tryLock()", "expectedFiles = files", "files?.transfer?.publish()", "NonCancellable + Dispatchers.IO", "not a split shard"):
            self.assertIn(token, and_state)

    def test_ios_native_context_owns_snapshot_lifetime(self):
        engine = (IOS.parent / "SandruneEngine.swift").read_text()
        state = (IOS / "SandruneMobileState.swift").read_text()
        self.assertNotIn("private var explicitFiles", state)
        self.assertIn("NativeContextBox(handle: result.handle, explicitFiles: explicitFiles)", engine)
        self.assertIn("releaseFn(active)\n            // Only the actual context owner", engine)
        self.assertIn("explicitFiles?.remove(); explicitFiles = nil", engine)
        self.assertIn("if contextBox?.owns(files) == true", engine)

    def test_hub_discovered_candidate_is_not_trusted_binding(self):
        import hub_cli
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.gguf").write_bytes(b"GGUF" + b"\0" * 64)
            (root / "wrong.keng").write_bytes(b"KENG" + b"\0" * 64)
            models, sidecars = hub_cli._scan_compatible_tree(root, "local")
            self.assertEqual(len(models), 1)
            self.assertEqual(len(sidecars), 1)
            self.assertEqual(models[0]["engram_path"], str((root / "wrong.keng").resolve()))
            self.assertEqual(models[0]["engram_binding_status"], "unverified_candidate_only")
            self.assertIs(models[0]["engram_auto_attach"], False)
            self.assertEqual(sidecars[0]["binding_status"], "unverified_candidate_only")


if __name__ == "__main__":
    unittest.main()
