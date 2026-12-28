import os
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
try:
    from .keng_fixture import write_keng
except ImportError:
    from keng_fixture import write_keng


class KengModelBinding(unittest.TestCase):
    def test_same_geometry_different_checkpoint_never_auto_attaches_without_binding(self):
        import hashlib
        import shutil
        from autoconfig_serve import autoconfig_serve, HostProfile
        try:
            from .test_inference_levers import _write_gguf, _make_fake_srv
            from . import _test_support as ts
        except ImportError:
            from test_inference_levers import _write_gguf, _make_fake_srv
            import _test_support as ts
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            intended, different = root / "intended.gguf", root / "different.gguf"
            for p, name in ((intended, "intended"), (different, "different")):
                _write_gguf(p, meta=[
                    ("general.architecture", 8, "lfm2moe"), ("general.name", 8, name),
                    ("lfm2moe.block_count", 4, 1), ("lfm2moe.embedding_length", 4, 4),
                    ("lfm2moe.attention.head_count", 4, 1), ("lfm2moe.attention.head_count_kv", 4, 1),
                    ("lfm2moe.expert_count", 4, 2), ("lfm2moe.expert_used_count", 4, 1),
                ], tensors=[("token_embd.weight", (4, 4), 1)])
            self.assertNotEqual(hashlib.sha256(intended.read_bytes()).digest(),
                                hashlib.sha256(different.read_bytes()).digest())
            write_keng(intended.with_suffix(".keng"))
            shutil.copyfile(intended.with_suffix(".keng"), different.with_suffix(".keng"))
            hp = HostProfile(device_id="cpu", label="CPU", total_ram_gib=16.0, vram_gib=0.0,
                             is_uma=False, vendor="cpu", bw_gbs=30.0)
            for p in (intended, different):
                with self.subTest(checkpoint=p.name):
                    plan = autoconfig_serve(p, host_profile=hp, ctx=2048)
                    self.assertEqual((plan["model"]["arch"], plan["model"]["vocab"]), ("lfm2moe", 4))
                    self.assertNotIn("KYANITE_ENGRAM_PATH", plan["env"])
                    self.assertIsNone(plan["policies"]["engram_sidecar"])
            # The real CLI dry-run preserves explicit operator selection on
            # the supported model, without launching a server or loading weights.
            clean_env = {k: v for k, v in os.environ.items()
                         if k != "KYANITE_ENGRAM_PATH" and not k.startswith(("SANDRUNE_", "SANDRUNES_"))}
            env = {**clean_env, **_make_fake_srv(root)}
            from unittest.mock import patch
            with patch.dict(os.environ, env, clear=True):
                args = ["serve", str(intended), "--alias", "binding", "--dry-run"]
                implicit = ts.run_cli(args, env=env)
                explicit = ts.run_cli(args + ["--engram", str(intended.with_suffix(".keng"))], env=env)
                self.assertEqual(implicit.returncode, 0, implicit.stderr)
                self.assertEqual(explicit.returncode, 0, explicit.stderr)
                self.assertNotIn("KYANITE_ENGRAM_PATH=", implicit.stdout)
                self.assertIn("--engram", explicit.stdout)
                self.assertIn(str(intended.with_suffix(".keng")), explicit.stdout)
                self.assertNotIn("KYANITE_ENGRAM_PATH=", explicit.stdout)
                self.assertNotIn("--engram", implicit.stdout)
                router_engram = ts.run_cli(["serve", "--router", "--engram", str(intended.with_suffix(".keng"))], env=env)
                self.assertNotEqual(router_engram.returncode, 0)
                self.assertIn("--engram cannot be combined with --router", router_engram.stderr + router_engram.stdout)
            sibling = different.with_suffix(".keng")
            for variant in ("absent", "symlink", "corrupt"):
                with self.subTest(sidecar=variant):
                    if sibling.exists() or sibling.is_symlink():
                        sibling.unlink()
                    if variant == "symlink":
                        sibling.symlink_to(intended.with_suffix(".keng"))
                    elif variant == "corrupt":
                        sibling.write_bytes(b"KENG" + bytes(64))
                    plan = autoconfig_serve(different, host_profile=hp, ctx=2048)
                    self.assertNotIn("KYANITE_ENGRAM_PATH", plan["env"])
                    self.assertIsNone(plan["policies"]["engram_sidecar"])


if __name__ == "__main__":
    unittest.main()
