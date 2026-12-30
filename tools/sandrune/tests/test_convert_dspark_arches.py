"""--dspark architecture validation and --trust-remote-code threading (#507), stdlib only.

convert_hf_to_gguf.py imports torch at module level and conversion/base.py pulls in
torch/transformers/numpy, so neither is imported for real here: the converter is loaded with
those modules stubbed (its --dspark decision and main() wiring are exercised behaviourally)
and base.py's load_hparams signature is checked structurally.
"""

from __future__ import annotations

import ast
import importlib.machinery
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

REPO_ROOT = _ts.REPO_ROOT
CONVERTER = REPO_ROOT / "convert_hf_to_gguf.py"
BASE_PY = REPO_ROOT / "conversion" / "base.py"
CONVERSION_INIT = REPO_ROOT / "conversion" / "__init__.py"
QWEN_PY = REPO_ROOT / "conversion" / "qwen.py"

# Names conversion/qwen.py registers DSparkModel under (MiniCPM-o-5_5-VL-only-DSpark ships Qwen3DSparkModel).
QWEN_DSPARK_ARCHES = ("Qwen3DSparkModel", "DSparkDraftModel", "DSparkSpeculator", "Lfm2DSparkDraftModel", "LingDSparkModel")
INKLING2_ARCHES = ("Inkling2ForConditionalGeneration", "Inkling2ForCausalLM", "Inkling2LoopForConditionalGeneration", "Inkling2LoopForCausalLM")
OVERRIDE_ARMS = (
    ("mistral4", "MistralLarge4DSparkModel"),
    ("inkling2", "Inkling2DSparkModel"),
    ("deepseek", "DeepseekV4DSparkModel"),
    ("deepseek41", "DeepseekV41DSparkModel"),
)


class _StopMain(Exception):
    """Raised by a stub model class once main() has chosen it, before any export work."""


class _StubbedConverter:
    """Loads convert_hf_to_gguf.py with torch/gguf/conversion stubbed; stubs stay in sys.modules."""

    def __init__(self):
        self.instantiated = []
        self.instantiated_kwargs = []

        class DFlashModel:
            pass

        class DSparkModel(DFlashModel):
            pass

        self.DFlashModel, self.DSparkModel = DFlashModel, DSparkModel
        qwen = types.ModuleType("conversion.qwen")
        qwen.DFlashModel, qwen.DSparkModel = DFlashModel, DSparkModel
        self.submodules = {"conversion.qwen": qwen}
        for name, cls_name in OVERRIDE_ARMS:
            sub = types.ModuleType(f"conversion.{name}")
            setattr(sub, cls_name, self.recording(cls_name, ()))
            self.submodules[f"conversion.{name}"] = sub
        self.conversion = mock.MagicMock()
        self.conversion._mistral_common_installed = False
        self._patch = mock.patch.dict(
            sys.modules, torch=mock.MagicMock(), gguf=mock.MagicMock(), conversion=self.conversion, **self.submodules,
        )

    def recording(self, name, bases):
        stub = self

        def __init__(self, *args, **kwargs):
            stub.instantiated.append(type(self))
            stub.instantiated_kwargs.append(dict(kwargs))
            raise _StopMain

        return type(name, bases, {"__init__": __init__})

    def __enter__(self):
        self._patch.start()
        loader = importlib.machinery.SourceFileLoader("test_convert_dspark_arches_cvt", str(CONVERTER))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[loader.name] = mod
        loader.exec_module(mod)
        self.mod = mod
        return self

    def __exit__(self, *_exc):
        sys.modules.pop("test_convert_dspark_arches_cvt", None)
        self._patch.stop()


def _registered_names(path: Path, class_name: str) -> set[str]:
    """Architectures a class is registered under via @ModelBase.register(...), read structurally."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    names: set[str] = set()
    for dec in node.decorator_list:
        if isinstance(dec, ast.Call) and ast.unparse(dec.func) == "ModelBase.register":
            names.update(ast.literal_eval(arg) for arg in dec.args)
    return names


class TestResolveDsparkModelClass(unittest.TestCase):
    def setUp(self):
        stub = _StubbedConverter()
        stub.__enter__()
        self.addCleanup(stub.__exit__, None, None, None)
        self.stub, self.resolve, self.arches = stub, stub.mod.resolve_dspark_model_class, stub.mod.DSPARK_NATIVE_ARCHES

    def test_registered_dspark_subclasses_keep_their_class(self):
        # #507: these resolve to DSparkModel itself via get_model_class(); --dspark must not reject them.
        for arch in (*QWEN_DSPARK_ARCHES, "DSparkMiniMaxDraftModel", "SomeFutureDSparkModel"):
            with self.subTest(arch=arch):
                model_class = type("Registered_" + arch, (self.stub.DSparkModel,), {})
                self.assertIs(self.resolve(model_class, arch, False), model_class)

    def test_native_arch_constant_accepts_registered_non_subclasses(self):
        # Gemma4DSparkModel (DFlashModel) and DeepseekV4DSparkModel (DeepseekV4Model) are not DSparkModel
        # subclasses; they are accepted through the explicit constant only.
        self.assertLessEqual(set(QWEN_DSPARK_ARCHES), self.arches)
        for arch in ("Gemma4DSparkModel", "DeepseekV4DSparkModel"):
            with self.subTest(arch=arch):
                model_class = type(arch, (), {})
                self.assertIs(self.resolve(model_class, arch, False), model_class)

    def test_target_override_arms_are_preserved(self):
        target = type("DeepseekV4Model", (), {})
        inkling = type("Inkling2Model", (), {})
        mistral4_model = type("MistralLarge4Model", (), {})
        expected = {f"conversion.{name}": getattr(self.stub.submodules[f"conversion.{name}"], cls) for name, cls in OVERRIDE_ARMS}
        self.assertIs(self.resolve(target, "DeepseekV4ForCausalLM", False), expected["conversion.deepseek"])
        self.assertIs(self.resolve(target, "DeepseekV41ForCausalLM", False), expected["conversion.deepseek41"])
        for arch in INKLING2_ARCHES:
            with self.subTest(arch=arch):
                self.assertIs(self.resolve(inkling, arch, False), expected["conversion.inkling2"])
        self.assertIs(self.resolve(mistral4_model, "MistralLarge4ForConditionalGeneration", False), expected["conversion.mistral4"])
        # Mistral format never resolves an architecture; only Mistral Large 4 is allowed.
        self.assertIs(self.resolve(mistral4_model, None, True), expected["conversion.mistral4"])
        with self.assertRaisesRegex(ValueError, "Mistral Large 4 among Mistral-format"):
            self.resolve(type("MistralMoeModel", (), {}), None, True)

    def test_unrelated_or_plain_dflash_arch_is_rejected(self):
        cases = (("LlamaForCausalLM", object), ("DFlashDraftModel", self.stub.DFlashModel), ("Gemma4ForConditionalGeneration", object))
        for arch, base in cases:
            with self.subTest(arch=arch):
                with self.assertRaisesRegex(ValueError, "only supported for DeepseekV4ForCausalLM") as ctx:
                    self.resolve(type(arch, (base,), {}), arch, False)
                message = str(ctx.exception)
                for needle in ("DeepseekV41ForCausalLM", "Mistral Large 4", "Inkling 2", "DSparkModel subclasses", "Qwen3DSparkModel", arch):
                    self.assertIn(needle, message)

    def test_native_arches_match_the_registry(self):
        # Every native arch is a registered TEXT model, and DSparkModel's registered names are all listed.
        tree = ast.parse(CONVERSION_INIT.read_text(encoding="utf-8"))
        text_map = next(n for n in tree.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == "TEXT_MODEL_MAP")
        registered = set(ast.literal_eval(text_map.value))
        self.assertLessEqual(self.arches, registered, sorted(self.arches - registered))
        self.assertEqual(set(QWEN_DSPARK_ARCHES), _registered_names(QWEN_PY, "DSparkModel"))


class TestDsparkCliWiring(unittest.TestCase):
    """Drive main() end to end: load_hparams -> architecture -> --dspark decision -> model_class()."""

    def setUp(self):
        stub = _StubbedConverter()
        stub.__enter__()
        self.addCleanup(stub.__exit__, None, None, None)
        self.stub, self.mod = stub, stub.mod
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir_model = Path(tmp.name)
        basic_config = mock.patch("logging.basicConfig")
        basic_config.start()
        self.addCleanup(basic_config.stop)

    def run_main(self, *extra, arch="Qwen3DSparkModel", base=None):
        self.stub.instantiated.clear()
        self.stub.instantiated_kwargs.clear()
        self.stub.conversion.reset_mock()
        self.stub.conversion._mistral_common_installed = False
        self.stub.conversion.ModelBase.load_hparams.return_value = {"architectures": [arch]}
        self.stub.conversion.get_model_architecture.side_effect = lambda hparams, model_type: arch
        self.stub.conversion.get_model_class.side_effect = lambda name, mmproj=False: self.stub.recording(name, (base or self.stub.DSparkModel,))
        try:
            with mock.patch.object(sys, "argv", ["convert_hf_to_gguf.py", str(self.dir_model), *extra]):
                self.mod.main()
        except _StopMain:
            pass
        return list(self.stub.instantiated)

    def test_registered_dspark_checkpoint_is_exported_with_trust_remote_code(self):
        # Fails on the pre-#507 hard exit "not in (DeepseekV4ForCausalLM, DeepseekV41ForCausalLM)".
        for arch in QWEN_DSPARK_ARCHES:
            with self.subTest(arch=arch):
                instantiated = self.run_main("--dspark", "--trust-remote-code", arch=arch)
                self.assertEqual(len(instantiated), 1)
                self.assertTrue(issubclass(instantiated[0], self.stub.DSparkModel))
                self.stub.conversion.ModelBase.load_hparams.assert_called_once_with(self.dir_model, False, trust_remote_code=True)
                self.assertEqual(self.stub.instantiated_kwargs[0]["hparams"], {"architectures": [arch]})
                self.assertIs(self.stub.instantiated_kwargs[0]["trust_remote_code"], True)
                self.stub.conversion.logger.error.assert_not_called()

    def test_trust_remote_code_defaults_to_false(self):
        self.run_main("--dspark")
        self.stub.conversion.ModelBase.load_hparams.assert_called_once_with(self.dir_model, False, trust_remote_code=False)
        self.assertEqual(self.stub.instantiated_kwargs[0]["hparams"], {"architectures": ["Qwen3DSparkModel"]})
        self.assertIs(self.stub.instantiated_kwargs[0]["trust_remote_code"], False)

    def test_mmproj_and_dspark_conflict_fails_closed(self):
        with self.assertRaises(SystemExit) as ctx:
            self.run_main("--mmproj", "--dspark")
        self.assertEqual(ctx.exception.code, 2)

    def test_deepseek_target_swaps_to_the_dspark_exporter(self):
        self.assertEqual(self.run_main("--dspark", arch="DeepseekV4ForCausalLM", base=object),
                         [self.stub.submodules["conversion.deepseek"].DeepseekV4DSparkModel])

    def test_unrelated_arch_exits_1_before_instantiation(self):
        with self.assertRaises(SystemExit) as ctx:
            self.run_main("--dspark", arch="LlamaForCausalLM", base=object)
        self.assertEqual(ctx.exception.code, 1)
        self.assertEqual(self.stub.instantiated, [])
        self.stub.conversion.logger.error.assert_called_once()
        self.assertIn("LlamaForCausalLM", self.stub.conversion.logger.error.call_args.args[0])


class TestLoadHparamsTrustRemoteCode(unittest.TestCase):
    def test_load_hparams_threads_trust_remote_code_with_false_default(self):
        tree = ast.parse(BASE_PY.read_text(encoding="utf-8"))
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "load_hparams")
        positional = [a.arg for a in fn.args.args]
        self.assertEqual(positional, ["dir_model", "is_mistral_format", "guess", "trust_remote_code"])
        defaults = dict(zip(positional[len(positional) - len(fn.args.defaults):], fn.args.defaults))
        self.assertEqual([ast.unparse(defaults[k]) for k in ("guess", "trust_remote_code")], ["True", "False"])
        # The security default stays: AutoConfig only executes remote code when the caller opted in.
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "from_pretrained"]
        self.assertEqual(len(calls), 1)
        self.assertEqual({k.arg: ast.unparse(k.value) for k in calls[0].keywords}, {"trust_remote_code": "trust_remote_code"})

    def test_minicpmo_registration_and_headless_tokenizer_fallback_present(self):
        init_txt = (REPO_ROOT / "conversion" / "__init__.py").read_text(encoding="utf-8")
        minicpm_txt = (REPO_ROOT / "conversion" / "minicpm.py").read_text(encoding="utf-8")
        qwen_txt = (REPO_ROOT / "conversion" / "qwen.py").read_text(encoding="utf-8")
        base_tree = ast.parse(BASE_PY.read_text(encoding="utf-8"))

        self.assertIn('"MiniCPMO": "minicpm"', init_txt)
        self.assertIn('@ModelBase.register("MiniCPMO")', minicpm_txt)
        self.assertIn("class MiniCPMOTextModel(Qwen3_5TextModel):", minicpm_txt)
        self.assertIn("ModelBase.load_hparams(self.target_model_dir, False, trust_remote_code=self.trust_remote_code)", qwen_txt)

        tok_fn = next(n for n in ast.walk(base_tree) if isinstance(n, ast.FunctionDef) and n.name == "_load_hf_tokenizer_safe")
        tok_src = ast.unparse(tok_fn)
        self.assertIn("AutoTokenizer.from_pretrained(self.dir_model, trust_remote_code=self.trust_remote_code)", tok_src)
        self.assertIn("PreTrainedTokenizerFast.from_pretrained", tok_src)
        self.assertIn("trust_remote_code=False", tok_src)


if __name__ == "__main__":
    unittest.main()
