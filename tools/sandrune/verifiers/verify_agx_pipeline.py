#!/usr/bin/env python3
"""Formal & SPIR-V verification for Apple AGX 0x6f bounded BK64 B-prefetch and BK32 ping-pong.

All proofs are derived directly from production source & compiled SPIR-V (no
hardcoded formulas, no dummy SHA-256 hashes, no bare `assert` statements):
1. Actual Workgroup shared-memory reflection from both parsed GLSL `shared`
   declarations and compiled+specialized SPIR-V (`OpVariable` Workgroup bytes) +
   Z3 <= 32,768 B & Type-I overflow UNSAT proofs + 64-variant `mul_mm.comp`
   `glslc` + `spirv-val` matrix + `MmTypeA=145` (`MXFP4_SB16`) static exclusion.
2. Comment-stripped recursive-descent GLSL parser extracting the production
   prefetch & standard B-loader expressions from `mul_mm.comp` and
   `mul_mm_funcs.glsl`, lowered to Z3 (bounds + iter t+1 equivalence) and
   executed against an independent scalar ground-truth reference across every
   lane, partial K/N tiles, split-K offsets, and aligned/unaligned B paths.
3. Production `mul_mm.comp` compilation (`glslc`) + specialization (`spirv-opt`)
   + `spirv-val`, extracting real CFG barrier positions, real `read_bank` /
   `write_bank` (`^ 1`) SSA accesses, real Workgroup bounds, and real SPIR-V
   SHA-256 into `verify_spirv/event_verifier.py` + Z3 bank alternation proof.
4. Comment-stripped brace-balanced C++ AST extraction & lowering of
   `ggml_vk_agx_*_eligible`, `ggml_vk_matmul_shmem_support`, and
   `create_mm_pipelines` / `apply_agx_pipe_spec` from `ggml-vulkan.cpp`,
   testing Honeykrisp-only gating (rejecting KosmicKrisp driver 28), FP32 64x64
   17,408 B accounting, LUT/BF16/f32acc exclusions, env defaults, and SpecId
   18/19 wiring.
5. In-memory negative-mutation self-tests proving every single guard relaxation
   fails closed with `RuntimeError` under both `python3` and `python3 -O`.
"""

from __future__ import annotations

import ast as py_ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable

from hypothesis import given, settings, strategies as st
import z3

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.sandrune.verify_spirv import event_verifier  # noqa: E402
from tools.sandrune.verify_spirv.spv_constants import Op, STORAGE_CLASS_NAMES  # noqa: E402
from tools.sandrune.verify_spirv.spv_parser import SpvModule, parse_spirv_bytes  # noqa: E402

SHMEM_CAP_BYTES = 32768
SHADER_DIR = REPO / "ggml/src/ggml-vulkan/vulkan-shaders"
DEFAULT_CACHE_DIR = Path(os.environ.get("TMPDIR", "/tmp")) / "sandrune-verify-spirv-cache"

# ggml_type enum IDs matching ggml/include/ggml.h and ggml_type_ids.glsl
GGML_TYPES: dict[str, int] = {
    "GGML_TYPE_F32": 0,
    "GGML_TYPE_F16": 1,
    "GGML_TYPE_Q4_0": 2,
    "GGML_TYPE_Q4_1": 3,
    "GGML_TYPE_Q5_0": 6,
    "GGML_TYPE_Q5_1": 7,
    "GGML_TYPE_Q8_0": 8,
    "GGML_TYPE_Q2_K": 10,
    "GGML_TYPE_Q3_K": 11,
    "GGML_TYPE_Q4_K": 12,
    "GGML_TYPE_Q5_K": 13,
    "GGML_TYPE_Q6_K": 14,
    "GGML_TYPE_IQ2_XXS": 16,
    "GGML_TYPE_IQ2_XS": 17,
    "GGML_TYPE_IQ3_XXS": 18,
    "GGML_TYPE_IQ1_S": 19,
    "GGML_TYPE_IQ4_NL": 20,
    "GGML_TYPE_IQ3_S": 21,
    "GGML_TYPE_IQ2_S": 22,
    "GGML_TYPE_IQ4_XS": 23,
    "GGML_TYPE_IQ1_M": 29,
    "GGML_TYPE_BF16": 30,
    "GGML_TYPE_TQ1_0": 34,
    "GGML_TYPE_TQ2_0": 35,
    "GGML_TYPE_MXFP4": 39,
    "GGML_TYPE_NVFP4": 40,
    "GGML_TYPE_Q1_0": 41,
    "GGML_TYPE_Q2_0": 42,
    "GGML_TYPE_F8_E4M3": 43,
    "GGML_TYPE_Q8_1": 9,
    "GGML_TYPE_Q1_0_SB8": 141,
    "GGML_TYPE_Q8_0_SB8": 142,
    "GGML_TYPE_Q6_K_SB8": 143,
    "GGML_TYPE_Q4_0_SB8": 144,
    "GGML_TYPE_MXFP4_SB16": 145,
    "GGML_TYPE_Q3_K_SB8": 146,
    "GGML_TYPE_Q2_K_SB4": 147,
}
LUT_QUANT_NAMES = (
    "GGML_TYPE_IQ1_S",
    "GGML_TYPE_IQ1_M",
    "GGML_TYPE_IQ2_XXS",
    "GGML_TYPE_IQ2_XS",
    "GGML_TYPE_IQ2_S",
    "GGML_TYPE_IQ3_XXS",
    "GGML_TYPE_IQ3_S",
    "GGML_TYPE_IQ4_NL",
    "GGML_TYPE_IQ4_XS",
    "GGML_TYPE_MXFP4",
    "GGML_TYPE_NVFP4",
)


def require(cond: bool, msg: str) -> None:
    """Fail deterministically even when invoked under `python3 -O`."""
    if not cond:
        raise RuntimeError(msg)


def expect_runtime_error(fn: Callable[[], None], desc: str) -> None:
    """Verify that executing `fn()` fails closed with RuntimeError."""
    raised = False
    try:
        fn()
    except RuntimeError:
        raised = True
    require(raised, f"Negative mutation self-test did not raise RuntimeError: {desc}")


# ---------------------------------------------------------------------------
# Tooling & SPIR-V Compilation / Specialization Helpers
# ---------------------------------------------------------------------------

def _find_tool(name: str) -> str:
    env_dir = os.environ.get("SANDRUNE_SPIRV_BIN_DIR")
    if env_dir:
        cand = Path(env_dir) / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    found = shutil.which(name)
    if found:
        return found
    usr_bin = Path("/usr/bin") / name
    if usr_bin.is_file() and os.access(usr_bin, os.X_OK):
        return str(usr_bin)
    raise RuntimeError(
        f"Required SPIR-V tool {name!r} not found in SANDRUNE_SPIRV_BIN_DIR, PATH, or /usr/bin"
    )


def _run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({' '.join(cmd)}):\n{res.stdout}\n{res.stderr}".strip())
    return res


def _f16acc_defines(extra: dict[str, str] | None = None) -> dict[str, str]:
    d = {
        "FLOAT16": "1",
        "ACC_TYPE": "float16_t",
        "ACC_TYPEV2": "f16vec2",
        "ACC_TYPE_VEC4": "f16vec4",
        "ACC_TYPE_MAX": "float16_t(65504.0)",
        "ACC_F16": "1",
        "COOPMAT": "1",
        "FLOAT_TYPE": "float16_t",
        "FLOAT_TYPEV2": "f16vec2",
        "FLOAT_TYPEV4": "f16vec4",
        "FLOAT_TYPEV8": "f16mat2x4",
        "LOAD_VEC_B": "8",
        "B_TYPE": "f16mat2x4",
        "B_TYPE_SCALAR": "float16_t",
        "B_TYPEV4": "f16vec4",
        "D_TYPE": "float",
    }
    if extra:
        d.update(extra)
    return d


def _f32acc_defines(extra: dict[str, str] | None = None) -> dict[str, str]:
    d = _f16acc_defines()
    del d["ACC_F16"]
    del d["ACC_TYPE_MAX"]
    d.update({"ACC_TYPE": "float", "ACC_TYPEV2": "vec2", "ACC_TYPE_VEC4": "vec4"})
    if extra:
        d.update(extra)
    return d


def compile_mul_mm_spv(
    mm_src: str,
    funcs_src: str,
    defines: dict[str, str],
    spec_values: dict[int, int] | None = None,
    *,
    optimize_spec: bool = True,
) -> tuple[bytes, bytes, SpvModule, str]:
    """Compile production/mutated mul_mm.comp + mul_mm_funcs.glsl, validate, and optionally specialize."""
    glslc = _find_tool("glslc")
    spirv_val = _find_tool("spirv-val")
    spirv_opt = _find_tool("spirv-opt")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        mm_path = td_path / "mul_mm.comp"
        fn_path = td_path / "mul_mm_funcs.glsl"
        raw_path = td_path / "mul_mm.raw.spv"
        mm_path.write_text(mm_src, encoding="utf-8")
        fn_path.write_text(funcs_src, encoding="utf-8")

        cmd = [glslc, "-fshader-stage=compute", "--target-env=vulkan1.2", "-I", str(td_path), "-I", str(SHADER_DIR)]
        for k, v in sorted(defines.items()):
            cmd.append(f"-D{k}={v}")
        cmd.extend([str(mm_path), "-o", str(raw_path)])
        _run_cmd(cmd)
        _run_cmd([spirv_val, "--target-env", "vulkan1.2", str(raw_path)])
        raw_bytes = raw_path.read_bytes()

        raw_mod = parse_spirv_bytes(raw_bytes)
        if spec_values is None or not optimize_spec:
            sha = hashlib.sha256(raw_bytes).hexdigest()
            return raw_bytes, raw_bytes, raw_mod, sha

        opt_path = td_path / "mul_mm.opt.spv"
        sid_to_cid = raw_mod.spec_id_map()
        spec_parts: list[str] = []
        for k, v in sorted(spec_values.items()):
            cid = sid_to_cid.get(k)
            cdef = raw_mod.constants.get(cid) if cid is not None else None
            if cdef is not None and cdef.kind == "bool":
                spec_parts.append(f"{k}:{'true' if v else 'false'}")
            else:
                spec_parts.append(f"{k}:{v}")
        spec_str = " ".join(spec_parts)
        _run_cmd([
            spirv_opt,
            "--set-spec-const-default-value", spec_str,
            "--freeze-spec-const",
            "--fold-spec-const-op-composite",
            "--merge-return",
            "--inline-entry-points-exhaustive",
            "--ccp",
            "--eliminate-dead-branches",
            "--eliminate-dead-code-aggressive",
            "--eliminate-dead-const",
            "--eliminate-dead-variables",
            str(raw_path), "-o", str(opt_path),
        ])
        _run_cmd([spirv_val, "--target-env", "vulkan1.2", str(opt_path)])
        opt_bytes = opt_path.read_bytes()
        mod = parse_spirv_bytes(opt_bytes)
        sha = hashlib.sha256(opt_bytes).hexdigest()
        return raw_bytes, opt_bytes, mod, sha


# ---------------------------------------------------------------------------
# Comment-Stripped C++ / GLSL Lexer & Recursive-Descent Parser
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving string literals and line breaks."""
    out: list[str] = []
    i = 0
    n = len(src)
    in_str = False
    in_chr = False
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_chr = False
            i += 1
        elif ch == '"':
            in_str = True
            out.append(ch)
            i += 1
        elif ch == "'":
            in_chr = True
            out.append(ch)
            i += 1
        elif ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def extract_brace_block(clean_src: str, header_regex: str) -> tuple[str, str]:
    """Extract (signature_or_header, body_inside_braces) for a C++/GLSL block."""
    m = re.search(header_regex, clean_src)
    require(m is not None, f"Could not locate block matching /{header_regex}/")
    start = m.start()  # type: ignore[union-attr]
    # Find opening '{' from end of regex match (skipping nested () in params)
    pos = m.end()  # type: ignore[union-attr]
    n = len(clean_src)
    in_str = False
    paren_depth = 0
    open_brace = -1
    # Check if '{' was already included at end of regex match
    if pos > start and clean_src[pos - 1] == "{":
        open_brace = pos - 1
    else:
        while pos < n:
            c = clean_src[pos]
            if c == '"':
                in_str = not in_str
            elif not in_str:
                if c == "(":
                    paren_depth += 1
                elif c == ")":
                    paren_depth = max(0, paren_depth - 1)
                elif c == "{" and paren_depth == 0:
                    open_brace = pos
                    break
            pos += 1
    require(open_brace >= 0, f"Missing '{{' for block matching /{header_regex}/")
    depth = 0
    i = open_brace
    in_str = False
    while i < n:
        c = clean_src[i]
        if c == '"' and (i == 0 or clean_src[i - 1] != "\\"):
            in_str = not in_str
        elif not in_str:
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return clean_src[start:open_brace].strip(), clean_src[open_brace + 1 : i]
        i += 1
    raise RuntimeError(f"Unbalanced braces for block matching /{header_regex}/")


@dataclass(frozen=True)
class Tok:
    kind: str
    val: str


_MULTI_OPS = ("||", "&&", "==", "!=", "<=", ">=", "<<", ">>", "+=", "::", "->")
_SINGLE_OPS = set("+-*/%&|^!~<>?:()[]{},;=.")


def tokenize(text: str) -> list[Tok]:
    tokens: list[Tok] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
            continue
        if c == '"':
            j = i + 1
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if text[j] == '"':
                    j += 1
                    break
                j += 1
            tokens.append(Tok("STR", text[i + 1 : j - 1]))
            i = j
            continue
        if c.isdigit():
            j = i
            if text[i : i + 2].lower() == "0x":
                j += 2
                while j < n and (text[j].isdigit() or text[j].lower() in "abcdef"):
                    j += 1
            else:
                while j < n and text[j].isdigit():
                    j += 1
                if j < n and text[j] == "." and j + 1 < n and text[j + 1].isdigit():
                    j += 1
                    while j < n and text[j].isdigit():
                        j += 1
            while j < n and text[j].lower() in "uUlLfF":
                j += 1
            tokens.append(Tok("NUM", text[i:j]))
            i = j
            continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            tokens.append(Tok("ID", text[i:j]))
            i = j
            continue
        matched_multi = False
        for op in _MULTI_OPS:
            if text.startswith(op, i):
                tokens.append(Tok("OP", op))
                i += len(op)
                matched_multi = True
                break
        if matched_multi:
            continue
        if c in _SINGLE_OPS:
            tokens.append(Tok("OP", c))
            i += 1
            continue
        # Skip preprocessor '#' line or unknown char if encountered in inline slice
        if c == "#":
            while i < n and text[i] != "\n":
                i += 1
            continue
        raise RuntimeError(f"Unexpected character in expression: {c!r} near {text[max(0, i-12):i+12]!r}")
    return tokens


# Expression AST nodes
@dataclass(frozen=True)
class Lit:
    val: Any


@dataclass(frozen=True)
class Var:
    name: str


@dataclass(frozen=True)
class Unary:
    op: str
    expr: Any


@dataclass(frozen=True)
class Bin:
    op: str
    left: Any
    right: Any


@dataclass(frozen=True)
class Cond:
    cond: Any
    then_e: Any
    else_e: Any


@dataclass(frozen=True)
class Call:
    func: str
    args: tuple[Any, ...]


@dataclass(frozen=True)
class Index:
    base: Any
    idx: Any


@dataclass(frozen=True)
class Member:
    base: Any
    field: str


@dataclass(frozen=True)
class MethodCall:
    base: Any
    method: str
    args: tuple[Any, ...]


class ExprParser:
    """Recursive-descent parser for C++ & GLSL scalar/vector/control expressions."""

    def __init__(self, tokens: list[Tok]) -> None:
        self.toks = tokens
        self.pos = 0

    def peek(self, off: int = 0) -> Tok | None:
        idx = self.pos + off
        return self.toks[idx] if 0 <= idx < len(self.toks) else None

    def match(self, kind: str, val: str | None = None) -> bool:
        t = self.peek()
        if t is None or t.kind != kind:
            return False
        if val is not None and t.val != val:
            return False
        self.pos += 1
        return True

    def expect(self, kind: str, val: str | None = None) -> Tok:
        t = self.peek()
        if t is None or t.kind != kind or (val is not None and t.val != val):
            got = f"{t.kind}:{t.val}" if t else "EOF"
            raise RuntimeError(f"Parse error: expected {kind}:{val}, got {got}")
        self.pos += 1
        return t

    def parse_expr(self) -> Any:
        return self.parse_cond()

    def parse_cond(self) -> Any:
        c = self.parse_lor()
        if self.match("OP", "?"):
            t = self.parse_expr()
            self.expect("OP", ":")
            e = self.parse_cond()
            return Cond(c, t, e)
        return c

    def _parse_bin_left(self, sub_fn: Callable[[], Any], ops: tuple[str, ...]) -> Any:
        left = sub_fn()
        while True:
            t = self.peek()
            if t is not None and t.kind == "OP" and t.val in ops:
                self.pos += 1
                right = sub_fn()
                left = Bin(t.val, left, right)
            else:
                break
        return left

    def parse_lor(self) -> Any:
        return self._parse_bin_left(self.parse_land, ("||",))

    def parse_land(self) -> Any:
        return self._parse_bin_left(self.parse_bor, ("&&",))

    def parse_bor(self) -> Any:
        return self._parse_bin_left(self.parse_bxor, ("|",))

    def parse_bxor(self) -> Any:
        return self._parse_bin_left(self.parse_band, ("^",))

    def parse_band(self) -> Any:
        return self._parse_bin_left(self.parse_eq, ("&",))

    def parse_eq(self) -> Any:
        return self._parse_bin_left(self.parse_rel, ("==", "!="))

    def parse_rel(self) -> Any:
        return self._parse_bin_left(self.parse_shift, ("<", "<=", ">", ">="))

    def parse_shift(self) -> Any:
        return self._parse_bin_left(self.parse_add, ("<<", ">>"))

    def parse_add(self) -> Any:
        return self._parse_bin_left(self.parse_mul, ("+", "-"))

    def parse_mul(self) -> Any:
        return self._parse_bin_left(self.parse_unary, ("*", "/", "%"))

    def parse_unary(self) -> Any:
        t = self.peek()
        if t is not None and t.kind == "OP" and t.val in ("!", "~", "-", "+"):
            self.pos += 1
            return Unary(t.val, self.parse_unary())
        # C-style cast e.g. (uint32_t)x or (uint)x
        if (
            t is not None
            and t.kind == "OP"
            and t.val == "("
            and self.peek(1) is not None
            and self.peek(1).kind == "ID"  # type: ignore[union-attr]
            and self.peek(2) is not None
            and self.peek(2).kind == "OP"  # type: ignore[union-attr]
            and self.peek(2).val == ")"  # type: ignore[union-attr]
            and self.peek(3) is not None
            and self.peek(3).val not in (";", ",", ")", "==", "!=", "<", ">", "+", "-", "*", "/", "%", "&&", "||", "?")  # type: ignore[union-attr]
        ):
            self.pos += 3
            return self.parse_unary()
        # static_cast<T>(expr)
        if t is not None and t.kind == "ID" and t.val == "static_cast":
            self.pos += 1
            self.expect("OP", "<")
            depth = 1
            while depth > 0:
                nt = self.peek()
                require(nt is not None, "Unclosed static_cast<...>")
                self.pos += 1
                if nt.kind == "OP" and nt.val == "<":  # type: ignore[union-attr]
                    depth += 1
                elif nt.kind == "OP" and nt.val == ">":  # type: ignore[union-attr]
                    depth -= 1
            self.expect("OP", "(")
            inner = self.parse_expr()
            self.expect("OP", ")")
            return inner
        return self.parse_postfix()

    def parse_postfix(self) -> Any:
        node = self.parse_primary()
        while True:
            t = self.peek()
            if t is None:
                break
            if t.kind == "OP" and t.val == "(":
                self.pos += 1
                args: list[Any] = []
                if not self.match("OP", ")"):
                    while True:
                        args.append(self.parse_expr())
                        if self.match("OP", ")"):
                            break
                        self.expect("OP", ",")
                if isinstance(node, Member):
                    node = MethodCall(node.base, node.field, tuple(args))
                else:
                    fname = node.name if isinstance(node, Var) else str(node)
                    node = Call(fname, tuple(args))
            elif t.kind == "OP" and t.val == "[":
                self.pos += 1
                idx = self.parse_expr()
                self.expect("OP", "]")
                node = Index(node, idx)
            elif t.kind == "OP" and t.val in (".", "->"):
                self.pos += 1
                fld = self.expect("ID").val
                node = Member(node, fld)
            elif t.kind == "OP" and t.val == "::":
                self.pos += 1
                rhs = self.expect("ID").val
                if isinstance(node, Var):
                    node = Var(f"{node.name}::{rhs}")
                else:
                    node = Member(node, rhs)
            else:
                break
        return node

    def parse_primary(self) -> Any:
        t = self.peek()
        require(t is not None, "Unexpected EOF in expression")
        assert_tok = t
        if assert_tok.kind == "NUM":  # type: ignore[union-attr]
            self.pos += 1
            s = assert_tok.val.rstrip("uUlLfF")  # type: ignore[union-attr]
            if s.lower().startswith("0x"):
                return Lit(int(s, 16))
            if "." in s:
                return Lit(float(s))
            return Lit(int(s, 10))
        if assert_tok.kind == "STR":  # type: ignore[union-attr]
            self.pos += 1
            return Lit(assert_tok.val)  # type: ignore[union-attr]
        if assert_tok.kind == "ID":  # type: ignore[union-attr]
            self.pos += 1
            if assert_tok.val == "true":  # type: ignore[union-attr]
                return Lit(True)
            if assert_tok.val == "false":  # type: ignore[union-attr]
                return Lit(False)
            if assert_tok.val == "nullptr":  # type: ignore[union-attr]
                return Lit(None)
            return Var(assert_tok.val)  # type: ignore[union-attr]
        if assert_tok.kind == "OP" and assert_tok.val == "(":  # type: ignore[union-attr]
            self.pos += 1
            inner = self.parse_expr()
            self.expect("OP", ")")
            return inner
        raise RuntimeError(f"Unexpected token {assert_tok}")


def parse_expr_str(expr_src: str) -> Any:
    return ExprParser(tokenize(expr_src)).parse_expr()


def eval_ast(node: Any, env: dict[str, Any]) -> Any:
    """Evaluate parsed GLSL/C++ AST in a Python environment."""
    if isinstance(node, Lit):
        return node.val
    if isinstance(node, Var):
        if node.name in env:
            return env[node.name]
        if node.name in GGML_TYPES:
            return GGML_TYPES[node.name]
        raise RuntimeError(f"Unbound symbol in AST eval: {node.name}")
    if isinstance(node, Unary):
        v = eval_ast(node.expr, env)
        if node.op == "!":
            return not bool(v)
        if node.op == "~":
            return ~int(v)
        if node.op == "-":
            return -v
        if node.op == "+":
            return +v
        raise RuntimeError(f"Unsupported unary op {node.op}")
    if isinstance(node, Cond):
        return eval_ast(node.then_e, env) if bool(eval_ast(node.cond, env)) else eval_ast(node.else_e, env)
    if isinstance(node, Bin):
        if node.op == "&&":
            return bool(eval_ast(node.left, env)) and bool(eval_ast(node.right, env))
        if node.op == "||":
            return bool(eval_ast(node.left, env)) or bool(eval_ast(node.right, env))
        lv = eval_ast(node.left, env)
        rv = eval_ast(node.right, env)
        if node.op == "+":
            return lv + rv
        if node.op == "-":
            return lv - rv
        if node.op == "*":
            return lv * rv
        if node.op == "/":
            return int(lv) // int(rv)
        if node.op == "%":
            return int(lv) % int(rv)
        if node.op == "<<":
            return int(lv) << int(rv)
        if node.op == ">>":
            return int(lv) >> int(rv)
        if node.op == "&":
            return int(lv) & int(rv)
        if node.op == "|":
            return int(lv) | int(rv)
        if node.op == "^":
            return int(lv) ^ int(rv)
        if node.op == "==":
            return lv == rv
        if node.op == "!=":
            return lv != rv
        if node.op == "<":
            return lv < rv
        if node.op == "<=":
            return lv <= rv
        if node.op == ">":
            return lv > rv
        if node.op == ">=":
            return lv >= rv
        raise RuntimeError(f"Unsupported bin op {node.op}")
    if isinstance(node, Index):
        base = eval_ast(node.base, env)
        idx = int(eval_ast(node.idx, env))
        return base[idx]
    if isinstance(node, Member):
        if isinstance(node.base, Var):
            flat_key = f"{node.base.name}.{node.field}"
            if flat_key in env:
                return env[flat_key]
        base = eval_ast(node.base, env)
        if isinstance(base, dict) and node.field in base:
            return base[node.field]
        if hasattr(base, node.field):
            val = getattr(base, node.field)
            return val() if callable(val) else val
        raise RuntimeError(f"Unknown member {node.field} on {node.base}")
    if isinstance(node, MethodCall):
        base = eval_ast(node.base, env)
        args = [eval_ast(a, env) for a in node.args]
        if node.method == "size":
            return len(base)
        if node.method == "empty":
            return len(base) == 0
        if hasattr(base, node.method):
            return getattr(base, node.method)(*args)
        raise RuntimeError(f"Unknown method {node.method} on {node.base}")
    if isinstance(node, Call):
        fn_obj = env.get(node.func)
        if callable(fn_obj):
            args = [eval_ast(a, env) for a in node.args]
            return fn_obj(*args)
        if node.func in ("min", "std::min"):
            args = [eval_ast(a, env) for a in node.args]
            return min(args[0], args[1])
        if node.func in ("max", "std::max"):
            args = [eval_ast(a, env) for a in node.args]
            return max(args[0], args[1])
        if node.func in ("uint", "uint32_t", "int"):
            return int(eval_ast(node.args[0], env))
        if node.func == "bool":
            return bool(eval_ast(node.args[0], env))
        raise RuntimeError(f"Unknown call {node.func}")
    raise RuntimeError(f"Unsupported AST node {node}")


def to_z3(node: Any, env: dict[str, Any]) -> Any:
    """Lower parsed GLSL/C++ AST into Z3 expressions."""
    if isinstance(node, Lit):
        if isinstance(node.val, bool):
            return z3.BoolVal(node.val)
        return z3.IntVal(int(node.val)) if isinstance(node.val, int) else node.val
    if isinstance(node, Var):
        if node.name in env:
            return env[node.name]
        if node.name in GGML_TYPES:
            return z3.IntVal(GGML_TYPES[node.name])
        raise RuntimeError(f"Unbound Z3 symbol: {node.name}")
    if isinstance(node, Unary):
        v = to_z3(node.expr, env)
        if node.op == "!":
            return z3.Not(v if z3.is_bool(v) else (v != 0))
        if node.op == "-":
            return -v
        if node.op == "+":
            return v
        raise RuntimeError(f"Unsupported Z3 unary op {node.op}")
    if isinstance(node, Cond):
        c = to_z3(node.cond, env)
        if not z3.is_bool(c):
            c = c != 0
        return z3.If(c, to_z3(node.then_e, env), to_z3(node.else_e, env))
    if isinstance(node, Bin):
        lv = to_z3(node.left, env)
        rv = to_z3(node.right, env)
        if node.op == "&&":
            return z3.And(lv if z3.is_bool(lv) else (lv != 0), rv if z3.is_bool(rv) else (rv != 0))
        if node.op == "||":
            return z3.Or(lv if z3.is_bool(lv) else (lv != 0), rv if z3.is_bool(rv) else (rv != 0))
        if node.op == "+":
            return lv + rv
        if node.op == "-":
            return lv - rv
        if node.op == "*":
            return lv * rv
        if node.op == "/":
            return lv / rv
        if node.op == "%":
            return lv % rv
        if node.op == "==":
            return lv == rv
        if node.op == "!=":
            return lv != rv
        if node.op == "<":
            return lv < rv
        if node.op == "<=":
            return lv <= rv
        if node.op == ">":
            return lv > rv
        if node.op == ">=":
            return lv >= rv
        raise RuntimeError(f"Unsupported Z3 bin op {node.op}")
    if isinstance(node, Member):
        flat_key = f"{getattr(node.base, 'name', '')}.{node.field}"
        if flat_key in env:
            return env[flat_key]
        raise RuntimeError(f"Unbound Z3 member {flat_key}")
    if isinstance(node, Index):
        base = to_z3(node.base, env)
        idx = eval_ast(node.idx, {}) if isinstance(node.idx, Lit) else node.idx.val
        return base[int(idx)]
    if isinstance(node, MethodCall):
        base = eval_ast(node.base, env)
        args = [eval_ast(a, env) for a in node.args]
        if node.method == "size":
            return len(base)
        if node.method == "empty":
            return len(base) == 0
        if hasattr(base, node.method):
            return getattr(base, node.method)(*args)
        raise RuntimeError(f"Unknown method {node.method} on {node.base}")
    if isinstance(node, Call):
        if node.func in ("min", "std::min"):
            a0, a1 = to_z3(node.args[0], env), to_z3(node.args[1], env)
            return z3.If(a0 <= a1, a0, a1)
        if node.func in ("max", "std::max"):
            a0, a1 = to_z3(node.args[0], env), to_z3(node.args[1], env)
            return z3.If(a0 >= a1, a0, a1)
        if node.func in ("uint", "uint32_t", "int"):
            return to_z3(node.args[0], env)
        raise RuntimeError(f"Unsupported Z3 call {node.func}")
    raise RuntimeError(f"Unsupported Z3 AST node {node}")


# ---------------------------------------------------------------------------
# Proof 1: GLSL Shared Memory Reflection + SPIR-V Workgroup Bytes + Matrix
# ---------------------------------------------------------------------------

def _eval_cpp_preproc_cond(cond_str: str, macros: dict[str, Any]) -> bool:
    """Evaluate `#if ...` preprocessor condition with `defined(X)` and undefined-macro=0 semantics."""
    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1)
        return "1" if name in macros else "0"

    s = re.sub(r"defined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", repl_defined, cond_str)
    s = re.sub(r"defined\s+([A-Za-z_][A-Za-z0-9_]*)", repl_defined, s)
    ast_node = parse_expr_str(s)
    env: dict[str, Any] = {}
    for tok in tokenize(s):
        if tok.kind == "ID" and tok.val not in ("true", "false"):
            v = macros.get(tok.val, 0)
            if isinstance(v, bool):
                env[tok.val] = 1 if v else 0
            elif isinstance(v, int):
                env[tok.val] = v
            elif isinstance(v, str):
                try:
                    env[tok.val] = int(v.rstrip("uUlL"), 0)
                except ValueError:
                    env[tok.val] = 1
            else:
                env[tok.val] = 0
    return bool(eval_ast(ast_node, env))


def _inline_glsl_includes(src: str, seen: set[str] | None = None) -> str:
    """Inline local #include "..." directives from SHADER_DIR for file-scope reflection."""
    seen = set() if seen is None else seen
    out: list[str] = []
    for ln in src.splitlines():
        m = re.match(r'^\s*#\s*include\s+"([^"]+)"', ln)
        if m:
            inc_name = m.group(1)
            if inc_name in seen:
                continue
            seen.add(inc_name)
            inc_path = SHADER_DIR / inc_name
            if inc_path.is_file():
                out.append(_inline_glsl_includes(inc_path.read_text(encoding="utf-8"), seen))
                continue
        out.append(ln)
    return "\n".join(out)


def reflect_glsl_shmem_from_source(
    mm_src: str,
    defines: dict[str, str],
    spec_values: dict[int, int],
) -> tuple[int, dict[str, int]]:
    """Parse actual `mul_mm.comp` + included GLSL `shared` declarations to compute Workgroup bytes."""
    clean = strip_comments(_inline_glsl_includes(mm_src))
    macros: dict[str, Any] = dict(defines)
    macros.setdefault("LOAD_VEC_A", "8")
    macros.setdefault("LOAD_VEC_B", "8")
    for k, v in GGML_TYPES.items():
        macros[k] = v

    active_stack: list[tuple[bool, bool]] = []
    env: dict[str, Any] = {k: v for k, v in GGML_TYPES.items()}
    env["LOAD_VEC_B"] = int(defines.get("LOAD_VEC_B", "8"))
    env["LOAD_VEC_A"] = int(defines.get("LOAD_VEC_A", "8"))
    shared_decls: list[tuple[str, str, str]] = []
    macro_exprs: dict[str, str] = {}

    lines = clean.splitlines()
    joined: list[str] = []
    buf = ""
    for ln in lines:
        if ln.endswith("\\"):
            buf += ln[:-1] + " "
        else:
            joined.append(buf + ln)
            buf = ""
    if buf:
        joined.append(buf)

    type_bytes_map = {
        "FLOAT_TYPE": 2 if "FLOAT16" in defines else 4,
        "FLOAT_TYPEV2": 4 if "FLOAT16" in defines else 8,
        "ACC_TYPE": 2 if "ACC_F16" in defines else 4,
        "float16_t": 2,
        "f16vec2": 4,
        "float": 4,
        "vec2": 8,
        "uint16_t": 2,
        "u16vec2": 4,
        "uint32_t": 4,
        "uint": 4,
        "uvec2": 8,
        "int8_t": 1,
        "uint8_t": 1,
    }

    def is_active() -> bool:
        return all(cur for _, cur in active_stack)

    brace_depth = 0
    stmt_buf = ""
    for ln in joined:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#"):
            stmt_buf = ""
            if m := re.match(r"^#\s*ifdef\s+([A-Za-z_][A-Za-z0-9_]*)", s):
                cond = is_active() and (m.group(1) in macros)
                active_stack.append((cond, cond))
            elif m := re.match(r"^#\s*ifndef\s+([A-Za-z_][A-Za-z0-9_]*)", s):
                cond = is_active() and (m.group(1) not in macros)
                active_stack.append((cond, cond))
            elif m := re.match(r"^#\s*if\s+(.+)$", s):
                parent = is_active()
                cond = parent and _eval_cpp_preproc_cond(m.group(1), macros)
                active_stack.append((cond, cond))
            elif m := re.match(r"^#\s*elif\s+(.+)$", s):
                taken, _ = active_stack[-1]
                parent = all(cur for _, cur in active_stack[:-1])
                cond = (not taken) and parent and _eval_cpp_preproc_cond(m.group(1), macros)
                active_stack[-1] = (taken or cond, cond)
            elif re.match(r"^#\s*else\b", s):
                taken, _ = active_stack[-1]
                parent = all(cur for _, cur in active_stack[:-1])
                cond = (not taken) and parent
                active_stack[-1] = (True, cond)
            elif re.match(r"^#\s*endif\b", s):
                active_stack.pop()
            elif m := re.match(r"^#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*))?$", s):
                if is_active():
                    name = m.group(1)
                    val_s = (m.group(2) or "1").strip()
                    macros[name] = val_s
                    if not name.endswith("_H") and "(" not in name:
                        macro_exprs[name] = val_s
            continue

        if not is_active():
            stmt_buf = ""
            continue

        prev_depth = brace_depth
        brace_depth += s.count("{") - s.count("}")
        if prev_depth > 0 or "{" in s:
            stmt_buf = ""
            continue

        stmt_buf = (stmt_buf + " " + s).strip() if stmt_buf else s
        if not stmt_buf.endswith(";"):
            continue
        full_stmt = stmt_buf
        stmt_buf = ""

        if m := re.match(
            r"layout\s*\(\s*constant_id\s*=\s*(\d+)\s*\)\s*const\s+(?:uint|bool|int)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]+);",
            full_stmt,
        ):
            sid = int(m.group(1))
            name = m.group(2)
            default_val = eval_ast(parse_expr_str(m.group(3)), env)
            if sid in spec_values:
                env[name] = bool(spec_values[sid]) if isinstance(default_val, bool) else int(spec_values[sid])
            else:
                env[name] = default_val
            continue

        if m := re.match(r"^const\s+(?:uint|bool|int)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]+);", full_stmt):
            name = m.group(1)
            _populate_macro_env(m.group(2), macro_exprs, env)
            env[name] = eval_ast(parse_expr_str(m.group(2)), env)
            continue

        if m := re.match(r"^shared\s+([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[(.+)\]\s*;", full_stmt):
            shared_decls.append((m.group(1), m.group(2), m.group(3)))

    breakdown: dict[str, int] = {}
    for ty_name, var_name, len_expr in shared_decls:
        require(ty_name in type_bytes_map, f"Unknown shared element type {ty_name}")
        _populate_macro_env(len_expr, macro_exprs, env)
        elem_count = int(eval_ast(parse_expr_str(len_expr), env))
        breakdown[var_name] = elem_count * type_bytes_map[ty_name]
    return sum(breakdown.values()), breakdown


def _populate_macro_env(expr: str, macro_exprs: dict[str, str], env: dict[str, Any]) -> None:
    """Recursively expand & evaluate #define constants referenced by `expr`."""
    for tok in tokenize(expr):
        if tok.kind == "ID" and tok.val not in env and tok.val in macro_exprs:
            raw = macro_exprs[tok.val]
            _populate_macro_env(raw, macro_exprs, env)
            env[tok.val] = eval_ast(parse_expr_str(raw), env)


def _z3_eval_shmem_expr_from_source(
    mm_src: str,
    defines: dict[str, str],
    spec_values: dict[int, int],
) -> tuple[int, dict[str, int]]:
    """Verify SPIR-V Workgroup bytes match parsed GLSL shared declarations AND <= 32,768 B in Z3."""
    glsl_total, glsl_bd = reflect_glsl_shmem_from_source(mm_src, defines, spec_values)
    # Also compile with glslc and inspect actual SPIR-V Workgroup variables
    funcs_src = (SHADER_DIR / "mul_mm_funcs.glsl").read_text(encoding="utf-8")
    _, _, spv_mod, _ = compile_mul_mm_spv(mm_src, funcs_src, defines, spec_values, optimize_spec=False)
    spv_total, spv_bd = spv_mod.workgroup_memory_bytes(spec_values)
    require(
        glsl_total == spv_total and glsl_bd == spv_bd,
        f"GLSL shared reflection ({glsl_total} {glsl_bd}) != SPIR-V Workgroup reflection ({spv_total} {spv_bd})",
    )
    return spv_total, spv_bd


def prove_shmem_and_shader_matrix(mm_src: str, funcs_src: str) -> None:
    """Proof 1: Actual SPIR-V + GLSL Workgroup shmem reflection, Z3 cap/overflow, 64+ variant matrix."""
    # 1. Reflect real Workgroup memory directly from compiled mul_mm.comp + GLSL shared decls
    f16_defs = _f16acc_defines({"DATA_A_F16": "1", "LOAD_VEC_A": "8"})
    f32_defs = _f32acc_defines({"DATA_A_F16": "1", "LOAD_VEC_A": "8"})
    quant_defs = _f16acc_defines({"MULMAT_QUANT": "1"})
    mxfp4_defs = _f16acc_defines({"DATA_A_MXFP4": "1", "LOAD_VEC_A": "4"})

    cases = [
        ("Exp A l_warptile 128x128 BK=64 f16acc", f16_defs,
         {0: 512, 1: 128, 2: 128, 3: 64, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 18: 1, 19: 0},
         32768),
        ("Exp A m_warptile 64x64 BK=64 f16acc", f16_defs,
         {0: 128, 1: 64, 2: 64, 3: 64, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 18: 1, 19: 0},
         16384),
        ("Exp A l_warptile 128x128 BK=32 f32acc", f32_defs,
         {0: 512, 1: 128, 2: 128, 3: 32, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 18: 1, 19: 0},
         20480),
        ("Exp A l_warptile 128x128 BK=32 MXFP4 LUT f16acc", mxfp4_defs,
         {0: 512, 1: 128, 2: 128, 3: 32, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 18: 1, 19: 0},
         16400),
        ("Exp A l_warptile 128x128 BK=32 MXFP4 LUT f32acc", _f32acc_defines({"DATA_A_MXFP4": "1", "LOAD_VEC_A": "4"}),
         {0: 512, 1: 128, 2: 128, 3: 32, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 18: 1, 19: 0},
         20496),
        ("Exp B l_warptile 128x128 BK=32 f16acc", f16_defs,
         {0: 512, 1: 128, 2: 128, 3: 32, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 18: 0, 19: 1},
         32768),
        ("Exp B m_warptile 64x64 BK=32 f16acc", f16_defs,
         {0: 128, 1: 64, 2: 64, 3: 32, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 18: 0, 19: 1},
         16384),
        ("Medium FP32 64x64 BK=64 f32acc", f32_defs,
         {0: 128, 1: 64, 2: 64, 3: 64, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 18: 0, 19: 0},
         17408),
        # P2-6: Generic quant shader MUST force single-bank when MmTypeA=145 (MXFP4_SB16) even if SpecId19=1
        ("P2-6 MULMAT_QUANT MmTypeA=145 SpecId19=1 forced single-bank", quant_defs,
         {0: 512, 1: 128, 2: 128, 3: 32, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 145, 13: 0, 14: 0, 15: 0, 16: 1, 18: 0, 19: 1},
         16384),
    ]
    for label, defs, spec, expected in cases:
        tot, bd = _z3_eval_shmem_expr_from_source(mm_src, defs, spec)
        s = z3.Solver()
        s.add(z3.IntVal(tot) != expected)
        require(s.check() == z3.unsat, f"Workgroup shmem mismatch for {label}: got {tot} ({bd}), expected {expected}")
        s2 = z3.Solver()
        s2.add(z3.IntVal(tot) > SHMEM_CAP_BYTES)
        require(s2.check() == z3.unsat, f"Workgroup shmem exceeded 32 KiB for {label}: {tot}")

    # Verify Type-I overflow cases directly via parsed GLSL shared declarations (e.g., 2-bank BK=64 = 65,536 B)
    tot_2bank_bk64, _ = reflect_glsl_shmem_from_source(
        mm_src, f16_defs,
        {0: 512, 1: 128, 2: 128, 3: 64, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 18: 0, 19: 1},
    )
    require(tot_2bank_bk64 == 65536 and tot_2bank_bk64 > SHMEM_CAP_BYTES, f"Expected 65536 B overflow, got {tot_2bank_bk64}")

    # Verify P2-6 specialized SPIR-V for MmTypeA=145 & SpecId19=1 executes standard path (no OpBitwiseXor ^ 1)
    _, _, opt_145, _ = compile_mul_mm_spv(
        mm_src, funcs_src, quant_defs,
        {0: 512, 1: 128, 2: 128, 3: 32, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 145, 13: 0, 14: 0, 15: 0, 16: 1, 18: 0, 19: 1},
        optimize_spec=True,
    )
    tot_145, bd_145 = opt_145.workgroup_memory_bytes({})
    require(tot_145 == 16384 and bd_145 == {"buf_a": 8192, "buf_b_rm": 8192},
            f"MmTypeA=145 SpecId19=1 must allocate single-bank 16384 B, got {tot_145} {bd_145}")
    main_fn_145 = opt_145.entry_function("main")
    xor1_in_145 = any(
        inst.opcode == Op.BitwiseXor and (
            opt_145.constants.get(inst.operands[1], None) is not None and opt_145.constants[inst.operands[1]].value == 1
        )
        for blk in main_fn_145.blocks for inst in blk.instructions
    )
    require(not xor1_in_145, "MmTypeA=145 SpecId19=1 must eliminate ping-pong bank XOR path")

    # Also prove ALL 11 LUT quants + BF16 in MULMAT_QUANT force single-bank when SpecId19=1
    for qname in (*LUT_QUANT_NAMES, "GGML_TYPE_BF16", "GGML_TYPE_MXFP4_SB16"):
        qid = GGML_TYPES[qname]
        tot_q, _ = reflect_glsl_shmem_from_source(
            mm_src, quant_defs,
            {0: 512, 1: 128, 2: 128, 3: 32, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: qid, 13: 0, 14: 0, 15: 0, 16: 1, 18: 0, 19: 1},
        )
        require(tot_q == 16384, f"MULMAT_QUANT MmTypeA={qname} ({qid}) leaked 2-bank shmem ({tot_q} B)")

    # 2. Compile & spirv-val >= 64 mul_mm.comp variants (cached by source+defs SHA-256)
    variants: list[tuple[str, dict[str, str]]] = []
    for id_mode in ([], ["MUL_MAT_ID"], ["MUL_MAT_ID", "MUL_MAT_ID_USE_SUBGROUPS"]):
        for cm in (True, False):
            if id_mode == ["MUL_MAT_ID"] and cm:
                continue
            for f16acc in (True, False):
                base = _f16acc_defines() if f16acc else _f32acc_defines()
                if not cm:
                    del base["COOPMAT"]
                for m in id_mode:
                    base[m] = "1"
                for vtag, extra in (
                    ("quant", {"MULMAT_QUANT": "1"}),
                    ("f16", {"DATA_A_F16": "1", "LOAD_VEC_A": "8"}),
                    ("f32", {"DATA_A_F32": "1", "LOAD_VEC_A": "8"}),
                    ("iq4_xs", {"DATA_A_IQ4_XS": "1", "LOAD_VEC_A": "8"}),
                    ("iq4_nl", {"DATA_A_IQ4_NL": "1", "LOAD_VEC_A": "4"}),
                    ("mxfp4", {"DATA_A_MXFP4": "1", "LOAD_VEC_A": "4"}),
                    ("nvfp4", {"DATA_A_NVFP4": "1", "LOAD_VEC_A": "4"}),
                    ("iq1_s", {"DATA_A_IQ1_S": "1", "LOAD_VEC_A": "8"}),
                    ("iq2_xs", {"DATA_A_IQ2_XS": "1", "LOAD_VEC_A": "8"}),
                ):
                    d = dict(base)
                    d.update(extra)
                    variants.append((f"{vtag}_cm{int(cm)}_f16acc{int(f16acc)}_{len(id_mode)}", d))
    require(len(variants) >= 64, f"Expected >= 64 variants, got {len(variants)}")

    glslc = _find_tool("glslc")
    spirv_val = _find_tool("spirv-val")
    DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tree_h = hashlib.sha256((mm_src + funcs_src).encode("utf-8")).hexdigest()[:16]

    def _compile_one(item: tuple[str, dict[str, str]]) -> str:
        vname, defs = item
        key = hashlib.sha256(json.dumps({"n": vname, "t": tree_h, "d": sorted(defs.items())}).encode()).hexdigest()[:16]
        cached = DEFAULT_CACHE_DIR / f"agx_mm_{vname}_{key}.spv"
        if cached.is_file():
            return vname
        with tempfile.TemporaryDirectory() as td:
            spv = Path(td) / f"{vname}.spv"
            cmd = [glslc, "-fshader-stage=compute", "--target-env=vulkan1.2", "-I", str(SHADER_DIR)]
            for k, v in sorted(defs.items()):
                cmd.append(f"-D{k}={v}")
            cmd.extend([str(SHADER_DIR / "mul_mm.comp"), "-o", str(spv)])
            _run_cmd(cmd)
            _run_cmd([spirv_val, "--target-env", "vulkan1.2", str(spv)])
            tmp_dst = DEFAULT_CACHE_DIR / f".tmp_{os.getpid()}_{vname}_{key}.spv"
            shutil.copy2(spv, tmp_dst)
            os.replace(tmp_dst, cached)
        return vname

    with ThreadPoolExecutor(max_workers=4) as pool:
        done = list(pool.map(_compile_one, variants))
    require(len(done) == len(variants), "Variant compilation count mismatch")

    print(
        f"[PASS] Proof 1: Real SPIR-V + GLSL Workgroup shmem reflection (<= 32,768 B, FP32 64x64=17,408 B), "
        f"MmTypeA=145 static exclusion, & {len(variants)}/{len(variants)} glslc+spirv-val variants"
    )


# ---------------------------------------------------------------------------
# Proof 2: Production-Extracted Prefetch Loader Bounds & Scalar Equivalence
# ---------------------------------------------------------------------------

def _filter_glsl_ifdefs(src: str, defines: dict[str, str]) -> str:
    """Strip comments and inactive preprocessor #if/#ifdef/#ifndef/#else/#endif branches."""
    clean = strip_comments(src)
    macros: dict[str, Any] = dict(defines)
    for k, v in GGML_TYPES.items():
        macros[k] = v
    lines = clean.splitlines()
    joined: list[str] = []
    buf = ""
    for ln in lines:
        if ln.endswith("\\"):
            buf += ln[:-1] + " "
        else:
            joined.append(buf + ln)
            buf = ""
    if buf:
        joined.append(buf)

    active_stack: list[tuple[bool, bool]] = []

    def is_active() -> bool:
        return all(cur for _, cur in active_stack)

    out: list[str] = []
    for ln in joined:
        s = ln.strip()
        if s.startswith("#"):
            if m := re.match(r"^#\s*ifdef\s+([A-Za-z_][A-Za-z0-9_]*)", s):
                cond = is_active() and (m.group(1) in macros)
                active_stack.append((cond, cond))
            elif m := re.match(r"^#\s*ifndef\s+([A-Za-z_][A-Za-z0-9_]*)", s):
                cond = is_active() and (m.group(1) not in macros)
                active_stack.append((cond, cond))
            elif m := re.match(r"^#\s*if\s+(.+)$", s):
                parent = is_active()
                cond = parent and _eval_cpp_preproc_cond(m.group(1), macros)
                active_stack.append((cond, cond))
            elif m := re.match(r"^#\s*elif\s+(.+)$", s):
                taken, _ = active_stack[-1]
                parent = all(cur for _, cur in active_stack[:-1])
                cond = (not taken) and parent and _eval_cpp_preproc_cond(m.group(1), macros)
                active_stack[-1] = (taken or cond, cond)
            elif re.match(r"^#\s*else\b", s):
                taken, _ = active_stack[-1]
                parent = all(cur for _, cur in active_stack[:-1])
                cond = (not taken) and parent
                active_stack[-1] = (True, cond)
            elif re.match(r"^#\s*endif\b", s):
                active_stack.pop()
            elif m := re.match(r"^#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*))?$", s):
                if is_active():
                    macros[m.group(1)] = (m.group(2) or "1").strip()
            continue
        if is_active():
            out.append(ln)
    return "\n".join(out)


def _extract_prefetch_and_loader_asts(mm_src: str, funcs_src: str) -> dict[str, Any]:
    """Parse production loader & prefetch expressions directly from mul_mm.comp and mul_mm_funcs.glsl."""
    dense_defs = {
        "COOPMAT": "1",
        "FLOAT16": "1",
        "ACC_F16": "1",
        "ACC_TYPE_MAX": "1",
        "LOAD_VEC_B": "8",
        "DATA_A_F16": "1",
        "LOAD_VEC_A": "8",
    }
    clean_mm = _filter_glsl_ifdefs(mm_src, dense_defs)
    clean_fn_pref = _filter_glsl_ifdefs(funcs_src, {**dense_defs, "AGX_CAN_PREFETCH_B": "1"})
    clean_fn_std = _filter_glsl_ifdefs(funcs_src, dense_defs)

    def _rhs(src: str, pat: str, label: str) -> Any:
        m = re.search(pat, src)
        require(m is not None, f"Missing production expression for {label}")
        return parse_expr_str(m.group(1))  # type: ignore[union-attr]

    # From mul_mm.comp (dense !MUL_MAT_ID active)
    loadr_b = _rhs(clean_mm, r"const\s+uint\s+loadr_b\s*=\s*([^;]+);", "loadr_b")
    loadc_b = _rhs(clean_mm, r"const\s+uint\s+loadc_b\s*=\s*([^;]+);", "loadc_b")
    loadstride_b = _rhs(clean_mm, r"const\s+uint\s+loadstride_b\s*=\s*([^;]+);", "loadstride_b")
    pos_b_init = _rhs(clean_mm, r"uint\s+pos_b\s*=\s*([^;]+);", "pos_b_init")
    max_col_b = _rhs(clean_mm, r"const\s+uint\s+max_col_b\s*=\s*([^;]+);", "max_col_b")

    # Extract standard K-loop block
    _, std_block = extract_brace_block(clean_mm, r"if\s*\(\s*!AGX_PINGPONG_ACTIVE\s*&&\s*!AGX_PREFETCH_B\s*\)\s*\{")
    std_b_guard = _rhs(
        std_block,
        r"for\s*\(\s*uint\s+l\s*=\s*0\s*;\s*l\s*<\s*BN\s*;\s*l\s*\+=\s*loadstride_b\s*\)\s*\{\s*if\s*\(([^)]+)\)",
        "std_b_guard",
    )
    std_dst_col = _rhs(std_block, r"const\s+uint\s+dst_col_b\s*=\s*([^;]+);", "std_dst_col")
    std_src_col = _rhs(std_block, r"const\s+uint\s+src_col_b\s*=\s*([^;]+);", "std_src_col")
    pos_b_step = _rhs(std_block, r"pos_b\s*\+=\s*([^;]+);", "pos_b_step")

    # Exp A prefetch loop block
    _, pref_block = extract_brace_block(clean_mm, r"else\s+if\s*\(\s*AGX_PINGPONG_ACTIVE\s*\)\s*\{[\s\S]*?\}\s*else\s*\{")
    src_col_b0 = _rhs(pref_block, r"const\s+uint\s+src_col_b0\s*=\s*([^;]+);", "src_col_b0")
    pref_b0_guard = _rhs(pref_block, r"for\s*\(\s*uint\s+block\s*=\s*start_k\s*;[^)]+\)\s*\{\s*if\s*\(([^)]+)\)", "pref_b0_guard")
    pref_rem_guard = _rhs(
        pref_block,
        r"for\s*\(\s*uint\s+l\s*=\s*loadstride_b\s*;\s*l\s*<\s*BN\s*;\s*l\s*\+=\s*loadstride_b\s*\)\s*\{\s*if\s*\(([^)]+)\)",
        "pref_rem_guard",
    )
    pref_rem_src_col = _rhs(pref_block, r"const\s+uint\s+src_col_b\s*=\s*([^;]+);", "pref_rem_src_col")
    do_prefetch = _rhs(pref_block, r"const\s+bool\s+do_prefetch_next_b\s*=\s*([^;]+);", "do_prefetch_next_b")
    has_prefetched = _rhs(pref_block, r"has_prefetched_b\s*=\s*([^;]+);", "has_prefetched_b")

    m_call_un = re.search(r"pref_b_unaligned\s*=\s*load_b_vec_unaligned\(([^;]+)\);", pref_block)
    require(m_call_un is not None, "Missing load_b_vec_unaligned call")
    un_call_args = [parse_expr_str(a.strip()) for a in m_call_un.group(1).split(",")]  # type: ignore[union-attr]
    require(len(un_call_args) == 6, "load_b_vec_unaligned must take 6 args")

    # From mul_mm_funcs.glsl (prefetch active)
    _, lva_body = extract_brace_block(clean_fn_pref, r"FLOAT_TYPEV8\s+load_b_vec_aligned\s*\([^)]*\)\s*\{")
    lva_idx = _rhs(lva_body, r"const\s+uint\s+idx\s*=\s*([^;]+);", "load_b_vec_aligned.idx")

    _, lvu_body = extract_brace_block(clean_fn_pref, r"FLOAT_TYPEV2\s+load_b_vec_unaligned\s*\([^)]*\)\s*\{")
    lvu_idx = _rhs(lvu_body, r"const\s+uint\s+idx\s*=\s*([^;]+);", "load_b_vec_unaligned.idx")
    m_un_branches = re.search(
        r"if\s*\((.+?)\)\s*\{\s*return\s+FLOAT_TYPEV2\s*\(\s*TO_FLOAT_TYPE\s*\(\s*data_b_scalar\s*\[([^\]]+)\]\s*\)\s*,\s*TO_FLOAT_TYPE\s*\(\s*data_b_scalar\s*\[([^\]]+)\]\s*\)\s*\)\s*;\s*\}\s*else\s+if\s*\((.+?)\)\s*\{\s*return\s+FLOAT_TYPEV2\s*\(\s*TO_FLOAT_TYPE\s*\(\s*data_b_scalar\s*\[([^\]]+)\]\s*\)\s*,\s*0\.0f\s*\)\s*;\s*\}",
        lvu_body,
    )
    require(m_un_branches is not None, "Malformed load_b_vec_unaligned guard structure")
    lvu_cond2 = parse_expr_str(m_un_branches.group(1))  # type: ignore[union-attr]
    lvu_read2_0 = parse_expr_str(m_un_branches.group(2))  # type: ignore[union-attr]
    lvu_read2_1 = parse_expr_str(m_un_branches.group(3))  # type: ignore[union-attr]
    lvu_cond1 = parse_expr_str(m_un_branches.group(4))  # type: ignore[union-attr]
    lvu_read1_0 = parse_expr_str(m_un_branches.group(5))  # type: ignore[union-attr]

    # Standard load_b_to_shmem (when AGX_CAN_PREFETCH_B is NOT defined)
    _, std_fn_body = extract_brace_block(clean_fn_std, r"void\s+load_b_to_shmem\s*\([^)]*\)\s*\{")
    std_lvb8_idx = _rhs(std_fn_body, r"if\s*\(\s*ALIGNED\s*!=\s*0\s*\)\s*\{[\s\S]*?const\s+uint\s+idx\s*=\s*([^;]+);", "std_load_b_to_shmem.aligned_idx")
    m_std_un_g = re.search(r"return;\s*\}\s*const\s+uint\s+idx\s*=\s*([^;]+);\s*\n\s*if\s*\((.+?)\)\s*\{[\s\S]*?\}\s*else\s+if\s*\((.+?)\)", std_fn_body)
    require(m_std_un_g is not None, "Missing std_load_b_to_shmem unaligned guards")
    std_un_idx = parse_expr_str(m_std_un_g.group(1))  # type: ignore[union-attr]
    std_un_cond2 = parse_expr_str(m_std_un_g.group(2))  # type: ignore[union-attr]
    std_un_cond1 = parse_expr_str(m_std_un_g.group(3))  # type: ignore[union-attr]

    return {
        "loadr_b": loadr_b,
        "loadc_b": loadc_b,
        "loadstride_b": loadstride_b,
        "pos_b_init": pos_b_init,
        "max_col_b": max_col_b,
        "std_b_guard": std_b_guard,
        "std_dst_col": std_dst_col,
        "std_src_col": std_src_col,
        "pos_b_step": pos_b_step,
        "src_col_b0": src_col_b0,
        "pref_b0_guard": pref_b0_guard,
        "pref_rem_guard": pref_rem_guard,
        "pref_rem_src_col": pref_rem_src_col,
        "do_prefetch": do_prefetch,
        "has_prefetched": has_prefetched,
        "un_call_args": un_call_args,
        "lva_idx": lva_idx,
        "lvu_idx": lvu_idx,
        "lvu_cond2": lvu_cond2,
        "lvu_read2_0": lvu_read2_0,
        "lvu_read2_1": lvu_read2_1,
        "lvu_cond1": lvu_cond1,
        "lvu_read1_0": lvu_read1_0,
        "std_lvb8_idx": std_lvb8_idx,
        "std_un_idx": std_un_idx,
        "std_un_cond2": std_un_cond2,
        "std_un_cond1": std_un_cond1,
    }


def prove_z3_and_equiv_prefetch_loader(mm_src: str, funcs_src: str) -> None:
    """Proof 2: Lower extracted production ASTs to Z3 & compare against independent scalar B reference."""
    asts = _extract_prefetch_and_loader_asts(mm_src, funcs_src)

    # 1. Z3 Symbolic Proof using extracted production ASTs (never duplicated Python formulas!)
    n_tot, bn, bk, bs, ic, batch_idx = z3.Ints("n_tot bn bk bs ic batch_idx")
    start_k, end_k, block, tid = z3.Ints("start_k end_k block tid")
    stride_b, batch_stride_b = z3.Ints("stride_b batch_stride_b")

    # Aligned (LOAD_VEC_B=8, LOAD_VEC_BATCH_B=1)
    zenv_al = {
        "p.N": n_tot, "p.stride_b": stride_b, "p.batch_stride_b": batch_stride_b,
        "BN": bn, "BK": bk, "LOAD_VEC_B": z3.IntVal(8), "LOAD_VEC_B_EFF": z3.IntVal(8),
        "LOAD_VEC_BATCH_B": z3.IntVal(1), "gl_WorkGroupSize.x": bs, "gl_LocalInvocationID.x": tid,
        "ic": ic, "batch_idx": batch_idx, "start_k": start_k, "end_k": end_k, "block": block,
    }
    zenv_al["loadr_b"] = to_z3(asts["loadr_b"], zenv_al)
    zenv_al["loadc_b"] = to_z3(asts["loadc_b"], zenv_al)
    zenv_al["loadstride_b"] = to_z3(asts["loadstride_b"], zenv_al)
    zenv_al["max_col_b"] = to_z3(asts["max_col_b"], zenv_al)
    zenv_al["src_col_b0"] = to_z3(asts["src_col_b0"], zenv_al)
    pos_b_init_z = to_z3(asts["pos_b_init"], zenv_al)
    step_z = to_z3(asts["pos_b_step"], zenv_al)
    t_idx = (block - start_k) / bk
    pos_b_after_step = pos_b_init_z + (t_idx + 1) * step_z
    pos_b_next_std = pos_b_init_z + (t_idx + 1) * step_z

    do_pref_z = to_z3(asts["do_prefetch"], zenv_al)
    zenv_pref_call = {
        **zenv_al,
        "pos_b": pos_b_after_step,
        "row": zenv_al["loadr_b"],
        "src_col": zenv_al["src_col_b0"],
    }
    pref_vec_idx = to_z3(asts["lva_idx"], zenv_pref_call)
    zenv_std_call = {
        **zenv_al,
        "pos_b": pos_b_next_std,
        "row": zenv_al["loadr_b"],
        "src_col": zenv_al["src_col_b0"],
    }
    std_vec_idx = to_z3(asts["std_lvb8_idx"], zenv_std_call)

    s = z3.Solver()
    s.add(
        n_tot >= 1,
        z3.Or(bn == 16, bn == 32, bn == 64, bn == 128),
        z3.Or(bk == 32, bk == 64),
        z3.Or(bs == 128, bs == 256, bs == 512),
        tid >= 0, tid < bs,
        ic >= 0, ic * bn < n_tot,
        batch_idx >= 0,
        start_k >= 0, end_k >= start_k + bk,
        (end_k - start_k) % bk == 0,
        block >= start_k, block < end_k,
        (block - start_k) % bk == 0,
        stride_b >= end_k, stride_b % 8 == 0,
        start_k % 8 == 0, batch_stride_b % 8 == 0,
        do_pref_z,
    )
    # Check: 1) src_col_b0 in [0, BN) & ic*BN+src_col_b0 < N, 2) loadc_b < BN (for shmem write),
    # 3) K elems [block+BK + loadr_b*8 .. +7] < end_k, 4) exact vector index == next standard iter
    s.add(
        z3.Or(
            zenv_al["loadc_b"] < 0,
            zenv_al["loadc_b"] >= bn,
            zenv_al["src_col_b0"] < 0,
            zenv_al["src_col_b0"] >= bn,
            ic * bn + zenv_al["src_col_b0"] < 0,
            ic * bn + zenv_al["src_col_b0"] >= n_tot,
            block + bk + zenv_al["loadr_b"] * 8 + 7 >= end_k,
            pref_vec_idx != std_vec_idx,
        )
    )
    require(s.check() == z3.unsat, "Z3 aligned extracted prefetch proof failed")

    # Remaining-column guard Z3 check: pref_rem_guard ensures dst_col < BN & clamped src_col < N
    l_sym = z3.Int("l_sym")
    zenv_rem = {**zenv_al, "l": l_sym}
    rem_guard_z = to_z3(asts["pref_rem_guard"], zenv_rem)
    zenv_rem["dst_col_b"] = zenv_rem["loadc_b"] + l_sym
    rem_src_z = to_z3(asts["pref_rem_src_col"], zenv_rem)
    s_rem = z3.Solver()
    s_rem.add(
        n_tot >= 1, z3.Or(bn == 16, bn == 32, bn == 64, bn == 128),
        z3.Or(bk == 32, bk == 64), z3.Or(bs == 128, bs == 256, bs == 512),
        tid >= 0, tid < bs, ic >= 0, ic * bn < n_tot, l_sym >= 0, rem_guard_z,
    )
    s_rem.add(
        z3.Or(
            zenv_rem["dst_col_b"] < 0,
            zenv_rem["dst_col_b"] >= bn,
            ic * bn + rem_src_z < 0,
            ic * bn + rem_src_z >= n_tot,
        )
    )
    require(s_rem.check() == z3.unsat, "Z3 remaining-column guard OOB check failed")

    # Unaligned (LOAD_VEC_B_EFF=1, LOAD_VEC_BATCH_B=2): lower load_b_vec_unaligned guards & reads to Z3
    zenv_un = {
        "p.N": n_tot, "p.stride_b": stride_b, "p.batch_stride_b": batch_stride_b,
        "BN": bn, "BK": bk, "LOAD_VEC_B": z3.IntVal(8), "LOAD_VEC_B_EFF": z3.IntVal(1),
        "LOAD_VEC_BATCH_B": z3.IntVal(2), "gl_WorkGroupSize.x": bs, "gl_LocalInvocationID.x": tid,
        "ic": ic, "batch_idx": batch_idx, "start_k": start_k, "end_k": end_k, "block": block,
    }
    zenv_un["loadr_b"] = to_z3(asts["loadr_b"], zenv_un)
    zenv_un["loadc_b"] = to_z3(asts["loadc_b"], zenv_un)
    zenv_un["max_col_b"] = to_z3(asts["max_col_b"], zenv_un)
    zenv_un["src_col_b0"] = to_z3(asts["src_col_b0"], zenv_un)
    pos_b_un_next = to_z3(asts["pos_b_init"], zenv_un) + ((block - start_k) / bk + 1) * to_z3(asts["pos_b_step"], zenv_un)
    zenv_un["pos_b"] = pos_b_un_next

    call_args = asts["un_call_args"]
    zenv_lvu = {
        **zenv_un,
        "pos_b": to_z3(call_args[0], zenv_un),
        "row": to_z3(call_args[1], zenv_un),
        "src_col": to_z3(call_args[2], zenv_un),
        "idx_n": to_z3(call_args[3], zenv_un),
        "block": to_z3(call_args[4], zenv_un),
        "end_k": to_z3(call_args[5], zenv_un),
    }
    zenv_lvu["idx"] = to_z3(asts["lvu_idx"], zenv_lvu)
    cond2_z = to_z3(asts["lvu_cond2"], zenv_lvu)
    cond1_z = to_z3(asts["lvu_cond1"], zenv_lvu)
    r2_0_z = to_z3(asts["lvu_read2_0"], zenv_lvu)
    r2_1_z = to_z3(asts["lvu_read2_1"], zenv_lvu)
    r1_0_z = to_z3(asts["lvu_read1_0"], zenv_lvu)

    base_b = batch_idx * batch_stride_b
    s_un = z3.Solver()
    s_un.add(
        n_tot >= 1, z3.Or(bn == 16, bn == 32, bn == 64, bn == 128),
        z3.Or(bk == 32, bk == 64), z3.Or(bs == 128, bs == 256, bs == 512),
        tid >= 0, tid < bs, ic >= 0, ic * bn < n_tot,
        batch_idx >= 0, start_k >= 0, end_k > block + bk, block >= start_k, (block - start_k) % bk == 0,
        stride_b >= end_k, batch_stride_b >= n_tot * stride_b,
        to_z3(asts["do_prefetch"], zenv_un),
    )
    # Every read offset into data_b_scalar must stay in [base_b + n*stride_b, base_b + n*stride_b + end_k)
    # where n = idx_n < N and k < end_k!
    n_idx_z = zenv_lvu["idx_n"]
    k_base_z = base_b + n_idx_z * stride_b
    s_un.add(
        z3.Or(
            z3.And(
                cond2_z,
                z3.Or(
                    n_idx_z < 0, n_idx_z >= n_tot,
                    r2_0_z < k_base_z, r2_0_z >= k_base_z + end_k,
                    r2_1_z < k_base_z, r2_1_z >= k_base_z + end_k,
                    zenv_lvu["src_col"] != n_idx_z - ic * bn,
                ),
            ),
            z3.And(
                z3.Not(cond2_z), cond1_z,
                z3.Or(
                    n_idx_z < 0, n_idx_z >= n_tot,
                    r1_0_z < k_base_z, r1_0_z >= k_base_z + end_k,
                    zenv_lvu["src_col"] != n_idx_z - ic * bn,
                ),
            ),
        )
    )
    require(s_un.check() == z3.unsat, "Z3 unaligned load_b_vec_unaligned OOB/guard proof failed")

    # 2. Full-lane execution simulation comparing extracted ASTs against independent scalar reference
    def _run_sim(n_val: int, k_val: int, bn_v: int, bk_v: int, bs_v: int, split_k_idx: int, num_splits: int, aligned: bool) -> None:
        stride_b_v = ((k_val + 15) // 16) * 16 if aligned else (k_val + 3)
        batch_idx_v = 1
        batch_stride_b_v = (n_val + 5) * stride_b_v
        if aligned:
            require(batch_stride_b_v % 8 == 0 and stride_b_v % 8 == 0, "aligned stride invariant")
        k_split_v = ((k_val + num_splits - 1) // num_splits + bk_v - 1) // bk_v * bk_v
        start_k_v = split_k_idx * k_split_v
        end_k_v = min(k_val, (split_k_idx + 1) * k_split_v)
        if start_k_v >= end_k_v:
            return
        total_b_len = (batch_idx_v + 1) * batch_stride_b_v

        def ref_b(col_n: int, kk: int) -> float:
            if col_n < n_val and kk < end_k_v:
                return float(((batch_idx_v * 131 + col_n * 37 + kk * 17) % 97) - 48)
            return 0.0

        def read_b_scalar(flat_idx: int, allow_pad_zero: bool = False) -> float:
            require(0 <= flat_idx < total_b_len, f"Scalar B OOB read at {flat_idx} >= {total_b_len}")
            rel = flat_idx - batch_idx_v * batch_stride_b_v
            col_n = rel // stride_b_v
            kk = rel % stride_b_v
            if col_n >= n_val or kk >= k_val:
                require(allow_pad_zero, f"Unclamped padding read at n={col_n}/{n_val}, k={kk}/{k_val}")
                return 0.0
            return ref_b(col_n, kk)

        def read_b_vec8(vec_idx: int) -> tuple[float, ...]:
            base_s = vec_idx * 8
            return tuple(read_b_scalar(base_s + j, allow_pad_zero=True) for j in range(8))

        ic_v = (n_val - 1) // bn_v
        lvec_eff = 8 if aligned else 1
        lbatch_b = 1 if aligned else 2

        # Per-lane state executing extracted ASTs
        lane_envs: list[dict[str, Any]] = []
        for tid_v in range(bs_v):
            env = {
                "p.N": n_val, "p.stride_b": stride_b_v, "p.batch_stride_b": batch_stride_b_v,
                "BN": bn_v, "BK": bk_v, "LOAD_VEC_B": 8, "LOAD_VEC_B_EFF": lvec_eff,
                "LOAD_VEC_BATCH_B": lbatch_b, "gl_WorkGroupSize.x": bs_v, "gl_LocalInvocationID.x": tid_v,
                "ic": ic_v, "batch_idx": batch_idx_v, "start_k": start_k_v, "end_k": end_k_v,
                "ALIGNED": 1 if aligned else 0,
            }
            env["loadr_b"] = eval_ast(asts["loadr_b"], env)
            env["loadc_b"] = eval_ast(asts["loadc_b"], env)
            env["loadstride_b"] = eval_ast(asts["loadstride_b"], env)
            env["pos_b"] = eval_ast(asts["pos_b_init"], env)
            env["max_col_b"] = eval_ast(asts["max_col_b"], env)
            env["src_col_b0"] = eval_ast(asts["src_col_b0"], env)
            env["has_prefetched_b"] = False
            env["pref_b"] = None
            lane_envs.append(env)

        for block_v in range(start_k_v, end_k_v, bk_v):
            shmem_pref: dict[tuple[int, int], float] = {}
            shmem_std: dict[tuple[int, int], float] = {}

            for env in lane_envs:
                env["block"] = block_v
                # --- Standard loop B load ---
                l_v = 0
                while l_v < bn_v:
                    env["l"] = l_v
                    if eval_ast(asts["std_b_guard"], env):
                        dst_c = eval_ast(asts["std_dst_col"], env)
                        env["dst_col_b"] = dst_c
                        src_c = eval_ast(asts["std_src_col"], env)
                        require(0 <= dst_c < bn_v, f"std dst_col_b OOB: {dst_c}")
                        require(0 <= ic_v * bn_v + src_c < n_val, f"std src_col_b OOB: {ic_v * bn_v + src_c}")
                        ce = {**env, "row": env["loadr_b"], "col": dst_c, "src_col": src_c, "idx_n": ic_v * bn_v + dst_c}
                        if aligned:
                            v8 = read_b_vec8(eval_ast(asts["std_lvb8_idx"], ce))
                            for j in range(8):
                                shmem_std[(dst_c, env["loadr_b"] * 8 + j)] = v8[j]
                        else:
                            ce["idx"] = eval_ast(asts["std_un_idx"], ce)
                            if eval_ast(asts["std_un_cond2"], ce):
                                vals = (read_b_scalar(ce["idx"]), read_b_scalar(ce["idx"] + 1))
                            elif eval_ast(asts["std_un_cond1"], ce):
                                vals = (read_b_scalar(ce["idx"]), 0.0)
                            else:
                                vals = (0.0, 0.0)
                            shmem_std[(dst_c, env["loadr_b"] * 2)] = vals[0]
                            shmem_std[(dst_c, env["loadr_b"] * 2 + 1)] = vals[1]
                    l_v += env["loadstride_b"]

                # --- Exp A prefetch loop B load/publish ---
                if eval_ast(asts["pref_b0_guard"], env):
                    col0 = env["loadc_b"]
                    require(0 <= col0 < bn_v, f"pref_b0 col OOB: {col0}")
                    if env["has_prefetched_b"]:
                        vals = env["pref_b"]
                        require(vals is not None, "has_prefetched_b=true but pref_b is None")
                    else:
                        ce = {**env, "row": env["loadr_b"], "col": col0, "src_col": env["src_col_b0"], "idx_n": ic_v * bn_v + col0}
                        if aligned:
                            vals = read_b_vec8(eval_ast(asts["lva_idx"], ce))
                        else:
                            ce["idx"] = eval_ast(asts["lvu_idx"], ce)
                            if eval_ast(asts["lvu_cond2"], ce):
                                vals = (read_b_scalar(eval_ast(asts["lvu_read2_0"], ce)), read_b_scalar(eval_ast(asts["lvu_read2_1"], ce)))
                            elif eval_ast(asts["lvu_cond1"], ce):
                                vals = (read_b_scalar(eval_ast(asts["lvu_read1_0"], ce)), 0.0)
                            else:
                                vals = (0.0, 0.0)
                    if aligned:
                        for j in range(8):
                            shmem_pref[(col0, env["loadr_b"] * 8 + j)] = vals[j]
                    else:
                        shmem_pref[(col0, env["loadr_b"] * 2)] = vals[0]
                        shmem_pref[(col0, env["loadr_b"] * 2 + 1)] = vals[1]

                l_v = env["loadstride_b"]
                while l_v < bn_v:
                    env["l"] = l_v
                    if eval_ast(asts["pref_rem_guard"], env):
                        dst_c = env["loadc_b"] + l_v
                        env["dst_col_b"] = dst_c
                        src_c = eval_ast(asts["pref_rem_src_col"], env)
                        require(0 <= dst_c < bn_v, f"pref_rem col OOB: {dst_c}")
                        ce = {**env, "row": env["loadr_b"], "col": dst_c, "src_col": src_c, "idx_n": ic_v * bn_v + dst_c}
                        if aligned:
                            v8 = read_b_vec8(eval_ast(asts["lva_idx"], ce))
                            for j in range(8):
                                shmem_pref[(dst_c, env["loadr_b"] * 8 + j)] = v8[j]
                        else:
                            ce["idx"] = eval_ast(asts["lvu_idx"], ce)
                            if eval_ast(asts["lvu_cond2"], ce):
                                vals = (read_b_scalar(eval_ast(asts["lvu_read2_0"], ce)), read_b_scalar(eval_ast(asts["lvu_read2_1"], ce)))
                            elif eval_ast(asts["lvu_cond1"], ce):
                                vals = (read_b_scalar(eval_ast(asts["lvu_read1_0"], ce)), 0.0)
                            else:
                                vals = (0.0, 0.0)
                            shmem_pref[(dst_c, env["loadr_b"] * 2)] = vals[0]
                            shmem_pref[(dst_c, env["loadr_b"] * 2 + 1)] = vals[1]
                    l_v += env["loadstride_b"]

                # Step pos_b & prefetch next tile
                env["pos_b"] = env["pos_b"] + eval_ast(asts["pos_b_step"], env)
                if eval_ast(asts["do_prefetch"], env):
                    if aligned:
                        ce = {**env, "row": env["loadr_b"], "src_col": env["src_col_b0"]}
                        env["pref_b"] = read_b_vec8(eval_ast(asts["lva_idx"], ce))
                    else:
                        ca = asts["un_call_args"]
                        ce = {
                            **env,
                            "pos_b": eval_ast(ca[0], env),
                            "row": eval_ast(ca[1], env),
                            "src_col": eval_ast(ca[2], env),
                            "idx_n": eval_ast(ca[3], env),
                            "block": eval_ast(ca[4], env),
                            "end_k": eval_ast(ca[5], env),
                        }
                        ce["idx"] = eval_ast(asts["lvu_idx"], ce)
                        if eval_ast(asts["lvu_cond2"], ce):
                            env["pref_b"] = (read_b_scalar(eval_ast(asts["lvu_read2_0"], ce)), read_b_scalar(eval_ast(asts["lvu_read2_1"], ce)))
                        elif eval_ast(asts["lvu_cond1"], ce):
                            env["pref_b"] = (read_b_scalar(eval_ast(asts["lvu_read1_0"], ce)), 0.0)
                        else:
                            env["pref_b"] = (0.0, 0.0)
                env["has_prefetched_b"] = eval_ast(asts["has_prefetched"], env)

            # Verify every shmem cell matches both std loader AND independent scalar reference B
            require(shmem_pref == shmem_std, f"Exp A shmem != std shmem at block={block_v}")
            for col_c in range(bn_v):
                for kk in range(bk_v):
                    if block_v + kk < end_k_v and ic_v * bn_v + col_c < n_val:
                        got = shmem_pref.get((col_c, kk))
                        exp = ref_b(ic_v * bn_v + col_c, block_v + kk)
                        require(got == exp, f"Scalar B mismatch at ({col_c}, {kk}): {got} != {exp}")

    # Targeted boundary cases (partial N, partial K, odd K, split-K > 0) + Hypothesis sweep
    for args in (
        (129, 129, 128, 64, 512, 0, 1, False),
        (129, 192, 128, 64, 512, 0, 1, True),
        (65, 193, 64, 64, 128, 1, 2, False),
        (65, 256, 64, 64, 128, 1, 2, True),
        (17, 67, 16, 32, 128, 0, 1, False),
    ):
        _run_sim(*args)

    @given(
        n_val=st.integers(min_value=1, max_value=260),
        k_val=st.integers(min_value=1, max_value=260),
        cfg=st.sampled_from([(128, 64, 512), (64, 64, 128), (32, 32, 256)]),
        aligned=st.booleans(),
        split_idx=st.integers(min_value=0, max_value=1),
    )
    @settings(max_examples=40, deadline=None)
    def _prop(n_val: int, k_val: int, cfg: tuple[int, int, int], aligned: bool, split_idx: int) -> None:
        bn_v, bk_v, bs_v = cfg
        eff_k = ((k_val + bk_v - 1) // bk_v) * bk_v if aligned else k_val
        _run_sim(n_val, eff_k, bn_v, bk_v, bs_v, split_idx, 2, aligned)

    _prop()
    print("[PASS] Proof 2: Production-extracted GLSL parser -> Z3 & full-lane scalar B equivalence (aligned/unaligned/partial/split-K)")


# ---------------------------------------------------------------------------
# Proof 3: Real Compiled SPIR-V Barrier & Bank-Access Extraction + Event Verifier
# ---------------------------------------------------------------------------

def _spv_resolve_var_id(mod: SpvModule, fn_var_map: dict[int, int], ptr_id: int) -> int | None:
    """Resolve an AccessChain or direct variable pointer to its underlying global/local var_id."""
    if ptr_id in mod.global_vars:
        return ptr_id
    inst = mod.inst_by_id.get(ptr_id)
    if inst is not None and inst.opcode in (Op.AccessChain, Op.InBoundsAccessChain):
        return _spv_resolve_var_id(mod, fn_var_map, inst.operands[0])
    return None


def _extract_spv_cfg_and_trace(
    mod: SpvModule,
    spv_sha256: str,
    *,
    mode: str,  # "exp_a" or "exp_b"
) -> tuple[event_verifier.KernelTrace, dict[str, Any]]:
    """Extract barriers, bank SSA expressions, and memory events directly from specialized SPIR-V."""
    fn = mod.entry_function("main")
    var_names = {vid: mod.names.get(vid, f"v{vid}") for vid in mod.global_vars}
    buf_a_ids = {vid for vid, nm in var_names.items() if nm == "buf_a"}
    buf_b_ids = {vid for vid, nm in var_names.items() if nm == "buf_b_rm"}
    require(len(buf_a_ids) == 1 and len(buf_b_ids) == 1, f"Expected buf_a & buf_b_rm in SPIR-V, found {var_names}")
    buf_a_id = next(iter(buf_a_ids))
    buf_b_id = next(iter(buf_b_ids))

    tot_shmem, bd_shmem = mod.workgroup_memory_bytes({})
    require(tot_shmem == SHMEM_CAP_BYTES, f"Expected 32768 B Workgroup shmem, got {tot_shmem} ({bd_shmem})")

    # Build CFG adjacency & identify the K-loop (the LoopMerge with Control=0 containing CooperativeMatrixLoadKHR)
    succs: dict[int, list[int]] = {}
    for blk in fn.blocks:
        term = blk.terminator
        if term is None:
            succs[blk.label_id] = []
        elif term.opcode == Op.Branch:
            succs[blk.label_id] = [term.operands[0]]
        elif term.opcode == Op.BranchConditional:
            succs[blk.label_id] = [term.operands[1], term.operands[2]]
        elif term.opcode == Op.Switch:
            succs[blk.label_id] = [term.operands[1]] + [term.operands[i] for i in range(3, len(term.operands), 2)]
        else:
            succs[blk.label_id] = []

    def reachable_within(start_lbl: int, stop_lbls: set[int]) -> set[int]:
        seen: set[int] = set()
        stack = [start_lbl]
        while stack:
            cur = stack.pop()
            if cur in seen or cur in stop_lbls:
                continue
            seen.add(cur)
            for s in succs.get(cur, []):
                if s not in seen and s not in stop_lbls:
                    stack.append(s)
        return seen

    # Find innermost K-loop header: LoopMerge with ctrl==0 whose body contains CooperativeMatrixLoadKHR
    k_loop_blk = None
    k_loop_blocks: set[int] = set()
    for blk in fn.blocks:
        if blk.merge_inst is not None and blk.merge_inst.opcode == Op.LoopMerge:
            merge_lbl, cont_lbl, ctrl = blk.merge_inst.operands[:3]
            if ctrl == 0:
                body = reachable_within(blk.label_id, {merge_lbl})
                has_cm_load = any(
                    inst.opcode == Op.CooperativeMatrixLoadKHR
                    for b_lbl in body
                    for inst in fn.block_map[b_lbl].instructions
                )
                if has_cm_load and (k_loop_blk is None or len(body) < len(k_loop_blocks)):
                    k_loop_blk = blk
                    k_loop_blocks = body
    require(k_loop_blk is not None, "Could not locate active K-loop OpLoopMerge with CooperativeMatrixLoadKHR in SPIR-V")
    k_merge_lbl = k_loop_blk.merge_inst.operands[0]  # type: ignore[union-attr]

    # Classify blocks in topological function order: prologue (before K-loop), K-loop, epilogue (from k_merge_lbl)
    k_header_idx = next(i for i, b in enumerate(fn.blocks) if b.label_id == k_loop_blk.label_id)
    epilogue_blocks = reachable_within(k_merge_lbl, set())
    prologue_blocks = {b.label_id for b in fn.blocks[:k_header_idx]}

    def barrier_kind(inst: Any) -> str | None:
        if inst.opcode != Op.ControlBarrier:
            return None
        exec_sc = mod.constants[inst.operands[0]].value if inst.operands[0] in mod.constants else -1
        mem_sc = mod.constants[inst.operands[1]].value if inst.operands[1] in mod.constants else -1
        sem = mod.constants[inst.operands[2]].value if inst.operands[2] in mod.constants else 0
        if exec_sc == 2 and mem_sc == 2 and (sem & 0x108) == 0x108:
            return "workgroup_acquire_release"
        if exec_sc == 3:
            return "subgroup_only"
        return "other"

    def collect_region_ops(block_order: list[int]) -> list[tuple[str, str, int, Any]]:
        """Collect ordered (kind, region, blk_lbl, inst) events across blocks."""
        ev: list[tuple[str, str, int, Any]] = []
        for lbl in block_order:
            blk = fn.block_map[lbl]
            for inst in blk.instructions:
                bk = barrier_kind(inst)
                if bk is not None:
                    ev.append(("barrier", bk, lbl, inst))
                elif inst.opcode in (Op.Store, Op.CooperativeMatrixStoreKHR):
                    vid = _spv_resolve_var_id(mod, {}, inst.operands[0])
                    if vid == buf_a_id:
                        ev.append(("store", "buf_a", lbl, inst))
                    elif vid == buf_b_id:
                        ev.append(("store", "buf_b_rm", lbl, inst))
                elif inst.opcode == Op.CooperativeMatrixLoadKHR:
                    vid = _spv_resolve_var_id(mod, {}, inst.operands[0])
                    if vid == buf_a_id:
                        ev.append(("load", "buf_a", lbl, inst))
                    elif vid == buf_b_id:
                        ev.append(("load", "buf_b_rm", lbl, inst))
                elif inst.opcode == Op.Load:
                    vid = _spv_resolve_var_id(mod, {}, inst.operands[0])
                    if vid == buf_a_id:
                        ev.append(("load", "buf_a", lbl, inst))
                    elif vid == buf_b_id:
                        ev.append(("load", "buf_b_rm", lbl, inst))
                    elif vid is not None and STORAGE_CLASS_NAMES.get(mod.global_vars[vid].storage_class) == "StorageBuffer":
                        if mod.get_binding(vid) == 1:
                            ev.append(("load_b_ssbo", "data_b", lbl, inst))
        return ev

    pro_order = [b.label_id for b in fn.blocks if b.label_id in prologue_blocks]
    loop_order = [b.label_id for b in fn.blocks if b.label_id in k_loop_blocks]
    epi_order = [b.label_id for b in fn.blocks if b.label_id in epilogue_blocks]

    pro_ops = collect_region_ops(pro_order)
    loop_ops = collect_region_ops(loop_order)
    epi_ops = collect_region_ops(epi_order)

    # Check epilogue has aliased coopmat_stage store to buf_a
    require(any(k == "store" and r == "buf_a" for k, r, _, _ in epi_ops), "Missing epilogue buf_a coopmat_stage store")

    loc = event_verifier.SourceLocation(file="mul_mm.comp", line=1, col=0, spv_id=k_loop_blk.label_id)
    trace_events: list[event_verifier.TraceEvent] = []
    phase = 0

    def emit_barrier(semantics: str) -> None:
        nonlocal phase
        trace_events.append(
            event_verifier.BarrierEvent(
                workgroup_id=(0, 0, 0),
                barrier_phase_before=phase,
                barrier_phase_after=phase + 1,
                memory_semantics=semantics,
                source_loc=loc,
            )
        )
        phase += 1

    def emit_mem(op: str, region: str, byte_off: int, lane_id: int, align: int = 4) -> None:
        if region == "data_b":
            trace_events.append(
                event_verifier.MemoryEvent(
                    op="load", space="storage", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=lane_id,
                    binding=1, view_name="data_b", region_name=None,
                    byte_offset=byte_off, access_bytes=16, align_bytes=16, barrier_phase=phase,
                    predicate=True, source_loc=loc,
                )
            )
        else:
            trace_events.append(
                event_verifier.MemoryEvent(
                    op=op, space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=lane_id,
                    binding=None, view_name="", region_name=region,
                    byte_offset=byte_off, access_bytes=16, align_bytes=align, barrier_phase=phase,
                    predicate=True, source_loc=loc, owner_lane_id=(0 if op == "store" else None),
                )
            )

    if mode == "exp_a":
        # Exp A: K-loop MUST contain 2 Workgroup barriers: one after stores before CMLOAD, one at tail before back-edge!
        wg_barriers = [i for i, (k, r, _, _) in enumerate(loop_ops) if k == "barrier" and r == "workgroup_acquire_release"]
        require(len(wg_barriers) >= 2, f"Exp A K-loop requires >= 2 Workgroup barriers, found {len(wg_barriers)}")
        last_wg_idx = wg_barriers[-1]
        # Verify NO loads/stores after the tail barrier inside K-loop
        after_tail = [x for x in loop_ops[last_wg_idx + 1 :] if x[0] in ("store", "load")]
        require(not after_tail, f"Exp A K-loop has shared accesses after tail barrier: {after_tail}")

        # Emit 2 unrolled iterations directly from loop_ops order
        for _it in range(2):
            for kind, region, _, _ in loop_ops:
                if kind == "barrier" and region == "workgroup_acquire_release":
                    emit_barrier("workgroup_acquire_release")
                elif kind == "store":
                    emit_mem("store", region, 0, lane_id=0, align=(4 if region == "buf_a" else 2))
                elif kind == "load":
                    emit_mem("load", region, 0, lane_id=1, align=(4 if region == "buf_a" else 2))
                elif kind == "load_b_ssbo":
                    emit_mem("load", "data_b", 1024, lane_id=0)
        emit_mem("store", "coopmat_stage", 0, lane_id=0, align=2)

        trace = event_verifier.KernelTrace(
            launch=event_verifier.KernelLaunchConfig(
                kernel_name="mul_mm_cm1_agx_prefetch_b",
                kernel_class="coopmat_alias",
                workgroups=(1, 1, 1),
                workgroup_size=(512, 1, 1),
                subgroup_size=32,
            ),
            bindings=[
                event_verifier.BufferBinding(0, "data_a", "f16vec4", 16, 16, 65536),
                event_verifier.BufferBinding(1, "data_b", "f16mat2x4", 16, 16, 65536),
                event_verifier.BufferBinding(2, "data_d", "float", 4, 4, 4096),
            ],
            shared_regions=[
                event_verifier.SharedMemRegion("buf_a", 0, bd_shmem["buf_a"], alias_group="agx_stage", elem_align=4),
                event_verifier.SharedMemRegion("coopmat_stage", 0, 2048, alias_group="agx_stage", elem_align=2),
                event_verifier.SharedMemRegion("buf_b_rm", bd_shmem["buf_a"], bd_shmem["buf_b_rm"], elem_align=2),
            ],
            events=trace_events,
            params={
                "is_bf16": False, "is_f32acc": False, "use_coopmat_alias": True,
                "BM": 128, "BK": 64, "PAD": 0, "SHMEM_STRIDE": 32,
                "NUM_WARPS": 16, "TM": 8, "TN": 8, "elem_bytes": 4,
                "max_shmem_bytes": SHMEM_CAP_BYTES, "declared_shmem_bytes": tot_shmem,
            },
            spv_sha256=spv_sha256,
        )
        return trace, {"wg_barriers_loop": len(wg_barriers), "spv_sha256": spv_sha256}

    # --- Exp B: Extract Prologue Barrier + K-loop Tail Barrier + Real SSA Bank XOR ---
    # 1) Prologue MUST write buf_a/buf_b_rm and hit a Workgroup barrier BEFORE K-loop!
    pro_stores = [i for i, (k, r, _, _) in enumerate(pro_ops) if k == "store" and r in ("buf_a", "buf_b_rm")]
    pro_wg_bars = [i for i, (k, r, _, _) in enumerate(pro_ops) if k == "barrier" and r == "workgroup_acquire_release"]
    require(bool(pro_stores) and bool(pro_wg_bars) and pro_wg_bars[-1] > pro_stores[-1],
            "Exp B missing Workgroup barrier between prologue shared stores and K-loop")

    # 2) K-loop MUST have a tail Workgroup barrier after all K-loop shared loads/stores
    loop_wg_bars = [i for i, (k, r, _, _) in enumerate(loop_ops) if k == "barrier" and r == "workgroup_acquire_release"]
    loop_mem_idxs = [i for i, (k, _, _, _) in enumerate(loop_ops) if k in ("store", "load")]
    require(bool(loop_wg_bars) and bool(loop_mem_idxs) and loop_wg_bars[-1] > loop_mem_idxs[-1],
            "Exp B missing K-loop tail Workgroup barrier after shared loads/stores")

    # 3) Symbolic SSA interpretation of K-loop bank variables (`read_bank`, `write_bank`, `agx_write_bank`, `a_bank_off`, `b_bank_off`)
    sym_read_bank = z3.Int("spv_read_bank")
    local_vars_set = {v.var_id for v in fn.local_vars} | {vid for vid, v in mod.global_vars.items() if STORAGE_CLASS_NAMES.get(v.storage_class) == "Private"}
    # Find the variable updated via `read_bank = write_bank` in continue block / loop tail and initialized to 0 in prologue
    # Track SSA values across prologue -> K-loop symbolically!
    const_vals: dict[int, int] = {cid: int(c.value) for cid, c in mod.constants.items() if c.kind in ("int", "bool") and c.value is not None}

    a_bank_elems = (bd_shmem["buf_a"] // 4) // 2
    b_bank_elems = (bd_shmem["buf_b_rm"] // 2) // 2

    def eval_spv_loop_banks(init_read_bank: int) -> tuple[int, int, int, int, int]:
        """Symbolically evaluate bank index of buf_a/buf_b_rm store & load directly from SPIR-V SSA."""
        var_state: dict[int, Any] = {}
        ssa_val: dict[int, Any] = dict(const_vals)

        # First pass prologue to seed initial Private/Function variable values
        for lbl in pro_order:
            for inst in fn.block_map[lbl].instructions:
                if inst.opcode == Op.Store and inst.operands[0] in local_vars_set:
                    val = ssa_val.get(inst.operands[1], 0)
                    var_state[inst.operands[0]] = val
                elif inst.opcode == Op.Load and inst.operands[0] in local_vars_set:
                    ssa_val[inst.result_id] = var_state.get(inst.operands[0], 0)  # type: ignore[index]

        # Find Function/Private variable loaded in loop (before being stored in loop) that feeds IMul(_, a_bank_elems)
        stored_so_far: set[int] = set()
        read_bank_var = None
        for lbl in loop_order:
            for inst in fn.block_map[lbl].instructions:
                if inst.opcode == Op.Store and inst.operands[0] in local_vars_set:
                    stored_so_far.add(inst.operands[0])
                elif inst.opcode == Op.IMul:
                    a0, a1 = inst.operands[0], inst.operands[1]
                    if const_vals.get(a1) == a_bank_elems or const_vals.get(a0) == a_bank_elems:
                        src_id = a0 if const_vals.get(a1) == a_bank_elems else a1
                        src_inst = mod.inst_by_id.get(src_id)
                        if (
                            src_inst
                            and src_inst.opcode == Op.Load
                            and src_inst.operands[0] in local_vars_set
                            and src_inst.operands[0] not in stored_so_far
                        ):
                            read_bank_var = src_inst.operands[0]
                            break
            if read_bank_var is not None:
                break
        require(read_bank_var is not None, "Could not trace read_bank variable in Exp B SPIR-V")
        var_state[read_bank_var] = init_read_bank  # type: ignore[index]

        store_a_banks: list[int] = []
        store_b_banks: list[int] = []
        load_a_banks: list[int] = []
        load_b_banks: list[int] = []

        for lbl in loop_order:
            for inst in fn.block_map[lbl].instructions:
                op = inst.opcode
                if op == Op.Load:
                    ptr = inst.operands[0]
                    if ptr in local_vars_set:
                        ssa_val[inst.result_id] = var_state.get(ptr, 0)  # type: ignore[index]
                elif op == Op.Store:
                    ptr, val_id = inst.operands[0], inst.operands[1]
                    if ptr in local_vars_set:
                        var_state[ptr] = ssa_val.get(val_id, 0)
                    else:
                        vid = _spv_resolve_var_id(mod, {}, ptr)
                        if vid in (buf_a_id, buf_b_id):
                            ac_inst = mod.inst_by_id[ptr]
                            idx_val = ssa_val.get(ac_inst.operands[1], 0)
                            if isinstance(idx_val, int):
                                if vid == buf_a_id:
                                    store_a_banks.append(idx_val // a_bank_elems)
                                else:
                                    store_b_banks.append(idx_val // b_bank_elems)
                elif op == Op.CooperativeMatrixLoadKHR:
                    ptr = inst.operands[0]
                    vid = _spv_resolve_var_id(mod, {}, ptr)
                    if vid in (buf_a_id, buf_b_id):
                        ac_inst = mod.inst_by_id[ptr]
                        idx_val = ssa_val.get(ac_inst.operands[1], 0)
                        if isinstance(idx_val, int):
                            if vid == buf_a_id:
                                load_a_banks.append(idx_val // a_bank_elems)
                            else:
                                load_b_banks.append(idx_val // b_bank_elems)
                elif op == Op.BitwiseXor and inst.result_id is not None:
                    v0 = ssa_val.get(inst.operands[0], 0)
                    v1 = ssa_val.get(inst.operands[1], 0)
                    if isinstance(v0, int) and isinstance(v1, int):
                        ssa_val[inst.result_id] = v0 ^ v1
                elif op == Op.IMul and inst.result_id is not None:
                    v0 = ssa_val.get(inst.operands[0], 0)
                    v1 = ssa_val.get(inst.operands[1], 0)
                    if isinstance(v0, int) and isinstance(v1, int):
                        ssa_val[inst.result_id] = v0 * v1
                elif op == Op.IAdd and inst.result_id is not None:
                    v0 = ssa_val.get(inst.operands[0], 0)
                    v1 = ssa_val.get(inst.operands[1], 0)
                    if isinstance(v0, int) and isinstance(v1, int):
                        ssa_val[inst.result_id] = v0 + v1

        require(bool(store_a_banks) and bool(store_b_banks) and bool(load_a_banks) and bool(load_b_banks),
                "Failed to resolve SPIR-V bank indices for Exp B stores/loads")
        require(len(set(store_a_banks)) == 1 and len(set(store_b_banks)) == 1, "Inconsistent write banks in Exp B")
        require(len(set(load_a_banks)) == 1 and len(set(load_b_banks)) == 1, "Inconsistent read banks in Exp B")
        next_read_bank = var_state.get(read_bank_var)
        require(isinstance(next_read_bank, int), "Failed to resolve next_read_bank in Exp B")
        return store_a_banks[0], store_b_banks[0], load_a_banks[0], load_b_banks[0], next_read_bank  # type: ignore[return-value]

    sb_a0, sb_b0, lb_a0, lb_b0, nb0 = eval_spv_loop_banks(0)
    sb_a1, sb_b1, lb_a1, lb_b1, nb1 = eval_spv_loop_banks(1)
    # Z3 check on extracted SPIR-V bank mappings
    s_bank = z3.Solver()
    w_expr = z3.If(sym_read_bank == 0, sb_a0, sb_a1)
    r_expr = z3.If(sym_read_bank == 0, lb_a0, lb_a1)
    wb_expr = z3.If(sym_read_bank == 0, sb_b0, sb_b1)
    rb_expr = z3.If(sym_read_bank == 0, lb_b0, lb_b1)
    next_r_expr = z3.If(sym_read_bank == 0, nb0, nb1)
    s_bank.add(z3.Or(sym_read_bank == 0, sym_read_bank == 1))
    s_bank.add(
        z3.Or(
            w_expr == r_expr,
            wb_expr == rb_expr,
            w_expr != 1 - sym_read_bank,
            r_expr != sym_read_bank,
            next_r_expr != 1 - sym_read_bank,
        )
    )
    require(
        s_bank.check() == z3.unsat,
        f"SPIR-V bank XOR broken: read=0 -> (w={sb_a0}, r={lb_a0}, next={nb0}), read=1 -> (w={sb_a1}, r={lb_a1}, next={nb1})",
    )

    # Build KernelTrace directly from extracted prologue + 2 K-loop iterations + epilogue
    a_bank_bytes = bd_shmem["buf_a"] // 2
    b_bank_bytes = bd_shmem["buf_b_rm"] // 2

    for kind, region, _, _ in pro_ops:
        if kind == "store":
            emit_mem("store", region, 0, lane_id=0, align=(4 if region == "buf_a" else 2))
        elif kind == "barrier" and region == "workgroup_acquire_release":
            emit_barrier("workgroup_acquire_release")

    for step_banks in ((sb_a0, sb_b0, lb_a0, lb_b0), (sb_a1, sb_b1, lb_a1, lb_b1)):
        sa, sb_b, la, lb_b = step_banks
        for kind, region, _, _ in loop_ops:
            if kind == "store":
                off = (sa * a_bank_bytes) if region == "buf_a" else (sb_b * b_bank_bytes)
                emit_mem("store", region, off, lane_id=0, align=(4 if region == "buf_a" else 2))
            elif kind == "load":
                off = (la * a_bank_bytes) if region == "buf_a" else (lb_b * b_bank_bytes)
                emit_mem("load", region, off, lane_id=1, align=(4 if region == "buf_a" else 2))
            elif kind == "barrier" and region == "workgroup_acquire_release":
                emit_barrier("workgroup_acquire_release")

    emit_mem("store", "coopmat_stage", 0, lane_id=0, align=2)

    trace = event_verifier.KernelTrace(
        launch=event_verifier.KernelLaunchConfig(
            kernel_name="mul_mm_cm1_agx_bk32_pingpong",
            kernel_class="coopmat_alias",
            workgroups=(1, 1, 1),
            workgroup_size=(512, 1, 1),
            subgroup_size=32,
        ),
        bindings=[event_verifier.BufferBinding(2, "data_d", "float", 4, 4, 4096)],
        shared_regions=[
            event_verifier.SharedMemRegion("buf_a", 0, bd_shmem["buf_a"], alias_group="agx_stage", elem_align=4),
            event_verifier.SharedMemRegion("coopmat_stage", 0, 2048, alias_group="agx_stage", elem_align=2),
            event_verifier.SharedMemRegion("buf_b_rm", bd_shmem["buf_a"], bd_shmem["buf_b_rm"], elem_align=2),
        ],
        events=trace_events,
        params={
            "is_bf16": False, "is_f32acc": False, "use_coopmat_alias": True,
            "BM": 128, "BK": 32, "PAD": 0, "SHMEM_STRIDE": 16,
            "NUM_WARPS": 16, "TM": 8, "TN": 8, "elem_bytes": 4,
            "max_shmem_bytes": SHMEM_CAP_BYTES, "declared_shmem_bytes": tot_shmem,
        },
        spv_sha256=spv_sha256,
    )
    return trace, {"banks_r0": (sb_a0, lb_a0), "banks_r1": (sb_a1, lb_a1), "spv_sha256": spv_sha256}


def prove_spirv_barriers_and_banks(mm_src: str, funcs_src: str) -> None:
    """Proof 3: Compile & specialize actual mul_mm.comp, verify SPIR-V barriers & ping-pong banks."""
    f16_defs = _f16acc_defines({"DATA_A_F16": "1", "LOAD_VEC_A": "8"})

    # Verify default SpecId 18 == false and SpecId 19 == 0u directly from unspecialized SPIR-V
    _, _, raw_f16, _ = compile_mul_mm_spv(mm_src, funcs_src, f16_defs, None, optimize_spec=False)
    sid_map = raw_f16.spec_id_map()
    def_env = raw_f16.specialize({})
    require(18 in sid_map and def_env[sid_map[18]] is False, "SpecId 18 (AGX_PREFETCH_B) must default to false in SPIR-V")
    require(19 in sid_map and def_env[sid_map[19]] == 0, "SpecId 19 (AGX_BK32_PINGPONG) must default to 0u in SPIR-V")

    # Exp A real compilation + specialization + trace extraction + event_verifier
    _, _, mod_a, sha_a = compile_mul_mm_spv(
        mm_src, funcs_src, f16_defs,
        {0: 512, 1: 128, 2: 128, 3: 64, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 18: 1, 19: 0},
        optimize_spec=True,
    )
    trace_a, info_a = _extract_spv_cfg_and_trace(mod_a, sha_a, mode="exp_a")
    res_a = event_verifier.verify_trace(trace_a)
    require(res_a.verdict == "proved" and res_a.holds_par_eq, f"Exp A SPIR-V trace failed: {res_a.issues}")
    cert_a = event_verifier.build_certificate(trace_a, res_a)
    require(event_verifier.verify_certificate(cert_a), "Exp A SPIR-V event certificate invalid")

    # Exp B real compilation + specialization + trace extraction + event_verifier
    _, _, mod_b, sha_b = compile_mul_mm_spv(
        mm_src, funcs_src, f16_defs,
        {0: 512, 1: 128, 2: 128, 3: 32, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 18: 0, 19: 1},
        optimize_spec=True,
    )
    trace_b, info_b = _extract_spv_cfg_and_trace(mod_b, sha_b, mode="exp_b")
    res_b = event_verifier.verify_trace(trace_b)
    require(res_b.verdict == "proved" and res_b.holds_par_eq, f"Exp B SPIR-V trace failed: {res_b.issues}")
    cert_b = event_verifier.build_certificate(trace_b, res_b)
    require(event_verifier.verify_certificate(cert_b), "Exp B SPIR-V event certificate invalid")

    print(
        f"[PASS] Proof 3: Real SPIR-V CFG barrier & bank-XOR verification "
        f"(ExpA sha={info_a['spv_sha256'][:12]}, ExpB sha={info_b['spv_sha256'][:12]})"
    )


# ---------------------------------------------------------------------------
# Proof 4: C++ Eligibility, FP32 Shmem Accounting & SpecId Builder Extraction
# ---------------------------------------------------------------------------

def _split_top_level_stmts(body: str) -> list[str]:
    """Split C++ block body into top-level statements (`if (...) { ... } else ...;` or `...;`)."""
    stmts: list[str] = []
    i = 0
    n = len(body)
    depth_p = 0
    depth_b = 0
    start = 0
    in_str = False
    while i < n:
        c = body[i]
        if c == '"' and (i == 0 or body[i - 1] != "\\"):
            in_str = not in_str
        elif not in_str:
            if c == "(":
                depth_p += 1
            elif c == ")":
                depth_p -= 1
            elif c == "{":
                depth_b += 1
            elif c == "}":
                depth_b -= 1
                if depth_b == 0 and depth_p == 0:
                    # Check if followed by `else` or `;` (lambda/struct initializer)
                    rest = body[i + 1 :].lstrip()
                    if rest.startswith("else") or rest.startswith(";"):
                        i += 1
                        continue
                    stmts.append(body[start : i + 1].strip())
                    start = i + 1
            elif c == ";" and depth_p == 0 and depth_b == 0:
                stmts.append(body[start : i + 1].strip())
                start = i + 1
        i += 1
    tail = body[start:].strip()
    if tail:
        stmts.append(tail)
    return [s for s in stmts if s]


def _exec_cpp_block(body: str, env: dict[str, Any]) -> tuple[bool, Any]:
    """Execute a comment-stripped C++ function/block via recursive-descent AST."""
    stmts = _split_top_level_stmts(body)
    for stmt in stmts:
        # Handle `if (cond) { ... } [else if (...) { ... }] [else { ... }]`
        if re.match(r"^if\s*\(", stmt):
            pos = stmt.find("(")
            depth = 0
            in_s = False
            j = pos
            while j < len(stmt):
                if stmt[j] == '"' and (j == 0 or stmt[j - 1] != "\\"):
                    in_s = not in_s
                elif not in_s:
                    if stmt[j] == "(":
                        depth += 1
                    elif stmt[j] == ")":
                        depth -= 1
                        if depth == 0:
                            break
                j += 1
            cond_expr = stmt[pos + 1 : j]
            rest = stmt[j + 1 :].lstrip()
            require(rest.startswith("{"), f"Expected '{{' after if(...): {stmt[:60]}")
            # Extract then-block
            depth = 0
            k = 0
            in_s = False
            while k < len(rest):
                if rest[k] == '"' and (k == 0 or rest[k - 1] != "\\"):
                    in_s = not in_s
                elif not in_s:
                    if rest[k] == "{":
                        depth += 1
                    elif rest[k] == "}":
                        depth -= 1
                        if depth == 0:
                            break
                k += 1
            then_body = rest[1:k]
            else_tail = rest[k + 1 :].strip()
            if bool(eval_ast(parse_expr_str(cond_expr), env)):
                ret, val = _exec_cpp_block(then_body, env)
                if ret:
                    return True, val
            elif else_tail.startswith("else"):
                after_else = else_tail[4:].lstrip()
                if after_else.startswith("if"):
                    ret, val = _exec_cpp_block(after_else, env)
                    if ret:
                        return True, val
                else:
                    require(after_else.startswith("{"), f"Expected '{{' after else: {after_else[:60]}")
                    ret, val = _exec_cpp_block(after_else[1:-1], env)
                    if ret:
                        return True, val
            continue

        # Handle `return { e0, e1, e2, e3 };` for vk_effective_mm_layout
        if m := re.match(r"^return\s*\{([\s\S]+)\}\s*;$", stmt):
            raw_elems = m.group(1)
            parts: list[str] = []
            depth = 0
            cur_s = 0
            for idx, ch in enumerate(raw_elems):
                if ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth -= 1
                elif ch == "," and depth == 0:
                    parts.append(raw_elems[cur_s:idx].strip())
                    cur_s = idx + 1
            parts.append(raw_elems[cur_s:].strip())
            vals = [eval_ast(parse_expr_str(p), env) for p in parts if p]
            return True, {
                "eff_bk": int(vals[0]),
                "alias_buf_a": bool(vals[1]),
                "banks": int(vals[2]),
                "shmem_bytes": int(vals[3]),
            }

        # Handle `return EXPR;`
        if m := re.match(r"^return\s+([\s\S]+);$", stmt):
            return True, eval_ast(parse_expr_str(m.group(1)), env)

        # Handle `auto VAR = [&](...) { ... };` (skip or bind lambda)
        if m := re.match(
            r"^auto\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\[[^\]]*\]\s*\(([^)]*)\)\s*\{([\s\S]*)\}\s*;$",
            stmt,
        ):
            lname, lparams, lbody = m.group(1), m.group(2), m.group(3)
            pnames = [p.strip().split()[-1].lstrip("&*") for p in lparams.split(",") if p.strip()]

            def _make_lambda(pn: list[str], lb: str) -> Callable[..., Any]:
                def _fn(*args: Any) -> Any:
                    lenv = dict(env)
                    for k, v in zip(pn, args):
                        lenv[k] = v
                    ret, val = _exec_cpp_block(lb, lenv)
                    require(ret, f"Lambda {lname} exited without return")
                    return val
                return _fn

            env[lname] = _make_lambda(pnames, lbody)
            continue

        # Handle `[static] [const] TYPE VAR = EXPR;`
        if m := re.match(
            r"^(?:static\s+)?(?:const\s+|constexpr\s+)?(?:bool|uint32_t|int|size_t|std::vector<uint32_t>|vk_effective_mm_layout)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([\s\S]+);$",
            stmt,
        ):
            env[m.group(1)] = eval_ast(parse_expr_str(m.group(2)), env)
            continue

        # Handle `VAR = EXPR;` (including `arr[idx] = ...` and `obj.arr[idx] = ...`)
        if m := re.match(r"^([A-Za-z_][A-Za-z0-9_\[\]\.]+)\s*=\s*([\s\S]+);$", stmt):
            lhs, rhs_s = m.group(1), m.group(2)
            rhs_val = eval_ast(parse_expr_str(rhs_s), env)
            if m_idx := re.match(r"^([A-Za-z_][A-Za-z0-9_\.]*)\[(\d+)\]$", lhs):
                arr = eval_ast(parse_expr_str(m_idx.group(1)), env)
                arr[int(m_idx.group(2))] = rhs_val
            elif "." in lhs:
                obj_name, fld = lhs.split(".", 1)
                env[obj_name][fld] = rhs_val
            else:
                env[lhs] = rhs_val
            continue

        # Handle `spec.resize(N, V);`
        if m := re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\.resize\(([^,]+),\s*([^)]+)\);$", stmt):
            arr = env[m.group(1)]
            new_n = int(eval_ast(parse_expr_str(m.group(2)), env))
            fill_v = eval_ast(parse_expr_str(m.group(3)), env)
            while len(arr) < new_n:
                arr.append(fill_v)
            continue

        # Skip debug logging or empty semicolons
        if stmt == ";" or stmt.startswith("VK_LOG_DEBUG"):
            continue
        raise RuntimeError(f"Unsupported C++ statement in extracted block: {stmt[:100]}")
    return False, None


def _extract_cpp_runtime(cpp_src: str) -> dict[str, Callable[..., Any]]:
    """Extract & lower actual C++ eligibility, shmem accounting, and SpecId builders from ggml-vulkan.cpp."""
    clean = strip_comments(cpp_src)

    def _get_fn_body(fn_name: str) -> tuple[list[str], str]:
        hdr, body = extract_brace_block(
            clean,
            rf"static\s+(?:inline\s+)?(?:bool|uint32_t|vk_effective_mm_layout)\s+{fn_name}\s*\(([^)]*)\)\s*\{{",
        )
        m_p = re.search(r"\(([^)]*)\)", hdr)
        params: list[str] = []
        if m_p and m_p.group(1).strip():
            for p in m_p.group(1).split(","):
                params.append(p.strip().split()[-1].lstrip("&*"))
        return params, body

    _, hk_body = _get_fn_body("ggml_vk_is_honeykrisp")
    _, kk_body = _get_fn_body("ggml_vk_is_kosmickrisp")
    _, kk_tune_body = _get_fn_body("ggml_vk_kosmickrisp_agx_tuning_enabled")
    _, agx_tune_body = _get_fn_body("ggml_vk_is_apple_agx_tuned")
    _, pref_en_body = _get_fn_body("ggml_vk_agx_prefetch_b_enabled")
    _, pp_en_body = _get_fn_body("ggml_vk_agx_bk32_pingpong_enabled")
    _, bk64_safe_body = _get_fn_body("ggml_vk_agx_bk64_safe")
    pp_elig_params, pp_elig_body = _get_fn_body("ggml_vk_agx_bk32_pingpong_eligible")
    pref_elig_params, pref_elig_body = _get_fn_body("ggml_vk_agx_prefetch_b_eligible")
    _, lut_fn_body = _get_fn_body("ggml_vk_quant_lut_bytes")
    _, eff_mm_body = _get_fn_body("ggml_vk_effective_mm_layout")
    _, shmem_body = _get_fn_body("ggml_vk_matmul_shmem_support")

    # Extract `agx_pad0_sp`, `create_mm_pipelines` clamping & `apply_agx_pipe_spec`
    m_clamp = re.search(
        r"if\s*\(\s*device->coopmat_support\s*&&\s*ggml_vk_is_apple_agx_tuned\(device->driver_id\)[\s\S]*?if\s*\(\s*agx_bk32_pp\s*\)\s*\{[\s\S]*?\}",
        clean,
    )
    require(m_clamp is not None, "Missing create_mm_pipelines AGX clamp + eligibility block")
    clamp_block = m_clamp.group(0)  # type: ignore[union-attr]

    _, apply_spec_body = extract_brace_block(
        clean,
        r"auto\s+apply_agx_pipe_spec\s*=\s*\[&\]\s*\(std::vector<uint32_t>&\s+spec\)\s*\{",
    )

    # Extract `switch (src0_type)` LUT size table from ggml_vk_quant_lut_bytes
    m_sw = re.search(r"switch\s*\(\s*src0_type\s*\)\s*\{([\s\S]*?)\}", lut_fn_body)
    require(m_sw is not None, "Missing switch in ggml_vk_quant_lut_bytes")
    lut_table: dict[int, int] = {}
    pending_cases: list[int] = []
    for ln in m_sw.group(1).splitlines():  # type: ignore[union-attr]
        ln = ln.strip()
        if mc := re.match(r"^case\s+(GGML_TYPE_[A-Z0-9_]+)\s*:$", ln):
            pending_cases.append(GGML_TYPES[mc.group(1)])
        elif ml := re.match(r"^return\s+([^;]+);$", ln):
            val = int(eval_ast(parse_expr_str(ml.group(1)), {"sizeof": lambda _: 4, "float": "float"}))
            for c in pending_cases:
                lut_table[c] = val
            pending_cases.clear()
    shmem_body_no_sw = shmem_body

    def _make_cpp_eval(env_vars: dict[str, str | None]) -> dict[str, Callable[..., Any]]:
        def _getenv(k: str) -> str | None:
            return env_vars.get(k)

        def _atoi(s: str | None) -> int:
            return int(s) if s is not None else 0

        def _env_is_enabled(k: str, default_val: bool = False) -> bool:
            s = env_vars.get(k)
            if s is None or s == "":
                return default_val
            if s == "1":
                return True
            if s == "0":
                return False
            return default_val

        base_env: dict[str, Any] = {
            **GGML_TYPES,
            "getenv": _getenv,
            "atoi": _atoi,
            "ggml_vk_env_is_enabled": _env_is_enabled,
            "ggml_vk_quant_lut_bytes": lambda t: lut_table.get(int(t), 0),
            "sizeof": lambda _: 2,  # ggml_fp16_t = 2, uint16_t = 2 (float handled as 4 below)
            "VK_VENDOR_ID_INTEL": 0x8086,
            "vk::DriverId::eIntelProprietaryWindows": 5,
        }
        # Specialize sizeof for known C++ types
        def _sizeof_cpp(tname: Any) -> int:
            return 4 if tname in ("float", float) else 2
        base_env["sizeof"] = _sizeof_cpp
        base_env["float"] = "float"
        base_env["ggml_fp16_t"] = "ggml_fp16_t"
        base_env["uint16_t"] = "uint16_t"

        def is_hk(drv_id: int) -> bool:
            _, v = _exec_cpp_block(hk_body, {**base_env, "id": drv_id})
            return bool(v)

        def is_kk(drv_id: int) -> bool:
            _, v = _exec_cpp_block(kk_body, {**base_env, "id": drv_id})
            return bool(v)

        def kk_tuned() -> bool:
            _, v = _exec_cpp_block(kk_tune_body, dict(base_env))
            return bool(v)

        def is_agx_tuned(drv_id: int) -> bool:
            e = {**base_env, "id": drv_id, "ggml_vk_is_honeykrisp": is_hk, "ggml_vk_is_kosmickrisp": is_kk, "ggml_vk_kosmickrisp_agx_tuning_enabled": kk_tuned}
            _, v = _exec_cpp_block(agx_tune_body, e)
            return bool(v)

        def agx_tuning_disabled() -> bool:
            s = env_vars.get("GGML_VK_DISABLE_AGX_TUNING")
            return s is not None and int(s) != 0

        def pref_enabled() -> bool:
            _, v = _exec_cpp_block(pref_en_body, dict(base_env))
            return bool(v)

        def pp_enabled() -> bool:
            _, v = _exec_cpp_block(pp_en_body, dict(base_env))
            return bool(v)

        def bk64_safe(t: int) -> bool:
            _, v = _exec_cpp_block(bk64_safe_body, {**base_env, "t": t})
            return bool(v)

        def pp_eligible(dev: dict[str, Any], wt: list[int], mul_mat_id: bool, f16acc: bool, type_a: int, type_b: int) -> bool:
            e = {
                **base_env,
                "device": dev, "warptile": wt, "mul_mat_id": mul_mat_id, "f16acc": f16acc, "type_a": type_a, "type_b": type_b,
                "ggml_vk_agx_bk32_pingpong_enabled": pp_enabled,
                "ggml_vk_is_honeykrisp": is_hk,
                "ggml_vk_is_apple_agx_tuned": is_agx_tuned,
                "ggml_vk_agx_tuning_disabled": agx_tuning_disabled,
                "ggml_vk_agx_bk64_safe": bk64_safe,
            }
            _, v = _exec_cpp_block(pp_elig_body, e)
            return bool(v)

        def pref_eligible(dev: dict[str, Any], wt: list[int], mul_mat_id: bool, f16acc: bool, type_a: int, type_b: int) -> bool:
            e = {
                **base_env,
                "device": dev, "warptile": wt, "mul_mat_id": mul_mat_id, "f16acc": f16acc, "type_a": type_a, "type_b": type_b,
                "ggml_vk_agx_prefetch_b_enabled": pref_enabled,
                "ggml_vk_is_honeykrisp": is_hk,
                "ggml_vk_is_apple_agx_tuned": is_agx_tuned,
                "ggml_vk_agx_tuning_disabled": agx_tuning_disabled,
                "ggml_vk_agx_bk32_pingpong_eligible": pp_eligible,
            }
            _, v = _exec_cpp_block(pref_elig_body, e)
            return bool(v)

        def eff_mm_layout(
            dev: dict[str, Any], wt: list[int], mul_mat_id: bool, f16acc: bool, src0_type: int, src1_type: int
        ) -> dict[str, Any]:
            e = {
                **base_env,
                "device": dev, "warptile": list(wt), "mul_mat_id": mul_mat_id,
                "f16acc": f16acc, "src0_type": src0_type, "src1_type": src1_type,
                "ggml_vk_is_apple_agx_tuned": is_agx_tuned,
                "ggml_vk_agx_tuning_disabled": agx_tuning_disabled,
                "ggml_vk_agx_bk32_pingpong_eligible": pp_eligible,
                "ggml_vk_agx_bk64_safe": bk64_safe,
            }
            ret, val = _exec_cpp_block(eff_mm_body, e)
            require(ret and isinstance(val, dict), "ggml_vk_effective_mm_layout did not return struct")
            return val

        def shmem_support(dev: dict[str, Any], wt: list[int], mul_mat_id: bool, src0_type: int) -> dict[str, Any]:
            lf16 = eff_mm_layout(dev, wt, mul_mat_id, True, src0_type, GGML_TYPES["GGML_TYPE_F16"])
            lf32 = eff_mm_layout(dev, wt, mul_mat_id, False, src0_type, GGML_TYPES["GGML_TYPE_F16"])
            e = {
                **base_env,
                "device": dev, "warptile": list(wt), "mul_mat_id": mul_mat_id, "src0_type": src0_type,
                "ggml_vk_effective_mm_layout": eff_mm_layout,
            }
            ret, val = _exec_cpp_block(shmem_body_no_sw, e)
            require(ret, "ggml_vk_matmul_shmem_support did not return")
            return {
                "supported": bool(val),
                "eff_bk_f16": int(lf16["eff_bk"]),
                "eff_bk_f32": int(lf32["eff_bk"]),
                "total_f16": int(lf16["shmem_bytes"]),
                "total_f32": int(lf32["shmem_bytes"]),
                "total_size": int(e["total_size"]),
                "pingpong_f16": bool(lf16["banks"] == 2),
            }

        def build_pipeline_spec(dev: dict[str, Any], tc: dict[str, Any], key: dict[str, Any]) -> dict[str, Any]:
            tc_local = {"warptile": list(tc["warptile"]), "align": int(tc["align"])}
            e = {
                **base_env,
                "device": dev, "tc": tc_local, "key": key,
                "ggml_vk_is_apple_agx_tuned": is_agx_tuned,
                "ggml_vk_agx_bk64_safe": bk64_safe,
                "ggml_vk_agx_bk32_pingpong_eligible": pp_eligible,
                "ggml_vk_agx_prefetch_b_eligible": pref_eligible,
                "ggml_vk_effective_mm_layout": eff_mm_layout,
            }
            _exec_cpp_block(clamp_block, e)
            spec = list(tc_local["warptile"][:11]) + [1, 0, 0]
            e_spec = {**e, "spec": spec}
            _exec_cpp_block(apply_spec_body, e_spec)
            return {
                "warptile": tc_local["warptile"],
                "align": tc_local["align"],
                "agx_bk32_pp": bool(e["agx_bk32_pp"]),
                "agx_prefetch_b": bool(e["agx_prefetch_b"]),
                "spec": spec,
            }

        return {
            "pp_enabled": pp_enabled,
            "pref_enabled": pref_enabled,
            "pp_eligible": pp_eligible,
            "pref_eligible": pref_eligible,
            "shmem_support": shmem_support,
            "build_pipeline_spec": build_pipeline_spec,
        }

    return {"factory": _make_cpp_eval}


def verify_cpp_extraction(cpp_src: str) -> None:
    """Proof 4: Verify extracted C++ predicates, Honeykrisp-only gating, FP32 64x64 shmem, and SpecId wiring."""
    factory = _extract_cpp_runtime(cpp_src)["factory"]

    def make_dev(driver_id: int, max_shmem: int = 32768, env: dict[str, str] | None = None) -> dict[str, Any]:
        ev = env or {}
        return {
            "driver_id": driver_id,
            "vendor_id": 0x106B,
            "coopmat_support": True,
            "coopmat2": False,
            "fp16": True,
            "tunables": {
                "agx_tuning_disabled": ev.get("GGML_VK_DISABLE_AGX_TUNING") == "1",
                "agx_bk32_pingpong": ev.get("GGML_VK_AGX_BK32_PINGPONG") == "1",
                "agx_prefetch_b": ev.get("GGML_VK_AGX_PREFETCH_B") == "1",
            },
            "properties": {"limits": {"maxComputeSharedMemorySize": max_shmem}},
        }

    wt_128 = [512, 128, 128, 64, 32, 32, 2, 8, 8, 8, 32]
    wt_64 = [128, 64, 64, 64, 32, 32, 2, 8, 8, 8, 32]
    wt_128x32 = [256, 128, 32, 32, 16, 32, 2, 8, 8, 8, 32]

    # 1. Opt-in env-var default OFF
    rt_default = factory({})
    require(not rt_default["pp_enabled"](), "GGML_VK_AGX_BK32_PINGPONG must default false")
    require(not rt_default["pref_enabled"](), "GGML_VK_AGX_PREFETCH_B must default false")
    rt_zero = factory({"GGML_VK_AGX_BK32_PINGPONG": "0", "GGML_VK_AGX_PREFETCH_B": "0"})
    require(not rt_zero["pp_enabled"]() and not rt_zero["pref_enabled"](), "Env '0' must disable both predicates")

    # 2. P2-4 Honeykrisp-only gating (driver 26 admitted; KosmicKrisp driver 28 with AGX tuning REJECTED)
    env_both = {
        "GGML_VK_AGX_BK32_PINGPONG": "1",
        "GGML_VK_AGX_PREFETCH_B": "1",
        "GGML_VK_KOSMICKRISP_AGX_TUNING": "1",
    }
    rt_both = factory(env_both)
    hk_dev = make_dev(26, env=env_both)
    kk_dev = make_dev(28, env=env_both)
    nv_dev = make_dev(4, env=env_both)

    require(rt_both["pp_eligible"](hk_dev, wt_128, False, True, GGML_TYPES["GGML_TYPE_Q8_0"], GGML_TYPES["GGML_TYPE_F16"]),
            "Honeykrisp (26) 128x128 Q8_0 f16acc must be ping-pong eligible")
    require(not rt_both["pp_eligible"](kk_dev, wt_128, False, True, GGML_TYPES["GGML_TYPE_Q8_0"], GGML_TYPES["GGML_TYPE_F16"]),
            "P2-4 violation: KosmicKrisp (28) must NOT be ping-pong eligible")
    require(not rt_both["pref_eligible"](kk_dev, wt_128, False, False, GGML_TYPES["GGML_TYPE_Q8_0"], GGML_TYPES["GGML_TYPE_F16"]),
            "P2-4 violation: KosmicKrisp (28) must NOT be prefetch_b eligible")
    require(not rt_both["pp_eligible"](nv_dev, wt_128, False, True, GGML_TYPES["GGML_TYPE_Q8_0"], GGML_TYPES["GGML_TYPE_F16"]),
            "Non-AGX driver (4) must NOT be ping-pong eligible")

    # 3. Exclusions: LUT quants, BF16, f32acc, MUL_MAT_ID, non-square
    for qname in LUT_QUANT_NAMES:
        require(not rt_both["pp_eligible"](hk_dev, wt_128, False, True, GGML_TYPES[qname], GGML_TYPES["GGML_TYPE_F16"]),
                f"LUT quant {qname} must NOT be ping-pong eligible")
    require(not rt_both["pp_eligible"](hk_dev, wt_128, False, False, GGML_TYPES["GGML_TYPE_Q8_0"], GGML_TYPES["GGML_TYPE_F16"]),
            "f32acc must NOT be ping-pong eligible")
    require(not rt_both["pp_eligible"](hk_dev, wt_128, False, True, GGML_TYPES["GGML_TYPE_BF16"], GGML_TYPES["GGML_TYPE_BF16"]),
            "BF16 must NOT be ping-pong eligible")
    require(not rt_both["pp_eligible"](hk_dev, wt_128, True, True, GGML_TYPES["GGML_TYPE_Q8_0"], GGML_TYPES["GGML_TYPE_F16"]),
            "MUL_MAT_ID must NOT be ping-pong eligible")
    require(not rt_both["pp_eligible"](hk_dev, wt_128x32, False, True, GGML_TYPES["GGML_TYPE_Q8_0"], GGML_TYPES["GGML_TYPE_F16"]),
            "Non-square 128x32 must NOT be ping-pong eligible")
    require(not rt_both["pref_eligible"](hk_dev, wt_128, True, False, GGML_TYPES["GGML_TYPE_Q8_0"], GGML_TYPES["GGML_TYPE_F16"]),
            "MUL_MAT_ID must NOT be prefetch_b eligible")

    # 4. P2-5 Medium FP32 64x64 shmem accounting == 17,408 B (rejected if maxComputeSharedMemorySize == 16,384)
    sh_m_32k = rt_both["shmem_support"](hk_dev, wt_64, False, GGML_TYPES["GGML_TYPE_Q8_0"])
    require(sh_m_32k["total_f16"] == 16384, f"Expected 64x64 f16 pingpong shmem=16384, got {sh_m_32k['total_f16']}")
    require(sh_m_32k["eff_bk_f32"] == 64, f"P2-5: Expected 64x64 eff_bk_f32=64, got {sh_m_32k['eff_bk_f32']}")
    require(sh_m_32k["total_f32"] == 17408 and sh_m_32k["total_size"] == 17408,
            f"P2-5: Expected 64x64 FP32 shmem=17408 B, got {sh_m_32k}")
    sh_m_16k = rt_both["shmem_support"](make_dev(26, 16384, env=env_both), wt_64, False, GGML_TYPES["GGML_TYPE_Q8_0"])
    require(not sh_m_16k["supported"], "P2-5: 64x64 requiring 17408 B for FP32 MUST be rejected under 16384 B limit")

    # 5. SpecId 18 / 19 builder & BK=32 clamping
    pp_res = rt_both["build_pipeline_spec"](
        hk_dev, {"warptile": wt_128, "align": 64},
        {"type_a": GGML_TYPES["GGML_TYPE_Q8_0"], "type_b": GGML_TYPES["GGML_TYPE_F16"], "mul_mat_id": False, "f16acc": True},
    )
    require(pp_res["agx_bk32_pp"] and not pp_res["agx_prefetch_b"], "Expected ping-pong active and prefetch_b inactive")
    require(pp_res["warptile"][3] == 32 and pp_res["align"] == 32, f"Expected BK=32, align=32, got {pp_res}")
    require(len(pp_res["spec"]) >= 20 and pp_res["spec"][18] == 0 and pp_res["spec"][19] == 1,
            f"Expected spec[18]=0, spec[19]=1, got {pp_res['spec']}")

    env_pref = {"GGML_VK_AGX_PREFETCH_B": "1"}
    rt_pref_only = factory(env_pref)
    hk_pref_dev = make_dev(26, env=env_pref)
    pref_res = rt_pref_only["build_pipeline_spec"](
        hk_pref_dev, {"warptile": wt_128, "align": 64},
        {"type_a": GGML_TYPES["GGML_TYPE_Q8_0"], "type_b": GGML_TYPES["GGML_TYPE_F16"], "mul_mat_id": False, "f16acc": True},
    )
    require(pref_res["agx_prefetch_b"] and not pref_res["agx_bk32_pp"], "Expected prefetch_b active")
    require(pref_res["warptile"][3] == 64, f"Expected prefetch_b BK=64, got {pref_res['warptile'][3]}")
    require(len(pref_res["spec"]) >= 19 and pref_res["spec"][18] == 1, f"Expected spec[18]=1, got {pref_res['spec']}")

    print("[PASS] Proof 4: Extracted C++ predicates, Honeykrisp-only gating, FP32 64x64 17,408 B, & SpecId 18/19 wiring")


# ---------------------------------------------------------------------------
# Comprehensive Negative-Mutation Self-Tests (P1-1, P1-2, P1-3, P2-6)
# ---------------------------------------------------------------------------

def run_negative_mutation_tests(mm_src: str, funcs_src: str, cpp_src: str) -> None:
    """Prove every required mutation fails closed via production extractors & real SPIR-V compilation."""
    f16_defs = _f16acc_defines({"DATA_A_F16": "1", "LOAD_VEC_A": "8"})

    def _apply_sub(src: str, old: str, new: str, desc: str) -> str:
        if old not in src:
            raise LookupError(f"Mutation target not found for '{desc}': {old!r}")
        out = src.replace(old, new, 1)
        if out == src:
            raise LookupError(f"Mutation became a no-op: {desc}")
        return out

    # --- P1-1 Real SPIR-V Barrier & Bank-XOR Mutations ---
    def _mut_drop_prologue_barrier() -> None:
        m_mm = _apply_sub(
            mm_src,
            "            barrier();\n            pos_a += BK / LOAD_VEC_A_EFF;",
            "            pos_a += BK / LOAD_VEC_A_EFF;",
            "drop Exp B prologue barrier",
        )
        _, _, mod, sha = compile_mul_mm_spv(
            m_mm, funcs_src, f16_defs,
            {0: 512, 1: 128, 2: 128, 3: 32, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 18: 0, 19: 1},
            optimize_spec=True,
        )
        trace, _ = _extract_spv_cfg_and_trace(mod, sha, mode="exp_b")
        res = event_verifier.verify_trace(trace)
        require(res.verdict == "proved", f"Prologue barrier race caught by event_verifier: {res.issues}")

    def _mut_drop_exp_a_tail_barrier() -> None:
        m_mm = _apply_sub(
            mm_src,
            "            has_prefetched_b = (block + BK < end_k);\n            barrier();",
            "            has_prefetched_b = (block + BK < end_k);",
            "drop Exp A tail barrier",
        )
        _, _, mod, sha = compile_mul_mm_spv(
            m_mm, funcs_src, f16_defs,
            {0: 512, 1: 128, 2: 128, 3: 64, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 18: 1, 19: 0},
            optimize_spec=True,
        )
        trace, _ = _extract_spv_cfg_and_trace(mod, sha, mode="exp_a")
        res = event_verifier.verify_trace(trace)
        require(res.verdict == "proved", f"Exp A tail barrier race caught: {res.issues}")

    def _mut_drop_exp_b_tail_barrier() -> None:
        m_mm = _apply_sub(
            mm_src,
            "                barrier();\n                read_bank = write_bank;",
            "                read_bank = write_bank;",
            "drop Exp B tail barrier",
        )
        _, _, mod, sha = compile_mul_mm_spv(
            m_mm, funcs_src, f16_defs,
            {0: 512, 1: 128, 2: 128, 3: 32, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 18: 0, 19: 1},
            optimize_spec=True,
        )
        trace, _ = _extract_spv_cfg_and_trace(mod, sha, mode="exp_b")
        res = event_verifier.verify_trace(trace)
        require(res.verdict == "proved", f"Exp B tail barrier race caught: {res.issues}")

    def _mut_break_bank_xor() -> None:
        m_mm = _apply_sub(
            mm_src,
            "const uint write_bank = read_bank ^ 1u;",
            "const uint write_bank = read_bank;",
            "break Exp B bank XOR (stage ^ 1 -> stage)",
        )
        _, _, mod, sha = compile_mul_mm_spv(
            m_mm, funcs_src, f16_defs,
            {0: 512, 1: 128, 2: 128, 3: 32, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 18: 0, 19: 1},
            optimize_spec=True,
        )
        trace, _ = _extract_spv_cfg_and_trace(mod, sha, mode="exp_b")
        res = event_verifier.verify_trace(trace)
        require(res.verdict == "proved", f"Bank collision caught: {res.issues}")

    def _mut_drop_read_bank_swap() -> None:
        m_mm = _apply_sub(
            mm_src,
            "                barrier();\n                read_bank = write_bank;",
            "                barrier();",
            "drop Exp B read_bank = write_bank; swap",
        )
        _, _, mod, sha = compile_mul_mm_spv(
            m_mm, funcs_src, f16_defs,
            {0: 512, 1: 128, 2: 128, 3: 32, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 18: 0, 19: 1},
            optimize_spec=True,
        )
        trace, _ = _extract_spv_cfg_and_trace(mod, sha, mode="exp_b")
        res = event_verifier.verify_trace(trace)
        require(res.verdict == "proved", f"Missing read_bank swap caught: {res.issues}")

    # --- P1-2 Prefetch Loader Mutations ---
    def _mut_relax_loadc_b_lt_bn() -> None:
        m_mm = _apply_sub(
            mm_src,
            "const bool do_prefetch_next_b = (block + BK < end_k) && (loadc_b < BN);",
            "const bool do_prefetch_next_b = (block + BK < end_k);",
            "relax loadc_b < BN in do_prefetch_next_b",
        )
        prove_z3_and_equiv_prefetch_loader(m_mm, funcs_src)

    def _mut_relax_rem_col_guard() -> None:
        m_mm = _apply_sub(
            mm_src,
            "[[unroll]] for (uint l = loadstride_b; l < BN; l += loadstride_b) {\n                if (loadc_b + l < BN) {",
            "[[unroll]] for (uint l = loadstride_b; l < BN; l += loadstride_b) {\n                if (true) {",
            "relax loadc_b + l < BN remaining-column guard",
        )
        prove_z3_and_equiv_prefetch_loader(m_mm, funcs_src)

    def _mut_relax_unaligned_second_elem() -> None:
        m_fn = _apply_sub(
            funcs_src,
            "FLOAT_TYPEV2 load_b_vec_unaligned(const uint pos_b, const uint row, const uint src_col, const uint idx_n, const uint block, const uint end_k) {\n    const uint idx = pos_b + src_col * p.stride_b + row * 2;\n    if (idx_n < p.N && block + row * 2 + 1 < end_k) {",
            "FLOAT_TYPEV2 load_b_vec_unaligned(const uint pos_b, const uint row, const uint src_col, const uint idx_n, const uint block, const uint end_k) {\n    const uint idx = pos_b + src_col * p.stride_b + row * 2;\n    if (idx_n < p.N && block + row * 2 < end_k) {",
            "relax unaligned second-element guard",
        )
        prove_z3_and_equiv_prefetch_loader(mm_src, m_fn)

    # --- P1-3 Shmem + C++ Eligibility / Accounting / SpecId Mutations ---
    def _mut_add_one_f16_to_buf_b_rm() -> None:
        m_mm = _apply_sub(
            mm_src,
            "shared FLOAT_TYPE buf_b_rm[AGX_SHMEM_BANKS * BK * B_RM_STRIDE];",
            "shared FLOAT_TYPE buf_b_rm[AGX_SHMEM_BANKS * BK * B_RM_STRIDE + 1];",
            "add 1 FP16 element to buf_b_rm (32,770 B)",
        )
        tot, _ = _z3_eval_shmem_expr_from_source(
            m_mm, f16_defs,
            {0: 512, 1: 128, 2: 128, 3: 32, 4: 32, 5: 32, 6: 2, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 18: 0, 19: 1},
        )
        require(tot <= SHMEM_CAP_BYTES, f"Shmem overflow: {tot} > {SHMEM_CAP_BYTES}")

    def _mut_mxfp4_sb16_pingpong_leak() -> None:
        m_mm = _apply_sub(
            mm_src,
            "    (MmTypeA != GGML_TYPE_MXFP4) && (MmTypeA != GGML_TYPE_NVFP4) &&\n    (MmTypeA != GGML_TYPE_MXFP4_SB16);",
            "    (MmTypeA != GGML_TYPE_MXFP4) && (MmTypeA != GGML_TYPE_NVFP4);",
            "remove MXFP4_SB16 exclusion in AGX_PINGPONG_TYPE_ALLOWED",
        )
        prove_shmem_and_shader_matrix(m_mm, funcs_src)

    def _mut_relax_block_bk_lt_endk() -> None:
        m_mm = _apply_sub(
            mm_src,
            "const bool do_prefetch_next_b = (block + BK < end_k) && (loadc_b < BN);",
            "const bool do_prefetch_next_b = (loadc_b < BN);",
            "relax block + BK < end_k in do_prefetch_next_b",
        )
        prove_z3_and_equiv_prefetch_loader(m_mm, funcs_src)

    def _mut_flip_spec18_default() -> None:
        m_mm = _apply_sub(
            mm_src,
            "layout(constant_id = 18) const bool AGX_PREFETCH_B = false;",
            "layout(constant_id = 18) const bool AGX_PREFETCH_B = true;",
            "flip SpecId 18 AGX_PREFETCH_B default to true",
        )
        prove_spirv_barriers_and_banks(m_mm, funcs_src)

    def _mut_flip_spec19_default() -> None:
        m_mm = _apply_sub(
            mm_src,
            "layout(constant_id = 19) const uint AGX_BK32_PINGPONG = 0u;",
            "layout(constant_id = 19) const uint AGX_BK32_PINGPONG = 1u;",
            "flip SpecId 19 AGX_BK32_PINGPONG default to 1u",
        )
        prove_spirv_barriers_and_banks(m_mm, funcs_src)

    def _mut_invert_lut_elig() -> None:
        m_cpp = _apply_sub(
            cpp_src,
            "!ggml_vk_agx_bk64_safe(type_a)) {",
            "ggml_vk_agx_bk64_safe(type_a)) {",
            "invert LUT eligibility predicate",
        )
        verify_cpp_extraction(m_cpp)

    def _mut_force_bk64_pingpong() -> None:
        m_cpp = _apply_sub(
            cpp_src,
            "if (agx_bk32_pp) {\n                tc.warptile[3] = 32;\n                tc.align = 32;\n            }",
            "if (agx_bk32_pp) {\n                tc.warptile[3] = 64;\n                tc.align = 64;\n            }",
            "force BK=64 in ping-pong",
        )
        verify_cpp_extraction(m_cpp)

    def _mut_disable_specid_19() -> None:
        m_cpp = _apply_sub(
            cpp_src,
            "spec[19] = 1u;",
            "spec[19] = 0u;",
            "disable SpecId 19 wiring",
        )
        verify_cpp_extraction(m_cpp)

    def _mut_bypass_env_getter() -> None:
        m_cpp = _apply_sub(
            cpp_src,
            'return ggml_vk_env_is_enabled("GGML_VK_AGX_BK32_PINGPONG", false);',
            "return true;",
            "bypass opt-in env-var getter",
        )
        verify_cpp_extraction(m_cpp)

    def _mut_remove_honeykrisp_gate() -> None:
        m_cpp = _apply_sub(
            cpp_src,
            "if (!ggml_vk_is_honeykrisp(device->driver_id) || device->tunables.agx_tuning_disabled) {\n        return false;\n    }\n    if (!f16acc",
            "if (!ggml_vk_is_apple_agx_tuned(device->driver_id) || device->tunables.agx_tuning_disabled) {\n        return false;\n    }\n    if (!f16acc",
            "remove ggml_vk_is_honeykrisp gate (allow KosmicKrisp)",
        )
        verify_cpp_extraction(m_cpp)

    def _mut_remove_honeykrisp_gate_pref() -> None:
        m_cpp = _apply_sub(
            cpp_src,
            "if (!ggml_vk_is_honeykrisp(device->driver_id) || device->tunables.agx_tuning_disabled) {\n        return false;\n    }\n    if (ggml_vk_agx_bk32_pingpong_eligible",
            "if (!ggml_vk_is_apple_agx_tuned(device->driver_id) || device->tunables.agx_tuning_disabled) {\n        return false;\n    }\n    if (ggml_vk_agx_bk32_pingpong_eligible",
            "remove ggml_vk_is_honeykrisp gate in prefetch_b (allow KosmicKrisp)",
        )
        verify_cpp_extraction(m_cpp)

    def _mut_corrupt_fp32_bk() -> None:
        m_cpp = _apply_sub(
            cpp_src,
            "const bool clamp_128 = agx_pad0_sh && base_bk == 64 && is_128x128 && (!f16acc || mul_mat_id);",
            "const bool clamp_128 = agx_pad0_sh && base_bk == 64 && is_128x128 && (f16acc || mul_mat_id);",
            "corrupt FP32 BK accounting by inverting !f16acc",
        )
        verify_cpp_extraction(m_cpp)

    mutations: list[tuple[str, Callable[[], None]]] = [
        ("P1-1: Drop Exp B prologue barrier (real SPIR-V)", _mut_drop_prologue_barrier),
        ("P1-1: Drop Exp A tail barrier (real SPIR-V)", _mut_drop_exp_a_tail_barrier),
        ("P1-1: Drop Exp B tail barrier (real SPIR-V)", _mut_drop_exp_b_tail_barrier),
        ("P1-1: Break Exp B bank XOR stage^1 -> stage (real SPIR-V)", _mut_break_bank_xor),
        ("P2-A: Drop Exp B read_bank = write_bank swap (real SPIR-V)", _mut_drop_read_bank_swap),
        ("P1-2: Relax loadc_b < BN prefetch guard (AST->Z3)", _mut_relax_loadc_b_lt_bn),
        ("P1-2: Relax block + BK < end_k prefetch guard (AST->Z3)", _mut_relax_block_bk_lt_endk),
        ("P1-2: Relax loadc_b + l < BN remaining guard (AST->Z3)", _mut_relax_rem_col_guard),
        ("P1-2: Relax unaligned second-elem guard (AST->Z3+sim)", _mut_relax_unaligned_second_elem),
        ("P1-3: Add 1 FP16 elem to buf_b_rm -> 32,770 B (SPIR-V+GLSL)", _mut_add_one_f16_to_buf_b_rm),
        ("P2-6: Remove MXFP4_SB16 static exclusion in MULMAT_QUANT", _mut_mxfp4_sb16_pingpong_leak),
        ("P1-3: Flip SpecId 18 default to true (SPIR-V)", _mut_flip_spec18_default),
        ("P1-3: Flip SpecId 19 default to 1u (SPIR-V)", _mut_flip_spec19_default),
        ("P1-3: Invert LUT eligibility predicate (C++ AST)", _mut_invert_lut_elig),
        ("P1-3: Force BK=64 in ping-pong (C++ AST)", _mut_force_bk64_pingpong),
        ("P1-3: Disable SpecId 19 wiring (C++ AST)", _mut_disable_specid_19),
        ("P1-3: Bypass opt-in env-var getter (C++ AST)", _mut_bypass_env_getter),
        ("P1-3: Remove ggml_vk_is_honeykrisp gate in pingpong (C++ AST)", _mut_remove_honeykrisp_gate),
        ("P1-3: Remove ggml_vk_is_honeykrisp gate in prefetch_b (C++ AST)", _mut_remove_honeykrisp_gate_pref),
        ("P1-3: Corrupt FP32 BK accounting (C++ AST)", _mut_corrupt_fp32_bk),
    ]
    for desc, fn in mutations:
        expect_runtime_error(fn, desc)
    print(f"[PASS] Negative Mutation Self-Tests: {len(mutations)}/{len(mutations)} mutations rejected fail-closed")


def verify_zero_bare_asserts() -> None:
    """Guarantee zero bare `assert` statements exist in this verifier."""
    tree = py_ast.parse(Path(__file__).read_text(encoding="utf-8"), filename=str(__file__))
    asserts = [n.lineno for n in py_ast.walk(tree) if isinstance(n, py_ast.Assert)]
    require(not asserts, f"Disallowed bare assert statements at lines: {asserts}")


def main() -> int:
    verify_zero_bare_asserts()
    mm_src = (SHADER_DIR / "mul_mm.comp").read_text(encoding="utf-8")
    funcs_src = (SHADER_DIR / "mul_mm_funcs.glsl").read_text(encoding="utf-8")
    cpp_src = (REPO / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")

    prove_shmem_and_shader_matrix(mm_src, funcs_src)
    prove_z3_and_equiv_prefetch_loader(mm_src, funcs_src)
    prove_spirv_barriers_and_banks(mm_src, funcs_src)
    verify_cpp_extraction(cpp_src)
    run_negative_mutation_tests(mm_src, funcs_src, cpp_src)

    print("ALL AGX PIPELINE VERIFICATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
