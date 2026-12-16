"""Real GLSL shader emitter wrapping Sandrune's vulkan-shaders/ plus GF(2) & structural mutations."""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .device_profiles import DeviceProfile, resolve_device_profile
from .gf2_layout import swizzle_is_active
from .kernel_space import KernelGenome

REPO_ROOT = Path(__file__).resolve().parents[3]
SHADERS_DIR = REPO_ROOT / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders"
BUILD_CACHE_DIR = Path("/tmp/sandrune-evolve-shaders")

_INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)
_COMPILER_VERSION_CACHE: Dict[Tuple[str, int, int], str] = {}
_COMPILER_PROBE_CACHE: Dict[Tuple[str, int, int], Tuple[bool, Tuple[int, ...]]] = {}


def _is_executable_file(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    cand = os.path.expanduser(path)
    if os.path.isfile(cand) and os.access(cand, os.X_OK):
        return cand
    return None


def _probe_compiler_capability(compiler_bin: str) -> Tuple[bool, Tuple[int, ...]]:
    """Return (supports_int_dot_product, parsed_version_tuple) cached by file identity."""
    resolved = str(Path(os.path.expanduser(compiler_bin)).resolve())
    try:
        st = os.stat(resolved)
    except OSError:
        return (False, ())
    cache_k = (resolved, int(st.st_mtime_ns), int(st.st_size))
    cached = _COMPILER_PROBE_CACHE.get(cache_k)
    if cached is not None:
        return cached

    ver_res = subprocess.run([resolved, "--version"], text=True, capture_output=True)
    ver_text = (ver_res.stdout or "") + "\n" + (ver_res.stderr or "")
    nums: Tuple[int, ...] = ()
    m_shaderc = re.search(r"shaderc\s+v?(\d+(?:\.\d+)+)", ver_text, re.IGNORECASE)
    if m_shaderc:
        nums = tuple(int(x) for x in m_shaderc.group(1).split("."))
    else:
        m_gen = re.search(r"(\d+(?:\.\d+)+)", ver_text)
        if m_gen:
            nums = tuple(int(x) for x in m_gen.group(1).split("."))

    is_glslang = Path(resolved).name.lower().startswith("glslangvalidator")
    probe_src = (
        "#version 450\n"
        "#extension GL_EXT_integer_dot_product : require\n"
        "void main() { int a = dotPacked4x8EXT(0, 0); }\n"
    )
    if is_glslang:
        cmd = [resolved, "--stdin", "-S", "comp", "-V", "--target-env", "vulkan1.2", "-o", os.devnull]
    else:
        cmd = [resolved, "-fshader-stage=compute", "--target-env=vulkan1.2", "-", "-o", os.devnull]
    try:
        res = subprocess.run(cmd, input=probe_src, text=True, capture_output=True, timeout=5)
        supports_int_dot = (res.returncode == 0)
    except (OSError, subprocess.SubprocessError):
        supports_int_dot = False

    out = (supports_int_dot, nums)
    _COMPILER_PROBE_CACHE[cache_k] = out
    return out


def find_glslc() -> Optional[str]:
    """Discover a working GLSL-to-SPIR-V compiler, preferring newest GL_EXT_integer_dot_product-capable glslc."""
    explicit_glslc = _is_executable_file(os.environ.get("SANDRUNE_GLSLC"))
    if explicit_glslc is not None:
        return explicit_glslc

    raw_candidates: List[Optional[str]] = []
    for pdir in os.environ.get("PATH", "").split(os.pathsep):
        if pdir:
            raw_candidates.append(str(Path(pdir) / "glslc"))
    raw_candidates.extend(sorted(glob.glob("/opt/cs-vulkan-toolchain-*/bin/glslc"), reverse=True))
    raw_candidates.extend([
        "/usr/local/bin/glslc",
        "/usr/bin/glslc",
        str(Path.home() / ".local" / "bin" / "glslc"),
    ])

    explicit_glslang = _is_executable_file(os.environ.get("SANDRUNE_GLSLANG"))
    if explicit_glslang is not None and not any(_is_executable_file(c) is not None for c in raw_candidates):
        return explicit_glslang

    for pdir in os.environ.get("PATH", "").split(os.pathsep):
        if pdir:
            raw_candidates.append(str(Path(pdir) / "glslangValidator"))
    raw_candidates.extend(sorted(glob.glob("/opt/cs-vulkan-toolchain-*/bin/glslangValidator"), reverse=True))
    raw_candidates.extend([
        "/usr/local/bin/glslangValidator",
        "/usr/bin/glslangValidator",
        str(Path.home() / ".local" / "bin" / "glslangValidator"),
    ])

    found: List[Tuple[Tuple[int, int, Tuple[int, ...], int], str]] = []
    seen_real: set[str] = set()
    for idx, cand in enumerate(raw_candidates):
        ok = _is_executable_file(cand)
        if ok is None:
            continue
        try:
            real = str(Path(ok).resolve())
        except OSError:
            real = ok
        if real in seen_real:
            continue
        seen_real.add(real)
        supports_int_dot, ver_tuple = _probe_compiler_capability(ok)
        is_glslc = 0 if Path(ok).name.lower().startswith("glslangvalidator") else 1
        found.append(((int(supports_int_dot), is_glslc, ver_tuple, -idx), ok))

    if not found:
        return None
    found.sort(key=lambda item: item[0], reverse=True)
    return found[0][1]


def _find_spirv_tool(env_var: str, tool_name: str, glslc_path: Optional[str] = None) -> Optional[str]:
    candidates: List[Optional[str]] = [
        os.environ.get(env_var),
        shutil.which(tool_name),
    ]
    if glslc_path:
        gpath = Path(os.path.expanduser(glslc_path))
        candidates.append(str(gpath.parent / tool_name))
        try:
            candidates.append(str(gpath.resolve().parent / tool_name))
        except OSError:
            pass
    candidates.extend(sorted(glob.glob(f"/opt/cs-vulkan-toolchain-*/bin/{tool_name}"), reverse=True))
    candidates.extend([
        f"/usr/local/bin/{tool_name}",
        f"/usr/bin/{tool_name}",
        str(Path.home() / ".local" / "bin" / tool_name),
    ])
    for cand in candidates:
        ok = _is_executable_file(cand)
        if ok is not None:
            return ok
    return None


def find_spirv_val(glslc_path: Optional[str] = None) -> Optional[str]:
    """Discover `spirv-val`, preferring explicit overrides and siblings of `glslc`."""
    return _find_spirv_tool("SANDRUNE_SPIRV_VAL", "spirv-val", glslc_path=glslc_path)


def find_spirv_dis(glslc_path: Optional[str] = None) -> Optional[str]:
    """Discover `spirv-dis`, preferring explicit overrides and siblings of `glslc`."""
    return _find_spirv_tool("SANDRUNE_SPIRV_DIS", "spirv-dis", glslc_path=glslc_path)


def _require_anchor(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _replace_exact(src: str, old: str, new: str, expected_count: int, label: str) -> str:
    actual = src.count(old)
    if actual != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} match(es) for {label}, found {actual}"
        )
    return src.replace(old, new)


def _subn_exact(
    pattern: re.Pattern[str],
    repl: Any,
    src: str,
    expected_count: int,
    label: str,
) -> str:
    out, actual = pattern.subn(repl, src)
    if actual != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} regex match(es) for {label}, found {actual}"
        )
    return out


def compiler_version_fingerprint(compiler_bin: str) -> str:
    """Return deterministic fingerprint capturing resolved compiler binary version, size, and mtime."""
    resolved = str(Path(os.path.expanduser(compiler_bin)).resolve())
    st = os.stat(resolved)
    cache_k = (resolved, int(st.st_mtime_ns), int(st.st_size))
    cached = _COMPILER_VERSION_CACHE.get(cache_k)
    if cached is not None:
        return cached
    res = subprocess.run([resolved, "--version"], text=True, capture_output=True)
    blob = f"rc={res.returncode}|{res.stdout.strip()}|{res.stderr.strip()}|size={st.st_size}|mtime={st.st_mtime_ns}"
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
    _COMPILER_VERSION_CACHE[cache_k] = digest
    return digest


def compute_transitive_includes_sha256(
    glsl_src: str,
    include_dir: Path = SHADERS_DIR,
) -> str:
    """Hash all transitively `#include`d local GLSL headers using glslc directory-first semantics."""
    root_dir = include_dir.resolve()
    seen: Dict[str, bytes] = {}
    queue: List[Tuple[str, Path]] = [(rel, root_dir) for rel in _INCLUDE_RE.findall(glsl_src)]
    visited: set[Path] = set()
    while queue:
        rel, search_dir = queue.pop(0)
        cand_local = (search_dir / rel).resolve()
        cand_root = (root_dir / rel).resolve()
        inc_path = cand_local if cand_local.is_file() else cand_root
        if not inc_path.is_file():
            raise FileNotFoundError(f"Included GLSL header not found: {cand_local}")
        if inc_path in visited:
            continue
        visited.add(inc_path)
        raw = inc_path.read_bytes()
        try:
            key = str(inc_path.relative_to(root_dir)).replace("\\", "/")
        except ValueError:
            key = str(inc_path)
        seen[key] = raw
        try:
            inc_txt = raw.decode("utf-8")
        except UnicodeDecodeError:
            inc_txt = ""
        for nested in _INCLUDE_RE.findall(inc_txt):
            queue.append((nested, inc_path.parent))
    h = hashlib.sha256()
    for rel in sorted(seen):
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(hashlib.sha256(seen[rel]).hexdigest().encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()[:16]


GLSLC_BIN = find_glslc() or "glslc"
SPIRV_VAL_BIN = find_spirv_val(GLSLC_BIN) or "spirv-val"
SPIRV_DIS_BIN = find_spirv_dis(GLSLC_BIN) or "spirv-dis"

GGML_TYPE_IDS: Dict[str, int] = {
    "f32": 0,
    "f16": 1,
    "q4_0": 2,
    "q4_1": 3,
    "q5_0": 6,
    "q5_1": 7,
    "q8_0": 8,
    "q2_K": 10,
    "q3_K": 11,
    "q4_K": 12,
    "q5_K": 13,
    "q6_K": 14,
    "iq4_nl": 20,
    "iq4_xs": 23,
    "bf16": 30,
    "tq1_0": 34,
    "tq2_0": 35,
    "mxfp4": 39,
    "q1_0": 41,
    "q2_0": 42,
}


@dataclass(frozen=True)
class SpirvStaticStats:
    spv_words: int
    spv_bytes: int
    ssa_defs: int
    load_ops: int
    store_ops: int
    fma_dp4a_ops: int
    coopmat_ops: int
    barrier_ops: int
    branch_ops: int
    shmem_vars: int
    declared_shmem_bytes: int
    est_vgprs: int
    est_spills: int


@dataclass(frozen=True)
class EmittedShader:
    genome_id: str
    spv_path: Path
    glsl_path: Path
    spec_constants: List[int]
    workgroup_size: Tuple[int, int, int]
    wg_denoms: Tuple[int, int, int]
    target_env: str
    glslc_opt: bool
    spirv_valid: bool
    validation_msg: str
    stats: Optional[SpirvStaticStats]
    spv_sha256: str = ""
    spec_constant_map: Tuple[Tuple[int, int], ...] = ()


def is_valid_spirv_bytes(raw: bytes) -> bool:
    """Verify minimum SPIR-V header length (20 bytes), 4-byte word alignment, and magic 0x07230203."""
    if len(raw) < 20 or (len(raw) % 4) != 0:
        return False
    return int.from_bytes(raw[:4], "little") == 0x07230203


def validate_matmul_spirv_semantics(
    spv_bytes: bytes,
    *,
    op: Optional[str] = None,
) -> Tuple[bool, Tuple[str, ...]]:
    """Fail-closed binary SPIR-V verifier: compute entry, set=0 SSBO bindings, SSA taint, no constant output stores, and dominating Workgroup barriers."""
    if not is_valid_spirv_bytes(spv_bytes):
        return False, ("spv_invalid_header",)

    word_count = len(spv_bytes) // 4
    words = struct.unpack(f"<{word_count}I", spv_bytes)

    OP_EXT_INST_IMPORT = 11
    OP_EXT_INST = 12
    OP_ENTRY_POINT = 15
    OP_TYPE_INT = 21
    OP_TYPE_POINTER = 32
    OP_CONSTANT_TRUE = 41
    OP_CONSTANT_FALSE = 42
    OP_CONSTANT = 43
    OP_CONSTANT_COMPOSITE = 44
    OP_CONSTANT_NULL = 46
    OP_SPEC_CONSTANT_TRUE = 48
    OP_SPEC_CONSTANT_FALSE = 49
    OP_SPEC_CONSTANT = 50
    OP_SPEC_CONSTANT_COMPOSITE = 51
    OP_SPEC_CONSTANT_OP = 52
    OP_FUNCTION = 54
    OP_FUNCTION_PARAMETER = 55
    OP_FUNCTION_END = 56
    OP_FUNCTION_CALL = 57
    OP_VARIABLE = 59
    OP_LOAD = 61
    OP_STORE = 62
    OP_ACCESS_CHAIN = 65
    OP_IN_BOUNDS_ACCESS_CHAIN = 66
    OP_PTR_ACCESS_CHAIN = 67
    OP_DECORATE = 71
    OP_VECTOR_EXTRACT_DYNAMIC = 77
    OP_VECTOR_INSERT_DYNAMIC = 78
    OP_VECTOR_SHUFFLE = 79
    OP_COMPOSITE_CONSTRUCT = 80
    OP_COMPOSITE_EXTRACT = 81
    OP_COMPOSITE_INSERT = 82
    OP_COPY_OBJECT = 83
    OP_SELECT = 169
    OP_BITCOUNT = 205
    OP_CONTROL_BARRIER = 224
    OP_PHI = 245
    OP_LABEL = 248
    OP_BRANCH = 249
    OP_BRANCH_CONDITIONAL = 250
    OP_SWITCH = 251
    OP_RETURN_VALUE = 254
    OP_SDOT = 4450
    OP_UDOT = 4451
    OP_SUDOT = 4452
    OP_SDOT_ACC_SAT = 4453
    OP_UDOT_ACC_SAT = 4454
    OP_SUDOT_ACC_SAT = 4455
    OP_COOPMAT_LOAD_KHR = 4457
    OP_COOPMAT_STORE_KHR = 4458
    OP_COOPMAT_MULADD_KHR = 4459
    OP_COOPMAT_LOAD_NV = 5357
    OP_COOPMAT_STORE_NV = 5358
    OP_COOPMAT_MULADD_NV = 5360

    DEC_BLOCK = 2
    DEC_BUFFER_BLOCK = 3
    DEC_BINDING = 33
    DEC_DESCRIPTOR_SET = 34
    SC_UNIFORM = 2
    SC_WORKGROUP = 4
    SC_PRIVATE = 6
    SC_FUNCTION = 7
    SC_STORAGE_BUFFER = 12
    SCOPE_WORKGROUP = 2
    EXEC_MODEL_GLCOMPUTE = 5
    GLSL_STD_450_FMA = 50

    CONSTANT_DEF_OPS = frozenset({
        OP_CONSTANT_TRUE,
        OP_CONSTANT_FALSE,
        OP_CONSTANT,
        OP_CONSTANT_COMPOSITE,
        OP_CONSTANT_NULL,
        OP_SPEC_CONSTANT_TRUE,
        OP_SPEC_CONSTANT_FALSE,
        OP_SPEC_CONSTANT,
        OP_SPEC_CONSTANT_COMPOSITE,
        OP_SPEC_CONSTANT_OP,
    })

    # Trivial constant-only wrapper ops that preserve constantness when all operands are constant
    CONST_WRAPPER_OPS = frozenset({
        OP_COPY_OBJECT,
        OP_COMPOSITE_CONSTRUCT,
        109, 110, 111, 112, 113, 114, 115, 116,  # Convert / QuantizeToF16
        124,  # OpBitcast
    })

    # Multiply / FMA / dot / coopmat / popcount compute ops that seed computed_from_inputs
    COMPUTE_SEED_OPS = frozenset({
        132,  # OpIMul
        133,  # OpFMul
        142,  # OpVectorTimesScalar
        143,  # OpMatrixTimesScalar
        144,  # OpVectorTimesMatrix
        145,  # OpMatrixTimesVector
        146,  # OpMatrixTimesMatrix
        148,  # OpDot
        OP_BITCOUNT,
        OP_SDOT,
        OP_UDOT,
        OP_SUDOT,
        OP_SDOT_ACC_SAT,
        OP_UDOT_ACC_SAT,
        OP_SUDOT_ACC_SAT,
        OP_COOPMAT_MULADD_KHR,
        OP_COOPMAT_MULADD_NV,
    })

    # Standard value-propagating ops (ops[2:] are all value operands)
    PROPAGATE_ALL_OPS = frozenset({
        OP_VECTOR_EXTRACT_DYNAMIC,
        OP_VECTOR_INSERT_DYNAMIC,
        OP_COMPOSITE_CONSTRUCT,
        OP_COPY_OBJECT,
        109, 110, 111, 112, 113, 114, 115, 116,  # Convert / QuantizeToF16
        124,  # OpBitcast
        126, 127, 128, 129, 130, 131, 134, 135, 136,  # Negate / Add / Sub / Div
        194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204,  # Shifts / Bitwise / BitField
        337, 338, 345, 346, 347, 348, 349, 350, 351, 352, 364, 365,  # Subgroup ops
    })

    has_compute_entry = False
    entry_fn_id: Optional[int] = None
    glsl_std_ids: set[int] = set()
    int_type_ids: set[int] = set()
    int_const_val: Dict[int, int] = {}
    const_ids: set[int] = set()
    ptr_storage_class: Dict[int, int] = {}
    ptr_pointee_type: Dict[int, int] = {}
    struct_block_types: set[int] = set()
    var_storage_class: Dict[int, int] = {}
    var_type_id: Dict[int, int] = {}
    var_binding: Dict[int, int] = {}
    var_descriptor_set: Dict[int, int] = {}

    fn_params: Dict[int, List[int]] = {}
    fn_returns: Dict[int, List[int]] = {}
    fn_insns: Dict[int, List[Tuple[int, Tuple[int, ...]]]] = {}
    has_workgroup_var = False
    has_barrier = False
    has_workgroup_scope_barrier = False

    idx = 5
    insns: List[Tuple[int, Tuple[int, ...]]] = []
    while idx < word_count:
        w0 = words[idx]
        opcode = w0 & 0xFFFF
        wc = w0 >> 16
        if wc < 1 or idx + wc > word_count:
            return False, ("spv_malformed_instruction",)
        ops = words[idx + 1 : idx + wc]
        insns.append((opcode, ops))
        idx += wc

    # Pass 1: declarations, decorations, types, constants, variables, and function bodies
    cur_fn: Optional[int] = None
    for opcode, ops in insns:
        if opcode == OP_ENTRY_POINT and len(ops) >= 2 and ops[0] == EXEC_MODEL_GLCOMPUTE:
            has_compute_entry = True
            if entry_fn_id is None:
                entry_fn_id = ops[1]
        elif opcode == OP_EXT_INST_IMPORT and len(ops) >= 2:
            raw_name = struct.pack(f"<{len(ops) - 1}I", *ops[1:])
            name = raw_name.split(b"\x00", 1)[0].decode("ascii", errors="ignore")
            if name == "GLSL.std.450":
                glsl_std_ids.add(ops[0])
        elif opcode == OP_DECORATE and len(ops) >= 2:
            target, dec = ops[0], ops[1]
            if dec == DEC_BINDING and len(ops) >= 3:
                var_binding[target] = ops[2]
            elif dec == DEC_DESCRIPTOR_SET and len(ops) >= 3:
                var_descriptor_set[target] = ops[2]
            elif dec in (DEC_BLOCK, DEC_BUFFER_BLOCK):
                struct_block_types.add(target)
        elif opcode == OP_TYPE_INT and len(ops) >= 2:
            int_type_ids.add(ops[0])
        elif opcode == OP_TYPE_POINTER and len(ops) >= 3:
            ptr_storage_class[ops[0]] = ops[1]
            ptr_pointee_type[ops[0]] = ops[2]
        elif opcode in CONSTANT_DEF_OPS and len(ops) >= 2:
            res_ty, res_id = ops[0], ops[1]
            const_ids.add(res_id)
            if opcode in (OP_CONSTANT, OP_SPEC_CONSTANT) and res_ty in int_type_ids and len(ops) >= 3:
                int_const_val[res_id] = ops[2]
        elif opcode == OP_VARIABLE and len(ops) >= 3:
            res_ty, res_id, sc = ops[0], ops[1], ops[2]
            var_storage_class[res_id] = sc
            var_type_id[res_id] = res_ty
            if sc == SC_WORKGROUP:
                has_workgroup_var = True
        elif opcode == OP_FUNCTION and len(ops) >= 2:
            cur_fn = ops[1]
            fn_params[cur_fn] = []
            fn_returns[cur_fn] = []
            fn_insns[cur_fn] = []
        elif opcode == OP_FUNCTION_END:
            cur_fn = None
        elif cur_fn is not None:
            fn_insns[cur_fn].append((opcode, ops))
            if opcode == OP_FUNCTION_PARAMETER and len(ops) >= 2:
                fn_params[cur_fn].append(ops[1])
            elif opcode == OP_RETURN_VALUE and len(ops) >= 1:
                fn_returns[cur_fn].append(ops[0])
            elif opcode == OP_CONTROL_BARRIER:
                has_barrier = True
                if len(ops) >= 1 and int_const_val.get(ops[0]) == SCOPE_WORKGROUP:
                    has_workgroup_scope_barrier = True

    storage_vars: set[int] = set()
    set0_storage_vars: set[int] = set()
    workgroup_vars: set[int] = set()
    mem_vars: set[int] = set()  # Workgroup / Function / Private memory slots
    bound_storage_bindings: set[int] = set()
    ptr_root_var: Dict[int, int] = {}

    for vid, sc in var_storage_class.items():
        is_ssbo = sc == SC_STORAGE_BUFFER
        if not is_ssbo and sc == SC_UNIFORM:
            pointee = ptr_pointee_type.get(var_type_id.get(vid, -1), -1)
            if pointee in struct_block_types or vid in var_binding:
                is_ssbo = True
        if is_ssbo:
            storage_vars.add(vid)
            ptr_root_var[vid] = vid
            # Require explicit DescriptorSet == 0 so layout(set=1, binding=2) cannot spoof set=0 SSBOs
            if var_descriptor_set.get(vid) == 0:
                set0_storage_vars.add(vid)
                if vid in var_binding:
                    bound_storage_bindings.add(var_binding[vid])
        elif sc in (SC_WORKGROUP, SC_FUNCTION, SC_PRIVATE):
            mem_vars.add(vid)
            ptr_root_var[vid] = vid
            if sc == SC_WORKGROUP:
                workgroup_vars.add(vid)

    # Pass 2: fixed-point SSA + memory-slot + inter-procedural load -> compute -> store taint & const propagation
    input_tainted: set[int] = set()
    computed_from_inputs: set[int] = set()
    var_input_tainted: set[int] = set()
    var_computed_tainted: set[int] = set()
    storage_load_bindings: set[int] = set()
    storage_store_bindings: set[int] = set()
    binding2_computed_store = False
    binding2_constant_store = False
    any_storage_load = False
    any_storage_store = False
    has_compute_op = False

    for _iter in range(32):
        changed = False
        for opcode, ops in insns:
            if opcode in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN, OP_PTR_ACCESS_CHAIN) and len(ops) >= 3:
                res_id, base = ops[1], ops[2]
                if base in ptr_root_var and ptr_root_var.get(res_id) != ptr_root_var[base]:
                    ptr_root_var[res_id] = ptr_root_var[base]
                    changed = True
            elif opcode == OP_COPY_OBJECT and len(ops) >= 3:
                res_id, src = ops[1], ops[2]
                if src in ptr_root_var and ptr_root_var.get(res_id) != ptr_root_var[src]:
                    ptr_root_var[res_id] = ptr_root_var[src]
                    changed = True
                if src in input_tainted and res_id not in input_tainted:
                    input_tainted.add(res_id)
                    changed = True
                if src in computed_from_inputs and res_id not in computed_from_inputs:
                    computed_from_inputs.add(res_id)
                    changed = True
                if src in const_ids and res_id not in const_ids and res_id not in input_tainted:
                    const_ids.add(res_id)
                    changed = True
            elif opcode == OP_PHI and len(ops) >= 4:
                res_id = ops[1]
                phi_vals = ops[2::2]
                for pv in phi_vals:
                    if pv in ptr_root_var and res_id not in ptr_root_var:
                        ptr_root_var[res_id] = ptr_root_var[pv]
                        changed = True
                    if pv in input_tainted and res_id not in input_tainted:
                        input_tainted.add(res_id)
                        changed = True
                    if pv in computed_from_inputs and res_id not in computed_from_inputs:
                        computed_from_inputs.add(res_id)
                        changed = True
            elif opcode == OP_FUNCTION_CALL and len(ops) >= 3:
                res_id, fn_id = ops[1], ops[2]
                args = ops[3:]
                params = fn_params.get(fn_id, [])
                for p_id, a_id in zip(params, args):
                    if a_id in ptr_root_var and p_id not in ptr_root_var:
                        ptr_root_var[p_id] = ptr_root_var[a_id]
                        changed = True
                    if a_id in input_tainted and p_id not in input_tainted:
                        input_tainted.add(p_id)
                        changed = True
                    if a_id in computed_from_inputs and p_id not in computed_from_inputs:
                        computed_from_inputs.add(p_id)
                        changed = True
                for rv in fn_returns.get(fn_id, []):
                    if rv in input_tainted and res_id not in input_tainted:
                        input_tainted.add(res_id)
                        changed = True
                    if rv in computed_from_inputs and res_id not in computed_from_inputs:
                        computed_from_inputs.add(res_id)
                        changed = True
            elif opcode in (OP_LOAD, OP_COOPMAT_LOAD_KHR, OP_COOPMAT_LOAD_NV) and len(ops) >= 3:
                res_id, ptr = ops[1], ops[2]
                root = ptr_root_var.get(ptr)
                if root in set0_storage_vars:
                    any_storage_load = True
                    b_idx = var_binding.get(root)
                    if b_idx is not None:
                        storage_load_bindings.add(b_idx)
                    # Input SSBO bindings (0, 1, or any non-output set=0 binding) seed input_tainted
                    if b_idx != 2 and res_id not in input_tainted:
                        input_tainted.add(res_id)
                        changed = True
                elif root in mem_vars:
                    if root in var_input_tainted and res_id not in input_tainted:
                        input_tainted.add(res_id)
                        changed = True
                    if root in var_computed_tainted and res_id not in computed_from_inputs:
                        computed_from_inputs.add(res_id)
                        changed = True
            elif opcode in (OP_STORE, OP_COOPMAT_STORE_KHR, OP_COOPMAT_STORE_NV) and len(ops) >= 2:
                ptr, val = ops[0], ops[1]
                root = ptr_root_var.get(ptr)
                if root in set0_storage_vars:
                    any_storage_store = True
                    b_idx = var_binding.get(root)
                    if b_idx is not None:
                        storage_store_bindings.add(b_idx)
                    if b_idx == 2:
                        if val in computed_from_inputs:
                            binding2_computed_store = True
                        if val in const_ids and val not in computed_from_inputs:
                            binding2_constant_store = True
                elif root in mem_vars:
                    if val in input_tainted and root not in var_input_tainted:
                        var_input_tainted.add(root)
                        changed = True
                    if val in computed_from_inputs and root not in var_computed_tainted:
                        var_computed_tainted.add(root)
                        changed = True
            elif opcode in COMPUTE_SEED_OPS and len(ops) >= 3:
                has_compute_op = True
                res_id = ops[1]
                data_ops = ops[2:]
                if any(o in input_tainted or o in computed_from_inputs for o in data_ops):
                    if res_id not in input_tainted:
                        input_tainted.add(res_id)
                        changed = True
                    if res_id not in computed_from_inputs:
                        computed_from_inputs.add(res_id)
                        changed = True
            elif opcode == OP_EXT_INST and len(ops) >= 4:
                res_id = ops[1]
                data_ops = ops[4:]
                is_fma = ops[2] in glsl_std_ids and ops[3] == GLSL_STD_450_FMA
                if is_fma:
                    has_compute_op = True
                    if any(o in input_tainted or o in computed_from_inputs for o in data_ops):
                        if res_id not in input_tainted:
                            input_tainted.add(res_id)
                            changed = True
                        if res_id not in computed_from_inputs:
                            computed_from_inputs.add(res_id)
                            changed = True
                elif ops[2] in glsl_std_ids:
                    if any(o in input_tainted for o in data_ops) and res_id not in input_tainted:
                        input_tainted.add(res_id)
                        changed = True
                    if any(o in computed_from_inputs for o in data_ops) and res_id not in computed_from_inputs:
                        computed_from_inputs.add(res_id)
                        changed = True
            elif opcode == OP_VECTOR_SHUFFLE and len(ops) >= 4:
                res_id = ops[1]
                data_ops = (ops[2], ops[3])
                if any(o in input_tainted for o in data_ops) and res_id not in input_tainted:
                    input_tainted.add(res_id)
                    changed = True
                if any(o in computed_from_inputs for o in data_ops) and res_id not in computed_from_inputs:
                    computed_from_inputs.add(res_id)
                    changed = True
            elif opcode == OP_COMPOSITE_EXTRACT and len(ops) >= 3:
                res_id, comp = ops[1], ops[2]
                if comp in input_tainted and res_id not in input_tainted:
                    input_tainted.add(res_id)
                    changed = True
                if comp in computed_from_inputs and res_id not in computed_from_inputs:
                    computed_from_inputs.add(res_id)
                    changed = True
            elif opcode == OP_COMPOSITE_INSERT and len(ops) >= 4:
                res_id = ops[1]
                data_ops = (ops[2], ops[3])
                if any(o in input_tainted for o in data_ops) and res_id not in input_tainted:
                    input_tainted.add(res_id)
                    changed = True
                if any(o in computed_from_inputs for o in data_ops) and res_id not in computed_from_inputs:
                    computed_from_inputs.add(res_id)
                    changed = True
            elif opcode == OP_SELECT and len(ops) >= 5:
                res_id = ops[1]
                data_ops = (ops[3], ops[4])
                if any(o in input_tainted for o in data_ops) and res_id not in input_tainted:
                    input_tainted.add(res_id)
                    changed = True
                if any(o in computed_from_inputs for o in data_ops) and res_id not in computed_from_inputs:
                    computed_from_inputs.add(res_id)
                    changed = True
            elif opcode in PROPAGATE_ALL_OPS and len(ops) >= 3:
                res_id = ops[1]
                data_ops = ops[2:]
                if any(o in input_tainted for o in data_ops) and res_id not in input_tainted:
                    input_tainted.add(res_id)
                    changed = True
                if any(o in computed_from_inputs for o in data_ops) and res_id not in computed_from_inputs:
                    computed_from_inputs.add(res_id)
                    changed = True
                if (
                    opcode in CONST_WRAPPER_OPS
                    and data_ops
                    and all(o in const_ids for o in data_ops)
                    and res_id not in const_ids
                    and res_id not in input_tainted
                ):
                    const_ids.add(res_id)
                    changed = True
        if not changed:
            break

    # Pass 3: Entry-function CFG + dominator check for Workgroup-scope barriers before Workgroup reads
    wg_barrier_dominates_read = True
    if has_workgroup_var and has_workgroup_scope_barrier and entry_fn_id is not None and entry_fn_id in fn_insns:
        # Propagate Workgroup-scope barrier and Workgroup load presence across helper functions
        fn_has_wg_bar: Dict[int, bool] = {fid: False for fid in fn_insns}
        fn_has_wg_load: Dict[int, bool] = {fid: False for fid in fn_insns}
        for fid, body in fn_insns.items():
            for opc, fops in body:
                if opc == OP_CONTROL_BARRIER and len(fops) >= 1 and int_const_val.get(fops[0]) == SCOPE_WORKGROUP:
                    fn_has_wg_bar[fid] = True
                elif opc in (OP_LOAD, OP_COOPMAT_LOAD_KHR, OP_COOPMAT_LOAD_NV) and len(fops) >= 3:
                    if ptr_root_var.get(fops[2]) in workgroup_vars:
                        fn_has_wg_load[fid] = True
        for _ in range(8):
            c_fn = False
            for fid, body in fn_insns.items():
                for opc, fops in body:
                    if opc == OP_FUNCTION_CALL and len(fops) >= 3:
                        callee = fops[2]
                        if fn_has_wg_bar.get(callee, False) and not fn_has_wg_bar[fid]:
                            fn_has_wg_bar[fid] = True
                            c_fn = True
                        if fn_has_wg_load.get(callee, False) and not fn_has_wg_load[fid]:
                            fn_has_wg_load[fid] = True
                            c_fn = True
            if not c_fn:
                break

        # Partition entry function into basic blocks
        succs: Dict[int, List[int]] = {}
        first_bar_pos: Dict[int, int] = {}
        last_load_pos: Dict[int, int] = {}
        entry_lbl: Optional[int] = None
        cur_lbl: Optional[int] = None
        pos_in_blk = 0
        for opc, fops in fn_insns[entry_fn_id]:
            if opc == OP_LABEL and len(fops) >= 1:
                cur_lbl = fops[0]
                if entry_lbl is None:
                    entry_lbl = cur_lbl
                succs.setdefault(cur_lbl, [])
                pos_in_blk = 0
            elif cur_lbl is not None:
                pos_in_blk += 1
                is_wg_bar = (
                    opc == OP_CONTROL_BARRIER
                    and len(fops) >= 1
                    and int_const_val.get(fops[0]) == SCOPE_WORKGROUP
                ) or (
                    opc == OP_FUNCTION_CALL
                    and len(fops) >= 3
                    and fn_has_wg_bar.get(fops[2], False)
                )
                is_wg_ld = (
                    opc in (OP_LOAD, OP_COOPMAT_LOAD_KHR, OP_COOPMAT_LOAD_NV)
                    and len(fops) >= 3
                    and ptr_root_var.get(fops[2]) in workgroup_vars
                ) or (
                    opc == OP_FUNCTION_CALL
                    and len(fops) >= 3
                    and fn_has_wg_load.get(fops[2], False)
                )
                if is_wg_bar and cur_lbl not in first_bar_pos:
                    first_bar_pos[cur_lbl] = pos_in_blk
                if is_wg_ld:
                    last_load_pos[cur_lbl] = pos_in_blk
                if opc == OP_BRANCH and len(fops) >= 1:
                    succs[cur_lbl] = [fops[0]]
                elif opc == OP_BRANCH_CONDITIONAL and len(fops) >= 3:
                    succs[cur_lbl] = [fops[1], fops[2]]
                elif opc == OP_SWITCH and len(fops) >= 2:
                    succs[cur_lbl] = [fops[1]] + list(fops[3::2])

        if entry_lbl is not None and last_load_pos:
            # Reachable blocks from entry_lbl
            reachable: set[int] = set()
            stack = [entry_lbl]
            while stack:
                b = stack.pop()
                if b in reachable:
                    continue
                reachable.add(b)
                for s in succs.get(b, ()):
                    if s not in reachable and s in succs:
                        stack.append(s)

            preds: Dict[int, List[int]] = {b: [] for b in reachable}
            for b in reachable:
                for s in succs.get(b, ()):
                    if s in preds:
                        preds[s].append(b)

            # Iterative dominator sets over reachable CFG blocks
            dom: Dict[int, set[int]] = {
                b: ({entry_lbl} if b == entry_lbl else set(reachable))
                for b in reachable
            }
            for _ in range(64):
                d_changed = False
                for b in reachable:
                    if b == entry_lbl:
                        continue
                    ps = preds.get(b, [])
                    if not ps:
                        continue
                    inter = set(dom[ps[0]])
                    for p in ps[1:]:
                        inter &= dom[p]
                    new_dom = inter | {b}
                    if new_dom != dom[b]:
                        dom[b] = new_dom
                        d_changed = True
                if not d_changed:
                    break

            reachable_load_blks = [b for b in last_load_pos if b in reachable]
            if reachable_load_blks:
                wg_barrier_dominates_read = any(
                    (
                        any(d in first_bar_pos for d in (dom[b] - {b}))
                        or (b in first_bar_pos and first_bar_pos[b] < last_load_pos[b])
                    )
                    for b in reachable_load_blks
                )

    reasons: List[str] = []
    if not has_compute_entry:
        reasons.append("spv_missing_glcompute_entry")
    if not storage_vars or not bound_storage_bindings:
        reasons.append("spv_missing_storage_bindings")
    elif not ({0, 2}.issubset(bound_storage_bindings)):
        reasons.append(f"spv_missing_expected_bindings:found={sorted(bound_storage_bindings)}")
    if not any_storage_load:
        reasons.append("spv_missing_storage_load")
    if not any_storage_store:
        reasons.append("spv_missing_output_store")
    elif 2 in bound_storage_bindings and 2 not in storage_store_bindings:
        reasons.append("spv_missing_binding2_output_store")
    if binding2_constant_store:
        reasons.append("spv_constant_output_store")
    if not has_compute_op:
        reasons.append("spv_missing_matmul_compute")
    elif 2 in storage_store_bindings and not binding2_computed_store:
        reasons.append("output_not_derived_from_input_compute")
    # Unconditional barrier invariant: any shader using Workgroup shmem MUST contain a dominating Workgroup-scope barrier
    if has_workgroup_var:
        if not has_barrier:
            reasons.append("spv_missing_workgroup_barrier")
        elif not has_workgroup_scope_barrier:
            reasons.append("spv_missing_workgroup_scope_barrier")
        elif not wg_barrier_dominates_read:
            reasons.append("spv_workgroup_barrier_does_not_dominate_read")

    return len(reasons) == 0, tuple(reasons)


def _ensure_ascii(src: str, context: str) -> None:
    for idx, ch in enumerate(src):
        if ord(ch) >= 128:
            raise ValueError(f"Non-ASCII character {ch!r} in emitted {context} at offset {idx}")


def mul_mm_b_type(genome: KernelGenome, profile: DeviceProfile) -> str:
    """Return exact B buffer element type matching ggml-vulkan.cpp pipeline creation."""
    if genome.op in ("mul_mat_vecq", "mul_mmq"):
        return "q8_1_x4"
    override = (genome.extra or {}).get("b_type")
    if isinstance(override, str) and override in ("f16", "f32"):
        return override
    if genome.op == "mul_mat_vec_fp":
        if getattr(profile, "prefer_f16_b", False) and profile.fp16_support:
            return "f16"
        return "f32"
    if genome.op == "mul_mm_scalar" and not profile.is_cpu:
        # Stock non-coopmat matmul pipelines take F32 B activations (matmul_quant_f32[_f16acc], matmul_f16_f32[_f16acc]).
        return "f32"
    return "f16"


def _build_mul_mm_defines(genome: KernelGenome, profile: DeviceProfile) -> Tuple[List[str], bool]:
    """Build exact preprocessor defines matching vulkan-shaders-gen.cpp for mul_mm.comp."""
    tname = genome.quant_type.lower()
    is_fp16_pipe = genome.op == "mul_mm_cm1" or genome.f16acc == 1 or profile.fp16_support
    coopmat = genome.op == "mul_mm_cm1"
    f16acc = genome.f16acc == 1 and is_fp16_pipe
    b_type = mul_mm_b_type(genome, profile)

    defs: List[str] = []
    if is_fp16_pipe:
        defs.append("FLOAT16=1")
    if coopmat:
        defs.append("COOPMAT=1")

    if f16acc:
        defs.extend([
            "ACC_TYPE=float16_t",
            "ACC_TYPEV2=f16vec2",
            "ACC_TYPE_VEC4=f16vec4",
            "ACC_TYPE_MAX=float16_t(65504.0)",
            "ACC_F16=1",
        ])
    else:
        defs.extend([
            "ACC_TYPE=float",
            "ACC_TYPEV2=vec2",
            "ACC_TYPE_VEC4=vec4",
        ])

    if is_fp16_pipe:
        defs.extend([
            "FLOAT_TYPE=float16_t",
            "FLOAT_TYPEV2=f16vec2",
            "FLOAT_TYPEV4=f16vec4",
            "FLOAT_TYPEV8=f16mat2x4",
            "LOAD_VEC_B=8",
        ])
    else:
        defs.extend([
            "FLOAT_TYPE=float",
            "FLOAT_TYPEV2=vec2",
            "FLOAT_TYPEV4=vec4",
            "FLOAT_TYPEV8=mat2x4",
            "LOAD_VEC_B=4",
        ])

    if b_type == "f16" and is_fp16_pipe:
        defs.extend([
            "B_TYPE=f16mat2x4",
            "B_TYPE_SCALAR=float16_t",
            "B_TYPEV4=f16vec4",
        ])
    else:
        defs.extend([
            f"B_TYPE={'mat2x4' if is_fp16_pipe else 'vec4'}",
            "B_TYPE_SCALAR=float",
            "B_TYPEV4=vec4",
        ])
    defs.append("D_TYPE=float")

    if tname in ("f16", "f32"):
        defs.append(f"DATA_A_{tname.upper()}=1")
        load_vec_a = "8" if (tname == "f16" and is_fp16_pipe) else "4"
        defs.append(f"LOAD_VEC_A={load_vec_a}")
    elif tname in ("iq4_xs", "iq4_nl", "mxfp4"):
        defs.append(f"DATA_A_{tname.upper()}=1")
        defs.append("LOAD_VEC_A=8" if tname in ("iq4_xs", "mxfp4") else "LOAD_VEC_A=4")
    else:
        defs.append("MULMAT_QUANT=1")

    return defs, (genome.quant_type not in ("f16", "f32", "iq4_xs", "iq4_nl", "mxfp4"))


def _emit_evolved_mul_mm_glsl(
    genome: KernelGenome,
    profile: DeviceProfile,
    include_dir: Path = SHADERS_DIR,
) -> str:
    """
    Create a self-contained evolved mul_mm.comp source delegating to Sandrune's exact
    mul_mm.comp / mul_mm_funcs.glsl while optionally patching:
      - GF(2) swizzle on buf_a and buf_b / buf_b_rm
      - COOPMAT_STAGE_ALIAS_BUF_A on non-AGX targets when requested
      - B row-major vs column-major toggle
      - Optional unroll hints (explicitly scoped across dense + ID paths)
    When genome.origin == 'baseline_sandrune_v06' and no swizzle/alias/unroll mutation is active,
    returns unmodified Sandrune mul_mm.comp verbatim!
    """
    if genome.use_uvec4_q4k_a != 0:
        raise ValueError(
            "use_uvec4_q4k_a is retired: mainline mul_mm_funcs.glsl already implements 8-weight uvec4 Q4_K loading with src_col"
        )
    orig_mm = (include_dir / "mul_mm.comp").read_text(encoding="utf-8")
    expected_pad = genome.shmem_pad if genome.op == "mul_mm_cm1" else 1
    expected_alias = (1 if (genome.f16acc == 1 and genome.quant_type != "bf16") else 0) if genome.op == "mul_mm_cm1" else 0
    expected_b_rm = 1 if genome.op == "mul_mm_cm1" else 0
    is_pure_baseline = (
        genome.origin == "baseline_sandrune_v06"
        and genome.swizzle_a is None
        and genome.swizzle_b is None
        and genome.shmem_pad == expected_pad
        and genome.stage_alias_buf_a == expected_alias
        and genome.b_row_major == expected_b_rm
        and genome.k_loop_unroll == 1
        and genome.load_unroll == 1
        and genome.use_uvec4_q4k_a == 0
    )
    if is_pure_baseline:
        return orig_mm

    orig_funcs = (include_dir / "mul_mm_funcs.glsl").read_text(encoding="utf-8")

    # Patch mul_mm_funcs.glsl inline so original repo files remain 100% untouched.
    funcs_src = orig_funcs
    if swizzle_is_active(genome.swizzle_a):
        assert_swz_a = genome.swizzle_a
        if assert_swz_a is None:
            raise RuntimeError("Unexpected None swizzle_a")
        swz_a_expr = assert_swz_a.to_glsl_col_expr("m", "k_pair")
        old_fn = (
            "uint a_shmem_index(uint m, uint k_pair) {\n"
            "    if (APPLY_SLM_A_RESHAPE) {\n"
            "        const uint tile_width = TK / 2;\n"
            "        return (k_pair / tile_width) * BM * tile_width\n"
            "             + m * tile_width\n"
            "             + k_pair % tile_width;\n"
            "    }\n"
            "    return m * SHMEM_STRIDE + k_pair;\n"
            "}"
        )
        new_fn = (
            "uint a_shmem_index(uint m, uint k_pair) {\n"
            f"    const uint skp = {swz_a_expr};\n"
            "    if (APPLY_SLM_A_RESHAPE) {\n"
            "        const uint tile_width = TK / 2;\n"
            "        return (skp / tile_width) * BM * tile_width\n"
            "             + m * tile_width\n"
            "             + skp % tile_width;\n"
            "    }\n"
            "    return m * SHMEM_STRIDE + skp;\n"
            "}"
        )
        funcs_src = _replace_exact(funcs_src, old_fn, new_fn, 1, "a_shmem_index in mul_mm_funcs.glsl")

    if swizzle_is_active(genome.swizzle_b):
        swz_b_obj = genome.swizzle_b
        if swz_b_obj is None:
            raise RuntimeError("Unexpected None swizzle_b")
        if genome.b_row_major and genome.op == "mul_mm_cm1":
            swz_b_expr_0 = swz_b_obj.to_glsl_col_expr("k", "n")
            swz_b_expr_1 = swz_b_obj.to_glsl_col_expr("(k + 1u)", "n")
            old_sb = (
                "void store_b(uint n, uint k_pair, FLOAT_TYPEV2 value) {\n"
                "#ifdef COOPMAT_B_ROW_MAJOR\n"
                "    const uint k = k_pair * 2;\n"
                "    buf_b_rm[k * B_RM_STRIDE + n] = value.x;\n"
                "    buf_b_rm[(k + 1) * B_RM_STRIDE + n] = value.y;\n"
                "#else\n"
                "    buf_b[n * SHMEM_STRIDE + k_pair] = value;\n"
                "#endif\n"
                "}"
            )
            new_sb = (
                "void store_b(uint n, uint k_pair, FLOAT_TYPEV2 value) {\n"
                "#ifdef COOPMAT_B_ROW_MAJOR\n"
                "    const uint k = k_pair * 2u;\n"
                f"    buf_b_rm[k * B_RM_STRIDE + {swz_b_expr_0}] = value.x;\n"
                f"    buf_b_rm[(k + 1u) * B_RM_STRIDE + {swz_b_expr_1}] = value.y;\n"
                "#else\n"
                "    buf_b[n * SHMEM_STRIDE + k_pair] = value;\n"
                "#endif\n"
                "}"
            )
            old_sb_agx = (
                "void store_b_agx(uint n, uint k_pair, FLOAT_TYPEV2 value) {\n"
                "    if (AGX_PINGPONG_ACTIVE) {\n"
                "#ifdef COOPMAT_B_ROW_MAJOR\n"
                "        const uint k = k_pair * 2;\n"
                "        buf_b_rm[agx_write_bank * BUF_B_RM_BANK_STRIDE + k * B_RM_STRIDE + n] = value.x;\n"
                "        buf_b_rm[agx_write_bank * BUF_B_RM_BANK_STRIDE + (k + 1) * B_RM_STRIDE + n] = value.y;\n"
                "#else\n"
                "        buf_b[n * SHMEM_STRIDE + k_pair] = value;\n"
                "#endif\n"
                "        return;\n"
                "    }\n"
                "    store_b(n, k_pair, value);\n"
                "}"
            )
            new_sb_agx = (
                "void store_b_agx(uint n, uint k_pair, FLOAT_TYPEV2 value) {\n"
                "    if (AGX_PINGPONG_ACTIVE) {\n"
                "#ifdef COOPMAT_B_ROW_MAJOR\n"
                "        const uint k = k_pair * 2u;\n"
                f"        buf_b_rm[agx_write_bank * BUF_B_RM_BANK_STRIDE + k * B_RM_STRIDE + {swz_b_expr_0}] = value.x;\n"
                f"        buf_b_rm[agx_write_bank * BUF_B_RM_BANK_STRIDE + (k + 1u) * B_RM_STRIDE + {swz_b_expr_1}] = value.y;\n"
                "#else\n"
                "        buf_b[n * SHMEM_STRIDE + k_pair] = value;\n"
                "#endif\n"
                "        return;\n"
                "    }\n"
                "    store_b(n, k_pair, value);\n"
                "}"
            )
        else:
            swz_b_expr = genome.swizzle_b.to_glsl_col_expr("n", "k_pair")
            old_sb = (
                "void store_b(uint n, uint k_pair, FLOAT_TYPEV2 value) {\n"
                "#ifdef COOPMAT_B_ROW_MAJOR\n"
                "    const uint k = k_pair * 2;\n"
                "    buf_b_rm[k * B_RM_STRIDE + n] = value.x;\n"
                "    buf_b_rm[(k + 1) * B_RM_STRIDE + n] = value.y;\n"
                "#else\n"
                "    buf_b[n * SHMEM_STRIDE + k_pair] = value;\n"
                "#endif\n"
                "}"
            )
            new_sb = (
                "void store_b(uint n, uint k_pair, FLOAT_TYPEV2 value) {\n"
                "#ifdef COOPMAT_B_ROW_MAJOR\n"
                "    const uint k = k_pair * 2;\n"
                "    buf_b_rm[k * B_RM_STRIDE + n] = value.x;\n"
                "    buf_b_rm[(k + 1) * B_RM_STRIDE + n] = value.y;\n"
                "#else\n"
                f"    buf_b[n * SHMEM_STRIDE + {swz_b_expr}] = value;\n"
                "#endif\n"
                "}"
            )
            old_sb_agx = (
                "void store_b_agx(uint n, uint k_pair, FLOAT_TYPEV2 value) {\n"
                "    if (AGX_PINGPONG_ACTIVE) {\n"
                "#ifdef COOPMAT_B_ROW_MAJOR\n"
                "        const uint k = k_pair * 2;\n"
                "        buf_b_rm[agx_write_bank * BUF_B_RM_BANK_STRIDE + k * B_RM_STRIDE + n] = value.x;\n"
                "        buf_b_rm[agx_write_bank * BUF_B_RM_BANK_STRIDE + (k + 1) * B_RM_STRIDE + n] = value.y;\n"
                "#else\n"
                "        buf_b[n * SHMEM_STRIDE + k_pair] = value;\n"
                "#endif\n"
                "        return;\n"
                "    }\n"
                "    store_b(n, k_pair, value);\n"
                "}"
            )
            new_sb_agx = (
                "void store_b_agx(uint n, uint k_pair, FLOAT_TYPEV2 value) {\n"
                "    if (AGX_PINGPONG_ACTIVE) {\n"
                "#ifdef COOPMAT_B_ROW_MAJOR\n"
                "        const uint k = k_pair * 2;\n"
                "        buf_b_rm[agx_write_bank * BUF_B_RM_BANK_STRIDE + k * B_RM_STRIDE + n] = value.x;\n"
                "        buf_b_rm[agx_write_bank * BUF_B_RM_BANK_STRIDE + (k + 1) * B_RM_STRIDE + n] = value.y;\n"
                "#else\n"
                f"        buf_b[n * SHMEM_STRIDE + {swz_b_expr}] = value;\n"
                "#endif\n"
                "        return;\n"
                "    }\n"
                "    store_b(n, k_pair, value);\n"
                "}"
            )
        funcs_src = _replace_exact(funcs_src, old_sb, new_sb, 1, "store_b in mul_mm_funcs.glsl")
        if old_sb_agx in funcs_src:
            funcs_src = _replace_exact(funcs_src, old_sb_agx, new_sb_agx, 1, "store_b_agx in mul_mm_funcs.glsl")

    mm_src = orig_mm

    # Optional COOPMAT_STAGE_ALIAS_BUF_A override (disabled by default in mul_mm.comp unless ACC_TYPE_MAX & FLOAT16)
    if genome.stage_alias_buf_a == 0:
        mm_src = _replace_exact(
            mm_src,
            "#if defined(COOPMAT) && defined(ACC_TYPE_MAX) && defined(FLOAT16) && !defined(DATA_A_BF16)",
            "#if 0",
            1,
            "COOPMAT_STAGE_ALIAS_BUF_A guard in mul_mm.comp",
        )

    # Optional B row-major override
    if genome.b_row_major == 0:
        mm_src = _replace_exact(
            mm_src,
            "#if defined(COOPMAT) && defined(FLOAT16)\n#define COOPMAT_B_ROW_MAJOR 1",
            "#if 0\n#define COOPMAT_B_ROW_MAJOR 1",
            1,
            "COOPMAT_B_ROW_MAJOR guard in mul_mm.comp",
        )

    # Scalar path uses compile-time const SHMEM_STRIDE_PAD = 1; allow evolution over 0, 1, 2, 4.
    if genome.op != "mul_mm_cm1" and genome.shmem_pad != 1:
        old_scalar_pad = "#else\nconst uint SHMEM_STRIDE_PAD = 1;\nconst bool APPLY_SLM_A_RESHAPE = false;"
        new_scalar_pad = f"#else\nconst uint SHMEM_STRIDE_PAD = {int(genome.shmem_pad)}u;\nconst bool APPLY_SLM_A_RESHAPE = false;"
        mm_src = _replace_exact(mm_src, old_scalar_pad, new_scalar_pad, 1, "scalar SHMEM_STRIDE_PAD in mul_mm.comp")

    # Apply swizzle on reads in mul_mm.comp (both ROLL_SCALAR_K branches for scalar path)
    if swizzle_is_active(genome.swizzle_b):
        swz_b_rd = genome.swizzle_b
        if swz_b_rd is None:
            raise RuntimeError("Unexpected None swizzle_b")
        if genome.b_row_major and genome.op == "mul_mm_cm1":
            old_cb = "coopMatLoad(cache_b_col[cm_col], buf_b_rm, i * B_RM_STRIDE + warp_c * WN + cm_col * TN, B_RM_STRIDE, gl_CooperativeMatrixLayoutRowMajor);"
            col_expr = swz_b_rd.to_glsl_col_expr("i", "(warp_c * WN + cm_col * TN)")
            new_cb = f"coopMatLoad(cache_b_col[cm_col], buf_b_rm, i * B_RM_STRIDE + {col_expr}, B_RM_STRIDE, gl_CooperativeMatrixLayoutRowMajor);"
            mm_src = _replace_exact(mm_src, old_cb, new_cb, 2, "coopMatLoad cache_b_col in mul_mm.comp")
            old_cb_pp = "coopMatLoad(cache_b_col[cm_col], buf_b_rm, b_bank_off + i * B_RM_STRIDE + warp_c * WN + cm_col * TN, B_RM_STRIDE, gl_CooperativeMatrixLayoutRowMajor);"
            new_cb_pp = f"coopMatLoad(cache_b_col[cm_col], buf_b_rm, b_bank_off + i * B_RM_STRIDE + {col_expr}, B_RM_STRIDE, gl_CooperativeMatrixLayoutRowMajor);"
            mm_src = _replace_exact(mm_src, old_cb_pp, new_cb_pp, 1, "coopMatLoad cache_b_col pingpong in mul_mm.comp")
        elif not genome.b_row_major and genome.op != "mul_mm_cm1":
            b_row = "(warp_c * WN + wsic * WSUBN + tiwc * TN + cc)"
            col_b_0 = swz_b_rd.to_glsl_col_expr(b_row, "(2u * i)")
            col_b_1 = swz_b_rd.to_glsl_col_expr(b_row, "(2u * i + 1u)")
            pat_sc_b_fp = re.compile(
                r"^([ \t]*)cache_b\.xy = buf_b\[\(warp_c \* WN \+ wsic \* WSUBN \+ tiwc \* TN \+ cc\) \* SHMEM_STRIDE \+ 2 \* i\s*\];\n"
                r"\1cache_b\.zw = buf_b\[\(warp_c \* WN \+ wsic \* WSUBN \+ tiwc \* TN \+ cc\) \* SHMEM_STRIDE \+ 2 \* i \+ 1\];",
                re.MULTILINE,
            )
            mm_src = _subn_exact(
                pat_sc_b_fp,
                lambda m: (
                    f"{m.group(1)}cache_b.xy = buf_b[{b_row} * SHMEM_STRIDE + {col_b_0}];\n"
                    f"{m.group(1)}cache_b.zw = buf_b[{b_row} * SHMEM_STRIDE + {col_b_1}];"
                ),
                mm_src,
                2,
                "scalar FP cache_b load (both ROLL_SCALAR_K branches) in mul_mm.comp",
            )

            col_expr = swz_b_rd.to_glsl_col_expr(b_row, "i")
            pat_sc_b = re.compile(
                r"^([ \t]*)cache_b = buf_b\[\(warp_c \* WN \+ wsic \* WSUBN \+ tiwc \* TN \+ cc\) \* SHMEM_STRIDE \+ i\];",
                re.MULTILINE,
            )
            mm_src = _subn_exact(
                pat_sc_b,
                lambda m: f"{m.group(1)}cache_b = buf_b[{b_row} * SHMEM_STRIDE + {col_expr}];",
                mm_src,
                2,
                "scalar quant cache_b load (both ROLL_SCALAR_K branches) in mul_mm.comp",
            )

    if swizzle_is_active(genome.swizzle_a) and genome.op != "mul_mm_cm1":
        swz_a_rd = genome.swizzle_a
        if swz_a_rd is None:
            raise RuntimeError("Unexpected None swizzle_a")
        a_row = "(warp_r * WM + wsir * WSUBM + tiwr * TM + j)"
        col_a_0 = swz_a_rd.to_glsl_col_expr(a_row, "(2u * i)")
        col_a_1 = swz_a_rd.to_glsl_col_expr(a_row, "(2u * i + 1u)")
        pat_sc_a_fp = re.compile(
            r"^([ \t]*)cache_a\[wsir \* TM \+ j\]\.xy = buf_a\[\(warp_r \* WM \+ wsir \* WSUBM \+ tiwr \* TM \+ j\) \* SHMEM_STRIDE \+ 2 \* i\s*\];\n"
            r"\1cache_a\[wsir \* TM \+ j\]\.zw = buf_a\[\(warp_r \* WM \+ wsir \* WSUBM \+ tiwr \* TM \+ j\) \* SHMEM_STRIDE \+ 2 \* i \+ 1\];",
            re.MULTILINE,
        )
        mm_src = _subn_exact(
            pat_sc_a_fp,
            lambda m: (
                f"{m.group(1)}cache_a[wsir * TM + j].xy = buf_a[{a_row} * SHMEM_STRIDE + {col_a_0}];\n"
                f"{m.group(1)}cache_a[wsir * TM + j].zw = buf_a[{a_row} * SHMEM_STRIDE + {col_a_1}];"
            ),
            mm_src,
            2,
            "scalar FP cache_a load (both ROLL_SCALAR_K branches) in mul_mm.comp",
        )

        col_expr = swz_a_rd.to_glsl_col_expr(a_row, "i")
        pat_sc_a = re.compile(
            r"^([ \t]*)cache_a\[wsir \* TM \+ j\] = buf_a\[\(warp_r \* WM \+ wsir \* WSUBM \+ tiwr \* TM \+ j\) \* SHMEM_STRIDE \+ i\];",
            re.MULTILINE,
        )
        mm_src = _subn_exact(
            pat_sc_a,
            lambda m: f"{m.group(1)}cache_a[wsir * TM + j] = buf_a[{a_row} * SHMEM_STRIDE + {col_expr}];",
            mm_src,
            2,
            "scalar quant cache_a load (both ROLL_SCALAR_K branches) in mul_mm.comp",
        )

    # Optional loop unroll controls (reduce VGPR spills on high-pressure coopmat and scalar tiles)
    if genome.k_loop_unroll == 0:
        if genome.op == "mul_mm_cm1":
            mm_src = _replace_exact(
                mm_src,
                "[[unroll]] for (uint i = 0; i < BK; i += TK)",
                "[[dont_unroll]] for (uint i = 0; i < BK; i += TK)",
                3,
                "cm1 inner K loop in mul_mm.comp",
            )
        else:
            mm_src = _replace_exact(
                mm_src,
                "layout(constant_id = 14) const bool ROLL_SCALAR_K = false;",
                "layout(constant_id = 14) const bool ROLL_SCALAR_K = true;",
                1,
                "ROLL_SCALAR_K decl in mul_mm.comp",
            )
            mm_src = _replace_exact(
                mm_src,
                "[[unroll]] for (uint i = 0; i < BK / BK_STEP; i++)",
                "[[dont_unroll]] for (uint i = 0; i < BK / BK_STEP; i++)",
                1,
                "scalar else inner K loop in mul_mm.comp",
            )
    if genome.load_unroll == 0:
        mm_src = _replace_exact(
            mm_src,
            "[[unroll]] for (uint l = 0; l < BM; l += loadstride_a)",
            "[[dont_unroll]] for (uint l = 0; l < BM; l += loadstride_a)",
            4,
            "load_a loop in mul_mm.comp",
        )
        mm_src = _replace_exact(
            mm_src,
            "[[unroll]] for (uint l = 0; l < BN; l += loadstride_b)",
            "[[dont_unroll]] for (uint l = 0; l < BN; l += loadstride_b)",
            4,
            "load_b loop in mul_mm.comp",
        )
        mm_src = _replace_exact(
            mm_src,
            "[[unroll]] for (uint l = loadstride_b; l < BN; l += loadstride_b)",
            "[[dont_unroll]] for (uint l = loadstride_b; l < BN; l += loadstride_b)",
            1,
            "load_b prefetch tail loop in mul_mm.comp",
        )

    # Inline patched mul_mm_funcs.glsl right where #include "mul_mm_funcs.glsl" appears
    mm_src = _replace_exact(
        mm_src,
        '#include "mul_mm_funcs.glsl"',
        f"// --- EVOLVED mul_mm_funcs.glsl ---\n{funcs_src}\n// --- END mul_mm_funcs.glsl ---",
        1,
        'mul_mm_funcs.glsl include in mul_mm.comp',
    )
    _ensure_ascii(mm_src, "mul_mm.comp")
    return mm_src


def _build_mmvq_defines(genome: KernelGenome) -> List[str]:
    tname = genome.quant_type.upper()
    defs = [
        f"DATA_A_{tname}=1",
        "D_TYPE=float",
        "FLOAT_TYPE=float",
        "FLOAT_TYPEV2=vec2",
        "ACC_TYPE=float",
    ]
    if genome.reduction == "subgroup_no_shmem":
        defs.append("USE_SUBGROUP_ADD_NO_SHMEM=1")
    elif genome.reduction == "hybrid":
        defs.append("USE_SUBGROUP_ADD=1")
    return defs


def _build_mmvq_interleaved_iter(stride: int) -> str:
    """Emit round-robin multi-row ILP iter() body breaking intra-row RAW dependency chains."""
    hoist_loads = "\n".join(
        f"                const uint ilp_ib_{s} = ((first_row + base_r + {s}u) * p.ncols + col) / QUANT_K_Q8_1 + a_offset;\n"
        f"                a_tiles[base_r + {s}u] = load_a_tile(ilp_ib_{s}, b_qs_idx);"
        for s in range(stride)
    )
    hoist_dots = "\n".join(
        f"                const FLOAT_TYPE ilp_acc_{s} = dot_a_tile(a_tiles[base_r + {s}u]);"
        for s in range(stride)
    )
    hoist_accs = "\n".join(
        f"                temp[j][base_r + {s}u] += ilp_acc_{s};"
        for s in range(stride)
    )
    direct_idxs = "\n".join(
        f"                const uint ilp_a_idx_{s} = ((first_row + base_r + {s}u) * p.ncols + col) / QUANT_K_Q8_1 + a_offset;"
        for s in range(stride)
    )
    direct_loads = "\n".join(
        f"                const a_tile ilp_t_{s} = load_a_tile(ilp_a_idx_{s}, b_qs_idx);"
        for s in range(stride)
    )
    direct_dots = "\n".join(
        f"                const FLOAT_TYPE ilp_acc_{s} = dot_a_tile(ilp_t_{s});"
        for s in range(stride)
    )
    direct_accs = "\n".join(
        f"                temp[j][base_r + {s}u] += ilp_acc_{s};"
        for s in range(stride)
    )
    return f"""#define ROW_INTERLEAVE_STRIDE {stride}u
void iter(inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint first_row, const uint num_rows, const uint col, const uint b_qs_idx) {{
    const bool use_ilp_interleave = (num_rows >= ROW_INTERLEAVE_STRIDE) && ((num_rows % ROW_INTERLEAVE_STRIDE) == 0u);
#if MMVQ_USE_HOIST
#if (defined(DATA_A_Q4_0) && defined(Q4_0_SB8) && !defined(Q4_0_SB8_K8)) || (defined(DATA_A_IQ4_NL) && defined(IQ4_NL_SB8) && !defined(IQ4_NL_SB8_K8))
    const bool hoist_a = (NUM_COLS > 1u);
#else
    const bool hoist_a = true;
#endif
    a_tile a_tiles[NUM_ROWS];
    if (hoist_a) {{
        if (use_ilp_interleave) {{
            [[unroll]] for (uint base_r = 0u; base_r < num_rows; base_r += ROW_INTERLEAVE_STRIDE) {{
{hoist_loads}
            }}
        }} else {{
            uint ibi = first_row * p.ncols;
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {{
                const uint a_block_idx = (ibi + col) / QUANT_K_Q8_1 + a_offset;
                ibi += p.ncols;
                a_tiles[n] = load_a_tile(a_block_idx, b_qs_idx);
            }}
        }}
    }}
#endif

    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {{
        const uint b_block_idx = (j * p.batch_stride_b + col) / QUANT_K_Q8_1 + b_offset;
        const uint b_block_idx_outer = b_block_idx / 4;
        const uint b_block_idx_inner = b_block_idx % 4;
        cache_b_ds = vec2(data_b[b_block_idx_outer].ds[b_block_idx_inner]);

#if QUANT_R == 2 && K_PER_ITER == 8
        cache_b_qs[0] = data_b[b_block_idx_outer].qs[b_block_idx_inner * 8 + b_qs_idx];
        cache_b_qs[1] = data_b[b_block_idx_outer].qs[b_block_idx_inner * 8 + b_qs_idx + 4];
#else
#if K_PER_ITER == 8
        cache_b_qs[0] = data_b[b_block_idx_outer].qs[b_block_idx_inner * 8 + b_qs_idx * 2];
        cache_b_qs[1] = data_b[b_block_idx_outer].qs[b_block_idx_inner * 8 + b_qs_idx * 2 + 1];
#elif K_PER_ITER == 16
        cache_b_qs[0] = data_b[b_block_idx_outer].qs[b_block_idx_inner * 8 + b_qs_idx * 4    ];
        cache_b_qs[1] = data_b[b_block_idx_outer].qs[b_block_idx_inner * 8 + b_qs_idx * 4 + 1];
        cache_b_qs[2] = data_b[b_block_idx_outer].qs[b_block_idx_inner * 8 + b_qs_idx * 4 + 2];
        cache_b_qs[3] = data_b[b_block_idx_outer].qs[b_block_idx_inner * 8 + b_qs_idx * 4 + 3];
#elif K_PER_ITER == 32
#if (defined(DATA_A_Q4_0) && defined(Q4_0_SB8)) || (defined(DATA_A_IQ4_NL) && defined(IQ4_NL_SB8)) || (defined(DATA_A_MXFP4) && defined(MXFP4_SB16))
        const ivec4 bq0 = data_b_p128[b_block_idx_outer].qs[b_block_idx_inner * 2u     ];
        const ivec4 bq1 = data_b_p128[b_block_idx_outer].qs[b_block_idx_inner * 2u + 1u];
        cache_b_qs[0] = bq0.x; cache_b_qs[1] = bq0.y; cache_b_qs[2] = bq0.z; cache_b_qs[3] = bq0.w;
        cache_b_qs[4] = bq1.x; cache_b_qs[5] = bq1.y; cache_b_qs[6] = bq1.z; cache_b_qs[7] = bq1.w;
#else
        cache_b_qs[0] = data_b[b_block_idx_outer].qs[b_block_idx_inner * 8    ];
        cache_b_qs[1] = data_b[b_block_idx_outer].qs[b_block_idx_inner * 8 + 1];
        cache_b_qs[2] = data_b[b_block_idx_outer].qs[b_block_idx_inner * 8 + 2];
        cache_b_qs[3] = data_b[b_block_idx_outer].qs[b_block_idx_inner * 8 + 3];
        cache_b_qs[4] = data_b[b_block_idx_outer].qs[b_block_idx_inner * 8 + 4];
        cache_b_qs[5] = data_b[b_block_idx_outer].qs[b_block_idx_inner * 8 + 5];
        cache_b_qs[6] = data_b[b_block_idx_outer].qs[b_block_idx_inner * 8 + 6];
        cache_b_qs[7] = data_b[b_block_idx_outer].qs[b_block_idx_inner * 8 + 7];
#endif
#else
#error unimplemented
#endif
#endif

#if MMVQ_USE_HOIST
        if (hoist_a) {{
            if (use_ilp_interleave) {{
                [[unroll]] for (uint base_r = 0u; base_r < num_rows; base_r += ROW_INTERLEAVE_STRIDE) {{
{hoist_dots}
{hoist_accs}
                }}
            }} else {{
                [[unroll]] for (uint n = 0; n < num_rows; ++n) {{
                    temp[j][n] += dot_a_tile(a_tiles[n]);
                }}
            }}
        }} else {{
            if (use_ilp_interleave) {{
                [[unroll]] for (uint base_r = 0u; base_r < num_rows; base_r += ROW_INTERLEAVE_STRIDE) {{
{direct_idxs}
{direct_loads}
{direct_dots}
{direct_accs}
                }}
            }} else {{
                uint ibi = first_row * p.ncols;
                [[unroll]] for (uint n = 0; n < num_rows; ++n) {{
                    const uint a_block_idx = (ibi + col) / QUANT_K_Q8_1 + a_offset;
                    ibi += p.ncols;
                    temp[j][n] += dot_a_tile(load_a_tile(a_block_idx, b_qs_idx));
                }}
            }}
        }}
#else
        if (use_ilp_interleave) {{
            [[unroll]] for (uint base_r = 0u; base_r < num_rows; base_r += ROW_INTERLEAVE_STRIDE) {{
{direct_idxs}
{direct_loads}
{direct_dots}
{direct_accs}
            }}
        }} else {{
            uint ibi = first_row * p.ncols;
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {{
                const uint a_block_idx = (ibi + col) / QUANT_K_Q8_1 + a_offset;
                ibi += p.ncols;
                temp[j][n] += mmvq_dot_product(a_block_idx, b_qs_idx);
            }}
        }}
#endif
    }}
}}

"""


def _emit_evolved_mmvq_glsl(
    genome: KernelGenome,
    include_dir: Path = SHADERS_DIR,
) -> str:
    """
    Emit mul_mat_vecq.comp preserving exact push constants/bindings while supporting:
      - Multi-subgroup independent rows under USE_SUBGROUP_ADD_NO_SHMEM (gl_NumSubgroups, gl_SubgroupID, gl_SubgroupSize)
      - Configurable K_UNROLL (1, 2, 4) to avoid 64-VGPR occupancy cliffs
      - Configurable MMVQ_USE_HOIST (0 or 1) + tail safety for arbitrary NUM_ROWS
      - Configurable ROW_INTERLEAVE_STRIDE (1, 2, 4) round-robin multi-row ILP interleaving
      - GF(2) invertible warp lane permutation
      - Optional 32-bit aligned QS load for Q8_0 (instead of two 16-bit loads)
    When pure Sandrune baseline, returns unmodified Sandrune mul_mat_vecq.comp!
    """
    stride = getattr(genome, "row_interleave_stride", 1)
    if stride not in (1, 2, 4):
        raise ValueError(f"Invalid row_interleave_stride {stride!r}; expected 1, 2, or 4")
    if stride > 1 and (genome.num_rows < 2 or stride > genome.num_rows or (genome.num_rows % stride) != 0):
        raise ValueError(
            f"row_interleave_stride={stride} incompatible with num_rows={genome.num_rows}"
        )

    orig_mmvq = (include_dir / "mul_mat_vecq.comp").read_text(encoding="utf-8")
    is_pure_baseline = (
        genome.origin == "baseline_sandrune_v06"
        and genome.k_unroll == 4
        and genome.q8_0_load_u32 == 0
        and stride == 1
        and (genome.lane_perm is None or genome.lane_perm.matrix.is_identity())
        and (
            (genome.quant_type in ("q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "mxfp4") and genome.use_hoist == 0)
            or (genome.quant_type not in ("q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "mxfp4") and genome.use_hoist == 1)
        )
        and not (genome.reduction == "subgroup_no_shmem" and genome.block_size > genome.warp_size)
    )
    if is_pure_baseline:
        return orig_mmvq

    src = orig_mmvq

    # 1. Explicit MMVQ_USE_HOIST control (fail closed unless exact 1 match across entire file)
    mmvq_hoist_pat = re.compile(
        r"#if[^\n]*DATA_A_QUANT_LEGACY[^\n]*\n#define MMVQ_USE_HOIST 0\n#else\n#define MMVQ_USE_HOIST 1\n#endif"
    )
    src = _subn_exact(
        mmvq_hoist_pat,
        f"#define MMVQ_USE_HOIST {1 if genome.use_hoist else 0}",
        src,
        1,
        "MMVQ_USE_HOIST block in mul_mat_vecq.comp",
    )

    # 2. Optional 32-bit Q8_0 qs load inlined from mul_mat_vecq_funcs.glsl
    funcs_src = (include_dir / "mul_mat_vecq_funcs.glsl").read_text(encoding="utf-8")
    if genome.q8_0_load_u32 == 1 and genome.quant_type == "q8_0":
        old_q8 = (
            "int32_t repack(uint ib, uint iqs) {\n"
            "    return pack32(i16vec2(data_a_packed16[ib].qs[iqs * 2    ],\n"
            "                          data_a_packed16[ib].qs[iqs * 2 + 1]));\n"
            "}"
        )
        # Note: block_q8_0 is 34 B (2B header + 32B qs), so even blocks have qs at 2 mod 4 (2B aligned)
        # while two u16 loads stay safe; we also allow hoisting + vectorizing across two iqs.
        new_q8 = (
            "int32_t repack(uint ib, uint iqs) {\n"
            "    const uint q0 = uint(uint16_t(data_a_packed16[ib].qs[iqs * 2    ]));\n"
            "    const uint q1 = uint(uint16_t(data_a_packed16[ib].qs[iqs * 2 + 1]));\n"
            "    return int32_t(q0 | (q1 << 16u));\n"
            "}"
        )
        funcs_src = _replace_exact(funcs_src, old_q8, new_q8, 1, "Q8_0 repack in mul_mat_vecq_funcs.glsl")
    src = _replace_exact(
        src,
        '#include "mul_mat_vecq_funcs.glsl"',
        f"// --- INLINED mul_mat_vecq_funcs.glsl ---\n{funcs_src}\n// --- END ---",
        1,
        'mul_mat_vecq_funcs.glsl include in mul_mat_vecq.comp',
    )

    # 3. Multi-subgroup independent rows under USE_SUBGROUP_ADD_NO_SHMEM + GF(2) lane perm + K_UNROLL
    lane_perm_expr = (
        genome.lane_perm.to_glsl_expr("raw_tid")
        if (genome.lane_perm is not None and not genome.lane_perm.matrix.is_identity())
        else "raw_tid"
    )

    k_unroll = max(1, min(4, genome.k_unroll))
    unroll_block = ""
    if k_unroll >= 4:
        unroll_block = """
    while (num_iters >= 4u) {
        [[unroll]] for (uint k = 0u; k < 4u; ++k) {
            iter(temp, first_row, num_rows, col, b_qs_idx);
            col += col_stride;
        }
        num_iters -= 4u;
    }
    if (num_iters >= 2u) {
        iter(temp, first_row, num_rows, col, b_qs_idx);
        col += col_stride;
        iter(temp, first_row, num_rows, col, b_qs_idx);
        col += col_stride;
        num_iters -= 2u;
    }
    if (num_iters > 0u) {
        iter(temp, first_row, num_rows, col, b_qs_idx);
    }"""
    elif k_unroll == 2:
        unroll_block = """
    while (num_iters >= 2u) {
        iter(temp, first_row, num_rows, col, b_qs_idx);
        col += col_stride;
        iter(temp, first_row, num_rows, col, b_qs_idx);
        col += col_stride;
        num_iters -= 2u;
    }
    if (num_iters > 0u) {
        iter(temp, first_row, num_rows, col, b_qs_idx);
    }"""
    else:
        unroll_block = """
    while (num_iters > 0u) {
        iter(temp, first_row, num_rows, col, b_qs_idx);
        col += col_stride;
        num_iters--;
    }"""

    if stride > 1:
        iter_start = src.index("void iter(")
        iter_end = src.index("void compute_outputs(", iter_start)
        src = src[:iter_start] + _build_mmvq_interleaved_iter(stride) + src[iter_end:]

    old_compute = src[src.index("void compute_outputs(") :]
    new_compute = f"""void compute_outputs(const uint32_t first_row, const uint32_t num_rows) {{
#ifdef USE_SUBGROUP_ADD_NO_SHMEM
    const uint raw_tid = gl_SubgroupInvocationID;
    const uint eff_bs = gl_SubgroupSize;
#else
    const uint raw_tid = gl_LocalInvocationID.x;
    const uint eff_bs = BLOCK_SIZE;
#endif
    const uint tid = {lane_perm_expr};

    get_offsets(a_offset, b_offset, d_offset);
    a_offset *= QUANT_K / QUANT_K_Q8_1;
    b_offset /= QUANT_K_Q8_1;

    FLOAT_TYPE temp[NUM_COLS][NUM_ROWS];

    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {{
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {{
            temp[j][n] = FLOAT_TYPE(0.0f);
        }}
    }}

    const uint col_stride = K_PER_ITER * eff_bs;
    uint num_iters = p.ncols / col_stride;
    if (num_iters * col_stride + K_PER_ITER * tid < p.ncols) {{
        num_iters++;
    }}

    const uint b_qs_idx = tid % (32u / K_PER_ITER);
    uint col = tid * K_PER_ITER;
{unroll_block}

    reduce_result(temp, d_offset, first_row, num_rows, raw_tid);
}}

void main() {{
#ifdef USE_SUBGROUP_ADD_NO_SHMEM
    const uint first_row = NUM_ROWS * ((gl_WorkGroupID.x + gl_NumWorkGroups.x * gl_WorkGroupID.z) * gl_NumSubgroups + gl_SubgroupID);
#else
    const uint first_row = NUM_ROWS * (gl_WorkGroupID.x + gl_NumWorkGroups.x * gl_WorkGroupID.z);
#endif

#ifdef NEEDS_INIT_IQ_SHMEM
    init_iq_shmem(gl_WorkGroupSize);
#endif

    if (first_row + NUM_ROWS <= p.stride_d) {{
        compute_outputs(first_row, NUM_ROWS);
    }} else {{
        if (first_row >= p.stride_d) {{
            return;
        }}
#if MMVQ_USE_HOIST
        if (NUM_ROWS == 2u) {{
            compute_outputs(first_row, 1u);
            return;
        }}
#endif
        compute_outputs(first_row, p.stride_d - first_row);
    }}
}}
"""
    src = src.replace(old_compute, new_compute, 1)
    _ensure_ascii(src, "mul_mat_vecq.comp")
    return src


def _spec_constant_map_for_genome(
    genome: KernelGenome,
    profile: DeviceProfile,
) -> Tuple[List[Tuple[int, int]], Tuple[int, int, int]]:
    """Return explicit (spec_id, value) specialization entries and wg_denoms matching ggml-vulkan.cpp."""
    overrides = genome.spec_overrides_dict()
    if genome.op in ("mul_mm_cm1", "mul_mm_scalar"):
        # Spec constants in mul_mm.comp:
        # 0: BLOCK_SIZE, 1: BM, 2: BN, 3: BK, 4: WM, 5: WN, 6: WMITER, 7: TM, 8: TN, 9: TK, 10: WARP
        # 11: ALIGNED, [12: MmTypeA if MULMAT_QUANT], 12/13: SHMEM_STRIDE_PAD, 13/14: APPLY_SLM_A_RESHAPE
        # 15: stream_k, 16: MM_WIDE_P16, 17: IQ4_XS_SB2/IQ4_NL_SB8, 18: AGX_PREFETCH_B, 19: AGX_BK32_PINGPONG
        base_vals = [
            genome.block_size,
            genome.bm,
            genome.bn,
            genome.bk,
            genome.wm,
            genome.wn,
            genome.wmiter,
            genome.tm,
            genome.tn,
            genome.tk,
            genome.warp_size,
            genome.aligned,
        ]
        if genome.quant_type not in ("f16", "f32", "iq4_xs", "iq4_nl", "mxfp4"):
            base_vals.append(GGML_TYPE_IDS[genome.quant_type])
        if genome.op == "mul_mm_cm1":
            base_vals.append(genome.shmem_pad)
            base_vals.append(0)  # APPLY_SLM_A_RESHAPE = false
        spec_dict: Dict[int, int] = {i: int(v) for i, v in enumerate(base_vals)}
        for sid, val in overrides.items():
            spec_dict[int(sid)] = int(val)
        return sorted(spec_dict.items()), (genome.bm, genome.bn, 1)

    if genome.op == "mul_mmq":
        # Spec constants in mul_mmq.comp:
        # 0: BLOCK_SIZE, 1: BM, 2: BN, (3 unused: #define BK 32), 4: WM, 5: WN, 6: WMITER,
        # 7: TM, 8: TN, 9: TK, 10: WARP, 11: MMQ_SUDOT, [12: SB layout flag], 13: BK_STEP
        spec_dict = {
            0: int(genome.block_size),
            1: int(genome.bm),
            2: int(genome.bn),
            4: int(genome.wm),
            5: int(genome.wn),
            6: int(genome.wmiter),
            7: int(genome.tm),
            8: int(genome.tn),
            9: int(genome.tk),
            10: int(genome.warp_size),
            11: 1 if (profile.is_intel and not profile.is_nvidia) else 0,
            13: int(genome.bk_step),
        }
        if genome.quant_type in ("q4_0", "iq4_xs", "q6_K", "mxfp4", "iq4_nl"):
            spec_dict[12] = 0
        for sid, val in overrides.items():
            spec_dict[int(sid)] = int(val)
        return sorted(spec_dict.items()), (genome.bm, genome.bn, 1)

    # mul_mat_vecq / mul_mat_vec_fp
    # 0: BLOCK_SIZE, 1: NUM_ROWS, 2: NUM_COLS
    spec_dict = {
        0: int(genome.block_size),
        1: int(genome.num_rows),
        2: int(genome.num_cols),
    }
    for sid, val in overrides.items():
        spec_dict[int(sid)] = int(val)
    sg_per_wg = (genome.block_size // max(1, genome.warp_size)) if genome.reduction == "subgroup_no_shmem" else 1
    return sorted(spec_dict.items()), (genome.num_rows * sg_per_wg, 1, 1)


def _spec_constants_for_genome(genome: KernelGenome, profile: DeviceProfile) -> Tuple[List[int], Tuple[int, int, int]]:
    """Return positional specialization constants (legacy compatible) and wg_denoms matching ggml-vulkan.cpp."""
    spec_pairs, wg_denoms = _spec_constant_map_for_genome(genome, profile)
    if not spec_pairs:
        return [], wg_denoms
    spec_dict = dict(spec_pairs)
    max_id = max(spec_dict.keys())
    # Fill positional slots (3 defaults to genome.bk for mul_mmq if omitted; unused gaps default to 0)
    dense = [0] * (max_id + 1)
    if genome.op == "mul_mmq" and 3 not in spec_dict and max_id >= 3:
        dense[3] = int(genome.bk)
    for sid, val in spec_pairs:
        dense[sid] = int(val)
    return dense, wg_denoms


def executable_signature(
    genome: KernelGenome,
    profile: Optional[DeviceProfile] = None,
    *,
    env_overrides: Sequence[Tuple[str, str]] = (),
    include_dir: Path = SHADERS_DIR,
) -> str:
    """Compute canonical hash of emitted GLSL source, defines, explicit spec ID/value map, b_type, and env."""
    prof = resolve_device_profile(genome.device_profile, profile=profile)
    glsl_src, defines, target_env, default_opt = emit_glsl_source(genome, prof, include_dir=include_dir)
    spec_pairs, wg_denoms = _spec_constant_map_for_genome(genome, prof)
    b_type = mul_mm_b_type(genome, prof)
    payload = {
        "op": genome.op,
        "quant_type": genome.quant_type,
        "b_type": b_type,
        "target_env": target_env,
        "default_opt": bool(default_opt),
        "defines": sorted(defines),
        "spec_constant_map": [[sid, val] for sid, val in spec_pairs],
        "wg_denoms": list(wg_denoms),
        "workgroup_size": [int(genome.block_size), 1, 1],
        "env_overrides": [list(pair) for pair in sorted(env_overrides)],
        "glsl_sha256": hashlib.sha256(glsl_src.encode("utf-8")).hexdigest(),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def inspect_spirv_static(spv_path: Path, *, spirv_dis_bin: Optional[str] = None) -> Optional[SpirvStaticStats]:
    """Disassemble SPIR-V with spirv-dis and extract exact static instruction & shmem metrics."""
    if not spv_path.is_file():
        return None
    dis_bin = spirv_dis_bin or find_spirv_dis()
    if not dis_bin:
        return None
    spv_bytes = spv_path.stat().st_size
    spv_words = spv_bytes // 4
    res = subprocess.run([dis_bin, "--no-header", str(spv_path)], text=True, capture_output=True)
    if res.returncode != 0:
        return None

    lines = res.stdout.splitlines()
    ssa_defs = 0
    load_ops = 0
    store_ops = 0
    fma_dp4a_ops = 0
    coopmat_ops = 0
    barrier_ops = 0
    branch_ops = 0
    shmem_vars = 0

    type_sizes: Dict[str, int] = {}
    array_info: List[Tuple[str, str, str]] = []  # (id, elem_ty, len_id)
    const_ints: Dict[str, int] = {}
    shmem_ptr_tys: List[str] = []

    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("%") and " = " in s:
            ssa_defs += 1
        if "OpLoad" in s:
            load_ops += 1
        if "OpStore" in s:
            store_ops += 1
        if "OpFma" in s or "OpSDot" in s or "OpUDot" in s or "OpSUDot" in s or "OpFMul" in s or "OpFAdd" in s:
            fma_dp4a_ops += 1
        if "CooperativeMatrix" in s:
            coopmat_ops += 1
        if "OpControlBarrier" in s:
            barrier_ops += 1
        if "OpBranchConditional" in s or "OpLoopMerge" in s:
            branch_ops += 1

        # Parse scalar/vector/array/shmem sizes
        m_int = re.match(r"^(%\S+)\s*=\s*OpTypeInt\s+(\d+)\s+\d+", s)
        if m_int:
            type_sizes[m_int.group(1)] = max(1, int(m_int.group(2)) // 8)
            continue
        m_flt = re.match(r"^(%\S+)\s*=\s*OpTypeFloat\s+(\d+)", s)
        if m_flt:
            type_sizes[m_flt.group(1)] = max(1, int(m_flt.group(2)) // 8)
            continue
        m_vec = re.match(r"^(%\S+)\s*=\s*OpTypeVector\s+(%\S+)\s+(\d+)", s)
        if m_vec:
            elem = type_sizes.get(m_vec.group(2), 4)
            type_sizes[m_vec.group(1)] = elem * int(m_vec.group(3))
            continue
        m_mat = re.match(r"^(%\S+)\s*=\s*OpTypeMatrix\s+(%\S+)\s+(\d+)", s)
        if m_mat:
            col = type_sizes.get(m_mat.group(2), 4)
            type_sizes[m_mat.group(1)] = col * int(m_mat.group(3))
            continue
        m_const = re.match(r"^(%\S+)\s*=\s*OpConstant\s+%\S+\s+(\d+)", s)
        if m_const:
            const_ints[m_const.group(1)] = int(m_const.group(2))
            continue
        m_arr = re.match(r"^(%\S+)\s*=\s*OpTypeArray\s+(%\S+)\s+(%\S+)", s)
        if m_arr:
            array_info.append((m_arr.group(1), m_arr.group(2), m_arr.group(3)))
            continue
        m_ptr = re.match(r"^%\S+\s*=\s*OpTypePointer\s+Workgroup\s+(%\S+)", s)
        if m_ptr:
            # pointer type; track variables below
            continue
        m_var = re.match(r"^%\S+\s*=\s*OpVariable\s+(%\S+)\s+Workgroup\b", s)
        if m_var:
            shmem_vars += 1
            shmem_ptr_tys.append(m_var.group(1))

    # Map Workgroup OpTypePointer -> pointee type
    ptr_pointee: Dict[str, str] = {}
    for ln in lines:
        m_ptr = re.match(r"^\s*(%\S+)\s*=\s*OpTypePointer\s+Workgroup\s+(%\S+)", ln)
        if m_ptr:
            ptr_pointee[m_ptr.group(1)] = m_ptr.group(2)

    for arr_id, elem_ty, len_id in array_info:
        if elem_ty in type_sizes and len_id in const_ints:
            type_sizes[arr_id] = type_sizes[elem_ty] * const_ints[len_id]

    declared_shmem_bytes = 0
    for ptr_ty in shmem_ptr_tys:
        pointee = ptr_pointee.get(ptr_ty)
        if pointee and pointee in type_sizes:
            declared_shmem_bytes += type_sizes[pointee]

    # Heuristic live-VGPR & spill estimate calibrated from RTX 2060 SPIR-V observations
    # (note: spec constants remain unspecialized before pipeline creation, so this is a base static estimate)
    est_vgprs = max(24, min(255, int(16 + 0.14 * ssa_defs + 2.5 * coopmat_ops)))
    est_spills = max(0, est_vgprs - 168)

    return SpirvStaticStats(
        spv_words=spv_words,
        spv_bytes=spv_bytes,
        ssa_defs=ssa_defs,
        load_ops=load_ops,
        store_ops=store_ops,
        fma_dp4a_ops=fma_dp4a_ops,
        coopmat_ops=coopmat_ops,
        barrier_ops=barrier_ops,
        branch_ops=branch_ops,
        shmem_vars=shmem_vars,
        declared_shmem_bytes=declared_shmem_bytes,
        est_vgprs=est_vgprs,
        est_spills=est_spills,
    )


_SPIRV_VAL_CACHE: Dict[str, Tuple[bool, str, Optional[SpirvStaticStats], str]] = {}
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _spv_sidecar_path(spv_path: Path) -> Path:
    return spv_path.with_name(spv_path.name + ".sha256")


def _unlink_cached_spv(spv_path: Path, sidecar_path: Path) -> None:
    spv_prefix = f"{spv_path}|"
    for k in [k for k in _SPIRV_VAL_CACHE if k == str(spv_path) or k.startswith(spv_prefix)]:
        _SPIRV_VAL_CACHE.pop(k, None)
    for path in (spv_path, sidecar_path):
        try:
            os.unlink(path)
        except OSError:
            pass


def _write_spv_sidecar(
    sidecar_path: Path,
    *,
    spv_sha256: str,
    comp_sha256: str,
    key_sha256: str,
    tag: str,
    target_env: str,
) -> None:
    payload = {
        "comp_sha256": comp_sha256,
        "key_sha256": key_sha256,
        "spv_sha256": spv_sha256,
        "tag": tag,
        "target_env": target_env,
    }
    tmp_path = sidecar_path.with_name(f".{sidecar_path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, sidecar_path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _verify_spv_sidecar(
    sidecar_path: Path,
    *,
    actual_spv_sha: str,
    expected_comp_sha: str,
    expected_key_sha: str,
    expected_tag: str,
    expected_target_env: str,
) -> Optional[str]:
    if not sidecar_path.is_file():
        return "missing .spv.sha256 sidecar"
    try:
        raw_txt = sidecar_path.read_text(encoding="utf-8")
        meta = json.loads(raw_txt)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return f"unreadable or malformed .spv.sha256 sidecar: {exc}"
    if not isinstance(meta, dict):
        return "malformed .spv.sha256 sidecar (expected JSON object)"
    sidecar_spv_sha = meta.get("spv_sha256")
    if not isinstance(sidecar_spv_sha, str) or not _SHA256_HEX_RE.match(sidecar_spv_sha):
        return "malformed spv_sha256 in .spv.sha256 sidecar"
    if sidecar_spv_sha != actual_spv_sha:
        return "spv_sha256 mismatch vs .spv.sha256 sidecar"
    if meta.get("comp_sha256") != expected_comp_sha:
        return "comp_sha256 mismatch vs .spv.sha256 sidecar"
    if meta.get("key_sha256") != expected_key_sha or meta.get("tag") != expected_tag:
        return "cache key mismatch vs .spv.sha256 sidecar"
    if meta.get("target_env") != expected_target_env:
        return "target_env mismatch vs .spv.sha256 sidecar"
    return None


def emit_glsl_source(
    genome: KernelGenome,
    profile: Optional[DeviceProfile] = None,
    *,
    include_dir: Path = SHADERS_DIR,
) -> Tuple[str, List[str], str, bool]:
    """Emit evolved GLSL source, preprocessor defines, target env, and default -O setting."""
    if genome.row_interleave_stride > 1 and genome.op != "mul_mat_vecq":
        raise ValueError(
            f"row_interleave_stride={genome.row_interleave_stride} is only supported for op='mul_mat_vecq', got op={genome.op!r}"
        )
    prof = resolve_device_profile(genome.device_profile, profile=profile)
    if genome.op in ("mul_mm_cm1", "mul_mm_scalar"):
        glsl_src = _emit_evolved_mul_mm_glsl(genome, prof, include_dir=include_dir)
        defines, _ = _build_mul_mm_defines(genome, prof)
        return glsl_src, defines, "vulkan1.2", (genome.op != "mul_mm_cm1")
    if genome.op == "mul_mmq":
        glsl_src = (include_dir / "mul_mmq.comp").read_text(encoding="utf-8")
        defines = [
            f"DATA_A_{genome.quant_type.upper()}=1",
            "D_TYPE=float",
            "ACC_TYPE=float",
            "ACC_TYPEV4=vec4",
            "B_TYPE=block_q8_1_x4",
            "FLOAT_TYPE=float16_t" if prof.fp16_support else "FLOAT_TYPE=float",
            "FLOAT_TYPEV2=f16vec2" if prof.fp16_support else "FLOAT_TYPEV2=vec2",
            "FLOAT_TYPE_VEC2=f16vec2" if prof.fp16_support else "FLOAT_TYPE_VEC2=vec2",
            "FLOAT16=1" if prof.fp16_support else "FLOAT16=0",
        ]
        return glsl_src, defines, "vulkan1.2", True
    if genome.op == "mul_mat_vecq":
        glsl_src = _emit_evolved_mmvq_glsl(genome, include_dir=include_dir)
        defines = _build_mmvq_defines(genome)
        return glsl_src, defines, "vulkan1.2", True
    shader_name = f"mul_mat_vec_{genome.quant_type.lower()}.comp"
    if not (include_dir / shader_name).is_file():
        shader_name = "mul_mat_vec.comp"
    glsl_src = (include_dir / shader_name).read_text(encoding="utf-8")
    b_type = mul_mm_b_type(genome, prof)
    use_f16_b = (b_type == "f16")
    if use_f16_b and not prof.fp16_support:
        raise ValueError(f"mul_mat_vec_fp b_type='f16' requires profile.fp16_support on {prof.name}")
    defines = [
        f"DATA_A_{genome.quant_type.upper()}=1",
        "FLOAT_TYPE=float",
        "FLOAT_TYPEV2=vec2",
        "B_TYPE=float16_t" if use_f16_b else "B_TYPE=float",
        "B_TYPEV2=f16vec2" if use_f16_b else "B_TYPEV2=vec2",
        "B_TYPEV4=f16vec4" if use_f16_b else "B_TYPEV4=vec4",
        "D_TYPE=float",
    ]
    if use_f16_b:
        defines.append("FLOAT16=1")
    if genome.quant_type.lower() == "f16" and genome.use_hoist == 1:
        defines.append("F16_VEC8=1")
    if genome.reduction == "subgroup_no_shmem":
        defines.append("USE_SUBGROUP_ADD_NO_SHMEM=1")
    elif genome.reduction == "hybrid":
        defines.append("USE_SUBGROUP_ADD=1")
    return glsl_src, defines, "vulkan1.2", True


def _compile_glsl_to_spv(
    compiler_bin: str,
    glsl_path: Path,
    out_spv_path: Path,
    *,
    include_dir: Path,
    target_env: str,
    defines: List[str],
    glslc_opt: bool,
) -> subprocess.CompletedProcess[str]:
    is_glslang = Path(compiler_bin).name.lower().startswith("glslangvalidator")
    if is_glslang:
        cmd = [
            compiler_bin,
            "-V",
            "-S",
            "comp",
            "--target-env",
            target_env,
            f"-I{include_dir}",
        ]
        for d in defines:
            cmd.append(f"-D{d}")
        cmd.extend(["-o", str(out_spv_path), str(glsl_path)])
    else:
        cmd = [
            compiler_bin,
            "-fshader-stage=compute",
            f"--target-env={target_env}",
            "-I",
            str(include_dir),
        ]
        if glslc_opt:
            cmd.append("-O")
        for d in defines:
            cmd.append(f"-D{d}")
        cmd.extend([str(glsl_path), "-o", str(out_spv_path)])
    return subprocess.run(cmd, text=True, capture_output=True)


def emit_and_compile(
    genome: KernelGenome,
    profile: Optional[DeviceProfile] = None,
    use_glslc_opt: Optional[bool] = None,
    out_dir: Optional[Path] = None,
    with_stats: bool = True,
    include_dir: Path = SHADERS_DIR,
) -> EmittedShader:
    """Emit evolved GLSL shader, compile with glslc, validate with spirv-val, and inspect SPIR-V."""
    prof = resolve_device_profile(genome.device_profile, profile=profile)
    work_dir = out_dir or BUILD_CACHE_DIR
    work_dir.mkdir(parents=True, exist_ok=True)

    glsl_src, defines, target_env, default_opt = emit_glsl_source(genome, prof, include_dir=include_dir)
    glslc_opt = default_opt if use_glslc_opt is None else use_glslc_opt

    compiler_bin = find_glslc()
    spirv_val_bin = find_spirv_val(compiler_bin)
    spirv_dis_bin = find_spirv_dis(compiler_bin)

    inc_sha = compute_transitive_includes_sha256(glsl_src, include_dir=include_dir)
    comp_fp = compiler_version_fingerprint(compiler_bin) if compiler_bin else "no_compiler"
    val_fp = compiler_version_fingerprint(spirv_val_bin) if spirv_val_bin else "no_spirv_val"

    spec_pairs, wg_denoms = _spec_constant_map_for_genome(genome, prof)
    spec_consts, _ = _spec_constants_for_genome(genome, prof)
    spec_map_tuple = tuple(spec_pairs)
    # Key compiled SPIR-V by (GLSL source + transitive includes + defines + target_env + -O + compiler/validator versions),
    # because spec constants (BM/BN/BK/WM/WN/...) specialize the same SPIR-V module at pipeline creation!
    b_type_tag = mul_mm_b_type(genome, prof)
    key_blob = (
        f"{glsl_src}|inc={inc_sha}|{','.join(defines)}|{target_env}|"
        f"opt={int(glslc_opt)}|bt={b_type_tag}|comp={comp_fp}|val={val_fp}"
    )
    key_sha = hashlib.sha256(key_blob.encode("utf-8")).hexdigest()
    comp_sha = hashlib.sha256(glsl_src.encode("utf-8")).hexdigest()
    tag = key_sha[:16]

    glsl_path = work_dir / f"{genome.op}_{genome.quant_type}_{tag}.comp"
    spv_path = work_dir / f"{genome.op}_{genome.quant_type}_{tag}.spv"
    spv_sidecar_path = _spv_sidecar_path(spv_path)

    cache_key = f"{spv_path}|{with_stats}|{compiler_bin}|{spirv_val_bin}|{comp_fp}|{val_fp}|{inc_sha}"

    def _corrupt_cached_result(reason: str) -> EmittedShader:
        _unlink_cached_spv(spv_path, spv_sidecar_path)
        return EmittedShader(
            genome_id=genome.genome_id(),
            spv_path=spv_path,
            glsl_path=glsl_path,
            spec_constants=spec_consts,
            workgroup_size=(genome.block_size, 1, 1),
            wg_denoms=wg_denoms,
            target_env=target_env,
            glslc_opt=glslc_opt,
            spirv_valid=False,
            validation_msg=f"ERR_CORRUPT_CACHED_SPIRV: {reason}",
            stats=None,
            spv_sha256="",
        )

    # Pre-existing .spv on disk MUST pass header, spirv-val, digest sidecar, and in-memory cache checks
    # BEFORE inspecting whether companion .comp exists or recompiling.
    if spv_path.is_file():
        try:
            raw_spv = spv_path.read_bytes()
        except OSError as exc:
            return _corrupt_cached_result(f"failed reading cached SPIR-V {spv_path.name}: {exc}")

        if not is_valid_spirv_bytes(raw_spv):
            return _corrupt_cached_result(f"invalid or truncated cached SPIR-V at {spv_path.name}")

        actual_sha = hashlib.sha256(raw_spv).hexdigest()

        if not spirv_val_bin:
            return EmittedShader(
                genome_id=genome.genome_id(),
                spv_path=spv_path,
                glsl_path=glsl_path,
                spec_constants=spec_consts,
                workgroup_size=(genome.block_size, 1, 1),
                wg_denoms=wg_denoms,
                target_env=target_env,
                glslc_opt=glslc_opt,
                spirv_valid=False,
                validation_msg="No spirv-val binary found (fail-closed: set SANDRUNE_SPIRV_VAL or PATH)",
                stats=None,
                spv_sha256="",
            )

        cached_entry = _SPIRV_VAL_CACHE.get(cache_key)
        if cached_entry is not None:
            valid, msg, cached_stats, cached_sha = cached_entry
            if not valid or not cached_sha or actual_sha != cached_sha:
                return _corrupt_cached_result(
                    f"cached SPIR-V integrity failure for {spv_path.name} "
                    f"(sha_match={bool(cached_sha and actual_sha == cached_sha)}, prev_valid={valid}: {msg})"
                )
        else:
            val = subprocess.run([spirv_val_bin, "--target-env", target_env, str(spv_path)], text=True, capture_output=True)
            if val.returncode != 0:
                return _corrupt_cached_result(f"cached SPIR-V failed spirv-val: {val.stderr.strip()}")
            cached_stats = None

        sidecar_err = _verify_spv_sidecar(
            spv_sidecar_path,
            actual_spv_sha=actual_sha,
            expected_comp_sha=comp_sha,
            expected_key_sha=key_sha,
            expected_tag=tag,
            expected_target_env=target_env,
        )
        if sidecar_err is not None:
            return _corrupt_cached_result(f"{sidecar_err} for {spv_path.name}")

        if cached_entry is None:
            if not compiler_bin:
                return EmittedShader(
                    genome_id=genome.genome_id(),
                    spv_path=spv_path,
                    glsl_path=glsl_path,
                    spec_constants=spec_consts,
                    workgroup_size=(genome.block_size, 1, 1),
                    wg_denoms=wg_denoms,
                    target_env=target_env,
                    glslc_opt=glslc_opt,
                    spirv_valid=False,
                    validation_msg="No glslc or glslangValidator binary found (set SANDRUNE_GLSLC or PATH)",
                    stats=None,
                    spv_sha256="",
                )
            with tempfile.TemporaryDirectory(dir=work_dir, prefix=f".{spv_path.stem}.verify.") as verify_td:
                verify_dir = Path(verify_td)
                verify_glsl_path = verify_dir / glsl_path.name
                verify_spv_path = verify_dir / spv_path.name
                verify_glsl_path.write_text(glsl_src, encoding="utf-8")
                comp = _compile_glsl_to_spv(
                    compiler_bin,
                    verify_glsl_path,
                    verify_spv_path,
                    include_dir=include_dir,
                    target_env=target_env,
                    defines=defines,
                    glslc_opt=glslc_opt,
                )
                if comp.returncode != 0 or not verify_spv_path.is_file():
                    err_txt = comp.stderr.strip() or comp.stdout.strip()
                    return EmittedShader(
                        genome_id=genome.genome_id(),
                        spv_path=spv_path,
                        glsl_path=glsl_path,
                        spec_constants=spec_consts,
                        workgroup_size=(genome.block_size, 1, 1),
                        wg_denoms=wg_denoms,
                        target_env=target_env,
                        glslc_opt=glslc_opt,
                        spirv_valid=False,
                        validation_msg=f"glslc failed ({comp.returncode}): {err_txt}",
                        stats=None,
                        spv_sha256="",
                    )
                fresh_sha = hashlib.sha256(verify_spv_path.read_bytes()).hexdigest()
            if fresh_sha != actual_sha:
                return _corrupt_cached_result("cached SPIR-V diverges from source compile")

            cached_stats = inspect_spirv_static(spv_path, spirv_dis_bin=spirv_dis_bin) if with_stats else None
            _SPIRV_VAL_CACHE[cache_key] = (True, "ok", cached_stats, actual_sha)

        return EmittedShader(
            genome_id=genome.genome_id(),
            spv_path=spv_path,
            glsl_path=glsl_path,
            spec_constants=spec_consts,
            workgroup_size=(genome.block_size, 1, 1),
            wg_denoms=wg_denoms,
            target_env=target_env,
            glslc_opt=glslc_opt,
            spirv_valid=True,
            validation_msg="ok",
            stats=cached_stats,
            spv_sha256=actual_sha,
            spec_constant_map=spec_map_tuple,
        )

    if not compiler_bin:
        glsl_path.write_text(glsl_src, encoding="utf-8")
        return EmittedShader(
            genome_id=genome.genome_id(),
            spv_path=spv_path,
            glsl_path=glsl_path,
            spec_constants=spec_consts,
            workgroup_size=(genome.block_size, 1, 1),
            wg_denoms=wg_denoms,
            target_env=target_env,
            glslc_opt=glslc_opt,
            spirv_valid=False,
            validation_msg="No glslc or glslangValidator binary found (set SANDRUNE_GLSLC or PATH)",
            stats=None,
            spv_sha256="",
        )

    if not spirv_val_bin:
        glsl_path.write_text(glsl_src, encoding="utf-8")
        return EmittedShader(
            genome_id=genome.genome_id(),
            spv_path=spv_path,
            glsl_path=glsl_path,
            spec_constants=spec_consts,
            workgroup_size=(genome.block_size, 1, 1),
            wg_denoms=wg_denoms,
            target_env=target_env,
            glslc_opt=glslc_opt,
            spirv_valid=False,
            validation_msg="No spirv-val binary found (fail-closed: set SANDRUNE_SPIRV_VAL or PATH)",
            stats=None,
            spv_sha256="",
        )

    glsl_path.write_text(glsl_src, encoding="utf-8")
    tmp_spv_path = spv_path.with_name(f".{spv_path.stem}.tmp.{os.getpid()}.spv")
    try:
        os.unlink(tmp_spv_path)
    except OSError:
        pass
    comp = _compile_glsl_to_spv(
        compiler_bin,
        glsl_path,
        tmp_spv_path,
        include_dir=include_dir,
        target_env=target_env,
        defines=defines,
        glslc_opt=glslc_opt,
    )
    if comp.returncode != 0 or not tmp_spv_path.is_file():
        try:
            os.unlink(tmp_spv_path)
        except OSError:
            pass
        err_txt = comp.stderr.strip() or comp.stdout.strip()
        return EmittedShader(
            genome_id=genome.genome_id(),
            spv_path=spv_path,
            glsl_path=glsl_path,
            spec_constants=spec_consts,
            workgroup_size=(genome.block_size, 1, 1),
            wg_denoms=wg_denoms,
            target_env=target_env,
            glslc_opt=glslc_opt,
            spirv_valid=False,
            validation_msg=f"glslc failed ({comp.returncode}): {err_txt}",
            stats=None,
            spv_sha256="",
        )

    raw_bytes = tmp_spv_path.read_bytes()
    if not is_valid_spirv_bytes(raw_bytes):
        try:
            os.unlink(tmp_spv_path)
        except OSError:
            pass
        msg = "Invalid SPIR-V header or truncated binary"
        return EmittedShader(
            genome_id=genome.genome_id(),
            spv_path=spv_path,
            glsl_path=glsl_path,
            spec_constants=spec_consts,
            workgroup_size=(genome.block_size, 1, 1),
            wg_denoms=wg_denoms,
            target_env=target_env,
            glslc_opt=glslc_opt,
            spirv_valid=False,
            validation_msg=msg,
            stats=None,
            spv_sha256="",
        )

    spv_sha = hashlib.sha256(raw_bytes).hexdigest()
    val = subprocess.run([spirv_val_bin, "--target-env", target_env, str(tmp_spv_path)], text=True, capture_output=True)
    if val.returncode != 0:
        try:
            os.unlink(tmp_spv_path)
        except OSError:
            pass
        msg = f"spirv-val failed: {val.stderr.strip()}"
        _SPIRV_VAL_CACHE[cache_key] = (False, msg, None, spv_sha)
        return EmittedShader(
            genome_id=genome.genome_id(),
            spv_path=spv_path,
            glsl_path=glsl_path,
            spec_constants=spec_consts,
            workgroup_size=(genome.block_size, 1, 1),
            wg_denoms=wg_denoms,
            target_env=target_env,
            glslc_opt=glslc_opt,
            spirv_valid=False,
            validation_msg=msg,
            stats=None,
            spv_sha256="",
        )

    os.replace(tmp_spv_path, spv_path)
    _write_spv_sidecar(
        spv_sidecar_path,
        spv_sha256=spv_sha,
        comp_sha256=comp_sha,
        key_sha256=key_sha,
        tag=tag,
        target_env=target_env,
    )

    stats = inspect_spirv_static(spv_path, spirv_dis_bin=spirv_dis_bin) if with_stats else None
    _SPIRV_VAL_CACHE[cache_key] = (True, "ok", stats, spv_sha)
    return EmittedShader(
        genome_id=genome.genome_id(),
        spv_path=spv_path,
        glsl_path=glsl_path,
        spec_constants=spec_consts,
        workgroup_size=(genome.block_size, 1, 1),
        wg_denoms=wg_denoms,
        target_env=target_env,
        glslc_opt=glslc_opt,
        spirv_valid=True,
        validation_msg="ok",
        stats=stats,
        spv_sha256=spv_sha,
        spec_constant_map=spec_map_tuple,
    )
