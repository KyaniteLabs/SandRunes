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
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_COMPILER_VERSION_CACHE: Dict[Tuple[str, int, int], str] = {}
_COMPILER_PROBE_CACHE: Dict[Tuple[str, int, int], Tuple[bool, Tuple[int, ...]]] = {}
_SPIRV_VAL_CACHE: Dict[str, Tuple[bool, str, Optional["SpirvStaticStats"], str]] = {}

GGML_TYPE_IDS: Dict[str, int] = {
    "f32": 0, "f16": 1, "q4_0": 2, "q4_1": 3, "q5_0": 6, "q5_1": 7, "q8_0": 8,
    "q2_K": 10, "q3_K": 11, "q4_K": 12, "q5_K": 13, "q6_K": 14, "iq4_nl": 20,
    "iq4_xs": 23, "bf16": 30, "tq1_0": 34, "tq2_0": 35, "mxfp4": 39, "q1_0": 41, "q2_0": 42,
}


def _is_executable_file(path: Optional[str]) -> Optional[str]:
    cand = os.path.expanduser(path) if path else ""
    return cand if (cand and os.path.isfile(cand) and os.access(cand, os.X_OK)) else None

def _safe_unlink(path: Path) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass

def _standard_tool_paths(tool_name: str) -> List[str]:
    return [
        *(str(Path(p) / tool_name) for p in os.environ.get("PATH", "").split(os.pathsep) if p),
        *sorted(glob.glob(f"/opt/cs-vulkan-toolchain-*/bin/{tool_name}"), reverse=True),
        f"/usr/local/bin/{tool_name}", f"/usr/bin/{tool_name}", str(Path.home() / ".local" / "bin" / tool_name),
    ]

def _probe_compiler_capability(compiler_bin: str) -> Tuple[bool, Tuple[int, ...]]:
    resolved = str(Path(os.path.expanduser(compiler_bin)).resolve())
    try:
        st = os.stat(resolved)
    except OSError:
        return (False, ())
    cache_k = (resolved, int(st.st_mtime_ns), int(st.st_size))
    if cache_k in _COMPILER_PROBE_CACHE:
        return _COMPILER_PROBE_CACHE[cache_k]
    ver_res = subprocess.run([resolved, "--version"], text=True, capture_output=True)
    ver_text = (ver_res.stdout or "") + "\n" + (ver_res.stderr or "")
    m = re.search(r"shaderc\s+v?(\d+(?:\.\d+)+)", ver_text, re.IGNORECASE) or re.search(r"(\d+(?:\.\d+)+)", ver_text)
    nums = tuple(int(x) for x in m.group(1).split(".")) if m else ()
    probe_src = "#version 450\n#extension GL_EXT_integer_dot_product : require\nvoid main() { int a = dotPacked4x8EXT(0, 0); }\n"
    cmd = (
        [resolved, "--stdin", "-S", "comp", "-V", "--target-env", "vulkan1.2", "-o", os.devnull]
        if Path(resolved).name.lower().startswith("glslangvalidator")
        else [resolved, "-fshader-stage=compute", "--target-env=vulkan1.2", "-", "-o", os.devnull]
    )
    try:
        supports = subprocess.run(cmd, input=probe_src, text=True, capture_output=True, timeout=5).returncode == 0
    except (OSError, subprocess.SubprocessError):
        supports = False
    _COMPILER_PROBE_CACHE[cache_k] = (supports, nums)
    return (supports, nums)

def find_glslc() -> Optional[str]:
    if (explicit := _is_executable_file(os.environ.get("SANDRUNE_GLSLC"))) is not None:
        return explicit
    glslc_cands = _standard_tool_paths("glslc")
    if (explicit_g := _is_executable_file(os.environ.get("SANDRUNE_GLSLANG"))) is not None and not any(_is_executable_file(c) is not None for c in glslc_cands):
        return explicit_g
    found: List[Tuple[Tuple[int, int, Tuple[int, ...], int], str]] = []
    seen_real: set[str] = set()
    for idx, cand in enumerate([*glslc_cands, *_standard_tool_paths("glslangValidator")]):
        if (ok := _is_executable_file(cand)) is None:
            continue
        try:
            real = str(Path(ok).resolve())
        except OSError:
            real = ok
        if real in seen_real:
            continue
        seen_real.add(real)
        supports, ver_tuple = _probe_compiler_capability(ok)
        found.append(((int(supports), 0 if Path(ok).name.lower().startswith("glslangvalidator") else 1, ver_tuple, -idx), ok))
    return max(found, key=lambda item: item[0])[1] if found else None

def _find_spirv_tool(env_var: str, tool_name: str, glslc_path: Optional[str] = None) -> Optional[str]:
    cands: List[Optional[str]] = [os.environ.get(env_var), shutil.which(tool_name)]
    if glslc_path:
        gpath = Path(os.path.expanduser(glslc_path))
        cands.append(str(gpath.parent / tool_name))
        try:
            cands.append(str(gpath.resolve().parent / tool_name))
        except OSError:
            pass
    cands.extend(_standard_tool_paths(tool_name))
    return next((ok for cand in cands if (ok := _is_executable_file(cand)) is not None), None)

def find_spirv_val(glslc_path: Optional[str] = None) -> Optional[str]:
    return _find_spirv_tool("SANDRUNE_SPIRV_VAL", "spirv-val", glslc_path=glslc_path)

def find_spirv_dis(glslc_path: Optional[str] = None) -> Optional[str]:
    return _find_spirv_tool("SANDRUNE_SPIRV_DIS", "spirv-dis", glslc_path=glslc_path)

def _replace_exact(src: str, old: str, new: str, expected_count: int, label: str) -> str:
    if (actual := src.count(old)) != expected_count:
        raise RuntimeError(f"Expected {expected_count} match(es) for {label}, found {actual}")
    return src.replace(old, new)

def _subn_exact(pattern: re.Pattern[str], repl: Any, src: str, expected_count: int, label: str) -> str:
    out, actual = pattern.subn(repl, src)
    if actual != expected_count:
        raise RuntimeError(f"Expected {expected_count} regex match(es) for {label}, found {actual}")
    return out

def compiler_version_fingerprint(compiler_bin: str) -> str:
    resolved = str(Path(os.path.expanduser(compiler_bin)).resolve())
    st = os.stat(resolved)
    cache_k = (resolved, int(st.st_mtime_ns), int(st.st_size))
    if cache_k not in _COMPILER_VERSION_CACHE:
        res = subprocess.run([resolved, "--version"], text=True, capture_output=True)
        blob = f"rc={res.returncode}|{res.stdout.strip()}|{res.stderr.strip()}|size={st.st_size}|mtime={st.st_mtime_ns}"
        _COMPILER_VERSION_CACHE[cache_k] = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
    return _COMPILER_VERSION_CACHE[cache_k]

def compute_transitive_includes_sha256(glsl_src: str, include_dir: Path = SHADERS_DIR) -> str:
    root_dir = include_dir.resolve()
    seen: Dict[str, bytes] = {}
    queue: List[Tuple[str, Path]] = [(rel, root_dir) for rel in _INCLUDE_RE.findall(glsl_src)]
    visited: set[Path] = set()
    while queue:
        rel, search_dir = queue.pop(0)
        cand_local = (search_dir / rel).resolve()
        inc_path = cand_local if cand_local.is_file() else (root_dir / rel).resolve()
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
        queue.extend((nested, inc_path.parent) for nested in _INCLUDE_RE.findall(raw.decode("utf-8", errors="ignore")))
    h = hashlib.sha256()
    for rel in sorted(seen):
        h.update(f"{rel}\x00{hashlib.sha256(seen[rel]).hexdigest()}\n".encode("utf-8"))
    return h.hexdigest()[:16]

GLSLC_BIN = find_glslc() or "glslc"
SPIRV_VAL_BIN = find_spirv_val(GLSLC_BIN) or "spirv-val"
SPIRV_DIS_BIN = find_spirv_dis(GLSLC_BIN) or "spirv-dis"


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
    return len(raw) >= 20 and (len(raw) % 4) == 0 and int.from_bytes(raw[:4], "little") == 0x07230203


_SPV_CONST_OPS = frozenset({41, 42, 43, 44, 46, 48, 49, 50, 51, 52})
_SPV_CONST_WRAP_OPS = frozenset({80, 83, 109, 110, 111, 112, 113, 114, 115, 116, 124})
_SPV_LOAD_OPS = frozenset({61, 4457, 5357})
_SPV_STORE_OPS = frozenset({62, 4458, 5358})
_SPV_COMPUTE_SEED_OPS = frozenset({132, 133, 142, 143, 144, 145, 146, 148, 205, 4450, 4451, 4452, 4453, 4454, 4455, 4459, 5360})
_SPV_PROP_ALL_OPS = frozenset({
    77, 78, 80, 83, 109, 110, 111, 112, 113, 114, 115, 116, 124, 126, 127, 128, 129, 130, 131, 134, 135, 136,
    194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 337, 338, 345, 346, 347, 348, 349, 350, 351, 352, 364, 365,
})
_SPV_PROP_SELECTORS: Dict[int, Tuple[int, Tuple[int, ...]]] = {79: (4, (2, 3)), 81: (3, (2,)), 82: (4, (2, 3)), 169: (5, (3, 4))}


def validate_matmul_spirv_semantics(spv_bytes: bytes, *, op: Optional[str] = None) -> Tuple[bool, Tuple[str, ...]]:
    """Fail-closed binary SPIR-V verifier: compute entry, set=0 SSBO bindings, SSA taint, no constant output stores, and dominating Workgroup barriers."""
    del op
    if not is_valid_spirv_bytes(spv_bytes):
        return False, ("spv_invalid_header",)
    word_count = len(spv_bytes) // 4
    words = struct.unpack(f"<{word_count}I", spv_bytes)
    insns: List[Tuple[int, Tuple[int, ...]]] = []
    idx = 5
    while idx < word_count:
        wc = words[idx] >> 16
        if wc < 1 or idx + wc > word_count:
            return False, ("spv_malformed_instruction",)
        insns.append((words[idx] & 0xFFFF, words[idx + 1 : idx + wc]))
        idx += wc

    entry_fn_id: Optional[int] = None
    glsl_std_ids, int_tys, const_ids, block_tys = set(), set(), set(), set()
    int_vals, ptr_pointee, var_sc, var_ty, var_bind, var_dset = {}, {}, {}, {}, {}, {}
    fn_params: Dict[int, List[int]] = {}
    fn_returns: Dict[int, List[int]] = {}
    fn_insns: Dict[int, List[Tuple[int, Tuple[int, ...]]]] = {}
    has_entry = has_wg_var = has_bar = has_wg_bar = False
    cur_fn: Optional[int] = None

    for opc, ops in insns:
        if opc == 15 and len(ops) >= 2 and ops[0] == 5:
            has_entry, entry_fn_id = True, (ops[1] if entry_fn_id is None else entry_fn_id)
        elif opc == 11 and len(ops) >= 2 and struct.pack(f"<{len(ops) - 1}I", *ops[1:]).split(b"\x00", 1)[0] == b"GLSL.std.450":
            glsl_std_ids.add(ops[0])
        elif opc == 71 and len(ops) >= 2:
            if ops[1] == 33 and len(ops) >= 3:
                var_bind[ops[0]] = ops[2]
            elif ops[1] == 34 and len(ops) >= 3:
                var_dset[ops[0]] = ops[2]
            elif ops[1] in (2, 3):
                block_tys.add(ops[0])
        elif opc == 21 and len(ops) >= 2:
            int_tys.add(ops[0])
        elif opc == 32 and len(ops) >= 3:
            ptr_pointee[ops[0]] = ops[2]
        elif opc in _SPV_CONST_OPS and len(ops) >= 2:
            const_ids.add(ops[1])
            if opc in (43, 50) and ops[0] in int_tys and len(ops) >= 3:
                int_vals[ops[1]] = ops[2]
        elif opc == 59 and len(ops) >= 3:
            var_ty[ops[1]], var_sc[ops[1]] = ops[0], ops[2]
            has_wg_var |= ops[2] == 4
        elif opc == 54 and len(ops) >= 2:
            cur_fn = ops[1]
            fn_params[cur_fn], fn_returns[cur_fn], fn_insns[cur_fn] = [], [], []
        elif opc == 56:
            cur_fn = None
        elif cur_fn is not None:
            fn_insns[cur_fn].append((opc, ops))
            if opc == 55 and len(ops) >= 2:
                fn_params[cur_fn].append(ops[1])
            elif opc == 254 and len(ops) >= 1:
                fn_returns[cur_fn].append(ops[0])
            elif opc == 224:
                has_bar = True
                has_wg_bar |= bool(ops and int_vals.get(ops[0]) == 2)

    storage_vars, set0_vars, wg_vars, mem_vars, bound_b = set(), set(), set(), set(), set()
    ptr_root: Dict[int, int] = {}
    for vid, sc in var_sc.items():
        if sc == 12 or (sc == 2 and (ptr_pointee.get(var_ty.get(vid, -1), -1) in block_tys or vid in var_bind)):
            storage_vars.add(vid)
            ptr_root[vid] = vid
            if var_dset.get(vid) == 0:
                set0_vars.add(vid)
                if vid in var_bind:
                    bound_b.add(var_bind[vid])
        elif sc in (4, 6, 7):
            mem_vars.add(vid)
            ptr_root[vid] = vid
            if sc == 4:
                wg_vars.add(vid)

    in_t, comp_t, vin_t, vcomp_t, store_b = set(), set(), set(), set(), set()
    b2_comp = b2_const = any_load = any_store = has_comp = False

    def _add(s: set[int], val: int) -> bool:
        if val in s:
            return False
        s.add(val)
        return True

    def _prop(dst: int, srcs: Sequence[int], *, seed: bool = False) -> bool:
        if seed:
            return (_add(in_t, dst) | _add(comp_t, dst)) if any(o in in_t or o in comp_t for o in srcs) else False
        return (any(o in in_t for o in srcs) and _add(in_t, dst)) | (any(o in comp_t for o in srcs) and _add(comp_t, dst))

    for _ in range(32):
        changed = False
        for opc, ops in insns:
            if opc in (65, 66, 67) and len(ops) >= 3:
                if ops[2] in ptr_root and ptr_root.get(ops[1]) != ptr_root[ops[2]]:
                    ptr_root[ops[1]], changed = ptr_root[ops[2]], True
            elif opc == 83 and len(ops) >= 3:
                if ops[2] in ptr_root and ptr_root.get(ops[1]) != ptr_root[ops[2]]:
                    ptr_root[ops[1]], changed = ptr_root[ops[2]], True
                changed |= _prop(ops[1], (ops[2],))
                if ops[2] in const_ids and ops[1] not in in_t:
                    changed |= _add(const_ids, ops[1])
            elif opc == 245 and len(ops) >= 4:
                pvals = ops[2::2]
                for pv in pvals:
                    if pv in ptr_root and ops[1] not in ptr_root:
                        ptr_root[ops[1]], changed = ptr_root[pv], True
                changed |= _prop(ops[1], pvals)
            elif opc == 57 and len(ops) >= 3:
                for pid, aid in zip(fn_params.get(ops[2], ()), ops[3:]):
                    if aid in ptr_root and pid not in ptr_root:
                        ptr_root[pid], changed = ptr_root[aid], True
                    changed |= _prop(pid, (aid,))
                changed |= _prop(ops[1], fn_returns.get(ops[2], ()))
            elif opc in _SPV_LOAD_OPS and len(ops) >= 3:
                root = ptr_root.get(ops[2])
                if root in set0_vars:
                    any_load = True
                    if var_bind.get(root) != 2:
                        changed |= _add(in_t, ops[1])
                elif root in mem_vars:
                    changed |= (root in vin_t and _add(in_t, ops[1])) | (root in vcomp_t and _add(comp_t, ops[1]))
            elif opc in _SPV_STORE_OPS and len(ops) >= 2:
                root, val = ptr_root.get(ops[0]), ops[1]
                if root in set0_vars:
                    any_store = True
                    if (bi := var_bind.get(root)) is not None:
                        store_b.add(bi)
                    if bi == 2:
                        b2_comp |= val in comp_t
                        b2_const |= (val in const_ids and val not in comp_t)
                elif root in mem_vars:
                    changed |= (val in in_t and _add(vin_t, root)) | (val in comp_t and _add(vcomp_t, root))
            elif opc in _SPV_COMPUTE_SEED_OPS and len(ops) >= 3:
                has_comp = True
                changed |= _prop(ops[1], ops[2:], seed=True)
            elif opc == 12 and len(ops) >= 4 and ops[2] in glsl_std_ids:
                has_comp |= ops[3] == 50
                changed |= _prop(ops[1], ops[4:], seed=(ops[3] == 50))
            elif opc in _SPV_PROP_SELECTORS and len(ops) >= _SPV_PROP_SELECTORS[opc][0]:
                changed |= _prop(ops[1], tuple(ops[i] for i in _SPV_PROP_SELECTORS[opc][1]))
            elif opc in _SPV_PROP_ALL_OPS and len(ops) >= 3:
                dops = ops[2:]
                changed |= _prop(ops[1], dops)
                if opc in _SPV_CONST_WRAP_OPS and dops and all(o in const_ids for o in dops) and ops[1] not in in_t:
                    changed |= _add(const_ids, ops[1])
        if not changed:
            break

    wg_bar_dom = True
    if has_wg_var and has_wg_bar and entry_fn_id in fn_insns:
        fn_bar = {f: any(o == 224 and p and int_vals.get(p[0]) == 2 for o, p in b) for f, b in fn_insns.items()}
        fn_ld = {f: any(o in _SPV_LOAD_OPS and len(p) >= 3 and ptr_root.get(p[2]) in wg_vars for o, p in b) for f, b in fn_insns.items()}
        for _ in range(8):
            c_fn = False
            for f, body in fn_insns.items():
                for o, p in body:
                    if o == 57 and len(p) >= 3:
                        for tbl in (fn_bar, fn_ld):
                            if tbl.get(p[2]) and not tbl[f]:
                                tbl[f], c_fn = True, True
            if not c_fn:
                break
        succs: Dict[int, List[int]] = {}
        first_bar, last_ld, entry_lbl, cur_lbl, pos = {}, {}, None, None, 0
        for o, p in fn_insns[entry_fn_id]:
            if o == 248 and p:
                cur_lbl, pos = p[0], 0
                entry_lbl = cur_lbl if entry_lbl is None else entry_lbl
                succs.setdefault(cur_lbl, [])
            elif cur_lbl is not None:
                pos += 1
                if ((o == 224 and p and int_vals.get(p[0]) == 2) or (o == 57 and len(p) >= 3 and fn_bar.get(p[2]))) and cur_lbl not in first_bar:
                    first_bar[cur_lbl] = pos
                if (o in _SPV_LOAD_OPS and len(p) >= 3 and ptr_root.get(p[2]) in wg_vars) or (o == 57 and len(p) >= 3 and fn_ld.get(p[2])):
                    last_ld[cur_lbl] = pos
                if o == 249 and p:
                    succs[cur_lbl] = [p[0]]
                elif o == 250 and len(p) >= 3:
                    succs[cur_lbl] = [p[1], p[2]]
                elif o == 251 and len(p) >= 2:
                    succs[cur_lbl] = [p[1], *p[3::2]]
        if entry_lbl is not None and last_ld:
            reach, stack = set(), [entry_lbl]
            while stack:
                if (b := stack.pop()) not in reach:
                    reach.add(b)
                    stack.extend(s for s in succs.get(b, ()) if s not in reach and s in succs)
            preds = {b: [u for u in reach if b in succs.get(u, ())] for b in reach}
            dom = {b: ({entry_lbl} if b == entry_lbl else set(reach)) for b in reach}
            for _ in range(64):
                changed_d = False
                for b in reach:
                    if b != entry_lbl and preds[b] and (nd := set.intersection(*(dom[p] for p in preds[b])) | {b}) != dom[b]:
                        dom[b], changed_d = nd, True
                if not changed_d:
                    break
            if r_lds := [b for b in last_ld if b in reach]:
                wg_bar_dom = any(any(d in first_bar for d in (dom[b] - {b})) or (b in first_bar and first_bar[b] < last_ld[b]) for b in r_lds)

    checks = [
        (not has_entry, "spv_missing_glcompute_entry"),
        (not storage_vars or not bound_b, "spv_missing_storage_bindings"),
        (bool(storage_vars and bound_b) and not {0, 2}.issubset(bound_b), f"spv_missing_expected_bindings:found={sorted(bound_b)}"),
        (not any_load, "spv_missing_storage_load"),
        (not any_store, "spv_missing_output_store"),
        (any_store and 2 in bound_b and 2 not in store_b, "spv_missing_binding2_output_store"),
        (b2_const, "spv_constant_output_store"),
        (not has_comp, "spv_missing_matmul_compute"),
        (has_comp and 2 in store_b and not b2_comp, "output_not_derived_from_input_compute"),
        (has_wg_var and not has_bar, "spv_missing_workgroup_barrier"),
        (has_wg_var and has_bar and not has_wg_bar, "spv_missing_workgroup_scope_barrier"),
        (has_wg_var and has_bar and has_wg_bar and not wg_bar_dom, "spv_workgroup_barrier_does_not_dominate_read"),
    ]
    reasons = tuple(msg for cond, msg in checks if cond)
    return len(reasons) == 0, reasons


def _ensure_ascii(src: str, context: str) -> None:
    for idx, ch in enumerate(src):
        if ord(ch) >= 128:
            raise ValueError(f"Non-ASCII character {ch!r} in emitted {context} at offset {idx}")

def mul_mm_b_type(genome: KernelGenome, profile: DeviceProfile) -> str:
    if genome.op in ("mul_mat_vecq", "mul_mmq"):
        return "q8_1_x4"
    if isinstance((ov := (genome.extra or {}).get("b_type")), str) and ov in ("f16", "f32"):
        return ov
    if genome.op == "mul_mat_vec_fp":
        return "f16" if (getattr(profile, "prefer_f16_b", False) and profile.fp16_support) else "f32"
    return "f32" if (genome.op == "mul_mm_scalar" and not profile.is_cpu) else "f16"

def _build_mul_mm_defines(genome: KernelGenome, profile: DeviceProfile) -> Tuple[List[str], bool]:
    tname = genome.quant_type.lower()
    is_fp16 = genome.op == "mul_mm_cm1" or genome.f16acc == 1 or profile.fp16_support
    f16acc = genome.f16acc == 1 and is_fp16
    b_type = mul_mm_b_type(genome, profile)
    defs = [*(["FLOAT16=1"] if is_fp16 else []), *(["COOPMAT=1"] if genome.op == "mul_mm_cm1" else [])]
    defs += (["ACC_TYPE=float16_t", "ACC_TYPEV2=f16vec2", "ACC_TYPE_VEC4=f16vec4", "ACC_TYPE_MAX=float16_t(65504.0)", "ACC_F16=1"] if f16acc else ["ACC_TYPE=float", "ACC_TYPEV2=vec2", "ACC_TYPE_VEC4=vec4"])
    defs += (["FLOAT_TYPE=float16_t", "FLOAT_TYPEV2=f16vec2", "FLOAT_TYPEV4=f16vec4", "FLOAT_TYPEV8=f16mat2x4", "LOAD_VEC_B=8"] if is_fp16 else ["FLOAT_TYPE=float", "FLOAT_TYPEV2=vec2", "FLOAT_TYPEV4=vec4", "FLOAT_TYPEV8=mat2x4", "LOAD_VEC_B=4"])
    defs += (["B_TYPE=f16mat2x4", "B_TYPE_SCALAR=float16_t", "B_TYPEV4=f16vec4"] if (b_type == "f16" and is_fp16) else [f"B_TYPE={'mat2x4' if is_fp16 else 'vec4'}", "B_TYPE_SCALAR=float", "B_TYPEV4=vec4"])
    defs.append("D_TYPE=float")
    if tname in ("f16", "f32", "iq4_xs", "iq4_nl", "mxfp4"):
        lv = "8" if ((tname == "f16" and is_fp16) or tname in ("iq4_xs", "mxfp4")) else "4"
        defs.extend([f"DATA_A_{tname.upper()}=1", f"LOAD_VEC_A={lv}"])
        return defs, False
    defs.append("MULMAT_QUANT=1")
    return defs, True

def _patch_scalar_cache_loads(mm_src: str, lhs: str, buf: str, row_expr: str, swz: Any, tag: str) -> str:
    el, er = re.escape(lhs), re.escape(row_expr)
    c0, c1, ci = swz.to_glsl_col_expr(row_expr, "(2u * i)"), swz.to_glsl_col_expr(row_expr, "(2u * i + 1u)"), swz.to_glsl_col_expr(row_expr, "i")
    pat_fp = re.compile(rf"^([ \t]*){el}\.xy = {buf}\[{er} \* SHMEM_STRIDE \+ 2 \* i\s*\];\n\1{el}\.zw = {buf}\[{er} \* SHMEM_STRIDE \+ 2 \* i \+ 1\];", re.MULTILINE)
    mm_src = _subn_exact(pat_fp, lambda m: f"{m.group(1)}{lhs}.xy = {buf}[{row_expr} * SHMEM_STRIDE + {c0}];\n{m.group(1)}{lhs}.zw = {buf}[{row_expr} * SHMEM_STRIDE + {c1}];", mm_src, 2, f"scalar FP {tag} load in mul_mm.comp")
    pat_q = re.compile(rf"^([ \t]*){el} = {buf}\[{er} \* SHMEM_STRIDE \+ i\];", re.MULTILINE)
    return _subn_exact(pat_q, lambda m: f"{m.group(1)}{lhs} = {buf}[{row_expr} * SHMEM_STRIDE + {ci}];", mm_src, 2, f"scalar quant {tag} load in mul_mm.comp")

def _emit_evolved_mul_mm_glsl(genome: KernelGenome, profile: DeviceProfile, include_dir: Path = SHADERS_DIR) -> str:
    del profile
    if genome.use_uvec4_q4k_a != 0:
        raise ValueError("use_uvec4_q4k_a is retired: mainline mul_mm_funcs.glsl already implements 8-weight uvec4 Q4_K loading with src_col")
    orig_mm = (include_dir / "mul_mm.comp").read_text(encoding="utf-8")
    is_cm1 = genome.op == "mul_mm_cm1"
    if (
        genome.origin == "baseline_sandrune_v06" and genome.swizzle_a is None and genome.swizzle_b is None
        and genome.shmem_pad == (genome.shmem_pad if is_cm1 else 1)
        and genome.stage_alias_buf_a == ((1 if (genome.f16acc == 1 and genome.quant_type != "bf16") else 0) if is_cm1 else 0)
        and genome.b_row_major == (1 if is_cm1 else 0) and genome.k_loop_unroll == 1 and genome.load_unroll == 1
    ):
        return orig_mm

    funcs_src = (include_dir / "mul_mm_funcs.glsl").read_text(encoding="utf-8")
    if swizzle_is_active(genome.swizzle_a) and genome.swizzle_a is not None:
        old_fn = "uint a_shmem_index(uint m, uint k_pair) {\n    if (APPLY_SLM_A_RESHAPE) {\n        const uint tile_width = TK / 2;\n        return (k_pair / tile_width) * BM * tile_width\n             + m * tile_width\n             + k_pair % tile_width;\n    }\n    return m * SHMEM_STRIDE + k_pair;\n}"
        new_fn = old_fn.replace("k_pair", "skp").replace("uint skp)", "uint k_pair)").replace("{\n", f"{{\n    const uint skp = {genome.swizzle_a.to_glsl_col_expr('m', 'k_pair')};\n", 1)
        funcs_src = _replace_exact(funcs_src, old_fn, new_fn, 1, "a_shmem_index in mul_mm_funcs.glsl")

    if swizzle_is_active(genome.swizzle_b) and genome.swizzle_b is not None:
        old_sb = "void store_b(uint n, uint k_pair, FLOAT_TYPEV2 value) {\n#ifdef COOPMAT_B_ROW_MAJOR\n    const uint k = k_pair * 2;\n    buf_b_rm[k * B_RM_STRIDE + n] = value.x;\n    buf_b_rm[(k + 1) * B_RM_STRIDE + n] = value.y;\n#else\n    buf_b[n * SHMEM_STRIDE + k_pair] = value;\n#endif\n}"
        old_agx = "void store_b_agx(uint n, uint k_pair, FLOAT_TYPEV2 value) {\n    if (AGX_PINGPONG_ACTIVE) {\n#ifdef COOPMAT_B_ROW_MAJOR\n        const uint k = k_pair * 2;\n        buf_b_rm[agx_write_bank * BUF_B_RM_BANK_STRIDE + k * B_RM_STRIDE + n] = value.x;\n        buf_b_rm[agx_write_bank * BUF_B_RM_BANK_STRIDE + (k + 1) * B_RM_STRIDE + n] = value.y;\n#else\n        buf_b[n * SHMEM_STRIDE + k_pair] = value;\n#endif\n        return;\n    }\n    store_b(n, k_pair, value);\n}"
        def _swz_sb(txt: str) -> str:
            if genome.b_row_major and is_cm1:
                e0, e1 = genome.swizzle_b.to_glsl_col_expr("k", "n"), genome.swizzle_b.to_glsl_col_expr("(k + 1u)", "n")
                return txt.replace("k_pair * 2;", "k_pair * 2u;").replace("+ n] = value.x;", f"+ {e0}] = value.x;").replace("(k + 1) * B_RM_STRIDE + n]", f"(k + 1u) * B_RM_STRIDE + {e1}]")
            return txt.replace("buf_b[n * SHMEM_STRIDE + k_pair]", f"buf_b[n * SHMEM_STRIDE + {genome.swizzle_b.to_glsl_col_expr('n', 'k_pair')}]")
        funcs_src = _replace_exact(funcs_src, old_sb, _swz_sb(old_sb), 1, "store_b in mul_mm_funcs.glsl")
        if old_agx in funcs_src:
            funcs_src = _replace_exact(funcs_src, old_agx, _swz_sb(old_agx), 1, "store_b_agx in mul_mm_funcs.glsl")

    mm_src = orig_mm
    if genome.stage_alias_buf_a == 0:
        mm_src = _replace_exact(mm_src, "#if defined(COOPMAT) && defined(ACC_TYPE_MAX) && defined(FLOAT16) && !defined(DATA_A_BF16)", "#if 0", 1, "COOPMAT_STAGE_ALIAS_BUF_A guard")
    if genome.b_row_major == 0:
        b_rm_anc = (
            "#if defined(COOPMAT) && defined(FLOAT16) && !defined(COOPMAT_DISABLE_B_RM)\n#define COOPMAT_B_ROW_MAJOR 1"
            if "!defined(COOPMAT_DISABLE_B_RM)" in mm_src
            else "#if defined(COOPMAT) && defined(FLOAT16)\n#define COOPMAT_B_ROW_MAJOR 1"
        )
        mm_src = _replace_exact(mm_src, b_rm_anc, "#if 0\n#define COOPMAT_B_ROW_MAJOR 1", 1, "COOPMAT_B_ROW_MAJOR guard")
    if not is_cm1 and genome.shmem_pad != 1:
        mm_src = _replace_exact(mm_src, "#else\nconst uint SHMEM_STRIDE_PAD = 1;\nconst bool APPLY_SLM_A_RESHAPE = false;", f"#else\nconst uint SHMEM_STRIDE_PAD = {int(genome.shmem_pad)}u;\nconst bool APPLY_SLM_A_RESHAPE = false;", 1, "scalar SHMEM_STRIDE_PAD")
    if swizzle_is_active(genome.swizzle_b) and genome.swizzle_b is not None:
        if genome.b_row_major and is_cm1:
            ce = genome.swizzle_b.to_glsl_col_expr("i", "(warp_c * WN + cm_col * TN)")
            mm_src = _replace_exact(mm_src, "coopMatLoad(cache_b_col[cm_col], buf_b_rm, i * B_RM_STRIDE + warp_c * WN + cm_col * TN, B_RM_STRIDE, gl_CooperativeMatrixLayoutRowMajor);", f"coopMatLoad(cache_b_col[cm_col], buf_b_rm, i * B_RM_STRIDE + {ce}, B_RM_STRIDE, gl_CooperativeMatrixLayoutRowMajor);", 2, "coopMatLoad cache_b_col")
            mm_src = _replace_exact(mm_src, "coopMatLoad(cache_b_col[cm_col], buf_b_rm, b_bank_off + i * B_RM_STRIDE + warp_c * WN + cm_col * TN, B_RM_STRIDE, gl_CooperativeMatrixLayoutRowMajor);", f"coopMatLoad(cache_b_col[cm_col], buf_b_rm, b_bank_off + i * B_RM_STRIDE + {ce}, B_RM_STRIDE, gl_CooperativeMatrixLayoutRowMajor);", 1, "coopMatLoad pingpong")
        elif not genome.b_row_major and not is_cm1:
            mm_src = _patch_scalar_cache_loads(mm_src, "cache_b", "buf_b", "(warp_c * WN + wsic * WSUBN + tiwc * TN + cc)", genome.swizzle_b, "cache_b")
    if swizzle_is_active(genome.swizzle_a) and not is_cm1 and genome.swizzle_a is not None:
        mm_src = _patch_scalar_cache_loads(mm_src, "cache_a[wsir * TM + j]", "buf_a", "(warp_r * WM + wsir * WSUBM + tiwr * TM + j)", genome.swizzle_a, "cache_a")
    if genome.k_loop_unroll == 0:
        if is_cm1:
            mm_src = _replace_exact(mm_src, "[[unroll]] for (uint i = 0; i < BK; i += TK)", "[[dont_unroll]] for (uint i = 0; i < BK; i += TK)", 3, "cm1 inner K loop")
        else:
            mm_src = _replace_exact(mm_src, "layout(constant_id = 14) const bool ROLL_SCALAR_K = false;", "layout(constant_id = 14) const bool ROLL_SCALAR_K = true;", 1, "ROLL_SCALAR_K decl")
            mm_src = _replace_exact(mm_src, "[[unroll]] for (uint i = 0; i < BK / BK_STEP; i++)", "[[dont_unroll]] for (uint i = 0; i < BK / BK_STEP; i++)", 1, "scalar else inner K loop")
    if genome.load_unroll == 0:
        for old_l, cnt in (("[[unroll]] for (uint l = 0; l < BM; l += loadstride_a)", 4), ("[[unroll]] for (uint l = 0; l < BN; l += loadstride_b)", 4), ("[[unroll]] for (uint l = loadstride_b; l < BN; l += loadstride_b)", 1)):
            mm_src = _replace_exact(mm_src, old_l, old_l.replace("[[unroll]]", "[[dont_unroll]]"), cnt, old_l)
    mm_src = _replace_exact(mm_src, '#include "mul_mm_funcs.glsl"', f"// --- EVOLVED mul_mm_funcs.glsl ---\n{funcs_src}\n// --- END ---", 1, "mul_mm_funcs.glsl include")
    _ensure_ascii(mm_src, "mul_mm.comp")
    return mm_src


def _reduction_defs(reduction: str) -> List[str]:
    return ["USE_SUBGROUP_ADD_NO_SHMEM=1"] if reduction == "subgroup_no_shmem" else (["USE_SUBGROUP_ADD=1"] if reduction == "hybrid" else [])

def _build_mmvq_defines(genome: KernelGenome) -> List[str]:
    return [f"DATA_A_{genome.quant_type.upper()}=1", "D_TYPE=float", "FLOAT_TYPE=float", "FLOAT_TYPEV2=vec2", "ACC_TYPE=float", *_reduction_defs(genome.reduction)]

def _build_mmvq_interleaved_iter(stride: int, cache_b_block: str) -> str:
    r = range(stride)
    h_loads = "\n".join(f"                const uint ilp_ib_{s} = ((first_row + base_r + {s}u) * p.ncols + col) / QUANT_K_Q8_1 + a_offset;\n                a_tiles[base_r + {s}u] = load_a_tile(ilp_ib_{s}, b_qs_idx);" for s in r)
    h_dots = "\n".join(f"                const FLOAT_TYPE ilp_acc_{s} = dot_a_tile(a_tiles[base_r + {s}u]);" for s in r)
    accs = "\n".join(f"                temp[j][base_r + {s}u] += ilp_acc_{s};" for s in r)
    direct = "\n".join([*(f"                const uint ilp_a_idx_{s} = ((first_row + base_r + {s}u) * p.ncols + col) / QUANT_K_Q8_1 + a_offset;" for s in r), *(f"                const a_tile ilp_t_{s} = load_a_tile(ilp_a_idx_{s}, b_qs_idx);" for s in r), *(f"                const FLOAT_TYPE ilp_acc_{s} = dot_a_tile(ilp_t_{s});" for s in r), accs])
    def _branch(ilp_body: str, fallback: str) -> str:
        return f"if (use_ilp_interleave) {{ [[unroll]] for (uint base_r = 0u; base_r < num_rows; base_r += ROW_INTERLEAVE_STRIDE) {{\n{ilp_body}\n        }} }} else {{ {fallback} }}"
    fb_direct = lambda fn, cl="": f"uint ibi = first_row * p.ncols; [[unroll]] for (uint n = 0; n < num_rows; ++n) {{ temp[j][n] += {fn}((ibi + col) / QUANT_K_Q8_1 + a_offset, b_qs_idx){cl}; ibi += p.ncols; }}"
    return (
        f"#define ROW_INTERLEAVE_STRIDE {stride}u\n"
        f"void iter(inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint first_row, const uint num_rows, const uint col, const uint b_qs_idx) {{\n"
        f"    const bool use_ilp_interleave = (num_rows >= ROW_INTERLEAVE_STRIDE) && ((num_rows % ROW_INTERLEAVE_STRIDE) == 0u);\n"
        f"#if MMVQ_USE_HOIST\n#if (defined(DATA_A_Q4_0) && defined(Q4_0_SB8) && !defined(Q4_0_SB8_K8)) || (defined(DATA_A_IQ4_NL) && defined(IQ4_NL_SB8) && !defined(IQ4_NL_SB8_K8))\n"
        f"    const bool hoist_a = (NUM_COLS > 1u);\n#else\n    const bool hoist_a = true;\n#endif\n"
        f"    a_tile a_tiles[NUM_ROWS];\n"
        f"    if (hoist_a) {{ {_branch(h_loads, 'uint ibi = first_row * p.ncols; [[unroll]] for (uint n = 0; n < num_rows; ++n) { a_tiles[n] = load_a_tile((ibi + col) / QUANT_K_Q8_1 + a_offset, b_qs_idx); ibi += p.ncols; }')} }}\n#endif\n"
        f"    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {{\n{cache_b_block}\n#if MMVQ_USE_HOIST\n"
        f"        if (hoist_a) {{ {_branch(h_dots + chr(10) + accs, '[[unroll]] for (uint n = 0; n < num_rows; ++n) temp[j][n] += dot_a_tile(a_tiles[n]);')} }}\n"
        f"        else {{ {_branch(direct, fb_direct('dot_a_tile(load_a_tile', ')'))} }}\n"
        f"#else\n        {_branch(direct, fb_direct('mmvq_dot_product'))}\n#endif\n    }}\n}}\n"
    )

def _emit_evolved_mmvq_glsl(genome: KernelGenome, include_dir: Path = SHADERS_DIR) -> str:
    stride = getattr(genome, "row_interleave_stride", 1)
    if stride not in (1, 2, 4):
        raise ValueError(f"Invalid row_interleave_stride {stride!r}; expected 1, 2, or 4")
    if stride > 1 and (genome.num_rows < 2 or stride > genome.num_rows or (genome.num_rows % stride) != 0):
        raise ValueError(f"row_interleave_stride={stride} incompatible with num_rows={genome.num_rows}")
    orig_mmvq = (include_dir / "mul_mat_vecq.comp").read_text(encoding="utf-8")
    legacy_q = genome.quant_type in ("q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "mxfp4")
    if (
        genome.origin == "baseline_sandrune_v06" and genome.k_unroll == 4 and genome.q8_0_load_u32 == 0 and stride == 1
        and (genome.lane_perm is None or genome.lane_perm.matrix.is_identity())
        and ((legacy_q and genome.use_hoist == 0) or (not legacy_q and genome.use_hoist == 1))
        and not (genome.reduction == "subgroup_no_shmem" and genome.block_size > genome.warp_size)
    ):
        return orig_mmvq

    src = _subn_exact(
        re.compile(r"#if[^\n]*DATA_A_QUANT_LEGACY[^\n]*\n#define MMVQ_USE_HOIST 0\n#else\n#define MMVQ_USE_HOIST 1\n#endif"),
        f"#define MMVQ_USE_HOIST {1 if genome.use_hoist else 0}", orig_mmvq, 1, "MMVQ_USE_HOIST block",
    )
    funcs_src = (include_dir / "mul_mat_vecq_funcs.glsl").read_text(encoding="utf-8")
    if genome.q8_0_load_u32 == 1 and genome.quant_type == "q8_0":
        old_q8 = "int32_t repack(uint ib, uint iqs) {\n    return pack32(i16vec2(data_a_packed16[ib].qs[iqs * 2    ],\n                          data_a_packed16[ib].qs[iqs * 2 + 1]));\n}"
        new_q8 = "int32_t repack(uint ib, uint iqs) {\n    const uint q0 = uint(uint16_t(data_a_packed16[ib].qs[iqs * 2    ]));\n    const uint q1 = uint(uint16_t(data_a_packed16[ib].qs[iqs * 2 + 1]));\n    return int32_t(q0 | (q1 << 16u));\n}"
        funcs_src = _replace_exact(funcs_src, old_q8, new_q8, 1, "Q8_0 repack")
    src = _replace_exact(src, '#include "mul_mat_vecq_funcs.glsl"', f"// --- INLINED mul_mat_vecq_funcs.glsl ---\n{funcs_src}\n// --- END ---", 1, "mul_mat_vecq_funcs.glsl include")

    lane_expr = genome.lane_perm.to_glsl_expr("raw_tid") if (genome.lane_perm is not None and not genome.lane_perm.matrix.is_identity()) else "raw_tid"
    ku = max(1, min(4, genome.k_unroll))
    step = "iter(temp, first_row, num_rows, col, b_qs_idx); col += col_stride;"
    unroll = (
        f"    while (num_iters >= 4u) {{ [[unroll]] for (uint k = 0u; k < 4u; ++k) {{ {step} }} num_iters -= 4u; }}\n    if (num_iters >= 2u) {{ {step} {step} num_iters -= 2u; }}\n    if (num_iters > 0u) {{ iter(temp, first_row, num_rows, col, b_qs_idx); }}"
        if ku >= 4 else (f"    while (num_iters >= 2u) {{ {step} {step} num_iters -= 2u; }}\n    if (num_iters > 0u) {{ iter(temp, first_row, num_rows, col, b_qs_idx); }}" if ku == 2 else f"    while (num_iters > 0u) {{ {step} num_iters--; }}")
    )
    if stride > 1:
        i0 = src.index("void iter(")
        i1 = src.index("void compute_outputs(", i0)
        iter_txt = src[i0:i1]
        j0 = iter_txt.index("[[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {")
        b_start = iter_txt.index("\n", j0) + 1
        b_end = iter_txt.index("#if MMVQ_USE_HOIST", b_start)
        src = src[:i0] + _build_mmvq_interleaved_iter(stride, iter_txt[b_start:b_end]) + src[i1:]

    new_compute = f"""void compute_outputs(const uint32_t first_row, const uint32_t num_rows) {{
#ifdef USE_SUBGROUP_ADD_NO_SHMEM
    const uint raw_tid = gl_SubgroupInvocationID, eff_bs = gl_SubgroupSize;
#else
    const uint raw_tid = gl_LocalInvocationID.x, eff_bs = BLOCK_SIZE;
#endif
    const uint tid = {lane_expr};
    get_offsets(a_offset, b_offset, d_offset);
    a_offset *= QUANT_K / QUANT_K_Q8_1; b_offset /= QUANT_K_Q8_1;
    FLOAT_TYPE temp[NUM_COLS][NUM_ROWS];
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) [[unroll]] for (uint n = 0; n < num_rows; ++n) temp[j][n] = FLOAT_TYPE(0.0f);
    const uint col_stride = K_PER_ITER * eff_bs;
    uint num_iters = p.ncols / col_stride;
    if (num_iters * col_stride + K_PER_ITER * tid < p.ncols) num_iters++;
    const uint b_qs_idx = tid % (32u / K_PER_ITER);
    uint col = tid * K_PER_ITER;
{unroll}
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
    if (first_row + NUM_ROWS <= p.stride_d) {{ compute_outputs(first_row, NUM_ROWS); }}
    else if (first_row < p.stride_d) {{
#if MMVQ_USE_HOIST
        if (NUM_ROWS == 2u) {{ compute_outputs(first_row, 1u); return; }}
#endif
        compute_outputs(first_row, p.stride_d - first_row);
    }}
}}
"""
    src = src[: src.index("void compute_outputs(")] + new_compute
    _ensure_ascii(src, "mul_mat_vecq.comp")
    return src


def _spec_constant_map_for_genome(genome: KernelGenome, profile: DeviceProfile) -> Tuple[List[Tuple[int, int]], Tuple[int, int, int]]:
    overrides = genome.spec_overrides_dict()
    if genome.op in ("mul_mm_cm1", "mul_mm_scalar"):
        vals = [genome.block_size, genome.bm, genome.bn, genome.bk, genome.wm, genome.wn, genome.wmiter, genome.tm, genome.tn, genome.tk, genome.warp_size, genome.aligned]
        if genome.quant_type not in ("f16", "f32", "iq4_xs", "iq4_nl", "mxfp4"):
            vals.append(GGML_TYPE_IDS[genome.quant_type])
        if genome.op == "mul_mm_cm1":
            vals.extend([genome.shmem_pad, 0])
        spec_dict, wg_denoms = {i: int(v) for i, v in enumerate(vals)}, (genome.bm, genome.bn, 1)
    elif genome.op == "mul_mmq":
        spec_dict = {0: int(genome.block_size), 1: int(genome.bm), 2: int(genome.bn), 4: int(genome.wm), 5: int(genome.wn), 6: int(genome.wmiter), 7: int(genome.tm), 8: int(genome.tn), 9: int(genome.tk), 10: int(genome.warp_size), 11: 1 if (profile.is_intel and not profile.is_nvidia) else 0, 13: int(genome.bk_step)}
        if genome.quant_type in ("q4_0", "iq4_xs", "q6_K", "mxfp4", "iq4_nl"):
            spec_dict[12] = 0
        wg_denoms = (genome.bm, genome.bn, 1)
    else:
        spec_dict = {0: int(genome.block_size), 1: int(genome.num_rows), 2: int(genome.num_cols)}
        sg = (genome.block_size // max(1, genome.warp_size)) if genome.reduction == "subgroup_no_shmem" else 1
        wg_denoms = (genome.num_rows * sg, 1, 1)
    spec_dict.update({int(sid): int(val) for sid, val in overrides.items()})
    return sorted(spec_dict.items()), wg_denoms

def _spec_constants_for_genome(genome: KernelGenome, profile: DeviceProfile) -> Tuple[List[int], Tuple[int, int, int]]:
    spec_pairs, wg_denoms = _spec_constant_map_for_genome(genome, profile)
    if not spec_pairs:
        return [], wg_denoms
    spec_dict = dict(spec_pairs)
    dense = [0] * (max(spec_dict) + 1)
    if genome.op == "mul_mmq" and 3 not in spec_dict and len(dense) > 3:
        dense[3] = int(genome.bk)
    for sid, val in spec_pairs:
        dense[sid] = int(val)
    return dense, wg_denoms

def executable_signature(genome: KernelGenome, profile: Optional[DeviceProfile] = None, *, env_overrides: Sequence[Tuple[str, str]] = (), include_dir: Path = SHADERS_DIR) -> str:
    prof = resolve_device_profile(genome.device_profile, profile=profile)
    glsl_src, defines, target_env, default_opt = emit_glsl_source(genome, prof, include_dir=include_dir)
    spec_pairs, wg_denoms = _spec_constant_map_for_genome(genome, prof)
    payload = {
        "op": genome.op, "quant_type": genome.quant_type, "b_type": mul_mm_b_type(genome, prof),
        "target_env": target_env, "default_opt": bool(default_opt), "defines": sorted(defines),
        "spec_constant_map": [[sid, val] for sid, val in spec_pairs], "wg_denoms": list(wg_denoms),
        "workgroup_size": [int(genome.block_size), 1, 1], "env_overrides": [list(p) for p in sorted(env_overrides)],
        "glsl_sha256": hashlib.sha256(glsl_src.encode("utf-8")).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]

def inspect_spirv_static(spv_path: Path, *, spirv_dis_bin: Optional[str] = None) -> Optional[SpirvStaticStats]:
    dis_bin = spirv_dis_bin or find_spirv_dis()
    if not spv_path.is_file() or not dis_bin:
        return None
    spv_bytes = spv_path.stat().st_size
    res = subprocess.run([dis_bin, "--no-header", str(spv_path)], text=True, capture_output=True)
    if res.returncode != 0:
        return None
    ssa = loads = stores = fma = cm = bars = brs = shvars = 0
    type_sizes, const_ints, ptr_pointee = {}, {}, {}
    array_info, shmem_pts = [], []
    for ln in res.stdout.splitlines():
        if not (s := ln.strip()):
            continue
        ssa += s.startswith("%") and " = " in s
        loads += "OpLoad" in s
        stores += "OpStore" in s
        fma += any(t in s for t in ("OpFma", "OpSDot", "OpUDot", "OpSUDot", "OpFMul", "OpFAdd"))
        cm += "CooperativeMatrix" in s
        bars += "OpControlBarrier" in s
        brs += ("OpBranchConditional" in s or "OpLoopMerge" in s)
        if m := re.match(r"^(%\S+)\s*=\s*OpType(?:Int|Float)\s+(\d+)", s):
            type_sizes[m.group(1)] = max(1, int(m.group(2)) // 8)
        elif m := re.match(r"^(%\S+)\s*=\s*OpType(?:Vector|Matrix)\s+(%\S+)\s+(\d+)", s):
            type_sizes[m.group(1)] = type_sizes.get(m.group(2), 4) * int(m.group(3))
        elif m := re.match(r"^(%\S+)\s*=\s*OpConstant\s+%\S+\s+(\d+)", s):
            const_ints[m.group(1)] = int(m.group(2))
        elif m := re.match(r"^(%\S+)\s*=\s*OpTypeArray\s+(%\S+)\s+(%\S+)", s):
            array_info.append((m.group(1), m.group(2), m.group(3)))
        elif m := re.match(r"^(%\S+)\s*=\s*OpTypePointer\s+Workgroup\s+(%\S+)", s):
            ptr_pointee[m.group(1)] = m.group(2)
        elif m := re.match(r"^%\S+\s*=\s*OpVariable\s+(%\S+)\s+Workgroup\b", s):
            shvars += 1
            shmem_pts.append(m.group(1))
    for aid, ety, lid in array_info:
        if ety in type_sizes and lid in const_ints:
            type_sizes[aid] = type_sizes[ety] * const_ints[lid]
    est_vgprs = max(24, min(255, int(16 + 0.14 * ssa + 2.5 * cm)))
    return SpirvStaticStats(spv_bytes // 4, spv_bytes, ssa, loads, stores, fma, cm, bars, brs, shvars, sum(type_sizes.get(ptr_pointee.get(pt, ""), 0) for pt in shmem_pts), est_vgprs, max(0, est_vgprs - 168))

def _spv_sidecar_path(spv_path: Path) -> Path:
    return spv_path.with_name(spv_path.name + ".sha256")

def _unlink_cached_spv(spv_path: Path, sidecar_path: Path) -> None:
    prefix = f"{spv_path}|"
    for k in [k for k in _SPIRV_VAL_CACHE if k == str(spv_path) or k.startswith(prefix)]:
        _SPIRV_VAL_CACHE.pop(k, None)
    _safe_unlink(spv_path)
    _safe_unlink(sidecar_path)

def _write_spv_sidecar(sidecar_path: Path, *, spv_sha256: str, comp_sha256: str, key_sha256: str, tag: str, target_env: str) -> None:
    payload = {"comp_sha256": comp_sha256, "key_sha256": key_sha256, "spv_sha256": spv_sha256, "tag": tag, "target_env": target_env}
    tmp_path = sidecar_path.with_name(f".{sidecar_path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, sidecar_path)
    except Exception:
        _safe_unlink(tmp_path)
        raise

def _verify_spv_sidecar(sidecar_path: Path, *, actual_spv_sha: str, expected_comp_sha: str, expected_key_sha: str, expected_tag: str, expected_target_env: str) -> Optional[str]:
    if not sidecar_path.is_file():
        return "missing .spv.sha256 sidecar"
    try:
        meta = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return f"unreadable or malformed .spv.sha256 sidecar: {exc}"
    if not isinstance(meta, dict):
        return "malformed .spv.sha256 sidecar (expected JSON object)"
    s_sha = meta.get("spv_sha256")
    if not isinstance(s_sha, str) or not _SHA256_HEX_RE.match(s_sha):
        return "malformed spv_sha256 in .spv.sha256 sidecar"
    checks = ((s_sha != actual_spv_sha, "spv_sha256"), (meta.get("comp_sha256") != expected_comp_sha, "comp_sha256"), (meta.get("key_sha256") != expected_key_sha or meta.get("tag") != expected_tag, "cache key"), (meta.get("target_env") != expected_target_env, "target_env"))
    return next((f"{lbl} mismatch vs .spv.sha256 sidecar" for bad, lbl in checks if bad), None)

def emit_glsl_source(genome: KernelGenome, profile: Optional[DeviceProfile] = None, *, include_dir: Path = SHADERS_DIR) -> Tuple[str, List[str], str, bool]:
    if genome.row_interleave_stride > 1 and genome.op != "mul_mat_vecq":
        raise ValueError(f"row_interleave_stride={genome.row_interleave_stride} is only supported for op='mul_mat_vecq', got op={genome.op!r}")
    prof = resolve_device_profile(genome.device_profile, profile=profile)
    if genome.op in ("mul_mm_cm1", "mul_mm_scalar"):
        return _emit_evolved_mul_mm_glsl(genome, prof, include_dir=include_dir), _build_mul_mm_defines(genome, prof)[0], "vulkan1.2", (genome.op != "mul_mm_cm1")
    if genome.op == "mul_mmq":
        fp = prof.fp16_support
        defs = [f"DATA_A_{genome.quant_type.upper()}=1", "D_TYPE=float", "ACC_TYPE=float", "ACC_TYPEV4=vec4", "B_TYPE=block_q8_1_x4", f"FLOAT_TYPE={'float16_t' if fp else 'float'}", f"FLOAT_TYPEV2={'f16vec2' if fp else 'vec2'}", f"FLOAT_TYPE_VEC2={'f16vec2' if fp else 'vec2'}", f"FLOAT16={1 if fp else 0}"]
        return (include_dir / "mul_mmq.comp").read_text(encoding="utf-8"), defs, "vulkan1.2", True
    if genome.op == "mul_mat_vecq":
        return _emit_evolved_mmvq_glsl(genome, include_dir=include_dir), _build_mmvq_defines(genome), "vulkan1.2", True
    shader_name = f"mul_mat_vec_{genome.quant_type.lower()}.comp"
    if not (include_dir / shader_name).is_file():
        shader_name = "mul_mat_vec.comp"
    use_f16_b = mul_mm_b_type(genome, prof) == "f16"
    if use_f16_b and not prof.fp16_support:
        raise ValueError(f"mul_mat_vec_fp b_type='f16' requires profile.fp16_support on {prof.name}")
    defs = [
        f"DATA_A_{genome.quant_type.upper()}=1", "FLOAT_TYPE=float", "FLOAT_TYPEV2=vec2",
        f"B_TYPE={'float16_t' if use_f16_b else 'float'}", f"B_TYPEV2={'f16vec2' if use_f16_b else 'vec2'}", f"B_TYPEV4={'f16vec4' if use_f16_b else 'vec4'}", "D_TYPE=float",
        *(["FLOAT16=1"] if use_f16_b else []), *(["F16_VEC8=1"] if (genome.quant_type.lower() == "f16" and genome.use_hoist == 1) else []), *_reduction_defs(genome.reduction),
    ]
    return (include_dir / shader_name).read_text(encoding="utf-8"), defs, "vulkan1.2", True

def _compile_glsl_to_spv(compiler_bin: str, glsl_path: Path, out_spv_path: Path, *, include_dir: Path, target_env: str, defines: List[str], glslc_opt: bool) -> subprocess.CompletedProcess[str]:
    dflags = [f"-D{d}" for d in defines]
    cmd = (
        [compiler_bin, "-V", "-S", "comp", "--target-env", target_env, f"-I{include_dir}", *dflags, "-o", str(out_spv_path), str(glsl_path)]
        if Path(compiler_bin).name.lower().startswith("glslangvalidator")
        else [compiler_bin, "-fshader-stage=compute", f"--target-env={target_env}", "-I", str(include_dir), *(["-O"] if glslc_opt else []), *dflags, str(glsl_path), "-o", str(out_spv_path)]
    )
    return subprocess.run(cmd, text=True, capture_output=True)

def emit_and_compile(
    genome: KernelGenome, profile: Optional[DeviceProfile] = None, use_glslc_opt: Optional[bool] = None,
    out_dir: Optional[Path] = None, with_stats: bool = True, include_dir: Path = SHADERS_DIR,
) -> EmittedShader:
    prof = resolve_device_profile(genome.device_profile, profile=profile)
    work_dir = out_dir or BUILD_CACHE_DIR
    work_dir.mkdir(parents=True, exist_ok=True)
    glsl_src, defines, target_env, default_opt = emit_glsl_source(genome, prof, include_dir=include_dir)
    glslc_opt = default_opt if use_glslc_opt is None else use_glslc_opt
    compiler_bin = find_glslc()
    spirv_val_bin, spirv_dis_bin = find_spirv_val(compiler_bin), find_spirv_dis(compiler_bin)
    inc_sha = compute_transitive_includes_sha256(glsl_src, include_dir=include_dir)
    comp_fp = compiler_version_fingerprint(compiler_bin) if compiler_bin else "no_compiler"
    val_fp = compiler_version_fingerprint(spirv_val_bin) if spirv_val_bin else "no_spirv_val"
    spec_pairs, wg_denoms = _spec_constant_map_for_genome(genome, prof)
    spec_consts, _ = _spec_constants_for_genome(genome, prof)
    spec_map_tuple = tuple(spec_pairs)
    key_sha = hashlib.sha256(f"{glsl_src}|inc={inc_sha}|{','.join(defines)}|{target_env}|opt={int(glslc_opt)}|bt={mul_mm_b_type(genome, prof)}|comp={comp_fp}|val={val_fp}".encode("utf-8")).hexdigest()
    comp_sha, tag = hashlib.sha256(glsl_src.encode("utf-8")).hexdigest(), key_sha[:16]
    glsl_path, spv_path = work_dir / f"{genome.op}_{genome.quant_type}_{tag}.comp", work_dir / f"{genome.op}_{genome.quant_type}_{tag}.spv"
    spv_sidecar_path = _spv_sidecar_path(spv_path)
    cache_key = f"{spv_path}|{with_stats}|{compiler_bin}|{spirv_val_bin}|{comp_fp}|{val_fp}|{inc_sha}"
    no_comp = "No glslc or glslangValidator binary found (set SANDRUNE_GLSLC or PATH)"
    no_val = "No spirv-val binary found (fail-closed: set SANDRUNE_SPIRV_VAL or PATH)"

    def _result(valid: bool, msg: str, stats: Optional[SpirvStaticStats] = None, sha: str = "", smap: Tuple[Tuple[int, int], ...] = ()) -> EmittedShader:
        return EmittedShader(genome.genome_id(), spv_path, glsl_path, spec_consts, (genome.block_size, 1, 1), wg_denoms, target_env, glslc_opt, valid, msg, stats, sha, smap)

    def _corrupt(reason: str) -> EmittedShader:
        _unlink_cached_spv(spv_path, spv_sidecar_path)
        return _result(False, f"ERR_CORRUPT_CACHED_SPIRV: {reason}")

    def _run_val(path: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run([spirv_val_bin, "--target-env", target_env, str(path)], text=True, capture_output=True)

    if spv_path.is_file():
        try:
            raw_spv = spv_path.read_bytes()
        except OSError as exc:
            return _corrupt(f"failed reading cached SPIR-V {spv_path.name}: {exc}")
        if not is_valid_spirv_bytes(raw_spv):
            return _corrupt(f"invalid or truncated cached SPIR-V at {spv_path.name}")
        actual_sha = hashlib.sha256(raw_spv).hexdigest()
        if not spirv_val_bin:
            return _result(False, no_val)
        cached_entry = _SPIRV_VAL_CACHE.get(cache_key)
        if cached_entry is not None:
            valid, msg, cached_stats, cached_sha = cached_entry
            if not valid or not cached_sha or actual_sha != cached_sha:
                return _corrupt(f"cached SPIR-V integrity failure for {spv_path.name} (sha_match={bool(cached_sha and actual_sha == cached_sha)}, prev_valid={valid}: {msg})")
        else:
            if (val := _run_val(spv_path)).returncode != 0:
                return _corrupt(f"cached SPIR-V failed spirv-val: {val.stderr.strip()}")
            cached_stats = None
        if (serr := _verify_spv_sidecar(spv_sidecar_path, actual_spv_sha=actual_sha, expected_comp_sha=comp_sha, expected_key_sha=key_sha, expected_tag=tag, expected_target_env=target_env)) is not None:
            return _corrupt(f"{serr} for {spv_path.name}")
        if cached_entry is None:
            if not compiler_bin:
                return _result(False, no_comp)
            with tempfile.TemporaryDirectory(dir=work_dir, prefix=f".{spv_path.stem}.verify.") as vtd:
                vglsl, vspv = Path(vtd) / glsl_path.name, Path(vtd) / spv_path.name
                vglsl.write_text(glsl_src, encoding="utf-8")
                comp = _compile_glsl_to_spv(compiler_bin, vglsl, vspv, include_dir=include_dir, target_env=target_env, defines=defines, glslc_opt=glslc_opt)
                if comp.returncode != 0 or not vspv.is_file():
                    return _result(False, f"glslc failed ({comp.returncode}): {comp.stderr.strip() or comp.stdout.strip()}")
                if hashlib.sha256(vspv.read_bytes()).hexdigest() != actual_sha:
                    return _corrupt("cached SPIR-V diverges from source compile")
            cached_stats = inspect_spirv_static(spv_path, spirv_dis_bin=spirv_dis_bin) if with_stats else None
            _SPIRV_VAL_CACHE[cache_key] = (True, "ok", cached_stats, actual_sha)
        return _result(True, "ok", cached_stats, actual_sha, spec_map_tuple)

    glsl_path.write_text(glsl_src, encoding="utf-8")
    if not compiler_bin or not spirv_val_bin:
        return _result(False, no_comp if not compiler_bin else no_val)
    tmp_spv = spv_path.with_name(f".{spv_path.stem}.tmp.{os.getpid()}.spv")
    _safe_unlink(tmp_spv)
    comp = _compile_glsl_to_spv(compiler_bin, glsl_path, tmp_spv, include_dir=include_dir, target_env=target_env, defines=defines, glslc_opt=glslc_opt)
    if comp.returncode != 0 or not tmp_spv.is_file():
        _safe_unlink(tmp_spv)
        return _result(False, f"glslc failed ({comp.returncode}): {comp.stderr.strip() or comp.stdout.strip()}")
    raw_bytes = tmp_spv.read_bytes()
    if not is_valid_spirv_bytes(raw_bytes):
        _safe_unlink(tmp_spv)
        return _result(False, "Invalid SPIR-V header or truncated binary")
    spv_sha = hashlib.sha256(raw_bytes).hexdigest()
    if (val := _run_val(tmp_spv)).returncode != 0:
        _safe_unlink(tmp_spv)
        msg = f"spirv-val failed: {val.stderr.strip()}"
        _SPIRV_VAL_CACHE[cache_key] = (False, msg, None, spv_sha)
        return _result(False, msg)
    os.replace(tmp_spv, spv_path)
    _write_spv_sidecar(spv_sidecar_path, spv_sha256=spv_sha, comp_sha256=comp_sha, key_sha256=key_sha, tag=tag, target_env=target_env)
    stats = inspect_spirv_static(spv_path, spirv_dis_bin=spirv_dis_bin) if with_stats else None
    _SPIRV_VAL_CACHE[cache_key] = (True, "ok", stats, spv_sha)
    return _result(True, "ok", stats, spv_sha, spec_map_tuple)
