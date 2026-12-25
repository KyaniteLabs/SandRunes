"""Real shader compilation & validation harness for Sandrune Vulkan shaders."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .spv_parser import SpvModule, parse_spirv_bytes

def default_cache_dir() -> Path:
    return Path(os.environ.get("TMPDIR", "/tmp")) / "sandrune-verify-spirv-cache"

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SHADER_DIR = REPO_ROOT / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders"

PC_DEQUANT = ("M", "K", "stride_a", "stride_b", "nel")
PC_MUL_MAT_VEC = ("ncols", "stride_a", "stride_b", "stride_d", "batch_stride_a", "batch_stride_b", "batch_stride_d", "fusion_flags", "base_work_group_y", "ne02", "ne12", "broadcast2", "broadcast3")
PC_MUL_MAT_VEC_ID = ("ncols", "stride_a", "stride_b", "stride_d", "batch_stride_a", "batch_stride_b", "batch_stride_d", "fusion_flags", "nei0", "ne11", "expert_i1", "nbi1", "ids_offset")
PC_MUL_MM_Q1_0_PC = ("M", "N", "K", "stride_d", "batch_stride_a", "batch_stride_b", "batch_stride_d", "ne02", "ne12", "broadcast2", "broadcast3", "pad0")
PC_QUANTIZE_Q1_0_PLANES = ("ne", "n_blocks")
PC_MUL_MM = ("M", "N", "K", "stride_a", "stride_b", "stride_d", "batch_stride_a", "batch_stride_b", "batch_stride_d", "base_work_group_z", "num_batches", "k_split", "ne02", "ne12", "broadcast2", "broadcast3", "padded_N", "k_units_per_tile", "work_units_per_group", "groups_with_extra_unit", "k_units_mp", "blocks_m_mp", "blocks_n_mp", "ne12_mp", "broadcast2_mp", "broadcast3_mp", "div_Ls0", "div_Ls1")
PC_MUL_MM_ID = ("M", "N", "K", "stride_a", "stride_b", "stride_d", "batch_stride_a", "batch_stride_b", "batch_stride_d", "nei0", "nei1", "nbi1", "ne11", "n_experts", "row_ids_offset")

@dataclass(frozen=True)
class ShaderSpec:
    name: str
    source: str
    defines: dict[str, str] = field(default_factory=dict)
    target_env: str = "vulkan1.2"
    optimize: bool = True
    pc_fields: tuple[str, ...] = ()

def _mmv_defs(quant_define: str, b_f16: bool = False, subgroup_mode: str = "no_shmem") -> dict[str, str]:
    d: dict[str, str] = {
        "FLOAT_TYPE": "float", "FLOAT_TYPEV2": "vec2", quant_define: "1",
        "B_TYPE": "float16_t" if b_f16 else "float", "B_TYPEV2": "f16vec2" if b_f16 else "vec2",
        "B_TYPEV4": "f16vec4" if b_f16 else "vec4", "D_TYPE": "float",
    }
    if subgroup_mode == "no_shmem":
        d["USE_SUBGROUP_ADD_NO_SHMEM"] = "1"
    elif subgroup_mode == "subgroup":
        d["USE_SUBGROUP_ADD"] = "1"
    return d

def _mm_cm1_f16acc_defs(extra: dict[str, str]) -> dict[str, str]:
    return {
        "FLOAT16": "1", "ACC_TYPE": "float16_t", "ACC_TYPEV2": "f16vec2", "ACC_TYPE_VEC4": "f16vec4",
        "ACC_TYPE_MAX": "float16_t(65504.0)", "ACC_F16": "1", "COOPMAT": "1",
        "FLOAT_TYPE": "float16_t", "FLOAT_TYPEV2": "f16vec2", "FLOAT_TYPEV4": "f16vec4", "FLOAT_TYPEV8": "f16mat2x4",
        "LOAD_VEC_B": "8", "B_TYPE": "f16mat2x4", "B_TYPE_SCALAR": "float16_t", "B_TYPEV4": "f16vec4",
        "D_TYPE": "float", **extra,
    }

def _dequant_defs(quant_define: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    return {"FLOAT_TYPE": "float", "FLOAT_TYPEV2": "vec2", quant_define: "1", "D_TYPE": "float16_t", **(extra or {})}

# vulkan-shaders-gen.cpp:367 disables -O for coopmat shaders.
_MMV_ROWS = (
    ("mul_mat_vec_q8_0_f32_sg", "mul_mat_vec.comp", "DATA_A_Q8_0", False, "no_shmem"),
    ("mul_mat_vec_q8_0_f16_sg", "mul_mat_vec.comp", "DATA_A_Q8_0", True, "no_shmem"),
    ("mul_mat_vec_q8_0_f32_shmem", "mul_mat_vec.comp", "DATA_A_Q8_0", False, "shmem"),
    ("mul_mat_vec_q4_k_f32_sg", "mul_mat_vec_q4_k.comp", "DATA_A_Q4_K", False, "no_shmem"),
    ("mul_mat_vec_q4_k_f16_sg", "mul_mat_vec_q4_k.comp", "DATA_A_Q4_K", True, "no_shmem"),
    ("mul_mat_vec_q4_k_f32_shmem", "mul_mat_vec_q4_k.comp", "DATA_A_Q4_K", False, "shmem"),
    ("mul_mat_vec_iq4_xs_f32_sg", "mul_mat_vec_iq4_xs.comp", "DATA_A_IQ4_XS", False, "no_shmem"),
    ("mul_mat_vec_iq4_xs_f16_sg", "mul_mat_vec_iq4_xs.comp", "DATA_A_IQ4_XS", True, "no_shmem"),
    ("mul_mat_vec_q1_0_pc_sg", "mul_mat_vec_q1_0_pc.comp", "DATA_A_Q1_0", False, "no_shmem"),
    ("mul_mat_vec_q1_0_sg", "mul_mat_vec_q1_0.comp", "DATA_A_Q1_0", False, "no_shmem"),
    ("mul_mat_vec_q2_k_f32_sg", "mul_mat_vec_q2_k.comp", "DATA_A_Q2_K", False, "no_shmem"),
    ("mul_mat_vec_q3_k_f32_sg", "mul_mat_vec_q3_k.comp", "DATA_A_Q3_K", False, "no_shmem"),
    ("mul_mat_vec_q5_k_f32_sg", "mul_mat_vec_q5_k.comp", "DATA_A_Q5_K", False, "no_shmem"),
    ("mul_mat_vec_q6_k_f32_sg", "mul_mat_vec_q6_k.comp", "DATA_A_Q6_K", False, "no_shmem"),
)
_EXTRA_ROWS = (
    ("mul_mm_q1_0_pc", "mul_mm_q1_0_pc.comp", {"DATA_A_Q1_0": "1"}, True, PC_MUL_MM_Q1_0_PC),
    ("quantize_q1_0_planes", "quantize_q1_0_planes.comp", {}, True, PC_QUANTIZE_Q1_0_PLANES),
    ("mul_mm_quant_f16_cm1_f16acc", "mul_mm.comp", _mm_cm1_f16acc_defs({"MULMAT_QUANT": "1"}), False, PC_MUL_MM),
    ("mul_mm_id_quant_f16_cm1_f16acc", "mul_mm.comp", _mm_cm1_f16acc_defs({"MUL_MAT_ID": "1", "MUL_MAT_ID_USE_SUBGROUPS": "1", "MULMAT_QUANT": "1"}), False, PC_MUL_MM_ID),
    ("mul_mm_iq4_xs_f16_cm1_f16acc", "mul_mm.comp", _mm_cm1_f16acc_defs({"DATA_A_IQ4_XS": "1", "LOAD_VEC_A": "8"}), False, PC_MUL_MM),
    ("dequant_q8_0", "dequant_q8_0.comp", _dequant_defs("DATA_A_Q8_0"), True, PC_DEQUANT),
    ("dequant_q4_k", "dequant_q4_k.comp", _dequant_defs("DATA_A_Q4_K"), True, PC_DEQUANT),
    ("dequant_iq4_xs", "dequant_iq4_xs.comp", _dequant_defs("DATA_A_IQ4_XS"), True, PC_DEQUANT),
    ("dequant_q1_0", "dequant_q1_0.comp", _dequant_defs("DATA_A_Q1_0"), True, PC_DEQUANT),
    ("dequant_q1_0_sb8", "dequant_q1_0.comp", _dequant_defs("DATA_A_Q1_0", {"Q1_0_SB8": "1"}), True, PC_DEQUANT),
)
SANDRUNE_SHADERS: dict[str, ShaderSpec] = {
    **{n: ShaderSpec(n, src, _mmv_defs(q, bf16, sg), pc_fields=PC_MUL_MAT_VEC) for n, src, q, bf16, sg in _MMV_ROWS},
    **{n: ShaderSpec(n, src, defs, optimize=opt, pc_fields=pc) for n, src, defs, opt, pc in _EXTRA_ROWS},
}

@dataclass
class CompiledShader:
    spec: ShaderSpec
    spv_bytes: bytes
    spv_path: Path | None = None
    validated: bool = True
    cached: bool = False
    _module: SpvModule | None = field(default=None, repr=False)

    @property
    def module(self) -> SpvModule:
        if self._module is None:
            self._module = parse_spirv_bytes(self.spv_bytes)
        return self._module

def _find_tool(name: str) -> str:
    if (found := shutil.which(name)):
        return found
    usr_bin = f"/usr/bin/{name}"
    if os.path.isfile(usr_bin) and os.access(usr_bin, os.X_OK):
        return usr_bin
    raise FileNotFoundError(f"Required SPIR-V tool {name!r} not found on PATH or /usr/bin")

def _compute_include_tree_hash(shader_dir: Path, source_path: Path) -> str:
    h = hashlib.sha256(source_path.read_bytes())
    for p in sorted(shader_dir.glob("*.glsl")):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()[:20]

def _run_glslc_and_val(src_path: Path, include_dir: Path | None, out_spv: Path, defines: dict[str, str], target_env: str, optimize: bool) -> bytes:
    glslc, spirv_val = _find_tool("glslc"), _find_tool("spirv-val")
    cmd = [glslc, "-fshader-stage=compute", f"--target-env={target_env}"]
    if include_dir is not None:
        cmd.extend(["-I", str(include_dir)])
    if optimize:
        cmd.append("-O")
    cmd.extend(f"-D{k}={v}" for k, v in sorted(defines.items()))
    cmd.extend([str(src_path), "-o", str(out_spv)])
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"glslc failed ({' '.join(cmd)}):\n{res.stderr.strip()}")
    val = subprocess.run([spirv_val, "--target-env", target_env, str(out_spv)], capture_output=True, text=True)
    if val.returncode != 0:
        raise RuntimeError(f"spirv-val failed for {src_path.name}:\n{val.stderr.strip()}")
    return out_spv.read_bytes()

def compile_shader(spec: ShaderSpec, shader_dir: Path = DEFAULT_SHADER_DIR, cache_dir: Path | None = None, use_cache: bool = True) -> CompiledShader:
    cache_dir = default_cache_dir() if cache_dir is None else cache_dir
    src_path = shader_dir / spec.source
    if not src_path.is_file():
        raise FileNotFoundError(f"Shader source not found: {src_path}")
    key_hash = hashlib.sha256(json.dumps({"name": spec.name, "source": spec.source, "defines": sorted(spec.defines.items()), "target_env": spec.target_env, "optimize": spec.optimize, "tree": _compute_include_tree_hash(shader_dir, src_path)}).encode("utf-8")).hexdigest()[:20]
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_spv = cache_dir / f"{spec.name}-{key_hash}.spv"
        if cached_spv.is_file():
            return CompiledShader(spec, cached_spv.read_bytes(), cached_spv, True, True)
        tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{spec.name}-{key_hash}.", suffix=".tmp.spv", dir=str(cache_dir))
        os.close(tmp_fd)
        tmp_spv = Path(tmp_name)
        try:
            data = _run_glslc_and_val(src_path, shader_dir, tmp_spv, spec.defines, spec.target_env, spec.optimize)
            try:
                with tmp_spv.open("rb") as fh:
                    os.fsync(fh.fileno())
            except OSError:  # best-effort fsync; unsupported on some virtual/tmpfs mounts
                pass
            os.replace(tmp_spv, cached_spv)
        finally:
            tmp_spv.unlink(missing_ok=True)
        return CompiledShader(spec, data, cached_spv, True, False)
    with tempfile.TemporaryDirectory() as td:
        return CompiledShader(spec, _run_glslc_and_val(src_path, shader_dir, Path(td) / f"{spec.name}.spv", spec.defines, spec.target_env, spec.optimize), None, True, False)

def compile_glsl_source(source_text: str, name: str = "inline_shader", defines: dict[str, str] | None = None, include_dir: Path | None = DEFAULT_SHADER_DIR, target_env: str = "vulkan1.2", optimize: bool = True) -> CompiledShader:
    defines = defines or {}
    spec = ShaderSpec(name, f"{name}.comp", defines, target_env, optimize)
    with tempfile.TemporaryDirectory() as td:
        src_path, out_spv = Path(td) / f"{name}.comp", Path(td) / f"{name}.spv"
        src_path.write_text(source_text, encoding="utf-8")
        return CompiledShader(spec, _run_glslc_and_val(src_path, include_dir, out_spv, defines, target_env, optimize), None, True, False)

def compile_shaders(names: list[str] | None = None, shader_dir: Path = DEFAULT_SHADER_DIR, cache_dir: Path | None = None, workers: int = 4, use_cache: bool = True) -> dict[str, CompiledShader]:
    cache_dir = default_cache_dir() if cache_dir is None else cache_dir
    specs = [SANDRUNE_SHADERS[n] for n in (list(SANDRUNE_SHADERS) if names is None else names)]
    with ThreadPoolExecutor(max_workers=max(1, min(4, workers))) as pool:
        futs = {spec.name: pool.submit(compile_shader, spec, shader_dir, cache_dir, use_cache) for spec in specs}
        return {name: fut.result() for name, fut in futs.items()}

def disassemble_spv(spv_bytes: bytes) -> str:
    res = subprocess.run([_find_tool("spirv-dis"), "--no-color", "-"], input=spv_bytes, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"spirv-dis failed:\n{res.stderr.decode('utf-8', errors='replace')}")
    return res.stdout.decode("utf-8", errors="replace")
