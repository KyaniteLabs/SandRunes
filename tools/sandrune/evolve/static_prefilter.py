"""Multi-stage fast static pre-filter (invariants, TG-SRAM, bank conflicts, coalescing, SPIR-V, roofline)."""
from __future__ import annotations

import math, random, struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .device_profiles import DeviceProfile, OccupancyEstimate, compute_occupancy
from .gf2_layout import (
    BankConflictReport, CoalescingReport, CuTeSwizzle, GeneralShearGF2, WarpLanePermGF2,
    simulate_coalesced_uvec4, simulate_shmem_bank_conflicts, swizzle_is_active, verify_layout_bijection_and_bounds,
)
from .glsl_emitter import EmittedShader, emit_and_compile
from .kernel_space import (
    QUANT_SPECS, SPEC_ID_AGX_BK32_PINGPONG, SPEC_ID_AGX_PREFETCH_B, SPEC_ID_MM_WIDE_P16,
    SPEC_ID_STREAM_K, SPEC_ID_SUPERBLOCK_LAYOUT, KernelGenome, is_falsified_on_device,
)

_MMQ_BLOCK_A_BYTES = {"q4_0": 20, "q4_1": 20, "q5_0": 24, "q5_1": 24, "q8_0": 36, "q2_K": 16, "q3_K": 24, "q4_K": 24, "q5_K": 40, "q6_K": 40, "iq4_xs": 36, "mxfp4": 36}
_MMQ_QSUM_QUANTS = frozenset({"q8_0", "mxfp4", "iq4_nl", "iq4_xs", "iq3_s", "q3_K", "q6_K"})
_LUT_QUANTS = frozenset({"iq4_nl", "iq4_xs", "mxfp4"})

@dataclass(frozen=True)
class PrefilterVerdict:
    passed: bool
    stage_failed: str
    reason: str
    shmem_bytes: int
    est_vgprs: int
    est_spills: int
    occupancy: OccupancyEstimate
    bank_report_a: Optional[BankConflictReport]
    bank_report_b: Optional[BankConflictReport]
    coalesce_report: Optional[CoalescingReport]
    emitted: Optional[EmittedShader]
    static_score: float
    surrogate_score: Optional[float] = None

class SpirvStaticFeatureExtractor:
    """Pure-Python binary SPIR-V IR + genome feature extractor for surrogate ranking."""
    SPIRV_MAGIC = 0x07230203
    OP_EXT_INST_IMPORT, OP_EXT_INST, OP_CONSTANT = 11, 12, 43
    OP_LOAD, OP_STORE, OP_FADD, OP_FMUL = 61, 62, 129, 133
    OP_CONTROL_BARRIER, OP_PHI = 224, 245
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SWITCH = 249, 250, 251
    OP_SDOT, OP_UDOT, OP_SUDOT, GLSL_STD_450_FMA = 4450, 4451, 4452, 50
    _IR_KEYS = ("spv_words", "op_fmul", "op_fadd", "op_fma", "op_dot", "op_load", "op_store", "op_barrier", "op_branch", "op_phi", "op_constant")
    _GENOME_KEYS = ("block_size", "warp_size", "bm", "bn", "bk", "num_rows", "num_cols", "k_unroll", "row_interleave_stride", "shmem_pad")
    _OPCODE_MAP = {
        OP_FMUL: "op_fmul", OP_FADD: "op_fadd", OP_SDOT: "op_dot", OP_UDOT: "op_dot", OP_SUDOT: "op_dot",
        OP_LOAD: "op_load", OP_STORE: "op_store", OP_CONTROL_BARRIER: "op_barrier",
        OP_BRANCH: "op_branch", OP_BRANCH_CONDITIONAL: "op_branch", OP_SWITCH: "op_branch", OP_PHI: "op_phi", OP_CONSTANT: "op_constant",
    }
    FEATURE_NAMES: Tuple[str, ...] = _IR_KEYS + _GENOME_KEYS + ("arith_to_mem_ratio",)

    @classmethod
    def parse_spirv_word_counts(cls, spv_bytes: bytes) -> Dict[str, int]:
        if len(spv_bytes) < 20 or (len(spv_bytes) % 4) != 0:
            raise ValueError("Invalid SPIR-V binary length")
        wc_tot = len(spv_bytes) // 4
        words = struct.unpack(f"<{wc_tot}I", spv_bytes)
        if words[0] != cls.SPIRV_MAGIC:
            raise ValueError(f"Invalid SPIR-V magic: 0x{words[0]:08x}")
        counts = {k: 0 for k in cls._IR_KEYS}
        counts["spv_words"] = wc_tot
        glsl_ids: set[int] = set()
        idx = 5
        while idx < wc_tot:
            opcode, wc = words[idx] & 0xFFFF, words[idx] >> 16
            if wc < 1 or idx + wc > wc_tot:
                raise ValueError(f"Malformed SPIR-V instruction at word {idx}: wc={wc}")
            if opcode == cls.OP_EXT_INST_IMPORT and wc >= 3:
                if struct.pack(f"<{wc - 2}I", *words[idx + 2 : idx + wc]).split(b"\x00", 1)[0].decode("ascii", errors="ignore") == "GLSL.std.450":
                    glsl_ids.add(words[idx + 1])
            elif opcode == cls.OP_EXT_INST and wc >= 5:
                if words[idx + 3] in glsl_ids and words[idx + 4] == cls.GLSL_STD_450_FMA:
                    counts["op_fma"] += 1
            elif opcode in cls._OPCODE_MAP:
                counts[cls._OPCODE_MAP[opcode]] += 1
            idx += wc
        return counts

    @classmethod
    def extract_dict(cls, *, spv_bytes: Optional[bytes] = None, spv_path: Optional[Path] = None, genome: Optional[KernelGenome] = None) -> Dict[str, float]:
        if spv_bytes is None and spv_path is not None:
            spv_bytes = Path(spv_path).read_bytes()
        ir = cls.parse_spirv_word_counts(spv_bytes) if spv_bytes is not None else {k: 0 for k in cls._IR_KEYS}
        feats = {k: float(v) for k, v in ir.items()}
        for k in cls._GENOME_KEYS:
            feats[k] = float(getattr(genome, k, 1 if k == "row_interleave_stride" else 0)) if genome is not None else 0.0
        feats["arith_to_mem_ratio"] = (feats["op_fmul"] + feats["op_fadd"] + feats["op_fma"] + feats["op_dot"]) / max(1.0, feats["op_load"] + feats["op_store"])
        for name, val in feats.items():
            if not math.isfinite(val):
                raise ValueError(f"Non-finite extracted feature {name}: {val!r}")
        return feats

    @classmethod
    def extract_vector(cls, *, spv_bytes: Optional[bytes] = None, spv_path: Optional[Path] = None, genome: Optional[KernelGenome] = None) -> List[float]:
        d = cls.extract_dict(spv_bytes=spv_bytes, spv_path=spv_path, genome=genome)
        return [d[name] for name in cls.FEATURE_NAMES]

class OnlineRidgeSurrogate:
    """Pure-Python 5-fold CV standardized Ridge regression surrogate with fail-closed fallback."""
    DEFAULT_ALPHAS: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
    def __init__(self, alphas: Sequence[float] = DEFAULT_ALPHAS, min_observations: int = 10, n_folds: int = 5, seed: int = 42) -> None:
        if not alphas:
            raise ValueError("alphas must be non-empty")
        va = [self._require_finite_float(a, "alpha") for a in alphas]
        if any(a <= 0.0 for a in va):
            raise ValueError(f"alpha must be > 0, got {va}")
        if type(min_observations) is not int or min_observations < 2:
            raise ValueError(f"min_observations must be int >= 2, got {min_observations!r}")
        if type(n_folds) is not int or n_folds < 2:
            raise ValueError(f"n_folds must be int >= 2, got {n_folds!r}")
        self.alphas, self.min_observations, self.n_folds, self.seed = tuple(va), min_observations, n_folds, int(seed)
        self._x: List[List[float]] = []
        self._y: List[float] = []
        self._feature_dim: Optional[int] = None
        self.is_fitted, self.best_alpha, self.cv_mse, self.weights, self.bias, self.means, self.stds = False, None, None, (), 0.0, (), ()
    @staticmethod
    def _require_finite_float(val: Any, name: str) -> float:
        if type(val) not in (int, float) or not math.isfinite(float(val)):
            raise ValueError(f"{name} must be finite int or float, got {val!r}")
        return float(val)
    @property
    def observation_count(self) -> int:
        return len(self._y)
    def add_observation(self, features: Sequence[float], target: float) -> None:
        if not features:
            raise ValueError("features must be non-empty")
        vec, y_val = [self._require_finite_float(v, f"features[{i}]") for i, v in enumerate(features)], self._require_finite_float(target, "target")
        if self._feature_dim is None:
            self._feature_dim = len(vec)
        elif len(vec) != self._feature_dim:
            raise ValueError(f"Feature dimension mismatch: expected {self._feature_dim}, got {len(vec)}")
        self._x.append(vec)
        self._y.append(y_val)
    @staticmethod
    def _solve_linear_system(a_mat: List[List[float]], b_vec: List[float]) -> Optional[List[float]]:
        d = len(b_vec)
        if d == 0 or len(a_mat) != d:
            return None
        a, b = [list(r) for r in a_mat], list(b_vec)
        for col in range(d):
            piv = max(range(col, d), key=lambda r: abs(a[r][col]) if math.isfinite(a[r][col]) else -1.0)
            if not math.isfinite(a[piv][col]) or abs(a[piv][col]) <= 1e-12:
                return None
            if piv != col:
                a[col], a[piv], b[col], b[piv] = a[piv], a[col], b[piv], b[col]
            inv_p = 1.0 / a[col][col]
            if not math.isfinite(inv_p):
                return None
            for row in range(col + 1, d):
                fac = a[row][col] * inv_p
                if not math.isfinite(fac):
                    return None
                a[row][col] = 0.0
                for k_col in range(col + 1, d):
                    a[row][k_col] -= fac * a[col][k_col]
                b[row] -= fac * b[col]
        x = [0.0] * d
        for row in range(d - 1, -1, -1):
            if not math.isfinite(a[row][row]) or abs(a[row][row]) <= 1e-12:
                return None
            val = (b[row] - sum(a[row][k_col] * x[k_col] for k_col in range(row + 1, d))) / a[row][row]
            if not math.isfinite(val):
                return None
            x[row] = val
        return x
    @classmethod
    def _fit_ridge(cls, train_x: List[List[float]], train_y: List[float], alpha: float) -> Optional[Tuple[List[float], float, List[float], List[float]]]:
        n = len(train_x)
        if n == 0 or len(train_y) != n or len(train_x[0]) == 0:
            return None
        d = len(train_x[0])
        try:
            means = [sum(r[j] for r in train_x) / float(n) for j in range(d)]
            vars_ = [sum((r[j] - means[j]) ** 2 for r in train_x) / float(n) for j in range(d)]
            if not all(math.isfinite(v) for v in (*means, *vars_)):
                return None
            stds = [0.0 if v <= 1e-24 else math.sqrt(v) for v in vars_]
            z_rows = [[((r[j] - means[j]) / stds[j]) if stds[j] > 0.0 else 0.0 for j in range(d)] for r in train_x]
            y_mean = sum(train_y) / float(n)
            yc = [y - y_mean for y in train_y]
            if not (math.isfinite(y_mean) and all(math.isfinite(v) for v in yc) and all(all(math.isfinite(v) for v in r) for r in z_rows)):
                return None
            a_mat, rhs = [[0.0] * d for _ in range(d)], [0.0] * d
            for zi, yi in zip(z_rows, yc):
                for j in range(d):
                    if zi[j] != 0.0:
                        rhs[j] += zi[j] * yi
                        for k_col in range(j, d):
                            a_mat[j][k_col] += zi[j] * zi[k_col]
            for j in range(d):
                a_mat[j][j] += alpha
                for k_col in range(j):
                    a_mat[j][k_col] = a_mat[k_col][j]
                if not math.isfinite(rhs[j]) or not all(math.isfinite(v) for v in a_mat[j]):
                    return None
        except OverflowError:
            return None
        weights = cls._solve_linear_system(a_mat, rhs)
        return (weights, y_mean, means, stds) if (weights is not None and all(math.isfinite(w) for w in weights)) else None
    @staticmethod
    def _predict_raw(row: Sequence[float], weights: Sequence[float], bias: float, means: Sequence[float], stds: Sequence[float]) -> Optional[float]:
        acc = bias + sum(weights[j] * ((val - means[j]) / stds[j]) for j, val in enumerate(row) if stds[j] > 0.0)
        return acc if math.isfinite(acc) else None
    def fit(self) -> bool:
        self.is_fitted, self.best_alpha, self.cv_mse, self.weights, self.bias, self.means, self.stds = False, None, None, (), 0.0, (), ()
        n = len(self._y)
        if n < self.min_observations or self._feature_dim is None or any(len(r) != self._feature_dim or not math.isfinite(y) or not all(math.isfinite(v) for v in r) for r, y in zip(self._x, self._y)):
            return False
        indices = list(range(n))
        random.Random(self.seed).shuffle(indices)
        k_folds = min(self.n_folds, n)
        folds = [indices[f::k_folds] for f in range(k_folds)]
        best_alpha = best_mse = None
        for alpha in self.alphas:
            sq_err, cnt, failed = 0.0, 0, False
            for val_idxs in folds:
                vs = set(val_idxs)
                fitted = self._fit_ridge([self._x[i] for i in indices if i not in vs], [self._y[i] for i in indices if i not in vs], alpha)
                if fitted is None:
                    failed = True
                    break
                w, b, means, stds = fitted
                for vi in val_idxs:
                    pred = self._predict_raw(self._x[vi], w, b, means, stds)
                    if pred is None:
                        failed = True
                        break
                    diff = pred - self._y[vi]
                    sq_err, cnt = sq_err + diff * diff, cnt + 1
                if failed:
                    break
            if not failed and cnt == n and math.isfinite(sq_err / float(cnt)) and (best_mse is None or (sq_err / float(cnt)) < best_mse):
                best_mse, best_alpha = sq_err / float(cnt), alpha
        if best_alpha is None or best_mse is None:
            return False
        full = self._fit_ridge(self._x, self._y, best_alpha)
        if full is None:
            return False
        w, b, means, stds = full
        self.weights, self.bias, self.means, self.stds, self.best_alpha, self.cv_mse, self.is_fitted = tuple(w), b, tuple(means), tuple(stds), best_alpha, best_mse, True
        return True
    def predict(self, features: Sequence[float]) -> Optional[float]:
        if not self.is_fitted or self._feature_dim is None or len(features) != self._feature_dim or any(type(v) not in (int, float) or not math.isfinite(float(v)) for v in features):
            return None
        return self._predict_raw([float(v) for v in features], self.weights, self.bias, self.means, self.stds)
    def rank_score(self, features: Optional[Sequence[float]], fallback_score: float) -> float:
        pred = self.predict(features) if (features is not None and self.is_fitted) else None
        return pred if (pred is not None and math.isfinite(pred)) else fallback_score

def compute_exact_shmem_bytes(genome: KernelGenome, profile: DeviceProfile) -> int:
    """Mirror ggml_vk_matmul_shmem_support & verify_formal.py Models 1.7/1.8 to the exact byte."""
    if genome.op in ("mul_mat_vecq", "mul_mat_vec_fp"):
        return 0 if genome.reduction == "subgroup_no_shmem" else genome.num_cols * genome.num_rows * genome.block_size * 4
    spec_ov = genome.spec_overrides_dict()
    if genome.op == "mul_mmq":
        mmq_sudot = bool(spec_ov.get(11, 1 if (profile.is_intel and not profile.is_nvidia) else 0))
        b_qsum = ((genome.bn * genome.bk_step * 8) if mmq_sudot else 4) if genome.quant_type in _MMQ_QSUM_QUANTS else 0
        return genome.bm * genome.bk_step * _MMQ_BLOCK_A_BYTES.get(genome.quant_type, 36) + genome.bn * genome.bk_step * 40 + b_qsum
    type_sz = 2 if (genome.op == "mul_mm_cm1" or profile.fp16_support) else 4
    warps, pad = max(1, genome.block_size // max(1, genome.warp_size)), genome.shmem_pad
    mult = 2 if (spec_ov.get(SPEC_ID_AGX_BK32_PINGPONG, 0) != 0 and genome.op == "mul_mm_cm1" and genome.f16acc == 1 and genome.quant_type not in ("bf16", "iq4_xs", "iq4_nl", "mxfp4")) else 1
    use_alias = genome.op == "mul_mm_cm1" and genome.stage_alias_buf_a == 1 and genome.f16acc == 1 and genome.quant_type != "bf16"
    ba_base = mult * genome.bm * ((genome.bk + 2 * pad) * 2 if type_sz == 2 else (genome.bk // 2 + pad) * 8)
    ba_sz = max(ba_base, genome.tm * genome.tn * warps * 2) if use_alias else ba_base
    bb_sz = mult * genome.bk * (genome.bn + 2 * pad) * type_sz if (genome.op == "mul_mm_cm1" and genome.b_row_major == 1) else genome.bn * (genome.bk + 2 * pad) * type_sz
    stage_sz = 0 if (use_alias or genome.op != "mul_mm_cm1") else genome.tm * genome.tn * warps * (2 if genome.f16acc == 1 else 4)
    return ba_sz + bb_sz + stage_sz + (64 if genome.quant_type in _LUT_QUANTS else 0)

def _estimate_kernel_vgprs(genome: KernelGenome, profile: DeviceProfile, em: Optional[EmittedShader]) -> int:
    if genome.op == "mul_mm_cm1":
        warps = max(1, genome.block_size // max(1, genome.warp_size))
        cm_r, cm_c = genome.wm // max(1, genome.tm), genome.wn // max(1, genome.tn)
        rpa = 2 if (profile.is_agx and genome.tm == 8 and genome.tn == 8) else (4 if genome.f16acc else 8)
        la = max(1, (genome.bm * genome.bk) // max(1, genome.block_size * 4))
        lb = max(1, (genome.bn * genome.bk) // max(1, genome.block_size * 8))
        base = 22 + (cm_r * cm_c + cm_c + 1) * rpa + (22 if genome.quant_type in ("q4_K", "q5_K", "q6_K") else 10) + (genome.bk // max(8, genome.tk)) * (4 if genome.k_loop_unroll else 1) + (la + lb) * (2 if genome.load_unroll else 1)
        return max(32, int(base * (0.85 if profile.is_agx else (0.90 if (warps >= 8 and cm_r * cm_c <= 8) else 1.0))))
    if genome.op == "mul_mat_vecq":
        pr = (9 if genome.use_hoist else 6) if genome.quant_type in ("q4_K", "q5_K") else (7 if genome.use_hoist else 4)
        ue = {1: 0, 2: 3, 4: 8}[max(1, min(4, genome.k_unroll))]
        ilp = max(0, getattr(genome, "row_interleave_stride", 1) - 1) * (2 if genome.use_hoist else 3)
        return max(26, min(160, 20 + genome.num_rows * pr + ue + (0 if genome.reduction == "subgroup_no_shmem" else 4) + max(0, genome.num_cols - 1) * 3 + ilp))
    if genome.op == "mul_mm_scalar":
        if profile.is_cpu:
            return max(8, min(profile.max_regs_per_thread, 12 + genome.wmiter * 4))
        opt = (genome.wm * genome.wn) // max(1, genome.warp_size)
        la = max(1, (genome.bm * genome.bk) // max(1, genome.block_size * 4))
        deq = 16 if genome.quant_type.endswith("_K") else (10 if genome.quant_type in ("q4_0", "q8_0") else 8)
        est = 16 + int(opt * 1.75) + genome.wmiter * genome.tm * 3 + la * (2 if genome.load_unroll else 1) + (46 if (genome.k_loop_unroll == 1 and genome.bk >= 32) else 8) + deq
        return max(32, min(255, est + (2 if (genome.swizzle_a is not None or genome.swizzle_b is not None) else 0)))
    return 44

def _check_cm1_swizzle(swz: Any, min_col: int, min_row: int, label: str, col_d: str, row_d: str) -> Optional[str]:
    if not swizzle_is_active(swz):
        return None
    if isinstance(swz, CuTeSwizzle):
        if (1 << swz.m_base) < min_col:
            return f"{label} breaks {col_d} fragment contiguity for coopMatLoad"
        if swz.s_shift < int(math.log2(min_row)):
            return f"{label} varies inside a single {row_d} fragment for coopMatLoad"
    elif isinstance(swz, GeneralShearGF2):
        if any(m != 0 for m in swz.col_shear_masks[: int(math.log2(max(1, min_col)))]):
            return f"{label} GeneralShearGF2 breaks {col_d} fragment contiguity for coopMatLoad"
        low_mask = (1 << int(math.log2(max(1, min_row)))) - 1
        if any((m & low_mask) != 0 for m in swz.col_shear_masks):
            return f"{label} GeneralShearGF2 varies inside a single {row_d} fragment for coopMatLoad"
    return None

def _check_swizzle_bounds(swz: Any, rcap: int, ccap: int, label: str, rd: str, cd: str, sd: str) -> Optional[str]:
    if swz is None:
        return None
    if swz.row_bits <= 0 or (1 << swz.row_bits) > rcap:
        return f"{label} row_bits ({swz.row_bits}) exceeds {rd} ({rcap})"
    if swz.col_bits <= 0 or (1 << swz.col_bits) > ccap:
        return f"{label} col_bits ({swz.col_bits}) exceeds {cd} ({ccap})"
    if hasattr(swz, "b_bits") and swz.b_bits > 0 and (1 << (swz.m_base + swz.b_bits)) > ccap:
        return f"{label} col mask exceeds {sd}"
    return None

def _first_err(checks: Sequence[Tuple[bool, str]]) -> Optional[str]:
    return next((msg for cond, msg in checks if cond), None)

def _stage1_algebraic_invariants(genome: KernelGenome, profile: DeviceProfile) -> Optional[str]:
    ws = genome.warp_size
    err = is_falsified_on_device(genome, profile) or _first_err((
        (genome.row_interleave_stride not in (1, 2, 4), f"Invalid row_interleave_stride {genome.row_interleave_stride!r}"),
        (genome.row_interleave_stride > 1 and genome.op != "mul_mat_vecq", f"row_interleave_stride {genome.row_interleave_stride} only supported for mul_mat_vecq"),
        (genome.row_interleave_stride > 1 and (genome.num_rows < 2 or genome.row_interleave_stride > genome.num_rows or (genome.num_rows % genome.row_interleave_stride) != 0), f"row_interleave_stride {genome.row_interleave_stride} incompatible with num_rows {genome.num_rows}"),
        (genome.block_size <= 0 or genome.block_size > profile.max_workgroup_size, f"block_size {genome.block_size} outside 1..{profile.max_workgroup_size}"),
        (ws < profile.min_subgroup_size or ws > profile.max_subgroup_size, f"warp_size {ws} not supported on {profile.name}"),
        (genome.block_size % ws != 0, f"block_size {genome.block_size} not divisible by warp_size {ws}"),
    ))
    if err:
        return err

    if genome.op in ("mul_mm_cm1", "mul_mm_scalar", "mul_mmq"):
        if genome.wm <= 0 or genome.wn <= 0 or genome.bm % genome.wm != 0 or genome.bn % genome.wn != 0:
            return "BM/BN not divisible by WM/WN"
        if (genome.bm // genome.wm) * (genome.bn // genome.wn) != genome.block_size // ws:
            return "Warp grid (BM/WM)*(BN/WN) != NUM_WARPS"
        if genome.op == "mul_mm_scalar":
            if genome.tm < 2 or (genome.tm % 2) != 0 or genome.tn <= 0 or genome.wmiter <= 0:
                return "Invalid scalar TM/TN/WMITER (TM must be even >= 2)"
            prod = ws * genome.tm * genome.tn * genome.wmiter
            err = _first_err((
                (genome.wm % genome.wmiter != 0 or (genome.wm // genome.wmiter) % genome.tm != 0, "WM not divisible by WMITER * TM"),
                ((genome.wm * genome.wn) < prod or (genome.wm * genome.wn) % prod != 0, "WNITER = (WM * WN) / (WARP * TM * TN * WMITER) not positive integer"),
            ))
            if err:
                return err
            wniter = (genome.wm * genome.wn) // prod
            err = _first_err((
                (genome.wn % wniter != 0 or (genome.wn // wniter) % genome.tn != 0, "WN not divisible by WNITER * TN"),
                (genome.quant_type in ("f16", "f32") and genome.bk != 32, f"Scalar {genome.quant_type} mul_mm.comp hardcodes BK=32, got BK={genome.bk}"),
                (not profile.is_cpu and genome.block_size < (genome.bk // 2), f"Scalar block_size {genome.block_size} < BK/2 ({genome.bk // 2}) for unaligned B loads"),
            ))
            if err:
                return err
        if genome.op == "mul_mm_cm1":
            err = _first_err((
                (not profile.coopmat_support, "Device has no coopmat support"),
                (genome.wm % genome.tm != 0 or genome.wn % genome.tn != 0 or genome.bk % genome.tk != 0, "WM/WN/BK not divisible by TM/TN/TK"),
                (ws % genome.tm != 0 or ws > genome.tm * genome.tn, "Tail store stride invariant failed (ws % TM != 0 or ws > TM*TN)"),
            )) or _check_cm1_swizzle(genome.swizzle_a, genome.tk // 2, genome.tm, "swizzle_a", "TK/2 f16vec2", "TM rows") or (
                _check_cm1_swizzle(genome.swizzle_b, genome.tn, genome.tk, "swizzle_b", "TN row-major", "TK cols") if genome.b_row_major else None
            )
            if err:
                return err
        spec_ov = genome.spec_overrides_dict()
        lva = (
            (8 if (genome.quant_type == "f16" and (genome.op == "mul_mm_cm1" or profile.fp16_support)) else 4) if genome.quant_type in ("f16", "f32")
            else (2 if profile.is_nvidia else 8) if genome.quant_type in ("q3_K", "q6_K", "tq2_0")
            else (4 if profile.is_nvidia else 8) if genome.quant_type in ("q2_0", "q5_0", "q8_0", "q2_K")
            else (16 if genome.quant_type == "q1_0" else 8)
        )
        lvb = 8 if (genome.op == "mul_mm_cm1" or profile.fp16_support) else 4
        is_rm = genome.op == "mul_mm_cm1" and genome.b_row_major == 1
        ca, rb, cb = genome.bk // 2, (genome.bk if is_rm else genome.bn), (genome.bn if is_rm else genome.bk // 2)
        err = _first_err((
            (spec_ov.get(SPEC_ID_AGX_BK32_PINGPONG, 0) != 0 and (genome.op != "mul_mm_cm1" or genome.f16acc != 1 or genome.bk != 32), "Spec ID 19 (AGX_BK32_PINGPONG) requires mul_mm_cm1 with f16acc=1 and bk=32"),
            (spec_ov.get(SPEC_ID_AGX_BK32_PINGPONG, 0) != 0 and genome.quant_type in ("bf16", "iq4_xs", "iq4_nl", "mxfp4"), f"Spec ID 19 (AGX_BK32_PINGPONG) disallowed for quant_type={genome.quant_type}"),
            (spec_ov.get(SPEC_ID_AGX_PREFETCH_B, 0) != 0 and (genome.op != "mul_mm_cm1" or not profile.fp16_support or genome.quant_type == "bf16"), "Spec ID 18 (AGX_PREFETCH_B) requires FP16 mul_mm_cm1 non-BF16"),
            (spec_ov.get(SPEC_ID_SUPERBLOCK_LAYOUT, 0) != 0 and genome.quant_type not in ("iq4_xs", "iq4_nl"), f"Spec ID 17 (superblock layout) requires iq4_xs or iq4_nl, got {genome.quant_type}"),
            (SPEC_ID_MM_WIDE_P16 in spec_ov and genome.quant_type in ("f16", "f32", "iq4_xs", "iq4_nl", "mxfp4"), f"Spec ID 16 (MM_WIDE_P16) requires MULMAT_QUANT shader, got {genome.quant_type}"),
            (SPEC_ID_STREAM_K in spec_ov and spec_ov[SPEC_ID_STREAM_K] not in (0, 1), f"Spec ID 15 (stream_k) must be 0 or 1, got {spec_ov.get(SPEC_ID_STREAM_K)}"),
            (genome.use_uvec4_q4k_a != 0, "use_uvec4_q4k_a is retired (mainline already uses 8-weight uvec4 Q4_K loading)"),
            (genome.bk < lva or (genome.bk % lva) != 0 or (genome.block_size * lva) < genome.bk or ((genome.block_size * lva) % genome.bk) != 0, "loadstride_a invalid"),
            ((genome.bk % lvb) != 0 or (genome.block_size * lvb) < genome.bk or ((genome.block_size * lvb) % genome.bk) != 0, "loadstride_b invalid"),
        )) or _check_swizzle_bounds(genome.swizzle_a, genome.bm, ca, "swizzle_a", "BM", "BK/2", f"physical buf_a stride BK/2={ca}") or _check_swizzle_bounds(genome.swizzle_b, rb, cb, "swizzle_b", "physical rows", "physical cols", f"physical B stride={cb}")
        if err:
            return err

    for name, layout in (("swizzle_a", genome.swizzle_a), ("swizzle_b", genome.swizzle_b), ("lane_perm", genome.lane_perm)):
        if layout is not None:
            chk = verify_layout_bijection_and_bounds(layout, use_z3=False)
            if not chk.passed:
                return f"{name} invalid: {chk.message}"
    return None

def static_prefilter(
    genome: KernelGenome, profile: DeviceProfile, m: int = 4096, n: int = 512, k: int = 14336,
    compile_spirv: bool = True, require_zero_spills: bool = True,
    use_glslc_opt: Optional[bool] = None, out_dir: Optional[Path] = None,
    surrogate: Optional[OnlineRidgeSurrogate] = None,
) -> PrefilterVerdict:
    """Run the 4-stage static pre-filter on a candidate KernelGenome."""
    zero_occ = OccupancyEstimate(0, profile.max_warps_per_sm, 0.0, "infeasible", 0, 0, 0, 0)
    _fail = lambda st, rs, sh=0, vg=0, sp=0, oc=zero_occ, ba=None, bb=None, c=None, em=None: PrefilterVerdict(False, st, rs, sh, vg, sp, oc, ba, bb, c, em, -1e9)

    err1 = _stage1_algebraic_invariants(genome, profile)
    if err1 is not None:
        return _fail("stage1_invariants", err1)
    shmem = compute_exact_shmem_bytes(genome, profile)
    if shmem > profile.max_shmem_bytes:
        return _fail("stage2_shmem", f"shmem {shmem} B > limit {profile.max_shmem_bytes} B", sh=shmem)

    bank_a = bank_b = coal = None
    if genome.op in ("mul_mm_cm1", "mul_mm_scalar", "mul_mmq"):
        bank_a = simulate_shmem_bank_conflicts(genome.swizzle_a, profile, num_rows=genome.bm, row_cols=genome.bk // 2, row_stride_elems=genome.bk // 2 + genome.shmem_pad, elem_bytes=4, vec_elems=1, read_col_step=1)
        if genome.op == "mul_mm_cm1" and genome.b_row_major:
            bank_b = simulate_shmem_bank_conflicts(genome.swizzle_b, profile, num_rows=genome.bk, row_cols=genome.bn, row_stride_elems=genome.bn + 2 * genome.shmem_pad, elem_bytes=2, vec_elems=2, read_col_step=2)
        else:
            bank_b = simulate_shmem_bank_conflicts(genome.swizzle_b, profile, num_rows=genome.bn, row_cols=genome.bk // 2, row_stride_elems=genome.bk // 2 + genome.shmem_pad, elem_bytes=4, vec_elems=1, read_col_step=1)
    else:
        lp = genome.lane_perm or WarpLanePermGF2.identity(int(math.log2(max(2, genome.warp_size))))
        coal = simulate_coalesced_uvec4(lp, lanes_per_block=genome.lanes_per_block, block_bytes=QUANT_SPECS[genome.quant_type]["block_bytes"], access_bytes=16 if genome.quant_type in ("q4_K", "q5_K") else 8, cache_line_bytes=profile.cache_line_bytes, warp_size=genome.warp_size)
        if genome.quant_type in ("q4_K", "q5_K") and not coal.uvec4_aligned:
            return _fail("stage3_coalescing", "uvec4 access alignment violated", sh=shmem, c=coal)

    emitted: Optional[EmittedShader] = None
    if compile_spirv and not profile.is_cpu:
        emitted = emit_and_compile(genome, profile=profile, use_glslc_opt=use_glslc_opt, out_dir=out_dir)
        if not emitted.spirv_valid:
            return _fail("stage4_spirv", emitted.validation_msg, sh=shmem, ba=bank_a, bb=bank_b, c=coal, em=emitted)

    est_vgprs = _estimate_kernel_vgprs(genome, profile, emitted)
    est_spills = max(0, est_vgprs - profile.max_regs_per_thread)
    if require_zero_spills and est_spills > 0:
        return _fail("stage4_spills", f"Estimated {est_vgprs} VGPRs > max {profile.max_regs_per_thread} ({est_spills} spills)", sh=shmem, vg=est_vgprs, sp=est_spills, ba=bank_a, bb=bank_b, c=coal, em=emitted)

    occ = compute_occupancy(profile, genome.block_size, est_vgprs, shmem, genome.warp_size)
    if occ.occupancy <= 0.0:
        return _fail("stage4_occupancy", "Zero active warps on SM/CU", sh=shmem, vg=est_vgprs, sp=est_spills, oc=occ, ba=bank_a, bb=bank_b, c=coal, em=emitted)

    if genome.op in ("mul_mm_cm1", "mul_mm_scalar", "mul_mmq"):
        ai = (2.0 * genome.bm * genome.bn) / max(1.0, genome.bm * 0.6 + genome.bn * 2.0)
        tiles = math.ceil(m / genome.bm) * math.ceil(n / genome.bn)
        sm_waves = math.ceil(tiles / max(1, profile.sm_count * max(1, occ.active_warps_per_sm // max(1, genome.block_size // genome.warp_size))))
        tail_eff = (m * n) / max(1.0, math.ceil(m / genome.bm) * genome.bm * math.ceil(n / genome.bn) * genome.bn)
        bank_eff = 0.5 * (bank_a.avg_bank_efficiency + bank_b.avg_bank_efficiency) if (bank_a and bank_b) else 1.0
        bank_pen = 35.0 if (bank_a and bank_b and not profile.broadcast_tg_sram and max(bank_a.max_way_conflict, bank_b.max_way_conflict) >= 4) else 0.0
        swz_cost = (bank_a.alu_xor_cost if bank_a else 0) + (bank_b.alu_xor_cost if bank_b else 0)
        if genome.op == "mul_mm_scalar" and not profile.is_cpu:
            reg_ai = (2.0 * genome.tm * genome.tn) / max(1.0, float(genome.tm + genome.tn))
            hw_simd = 16 if (profile.is_intel and not profile.coopmat_support) else profile.warp_size
            wni = max(1, (genome.wm * genome.wn) // max(1, genome.warp_size * genome.tm * genome.tn * genome.wmiter))
            ml = max(1, min(hw_simd, (genome.wm // max(1, genome.wmiter)) // max(1, genome.tm)))
            msg, nsg = float(ml * genome.wmiter * genome.tm), float(max(1, hw_simd // ml) * wni * genome.tn)
            occ_w, reg_w = 65.0 * occ.occupancy, 26.0 * math.log2(max(1.0, reg_ai)) + 18.0 * math.log2(max(1.0, (2.0 * msg * nsg) / max(1.0, msg + nsg))) + 8.0 * (min(4.0, float(ml)) / 4.0)
        else:
            occ_w, reg_w = 100.0 * occ.occupancy, 0.0
        score = occ_w + reg_w + 18.0 * math.log2(max(1.0, ai)) + 20.0 * tail_eff + 15.0 * bank_eff + (6.0 if genome.bk == 64 else 0.0) + (4.0 if (profile.is_agx and genome.bk == 64) else 0.0) - 0.08 * sm_waves - bank_pen - 0.25 * swz_cost
    else:
        sg_per_wg = (genome.block_size // max(1, genome.warp_size)) if genome.reduction == "subgroup_no_shmem" else 1
        row_groups = math.ceil(m / max(1, genome.num_rows * sg_per_wg))
        score = 80.0 * occ.occupancy + 14.0 * math.log2(1.0 + min(6.0, float(genome.num_rows))) + 20.0 * (coal.coalescing_efficiency if coal else 1.0) + 15.0 * min(1.0, float(row_groups) / max(1.0, profile.sm_count * 2.0)) - (0.0 if genome.reduction == "subgroup_no_shmem" else 8.0) - max(0, est_vgprs - 64) * 1.2

    surr_score, eff_score = None, score
    if surrogate is not None and surrogate.is_fitted:
        spv_b: Optional[bytes] = None
        if emitted is not None and emitted.spv_path.is_file():
            try:
                spv_b = emitted.spv_path.read_bytes()
            except OSError:
                spv_b = None
        pred = None
        if spv_b is not None:
            try:
                pred = surrogate.predict(SpirvStaticFeatureExtractor.extract_vector(spv_bytes=spv_b, genome=genome))
            except ValueError:
                pred = None
        if pred is not None and math.isfinite(pred):
            surr_score = eff_score = pred
    return PrefilterVerdict(True, "none", "ok", shmem, est_vgprs, est_spills, occ, bank_a, bank_b, coal, emitted, eff_score, surr_score)

def batch_prefilter(
    genomes: Sequence[KernelGenome], profile: DeviceProfile, m: int = 4096, n: int = 512, k: int = 14336,
    compile_spirv: bool = True, max_workers: int = 4, surrogate: Optional[OnlineRidgeSurrogate] = None,
) -> List[PrefilterVerdict]:
    """Run static_prefilter across candidates capped at <= 4 workers."""
    workers = max(1, min(4, max_workers))
    fn = lambda g: static_prefilter(g, profile, m=m, n=n, k=k, compile_spirv=compile_spirv, surrogate=surrogate)
    if workers == 1 or len(genomes) <= 1:
        return [fn(g) for g in genomes]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, genomes))
