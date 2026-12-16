"""Multi-stage fast static pre-filter (invariants, TG-SRAM, bank conflicts, coalescing, SPIR-V, roofline)."""

from __future__ import annotations

import math
import random
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .device_profiles import DeviceProfile, OccupancyEstimate, compute_occupancy
from .gf2_layout import (
    BankConflictReport,
    CoalescingReport,
    CuTeSwizzle,
    GeneralShearGF2,
    WarpLanePermGF2,
    simulate_coalesced_uvec4,
    simulate_shmem_bank_conflicts,
    swizzle_is_active,
    verify_layout_bijection_and_bounds,
)
from .glsl_emitter import EmittedShader, emit_and_compile
from .kernel_space import (
    QUANT_SPECS,
    SPEC_ID_AGX_BK32_PINGPONG,
    SPEC_ID_AGX_PREFETCH_B,
    SPEC_ID_MM_WIDE_P16,
    SPEC_ID_STREAM_K,
    SPEC_ID_SUPERBLOCK_LAYOUT,
    KernelGenome,
    is_falsified_on_device,
)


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
    OP_EXT_INST_IMPORT = 11
    OP_EXT_INST = 12
    OP_CONSTANT = 43
    OP_LOAD = 61
    OP_STORE = 62
    OP_FADD = 129
    OP_FMUL = 133
    OP_CONTROL_BARRIER = 224
    OP_PHI = 245
    OP_BRANCH = 249
    OP_BRANCH_CONDITIONAL = 250
    OP_SWITCH = 251
    OP_SDOT = 4450
    OP_UDOT = 4451
    OP_SUDOT = 4452
    GLSL_STD_450_FMA = 50

    FEATURE_NAMES: Tuple[str, ...] = (
        "spv_words",
        "op_fmul",
        "op_fadd",
        "op_fma",
        "op_dot",
        "op_load",
        "op_store",
        "op_barrier",
        "op_branch",
        "op_phi",
        "op_constant",
        "block_size",
        "warp_size",
        "bm",
        "bn",
        "bk",
        "num_rows",
        "num_cols",
        "k_unroll",
        "row_interleave_stride",
        "shmem_pad",
        "arith_to_mem_ratio",
    )

    @classmethod
    def parse_spirv_word_counts(cls, spv_bytes: bytes) -> Dict[str, int]:
        """Parse binary SPIR-V words directly and count physical IR instruction classes."""
        if len(spv_bytes) < 20 or (len(spv_bytes) % 4) != 0:
            raise ValueError("Invalid SPIR-V binary length")
        word_count = len(spv_bytes) // 4
        words = struct.unpack(f"<{word_count}I", spv_bytes)
        if words[0] != cls.SPIRV_MAGIC:
            raise ValueError(f"Invalid SPIR-V magic: 0x{words[0]:08x}")

        counts: Dict[str, int] = {
            "spv_words": word_count,
            "op_fmul": 0,
            "op_fadd": 0,
            "op_fma": 0,
            "op_dot": 0,
            "op_load": 0,
            "op_store": 0,
            "op_barrier": 0,
            "op_branch": 0,
            "op_phi": 0,
            "op_constant": 0,
        }
        glsl_std_ids: set[int] = set()
        idx = 5
        while idx < word_count:
            w0 = words[idx]
            opcode = w0 & 0xFFFF
            wc = w0 >> 16
            if wc < 1 or idx + wc > word_count:
                raise ValueError(f"Malformed SPIR-V instruction at word {idx}: wc={wc}")

            if opcode == cls.OP_EXT_INST_IMPORT and wc >= 3:
                raw_name = struct.pack(f"<{wc - 2}I", *words[idx + 2 : idx + wc])
                name = raw_name.split(b"\x00", 1)[0].decode("ascii", errors="ignore")
                if name == "GLSL.std.450":
                    glsl_std_ids.add(words[idx + 1])
            elif opcode == cls.OP_EXT_INST and wc >= 5:
                if words[idx + 3] in glsl_std_ids and words[idx + 4] == cls.GLSL_STD_450_FMA:
                    counts["op_fma"] += 1
            elif opcode == cls.OP_FMUL:
                counts["op_fmul"] += 1
            elif opcode == cls.OP_FADD:
                counts["op_fadd"] += 1
            elif opcode in (cls.OP_SDOT, cls.OP_UDOT, cls.OP_SUDOT):
                counts["op_dot"] += 1
            elif opcode == cls.OP_LOAD:
                counts["op_load"] += 1
            elif opcode == cls.OP_STORE:
                counts["op_store"] += 1
            elif opcode == cls.OP_CONTROL_BARRIER:
                counts["op_barrier"] += 1
            elif opcode in (cls.OP_BRANCH, cls.OP_BRANCH_CONDITIONAL, cls.OP_SWITCH):
                counts["op_branch"] += 1
            elif opcode == cls.OP_PHI:
                counts["op_phi"] += 1
            elif opcode == cls.OP_CONSTANT:
                counts["op_constant"] += 1

            idx += wc
        return counts

    @classmethod
    def extract_dict(
        cls,
        *,
        spv_bytes: Optional[bytes] = None,
        spv_path: Optional[Path] = None,
        genome: Optional[KernelGenome] = None,
    ) -> Dict[str, float]:
        """Extract strictly finite float feature dictionary from SPIR-V bytes/path and optional genome."""
        if spv_bytes is None and spv_path is not None:
            spv_bytes = Path(spv_path).read_bytes()
        if spv_bytes is not None:
            ir_counts = cls.parse_spirv_word_counts(spv_bytes)
        else:
            ir_counts = {
                "spv_words": 0,
                "op_fmul": 0,
                "op_fadd": 0,
                "op_fma": 0,
                "op_dot": 0,
                "op_load": 0,
                "op_store": 0,
                "op_barrier": 0,
                "op_branch": 0,
                "op_phi": 0,
                "op_constant": 0,
            }

        feats: Dict[str, float] = {k: float(v) for k, v in ir_counts.items()}
        if genome is not None:
            feats.update({
                "block_size": float(genome.block_size),
                "warp_size": float(genome.warp_size),
                "bm": float(genome.bm),
                "bn": float(genome.bn),
                "bk": float(genome.bk),
                "num_rows": float(genome.num_rows),
                "num_cols": float(genome.num_cols),
                "k_unroll": float(genome.k_unroll),
                "row_interleave_stride": float(getattr(genome, "row_interleave_stride", 1)),
                "shmem_pad": float(genome.shmem_pad),
            })
        else:
            feats.update({
                "block_size": 0.0,
                "warp_size": 0.0,
                "bm": 0.0,
                "bn": 0.0,
                "bk": 0.0,
                "num_rows": 0.0,
                "num_cols": 0.0,
                "k_unroll": 0.0,
                "row_interleave_stride": 0.0,
                "shmem_pad": 0.0,
            })

        arith = feats["op_fmul"] + feats["op_fadd"] + feats["op_fma"] + feats["op_dot"]
        mem = max(1.0, feats["op_load"] + feats["op_store"])
        feats["arith_to_mem_ratio"] = arith / mem
        for name, val in feats.items():
            if not math.isfinite(val):
                raise ValueError(f"Non-finite extracted feature {name}: {val!r}")
        return feats

    @classmethod
    def extract_vector(
        cls,
        *,
        spv_bytes: Optional[bytes] = None,
        spv_path: Optional[Path] = None,
        genome: Optional[KernelGenome] = None,
    ) -> List[float]:
        """Extract ordered feature vector matching FEATURE_NAMES."""
        d = cls.extract_dict(spv_bytes=spv_bytes, spv_path=spv_path, genome=genome)
        return [d[name] for name in cls.FEATURE_NAMES]


class OnlineRidgeSurrogate:
    """Pure-Python 5-fold CV standardized Ridge regression surrogate with fail-closed fallback."""

    DEFAULT_ALPHAS: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)

    def __init__(
        self,
        alphas: Sequence[float] = DEFAULT_ALPHAS,
        min_observations: int = 10,
        n_folds: int = 5,
        seed: int = 42,
    ) -> None:
        if not alphas:
            raise ValueError("alphas must be non-empty")
        validated_alphas: List[float] = []
        for alpha in alphas:
            fa = self._require_finite_float(alpha, "alpha")
            if fa <= 0.0:
                raise ValueError(f"alpha must be > 0, got {fa}")
            validated_alphas.append(fa)
        if type(min_observations) is not int or min_observations < 2:
            raise ValueError(f"min_observations must be int >= 2, got {min_observations!r}")
        if type(n_folds) is not int or n_folds < 2:
            raise ValueError(f"n_folds must be int >= 2, got {n_folds!r}")

        self.alphas: Tuple[float, ...] = tuple(validated_alphas)
        self.min_observations: int = min_observations
        self.n_folds: int = n_folds
        self.seed: int = int(seed)

        self._x: List[List[float]] = []
        self._y: List[float] = []
        self._feature_dim: Optional[int] = None

        self.is_fitted: bool = False
        self.best_alpha: Optional[float] = None
        self.cv_mse: Optional[float] = None
        self.weights: Tuple[float, ...] = ()
        self.bias: float = 0.0
        self.means: Tuple[float, ...] = ()
        self.stds: Tuple[float, ...] = ()

    @staticmethod
    def _require_finite_float(val: Any, name: str) -> float:
        if type(val) not in (int, float):
            raise ValueError(f"{name} must be int or float, got {val!r} ({type(val).__name__})")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"{name} must be finite, got {val!r}")
        return fval

    @property
    def observation_count(self) -> int:
        return len(self._y)

    def add_observation(self, features: Sequence[float], target: float) -> None:
        """Record one validated finite feature vector and measured hardware target."""
        if not features:
            raise ValueError("features must be non-empty")
        vec = [self._require_finite_float(v, f"features[{i}]") for i, v in enumerate(features)]
        y_val = self._require_finite_float(target, "target")
        if self._feature_dim is None:
            self._feature_dim = len(vec)
        elif len(vec) != self._feature_dim:
            raise ValueError(f"Feature dimension mismatch: expected {self._feature_dim}, got {len(vec)}")
        self._x.append(vec)
        self._y.append(y_val)

    @staticmethod
    def _solve_linear_system(a_mat: List[List[float]], b_vec: List[float]) -> Optional[List[float]]:
        """Solve dense square system A x = b via Gaussian elimination with partial pivoting."""
        d = len(b_vec)
        if d == 0 or len(a_mat) != d:
            return None
        a = [list(row) for row in a_mat]
        b = list(b_vec)

        for col in range(d):
            piv_row = max(range(col, d), key=lambda r: abs(a[r][col]) if math.isfinite(a[r][col]) else -1.0)
            piv_val = a[piv_row][col]
            if not math.isfinite(piv_val) or abs(piv_val) <= 1e-12:
                return None
            if piv_row != col:
                a[col], a[piv_row] = a[piv_row], a[col]
                b[col], b[piv_row] = b[piv_row], b[col]

            inv_piv = 1.0 / a[col][col]
            if not math.isfinite(inv_piv):
                return None
            for row in range(col + 1, d):
                factor = a[row][col] * inv_piv
                if not math.isfinite(factor):
                    return None
                a[row][col] = 0.0
                for k_col in range(col + 1, d):
                    a[row][k_col] -= factor * a[col][k_col]
                b[row] -= factor * b[col]

        x = [0.0] * d
        for row in range(d - 1, -1, -1):
            acc = b[row]
            for k_col in range(row + 1, d):
                acc -= a[row][k_col] * x[k_col]
            diag = a[row][row]
            if not math.isfinite(diag) or abs(diag) <= 1e-12:
                return None
            val = acc / diag
            if not math.isfinite(val):
                return None
            x[row] = val
        return x

    @classmethod
    def _fit_ridge(
        cls,
        train_x: List[List[float]],
        train_y: List[float],
        alpha: float,
    ) -> Optional[Tuple[List[float], float, List[float], List[float]]]:
        """Standardize train_x, center train_y, and solve (Z^T Z + alpha I) w = Z^T yc."""
        n = len(train_x)
        if n == 0 or len(train_y) != n:
            return None
        d = len(train_x[0])
        if d == 0:
            return None

        try:
            means = [sum(row[j] for row in train_x) / float(n) for j in range(d)]
            if not all(math.isfinite(mv) for mv in means):
                return None
            stds: List[float] = []
            for j in range(d):
                var = sum((row[j] - means[j]) ** 2 for row in train_x) / float(n)
                if not math.isfinite(var):
                    return None
                if var <= 1e-24:
                    stds.append(0.0)
                else:
                    stds.append(math.sqrt(var))

            z_rows: List[List[float]] = []
            for row in train_x:
                z_row = [
                    ((row[j] - means[j]) / stds[j]) if stds[j] > 0.0 else 0.0
                    for j in range(d)
                ]
                if not all(math.isfinite(zv) for zv in z_row):
                    return None
                z_rows.append(z_row)

            y_mean = sum(train_y) / float(n)
            if not math.isfinite(y_mean):
                return None
            yc = [y - y_mean for y in train_y]
            if not all(math.isfinite(yv) for yv in yc):
                return None

            a_mat = [[0.0] * d for _ in range(d)]
            rhs = [0.0] * d
            for i in range(n):
                zi = z_rows[i]
                yi = yc[i]
                for j in range(d):
                    zij = zi[j]
                    if zij == 0.0:
                        continue
                    rhs[j] += zij * yi
                    for k_col in range(j, d):
                        a_mat[j][k_col] += zij * zi[k_col]

            for j in range(d):
                a_mat[j][j] += alpha
                if not math.isfinite(rhs[j]):
                    return None
                for k_col in range(j):
                    a_mat[j][k_col] = a_mat[k_col][j]
                if not all(math.isfinite(v) for v in a_mat[j]):
                    return None
        except OverflowError:
            return None

        weights = cls._solve_linear_system(a_mat, rhs)
        if weights is None:
            return None
        if not all(math.isfinite(w) for w in weights):
            return None
        return weights, y_mean, means, stds

    @staticmethod
    def _predict_raw(
        row: Sequence[float],
        weights: Sequence[float],
        bias: float,
        means: Sequence[float],
        stds: Sequence[float],
    ) -> Optional[float]:
        acc = bias
        for j, val in enumerate(row):
            if stds[j] > 0.0:
                acc += weights[j] * ((val - means[j]) / stds[j])
        return acc if math.isfinite(acc) else None

    def fit(self) -> bool:
        """Fit standardized Ridge regression with 5-fold CV; fail closed on <10 obs or singularity."""
        self.is_fitted = False
        self.best_alpha = None
        self.cv_mse = None
        self.weights = ()
        self.bias = 0.0
        self.means = ()
        self.stds = ()

        n = len(self._y)
        if n < self.min_observations or self._feature_dim is None:
            return False

        for row, y_val in zip(self._x, self._y):
            if len(row) != self._feature_dim or not math.isfinite(y_val) or not all(math.isfinite(v) for v in row):
                return False

        indices = list(range(n))
        random.Random(self.seed).shuffle(indices)
        k_folds = min(self.n_folds, n)
        folds: List[List[int]] = [indices[f::k_folds] for f in range(k_folds)]

        best_alpha: Optional[float] = None
        best_mse: Optional[float] = None

        for alpha in self.alphas:
            total_sq_err = 0.0
            valid_count = 0
            fold_failed = False
            for val_idxs in folds:
                val_set = set(val_idxs)
                tr_x = [self._x[i] for i in indices if i not in val_set]
                tr_y = [self._y[i] for i in indices if i not in val_set]
                fitted = self._fit_ridge(tr_x, tr_y, alpha)
                if fitted is None:
                    fold_failed = True
                    break
                w, b, means, stds = fitted
                for vi in val_idxs:
                    pred = self._predict_raw(self._x[vi], w, b, means, stds)
                    if pred is None:
                        fold_failed = True
                        break
                    diff = pred - self._y[vi]
                    total_sq_err += diff * diff
                    valid_count += 1
                if fold_failed:
                    break
            if fold_failed or valid_count != n:
                continue
            mse = total_sq_err / float(valid_count)
            if not math.isfinite(mse):
                continue
            if best_mse is None or mse < best_mse:
                best_mse = mse
                best_alpha = alpha

        if best_alpha is None or best_mse is None:
            return False

        full_fit = self._fit_ridge(self._x, self._y, best_alpha)
        if full_fit is None:
            return False
        w, b, means, stds = full_fit
        self.weights = tuple(w)
        self.bias = b
        self.means = tuple(means)
        self.stds = tuple(stds)
        self.best_alpha = best_alpha
        self.cv_mse = best_mse
        self.is_fitted = True
        return True

    def predict(self, features: Sequence[float]) -> Optional[float]:
        """Predict target score for features, returning None when unfitted or invalid."""
        if not self.is_fitted or self._feature_dim is None or len(features) != self._feature_dim:
            return None
        vec: List[float] = []
        for val in features:
            if type(val) not in (int, float):
                return None
            fval = float(val)
            if not math.isfinite(fval):
                return None
            vec.append(fval)
        return self._predict_raw(vec, self.weights, self.bias, self.means, self.stds)

    def rank_score(self, features: Optional[Sequence[float]], fallback_score: float) -> float:
        """Return surrogate prediction when fitted & finite, otherwise fallback_score."""
        if features is not None and self.is_fitted:
            pred = self.predict(features)
            if pred is not None and math.isfinite(pred):
                return pred
        return fallback_score


def compute_exact_shmem_bytes(genome: KernelGenome, profile: DeviceProfile) -> int:
    """
    Mirror ggml_vk_matmul_shmem_support (ggml-vulkan.cpp:1915-1990) & verify_formal.py
    Models 1.7/1.8 to the exact byte, plus mul_mat_vecq tmpsh overhead.
    """
    if genome.op in ("mul_mat_vecq", "mul_mat_vec_fp"):
        if genome.reduction == "subgroup_no_shmem":
            return 0
        # tmpsh[NUM_COLS][NUM_ROWS][BLOCK_SIZE] of float (4 B)
        return genome.num_cols * genome.num_rows * genome.block_size * 4

    if genome.op == "mul_mmq":
        # Exact mul_mmq.comp shmem: buf_a + buf_b + optional buf_b_qsum (mul_mmq.comp:148-159)
        block_a_map = {
            "q4_0": 20, "q4_1": 20, "q5_0": 24, "q5_1": 24, "q8_0": 36,
            "q2_K": 16, "q3_K": 24, "q4_K": 24, "q5_K": 40, "q6_K": 40, "iq4_xs": 36, "mxfp4": 36,
        }
        ba_sz = block_a_map.get(genome.quant_type, 36)
        bb_sz = 40  # block_b_cache with fp16vec2 ds
        buf_a = genome.bm * genome.bk_step * ba_sz
        buf_b = genome.bn * genome.bk_step * bb_sz
        spec_ov = genome.spec_overrides_dict()
        mmq_sudot = bool(spec_ov.get(11, 1 if (profile.is_intel and not profile.is_nvidia) else 0))
        b_qsum_sz = 0
        if genome.quant_type in ("q8_0", "mxfp4", "iq4_nl", "iq4_xs", "iq3_s", "q3_K", "q6_K"):
            b_qsum_sz = (genome.bn * genome.bk_step * 2 * 4) if mmq_sudot else 4
        return buf_a + buf_b + b_qsum_sz

    # mul_mm_cm1 / mul_mm_scalar
    type_size = 2 if (genome.op == "mul_mm_cm1" or profile.fp16_support) else 4
    warps = max(1, genome.block_size // max(1, genome.warp_size))
    pad = genome.shmem_pad
    acc_bytes = 2 if genome.f16acc == 1 else 4
    spec_ov = genome.spec_overrides_dict()
    agx_pingpong = bool(
        spec_ov.get(SPEC_ID_AGX_BK32_PINGPONG, 0) != 0
        and genome.op == "mul_mm_cm1"
        and genome.f16acc == 1
        and genome.quant_type not in ("bf16", "iq4_xs", "iq4_nl", "mxfp4")
    )
    shmem_banks_mult = 2 if agx_pingpong else 1
    stage_f16 = genome.tm * genome.tn * warps * 2
    stage_acc = (genome.tm * genome.tn * warps * acc_bytes) if genome.op == "mul_mm_cm1" else 0
    use_alias = (
        genome.op == "mul_mm_cm1"
        and genome.stage_alias_buf_a == 1
        and genome.f16acc == 1
        and genome.quant_type != "bf16"
    )
    ba_base = (
        shmem_banks_mult * genome.bm * (genome.bk + 2 * pad) * type_size
        if type_size == 2
        else shmem_banks_mult * genome.bm * (genome.bk // 2 + pad) * 8
    )
    ba_sz = max(ba_base, stage_f16) if use_alias else ba_base
    if genome.op == "mul_mm_cm1" and genome.b_row_major == 1:
        bb_sz = shmem_banks_mult * genome.bk * (genome.bn + 2 * pad) * type_size
    else:
        bb_sz = genome.bn * (genome.bk + 2 * pad) * type_size
    # Output alignment and tail bounds are runtime push-constant checks, so non-aliased staging remains declared.
    stage_sz = 0 if use_alias else stage_acc

    lut_map = {"iq4_nl": 64, "iq4_xs": 64, "mxfp4": 64}
    lut_sz = lut_map.get(genome.quant_type, 0)
    return ba_sz + bb_sz + stage_sz + lut_sz


def _estimate_kernel_vgprs(genome: KernelGenome, profile: DeviceProfile, em: Optional[EmittedShader]) -> int:
    """Calibrated register-per-thread estimator (validated against Turing/AGX hardware stats)."""
    if genome.op == "mul_mm_cm1":
        warps = max(1, genome.block_size // max(1, genome.warp_size))
        wm, wn = genome.wm, genome.wn
        tm, tn = max(1, genome.tm), max(1, genome.tn)
        cm_r = wm // tm
        cm_c = wn // tn
        # Per-fragment register footprint: AGX 8x8 f16 uses ~2 GPR/frag; Turing 16x16 f16 uses ~4 GPR/frag.
        regs_per_acc = 2 if (profile.is_agx and tm == 8 and tn == 8) else (4 if genome.f16acc else 8)
        frag_regs = (cm_r * cm_c) * regs_per_acc + cm_c * regs_per_acc + regs_per_acc
        dequant_overhead = 22 if genome.quant_type in ("q4_K", "q5_K", "q6_K") else 10
        load_iters_a = max(1, (genome.bm * genome.bk) // max(1, genome.block_size * 4))
        load_iters_b = max(1, (genome.bn * genome.bk) // max(1, genome.block_size * 8))
        unroll_regs = (
            (genome.bk // max(8, genome.tk)) * (4 if genome.k_loop_unroll else 1)
            + (load_iters_a + load_iters_b) * (2 if genome.load_unroll else 1)
        )
        base = 22 + frag_regs + dequant_overhead + unroll_regs
        if profile.is_agx:
            base = int(base * 0.85)
        elif warps >= 8 and cm_r * cm_c <= 8:
            base = int(base * 0.90)
        return max(32, base)

    if genome.op == "mul_mat_vecq":
        per_row = 7 if genome.use_hoist else 4
        if genome.quant_type in ("q4_K", "q5_K"):
            per_row = 9 if genome.use_hoist else 6
        unroll_extra = {1: 0, 2: 3, 4: 8}[max(1, min(4, genome.k_unroll))]
        shmem_extra = 0 if genome.reduction == "subgroup_no_shmem" else 4
        cols_extra = max(0, genome.num_cols - 1) * 3
        ilp_extra = max(0, getattr(genome, "row_interleave_stride", 1) - 1) * (2 if genome.use_hoist else 3)
        return max(26, min(160, 20 + genome.num_rows * per_row + unroll_extra + shmem_extra + cols_extra + ilp_extra))

    if genome.op == "mul_mm_scalar":
        if profile.is_cpu:
            return max(8, min(profile.max_regs_per_thread, 8 + genome.wmiter * 4 + 4))
        outputs_per_thread = (genome.wm * genome.wn) // max(1, genome.warp_size)
        cache_a_elems = genome.wmiter * genome.tm
        load_iters_a = max(1, (genome.bm * genome.bk) // max(1, genome.block_size * 4))
        unroll_pen = 46 if (genome.k_loop_unroll == 1 and genome.bk >= 32) else 8
        load_pen = load_iters_a * (2 if genome.load_unroll else 1)
        deq_pen = 16 if genome.quant_type.endswith("_K") else (10 if genome.quant_type in ("q4_0", "q8_0") else 8)
        est = 16 + int(outputs_per_thread * 1.75) + cache_a_elems * 3 + load_pen + unroll_pen + deq_pen
        if genome.swizzle_a is not None or genome.swizzle_b is not None:
            est += 2
        return max(32, min(255, est))

    return 44


def _stage1_algebraic_invariants(genome: KernelGenome, profile: DeviceProfile) -> Optional[str]:
    fals = is_falsified_on_device(genome, profile)
    if fals:
        return fals

    if genome.row_interleave_stride not in (1, 2, 4):
        return f"Invalid row_interleave_stride {genome.row_interleave_stride!r}"
    if genome.row_interleave_stride > 1:
        if genome.op != "mul_mat_vecq":
            return f"row_interleave_stride {genome.row_interleave_stride} only supported for mul_mat_vecq"
        if genome.num_rows < 2 or genome.row_interleave_stride > genome.num_rows or (genome.num_rows % genome.row_interleave_stride) != 0:
            return f"row_interleave_stride {genome.row_interleave_stride} incompatible with num_rows {genome.num_rows}"

    if genome.block_size <= 0 or genome.block_size > profile.max_workgroup_size:
        return f"block_size {genome.block_size} outside 1..{profile.max_workgroup_size}"

    ws = genome.warp_size
    if ws < profile.min_subgroup_size or ws > profile.max_subgroup_size:
        return f"warp_size {ws} not supported on {profile.name}"

    if genome.block_size % ws != 0:
        return f"block_size {genome.block_size} not divisible by warp_size {ws}"

    if genome.op in ("mul_mm_cm1", "mul_mm_scalar", "mul_mmq"):
        num_warps = genome.block_size // ws
        if genome.wm <= 0 or genome.wn <= 0 or genome.bm % genome.wm != 0 or genome.bn % genome.wn != 0:
            return "BM/BN not divisible by WM/WN"
        if (genome.bm // genome.wm) * (genome.bn // genome.wn) != num_warps:
            return "Warp grid (BM/WM)*(BN/WN) != NUM_WARPS"
        if genome.op == "mul_mm_scalar":
            if genome.tm < 2 or (genome.tm % 2) != 0 or genome.tn <= 0 or genome.wmiter <= 0:
                return "Invalid scalar TM/TN/WMITER (TM must be even >= 2)"
            if genome.wm % genome.wmiter != 0 or (genome.wm // genome.wmiter) % genome.tm != 0:
                return "WM not divisible by WMITER * TM"
            prod = ws * genome.tm * genome.tn * genome.wmiter
            if (genome.wm * genome.wn) < prod or (genome.wm * genome.wn) % prod != 0:
                return "WNITER = (WM * WN) / (WARP * TM * TN * WMITER) not positive integer"
            wniter = (genome.wm * genome.wn) // prod
            if genome.wn % wniter != 0 or (genome.wn // wniter) % genome.tn != 0:
                return "WN not divisible by WNITER * TN"
            if genome.quant_type in ("f16", "f32") and genome.bk != 32:
                return f"Scalar {genome.quant_type} mul_mm.comp hardcodes BK=32, got BK={genome.bk}"
            if not profile.is_cpu and genome.block_size < (genome.bk // 2):
                return f"Scalar block_size {genome.block_size} < BK/2 ({genome.bk // 2}) for unaligned B loads"
        if genome.op == "mul_mm_cm1":
            if not profile.coopmat_support:
                return "Device has no coopmat support"
            if genome.wm % genome.tm != 0 or genome.wn % genome.tn != 0 or genome.bk % genome.tk != 0:
                return "WM/WN/BK not divisible by TM/TN/TK"
            if ws % genome.tm != 0 or ws > genome.tm * genome.tn:
                return "Tail store stride invariant failed (ws % TM != 0 or ws > TM*TN)"
            # Verify coopMatLoad fragment contiguity for GF(2) swizzles (CuTeSwizzle & GeneralShearGF2)
            if swizzle_is_active(genome.swizzle_a):
                if isinstance(genome.swizzle_a, CuTeSwizzle):
                    if (1 << genome.swizzle_a.m_base) < (genome.tk // 2):
                        return "swizzle_a breaks TK/2 f16vec2 fragment contiguity for coopMatLoad"
                    if genome.swizzle_a.s_shift < int(math.log2(genome.tm)):
                        return "swizzle_a varies inside a single TM rows fragment for coopMatLoad"
                elif isinstance(genome.swizzle_a, GeneralShearGF2):
                    min_col_bits = int(math.log2(max(1, genome.tk // 2)))
                    min_row_bits = int(math.log2(max(1, genome.tm)))
                    low_row_mask = (1 << min_row_bits) - 1
                    if any(m != 0 for m in genome.swizzle_a.col_shear_masks[:min_col_bits]):
                        return "swizzle_a GeneralShearGF2 breaks TK/2 f16vec2 fragment contiguity for coopMatLoad"
                    if any((m & low_row_mask) != 0 for m in genome.swizzle_a.col_shear_masks):
                        return "swizzle_a GeneralShearGF2 varies inside a single TM rows fragment for coopMatLoad"
            if swizzle_is_active(genome.swizzle_b) and genome.b_row_major:
                if isinstance(genome.swizzle_b, CuTeSwizzle):
                    if (1 << genome.swizzle_b.m_base) < genome.tn:
                        return "swizzle_b breaks TN row-major fragment contiguity for coopMatLoad"
                    if genome.swizzle_b.s_shift < int(math.log2(genome.tk)):
                        return "swizzle_b varies inside a single TK cols fragment for coopMatLoad"
                elif isinstance(genome.swizzle_b, GeneralShearGF2):
                    min_col_bits = int(math.log2(max(1, genome.tn)))
                    min_row_bits = int(math.log2(max(1, genome.tk)))
                    low_row_mask = (1 << min_row_bits) - 1
                    if any(m != 0 for m in genome.swizzle_b.col_shear_masks[:min_col_bits]):
                        return "swizzle_b GeneralShearGF2 breaks TN row-major fragment contiguity for coopMatLoad"
                    if any((m & low_row_mask) != 0 for m in genome.swizzle_b.col_shear_masks):
                        return "swizzle_b GeneralShearGF2 varies inside a single TK cols fragment for coopMatLoad"
        # Validate production mul_mm.comp spec_overrides (IDs 15-19) guardrails
        spec_ov = genome.spec_overrides_dict()
        if SPEC_ID_AGX_BK32_PINGPONG in spec_ov and spec_ov[SPEC_ID_AGX_BK32_PINGPONG] != 0:
            if genome.op != "mul_mm_cm1" or genome.f16acc != 1 or genome.bk != 32:
                return "Spec ID 19 (AGX_BK32_PINGPONG) requires mul_mm_cm1 with f16acc=1 and bk=32"
            if genome.quant_type in ("bf16", "iq4_xs", "iq4_nl", "mxfp4"):
                return f"Spec ID 19 (AGX_BK32_PINGPONG) disallowed for quant_type={genome.quant_type}"
        if SPEC_ID_AGX_PREFETCH_B in spec_ov and spec_ov[SPEC_ID_AGX_PREFETCH_B] != 0:
            if genome.op != "mul_mm_cm1" or not profile.fp16_support or genome.quant_type == "bf16":
                return "Spec ID 18 (AGX_PREFETCH_B) requires FP16 mul_mm_cm1 non-BF16"
        if SPEC_ID_SUPERBLOCK_LAYOUT in spec_ov and spec_ov[SPEC_ID_SUPERBLOCK_LAYOUT] != 0:
            if genome.quant_type not in ("iq4_xs", "iq4_nl"):
                return f"Spec ID 17 (superblock layout) requires iq4_xs or iq4_nl, got {genome.quant_type}"
        if SPEC_ID_MM_WIDE_P16 in spec_ov:
            if genome.quant_type in ("f16", "f32", "iq4_xs", "iq4_nl", "mxfp4"):
                return f"Spec ID 16 (MM_WIDE_P16) requires MULMAT_QUANT shader, got {genome.quant_type}"
        if SPEC_ID_STREAM_K in spec_ov and spec_ov[SPEC_ID_STREAM_K] not in (0, 1):
            return f"Spec ID 15 (stream_k) must be 0 or 1, got {spec_ov[SPEC_ID_STREAM_K]}"
        if genome.quant_type in ("f16", "f32"):
            load_vec_a = 8 if (genome.quant_type == "f16" and (genome.op == "mul_mm_cm1" or profile.fp16_support)) else 4
        elif genome.quant_type in ("q4_K", "q5_K", "q4_0", "q4_1", "q5_1"):
            load_vec_a = 8
        elif genome.quant_type in ("q3_K", "q6_K", "tq2_0"):
            load_vec_a = 2 if profile.is_nvidia else 8
        elif genome.quant_type in ("q2_0", "q5_0", "q8_0", "q2_K"):
            load_vec_a = 4 if profile.is_nvidia else 8
        elif genome.quant_type == "q1_0":
            load_vec_a = 16
        else:
            load_vec_a = 8
        if genome.use_uvec4_q4k_a != 0:
            return "use_uvec4_q4k_a is retired (mainline already uses 8-weight uvec4 Q4_K loading)"
        if genome.bk < load_vec_a or (genome.bk % load_vec_a) != 0 or (genome.block_size * load_vec_a) < genome.bk or ((genome.block_size * load_vec_a) % genome.bk) != 0:
            return "loadstride_a invalid"
        load_vec_b = 8 if (genome.op == "mul_mm_cm1" or profile.fp16_support) else 4
        if (genome.bk % load_vec_b) != 0 or (genome.block_size * load_vec_b) < genome.bk or ((genome.block_size * load_vec_b) % genome.bk) != 0:
            return "loadstride_b invalid"

    if genome.op in ("mul_mm_cm1", "mul_mm_scalar", "mul_mmq"):
        if genome.swizzle_a is not None:
            col_cap_a = genome.bk // 2
            if genome.swizzle_a.row_bits <= 0 or (1 << genome.swizzle_a.row_bits) > genome.bm:
                return f"swizzle_a row_bits ({genome.swizzle_a.row_bits}) exceeds BM ({genome.bm})"
            if genome.swizzle_a.col_bits <= 0 or (1 << genome.swizzle_a.col_bits) > col_cap_a:
                return f"swizzle_a col_bits ({genome.swizzle_a.col_bits}) exceeds BK/2 ({col_cap_a})"
            if hasattr(genome.swizzle_a, "b_bits") and genome.swizzle_a.b_bits > 0:
                if (1 << (genome.swizzle_a.m_base + genome.swizzle_a.b_bits)) > col_cap_a:
                    return f"swizzle_a col mask exceeds physical buf_a stride BK/2={col_cap_a}"
        if genome.swizzle_b is not None:
            is_rm = (genome.op == "mul_mm_cm1" and genome.b_row_major == 1)
            row_cap_b = genome.bk if is_rm else genome.bn
            col_cap_b = genome.bn if is_rm else (genome.bk // 2)
            if genome.swizzle_b.row_bits <= 0 or (1 << genome.swizzle_b.row_bits) > row_cap_b:
                return f"swizzle_b row_bits ({genome.swizzle_b.row_bits}) exceeds physical rows ({row_cap_b})"
            if genome.swizzle_b.col_bits <= 0 or (1 << genome.swizzle_b.col_bits) > col_cap_b:
                return f"swizzle_b col_bits ({genome.swizzle_b.col_bits}) exceeds physical cols ({col_cap_b})"
            if hasattr(genome.swizzle_b, "b_bits") and genome.swizzle_b.b_bits > 0:
                if (1 << (genome.swizzle_b.m_base + genome.swizzle_b.b_bits)) > col_cap_b:
                    return f"swizzle_b col mask exceeds physical B stride={col_cap_b}"

    if genome.swizzle_a is not None:
        chk_a = verify_layout_bijection_and_bounds(genome.swizzle_a, use_z3=False)
        if not chk_a.passed:
            return f"swizzle_a invalid: {chk_a.message}"
    if genome.swizzle_b is not None:
        chk_b = verify_layout_bijection_and_bounds(genome.swizzle_b, use_z3=False)
        if not chk_b.passed:
            return f"swizzle_b invalid: {chk_b.message}"
    if genome.lane_perm is not None:
        chk_p = verify_layout_bijection_and_bounds(genome.lane_perm, use_z3=False)
        if not chk_p.passed:
            return f"lane_perm invalid: {chk_p.message}"

    return None


def static_prefilter(
    genome: KernelGenome,
    profile: DeviceProfile,
    m: int = 4096,
    n: int = 512,
    k: int = 14336,
    compile_spirv: bool = True,
    require_zero_spills: bool = True,
    use_glslc_opt: Optional[bool] = None,
    out_dir: Optional[Path] = None,
    surrogate: Optional[OnlineRidgeSurrogate] = None,
) -> PrefilterVerdict:
    """
    Run the 4-stage static pre-filter on a candidate KernelGenome.
    Rejects algebraic/invariant bugs, TG-SRAM overflows, misaligned loads,
    severe bank conflicts, and SPIR-V validation failures before any GPU run.
    """
    zero_occ = OccupancyEstimate(0, profile.max_warps_per_sm, 0.0, "infeasible", 0, 0, 0, 0)

    # Stage 1: Algebraic & hardware invariants
    err1 = _stage1_algebraic_invariants(genome, profile)
    if err1 is not None:
        return PrefilterVerdict(
            passed=False, stage_failed="stage1_invariants", reason=err1,
            shmem_bytes=0, est_vgprs=0, est_spills=0, occupancy=zero_occ,
            bank_report_a=None, bank_report_b=None, coalesce_report=None,
            emitted=None, static_score=-1e9,
        )

    # Stage 2: Exact TG-SRAM / Shared-Memory budget
    shmem_bytes = compute_exact_shmem_bytes(genome, profile)
    if shmem_bytes > profile.max_shmem_bytes:
        return PrefilterVerdict(
            passed=False, stage_failed="stage2_shmem",
            reason=f"shmem {shmem_bytes} B > limit {profile.max_shmem_bytes} B",
            shmem_bytes=shmem_bytes, est_vgprs=0, est_spills=0, occupancy=zero_occ,
            bank_report_a=None, bank_report_b=None, coalesce_report=None,
            emitted=None, static_score=-1e9,
        )

    # Stage 3: Bank conflicts & uvec4 coalescing
    bank_a: Optional[BankConflictReport] = None
    bank_b: Optional[BankConflictReport] = None
    coal: Optional[CoalescingReport] = None

    if genome.op in ("mul_mm_cm1", "mul_mm_scalar", "mul_mmq"):
        stride_a_elems = genome.bk // 2 + genome.shmem_pad
        bank_a = simulate_shmem_bank_conflicts(
            genome.swizzle_a, profile,
            num_rows=genome.bm, row_cols=genome.bk // 2,
            row_stride_elems=stride_a_elems, elem_bytes=4, vec_elems=1, read_col_step=1,
        )
        if genome.op == "mul_mm_cm1" and genome.b_row_major:
            stride_b_elems = genome.bn + 2 * genome.shmem_pad
            bank_b = simulate_shmem_bank_conflicts(
                genome.swizzle_b, profile,
                num_rows=genome.bk, row_cols=genome.bn,
                row_stride_elems=stride_b_elems, elem_bytes=2, vec_elems=2, read_col_step=2,
            )
        else:
            stride_b_elems = genome.bk // 2 + genome.shmem_pad
            bank_b = simulate_shmem_bank_conflicts(
                genome.swizzle_b, profile,
                num_rows=genome.bn, row_cols=genome.bk // 2,
                row_stride_elems=stride_b_elems, elem_bytes=4, vec_elems=1, read_col_step=1,
            )
    else:
        qspec = QUANT_SPECS[genome.quant_type]
        lp = genome.lane_perm or WarpLanePermGF2.identity(int(math.log2(max(2, genome.warp_size))))
        coal = simulate_coalesced_uvec4(
            lp,
            lanes_per_block=genome.lanes_per_block,
            block_bytes=qspec["block_bytes"],
            access_bytes=16 if genome.quant_type in ("q4_K", "q5_K") else 8,
            cache_line_bytes=profile.cache_line_bytes,
            warp_size=genome.warp_size,
        )
        if genome.quant_type in ("q4_K", "q5_K") and not coal.uvec4_aligned:
            return PrefilterVerdict(
                passed=False, stage_failed="stage3_coalescing",
                reason="uvec4 access alignment violated",
                shmem_bytes=shmem_bytes, est_vgprs=0, est_spills=0, occupancy=zero_occ,
                bank_report_a=None, bank_report_b=None, coalesce_report=coal,
                emitted=None, static_score=-1e9,
            )

    # Stage 4: Compile GLSL -> SPIR-V, spirv-val, static IR + VGPR/occupancy roofline
    emitted: Optional[EmittedShader] = None
    if compile_spirv and not profile.is_cpu:
        emitted = emit_and_compile(genome, profile=profile, use_glslc_opt=use_glslc_opt, out_dir=out_dir)
        if not emitted.spirv_valid:
            return PrefilterVerdict(
                passed=False, stage_failed="stage4_spirv",
                reason=emitted.validation_msg,
                shmem_bytes=shmem_bytes, est_vgprs=0, est_spills=0, occupancy=zero_occ,
                bank_report_a=bank_a, bank_report_b=bank_b, coalesce_report=coal,
                emitted=emitted, static_score=-1e9,
            )

    est_vgprs = _estimate_kernel_vgprs(genome, profile, emitted)
    est_spills = max(0, est_vgprs - profile.max_regs_per_thread)
    if require_zero_spills and est_spills > 0:
        return PrefilterVerdict(
            passed=False, stage_failed="stage4_spills",
            reason=f"Estimated {est_vgprs} VGPRs > max {profile.max_regs_per_thread} ({est_spills} spills)",
            shmem_bytes=shmem_bytes, est_vgprs=est_vgprs, est_spills=est_spills, occupancy=zero_occ,
            bank_report_a=bank_a, bank_report_b=bank_b, coalesce_report=coal,
            emitted=emitted, static_score=-1e9,
        )

    occ = compute_occupancy(profile, genome.block_size, est_vgprs, shmem_bytes, genome.warp_size)
    if occ.occupancy <= 0.0:
        return PrefilterVerdict(
            passed=False, stage_failed="stage4_occupancy",
            reason="Zero active warps on SM/CU",
            shmem_bytes=shmem_bytes, est_vgprs=est_vgprs, est_spills=est_spills, occupancy=occ,
            bank_report_a=bank_a, bank_report_b=bank_b, coalesce_report=coal,
            emitted=emitted, static_score=-1e9,
        )

    # Analytical roofline score (higher is better)
    if genome.op in ("mul_mm_cm1", "mul_mm_scalar", "mul_mmq"):
        # Arithmetic intensity ~ (2*BM*BN) / (BM*bytes_A + BN*bytes_B)
        ai = (2.0 * genome.bm * genome.bn) / max(1.0, genome.bm * 0.6 + genome.bn * 2.0)
        tile_count = math.ceil(m / genome.bm) * math.ceil(n / genome.bn)
        sm_waves = math.ceil(tile_count / max(1, profile.sm_count * max(1, occ.active_warps_per_sm // max(1, genome.block_size // genome.warp_size))))
        tail_eff = (m * n) / max(1.0, math.ceil(m / genome.bm) * genome.bm * math.ceil(n / genome.bn) * genome.bn)
        bank_eff = 1.0
        bank_conflict_pen = 0.0
        if bank_a and bank_b:
            bank_eff = 0.5 * (bank_a.avg_bank_efficiency + bank_b.avg_bank_efficiency)
            if not profile.broadcast_tg_sram and max(bank_a.max_way_conflict, bank_b.max_way_conflict) >= 4:
                bank_conflict_pen = 35.0
        swz_cost = (bank_a.alu_xor_cost if bank_a else 0) + (bank_b.alu_xor_cost if bank_b else 0)
        if genome.op == "mul_mm_scalar" and not profile.is_cpu:
            reg_ai = (2.0 * genome.tm * genome.tn) / max(1.0, float(genome.tm + genome.tn))
            hw_simd = 16 if (profile.is_intel and not profile.coopmat_support) else profile.warp_size
            wniter = max(1, (genome.wm * genome.wn) // max(1, genome.warp_size * genome.tm * genome.tn * genome.wmiter))
            m_lanes = max(1, min(hw_simd, (genome.wm // max(1, genome.wmiter)) // max(1, genome.tm)))
            n_lanes = max(1, hw_simd // m_lanes)
            m_sg = float(m_lanes * genome.wmiter * genome.tm)
            n_sg = float(n_lanes * wniter * genome.tn)
            sg_slm_ai = (2.0 * m_sg * n_sg) / max(1.0, m_sg + n_sg)
            store_coal = min(4.0, float(m_lanes)) / 4.0
            occ_w = 65.0 * occ.occupancy
            reg_reuse_w = (
                26.0 * math.log2(max(1.0, reg_ai))
                + 18.0 * math.log2(max(1.0, sg_slm_ai))
                + 8.0 * store_coal
            )
        else:
            occ_w = 100.0 * occ.occupancy
            reg_reuse_w = 0.0
        score = (
            occ_w
            + reg_reuse_w
            + 18.0 * math.log2(max(1.0, ai))
            + 20.0 * tail_eff
            + 15.0 * bank_eff
            + (6.0 if genome.bk == 64 else 0.0)
            + (4.0 if (profile.is_agx and genome.bk == 64) else 0.0)
            - 0.08 * sm_waves
            - bank_conflict_pen
            - 0.25 * swz_cost
        )
    else:
        # Bandwidth-bound GEMV / MMVQ roofline
        sg_per_wg = (genome.block_size // max(1, genome.warp_size)) if genome.reduction == "subgroup_no_shmem" else 1
        row_groups = math.ceil(m / max(1, genome.num_rows * sg_per_wg))
        # B reuse factor across num_rows; penalty for reg pressure and barriers
        b_reuse = min(6.0, float(genome.num_rows))
        barrier_pen = 0.0 if genome.reduction == "subgroup_no_shmem" else 8.0
        coal_eff = coal.coalescing_efficiency if coal else 1.0
        par_fit = min(1.0, float(row_groups) / max(1.0, profile.sm_count * 2.0))
        reg_pen = max(0, est_vgprs - 64) * 1.2
        score = (
            80.0 * occ.occupancy
            + 14.0 * math.log2(1.0 + b_reuse)
            + 20.0 * coal_eff
            + 15.0 * par_fit
            - barrier_pen
            - reg_pen
        )

    surrogate_score: Optional[float] = None
    effective_score = score
    if surrogate is not None and surrogate.is_fitted:
        spv_bytes: Optional[bytes] = None
        if emitted is not None and emitted.spv_path.is_file():
            try:
                spv_bytes = emitted.spv_path.read_bytes()
            except OSError:
                spv_bytes = None
        try:
            feats = SpirvStaticFeatureExtractor.extract_vector(spv_bytes=spv_bytes, genome=genome)
            pred = surrogate.predict(feats)
        except ValueError:
            pred = None
        if pred is not None and math.isfinite(pred):
            surrogate_score = pred
            effective_score = pred

    return PrefilterVerdict(
        passed=True,
        stage_failed="none",
        reason="ok",
        shmem_bytes=shmem_bytes,
        est_vgprs=est_vgprs,
        est_spills=est_spills,
        occupancy=occ,
        bank_report_a=bank_a,
        bank_report_b=bank_b,
        coalesce_report=coal,
        emitted=emitted,
        static_score=effective_score,
        surrogate_score=surrogate_score,
    )


def batch_prefilter(
    genomes: Sequence[KernelGenome],
    profile: DeviceProfile,
    m: int = 4096,
    n: int = 512,
    k: int = 14336,
    compile_spirv: bool = True,
    max_workers: int = 4,
    surrogate: Optional[OnlineRidgeSurrogate] = None,
) -> List[PrefilterVerdict]:
    """Run static_prefilter across candidates capped at <= 4 workers."""
    workers = max(1, min(4, max_workers))
    if workers == 1 or len(genomes) <= 1:
        return [
            static_prefilter(g, profile, m=m, n=n, k=k, compile_spirv=compile_spirv, surrogate=surrogate)
            for g in genomes
        ]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(
            ex.map(
                lambda g: static_prefilter(
                    g, profile, m=m, n=n, k=k, compile_spirv=compile_spirv, surrogate=surrogate
                ),
                genomes,
            )
        )
