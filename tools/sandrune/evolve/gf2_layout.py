"""Exact GF(2) linear memory-layout algebra, GLSL emission, bank-conflict simulation, and Z3 verifier."""
from __future__ import annotations

from dataclasses import dataclass, make_dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .device_profiles import DeviceProfile

def _glsl_bit_parity(var: str, mask: int, n_bits: int) -> str:
    bits = [f"({f'({var} >> {b}u)' if b > 0 else var} & 1u)" for b in range(n_bits) if (mask >> b) & 1]
    return "" if not bits else (f"({' ^ '.join(bits)})" if len(bits) > 1 else bits[0])

@dataclass(frozen=True)
class GF2Matrix:
    """n x n binary matrix over F_2 stored as bitmasks per output bit row."""
    n_bits: int
    rows: Tuple[int, ...]

    def __post_init__(self) -> None:
        if self.n_bits <= 0 or self.n_bits > 32:
            raise ValueError(f"n_bits must be in 1..32, got {self.n_bits}")
        if len(self.rows) != self.n_bits:
            raise ValueError(f"Expected {self.n_bits} rows, got {len(self.rows)}")
        mask = (1 << self.n_bits) - 1
        for r in self.rows:
            if (r & ~mask) != 0:
                raise ValueError(f"Row bitmask {r:#x} exceeds {self.n_bits} bits")

    @classmethod
    def identity(cls, n_bits: int) -> "GF2Matrix":
        return cls(n_bits=n_bits, rows=tuple(1 << i for i in range(n_bits)))

    def apply(self, x: int) -> int:
        out = 0
        for i, r in enumerate(self.rows):
            if (r & x).bit_count() & 1:
                out |= 1 << i
        return out

    def matmul(self, other: "GF2Matrix") -> "GF2Matrix":
        if self.n_bits != other.n_bits:
            raise ValueError("Matrix bit-width mismatch")
        out_rows = []
        for r in self.rows:
            acc = 0
            for j in range(self.n_bits):
                if (r >> j) & 1:
                    acc ^= other.rows[j]
            out_rows.append(acc)
        return GF2Matrix(self.n_bits, tuple(out_rows))

    def _rref(self) -> Tuple[int, List[int]]:
        n, left, right, rk = self.n_bits, list(self.rows), [1 << i for i in range(self.n_bits)], 0
        for col in range(n):
            if (piv := next((r for r in range(rk, n) if (left[r] >> col) & 1), -1)) == -1:
                continue
            left[rk], left[piv], right[rk], right[piv] = left[piv], left[rk], right[piv], right[rk]
            for r in range(n):
                if r != rk and ((left[r] >> col) & 1):
                    left[r], right[r] = left[r] ^ left[rk], right[r] ^ right[rk]
            rk += 1
        return rk, right

    def rank(self) -> int:
        return self._rref()[0]

    def is_invertible(self) -> bool:
        return self.rank() == self.n_bits

    def inverse(self) -> "GF2Matrix":
        rk, inv_rows = self._rref()
        if rk != self.n_bits:
            raise ValueError("GF(2) matrix is singular (non-invertible)")
        return GF2Matrix(self.n_bits, tuple(inv_rows))

    def xor_gate_cost(self) -> int:
        return sum((r & ~(1 << i)).bit_count() for i, r in enumerate(self.rows))

    def is_identity(self) -> bool:
        return all(r == (1 << i) for i, r in enumerate(self.rows))

@dataclass(frozen=True)
class CuTeSwizzle:
    """CuTe-style involutive GF(2) swizzle Swizzle<B, M, S>."""
    b_bits: int
    m_base: int
    s_shift: int
    row_bits: int
    col_bits: int

    def __post_init__(self) -> None:
        if any(type(v) is not int for v in (self.b_bits, self.m_base, self.s_shift, self.row_bits, self.col_bits)):
            raise ValueError("Swizzle parameters must be integers")
        if self.b_bits < 0 or self.m_base < 0 or self.s_shift < 0:
            raise ValueError("Swizzle parameters must be non-negative")
        if self.b_bits > 0 and self.m_base + self.b_bits > self.col_bits:
            raise ValueError(f"Swizzle out of col bounds: m_base({self.m_base})+b_bits({self.b_bits}) > col_bits({self.col_bits})")
        if self.b_bits > 0 and self.s_shift + self.b_bits > self.row_bits:
            raise ValueError(f"Swizzle out of row bounds: s_shift({self.s_shift})+b_bits({self.b_bits}) > row_bits({self.row_bits})")

    def to_matrix(self) -> GF2Matrix:
        total = self.row_bits + self.col_bits
        rows = [1 << i for i in range(total)]
        for k in range(self.b_bits):
            rows[self.m_base + k] |= 1 << (self.col_bits + self.s_shift + k)
        return GF2Matrix(total, tuple(rows))

    def apply_rc(self, row: int, col: int) -> Tuple[int, int]:
        return (row, col) if self.b_bits == 0 else (row, col ^ (((row >> self.s_shift) & ((1 << self.b_bits) - 1)) << self.m_base))

    def to_glsl_col_expr(self, row_var: str = "row", col_var: str = "col") -> str:
        if self.b_bits == 0:
            return col_var
        shifted_r = f"({row_var} >> {self.s_shift}u)" if self.s_shift > 0 else row_var
        masked = f"({shifted_r} & {(1 << self.b_bits) - 1}u)"
        return f"({col_var} ^ {f'({masked} << {self.m_base}u)' if self.m_base > 0 else masked})"

    is_active = property(lambda self: self.b_bits > 0)

    def short_name(self) -> str:
        return f"Swz<{self.b_bits},{self.m_base},{self.s_shift}>"

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": "cute_swizzle", "b_bits": self.b_bits, "m_base": self.m_base, "s_shift": self.s_shift, "row_bits": self.row_bits, "col_bits": self.col_bits}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CuTeSwizzle":
        vals: Dict[str, int] = {}
        for k in ("b_bits", "m_base", "s_shift", "row_bits", "col_bits"):
            if isinstance(v := d[k], bool) or not isinstance(v, int):
                raise ValueError(f"CuTeSwizzle.{k} must be a strict int, got {type(v).__name__}")
            vals[k] = v
        return cls(**vals)

@dataclass(frozen=True)
class GeneralShearGF2:
    """General upper-triangular F_2 shear col' = col ^ A_shear(row), keeping col in [0, 2^col_bits)."""
    row_bits: int
    col_bits: int
    col_shear_masks: Tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.col_shear_masks) != self.col_bits:
            raise ValueError("col_shear_masks length must equal col_bits")
        if any((m & ~((1 << self.row_bits) - 1)) != 0 for m in self.col_shear_masks):
            raise ValueError("Shear mask exceeds row_bits")

    def to_matrix(self) -> GF2Matrix:
        total = self.row_bits + self.col_bits
        rows = [1 << i for i in range(total)]
        for c, rm in enumerate(self.col_shear_masks):
            rows[c] |= rm << self.col_bits
        return GF2Matrix(total, tuple(rows))

    def apply_rc(self, row: int, col: int) -> Tuple[int, int]:
        out = col
        for c, rm in enumerate(self.col_shear_masks):
            if rm and ((row & rm).bit_count() & 1):
                out ^= 1 << c
        return row, out

    def to_glsl_col_expr(self, row_var: str = "row", col_var: str = "col") -> str:
        terms = [f"({p} << {c}u)" if c > 0 else p for c, rm in enumerate(self.col_shear_masks) if (p := _glsl_bit_parity(row_var, rm, self.row_bits))]
        return col_var if not terms else f"({col_var} ^ {' ^ '.join(terms)})"

    is_active = property(lambda self: any(m != 0 for m in self.col_shear_masks))

    def short_name(self) -> str:
        return f"Shear<{self.row_bits},{self.col_bits},[{','.join(str(m) for m in self.col_shear_masks)}]>"

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": "general_shear", "row_bits": self.row_bits, "col_bits": self.col_bits, "col_shear_masks": list(self.col_shear_masks)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GeneralShearGF2":
        return cls(row_bits=int(d["row_bits"]), col_bits=int(d["col_bits"]), col_shear_masks=tuple(int(x) for x in d["col_shear_masks"]))

def swizzle_is_active(swz: Optional[Any]) -> bool:
    return False if swz is None else (bool(swz.is_active) if hasattr(swz, "is_active") else (int(swz.b_bits) > 0 if hasattr(swz, "b_bits") else False))

@dataclass(frozen=True)
class TileFragSwizzleGF2:
    swizzle: CuTeSwizzle
    min_contiguous_elems: int

    def is_coopmat_safe(self) -> bool:
        return self.swizzle.b_bits == 0 or (1 << self.swizzle.m_base) >= self.min_contiguous_elems

@dataclass(frozen=True)
class WarpLanePermGF2:
    """Invertible GL(lane_bits, F_2) permutation of warp lane index for matvec/MMVQ."""
    lane_bits: int
    matrix: GF2Matrix

    def __post_init__(self) -> None:
        if self.matrix.n_bits != self.lane_bits:
            raise ValueError("Matrix width must match lane_bits")
        if not self.matrix.is_invertible():
            raise ValueError("WarpLanePermGF2 matrix must be invertible over GF(2)")

    @classmethod
    def identity(cls, lane_bits: int = 5) -> "WarpLanePermGF2":
        return cls(lane_bits=lane_bits, matrix=GF2Matrix.identity(lane_bits))

    @classmethod
    def xor_swap_groups(cls, lane_bits: int, b_bits: int, dst_shift: int, src_shift: int) -> "WarpLanePermGF2":
        rows = [1 << i for i in range(lane_bits)]
        for k in range(b_bits):
            d, s = dst_shift + k, src_shift + k
            if d < lane_bits and s < lane_bits and d != s:
                rows[d] |= 1 << s
        return cls(lane_bits=lane_bits, matrix=GF2Matrix(lane_bits, tuple(rows)))

    def apply(self, tid: int) -> int:
        return self.matrix.apply(tid)

    def to_glsl_expr(self, tid_var: str = "tid") -> str:
        if self.matrix.is_identity():
            return tid_var
        terms = [f"({p} << {i}u)" if i > 0 else p for i, r in enumerate(self.matrix.rows) if (p := _glsl_bit_parity(tid_var, r, self.lane_bits))]
        return "0u" if not terms else "(" + " | ".join(terms) + ")"

    is_active = property(lambda self: not self.matrix.is_identity())

    def short_name(self) -> str:
        return f"LanePerm<{self.lane_bits},[{','.join(str(r) for r in self.matrix.rows)}]>"

    def to_dict(self) -> Dict[str, Any]:
        return {"lane_bits": self.lane_bits, "rows": list(self.matrix.rows)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "WarpLanePermGF2":
        rows = d["matrix"]["rows"] if "matrix" in d else d["rows"]
        return cls(lane_bits=int(d["lane_bits"]), matrix=GF2Matrix(int(d["lane_bits"]), tuple(int(x) for x in rows)))

BankConflictReport = make_dataclass("BankConflictReport", [("write_conflicts", int), ("read_conflicts", int), ("max_way_conflict", int), ("avg_bank_efficiency", float), ("alu_xor_cost", int)], frozen=True)
CoalescingReport = make_dataclass("CoalescingReport", [("transactions_per_warp", int), ("min_theoretical_transactions", int), ("coalescing_efficiency", float), ("uvec4_aligned", bool)], frozen=True)
FormalLayoutCheck = make_dataclass("FormalLayoutCheck", [("passed", bool), ("method", str), ("rank", int), ("expected_rank", int), ("in_bounds", bool), ("bijection", bool), ("message", str)], frozen=True)

def _count_txn_conflicts(bank_word_pairs: Sequence[Tuple[int, int]], num_banks: int) -> Tuple[int, int]:
    by_bank: Dict[int, set[int]] = {}
    for bank, word in bank_word_pairs:
        by_bank.setdefault(bank % num_banks, set()).add(word)
    max_way = max((len(w) for w in by_bank.values()), default=1)
    return max(0, max_way - 1), max_way

def simulate_shmem_bank_conflicts(
    swizzle: Optional[CuTeSwizzle | GeneralShearGF2], profile: DeviceProfile, num_rows: int,
    row_cols: int, row_stride_elems: int, elem_bytes: int, vec_elems: int = 2, read_col_step: int = 1,
) -> BankConflictReport:
    alu_cost = 0 if swizzle is None else swizzle.to_matrix().xor_gate_cost()
    if profile.broadcast_tg_sram or profile.is_cpu:
        return BankConflictReport(0, 0, 1, 1.0, alu_cost)
    ws, banks, bw = profile.warp_size, profile.shmem_banks, profile.shmem_bank_width_bytes
    def map_addr(r: int, c: int) -> int:
        if swizzle is not None:
            r, c = swizzle.apply_rc(r, c)
        return (r * row_stride_elems + c) * elem_bytes
    lpr, sub_w = max(1, min(ws, row_cols // max(1, vec_elems))), max(1, (vec_elems * elem_bytes) // bw)
    w_conf, w_way = _count_txn_conflicts([(w % banks, w) for ln in range(ws) for sub in range(sub_w) for w in [(map_addr((ln // lpr) % max(1, num_rows), (ln % lpr) * vec_elems) + sub * bw) // bw]], banks)
    r_conf, r_way = _count_txn_conflicts([(w % banks, w) for ln in range(ws) for w in [map_addr(ln % max(1, num_rows), ((ln // max(1, num_rows)) * read_col_step) % max(1, row_cols)) // bw]], banks)
    return BankConflictReport(w_conf, r_conf, max(w_way, r_way), 0.5 * ((1.0 / max(1, w_way)) + (1.0 / max(1, r_way))), alu_cost)

def simulate_coalesced_uvec4(lane_perm: WarpLanePermGF2, lanes_per_block: int, block_bytes: int, access_bytes: int = 16, cache_line_bytes: int = 128, warp_size: int = 32) -> CoalescingReport:
    lpb = max(1, lanes_per_block)
    addrs = [((eff := lane_perm.apply(ln)) // lpb) * block_bytes + (eff % lpb) * access_bytes for ln in range(warp_size)]
    min_txns, txns = max(1, (warp_size * access_bytes + cache_line_bytes - 1) // cache_line_bytes), max(1, len({a // cache_line_bytes for a in addrs}))
    return CoalescingReport(txns, min_txns, min(1.0, float(min_txns) / float(txns)), all(a % access_bytes == 0 for a in addrs))

def verify_layout_bijection_and_bounds(layout: CuTeSwizzle | GeneralShearGF2 | WarpLanePermGF2, use_z3: bool = True) -> FormalLayoutCheck:
    mat = layout.matrix if isinstance(layout, WarpLanePermGF2) else layout.to_matrix()
    rk, n = mat.rank(), mat.n_bits
    if rk != n:
        return FormalLayoutCheck(False, "gf2_rank", rk, n, False, False, f"Singular GF(2) matrix: rank {rk} != {n}")
    inv_mat = mat.inverse()
    if use_z3:
        try:
            import z3  # type: ignore
            s, x1, x2 = z3.Solver(), z3.BitVec("x1", n), z3.BitVec("x2", n)
            def z3_apply(x: Any, rows: Tuple[int, ...]) -> Any:
                out = z3.BitVecVal(0, n)
                for bit_i, rm in enumerate(rows):
                    p = z3.BitVecVal(0, n)
                    for j in range(n):
                        if (rm >> j) & 1:
                            p = p ^ ((x >> j) & z3.BitVecVal(1, n))
                    out = out | (p << bit_i)
                return out
            y1, y2 = z3_apply(x1, mat.rows), z3_apply(x2, mat.rows)
            for label, conds in (("Z3 collision counterexample", (x1 != x2, y1 == y2)), ("Z3 inverse mismatch", (z3_apply(y1, inv_mat.rows) != x1,))):
                s.push()
                s.add(*conds)
                if s.check() != z3.unsat:
                    return FormalLayoutCheck(False, "z3_bitvec", rk, n, True, False, f"{label}: {s.model()}")
                s.pop()
            return FormalLayoutCheck(True, "z3_bitvec", rk, n, True, True, f"Z3 proved {n}-bit GF(2) bijection & exact inverse round-trip (unsat)")
        except ImportError:
            pass  # optional z3-solver not installed; fall back to exact GF(2) check below
    if n <= 14:
        seen: set[int] = set()
        limit = 1 << n
        for x in range(limit):
            if (y := mat.apply(x)) < 0 or y >= limit or y in seen or inv_mat.apply(y) != x:
                return FormalLayoutCheck(False, "exhaustive_gf2", rk, n, False, False, f"Failed exhaustive check at x={x}")
            seen.add(y)
        return FormalLayoutCheck(True, "exhaustive_gf2", rk, n, True, True, f"Exhaustive GF(2) bijection verified over {limit} states")
    ok = inv_mat.matmul(mat).is_identity()
    return FormalLayoutCheck(ok, "gf2_algebraic", rk, n, ok, ok, f"Algebraic GF(2) L^-1 * L == I verified for {n} bits")

def enumerate_gf2_candidates(row_bits: int, col_bits: int, profile: DeviceProfile, num_rows: int, row_cols: int, elem_bytes: int, vec_elems: int = 2, min_m_base: int = 0, top_k: int = 12) -> List[Tuple[CuTeSwizzle, BankConflictReport]]:
    swizzles = [CuTeSwizzle(0, 0, 0, row_bits, col_bits)] + [CuTeSwizzle(b, mb, ss, row_bits, col_bits) for b in range(1, min(row_bits, col_bits - min_m_base) + 1) for mb in range(min_m_base, col_bits - b + 1) for ss in range(0, row_bits - b + 1)]
    cands = [(swz, simulate_shmem_bank_conflicts(swz, profile, num_rows, row_cols, row_cols, elem_bytes, vec_elems)) for swz in swizzles]
    cands.sort(key=lambda it: (it[1].write_conflicts + it[1].read_conflicts, it[1].max_way_conflict, -it[1].avg_bank_efficiency, it[1].alu_xor_cost, it[0].b_bits))
    return cands[:top_k]
