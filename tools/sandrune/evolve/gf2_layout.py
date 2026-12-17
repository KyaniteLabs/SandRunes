"""Exact GF(2) linear memory-layout algebra, GLSL emission, bank-conflict simulation, and Z3 verifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .device_profiles import DeviceProfile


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
        # Row i of (self * other) = XOR_{j where self.rows[i] has bit j} other.rows[j]
        out_rows: List[int] = []
        for r in self.rows:
            acc = 0
            for j in range(self.n_bits):
                if (r >> j) & 1:
                    acc ^= other.rows[j]
            out_rows.append(acc)
        return GF2Matrix(self.n_bits, tuple(out_rows))

    def rank(self) -> int:
        pivots = list(self.rows)
        rank = 0
        for col in range(self.n_bits):
            piv = -1
            for r in range(rank, self.n_bits):
                if (pivots[r] >> col) & 1:
                    piv = r
                    break
            if piv == -1:
                continue
            pivots[rank], pivots[piv] = pivots[piv], pivots[rank]
            for r in range(self.n_bits):
                if r != rank and ((pivots[r] >> col) & 1):
                    pivots[r] ^= pivots[rank]
            rank += 1
        return rank

    def is_invertible(self) -> bool:
        return self.rank() == self.n_bits

    def inverse(self) -> "GF2Matrix":
        n = self.n_bits
        aug_left = list(self.rows)
        aug_right = [1 << i for i in range(n)]
        for col in range(n):
            piv = -1
            for r in range(col, n):
                if (aug_left[r] >> col) & 1:
                    piv = r
                    break
            if piv == -1:
                raise ValueError("GF(2) matrix is singular (non-invertible)")
            aug_left[col], aug_left[piv] = aug_left[piv], aug_left[col]
            aug_right[col], aug_right[piv] = aug_right[piv], aug_right[col]
            for r in range(n):
                if r != col and ((aug_left[r] >> col) & 1):
                    aug_left[r] ^= aug_left[col]
                    aug_right[r] ^= aug_right[col]
        return GF2Matrix(n, tuple(aug_right))

    def xor_gate_cost(self) -> int:
        """Number of off-diagonal 1-bits (exact 2-input XOR gate count vs identity)."""
        cost = 0
        for i, r in enumerate(self.rows):
            off_diag = r & ~(1 << i)
            cost += off_diag.bit_count()
        return cost

    def is_identity(self) -> bool:
        return all(r == (1 << i) for i, r in enumerate(self.rows))


@dataclass(frozen=True)
class CuTeSwizzle:
    """
    CuTe-style involutive GF(2) swizzle Swizzle<B, M, S>:
      coord = (row << col_bits) | col
      col'  = col ^ (((row >> s_shift) & ((1 << b_bits) - 1)) << m_base)
    Always unimodular (det=1 over F_2) and self-inverse (L^{-1} = L) when S >= 0, M >= 0, M + B <= col_bits.
    """

    b_bits: int
    m_base: int
    s_shift: int
    row_bits: int
    col_bits: int

    def __post_init__(self) -> None:
        if any(type(value) is not int for value in
               (self.b_bits, self.m_base, self.s_shift, self.row_bits, self.col_bits)):
            raise ValueError("Swizzle parameters must be integers")
        if self.b_bits < 0 or self.m_base < 0 or self.s_shift < 0:
            raise ValueError("Swizzle parameters must be non-negative")
        if self.b_bits > 0 and (self.m_base + self.b_bits > self.col_bits):
            raise ValueError(
                f"Swizzle out of col bounds: m_base({self.m_base})+b_bits({self.b_bits}) > col_bits({self.col_bits})"
            )
        if self.b_bits > 0 and (self.s_shift + self.b_bits > self.row_bits):
            raise ValueError(
                f"Swizzle out of row bounds: s_shift({self.s_shift})+b_bits({self.b_bits}) > row_bits({self.row_bits})"
            )

    def to_matrix(self) -> GF2Matrix:
        total = self.row_bits + self.col_bits
        rows = [1 << i for i in range(total)]
        for k in range(self.b_bits):
            c_bit = self.m_base + k
            r_bit = self.col_bits + self.s_shift + k
            rows[c_bit] |= 1 << r_bit
        return GF2Matrix(total, tuple(rows))

    def apply_rc(self, row: int, col: int) -> Tuple[int, int]:
        if self.b_bits == 0:
            return row, col
        mask = (1 << self.b_bits) - 1
        col_p = col ^ (((row >> self.s_shift) & mask) << self.m_base)
        return row, col_p

    def to_glsl_col_expr(self, row_var: str = "row", col_var: str = "col") -> str:
        if self.b_bits == 0:
            return col_var
        mask = (1 << self.b_bits) - 1
        shifted_r = f"({row_var} >> {self.s_shift}u)" if self.s_shift > 0 else row_var
        masked = f"({shifted_r} & {mask}u)"
        xored = f"({masked} << {self.m_base}u)" if self.m_base > 0 else masked
        return f"({col_var} ^ {xored})"

    @property
    def is_active(self) -> bool:
        return self.b_bits > 0

    def short_name(self) -> str:
        return f"Swz<{self.b_bits},{self.m_base},{self.s_shift}>"

    def to_dict(self) -> Dict[str, int]:
        return {
            "kind": "cute_swizzle",
            "b_bits": self.b_bits,
            "m_base": self.m_base,
            "s_shift": self.s_shift,
            "row_bits": self.row_bits,
            "col_bits": self.col_bits,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CuTeSwizzle":
        fields = ("b_bits", "m_base", "s_shift", "row_bits", "col_bits")
        values: Dict[str, int] = {}
        for key in fields:
            val = d[key]
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"CuTeSwizzle.{key} must be a strict int, got {type(val).__name__}")
            values[key] = val
        return cls(**values)


@dataclass(frozen=True)
class GeneralShearGF2:
    """General upper-triangular F_2 shear col' = col ^ A_shear(row), keeping col in [0, 2^col_bits)."""

    row_bits: int
    col_bits: int
    col_shear_masks: Tuple[int, ...]  # length col_bits; bit r of entry c XORs row bit r into col bit c

    def __post_init__(self) -> None:
        if len(self.col_shear_masks) != self.col_bits:
            raise ValueError("col_shear_masks length must equal col_bits")
        rmask = (1 << self.row_bits) - 1
        for m in self.col_shear_masks:
            if (m & ~rmask) != 0:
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
        terms: List[str] = []
        for c, rm in enumerate(self.col_shear_masks):
            if rm == 0:
                continue
            bit_terms = []
            for rb in range(self.row_bits):
                if (rm >> rb) & 1:
                    shifted = f"({row_var} >> {rb}u)" if rb > 0 else row_var
                    bit_terms.append(f"({shifted} & 1u)")
            parity = " ^ ".join(bit_terms)
            if len(bit_terms) > 1:
                parity = f"({parity})"
            terms.append(f"({parity} << {c}u)" if c > 0 else parity)
        if not terms:
            return col_var
        return f"({col_var} ^ " + " ^ ".join(terms) + ")"


    @property
    def is_active(self) -> bool:
        return any(m != 0 for m in self.col_shear_masks)

    def short_name(self) -> str:
        masks = ",".join(str(m) for m in self.col_shear_masks)
        return f"Shear<{self.row_bits},{self.col_bits},[{masks}]>"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "general_shear",
            "row_bits": self.row_bits,
            "col_bits": self.col_bits,
            "col_shear_masks": list(self.col_shear_masks),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GeneralShearGF2":
        return cls(
            row_bits=int(d["row_bits"]),
            col_bits=int(d["col_bits"]),
            col_shear_masks=tuple(int(x) for x in d["col_shear_masks"]),
        )


def swizzle_is_active(swz: Optional[Any]) -> bool:
    """Return True iff swz (CuTeSwizzle or GeneralShearGF2) performs a non-identity mapping."""
    if swz is None:
        return False
    if isinstance(swz, GeneralShearGF2):
        return swz.is_active
    if isinstance(swz, CuTeSwizzle):
        return swz.is_active
    if hasattr(swz, "is_active"):
        return bool(swz.is_active)
    if hasattr(swz, "b_bits"):
        return int(swz.b_bits) > 0
    return False


@dataclass(frozen=True)
class TileFragSwizzleGF2:
    """
    KHR_coopmat fragment-preserving swizzle:
      Only XORs col bits ABOVE fragment width (m_base >= log2(frag_stride_elems))
      so each coopMatLoad(TM x TK or TK x TN) tile stays contiguous in shared memory!
    """

    swizzle: CuTeSwizzle
    min_contiguous_elems: int

    def is_coopmat_safe(self) -> bool:
        if self.swizzle.b_bits == 0:
            return True
        return (1 << self.swizzle.m_base) >= self.min_contiguous_elems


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
            d = dst_shift + k
            s = src_shift + k
            if d < lane_bits and s < lane_bits and d != s:
                rows[d] |= 1 << s
        return cls(lane_bits=lane_bits, matrix=GF2Matrix(lane_bits, tuple(rows)))

    def apply(self, tid: int) -> int:
        return self.matrix.apply(tid)

    def to_glsl_expr(self, tid_var: str = "tid") -> str:
        if self.matrix.is_identity():
            return tid_var
        out_terms: List[str] = []
        for i, r in enumerate(self.matrix.rows):
            bit_terms: List[str] = []
            for j in range(self.lane_bits):
                if (r >> j) & 1:
                    shifted = f"({tid_var} >> {j}u)" if j > 0 else tid_var
                    bit_terms.append(f"({shifted} & 1u)")
            if not bit_terms:
                continue
            parity = " ^ ".join(bit_terms)
            if len(bit_terms) > 1:
                parity = f"({parity})"
            out_terms.append(f"({parity} << {i}u)" if i > 0 else parity)
        if not out_terms:
            return "0u"
        return "(" + " | ".join(out_terms) + ")"

    @property
    def is_active(self) -> bool:
        return any(m != 0 for m in self.col_shear_masks)

    def short_name(self) -> str:
        masks = ",".join(str(m) for m in self.col_shear_masks)
        return f"Shear<{self.row_bits},{self.col_bits},[{masks}]>"

    def to_dict(self) -> Dict[str, Any]:
        return {"lane_bits": self.lane_bits, "rows": list(self.matrix.rows)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "WarpLanePermGF2":
        rows = d["matrix"]["rows"] if "matrix" in d else d["rows"]
        return cls(
            lane_bits=int(d["lane_bits"]),
            matrix=GF2Matrix(int(d["lane_bits"]), tuple(int(x) for x in rows)),
        )


@dataclass(frozen=True)
class BankConflictReport:
    write_conflicts: int
    read_conflicts: int
    max_way_conflict: int
    avg_bank_efficiency: float
    alu_xor_cost: int


def _count_txn_conflicts(bank_word_pairs: Sequence[Tuple[int, int]], num_banks: int) -> Tuple[int, int]:
    """
    Given (bank, word_addr) accessed simultaneously by a warp in 1 transaction:
    same bank + different word_addr = bank conflict (same word_addr = broadcast, 0 conflict).
    Returns (extra_transactions, max_way).
    """
    by_bank: Dict[int, set[int]] = {}
    for bank, word in bank_word_pairs:
        by_bank.setdefault(bank % num_banks, set()).add(word)
    if not by_bank:
        return 0, 1
    max_way = max(len(words) for words in by_bank.values())
    return max(0, max_way - 1), max_way


def simulate_shmem_bank_conflicts(
    swizzle: Optional[CuTeSwizzle | GeneralShearGF2],
    profile: DeviceProfile,
    num_rows: int,
    row_cols: int,
    row_stride_elems: int,
    elem_bytes: int,
    vec_elems: int = 2,
    read_col_step: int = 1,
) -> BankConflictReport:
    """
    Simulate 1 warp of shared-memory store (write phase: global->shmem along K)
    and shared-memory load (read phase: column-wise or tile-wise load along M/N).
    On Apple AGX (broadcast_tg_sram=True), TG-SRAM is broadcast-friendly and reports 0 conflicts.
    """
    alu_cost = 0 if swizzle is None else swizzle.to_matrix().xor_gate_cost()
    if profile.broadcast_tg_sram or profile.is_cpu:
        return BankConflictReport(
            write_conflicts=0,
            read_conflicts=0,
            max_way_conflict=1,
            avg_bank_efficiency=1.0,
            alu_xor_cost=alu_cost,
        )

    ws = profile.warp_size
    banks = profile.shmem_banks
    bw = profile.shmem_bank_width_bytes

    def map_addr(r: int, c: int) -> int:
        if swizzle is not None:
            r, c = swizzle.apply_rc(r, c)
        return (r * row_stride_elems + c) * elem_bytes

    # Write phase: warp threads load contiguous vec_elems along row (K) across threads
    lanes_per_row = max(1, min(ws, row_cols // max(1, vec_elems)))
    write_pairs: List[Tuple[int, int]] = []
    for lane in range(ws):
        r = (lane // lanes_per_row) % max(1, num_rows)
        c = (lane % lanes_per_row) * vec_elems
        for sub in range(max(1, (vec_elems * elem_bytes) // bw)):
            byte_off = map_addr(r, c) + sub * bw
            word = byte_off // bw
            write_pairs.append((word % banks, word))
    w_conf, w_way = _count_txn_conflicts(write_pairs, banks)

    # Read phase: warp threads read down column (distinct rows r, strided by row_stride_elems)
    read_pairs: List[Tuple[int, int]] = []
    for lane in range(ws):
        r = lane % max(1, num_rows)
        c = ((lane // max(1, num_rows)) * read_col_step) % max(1, row_cols)
        byte_off = map_addr(r, c)
        word = byte_off // bw
        read_pairs.append((word % banks, word))
    r_conf, r_way = _count_txn_conflicts(read_pairs, banks)

    max_way = max(w_way, r_way)
    eff = 0.5 * ((1.0 / max(1, w_way)) + (1.0 / max(1, r_way)))
    return BankConflictReport(
        write_conflicts=w_conf,
        read_conflicts=r_conf,
        max_way_conflict=max_way,
        avg_bank_efficiency=eff,
        alu_xor_cost=alu_cost,
    )


@dataclass(frozen=True)
class CoalescingReport:
    transactions_per_warp: int
    min_theoretical_transactions: int
    coalescing_efficiency: float
    uvec4_aligned: bool


def simulate_coalesced_uvec4(
    lane_perm: WarpLanePermGF2,
    lanes_per_block: int,
    block_bytes: int,
    access_bytes: int = 16,
    cache_line_bytes: int = 128,
    warp_size: int = 32,
) -> CoalescingReport:
    """Check 16B uvec4 alignment and 128B cache-line coalescing across one warp."""
    cache_lines = set()
    aligned_ok = True
    for lane in range(warp_size):
        eff = lane_perm.apply(lane)
        blk_idx = eff // max(1, lanes_per_block)
        sub_idx = eff % max(1, lanes_per_block)
        byte_addr = blk_idx * block_bytes + sub_idx * access_bytes
        if (byte_addr % access_bytes) != 0:
            aligned_ok = False
        cache_lines.add(byte_addr // cache_line_bytes)

    total_bytes = warp_size * access_bytes
    min_txns = max(1, (total_bytes + cache_line_bytes - 1) // cache_line_bytes)
    txns = max(1, len(cache_lines))
    eff_ratio = min(1.0, float(min_txns) / float(txns))
    return CoalescingReport(
        transactions_per_warp=txns,
        min_theoretical_transactions=min_txns,
        coalescing_efficiency=eff_ratio,
        uvec4_aligned=aligned_ok,
    )


@dataclass(frozen=True)
class FormalLayoutCheck:
    passed: bool
    method: str
    rank: int
    expected_rank: int
    in_bounds: bool
    bijection: bool
    message: str


def verify_layout_bijection_and_bounds(
    layout: CuTeSwizzle | GeneralShearGF2 | WarpLanePermGF2,
    use_z3: bool = True,
) -> FormalLayoutCheck:
    """
    Verify bijectivity, strict in-bounds, and round-trip invertibility.
    Uses Z3 SMT BitVec when z3-solver is importable; always performs exact F_2 rank + domain checks.
    """
    mat = layout.matrix if isinstance(layout, WarpLanePermGF2) else layout.to_matrix()
    rk = mat.rank()
    inv_ok = rk == mat.n_bits
    if not inv_ok:
        return FormalLayoutCheck(
            passed=False,
            method="gf2_rank",
            rank=rk,
            expected_rank=mat.n_bits,
            in_bounds=False,
            bijection=False,
            message=f"Singular GF(2) matrix: rank {rk} != {mat.n_bits}",
        )

    if use_z3:
        try:
            import z3  # type: ignore

            n = mat.n_bits
            s = z3.Solver()
            x1 = z3.BitVec("x1", n)
            x2 = z3.BitVec("x2", n)

            def z3_apply(x):
                out = z3.BitVecVal(0, n)
                for bit_i, row_mask in enumerate(mat.rows):
                    parity = z3.BitVecVal(0, n)
                    for j in range(n):
                        if (row_mask >> j) & 1:
                            parity = parity ^ ((x >> j) & z3.BitVecVal(1, n))
                    out = out | (parity << bit_i)
                return out

            y1 = z3_apply(x1)
            y2 = z3_apply(x2)
            s.push()
            s.add(x1 != x2, y1 == y2)
            if s.check() != z3.unsat:
                return FormalLayoutCheck(
                    passed=False,
                    method="z3_bitvec",
                    rank=rk,
                    expected_rank=n,
                    in_bounds=True,
                    bijection=False,
                    message=f"Z3 collision counterexample: {s.model()}",
                )
            s.pop()

            inv_mat = mat.inverse()
            def z3_apply_inv(y):
                out = z3.BitVecVal(0, n)
                for bit_i, row_mask in enumerate(inv_mat.rows):
                    parity = z3.BitVecVal(0, n)
                    for j in range(n):
                        if (row_mask >> j) & 1:
                            parity = parity ^ ((y >> j) & z3.BitVecVal(1, n))
                    out = out | (parity << bit_i)
                return out

            s.push()
            s.add(z3_apply_inv(y1) != x1)
            if s.check() != z3.unsat:
                return FormalLayoutCheck(
                    passed=False,
                    method="z3_bitvec",
                    rank=rk,
                    expected_rank=n,
                    in_bounds=True,
                    bijection=False,
                    message=f"Z3 inverse mismatch: {s.model()}",
                )
            s.pop()
            return FormalLayoutCheck(
                passed=True,
                method="z3_bitvec",
                rank=rk,
                expected_rank=n,
                in_bounds=True,
                bijection=True,
                message=f"Z3 proved {n}-bit GF(2) bijection & exact inverse round-trip (unsat)",
            )
        except ImportError:
            pass

    # Exhaustive check when <= 14 bits, else exact F_2 inverse matrix verification
    if mat.n_bits <= 14:
        inv_mat = mat.inverse()
        seen = set()
        limit = 1 << mat.n_bits
        for x in range(limit):
            y = mat.apply(x)
            if y < 0 or y >= limit or y in seen or inv_mat.apply(y) != x:
                return FormalLayoutCheck(
                    passed=False,
                    method="exhaustive_gf2",
                    rank=rk,
                    expected_rank=mat.n_bits,
                    in_bounds=False,
                    bijection=False,
                    message=f"Failed exhaustive check at x={x}",
                )
            seen.add(y)
        return FormalLayoutCheck(
            passed=True,
            method="exhaustive_gf2",
            rank=rk,
            expected_rank=mat.n_bits,
            in_bounds=True,
            bijection=True,
            message=f"Exhaustive GF(2) bijection verified over {limit} states",
        )

    inv_mat = mat.inverse()
    prod = inv_mat.matmul(mat)
    ok = prod.is_identity()
    return FormalLayoutCheck(
        passed=ok,
        method="gf2_algebraic",
        rank=rk,
        expected_rank=mat.n_bits,
        in_bounds=ok,
        bijection=ok,
        message=f"Algebraic GF(2) L^-1 * L == I verified for {mat.n_bits} bits",
    )


def enumerate_gf2_candidates(
    row_bits: int,
    col_bits: int,
    profile: DeviceProfile,
    num_rows: int,
    row_cols: int,
    elem_bytes: int,
    vec_elems: int = 2,
    min_m_base: int = 0,
    top_k: int = 12,
) -> List[Tuple[CuTeSwizzle, BankConflictReport]]:
    """Enumerate CuTe GF(2) swizzles compatible with vec_elems alignment and rank by zero bank conflicts."""
    candidates: List[Tuple[CuTeSwizzle, BankConflictReport]] = []
    # Baseline identity
    ident = CuTeSwizzle(0, 0, 0, row_bits, col_bits)
    candidates.append((
        ident,
        simulate_shmem_bank_conflicts(ident, profile, num_rows, row_cols, row_cols, elem_bytes, vec_elems),
    ))

    for b in range(1, min(row_bits, col_bits - min_m_base) + 1):
        for m_base in range(min_m_base, col_bits - b + 1):
            for s_shift in range(0, row_bits - b + 1):
                swz = CuTeSwizzle(b, m_base, s_shift, row_bits, col_bits)
                rep = simulate_shmem_bank_conflicts(
                    swz, profile, num_rows, row_cols, row_cols, elem_bytes, vec_elems
                )
                candidates.append((swz, rep))

    candidates.sort(
        key=lambda item: (
            item[1].write_conflicts + item[1].read_conflicts,
            item[1].max_way_conflict,
            -item[1].avg_bank_efficiency,
            item[1].alu_xor_cost,
            item[0].b_bits,
        )
    )
    return candidates[:top_k]
