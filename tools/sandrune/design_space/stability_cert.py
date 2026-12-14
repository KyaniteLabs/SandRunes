"""
Theorem #325 (GDN/KDA Schur Contraction Certificate) + Crouzeix W(A) .kloop T-Pass Diagnostic.

Pure-Python stdlib matrix spectral analysis:
  - Real symmetric Jacobi eigensolver (eigenvalues & eigenvectors)
  - Spectral norm ||M||_2 = sqrt(lambda_max(M^T M))
  - General complex spectral radius rho(M) via complex Hessenberg + Wilkinson QR
  - Numerical radius bounds (w_lower, w_upper) for W(A) = max_theta lambda_max(H(theta)):
      * w_lower: multi-peak golden-section refinement across ALL local maxima of the
        Hermitian-part angle sweep (never a single raw peak)
      * w_upper: min(||A||_2, max_k f(theta_k) / cos(pi / M)) on uniform grid theta_k = 2*pi*k/M

Audits two concrete SandRunes stability surfaces:
  1. Surface 1 (GDN_DECAY): G = g * (I - beta * k k^T), ||k||_2 = 1.
     Eigenvalues are g (multiplicity d-1) and g * (1 - beta) (multiplicity 1).
     Exact non-expansion condition: |g| * max(1, |1 - beta|) <= 1 + tol.
     Note: |g| <= 1 and beta in [0, 2] is sufficient, NOT necessary (e.g., g = 0.5,
     beta = 2.5 gives ||G||_2 = 0.75 <= 1 and beta = 3.0 gives ||G||_2 = 1.0 <= 1,
     while beta = 3.2 gives ||G||_2 = 1.1 > 1).
  2. Surface 2 (KLOOP_CROUZEIX): Phi^T = (I + alpha * A)^T across T in {1, 2, 4, 8, 16}.
     Computes (w_lower, w_upper), rho(Phi), and ||Phi||_2, certifying three distinct properties:
       - is_asymptotically_stable: rho(Phi) < 1.0
       - is_crouzeix_power_bounded: w_upper(Phi) <= 1.0 (certifies uniform transient bound
         ||Phi^T||_2 <= 1 + sqrt(2) ~= 2.4142, NOT zero transient amplification)
       - is_norm_contractive: ||Phi||_2 <= 1.0 (certifies zero transient amplification <= 1.0).
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
import math
import sys
from typing import Any, Sequence

from ._common import (
    l2_norm,
    safe_norm2,
    validate_finite_float,
    validate_finite_matrix,
    validate_finite_vector,
    validate_nonempty_sequence,
    validate_positive_int,
)

CROUZEIX_PALENCIA_CONST = 1.0 + math.sqrt(2.0)
DEFAULT_T_PASSES = (1, 2, 4, 8, 16)
_BALANCE_EXP_LIMIT = 900


def mat_eye(n: int) -> list[list[float]]:
    """Return n x n real identity matrix."""
    dim = validate_positive_int(n, "n", minimum=1)
    return [[1.0 if i == j else 0.0 for j in range(dim)] for i in range(dim)]


def mat_transpose(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return transpose of a finite rectangular matrix."""
    rows = validate_finite_matrix(mat, "mat")
    m = len(rows)
    n = len(rows[0])
    return [[rows[r][c] for r in range(m)] for c in range(n)]


def mat_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    """Exact-sum matrix multiplication A @ B."""
    ma = validate_finite_matrix(a, "a")
    mb = validate_finite_matrix(b, "b")
    m = len(ma)
    k_a = len(ma[0])
    k_b = len(mb)
    n = len(mb[0])
    if k_a != k_b:
        raise ValueError(f"mat_mul dimension mismatch: {m}x{k_a} vs {k_b}x{n}")
    out: list[list[float]] = []
    for i in range(m):
        row_a = ma[i]
        out_row: list[float] = []
        for j in range(n):
            out_row.append(math.fsum(row_a[k] * mb[k][j] for k in range(k_a)))
        out.append(out_row)
    return out


def mat_pow(mat: Sequence[Sequence[float]], power: int) -> list[list[float]]:
    """Compute square matrix power M^power for integer power >= 0 via binary exponentiation."""
    m = validate_finite_matrix(mat, "mat", square=True)
    p = validate_positive_int(power, "power", minimum=0)
    n = len(m)
    res = mat_eye(n)
    base = [list(row) for row in m]
    exp = p
    while exp > 0:
        if exp & 1:
            res = mat_mul(res, base)
        exp >>= 1
        if exp > 0:
            base = mat_mul(base, base)
    return res


def _validate_solver_tol(tol: Any, label: str = "tol") -> float:
    """Validate solver convergence tolerance in (0.0, 1.0), rejecting bool/NaN/Inf."""
    tol_val = validate_finite_float(tol, label)
    if tol_val <= 0.0 or tol_val >= 1.0:
        raise ValueError(f"{label}: expected 0.0 < tol < 1.0, got {tol_val!r}")
    return tol_val


def symmetric_eigen(
    mat: Sequence[Sequence[float]],
    tol: float = 1e-15,
    max_sweeps: int = 80,
) -> tuple[list[float], list[list[float]]]:
    """
    Compute all eigenvalues (descending) and orthonormal eigenvectors (columns)
    of a real symmetric matrix via exact analytic formula for n <= 2 and
    cyclic Jacobi rotations (default tol <= 1e-15) for n >= 3.
    Raises RuntimeError if cyclic Jacobi fails to converge within max_sweeps.
    """
    tol_val = _validate_solver_tol(tol, "tol")
    sweeps = validate_positive_int(max_sweeps, "max_sweeps", minimum=1)
    m = validate_finite_matrix(mat, "mat", square=True)
    n = len(m)
    max_abs = max((abs(m[i][j]) for i in range(n) for j in range(n)), default=0.0)
    if max_abs == 0.0:
        return [0.0] * n, mat_eye(n)

    # Verify symmetry within tolerance before symmetrizing
    sym_tol = 1e-9 * max_abs
    for i in range(n):
        for j in range(i + 1, n):
            if abs(m[i][j] - m[j][i]) > sym_tol:
                raise ValueError(
                    f"symmetric_eigen requires symmetric matrix; "
                    f"M[{i}][{j}]={m[i][j]} != M[{j}][{i}]={m[j][i]}"
                )

    a = [[0.5 * m[i][j] + 0.5 * m[j][i] for j in range(n)] for i in range(n)]
    if n == 1:
        return [a[0][0]], mat_eye(1)

    if n == 2:
        a00 = a[0][0]
        a01 = a[0][1]
        a11 = a[1][1]
        if a01 == 0.0:
            if a00 >= a11:
                return [a00, a11], [[1.0, 0.0], [0.0, 1.0]]
            return [a11, a00], [[0.0, 1.0], [1.0, 0.0]]
        mid = 0.5 * a00 + 0.5 * a11
        half_diff = 0.5 * a00 - 0.5 * a11
        rad = math.hypot(half_diff, a01)
        lam1 = mid + rad
        lam2 = mid - rad
        if half_diff >= 0.0:
            u0 = half_diff + rad
            u1 = a01
        else:
            u0 = a01
            u1 = rad - half_diff
        u_norm = math.hypot(u0, u1)
        v0 = u0 / u_norm
        v1 = u1 / u_norm
        return [lam1, lam2], [[v0, -v1], [v1, v0]]

    v = mat_eye(n)
    thresh = tol_val * max_abs
    converged = False
    max_off = 0.0
    for _ in range(sweeps):
        max_off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                abs_apq = abs(apq)
                if abs_apq > max_off:
                    max_off = abs_apq
                if abs_apq <= thresh:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                hyp = math.hypot(1.0, tau)
                if tau >= 0.0:
                    t = 1.0 / (tau + hyp)
                else:
                    t = -1.0 / (-tau + hyp)
                c = 1.0 / math.hypot(1.0, t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for r in range(n):
                    if r != p and r != q:
                        arp = a[r][p]
                        arq = a[r][q]
                        nrp = c * arp - s * arq
                        nrq = s * arp + c * arq
                        a[r][p] = nrp
                        a[p][r] = nrp
                        a[r][q] = nrq
                        a[q][r] = nrq
                for r in range(n):
                    vrp = v[r][p]
                    vrq = v[r][q]
                    v[r][p] = c * vrp - s * vrq
                    v[r][q] = s * vrp + c * vrq
        if max_off <= thresh:
            converged = True
            break
        max_off = max(
            (abs(a[p][q]) for p in range(n - 1) for q in range(p + 1, n)),
            default=0.0,
        )
        if max_off <= thresh:
            converged = True
            break

    if not converged:
        raise RuntimeError(
            f"symmetric_eigen failed to converge within max_sweeps={sweeps} "
            f"(max_off={max_off!r}, thresh={thresh!r})"
        )

    pairs = [(a[i][i], [v[r][i] for r in range(n)]) for i in range(n)]
    pairs.sort(key=lambda pair: pair[0], reverse=True)
    evals = [p[0] for p in pairs]
    # Re-pack eigenvectors as n x n matrix where column i corresponds to evals[i]
    evecs = [[pairs[col][1][row] for col in range(n)] for row in range(n)]
    return evals, evecs


def symmetric_eigen_bounds(
    mat: Sequence[Sequence[float]],
    tol: float = 1e-15,
    max_sweeps: int = 80,
) -> tuple[list[float], list[list[float]], float]:
    """
    Compute symmetric eigenvalues/eigenvectors plus a rigorous Weyl + Ostrowski
    perturbation error bound:
      |lambda_k(M_sym) - evals[k]| <= ||A_sym - V diag(evals) V^T||_F
                                      + max|evals| * ||V^T V - I||_F
                                      + (n + 2) * eps_mach * ||A_sym||_F
                                      + ||0.5 * (M - M^T)||_F.
    """
    m = validate_finite_matrix(mat, "mat", square=True)
    n = len(m)
    evals, evecs = symmetric_eigen(m, tol=tol, max_sweeps=max_sweeps)
    a_sym = [[0.5 * m[i][j] + 0.5 * m[j][i] for j in range(n)] for i in range(n)]
    h_frob = safe_norm2([a_sym[i][j] for i in range(n) for j in range(n)])
    if h_frob == 0.0:
        return evals, evecs, 0.0

    asym_entries = [
        0.5 * m[i][j] - 0.5 * m[j][i]
        for i in range(n)
        for j in range(i + 1, n)
    ]
    asym_frob = math.sqrt(2.0) * safe_norm2(asym_entries) if asym_entries else 0.0

    recon_diffs = [
        a_sym[i][j] - math.fsum(evecs[i][k] * evals[k] * evecs[j][k] for k in range(n))
        for i in range(n)
        for j in range(n)
    ]
    recon_err = safe_norm2(recon_diffs)

    orth_diffs = [
        math.fsum(evecs[r][i] * evecs[r][j] for r in range(n)) - (1.0 if i == j else 0.0)
        for i in range(n)
        for j in range(n)
    ]
    orth_err = safe_norm2(orth_diffs)
    if orth_err >= 0.5:
        raise RuntimeError(
            f"symmetric_eigen_bounds: eigenvector matrix not orthonormal (orth_err={orth_err!r})"
        )

    max_abs_eval = max((abs(ev) for ev in evals), default=0.0)
    round_err = float(n + 2) * sys.float_info.epsilon * h_frob
    err_bound = recon_err + max_abs_eval * orth_err + round_err + asym_frob
    if not math.isfinite(err_bound):
        raise RuntimeError("symmetric_eigen_bounds: non-finite residual bound")
    return evals, evecs, err_bound


def spectral_norm_bounds(mat: Sequence[Sequence[float]]) -> tuple[float, float]:
    """Conservative certified bounds (snorm_lower, snorm_upper) on ||M||_2."""
    m = validate_finite_matrix(mat, "mat")
    m_frob = safe_norm2([v for row in m for v in row])
    if m_frob == 0.0:
        return 0.0, 0.0
    mt = mat_transpose(m)
    gram = mat_mul(mt, m)
    evals, _, err_bound = symmetric_eigen_bounds(gram)
    gram_round_err = sys.float_info.epsilon * (m_frob * m_frob)
    total_err = err_bound + gram_round_err
    eig_lo = max(0.0, evals[0] - total_err)
    eig_hi = max(0.0, evals[0] + total_err)
    snorm_lo = max(0.0, math.nextafter(math.sqrt(eig_lo), -math.inf)) if eig_lo > 0.0 else 0.0
    snorm_hi = math.nextafter(math.sqrt(eig_hi), math.inf) if eig_hi > 0.0 else 0.0
    return snorm_lo, snorm_hi


def spectral_norm(mat: Sequence[Sequence[float]]) -> float:
    """Spectral norm ||M||_2 = sqrt(lambda_max(M^T M))."""
    m = validate_finite_matrix(mat, "mat")
    mt = mat_transpose(m)
    gram = mat_mul(mt, m)
    evals, _ = symmetric_eigen(gram)
    return math.sqrt(max(0.0, evals[0]))


def _is_exact_symmetric(mat: Sequence[Sequence[float]]) -> bool:
    """Return True iff square matrix satisfies M[i][j] == M[j][i] for all i < j."""
    n = len(mat)
    return all(mat[i][j] == mat[j][i] for i in range(n) for j in range(i + 1, n))


def _is_exact_normal_fraction(mat: Sequence[Sequence[float]]) -> bool:
    """Return True iff square matrix satisfies M^T M == M M^T in exact rational arithmetic (n <= 8)."""
    n = len(mat)
    if n > 8:
        return False
    mf = [[Fraction(v) for v in row] for row in mat]
    for i in range(n):
        for j in range(i, n):
            lhs = sum(mf[k][i] * mf[k][j] for k in range(n))
            rhs = sum(mf[i][k] * mf[j][k] for k in range(n))
            if lhs != rhs:
                return False
    return True


def _dec_from_fraction(f: Fraction) -> Decimal:
    return Decimal(f.numerator) / Decimal(f.denominator)


def _eigenvalues_2x2_real(a: float, b: float, c: float, d: float) -> list[complex]:
    """Exact cancellation-free eigenvalues of real 2x2 matrix [[a, b], [c, d]]."""
    max_abs = max(abs(a), abs(b), abs(c), abs(d))
    if max_abs == 0.0:
        return [complex(0.0, 0.0), complex(0.0, 0.0)]
    if b == 0.0 or c == 0.0:
        return [complex(a, 0.0), complex(d, 0.0)]
    fa, fb, fc, fd = Fraction(a), Fraction(b), Fraction(c), Fraction(d)
    half_tr = (fa + fd) / 2
    half_diff = (fa - fd) / 2
    disc4 = half_diff * half_diff + fb * fc
    with localcontext() as ctx:
        ctx.prec = 100
        ht_dec = _dec_from_fraction(half_tr)
        if disc4 >= 0:
            root_dec = _dec_from_fraction(disc4).sqrt() if disc4 > 0 else Decimal(0)
            return [
                complex(float(ht_dec + root_dec), 0.0),
                complex(float(ht_dec - root_dec), 0.0),
            ]
        imag_dec = _dec_from_fraction(-disc4).sqrt()
        im = float(imag_dec)
        re = float(ht_dec)
        return [complex(re, im), complex(re, -im)]


def _eigenvalues_2x2_complex(
    a00: complex, a01: complex, a10: complex, a11: complex
) -> list[complex]:
    """Exact Fraction + 100-digit Decimal closed-form eigenvalues of a complex 2x2 matrix."""
    if a01 == 0.0 or a10 == 0.0:
        return [complex(a00), complex(a11)]
    ar0, ai0 = Fraction(a00.real), Fraction(a00.imag)
    ar1, ai1 = Fraction(a01.real), Fraction(a01.imag)
    br0, bi0 = Fraction(a10.real), Fraction(a10.imag)
    br1, bi1 = Fraction(a11.real), Fraction(a11.imag)
    ht_r = (ar0 + br1) / 2
    ht_i = (ai0 + bi1) / 2
    hd_r = (ar0 - br1) / 2
    hd_i = (ai0 - bi1) / 2
    disc_r = hd_r * hd_r - hd_i * hd_i + ar1 * br0 - ai1 * bi0
    disc_i = 2 * hd_r * hd_i + ar1 * bi0 + ai1 * br0
    with localcontext() as ctx:
        ctx.prec = 100
        htr_d = _dec_from_fraction(ht_r)
        hti_d = _dec_from_fraction(ht_i)
        dr_d = _dec_from_fraction(disc_r)
        di_d = _dec_from_fraction(disc_i)
        if disc_i == 0:
            if disc_r >= 0:
                sr = dr_d.sqrt() if disc_r > 0 else Decimal(0)
                si = Decimal(0)
            else:
                sr = Decimal(0)
                si = (-dr_d).sqrt()
        else:
            rad = (dr_d * dr_d + di_d * di_d).sqrt()
            two = Decimal(2)
            if disc_r >= 0:
                sr = ((rad + dr_d) / two).sqrt()
                si = di_d / (two * sr)
            else:
                si_mag = ((rad - dr_d) / two).sqrt()
                si = si_mag if disc_i > 0 else -si_mag
                sr = abs(di_d) / (two * si_mag)
        return [
            complex(float(htr_d + sr), float(hti_d + si)),
            complex(float(htr_d - sr), float(hti_d - si)),
        ]


def _tarjan_scc_blocks(mat: Sequence[Sequence[float]]) -> list[list[int]]:
    """
    Partition directed sparsity graph (mat[i][j] != 0.0) into strongly connected
    components via iterative Tarjan's algorithm so block-reducible / permuted
    matrices decompose cleanly before Hessenberg + QR.
    """
    n = len(mat)
    adj = [
        [w for w in range(n) if mat[v][w] != 0.0 and w != v]
        for v in range(n)
    ]
    index = 0
    indices = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    tarjan_stack: list[int] = []
    sccs: list[list[int]] = []

    for start in range(n):
        if indices[start] != -1:
            continue
        call_stack: list[tuple[int, int]] = [(start, 0)]
        indices[start] = index
        lowlink[start] = index
        index += 1
        tarjan_stack.append(start)
        on_stack[start] = True
        while call_stack:
            v, next_pos = call_stack[-1]
            nbrs = adj[v]
            if next_pos < len(nbrs):
                call_stack[-1] = (v, next_pos + 1)
                w = nbrs[next_pos]
                if indices[w] == -1:
                    indices[w] = index
                    lowlink[w] = index
                    index += 1
                    tarjan_stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[int] = []
                    while True:
                        node = tarjan_stack.pop()
                        on_stack[node] = False
                        comp.append(node)
                        if node == v:
                            break
                    comp.sort()
                    sccs.append(comp)
    return sccs


def _balance_radix2(mat: Sequence[Sequence[float]], max_sweeps: int = 256) -> list[list[float]]:
    """
    Exact power-of-2 Parlett-Reinsch diagonal similarity balancing (M -> D^-1 M D)
    using binary-exponent shifts only (zero mantissa rounding error) to expose
    tiny cyclic / permutation couplings before Hessenberg + QR.
    """
    n = len(mat)
    a = [list(row) for row in mat]
    scale_exp = [0] * n
    for _ in range(max_sweeps):
        converged = True
        for i in range(n):
            c_orig = math.fsum(abs(a[j][i]) for j in range(n) if j != i)
            r_orig = math.fsum(abs(a[i][j]) for j in range(n) if j != i)
            if c_orig == 0.0 or r_orig == 0.0:
                continue
            if not (math.isfinite(c_orig) and math.isfinite(r_orig)):
                continue
            s_orig = c_orig + r_orig
            mc, ec = math.frexp(c_orig)
            mr, er = math.frexp(r_orig)
            log2_r = float(er) + math.log2(mr)
            log2_c = float(ec) + math.log2(mc)
            f_exp = int(round(0.5 * (log2_r - log2_c)))
            if f_exp == 0:
                continue
            f_exp = max(-400, min(400, f_exp))
            if max(abs(ec + f_exp), abs(er - f_exp)) > _BALANCE_EXP_LIMIT:
                continue
            new_exp = scale_exp[i] + f_exp
            if abs(new_exp) > _BALANCE_EXP_LIMIT:
                continue
            try:
                c_new = math.ldexp(c_orig, f_exp)
                r_new = math.ldexp(r_orig, -f_exp)
            except OverflowError:
                continue
            if not (math.isfinite(c_new) and math.isfinite(r_new)):
                continue
            if (c_new + r_new) >= 0.95 * s_orig:
                continue
            try:
                updates = [
                    (other, math.ldexp(a[i][other], -f_exp), math.ldexp(a[other][i], f_exp))
                    for other in range(n) if other != i
                ]
                if any(
                    math.ldexp(row_value, f_exp) != a[i][other]
                    or math.ldexp(col_value, -f_exp) != a[other][i]
                    for other, row_value, col_value in updates
                ):
                    continue
            except OverflowError:
                continue
            converged = False
            scale_exp[i] = new_exp
            for other, row_value, col_value in updates:
                a[i][other] = row_value
                a[other][i] = col_value
        if converged:
            break
    return a


def _spectral_radius_2x2_real_exact(a: float, b: float, c: float, d: float) -> tuple[float, float]:
    """
    Cancellation-free certified (rho_lower, rho_upper) bounds for real 2x2 matrix [[a, b], [c, d]]
    verified in exact Fraction + 100-digit Decimal arithmetic.
    """
    fa, fb, fc, fd = Fraction(a), Fraction(b), Fraction(c), Fraction(d)
    half_tr = (fa + fd) / 2
    half_diff = (fa - fd) / 2
    disc4 = half_diff * half_diff + fb * fc
    det = fa * fd - fb * fc

    with localcontext() as ctx:
        ctx.prec = 100
        if disc4 >= 0:
            root_dec = _dec_from_fraction(disc4).sqrt() if disc4 > 0 else Decimal(0)
            rho_dec = abs(_dec_from_fraction(half_tr)) + root_dec
        else:
            rho_dec = _dec_from_fraction(det).sqrt() if det > 0 else Decimal(0)

    if rho_dec == 0:
        return 0.0, 0.0
    rho_est = float(rho_dec)
    if not math.isfinite(rho_est):
        raise ValueError(f"Non-finite 2x2 spectral radius estimate: {rho_est!r}")

    def _rho_gt_float(val: float) -> bool:
        if val <= 0.0:
            return rho_dec > 0
        fv = Fraction(val)
        if disc4 >= 0:
            aht = abs(half_tr)
            if aht > fv:
                return True
            gap = fv - aht
            return disc4 > gap * gap
        return det > fv * fv

    def _rho_lt_float(val: float) -> bool:
        if val <= 0.0:
            return False
        fv = Fraction(val)
        if disc4 >= 0:
            aht = abs(half_tr)
            if aht >= fv:
                return False
            gap = fv - aht
            return disc4 < gap * gap
        return det < fv * fv

    rho_lo = rho_est
    if not _rho_gt_float(rho_lo) and _rho_lt_float(rho_lo):
        rho_lo = max(0.0, math.nextafter(rho_lo, -math.inf))

    rho_hi = rho_est
    if _rho_gt_float(rho_hi):
        rho_hi = math.nextafter(rho_hi, math.inf)

    if not _rho_lt_float(1.0) and rho_hi < 1.0:
        rho_hi = 1.0
    if not _rho_gt_float(1.0) and not _rho_lt_float(1.0):
        # Exact mathematical rho == 1.0
        rho_lo = min(rho_lo, 1.0)
        rho_hi = max(rho_hi, 1.0)

    rho_lo = max(0.0, min(rho_lo, rho_hi))
    return rho_lo, rho_hi


def _hessenberg_complex(mat: Sequence[Sequence[float]]) -> list[list[complex]]:
    """Reduce square real matrix to complex upper Hessenberg form via Householder reflectors."""
    m = validate_finite_matrix(mat, "mat", square=True)
    n = len(m)
    h = [[complex(val, 0.0) for val in row] for row in m]
    for k in range(n - 2):
        # Preserve small subdiagonal couplings unless lower entries require elimination
        if all(h[i][k] == 0.0 for i in range(k + 2, n)):
            continue
        col = [h[i][k] for i in range(k + 1, n)]
        norm_x = math.hypot(*(abs(entry) for entry in col))
        if norm_x == 0.0:
            continue
        x0 = col[0]
        phase = x0 / abs(x0) if abs(x0) > 0.0 else complex(1.0, 0.0)
        u0 = x0 + phase * norm_x
        u = [u0] + col[1:]
        u_norm = math.hypot(*(abs(entry) for entry in u))
        if u_norm == 0.0:
            continue
        u = [z / u_norm for z in u]
        # Left multiply: H[k+1:, k:] -= 2 u (u^* H[k+1:, k:])
        for j in range(k, n):
            dot = sum(u[i].conjugate() * h[k + 1 + i][j] for i in range(len(u)))
            for i in range(len(u)):
                h[k + 1 + i][j] -= 2.0 * u[i] * dot
        # Right multiply: H[:, k+1:] -= 2 (H[:, k+1:] u) u^*
        for i in range(n):
            dot = sum(h[i][k + 1 + j] * u[j] for j in range(len(u)))
            for j in range(len(u)):
                h[i][k + 1 + j] -= 2.0 * dot * u[j].conjugate()
        for i in range(k + 2, n):
            h[i][k] = complex(0.0, 0.0)
    return h


def complex_eigenvalues(
    mat: Sequence[Sequence[float]],
    max_iters: int = 400,
    tol: float = 1e-15,
) -> list[complex]:
    """
    Compute all eigenvalues of a general real square matrix.
    Decomposes block-reducible/permuted sparsity components via Tarjan SCC,
    specializes symmetric matrices and cancellation-free exact 2x2 blocks,
    applies exact radix-2 similarity balancing to irreducible blocks (n >= 3),
    and runs complex Hessenberg + Wilkinson-shifted QR with full upper-right
    Ahues-Tisseur coupling deflation guards.
    Raises RuntimeError if QR fails to deflate within max_iters.
    """
    iters = validate_positive_int(max_iters, "max_iters", minimum=1)
    tol_val = _validate_solver_tol(tol, "tol")
    m = validate_finite_matrix(mat, "mat", square=True)
    n = len(m)
    if n == 1:
        return [complex(m[0][0], 0.0)]
    if _is_exact_symmetric(m):
        evals, _ = symmetric_eigen(m, tol=tol_val)
        return [complex(ev, 0.0) for ev in evals]
    if n == 2:
        return _eigenvalues_2x2_real(m[0][0], m[0][1], m[1][0], m[1][1])

    sccs = _tarjan_scc_blocks(m)
    if len(sccs) > 1:
        block_eigs: list[complex] = []
        for comp in sccs:
            sub = [[m[i][j] for j in comp] for i in comp]
            block_eigs.extend(complex_eigenvalues(sub, max_iters=iters, tol=tol_val))
        return block_eigs

    magnitudes = [abs(value) for row in m for value in row if value]
    smallest = math.frexp(min(magnitudes))[1]
    largest = math.frexp(max(magnitudes))[1]
    exponent = (smallest + largest) // 2 if largest - smallest <= 2 * _BALANCE_EXP_LIMIT else 0
    scaled = [[math.ldexp(value, -exponent) for value in row] for row in m]
    roots = _irreducible_eigenvalues(scaled, iters, tol_val)
    return [complex(math.ldexp(root.real, exponent), math.ldexp(root.imag, exponent)) for root in roots]


def _irreducible_eigenvalues(
    matrix: list[list[float]], iters: int, tol_val: float
) -> list[complex]:
    n = len(matrix)
    mb = _balance_radix2(matrix)
    if _is_exact_symmetric(mb):
        evals, _ = symmetric_eigen(mb, tol=tol_val)
        return [complex(ev, 0.0) for ev in evals]

    m_frob = safe_norm2([v for row in mb for v in row])
    if m_frob == 0.0:
        return [complex(0.0, 0.0)] * n
    h = _hessenberg_complex(mb)
    eigs: list[complex] = []
    blocks: list[tuple[int, int]] = [(0, n - 1)]
    while blocks:
        lo, hi = blocks.pop()
        it = 0
        while hi >= lo:
            if hi == lo:
                eigs.append(h[lo][lo])
                break
            if hi == lo + 1:
                eigs.extend(_eigenvalues_2x2_complex(h[lo][lo], h[lo][hi], h[hi][lo], h[hi][hi]))
                break

            split_idx = -1
            for k in range(hi, lo, -1):
                subdiag = h[k][k - 1]
                if not (math.isfinite(subdiag.real) and math.isfinite(subdiag.imag)):
                    raise RuntimeError(
                        f"complex_eigenvalues encountered non-finite subdiagonal at k={k}"
                    )
                if abs(subdiag) == 0.0:
                    split_idx = k
                    break
                diag_scale = abs(h[k - 1][k - 1]) + abs(h[k][k])
                deflate_scale = max(diag_scale, 1e-16 * m_frob)
                if abs(subdiag) <= tol_val * deflate_scale:
                    # Guard against premature deflation across full upper-right block [lo..k-1, k..hi]
                    max_ur = 0.0
                    for r_idx in range(lo, k):
                        for c_idx in range(k, hi + 1):
                            val_abs = abs(h[r_idx][c_idx])
                            if val_abs > max_ur:
                                max_ur = val_abs
                    if (abs(subdiag) / m_frob) * (max_ur / m_frob) <= tol_val ** 2:
                        split_idx = k
                        break

            if split_idx != -1:
                h[split_idx][split_idx - 1] = complex(0.0, 0.0)
                if split_idx == hi:
                    eigs.append(h[hi][hi])
                    hi -= 1
                    it = 0
                    continue
                blocks.append((lo, split_idx - 1))
                lo = split_idx
                it = 0
                continue

            if it >= iters:
                raise RuntimeError(
                    f"complex_eigenvalues failed to converge at subproblem [{lo}..{hi}] "
                    f"within max_iters={iters} (|subdiag|={abs(h[hi][hi - 1])!r})"
                )

            # Exact Wilkinson shift from trailing 2x2
            if it > 0 and it % 12 == 0:
                shift = complex(abs(h[hi][hi - 1]) * 0.75, abs(h[hi][hi - 1]) * 0.5)
            else:
                l1, l2 = _eigenvalues_2x2_complex(
                    h[hi - 1][hi - 1], h[hi - 1][hi], h[hi][hi - 1], h[hi][hi]
                )
                shift = l1 if abs(l1 - h[hi][hi]) <= abs(l2 - h[hi][hi]) else l2

            for i in range(lo, hi + 1):
                h[i][i] -= shift

            # Givens QR step on active upper Hessenberg subblock H[lo..hi, lo..hi]
            cs: list[complex] = []
            ss: list[complex] = []
            for i in range(lo, hi):
                x = h[i][i]
                y = h[i + 1][i]
                r = math.hypot(abs(x), abs(y))
                if r <= 1e-30 * m_frob:
                    c = complex(1.0, 0.0)
                    s = complex(0.0, 0.0)
                else:
                    c = x / r
                    s = y / r
                cs.append(c)
                ss.append(s)
                for j in range(i, hi + 1):
                    t1 = c.conjugate() * h[i][j] + s.conjugate() * h[i + 1][j]
                    t2 = -s * h[i][j] + c * h[i + 1][j]
                    h[i][j] = t1
                    h[i + 1][j] = t2

            for idx_g, i in enumerate(range(lo, hi)):
                c = cs[idx_g]
                s = ss[idx_g]
                for j in range(lo, min(hi + 1, i + 2)):
                    t1 = h[j][i] * c + h[j][i + 1] * s
                    t2 = -h[j][i] * s.conjugate() + h[j][i + 1] * c.conjugate()
                    h[j][i] = t1
                    h[j][i + 1] = t2

            for i in range(lo, hi + 1):
                h[i][i] += shift
            it += 1

    return eigs


def _fraction_is_spd(mat_frac: list[list[Fraction]]) -> bool:
    """Exact LDL^T positive-definiteness check over rational numbers (zero rounding error)."""
    n = len(mat_frac)
    if n == 0:
        return False
    l_mat = [[Fraction(0)] * n for _ in range(n)]
    d_vec = [Fraction(0)] * n
    for j in range(n):
        s = mat_frac[j][j] - sum(l_mat[j][k] * l_mat[j][k] * d_vec[k] for k in range(j))
        if s <= 0:
            return False
        d_vec[j] = s
        l_mat[j][j] = Fraction(1)
        for i in range(j + 1, n):
            if mat_frac[i][j] != mat_frac[j][i]:
                return False
            num = mat_frac[i][j] - sum(l_mat[i][k] * l_mat[j][k] * d_vec[k] for k in range(j))
            l_mat[i][j] = num / s
    return True


def _mat_mul_fraction(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(a)
    return [
        [sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)]
        for i in range(n)
    ]


def _lyapunov_certified_rho_upper(
    mat: list[list[float]], m_frob: float
) -> float | None:
    """
    Construct and independently certify a discrete-time Lyapunov witness P > 0 such that
    r^2 P - M^T P M > 0 for some r < 1. Returns certified r < 1.0, or None (fail closed).
    """
    n = len(mat)
    p_cur = mat_eye(n)
    m_pow = [list(row) for row in mat]

    for _ in range(16):
        pow_frob = safe_norm2([v for row in m_pow for v in row])
        if pow_frob > 1e20 or not math.isfinite(pow_frob):
            return None
        mt_p_m = mat_mul(mat_transpose(m_pow), mat_mul(p_cur, m_pow))
        p_next = [
            [p_cur[i][j] + mt_p_m[i][j] for j in range(n)]
            for i in range(n)
        ]
        p_frob = safe_norm2([v for row in p_next for v in row])
        if p_frob > 1e40 or not math.isfinite(p_frob):
            return None
        p_cur = p_next
        if pow_frob < 1e-12:
            break
        m_next = mat_mul(m_pow, m_pow)
        if any(not math.isfinite(v) for row in m_next for v in row):
            return None
        m_pow = m_next

    p_frob = safe_norm2([v for row in p_cur for v in row])
    if p_frob <= 0.0 or not math.isfinite(p_frob):
        return None
    p_norm = [
        [0.5 * (p_cur[i][j] + p_cur[j][i]) / p_frob for j in range(n)]
        for i in range(n)
    ]
    if any(not math.isfinite(v) for row in p_norm for v in row):
        return None

    if n <= 6:
        scale_bits = 36
        scale_int = 1 << scale_bits
        p_frac = [[Fraction(0)] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                q_int = int(round(p_norm[i][j] * float(scale_int)))
                val_f = Fraction(q_int, scale_int)
                p_frac[i][j] = val_f
                p_frac[j][i] = val_f
        if not _fraction_is_spd(p_frac):
            return None
        m_frac = [[Fraction(v) for v in row] for row in mat]
        mt_frac = [[m_frac[j][i] for j in range(n)] for i in range(n)]
        g_frac = _mat_mul_fraction(mt_frac, _mat_mul_fraction(p_frac, m_frac))
        q_frac = [[p_frac[i][j] - g_frac[i][j] for j in range(n)] for i in range(n)]
        if not _fraction_is_spd(q_frac):
            return None

        # Quantitative upper bound r < 1 verified in exact Fraction LDL^T
        p_fl = [[float(p_frac[i][j]) for j in range(n)] for i in range(n)]
        q_fl = [[float(q_frac[i][j]) for j in range(n)] for i in range(n)]
        p_ev, _, p_err = symmetric_eigen_bounds(p_fl)
        q_ev, _, q_err = symmetric_eigen_bounds(q_fl)
        p_hi = p_ev[0] + p_err
        q_lo = max(0.0, q_ev[-1] - q_err)
        est = (
            math.sqrt(max(0.0, 1.0 - (q_lo / p_hi)))
            if (p_hi > 0.0 and q_lo > 0.0)
            else 1.0
        )
        cands: list[Fraction] = []
        for margin in (1e-12, 1e-9, 1e-6, 1e-3):
            r_fl = est + margin
            if r_fl < 1.0:
                cands.append(Fraction(math.ceil(r_fl * float(1 << 24)), 1 << 24))
        cands.append(Fraction((1 << 32) - 1, 1 << 32))
        cands.append(Fraction((1 << 44) - 1, 1 << 44))
        for r_cand in sorted(set(cands)):
            if not (Fraction(0) <= r_cand < Fraction(1)):
                continue
            r2 = r_cand * r_cand
            q_r = [[r2 * p_frac[i][j] - g_frac[i][j] for j in range(n)] for i in range(n)]
            if _fraction_is_spd(q_r):
                r_out = math.nextafter(float(r_cand), math.inf)
                if r_out < 1.0:
                    return r_out
                return float(r_cand)
        return None

    # Conservative floating-point Lyapunov verification for n > 6
    p_ev, _, p_err = symmetric_eigen_bounds(p_norm)
    mt_pm_f = mat_mul(mat_transpose(mat), mat_mul(p_norm, mat))
    q_norm = [
        [
            0.5 * ((p_norm[i][j] - mt_pm_f[i][j]) + (p_norm[j][i] - mt_pm_f[j][i]))
            for j in range(n)
        ]
        for i in range(n)
    ]
    q_ev, _, q_err = symmetric_eigen_bounds(q_norm)
    p_norm_frob = safe_norm2([v for row in p_norm for v in row])
    mm_err = float(4 * n + 8) * sys.float_info.epsilon * (1.0 + m_frob * m_frob) * p_norm_frob
    p_min_lo = p_ev[-1] - p_err
    p_max_hi = p_ev[0] + p_err
    q_min_lo = q_ev[-1] - q_err - mm_err
    if p_min_lo > 0.0 and p_max_hi > 0.0 and q_min_lo > 0.0:
        r_hi = math.nextafter(math.sqrt(max(0.0, 1.0 - q_min_lo / p_max_hi)), math.inf)
        if r_hi < 1.0:
            return r_hi
    return None


def _trace_power_rho_lower(mat: list[list[float]], m_frob: float, rho_hi: float) -> float:
    """Proved lower bound rho(M) >= max_k (|tr(M^k)| / n)^(1/k) over k in {1, 2}."""
    n = len(mat)
    if n <= 8:
        mf = [[Fraction(v) for v in row] for row in mat]
        tr1 = abs(sum(mf[i][i] for i in range(n))) / n
        tr2 = abs(sum(mf[i][k] * mf[k][i] for i in range(n) for k in range(n))) / n
        best = float(tr1)
        if tr2 > 0:
            with localcontext() as ctx:
                ctx.prec = 80
                b2 = float(_dec_from_fraction(tr2).sqrt())
            best = max(best, b2)
        return max(0.0, min(math.nextafter(best, -math.inf) if best > 0.0 else 0.0, rho_hi))

    tr1_f = abs(math.fsum(mat[i][i] for i in range(n))) / float(n)
    err1 = float(n) * sys.float_info.epsilon * m_frob
    lo = max(0.0, tr1_f - err1)
    tr2_f = abs(math.fsum(mat[i][k] * mat[k][i] for i in range(n) for k in range(n))) / float(n)
    err2 = float(2 * n) * sys.float_info.epsilon * (m_frob * m_frob)
    if tr2_f > err2:
        lo = max(lo, math.sqrt(tr2_f - err2))
    return max(0.0, min(lo, rho_hi))


def spectral_radius_bounds(mat: Sequence[Sequence[float]]) -> tuple[float, float]:
    """
    Conservative certified lower and upper bounds (rho_lower, rho_upper) on spectral radius rho(M).
    - Exact symmetric matrices: Weyl bounds from symmetric_eigen_bounds().
    - 2x2 real matrices: exact Fraction + 100-digit Decimal brackets (zero cancellation).
    - Exact normal matrices (M^T M == M M^T): exact equality rho(M) == ||M||_2.
    - General nonsymmetric matrices (n >= 3): discrete-time Lyapunov rational/residual certification
      failing closed to certified spectral_norm_bounds upper bound if stability cannot be proved.
    """
    m = validate_finite_matrix(mat, "mat", square=True)
    n = len(m)
    m_frob = safe_norm2([v for row in m for v in row])
    if m_frob == 0.0:
        return 0.0, 0.0

    if _is_exact_symmetric(m):
        evals, _, err_bound = symmetric_eigen_bounds(m)
        max_abs_ev = max(abs(ev) for ev in evals)
        rho_lo = max(0.0, max_abs_ev - err_bound)
        rho_hi = max_abs_ev + err_bound
        return rho_lo, rho_hi

    if n == 2:
        return _spectral_radius_2x2_real_exact(m[0][0], m[0][1], m[1][0], m[1][1])

    if _is_exact_normal_fraction(m):
        return spectral_norm_bounds(m)

    _, snorm_hi = spectral_norm_bounds(m)
    lyap_hi = _lyapunov_certified_rho_upper(m, m_frob)
    rho_hi = min(snorm_hi, lyap_hi) if (lyap_hi is not None and lyap_hi < snorm_hi) else snorm_hi
    rho_lo = _trace_power_rho_lower(m, m_frob, rho_hi)
    return rho_lo, rho_hi


def spectral_radius(mat: Sequence[Sequence[float]]) -> float:
    """Spectral radius rho(M) = max_i |lambda_i(M)|."""
    m = validate_finite_matrix(mat, "mat", square=True)
    if _is_exact_symmetric(m):
        evals, _ = symmetric_eigen(m)
        return max(abs(ev) for ev in evals)
    eigs = complex_eigenvalues(m)
    return max(abs(z) for z in eigs)


def _hermitian_part_max_eval_bounds(
    sym_part: list[list[float]],
    skew_part: list[list[float]],
    theta: float,
    a_frob: float,
) -> tuple[float, float]:
    """
    Compute certified (lambda_max_lower, lambda_max_upper) of
    cos(theta)*S + i*sin(theta)*K using the 2n x 2n real symmetric embedding.
    """
    n = len(sym_part)
    ct = math.cos(theta)
    st = math.sin(theta)
    emb = [[0.0] * (2 * n) for _ in range(2 * n)]
    for i in range(n):
        for j in range(n):
            c_ij = ct * sym_part[i][j]
            d_ij = st * skew_part[i][j]
            emb[i][j] = c_ij
            emb[n + i][n + j] = c_ij
            emb[i][n + j] = -d_ij
            emb[n + i][j] = d_ij
    evals, _, err_bound = symmetric_eigen_bounds(emb)
    trig_round = 4.0 * sys.float_info.epsilon * a_frob
    total_err = err_bound + trig_round
    return evals[0] - total_err, evals[0] + total_err


def _hermitian_part_max_eval(
    sym_part: list[list[float]],
    skew_part: list[list[float]],
    theta: float,
) -> float:
    """
    Compute lambda_max(cos(theta)*S + i*sin(theta)*K) using the 2n x 2n real symmetric
    embedding [[cos(theta)*S, -sin(theta)*K], [sin(theta)*K, cos(theta)*S]].
    """
    n = len(sym_part)
    ct = math.cos(theta)
    st = math.sin(theta)
    emb = [[0.0] * (2 * n) for _ in range(2 * n)]
    for i in range(n):
        for j in range(n):
            c_ij = ct * sym_part[i][j]
            d_ij = st * skew_part[i][j]
            emb[i][j] = c_ij
            emb[n + i][n + j] = c_ij
            emb[i][n + j] = -d_ij
            emb[n + i][j] = d_ij
    evals, _ = symmetric_eigen(emb)
    return evals[0]


def _golden_refine_peak_lower(
    sym_part: list[list[float]],
    skew_part: list[list[float]],
    lo: float,
    hi: float,
    a_frob: float,
    iters: int = 40,
) -> float:
    """Refine a lower bound on local maximum of lambda_max(H(theta)) on [lo, hi]."""
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    x1 = hi - phi * (hi - lo)
    x2 = lo + phi * (hi - lo)
    f1, _ = _hermitian_part_max_eval_bounds(sym_part, skew_part, x1, a_frob)
    f2, _ = _hermitian_part_max_eval_bounds(sym_part, skew_part, x2, a_frob)
    for _ in range(iters):
        if f1 < f2:
            lo = x1
            x1 = x2
            f1 = f2
            x2 = lo + phi * (hi - lo)
            f2, _ = _hermitian_part_max_eval_bounds(sym_part, skew_part, x2, a_frob)
        else:
            hi = x2
            x2 = x1
            f2 = f1
            x1 = hi - phi * (hi - lo)
            f1, _ = _hermitian_part_max_eval_bounds(sym_part, skew_part, x1, a_frob)
    f_mid, _ = _hermitian_part_max_eval_bounds(sym_part, skew_part, 0.5 * (lo + hi), a_frob)
    return max(f1, f2, f_mid)


def numerical_radius_bounds(
    mat: Sequence[Sequence[float]],
    n_angles: int = 180,
    tol: float = 1e-9,
) -> tuple[float, float]:
    """
    Compute certified numerical radius bounds (w_lower, w_upper) for W(A) = max_theta f(theta):
      - w_lower: multi-peak golden-section refinement across ALL circular-grid local maxima
        using rigorous Weyl lower bounds at each evaluation.
      - w_upper: proved upper bound min(snorm_upper, max_k f_upper(theta_k) / cos(pi / M)) on
        the uniform grid theta_k = 2*pi*k / M (M >= 16) with residual accounting.
    Verifies spectral consistency w_lower + tol >= rho_lower and w_upper >= max(w_lower, rho_lower),
    raising RuntimeError on inconsistent spectra.
    """
    a = validate_finite_matrix(mat, "mat", square=True)
    n = len(a)
    angles = validate_positive_int(n_angles, "n_angles", minimum=16)
    tol_val = _validate_solver_tol(tol, "tol")

    a_frob = safe_norm2([v for row in a for v in row])
    if a_frob == 0.0:
        return 0.0, 0.0

    sym_part = [[0.5 * a[i][j] + 0.5 * a[j][i] for j in range(n)] for i in range(n)]
    skew_part = [[0.5 * a[i][j] - 0.5 * a[j][i] for j in range(n)] for i in range(n)]

    step = (2.0 * math.pi) / float(angles)
    grid_bounds = [
        _hermitian_part_max_eval_bounds(sym_part, skew_part, float(k) * step, a_frob)
        for k in range(angles)
    ]
    grid_vals_lo = [lo for lo, _ in grid_bounds]
    grid_vals_hi = [hi for _, hi in grid_bounds]
    grid_max_lo = max(grid_vals_lo)
    grid_max_hi = max(grid_vals_hi)
    best_idx = grid_vals_lo.index(grid_max_lo)

    peak_indices: list[int] = []
    for k in range(angles):
        prev_v = grid_vals_lo[(k - 1) % angles]
        cur_v = grid_vals_lo[k]
        next_v = grid_vals_lo[(k + 1) % angles]
        if cur_v >= prev_v and cur_v >= next_v and not (cur_v == prev_v and cur_v == next_v):
            peak_indices.append(k)
    if best_idx not in peak_indices:
        peak_indices.append(best_idx)

    refined_max_lo = grid_max_lo
    for k in peak_indices:
        center = float(k) * step
        val_lo = _golden_refine_peak_lower(
            sym_part, skew_part, center - step, center + step, a_frob
        )
        if val_lo > refined_max_lo:
            refined_max_lo = val_lo

    w_lower = max(0.0, grid_max_lo, refined_max_lo)
    _, snorm_upper = spectral_norm_bounds(a)
    rho_lower, _ = spectral_radius_bounds(a)
    cos_half = math.cos(math.pi / float(angles))
    grid_upper = (
        math.nextafter(max(0.0, grid_max_hi) / cos_half, math.inf)
        if grid_max_hi > 0.0
        else 0.0
    )
    w_upper = min(snorm_upper, grid_upper)

    if w_lower + tol_val < rho_lower:
        raise RuntimeError(
            f"numerical_radius_bounds inconsistent: w_lower={w_lower!r} < rho_lower={rho_lower!r} (tol={tol_val!r})"
        )
    if w_upper < max(w_lower, rho_lower):
        raise RuntimeError(
            f"numerical_radius_bounds inconsistent: w_upper={w_upper!r} < max(w_lower={w_lower!r}, rho_lower={rho_lower!r})"
        )

    w_lower = max(w_lower, rho_lower)
    w_upper = max(w_upper, w_lower)
    return w_lower, w_upper


def numerical_radius(
    mat: Sequence[Sequence[float]],
    n_angles: int = 180,
    tol: float = 1e-9,
) -> float:
    """
    Multi-peak refined lower bound w_lower on W(A) = max_{||v||=1} |v^* A v|.
    For safety decisions and certified upper bounds, use numerical_radius_bounds().
    """
    w_lower, _ = numerical_radius_bounds(mat, n_angles=n_angles, tol=tol)
    return w_lower


def gdn_exact_spectral_norm(g: float, beta: float) -> float:
    """Analytic spectral norm ||g * (I - beta * k k^T)||_2 = |g| * max(1, |1 - beta|) for ||k||_2=1."""
    gf = validate_finite_float(g, "g")
    bf = validate_finite_float(beta, "beta")
    return abs(gf) * max(1.0, abs(1.0 - bf))


def is_gdn_contractive(g: float, beta: float, tol: float = 1e-12) -> bool:
    """
    Exact non-expansion predicate for G = g * (I - beta * k k^T) (||k||_2 = 1):
      abs(g) * max(1.0, abs(1.0 - beta)) <= 1.0 + tol.
    Note: |g| <= 1 and beta in [0, 2] is sufficient, NOT necessary (e.g. g=0.5, beta in [2, 3]).
    """
    tf = validate_finite_float(tol, "tol")
    if tf < 0.0:
        raise ValueError(f"tol must be >= 0.0, got {tf!r}")
    return gdn_exact_spectral_norm(g, beta) <= 1.0 + tf


def certify_transition_stability(
    phi: Sequence[Sequence[float]],
    n_angles: int = 180,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """
    Certify three distinct stability properties of a linear transition Phi strictly fail-closed:
      1. is_asymptotically_stable: rho_upper(Phi) < 1.0
      2. is_crouzeix_power_bounded: w_upper(Phi) <= 1.0 (uniform transient bound <= 1 + sqrt(2))
      3. is_norm_contractive: spectral_norm_upper(Phi) <= 1.0 (zero transient amplification <= 1.0)
    """
    w_lower, w_upper = numerical_radius_bounds(phi, n_angles=n_angles, tol=tol)
    rho = spectral_radius(phi)
    rho_lower, rho_upper = spectral_radius_bounds(phi)
    snorm = spectral_norm(phi)
    snorm_lower, snorm_upper = spectral_norm_bounds(phi)

    is_asymp = bool(rho_upper < 1.0)
    is_crouzeix = bool(w_upper <= 1.0)
    is_contractive = bool(snorm_upper <= 1.0)

    straddles_asymp = bool(rho_lower < 1.0 <= rho_upper)
    straddles_crouzeix = bool(w_lower <= 1.0 < w_upper)
    straddles_contractive = bool(snorm_lower <= 1.0 < snorm_upper)
    uncertainty_straddles = bool(
        straddles_asymp or straddles_crouzeix or straddles_contractive
    )
    if uncertainty_straddles:
        cert_status = "INDETERMINATE_FAIL_CLOSED"
    elif is_asymp and is_crouzeix:
        cert_status = "CERTIFIED_PASS"
    else:
        cert_status = "CERTIFIED_FAIL"

    return {
        "W_lower": w_lower,
        "W_upper": w_upper,
        "w_lower": w_lower,
        "w_upper": w_upper,
        "rho": rho,
        "rho_lower": rho_lower,
        "rho_upper": rho_upper,
        "spectral_norm": snorm,
        "spectral_norm_lower": snorm_lower,
        "spectral_norm_upper": snorm_upper,
        "crouzeix_constant": CROUZEIX_PALENCIA_CONST,
        "crouzeix_uniform_bound": CROUZEIX_PALENCIA_CONST if is_crouzeix else None,
        "is_asymptotically_stable": is_asymp,
        "is_crouzeix_power_bounded": is_crouzeix,
        "is_norm_contractive": is_contractive,
        "uncertainty_straddles_threshold": uncertainty_straddles,
        "certification_status": cert_status,
    }


def build_gdn_transition(g: float, beta: float, k_vec: Sequence[float]) -> list[list[float]]:
    """Construct G = g * (I - beta * k k^T) after validating unit vector k."""
    gf = validate_finite_float(g, "g")
    bf = validate_finite_float(beta, "beta")
    kv = validate_finite_vector(k_vec, "k_vec", min_len=2)
    norm_k = l2_norm(kv, "k_vec")
    if abs(norm_k - 1.0) > 1e-6:
        raise ValueError(f"k_vec must be unit-normalized (||k||_2=1), got {norm_k}")
    k_unit = [v / norm_k for v in kv]
    d = len(k_unit)
    return [
        [gf * ((1.0 if i == j else 0.0) - bf * k_unit[i] * k_unit[j]) for j in range(d)]
        for i in range(d)
    ]


def build_kloop_shear_block(dim: int, gamma: float, shear: float) -> list[list[float]]:
    """Construct upper-triangular non-normal block A = -gamma * I + shear * N_shift."""
    d = validate_positive_int(dim, "dim", minimum=2)
    gf = validate_finite_float(gamma, "gamma")
    sf = validate_finite_float(shear, "shear")
    mat = [[0.0] * d for _ in range(d)]
    for i in range(d):
        mat[i][i] = -gf
        if i + 1 < d:
            mat[i][i + 1] = sf
    return mat


def audit_gdn_decay_surface(
    g_values: Sequence[float] = (0.5, 0.95, 1.0, 1.05),
    beta_values: Sequence[float] = (0.5, 1.0, 1.5, 2.0, 2.2, 2.5, 3.0, 3.2),
) -> dict[str, Any]:
    """
    Surface 1 (GDN_DECAY): Theorem #325 Schur contraction audit for G = g * (I - beta * k k^T).
    Exact non-expansion condition: |g| * max(1, |1 - beta|) <= 1 + tol.
    """
    gs = [validate_finite_float(v, "g") for v in validate_nonempty_sequence(g_values, "g_values")]
    betas = [validate_finite_float(v, "beta") for v in validate_nonempty_sequence(beta_values, "beta_values")]

    dim = 8
    raw_k = [float(i + 1) for i in range(dim)]
    nk = l2_norm(raw_k)
    k_unit = [v / nk for v in raw_k]

    rows: list[dict[str, Any]] = []
    contraction_verified = 0
    contraction_total = 0
    blowup_detected = 0
    blowup_total = 0

    for g in gs:
        for beta in betas:
            mat_g = build_gdn_transition(g, beta, k_unit)
            snorm = spectral_norm(mat_g)
            srad = spectral_radius(mat_g)
            w_lower, w_upper = numerical_radius_bounds(mat_g, n_angles=90)
            analytic_norm = gdn_exact_spectral_norm(g, beta)
            expected_contractive = is_gdn_contractive(g, beta, tol=1e-9)
            is_contractive = snorm <= 1.0 + 1e-9

            if expected_contractive:
                contraction_total += 1
                if is_contractive and abs(snorm - analytic_norm) <= 1e-8:
                    contraction_verified += 1
            else:
                blowup_total += 1
                if not is_contractive and abs(snorm - analytic_norm) <= 1e-8:
                    blowup_detected += 1

            rows.append(
                {
                    "g": g,
                    "beta": beta,
                    "spectral_norm": round(snorm, 8),
                    "spectral_radius": round(srad, 8),
                    "numerical_radius_lower": round(w_lower, 8),
                    "numerical_radius_upper": round(w_upper, 8),
                    "analytic_norm": round(analytic_norm, 8),
                    "expected_contractive": expected_contractive,
                    "contractive": is_contractive,
                    "verdict": "PASS" if is_contractive else "KILL",
                }
            )

    all_ok = (contraction_verified == contraction_total) and (blowup_detected == blowup_total)
    return {
        "surface": "GDN_DECAY",
        "theorem": "#325 Schur Contraction Certificate",
        "dim": dim,
        "contraction_envelope_verified": f"{contraction_verified}/{contraction_total}",
        "blowup_boundary_detected": f"{blowup_detected}/{blowup_total}",
        "rows": rows,
        "verdict": "PASS" if all_ok else "KILL",
    }


def audit_kloop_crouzeix_surface(
    t_passes: Sequence[int] = DEFAULT_T_PASSES,
    cases: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Surface 2 (KLOOP_CROUZEIX): Crouzeix W(A) T-pass stability audit for Phi^T = (I + alpha * A)^T.
    Distinguishes asymptotic stability (rho < 1), Crouzeix power-boundedness (w_upper <= 1,
    uniform bound <= 1 + sqrt(2)), and norm contraction (||Phi||_2 <= 1, zero transient amplification).
    """
    t_seq = validate_nonempty_sequence(t_passes, "t_passes")
    pass_list = [validate_positive_int(t, "t_pass", minimum=1) for t in t_seq]
    dim = 4
    default_configs = [
        {
            "regime": "non_normal_shear_unprotected",
            "gamma": 0.35,
            "shear": 2.6,
            "alpha": 0.60,
        },
        {
            "regime": "non_normal_moderate_step",
            "gamma": 0.35,
            "shear": 2.6,
            "alpha": 0.20,
        },
        {
            "regime": "crouzeix_damped_envelope",
            "gamma": 2.60,
            "shear": 2.6,
            "alpha": 0.25,
        },
        {
            "regime": "crouzeix_power_bounded_transient_amp",
            "gamma": 2.00,
            "shear": 2.4,
            "alpha": 0.50,
        },
    ]
    configs = default_configs if cases is None else validate_nonempty_sequence(cases, "cases")

    regimes_out: list[dict[str, Any]] = []
    bound_violations = 0
    total_rows = 0

    for cfg in configs:
        mat_a = build_kloop_shear_block(dim, cfg["gamma"], cfg["shear"])
        alpha = validate_finite_float(cfg["alpha"], "alpha")
        eye = mat_eye(dim)
        phi = [
            [eye[i][j] + alpha * mat_a[i][j] for j in range(dim)]
            for i in range(dim)
        ]

        w_a_lower, w_a_upper = numerical_radius_bounds(mat_a, n_angles=180)
        cert = certify_transition_stability(phi, n_angles=180)
        w_phi_lower = cert["W_lower"]
        w_phi_upper = cert["W_upper"]
        rho_phi = cert["rho"]
        norm_phi = cert["spectral_norm"]
        is_asymp = cert["is_asymptotically_stable"]
        is_crouzeix = cert["is_crouzeix_power_bounded"]
        is_contractive = cert["is_norm_contractive"]

        trajectory: list[dict[str, Any]] = []
        blowup_t: int | None = None
        peak_norm = 0.0
        for t in pass_list:
            total_rows += 1
            phi_t = mat_pow(phi, t)
            emp_norm = spectral_norm(phi_t)
            emp_norm_lo, emp_norm_hi = spectral_norm_bounds(phi_t)
            crouzeix_ub = CROUZEIX_PALENCIA_CONST * (w_phi_upper ** t)
            bound_holds = emp_norm_hi <= crouzeix_ub
            if not bound_holds:
                bound_violations += 1
            if emp_norm > peak_norm:
                peak_norm = emp_norm
            if blowup_t is None and emp_norm_lo > 1.0:
                blowup_t = t
            trajectory.append(
                {
                    "T": t,
                    "empirical_norm": round(emp_norm, 6),
                    "crouzeix_upper_bound": round(crouzeix_ub, 6),
                    "crouzeix_bound_holds": bound_holds,
                    "amplified_gt_1": emp_norm_lo > 1.0,
                }
            )

        # Crouzeix power-boundedness certifies peak_norm <= 1 + sqrt(2);
        # zero transient amplification (<= 1.0) requires is_norm_contractive.
        regime_verdict = (
            "PASS"
            if (is_crouzeix and peak_norm <= CROUZEIX_PALENCIA_CONST)
            else "KILL"
        )
        regimes_out.append(
            {
                "regime": str(cfg["regime"]),
                "gamma": cfg["gamma"],
                "shear": cfg["shear"],
                "alpha": alpha,
                "W_A_lower": round(w_a_lower, 8),
                "W_A_upper": round(w_a_upper, 8),
                "W_Phi_lower": round(w_phi_lower, 8),
                "W_Phi_upper": round(w_phi_upper, 8),
                "rho_Phi": round(rho_phi, 8),
                "norm_Phi_T1": round(norm_phi, 8),
                "is_asymptotically_stable": is_asymp,
                "is_crouzeix_power_bounded": is_crouzeix,
                "is_norm_contractive": is_contractive,
                "first_amplification_gt1_T": blowup_t,
                "peak_empirical_norm": round(peak_norm, 6),
                "trajectory": trajectory,
                "verdict": regime_verdict,
            }
        )

    all_bounds_valid = bound_violations == 0
    regime_verdicts = {r["verdict"] for r in regimes_out}
    if all_bounds_valid and regime_verdicts == {"PASS"}:
        surf_verdict = "PASS"
    elif all_bounds_valid and "PASS" in regime_verdicts:
        surf_verdict = "MIXED"
    else:
        surf_verdict = "KILL"

    return {
        "surface": "KLOOP_CROUZEIX",
        "theorem": "Crouzeix W(A) .kloop T-Pass Stability Diagnostic",
        "crouzeix_constant": round(CROUZEIX_PALENCIA_CONST, 8),
        "total_trajectories": total_rows,
        "crouzeix_bound_violations": bound_violations,
        "regimes": regimes_out,
        "verdict": surf_verdict,
    }


def run_benchmark(
    t_passes: Sequence[int] = DEFAULT_T_PASSES,
    cases: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run both #325 GDN Schur and Crouzeix .kloop stability diagnostic surfaces."""
    s1 = audit_gdn_decay_surface()
    s2 = audit_kloop_crouzeix_surface(t_passes=t_passes, cases=cases)

    v_set = {s1["verdict"], s2["verdict"]}
    if v_set == {"PASS"}:
        overall = "PASS"
    elif v_set == {"KILL"}:
        overall = "KILL"
    else:
        overall = "MIXED"

    violations = s2["crouzeix_bound_violations"]
    total_traj = s2["total_trajectories"]
    transient_amp = [
        r["regime"]
        for r in s2["regimes"]
        if r["is_asymptotically_stable"] and not r["is_norm_contractive"]
    ]
    crouzeix_bounded = [
        r["regime"] for r in s2["regimes"] if r["is_crouzeix_power_bounded"]
    ]
    norm_contractive = [
        r["regime"] for r in s2["regimes"] if r["is_norm_contractive"]
    ]

    return {
        "prototype_id": "wave1_325_stability_cert",
        "axis": "AXIS_2_LINEAR_RNN_GDN_AND_LOOP_STABILITY",
        "pre_registered_bar": {
            "gdn_schur": (
                "Exact ||G||_2 = |g|*max(1, |1-beta|) <= 1+tol certification "
                "(sufficient |g|<=1, beta in [0,2], plus damped beta>2 regimes) and blow-up detection"
            ),
            "kloop_crouzeix": (
                "0 Crouzeix upper-bound violations using certified w_upper(Phi); "
                "separate asymptotic stability (rho<1), Crouzeix power-boundedness "
                "(w_upper<=1 => ||Phi^T||_2 <= 1+sqrt(2)), and norm contraction (||Phi||_2<=1)"
            ),
        },
        "surfaces": [s1, s2],
        "overall_verdict": overall,
        "summary": (
            f"Overall {overall}: Surface 1 (GDN_DECAY)={s1['verdict']} "
            f"(contraction={s1['contraction_envelope_verified']}, blowup={s1['blowup_boundary_detected']}); "
            f"Surface 2 (KLOOP_CROUZEIX)={s2['verdict']} ({violations}/{total_traj} Crouzeix bound violations "
            f"across {len(s2['regimes'])} regimes; asymp_stable_with_transient_amp={transient_amp}, "
            f"crouzeix_power_bounded={crouzeix_bounded}, norm_contractive={norm_contractive})."
        ),
    }
