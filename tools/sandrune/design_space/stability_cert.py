"""Theorem #325 (GDN/KDA Schur Contraction) + Crouzeix W(A) .kloop T-Pass Diagnostic."""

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
    dim = validate_positive_int(n, "n", minimum=1)
    return [[1.0 if i == j else 0.0 for j in range(dim)] for i in range(dim)]


def mat_transpose(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    rows = validate_finite_matrix(mat, "mat")
    return [[rows[r][c] for r in range(len(rows))] for c in range(len(rows[0]))]


def mat_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    ma, mb = validate_finite_matrix(a, "a"), validate_finite_matrix(b, "b")
    m, ka, kb, n = len(ma), len(ma[0]), len(mb), len(mb[0])
    if ka != kb:
        raise ValueError(f"mat_mul dimension mismatch: {m}x{ka} vs {kb}x{n}")
    return [[math.fsum(ma[i][k] * mb[k][j] for k in range(ka)) for j in range(n)] for i in range(m)]


def mat_pow(mat: Sequence[Sequence[float]], power: int) -> list[list[float]]:
    m = validate_finite_matrix(mat, "mat", square=True)
    exp = validate_positive_int(power, "power", minimum=0)
    res, base = mat_eye(len(m)), [list(row) for row in m]
    while exp > 0:
        if exp & 1:
            res = mat_mul(res, base)
        exp >>= 1
        if exp > 0:
            base = mat_mul(base, base)
    return res


def _validate_solver_tol(tol: Any, label: str = "tol") -> float:
    tol_val = validate_finite_float(tol, label)
    if tol_val <= 0.0 or tol_val >= 1.0:
        raise ValueError(f"{label}: expected 0.0 < tol < 1.0, got {tol_val!r}")
    return tol_val


def _frob(mat: Sequence[Sequence[float]]) -> float:
    return safe_norm2([v for row in mat for v in row])


def _sym_mat(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    n = len(mat)
    return [[0.5 * mat[i][j] + 0.5 * mat[j][i] for j in range(n)] for i in range(n)]


def _dec_from_fraction(f: Fraction) -> Decimal:
    return Decimal(f.numerator) / Decimal(f.denominator)


def _is_exact_symmetric(mat: Sequence[Sequence[float]]) -> bool:
    n = len(mat)
    return all(mat[i][j] == mat[j][i] for i in range(n) for j in range(i + 1, n))


def _is_exact_normal_fraction(mat: Sequence[Sequence[float]]) -> bool:
    n = len(mat)
    if n > 8:
        return False
    mf = [[Fraction(v) for v in row] for row in mat]
    return all(
        sum(mf[k][i] * mf[k][j] for k in range(n)) == sum(mf[i][k] * mf[j][k] for k in range(n))
        for i in range(n)
        for j in range(i, n)
    )


def symmetric_eigen(
    mat: Sequence[Sequence[float]], tol: float = 1e-15, max_sweeps: int = 80
) -> tuple[list[float], list[list[float]]]:
    """Eigenvalues (descending) and orthonormal eigenvectors (columns) of a real symmetric matrix."""
    tol_val = _validate_solver_tol(tol, "tol")
    sweeps = validate_positive_int(max_sweeps, "max_sweeps", minimum=1)
    m = validate_finite_matrix(mat, "mat", square=True)
    n = len(m)
    max_abs = max((abs(m[i][j]) for i in range(n) for j in range(n)), default=0.0)
    if max_abs == 0.0:
        return [0.0] * n, mat_eye(n)
    sym_tol = 1e-9 * max_abs
    for i in range(n):
        for j in range(i + 1, n):
            if abs(m[i][j] - m[j][i]) > sym_tol:
                raise ValueError(f"symmetric_eigen requires symmetric matrix; M[{i}][{j}]={m[i][j]} != M[{j}][{i}]={m[j][i]}")
    a = _sym_mat(m)
    if n == 1:
        return [a[0][0]], mat_eye(1)
    if n == 2:
        a00, a01, a11 = a[0][0], a[0][1], a[1][1]
        if a01 == 0.0:
            return ([a00, a11], [[1.0, 0.0], [0.0, 1.0]]) if a00 >= a11 else ([a11, a00], [[0.0, 1.0], [1.0, 0.0]])
        mid, half_diff = 0.5 * a00 + 0.5 * a11, 0.5 * a00 - 0.5 * a11
        rad = math.hypot(half_diff, a01)
        u0, u1 = (half_diff + rad, a01) if half_diff >= 0.0 else (a01, rad - half_diff)
        u_norm = math.hypot(u0, u1)
        v0, v1 = u0 / u_norm, u1 / u_norm
        return [mid + rad, mid - rad], [[v0, -v1], [v1, v0]]

    v, thresh, converged, max_off = mat_eye(n), tol_val * max_abs, False, 0.0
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
                app, aqq = a[p][p], a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                hyp = math.hypot(1.0, tau)
                t = (1.0 / (tau + hyp)) if tau >= 0.0 else (-1.0 / (-tau + hyp))
                c = 1.0 / math.hypot(1.0, t)
                s = t * c
                a[p][p], a[q][q] = app - t * apq, aqq + t * apq
                a[p][q] = a[q][p] = 0.0
                for r in range(n):
                    if r != p and r != q:
                        arp, arq = a[r][p], a[r][q]
                        a[r][p] = a[p][r] = c * arp - s * arq
                        a[r][q] = a[q][r] = s * arp + c * arq
                for r in range(n):
                    vrp, vrq = v[r][p], v[r][q]
                    v[r][p], v[r][q] = c * vrp - s * vrq, s * vrp + c * vrq
        if max_off <= thresh:
            converged = True
            break
        max_off = max((abs(a[p][q]) for p in range(n - 1) for q in range(p + 1, n)), default=0.0)
        if max_off <= thresh:
            converged = True
            break
    if not converged:
        raise RuntimeError(f"symmetric_eigen failed to converge within max_sweeps={sweeps} (max_off={max_off!r}, thresh={thresh!r})")
    pairs = sorted(((a[i][i], [v[r][i] for r in range(n)]) for i in range(n)), key=lambda pair: pair[0], reverse=True)
    return [p[0] for p in pairs], [[pairs[col][1][row] for col in range(n)] for row in range(n)]


def symmetric_eigen_bounds(
    mat: Sequence[Sequence[float]], tol: float = 1e-15, max_sweeps: int = 80
) -> tuple[list[float], list[list[float]], float]:
    """Symmetric eigendecomposition plus Weyl + Ostrowski perturbation error bound."""
    m = validate_finite_matrix(mat, "mat", square=True)
    n = len(m)
    evals, evecs = symmetric_eigen(m, tol=tol, max_sweeps=max_sweeps)
    a_sym = _sym_mat(m)
    h_frob = _frob(a_sym)
    if h_frob == 0.0:
        return evals, evecs, 0.0
    asym_entries = [0.5 * m[i][j] - 0.5 * m[j][i] for i in range(n) for j in range(i + 1, n)]
    asym_frob = math.sqrt(2.0) * safe_norm2(asym_entries) if asym_entries else 0.0
    recon_err = safe_norm2([
        a_sym[i][j] - math.fsum(evecs[i][k] * evals[k] * evecs[j][k] for k in range(n))
        for i in range(n) for j in range(n)
    ])
    orth_err = safe_norm2([
        math.fsum(evecs[r][i] * evecs[r][j] for r in range(n)) - (1.0 if i == j else 0.0)
        for i in range(n) for j in range(n)
    ])
    if orth_err >= 0.5:
        raise RuntimeError(f"symmetric_eigen_bounds: eigenvector matrix not orthonormal (orth_err={orth_err!r})")
    err_bound = recon_err + max((abs(ev) for ev in evals), default=0.0) * orth_err + float(n + 2) * sys.float_info.epsilon * h_frob + asym_frob
    if not math.isfinite(err_bound):
        raise RuntimeError("symmetric_eigen_bounds: non-finite residual bound")
    return evals, evecs, err_bound


def spectral_norm_bounds(mat: Sequence[Sequence[float]]) -> tuple[float, float]:
    m = validate_finite_matrix(mat, "mat")
    m_frob = _frob(m)
    if m_frob == 0.0:
        return 0.0, 0.0
    evals, _, err_bound = symmetric_eigen_bounds(mat_mul(mat_transpose(m), m))
    total_err = err_bound + sys.float_info.epsilon * (m_frob * m_frob)
    eig_lo, eig_hi = max(0.0, evals[0] - total_err), max(0.0, evals[0] + total_err)
    lo = max(0.0, math.nextafter(math.sqrt(eig_lo), -math.inf)) if eig_lo > 0.0 else 0.0
    hi = math.nextafter(math.sqrt(eig_hi), math.inf) if eig_hi > 0.0 else 0.0
    return lo, hi


def spectral_norm(mat: Sequence[Sequence[float]]) -> float:
    m = validate_finite_matrix(mat, "mat")
    evals, _ = symmetric_eigen(mat_mul(mat_transpose(m), m))
    return math.sqrt(max(0.0, evals[0]))


def _eigenvalues_2x2_real(a: float, b: float, c: float, d: float) -> list[complex]:
    if max(abs(a), abs(b), abs(c), abs(d)) == 0.0:
        return [0j, 0j]
    if b == 0.0 or c == 0.0:
        return [complex(a, 0.0), complex(d, 0.0)]
    fa, fb, fc, fd = Fraction(a), Fraction(b), Fraction(c), Fraction(d)
    half_tr, half_diff = (fa + fd) / 2, (fa - fd) / 2
    disc4 = half_diff * half_diff + fb * fc
    with localcontext() as ctx:
        ctx.prec = 100
        ht_d = _dec_from_fraction(half_tr)
        if disc4 >= 0:
            root_d = _dec_from_fraction(disc4).sqrt() if disc4 > 0 else Decimal(0)
            return [complex(float(ht_d + root_d), 0.0), complex(float(ht_d - root_d), 0.0)]
        re, im = float(ht_d), float(_dec_from_fraction(-disc4).sqrt())
        return [complex(re, im), complex(re, -im)]


def _eigenvalues_2x2_complex(a00: complex, a01: complex, a10: complex, a11: complex) -> list[complex]:
    if a01 == 0.0 or a10 == 0.0:
        return [complex(a00), complex(a11)]
    ar0, ai0, ar1, ai1 = Fraction(a00.real), Fraction(a00.imag), Fraction(a01.real), Fraction(a01.imag)
    br0, bi0, br1, bi1 = Fraction(a10.real), Fraction(a10.imag), Fraction(a11.real), Fraction(a11.imag)
    ht_r, ht_i = (ar0 + br1) / 2, (ai0 + bi1) / 2
    hd_r, hd_i = (ar0 - br1) / 2, (ai0 - bi1) / 2
    disc_r = hd_r * hd_r - hd_i * hd_i + ar1 * br0 - ai1 * bi0
    disc_i = 2 * hd_r * hd_i + ar1 * bi0 + ai1 * br0
    with localcontext() as ctx:
        ctx.prec = 100
        htr_d, hti_d = _dec_from_fraction(ht_r), _dec_from_fraction(ht_i)
        dr_d, di_d = _dec_from_fraction(disc_r), _dec_from_fraction(disc_i)
        if disc_i == 0:
            sr, si = (_dec_from_fraction(disc_r).sqrt() if disc_r > 0 else Decimal(0), Decimal(0)) if disc_r >= 0 else (Decimal(0), (-dr_d).sqrt())
        else:
            rad, two = (dr_d * dr_d + di_d * di_d).sqrt(), Decimal(2)
            if disc_r >= 0:
                sr = ((rad + dr_d) / two).sqrt()
                si = di_d / (two * sr)
            else:
                si_mag = ((rad - dr_d) / two).sqrt()
                si, sr = (si_mag if disc_i > 0 else -si_mag), abs(di_d) / (two * si_mag)
        return [complex(float(htr_d + sr), float(hti_d + si)), complex(float(htr_d - sr), float(hti_d - si))]


def _tarjan_scc_blocks(mat: Sequence[Sequence[float]]) -> list[list[int]]:
    n = len(mat)
    adj = [[w for w in range(n) if mat[v][w] != 0.0 and w != v] for v in range(n)]
    index, indices, lowlink, on_stack = 0, [-1] * n, [0] * n, [False] * n
    tarjan_stack: list[int] = []
    sccs: list[list[int]] = []
    for start in range(n):
        if indices[start] != -1:
            continue
        call_stack = [(start, 0)]
        indices[start] = lowlink[start] = index
        index += 1
        tarjan_stack.append(start)
        on_stack[start] = True
        while call_stack:
            v, nxt_pos = call_stack[-1]
            nbrs = adj[v]
            if nxt_pos < len(nbrs):
                call_stack[-1] = (v, nxt_pos + 1)
                w = nbrs[nxt_pos]
                if indices[w] == -1:
                    indices[w] = lowlink[w] = index
                    index += 1
                    tarjan_stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w] and indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack and lowlink[v] < lowlink[call_stack[-1][0]]:
                    lowlink[call_stack[-1][0]] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[int] = []
                    while True:
                        node = tarjan_stack.pop()
                        on_stack[node] = False
                        comp.append(node)
                        if node == v:
                            break
                    sccs.append(sorted(comp))
    return sccs


def _balance_radix2(mat: Sequence[Sequence[float]], max_sweeps: int = 256) -> list[list[float]]:
    n = len(mat)
    a, scale_exp = [list(row) for row in mat], [0] * n
    for _ in range(max_sweeps):
        converged = True
        for i in range(n):
            c_orig = math.fsum(abs(a[j][i]) for j in range(n) if j != i)
            r_orig = math.fsum(abs(a[i][j]) for j in range(n) if j != i)
            if c_orig == 0.0 or r_orig == 0.0 or not (math.isfinite(c_orig) and math.isfinite(r_orig)):
                continue
            mc, ec = math.frexp(c_orig)
            mr, er = math.frexp(r_orig)
            f_exp = max(-400, min(400, int(round(0.5 * ((float(er) + math.log2(mr)) - (float(ec) + math.log2(mc)))))))
            if f_exp == 0 or max(abs(ec + f_exp), abs(er - f_exp)) > _BALANCE_EXP_LIMIT or abs(scale_exp[i] + f_exp) > _BALANCE_EXP_LIMIT:
                continue
            try:
                c_new, r_new = math.ldexp(c_orig, f_exp), math.ldexp(r_orig, -f_exp)
                if not (math.isfinite(c_new) and math.isfinite(r_new)) or (c_new + r_new) >= 0.95 * (c_orig + r_orig):
                    continue
                updates = [(o, math.ldexp(a[i][o], -f_exp), math.ldexp(a[o][i], f_exp)) for o in range(n) if o != i]
                if any(math.ldexp(rv, f_exp) != a[i][o] or math.ldexp(cv, -f_exp) != a[o][i] for o, rv, cv in updates):
                    continue
            except OverflowError:
                continue
            converged = False
            scale_exp[i] += f_exp
            for o, rv, cv in updates:
                a[i][o], a[o][i] = rv, cv
        if converged:
            break
    return a


def _spectral_radius_2x2_real_exact(a: float, b: float, c: float, d: float) -> tuple[float, float]:
    fa, fb, fc, fd = Fraction(a), Fraction(b), Fraction(c), Fraction(d)
    half_tr, half_diff = (fa + fd) / 2, (fa - fd) / 2
    disc4 = half_diff * half_diff + fb * fc
    det = fa * fd - fb * fc
    with localcontext() as ctx:
        ctx.prec = 100
        if disc4 >= 0:
            rho_dec = abs(_dec_from_fraction(half_tr)) + (_dec_from_fraction(disc4).sqrt() if disc4 > 0 else Decimal(0))
        else:
            rho_dec = _dec_from_fraction(det).sqrt() if det > 0 else Decimal(0)
    if rho_dec == 0:
        return 0.0, 0.0
    rho_est = float(rho_dec)
    if not math.isfinite(rho_est):
        raise ValueError(f"Non-finite 2x2 spectral radius estimate: {rho_est!r}")

    def _cmp(val: float, gt: bool) -> bool:
        if val <= 0.0:
            return (rho_dec > 0) if gt else False
        fv = Fraction(val)
        if disc4 >= 0:
            aht = abs(half_tr)
            if (aht > fv) if gt else (aht >= fv):
                return gt
            gap = fv - aht
            return (disc4 > gap * gap) if gt else (disc4 < gap * gap)
        return (det > fv * fv) if gt else (det < fv * fv)

    rho_lo = max(0.0, math.nextafter(rho_est, -math.inf)) if (not _cmp(rho_est, True) and _cmp(rho_est, False)) else rho_est
    rho_hi = math.nextafter(rho_est, math.inf) if _cmp(rho_est, True) else rho_est
    if not _cmp(1.0, False) and rho_hi < 1.0:
        rho_hi = 1.0
    if not _cmp(1.0, True) and not _cmp(1.0, False):
        rho_lo, rho_hi = min(rho_lo, 1.0), max(rho_hi, 1.0)
    return max(0.0, min(rho_lo, rho_hi)), rho_hi


def _hessenberg_complex(mat: Sequence[Sequence[float]]) -> list[list[complex]]:
    m = validate_finite_matrix(mat, "mat", square=True)
    n = len(m)
    h = [[complex(val, 0.0) for val in row] for row in m]
    for k in range(n - 2):
        if all(h[i][k] == 0.0 for i in range(k + 2, n)):
            continue
        col = [h[i][k] for i in range(k + 1, n)]
        norm_x = math.hypot(*(abs(entry) for entry in col))
        if norm_x == 0.0:
            continue
        x0 = col[0]
        phase = x0 / abs(x0) if abs(x0) > 0.0 else complex(1.0, 0.0)
        u = [x0 + phase * norm_x] + col[1:]
        u_norm = math.hypot(*(abs(entry) for entry in u))
        if u_norm == 0.0:
            continue
        u = [z / u_norm for z in u]
        for j in range(k, n):
            dot = sum(u[i].conjugate() * h[k + 1 + i][j] for i in range(len(u)))
            for i in range(len(u)):
                h[k + 1 + i][j] -= 2.0 * u[i] * dot
        for i in range(n):
            dot = sum(h[i][k + 1 + j] * u[j] for j in range(len(u)))
            for j in range(len(u)):
                h[i][k + 1 + j] -= 2.0 * dot * u[j].conjugate()
        for i in range(k + 2, n):
            h[i][k] = 0j
    return h


def complex_eigenvalues(mat: Sequence[Sequence[float]], max_iters: int = 400, tol: float = 1e-15) -> list[complex]:
    iters = validate_positive_int(max_iters, "max_iters", minimum=1)
    tol_val = _validate_solver_tol(tol, "tol")
    m = validate_finite_matrix(mat, "mat", square=True)
    n = len(m)
    if n == 1:
        return [complex(m[0][0], 0.0)]
    if _is_exact_symmetric(m):
        return [complex(ev, 0.0) for ev in symmetric_eigen(m, tol=tol_val)[0]]
    if n == 2:
        return _eigenvalues_2x2_real(m[0][0], m[0][1], m[1][0], m[1][1])
    sccs = _tarjan_scc_blocks(m)
    if len(sccs) > 1:
        return [ev for comp in sccs for ev in complex_eigenvalues([[m[i][j] for j in comp] for i in comp], max_iters=iters, tol=tol_val)]
    mags = [abs(v) for row in m for v in row if v]
    sm, lg = math.frexp(min(mags))[1], math.frexp(max(mags))[1]
    exponent = (sm + lg) // 2 if lg - sm <= 2 * _BALANCE_EXP_LIMIT else 0
    roots = _irreducible_eigenvalues([[math.ldexp(v, -exponent) for v in row] for row in m], iters, tol_val)
    return [complex(math.ldexp(r.real, exponent), math.ldexp(r.imag, exponent)) for r in roots]


def _irreducible_eigenvalues(matrix: list[list[float]], iters: int, tol_val: float) -> list[complex]:
    n = len(matrix)
    mb = _balance_radix2(matrix)
    if _is_exact_symmetric(mb):
        return [complex(ev, 0.0) for ev in symmetric_eigen(mb, tol=tol_val)[0]]
    m_frob = _frob(mb)
    if m_frob == 0.0:
        return [0j] * n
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
                    raise RuntimeError(f"complex_eigenvalues encountered non-finite subdiagonal at k={k}")
                if abs(subdiag) == 0.0:
                    split_idx = k
                    break
                if abs(subdiag) <= tol_val * max(abs(h[k - 1][k - 1]) + abs(h[k][k]), 1e-16 * m_frob):
                    max_ur = max(abs(h[ri][ci]) for ri in range(lo, k) for ci in range(k, hi + 1))
                    if (abs(subdiag) / m_frob) * (max_ur / m_frob) <= tol_val ** 2:
                        split_idx = k
                        break
            if split_idx != -1:
                h[split_idx][split_idx - 1] = 0j
                if split_idx == hi:
                    eigs.append(h[hi][hi])
                    hi -= 1
                else:
                    blocks.append((lo, split_idx - 1))
                    lo = split_idx
                it = 0
                continue
            if it >= iters:
                raise RuntimeError(f"complex_eigenvalues failed to converge at subproblem [{lo}..{hi}] within max_iters={iters} (|subdiag|={abs(h[hi][hi - 1])!r})")
            if it > 0 and it % 12 == 0:
                shift = complex(abs(h[hi][hi - 1]) * 0.75, abs(h[hi][hi - 1]) * 0.5)
            else:
                l1, l2 = _eigenvalues_2x2_complex(h[hi - 1][hi - 1], h[hi - 1][hi], h[hi][hi - 1], h[hi][hi])
                shift = l1 if abs(l1 - h[hi][hi]) <= abs(l2 - h[hi][hi]) else l2
            for i in range(lo, hi + 1):
                h[i][i] -= shift
            cs: list[complex] = []
            ss: list[complex] = []
            for i in range(lo, hi):
                x, y = h[i][i], h[i + 1][i]
                r = math.hypot(abs(x), abs(y))
                c, s = (complex(1.0, 0.0), 0j) if r <= 1e-30 * m_frob else (x / r, y / r)
                cs.append(c)
                ss.append(s)
                for j in range(i, hi + 1):
                    h[i][j], h[i + 1][j] = c.conjugate() * h[i][j] + s.conjugate() * h[i + 1][j], -s * h[i][j] + c * h[i + 1][j]
            for idx_g, i in enumerate(range(lo, hi)):
                c, s = cs[idx_g], ss[idx_g]
                for j in range(lo, min(hi + 1, i + 2)):
                    h[j][i], h[j][i + 1] = h[j][i] * c + h[j][i + 1] * s, -h[j][i] * s.conjugate() + h[j][i + 1] * c.conjugate()
            for i in range(lo, hi + 1):
                h[i][i] += shift
            it += 1
    return eigs


def _fraction_is_spd(mat_frac: list[list[Fraction]]) -> bool:
    n = len(mat_frac)
    if n == 0:
        return False
    l_mat = [[Fraction(0)] * n for _ in range(n)]
    d_vec = [Fraction(0)] * n
    for j in range(n):
        s = mat_frac[j][j] - sum(l_mat[j][k] * l_mat[j][k] * d_vec[k] for k in range(j))
        if s <= 0:
            return False
        d_vec[j], l_mat[j][j] = s, Fraction(1)
        for i in range(j + 1, n):
            if mat_frac[i][j] != mat_frac[j][i]:
                return False
            l_mat[i][j] = (mat_frac[i][j] - sum(l_mat[i][k] * l_mat[j][k] * d_vec[k] for k in range(j))) / s
    return True


def _mat_mul_fraction(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(a)
    return [[sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def _lyapunov_certified_rho_upper(mat: list[list[float]], m_frob: float) -> float | None:
    n = len(mat)
    p_cur, m_pow = mat_eye(n), [list(row) for row in mat]
    for _ in range(16):
        pow_frob = _frob(m_pow)
        if pow_frob > 1e20 or not math.isfinite(pow_frob):
            return None
        mt_p_m = mat_mul(mat_transpose(m_pow), mat_mul(p_cur, m_pow))
        p_next = [[p_cur[i][j] + mt_p_m[i][j] for j in range(n)] for i in range(n)]
        p_frob = _frob(p_next)
        if p_frob > 1e40 or not math.isfinite(p_frob):
            return None
        p_cur = p_next
        if pow_frob < 1e-12:
            break
        m_next = mat_mul(m_pow, m_pow)
        if any(not math.isfinite(v) for row in m_next for v in row):
            return None
        m_pow = m_next
    p_frob = _frob(p_cur)
    if p_frob <= 0.0 or not math.isfinite(p_frob):
        return None
    p_norm = [[0.5 * (p_cur[i][j] + p_cur[j][i]) / p_frob for j in range(n)] for i in range(n)]
    if any(not math.isfinite(v) for row in p_norm for v in row):
        return None
    if n <= 6:
        scale_int = 1 << 36
        p_frac = [[Fraction(0)] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                p_frac[i][j] = p_frac[j][i] = Fraction(int(round(p_norm[i][j] * float(scale_int))), scale_int)
        if not _fraction_is_spd(p_frac):
            return None
        m_frac = [[Fraction(v) for v in row] for row in mat]
        mt_frac = [[m_frac[j][i] for j in range(n)] for i in range(n)]
        g_frac = _mat_mul_fraction(mt_frac, _mat_mul_fraction(p_frac, m_frac))
        q_frac = [[p_frac[i][j] - g_frac[i][j] for j in range(n)] for i in range(n)]
        if not _fraction_is_spd(q_frac):
            return None
        p_ev, _, p_err = symmetric_eigen_bounds([[float(v) for v in row] for row in p_frac])
        q_ev, _, q_err = symmetric_eigen_bounds([[float(v) for v in row] for row in q_frac])
        p_hi, q_lo = p_ev[0] + p_err, max(0.0, q_ev[-1] - q_err)
        est = math.sqrt(max(0.0, 1.0 - (q_lo / p_hi))) if (p_hi > 0.0 and q_lo > 0.0) else 1.0
        cands = [Fraction(math.ceil((est + mg) * float(1 << 24)), 1 << 24) for mg in (1e-12, 1e-9, 1e-6, 1e-3) if est + mg < 1.0]
        cands.extend((Fraction((1 << 32) - 1, 1 << 32), Fraction((1 << 44) - 1, 1 << 44)))
        for r_cand in sorted(set(cands)):
            if Fraction(0) <= r_cand < Fraction(1):
                r2 = r_cand * r_cand
                if _fraction_is_spd([[r2 * p_frac[i][j] - g_frac[i][j] for j in range(n)] for i in range(n)]):
                    r_out = math.nextafter(float(r_cand), math.inf)
                    return r_out if r_out < 1.0 else float(r_cand)
        return None
    p_ev, _, p_err = symmetric_eigen_bounds(p_norm)
    mt_pm_f = mat_mul(mat_transpose(mat), mat_mul(p_norm, mat))
    q_norm = _sym_mat([[p_norm[i][j] - mt_pm_f[i][j] for j in range(n)] for i in range(n)])
    q_ev, _, q_err = symmetric_eigen_bounds(q_norm)
    mm_err = float(4 * n + 8) * sys.float_info.epsilon * (1.0 + m_frob * m_frob) * _frob(p_norm)
    p_min_lo, p_max_hi, q_min_lo = p_ev[-1] - p_err, p_ev[0] + p_err, q_ev[-1] - q_err - mm_err
    if p_min_lo > 0.0 and p_max_hi > 0.0 and q_min_lo > 0.0:
        r_hi = math.nextafter(math.sqrt(max(0.0, 1.0 - q_min_lo / p_max_hi)), math.inf)
        return r_hi if r_hi < 1.0 else None
    return None


def _trace_power_rho_lower(mat: list[list[float]], m_frob: float, rho_hi: float) -> float:
    n = len(mat)
    if n <= 8:
        mf = [[Fraction(v) for v in row] for row in mat]
        tr1 = abs(sum(mf[i][i] for i in range(n))) / n
        tr2 = abs(sum(mf[i][k] * mf[k][i] for i in range(n) for k in range(n))) / n
        best = float(tr1)
        if tr2 > 0:
            with localcontext() as ctx:
                ctx.prec = 80
                best = max(best, float(_dec_from_fraction(tr2).sqrt()))
        return max(0.0, min(math.nextafter(best, -math.inf) if best > 0.0 else 0.0, rho_hi))
    tr1_f = abs(math.fsum(mat[i][i] for i in range(n))) / float(n)
    lo = max(0.0, tr1_f - float(n) * sys.float_info.epsilon * m_frob)
    tr2_f = abs(math.fsum(mat[i][k] * mat[k][i] for i in range(n) for k in range(n))) / float(n)
    err2 = float(2 * n) * sys.float_info.epsilon * (m_frob * m_frob)
    if tr2_f > err2:
        lo = max(lo, math.sqrt(tr2_f - err2))
    return max(0.0, min(lo, rho_hi))


def spectral_radius_bounds(mat: Sequence[Sequence[float]]) -> tuple[float, float]:
    m = validate_finite_matrix(mat, "mat", square=True)
    n, m_frob = len(m), _frob(m)
    if m_frob == 0.0:
        return 0.0, 0.0
    if _is_exact_symmetric(m):
        evals, _, err_bound = symmetric_eigen_bounds(m)
        max_abs_ev = max(abs(ev) for ev in evals)
        return max(0.0, max_abs_ev - err_bound), max_abs_ev + err_bound
    if n == 2:
        return _spectral_radius_2x2_real_exact(m[0][0], m[0][1], m[1][0], m[1][1])
    if _is_exact_normal_fraction(m):
        return spectral_norm_bounds(m)
    _, snorm_hi = spectral_norm_bounds(m)
    lyap_hi = _lyapunov_certified_rho_upper(m, m_frob)
    rho_hi = min(snorm_hi, lyap_hi) if (lyap_hi is not None and lyap_hi < snorm_hi) else snorm_hi
    return _trace_power_rho_lower(m, m_frob, rho_hi), rho_hi


def spectral_radius(mat: Sequence[Sequence[float]]) -> float:
    m = validate_finite_matrix(mat, "mat", square=True)
    if _is_exact_symmetric(m):
        return max(abs(ev) for ev in symmetric_eigen(m)[0])
    return max(abs(z) for z in complex_eigenvalues(m))


def _build_hermitian_embedding(sym_part: list[list[float]], skew_part: list[list[float]], theta: float) -> list[list[float]]:
    n, ct, st = len(sym_part), math.cos(theta), math.sin(theta)
    emb = [[0.0] * (2 * n) for _ in range(2 * n)]
    for i in range(n):
        for j in range(n):
            c_ij, d_ij = ct * sym_part[i][j], st * skew_part[i][j]
            emb[i][j] = emb[n + i][n + j] = c_ij
            emb[i][n + j], emb[n + i][j] = -d_ij, d_ij
    return emb


def _hermitian_part_max_eval_bounds(sym_part: list[list[float]], skew_part: list[list[float]], theta: float, a_frob: float) -> tuple[float, float]:
    evals, _, err_bound = symmetric_eigen_bounds(_build_hermitian_embedding(sym_part, skew_part, theta))
    total_err = err_bound + 4.0 * sys.float_info.epsilon * a_frob
    return evals[0] - total_err, evals[0] + total_err


def _hermitian_part_max_eval(sym_part: list[list[float]], skew_part: list[list[float]], theta: float) -> float:
    return symmetric_eigen(_build_hermitian_embedding(sym_part, skew_part, theta))[0][0]


def _golden_refine_peak_lower(sym_part: list[list[float]], skew_part: list[list[float]], lo: float, hi: float, a_frob: float, iters: int = 40) -> float:
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    x1, x2 = hi - phi * (hi - lo), lo + phi * (hi - lo)
    f1 = _hermitian_part_max_eval_bounds(sym_part, skew_part, x1, a_frob)[0]
    f2 = _hermitian_part_max_eval_bounds(sym_part, skew_part, x2, a_frob)[0]
    for _ in range(iters):
        if f1 < f2:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + phi * (hi - lo)
            f2 = _hermitian_part_max_eval_bounds(sym_part, skew_part, x2, a_frob)[0]
        else:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - phi * (hi - lo)
            f1 = _hermitian_part_max_eval_bounds(sym_part, skew_part, x1, a_frob)[0]
    return max(f1, f2, _hermitian_part_max_eval_bounds(sym_part, skew_part, 0.5 * (lo + hi), a_frob)[0])


def numerical_radius_bounds(mat: Sequence[Sequence[float]], n_angles: int = 180, tol: float = 1e-9) -> tuple[float, float]:
    a = validate_finite_matrix(mat, "mat", square=True)
    n, angles, tol_val = len(a), validate_positive_int(n_angles, "n_angles", minimum=16), _validate_solver_tol(tol, "tol")
    a_frob = _frob(a)
    if a_frob == 0.0:
        return 0.0, 0.0
    sym_part = _sym_mat(a)
    skew_part = [[0.5 * a[i][j] - 0.5 * a[j][i] for j in range(n)] for i in range(n)]
    step = (2.0 * math.pi) / float(angles)
    grid = [_hermitian_part_max_eval_bounds(sym_part, skew_part, float(k) * step, a_frob) for k in range(angles)]
    grid_lo, grid_hi = [lo for lo, _ in grid], [hi for _, hi in grid]
    grid_max_lo, grid_max_hi = max(grid_lo), max(grid_hi)
    best_idx = grid_lo.index(grid_max_lo)
    peaks = [
        k for k in range(angles)
        if grid_lo[k] >= grid_lo[(k - 1) % angles] and grid_lo[k] >= grid_lo[(k + 1) % angles]
        and not (grid_lo[k] == grid_lo[(k - 1) % angles] == grid_lo[(k + 1) % angles])
    ]
    if best_idx not in peaks:
        peaks.append(best_idx)
    refined = max([grid_max_lo] + [_golden_refine_peak_lower(sym_part, skew_part, k * step - step, k * step + step, a_frob) for k in peaks])
    w_lower = max(0.0, grid_max_lo, refined)
    _, snorm_upper = spectral_norm_bounds(a)
    rho_lower, _ = spectral_radius_bounds(a)
    grid_upper = math.nextafter(max(0.0, grid_max_hi) / math.cos(math.pi / float(angles)), math.inf) if grid_max_hi > 0.0 else 0.0
    w_upper = min(snorm_upper, grid_upper)
    if w_lower + tol_val < rho_lower:
        raise RuntimeError(f"numerical_radius_bounds inconsistent: w_lower={w_lower!r} < rho_lower={rho_lower!r} (tol={tol_val!r})")
    if w_upper < max(w_lower, rho_lower):
        raise RuntimeError(f"numerical_radius_bounds inconsistent: w_upper={w_upper!r} < max(w_lower={w_lower!r}, rho_lower={rho_lower!r})")
    w_lower = max(w_lower, rho_lower)
    return w_lower, max(w_upper, w_lower)


def numerical_radius(mat: Sequence[Sequence[float]], n_angles: int = 180, tol: float = 1e-9) -> float:
    return numerical_radius_bounds(mat, n_angles=n_angles, tol=tol)[0]


def gdn_exact_spectral_norm(g: float, beta: float) -> float:
    return abs(validate_finite_float(g, "g")) * max(1.0, abs(1.0 - validate_finite_float(beta, "beta")))


def is_gdn_contractive(g: float, beta: float, tol: float = 1e-12) -> bool:
    tf = validate_finite_float(tol, "tol")
    if tf < 0.0:
        raise ValueError(f"tol must be >= 0.0, got {tf!r}")
    return gdn_exact_spectral_norm(g, beta) <= 1.0 + tf


def certify_transition_stability(phi: Sequence[Sequence[float]], n_angles: int = 180, tol: float = 1e-9) -> dict[str, Any]:
    w_lo, w_hi = numerical_radius_bounds(phi, n_angles=n_angles, tol=tol)
    rho, (rho_lo, rho_hi) = spectral_radius(phi), spectral_radius_bounds(phi)
    snorm, (sn_lo, sn_hi) = spectral_norm(phi), spectral_norm_bounds(phi)
    is_asymp, is_crouz, is_contr = bool(rho_hi < 1.0), bool(w_hi <= 1.0), bool(sn_hi <= 1.0)
    straddles = bool((rho_lo < 1.0 <= rho_hi) or (w_lo <= 1.0 < w_hi) or (sn_lo <= 1.0 < sn_hi))
    status = "INDETERMINATE_FAIL_CLOSED" if straddles else ("CERTIFIED_PASS" if (is_asymp and is_crouz) else "CERTIFIED_FAIL")
    return {
        "W_lower": w_lo, "W_upper": w_hi, "w_lower": w_lo, "w_upper": w_hi,
        "rho": rho, "rho_lower": rho_lo, "rho_upper": rho_hi,
        "spectral_norm": snorm, "spectral_norm_lower": sn_lo, "spectral_norm_upper": sn_hi,
        "crouzeix_constant": CROUZEIX_PALENCIA_CONST,
        "crouzeix_uniform_bound": CROUZEIX_PALENCIA_CONST if is_crouz else None,
        "is_asymptotically_stable": is_asymp, "is_crouzeix_power_bounded": is_crouz,
        "is_norm_contractive": is_contr, "uncertainty_straddles_threshold": straddles,
        "certification_status": status,
    }


def build_gdn_transition(g: float, beta: float, k_vec: Sequence[float]) -> list[list[float]]:
    gf, bf = validate_finite_float(g, "g"), validate_finite_float(beta, "beta")
    kv = validate_finite_vector(k_vec, "k_vec", min_len=2)
    nk = l2_norm(kv, "k_vec")
    if abs(nk - 1.0) > 1e-6:
        raise ValueError(f"k_vec must be unit-normalized (||k||_2=1), got {nk}")
    ku = [v / nk for v in kv]
    return [[gf * ((1.0 if i == j else 0.0) - bf * ku[i] * ku[j]) for j in range(len(ku))] for i in range(len(ku))]


def build_kloop_shear_block(dim: int, gamma: float, shear: float) -> list[list[float]]:
    d, gf, sf = validate_positive_int(dim, "dim", minimum=2), validate_finite_float(gamma, "gamma"), validate_finite_float(shear, "shear")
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
    gs = [validate_finite_float(v, "g") for v in validate_nonempty_sequence(g_values, "g_values")]
    betas = [validate_finite_float(v, "beta") for v in validate_nonempty_sequence(beta_values, "beta_values")]
    dim = 8
    raw_k = [float(i + 1) for i in range(dim)]
    nk = l2_norm(raw_k)
    k_unit = [v / nk for v in raw_k]
    rows: list[dict[str, Any]] = []
    c_ok = c_tot = b_ok = b_tot = 0
    for g in gs:
        for beta in betas:
            mat_g = build_gdn_transition(g, beta, k_unit)
            snorm, srad = spectral_norm(mat_g), spectral_radius(mat_g)
            w_lo, w_hi = numerical_radius_bounds(mat_g, n_angles=90)
            analytic = gdn_exact_spectral_norm(g, beta)
            exp_c, is_c = is_gdn_contractive(g, beta, tol=1e-9), snorm <= 1.0 + 1e-9
            if exp_c:
                c_tot += 1
                c_ok += int(is_c and abs(snorm - analytic) <= 1e-8)
            else:
                b_tot += 1
                b_ok += int((not is_c) and abs(snorm - analytic) <= 1e-8)
            rows.append({
                "g": g, "beta": beta, "spectral_norm": round(snorm, 8), "spectral_radius": round(srad, 8),
                "numerical_radius_lower": round(w_lo, 8), "numerical_radius_upper": round(w_hi, 8),
                "analytic_norm": round(analytic, 8), "expected_contractive": exp_c,
                "contractive": is_c, "verdict": "PASS" if is_c else "KILL",
            })
    return {
        "surface": "GDN_DECAY", "theorem": "#325 Schur Contraction Certificate", "dim": dim,
        "contraction_envelope_verified": f"{c_ok}/{c_tot}", "blowup_boundary_detected": f"{b_ok}/{b_tot}",
        "rows": rows, "verdict": "PASS" if (c_ok == c_tot and b_ok == b_tot) else "KILL",
    }


def audit_kloop_crouzeix_surface(
    t_passes: Sequence[int] = DEFAULT_T_PASSES, cases: Sequence[dict[str, Any]] | None = None
) -> dict[str, Any]:
    pass_list = [validate_positive_int(t, "t_pass", minimum=1) for t in validate_nonempty_sequence(t_passes, "t_passes")]
    dim = 4
    defaults = [
        {"regime": "non_normal_shear_unprotected", "gamma": 0.35, "shear": 2.6, "alpha": 0.60},
        {"regime": "non_normal_moderate_step", "gamma": 0.35, "shear": 2.6, "alpha": 0.20},
        {"regime": "crouzeix_damped_envelope", "gamma": 2.60, "shear": 2.6, "alpha": 0.25},
        {"regime": "crouzeix_power_bounded_transient_amp", "gamma": 2.00, "shear": 2.4, "alpha": 0.50},
    ]
    configs = defaults if cases is None else validate_nonempty_sequence(cases, "cases")
    regimes_out: list[dict[str, Any]] = []
    violations = total_rows = 0
    for cfg in configs:
        mat_a = build_kloop_shear_block(dim, cfg["gamma"], cfg["shear"])
        alpha = validate_finite_float(cfg["alpha"], "alpha")
        eye = mat_eye(dim)
        phi = [[eye[i][j] + alpha * mat_a[i][j] for j in range(dim)] for i in range(dim)]
        w_a_lo, w_a_hi = numerical_radius_bounds(mat_a, n_angles=180)
        cert = certify_transition_stability(phi, n_angles=180)
        trajectory: list[dict[str, Any]] = []
        blowup_t: int | None = None
        peak = 0.0
        for t in pass_list:
            total_rows += 1
            phi_t = mat_pow(phi, t)
            emp = spectral_norm(phi_t)
            emp_lo, emp_hi = spectral_norm_bounds(phi_t)
            ub = CROUZEIX_PALENCIA_CONST * (cert["W_upper"] ** t)
            holds = emp_hi <= ub
            violations += int(not holds)
            peak = max(peak, emp)
            if blowup_t is None and emp_lo > 1.0:
                blowup_t = t
            trajectory.append({"T": t, "empirical_norm": round(emp, 6), "crouzeix_upper_bound": round(ub, 6), "crouzeix_bound_holds": holds, "amplified_gt_1": emp_lo > 1.0})
        regimes_out.append({
            "regime": str(cfg["regime"]), "gamma": cfg["gamma"], "shear": cfg["shear"], "alpha": alpha,
            "W_A_lower": round(w_a_lo, 8), "W_A_upper": round(w_a_hi, 8),
            "W_Phi_lower": round(cert["W_lower"], 8), "W_Phi_upper": round(cert["W_upper"], 8),
            "rho_Phi": round(cert["rho"], 8), "norm_Phi_T1": round(cert["spectral_norm"], 8),
            "is_asymptotically_stable": cert["is_asymptotically_stable"],
            "is_crouzeix_power_bounded": cert["is_crouzeix_power_bounded"],
            "is_norm_contractive": cert["is_norm_contractive"],
            "first_amplification_gt1_T": blowup_t, "peak_empirical_norm": round(peak, 6),
            "trajectory": trajectory,
            "verdict": "PASS" if (cert["is_crouzeix_power_bounded"] and peak <= CROUZEIX_PALENCIA_CONST) else "KILL",
        })
    r_verdicts = {r["verdict"] for r in regimes_out}
    verdict = "PASS" if (violations == 0 and r_verdicts == {"PASS"}) else ("MIXED" if (violations == 0 and "PASS" in r_verdicts) else "KILL")
    return {
        "surface": "KLOOP_CROUZEIX", "theorem": "Crouzeix W(A) .kloop T-Pass Stability Diagnostic",
        "crouzeix_constant": round(CROUZEIX_PALENCIA_CONST, 8), "total_trajectories": total_rows,
        "crouzeix_bound_violations": violations, "regimes": regimes_out, "verdict": verdict,
    }


def run_benchmark(t_passes: Sequence[int] = DEFAULT_T_PASSES, cases: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
    s1, s2 = audit_gdn_decay_surface(), audit_kloop_crouzeix_surface(t_passes=t_passes, cases=cases)
    v_set = {s1["verdict"], s2["verdict"]}
    overall = "PASS" if v_set == {"PASS"} else ("KILL" if v_set == {"KILL"} else "MIXED")
    trans = [r["regime"] for r in s2["regimes"] if r["is_asymptotically_stable"] and not r["is_norm_contractive"]]
    cb = [r["regime"] for r in s2["regimes"] if r["is_crouzeix_power_bounded"]]
    nc = [r["regime"] for r in s2["regimes"] if r["is_norm_contractive"]]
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
            f"Surface 2 (KLOOP_CROUZEIX)={s2['verdict']} ({s2['crouzeix_bound_violations']}/{s2['total_trajectories']} Crouzeix bound violations "
            f"across {len(s2['regimes'])} regimes; asymp_stable_with_transient_amp={trans}, "
            f"crouzeix_power_bounded={cb}, norm_contractive={nc})."
        ),
    }
