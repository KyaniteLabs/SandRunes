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

import cmath
import math
from typing import Any, Sequence

from ._common import (
    l2_norm,
    validate_finite_float,
    validate_finite_matrix,
    validate_finite_vector,
    validate_nonempty_sequence,
    validate_positive_int,
)

CROUZEIX_PALENCIA_CONST = 1.0 + math.sqrt(2.0)
DEFAULT_T_PASSES = (1, 2, 4, 8, 16)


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
    tol: float = 1e-13,
    max_sweeps: int = 80,
) -> tuple[list[float], list[list[float]]]:
    """
    Compute all eigenvalues (descending) and orthonormal eigenvectors (columns)
    of a real symmetric matrix via cyclic Jacobi rotations.
    Raises RuntimeError if cyclic Jacobi fails to converge within max_sweeps.
    """
    tol_val = _validate_solver_tol(tol, "tol")
    sweeps = validate_positive_int(max_sweeps, "max_sweeps", minimum=1)
    m = validate_finite_matrix(mat, "mat", square=True)
    n = len(m)
    # Verify symmetry within tolerance before symmetrizing
    scale = 1.0
    for i in range(n):
        for j in range(n):
            av = abs(m[i][j])
            if av > scale:
                scale = av
    sym_tol = 1e-9 * scale
    for i in range(n):
        for j in range(i + 1, n):
            if abs(m[i][j] - m[j][i]) > sym_tol:
                raise ValueError(
                    f"symmetric_eigen requires symmetric matrix; "
                    f"M[{i}][{j}]={m[i][j]} != M[{j}][{i}]={m[j][i]}"
                )

    a = [[0.5 * (m[i][j] + m[j][i]) for j in range(n)] for i in range(n)]
    v = mat_eye(n)
    if n == 1:
        return [a[0][0]], v

    thresh = tol_val * scale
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
                if tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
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


def spectral_norm(mat: Sequence[Sequence[float]]) -> float:
    """Exact spectral norm ||M||_2 = sqrt(lambda_max(M^T M))."""
    m = validate_finite_matrix(mat, "mat")
    mt = mat_transpose(m)
    gram = mat_mul(mt, m)
    evals, _ = symmetric_eigen(gram)
    return math.sqrt(max(0.0, evals[0]))


def _hessenberg_complex(mat: Sequence[Sequence[float]]) -> list[list[complex]]:
    """Reduce square real matrix to complex upper Hessenberg form via Householder reflectors."""
    m = validate_finite_matrix(mat, "mat", square=True)
    n = len(m)
    h = [[complex(val, 0.0) for val in row] for row in m]
    for k in range(n - 2):
        col = [h[i][k] for i in range(k + 1, n)]
        norm_x = math.sqrt(sum((z.real * z.real + z.imag * z.imag) for z in col))
        if norm_x <= 1e-15:
            continue
        x0 = col[0]
        phase = x0 / abs(x0) if abs(x0) > 0.0 else complex(1.0, 0.0)
        u0 = x0 + phase * norm_x
        u = [u0] + col[1:]
        u_norm = math.sqrt(sum((z.real * z.real + z.imag * z.imag) for z in u))
        if u_norm <= 1e-15:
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
    tol: float = 1e-13,
) -> list[complex]:
    """
    Compute all eigenvalues of a general real square matrix via complex
    Hessenberg reduction + Wilkinson-shifted QR with deflation.
    Raises RuntimeError if QR fails to deflate within max_iters.
    """
    iters = validate_positive_int(max_iters, "max_iters", minimum=1)
    tol_val = _validate_solver_tol(tol, "tol")
    m = validate_finite_matrix(mat, "mat", square=True)
    n = len(m)
    if n == 1:
        return [complex(m[0][0], 0.0)]
    if n == 2:
        tr = m[0][0] + m[1][1]
        det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
        disc = cmath.sqrt(complex(tr * tr - 4.0 * det, 0.0))
        return [0.5 * (tr + disc), 0.5 * (tr - disc)]

    h = _hessenberg_complex(m)
    eigs: list[complex] = []
    hi = n - 1
    it = 0
    while hi >= 0:
        if hi == 0:
            eigs.append(h[0][0])
            break
        subdiag = h[hi][hi - 1]
        if not (math.isfinite(subdiag.real) and math.isfinite(subdiag.imag)):
            raise RuntimeError(
                f"complex_eigenvalues encountered non-finite subdiagonal at hi={hi}"
            )
        if abs(subdiag) <= tol_val * (abs(h[hi - 1][hi - 1]) + abs(h[hi][hi]) + 1e-15):
            eigs.append(h[hi][hi])
            hi -= 1
            it = 0
            continue
        if it >= iters:
            raise RuntimeError(
                f"complex_eigenvalues failed to converge at subproblem hi={hi} "
                f"within max_iters={iters} (|subdiag|={abs(subdiag)!r})"
            )

        # Wilkinson shift from trailing 2x2
        if it > 0 and it % 12 == 0:
            shift = complex(abs(h[hi][hi - 1]) * 0.75, abs(h[hi][hi - 1]) * 0.5)
        else:
            a00, a01 = h[hi - 1][hi - 1], h[hi - 1][hi]
            a10, a11 = h[hi][hi - 1], h[hi][hi]
            tr = a00 + a11
            det = a00 * a11 - a01 * a10
            disc = cmath.sqrt(tr * tr - 4.0 * det)
            l1 = 0.5 * (tr + disc)
            l2 = 0.5 * (tr - disc)
            shift = l1 if abs(l1 - a11) <= abs(l2 - a11) else l2

        for i in range(hi + 1):
            h[i][i] -= shift

        # Givens QR step on upper Hessenberg H[0..hi, 0..hi]
        cs: list[complex] = []
        ss: list[complex] = []
        for i in range(hi):
            x = h[i][i]
            y = h[i + 1][i]
            r = math.hypot(abs(x), abs(y))
            if r <= 1e-18:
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

        for i in range(hi):
            c = cs[i]
            s = ss[i]
            for j in range(0, min(hi + 1, i + 2)):
                t1 = h[j][i] * c + h[j][i + 1] * s
                t2 = -h[j][i] * s.conjugate() + h[j][i + 1] * c.conjugate()
                h[j][i] = t1
                h[j][i + 1] = t2

        for i in range(hi + 1):
            h[i][i] += shift
        it += 1

    return eigs


def spectral_radius(mat: Sequence[Sequence[float]]) -> float:
    """Spectral radius rho(M) = max_i |lambda_i(M)|."""
    eigs = complex_eigenvalues(mat)
    return max(abs(z) for z in eigs)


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


def _golden_refine_peak(
    sym_part: list[list[float]],
    skew_part: list[list[float]],
    lo: float,
    hi: float,
    iters: int = 40,
) -> float:
    """Refine a local maximum of lambda_max(H(theta)) on [lo, hi] via golden-section search."""
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    x1 = hi - phi * (hi - lo)
    x2 = lo + phi * (hi - lo)
    f1 = _hermitian_part_max_eval(sym_part, skew_part, x1)
    f2 = _hermitian_part_max_eval(sym_part, skew_part, x2)
    for _ in range(iters):
        if f1 < f2:
            lo = x1
            x1 = x2
            f1 = f2
            x2 = lo + phi * (hi - lo)
            f2 = _hermitian_part_max_eval(sym_part, skew_part, x2)
        else:
            hi = x2
            x2 = x1
            f2 = f1
            x1 = hi - phi * (hi - lo)
            f1 = _hermitian_part_max_eval(sym_part, skew_part, x1)
    f_mid = _hermitian_part_max_eval(sym_part, skew_part, 0.5 * (lo + hi))
    return max(f1, f2, f_mid)


def numerical_radius_bounds(
    mat: Sequence[Sequence[float]],
    n_angles: int = 180,
    tol: float = 1e-9,
) -> tuple[float, float]:
    """
    Compute certified numerical radius bounds (w_lower, w_upper) for W(A) = max_theta f(theta):
      - w_lower: multi-peak golden-section refinement across ALL circular-grid local maxima
        (never relies on a single tallest raw sample).
      - w_upper: proved upper bound min(||A||_2, max_k f(theta_k) / cos(pi / M)) on the uniform
        grid theta_k = 2*pi*k / M (M >= 16).
    Verifies spectral consistency w_lower + tol >= rho(A) and w_upper + tol >= max(w_lower, rho(A)),
    raising RuntimeError on inconsistent spectra.
    """
    a = validate_finite_matrix(mat, "mat", square=True)
    n = len(a)
    angles = validate_positive_int(n_angles, "n_angles", minimum=16)
    tol_val = _validate_solver_tol(tol, "tol")

    sym_part = [[0.5 * (a[i][j] + a[j][i]) for j in range(n)] for i in range(n)]
    skew_part = [[0.5 * (a[i][j] - a[j][i]) for j in range(n)] for i in range(n)]

    step = (2.0 * math.pi) / float(angles)
    grid_vals = [
        _hermitian_part_max_eval(sym_part, skew_part, float(k) * step)
        for k in range(angles)
    ]
    grid_max = max(grid_vals)
    best_idx = grid_vals.index(grid_max)

    peak_indices: list[int] = []
    for k in range(angles):
        prev_v = grid_vals[(k - 1) % angles]
        cur_v = grid_vals[k]
        next_v = grid_vals[(k + 1) % angles]
        if cur_v >= prev_v and cur_v >= next_v and not (cur_v == prev_v and cur_v == next_v):
            peak_indices.append(k)
    if best_idx not in peak_indices:
        peak_indices.append(best_idx)

    refined_max = grid_max
    for k in peak_indices:
        center = float(k) * step
        val = _golden_refine_peak(sym_part, skew_part, center - step, center + step)
        if val > refined_max:
            refined_max = val

    w_lower = max(0.0, grid_max, refined_max)
    snorm = spectral_norm(a)
    rho = spectral_radius(a)
    grid_upper = max(0.0, grid_max) / math.cos(math.pi / float(angles))
    w_upper = min(snorm, grid_upper)

    if w_lower + tol_val < rho:
        raise RuntimeError(
            f"numerical_radius_bounds inconsistent: w_lower={w_lower!r} < rho={rho!r} (tol={tol_val!r})"
        )
    if w_upper + tol_val < max(w_lower, rho):
        raise RuntimeError(
            f"numerical_radius_bounds inconsistent: w_upper={w_upper!r} < max(w_lower={w_lower!r}, rho={rho!r}) "
            f"(tol={tol_val!r})"
        )

    w_lower = max(w_lower, rho)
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
    Certify three distinct stability properties of a linear transition Phi:
      1. is_asymptotically_stable: rho(Phi) < 1.0
      2. is_crouzeix_power_bounded: w_upper(Phi) <= 1.0 (uniform transient bound <= 1 + sqrt(2))
      3. is_norm_contractive: spectral_norm(Phi) <= 1.0 (zero transient amplification <= 1.0)
    """
    w_lower, w_upper = numerical_radius_bounds(phi, n_angles=n_angles, tol=tol)
    rho = spectral_radius(phi)
    snorm = spectral_norm(phi)
    is_asymp = rho < 1.0
    is_crouzeix = w_upper <= 1.0
    is_contractive = snorm <= 1.0
    return {
        "W_lower": w_lower,
        "W_upper": w_upper,
        "rho": rho,
        "spectral_norm": snorm,
        "crouzeix_constant": CROUZEIX_PALENCIA_CONST,
        "crouzeix_uniform_bound": CROUZEIX_PALENCIA_CONST if is_crouzeix else None,
        "is_asymptotically_stable": is_asymp,
        "is_crouzeix_power_bounded": is_crouzeix,
        "is_norm_contractive": is_contractive,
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
            crouzeix_ub = CROUZEIX_PALENCIA_CONST * (w_phi_upper ** t)
            bound_holds = emp_norm <= crouzeix_ub + 1e-8
            if not bound_holds:
                bound_violations += 1
            if emp_norm > peak_norm:
                peak_norm = emp_norm
            if blowup_t is None and emp_norm > 1.0 + 1e-6:
                blowup_t = t
            trajectory.append(
                {
                    "T": t,
                    "empirical_norm": round(emp_norm, 6),
                    "crouzeix_upper_bound": round(crouzeix_ub, 6),
                    "crouzeix_bound_holds": bound_holds,
                    "amplified_gt_1": emp_norm > 1.0 + 1e-6,
                }
            )

        # Crouzeix power-boundedness certifies peak_norm <= 1 + sqrt(2);
        # zero transient amplification (<= 1.0) requires is_norm_contractive.
        regime_verdict = (
            "PASS"
            if (is_crouzeix and peak_norm <= CROUZEIX_PALENCIA_CONST + 1e-8)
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
